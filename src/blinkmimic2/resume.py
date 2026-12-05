"""Full training-state checkpointing and --resume helpers for blinkmimic2.train."""

from __future__ import annotations

from typing import Any

import torch

# Structural args that must match between the checkpoint and a resumed run so state_dict shapes/semantics agree.
STRUCTURAL_KEYS = (
    "robot",
    "goal_frames",
    "hist",
    "wm_hidden",
    "enc_hidden",
    "dec_hidden",
    "pi_ref_skip",
    "obs_ref_pos_lin_vel",
)


def validate_resume_checkpoint(ck: dict[str, Any], args: Any, path: str = "") -> None:
    """Refuse checkpoints that cannot resume training (light checkpoints or incompatible architecture options)."""
    label = f"--resume {path}" if path else "--resume"
    for req in ("wm", "pi", "critic", "opt_wm", "opt_pi", "opt_v", "iteration"):
        if req not in ck:
            raise ValueError(f"{label}: missing '{req}' (full training state from last.pt is required)")
    ck_args = ck.get("args") or {}
    mismatches = []
    for key in STRUCTURAL_KEYS:
        if key in ck_args and hasattr(args, key):
            expected, actual = ck_args[key], getattr(args, key)
            if expected != actual:
                mismatches.append(f"--{key}: checkpoint={expected!r} vs current={actual!r}")
    if mismatches:
        raise ValueError(f"{label}: incompatible options ({'; '.join(mismatches)})")


def load_opt_states(opts: tuple[Any, ...], keys: tuple[str, ...], ck: dict[str, Any]) -> None:
    """Restore optimizer states while preserving capturable 0-dim device learning-rate tensors in place."""
    lr_t = {id(o): [g["lr"] for g in o.param_groups] for o in opts}
    for o, k in zip(opts, keys):
        o.load_state_dict(ck[k])
    for o in opts:
        for g, lr0 in zip(o.param_groups, lr_t[id(o)]):
            if torch.is_tensor(lr0) and g["lr"] is not lr0:
                lr0.fill_(float(g["lr"]))
                g["lr"] = lr0


def restore_training_state(
    ck: dict[str, Any],
    wm,
    pi,
    critic,
    pi_avg,
    opt_wm,
    opt_pi,
    opt_v,
    nonfinite: torch.Tensor | None = None,
) -> tuple[int, float, int, dict[str, Any] | None]:
    """Load model, EMA, and optimizer states from ``ck`` and return ``(start_it, wall_offset, sim_steps, ctrl)``."""
    wm.load_state_dict(ck["wm"])
    pi.load_state_dict(ck.get("pi_live", ck["pi"]))
    critic.load_state_dict(ck["critic"])
    load_opt_states((opt_wm, opt_pi, opt_v), ("opt_wm", "opt_pi", "opt_v"), ck)
    if pi_avg is not None:
        if ck.get("pi_avg") is not None:
            pi_avg.load_state_dict(ck["pi_avg"])
        else:
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
    ctrl = ck.get("ctrl")
    if nonfinite is not None and ctrl is not None and "nonfinite" in ctrl:
        nonfinite.fill_(int(ctrl["nonfinite"]))
    return int(ck["iteration"]), float(ck.get("wall_time", 0.0)), int(ck.get("sim_steps", 0)), ctrl


def _copy_if_same_shape(dst: torch.Tensor, src: torch.Tensor | None, name: str) -> bool:
    if src is None:
        return False
    if tuple(dst.shape) != tuple(src.shape):
        print(f"--resume: skipped {name} (shape {tuple(src.shape)} != {tuple(dst.shape)})", flush=True)
        return False
    dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
    return True


def collect_ctrl_state(
    env,
    nonfinite: torch.Tensor,
    *,
    exam_tables: dict[str, torch.Tensor] | None = None,
    exam_pre_n: list[int] | None = None,
    ramp_ov: dict[str, float] | None = None,
    im_tracking_total: list[int] | None = None,
) -> dict[str, Any]:
    """Snapshot host/device control state into CPU tensors/scalars for ``last.pt['ctrl']``."""
    ctrl: dict[str, Any] = {
        "nonfinite": int(nonfinite),
        "env_bins": {
            "bin_G": env.bin_G.detach().cpu(),
            "bin_fail": env.bin_fail.detach().cpu(),
            "bin_w_avg": env.bin_w_avg.detach().cpu(),
        },
        "focus_q": env.focus_q.detach().cpu() if env.focus_q is not None else None,
        "focus_share": float(env.focus_share_t) if env.focus_static else float(env.focus_share),
    }
    if exam_tables:
        ctrl["exam"] = {
            "tables": {k: v.detach().cpu() for k, v in exam_tables.items() if v is not None},
            "pre_n": int(exam_pre_n[0]) if exam_pre_n is not None else 0,
            "ramp_ov": dict(ramp_ov) if ramp_ov else {},
        }
    if im_tracking_total is not None:
        ctrl["recovery"] = {"im_tracking_total": int(im_tracking_total[0])}
    return ctrl


def restore_env_ctrl(env, ctrl: dict[str, Any] | None, *, include_focus: bool = False) -> None:
    """Restore reset-sampler bin statistics (and optionally static focus distribution) into ``env``."""
    if not ctrl:
        return
    bins = ctrl.get("env_bins") or {}
    if not include_focus:
        for k in ("bin_G", "bin_fail", "bin_w_avg"):
            if k in bins:
                _copy_if_same_shape(getattr(env, k), bins[k], f"env.{k}")
        return
    fq = ctrl.get("focus_q")
    if fq is not None and env.focus_q is not None and tuple(fq.shape) == tuple(env.focus_q.shape):
        env.set_focus(fq.to(device=env.focus_q.device, dtype=env.focus_q.dtype), float(ctrl.get("focus_share", 0.0)))


def restore_exam_ctrl(
    ctrl: dict[str, Any] | None,
    exam_tables: dict[str, torch.Tensor],
    exam_pre_n: list[int] | None = None,
    ramp_ov: dict[str, float] | None = None,
) -> bool:
    """Restore exam priority/pre-exam tables and share-ramp override. Returns True if ``EX_PD`` was restored."""
    if not ctrl or "exam" not in ctrl:
        return False
    ex = ctrl["exam"]
    tables = ex.get("tables") or {}
    restored_pd = False
    for k, dst in exam_tables.items():
        if dst is not None and k in tables:
            ok = _copy_if_same_shape(dst, tables[k], f"exam.{k}")
            if k == "EX_PD" and ok:
                restored_pd = True
    if exam_pre_n is not None and "pre_n" in ex:
        exam_pre_n[0] = int(ex["pre_n"])
    if ramp_ov is not None and ex.get("ramp_ov"):
        ramp_ov.clear()
        ramp_ov.update(ex["ramp_ov"])
    return restored_pd


def restore_recovery_ctrl(ctrl: dict[str, Any] | None, im_tracking_total: list[int] | None) -> None:
    """Restore cumulative recovery log counters."""
    if ctrl and im_tracking_total is not None and "recovery" in ctrl:
        im_tracking_total[0] = int(ctrl["recovery"].get("im_tracking_total", 0))


def advance_ckpt_timer(wall_s: float, next_ckpt_s: float, interval_s: float) -> tuple[bool, float]:
    """Check whether a wall-clock periodic checkpoint is due and advance the next deadline past ``wall_s``."""
    if interval_s <= 0 or wall_s < next_ckpt_s:
        return False, next_ckpt_s
    while next_ckpt_s <= wall_s:
        next_ckpt_s += interval_s
    return True, next_ckpt_s
