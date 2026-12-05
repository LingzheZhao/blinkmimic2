"""Tracking-accuracy and contact metrics for one or more checkpoints (same rollout protocol as tools/evaluate.py:
each clip once from its first frame, friction 1.0, no randomization or noise, deterministic policy).

Per checkpoint, averaged over all alive control steps of all clips:
  body_pos_cm   RMS error of the tracked bodies (reference re-anchored to the robot root, as in the reward)
  body_ori_deg  RMS orientation error of the tracked bodies
  root_pos_cm   global root position error (drift)
  joint_deg     mean absolute joint-angle error
  slip_cm_s     horizontal foot speed while the simulated foot is in contact (ankle link < CONTACT_Z)
  ref_slip_cm_s the same on the reference motion (retargeting artifacts set a floor)
  contact_acc   fraction of foot-frames whose contact state matches the reference
  pen_mm        mean ankle-height deficit below the flat-foot height (ground penetration proxy)
plus normalized return and failed clips.

Usage:
    python tools/eval_metrics.py logs/<run_a>/ckpt_003500.pt logs/<run_b>/ckpt_003500.pt \
        --motion_dir data/lafan1_g1 --out results/metrics
"""

from __future__ import annotations

import argparse
import json
import os

import torch

import blinkmimic2.networks as networks
from blinkmimic2.dr import XiLayout
from blinkmimic2.env import TrackingSim, make_sim
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import CONTACT_Z, MAX_STEP_REWARD, MDP, mdp_kwargs
from blinkmimic2.motion import MotionLib
from blinkmimic2.networks import Policy, policy_kwargs
from blinkmimic2.robot import get_robot

FLAT_Z = 0.033  # flat-foot ankle-roll link height (m) used as ground-penetration proxy
METRIC_KEYS = ("n", "pos", "ori", "root", "joint", "slip", "slip_n", "ref_slip", "ref_slip_n", "c_ok", "c_n", "pen")
TABLE_COLS = (
    "norm_return",
    "n_failed",
    "body_pos_cm",
    "body_ori_deg",
    "root_pos_cm",
    "joint_deg",
    "slip_cm_s",
    "ref_slip_cm_s",
    "contact_acc",
    "pen_mm",
)


def summarize_metrics(acc: dict[str, float], clip_returns: torch.Tensor, clip_lens: torch.Tensor, n_failed: int) -> dict:
    """Convert accumulated sums over alive steps into the published tracking & contact metrics dict."""
    n = max(float(acc["n"]), 1.0)
    norm_return = (clip_returns / ((clip_lens - 1).float() * MAX_STEP_REWARD)).mean().item()
    return {
        "norm_return": norm_return,
        "n_failed": int(n_failed),
        "body_pos_cm": 100.0 * (float(acc["pos"]) / n) ** 0.5,
        "body_ori_deg": 57.2958 * (float(acc["ori"]) / n) ** 0.5,
        "root_pos_cm": 100.0 * float(acc["root"]) / n,
        "joint_deg": 57.2958 * float(acc["joint"]) / n,
        "slip_cm_s": 100.0 * float(acc["slip"]) / max(float(acc["slip_n"]), 1.0),
        "ref_slip_cm_s": 100.0 * float(acc["ref_slip"]) / max(float(acc["ref_slip_n"]), 1.0),
        "contact_acc": float(acc["c_ok"]) / max(float(acc["c_n"]), 1.0),
        "pen_mm": 1000.0 * float(acc["pen"]) / n,
    }


def format_markdown_table(paths: list[str], cks: list[dict], results: list[dict]) -> str:
    lines = ["| checkpoint | train h | " + " | ".join(TABLE_COLS) + " |", "|---" * (len(TABLE_COLS) + 2) + "|"]
    for p, ck, r in zip(paths, cks, results):
        name = f"{os.path.basename(os.path.dirname(os.path.abspath(p)))}/{os.path.basename(p)}"
        h = float(ck.get("wall_time", 0.0)) / 3600.0
        vals = " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in TABLE_COLS)
        lines.append(f"| {name} | {h:.2f} | {vals} |")
    return "\n".join(lines)


def _load_policy(ck: dict, mdp: MDP, motion: MotionLib, robot, dev: str) -> Policy:
    a_ = ck["args"]
    widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))  # noqa: E731
    pi = Policy(mdp.obs_dim, motion.goal_dim(a_["goal_frames"]), robot.num_joints, hist=a_["hist"],
                enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"), **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
    pi.load_state_dict(ck["pi"])
    return pi.eval()


@torch.no_grad()
def evaluate_metrics(cks: list[dict], robot, kin: Kinematics, motion: MotionLib, mdp: MDP, dev: str,
                     *, max_worlds: int = 2048, fp32: bool = False) -> list[dict]:
    M = len(cks)
    C = len(motion.names)
    a0 = cks[0]["args"]
    K, Hh = int(a0["goal_frames"]), int(a0["hist"])
    assert all(int(ck["args"]["goal_frames"]) == K and int(ck["args"]["hist"]) == Hh for ck in cks)
    assert all(mdp_kwargs(ck["args"])["ref_pos_lin_vel"] == mdp.ref_pos_lin_vel for ck in cks), \
        "all checkpoints must share the same obs_ref_pos_lin_vel setting"

    W = min(C, max(1, max_worlds // M))
    N = W * M
    env = TrackingSim(make_sim(robot), N, robot, motion, mdp, dev, eval_mode=True, randomize=False)
    pis = [_load_policy(ck, mdp, motion, robot, dev) for ck in cks]
    prev_amp = networks.AMP_DTYPE
    networks.AMP_DTYPE = torch.bfloat16 if a0.get("amp", "none") == "bf16" and not fp32 else None
    feet = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]

    try:
        L = motion.clip_len.cpu()
        order = torch.argsort(L, descending=True, stable=True).to(dev)
        blk = torch.arange(N, device=dev) // W
        qpos = torch.arange(N, device=dev) % W
        nxt = torch.full((M,), W, dtype=torch.long, device=dev)
        cur = order[qpos]
        active = torch.ones(N, dtype=torch.bool, device=dev)
        ret_c = torch.zeros(M, C, device=dev)
        fail_c = torch.zeros(M, C, dtype=torch.bool, device=dev)
        ret = torch.zeros(N, device=dev)
        acc = {k: torch.zeros(N, device=dev) for k in METRIC_KEYS}

        env.done_eval[:] = False
        env.failed_eval[:] = False
        env.reset(torch.arange(N, device=dev), motion.clip_start[cur].clone())
        a = torch.zeros(N, robot.num_joints, device=dev)
        o = env.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1)

        while bool(active.any()):
            g = motion.goal(env.f, K)
            for m, pi in enumerate(pis):
                sl = slice(m * W, (m + 1) * W)
                a[sl] = pi(hist[sl], g[sl])
            alive = (active & ~env.done_eval).float()
            f1 = env.f + 1
            out = env.step(a)
            S1 = env.state()
            t = out["terms"]
            bp, _, bv, _ = kin.forward(*S1)
            rbp, _, rbv, _ = motion.ref_bodies(f1)
            fz, fv = bp[:, feet, 2], bv[:, feet, :2].norm(dim=-1)
            rz, rv = rbp[:, feet, 2], rbv[:, feet, :2].norm(dim=-1)
            c_sim, c_ref = fz < CONTACT_Z, rz < CONTACT_Z

            ret += alive * out["r"]
            acc["n"] += alive
            acc["pos"] += alive * t["e_body_pos"]
            acc["ori"] += alive * t["e_body_ori"]
            acc["root"] += alive * t["e_root_pos"].sqrt()
            acc["joint"] += alive * (S1[4] - motion.q[f1]).abs().mean(-1)
            acc["slip"] += alive * (fv * c_sim).sum(-1)
            acc["slip_n"] += alive * c_sim.float().sum(-1)
            acc["ref_slip"] += alive * (rv * c_ref).sum(-1)
            acc["ref_slip_n"] += alive * c_ref.float().sum(-1)
            acc["c_ok"] += alive * (c_sim == c_ref).float().sum(-1)
            acc["c_n"] += alive * len(feet)
            acc["pen"] += alive * (FLAT_Z - fz).clamp(min=0).sum(-1) / len(feet)

            fin = active & env.done_eval
            ids = fin.nonzero().flatten()
            if len(ids) > 0:
                b, c = blk[ids], cur[ids]
                ret_c[b, c] = ret[ids]
                fail_c[b, c] = env.failed_eval[ids]
                rank = torch.zeros_like(ids)
                for m in b.unique().tolist():
                    sel = (b == m).nonzero().flatten()
                    rank[sel] = torch.arange(len(sel), device=dev)
                pos = nxt[b] + rank
                ok = pos < C
                nxt.index_add_(0, b, torch.ones_like(b))
                r_ids, r_pos = ids[ok], pos[ok]
                active[ids[~ok]] = False
                if len(r_ids) > 0:
                    cur[r_ids] = order[r_pos]
                    env.reset(r_ids, motion.clip_start[cur[r_ids]].clone())
                    env.done_eval[r_ids] = False
                    env.failed_eval[r_ids] = False
                    ret[r_ids] = 0.0
            env.f = torch.minimum(env.f, motion.clip_end[cur] - 1)
            o = env.observe()
            hist = torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            if len(ids) > 0 and bool(ok.any()):
                hist[r_ids] = o[r_ids].unsqueeze(1).repeat(1, Hh, 1)

        res = []
        L_dev = motion.clip_len
        for m in range(M):
            s = {k: v[m * W : (m + 1) * W].sum().item() for k, v in acc.items()}
            res.append(summarize_metrics(s, ret_c[m], L_dev, int(fail_c[m].sum().item())))
        return res
    finally:
        networks.AMP_DTYPE = prev_amp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--robot", type=str, default=None, help="robot package (default: checkpoint's args['robot'])")
    ap.add_argument("--motion_dir", type=str, default=None, help="folder of motion files (with empty --bones_list)")
    ap.add_argument("--bones_list", type=str, default=None, help="clip list for packed BONES-SEED library")
    ap.add_argument("--bones_lib", type=str, default=None, help="packed BONES-SEED .npz library")
    ap.add_argument("--motion_store", type=str, default=None, choices=["full", "fp32", "fp16"])
    ap.add_argument("--max_worlds", type=int, default=2048, help="maximum total parallel simulator worlds")
    ap.add_argument("--fp32", action="store_true", help="evaluate policies in fp32 even if trained with --amp bf16")
    ap.add_argument("--out", type=str, default=None, help="optional output prefix (writes <out>.md and <out>.json)")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda:0"
    cks = [torch.load(p, map_location=dev, weights_only=False) for p in args.ckpts]
    a0 = cks[0]["args"]
    robot = get_robot(args.robot or a0.get("robot", "mjlab_g1"))
    kin = Kinematics(robot, dev)
    bones_list = args.bones_list if args.bones_list is not None else ("" if args.motion_dir else a0.get("bones_list"))
    motion_dir = args.motion_dir or a0.get("motion_dir")
    bones_lib = args.bones_lib or a0.get("bones_lib")
    store = args.motion_store or a0.get("motion_store", "full")
    motion = MotionLib.load(robot, kin, dev, motion_dir, bones_list, bones_lib, store)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim,
              robot.sensing, **mdp_kwargs(a0))  # fmt: skip

    res = evaluate_metrics(cks, robot, kin, motion, mdp, dev, max_worlds=args.max_worlds, fp32=args.fp32)
    table = format_markdown_table(args.ckpts, cks, res)
    print(table)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".md", "w") as f:
            f.write(table + "\n")
        with open(args.out + ".json", "w") as f:
            json.dump({p: r for p, r in zip(args.ckpts, res)}, f, indent=1)


if __name__ == "__main__":
    main()
