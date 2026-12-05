"""Diagnose how clips fail in a recorded rollout (tools/record_clips.py output .npz): which termination fires and the
tracking error trajectory leading up to it.

Usage:
    python tools/analyze_failure.py traj.npz                       # analyze all failed clips (or all if none failed)
    python tools/analyze_failure.py traj.npz flip_360_002__A305    # analyze one or more named clips
"""

from __future__ import annotations

import argparse
import numpy as np

from blinkmimic2.motion import CONTROL_DT


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert a wxyz unit quaternion to a 3x3 rotation matrix (pure NumPy, no MuJoCo binary required)."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def analyze_clip(
    data: dict[str, np.ndarray],
    clip: str,
    *,
    window: int = 60,
    stride: int = 5,
    z_thr: float = 0.25,
    tilt_thr: float = 0.8,
) -> dict:
    """Compute per-step tracking diagnostics and termination cause for one recorded clip."""
    names = [str(x) for x in data["names"].tolist()]
    if clip not in names:
        raise KeyError(f"clip {clip!r} not in recording (available: {names})")
    c = names.index(clip)
    alive = np.asarray(data["alive"][:, c], dtype=bool)
    f = np.asarray(data["f"][:, c], dtype=np.int64)
    T = int(alive.sum())
    cs = int(data["clip_start"][c])
    L = int(data["clip_len"][c])
    max_steps = max(L - 1, 1)
    end_idx = min(T, len(f) - 1)

    rows = []
    for t in range(0, end_idx + 1):
        fr = int(f[t])
        Rr = data["ref_root_R"][fr]
        R = quat_to_mat(data["root_quat"][t, c])
        e_z = float(data["ref_root_p"][fr][2] - data["root_p"][t, c][2])
        e_tilt = float(Rr[2, 2] - R[2, 2])
        e_xy = float(np.linalg.norm(data["ref_root_p"][fr][:2] - data["root_p"][t, c][:2]))
        e_q = float(np.abs(data["ref_q"][fr] - data["q"][t, c]).mean())
        rows.append((t, fr - cs, float(data["root_p"][t, c][2]), float(data["ref_root_p"][fr][2]),
                     e_z, float(R[2, 2]), float(Rr[2, 2]), e_tilt, e_xy, e_q))

    last = rows[-1]
    survived = T >= L - 1
    causes = []
    if abs(last[4]) > z_thr:
        causes.append(f"height (|e_z|>{z_thr:g})")
    if abs(last[7]) > tilt_thr:
        causes.append(f"tilt (|e_tilt|>{tilt_thr:g})")

    rep_summary = None
    if "rep_fail_f" in data:
        ff = np.asarray(data["rep_fail_f"])[:, c]
        failed_frames = sorted(set(int(x) for x in ff[ff >= 0].tolist()))
        rep_summary = {
            "n_failed": int((ff >= 0).sum()),
            "n_replicas": int(len(ff)),
            "failed_frames": failed_frames,
        }

    sampled = rows[max(0, end_idx - window) : end_idx : max(1, stride)] + [last]
    return {
        "clip": clip,
        "clip_len": L,
        "steps": T,
        "pct": 100.0 * T / max_steps,
        "survived": survived,
        "causes": causes,
        "rows": rows,
        "sampled_rows": sampled,
        "rep_summary": rep_summary,
    }


def format_report(info: dict) -> str:
    L, T = info["clip_len"], info["steps"]
    status = "survived" if info["survived"] else f"terminated after {T} steps (t={T * CONTROL_DT:.2f}s, {info['pct']:.0f}% of clip)"
    lines = [f"{info['clip']}: clip length {L} frames ({L * CONTROL_DT:.1f}s), {status}"]
    rep = info.get("rep_summary")
    if rep is not None:
        extra = f" at frames {rep['failed_frames'][:6]}" if rep["n_failed"] else ""
        lines.append(f"replicas: failed in {rep['n_failed']}/{rep['n_replicas']}{extra}")
    lines.append(" step  frame  z_robot z_ref   e_z   up_z_robot up_z_ref e_tilt  e_xy   mean|dq|")
    for r in info["sampled_rows"]:
        lines.append(" %4d  %5d  %6.3f %6.3f %6.3f   %6.3f    %6.3f  %6.3f  %5.2f  %6.3f" % r)
    if info["survived"] and not info["causes"]:
        lines.append("terminated by: none (survived to clip end)")
    elif info["causes"]:
        lines.append("terminated by: " + ", ".join(info["causes"]))
    else:
        lines.append("terminated by: other (within root height/tilt thresholds; e.g. body termination)")
    return "\n".join(lines)


def select_clips(data: dict[str, np.ndarray], requested: list[str], show_all: bool = False) -> list[str]:
    names = [str(x) for x in data["names"].tolist()]
    if requested:
        return requested
    if show_all:
        return names
    failed = []
    for c, name in enumerate(names):
        T = int(np.asarray(data["alive"][:, c], dtype=bool).sum())
        L = int(data["clip_len"][c])
        if T < L - 1:
            failed.append(name)
    return failed if failed else names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="recorded rollout .npz from tools/record_clips.py")
    ap.add_argument("clips", nargs="*", help="clip names to inspect (default: all failed clips, else all clips)")
    ap.add_argument("--all", action="store_true", help="inspect every clip in the recording, including ones that survived")
    ap.add_argument("--window", type=int, default=60, help="steps before termination to print")
    ap.add_argument("--stride", type=int, default=5, help="row stride within the printed window")
    ap.add_argument("--z_thr", type=float, default=0.25, help="root height error threshold (m)")
    ap.add_argument("--tilt_thr", type=float, default=0.8, help="projected-gravity z error threshold")
    a = ap.parse_args()

    data = dict(np.load(a.npz, allow_pickle=False))
    clips = select_clips(data, a.clips, show_all=a.all)
    reports = [
        format_report(analyze_clip(data, clip, window=a.window, stride=a.stride, z_thr=a.z_thr, tilt_thr=a.tilt_thr))
        for clip in clips
    ]
    print("\n\n".join(reports))


if __name__ == "__main__":
    main()
