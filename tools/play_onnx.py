"""Run an exported policy (tools/export_onnx.py) in the simulator the way a robot controller would.

The observation is assembled from raw robot state and the ONNX outputs only (no blinkmimic2.mdp code), which is the
loop a deployment controller implements. Supports both standard policies and policies trained with
``--obs_ref_pos_lin_vel``. The motion plays once from its first frame with no randomization or noise, as in
``tools/evaluate.py``.

Usage:
    python tools/play_onnx.py logs/<run>/dance1_subject2.onnx --motion data/lafan1_g1/dance1_subject2.csv
"""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np
import torch

from blinkmimic2.dr import XiLayout
from blinkmimic2.env import TrackingSim, make_sim
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import MAX_STEP_REWARD, MDP, mdp_kwargs
from blinkmimic2.motion import MotionLib
from blinkmimic2.robot import get_robot


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def assemble_obs(
    p: np.ndarray,
    R: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    q: np.ndarray,
    qd: np.ndarray,
    q0: np.ndarray,
    a_prev: np.ndarray,
    ref_quat: np.ndarray,
    ref_pos: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble one deployment observation vector from raw state and ONNX reference outputs."""
    R_rel = R.T @ quat_to_mat(ref_quat)
    parts = [q - q0, qd, R.T @ w, -R[2], a_prev, R_rel[:, :2].reshape(6)]
    if ref_pos is not None:
        parts.extend([R.T @ (ref_pos - p), R.T @ v])
    return np.concatenate(parts).astype(np.float32)


def _load_motion(robot, kin: Kinematics, dev: str, motion_path: str | None, bones_lib: str | None, clip: str | None):
    if motion_path:
        return MotionLib([motion_path], kin, dev, robot.load_motion)
    assert bones_lib and clip, "provide either --motion <file> or --bones_lib <npz> --clip <name>"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(clip + "\n")
        list_path = tf.name
    try:
        return MotionLib.from_bones(bones_lib, list_path, kin, dev)
    finally:
        os.unlink(list_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--robot", type=str, default=None, help="robot package (default: ONNX metadata['robot'] or mjlab_g1)")
    ap.add_argument("--motion", type=str, default=None, help="the motion file baked into the ONNX")
    ap.add_argument("--bones_lib", type=str, default=None, help="packed BONES-SEED .npz library (with --clip)")
    ap.add_argument("--clip", type=str, default=None, help="clip name inside --bones_lib (default: ONNX metadata['motion'])")
    a = ap.parse_args()
    if bool(a.motion) == bool(a.bones_lib):
        ap.error("provide either --motion <file> or --bones_lib <npz>")

    import onnxruntime as ort

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    vec = lambda k: np.array(meta[k].split(","), dtype=np.float32)  # noqa: E731
    q0, H = vec("default_joint_pos"), int(meta["observation_history"])
    ref_pos_lin_vel = meta.get("obs_ref_pos_lin_vel", "false").lower() == "true"

    dev = "cuda:0"
    robot = get_robot(a.robot or meta.get("robot", "mjlab_g1"))
    assert ",".join(robot.joint_names) == meta["joint_names"]
    kin = Kinematics(robot, dev)
    motion = _load_motion(robot, kin, dev, a.motion, a.bones_lib, a.clip or meta.get("motion"))
    run_args = {"obs_ref_pos_lin_vel": ref_pos_lin_vel}
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim,
              robot.sensing, **mdp_kwargs(run_args))  # fmt: skip
    env = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(torch.arange(1, device=dev), motion.clip_start.clone())

    ref_quat = vec("anchor_quat_w_init")
    ref_pos = vec("anchor_pos_w_init") if ref_pos_lin_vel else None
    a_prev = np.zeros(robot.num_joints, dtype=np.float32)
    hist, ret, obs_err = None, 0.0, 0.0
    out_names = [x.name for x in sess.get_outputs()]
    while not bool(env.done_eval.all()):
        sim_o = env.observe()[0].cpu().numpy()
        if robot.sensing.stateful:
            o = sim_o
        else:
            p, R, v, w, q, qd = (x[0].cpu().numpy() for x in env.state())
            o = assemble_obs(p, R, v, w, q, qd, q0, a_prev, ref_quat, ref_pos)
            obs_err = max(obs_err, float(np.abs(o - sim_o).max()))
        hist = np.repeat(o[None], H, 0) if hist is None else np.concatenate((hist[1:], o[None]))
        out = dict(zip(out_names, sess.run(None, {"obs_history": hist[None],
                                                  "time_step": np.array([[float(env.f.item())]], dtype=np.float32)})))
        act = out["actions"][0]
        alive = not bool(env.done_eval.item())
        r = env.step(torch.from_numpy(act).to(dev).unsqueeze(0))["r"].item()
        ret += r if alive else 0.0
        env.f = torch.minimum(env.f, motion.clip_end - 1)
        a_prev, ref_quat = act, out["next_anchor_quat_w"][0]
        if ref_pos_lin_vel:
            ref_pos = out["next_anchor_pos_w"][0]
    norm = ret / ((motion.clip_len[0].item() - 1) * MAX_STEP_REWARD)
    print(f"{meta['motion']}: norm return {norm:.4f}, failed {bool(env.failed_eval.item())}"
          + ("" if robot.sensing.stateful else f", max |obs - simulator obs| {obs_err:.2e}"))  # fmt: skip


if __name__ == "__main__":
    main()
