"""Export a policy checkpoint to ONNX with one reference motion baked in (BeyondMimic-style deployment layout).

The motion goes through the training preprocessing (50 Hz, finite-difference velocities, goal features of the next K
frames), from either one CSV file (``--motion``) or one clip of a packed BONES-SEED library (``--bones_lib --clip``).

Inputs:  obs_history (1, H, O)  raw observations, oldest first, layout of blinkmimic2.mdp.MDP.obs:
                                q - q0, qd, root angular velocity (root frame), projected gravity,
                                previous action, reference-relative root orientation (6D), plus (when trained
                                with --obs_ref_pos_lin_vel) relative reference root position (3) and root
                                linear velocity in root frame (3).
         time_step   (1, 1)     reference frame at 50 Hz from the start of the motion (float)
Outputs: actions (1, J)         joint targets are q0 + action_scale * actions
         joint_pos, joint_vel (1, J), body_pos_w, body_quat_w (wxyz), body_lin_vel_w, body_ang_vel_w
                                (1, B, .): the reference at time_step (tracked bodies, body 0 = root)
         next_anchor_quat_w (1, 4)  root orientation at time_step + 1: the reference the next
                                observation's relative orientation is taken against
         next_anchor_pos_w  (1, 3)  (only when trained with --obs_ref_pos_lin_vel) root position at time_step + 1
PD gains, default pose, action scale and the observation layout are in the ONNX metadata.

Usage:
    python tools/export_onnx.py --ckpt logs/<run>/ckpt_003500.pt \
        --motion data/lafan1_g1/dance1_subject2.csv --out logs/<run>/dance1_subject2.onnx
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile

import torch
from torch import nn

import blinkmimic2.networks as networks
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import mdp_kwargs, obs_dim
from blinkmimic2.motion import CONTROL_DT, MotionLib
from blinkmimic2.networks import Policy, policy_kwargs
from blinkmimic2.robot import RobotSpec, get_robot
from blinkmimic2.rotations import mat_to_quat

BASE_OUTPUTS = [
    "actions",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "next_anchor_quat_w",
]


class PolicyWithMotion(nn.Module):
    def __init__(self, pi: Policy, motion: MotionLib, K: int, *, include_anchor_pos: bool = False):
        super().__init__()
        self.pi = pi
        self.include_anchor_pos = include_anchor_pos
        f = torch.arange(motion.num_frames, device=motion.clip_start.device)
        bp, bR, bv, bw = motion.ref_bodies(f)
        self.register_buffer("goal", motion.goal(f, K))
        self.register_buffer("q", motion.q[f])
        self.register_buffer("qd", motion.qd[f])
        self.register_buffer("body_p", bp)
        self.register_buffer("body_quat", mat_to_quat(bR))
        self.register_buffer("body_v", bv)
        self.register_buffer("body_w", bw)
        self.last = motion.num_frames - 1

    def forward(self, obs_history: torch.Tensor, time_step: torch.Tensor):
        f = time_step.round().long().clamp(0, self.last).reshape(-1)
        f1 = (f + 1).clamp(max=self.last)
        a = self.pi(obs_history, self.goal[f])
        out = (a, self.q[f], self.qd[f], self.body_p[f], self.body_quat[f], self.body_v[f], self.body_w[f], self.body_quat[f1, 0])
        if self.include_anchor_pos:
            return out + (self.body_p[f1, 0],)
        return out


def pd_gains(robot: RobotSpec) -> tuple[list[float], list[float]]:
    acts = robot.robot_cfg().articulation.actuators
    kp, kd = [], []
    for n in robot.joint_names:
        act = next(a for a in acts if any(re.fullmatch(p, n) for p in a.target_names_expr))
        kp.append(float(act.stiffness))
        kd.append(float(act.damping))
    return kp, kd


def load_single_motion(robot: RobotSpec, kin: Kinematics, dev: str, motion_path: str | None = None,
                       bones_lib: str | None = None, clip: str | None = None) -> tuple[MotionLib, str]:
    """Load one motion clip from a CSV file or from a packed BONES-SEED library."""
    if motion_path:
        motion = MotionLib([motion_path], kin, dev, robot.load_motion)
        return motion, os.path.splitext(os.path.basename(motion_path))[0]
    assert bones_lib and clip, "provide either --motion <file> or both --bones_lib <npz> and --clip <name>"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(clip + "\n")
        list_path = tf.name
    try:
        motion = MotionLib.from_bones(bones_lib, list_path, kin, dev)
    finally:
        os.unlink(list_path)
    return motion, clip


def build_metadata(robot: RobotSpec, model: PolicyWithMotion, ck: dict, ckpt_path: str, motion_name: str,
                   ref_pos_lin_vel: bool) -> dict[str, str]:
    kp, kd = pd_gains(robot)
    fmt = lambda xs: ",".join(f"{float(x):.6g}" for x in xs)  # noqa: E731
    obs_names = "joint_pos,joint_vel,base_ang_vel,projected_gravity,actions,motion_anchor_ori_b"
    if ref_pos_lin_vel:
        obs_names += ",motion_anchor_pos_b,base_lin_vel"
    meta = {
        "robot": robot.name,
        "run_path": os.path.abspath(ckpt_path),
        "motion": motion_name,
        "motion_num_frames": str(model.last + 1),
        "joint_names": ",".join(robot.joint_names),
        "joint_stiffness": fmt(kp),
        "joint_damping": fmt(kd),
        "default_joint_pos": fmt(robot.default_joint_pos_list()),
        "action_scale": fmt(robot.action_scale_list()),
        "command_names": "motion",
        "observation_names": obs_names,
        "obs_ref_pos_lin_vel": "true" if ref_pos_lin_vel else "false",
        "observation_history": str(ck["args"]["hist"]),
        "goal_frames": str(ck["args"]["goal_frames"]),
        "control_dt": str(CONTROL_DT),
        "anchor_body_name": robot.tracked_bodies[0],
        "body_names": ",".join(robot.tracked_bodies),
        "anchor_quat_w_init": fmt(model.body_quat[0, 0]),
    }
    if ref_pos_lin_vel:
        meta["anchor_pos_w_init"] = fmt(model.body_p[0, 0])
    return meta


def export_policy_onnx(ckpt_path: str, out_path: str, *, robot_name: str | None = None,
                       motion_path: str | None = None, bones_lib: str | None = None, clip: str | None = None,
                       motion_obj: MotionLib | None = None, motion_name: str | None = None,
                       verify: bool = True) -> dict[str, str]:
    import onnx

    dev = "cpu"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    a_ = ck["args"]
    robot = get_robot(robot_name or a_.get("robot", "mjlab_g1"))
    K, Hh = int(a_["goal_frames"]), int(a_["hist"])
    ref_pos_lin_vel = mdp_kwargs(a_)["ref_pos_lin_vel"]
    if motion_obj is not None:
        motion, m_name = motion_obj, motion_name or motion_obj.names[0]
    else:
        motion, m_name = load_single_motion(robot, Kinematics(robot, dev), dev, motion_path, bones_lib, clip)

    prev_amp = networks.AMP_DTYPE
    networks.AMP_DTYPE = None  # fp32 ONNX graph (training ran MLPs under bf16 autocast)
    try:
        widths = lambda key: tuple(int(x) for x in a_.get(key, "2048,1024,512,256").split(","))  # noqa: E731
        od = obs_dim(robot.num_joints, ref_pos_lin_vel)
        pi = Policy(od, motion.goal_dim(K), robot.num_joints, hist=Hh, enc_hidden=widths("enc_hidden"),
                    dec_hidden=widths("dec_hidden"), **policy_kwargs(a_, robot))  # fmt: skip
        pi.load_state_dict(ck["pi"])
        model = PolicyWithMotion(pi, motion, K, include_anchor_pos=ref_pos_lin_vel).eval()

        obs = torch.zeros(1, Hh, od)
        t = torch.zeros(1, 1)
        outputs = BASE_OUTPUTS + (["next_anchor_pos_w"] if ref_pos_lin_vel else [])
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        torch.onnx.export(model, (obs, t), out_path, input_names=["obs_history", "time_step"],
                          output_names=outputs, opset_version=18, dynamo=False)  # fmt: skip

        meta = build_metadata(robot, model, ck, ckpt_path, m_name, ref_pos_lin_vel)
        m = onnx.load(out_path)
        for k, v in meta.items():
            m.metadata_props.add(key=k, value=v)
        onnx.save(m, out_path)
        print(f"wrote {out_path}: it {ck['iteration']}, robot {robot.name}, motion {meta['motion']} "
              f"({motion.num_frames} frames, {(motion.num_frames - 1) * CONTROL_DT:.1f} s), "
              f"obs_history (1, {Hh}, {od}), ref_pos_lin_vel={ref_pos_lin_vel}")

        if verify:
            try:
                import onnxruntime as ort
            except ImportError:
                print("onnxruntime not installed: skipped the ONNX vs torch check")
                return meta
            sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
            err = 0.0
            with torch.no_grad():
                for f in torch.randint(0, motion.num_frames, (64,)).tolist():
                    o = pi.obs_norm.mean + pi.obs_norm.std() * torch.randn(1, Hh, od)
                    t_in = torch.tensor([[float(f)]])
                    ref = model(o, t_in)
                    out = sess.run(None, {"obs_history": o.numpy(), "time_step": t_in.numpy()})
                    err = max(err, max((torch.from_numpy(x) - r).abs().max().item() for x, r in zip(out, ref)))
            print(f"ONNX vs torch (fp32), 64 random frames: max abs diff {err:.2e}")
        return meta
    finally:
        networks.AMP_DTYPE = prev_amp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", type=str, default=None, help="robot package (default: checkpoint's args['robot'])")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--motion", type=str, default=None, help="one motion file in the robot's format")
    ap.add_argument("--bones_lib", type=str, default=None, help="packed BONES-SEED .npz library (with --clip)")
    ap.add_argument("--clip", type=str, default=None, help="clip name inside --bones_lib")
    ap.add_argument("--out", type=str, required=True)
    a = ap.parse_args()
    if bool(a.motion) == bool(a.bones_lib):
        ap.error("provide either --motion <file> or --bones_lib <npz> --clip <name>")
    if a.bones_lib and not a.clip:
        ap.error("--bones_lib requires --clip <name>")
    export_policy_onnx(a.ckpt, a.out, robot_name=a.robot, motion_path=a.motion, bones_lib=a.bones_lib, clip=a.clip)


if __name__ == "__main__":
    main()
