"""BlinkMimic 2 training: SuperMimic's learner (collect -> fit world model -> BPTT policy + critic update) with exams,
frontier practice, a deployment stream and a step size planned for the budget. The defaults are the released recipe."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The defaults are the BlinkMimic 2 recipe (scripts/presets.sh: PRESET[main]); PRESET[baseline] turns the late-phase rules off.
FINAL_PHASE = ("0:exam_frac=0,front_share=0,fail_penalty=0,reset_aprev_ref=0,lr_decay_iters=250000,lr_end=0.03,wstream_frac=0;"
               "2000:exam_frac=0.5,front_share=1,fail_penalty=3,reset_aprev_ref=1,lr_decay_iters=5757,lr_end=0.3;"
               "3000:exam_frac=0.5,lr_decay_iters=6200,wstream_frac=0.25,critic_epochs=1;"
               "4500:exam_frac=0.9")
D = os.path.join(REPO, "data", "bones_seed")
parser = argparse.ArgumentParser()
# ---- run ----
parser.add_argument("--iterations", type=int, default=6500)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--ckpt_every", type=int, default=500, help="deployed (averaged) policy checkpoints")
parser.add_argument("--ckpt_minutes", type=float, default=0.0,
                    help="also write a deployed-policy checkpoint every this many minutes of cumulative training wall-clock; 0 = off")
parser.add_argument("--log_every", type=int, default=100)
parser.add_argument("--resume", type=str, default=None, help="resume training from a full checkpoint (last.pt)")
parser.add_argument("--max_hours", type=float, default=None,
                    help="stop cleanly after this many hours of cumulative training wall-clock and write last.pt")
parser.add_argument("--bones_lib", type=str, default=os.path.join(D, "lib_all.npz"), help="packed library (tools/prepare_bones.py)")
parser.add_argument("--bones_list", type=str, default=os.path.join(D, "keep.txt"), help="clip names to train on, one per line")
parser.add_argument("--motion_dir", type=os.path.abspath, default=None,
                    help="folder of the robot's motion files, trained on with an empty --bones_list (--bones_list=); "
                         "default: the robot's own motion folder")
parser.add_argument("--motion_store", type=str, default="fp32", choices=["full", "fp32", "fp16"],
                    help="full: every per-frame quantity precomputed; fp32 / fp16: root pose and joints only, the rest computed when indexed")
parser.add_argument("--robot", type=str, default="mjlab_g1", help="robot package under blinkmimic2/ (mjlab_g1: the G1 as mjlab ships it)")
parser.add_argument("--push_interval_s", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="random root velocity pushes during training: seconds between two pushes of a robot, drawn "
                         "uniformly in [LO, HI]; with --push_velocity (default: no pushes)")
parser.add_argument("--push_velocity", type=float, nargs=6, default=None, metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                    help="half-ranges of a push's uniform change of the world-frame root velocity: linear x, y, z (m/s), "
                         "angular about x, y, z (rad/s); with --push_interval_s")
parser.add_argument("--joint_offset", type=str, nargs="+", default=None, metavar="PATTERN=HALF",
                    help="half-range (rad) of the per-episode default joint position offset of the joints whose names match "
                         "the regular expression PATTERN; a joint takes the last pattern it matches, and every joint must "
                         "match one ('.*=0' gives no offset) (default: the robot's ranges, 0.01 on every joint of the G1)")
parser.add_argument("--termination", type=str, default="root", choices=["root", "torso_and_end_effectors"],
                    help="what ends an episode before its time limit. root: the root's (pelvis) height differs from the "
                         "reference's by more than 0.25 m, or the z component of its projected gravity by more than 0.8. "
                         "torso_and_end_effectors (as BeyondMimic's released code): the height of the torso link, of an "
                         "ankle roll link or of a wrist yaw link differs from the reference's by more than 0.25 m, or the z "
                         "component of the torso link's projected gravity by more than 0.8. The same errors give the soft "
                         "termination of imagined rollouts and the danger ratio of exams; tools/evaluate.py, "
                         "tools/record_clips.py and tools/rollouts.py apply the root's")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
# ---- systems ----
parser.add_argument("--batch_goal_enc", action=argparse.BooleanOptionalAction, default=False,
                    help="encode all H x B imagined goals in one batch before the rollout instead of step by step")
parser.add_argument("--static_compile", action=argparse.BooleanOptionalAction, default=False,
                    help="specialize every torch.compile on static shapes (dynamic=False)")
parser.add_argument("--overlap_wm", action=argparse.BooleanOptionalAction, default=False,
                    help="run world-model updates on a side CUDA stream concurrently with the policy update "
                         "(imagination and the deployment stream use a copy of the world model from iteration start)")
parser.add_argument("--overlap_critic", action=argparse.BooleanOptionalAction, default=False,
                    help="run critic updates on a side CUDA stream concurrently with the next policy update "
                         "(bootstrapping uses a copy of the critic one update round older)")
parser.add_argument("--overlap_collect", action=argparse.BooleanOptionalAction, default=False,
                    help="run the captured collection step on a side CUDA stream with a policy snapshot, overlapping "
                         "the updates; its transitions and normalizers enter at the next iteration")
parser.add_argument("--abort_nonfinite", action=argparse.BooleanOptionalAction, default=True,
                    help="abort training with exit code 3 when a logged world-model or policy loss is not finite")
# ---- learner (SuperMimic with the BlinkMimic changes) ----
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=1000, help="replay buffer length (simulator steps)")
parser.add_argument("--warmup_steps", type=int, default=64, help="simulator steps before the first update")
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32, help="imagined steps H")
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8, help="world-model training window (steps)")
parser.add_argument("--wm_batches", type=int, default=5, help="world-model updates per iteration")
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--wm_hidden", type=str, default="1024,1024,1024", help="world-model MLP widths")
parser.add_argument("--wm_mirror", type=float, default=0.5, help="share of each world-model batch replaced by its left-right mirror")
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--pi_batch", type=int, default=2048, help="imagined rollouts per policy update")
parser.add_argument("--pi_ref_skip", action=argparse.BooleanOptionalAction, default=True,
                    help="actions on top of the reference pose, a = (q_ref - q0) / alpha + network output")
parser.add_argument("--obs_ref_pos_lin_vel", action=argparse.BooleanOptionalAction, default=False,
                    help="the policy also observes, after its other terms, the reference root's position relative to the "
                         "root and the root's linear velocity, both in the root's frame (uniform noise 0.25 m and 0.5 m/s, "
                         "SensingCfg.noise_ref_pos and noise_lin_vel); tools/evaluate.py, tools/record_clips.py and "
                         "tools/rollouts.py read it from the run")
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--pi_lr_mult", type=float, default=1.6, help="policy learning rate = --lr x this")
parser.add_argument("--lr_decay_iters", type=int, default=250_000, help="the cosine reaches its floor here (also a --phase key)")
parser.add_argument("--lr_end", type=float, default=0.03, help="floor of the cosine, x --lr (also a --phase key)")
parser.add_argument("--pi_beta1", type=float, default=0.9)
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip")
parser.add_argument("--pi_ema", type=float, default=0.995, help="EMA of the policy weights; checkpoints store the average")
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--critic_epochs", type=int, default=5, help="also a --phase key")
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--contact_reward", type=float, default=0.25, help="contact-matching term in imagination (evaluation reward unchanged)")
parser.add_argument("--fail_reset", type=float, default=0.3, help="share of practice resets one bin before recent failure points")
# ---- schedule ----
parser.add_argument("--phase", type=str, default=FINAL_PHASE,
                    help="'IT:key=v,...;IT:key=v' sets, from iteration IT on, the keys exam_frac, front_share, fail_penalty, "
                         "start_prac_frac, reset_aprev_ref (0/1), lr_decay_iters, lr_end, wstream_frac, critic_epochs, wm_batches "
                         "(each entry keeps the earlier ones' values). The flags give the capacity: --exam_frac is the largest "
                         "exam share, --fail_penalty / --front_share > 0 and --reset_aprev_ref switch those paths on")
parser.add_argument("--phase_refill", action=argparse.BooleanOptionalAction, default=True,
                    help="when the exam worlds change, collect a full buffer before the updates resume")
parser.add_argument("--share_ramp", type=str, default="0.5,0.9,50,0.1",
                    help="'lo,hi,n0,step': after each pre-exam, exam share = hi - (hi - lo) min(1, n1 / n0) on the step grid, "
                         "n1 = clips the pre-exam predicts to fail; '' = off")
# ---- exams and frontier practice ----
parser.add_argument("--exam_frac", type=float, default=0.9,
                    help="largest share of the simulated robots that play whole clips from their first frame with the EMA "
                         "policy (exams); 0 = off")
parser.add_argument("--exam_mix", type=str, default="0.6,0.2",
                    help="'p,q': shares of the exam clips drawn by margin priority (p), by training failure rate (q) and "
                         "uniformly (rest); '' = uniform")
parser.add_argument("--exam_s0", type=float, default=0.15, help="--exam_mix: noise of one exam's danger ratio")
parser.add_argument("--exam_v", type=float, default=5e-5, help="--exam_mix: margin drift variance per iteration")
parser.add_argument("--exam_every", type=int, default=250, help="exam clip table refresh interval (iterations)")
parser.add_argument("--exam_pre_every", type=int, default=500,
                    help="pre-exams: every this many iterations every exam clip is played in the world model from its first "
                         "frame with the deployed policy; its max danger ratio is a second estimate of the clip's margin; 0 = off")
parser.add_argument("--exam_pre_steps", type=int, default=300, help="imagined steps of a pre-exam")
parser.add_argument("--exam_pre_s", type=float, default=0.2, help="noise of a pre-exam score as a margin estimate")
parser.add_argument("--exam_pre_near", type=float, default=0.3,
                    help="re-score only clips whose margin estimate is >= this, plus a rotating 1/--exam_pre_rot of the rest")
parser.add_argument("--exam_pre_rot", type=int, default=8)
parser.add_argument("--front_share", type=float, default=1.0,
                    help="share of practice resets sent to the frontier of clips that failed (their last --front_win frames "
                         "before the failure to the clip end); 0 = off")
parser.add_argument("--front_win", type=int, default=50)
parser.add_argument("--front_every", type=int, default=50, help="frontier refresh interval (iterations)")
parser.add_argument("--start_prac_frac", type=float, default=0.1,
                    help="share of imagination starts from practice transitions (the rest from exams); < 0 = uniform")
parser.add_argument("--fail_penalty", type=float, default=3.0, help="penalty x soft termination probability per imagined step")
parser.add_argument("--pen_horizon_only", action=argparse.BooleanOptionalAction, default=True,
                    help="the penalty acts inside the imagined horizon only (the critic learns the tracking reward)")
parser.add_argument("--reset_aprev_ref", action=argparse.BooleanOptionalAction, default=True,
                    help="a reset in the middle of a clip sets the previous action to the one that holds the reset pose")
# ---- deployment stream ----
parser.add_argument("--wstream_frac", type=float, default=0.25,
                    help="share of imagination starts taken from robots that run the EMA policy in the world model as the "
                         "evaluation does (first frame, no noise); also a --phase key")
parser.add_argument("--wstream_worlds", type=int, default=8192)
parser.add_argument("--wstream_steps", type=int, default=2, help="stream steps per iteration")
parser.add_argument("--wstream_burn", type=int, default=300, help="stream advances when it starts")
# ---- recovery training (RECOVERY.md): all of these options or none (absent from args.json without them) ----
parser.add_argument("--recovery_share", type=float, default=argparse.SUPPRESS,
                    help="share of the resets that are recovery starts")
parser.add_argument("--recovery_hidden_clips", type=str, nargs="+", default=argparse.SUPPRESS,
                    help="get-up clips that give the start rows and the hidden reference")
parser.add_argument("--recovery_command_excluded_clips", type=str, nargs="+", default=argparse.SUPPRESS,
                    help="clips that never give a command row (every hidden clip among them)")
parser.add_argument("--recovery_low_pelvis", type=float, nargs=2, default=argparse.SUPPRESS, metavar=("HEIGHT", "UPZ"),
                    help="a row is low where its pelvis is below HEIGHT m or the world z of its pelvis up axis below UPZ")
parser.add_argument("--recovery_rows", type=int, nargs=3, default=argparse.SUPPRESS,
                    metavar=("UPRIGHT_RUN", "LONGEST_SPAN", "COMMAND_UPRIGHT"),
                    help="upright rows that end a get-up; most rows from a start row to its get-up end; upright rows "
                         "ahead of a command row")
parser.add_argument("--recovery_reward_scale", type=float, default=argparse.SUPPRESS,
                    help="factor on the six tracking terms while recovering")
parser.add_argument("--recovery_seconds", type=float, nargs=2, default=argparse.SUPPRESS, metavar=("STOP", "BLEND"),
                    help="consecutive seconds of target error that stop a recovery episode; seconds of the blend back to "
                         "the command")
args = parser.parse_args()
if args.motion_dir and args.bones_list:
    parser.error("--motion_dir is read only with an empty --bones_list (--bones_list=)")
if args.max_hours is not None and not (0 < args.max_hours < math.inf):
    parser.error("--max_hours must be finite and > 0")
if not (0 <= args.ckpt_minutes < math.inf):
    parser.error("--ckpt_minutes must be finite and >= 0")
if args.resume is not None and not os.path.isfile(args.resume):
    parser.error(f"--resume: checkpoint not found: {args.resume}")
if (args.push_interval_s is None) != (args.push_velocity is None):
    parser.error("give --push_interval_s and --push_velocity together")
if args.push_interval_s is not None and not 0 < args.push_interval_s[0] <= args.push_interval_s[1] < math.inf:
    parser.error("--push_interval_s LO HI needs 0 < LO <= HI < inf")
if args.push_velocity is not None and not all(0 <= h < math.inf for h in args.push_velocity):
    parser.error("--push_velocity: the half-ranges must be finite and not negative")
JOINT_OFFSET = None  # --joint_offset: pattern -> half-range, in the order given
if args.joint_offset is not None:
    JOINT_OFFSET = {}
    for item in args.joint_offset:
        pat, _, half = item.rpartition("=")
        try:
            re.compile(pat)
            ok = bool(pat) and pat not in JOINT_OFFSET and 0 <= float(half) < math.inf
        except (re.error, ValueError):
            ok = False
        if not ok:
            parser.error(f"--joint_offset {item}: needs PATTERN=HALF, a regular expression not given before and a "
                         "half-range >= 0 (rad)")
        JOINT_OFFSET[pat] = float(half)

import torch
import torch.nn as nn


from blinkmimic2.buffer import ReplayBuffer
from blinkmimic2.dr import XiLayout
from blinkmimic2.env import PHYSICS_DT, TrackingSim, make_sim
from blinkmimic2.kinematics import Kinematics
from blinkmimic2.mdp import MAX_STEP_REWARD, MDP, RewardCfg, body_termination, inv_dim, unflatten_state
from blinkmimic2.motion import CONTROL_DT, MotionLib
import blinkmimic2.networks as networks
import blinkmimic2.rotations as rotations
from blinkmimic2.networks import Critic, Policy, WorldModel, policy_kwargs
from blinkmimic2.mirror import Mirror
from blinkmimic2.objective import actor_objective
from blinkmimic2.mdp import flatten_state, mdp_kwargs
from blinkmimic2.robot import get_robot
from blinkmimic2.sensing import ObsPipeline
from blinkmimic2 import recovery
from blinkmimic2 import resume as resume_util

try:
    REC_SETTINGS = recovery.settings_from_args(args)
except ValueError as e:
    parser.error(str(e))
if REC_SETTINGS is not None:  # options that read the command row as if the body followed it (RECOVERY.md)
    _refused = {"--exam_frac != 0": args.exam_frac != 0, "--front_share != 0": args.front_share != 0,
                "--fail_penalty != 0": args.fail_penalty != 0, "--wstream_frac != 0": args.wstream_frac != 0,
                "--start_prac_frac >= 0": args.start_prac_frac >= 0,
                "a non-empty --phase": any(e.strip() for e in args.phase.split(";")), "--pi_ref_skip": args.pi_ref_skip,
                "--reset_aprev_ref": args.reset_aprev_ref}
    if any(_refused.values()):
        parser.error("the recovery options are refused with " + ", ".join(k for k, on in _refused.items() if on)
                     + ": each reads the command row as if the body followed it (RECOVERY.md, Host configuration)")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
robot = get_robot(args.robot)
if JOINT_OFFSET is not None:
    for pat in JOINT_OFFSET:
        if not any(re.fullmatch(pat, n) for n in robot.joint_names):
            parser.error(f"--joint_offset: {pat} matches no joint of {args.robot}")
    unmatched = [n for n in robot.joint_names if not any(re.fullmatch(pat, n) for pat in JOINT_OFFSET)]
    if unmatched:
        parser.error(f"--joint_offset: the joints {unmatched} match no pattern (give '.*=0' first for no offset)")
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, joint_offset=JOINT_OFFSET))
if args.push_interval_s is not None:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, push_interval_s=tuple(args.push_interval_s),
                                                              push_velocity=tuple(args.push_velocity)))  # fmt: skip
REWARD_CFG = RewardCfg()
if args.termination == "torso_and_end_effectors":
    try:
        REWARD_CFG = body_termination(REWARD_CFG, robot.tracked_bodies)
    except ValueError as e:
        parser.error(f"--termination torso_and_end_effectors: {e} by {args.robot}")
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

J = robot.num_joints
kin = Kinematics(robot, dev)
motion = MotionLib.load(robot, kin, dev, args.motion_dir, args.bones_list, args.bones_lib, args.motion_store)
print(f"motion library: {motion.merge_tail_bins()} clip-end bins merged, {motion.num_bins} bins", flush=True)
REC = None  # recovery training: the setting and the row tables of the library
if REC_SETTINGS is not None:
    REC = recovery.build(motion, REC_SETTINGS)
    json.dump({"settings": vars(REC_SETTINGS), "control_dt": CONTROL_DT, "counts": REC.counts},
              open(os.path.join(args.log_dir, "recovery.json"), "w"), indent=2)
    print(f"recovery rows: {REC.counts}", flush=True)
layout = XiLayout(robot, dev)
normalize_xi = layout.normalize
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, REWARD_CFG,
          **mdp_kwargs(vars(args)))
pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = motion.goal_dim(K)
CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
networks.RunningNorm.no_sync = True
rotations.ELEMENTWISE = True

wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay, hidden=widths(args.wm_hidden),
                contact_modes=False, structured=True, dt=CONTROL_DT).to(dev)  # fmt: skip
pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
            **policy_kwargs(vars(args), robot)).to(dev)
N_EX = int(round(args.exam_frac * args.num_envs))  # --exam_frac: envs N - N_EX .. N - 1 run exam episodes
PEN = args.fail_penalty
PH_TYPES = {"exam_frac": float, "front_share": float, "fail_penalty": float, "start_prac_frac": float,
            "reset_aprev_ref": lambda v: bool(int(v)), "lr_decay_iters": int, "lr_end": float, "wstream_frac": float, "critic_epochs": int, "wm_batches": int}
PHASES = sorted(((int(e.split(":")[0]), {k: PH_TYPES[k](v) for k, v in (kv.split("=") for kv in e.split(":")[1].split(",") if kv)})
                for e in args.phase.split(";") if e.strip()), key=lambda p: p[0])  # fmt: skip
PHASE = bool(PHASES)  # --phase; off: code path and random stream unchanged
PH_ITS = {p[0] for p in PHASES}
if PHASE:
    PEN = torch.full((), args.fail_penalty, device=dev)


PH_BASE = {k: getattr(args, k) for k in PH_TYPES}  # flag values (phase_apply changes some args fields later)
RAMP = tuple(float(x) for x in args.share_ramp.split(",")) if args.share_ramp else None  # --share_ramp (lo, hi, n0, step)
RAMP_OV = {}  # --share_ramp: the exam_frac it set last (applied over the --phase entries while exams run)


def phase_at(it: int) -> dict:
    """--phase: the settings in force at iteration it (flag values, then every entry with IT <= it in order)."""
    cur = dict(PH_BASE)
    for p_it, ov in PHASES:
        if p_it <= it:
            cur.update(ov)
    if RAMP_OV and cur["exam_frac"] > 0:
        cur.update(RAMP_OV)
    return cur


if PHASE:
    _all = [phase_at(p[0]) for p in PHASES]
    assert N_EX > 0, "--phase: needs --exam_frac > 0"
    assert all(round(c["exam_frac"] * args.num_envs) <= N_EX for c in _all), "--phase: exam_frac above the --exam_frac capacity"
    assert args.start_prac_frac >= 0
    assert args.fail_penalty > 0 or all(c["fail_penalty"] == 0 for c in _all), "--phase fail_penalty > 0 needs --fail_penalty > 0"
    assert args.front_share > 0 or all(c["front_share"] == 0 for c in _all), "--phase front_share > 0 needs --front_share > 0"
    assert args.reset_aprev_ref or not any(c["reset_aprev_ref"] for c in _all), "--phase reset_aprev_ref needs --reset_aprev_ref"
    assert all(c["wstream_frac"] in (0.0, args.wstream_frac) for c in _all), "--phase wstream_frac: 0 or the --wstream_frac value"
assert N_EX == 0 or (args.pi_ema > 0 and not pipe.stateful), "--exam_frac: needs --pi_ema; not with stateful sensing"
assert not args.front_share or (N_EX > 0), \
    "--front_share needs --exam_frac"
critic = Critic(CRITIC_IN).to(dev)
VMAX = (MAX_STEP_REWARD + max(args.contact_reward, 0.0) * 2 * CONTROL_DT) / (1 - args.gamma)  # bound on the critic value (largest per-step reward over 1 - gamma)
if REC is not None:  # the tracking part of the step reward is scaled by up to the recovery reward scale
    VMAX = recovery.value_bound(args.gamma, args.contact_reward, REC.settings.reward_scale)
VCL_CRIT = torch.zeros(3, device=dev)  # summed clamped fractions (GAE V, targets), count (written by critic_fit)
VCL_BOOT = torch.zeros((), device=dev)  # summed clamped fraction of actor bootstrap (written by policy_update)
if REC is not None:  # recovery log columns, summed on the device by the captured steps, read and zeroed at each log row
    SIM_COUNTS = torch.zeros(8, dtype=torch.long, device=dev)  # collect: see _collect_core
    IM_COUNTS = torch.zeros(3, dtype=torch.long, device=dev)  # imagined controls by the regime they start in
    IM_SURVIVAL = torch.zeros(2, device=dev)  # survival to the horizon summed over recovery starts, their count
    IM_TRACKING_TOTAL = [0]  # imagined tracking-regime controls since the start of the run
print(f"critic value bound V_max = {VMAX:.4g}", flush=True)
GRAPH = True
assert not pipe.stateful, "CUDA graphs: not with stateful sensing"
fused = ({"fused": True})
# CUDA graphs: the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the
# captured optimizer steps follow the schedule
adam_kw = lambda: ({"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=dev)})  # noqa: E731
from blinkmimic2.optim import MuonAdam
opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=True, capturable=GRAPH)
opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=args.lr, betas=(args.pi_beta1, 0.95), fused=True, capturable=GRAPH)
NONFINITE = torch.zeros((), dtype=torch.long, device=dev)  # skipped non-finite policy updates
pi_avg = torch.optim.swa_utils.AveragedModel(pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                             use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
opt_v = torch.optim.Adam(critic.parameters(), **adam_kw())

start_it, wall_offset, sim_steps = 0, 0.0, 0
RESUME_CTRL = None
if args.resume:
    _ck = torch.load(args.resume, map_location=dev, weights_only=False)
    try:
        resume_util.validate_resume_checkpoint(_ck, args, args.resume)
    except ValueError as e:
        parser.error(str(e))
    start_it, wall_offset, sim_steps, RESUME_CTRL = resume_util.restore_training_state(
        _ck, wm, pi, critic, pi_avg, opt_wm, opt_pi, opt_v, NONFINITE
    )
    if REC is not None:
        resume_util.restore_recovery_ctrl(RESUME_CTRL, IM_TRACKING_TOTAL)
    print(f"--resume {args.resume}: iteration {start_it}, wall {wall_offset / 3600:.3f} h, sim_steps {sim_steps}"
          + ("" if RESUME_CTRL is not None else " (no ctrl state: reset stats restart)"), flush=True)
    del _ck


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip


def _wm_rollout(s, a, a_prev, xi):
    S = unflatten_state(s[:, 0])
    preds, logits = [], []
    for j in range(args.wm_window):
        S, c = wm.step_c(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
        preds.append(S)
        logits.append(c)
    S_hat = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))  # (B, k, ...)
    return S_hat, torch.stack(logits, 1) if wm.contact_modes else None


FEET = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name in ("g1", "mjlab_g1") else []
FOOT_CONTACT_Z = 0.045  # ankle-roll link origin below this height: the foot is on the ground (flat foot ~0.035 m)
mdp.feet = FEET
assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
motion.set_ref_contact(FEET)


def _contact_bce(logits, S1):
    """BCE of the predicted next-step foot contact against the logged next state: (B, k)."""
    B, k = S1[0].shape[:2]
    bp = kin.forward(*(x.flatten(0, 1) for x in S1))[0]
    on_ground = (bp[:, FEET, 2] < FOOT_CONTACT_Z).float().view(B, k, 2)
    return nn.functional.binary_cross_entropy_with_logits(logits, on_ground, reduction="none").sum(-1)


def _wm_err(S_hat, logits, s1, mask, weight=None):
    std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
    S1 = unflatten_state(s1)
    e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    loss = e
    if logits is not None:
        loss = loss + 0.0 * _contact_bce(logits, S1)
    if weight is not None:
        loss = loss * weight.unsqueeze(-1)
    return (loss * mask).sum() / s1.shape[0], e[:, -1]


CLIP_STATS = []


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g):
    a = pi(o_hist, g)
    S1 = wm_imag.step(S, a, a_prev, xi_n)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, motion.goal(f1, K)


def _imag_step_z(S, o_hist, a_prev, f, xi, xi_n, g, z, g1):
    """``_imag_step`` with the motion latent z = encode(g) and the next goal g1 computed beforehand."""
    a = pi(o_hist, g, z)
    S1 = wm_imag.step(S, a, a_prev, xi_n)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, g1


def _imag_step_sensed(S, o_hist, a_prev, f, xi, xi_n, g, st):
    """Imagination step with the robot's stateful signal chain (filters, delay) at the control rate."""
    a = pi(o_hist, g)
    S1 = wm_imag.step(S, a, a_prev, xi_n)
    f1 = f + 1
    gyro, accel = pipe.imu_from_states(S, S1, CONTROL_DT) if robot.sensing.imu is not None else (None, None)
    st = pipe.filter_update(st, S1[5], gyro, accel, xi, CONTROL_DT, noise=True, ctrl_rate=True)
    o1, st = pipe.observe(st, pipe.raw_obs(st, S1, a, xi, f1), noise=True, delay=True)
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, motion.goal(f1, K), st


def _reward_term(S, f, a, a_prev):
    return mdp.reward(S, f, a, a_prev, w_contact=args.contact_reward), mdp.soft_termination(S, f, scale=1.0)


def _reward_term_recovery(S, f, a, a_prev, row, scale, recovering, offset, stop):
    """_reward_term with recovery: the reward at the target rows ``row`` with the regime's scale, root term and offset
    (recovery.advance); a control that starts recovering ends only by its stop flag (no gradient)."""
    return (mdp.reward(S, row, a, a_prev, w_contact=args.contact_reward, recovery=(scale, recovering, offset)),
            recovery.termination(recovering, stop, mdp.soft_termination(S, f, scale=1.0)))


def _gae_targets(V, rews, dones):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(HZ - 1, -1, -1):
        R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
        targets.append(R)
    return torch.stack(targets[::-1])


def _critic_loss(X, Y):
    return ((critic(X) - Y) ** 2).mean()


def _wm_norm_data(S0, S1, a, a_prev, xi):
    return wm.inputs(S0, a, a_prev, normalize_xi(xi)), wm.targets(S0, S1), WorldModel.increments(S0, S1)


def _critic_input(S, f, xi_n, g, root_offset=None):
    return torch.cat((mdp.critic_features(S, f, xi_n, root_offset), g), -1)


if args.static_compile:  # every torch.compile below specializes on static shapes
    torch.compile = functools.partial(torch.compile, dynamic=False)
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
if args.overlap_wm:
    wm_imag = copy.deepcopy(wm)  # imagination and deployment stream read this snapshot (synced at iteration start)
    for _p in wm_imag.parameters():
        _p.requires_grad_(False)
    WM_SYNC = (list(wm_imag.parameters()) + list(wm_imag.buffers()),
               [t.detach() for t in list(wm.parameters()) + list(wm.buffers())])
    WM_SIDE = torch.cuda.Stream()
else:
    wm_imag = wm
OCRIT = args.overlap_critic
if OCRIT:
    critic_imag = copy.deepcopy(critic)  # policy bootstrap reads this snapshot (synced before each critic update)
    for _p in critic_imag.parameters():
        _p.requires_grad_(False)
    CRIT_SYNC = (list(critic_imag.parameters()) + list(critic_imag.buffers()),
                 [t.detach() for t in list(critic.parameters()) + list(critic.buffers())])
    CRIT_SIDE = torch.cuda.Stream()
    # policy_update writes critic inputs to CB; snapshotted to CD before CRIT_SIDE reads them
    CB = {"X": torch.zeros(HZ + 1, args.pi_batch, CRITIC_IN, device=dev),
          "r": torch.zeros(HZ, args.pi_batch, device=dev),
          "d": torch.zeros(HZ, args.pi_batch, device=dev)}
    CD = {k: torch.zeros_like(v) for k, v in CB.items()}
else:
    critic_imag = critic
wm_rollout = torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
imag_step_z = torch.compile(_imag_step_z)
imag_step_sensed = torch.compile(_imag_step_sensed)
reward_term = torch.compile(_reward_term)
reward_term_recovery = torch.compile(_reward_term_recovery)
critic_input_c = torch.compile(_critic_input)
wm_norm_data_c = torch.compile(_wm_norm_data)
gae_targets_c = torch.compile(_gae_targets)
critic_loss_c = torch.compile(_critic_loss)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * args.lr_end
    t0 = 0
    if it < t0:
        return args.lr
    span = 0.97 if args.lr_end == 0.03 else 1.0 - args.lr_end  # literal kept: default bitwise unchanged
    return args.lr * (args.lr_end + span * 0.5 * (1 + math.cos(math.pi * (it - t0) / (args.lr_decay_iters - t0))))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
mirror = Mirror(robot, layout.slices, dev)


def _mirror_windows(w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out


def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    wt = None
    if mirror is not None:
        w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
    S_hat, logits = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
    loss, e_last = wm_err(S_hat, logits, w["s1"], w["mask"], wt)
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    opt_wm.step()
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


def sample_valid_starts(B: int, mix: bool = True, max_draws: int = 1000):
    """B starts with HZ frames left in their clip; rejection sampling of 2B candidates at a time, at most ``max_draws``
    rounds (an error, not a hang, if the proposal has (almost) no valid start; normally one round suffices)."""
    s, h = buffer.sample_starts(2 * B, Hh, 0.0, 0.5)
    f = s["f"]
    ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
    idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
    s, h = {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
    return dstart_mix(s, h) if mix else (s, h)


WS = args.wstream_frac > 0  # --wstream_frac: deployment stream
assert not WS or (args.exam_pre_every > 0), "--wstream_frac: needs --exam_pre_every (nominal context)"
WS_ON = torch.zeros((), dtype=torch.bool, device=dev)  # device-side switch of the mixing
WS_ACTIVE, WST = [False], {}  # host-side switch of the advance; the stream's fixed tensors


def ws_mix(s, h):
    """--wstream_frac: the last int(B * frac) starts are replaced by uniform draws of stream worlds (worlds with fewer than H
    frames left in their clip keep the buffer draw)."""
    k = int(len(s["f"]) * args.wstream_frac)
    j = (torch.rand(k, device=dev) * args.wstream_worlds).long().clamp(max=args.wstream_worlds - 1)
    f = WST["s"]["f"][j]
    ok = WS_ON & (f + HZ <= motion.clip_end[motion.clip_id[f]])
    for d, b in ((s, WST["s"]), (h, WST["h"])):
        for key in d:
            v = b[key][j]
            d[key][-k:] = torch.where(ok.view(-1, *([1] * (v.dim() - 1))), v, d[key][-k:])
    return s, h


def dstart_mix(s, h):
    """Imagination starts: the deployment stream replaces a random subset of the buffer draws."""
    if WS:
        s, h = ws_mix(s, h)
    return s, h


CLIP_FRAC = [torch.zeros(())]


OPT = {"batch_goal_enc": args.batch_goal_enc, "graph": GRAPH}  # code paths of the update


@torch.no_grad()
def ema_update():
    """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
    host-side counter n_averaged is advanced by the training loop."""
    avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
    live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
    assert all(t.is_floating_point() for t in avg)
    torch._foreach_lerp_(avg, live, 1 - args.pi_ema)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph pool."""

    def __init__(self, fn, ready, warmup: int = 3, own_stream: bool = False):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
        # own_stream: capture on a dedicated stream. Graphs captured on torch's shared default capture stream share its
        # cuBLAS workspace, so they must never replay concurrently (overlap_* replays graphs concurrently)
        self.cap_stream = torch.cuda.Stream() if own_stream else None

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = self.cap_stream if self.cap_stream is not None else torch.cuda.Stream()
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                out = self.fn()
            cur.wait_stream(side)
            for x in out:
                if torch.is_tensor(x):
                    x.record_stream(cur)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.cap_stream):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


def critic_fit(X, rews, dones):
    """GAE(lambda) targets over imagined transitions and critic regression epochs."""
    v_loss = torch.zeros((), device=dev)
    critic.norm.update(X)
    with torch.no_grad():
        Vx = critic(X)
        VCL_CRIT[0].add_((Vx > VMAX).float().mean())
        Vx = Vx.clamp(max=VMAX)
        targets = (gae_targets_c)(Vx, rews, dones)  # (H, B)
        VCL_CRIT[1].add_((targets > VMAX).float().mean())
        VCL_CRIT[2].add_(1.0)
        targets = targets.clamp(max=VMAX)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    n = Xf.shape[0]
    mb = n // args.critic_minibatches
    for _ in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            v_loss = (critic_loss_c)(Xf[idx], Yf[idx])
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_v.step()
    return v_loss


def critic_update():
    return (critic_fit(CD["X"], CD["r"], CD["d"]).detach(),)


def policy_update():
    BGE, GR = OPT["batch_goal_enc"], OPT["graph"]
    s, h = sample_valid_starts(args.pi_batch)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    if pipe.stateful:  # the observations the policy actually saw, and the sensing state after the last one
        o_hist, st = h["o"], pipe.unpack(s["obs_state"])
    else:
        with torch.no_grad():
            o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = mdp.add_noise(o_hist)
    if not args.overlap_wm:  # with --overlap_wm, wm_imag never needs gradients and wm trains concurrently
        set_requires_grad(wm, False)
    if not OCRIT:  # with --overlap_critic, critic_imag never needs gradients and critic trains concurrently
        set_requires_grad(critic, False)
    B = args.pi_batch
    S0 = S
    Ss, As, Aps, Fs, Gs = [], [], [], [], []
    if REC is not None:  # recovery: the regime of each imagined state, from the regime stored with the start
        Regs, Rows, Scales, Stops = [{k: s[k] for k in recovery.KEYS}], [], [], []
    if BGE and not pipe.stateful:
        # the goals of an imagined rollout depend only on the reference frames f, f+1, ..., f+H, so they and the motion
        # latents are computed once for the whole horizon: one large GEMM chain instead of H small ones (same gradient)
        fH = f.unsqueeze(0) + torch.arange(HZ + 1, device=dev, dtype=f.dtype).unsqueeze(-1)  # (H+1, B)
        G_all = motion.goal(fH.flatten(), K).view(HZ + 1, B, -1)
        Z_all = pi.encode(G_all[:HZ].flatten(0, 1)).view(HZ, B, -1)
        g0 = g = G_all[0]
    else:
        BGE = False
        g0 = g = motion.goal(f, K)
    for t in range(HZ):
        Aps.append(a_prev)
        if pipe.stateful:
            S, a_prev, o_hist, f, g, st = imag_step_sensed(S, o_hist, a_prev, f, xi, xi_n, g, st)
        elif BGE:
            S, a_prev, o_hist, f, g = imag_step_z(S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t], G_all[t + 1])
        else:
            S, a_prev, o_hist, f, g = imag_step(S, o_hist, a_prev, f, xi, xi_n, g)
        Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        if REC is not None:
            with torch.no_grad():
                reg, row, scale, stop, _ = recovery.advance(mdp, REC, S, f, Regs[-1])
            Regs.append(reg), Rows.append(row), Scales.append(scale), Stops.append(stop)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    f_all = flat(Fs)
    if REC is None:
        r, d = reward_term(S_all, f_all, flat(As), flat(Aps))
    else:  # each control's regime is that of the state it starts from; the offset is the reached state's
        r, d = reward_term_recovery(S_all, f_all, flat(As), flat(Aps), flat(Rows), flat(Scales),
                                    flat([R["recovering"] for R in Regs[:-1]]),
                                    flat([R["command_offset"] for R in Regs[1:]]), flat(Stops))
    r, d = r.view(HZ, B), d.view(HZ, B)
    r_log = r  # the tracking reward alone (log column imag_r)
    if args.fail_penalty > 0:
        r = r - PEN * d
    rews, dones = (r_log if args.pen_horizon_only else r).detach(), d.detach()

    if REC is None:
        v_boot = critic_imag(critic_input_c(S, f, xi_n, g))
    else:  # as critic_fit
        f_v = torch.where(Regs[-1]["recovering"], Regs[-1]["hidden_frame"], f)
        v_boot = critic_imag(critic_input_c(S, f_v, xi_n, motion.goal(f_v, K), Regs[-1]["command_offset"]))
    if v_boot is not None:
        VCL_BOOT.add_((v_boot.detach() > VMAX).float().mean())
        v_boot = v_boot.clamp(max=VMAX)
    # CUDA graphs: survival products as a loop (cumprod's backward reads the host)
    J, c_t, c = actor_objective(r, d, v_boot, args.gamma, 1.0, loop_cumprod=GR)
    if REC is not None:
        with torch.no_grad():
            reg_t = recovery.regime(torch.stack([R["recovering"] for R in Regs[:-1]]),
                                    torch.stack([R["blend_left"] for R in Regs[:-1]]))
            IM_COUNTS.add_((reg_t.unsqueeze(-1) == torch.arange(3, device=dev)).sum((0, 1)))
            rec0 = s["recovering"].float()
            IM_SURVIVAL.add_(torch.stack(((c.detach() * rec0).sum(), rec0.sum())))
    r_sum = (c_t * r_log).detach().sum(0)
    loss = -(J).mean()
    opt_pi.zero_grad(set_to_none=True)
    CLIP_STATS.clear()
    loss.backward()
    if CLIP_STATS:  # share of live samples whose adjoint was scaled down, over all hooked tensors and imagined steps
        CLIP_FRAC[0] = torch.stack([a for a, _ in CLIP_STATS]).sum() / torch.stack([b for _, b in CLIP_STATS]).sum().clamp(min=1)
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
    nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
    finite = torch.isfinite(gn)
    NONFINITE.add_((~finite).long())
    for p in pi.parameters():
        if p.grad is not None:
            p.grad.copy_(torch.where(finite, p.grad, 0.0))
    if isinstance(opt_pi, torch.optim.Optimizer) and not opt_pi.defaults.get("fused"):
        opt_pi.step()
    elif isinstance(opt_pi, torch.optim.Optimizer):
        opt_pi.found_inf = (~finite).float()  # the fused kernel skips the step and undoes the step count
        try:
            opt_pi.step()
        finally:
            opt_pi.found_inf = None
    else:
        opt_pi.step(ok=finite)
    if pi_avg is not None:
        if GR and int(pi_avg.n_averaged) > 0:
            ema_update()
        else:
            pi_avg.update_parameters(pi)
    if not args.overlap_wm:
        set_requires_grad(wm, True)
    if not OCRIT:
        set_requires_grad(critic, True)
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    with torch.no_grad():
        S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
        f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
        g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
        xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
        off_c = None
        if REC is not None:  # a recovering state's value reads its hidden row and that row's goal
            f_c = torch.where(torch.stack([R["recovering"] for R in Regs]).flatten(),
                              torch.stack([R["hidden_frame"] for R in Regs]).flatten(), f_c)
            g_c = motion.goal(f_c, K)
            off_c = torch.stack([R["command_offset"] for R in Regs]).flatten(0, 1)
        X = critic_input_c(S_c, f_c, xi_c, g_c, off_c).view(HZ + 1, B, -1)
    if OCRIT:  # critic trains in critic_update on CRIT_SIDE (main loop)
        CB["X"].copy_(X), CB["r"].copy_(rews), CB["d"].copy_(dones)
        v_loss = torch.zeros((), device=dev)
    else:
        v_loss = critic_fit(X, rews, dones)
    return loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(robot)
mdp.reward, mdp.termination, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.termination), torch.compile(mdp.obs)
motion.goal = torch.compile(motion.goal)
env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset, bin_fix=True,
                  recovery=REC)
resume_util.restore_env_ctrl(env, RESUME_CTRL)
env.aprev_ref = args.reset_aprev_ref
if PHASE:
    env.aprev_gate = torch.ones((), dtype=torch.bool, device=dev)
env.alloc_uniform = 'legacy' in ("e", "u")
if N_EX:
    _idx = {n: i for i, n in enumerate(motion.names)}
    EX_CLIPS = (torch.tensor([_idx[ln.strip()] for ln in open(None) if ln.strip() in _idx], device=dev)
                if None else torch.arange(len(motion.names), device=dev))  # fmt: skip
    env.set_exam(N_EX, EX_CLIPS)
    EX_MASK = torch.zeros(len(motion.names), dtype=torch.bool, device=dev)
    EX_MASK[EX_CLIPS] = True
    EX_D = torch.full((len(motion.names),), float("nan"), device=dev)  # last exam's max danger ratio per clip
    EX_T = torch.zeros(len(motion.names), device=dev)  # iteration of the last exam
    EX_K = torch.zeros(len(motion.names), device=dev)  # current failure streak
    EX_RUN = torch.zeros(N_EX, device=dev)  # running max danger of each exam world's episode
    EX_P = torch.zeros(len(motion.names), device=dev)  # exams of each clip in flight (diminishing returns per clip)
    EX_SRC = torch.zeros(3, device=dev)  # exam episodes started by source (priority, training failure, uniform)
    IT_T = torch.full((), float(start_it), device=dev)  # the current iteration (filled at the top of each)
    EX_PD = torch.full((len(motion.names),), float("nan"), device=dev)  # --exam_pre_every: last WM pre-exam score
    EX_PT = torch.zeros(len(motion.names), device=dev)  # iteration of the last pre-exam
    EX_FF = torch.full((len(motion.names),), float("nan"), device=dev)  # last exam: failure frame, -1 = passed
    EX_PF = torch.full((len(motion.names),), float("nan"), device=dev)  # last pre-exam: imagined failure frame, -1 = none
    EX_KF = torch.full((len(motion.names),), float("nan"), device=dev)  # last exam: max-danger (or failure) frame
    EX_PK = torch.full((len(motion.names),), float("nan"), device=dev)  # last pre-exam: max-danger frame
    EX_RUNF = torch.zeros(N_EX, dtype=torch.long, device=dev)  # frame of the running max danger of each exam world
    EX_WPI = torch.full((N_EX,), 1.0 / len(motion.names), device=dev)  # inclusion probability of each exam world's clip
    EX_IW = torch.full((len(motion.names),), float("nan"), device=dev)  # last exam: 1 / its inclusion probability
    EX_PRE_N = [0]
    EX_CTRL_TABLES = {"EX_D": EX_D, "EX_T": EX_T, "EX_K": EX_K, "EX_FF": EX_FF, "EX_KF": EX_KF,
                      "EX_IW": EX_IW, "EX_PD": EX_PD, "EX_PT": EX_PT, "EX_PF": EX_PF, "EX_PK": EX_PK}
    EX_RESTORED_PD = resume_util.restore_exam_ctrl(RESUME_CTRL, EX_CTRL_TABLES, EX_PRE_N, RAMP_OV)


    EX_PIC = torch.full((len(motion.names) + 1,), 1.0 / len(motion.names), device=dev)  # per clip, the inclusion probability of its last draw (+ a dump slot)
    if args.exam_mix:
        _p, _q = (float(x) for x in args.exam_mix.split(","))
        EX_MIXW = torch.tensor([_p, _q, max(0.0, 1.0 - _p - _q)], device=dev)

        def exam_fused():
            """The margin estimate per clip: D, its sd, and whether the clip has any measurement."""
            now = IT_T
            sd = torch.sqrt(args.exam_s0**2 + args.exam_v * (now - EX_T).clamp(min=0))
            if args.exam_pre_every:  # two measurements of the margin, each drifting with its age
                sp = torch.sqrt(args.exam_pre_s**2 + args.exam_v * (now - EX_PT).clamp(min=0))
                pr = torch.where(torch.isfinite(EX_D), sd**-2, 0.0)
                pp = torch.where(torch.isfinite(EX_PD), sp**-2, 0.0)
                prec = (pr + pp).clamp(min=1e-12)
                D = (pr * torch.nan_to_num(EX_D) + pp * torch.nan_to_num(EX_PD)) / prec
                sd = prec.rsqrt()
                seen = ((pr + pp) > 0) & EX_MASK
            else:
                D = torch.nan_to_num(EX_D)
                seen = torch.isfinite(EX_D) & EX_MASK
            return D, sd, seen

        def exam_weights():
            """--exam_mix: priority weights wp and training-failure weights prior over all clips (0: not drawable)."""
            now = IT_T
            D, sd, seen = exam_fused()
            z = (1 - D) / sd
            # one exam per clip in flight (its result, which updates the table, is not back yet); clips more than 3 sd
            # from the boundary are left to the other sources
            wp = torch.where(seen & (z <= 3) & (EX_P <= 0), torch.exp(-0.5 * z**2) / sd, 0.0)
            prior = torch.zeros(len(motion.names), device=dev).scatter_reduce_(0, motion.bin_clip, env.bin_fail, "amax")
            prior = prior * EX_MASK
            return wp, prior

        def exam_sample(n):
            """--exam_mix: n exam clips from the priority / training-failure / uniform mixture (a source without
            weight falls back to uniform)."""
            src = torch.multinomial(EX_MIXW, n, replacement=True)
            c = EX_CLIPS[torch.randint(0, len(EX_CLIPS), (n,), device=dev)]
            wp, prior = exam_weights()
            pr_s = prior
            # priority draws without replacement (one per clip); its unfilled draws go to the training-failure source,
            # then to uniform
            m0 = (src == 0).nonzero(as_tuple=False).squeeze(-1)
            k0 = min(len(m0), int((wp > 0).sum()))
            if k0 > 0:
                c[m0[:k0]] = torch.multinomial(wp, k0, replacement=False)
                src[m0[k0:]] = 1
            else:
                src[m0] = 1
            prior = prior * (EX_P <= 0)  # one exam per clip in flight here too
            prior[c[m0[:k0]]] = 0
            m1 = (src == 1).nonzero(as_tuple=False).squeeze(-1)
            k1 = min(len(m1), int((prior > 0).sum()))
            if k1 > 0:
                c[m1[:k1]] = torch.multinomial(prior, k1, replacement=False)
            src[m1[k1:]] = 2
            EX_SRC.add_(torch.bincount(src, minlength=3).float())
            EX_P.index_add_(0, c, torch.ones_like(c, dtype=EX_P.dtype))
            # per clip, the probability of one draw (as exam_sample_masked)
            EX_PIC[c] = (EX_MIXW[0] * wp[c] / wp.sum().clamp(min=1e-30) + EX_MIXW[1] * pr_s[c] / pr_s.sum().clamp(min=1e-30)
                         + EX_MIXW[2] / len(EX_CLIPS)).clamp(min=1e-12)  # fmt: skip
            return c

        def _gumbel_top(w, k):
            """k draws without replacement with probability proportional to w (Gumbel top-k, the same distribution as
            torch.multinomial without replacement, no host sync): clip ids, and whether each draw exists (w > 0)."""
            u = torch.rand_like(w).clamp(min=1e-20)
            key = torch.where(w > 0, torch.log(w.clamp(min=1e-30)) - torch.log(-torch.log(u)), float("-inf"))
            v, i = torch.topk(key, k)
            return i, torch.isfinite(v)


        def exam_sample_masked(dn):
            """exam_sample for env.reset_masked (capturable): a clip for every exam world; only the worlds in dn (being
            reset) count. The priority draws (without replacement) go to the reset worlds of that source in order;
            draws that do not exist fall to the training-failure source, then to uniform, as exam_sample."""
            n = N_EX
            src = torch.multinomial(EX_MIXW, n, replacement=True)
            c = EX_CLIPS[(torch.rand(n, device=dev) * len(EX_CLIPS)).long().clamp(max=len(EX_CLIPS) - 1)]
            wp, prior = exam_weights()
            wp_s, pr_s = wp, prior
            i0, ok0 = _gumbel_top(wp, n)
            m0 = dn & (src == 0)
            r0 = (torch.cumsum(m0.long(), 0) - 1).clamp(min=0)
            use0 = m0 & ok0[r0]
            c = torch.where(use0, i0[r0], c)
            src = torch.where(m0 & ~use0, 1, src)
            prior = prior * (EX_P <= 0)
            prior = prior.scatter(0, c, torch.where(use0, 0.0, prior[c]))  # a clip drawn by priority is not drawn again
            i1, ok1 = _gumbel_top(prior, n)
            m1 = dn & (src == 1)
            r1 = (torch.cumsum(m1.long(), 0) - 1).clamp(min=0)
            use1 = m1 & ok1[r1]
            c = torch.where(use1, i1[r1], c)
            src = torch.where(m1 & ~use1, 2, src)
            EX_SRC.add_((torch.where(dn, src, 3).unsqueeze(1) == torch.arange(3, device=dev)).sum(0).float())  # no bincount (host sync)
            EX_P.index_add_(0, c, dn.to(EX_P.dtype))
            # probability that one exam draw picks clip c (the source mixture; draws without replacement and the
            # fallbacks ignored)
            pi = (EX_MIXW[0] * wp_s[c] / wp_s.sum().clamp(min=1e-30) + EX_MIXW[1] * pr_s[c] / pr_s.sum().clamp(min=1e-30)
                  + EX_MIXW[2] / len(EX_CLIPS))  # fmt: skip
            EX_WPI.copy_(torch.where(dn, pi.clamp(min=1e-12), EX_WPI))
            EX_PIC.index_put_((torch.where(dn, c, len(motion.names)),), pi.clamp(min=1e-12))
            return c

        env.exam_sampler = exam_sample
        env.exam_sampler_masked = exam_sample_masked
    EX_DIAG = None
    EXAM_NOISE = args.action_noise
    EX_FLIP = torch.tensor([n.startswith("flip_") for n in motion.names], device=dev)
    EX_ENDS, EX_FAILS = torch.zeros((), device=dev), torch.zeros(len(motion.names), device=dev)  # since the last log
    if args.exam_pre_every:
        assert args.exam_mix, "--exam_pre_every feeds the --exam_mix priority"
        _e1 = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True)  # only for the nominal context
        EX_XI1, EX_XIN1 = _e1.xi[:1].clone(), layout.normalize(_e1.xi)[:1].clone()
        del _e1
        _g = torch.Generator().manual_seed(args.seed + 7919)  # own stream: the training random stream is unchanged
        EX_ROTK = torch.randperm(len(motion.names), generator=_g).to(dev)

        @torch.no_grad()
        def exam_preexam(it):
            """--exam_pre_every: every exam clip deployed in the world model as the evaluation runs it;
            EX_PD = the imagined episode's max danger ratio."""
            torch.cuda.synchronize()
            t0 = time.time()
            pol = pi_avg.module
            todo = EX_CLIPS
            if args.exam_pre_near > 0 and bool(torch.isfinite(EX_PD[EX_CLIPS]).all()):
                # the fused estimate as exam_sample forms it; clips below the band only in their rotation slice
                now = float(it)
                sd = torch.sqrt(args.exam_s0**2 + args.exam_v * (now - EX_T).clamp(min=0))
                sp = torch.sqrt(args.exam_pre_s**2 + args.exam_v * (now - EX_PT).clamp(min=0))
                pr = torch.where(torch.isfinite(EX_D), sd**-2, 0.0)
                pp = sp**-2
                D = (pr * torch.nan_to_num(EX_D) + pp * EX_PD) / (pr + pp)
                near = D[EX_CLIPS] >= args.exam_pre_near
                rot = (EX_ROTK[EX_CLIPS] % args.exam_pre_rot) == (EX_PRE_N[0] % args.exam_pre_rot)
                todo = EX_CLIPS[near | rot]
            EX_PRE_N[0] += 1
            chunk = min(16384, len(EX_CLIPS))
            for b0 in range(0, len(todo), chunk):
                c = todo[b0 : b0 + chunk]
                n = len(c)
                c_run = torch.cat((c, c[:1].expand(chunk - n))) if (args.static_compile and n < chunk) else c
                m = len(c_run)
                f, end = motion.clip_start[c_run].clone(), motion.clip_end[c_run]
                S = tuple(x.clone() for x in motion.ref_state(f))
                a_prev = torch.zeros(m, J, device=dev)
                xi, xin = EX_XI1.expand(m, -1), EX_XIN1.expand(m, -1)
                hist = mdp.obs(S, a_prev, xi, f).unsqueeze(1).repeat(1, Hh, 1)
                dmax = torch.zeros(m, device=dev)
                alive = torch.ones(m, dtype=torch.bool, device=dev)
                ff = torch.full((m,), -1, dtype=torch.long, device=dev)
                pk = f.clone()
                for t in range(args.exam_pre_steps):
                    a = pol(hist, motion.goal(f, K))
                    S = wm.step(S, a, a_prev, xin)
                    f1 = torch.minimum(f + 1, end)
                    d = mdp.danger(S, f1)
                    pk = torch.where(alive & (d > dmax), f1, pk)
                    dmax = torch.where(alive, torch.maximum(dmax, d), dmax)
                    ff = torch.where(alive & (d >= 1), f1, ff)
                    alive &= (f1 < end) & (d < 1)
                    if t % 50 == 49 and not bool(alive[:n].any()):
                        break
                    f = torch.minimum(f1, end - 1)
                    hist = torch.cat((hist[:, 1:], mdp.obs(S, a, xi, f).unsqueeze(1)), 1)
                    a_prev = a
                EX_PD[c] = dmax[:n]
                EX_PF[c] = ff[:n].float()
                EX_PK[c] = pk[:n].float()
                EX_PT[c] = float(it)
            torch.cuda.synchronize()
            p = EX_PD[EX_CLIPS]
            dg = (f" | diag list >= 0.5 {int((EX_PD[EX_DIAG] >= 0.5).sum())}/{int(EX_DIAG.sum())}"
                  if EX_DIAG is not None else "")  # fmt: skip
            print(f"--exam_pre it {it}: {len(todo)}/{len(EX_CLIPS)} clips, {args.exam_pre_steps} steps, {time.time() - t0:.1f} s | "
                  f"score >= 1 {int((p >= 1).sum())}, 0.8-1 {int(((p >= 0.8) & (p < 1)).sum())}, "
                  f"0.5-0.8 {int(((p >= 0.5) & (p < 0.8)).sum())}" + dg, flush=True)  # fmt: skip

        if (not PHASE or phase_at(start_it)["exam_frac"] > 0) and not (EX_RESTORED_PD and bool(torch.isfinite(EX_PD[EX_CLIPS]).all())):
            exam_preexam(start_it)
    print(f"--exam: {N_EX} exam worlds over {len(EX_CLIPS)} clips, noise {EXAM_NOISE}"
          + (f", bank from their failures (window {48}, last {args.exam_every} its, rebuilt every "
             f"{50} its, share {0.0})" if False else ""), flush=True)  # fmt: skip
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim,
                      mdp.obs_dim if pipe.stateful else None, pipe.state_dim if pipe.stateful else None, danger=False,
                      recovery=REC is not None)  # fmt: skip
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)
if args.start_prac_frac >= 0:
    assert 0 < N_EX < args.num_envs, "--start_prac_frac needs --exam_frac in (0, 1)"
    buffer.start_split = (args.num_envs - N_EX, args.start_prac_frac)
    if PHASE:  # device scalars, set in place by phase_apply (the captured policy update follows them)
        SPLIT_N0, SPLIT_P = torch.full((), args.num_envs - N_EX, device=dev), torch.full((), args.start_prac_frac, device=dev)
        buffer.start_split = (SPLIT_N0, SPLIT_P)


@torch.no_grad()
def exam_record(out):
    """Count the exam episodes' ends and failures per clip and update the clip table."""
    global EX_ENDS
    n = N_EX
    term, f, done_ex = out["term"][-n:], out["f"][-n:], out["done"][-n:]
    if PHASE:  # only the exam slots inside the current share
        term, done_ex = term & env.exam[-n:], done_ex & env.exam[-n:]
    EX_ENDS += done_ex.float().sum()
    EX_FAILS.index_add_(0, motion.clip_id[f], term.float())
    if args.exam_mix:  # the clip table: last exam's max danger ratio (the exam measures the margin)
        rho = mdp.danger(unflatten_state(out["s"][-n:]), f)  # pre-step state (s1 at a clip end is scored against the next clip); a failure counts via term
        new = (out["ep_step"][-n:] == 0) | (rho > EX_RUN)
        EX_RUNF.copy_(torch.where(new, f, EX_RUNF))
        EX_RUN.copy_(torch.where(out["ep_step"][-n:] == 0, rho, torch.maximum(EX_RUN, rho)))
        dn = done_ex
        cl = motion.clip_id[f]
        k = torch.where(term, EX_K[cl] + 1, torch.zeros_like(EX_K[cl]))
        d = torch.where(term, 1.0 + 0.1 * (k - 1), EX_RUN.clamp(max=0.999))
        now = IT_T
        EX_P.index_add_(0, cl, -dn.float())
        idx = torch.where(dn, cl, len(motion.names))  # dropped: worlds whose episode goes on
        for tab, val in ((EX_D, d), (EX_K, k), (EX_T, now.expand_as(d)), (EX_FF, torch.where(term, f.float(), -1.0)),
                         (EX_KF, torch.where(term, f, EX_RUNF).float()), (EX_IW, 1.0 / EX_WPI)):
            tab.copy_(torch.cat((tab, tab[:1])).index_put_((idx,), val)[:-1])
    return


@torch.no_grad()
def exam_refresh(it):
    """Every --exam_every iterations: log the exam episodes."""
    global EX_ENDS
    n_ok = 0
    if (it - start_it) % args.exam_every:
        return
    if WS and WS_ACTIVE[0]:
        print(f"--wstream it {it}: {int(WST['ends'])} episode ends, {int(WST['fails'])} imagined failures since the last log", flush=True)
        WST["ends"].zero_(), WST["fails"].zero_()
    fc = EX_FAILS > 0
    if args.exam_mix:
        seen = torch.isfinite(EX_D)
        s = EX_SRC / EX_SRC.sum().clamp(min=1)
        extra_mix = (f" | table: {int(seen.sum())} clips examined, {int((EX_D >= 1).sum())} failed last time, "
                     f"{int(((EX_D >= 0.8) & (EX_D < 1)).sum())} at 0.8-1 | sources {s[0]:.2f} / {s[1]:.2f} / {s[2]:.2f}")
        EX_SRC.zero_()
    else:
        extra_mix = ""
    gap = ""
    print(f"--exam it {it}: {float(EX_ENDS):.0f} episodes, {float(EX_FAILS.sum()):.0f} failures on {int(fc.sum())} clips "
          f"({int((fc & ~EX_FLIP).sum())} non-flip, {int((fc & EX_FLIP).sum())} flip)"
          + ("") + extra_mix, flush=True)  # fmt: skip
    EX_ENDS.zero_(), EX_FAILS.zero_()


@torch.no_grad()
def front_refresh(it):
    """--front_share: reset focus on each failing clip's frontier region (equal mass per clip, uniform over its frames)."""
    F = torch.where(torch.isfinite(EX_FF), EX_FF, torch.nan_to_num(EX_PF, nan=-1.0))  # real exam first
    Fb = F[motion.bin_clip]
    lo = torch.maximum(motion.bin_start.float(), Fb - args.front_win)
    w = torch.where(Fb >= 0, (motion.bin_end.float() - lo).clamp(min=0), 0.0)
    per = torch.zeros(len(motion.names), device=dev).index_add_(0, motion.bin_clip, w)
    q = w / per[motion.bin_clip].clamp(min=1e-9)
    n_real, n_pre = int((torch.isfinite(EX_FF) & (EX_FF >= 0)).sum()), int((~torch.isfinite(EX_FF) & (EX_PF >= 0)).sum())
    on = float(q.sum()) > 0
    env.set_focus(q / q.sum() if on else torch.full_like(q, 1.0 / len(q)), args.front_share if on else 0.0)
    if (it - start_it) % args.exam_every == 0:
        print(f"--front it {it}: {n_real + n_pre} frontier clips ({n_real} from exams, {n_pre} from pre-exams), "
              f"{int((q > 0).sum())} bins, share {args.front_share if on else 0.0}", flush=True)


CG = {"calls": 0}  # captured collection step: static tensors and the graph
OVL = args.overlap_collect
if OVL:
    pi_act = copy.deepcopy(pi).requires_grad_(False)  # acting snapshot synced each iteration
    _ovl_dst = list(pi_act.parameters()) + list(pi_act.buffers())
    _ovl_src = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
    if N_EX:  # exam worlds act with a snapshot of the deployed (Polyak) policy
        pi_avg_act = copy.deepcopy(pi_avg.module).requires_grad_(False)
        _ovl_dst += list(pi_avg_act.parameters()) + list(pi_avg_act.buffers())
        _ovl_src += [t.detach() for t in list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())]
    else:
        pi_avg_act = None
    OVL_SYNC = (_ovl_dst, _ovl_src)
    OVL_KEYS = sorted(set(buffer.fields) | {"s", "s1", "a", "a_prev", "xi"}
                      | ({"recovery_switch", "recovery_stop"} if REC is not None else set()))
    OVL_SIDE, OVL_PEND = torch.cuda.Stream(), []
    OVL_STATS = (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum"))


@torch.no_grad()
def _collect_core():
    """One collection step up to the episode ends, on the static tensors of CG (the captured body)."""
    o = env.observe()
    fresh = env.ep_step == 0
    oh = CG["obs_hist"]
    oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    g = motion.goal(env.f, K)
    if OVL:  # --overlap_collect: act with the snapshot; buffer, normalizers and SIM_COUNTS update in ovl_ingest
        a = pi_act(oh_new, g)
    else:
        pi.obs_norm.update(o)
        pi.goal_norm.update(g)
        a = pi(oh_new, g)
    a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
    if N_EX:  # exam worlds: the deployed (Polyak) policy plus noise
        ae = (pi_avg_act if OVL else pi_avg.module)(oh_new[-N_EX:], g[-N_EX:]).to(a.dtype)
        ae = torch.clamp(ae + EXAM_NOISE * torch.randn_like(ae), -20, 20)
        if PHASE:  # exam slots outside the current share run practice episodes
            ae = torch.where(env.exam[-N_EX:, None], ae, a[-N_EX:])
        a = torch.cat((a[:-N_EX], ae))
    out = env.step_core(a)
    if N_EX:  # before the resets below, which draw the next exam clips from the updated table
        exam_record(out)
    if OVL:
        stash = {k: out[k].clone() for k in OVL_KEYS}
        stash["o"], stash["g"] = o.clone(), g.clone()
    else:
        buffer.add_device(out)
        S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
        if REC is not None:
            # SIM_COUNTS: first controls of episodes; of them, recovery starts; of those, starts whose pelvis x axis is within
            # 0.1 of vertical (the heading of rotations.yaw_mat is ill-defined there); collected rows by the regime of s
            # (tracking, recovery, blend); switches; stops
            first, rec0 = out["ep_step"] == 0, out["recovering"]
            low_heading = torch.hypot(S0[1][:, 0, 0], S0[1][:, 1, 0]) < 0.1
            by_regime = (recovery.regime(rec0, out["blend_left"]).unsqueeze(-1) == torch.arange(3, device=dev)).sum(0)
            SIM_COUNTS.add_(torch.cat((torch.stack((first.sum(), (first & rec0).sum(), (first & rec0 & low_heading).sum())),
                                       by_regime, torch.stack((out["recovery_switch"].sum(), out["recovery_stop"].sum())))))
        wm_in, wm_out, wm_inc = (wm_norm_data_c)(S0, S1, out["a"], out["a_prev"], out["xi"])
        wm.in_norm.update(wm_in)
        wm.out_norm.update(wm_out)
        wm.inc_norm.update(wm_inc)
    oh.copy_(oh_new)
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    core = {"done": out["done"], "term": out["term"], "f": out["f"], "r_mean": out["r"].mean() / 0.1}
    out = env.step_tail_masked(out)
    n = out["n_done"]
    nan = torch.full((), float("nan"), device=dev)
    core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    if OVL:
        core["stash"] = stash
    return core


@torch.no_grad()
def collect_graphed_step():
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    global obs_hist
    if CG["calls"] == 0:
        CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    CG["calls"] += 1
    if CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()
    elif "graph" not in CG:
        if OVL:  # initialize OVL_SIDE's cuBLAS workspace before capture (no Warp calls outside ScopedStream)
            with torch.cuda.stream(OVL_SIDE):
                _ = pi_act(torch.zeros(1, Hh, mdp.obs_dim, device=dev), torch.zeros(1, GOAL_DIM, device=dev))
        torch.cuda.synchronize()
        t0 = time.time()
        CG["graph"] = torch.cuda.CUDAGraph()
        setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            # own capture stream under --overlap_collect so its cuBLAS workspace is disjoint from training graphs
            own = OVL_SIDE if OVL else None
            with torch.cuda.graph(CG["graph"], stream=own, capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        CG["out"] = _collect_core()
                    finally:
                        CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"captured one collection step in {time.time() - t0:.1f} s", flush=True)
        if OVL:
            with torch.cuda.stream(OVL_SIDE):
                CG["graph"].replay()  # the capture itself does not run the step
            torch.cuda.current_stream().wait_stream(OVL_SIDE)
        else:
            CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]
    if not OVL:
        buffer.advance_host()
    obs_hist = CG["obs_hist"]
    return out


@torch.no_grad()
def ovl_ingest(stats: dict):
    """--overlap_collect: wait for the side-stream collection, then write its transitions, normalizers and counts."""
    main = torch.cuda.current_stream()
    main.wait_stream(OVL_SIDE)
    for st in OVL_PEND:
        for v in st.values():
            v.record_stream(main)
        pi.obs_norm.update(st["o"])
        pi.goal_norm.update(st["g"])
        buffer.add_device(st)
        buffer.advance_host()
        S0, S1 = unflatten_state(st["s"]), unflatten_state(st["s1"])
        if REC is not None:
            first, rec0 = st["ep_step"] == 0, st["recovering"]
            low_heading = torch.hypot(S0[1][:, 0, 0], S0[1][:, 1, 0]) < 0.1
            by_regime = (recovery.regime(rec0, st["blend_left"]).unsqueeze(-1) == torch.arange(3, device=dev)).sum(0)
            SIM_COUNTS.add_(torch.cat((torch.stack((first.sum(), (first & rec0).sum(), (first & rec0 & low_heading).sum())),
                                       by_regime, torch.stack((st["recovery_switch"].sum(), st["recovery_stop"].sum())))))
        wm_in, wm_out, wm_inc = (wm_norm_data_c)(S0, S1, st["a"], st["a_prev"], st["xi"])
        wm.in_norm.update(wm_in)
        wm.out_norm.update(wm_out)
        wm.inc_norm.update(wm_inc)
        stats["r"].append(st["r_mean"])
        for k_s, k_c in OVL_STATS:
            stats[k_s].append(st[k_c])
    OVL_PEND.clear()


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, sim_steps
    if OVL:
        for _ in range(n_steps):
            core = collect_graphed_step()
            sim_steps += args.num_envs
            st = {k: v.clone() for k, v in core["stash"].items()}
            st["r_mean"] = core["r_mean"].clone()
            for _k, k_c in OVL_STATS:
                st[k_c] = core[k_c].clone()
            OVL_PEND.append(st)
        return
    for _ in range(n_steps):
        core = collect_graphed_step()
        sim_steps += args.num_envs
        stats["r"].append(core["r_mean"].clone())
        for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
            stats[k_s].append(core[k_c].clone())
        continue
    return


@torch.no_grad()
def collect_sync(n_steps: int, stats: dict):
    """Synchronous bulk collection (warmup and --phase_refill): with --overlap_collect, ingest step by step so
    normalizers stay current and memory stays O(1)."""
    if not OVL:
        collect(n_steps, stats)
        return
    for _ in range(n_steps):
        torch._foreach_copy_(*OVL_SYNC)
        if "graph" in CG:
            OVL_SIDE.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(OVL_SIDE):
                collect(1, stats)
        else:
            collect(1, stats)
        ovl_ingest(stats)

env.use_static_focus()
resume_util.restore_env_ctrl(env, RESUME_CTRL, include_focus=True)
assert not pipe.stateful, "captured collection: no sensing state"
buffer.use_device_ptr(device_size=True)
# captured sampling reads the buffer size on the device, so the graphs are captured at once
full = (lambda: True)
wm_update_g = Graphed(wm_update, full, own_stream=args.overlap_wm)
policy_update_g = Graphed(policy_update, lambda: full() and int(pi_avg.n_averaged if pi_avg is not None else 1) > 0)
critic_update_g = (Graphed(critic_update, lambda: full() and int(pi_avg.n_averaged if pi_avg is not None else 1) > 0, own_stream=True)
                   if OCRIT else None)


if WS:
    _V = args.wstream_worlds
    _f0 = motion.clip_start[torch.zeros(_V, dtype=torch.long, device=dev)]
    _fl = flatten_state(tuple(x.clone() for x in motion.ref_state(_f0)))
    _xi = EX_XI1.expand(_V, -1).clone()
    WST["s"] = {"s": _fl.clone(), "a_prev": torch.zeros(_V, J, device=dev), "xi": _xi, "f": _f0.clone()}
    WST["h"] = {"s": _fl.unsqueeze(1).repeat(1, Hh, 1), "a_prev": torch.zeros(_V, Hh, J, device=dev),
                "xi": _xi.unsqueeze(1).repeat(1, Hh, 1), "f": _f0.unsqueeze(1).repeat(1, Hh)}  # fmt: skip
    WST["o"] = torch.zeros(_V, Hh, mdp.obs_dim, device=dev)
    WST["xin"] = EX_XIN1.expand(_V, -1).clone()
    _len = (motion.clip_end - motion.clip_start + 1).to(torch.float64)
    WST["cdf"] = torch.cumsum(_len ** (-1.0) / (_len ** (-1.0)).sum(), 0)  # equal time per clip
    WST["ends"], WST["fails"] = torch.zeros((), device=dev), torch.zeros((), device=dev)


    @torch.no_grad()
    def ws_draw():
        """A first frame for every stream world (clip probability WST['cdf']), its reference state and observation."""
        u = torch.rand(args.wstream_worlds, device=dev, dtype=torch.float64) * WST["cdf"][-1]
        c = torch.searchsorted(WST["cdf"], u, right=True).clamp(max=len(WST["cdf"]) - 1)
        f = motion.clip_start[c]
        S = tuple(x.clone() for x in motion.ref_state(f))
        return f, S, mdp.obs(S, torch.zeros(args.wstream_worlds, J, device=dev), WST["xi_s"], f)


    WST["xi_s"] = WST["s"]["xi"]

    @torch.no_grad()
    def ws_advance():
        """--wstream_steps steps of the stream in the world model (fixed size, capturable); as exam_preexam."""
        V, st, hi = args.wstream_worlds, WST["s"], WST["h"]
        for _ in range(args.wstream_steps):
            S, f, end = unflatten_state(st["s"]), st["f"], motion.clip_end[motion.clip_id[st["f"]]]
            a = pi_avg.module(WST["o"], motion.goal(f, K)).float()
            S1 = wm_imag.step(S, a, st["a_prev"], WST["xin"])
            f1 = torch.minimum(f + 1, end)
            fail = mdp.danger(S1, f1) >= 1
            done = fail | (f1 >= end)
            f_new, S_new, o_new = ws_draw()
            S2 = tuple(torch.where(done.view(-1, *([1] * (x.dim() - 1))), xn, x) for xn, x in zip(S_new, S1))
            f2 = torch.where(done, f_new, f1)
            a2 = torch.where(done.unsqueeze(-1), 0.0, a)
            fl = flatten_state(S2)
            o2 = torch.where(done.unsqueeze(-1), o_new, mdp.obs(S2, a2, st["xi"], f2))
            d2 = done.view(V, 1, 1)
            WST["o"].copy_(torch.where(d2, o2.unsqueeze(1).expand_as(WST["o"]), torch.cat((WST["o"][:, 1:], o2.unsqueeze(1)), 1)))
            hi["s"].copy_(torch.where(d2, fl.unsqueeze(1).expand_as(hi["s"]), torch.cat((hi["s"][:, 1:], fl.unsqueeze(1)), 1)))
            hi["a_prev"].copy_(torch.where(d2, 0.0, torch.cat((hi["a_prev"][:, 1:], a2.unsqueeze(1)), 1)))
            d1 = done.view(V, 1)
            hi["f"].copy_(torch.where(d1, f2.unsqueeze(1).expand_as(hi["f"]), torch.cat((hi["f"][:, 1:], f2.unsqueeze(1)), 1)))
            st["s"].copy_(fl), st["a_prev"].copy_(a2), st["f"].copy_(f2)
            WST["ends"] += done.float().sum()
            WST["fails"] += fail.float().sum()
        return (WST["ends"],)


    ws_advance_g = Graphed(ws_advance, lambda: True)


    @torch.no_grad()
    def ws_set(on: bool, it: int):
        """Switch the stream's mixing; when it starts, fresh episodes and a burn-in so that the worlds spread along their clips."""
        if on and not WS_ACTIVE[0]:
            t0 = time.time()
            if args.overlap_wm:
                torch._foreach_copy_(*WM_SYNC)
            f, S, o = ws_draw()
            fl = flatten_state(S)
            WST["s"]["s"].copy_(fl), WST["s"]["a_prev"].zero_(), WST["s"]["f"].copy_(f)
            WST["o"].copy_(o.unsqueeze(1).expand_as(WST["o"]))
            WST["h"]["s"].copy_(fl.unsqueeze(1).expand_as(WST["h"]["s"]))
            WST["h"]["a_prev"].zero_(), WST["h"]["f"].copy_(f.unsqueeze(1).expand_as(WST["h"]["f"]))
            for _ in range(args.wstream_burn):
                ws_advance_g()
            torch.cuda.synchronize()
            print(f"--wstream it {it}: on, {args.wstream_worlds} worlds, share {args.wstream_frac}, burn-in {time.time() - t0:.1f} s", flush=True)
        WS_ACTIVE[0] = on
        WS_ON.fill_(on)


assert not RAMP or (PHASE and args.exam_pre_every and 0 < RAMP[0] <= RAMP[1] <= args.exam_frac and RAMP[2] > 0 and RAMP[3] > 0), \
    "--share_ramp: needs --phase, --exam_pre_every and lo <= hi <= --exam_frac"

PH_STATE = {"cur": None, "pre_at": None}  # --phase: settings in force; iteration of a pre-exam run by phase_apply


def ph_exams() -> bool:
    """--phase: whether any exam world is active (always true without --phase)."""
    return not PHASE or PH_STATE["cur"]["exam_frac"] > 0


@torch.no_grad()
def ramp_eval(it: int) -> bool:
    """--share_ramp: set RAMP_OV from the pre-exam just run; True when the share changes."""
    lo, hi, n0, st = RAMP
    n1 = int((EX_PD[EX_CLIPS] >= 1).sum())
    s = hi - (hi - lo) * min(1.0, n1 / n0)
    s = min(hi, lo + st * round((s - lo) / st))
    old = PH_STATE["cur"]["exam_frac"] if PH_STATE["cur"] is not None else None
    RAMP_OV["exam_frac"] = s
    print(f"--share_ramp it {it}: n1 {n1} -> exam_frac {s:.3f}" + ("" if old is None or abs(old - s) < 1e-9 else f" (was {old:.3f})"), flush=True)
    return old is not None and abs(old - s) >= 1e-9


def phase_apply(it: int, initial: bool = False, ramp: bool = False):
    """--phase: apply the settings in force at iteration it (initial: at the start of this process; ramp: a --share_ramp
    change, without a refill)."""
    global policy_update_g, critic_update_g
    if OCRIT and not initial:
        torch.cuda.current_stream().wait_stream(CRIT_SIDE)
    new, old = phase_at(it), PH_STATE["cur"]
    PH_STATE["cur"] = new
    args.wm_batches = new["wm_batches"]  # host-side loop over the captured world-model update
    if new["critic_epochs"] != args.critic_epochs:  # the epoch loop is unrolled in the captured update: capture it anew
        args.critic_epochs = new["critic_epochs"]
        if OCRIT:
            if isinstance(critic_update_g, Graphed):
                ready = critic_update_g.ready
                critic_update_g = None  # frees the old graph's pool before the new capture
                critic_update_g = Graphed(critic_update, ready, own_stream=True)
        elif isinstance(policy_update_g, Graphed):
            ready = policy_update_g.ready
            policy_update_g = None  # frees the old graph's pool before the new capture
            policy_update_g = Graphed(policy_update, ready)
        print(f"--phase it {it}: critic epochs {args.critic_epochs}", flush=True)
    n_act = int(round(new["exam_frac"] * args.num_envs))
    n_old = N_EX if old is None else int(round(old["exam_frac"] * args.num_envs))
    args.lr_decay_iters, args.lr_end, args.front_share = new["lr_decay_iters"], new["lr_end"], new["front_share"]
    PEN.fill_(new["fail_penalty"])
    env.aprev_gate.fill_(new["reset_aprev_ref"])
    if WS:
        ws_set(new["wstream_frac"] > 0, it)
    if n_act > 0 and n_old == 0 and not initial and args.exam_pre_every:  # exams start: as a process started here
        exam_preexam(it)
        PH_STATE["pre_at"] = it
        if RAMP:
            ramp_eval(it)
            new = phase_at(it)
            PH_STATE["cur"] = new
            n_act = int(round(new["exam_frac"] * args.num_envs))
    if n_act != n_old or initial:
        ex_old = env.exam.clone()
        changed = env.set_exam_active(n_act)
        if not initial:  # exam episodes in flight of the worlds that stop examining (the setup draws are not counted)
            gone = (changed & ex_old)[-N_EX:]
            EX_P.index_add_(0, motion.clip_id[env.f[-N_EX:]], -gone.float())
        if bool(changed.any()):
            if buffer.size > 0:  # the reset ends these episodes: mark their last transition (world-model windows stop there)
                last = (buffer.ptr_t - 1) % buffer.T if buffer.ptr_t is not None else torch.tensor((buffer.ptr - 1) % buffer.T, device=dev)
                for k in ("cut", "done"):
                    buffer.data[k][last.view(1)] = buffer.data[k][last.view(1)] | changed
            env.reset_masked(changed)
            if args.phase_refill and not initial and not ramp:  # as a process restarted here: the whole buffer comes from the new roles
                t_fill = time.time()
                if args.front_share > 0 and old["front_share"] == 0:  # the frontier first, as a restarted process has it
                    front_refresh(it)
                SPLIT_N0.fill_(args.num_envs - n_act)
                collect_sync(args.buffer_steps, {k: [] for k in ("r", "ep_len", "ep_ret", "term", "done")})
                print(f"--phase it {it}: buffer refilled with {args.buffer_steps} steps in {time.time() - t_fill:.0f} s", flush=True)
    else:
        changed = torch.zeros(args.num_envs, dtype=torch.bool, device=dev)
    p = new["start_prac_frac"]
    SPLIT_N0.fill_(args.num_envs - n_act)
    SPLIT_P.fill_(1.0 if n_act == 0 else (p if p >= 0 else (args.num_envs - n_act) / args.num_envs))
    if args.front_share == 0:
        env.set_focus(torch.full_like(env.focus_q, 1.0 / len(env.focus_q)), 0.0)
    elif n_act > 0 and (initial or old["front_share"] == 0) and (it - start_it) % args.front_every:
        front_refresh(it)
    print(f"--phase it {it}: " + ", ".join(f"{k}={v}" for k, v in new.items()) + f" | {n_act} exam worlds, "
          f"{int(changed.sum())} worlds reset, start split ({int(SPLIT_N0)}, {float(SPLIT_P):.3f})", flush=True)


stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if PHASE:
    phase_apply(start_it, initial=True)
elif WS:
    ws_set(True, start_it)
collect_sync(args.warmup_steps, stats)  # the replay buffer is not checkpointed, so a resumed run refills it too
log_path = os.path.join(args.log_dir, "train_log.csv")
new_log = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
log_f = open(log_path, "a")
anchor_cols = ""
anchor_cols += ""
if REC is not None:  # RECOVERY.md, Records
    anchor_cols += (",recovery_start_share,recovery_start_low_heading_share,recovery_collected_share_tracking,"
                    "recovery_collected_share_recovery,recovery_collected_share_blend,recovery_switches,recovery_stops,"
                    "recovery_imagined_share_tracking,recovery_imagined_share_recovery,recovery_imagined_share_blend,"
                    "recovery_imagined_tracking_total,recovery_imagined_survival_recovery_starts,"
                    "recovery_clamped_share_values,recovery_clamped_share_targets,recovery_clamped_share_bootstrap")
if new_log:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr"
                + anchor_cols + ",pi_lr,pi_mult,nonfinite\n")  # fmt: skip
    log_f.flush()
LOG_EXTRA = "pi_lr" in open(log_path).readline()  # lr = base LR; pi_lr = policy LR (x pi_mult)
# checkpoints: one background writer; a failed write is re-raised in the training loop (or at the end), at most 2 queued
CKPT_POOL, CKPT_PENDING = (ThreadPoolExecutor(max_workers=1)), []


def ckpt_wait(drain=False):
    while CKPT_PENDING and (drain or CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2):
        CKPT_PENDING.pop(0).result()


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


t_start = time.time() - wall_offset
ckpt_interval_s = args.ckpt_minutes * 60.0
next_ckpt_s = wall_offset + ckpt_interval_s
t_log = time.time()
step_acc = 0.0
agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}


def _to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().to("cpu", copy=True)
    if isinstance(o, dict):
        return {k: _to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_to_cpu(v) for v in o)
    return o


if start_it >= args.iterations:
    print(f"--resume: checkpoint iteration {start_it} already >= --iterations {args.iterations}, nothing to run", flush=True)
for it in range(start_it, args.iterations):
    if OVL and OVL_PEND:  # previous iteration's side-stream collection (before anything here touches env/buffer)
        ovl_ingest(stats)
    if N_EX:
        IT_T.fill_(it)
    if PHASE and it in PH_ITS and it != start_it:
        phase_apply(it)
    lr = lr_at(it)
    pi_mult = args.pi_lr_mult
    _lr_opts = ((opt_wm, 1.0), (opt_pi, pi_mult)) if OCRIT else ((opt_wm, 1.0), (opt_pi, pi_mult), (opt_v, 1.0))
    for o, mult in _lr_opts:
        for gparam in o.param_groups:
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(lr * mult)
            else:
                gparam["lr"] = lr * mult
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    # exams: refresh the exam clip table, pre-exams in the world model, frontier practice regions
    if N_EX and it > start_it and (it - start_it) % args.exam_every == 0 and ph_exams():
        exam_refresh(it)
    if (N_EX and args.exam_pre_every and it > start_it and (it - start_it) % args.exam_pre_every == 0 and ph_exams()
            and PH_STATE["pre_at"] != it):
        exam_preexam(it)
        if RAMP and ramp_eval(it):
            phase_apply(it, ramp=True)
    if args.front_share and (it - start_it) % args.front_every == 0:
        front_refresh(it)
    if OVL:
        torch._foreach_copy_(*OVL_SYNC)
        if "graph" in CG:  # captured: replay on OVL_SIDE, overlapping the updates below
            OVL_SIDE.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(OVL_SIDE):
                collect(n, stats)
        else:  # warmup / capture when warmup_steps < 4
            collect_sync(n, stats)
    else:
        collect(n, stats)
    if args.overlap_wm:
        torch._foreach_copy_(*WM_SYNC)  # imagination and deployment stream use the world model of iteration start
        WM_SIDE.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(WM_SIDE):
            for b_ in range(args.wm_batches):
                l, e8 = wm_update_g()
    else:
        for b_ in range(args.wm_batches):
            l, e8 = wm_update_g()
    agg["wm"].append(l), agg["wm8"].append(e8)
    n_avg0 = int(pi_avg.n_averaged) if pi_avg is not None else 0
    if WS and WS_ACTIVE[0]:
        ws_advance_g()
    pl, vl, ir, gn, surv = policy_update_g()
    if (pi_avg is not None and int(pi_avg.n_averaged) == n_avg0):
        pi_avg.n_averaged += 1  # ema_update (and a graph replay) does not advance the host-side counter
    if OCRIT:  # previous critic update done -> snapshot it for the next policy update, then train on this one's data
        main_s = torch.cuda.current_stream()
        main_s.wait_stream(CRIT_SIDE)
        torch._foreach_copy_(*CRIT_SYNC)
        for _k in CD:
            CD[_k].copy_(CB[_k])
        for gparam in opt_v.param_groups:
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(lr)
            else:
                gparam["lr"] = lr
        CRIT_SIDE.wait_stream(main_s)
        with torch.cuda.stream(CRIT_SIDE):
            (vl,) = critic_update_g()
        vl.record_stream(main_s)
    agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
    if args.overlap_wm:
        main_s = torch.cuda.current_stream()
        main_s.wait_stream(WM_SIDE)
        l.record_stream(main_s)
        e8.record_stream(main_s)
    if OCRIT and (it + 1) % args.log_every == 0:
        torch.cuda.current_stream().wait_stream(CRIT_SIDE)
    if (it + 1) % args.log_every == 0:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (NaN = no episode ended)
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
        vc_c = VCL_CRIT.tolist()
        vc = [vc_c[0], vc_c[1], float(VCL_BOOT), vc_c[2]]
        if REC is not None:  # the columns of anchor_cols
            sc, ic, sv = SIM_COUNTS.tolist(), IM_COUNTS.tolist(), IM_SURVIVAL.tolist()
            SIM_COUNTS.zero_(), IM_COUNTS.zero_(), IM_SURVIVAL.zero_()
            IM_TRACKING_TOTAL[0] += ic[0]
            share = lambda x, n: x / n if n else float("nan")  # noqa: E731
            row += ([share(sc[1], sc[0]), share(sc[2], sc[1])] + [share(x, sum(sc[3:6])) for x in sc[3:6]] + sc[6:8]
                    + [share(x, sum(ic)) for x in ic] + [IM_TRACKING_TOTAL[0], share(sv[0], sv[1])]
                    + [share(x, vc[3]) for x in vc[:3]])
        extra = [lr * pi_mult, float(pi_mult), int(NONFINITE)] if LOG_EXTRA else []
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row + extra) + "\n")
        log_f.flush()
        VCL_CRIT.zero_()
        VCL_BOOT.zero_()
        print(f"   vclamp | V {vc[0] / max(vc[3], 1):.4f} targets {vc[1] / max(vc[3], 1):.4f} boot {vc[2] / max(vc[3], 1):.4f} above V_max", flush=True)
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
              f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s", flush=True)  # fmt: skip
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
        if args.abort_nonfinite and not (math.isfinite(row[3]) and math.isfinite(row[5])):  # fail fast: a NaN run is lost
            print(f"NONFINITE_ABORT at it {it + 1}: wm {row[3]} pi {row[5]}", flush=True)
            if OVL:
                torch.cuda.current_stream().wait_stream(OVL_SIDE)
            if CKPT_POOL is not None:
                ckpt_wait(drain=True)
                CKPT_POOL.shutdown()
            sys.exit(3)
    wall = time.time() - t_start
    out_of_time = args.max_hours is not None and wall >= args.max_hours * 3600
    timed, next_ckpt_s = resume_util.advance_ckpt_timer(wall, next_ckpt_s, ckpt_interval_s)
    final_ck = it + 1 == args.iterations or out_of_time
    periodic_ck = (it + 1) % args.ckpt_every == 0 or timed
    if OCRIT and (final_ck or periodic_ck):
        torch.cuda.current_stream().wait_stream(CRIT_SIDE)  # critic may be saved below
    if OVL and final_ck and OVL_PEND:
        ovl_ingest(stats)
    if not final_ck and periodic_ck:
        sd = pi_avg.module.state_dict() if pi_avg is not None else pi.state_dict()
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1,
                 "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        ckpt_wait()
        CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
    elif final_ck:
        ck = {"wm": wm.state_dict(), "pi": pi_avg.module.state_dict() if pi_avg is not None else pi.state_dict(), "pi_live": pi.state_dict(), "critic": critic.state_dict(), "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "pi_avg": pi_avg.state_dict() if pi_avg is not None else None, "wm_avg": None,
              "ctrl": resume_util.collect_ctrl_state(
                  env, NONFINITE,
                  exam_tables=EX_CTRL_TABLES if N_EX else None,
                  exam_pre_n=EX_PRE_N if N_EX else None,
                  ramp_ov=RAMP_OV if N_EX else None,
                  im_tracking_total=IM_TRACKING_TOTAL if REC is not None else None,
              ),
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        small = {k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        torch.save(small, path + ".tmp")
        os.replace(path + ".tmp", path)
    if out_of_time:
        print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
        break
if CKPT_POOL is not None:  # every background checkpoint written (a failed write raises here: non-zero exit)
    ckpt_wait(drain=True)
    CKPT_POOL.shutdown()
