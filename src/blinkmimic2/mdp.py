"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


ROOT_OFFSET_DIM = 2
"""Difference from the release code (train.py --obs_root_offset, off by default): the size of the observation term
that the option appends, the reference root's horizontal offset from the robot's root (``MDP.root_offset``)."""


def obs_dim(J: int, root_offset: bool = False) -> int:
    # Difference from the release code: with ``root_offset`` (train.py --obs_root_offset) the observation ends with the
    # two components of MDP.root_offset; without it the size is the release's
    return J + J + 3 + 3 + J + 6 + (ROOT_OFFSET_DIM if root_offset else 0)


def obs_scale(J: int, root_offset: bool = False) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    # Difference from the release code: with ``root_offset`` (train.py --obs_root_offset) one more scale of 1 per
    # component of MDP.root_offset; without it the release's tensor
    parts = (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    if root_offset:
        parts = parts + (torch.ones(ROOT_OFFSET_DIM),)
    return torch.cat(parts)


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT
SOLE_HEIGHT_UNIT = 0.05
"""Difference from the release code (train.py --sole_height_reward, off by default): the sole height in metres at which
the sole-height term pays one per foot, and above which it pays no more (MDP.reward)."""


def sole_height(bp: torch.Tensor, bR: torch.Tensor, ends: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Difference from the release code (train.py --sole_height_reward): the height above z = 0 of each foot's lowest
    collision-capsule point, (..., F), from the feet's world positions bp (..., F, 3) and rotations bR (..., F, 3, 3) and
    the capsules' end points ``ends`` (F, E, 3) in the foot's frame with their radii (F, E) (kinematics.foot_capsules)."""
    z = bp[..., 2:3] + torch.einsum("...fk,fek->...fe", bR[..., 2, :], ends)
    return (z - radius).amin(-1)


def sole_height_and_speed(bp, bR, bv, bw, ends, radius) -> tuple[torch.Tensor, torch.Tensor]:
    """Difference from the release code (train.py --foot_descent_squared_speed_penalty and
    --foot_descent_speed_times_pelvis_descent_speed_penalty): ``sole_height`` with the vertical velocity of that lowest
    point, both (..., F), from the feet's world positions bp, rotations bR, link-origin linear velocities bv and angular
    velocities bw (..., F, 3) (Kinematics.forward). The lowest point of a capsule lies one radius straight below its
    lower end point, so its vertical velocity is the end point's: v_z + (w x r)_z with r = R e the end point's offset
    from the link origin in world axes."""
    r = torch.einsum("...fij,fej->...fei", bR, ends)  # end points' offsets from the link origin, world axes
    low = bp[..., 2:3] + r[..., 2] - radius  # (..., F, E): each end point's lowest capsule point
    vz = bv[..., 2:3] + bw[..., 0:1] * r[..., 1] - bw[..., 1:2] * r[..., 0]  # (w x r)_z
    i = low.argmin(-1, keepdim=True)
    return low.gather(-1, i).squeeze(-1), vz.gather(-1, i).squeeze(-1)


FOOT_DESCENT_BAND = 0.04
"""Difference from the release code (train.py --foot_descent_band, used only with --foot_descent_squared_speed_penalty
> 0 or --foot_descent_speed_times_pelvis_descent_speed_penalty > 0, and shared by the two): the default height in
metres above the floor under which the foot-descent penalties charge a foot's downward speed (MDP.reward). One 20 ms
control carries a foot coming down at 2 m/s through 40 mm, so with a band of 40 mm a foot landing at under 2 m/s has a
state inside the band above the floor (at 2 m/s that state can sit at the band's top, factor 0); the first state at or
below the floor is charged at the factor 1 at any speed."""


def foot_descent_squared_speed_charge(h: torch.Tensor, vz: torch.Tensor, band: float) -> torch.Tensor:
    """Difference from the release code (train.py --foot_descent_squared_speed_penalty): the unweighted charge of the
    squared foot-descent penalty, summed over the feet, in m^2/s^2: relu(-vz)^2 x clamp(1 - h / band, 0, 1), h the
    height of each foot's lowest collision-capsule point (a foot sunk below the floor counts as at the floor) and vz its
    vertical velocity (m/s). Summed over the states of a descent through the band at a steady downward speed v, times
    the control period, it is about v x band / 2 (m^2/s): it grows with the speed, where relu(-vz) alone would sum to
    about band / 2 (m) whatever the speed. The band factor divides by ``band``, so the charge is defined for a positive
    band only."""
    return (torch.relu(-vz) ** 2 * (1 - h / band).clamp(0.0, 1.0)).sum(-1)


def foot_descent_speed_times_pelvis_descent_speed_charge(h: torch.Tensor, vz: torch.Tensor, vz_pelvis: torch.Tensor,
                                                         band: float) -> torch.Tensor:  # fmt: skip
    """Difference from the release code (train.py --foot_descent_speed_times_pelvis_descent_speed_penalty): the
    unweighted charge of the penalty on each foot's downward speed times the pelvis's downward speed near the floor,
    summed over the feet, in m^2/s^2: relu(-vz_pelvis) x relu(-vz) x clamp(1 - h / band, 0, 1), h (..., F) the height of
    each foot's lowest collision-capsule point (a foot sunk below the floor counts as at the floor), vz (..., F) its
    vertical velocity and vz_pelvis (...) the vertical velocity of the pelvis origin in the world frame (m/s). It is 0
    while the pelvis or the foot does not move down. Summed over the states of a foot's descent through the band, times
    the control period, it is about the pelvis's downward speed x band / 2 (m^2/s) for a pelvis coming down at a steady
    speed, whatever the foot's speed. The band factor divides by ``band``, so the charge is defined for a positive band
    only."""
    return (torch.relu(-vz_pelvis).unsqueeze(-1) * torch.relu(-vz) * (1 - h / band).clamp(0.0, 1.0)).sum(-1)


ASKED_TORQUE_SHARE = 0.85
"""Difference from the release code (train.py --asked_torque_share, used only with --asked_torque_penalty > 0): the
default share of each joint's effort limit above which the asked-torque penalty charges (MDP.reward)."""


def asked_torque_charge(q, qd, target, gains: tuple[torch.Tensor, torch.Tensor, torch.Tensor], share: float):
    """Difference from the release code (train.py --asked_torque_penalty): the unweighted charge of the asked-torque
    penalty, summed over the joints (dimensionless): relu(|kp (target - q) - kd qd| / limit - share), the torque each
    position actuator asks for at joint positions q and speeds qd (..., J) toward its target, as a share of its effort
    limit, above ``share``. ``gains``: kp, kd and the effort limit per joint (robot.joint_actuator_gains). The simulator
    clips the applied torque at the limit; the asked torque is not clipped."""
    kp, kd, limit = gains
    return torch.relu((kp * (target - q) - kd * qd).abs() / limit - share).sum(-1)


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(),
                 root_offset: bool = False, root_offset_noise: float = 0.0):  # fmt: skip
        """Difference from the release code: ``root_offset`` (train.py --obs_root_offset; default off, the release's
        observation) appends MDP.root_offset to the policy observation, with uniform noise of half-width
        ``root_offset_noise`` (m) where the observation is noisy (train.py --obs_root_offset_noise)."""
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_root_offset = bool(root_offset)
        self.obs_dim, self.xi_dim = obs_dim(J, self.obs_root_offset), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J, root_offset_noise if self.obs_root_offset else None).to(dev)
        self.obs_scale = obs_scale(J, self.obs_root_offset).to(dev)
        # contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        # Difference from the release code (train.py --sole_height_reward): the feet's collision capsules (end points in
        # the foot's frame and radii, kinematics.foot_capsules), set by the trainer when the sole-height term is on
        self.sole_capsules: tuple[torch.Tensor, torch.Tensor] | None = None
        # Difference from the release code (train.py --asked_torque_penalty): the penalty's share, each joint's action
        # scale and the position actuators' gains and effort limits (robot.joint_actuator_gains), set by the trainer
        # when the penalty is on
        self.torque_on = False
        self.torque_share = ASKED_TORQUE_SHARE
        self.action_scale: torch.Tensor | None = None
        self.actuator_gains: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # Difference from the release code (train.py --foot_descent_squared_speed_penalty): the penalty's band (m), set
        # by the trainer when the penalty is on (it also sets sole_capsules then)
        self.foot_descent_squared_speed_on = False
        self.descent_band = FOOT_DESCENT_BAND
        # Difference from the release code (train.py --foot_descent_speed_times_pelvis_descent_speed_penalty): set by the
        # trainer when the penalty is on; it reads descent_band and sole_capsules, which the trainer then sets too
        self.foot_descent_speed_times_pelvis_descent_speed_on = False

    # ---------------- observation ----------------
    def root_offset(self, S, f) -> torch.Tensor:
        """Difference from the release code (train.py --obs_root_offset): the reference root's horizontal offset from
        the robot's root, reference minus robot, in the robot's heading frame (the yaw of its root, as the critic's
        root error ``e_root``), x and y: (..., 2). The release policy does not observe it. ``p`` is the root position
        relative to the world's origin in the simulator and the world model's integrated position in imagination, both
        in the frame of the reference's ``root_p``; on a robot it needs an estimate of the root's position."""
        p, R = S[0], S[1]
        return mv3(yaw_mat(R).transpose(-1, -2), self.motion.root_p[f] - p)[..., :ROOT_OFFSET_DIM]

    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        if self.obs_root_offset:  # difference from the release code (--obs_root_offset; off: the release's return below)
            return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel, self.root_offset(S, f)), -1)
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, w_sole: float = 0.0,
               w_torque: float = 0.0, w_foot_descent_squared_speed: float = 0.0,
               w_foot_descent_speed_times_pelvis_descent_speed: float = 0.0, xi=None):  # fmt: skip
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds a contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward.

        Difference from the release code (train.py --sole_height_reward; ``w_sole = 0``, the default, leaves the
        release's reward): ``w_sole`` > 0 adds a sole-height term, per foot, in the rows where MotionLib's
        ``ref_sole_gate`` is 1 (the reference's foot off the floor by the contact flag of set_ref_contact, in an
        off-the-floor run no longer than train.py's --sole_height_max_off_floor_time): min(h, min(h_ref, U)) / U, h the
        height of the foot's lowest collision-capsule point (clamped at 0, so a foot on the floor gets no slope from
        the term), h_ref the reference's (MotionLib.set_ref_sole_height), U = SOLE_HEIGHT_UNIT; summed over the feet,
        times w_sole and dt (``sole_pay``). Linear in the sole's height up to the reference's, nothing above it; at
        most w_sole dt per gated foot and step. With train.py's --sole_height_target_offset d > 0 (0, the default, is
        the term above), h_ref is lowered to h_ref - d and rows with h_ref <= d are not paid: min(h, h_ref - d, U) / U
        (MotionLib.ref_sole_target, ref_sole_gate). Like the contact term it is added in imagination only (train.py), so
        the simulator's evaluation reward stays the release's. With ``terms``, its unweighted pay is returned as
        "sole_pay". With train.py's --sole_height_min_reference_peak > 0, ``ref_sole_gate`` also leaves out each
        off-the-floor run in which the reference's sole stays below that height (MotionLib.set_ref_sole_height).

        Difference from the release code (train.py --asked_torque_penalty; ``w_torque = 0``, the default, leaves the
        reward above): ``w_torque`` > 0 subtracts, times w_torque and dt, the asked-torque charge at the state S at the
        end of the control (the state every other term reads): per joint, the torque the position actuator asks at S
        toward the target of action ``a`` (default pose + the encoder offset of the simulator context ``xi``, as
        TrackingSim.step_core forms it, + action scale x a), as a share of its effort limit, above ``self.torque_share``
        (``asked_torque_charge``; train.py --asked_torque_share); it needs ``xi``. It is added in imagination only
        (train.py), as the contact and sole-height terms are. With ``terms``, its unweighted charge is returned as
        "torque_charge".

        Difference from the release code (train.py --foot_descent_squared_speed_penalty;
        ``w_foot_descent_squared_speed = 0``, the default, leaves the reward above): ``w_foot_descent_squared_speed``
        > 0 subtracts, times that weight and dt, the foot-descent charge on the square of the foot's downward speed at
        the state S at the end of the control: per foot, the square of the downward speed of the foot's lowest
        collision-capsule point times a band factor, 1 at or below the floor and falling linearly to 0 at
        ``self.descent_band`` metres above it (``foot_descent_squared_speed_charge``, m^2/s^2; train.py
        --foot_descent_band). It is added in imagination only (train.py). With ``terms``, its unweighted charge is
        returned as "foot_descent_squared_speed_charge".

        Difference from the release code (train.py --foot_descent_speed_times_pelvis_descent_speed_penalty;
        ``w_foot_descent_speed_times_pelvis_descent_speed = 0``, the default, leaves the reward above):
        ``w_foot_descent_speed_times_pelvis_descent_speed`` > 0 subtracts, times that weight and dt, a foot-descent
        charge on the pelvis's and the foot's downward speeds at the state S at the end of the control: per foot, the
        downward speed of the pelvis origin in the world frame (S's root linear velocity, which is in the world frame)
        times the downward speed of the foot's lowest collision-capsule point times the same band factor
        (``foot_descent_speed_times_pelvis_descent_speed_charge``, m^2/s^2; train.py --foot_descent_band). It may be on
        together with the squared one; the feet's lowest points are then computed once for both. It is added in
        imagination only (train.py). With ``terms``, its unweighted charge is returned as
        "foot_descent_speed_times_pelvis_descent_speed_charge". A penalty's weight of 0 or less leaves it off."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rbp, rbR, rbv, rbw = m.ref_bodies(f)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), rbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), rbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((rbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((rbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], rbp[..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact, else the fixed 4.5 cm
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if w_sole > 0:  # difference from the release code (--sole_height_reward; off: this block is skipped)
            sole_pay = self._sole_pay(bp, bR, f)
            r = r + w_sole * sole_pay * CONTROL_DT
        if w_torque > 0:  # difference from the release code (--asked_torque_penalty; off: this block is skipped)
            torque_charge = self._asked_torque_charge(q, qd, a, xi)
            r = r - w_torque * torque_charge * CONTROL_DT
        # difference from the release code (--foot_descent_squared_speed_penalty,
        # --foot_descent_speed_times_pelvis_descent_speed_penalty; both off: skipped): the feet's lowest points, once
        w_squared, w_times_pelvis = w_foot_descent_squared_speed, w_foot_descent_speed_times_pelvis_descent_speed
        if w_squared > 0 or w_times_pelvis > 0:
            h, vz = self._lowest_sole_points(bp, bR, bv, bw)
        if w_squared > 0:  # difference from the release code (--foot_descent_squared_speed_penalty; off: skipped)
            squared_speed_charge = foot_descent_squared_speed_charge(h, vz, self.descent_band)
            r = r - w_squared * squared_speed_charge * CONTROL_DT
        # difference from the release code (--foot_descent_speed_times_pelvis_descent_speed_penalty; off: skipped)
        if w_times_pelvis > 0:
            times_pelvis_charge = foot_descent_speed_times_pelvis_descent_speed_charge(h, vz, v[..., 2],
                                                                                       self.descent_band)  # fmt: skip
            r = r - w_times_pelvis * times_pelvis_charge * CONTROL_DT
        # difference from the release code: the fork's terms' values
        if terms and (w_torque > 0 or w_squared > 0 or w_times_pelvis > 0):
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
                **({"sole_pay": sole_pay} if w_sole > 0 else {}),
                **({"torque_charge": torque_charge} if w_torque > 0 else {}),
                **({"foot_descent_squared_speed_charge": squared_speed_charge} if w_squared > 0 else {}),
                **({"foot_descent_speed_times_pelvis_descent_speed_charge": times_pelvis_charge}
                   if w_times_pelvis > 0 else {}),
            }
        if terms and w_sole > 0:  # difference from the release code (--sole_height_reward): the term's unweighted pay
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
                "sole_pay": sole_pay,
            }
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r

    def _sole_pay(self, bp, bR, f) -> torch.Tensor:
        """Difference from the release code (train.py --sole_height_reward): the sole-height term's unweighted pay of
        the tracked bodies bp, bR against reference frame f, summed over the feet (0 to the number of gated feet)."""
        ends, radius = self.sole_capsules
        h = sole_height(bp[..., self.feet, :], bR[..., self.feet, :, :], ends, radius).clamp(min=0.0)
        # MotionLib.set_ref_sole_height: the reference's sole height, clamped at 0, lowered by --sole_height_target_offset
        # where that is above 0 (difference from the release code; at 0, the default, it is ref_sole_height itself)
        h_ref = self.motion.ref_sole_target[f]
        gate = self.motion.ref_sole_gate[f]  # MotionLib.set_ref_sole_height: off the floor in a short enough run
        return (gate * torch.minimum(h, h_ref.clamp(max=SOLE_HEIGHT_UNIT)) / SOLE_HEIGHT_UNIT).sum(-1)

    def sole_pay(self, S, f) -> torch.Tensor:
        """Difference from the release code (train.py --sole_height_reward; the trainer logs it): ``_sole_pay`` of state
        S against reference frame f."""
        bp, bR, _, _ = self.kin.forward(*S)
        return self._sole_pay(bp, bR, f)

    def _asked_torque_charge(self, q, qd, a, xi) -> torch.Tensor:
        """Difference from the release code (train.py --asked_torque_penalty): ``asked_torque_charge`` at joint
        positions q and speeds qd toward the actuators' target of action a in simulator context xi."""
        # the actuator's target as TrackingSim.step_core forms it: default pose + encoder offset (xi) + scale x action
        target = self.default_q + xi[..., 1 : 1 + q.shape[-1]] + self.action_scale * a
        return asked_torque_charge(q, qd, target, self.actuator_gains, self.torque_share)

    def _lowest_sole_points(self, bp, bR, bv, bw) -> tuple[torch.Tensor, torch.Tensor]:
        """Difference from the release code (train.py --foot_descent_squared_speed_penalty,
        --foot_descent_speed_times_pelvis_descent_speed_penalty): ``sole_height_and_speed`` of the feet's lowest
        collision-capsule points, height h and vertical velocity vz, both (..., F), from the tracked bodies' kinematics
        bp, bR, bv, bw (Kinematics.forward); both foot-descent charges read them."""
        ends, radius = self.sole_capsules
        return sole_height_and_speed(bp[..., self.feet, :], bR[..., self.feet, :, :], bv[..., self.feet, :],
                                     bw[..., self.feet, :], ends, radius)  # fmt: skip

    def penalty_charges(self, S, a, xi) -> dict[str, torch.Tensor]:
        """Difference from the release code (train.py --asked_torque_penalty, --foot_descent_squared_speed_penalty,
        --foot_descent_speed_times_pelvis_descent_speed_penalty; the trainer logs them): the unweighted charges of the
        penalties that are on (``self.torque_on``, ``self.foot_descent_squared_speed_on``,
        ``self.foot_descent_speed_times_pelvis_descent_speed_on``, set by the trainer) at state S for action a and
        simulator context xi, by the names MDP.reward(terms=True) gives them. The pelvis's vertical velocity is the z of
        S's root linear velocity S[2], the pelvis origin's velocity in the world frame (TrackingSim.state reads it from
        the free joint, whose linear velocity MuJoCo gives in the world frame; the world model integrates it in the
        world frame), so no rotation is applied."""
        out = {}
        if self.torque_on:
            out["torque_charge"] = self._asked_torque_charge(S[4], S[5], a, xi)
        if self.foot_descent_squared_speed_on or self.foot_descent_speed_times_pelvis_descent_speed_on:
            h, vz = self._lowest_sole_points(*self.kin.forward(*S))
        if self.foot_descent_squared_speed_on:
            out["foot_descent_squared_speed_charge"] = foot_descent_squared_speed_charge(h, vz, self.descent_band)
        if self.foot_descent_speed_times_pelvis_descent_speed_on:
            charge = foot_descent_speed_times_pelvis_descent_speed_charge(h, vz, S[2][..., 2], self.descent_band)
            out["foot_descent_speed_times_pelvis_descent_speed_charge"] = charge
        return out

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def danger(self, S, f) -> torch.Tensor:
        """Danger ratio max(e_z / term_height, e_tilt / term_tilt) of the errors that ``termination`` tests (>= 1:
        terminated)."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return torch.maximum(e_z / self.cfg.term_height, e_tilt / self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04, scale: float = 1.0) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts; ``scale`` < 1 tightens both thresholds (train.py
        --imag_term_scale)."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - scale * self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - scale * self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.ref_bodies(f)[0] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)
