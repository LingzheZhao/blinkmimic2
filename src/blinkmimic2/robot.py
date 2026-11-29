"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``blinkmimic2/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from dataclasses import field
from typing import Callable

import numpy as np
from mjlab.entity import EntityCfg

from .dr import DomainRandCfg
from .sensing import SensingCfg

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J) in joint_names order, fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    """Robot MJCF; the simulated entity and the torch FK are both built from it."""
    joint_names: tuple[str, ...]
    """Actuated joints in motion-file / action order (must equal the MJCF joint order)."""
    tracked_bodies: tuple[str, ...]
    """Bodies in the tracking reward; the first one is the root (anchor) body."""
    default_joint_pos: dict[str, float]
    """Regex -> nominal joint position; actions are offsets from it."""
    action_scale: dict[str, float]
    """Joint name -> action scale (rad per unit action)."""
    com_body: str
    """Body whose center of mass is randomized (part of the sim context xi)."""
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg)
    """Simulator randomization (default: the paper's G1 setup)."""
    sensing: SensingCfg = field(default_factory=SensingCfg)
    """How the policy observation is sensed (default: true state plus Table A.1 noise)."""
    njmax: int = 500
    nconmax: int = 128
    """MuJoCo-Warp constraint / contact capacity per world."""
    solver: tuple[int, int, float, int] = (100, 50, 1e-6, 35)
    """Newton solver iterations, line-search iterations, tolerance and CCD iterations."""

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        out = []
        for name in self.joint_names:
            val = 0.0
            for pat, v in self.default_joint_pos.items():
                if re.fullmatch(pat, name):
                    val = v
            out.append(val)
        return out

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        art = self.robot_cfg().articulation
        return art is not None and any(act.delay_max_lag > 0 for act in art.actuators)


def joint_actuator_gains(robot: RobotSpec) -> tuple[list[float], list[float], list[float]]:
    """Difference from the release code (train.py --asked_torque_penalty; the release has no such function): the
    position gain kp, damping gain kd and effort limit of the actuator of each joint, in ``joint_names`` order, from the
    robot's actuator configurations (``robot_cfg().articulation.actuators``, from which the simulated entity builds its
    MuJoCo position actuators: torque kp (target - q) - kd qd, clipped at the effort limit). A joint that no actuator
    or more than one actuator names, or whose actuator has no stiffness, damping and effort limit, has no gains to read
    and raises."""
    acts = robot.robot_cfg().articulation.actuators
    kp, kd, limit = [], [], []
    for name in robot.joint_names:
        found = [act for act in acts if any(re.fullmatch(p, name) for p in act.target_names_expr)]
        if len(found) != 1:
            raise ValueError(f"joint {name}: {len(found)} actuators name it")
        act = found[0]
        values = [getattr(act, k, None) for k in ("stiffness", "damping", "effort_limit")]
        if any(v is None for v in values) or values[0] <= 0 or values[1] < 0 or values[2] <= 0:
            raise ValueError(f"joint {name}: actuator {type(act).__name__} has no position gains and effort limit")
        kp.append(float(values[0])), kd.append(float(values[1])), limit.append(float(values[2]))
    return kp, kd, limit


def get_robot(name: str) -> RobotSpec:
    """Load ``blinkmimic2.<name>.<name>_constants.SPEC``."""
    return importlib.import_module(f"blinkmimic2.{name}.{name}_constants").SPEC
