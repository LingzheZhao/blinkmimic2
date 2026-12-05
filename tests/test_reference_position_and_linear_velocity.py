"""The policy observation's reference root position and root linear velocity (train.py --obs_ref_pos_lin_vel,
MDP(ref_pos_lin_vel=True)): off by default, with the release's observation and noise bit for bit; on, the observation
gains, after its last term, R^T (root_p[f] - p) and R^T v, with uniform noise of SensingCfg.noise_ref_pos and
noise_lin_vel, and every tool reads the switch from the run.

train.py builds the simulator and trains once its options are parsed, so only its parser is read here; a training with
the switch needs a GPU."""

import ast
import copy
import dataclasses
import math
import os
import subprocess
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "tools")]
import rollouts  # noqa: E402
from synthetic import ROBOT, library  # noqa: E402

import blinkmimic2  # noqa: E402
from blinkmimic2.dr import XiLayout  # noqa: E402
from blinkmimic2.env import PHYSICS_DT  # noqa: E402
from blinkmimic2.mdp import MDP, mdp_kwargs, obs_dim  # noqa: E402
from blinkmimic2.networks import Policy  # noqa: E402
from blinkmimic2.rotations import mat_to_6d, mm3, mv3, so3_exp  # noqa: E402
from blinkmimic2.sensing import ObsPipeline, SensingCfg, obs_noise  # noqa: E402

KIN, MOTION, OFF = library()
J, ROWS = ROBOT.num_joints, MOTION.num_frames
DEFAULT_Q = torch.tensor(ROBOT.default_joint_pos_list())
LAYOUT = XiLayout(ROBOT, "cpu")
ON = MDP(KIN, MOTION, DEFAULT_Q, LAYOUT.dim, ROBOT.sensing, ref_pos_lin_vel=True)
N = 64


def release_obs(mdp, S, a_prev, xi, f):
    """The release's MDP.obs, written out."""
    p, R, v, w, q, qd = S
    Rt = R.transpose(-1, -2)
    dq0 = xi[..., 1 : 1 + q.shape[-1]]
    g_b = -R[..., 2, :]
    rel = mat_to_6d(mm3(Rt, mdp.motion.root_R[f]))
    return torch.cat((q - mdp.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel), -1)


def release_noise(cfg, J):
    """The release's obs_noise, written out."""
    return torch.cat((torch.full((J,), cfg.noise_joint_pos), torch.full((J,), cfg.noise_joint_vel),
                      torch.full((3,), cfg.noise_ang_vel), torch.full((3,), cfg.noise_gravity), torch.zeros(J),
                      torch.full((6,), cfg.noise_ref_ori)))  # fmt: skip


def states(seed: int, n: int = N):
    """Random states near the synthetic rows, an action, xi and command rows."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    f = torch.randint(0, ROWS, (n,), generator=g)
    p = MOTION.root_p[f] + 0.3 * r(n, 3)
    R = so3_exp(r(n, 3))
    S = (p, R, r(n, 3), r(n, 3), MOTION.q[f] + 0.1 * r(n, J), r(n, J))
    return S, r(n, J), r(n, LAYOUT.dim), f


def rot_z(a: float) -> torch.Tensor:
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class TestOff(unittest.TestCase):
    def test_the_observation_and_its_width_are_the_release_s(self):
        self.assertEqual((obs_dim(J), OFF.obs_dim, OFF.ref_pos_lin_vel), (3 * J + 12, 3 * J + 12, False))
        for seed in range(3):
            S, a, xi, f = states(seed)
            o = OFF.obs(S, a, xi, f)
            self.assertTrue(torch.equal(o, release_obs(OFF, S, a, xi, f)))

    def test_the_noise_is_the_release_s(self):
        self.assertTrue(torch.equal(obs_noise(ROBOT.sensing, J), release_noise(ROBOT.sensing, J)))
        self.assertTrue(torch.equal(OFF.obs_noise, release_noise(ROBOT.sensing, J)))
        S, a, xi, f = states(4)
        o = OFF.obs(S, a, xi, f)
        torch.manual_seed(7)
        noisy = OFF.add_noise(o)
        after = torch.rand(1)
        torch.manual_seed(7)
        want = o + (2 * torch.rand_like(o) - 1) * release_noise(ROBOT.sensing, J)
        self.assertTrue(torch.equal(noisy, want))
        self.assertTrue(torch.equal(after, torch.rand(1)))  # the same number of draws

    def test_a_run_without_the_key_is_off(self):
        self.assertEqual(mdp_kwargs({}), {"ref_pos_lin_vel": False})
        stored = {"robot": "mjlab_g1", "hist": 5, "goal_frames": 5, "pi_ref_skip": False, "amp": "bf16"}
        self.assertEqual(mdp_kwargs(stored), {"ref_pos_lin_vel": False})
        self.assertEqual(mdp_kwargs({**stored, "obs_ref_pos_lin_vel": False}), {"ref_pos_lin_vel": False})
        self.assertEqual(mdp_kwargs({**stored, "obs_ref_pos_lin_vel": True}), {"ref_pos_lin_vel": True})
        mdp = MDP(KIN, MOTION, DEFAULT_Q, LAYOUT.dim, ROBOT.sensing, **mdp_kwargs(stored))
        self.assertEqual(mdp.obs_dim, 3 * J + 12)

    def test_the_flag_is_off_by_default(self):
        with open(os.path.join(os.path.dirname(blinkmimic2.__file__), "train.py")) as fh:
            tree = ast.parse(fh.read())
        calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and getattr(c.func, "attr", None) == "add_argument"
                 and c.args and getattr(c.args[0], "value", None) == "--obs_ref_pos_lin_vel"]  # fmt: skip
        self.assertEqual(len(calls), 1)
        kw = {k.arg: k.value for k in calls[0].keywords}
        self.assertIs(kw["default"].value, False)
        self.assertEqual(ast.unparse(kw["action"]), "argparse.BooleanOptionalAction")
        r = subprocess.run([sys.executable, "-m", "blinkmimic2.train", "--help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("--obs_ref_pos_lin_vel, --no-obs_ref_pos_lin_vel", r.stdout)


class TestOn(unittest.TestCase):
    def test_six_values_after_the_release_s_observation(self):
        self.assertEqual((obs_dim(J, True), ON.obs_dim), (3 * J + 18, 3 * J + 18))
        S, a, xi, f = states(5)
        o = ON.obs(S, a, xi, f)
        self.assertEqual(o.shape, (N, 3 * J + 18))
        self.assertTrue(torch.equal(o[:, : 3 * J + 12], OFF.obs(S, a, xi, f)))
        p, R, v = S[0], S[1], S[2]
        Rt = R.transpose(-1, -2)
        torch.testing.assert_close(o[:, -6:-3], (Rt @ (MOTION.root_p[f] - p).unsqueeze(-1)).squeeze(-1))
        torch.testing.assert_close(o[:, -3:], (Rt @ v.unsqueeze(-1)).squeeze(-1))

    def test_zero_at_the_reference_state_of_its_row(self):
        f = torch.arange(ROWS)
        S = MOTION.ref_state(f)
        o = ON.obs(S, torch.zeros(ROWS, J), torch.zeros(ROWS, LAYOUT.dim), f)
        self.assertTrue(torch.equal(o[:, -6:-3], torch.zeros(ROWS, 3)))

    def test_a_shifted_body(self):
        f = torch.arange(ROWS)
        S = MOTION.ref_state(f)
        d = torch.tensor([0.3, -0.2, 0.05])
        shifted = (S[0] + d, *S[1:])
        o = ON.obs(shifted, torch.zeros(ROWS, J), torch.zeros(ROWS, LAYOUT.dim), f)
        torch.testing.assert_close(o[:, -6:-3], -(S[1].transpose(-1, -2) @ d))

    def test_a_common_turn_about_z_and_translation_changes_nothing(self):
        S, a, xi, f = states(6)
        Rz, t = rot_z(0.7), torch.tensor([1.5, -2.0, 0.3])
        turned = copy.copy(MOTION)  # the synthetic library with its reference roots turned and moved
        turned.root_p, turned.root_R = MOTION.root_p @ Rz.T + t, Rz @ MOTION.root_R
        mdp = MDP(KIN, turned, DEFAULT_Q, LAYOUT.dim, ROBOT.sensing, ref_pos_lin_vel=True)
        p, R, v, w, q, qd = S
        S2 = (p @ Rz.T + t, Rz @ R, v @ Rz.T, w @ Rz.T, q, qd)
        torch.testing.assert_close(mdp.obs(S2, a, xi, f), ON.obs(S, a, xi, f), atol=2e-6, rtol=1e-5)

    def test_hand_made_values(self):
        R = rot_z(math.pi / 2).round().unsqueeze(0)  # x to y
        f = torch.tensor([3])
        p = MOTION.root_p[f] - torch.tensor([0.25, 0.0, 0.0])
        S = (p, R, torch.tensor([[1.0, 0.0, 0.0]]), torch.zeros(1, 3), MOTION.q[f], torch.zeros(1, J))
        o = ON.obs(S, torch.zeros(1, J), torch.zeros(1, LAYOUT.dim), f)
        torch.testing.assert_close(o[0, -6:-3], torch.tensor([0.0, -0.25, 0.0]))
        self.assertTrue(torch.equal(o[0, -3:], torch.tensor([0.0, -1.0, 0.0])))

    def test_noise(self):
        self.assertEqual((SensingCfg().noise_ref_pos, SensingCfg().noise_lin_vel), (0.25, 0.5))
        want = torch.cat((release_noise(ROBOT.sensing, J), torch.full((3,), 0.25), torch.full((3,), 0.5)))
        self.assertTrue(torch.equal(ON.obs_noise, want))
        S, a, xi, f = states(8, 4096)
        o = ON.obs(S, a, xi, f)
        torch.manual_seed(9)
        noisy = ON.add_noise(o)
        after = torch.rand(1)
        torch.manual_seed(9)
        self.assertTrue(torch.equal(noisy, o + (2 * torch.rand(4096, 3 * J + 18) - 1) * want))
        self.assertTrue(torch.equal(after, torch.rand(1)))  # one draw per entry of the wider observation
        dev = (noisy - o).abs()
        self.assertLessEqual(dev[:, -6:-3].max().item(), 0.25 + 1e-6)
        self.assertLessEqual(dev[:, -3:].max().item(), 0.5 + 1e-6)
        self.assertGreater(dev[:, -6:-3].max().item(), 0.24)
        self.assertGreater(dev[:, -3:].max().item(), 0.49)

    def test_a_policy_loads_only_the_weights_of_its_width(self):
        g = MOTION.goal_dim(4)
        off = Policy(OFF.obs_dim, g, J, hist=3, enc_hidden=(16,), dec_hidden=(16,))
        on = Policy(ON.obs_dim, g, J, hist=3, enc_hidden=(16,), dec_hidden=(16,))
        with self.assertRaises(RuntimeError):
            off.load_state_dict(on.state_dict())
        with self.assertRaises(RuntimeError):
            on.load_state_dict(off.state_dict())

    def test_stateful_sensing_is_refused(self):
        stateful = dataclasses.replace(ROBOT, sensing=SensingCfg(delay_hold_prob=0.5))
        on = MDP(KIN, MOTION, DEFAULT_Q, LAYOUT.dim, stateful.sensing, ref_pos_lin_vel=True)
        with self.assertRaisesRegex(ValueError, "stateless"):
            ObsPipeline(stateful, on, LAYOUT, "cpu", PHYSICS_DT)
        off = MDP(KIN, MOTION, DEFAULT_Q, LAYOUT.dim, stateful.sensing)
        self.assertTrue(ObsPipeline(stateful, off, LAYOUT, "cpu", PHYSICS_DT).stateful)
        self.assertFalse(ObsPipeline(ROBOT, ON, LAYOUT, "cpu", PHYSICS_DT).stateful)


class TestBuilders(unittest.TestCase):
    # each file of src/blinkmimic2 and tools that builds an MDP, with the run arguments it passes to mdp_kwargs
    BUILDERS = {"src/blinkmimic2/train.py": "vars(args)", "tools/eval_metrics.py": "a0", "tools/evaluate.py": "_run_args",
                "tools/mujoco_rollouts.py": "a_", "tools/play_onnx.py": "run_args", "tools/record_clips.py": "_run_args",
                "tools/rollouts.py": "a_"}  # fmt: skip

    def test_every_mdp_builder_reads_the_run_s_key(self):
        root = os.path.dirname(HERE)
        found = {}
        for folder in ("src/blinkmimic2", "tools"):
            for dirpath, _, names in os.walk(os.path.join(root, folder)):
                for name in sorted(n for n in names if n.endswith(".py")):
                    path = os.path.join(dirpath, name)
                    with open(path) as fh:
                        tree = ast.parse(fh.read())
                    for node in ast.walk(tree):
                        if isinstance(node, ast.ImportFrom):
                            self.assertFalse([a for a in node.names if a.name == "MDP" and a.asname], path)
                    calls = [c for c in ast.walk(tree) if isinstance(c, ast.Call)
                             and (getattr(c.func, "id", None) == "MDP" or getattr(c.func, "attr", None) == "MDP")]  # fmt: skip
                    if calls:
                        found[os.path.relpath(path, root)] = calls
        self.assertEqual(sorted(found), sorted(self.BUILDERS))
        for rel, calls in found.items():
            self.assertEqual(len(calls), 1, rel)
            unpacked = [k.value for k in calls[0].keywords if k.arg is None]
            self.assertEqual(len(unpacked), 1, rel)
            self.assertEqual(ast.unparse(unpacked[0]), f"mdp_kwargs({self.BUILDERS[rel]})", rel)


class Recording:
    """A policy of the wider observation that records the width of every history it is given."""

    hist = 3

    def __init__(self):
        self.pi = Policy(ON.obs_dim, MOTION.goal_dim(4), J, hist=3, enc_hidden=(16,), dec_hidden=(16,)).eval()
        self.widths = []

    def __call__(self, hist, goal):
        self.widths.append(tuple(hist.shape))
        return self.pi(hist, goal)


class StandIn:
    """Stand-in for rollouts.Simulator (as tests/test_rollouts.py's) that observes with the wider observation."""

    def __init__(self, T: int):
        self.T, self.S = T, None

    def place(self, ids, command_row, body_row, uniforms):
        ref = tuple(x.clone() for x in MOTION.ref_state(body_row))
        if self.S is None:
            self.S = tuple(torch.zeros(self.T, *x.shape[1:]) for x in ref)
        for x, y in zip(self.S, ref):
            x[ids] = y

    def state(self):
        return tuple(x.clone() for x in self.S)

    def observe(self, command_row):
        return ON.obs(self.S, torch.zeros(self.T, J), torch.zeros(self.T, LAYOUT.dim), command_row)

    def push(self, ids, velocity_xy):
        self.S[2][ids, :2] += velocity_xy

    def step(self, action, command_row):
        p, R, v, w, q, qd = self.S
        self.S = (p + 0.02 * v + 0.01, R, v, w, q + 0.02 * action, qd)
        zero = torch.zeros(self.T, dtype=torch.long)
        return self.state(), {"contacts": zero, "constraint_rows": zero, "contacts_beyond_capacity": zero == 1,
                              "rows_beyond_capacity": zero == 1}  # fmt: skip


class TestRollOut(unittest.TestCase):
    def test_the_histories_have_the_wider_observation(self):
        tr = rollouts.read_scene({"trials": [{"command_row": 1}, {"command_row": 7}]}, ROWS, J, 4)
        policy = Recording()
        rec = rollouts.roll_out(StandIn(2), policy, 4, ON, tr, 4, False)
        self.assertEqual(policy.widths, [(2, 3, 3 * J + 18)] * 4)
        self.assertEqual(rec["action"].shape, (4, 2, J))


if __name__ == "__main__":
    unittest.main()
