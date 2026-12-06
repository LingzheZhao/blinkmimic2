"""src/blinkmimic2/model_based.py on the CPU with a generated library of three 60-row clips: the imagined rollout under
a policy callback (its inputs, the previous actions, the observation history and the gradient through the horizon),
and the imagination starts with enough frames left in their clip."""

import os
import sys
import unittest

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthetic import ROBOT  # noqa: E402

from blinkmimic2 import model_based  # noqa: E402
from blinkmimic2.buffer import ReplayBuffer  # noqa: E402
from blinkmimic2.dr import XiLayout  # noqa: E402
from blinkmimic2.kinematics import Kinematics  # noqa: E402
from blinkmimic2.mdp import MDP, flatten_state  # noqa: E402
from blinkmimic2.motion import CONTROL_DT, MotionLib  # noqa: E402
from blinkmimic2.networks import WorldModel  # noqa: E402

J = ROBOT.num_joints
ROWS = 60


def setUpModule():
    torch.set_num_threads(1)


def library():
    """(motion library, MDP, xi layout) of three clips of ROWS rows: walking along x while turning, joints oscillating."""
    kin = Kinematics(ROBOT, "cpu")
    q0 = torch.tensor(ROBOT.default_joint_pos_list())
    t = torch.arange(ROWS, dtype=torch.float32)
    ps, qs, js = [], [], []
    for c in range(3):
        ps.append(torch.stack((0.01 * (c + 1) * t, torch.zeros(ROWS), torch.full((ROWS,), 0.76)), -1))
        yaw = 0.003 * (c + 1) * t
        qs.append(torch.stack((torch.cos(yaw / 2), torch.zeros(ROWS), torch.zeros(ROWS), torch.sin(yaw / 2)), -1))
        js.append(q0 + 0.1 * torch.sin(0.2 * t + c).unsqueeze(-1) * torch.linspace(-1, 1, J))
    motion = MotionLib.from_clips(["a", "b", "c"], ps, qs, js, kin, "cpu")
    layout = XiLayout(ROBOT, "cpu")
    return motion, MDP(kin, motion, q0, layout.dim, ROBOT.sensing), layout


class TestImagine(unittest.TestCase):
    def test_rollout_under_a_callback(self):
        torch.manual_seed(0)
        motion, mdp, layout = library()
        wm = WorldModel(J, layout.dim, use_prev_action=True, hidden=(16, 16, 16), structured=True, dt=CONTROL_DT)
        with torch.no_grad():  # the zero-initialized last layer would make the next state ignore the action
            wm.net[-1].weight.normal_(0.0, 0.05)
        B, hist, H = 5, 3, 4
        f0 = motion.clip_start[torch.arange(B) % 3] + 10 * torch.arange(B)
        S0 = tuple(x.clone().requires_grad_(True) for x in motion.ref_state(f0))
        xi = layout.center + layout.scale * (2 * torch.rand(B, layout.dim) - 1)
        a_prev0 = (0.1 * torch.randn(B, J)).requires_grad_(True)
        o0 = mdp.add_noise(mdp.obs(tuple(x.detach() for x in S0), a_prev0.detach(), xi, f0))  # a constant history
        o_hist0 = o0.unsqueeze(1).repeat(1, hist, 1)
        lin = nn.Linear(mdp.obs_dim, J)
        seen = []

        def policy(o_hist, f, S):
            seen.append((o_hist, f, S))
            return lin(o_hist[:, -1]) + 0 * S[0].sum(-1, keepdim=True)

        torch.manual_seed(1)
        Ss, As, Aps, Fs = model_based.imagine(policy, wm, mdp, S0, o_hist0, a_prev0, f0, xi, layout.normalize(xi), H)
        self.assertEqual([len(x) for x in (Ss, As, Aps, Fs, seen)], [H] * 5)
        for t, (o_hist, f, S) in enumerate(seen):
            self.assertTrue(torch.equal(f, f0 + t))
            self.assertTrue(torch.equal(Fs[t], f0 + t + 1))
            self.assertTrue(all(x is y for x, y in zip(S, S0 if t == 0 else Ss[t - 1])))
            self.assertIs(Aps[t], a_prev0 if t == 0 else As[t - 1])
        self.assertIs(seen[0][0], o_hist0)
        # the history row appended after control t is the noisy observation of the reached state, the same draws
        torch.manual_seed(1)
        for t in range(H - 1):
            o = mdp.add_noise(mdp.obs(Ss[t], As[t], xi, Fs[t]))
            self.assertTrue(torch.equal(seen[t + 1][0][:, -1], o))
            self.assertTrue(torch.equal(seen[t + 1][0][:, :-1], seen[t][0][:, 1:]))
            self.assertIsNotNone(seen[t + 1][0].grad_fn)
        # each reached state is the world model's step from the previous one under the action and the previous action
        with torch.no_grad():
            for t in range(H):
                ref = wm.step(S0 if t == 0 else Ss[t - 1], As[t], Aps[t], layout.normalize(xi))
                for i, (x, y) in enumerate(zip(Ss[t], ref, strict=True)):
                    self.assertTrue(torch.equal(x, y), (t, i))
        # nothing is detached: the last state depends on the start state and the start's previous action through the
        # world model alone (the start history is constant)
        gs = torch.autograd.grad(Ss[-1][0].sum() + Ss[-1][4].sum(), (S0[4], a_prev0), retain_graph=True,
                                 allow_unused=True)  # fmt: skip
        for g, what in zip(gs, ("S0[4]", "a_prev0")):
            self.assertIsNotNone(g, what)
            self.assertGreater(g.abs().max().item(), 0.0, what)
        # the last action depends on the earlier ones through the world model and the observations
        g_all = torch.autograd.grad(As[-1].sum(), lin.weight)[0]
        g_last = torch.autograd.grad(lin(seen[-1][0].detach()[:, -1]).sum(), lin.weight)[0]
        self.assertTrue(torch.isfinite(g_all).all())
        self.assertGreater((g_all - g_last).abs().max().item(), 1e-6 * g_last.abs().max().item())


class TestValidStarts(unittest.TestCase):
    def test_starts_have_the_horizon_left_in_their_clip(self):
        torch.manual_seed(0)
        motion, _, layout = library()
        T, N, hist, horizon, B = 40, 6, 3, 8, 32
        buffer = ReplayBuffer(T, N, "cpu", J, layout.dim)
        f = motion.clip_start[torch.arange(N) % 3] + 9 * torch.arange(N)
        ep_step = torch.zeros(N, dtype=torch.int32)
        for _ in range(T):  # each world follows its clip, restarting at the clip's first row after its last
            end = motion.clip_end[motion.clip_id[f]]
            done = f == end
            s = flatten_state(motion.ref_state(f))
            buffer.add({"s": s, "s1": s, "a": torch.zeros(N, J), "a_prev": torch.zeros(N, J),
                        "xi": layout.center.expand(N, -1), "r": torch.zeros(N), "f": f, "ep_step": ep_step,
                        "done": done, "cut": done})  # fmt: skip
            f = torch.where(done, motion.clip_start[motion.clip_id[f]], f + 1)
            ep_step = torch.where(done, 0, ep_step + 1).int()
        stored = buffer.data["f"]
        self.assertTrue((stored + horizon > motion.clip_end[motion.clip_id[stored]]).any())

        torch.manual_seed(1)
        cand, cand_h = buffer.sample_starts(2 * B, hist, 0.0, 0.5)
        ok = cand["f"] + horizon <= motion.clip_end[motion.clip_id[cand["f"]]]
        self.assertGreaterEqual(int(ok.sum()), B)
        self.assertFalse(ok[:B].all())  # the draw order alone would keep invalid starts
        torch.manual_seed(1)
        s, h = model_based.sample_valid_starts(buffer, B, hist, horizon, motion)
        self.assertEqual(len(s["f"]), B)
        self.assertTrue((s["f"] + horizon <= motion.clip_end[motion.clip_id[s["f"]]]).all())
        for k in s:  # the valid candidates in draw order, with their history rows
            self.assertTrue(torch.equal(s[k], cand[k][ok][:B]), k)
        for k in h:
            self.assertTrue(torch.equal(h[k], cand_h[k][ok][:B]), k)
        self.assertTrue(torch.equal(h["f"][:, -1], s["f"]))


if __name__ == "__main__":
    unittest.main()
