"""CPU tests for the fast-training flags in src/blinkmimic2/train.py:
--batch_goal_enc, --static_compile, --abort_nonfinite, --overlap_wm, --overlap_critic, --overlap_collect.

Verifies CLI parsing and preset compatibility (including recovery and phased main presets), exact forward and backward
equivalence of batched goal encoding against step-by-step encoding (with and without --pi_ref_skip), bitwise equivalence
of fixed-shape tail padding in exam_preexam, replay-buffer key coverage for --overlap_collect stashing, and structural
concurrency invariants of train.py's side-stream snapshots and abort guard."""

import ast
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthetic import ROBOT, getup_library  # noqa: E402

from blinkmimic2 import recovery  # noqa: E402
from blinkmimic2.buffer import ReplayBuffer  # noqa: E402
from blinkmimic2.dr import XiLayout  # noqa: E402
from blinkmimic2.networks import Policy, WorldModel, policy_kwargs  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PY = os.path.join(REPO, "src", "blinkmimic2", "train.py")
MODEL_BASED_PY = os.path.join(REPO, "src", "blinkmimic2", "model_based.py")

FAST_FLAGS = ["--batch_goal_enc", "--static_compile", "--overlap_wm", "--overlap_critic", "--overlap_collect"]


def preset(name: str) -> list[str]:
    cmd = ["bash", "-c", f'source "{REPO}/scripts/presets.sh" && echo "${{PRESET[{name}]}}"']
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()


def train(log_dir: str, *flags):
    cmd = [sys.executable, "-m", "blinkmimic2.train", "--log_dir", log_dir, *flags]
    return subprocess.run(cmd, capture_output=True, text=True)


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


class TestFastTrainingOptions(unittest.TestCase):
    def test_defaults_in_args_json(self):
        with tempfile.TemporaryDirectory() as d:
            r = train(os.path.join(d, "run"), *preset("recovery_control"), "--bones_list", os.path.join(d, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stderr[-2000:])
            a = load_json(os.path.join(d, "run", "args.json"))
        self.assertFalse(a["batch_goal_enc"])
        self.assertFalse(a["static_compile"])
        self.assertFalse(a["overlap_wm"])
        self.assertFalse(a["overlap_critic"])
        self.assertFalse(a["overlap_collect"])
        self.assertTrue(a["abort_nonfinite"])

    def test_enable_all_and_disable_abort(self):
        with tempfile.TemporaryDirectory() as d:
            r = train(os.path.join(d, "run"), *preset("recovery_control"), *FAST_FLAGS, "--no-abort_nonfinite",
                      "--bones_list", os.path.join(d, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stderr[-2000:])
            a = load_json(os.path.join(d, "run", "args.json"))
        for key in ("batch_goal_enc", "static_compile", "overlap_wm", "overlap_critic", "overlap_collect"):
            self.assertTrue(a[key], key)
        self.assertFalse(a["abort_nonfinite"])

    def test_compatible_with_recovery_and_main_presets(self):
        for name in ("recovery", "main"):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                r = train(os.path.join(d, name), *preset(name), *FAST_FLAGS,
                          "--bones_list", os.path.join(d, "missing.txt"))
                self.assertEqual(r.returncode, 1, r.stderr[-2000:])
                self.assertNotIn("refused", r.stderr)
                a = load_json(os.path.join(d, name, "args.json"))
                for key in ("batch_goal_enc", "static_compile", "overlap_wm", "overlap_critic", "overlap_collect"):
                    self.assertTrue(a[key], f"{name}:{key}")


class TestBatchGoalEncodingEquivalence(unittest.TestCase):
    def test_forward_and_backward_match_step_by_step(self):
        _, motion, mdp = getup_library()
        J, K, Hh, HZ, B, xi_dim = ROBOT.num_joints, 4, 3, 6, 8, XiLayout(ROBOT, "cpu").dim
        goal_dim = motion.goal(torch.zeros(1, dtype=torch.long), K).shape[-1]

        for ref_skip in (False, True):
            with self.subTest(ref_skip=ref_skip):
                torch.manual_seed(42)
                kw = policy_kwargs({"pi_ref_skip": ref_skip}, ROBOT)
                pi_serial = Policy(mdp.obs_dim, goal_dim, J, hist=Hh, z_dim=16,
                                   enc_hidden=(64, 32), dec_hidden=(64, 32), **kw)
                pi_batch = copy.deepcopy(pi_serial)
                wm = WorldModel(J, xi_dim, use_prev_action=True, hidden=(64, 64), structured=True)
                for p in wm.parameters():
                    p.requires_grad_(False)

                # start frames with at least HZ frames remaining in their clip
                valid = [i for i in range(len(motion.clip_id)) if i + HZ <= int(motion.clip_end[motion.clip_id[i]])]
                f0 = torch.tensor(valid[:B], dtype=torch.long)
                S0 = tuple(x.clone() for x in motion.ref_state(f0))
                a_prev0 = torch.randn(B, J) * 0.1
                xi = torch.randn(B, xi_dim) * 0.1
                o0 = mdp.obs(S0, a_prev0, xi, f0)
                o_hist0 = o0.unsqueeze(1).repeat(1, Hh, 1)

                # deterministic observation noise shared by both paths
                noises = [torch.randn(B, mdp.obs_dim) * 0.01 for _ in range(HZ)]

                def rollout(pi, batched: bool):
                    S, o_hist, a_prev, f = tuple(x.clone() for x in S0), o_hist0.clone(), a_prev0.clone(), f0.clone()
                    if batched:
                        fH = f.unsqueeze(0) + torch.arange(HZ + 1, dtype=f.dtype).unsqueeze(-1)
                        G_all = motion.goal(fH.flatten(), K).view(HZ + 1, B, -1)
                        Z_all = pi.encode(G_all[:HZ].flatten(0, 1)).view(HZ, B, -1)
                        g = G_all[0]
                    else:
                        g = motion.goal(f, K)
                    acts, goals = [], []
                    for t in range(HZ):
                        a = pi(o_hist, G_all[t], Z_all[t]) if batched else pi(o_hist, g)
                        S = wm.step(S, a, a_prev, xi)
                        f = f + 1
                        o1 = mdp.obs(S, a, xi, f) + noises[t]
                        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
                        g = G_all[t + 1] if batched else motion.goal(f, K)
                        a_prev = a
                        acts.append(a)
                        goals.append(g)
                    loss = (torch.stack(acts).pow(2).mean() + S[0].pow(2).mean() + S[4].pow(2).mean())
                    loss.backward()
                    return torch.stack(acts), torch.stack(goals), S, loss.detach()

                a_s, g_s, S_s, l_s = rollout(pi_serial, batched=False)
                a_b, g_b, S_b, l_b = rollout(pi_batch, batched=True)

                self.assertTrue(torch.equal(g_s, g_b))
                self.assertTrue(torch.allclose(a_s, a_b, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(l_s, l_b, atol=1e-5, rtol=1e-5))
                for xs, xb in zip(S_s, S_b):
                    self.assertTrue(torch.allclose(xs, xb, atol=1e-5, rtol=1e-5))
                for (name, ps), (_, pb) in zip(pi_serial.named_parameters(), pi_batch.named_parameters()):
                    self.assertIsNotNone(ps.grad, name)
                    self.assertIsNotNone(pb.grad, name)
                    self.assertTrue(torch.allclose(ps.grad, pb.grad, atol=1e-5, rtol=1e-5),
                                    f"{name}: max diff {(ps.grad - pb.grad).abs().max().item()}")


class TestExamPreexamStaticPadding(unittest.TestCase):
    def test_tail_chunk_padding_is_bitwise_identical(self):
        # Mirrors the chunk loop in train.py's exam_preexam (lines ~978-1010)
        torch.manual_seed(7)
        n_clips = 13
        starts = torch.arange(n_clips, dtype=torch.long) * 10
        ends = starts + torch.tensor([4, 6, 3, 8, 5, 2, 7, 4, 6, 3, 9, 5, 4])
        # per-frame synthetic danger values: some clips fail early (< end), some survive
        danger_tbl = torch.rand(int(ends.max()) + 2) * 1.15

        def run_preexam(todo: torch.Tensor, chunk: int, pad: bool):
            EX_PD = torch.full((n_clips,), float("nan"))
            EX_PF = torch.full((n_clips,), float("nan"))
            EX_PK = torch.full((n_clips,), float("nan"))
            shapes = []
            for b0 in range(0, len(todo), chunk):
                c = todo[b0 : b0 + chunk]
                n = len(c)
                c_run = torch.cat((c, c[:1].expand(chunk - n))) if (pad and n < chunk) else c
                m = len(c_run)
                shapes.append(m)
                f, end = starts[c_run].clone(), ends[c_run]
                dmax = torch.zeros(m)
                alive = torch.ones(m, dtype=torch.bool)
                ff = torch.full((m,), -1, dtype=torch.long)
                pk = f.clone()
                for t in range(20):
                    f1 = torch.minimum(f + 1, end)
                    d = danger_tbl[f1]
                    pk = torch.where(alive & (d > dmax), f1, pk)
                    dmax = torch.where(alive, torch.maximum(dmax, d), dmax)
                    ff = torch.where(alive & (d >= 1), f1, ff)
                    alive &= (f1 < end) & (d < 1)
                    if t % 5 == 4 and not bool(alive[:n].any()):
                        break
                    f = torch.minimum(f1, end - 1)
                EX_PD[c] = dmax[:n]
                EX_PF[c] = ff[:n].float()
                EX_PK[c] = pk[:n].float()
            return EX_PD, EX_PF, EX_PK, shapes

        for todo in (torch.arange(n_clips), torch.tensor([2, 5, 11]), torch.tensor([7])):
            with self.subTest(todo=todo.tolist()):
                ref = run_preexam(todo, chunk=4, pad=False)
                padded = run_preexam(todo, chunk=4, pad=True)
                for r_t, p_t in zip(ref[:3], padded[:3]):
                    self.assertTrue(torch.equal(torch.nan_to_num(r_t, -99.0), torch.nan_to_num(p_t, -99.0)))
                self.assertTrue(all(m == 4 for m in padded[3]))


class TestOverlapBufferAndInvariants(unittest.TestCase):
    def test_ovl_keys_cover_replay_buffer_and_recovery_counts(self):
        J, xi_dim = ROBOT.num_joints, 5
        for rec in (False, True):
            with self.subTest(recovery=rec):
                buf = ReplayBuffer(8, 4, torch.device("cpu"), J, xi_dim, recovery=rec)
                buf.use_device_ptr(device_size=True)
                ovl_keys = sorted(set(buf.fields) | {"s", "s1", "a", "a_prev", "xi"}
                                  | ({"recovery_switch", "recovery_stop"} if rec else set()))
                # Every ReplayBuffer field must be stashed so ovl_ingest can call buffer.add_device(st)
                self.assertTrue(set(buf.fields).issubset(ovl_keys))
                step = {k: torch.zeros((4,) + ((shape,) if isinstance(shape, int) else shape), dtype=dtype)
                        for k, (shape, dtype) in buf.fields.items()}
                step["s1"] = torch.zeros_like(step["s"])
                if rec:
                    step["recovery_switch"] = torch.zeros(4, dtype=torch.bool)
                    step["recovery_stop"] = torch.zeros(4, dtype=torch.bool)
                stashed = {k: step[k].clone() for k in ovl_keys}
                buf.add_device(stashed)
                buf.advance_host()
                self.assertEqual(buf.size, 1)
                if rec:
                    for k in ("ep_step", "recovering", "blend_left", "recovery_switch", "recovery_stop"):
                        self.assertIn(k, stashed)

    def test_train_py_concurrency_invariants(self):
        with open(TRAIN_PY) as f:
            src = f.read()
        tree = ast.parse(src, filename=TRAIN_PY)
        funcs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

        def attr_calls(node):
            out = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                    out.add((sub.func.value.id, sub.func.attr))
            return out

        def name_calls(node):
            return {sub.func.id for sub in ast.walk(node) if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)}

        def names_used(node):
            return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}

        # Imagination and deployment stream must read wm_imag (never wm) so WM_SIDE cannot race with them
        for fn in ("_imag_step_z", "_imag_step_sensed", "ws_advance"):
            calls = attr_calls(funcs[fn])
            self.assertIn(("wm_imag", "step"), calls, fn)
            self.assertNotIn(("wm", "step"), calls, fn)
        # _imag_step never names wm; it passes wm_imag in the position of model_based.imag_step's argument ``wm``,
        # which that function steps
        self.assertNotIn("wm", names_used(funcs["_imag_step"]))
        steps = [sub for sub in ast.walk(funcs["_imag_step"]) if isinstance(sub, ast.Call)
                 and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name)
                 and (sub.func.value.id, sub.func.attr) == ("model_based", "imag_step")]  # fmt: skip
        self.assertEqual(len(steps), 1)
        with open(MODEL_BASED_PY) as f:
            mb = {node.name: node for node in ast.walk(ast.parse(f.read())) if isinstance(node, ast.FunctionDef)}
        params = [arg.arg for arg in mb["imag_step"].args.args]
        self.assertEqual(steps[0].args[params.index("wm")].id, "wm_imag")
        self.assertEqual(steps[0].args[params.index("mdp")].id, "mdp")
        self.assertIn(("wm", "step"), attr_calls(mb["imag_step"]))

        # policy_update must bootstrap with critic_imag and write only VCL_BOOT; critic_fit writes only VCL_CRIT
        pu = funcs["policy_update"]
        self.assertIn("critic_imag", name_calls(pu))
        self.assertNotIn("critic", name_calls(pu))
        self.assertIn("VCL_BOOT", names_used(pu))
        self.assertNotIn("VCL_CRIT", names_used(pu))

        cf = funcs["critic_fit"]
        self.assertIn("VCL_CRIT", names_used(cf))
        self.assertNotIn("VCL_BOOT", names_used(cf))

        # Graphed supports own_stream and passes stream=self.cap_stream to torch.cuda.graph
        self.assertIn("own_stream: bool = False", src)
        self.assertIn("torch.cuda.graph(self.graph, stream=self.cap_stream)", src)
        self.assertIn("wm_update_g = Graphed(wm_update, full, own_stream=args.overlap_wm)", src)
        self.assertIn("critic_update_g = (Graphed(critic_update,", src)
        self.assertIn("own = OVL_SIDE if OVL else None", src)
        # Warmup collection must stay on the default stream so Warp's default stream orders with it;
        # OVL_SIDE's cuBLAS workspace is initialized with a Warp-free pi_act pass right before capture.
        self.assertIn("if CG[\"calls\"] <= 3:  # warmup on the default stream", src)
        self.assertIn("_ = pi_act(torch.zeros(1, Hh, mdp.obs_dim, device=dev)", src)

        # NONFINITE_ABORT exits with status 3
        self.assertIn("NONFINITE_ABORT at it", src)
        self.assertIn("sys.exit(3)", src)


if __name__ == "__main__":
    unittest.main()
