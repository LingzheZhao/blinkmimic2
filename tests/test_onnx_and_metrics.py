"""CPU unit tests for tools/export_onnx.py, tools/play_onnx.py, and tools/eval_metrics.py."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synthetic import ROBOT, library  # noqa: E402

from blinkmimic2.dr import XiLayout  # noqa: E402
from blinkmimic2.mdp import MAX_STEP_REWARD, MDP, obs_dim  # noqa: E402
from blinkmimic2.networks import Policy, policy_kwargs  # noqa: E402
from blinkmimic2.robot import get_robot  # noqa: E402
from blinkmimic2.rotations import mat_to_quat, quat_to_mat as torch_quat_to_mat  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tool(name: str):
    path = os.path.join(REPO, "tools", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXPORT_ONNX = load_tool("export_onnx")
PLAY_ONNX = load_tool("play_onnx")
EVAL_METRICS = load_tool("eval_metrics")


class TestExportOnnx(unittest.TestCase):
    def test_pd_gains_mjlab_g1_and_g1(self):
        for name in ("mjlab_g1", "g1"):
            with self.subTest(robot=name):
                robot = get_robot(name)
                kp, kd = EXPORT_ONNX.pd_gains(robot)
                self.assertEqual(len(kp), robot.num_joints)
                self.assertEqual(len(kd), robot.num_joints)
                self.assertTrue(all(x > 0 for x in kp))
                self.assertTrue(all(x > 0 for x in kd))

    def test_policy_with_motion_and_real_onnx_export(self):
        import onnx

        _, motion, _ = library()
        J, K, Hh = ROBOT.num_joints, 4, 3

        for ref_pos_lin_vel in (False, True):
            for pi_ref_skip in (False, True):
                with self.subTest(ref_pos_lin_vel=ref_pos_lin_vel, pi_ref_skip=pi_ref_skip):
                    torch.manual_seed(11)
                    a_ = {
                        "robot": ROBOT.name,
                        "goal_frames": K,
                        "hist": Hh,
                        "enc_hidden": "32,16",
                        "dec_hidden": "32,16",
                        "pi_ref_skip": pi_ref_skip,
                        "obs_ref_pos_lin_vel": ref_pos_lin_vel,
                    }
                    od = obs_dim(J, ref_pos_lin_vel)
                    pi = Policy(od, motion.goal_dim(K), J, hist=Hh, enc_hidden=(32, 16), dec_hidden=(32, 16),
                                **policy_kwargs(a_, ROBOT))
                    pi.eval()

                    model = EXPORT_ONNX.PolicyWithMotion(pi, motion, K, include_anchor_pos=ref_pos_lin_vel).eval()
                    o = torch.randn(1, Hh, od)
                    with torch.no_grad():
                        # clamping at negative and past-end time steps
                        out0 = model(o, torch.tensor([[-3.0]]))
                        out_start = model(o, torch.tensor([[0.0]]))
                        out_end = model(o, torch.tensor([[float(motion.num_frames + 10)]]))
                        out_last = model(o, torch.tensor([[float(motion.num_frames - 1)]]))
                        for a, b in zip(out0, out_start):
                            self.assertTrue(torch.equal(a, b))
                        for a, b in zip(out_end, out_last):
                            self.assertTrue(torch.equal(a, b))
                        self.assertEqual(len(out_start), 9 if ref_pos_lin_vel else 8)
                        expected_a = pi(o, motion.goal(torch.tensor([0]), K))
                        self.assertTrue(torch.allclose(out_start[0], expected_a, atol=1e-6))

                    with tempfile.TemporaryDirectory() as d:
                        ckpt_path = os.path.join(d, "ckpt_000100.pt")
                        onnx_path = os.path.join(d, "policy.onnx")
                        torch.save({"pi": pi.state_dict(), "iteration": 100, "args": a_}, ckpt_path)
                        meta = EXPORT_ONNX.export_policy_onnx(
                            ckpt_path, onnx_path, motion_obj=motion, motion_name="walk", verify=False
                        )
                        self.assertTrue(os.path.isfile(onnx_path))
                        m = onnx.load(onnx_path)
                        onnx.checker.check_model(m)
                        props = {p.key: p.value for p in m.metadata_props}
                        self.assertEqual(props["robot"], ROBOT.name)
                        self.assertEqual(props["motion"], "walk")
                        self.assertEqual(props["obs_ref_pos_lin_vel"], "true" if ref_pos_lin_vel else "false")
                        self.assertEqual(props["observation_history"], str(Hh))
                        self.assertEqual(props["goal_frames"], str(K))
                        self.assertEqual(props["anchor_body_name"], "pelvis")
                        out_names = [o_node.name for o_node in m.graph.output]
                        expected_names = EXPORT_ONNX.BASE_OUTPUTS + (["next_anchor_pos_w"] if ref_pos_lin_vel else [])
                        self.assertEqual(out_names, expected_names)
                        if ref_pos_lin_vel:
                            self.assertIn("motion_anchor_pos_b,base_lin_vel", props["observation_names"])
                            self.assertIn("anchor_pos_w_init", props)
                        else:
                            self.assertNotIn("anchor_pos_w_init", props)
                        self.assertEqual(meta["motion_num_frames"], str(motion.num_frames))

    def test_load_single_motion_from_packed_bones_lib(self):
        kin, motion, _ = library()
        with tempfile.TemporaryDirectory() as d:
            npz_path = os.path.join(d, "lib.npz")
            starts = motion.clip_start.cpu().numpy()
            lengths = motion.clip_len.cpu().numpy()
            np.savez(
                npz_path,
                names=np.array(motion.names),
                starts=starts,
                lengths=lengths,
                p=motion.root_p.cpu().numpy(),
                q=mat_to_quat(motion.root_R).cpu().numpy(),
                j=motion.q.cpu().numpy(),
            )
            single, clip_name = EXPORT_ONNX.load_single_motion(ROBOT, kin, "cpu", bones_lib=npz_path, clip="walk")
            self.assertEqual(clip_name, "walk")
            self.assertEqual(single.names, ["walk"])
            self.assertEqual(single.num_frames, int(lengths[0]))


class TestPlayOnnxObservationAssembly(unittest.TestCase):
    def test_assemble_obs_matches_mdp_obs(self):
        kin, motion, _ = library()
        xi_dim = XiLayout(ROBOT, "cpu").dim
        q0 = torch.tensor(ROBOT.default_joint_pos_list(), dtype=torch.float32)

        for ref_pos_lin_vel in (False, True):
            with self.subTest(ref_pos_lin_vel=ref_pos_lin_vel):
                mdp = MDP(kin, motion, q0, xi_dim, ROBOT.sensing, ref_pos_lin_vel=ref_pos_lin_vel)
                torch.manual_seed(5)
                for f_idx in (0, 2, 7, 15):
                    f = torch.tensor([f_idx], dtype=torch.long)
                    S = tuple(x + 0.03 * torch.randn_like(x) if i != 1 else x for i, x in enumerate(motion.ref_state(f)))
                    # perturb orientation slightly with a valid rotation matrix
                    axis = torch.randn(1, 4)
                    axis = axis / axis.norm(dim=-1, keepdim=True)
                    R = torch_quat_to_mat(axis)
                    S = (S[0], R, S[2], S[3], S[4], S[5])
                    a_prev = torch.randn(1, ROBOT.num_joints) * 0.2
                    xi = torch.zeros(1, xi_dim)  # eval mode: zero joint offset
                    ref_o = mdp.obs(S, a_prev, xi, f)[0].numpy()

                    ref_quat = mat_to_quat(motion.root_R[f])[0].numpy()
                    ref_pos = motion.root_p[f][0].numpy() if ref_pos_lin_vel else None
                    p, Rm, v, w, q, qd = (x[0].numpy() for x in S)
                    got_o = PLAY_ONNX.assemble_obs(p, Rm, v, w, q, qd, q0.numpy(), a_prev[0].numpy(), ref_quat, ref_pos)
                    self.assertEqual(got_o.shape, ref_o.shape)
                    self.assertLess(float(np.abs(got_o - ref_o).max()), 1e-5)

    def test_quat_to_mat_matches_torch(self):
        torch.manual_seed(3)
        qs = torch.randn(8, 4)
        qs = qs / qs.norm(dim=-1, keepdim=True)
        for q in qs:
            ref = torch_quat_to_mat(q).numpy()
            got = PLAY_ONNX.quat_to_mat(q.numpy())
            self.assertLess(float(np.abs(got - ref).max()), 1e-6)


class TestEvalMetrics(unittest.TestCase):
    def test_summarize_metrics_and_table_formatting(self):
        acc = {
            "n": 100.0,
            "pos": 100.0 * (0.04 ** 2),       # RMS 4.0 cm
            "ori": 100.0 * ((0.1) ** 2),      # RMS 5.72958 deg
            "root": 100.0 * 0.25,             # mean 25.0 cm
            "joint": 100.0 * 0.05,            # mean 2.86479 deg
            "slip": 12.0 * 0.05,              # 5.0 cm/s over 12 foot-contact steps
            "slip_n": 12.0,
            "ref_slip": 10.0 * 0.03,          # 3.0 cm/s
            "ref_slip_n": 10.0,
            "c_ok": 170.0,
            "c_n": 200.0,                     # 0.85 contact acc
            "pen": 100.0 * 0.002,             # 2.0 mm
        }
        clip_lens = torch.tensor([51, 101])
        clip_returns = torch.tensor([40.0 * MAX_STEP_REWARD, 90.0 * MAX_STEP_REWARD])  # 0.80 and 0.90 -> mean 0.85
        m = EVAL_METRICS.summarize_metrics(acc, clip_returns, clip_lens, n_failed=1)
        self.assertAlmostEqual(m["norm_return"], 0.85, places=5)
        self.assertEqual(m["n_failed"], 1)
        self.assertAlmostEqual(m["body_pos_cm"], 4.0, places=5)
        self.assertAlmostEqual(m["body_ori_deg"], 5.72958, places=4)
        self.assertAlmostEqual(m["root_pos_cm"], 25.0, places=5)
        self.assertAlmostEqual(m["joint_deg"], 2.86479, places=4)
        self.assertAlmostEqual(m["slip_cm_s"], 5.0, places=5)
        self.assertAlmostEqual(m["ref_slip_cm_s"], 3.0, places=5)
        self.assertAlmostEqual(m["contact_acc"], 0.85, places=5)
        self.assertAlmostEqual(m["pen_mm"], 2.0, places=5)

        # Zero contact frames must not divide by zero
        acc_zero = dict(acc, slip=0.0, slip_n=0.0, ref_slip=0.0, ref_slip_n=0.0)
        mz = EVAL_METRICS.summarize_metrics(acc_zero, clip_returns, clip_lens, n_failed=0)
        self.assertEqual(mz["slip_cm_s"], 0.0)
        self.assertEqual(mz["ref_slip_cm_s"], 0.0)

        tbl = EVAL_METRICS.format_markdown_table(
            ["/tmp/run_a/ckpt_000500.pt"], [{"wall_time": 1800.0}], [m]
        )
        self.assertIn("| run_a/ckpt_000500.pt | 0.50 |", tbl)
        self.assertIn("body_pos_cm", tbl)

    def test_cli_help_exits_zero(self):
        for tool in ("export_onnx.py", "play_onnx.py", "eval_metrics.py"):
            with self.subTest(tool=tool):
                r = subprocess.run([sys.executable, os.path.join(REPO, "tools", tool), "--help"],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
