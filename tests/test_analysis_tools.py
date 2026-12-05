"""CPU unit and CLI integration tests for tools/compare.py, tools/time_to_target.py, and tools/analyze_failure.py."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from blinkmimic2.rotations import quat_to_mat as torch_quat_to_mat

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tool(name: str):
    path = os.path.join(REPO, "tools", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"tool_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


COMPARE = load_tool("compare")
TTT = load_tool("time_to_target")
ANALYZE = load_tool("analyze_failure")


def write_eval_csv(path: str, rows: list[tuple[int, float, float, float]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n")
        for it, h, ret, nf in rows:
            fh.write(f"{it},{h:.6f},2026-01-01 00:00:00,2026-01-01 00:01:00,{ret:.6f},{ret:.6f},{nf:g},\n")


class TestCompareTool(unittest.TestCase):
    def test_auto_discovery_and_table_and_plot(self):
        with tempfile.TemporaryDirectory() as d:
            r1 = os.path.join(d, "run_fast")
            r2 = os.path.join(d, "run_slow")
            r3 = os.path.join(d, "run_empty")
            os.makedirs(r3)
            # eval_full.csv auto-discovered when unique
            write_eval_csv(
                os.path.join(r1, "eval_full.csv"),
                [
                    (500, 0.05, 0.70, 5),
                    (1000, 0.10, 0.83, 1),
                    (1500, 0.15, 0.85, 0),
                    (2000, 0.20, 0.87, 0),
                    (2500, 0.25, 0.89, 0),
                ],
            )
            # standard eval.csv
            write_eval_csv(
                os.path.join(r2, "eval.csv"),
                [
                    (500, 0.10, 0.60, 12),
                    (1000, 0.25, 0.78, 3),
                    (1500, 0.50, 0.82, 0),
                ],
            )
            out_prefix = os.path.join(d, "out", "cmp")
            p = subprocess.run(
                [sys.executable, os.path.join(REPO, "tools", "compare.py"),
                 f"fast={r1}", r2, r3, "--target", "0.82", "--budgets", "0.25", "0.5", "--out", out_prefix],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(os.path.isfile(out_prefix + ".md"))
            self.assertTrue(os.path.isfile(out_prefix + ".png"))
            with open(out_prefix + ".png", "rb") as fh:
                self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")
            with open(out_prefix + ".md") as fh:
                md = fh.read()
            self.assertIn("| fast | 0.10 h / 0.10 h | 0.15 h / 0.15 h | 1500 | 0.890 (0.25) | 0.890 / 0 | 0.890 / 0 |", md)
            self.assertIn("| run_slow | 0.50 h / – | 0.50 h / – | – | 0.820 (0.50) | 0.780 / 3 | 0.820 / 0 |", md)
            self.assertIn("| run_empty | no eval csv |", md)

            # Multiple eval_*.csv without --file raises ValueError
            write_eval_csv(os.path.join(r1, "eval_2000.csv"), [(500, 0.05, 0.7, 1)])
            with self.assertRaisesRegex(ValueError, "multiple eval CSVs"):
                COMPARE.resolve_eval_csv(r1)
            self.assertTrue(COMPARE.resolve_eval_csv(r1, "eval_2000.csv").endswith("eval_2000.csv"))

    def test_no_plot_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r1 = os.path.join(d, "s1")
            write_eval_csv(os.path.join(r1, "eval_tag.csv"), [(500, 0.1, 0.85, 0)])
            out_prefix = os.path.join(d, "cmp_only_md")
            p = subprocess.run(
                [sys.executable, os.path.join(REPO, "tools", "compare.py"), r1, "--out", out_prefix, "--no_plot"],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(os.path.isfile(out_prefix + ".md"))
            self.assertFalse(os.path.exists(out_prefix + ".png"))


class TestTimeToTargetTool(unittest.TestCase):
    def test_grid_rules_off_grid_and_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            # Run 1: off-grid ckpt at it 750 hits first >= 0.82, missing grid ckpt at 1500 breaks streak,
            # then 2000/2500/3000 achieves stable 3. Also test parent args.json discovery for <run>/policy.
            s1 = os.path.join(d, "s1")
            s1_pol = os.path.join(s1, "policy")
            os.makedirs(s1_pol)
            with open(os.path.join(s1, "args.json"), "w") as fh:
                json.dump({"ckpt_every": 500}, fh)
            write_eval_csv(
                os.path.join(s1_pol, "eval_2000.csv"),
                [
                    (500, 5 / 60, 0.75, 2),
                    (750, 7.5 / 60, 0.83, 0),    # off-grid: counts for first, not stable
                    (1000, 10 / 60, 0.84, 0),    # grid: 1500 missing -> breaks stable 3
                    (2000, 20 / 60, 0.85, 0),
                    (2500, 25 / 60, 0.86, 0),
                    (3000, 30 / 60, 0.87, 0),
                ],
            )
            # Run 2: reaches stable 3 at it 1000 (12 min), never reaches stable 6
            s2 = os.path.join(d, "s2")
            os.makedirs(s2)
            with open(os.path.join(s2, "args.json"), "w") as fh:
                json.dump({"ckpt_every": 500}, fh)
            write_eval_csv(
                os.path.join(s2, "eval_2000.csv"),
                [
                    (500, 6 / 60, 0.70, 5),
                    (1000, 12 / 60, 0.82, 0),
                    (1500, 18 / 60, 0.84, 0),
                    (2000, 24 / 60, 0.86, 0),
                ],
            )
            lines, res = TTT.summarize_runs([s1_pol, s2], thr=0.82, ks=(3, 6))
            self.assertEqual(res["first"][0][0], 750)
            self.assertAlmostEqual(res["first"][0][1], 7.5, places=4)
            self.assertEqual(res[3][0][0], 2000)
            self.assertAlmostEqual(res[3][0][1], 20.0, places=4)
            self.assertIsNone(res[6][0])
            self.assertEqual(res[3][1][0], 1000)
            joined = "\n".join(lines)
            self.assertIn("mean first >= 0.82: 9.75 min", joined)
            self.assertIn("mean stable 3: 16.00 min", joined)
            self.assertIn("mean stable 6: not reached in 2 run(s)", joined)

            # CLI execution + --max_fail
            p = subprocess.run(
                [sys.executable, os.path.join(REPO, "tools", "time_to_target.py"), s1_pol, s2, "--thr", "0.82", "--k", "3"],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("mean stable 3: 16.00 min", p.stdout)


class TestAnalyzeFailureTool(unittest.TestCase):
    def test_quat_to_mat_matches_torch(self):
        torch.manual_seed(7)
        qs = torch.randn(10, 4)
        qs = qs / qs.norm(dim=-1, keepdim=True)
        for q in qs:
            ref = torch_quat_to_mat(q).numpy()
            got = ANALYZE.quat_to_mat(q.numpy())
            self.assertLess(float(np.abs(got - ref).max()), 1e-6)

    def test_diagnose_height_tilt_and_survived_clips(self):
        # Build synthetic record_clips.py-format .npz with 3 clips (lengths 20, 20, 15)
        L = np.array([20, 20, 15], dtype=np.int64)
        starts = np.array([0, 20, 40], dtype=np.int64)
        total_f = int(L.sum())
        J = 6
        steps_max = 15  # 15 snap rows (0..14)

        ref_root_p = np.zeros((total_f, 3), dtype=np.float32)
        ref_root_p[:, 2] = 0.80
        ref_root_R = np.broadcast_to(np.eye(3, dtype=np.float32), (total_f, 3, 3)).copy()
        ref_q = np.zeros((total_f, J), dtype=np.float32)

        root_p = np.zeros((steps_max, 3, 3), dtype=np.float32)
        root_p[:, :, 2] = 0.80
        root_quat = np.zeros((steps_max, 3, 4), dtype=np.float32)
        root_quat[:, :, 0] = 1.0  # identity
        q = np.zeros((steps_max, 3, J), dtype=np.float32)
        f = np.zeros((steps_max, 3), dtype=np.int64)
        alive = np.zeros((steps_max, 3), dtype=bool)

        # Clip 0 (height_drop): alive for 10 steps (0..9), terminates at step 10 with z = 0.45 (e_z = 0.35 > 0.25)
        alive[:10, 0] = True
        f[:, 0] = starts[0] + np.minimum(np.arange(steps_max), L[0] - 1)
        root_p[10:, 0, 2] = 0.45

        # Clip 1 (tilted_fall): alive for 6 steps (0..5), terminates at step 6 tilted 90 deg about y (up_z = 0, e_tilt = 1.0)
        alive[:6, 1] = True
        f[:, 1] = starts[1] + np.minimum(np.arange(steps_max), L[1] - 1)
        root_quat[6:, 1] = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0], dtype=np.float32)

        # Clip 2 (clean_walk): length 15 -> 14 alive steps (0..13), finishes cleanly at step 14
        alive[:14, 2] = True
        f[:, 2] = starts[2] + np.minimum(np.arange(steps_max), L[2] - 1)

        rep_fail_f = np.array([[10, 6, -1], [10, -1, -1], [-1, 6, -1]], dtype=np.int64)
        rep_norm = np.array([[0.4, 0.2, 0.98], [0.4, 0.95, 0.99], [0.95, 0.2, 0.97]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as d:
            npz_path = os.path.join(d, "traj.npz")
            np.savez_compressed(
                npz_path,
                names=np.array(["height_drop", "tilted_fall", "clean_walk"]),
                root_p=root_p,
                root_quat=root_quat,
                q=q,
                f=f,
                alive=alive,
                ref_root_p=ref_root_p,
                ref_root_R=ref_root_R,
                ref_q=ref_q,
                clip_start=starts,
                clip_len=L,
                rep_fail_f=rep_fail_f,
                rep_norm=rep_norm,
            )

            # Default CLI (no clip names): reports only the 2 failed clips
            p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "analyze_failure.py"), npz_path],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("height_drop", p.stdout)
            self.assertIn("height (|e_z|>0.25)", p.stdout)
            self.assertIn("failed in 2/3 at frames [10]", p.stdout)
            self.assertIn("tilted_fall", p.stdout)
            self.assertIn("tilt (|e_tilt|>0.8)", p.stdout)
            self.assertNotIn("clean_walk", p.stdout)

            # --all includes survived clip
            p_all = subprocess.run([sys.executable, os.path.join(REPO, "tools", "analyze_failure.py"), npz_path, "--all"],
                                   capture_output=True, text=True)
            self.assertEqual(p_all.returncode, 0, p_all.stderr)
            self.assertIn("clean_walk: clip length 15 frames", p_all.stdout)
            self.assertIn("terminated by: none (survived to clip end)", p_all.stdout)

    def test_cli_help_exits_zero(self):
        for tool in ("compare.py", "time_to_target.py", "analyze_failure.py"):
            with self.subTest(tool=tool):
                r = subprocess.run([sys.executable, os.path.join(REPO, "tools", tool), "--help"],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
