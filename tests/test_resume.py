"""CPU unit tests for --resume and --max_hours (src/blinkmimic2/resume.py and train.py CLI)."""

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from blinkmimic2 import resume as resume_util
from blinkmimic2.networks import Critic, Policy, WorldModel
from blinkmimic2.optim import MuonAdam

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def preset(name: str) -> list[str]:
    cmd = ["bash", "-c", f'source "{REPO}/scripts/presets.sh" && echo "${{PRESET[{name}]}}"']
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()


def train(log_dir: str, *flags):
    cmd = [sys.executable, "-m", "blinkmimic2.train", "--log_dir", log_dir, *flags]
    return subprocess.run(cmd, capture_output=True, text=True)


def make_models_and_opts(capturable_lr: bool = True):
    wm = WorldModel(4, 5, use_prev_action=False, hidden=(16, 16), structured=True)
    pi = Policy(12, 10, 4, hist=2, z_dim=8, enc_hidden=(16, 16), dec_hidden=(16, 16))
    critic = Critic(20)
    pi_avg = torch.optim.swa_utils.AveragedModel(
        pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99), use_buffers=True
    )
    opt_wm = MuonAdam(wm, [wm.net], lr=3e-4, fused=False, capturable=False)
    opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=5e-4, fused=False, capturable=False)
    lr_v = torch.tensor(3e-4) if capturable_lr else 3e-4
    opt_v = torch.optim.Adam(critic.parameters(), lr=lr_v)
    return wm, pi, critic, pi_avg, opt_wm, opt_pi, opt_v


class TestResumeCLI(unittest.TestCase):
    def test_defaults_and_flags_in_args_json(self):
        with tempfile.TemporaryDirectory() as d:
            r = train(os.path.join(d, "run"), *preset("recovery_control"), "--bones_list", os.path.join(d, "missing.txt"))
            self.assertEqual(r.returncode, 1, r.stderr[-2000:])
            with open(os.path.join(d, "run", "args.json")) as f:
                a = json.load(f)
            self.assertIsNone(a["resume"])
            self.assertIsNone(a["max_hours"])
            self.assertEqual(a["ckpt_minutes"], 0.0)

            fake_ck = os.path.join(d, "last.pt")
            open(fake_ck, "wb").close()
            r2 = train(os.path.join(d, "run2"), *preset("recovery_control"),
                       "--resume", fake_ck, "--max_hours", "0.25", "--ckpt_minutes", "3.0",
                       "--bones_list", os.path.join(d, "missing.txt"))
            self.assertEqual(r2.returncode, 1, r2.stderr[-2000:])
            with open(os.path.join(d, "run2", "args.json")) as f:
                a2 = json.load(f)
            self.assertEqual(a2["resume"], fake_ck)
            self.assertAlmostEqual(a2["max_hours"], 0.25)
            self.assertAlmostEqual(a2["ckpt_minutes"], 3.0)

    def test_refuses_missing_resume_and_bad_budgets(self):
        with tempfile.TemporaryDirectory() as d:
            r = train(os.path.join(d, "run"), "--resume", os.path.join(d, "nonexistent.pt"))
            self.assertEqual(r.returncode, 2)
            self.assertIn("checkpoint not found", r.stderr)

            for bad in ("0", "-1.5", "nan", "inf"):
                with self.subTest(max_hours=bad):
                    r = train(os.path.join(d, "run"), "--max_hours", bad)
                    self.assertEqual(r.returncode, 2)
                    self.assertIn("--max_hours must be finite and > 0", r.stderr)

            for bad in ("-0.5", "nan", "inf"):
                with self.subTest(ckpt_minutes=bad):
                    r = train(os.path.join(d, "run"), "--ckpt_minutes", bad)
                    self.assertEqual(r.returncode, 2)
                    self.assertIn("--ckpt_minutes must be finite and >= 0", r.stderr)

    def test_fast_presets_parse_cleanly(self):
        self.assertEqual(preset("main"), [])
        with tempfile.TemporaryDirectory() as d:
            for name in ("fast", "main_fast", "baseline_fast", "recovery_fast"):
                with self.subTest(preset=name):
                    run_dir = os.path.join(d, name)
                    r = train(run_dir, *preset(name), "--bones_list", os.path.join(d, "missing.txt"))
                    self.assertEqual(r.returncode, 1, r.stderr[-2000:])
                    with open(os.path.join(run_dir, "args.json")) as f:
                        a = json.load(f)
                    for k in ("batch_goal_enc", "static_compile", "overlap_wm", "overlap_critic", "overlap_collect", "abort_nonfinite"):
                        self.assertTrue(a[k], f"{name} missing {k}")
                    if name == "recovery_fast":
                        self.assertAlmostEqual(a["recovery_share"], 0.5)
                        self.assertFalse(a["pi_ref_skip"])


class TestResumeStateRoundTrip(unittest.TestCase):
    def test_validate_refuses_light_checkpoint_and_mismatched_args(self):
        args = argparse.Namespace(
            robot="mjlab_g1", goal_frames=10, hist=10, wm_hidden="1024,1024,1024",
            enc_hidden="2048,1024,512,256", dec_hidden="2048,1024,512,256",
            pi_ref_skip=True, obs_ref_pos_lin_vel=False,
        )
        light = {"pi": {}, "iteration": 500, "args": vars(args)}
        with self.assertRaisesRegex(ValueError, "missing 'wm'"):
            resume_util.validate_resume_checkpoint(light, args, "ckpt_000500.pt")

        full = {"wm": {}, "pi": {}, "critic": {}, "opt_wm": {}, "opt_pi": {}, "opt_v": {}, "iteration": 500, "args": vars(args)}
        resume_util.validate_resume_checkpoint(full, args, "last.pt")

        bad_args = copy.deepcopy(args)
        bad_args.obs_ref_pos_lin_vel = True
        bad_args.pi_ref_skip = False
        with self.assertRaisesRegex(ValueError, "incompatible options.*--pi_ref_skip.*--obs_ref_pos_lin_vel"):
            resume_util.validate_resume_checkpoint(full, bad_args, "last.pt")

    def test_full_state_and_optimizer_lr_tensor_preservation(self):
        torch.manual_seed(0)
        wm, pi, critic, pi_avg, opt_wm, opt_pi, opt_v = make_models_and_opts(capturable_lr=True)
        # Take one optimizer step on each so optimizer state dicts are populated
        (wm.net(torch.randn(4, wm.in_dim)).pow(2).mean()).backward()
        opt_wm.step(), opt_wm.zero_grad()
        (pi(torch.randn(4, 2, 12), torch.randn(4, 10)).pow(2).mean()).backward()
        opt_pi.step(), opt_pi.zero_grad()
        pi_avg.update_parameters(pi)
        pi_avg.update_parameters(pi)
        (critic(torch.randn(4, 20)).pow(2).mean()).backward()
        opt_v.step(), opt_v.zero_grad()

        nonfinite = torch.tensor(3, dtype=torch.long)
        ck = {
            "wm": wm.state_dict(),
            "pi": pi_avg.module.state_dict(),
            "pi_live": pi.state_dict(),
            "critic": critic.state_dict(),
            "pi_avg": pi_avg.state_dict(),
            "opt_wm": opt_wm.state_dict(),
            "opt_pi": opt_pi.state_dict(),
            "opt_v": opt_v.state_dict(),
            "iteration": 250,
            "wall_time": 123.5,
            "sim_steps": 409600,
            "ctrl": {"nonfinite": int(nonfinite), "env_bins": {}},
        }
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "last.pt")
            torch.save(ck, p)
            loaded = torch.load(p, map_location="cpu", weights_only=False)

        torch.manual_seed(99)
        wm2, pi2, critic2, pi_avg2, opt_wm2, opt_pi2, opt_v2 = make_models_and_opts(capturable_lr=True)
        lr_tensor_before = opt_v2.param_groups[0]["lr"]
        nf2 = torch.zeros((), dtype=torch.long)

        start_it, wall_offset, sim_steps, ctrl = resume_util.restore_training_state(
            loaded, wm2, pi2, critic2, pi_avg2, opt_wm2, opt_pi2, opt_v2, nf2
        )
        self.assertEqual((start_it, wall_offset, sim_steps), (250, 123.5, 409600))
        self.assertEqual(int(nf2), 3)
        self.assertIsNotNone(ctrl)
        # Critical for CUDA graphs: opt_v keeps the exact same 0-dim lr tensor object
        self.assertIs(opt_v2.param_groups[0]["lr"], lr_tensor_before)
        for (_, p1), (_, p2) in zip(pi.named_parameters(), pi2.named_parameters()):
            self.assertTrue(torch.equal(p1, p2))
        for (_, p1), (_, p2) in zip(pi_avg.module.named_parameters(), pi_avg2.module.named_parameters()):
            self.assertTrue(torch.equal(p1, p2))
        self.assertEqual(int(pi_avg2.n_averaged), int(pi_avg.n_averaged))
        for (_, p1), (_, p2) in zip(wm.named_parameters(), wm2.named_parameters()):
            self.assertTrue(torch.equal(p1, p2))
        for (_, p1), (_, p2) in zip(critic.named_parameters(), critic2.named_parameters()):
            self.assertTrue(torch.equal(p1, p2))

        # Legacy checkpoint without pi_avg falls back to loading ck["pi"] into pi_avg.module with n_averaged=1
        legacy = dict(loaded)
        legacy["pi_avg"] = None
        wm3, pi3, critic3, pi_avg3, opt_wm3, opt_pi3, opt_v3 = make_models_and_opts(capturable_lr=False)
        resume_util.restore_training_state(legacy, wm3, pi3, critic3, pi_avg3, opt_wm3, opt_pi3, opt_v3)
        self.assertEqual(int(pi_avg3.n_averaged), 1)
        for (_, p1), (_, p2) in zip(pi_avg.module.named_parameters(), pi_avg3.module.named_parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_ctrl_round_trip_env_exam_and_recovery(self):
        class FakeEnv:
            def __init__(self, n_bins: int):
                self.bin_G = torch.arange(n_bins, dtype=torch.float32)
                self.bin_fail = torch.linspace(0.0, 1.0, n_bins)
                self.bin_w_avg = torch.full((n_bins,), 1.0 / n_bins)
                self.focus_q = torch.linspace(0.1, 0.9, n_bins)
                self.focus_static = True
                self.focus_share_t = torch.tensor(0.35)
                self.focus_share = 0.0

            def set_focus(self, q, share):
                self.focus_q.copy_(q)
                self.focus_share_t.fill_(share)

        env_src = FakeEnv(8)
        exam_src = {"EX_D": torch.tensor([0.2, 1.1, float("nan")]), "EX_PD": torch.tensor([0.5, 0.8, 1.2])}
        pre_n_src = [4]
        ramp_src = {"exam_frac": 0.4}
        rec_total_src = [123456]

        ctrl = resume_util.collect_ctrl_state(
            env_src, torch.tensor(2),
            exam_tables=exam_src, exam_pre_n=pre_n_src, ramp_ov=ramp_src, im_tracking_total=rec_total_src,
        )

        env_dst = FakeEnv(8)
        env_dst.bin_G.zero_(), env_dst.bin_fail.zero_(), env_dst.bin_w_avg.zero_()
        env_dst.focus_q.zero_(), env_dst.focus_share_t.zero_()
        resume_util.restore_env_ctrl(env_dst, ctrl, include_focus=False)
        self.assertTrue(torch.equal(env_dst.bin_G, env_src.bin_G))
        self.assertTrue(torch.equal(env_dst.bin_fail, env_src.bin_fail))
        self.assertTrue(torch.equal(env_dst.bin_w_avg, env_src.bin_w_avg))
        self.assertEqual(float(env_dst.focus_share_t), 0.0)  # focus deferred until include_focus=True

        resume_util.restore_env_ctrl(env_dst, ctrl, include_focus=True)
        self.assertTrue(torch.equal(env_dst.focus_q, env_src.focus_q))
        self.assertAlmostEqual(float(env_dst.focus_share_t), 0.35, places=6)

        exam_dst = {"EX_D": torch.zeros(3), "EX_PD": torch.zeros(3)}
        pre_n_dst = [0]
        ramp_dst = {}
        restored_pd = resume_util.restore_exam_ctrl(ctrl, exam_dst, pre_n_dst, ramp_dst)
        self.assertTrue(restored_pd)
        self.assertTrue(torch.equal(torch.nan_to_num(exam_dst["EX_D"], -1.0), torch.nan_to_num(exam_src["EX_D"], -1.0)))
        self.assertTrue(torch.equal(exam_dst["EX_PD"], exam_src["EX_PD"]))
        self.assertEqual(pre_n_dst, [4])
        self.assertEqual(ramp_dst, {"exam_frac": 0.4})

        rec_total_dst = [0]
        resume_util.restore_recovery_ctrl(ctrl, rec_total_dst)
        self.assertEqual(rec_total_dst, [123456])

        # Shape mismatch skips gracefully without crashing
        env_mismatch = FakeEnv(12)
        orig_G = env_mismatch.bin_G.clone()
        resume_util.restore_env_ctrl(env_mismatch, ctrl)
        self.assertTrue(torch.equal(env_mismatch.bin_G, orig_G))

    def test_advance_ckpt_timer(self):
        # disabled
        self.assertEqual(resume_util.advance_ckpt_timer(500.0, 0.0, 0.0), (False, 0.0))
        # before deadline
        self.assertEqual(resume_util.advance_ckpt_timer(179.9, 180.0, 180.0), (False, 180.0))
        # exact deadline advances one interval
        self.assertEqual(resume_util.advance_ckpt_timer(180.0, 180.0, 180.0), (True, 360.0))
        # slow pause skips multiple intervals so next iter does not spam checkpoints
        self.assertEqual(resume_util.advance_ckpt_timer(600.0, 180.0, 180.0), (True, 720.0))
        # resumed run with wall_offset = 1000s, interval = 180s -> first timed ckpt at 1180s
        nxt = 1000.0 + 180.0
        self.assertEqual(resume_util.advance_ckpt_timer(1100.0, nxt, 180.0), (False, 1180.0))
        self.assertEqual(resume_util.advance_ckpt_timer(1185.0, nxt, 180.0), (True, 1360.0))


if __name__ == "__main__":
    unittest.main()
