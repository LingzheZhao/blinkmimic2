"""The policy's observation normalizer updated from selected rows only (networks.RunningNorm.update_selected, train.py
--obs_norm_tracking_regime, RECOVERY.md) on the CPU: equal to the existing update applied to the selected rows
alone, in both modes of RunningNorm.no_sync and over consecutive updates; no change and no non-finite value without a
selected row; equal to the existing update with every row selected; the freeze at max_count; the rows selected in the
simulator step, against the regime the trainer counts in its log; train.py's own collection step (_collect_core, run
on stand-ins) with and without the option; the option's refusal without the recovery options and its args.json key.

The captured collection step that calls the update needs a GPU."""

import ast
import contextlib
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_recovery as tr  # noqa: E402

import blinkmimic2  # noqa: E402
from blinkmimic2 import recovery  # noqa: E402
from blinkmimic2.env import TrackingSim  # noqa: E402
from blinkmimic2.mdp import unflatten_state  # noqa: E402
from blinkmimic2.networks import RunningNorm  # noqa: E402

D = 7
MODES = (False, True)  # RunningNorm.no_sync off (host-side freeze test) and on (as train.py sets it)


@contextlib.contextmanager
def no_sync(on: bool):
    old = RunningNorm.no_sync
    RunningNorm.no_sync = on
    try:
        yield
    finally:
        RunningNorm.no_sync = old


def stats(norm: RunningNorm):
    return norm.mean.clone(), norm.var.clone(), norm.count.clone()


def batch(g, n, share):
    """n rows on a scale and offset unlike the normalizer's start, and a selection of about ``share`` of them (at least
    one row); the rows outside the selection hold non-finite values."""
    x = torch.randn(n, D, generator=g) * torch.linspace(0.5, 4.0, D) + torch.linspace(-3.0, 3.0, D)
    keep = torch.rand(n, generator=g) < share
    keep[torch.randint(n, (1,), generator=g)] = True
    x = torch.where(keep[:, None], x, torch.tensor([float("nan"), float("inf"), -float("inf"), 1e30, 0, 0, 0])[:D])
    return x, keep


class TestSelectedRows(unittest.TestCase):
    def assert_stats_close(self, a, b, msg=""):
        torch.testing.assert_close(a.mean, b.mean, rtol=1e-5, atol=1e-5, msg=msg)
        torch.testing.assert_close(a.var, b.var, rtol=1e-5, atol=1e-5, msg=msg)
        self.assertEqual(float(a.count), float(b.count), msg)

    def test_equal_to_the_existing_update_on_the_selected_rows_alone(self):
        for mode in MODES:
            with self.subTest(no_sync=mode), no_sync(mode):
                g = torch.Generator().manual_seed(1)
                existing, selected = RunningNorm(D), RunningNorm(D)
                for i, (n, share) in enumerate(((64, 0.3), (512, 0.05), (33, 0.9), (4096, 0.6), (8, 0.5), (1000, 0.01))):
                    x, keep = batch(g, n, share)
                    existing.update(x[keep])
                    selected.update_selected(x, keep)
                    self.assert_stats_close(existing, selected, f"update {i}")
                    self.assertTrue(all(bool(torch.isfinite(t).all()) for t in stats(selected)))

    def test_no_selected_row_changes_nothing(self):
        for mode in MODES:
            for earlier in (0, 1):  # a normalizer that has seen no row, and one that has
                with self.subTest(no_sync=mode, earlier=earlier), no_sync(mode):
                    g = torch.Generator().manual_seed(2)
                    norm = RunningNorm(D)
                    if earlier:
                        norm.update_selected(*batch(g, 100, 0.5))
                    before = stats(norm)
                    x, _ = batch(g, 50, 0.5)
                    norm.update_selected(x, torch.zeros(50, dtype=torch.bool))
                    norm.update_selected(torch.randn(50, D, generator=g), torch.zeros(50, dtype=torch.bool))
                    for b, a in zip(before, stats(norm)):
                        self.assertTrue(torch.equal(a, b))
                        self.assertTrue(bool(torch.isfinite(a).all()))

    def test_every_row_selected_equals_the_existing_update(self):
        for mode in MODES:
            with self.subTest(no_sync=mode), no_sync(mode):
                g = torch.Generator().manual_seed(3)
                existing, selected = RunningNorm(D), RunningNorm(D)
                for n in (4096, 4096, 17, 4096, 1):
                    x = torch.randn(n, D, generator=g) * 2.0 + 1.5
                    existing.update(x)
                    selected.update_selected(x, torch.ones(n, dtype=torch.bool))
                    self.assert_stats_close(existing, selected)
                # the observation history's shape, (worlds, history, entries), with one flag per row
                x = torch.randn(64, 10, D, generator=g)
                existing.update(x)
                selected.update_selected(x, torch.ones(64, 10, dtype=torch.bool))
                self.assert_stats_close(existing, selected)

    def test_the_freeze_at_max_count(self):
        for mode in MODES:
            with self.subTest(no_sync=mode), no_sync(mode):
                g = torch.Generator().manual_seed(4)
                existing, selected = RunningNorm(D, max_count=100), RunningNorm(D, max_count=100)
                counts = []
                for _ in range(8):
                    x, keep = batch(g, 80, 0.4)
                    existing.update(x[keep])
                    selected.update_selected(x, keep)
                    self.assert_stats_close(existing, selected)
                    counts.append(float(selected.count))
                # the update that crosses max_count is applied whole, as by update; later ones change nothing
                frozen = next(i for i, c in enumerate(counts) if c >= 100)
                self.assertLess(frozen, 7)
                self.assertTrue(all(c == counts[frozen] for c in counts[frozen:]))
                before = stats(selected)
                selected.update_selected(*batch(g, 80, 0.9))
                for b, a in zip(before, stats(selected)):
                    self.assertTrue(torch.equal(a, b))


def four_worlds():
    """A simulator step stand-in with four worlds: world 0 recovers, world 1 tracks, worlds 2 and 3 are in the blend,
    world 3 at its last blend control."""
    f = torch.tensor([30, 32, 34, 36])
    regime = tr.zero_regime(4)
    regime["hidden_frame"].copy_(torch.tensor([2, 32, 34, 36]))
    regime["recovering"].copy_(torch.tensor([True, False, False, False]))
    regime["blend_left"].copy_(torch.tensor([0, 0, 5, 1]))
    return tr.step_stand_in(tr.state_of([2, 32, 34, 36]), tr.state_of([3, 33, 35, 37]), f, regime)


TRAIN_PY = os.path.join(os.path.dirname(blinkmimic2.__file__), "train.py")


def collect_core_of_the_trainer(move_update_after=None):
    """train.py's _collect_core with its decorator (torch.no_grad), compiled alone from the trainer's source: importing
    train.py would start a training.
    With ``move_update_after`` (a method of env), the statement ``if OBS_NORM_TRACKING: ... else: ...`` that updates
    the policy's observation normalizer is moved to just after ``out = env.<move_update_after>(...)``: a misplaced
    update, which the tests below have to tell apart from the trainer's."""
    with open(TRAIN_PY) as f:
        tree = ast.parse(f.read(), TRAIN_PY)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_collect_core")
    if move_update_after is not None:
        update = next(n for n in fn.body
                      if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "OBS_NORM_TRACKING")
        fn.body.remove(update)
        i = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                 and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == move_update_after)
        fn.body.insert(i + 1, update)
    return compile(ast.Module(body=[fn], type_ignores=[]), TRAIN_PY, "exec")


class RecordingNorm(RunningNorm):
    """RunningNorm that keeps the selection it was given."""

    selected = None

    def update_selected(self, x, selected):
        self.selected = selected.clone()
        super().update_selected(x, selected)


class TestRowsOfTheTrainer(unittest.TestCase):
    def test_the_selection_is_the_regime_the_log_counts(self):
        """The selection recovery.tracking(env.regime), made before TrackingSim.step_core, against the regime the log
        (SIM_COUNTS) counts by recovery.regime(out["recovering"], out["blend_left"]) after the step."""
        env, a = four_worlds(), torch.randn(4, tr.J)
        selected = recovery.tracking(env.regime)
        out = TrackingSim.step_core(env, a)
        counted = recovery.regime(out["recovering"], out["blend_left"]) == recovery.TRACKING
        self.assertEqual(selected.tolist(), [False, True, False, False])
        self.assertTrue(torch.equal(selected, counted))
        # the step advances the regime in place: read after it, world 3 would count as tracking
        self.assertEqual(recovery.tracking(env.regime).tolist()[1:], [True, False, True])

    def run_collect_core(self, option: bool, move_update_after=None):
        """One call of train.py's _collect_core on the four worlds, with stand-ins for the policy, the world model, the
        replay buffer and the episode ends. The episode-end stand-in places every world in the tracking regime, as
        reset_masked does for a world placed on the clip, so a selection read after it would select every world.
        Returns the policy's observation normalizer, the rows handed to the replay buffer, SIM_COUNTS and the
        observation."""
        N, H, D_OBS, D_GOAL = 4, 3, 5, 2
        env = four_worlds()
        o = torch.randn(N, D_OBS)
        env.observe = lambda: o.clone()  # the observation; the stand-in's states are left to step_core
        env.step_core = lambda a: TrackingSim.step_core(env, a)

        def step_tail_masked(out):
            for k, v in tr.zero_regime(N).items():
                env.regime[k].copy_(v)
            zero = torch.zeros(())
            return {"n_done": zero, "ep_len_sum": zero, "ep_ret_norm_sum": zero, "term": out["term"]}

        env.step_tail_masked = step_tail_masked
        rows = {}

        class PolicyStandIn:
            obs_norm, goal_norm = RecordingNorm(D_OBS), RunningNorm(D_GOAL)

            def __call__(self, oh, g):
                return torch.zeros(N, tr.J)

        names = {
            "torch": torch, "recovery": recovery, "unflatten_state": unflatten_state, "env": env,
            "CG": {"obs_hist": torch.zeros(N, H, D_OBS), "f": env.f.clone(), "ep_step": env.ep_step.clone(),
                   "a_prev": env.a_prev.clone()},
            "motion": SimpleNamespace(goal=lambda f, K: torch.zeros(len(f), D_GOAL)), "K": 1,
            "pi": PolicyStandIn(),
            "args": SimpleNamespace(action_noise=0.0), "N_EX": 0, "buffer": SimpleNamespace(add_device=rows.update),
            "REC": tr.REC, "SIM_COUNTS": torch.zeros(8, dtype=torch.long), "dev": torch.device("cpu"),
            "wm_norm_data_c": lambda *x: (torch.zeros(N, 1),) * 3,
            "wm": SimpleNamespace(in_norm=RunningNorm(1), out_norm=RunningNorm(1), inc_norm=RunningNorm(1)),
            "OBS_NORM_TRACKING": option,
        }
        exec(collect_core_of_the_trainer(move_update_after), names)
        names["_collect_core"]()
        return names["pi"].obs_norm, rows, names["SIM_COUNTS"], o

    def test_the_trainer_selects_the_regime_its_log_counts(self):
        """With the option, the rows train.py's collection step selects are the rows whose start regime it hands to the
        replay buffer and counts as tracking in SIM_COUNTS: read before the step, not after it nor after the episode
        ends."""
        norm, rows, counts, o = self.run_collect_core(option=True)
        counted = recovery.regime(rows["recovering"], rows["blend_left"]) == recovery.TRACKING
        self.assertIsNotNone(norm.selected, "update_selected was not called")
        self.assertEqual(norm.selected.tolist(), [False, True, False, False])
        self.assertTrue(torch.equal(norm.selected, counted))
        self.assertEqual(int(counts[3 + recovery.TRACKING]), 1)
        self.assertEqual(float(norm.count), float(counts[3 + recovery.TRACKING]))
        torch.testing.assert_close(norm.mean, o[1])  # the only row in the statistics

    def test_a_misplaced_update_would_be_caught(self):
        """The same call with the update moved after the simulator step or after the episode ends selects other rows
        than those the log counts as tracking, so the test above would fail on such a trainer."""
        # after the step, world 3 has left the blend (world 0 may or may not have stopped recovering); after the episode
        # ends, the stand-in has placed every world in the tracking regime
        for after, worlds_1_to_3 in (("step_core", [True, False, True]), ("step_tail_masked", [True, True, True])):
            with self.subTest(after=after):
                norm, rows, _, _ = self.run_collect_core(option=True, move_update_after=after)
                counted = recovery.regime(rows["recovering"], rows["blend_left"]) == recovery.TRACKING
                self.assertEqual(norm.selected.tolist()[1:], worlds_1_to_3)
                self.assertFalse(torch.equal(norm.selected, counted))

    def test_without_the_option_every_row_enters(self):
        norm, _, counts, o = self.run_collect_core(option=False)
        self.assertIsNone(norm.selected)
        self.assertEqual(float(norm.count), 4.0)
        torch.testing.assert_close(norm.mean, o.mean(0))
        self.assertEqual(int(counts[3:6].sum()), 4)


class TestOption(unittest.TestCase):
    def test_without_recovery_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r = tr.train(os.path.join(d, "run"), *tr.preset("recovery_control"), "--obs_norm_tracking_regime")
            self.assertEqual(r.returncode, 2, r.stderr[-2000:])
            self.assertIn("--obs_norm_tracking_regime needs the recovery options", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "run")))

    def test_args_json(self):
        with tempfile.TemporaryDirectory() as d:
            missing = ["--bones_list", os.path.join(d, "missing.txt")]
            # past the checks the run writes args.json, then needs CUDA (or, on a GPU, the missing clip list)
            r = tr.train(os.path.join(d, "all"), *tr.preset("recovery"), *missing)
            self.assertEqual(r.returncode, 1, r.stderr[-2000:])
            r = tr.train(os.path.join(d, "tracking"), *tr.preset("recovery"), "--obs_norm_tracking_regime", *missing)
            self.assertEqual(r.returncode, 1, r.stderr[-2000:])
            self.assertNotIn("refused", r.stderr)
            every = json.load(open(os.path.join(d, "all", "args.json")))
            run = json.load(open(os.path.join(d, "tracking", "args.json")))
        self.assertNotIn("obs_norm_tracking_regime", every)
        self.assertEqual(set(run) - set(every), {"obs_norm_tracking_regime"})
        self.assertIs(run["obs_norm_tracking_regime"], True)
        strip = lambda a_: {k: v for k, v in a_.items() if k not in ("obs_norm_tracking_regime", "log_dir")}  # noqa: E731
        self.assertEqual(strip(run), strip(every))


if __name__ == "__main__":
    unittest.main()
