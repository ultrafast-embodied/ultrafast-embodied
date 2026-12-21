"""Exercise both launchers without CUDA, downloads or model weights."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import _suite_5090 as suite
import quickstart as q


class QuickStart(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.cache = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.base = ["--baselines", "all", "--cache", str(self.cache)]
        stack.enter_context(redirect_stdout(io.StringIO()))
        stack.enter_context(redirect_stderr(io.StringIO()))
        stack.enter_context(patch.dict(os.environ))
        stack.enter_context(patch.object(sys, "path", sys.path.copy()))
        stack.enter_context(patch.object(q, "check_files"))
        self.select = stack.enter_context(patch.object(q, "select_gpu", return_value=("5090", "driver")))
        stack.enter_context(patch.object(q, "toolkit", return_value="13.0"))
        stack.enter_context(patch.object(suite.shutil, "which", return_value="cmake"))
        stack.enter_context(patch.object(q, "environment", return_value=(["python"], {})))
        self.prepare = stack.enter_context(patch.object(q, "prepare_inputs"))
        (self.cache / "flash_rt").mkdir()
        self.flash = stack.enter_context(patch.object(suite, "build_flash", return_value=self.cache))
        stack.enter_context(patch.object(suite.subprocess, "run"))
        self.sim = stack.enter_context(patch.object(suite, "run_tasks"))
        self.worker = stack.enter_context(patch.object(q, "run_5090", side_effect=self.measure))

    @staticmethod
    def measure(args, folder, py, *, build):
        if args.verify_only:
            return dict(frames_passed=2, frames_checked=2, failures=[])
        (folder / "results.md").write_text("# Report\n\nTiming\n")
        return {"stage": "profile" if args.profile else "benchmark"}

    def test_auto_5090_comparison_without_simulator(self):
        q.main(self.base + ["--offline", "--checkpoint", str(self.cache)])
        self.select.assert_called_once_with("auto")
        self.assertTrue(self.flash.call_args.args[2])
        self.assertEqual(self.prepare.call_args.args[0].checkpoint, self.cache)
        stages = [c.args[0] for c in self.worker.call_args_list]
        self.assertEqual([(a.verify_only, a.benchmark_all, a.profile) for a in stages],
                         [(True, False, False), (False, True, False), (False, False, True)])
        self.assertTrue(all(not a.smoke and not a.libero for a in stages))
        self.sim.assert_not_called()
        result, = self.cache.glob("suite-*/summary.json")
        self.assertEqual(json.loads(result.read_text())["checkpoint"], list(q.LIBERO_MODEL))

    def test_smoke_both_gpus(self):
        self.sim.return_value = dict(total=1, successes=1, success_rate=1.0, variant="5090_best")
        flags = self.base + ["--smoke", "--libero"]
        q.main(flags + ["--gpu", "5090"])
        sim = self.sim.call_args.args[0]
        self.assertEqual((sim.tasks, sim.episodes, sim.policy), ([0], 1, "best"))
        self.assertTrue(all(c.args[0].smoke for c in self.worker.call_args_list))
        self.select.return_value = ("4090", "driver")
        sys.path.insert(0, str(q.version("4090") / "baselines"))
        import launch
        with patch.object(launch, "run") as vendor:
            q.main(flags + ["--gpu", "4090"])
        opts = vendor.call_args.args[0]
        self.assertEqual((opts.tasks, opts.rounds, opts.episodes), ([0], 10, 1))
        self.assertEqual(set(opts.methods), {"tensorrt", "flashrt", "apxinf"})

    def test_verify_only_skips_five_way_timing(self):
        self.worker.side_effect = None
        self.worker.return_value = dict(frames_checked=20, frames_passed=20,
                                        passed=True, failures=[], input="held_frames")
        with patch.object(q, "CHECKOUT", self.cache / "source"):
            q.main(self.base + ["--gpu", "5090", "--verify-only"])
        self.assertTrue(self.worker.call_args.args[0].verify_only)
        self.flash.assert_not_called()
        self.sim.assert_not_called()
        result, = self.cache.glob("5090-*/summary.json")
        self.assertEqual(json.loads(result.read_text())["mode"], "verify")

    def test_reject_cache_inside_checkout(self):
        with self.assertRaisesRegex(SystemExit, "outside this checkout"):
            q.main(["--gpu", "5090", "--baselines", "all", "--cache", str(q.ROOT)])
        self.flash.assert_not_called()

    def test_setup_stops_before_measurement(self):
        q.main(self.base + ["--gpu", "5090", "--setup-only"])
        self.flash.assert_called_once()
        self.worker.assert_not_called()
        self.sim.assert_not_called()

    def test_legacy_cli_preserves_simulator_defaults(self):
        for flags, total in [([], 500), (["--smoke"], 10), (["--skip-libero"], 0)]:
            with self.subTest(flags=flags), patch.object(sys, "argv", [
                    "_suite_5090.py", "--cache", str(self.cache), *flags]):
                self.sim.reset_mock()
                self.sim.return_value = dict(total=total, successes=0, success_rate=0, variant="5090_best")
                suite.main()
                self.assertEqual(self.sim.call_count, int(total > 0))

    def test_failed_actions_keep_report_and_fail_run(self):
        def fail(args, folder, py, *, build):
            if args.verify_only:
                return dict(frames_checked=20, frames_passed=15, failures=[{"task": 0}])
            return self.measure(args, folder, py, build=build)
        self.worker.side_effect = fail
        with self.assertRaisesRegex(SystemExit, "Action checks failed"):
            q.main(self.base + ["--gpu", "5090"])
        report, = self.cache.glob("suite-*/summary.json")
        self.assertEqual(json.loads(report.read_text())["verify"]["frames_passed"], 15)
        self.assertEqual(self.worker.call_count, 3)

    def test_invalid_combinations(self):
        for flags in (["--rounds", "2"], ["--profile"], ["--smoke", "--verify-only"],
                      ["--tasks", "1"], ["--resume", "old"], ["--libero", "--verify-only"]):
            with self.subTest(flags=flags), self.assertRaises(SystemExit) as err:
                q.main(self.base + ["--gpu", "5090", *flags])
            self.assertEqual(err.exception.code, 2)
        self.worker.assert_not_called()
        self.flash.assert_not_called()

    def test_offline_without_checkout(self):
        with self.assertRaisesRegex(SystemExit, "Missing offline checkout"):
            suite.checkout(self.cache / "missing", "repo", "revision", True)
        suite.subprocess.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
