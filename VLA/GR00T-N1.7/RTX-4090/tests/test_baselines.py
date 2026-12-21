"""CPU-only regressions for native baseline reports and CLI selection."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU / "baselines"))
from measure import summarize  # noqa: E402

LAUNCH = [sys.executable, "-B", str(GPU.parent / "scripts/quickstart.py"), "--baselines", "all"]


class BaselineCLI(unittest.TestCase):
    def test_files(self):
        for gpu in ("4090", "5090"):
            with self.subTest(gpu=gpu):
                subprocess.run(LAUNCH + ["--gpu", gpu, "--check"], check=True, capture_output=True)

    def test_bad_combinations_fail_before_gpu_selection(self):
        for flags in (
            ["--gpu", "5090", "--lock-clocks"],
            ["--verify-only", "--libero"],
            ["--tasks", "0", "0"],
            ["--rounds", "0"],
            ["--episodes", "1"],
        ):
            with self.subTest(flags=flags):
                result = subprocess.run(LAUNCH + flags, capture_output=True)
                self.assertEqual(result.returncode, 2, result.stderr)


class BaselineReports(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.cfg = dict(tasks=[2], rounds=2, clocks="lock", episodes=1)
        self.frames = ["t02_i07_q00.npz", "t02_i07_q08.npz"]
        self.store(
            "probes",
            dict(
                checks={
                    self.frames[0]: dict(exceeded=[]),
                    self.frames[1]: dict(exceeded=["relative_action"], errors={"relative_action": 0.06}),
                }
            ),
        )
        self.speed = dict(
            fixtures=self.frames,
            seeds=[80508, 80509],
            clocks=["2520, 10501"],
            samples_ms=dict(cpu=[[10, 12], [14, 100]], model=[[7, 9], [8, 11]]),
        )
        self.store("reports/suite-speed", self.speed)
        self.episode = dict(task=2, initial=0, seed=2801, steps=227, success=True)
        self.store("reports/episodes", dict(episodes=[self.episode]))

    def store(self, name, data):
        path = self.work / name / "flashrt/t02.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def test_sample_counts_and_outliers_are_independent(self):
        report = summarize(self.work, self.cfg, "flashrt")
        self.assertEqual(report["e2e_p50_ms"], 13)
        self.assertEqual(report["calls_per_scope"], 4)
        self.assertEqual(report["successes"], 1)
        self.assertFalse(report["full_suite"])
        self.assertFalse(report["actions_within_limits"])
        self.assertIn(self.frames[1], report["action_failures"])

    def test_reject_incomplete_timings_clocks_or_bad_seed(self):
        for change in (
            dict(clocks=["2490, 10501"]),
            dict(seeds=[80504, 80505]),
            dict(samples_ms={"cpu": [[10], [11]]}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.store("reports/suite-speed", {**self.speed, **change})
                summarize(self.work, self.cfg, "flashrt")

    def test_reject_wrong_initial_state_on_resume(self):
        self.store("reports/episodes", dict(episodes=[{**self.episode, "initial": 1}]))
        with self.assertRaises(ValueError):
            summarize(self.work, self.cfg, "flashrt")


if __name__ == "__main__":
    unittest.main()
