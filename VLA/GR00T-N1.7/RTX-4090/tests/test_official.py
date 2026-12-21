"""CPU-only regression tests for GR00T Official timing and action checks."""
import os
import unittest
from unittest.mock import patch

if __package__:
    from . import bench, official
else:
    import bench, official


def record(task):
    offset = task * 4
    return dict(task=task, seeds=[80504 + 2 * task, 80505 + 2 * task],
                fixtures=[f"t{task:02d}_i07_q{q:02d}.npz" for q in (0, 8)],
                action_max_abs_error=[0.0, 0.0], clocks=[[2520, 10501]],
                samples_ms={scope: [[offset + base + j, offset + base + j + 1] for j in (0, 2)]
                            for scope, base in (("cpu", 11), ("model", 1))})


class OfficialBenchmark(unittest.TestCase):
    def test_separate_scope_percentiles(self):
        out = official.summarize([record(0), record(1)], [0, 1], 2, "strict")
        self.assertEqual(out["frames_passed"], 4)
        self.assertEqual(list(out["latency"]), ["gr00t_official"])
        values = out["latency"]["gr00t_official"]
        self.assertEqual(values["n"], 8)
        self.assertEqual(values["p50_ms"], 14.5)
        self.assertAlmostEqual(values["p95_ms"], 17.65)
        self.assertEqual(values["model_p50_ms"], 4.5)
        self.assertAlmostEqual(values["model_p95_ms"], 7.65)

    def test_verify_only(self):
        row = record(3)
        row.update(samples_ms={"cpu": [[], []], "model": [[], []]}, clocks=[])
        out = official.summarize([row], [3], 0, "observe")
        self.assertTrue(out["passed"])
        self.assertNotIn("latency", out)

    def test_invalid_records(self):
        with self.assertRaises(ValueError):
            official.summarize([record(0), record(0)], [0, 0], 2, "observe")
        for key, bad in (("clocks", []), ("action_max_abs_error", [0., float("nan")]),
                         ("fixtures", ["wrong", "frame"]), ("seeds", [0, 1])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                official.summarize([{**record(0), key: bad}], [0], 2, "observe")
        for sample in ([1], [2, float("inf")], [1, -2]):
            row = record(0)
            row["samples_ms"]["model"][0] = sample
            with self.assertRaises(ValueError):
                official.summarize([row], [0], 2, "observe")

    def test_clock_policy(self):
        row = record(0)
        row["clocks"][0][0] = 2400
        self.assertFalse(official.summarize([row], [0], 2, "observe")["clock_in_range"])
        with self.assertRaises(ValueError):
            official.summarize([row], [0], 2, "strict")

    def test_warmups_and_alternating_order(self):
        clocks = []
        with patch.object(bench, "query", return_value="2520,10501"), \
                patch.dict(os.environ, GROOT_CLOCK_POLICY="strict"):
            steps = list(bench.timing_schedule(2, clocks))
        self.assertEqual(sum(not keep for _, _, keep in steps), 4 * bench.WARMUP)
        self.assertEqual([(j, scope) for j, scope, keep in steps if keep],
                         [(0, "cpu"), (0, "model"), (1, "model"), (1, "cpu"),
                          (0, "model"), (0, "cpu"), (1, "cpu"), (1, "model")])
        self.assertEqual(clocks, [[2520, 10501]] * 2)


if __name__ == "__main__":
    unittest.main()
