"""CPU-only regressions for the 4090 benchmark controller. No device commands run."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import bench
else:
    import bench


class TimingController(unittest.TestCase):
    def test_lock_is_opt_in(self):
        with patch.object(bench.subprocess, "run") as command, patch.object(bench, "query") as query:
            for policy in ("observe", "strict"):
                with bench.clock_policy(policy):
                    pass
            query.assert_not_called()
            command.assert_not_called()

    def test_reset_after_worker_failure(self):
        with patch.object(bench, "query", return_value="2"), \
             patch.object(bench.subprocess, "check_output", return_value=""), \
             patch.object(bench.subprocess, "run") as command:
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                with bench.clock_policy("lock"):
                    raise RuntimeError("stopped")
        calls = [c.args[0] for c in command.call_args_list]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][-4:], ["-i", "2", "-lgc", "2520,2520"])
        self.assertEqual(calls[1][-3:], ["-i", "2", "-rgc"])

    def test_busy_device_unchanged(self):
        with patch.object(bench, "query", return_value="0"), \
             patch.object(bench.subprocess, "check_output", return_value="1234"), \
             patch.object(bench.subprocess, "run") as command:
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                with bench.clock_policy("lock"):
                    self.fail("An occupied GPU cannot be locked")
            command.assert_not_called()

    def test_order_and_pooled_median(self):
        calls = []

        def task(argv, **kwargs):
            name = argv[argv.index("--method") + 1]
            i = int(argv[argv.index("--task") + 1])
            calls.append((name, i))
            value = (30 if name == "original_gr00t" else 10) + i
            samples = [[value] * 2, [value] * 2]
            record = dict(method=name, task=i, prompt=str(i), fixtures=["a", "b"], seeds=[1, 2],
                          actions=[], clocks=[[2520, 10251]], samples_ms=dict(cpu=samples, model=samples))
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps(record))

        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, COSMOS=tmp, GROOT_CLOCK_POLICY="strict"), \
             patch.object(bench.subprocess, "run", side_effect=task):
            path = Path(tmp) / "report.json"
            path.write_text(json.dumps(dict(correctness_passed=True, variant="4090_best",
                                            tasks=[dict(language=str(i)) for i in range(10)])))
            bench.benchmark(path, rounds=2)
            data = json.loads(path.read_text())
        self.assertEqual(calls, [(k, i) for k in ("original_gr00t", "4090_best") for i in range(10)])
        self.assertTrue(data["passed"])
        self.assertEqual(data["summary"]["4090_best"]["n"], 40)
        self.assertEqual(data["speedups"]["original_gr00t"][0], 34.5 / 14.5)


if __name__ == "__main__":
    unittest.main()
