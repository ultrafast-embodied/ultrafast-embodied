"""CPU-only checks for the RTX 5090 measurement protocol."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import block_markers as marks
import compare


class Comparison(unittest.TestCase):
    def test_tasks_share_one_export(self):
        for profile, smoke in [(False, True), (False, False), (True, False)]:
            with self.subTest(profile=profile, smoke=smoke), TemporaryDirectory() as tmp:
                argv = ["compare.py", "--run", tmp, "--flashrt", tmp]
                if profile:
                    argv.append("--profile")
                if smoke:
                    argv.append("--smoke")
                with patch("sys.argv", argv), patch.dict("os.environ", NVCC="nvcc"), \
                        patch.object(compare, "summarize", return_value={}), \
                        patch("subprocess.check_output", return_value="revision"), patch("subprocess.run") as run:
                    compare.main()
                    workers = [c.args[0][-4:-1] for c in run.call_args_list if "--worker" in c.args[0]]
                    tasks = range(1 if smoke else 10)
                    self.assertEqual({w[1] for w in workers}, {str(t) for t in tasks})
                    self.assertEqual([w[0] for w in workers if w[2] == "build"], [] if profile else [compare.TRT])
                    self.assertEqual(len(workers), 3 * len(tasks) if profile else 1 + 10 * len(tasks))
                    self.assertEqual({w[2] for w in workers if w[0] == compare.GRAPH},
                                     {"blocks"} if profile else {"plain", "marked"})

    def test_shared_frames(self):
        from bench import task_cases
        prompts, samples = set(), set()
        for task in range(10):
            prompt, cases, frames, seeds = task_cases(task)
            prompts.add(prompt)
            samples.update(frames)
            for j, (obs, noise) in enumerate(cases):
                self.assertEqual(obs["video.image"].shape, (1, 1, 256, 256, 3))
                self.assertEqual(obs["state.gripper"].shape, (1, 1, 2))
                self.assertEqual(seeds[j], 80504 + 2 * task + j)
                gold = torch.randn((1, 40, 132), dtype=torch.bfloat16,
                                   generator=torch.Generator().manual_seed(seeds[j]))
                self.assertTrue(torch.equal(gold, noise))
        self.assertEqual((len(prompts), len(samples)), (10, 20))

    def test_graph_spans(self):
        labels = ["model", *marks.BLOCKS, "KP_side", "KE_side"]
        counts = dict(PRE=0, POST=0, KP_side=0, KE_side=0, KP=2, KE=4, DiT=4, KO=4, KU=4)
        values = torch.tensor([[0, 10000, counts.get(k, 1), 10000] for k in labels])
        values[0] = torch.tensor([0, 5000000, 1, 5000000])
        with patch.object(marks, "labels", labels), patch.object(marks, "buffer", values):
            host = {"PRE": 0.25, "POST": 0.125}
            row = marks.read(6, host, flash=False, graph=True)
            self.assertEqual(row["outside_pre_post_model"], 0.625)
            values[labels.index("DiT"), 2] = 3
            with self.assertRaisesRegex(ValueError, "DiT"):
                marks.read(6, host, flash=False, graph=True)

    def test_marker_insertion(self):
        root = compare.ROOT
        functions = [
            ("src/engine/runtime.py", "startup", marks.ours_startup, 9),
            ("src/engine/runtime.py", "complete", marks.ours_complete, 2),
            ("src/engine/dit/decode.py", "KO_KU", marks.ours_output, 2),
            ("baselines/flashrt/frontend.py", "_prepare_complete_visual", marks.flash_visual, 2),
        ]
        with patch.object(marks, "labels", ["model", *marks.BLOCKS]):
            for path, name, transform, expected in functions:
                tree = ast.parse((root / path).read_text(encoding="utf8"))
                fn = marks.nested(tree, name)
                transform(fn)
                compile(ast.fix_missing_locations(tree), path, "exec")
                self.assertEqual(ast.unparse(fn).count("_span("), expected)

    def test_side_stream_and_missing_stamp(self):
        labels = ["model", *marks.BLOCKS, "KP_side", "KE_side"]
        counts = {"DiT": 4, "KO": 4, "KU": 4, "KE": 3, "KP_side": 2}
        values = torch.tensor([[0, 10000, counts.get(k, 1), 10000] for k in labels])
        values[0] = torch.tensor([0, 5000000, 1, 5000000])
        with patch.object(marks, "labels", labels), patch.object(marks, "buffer", values):
            row = marks.read(6, {}, False)
            self.assertEqual(row["outside_model"], 1)
            self.assertAlmostEqual(row["KP"], 0.02)
            self.assertAlmostEqual(row["KE"], 0.02)
            values[0, 2] = 0
            with self.assertRaises(ValueError):
                marks.read(6, {}, False)

    def test_same_length_different_tasks_and_pooled_p50(self):
        with TemporaryDirectory() as tmp, patch.object(compare, "REPEAT", 3):
            run = Path(tmp)
            for task, values in enumerate(((1, 2, 12), (4, 8, 9))):
                for name in ("one", "two"):
                    report = dict(task=task, tokens=149, prompt=str(task), ids=[[task]], grid=[],
                                  input_sha256=str(task), samples_ms=[{"cpu": v} for v in values])
                    path = run / f"task-{task}_{name}_plain.json"
                    path.write_text(json.dumps(report))
            args = (run, ["one", "two"], ["plain"], (0, 1))
            result = compare.summarize(*args)
            self.assertEqual(len(result["tasks"]), 2)
            self.assertEqual(result["pooled_p50_ms"]["one"]["cpu"], 6)
            report["input_sha256"] = "different"
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                compare.summarize(*args)


if __name__ == "__main__":
    unittest.main()
