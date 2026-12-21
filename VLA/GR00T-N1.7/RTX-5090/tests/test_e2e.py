"""CPU regression tests for the numerical checks in e2e.py."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import e2e
from bench import FIELDS, task_cases


class ActionChecks(unittest.TestCase):
    def test_fields_and_shapes(self):
        fields = {k: np.ones((1, 16, 1)) for k in FIELDS}
        expected = e2e.action_vector(fields)
        self.assertEqual(expected.shape, (1, 16, 7))
        for bad in ({"x": np.ones((1, 16, 1))}, dict(fields, x=np.ones((16,))),
                    dict(fields, x=np.full((1, 16, 1), np.nan))):
            with self.assertRaises(ValueError):
                e2e.action_vector(bad)

    def test_limits(self):
        target = np.ones((1, 16, 7))
        self.assertTrue(e2e.compare(target, target)["passed"])
        # Independently cross the absolute, RMS, and relative limits.
        outlier = target.copy()
        outlier[0, 0, 0] += 0.11
        self.assertFalse(e2e.compare(target, outlier)["passed"])
        self.assertFalse(e2e.compare(target, target + 0.03)["passed"])
        self.assertFalse(e2e.compare(target * 0.1, target * 0.11)["passed"])

    def test_seeded_inputs_and_replay(self):
        _, cases, _, _ = task_cases(2)
        calls = []

        def predict(obs, noise):
            calls.append(noise)
            return {k: np.full((1, 16, 1), float(noise[0, 0, 0])) for k in FIELDS}

        args = SimpleNamespace(warmup=2, repeat=5)
        with patch.object(torch.cuda, "synchronize"):
            vectors, samples = e2e.measure(predict, cases, args)
        self.assertEqual((len(vectors), len(samples), len(calls)), (2, 5, 10))
        for i, noise in enumerate(calls[-5:]):
            self.assertTrue(torch.equal(noise, cases[i % 2][1]))

    def test_noise_supplied_exactly_once(self):
        ref = e2e.Eager.__new__(e2e.Eager)
        _, ref.noise = task_cases(2)[1][0]
        args = dict(size=(1, 40, 132), device="cpu", dtype=torch.bfloat16)
        self.assertTrue(torch.equal(ref.initial_noise(**args), task_cases(2)[1][0][1]))
        with self.assertRaises(RuntimeError):
            ref.initial_noise(**args)


if __name__ == "__main__":
    unittest.main()
