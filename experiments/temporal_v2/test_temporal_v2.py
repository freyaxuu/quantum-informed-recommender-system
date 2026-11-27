#!/usr/bin/env python3
"""Fast unit checks for V2 model shapes and parameter matching."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.temporal_v2.run_temporal_v2 import (
    V2Config,
    build_classical_model,
    build_quantum_model,
    paired_summary,
    parameter_count,
)


class TemporalV2UnitTests(unittest.TestCase):
    def config(self) -> V2Config:
        root = Path(__file__).resolve().parents[2]
        tmp = Path(tempfile.gettempdir()) / "qprior-temporal-v2-tests"
        return V2Config(
            data_dir=root / "data/ml-100k",
            out_dir=tmp / "results",
            models_dir=tmp / "models",
            baseline_summary=root / "results/svd_baseline_grid/summary.csv",
        )

    def test_parameter_match(self):
        classical = build_classical_model(0)
        quantum = build_quantum_model(self.config(), 0)
        self.assertEqual(parameter_count(classical), 81)
        self.assertEqual(parameter_count(quantum), 81)

    def test_output_shapes_and_finite(self):
        import torch

        x = torch.zeros((3, 8), dtype=torch.float32)
        for model in (build_classical_model(1), build_quantum_model(self.config(), 1)):
            output = model(x).detach().numpy()
            self.assertEqual(output.shape, (3,))
            self.assertTrue(np.isfinite(output).all())

    def test_paired_summary_signs(self):
        summary = paired_summary([0.1, 0.2, -0.05, 0.3, 0.1])
        self.assertEqual(summary["positive_seeds"], 4)
        self.assertGreater(summary["mean"], 0)
        self.assertLess(summary["ci95_low"], summary["ci95_high"])


if __name__ == "__main__":
    unittest.main()
