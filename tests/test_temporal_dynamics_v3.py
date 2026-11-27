"""Causality, invariant pooling, matched capacity and active transition gradients."""
import copy
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.temporal_dynamics_v3.data import Batcher, build_examples
from experiments.temporal_dynamics_v3.models import TemporalRecommender, parameter_counts
from experiments.temporal_dynamics_v3.training import fit, state_statistics

CONFIG = json.loads((Path(__file__).resolve().parents[1] / "experiments/temporal_dynamics_v3/config.json").read_text())


def frame():
    return pd.DataFrame({"interaction_id": np.arange(12), "user_id": np.repeat([1, 2], 6),
        "user_idx": np.repeat([0, 1], 6), "item_idx": np.tile([0, 1, 2, 0, 2, 1], 2),
        "rating": np.tile([1., 5., 2., 4., 3., 2.], 2),
        "timestamp": [10, 20, 20, 30, 60, 100] * 2, "split": ["train"] * 4 + ["val", "test"] + ["train"] * 4 + ["val", "test"]})


class TemporalDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.config = {**CONFIG, "window": 4, "epochs": 2, "batch_size": 4}
        self.frame = frame()
        self.examples, self.statistics = build_examples(self.frame, 4)
        self.batcher = Batcher(self.examples, 1, 3)

    def model(self, kind):
        torch.manual_seed(0)
        return TemporalRecommender(kind, 2, 3, 3., self.config).eval()

    def test_causal_windows_exclude_target_ties_and_future(self):
        ex = self.examples
        np.testing.assert_array_equal(ex["length"], [0, 1, 1, 3, 4, 4] * 2)
        for index, positions in enumerate(ex["history_positions"]):
            used = positions[positions >= 0]
            self.assertNotIn(index, used)
            self.assertTrue((self.frame.iloc[used]["timestamp"] < self.frame.iloc[index]["timestamp"]).all())

    def test_time_features_and_normalizer_exclude_own_and_future_timestamps(self):
        changed = self.frame.copy()
        changed.loc[4, "timestamp"] = 70
        changed.loc[5, "timestamp"] = 1000000
        ex, statistics = build_examples(changed, 4)
        self.assertEqual(statistics, self.statistics)
        np.testing.assert_array_equal(ex["gaps"][4], self.examples["gaps"][4])
        np.testing.assert_array_equal(ex["gaps"][:4], self.examples["gaps"][:4])
        batch = self.batcher.batch(np.array([4]))
        altered_batch = Batcher(ex, 1, 3).batch(np.array([4]))
        with torch.no_grad():
            before = self.model("time").predict(batch)[0]
            after = self.model("time").predict(altered_batch)[0]
        torch.testing.assert_close(before, after)
        self.assertNotIn("timestamp", batch)

    def test_bag_is_invariant_to_eligible_history_permutations(self):
        model = self.model("bag")
        indices = np.array([3, 4, 5, 9, 10, 11])
        with torch.no_grad():
            original, _, states = model.predict(self.batcher.batch(indices))
            for replicate in range(3):
                shuffled, _, shuffled_states = model.predict(self.batcher.batch(indices, order="shuffle", replicate=replicate))
                torch.testing.assert_close(original, shuffled, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(states, shuffled_states, atol=1e-6, rtol=1e-6)

    def test_history_and_gap_controls_preserve_valid_tokens_and_target(self):
        indices = np.arange(12)
        original = self.batcher.batch(indices)
        for replicate in range(3):
            shuffled = self.batcher.batch(indices, order="shuffle", replicate=replicate)
            randomized_gap = self.batcher.batch(indices, gap="random", replicate=replicate)
            for key in ("target", "target_item", "length", "user"):
                torch.testing.assert_close(original[key], shuffled[key])
            torch.testing.assert_close(original["items"], randomized_gap["items"])
            torch.testing.assert_close(original["ratings"], randomized_gap["ratings"])
            for row, length in enumerate(original["length"]):
                length = int(length)
                self.assertEqual(sorted(original["items"][row, :length].tolist()), sorted(shuffled["items"][row, :length].tolist()))
                self.assertEqual(sorted(original["gaps"][row, :length].tolist()), sorted(randomized_gap["gaps"][row, :length].tolist()))
        self.assertTrue((self.batcher.batch(indices, gap="constant")["gaps"] == 0).all())

    def test_parameter_differences_and_shared_rating_head(self):
        bag, gru, time, dynamics = (self.model(kind) for kind in ("bag", "gru", "time", "dynamics"))
        counts = [parameter_counts(model)["parameters"] for model in (bag, gru, time, dynamics)]
        self.assertEqual(counts[1] - counts[0], 32)
        self.assertEqual(counts[2] - counts[1], 48)
        for model in (bag, time, dynamics):
            for key, value in gru.rating_head.state_dict().items():
                torch.testing.assert_close(value, model.rating_head.state_dict()[key])
            torch.testing.assert_close(gru.item.weight, model.item.weight)
        zero_control = self.model("dynamics")
        for key, value in dynamics.state_dict().items():
            torch.testing.assert_close(value, zero_control.state_dict()[key])

    def test_rating_predictions_cannot_consume_current_observed_rating(self):
        batch = self.batcher.batch(np.array([3, 4, 9, 10]))
        changed = copy.deepcopy(batch)
        changed["target"] += 100
        for kind in ("bag", "gru", "time", "dynamics"):
            model = self.model(kind)
            with torch.no_grad():
                before = model.predict(batch)[0]
                after = model.predict(changed)[0]
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_transition_target_is_stopped_and_loss_reaches_rating_encoder(self):
        model = self.model("dynamics").train()
        batch = self.batcher.batch(np.array([3, 4, 9, 10]))
        _, hidden, state = model.predict(batch)
        loss, mse, _, predicted, target = model.auxiliary(batch, hidden, state)
        self.assertFalse(target.requires_grad)
        self.assertTrue(predicted.requires_grad)
        self.assertTrue(torch.isfinite(mse))
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.encoder.parameters() if p.grad is not None), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.projection.parameters() if p.grad is not None), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.transition.parameters() if p.grad is not None), 0)

    def test_checkpoint_restores_minimum_validation_epoch(self):
        spec = {"name": "M2", "kind": "gru", "weight": 0., "order": "real", "gap": "real"}
        training = np.array([0, 1, 2, 3, 6, 7, 8, 9])
        model, history, metadata = fit(spec, self.config, self.batcher, training, np.array([4, 10]), 2, 3, 0)
        self.assertEqual(metadata["checkpoint_val_rmse"], min(row["val_rmse"] for row in history))
        self.assertEqual(metadata["selected_epoch"], min(history, key=lambda row: row["val_rmse"])["epoch"])

    def test_constant_state_collapse_is_not_hidden_by_layer_normalization(self):
        states = np.tile(np.arange(16), (12, 1)).astype(float)
        report = state_statistics(states, self.frame["user_idx"].to_numpy(), self.frame["timestamp"].to_numpy(), np.ones(12))
        self.assertTrue(report["collapsed"])
        self.assertEqual(report["latent_variance"], 0)
        self.assertEqual(report["effective_rank"], 0)


if __name__ == "__main__":
    unittest.main()
