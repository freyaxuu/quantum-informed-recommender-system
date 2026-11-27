"""Causality, held-out targets, paired controls, and differentiable QTP loss."""
import copy
import unittest

import numpy as np
import pandas as pd
import torch

from experiments.temporal_qtp_v2.run_classical_gate import (
    Config, CorrectionHead, ReferenceGRU, bootstrap_comparison, causal_examples,
    empirical_table, fit_head, make_priors, prior_kl, split_reference_train, tensors,
)


def events():
    return pd.DataFrame({"interaction_id": np.arange(8), "user_id": [1] * 4 + [2] * 4,
        "user_idx": [0] * 4 + [1] * 4, "item_idx": [0, 1, 2, 0] * 2,
        "timestamp": [10, 20, 20, 30, 10, 20, 20, 30], "rating": [1., 2., 3., 4.] * 2})


class QTPTests(unittest.TestCase):
    def test_timestamp_ties_and_target_rating_cannot_enter_own_history(self):
        frame = events()
        original = causal_examples(frame, 3)
        np.testing.assert_array_equal(original["length"], [0, 1, 1, 3] * 2)
        changed = frame.copy()
        changed.loc[2, "rating"] = 5
        after = causal_examples(changed, 3)
        for key in ("items", "ratings", "gaps", "length"):
            np.testing.assert_array_equal(original[key][:3], after[key][:3])
        self.assertNotEqual(original["ratings"][3, 2], after["ratings"][3, 2])
        self.assertTrue(np.all(original["max_history_timestamp"] < frame["timestamp"]))

    def test_inner_train_suffix_is_held_out_at_strict_boundaries(self):
        frame = events()
        prefix = split_reference_train(frame, 0.75)
        for user in frame["user_id"].unique():
            rows = frame["user_id"] == user
            self.assertLess(frame.loc[rows & prefix, "timestamp"].max(),
                            frame.loc[rows & ~prefix, "timestamp"].min())
        changed = frame.copy()
        changed.loc[~prefix, "rating"] = 5
        before, after = causal_examples(frame, 3), causal_examples(changed, 3)
        for key in ("target", "ratings", "items"):
            np.testing.assert_array_equal(before[key][prefix], after[key][prefix])

    def test_history_encoding_excludes_target_item_and_rating(self):
        cfg = Config(window=3, hidden=4, embedding=3)
        model = ReferenceGRU(2, 3, 3.0, cfg).eval()
        original = causal_examples(events(), 3)
        batch = tensors(original, np.array([1, 2]))
        with torch.no_grad():
            _, hidden, _ = model(batch)
            batch["target_item"] = torch.tensor([3, 1])
            batch["target"] += 1
            _, altered_hidden, _ = model(batch)
        torch.testing.assert_close(hidden, altered_hidden)

    def test_table_normalizes_empty_rows_and_preserves_control_marginal(self):
        states, bins = np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2])
        cfg = Config(states=3, bins=3)
        counts, prior = empirical_table(states, bins, 3, 3, 0.5)
        np.testing.assert_array_equal(counts, [[2, 0, 0], [0, 1, 1], [0, 0, 0]])
        np.testing.assert_allclose(prior.sum(axis=1), 1)
        np.testing.assert_allclose(prior[2], 1 / 3)
        _, priors = make_priors(states, bins, cfg, 0.5, 0)
        expected = (counts.sum(axis=0) + 3 * 0.5) / (counts.sum() + 9 * 0.5)
        np.testing.assert_allclose(priors["E7_marginal"][0], expected)
        recovered_permuted = priors["permuted"] * (counts.sum(axis=1, keepdims=True) + 1.5) - 0.5
        np.testing.assert_allclose(recovered_permuted.sum(axis=0), counts.sum(axis=0))

    def test_prior_loss_reaches_head_but_not_frozen_reference(self):
        head = CorrectionHead(4)
        reference = torch.nn.Linear(3, 4).requires_grad_(False)
        x = reference(torch.ones(5, 3))
        prior = torch.tensor([[0.1, 0.2, 0.7]] * 5)
        loss = prior_kl(head(x), torch.tensor([-1., 0., 1.]), prior, 0.3)
        loss.backward()
        self.assertGreater(float(head.layers[-1].bias.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        self.assertTrue(torch.isfinite(loss))

    def test_zero_prior_replays_identical_head_and_restores_best_epoch(self):
        rng = np.random.default_rng(4)
        train = {"x": rng.normal(size=(12, 4)).astype(np.float32), "base": np.full(12, 3., np.float32),
                 "target": np.full(12, 4., np.float32), "state": np.zeros(12, dtype=int)}
        val = copy.deepcopy(train)
        val["target"][:] = 2.5
        cfg = Config(head_epochs=4, batch_size=4)
        head_a, epoch_a, history = fit_head(train, val, None, [-1., 0., 1.], 0, 1, cfg, 0)
        head_b, epoch_b, _ = fit_head(train, val, np.full((1, 3), 1 / 3), [-1., 0., 1.], 0, 0.1, cfg, 0)
        self.assertEqual(epoch_a, epoch_b)
        self.assertEqual(epoch_a, min(history, key=lambda row: row["val_rmse"])["epoch"])
        for key, value in head_a.state_dict().items():
            torch.testing.assert_close(value, head_b.state_dict()[key])

    def test_paired_cluster_bootstrap_positive_means_e4_better(self):
        truth = np.full(8, 3.)
        result = bootstrap_comparison(truth, np.full((2, 8), 3.), np.full((2, 8), 4.),
                                      np.repeat(np.arange(4), 2), draws=100)
        self.assertEqual(result["rmse_gain"], 1.)
        self.assertEqual(result["user_ci_low"], 1.)
        self.assertEqual(result["positive_seeds"], 2)
        self.assertEqual(result["seed_ci_low"], 1.)


if __name__ == "__main__":
    unittest.main()
