"""Focused tests for the shuffled/static QTP controls and uncertainty estimates."""
import unittest

import numpy as np
import pandas as pd

from experiments.temporal_qtp_v2.followup_controls import (
    PairedUserBootstrap, information_diagnostics, prior_nll,
    shuffle_training_order, softbin_nll, static_user_states,
)
from experiments.temporal_qtp_v2.run_classical_gate import causal_examples


class QTPFollowupTests(unittest.TestCase):
    def training_frame(self):
        return pd.DataFrame({"interaction_id": np.arange(12), "user_id": np.repeat([1, 2], 6),
            "user_idx": np.repeat([0, 1], 6), "item_idx": np.arange(12),
            "timestamp": [10, 20, 20, 30, 40, 50] * 2,
            "rating": np.tile([1., 2., 3., 4., 5., 2.], 2), "split": "train"})

    def test_shuffle_moves_whole_events_and_preserves_users_slots_and_target_set(self):
        frame = self.training_frame()
        shuffled = shuffle_training_order(frame, 0)
        again = shuffle_training_order(frame, 0)
        pd.testing.assert_frame_equal(shuffled, again)
        self.assertFalse(np.array_equal(shuffled["interaction_id"], frame["interaction_id"]))
        np.testing.assert_array_equal(shuffled["timestamp"], frame["timestamp"])
        for user in [1, 2]:
            self.assertEqual(set(shuffled.loc[shuffled["user_id"] == user, "interaction_id"]),
                             set(frame.loc[frame["user_id"] == user, "interaction_id"]))
        source = frame.set_index("interaction_id").loc[shuffled["interaction_id"]]
        np.testing.assert_array_equal(source["rating"], shuffled["rating"])
        np.testing.assert_array_equal(source["item_idx"], shuffled["item_idx"])
        examples = causal_examples(shuffled, 3)
        self.assertTrue(np.all(examples["max_history_timestamp"] < shuffled["timestamp"]))
        for index, row in shuffled.iterrows():
            used = examples["items"][index, :examples["length"][index]]
            self.assertNotIn(row["item_idx"] + 1, used)

    def test_shuffling_rejects_evaluation_interactions(self):
        frame = self.training_frame()
        frame.loc[5, "split"] = "val"
        with self.assertRaises(ValueError):
            shuffle_training_order(frame, 0)

    def test_static_representation_is_fixed_and_rejects_future_information(self):
        hidden = np.array([[0., 0.], [2., 0.], [0., 2.], [0., 4.]], dtype=np.float32)
        users, timestamps = np.array([0, 0, 1, 1]), np.array([1, 2, 1, 2])
        lookup, means, maximum = static_user_states(hidden, users, timestamps,
            np.array([0, 1, 0]), np.array([3, 3, 10]), np.array([[1., 0.], [0., 3.]]))
        np.testing.assert_array_equal(lookup, [0, 1])
        np.testing.assert_array_equal(means, [[1, 0], [0, 3]])
        np.testing.assert_array_equal(maximum, [2, 2])
        with self.assertRaises(ValueError):
            static_user_states(hidden, users, timestamps, np.array([0]), np.array([2]), means)

    def test_user_permutation_exposes_static_confounding(self):
        users = np.repeat([0, 1], 20)
        bins = users.copy()
        rows, _ = information_diagnostics({"real": users, "static": users}, bins, users, 2, 2, 0, 30)
        global_row = next(row for row in rows if row["state_kind"] == "real" and row["permutation_kind"] == "global")
        user_row = next(row for row in rows if row["state_kind"] == "real" and row["permutation_kind"] == "within_user")
        self.assertAlmostEqual(global_row["observed_mi_nats"], np.log(2))
        self.assertGreater(global_row["observed_minus_permutation_mean"], 0.5)
        self.assertAlmostEqual(user_row["observed_minus_permutation_mean"], 0)
        self.assertEqual(user_row["monte_carlo_p"], 1)

    def test_conditional_mi_can_recover_information_hidden_in_static_marginals(self):
        static = np.tile([0, 0, 1, 1], 10)
        real = np.tile([0, 1, 0, 1], 10)
        bins = static ^ real
        rows, _ = information_diagnostics({"real": real, "static": static}, bins, np.zeros(40, dtype=int), 2, 2, 0, 5)
        row = next(row for row in rows if row["state_kind"] == "real_given_static")
        self.assertAlmostEqual(row["observed_mi_nats"], np.log(2))
        self.assertAlmostEqual(row["conditional_entropy_nats"], 0)

    def test_user_bootstrap_preserves_pairing_sign_and_unequal_cluster_sizes(self):
        users = np.array([0, 0, 0, 1])
        boot = PairedUserBootstrap(users, draws=100)
        result = boot.compare(np.zeros((2, 4)), np.ones((2, 4)), root=True)
        self.assertEqual(result["gain"], 1)
        self.assertEqual(result["user_ci_low"], 1)
        self.assertEqual(result["seed_ci_low"], 1)
        identical = boot.compare(np.array([[1., 3., 2., 9.]]), np.array([[1., 3., 2., 9.]]))
        self.assertEqual(identical["user_ci_low"], 0)
        self.assertEqual(identical["user_ci_high"], 0)

    def test_nll_definitions_are_finite_and_do_not_silently_use_rating_loss(self):
        table = np.array([[0.25, 0.75]])
        np.testing.assert_allclose(prior_nll(table, np.zeros(2, dtype=int), np.array([0, 1])), -np.log([0.25, 0.75]))
        nll = softbin_nll(np.array([0., 1.]), np.array([-1., 0., 1.]), np.array([1, 2]), 0.3)
        self.assertTrue(np.isfinite(nll).all())
        self.assertTrue((nll >= 0).all())


if __name__ == "__main__":
    unittest.main()
