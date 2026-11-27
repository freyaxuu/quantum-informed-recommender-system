"""Focused checks for the separate SBERT static-v1 experiment."""

import numpy as np
import pandas as pd

from experiments.static_v1_sbert.run import AdditiveMF, summarize_selection


def test_additive_head_changes_predictions_and_is_copied():
    means = np.array([[4.0, 2.0], [3.0, 5.0]])
    model = AdditiveMF(2, 2, 3, 3.5, 7, means)
    users = np.array([0, 1])
    items = np.array([0, 1])
    before = model.predict(users, items)
    model.prior_weight[0] = 0.0
    without_head = model.predict(users, items)
    assert np.allclose(before - without_head, 0.1 * (means[users, items] - 3.5))
    restored = model.copy()
    restored.prior_weight[0] = 0.6
    assert model.prior_weight[0] == 0.0


def test_control_gate_requires_paired_rmse_and_reference_kl():
    rows = []
    for seed in range(10):
        rows.append(dict(candidate="baseline", variant="baseline", seed=seed,
                         selection_rmse=1.0, selection_mae=0.8,
                         selection_dist_kl=np.nan, selected_epoch=3))
        for variant, rmse, kl in [
            ("real_prior", 0.99, 0.20),
            ("shuffled_prior", 0.995, 0.21),
            ("uniform_prior", 0.995, 0.21),
            ("random_prior", 0.995, 0.21),
        ]:
            for candidate in ("cond_user_itemtype", "cond_user_sbert_item", "cond_sbert_user_item"):
                rows.append(dict(candidate=candidate, variant=variant, seed=seed,
                                 selection_rmse=rmse, selection_mae=0.8,
                                 selection_dist_kl=kl, selected_epoch=3))
    _, screen = summarize_selection(pd.DataFrame(rows))
    assert screen.passes_control_gate.all()
    for row in rows:
        if row["candidate"] == "cond_user_sbert_item" and row["variant"] == "real_prior":
            row["selection_dist_kl"] = 0.22
    _, screen = summarize_selection(pd.DataFrame(rows))
    assert not bool(screen.set_index("candidate").loc["cond_user_sbert_item", "passes_control_gate"])
