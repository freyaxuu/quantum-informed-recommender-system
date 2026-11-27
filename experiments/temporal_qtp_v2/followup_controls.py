"""Frozen-state controls and paired statistics for the classical QTP follow-up."""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_states(hidden, centers):
    return ((hidden[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)


def shuffle_training_order(frame: pd.DataFrame, seed: int):
    """Move interaction identities onto synthetic within-user training time slots."""
    if not (frame["split"] == "train").all():
        raise ValueError("Only outer-training interactions may be shuffled")
    order = np.arange(len(frame))
    for user, positions in frame.groupby("user_id", sort=False).indices.items():
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(user), 530]))
        order[positions] = rng.permutation(positions)
    shuffled = frame.iloc[order].copy().reset_index(drop=True)
    shuffled["timestamp"] = frame["timestamp"].to_numpy()
    np.testing.assert_array_equal(shuffled["user_id"], frame["user_id"])
    return shuffled


def static_user_states(reference, ref_users, ref_timestamps, target_users,
                       target_timestamps, centers):
    """A prefix-only mean hidden representation, fixed before any head target."""
    n_users = int(max(ref_users.max(), target_users.max()) + 1)
    sums = np.zeros((n_users, reference.shape[1]), dtype=np.float64)
    np.add.at(sums, ref_users, reference)
    counts = np.bincount(ref_users, minlength=n_users)
    max_timestamp = np.full(n_users, -1, dtype=np.int64)
    np.maximum.at(max_timestamp, ref_users, ref_timestamps)
    if np.any(counts[target_users] == 0):
        raise ValueError("A static user representation requires an observed prefix")
    if np.any(max_timestamp[target_users] >= target_timestamps):
        raise ValueError("Static user representation exposes same-time/future history")
    means = (sums / np.maximum(counts[:, None], 1)).astype(np.float32)
    return assign_states(means, centers), means, max_timestamp


def prior_nll(prior, states, residual_bins):
    return -np.log(np.maximum(prior[states, residual_bins], 1e-12))


def softbin_nll(correction, centers, residual_bins, tau):
    logits = -(np.asarray(correction, dtype=np.float64)[:, None] - centers[None, :]) ** 2 / tau
    peak = logits.max(axis=1)
    log_normalizer = peak + np.log(np.exp(logits - peak[:, None]).sum(axis=1))
    return log_normalizer - logits[np.arange(len(logits)), residual_bins]


def mutual_information(states, bins, bin_count):
    counts = np.bincount(states * bin_count + bins,
                         minlength=(int(states.max()) + 1) * bin_count).reshape(-1, bin_count)
    joint = counts / counts.sum()
    independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
    used = joint > 0
    return float(np.sum(joint[used] * np.log(joint[used] / independent[used])))


def information_diagnostics(state_sets, bins, users, bin_count, state_count, seed, draws):
    """Plug-in MI with global and user-preserving finite-sample nulls."""
    def estimates(labels):
        result = {name: mutual_information(states, labels, bin_count) for name, states in state_sets.items()}
        joint = state_sets["static"] * state_count + state_sets["real"]
        result["real_given_static"] = mutual_information(joint, labels, bin_count) - result["static"]
        return result
    observed = estimates(bins)
    marginal = np.bincount(bins, minlength=bin_count) / len(bins)
    marginal = marginal[marginal > 0]
    entropy = float(-np.sum(marginal * np.log(marginal)))
    grouped_positions = np.argsort(users, kind="stable")
    rng = np.random.default_rng(seed + 763)
    nulls = {kind: {name: [] for name in observed} for kind in ("global", "within_user")}
    for _ in range(draws):
        labels_global = rng.permutation(bins)
        labels_user = np.empty_like(bins)
        labels_user[grouped_positions] = bins[np.lexsort((rng.random(len(bins)), users))]
        for kind, labels in (("global", labels_global), ("within_user", labels_user)):
            for name, value in estimates(labels).items():
                nulls[kind][name].append(value)
    rows, raw = [], {}
    for kind, values in nulls.items():
        for name, observed_mi in observed.items():
            baseline = np.asarray(values[name])
            raw[f"{kind}_{name}"] = baseline
            conditioning_entropy = entropy - observed.get("static", 0) if name == "real_given_static" else entropy
            rows.append({"state_kind": name, "permutation_kind": kind, "n": len(bins),
                "occupied_states": len(np.unique(state_sets["real" if name == "real_given_static" else name])),
                "observed_mi_nats": observed_mi,
                "conditional_entropy_nats": conditioning_entropy - observed_mi,
                "permutation_mean_mi": float(baseline.mean()),
                "permutation_ci_low": float(np.quantile(baseline, 0.025)),
                "permutation_ci_high": float(np.quantile(baseline, 0.975)),
                "observed_minus_permutation_mean": float(observed_mi - baseline.mean()),
                "monte_carlo_p": float((1 + (baseline >= observed_mi).sum()) / (1 + draws)),
                "permutations": draws})
    return rows, raw


class PairedUserBootstrap:
    """Common user draws across seeds and methods, with separate seed intervals."""
    def __init__(self, users, draws=2000, seed=42):
        _, self.inverse = np.unique(users, return_inverse=True)
        self.n_users = int(self.inverse.max() + 1)
        counts = np.bincount(self.inverse, minlength=self.n_users)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, self.n_users, size=(draws, self.n_users))
        self.weights = np.stack([np.bincount(row, minlength=self.n_users) for row in indices]).astype(np.float64)
        self.draw_counts = self.weights @ counts
        self.draws, self.seed = draws, seed

    def distribution(self, values, root=False):
        sums = np.stack([np.bincount(self.inverse, weights=row, minlength=self.n_users) for row in values])
        means = sums @ self.weights.T / self.draw_counts[None, :]
        if root:
            means = np.sqrt(means)
        return means.mean(axis=0)

    def compare(self, candidate, comparator, root=False):
        left = np.asarray(candidate, dtype=np.float64)
        right = np.asarray(comparator, dtype=np.float64)
        seed_left, seed_right = left.mean(axis=1), right.mean(axis=1)
        if root:
            seed_left, seed_right = np.sqrt(seed_left), np.sqrt(seed_right)
        per_seed = seed_right - seed_left
        draws = self.distribution(right, root) - self.distribution(left, root)
        seed_ci = [np.nan, np.nan]
        if len(per_seed) > 1:
            rng = np.random.default_rng(self.seed + 993)
            seed_draws = rng.choice(per_seed, size=(self.draws, len(per_seed)), replace=True).mean(axis=1)
            seed_ci = np.quantile(seed_draws, [0.025, 0.975])
        return {"gain": float(per_seed.mean()), "user_ci_low": float(np.quantile(draws, 0.025)),
                "user_ci_high": float(np.quantile(draws, 0.975)),
                "seed_ci_low": float(seed_ci[0]), "seed_ci_high": float(seed_ci[1]),
                "positive_seeds": int((per_seed > 0).sum()), "seeds": len(per_seed)}
