"""V2-compatible causal windows with historical, rather than target-relative, time."""
from __future__ import annotations

import numpy as np
import torch

from experiments.temporal_qtp_v2.run_classical_gate import causal_examples


def build_examples(frame, window):
    examples = causal_examples(frame, window)
    examples.pop("gaps")  # V2's target-relative event ages must not enter V3.
    n = len(frame)
    event_log_gap = np.zeros(n, dtype=np.float64)
    history_positions = np.full((n, window), -1, dtype=np.int64)
    full_length = np.zeros(n, dtype=np.int64)
    target_gap_days, past_frequency = np.zeros(n), np.zeros(n)
    timestamps = frame["timestamp"].to_numpy(np.int64)
    for positions in frame.groupby("user_id", sort=False).indices.values():
        positions = np.asarray(positions)
        ts = timestamps[positions]
        event_log_gap[positions] = np.log1p(np.diff(ts, prepend=ts[0]) / 86400.)
        starts = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(positions)]):
            targets = positions[start:end]
            history = positions[max(0, start - window):start]
            full_length[targets] = start
            if len(history):
                history_positions[targets, :len(history)] = history
                target_gap_days[targets] = (ts[start] - ts[start - 1]) / 86400.
                past_frequency[targets] = start / max((ts[start - 1] - ts[0]) / 86400., 1.)
    training = frame["split"].to_numpy() == "train"
    center, scale = event_log_gap[training].mean(), event_log_gap[training].std()
    scale = float(max(scale, 1e-6))
    valid = history_positions >= 0
    historical_gaps = np.zeros((n, window), dtype=np.float32)
    historical_gaps[valid] = ((event_log_gap[history_positions[valid]] - center) / scale).astype(np.float32)
    examples.update({"gaps": historical_gaps, "history_positions": history_positions,
        "history_total": full_length, "target_gap_days": target_gap_days,
        "past_frequency": past_frequency, "timestamp": timestamps})
    statistics = {"log_gap_mean": float(center), "log_gap_std": scale,
                  "fit_event_count": int(training.sum()), "unit": "log1p(inter-event days)",
                  "constant_normalized_gap": 0.}
    return examples, statistics


class Batcher:
    def __init__(self, examples, seed, replicates):
        self.examples = examples
        n, window = examples["items"].shape
        padding = np.arange(window)[None, :] >= examples["length"][:, None]
        self.orders = {}
        for kind, salt in (("history", 609), ("gap", 1847)):
            for replicate in range(replicates):
                rng = np.random.default_rng(np.random.SeedSequence([seed, replicate, salt]))
                keys = rng.random((n, window))
                keys[padding] += 2
                self.orders[(kind, replicate)] = np.argsort(keys, axis=1, kind="stable")

    def batch(self, indices, order="real", gap="real", replicate=0):
        ex = self.examples
        items, ratings, gaps = (ex[name][indices] for name in ("items", "ratings", "gaps"))
        if order == "shuffle":
            permutation = self.orders[("history", replicate)][indices]
            items, ratings, gaps = (np.take_along_axis(value, permutation, axis=1) for value in (items, ratings, gaps))
        if gap == "constant":
            gaps = np.zeros_like(gaps)
        elif gap == "random":
            gaps = np.take_along_axis(gaps, self.orders[("gap", replicate)][indices], axis=1)
        result = {"items": torch.from_numpy(items), "ratings": torch.from_numpy(ratings), "gaps": torch.from_numpy(gaps)}
        result.update({key: torch.from_numpy(ex[key][indices]) for key in ("length", "user", "target_item", "target")})
        return result


def stratification(frame, examples):
    training = frame["split"].to_numpy() == "train"
    counts = frame.loc[training].groupby("user_idx").size()
    activity = frame["user_idx"].map(counts).to_numpy()
    activity_edges = np.unique(np.quantile(counts.to_numpy(), [1 / 3, 2 / 3]))
    frequency_edges = np.unique(np.quantile(examples["past_frequency"][training], [1 / 3, 2 / 3]))
    strata = {
        "history_length": np.searchsorted([10, 30, 100], examples["history_total"], side="right"),
        "interaction_frequency": np.searchsorted(frequency_edges, examples["past_frequency"], side="right"),
        "user_activity": np.searchsorted(activity_edges, activity, side="right"),
        "target_time_gap": np.searchsorted([1 / 24, 1, 7], examples["target_gap_days"], side="right"),
    }
    definitions = {"history_length_edges": [10, 30, 100], "frequency_edges": frequency_edges.tolist(),
        "activity_edges": activity_edges.tolist(), "target_gap_days_edges": [1 / 24, 1, 7],
        "boundary_policy": "left-closed bins; searchsorted side=right", "fit_scope": "outer training only"}
    return strata, definitions
