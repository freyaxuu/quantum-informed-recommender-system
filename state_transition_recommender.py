#!/usr/bin/env python3
"""Markov-state transition-prior recommender for MovieLens 100K.

This is the first temporal redesign experiment: make next taste-state
prediction explicit, then test whether a train-only empirical
P(S_t | S_{t-1}) prior helps beyond shuffled, uniform, random, and
occupancy controls.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from qiml_prior_experiments import (
    compare_distributions,
    fit_stat_biases,
    load_movielens,
    normalize_probs,
    temporal_split,
)
from temporal_qiml_experiments import (
    TemporalConfig,
    add_indices,
    add_stat_columns,
    build_item_cluster_maps,
    build_sequence_rows,
    standardize_features,
    state_occupancy,
    state_transition_matrix,
)


@dataclass
class Config:
    data_dir: Path
    out_dir: Path
    seeds: List[int]
    epochs: int
    batch_size: int
    lr: float
    l2: float
    emb_dim: int
    hidden_dim: int
    alpha_state: float
    lambda_trans_kl: float
    lambda_trans_mmd: float
    transition_smoothing: float
    window: int
    state_clusters: int
    item_clusters: int
    gap_bins: int
    top_k: int
    quick: bool


class MarkovStateRecommender:
    """Embedding MLP with a rating head and a next-state head."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_states: int,
        n_item_clusters: int,
        n_gap_bins: int,
        n_features: int,
        emb_dim: int,
        hidden_dim: int,
        mu: float,
        seed: int,
    ):
        rng = np.random.default_rng(seed)
        scale = 0.04
        self.mu = float(mu)
        self.n_states = n_states
        self.params: Dict[str, np.ndarray] = {
            "U": rng.normal(0.0, scale, size=(n_users, emb_dim)),
            "I": rng.normal(0.0, scale, size=(n_items, emb_dim)),
            "S": rng.normal(0.0, scale, size=(n_states, emb_dim)),
            "C": rng.normal(0.0, scale, size=(n_item_clusters, emb_dim)),
            "G": rng.normal(0.0, scale, size=(n_gap_bins, emb_dim)),
        }
        in_dim = 5 * emb_dim + n_features
        self.params["W1"] = rng.normal(0.0, scale, size=(in_dim, hidden_dim))
        self.params["b1"] = np.zeros(hidden_dim, dtype=np.float64)
        self.params["wr"] = rng.normal(0.0, scale, size=(hidden_dim,))
        self.params["br"] = np.zeros(1, dtype=np.float64)
        self.params["Ws"] = rng.normal(0.0, scale, size=(hidden_dim, n_states))
        self.params["bs"] = np.zeros(n_states, dtype=np.float64)
        self.adam_t = 0
        self.adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}

    def copy(self) -> "MarkovStateRecommender":
        clone = object.__new__(MarkovStateRecommender)
        clone.mu = self.mu
        clone.n_states = self.n_states
        clone.params = {k: v.copy() for k, v in self.params.items()}
        clone.adam_t = self.adam_t
        clone.adam_m = {k: v.copy() for k, v in self.adam_m.items()}
        clone.adam_v = {k: v.copy() for k, v in self.adam_v.items()}
        return clone

    def forward(
        self,
        users: np.ndarray,
        items: np.ndarray,
        prev_states: np.ndarray,
        item_clusters: np.ndarray,
        gap_buckets: np.ndarray,
        x: np.ndarray,
    ):
        p = self.params
        z = np.concatenate(
            [
                p["U"][users],
                p["I"][items],
                p["S"][prev_states],
                p["C"][item_clusters],
                p["G"][gap_buckets],
                x,
            ],
            axis=1,
        )
        a = z @ p["W1"] + p["b1"]
        h = np.tanh(a)
        rating = self.mu + h @ p["wr"] + float(p["br"][0])
        logits = h @ p["Ws"] + p["bs"]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        return rating, probs, {"z": z, "h": h, "users": users, "items": items, "prev_states": prev_states, "item_clusters": item_clusters, "gap_buckets": gap_buckets, "x_dim": x.shape[1]}

    def predict(
        self,
        users: np.ndarray,
        items: np.ndarray,
        prev_states: np.ndarray,
        item_clusters: np.ndarray,
        gap_buckets: np.ndarray,
        x: np.ndarray,
    ) -> np.ndarray:
        rating, _, _ = self.forward(users, items, prev_states, item_clusters, gap_buckets, x)
        return rating

    def predict_state_probs(
        self,
        users: np.ndarray,
        items: np.ndarray,
        prev_states: np.ndarray,
        item_clusters: np.ndarray,
        gap_buckets: np.ndarray,
        x: np.ndarray,
    ) -> np.ndarray:
        _, probs, _ = self.forward(users, items, prev_states, item_clusters, gap_buckets, x)
        return probs

    def update(self, cache: Dict[str, np.ndarray], grad_rating: np.ndarray, grad_logits: np.ndarray, lr: float, l2: float):
        p = self.params
        h = cache["h"]
        z = cache["z"]
        grad: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}

        grad["wr"] = h.T @ grad_rating + l2 * p["wr"]
        grad["br"][0] = grad_rating.sum()
        grad["Ws"] = h.T @ grad_logits + l2 * p["Ws"]
        grad["bs"] = grad_logits.sum(axis=0)

        grad_h = grad_rating[:, None] * p["wr"][None, :] + grad_logits @ p["Ws"].T
        grad_a = grad_h * (1.0 - h * h)
        grad["W1"] = z.T @ grad_a + l2 * p["W1"]
        grad["b1"] = grad_a.sum(axis=0)
        grad_z = grad_a @ p["W1"].T

        emb_dim = p["U"].shape[1]
        slices = {
            "U": slice(0, emb_dim),
            "I": slice(emb_dim, 2 * emb_dim),
            "S": slice(2 * emb_dim, 3 * emb_dim),
            "C": slice(3 * emb_dim, 4 * emb_dim),
            "G": slice(4 * emb_dim, 5 * emb_dim),
        }
        index_keys = {
            "U": "users",
            "I": "items",
            "S": "prev_states",
            "C": "item_clusters",
            "G": "gap_buckets",
        }
        for name, slc in slices.items():
            idx = cache[index_keys[name]]
            np.add.at(grad[name], idx, grad_z[:, slc] + l2 * p[name][idx])
        self._adam_step(grad, lr)

    def _adam_step(self, grad: Dict[str, np.ndarray], lr: float):
        self.adam_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for name, param in self.params.items():
            self.adam_m[name] = beta1 * self.adam_m[name] + (1.0 - beta1) * grad[name]
            self.adam_v[name] = beta2 * self.adam_v[name] + (1.0 - beta2) * (grad[name] * grad[name])
            m_hat = self.adam_m[name] / (1.0 - beta1**self.adam_t)
            v_hat = self.adam_v[name] / (1.0 - beta2**self.adam_t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


def smooth_rows(counts: np.ndarray, smoothing: float) -> np.ndarray:
    probs = counts.astype(np.float64) + smoothing
    return probs / probs.sum(axis=1, keepdims=True)


def build_transition_priors(train: pd.DataFrame, cfg: Config, rng: np.random.Generator):
    real_counts = np.zeros((cfg.state_clusters, cfg.state_clusters), dtype=np.float64)
    for row in train.itertuples(index=False):
        real_counts[int(row.prev_state), int(row.curr_state)] += 1.0
    real = smooth_rows(real_counts, cfg.transition_smoothing)

    shuffled_curr = rng.permutation(train["curr_state"].to_numpy(np.int64))
    time_counts = np.zeros_like(real_counts)
    for prev, curr in zip(train["prev_state"].to_numpy(np.int64), shuffled_curr):
        time_counts[int(prev), int(curr)] += 1.0
    time_shuffled = smooth_rows(time_counts, cfg.transition_smoothing)

    row_shuffled = real[rng.permutation(cfg.state_clusters)]
    uniform = np.ones_like(real) / cfg.state_clusters
    random = np.vstack([rng.dirichlet(np.ones(cfg.state_clusters)) for _ in range(cfg.state_clusters)])
    occupancy = np.tile(state_occupancy(train, TemporalConfigForState(cfg), "curr_state"), (cfg.state_clusters, 1))
    return {
        "real_transition_prior": real,
        "row_shuffled_transition_prior": row_shuffled,
        "time_shuffled_transition_prior": time_shuffled,
        "uniform_transition_prior": uniform,
        "random_transition_prior": random,
        "occupancy_prior": occupancy,
    }, real_counts


def TemporalConfigForState(cfg: Config) -> TemporalConfig:
    return TemporalConfig(
        data_dir=cfg.data_dir,
        out_dir=cfg.out_dir,
        seeds=cfg.seeds,
        epochs=cfg.epochs,
        factors=cfg.emb_dim,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        l2=cfg.l2,
        lambda_kl=0.0,
        lambda_mmd=0.0,
        lambda_peak=0.0,
        soft_tau=0.25,
        window=cfg.window,
        residual_bins=16,
        delta_bins=16,
        state_clusters=cfg.state_clusters,
        item_clusters=cfg.item_clusters,
        gap_bins=cfg.gap_bins,
        top_k=cfg.top_k,
        max_candidates=None,
        windows=None,
    )


def transition_prior_loss_and_grad(
    probs: np.ndarray,
    prev_states: np.ndarray,
    prior: np.ndarray,
    lambda_kl: float,
    lambda_mmd: float,
):
    eps = 1e-12
    grad_probs = np.zeros_like(probs)
    n = len(probs)
    kl_loss = 0.0
    mmd_loss = 0.0
    for state in np.unique(prev_states):
        mask = prev_states == state
        q = normalize_probs(probs[mask].mean(axis=0))
        p = np.clip(prior[int(state)], eps, None)
        p = p / p.sum()
        weight = float(mask.sum()) / n
        kl = float(np.sum(q * (np.log(q + eps) - np.log(p + eps))))
        diff = q - p
        mmd = float(np.sum(diff * diff))
        kl_loss += weight * kl
        mmd_loss += weight * mmd
        d_q = lambda_kl * weight * (np.log(q + eps) - np.log(p + eps) + 1.0) + lambda_mmd * weight * 2.0 * diff
        grad_probs[mask] += d_q / mask.sum()
    loss = lambda_kl * kl_loss + lambda_mmd * mmd_loss
    return loss, grad_probs, {"transition_kl": kl_loss, "transition_mmd": mmd_loss}


def train_model(
    model: MarkovStateRecommender,
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: List[str],
    cfg: Config,
    seed: int,
    alpha_state: float,
    transition_prior: Optional[np.ndarray],
):
    rng = np.random.default_rng(seed)
    arrays = batch_arrays(train, feature_cols)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(len(train))
        mse_vals, ce_vals, prior_vals, prior_kl_vals = [], [], [], []
        for start in range(0, len(train), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            users, items, prev_states, curr_states, item_clusters, gap_buckets, ratings, x = select_batch(arrays, idx)
            pred, probs, cache = model.forward(users, items, prev_states, item_clusters, gap_buckets, x)
            err = pred - ratings
            n = len(idx)
            mse = float(np.mean(err * err))
            grad_rating = 2.0 * err / n
            grad_logits = np.zeros_like(probs)
            ce = 0.0
            if alpha_state > 0:
                ce = float(-np.mean(np.log(probs[np.arange(n), curr_states] + 1e-12)))
                grad_logits += alpha_state * probs / n
                grad_logits[np.arange(n), curr_states] -= alpha_state / n
            prior_loss = 0.0
            prior_stats = {"transition_kl": 0.0}
            if transition_prior is not None and (cfg.lambda_trans_kl > 0 or cfg.lambda_trans_mmd > 0):
                prior_loss, grad_probs, prior_stats = transition_prior_loss_and_grad(
                    probs, prev_states, transition_prior, cfg.lambda_trans_kl, cfg.lambda_trans_mmd
                )
                grad_logits += probs * (grad_probs - np.sum(grad_probs * probs, axis=1, keepdims=True))
            model.update(cache, grad_rating, grad_logits, cfg.lr, cfg.l2)
            mse_vals.append(mse)
            ce_vals.append(ce)
            prior_vals.append(prior_loss)
            prior_kl_vals.append(prior_stats.get("transition_kl", 0.0))
        val_metrics = evaluate_model(model, val, train, feature_cols, cfg, item_cluster_by_idx=None, ranking=False)
        history.append(
            {
                "epoch": epoch,
                "train_mse": float(np.mean(mse_vals)),
                "train_state_ce": float(np.mean(ce_vals)),
                "train_transition_prior_loss": float(np.mean(prior_vals)),
                "train_transition_kl": float(np.mean(prior_kl_vals)),
                "val_rmse": val_metrics["rmse"],
                "val_state_ce": val_metrics["state_ce"],
                "val_state_accuracy": val_metrics["state_accuracy"],
            }
        )
    return model, pd.DataFrame(history)


def batch_arrays(df: pd.DataFrame, feature_cols: List[str]):
    return {
        "users": df["user_idx"].to_numpy(np.int64),
        "items": df["item_idx"].to_numpy(np.int64),
        "prev_states": df["prev_state"].to_numpy(np.int64),
        "curr_states": df["curr_state"].to_numpy(np.int64),
        "item_clusters": df["item_cluster"].to_numpy(np.int64),
        "gap_buckets": df["gap_bucket"].to_numpy(np.int64),
        "ratings": df["rating"].to_numpy(np.float64),
        "x": df[feature_cols].to_numpy(np.float64),
    }


def select_batch(arrays: Dict[str, np.ndarray], idx: np.ndarray):
    return (
        arrays["users"][idx],
        arrays["items"][idx],
        arrays["prev_states"][idx],
        arrays["curr_states"][idx],
        arrays["item_clusters"][idx],
        arrays["gap_buckets"][idx],
        arrays["ratings"][idx],
        arrays["x"][idx],
    )


def state_distribution_metrics(model: MarkovStateRecommender, df: pd.DataFrame, feature_cols: List[str], cfg: Config):
    arrays = batch_arrays(df, feature_cols)
    probs = model.predict_state_probs(
        arrays["users"],
        arrays["items"],
        arrays["prev_states"],
        arrays["item_clusters"],
        arrays["gap_buckets"],
        arrays["x"],
    )
    true_occ = state_occupancy(df, TemporalConfigForState(cfg), "curr_state")
    pred_occ = normalize_probs(probs.mean(axis=0))
    pred_trans = predicted_transition_matrix(probs, arrays["prev_states"], cfg)
    true_trans, true_counts = state_transition_matrix(df, TemporalConfigForState(cfg))
    weights = true_counts.sum(axis=1)
    return {
        "state_occupancy_kl": compare_distributions(true_occ, pred_occ, np.arange(cfg.state_clusters))["kl"],
        "transition_flat_kl": compare_distributions(true_trans.ravel(), pred_trans.ravel(), np.arange(true_trans.size))["kl"],
        "transition_rowwise_kl": weighted_rowwise_kl(true_trans, pred_trans, weights),
        "rollout_occupancy_kl": rollout_occupancy_kl(pred_trans, true_occ, state_occupancy(df, TemporalConfigForState(cfg), "prev_state")),
    }


def predicted_transition_matrix(probs: np.ndarray, prev_states: np.ndarray, cfg: Config):
    mat = np.zeros((cfg.state_clusters, cfg.state_clusters), dtype=np.float64)
    fallback = np.ones(cfg.state_clusters, dtype=np.float64) / cfg.state_clusters
    for state in range(cfg.state_clusters):
        mask = prev_states == state
        mat[state] = fallback if not mask.any() else normalize_probs(probs[mask].mean(axis=0))
    return mat


def weighted_rowwise_kl(true_trans: np.ndarray, pred_trans: np.ndarray, weights: np.ndarray):
    weights = normalize_probs(weights)
    vals = [
        compare_distributions(true_trans[i], pred_trans[i], np.arange(true_trans.shape[1]))["kl"]
        for i in range(true_trans.shape[0])
    ]
    return float(np.sum(np.asarray(vals) * weights))


def rollout_occupancy_kl(pred_trans: np.ndarray, true_occ: np.ndarray, start_occ: np.ndarray, steps: int = 10):
    occ = normalize_probs(start_occ)
    acc = np.zeros_like(occ)
    for _ in range(steps):
        occ = normalize_probs(occ @ pred_trans)
        acc += occ
    pred_occ = normalize_probs(acc)
    return compare_distributions(true_occ, pred_occ, np.arange(len(true_occ)))["kl"]


def evaluate_model(
    model: MarkovStateRecommender,
    df: pd.DataFrame,
    train: pd.DataFrame,
    feature_cols: List[str],
    cfg: Config,
    item_cluster_by_idx: Optional[np.ndarray],
    ranking: bool = True,
):
    arrays = batch_arrays(df, feature_cols)
    pred, probs, _ = model.forward(
        arrays["users"],
        arrays["items"],
        arrays["prev_states"],
        arrays["item_clusters"],
        arrays["gap_buckets"],
        arrays["x"],
    )
    err = pred - arrays["ratings"]
    metrics = {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "mae": float(np.mean(np.abs(err))),
        "state_ce": float(-np.mean(np.log(probs[np.arange(len(df)), arrays["curr_states"]] + 1e-12))),
        "state_accuracy": float(np.mean(np.argmax(probs, axis=1) == arrays["curr_states"])),
    }
    metrics.update(state_distribution_metrics(model, df, feature_cols, cfg))
    if ranking and item_cluster_by_idx is not None:
        metrics.update(ranking_metrics(model, train, df, feature_cols, item_cluster_by_idx, cfg.top_k))
    return metrics


def ranking_metrics(
    model: MarkovStateRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: List[str],
    item_cluster_by_idx: np.ndarray,
    k: int,
):
    seen = train.groupby("user_idx")["item_idx"].apply(set).to_dict()
    positives = test[test["rating"] >= 4].groupby("user_idx")["item_idx"].apply(set).to_dict()
    if not positives:
        return {"recall_at_k": np.nan, "ndcg_at_k": np.nan, "map_at_k": np.nan}
    all_items = np.arange(len(item_cluster_by_idx), dtype=np.int64)
    by_user_row = test.sort_values("timestamp").groupby("user_idx").first()
    recalls, ndcgs, maps = [], [], []
    for user, pos_items in positives.items():
        if user not in by_user_row.index:
            continue
        candidates = np.array([i for i in all_items if i not in seen.get(user, set())], dtype=np.int64)
        if len(candidates) == 0:
            continue
        row = by_user_row.loc[user]
        users = np.full(len(candidates), int(user), dtype=np.int64)
        prev_states = np.full(len(candidates), int(row.prev_state), dtype=np.int64)
        gap_buckets = np.full(len(candidates), int(row.gap_bucket), dtype=np.int64)
        item_clusters = item_cluster_by_idx[candidates]
        x = np.repeat(row[feature_cols].to_numpy(dtype=np.float64)[None, :], len(candidates), axis=0)
        scores = model.predict(users, candidates, prev_states, item_clusters, gap_buckets, x)
        top = candidates[np.argsort(scores)[-k:][::-1]]
        hits = np.array([1.0 if int(item) in pos_items else 0.0 for item in top])
        recalls.append(float(hits.sum() / max(1, len(pos_items))))
        discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
        ideal = float(np.sum(discounts[: min(k, len(pos_items))]))
        ndcgs.append(float(np.sum(hits * discounts) / ideal) if ideal > 0 else 0.0)
        precisions = []
        h = 0.0
        for rank, hit in enumerate(hits, start=1):
            if hit:
                h += 1.0
                precisions.append(h / rank)
        maps.append(float(np.mean(precisions)) if precisions else 0.0)
    return {"recall_at_k": float(np.mean(recalls)), "ndcg_at_k": float(np.mean(ndcgs)), "map_at_k": float(np.mean(maps))}


def summarize(out_dir: Path):
    metrics = pd.read_csv(out_dir / "metrics.csv")
    for col in ["test_recall_at_k", "test_ndcg_at_k"]:
        if col not in metrics.columns:
            metrics[col] = np.nan
    base = metrics[metrics["variant"] == "state_aux_baseline"][["seed", "test_rmse"]].rename(columns={"test_rmse": "baseline_rmse"})
    merged = metrics.merge(base, on="seed", how="left")
    merged["rmse_gain_vs_state_aux"] = merged["baseline_rmse"] - merged["test_rmse"]
    merged.to_csv(out_dir / "metrics_with_gains.csv", index=False)
    summary = (
        merged.groupby("variant", dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            mean_test_rmse=("test_rmse", "mean"),
            std_test_rmse=("test_rmse", "std"),
            mean_rmse_gain=("rmse_gain_vs_state_aux", "mean"),
            mean_test_mae=("test_mae", "mean"),
            mean_state_ce=("test_state_ce", "mean"),
            mean_state_accuracy=("test_state_accuracy", "mean"),
            mean_transition_rowwise_kl=("test_transition_rowwise_kl", "mean"),
            mean_transition_flat_kl=("test_transition_flat_kl", "mean"),
            mean_state_occupancy_kl=("test_state_occupancy_kl", "mean"),
            mean_rollout_occupancy_kl=("test_rollout_occupancy_kl", "mean"),
            mean_recall_at_k=("test_recall_at_k", "mean"),
            mean_ndcg_at_k=("test_ndcg_at_k", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    real = summary[summary["variant"] == "real_transition_prior"]
    controls = summary[summary["variant"].isin([
        "row_shuffled_transition_prior",
        "time_shuffled_transition_prior",
        "uniform_transition_prior",
        "random_transition_prior",
        "occupancy_prior",
    ])]
    if not real.empty and not controls.empty:
        row = real.iloc[0].to_dict()
        for _, ctrl in controls.iterrows():
            name = ctrl["variant"]
            row[f"beats_{name}_rmse"] = row["mean_rmse_gain"] > ctrl["mean_rmse_gain"]
            row[f"beats_{name}_transition_kl"] = row["mean_transition_rowwise_kl"] < ctrl["mean_transition_rowwise_kl"]
            row[f"beats_{name}_rollout_kl"] = row["mean_rollout_occupancy_kl"] < ctrl["mean_rollout_occupancy_kl"]
        rmse_cols = [c for c in row if c.startswith("beats_") and c.endswith("_rmse")]
        trans_cols = [c for c in row if c.startswith("beats_") and c.endswith("_transition_kl")]
        rollout_cols = [c for c in row if c.startswith("beats_") and c.endswith("_rollout_kl")]
        row["beats_all_controls_rmse"] = all(bool(row[c]) for c in rmse_cols)
        row["beats_all_controls_transition_kl"] = all(bool(row[c]) for c in trans_cols)
        row["beats_all_controls_rollout_kl"] = all(bool(row[c]) for c in rollout_cols)
        row["meaningful_transition_candidate"] = (
            row["beats_all_controls_rmse"]
            and row["beats_all_controls_transition_kl"]
            and row["beats_all_controls_rollout_kl"]
        )
        pd.DataFrame([row]).to_csv(out_dir / "winner_screen.csv", index=False)


def prepare_data(cfg: Config):
    ratings, items = load_movielens(cfg.data_dir)
    train_raw, val_raw, test_raw = temporal_split(ratings)
    train_raw, val_raw, test_raw, user_to_idx, item_to_idx = add_indices(train_raw, val_raw, test_raw)
    mu = float(train_raw["rating"].mean())
    user_bias, item_bias = fit_stat_biases(train_raw, mu)
    ratings_all = add_stat_columns(ratings, user_bias, item_bias, mu)
    train_raw = add_stat_columns(train_raw, user_bias, item_bias, mu)
    tcfg = TemporalConfigForState(cfg)
    genre_cols, item_genres, _, item_cluster = build_item_cluster_maps(train_raw, items, item_to_idx, tcfg)
    seq, state_centers = build_sequence_rows(
        ratings_all,
        train_raw,
        user_to_idx,
        item_to_idx,
        item_genres,
        item_cluster,
        len(genre_cols),
        tcfg,
    )
    train = seq[seq["split"] == "train"].copy().reset_index(drop=True)
    val = seq[seq["split"] == "val"].copy().reset_index(drop=True)
    test = seq[seq["split"] == "test"].copy().reset_index(drop=True)
    feature_cols = standardize_features(train, val, test)
    idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}
    item_cluster_by_idx = np.array([item_cluster.get(int(idx_to_item[idx]), 0) for idx in range(len(idx_to_item))], dtype=np.int64)
    return train, val, test, feature_cols, item_cluster_by_idx, user_to_idx, item_to_idx, mu, state_centers


def run(cfg: Config):
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test, feature_cols, item_cluster_by_idx, user_to_idx, item_to_idx, mu, state_centers = prepare_data(cfg)
    priors, real_counts = build_transition_priors(train, cfg, np.random.default_rng(12345))
    prior_dir = cfg.out_dir / "priors"
    prior_dir.mkdir(parents=True, exist_ok=True)
    for name, probs in priors.items():
        np.savez_compressed(prior_dir / f"{name}.npz", probs=probs, description=np.array(name))
    np.savez_compressed(prior_dir / "real_transition_counts.npz", counts=real_counts, state_centers=state_centers)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "n_users": len(user_to_idx),
        "n_items": len(item_to_idx),
        "feature_cols": feature_cols,
        "config": vars(cfg) | {"data_dir": str(cfg.data_dir), "out_dir": str(cfg.out_dir)},
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    metrics_rows, history_rows = [], []
    variants: List[Tuple[str, float, Optional[np.ndarray]]] = [
        ("rating_only", 0.0, None),
        ("state_aux_baseline", cfg.alpha_state, None),
        ("real_transition_prior", cfg.alpha_state, priors["real_transition_prior"]),
        ("row_shuffled_transition_prior", cfg.alpha_state, priors["row_shuffled_transition_prior"]),
        ("time_shuffled_transition_prior", cfg.alpha_state, priors["time_shuffled_transition_prior"]),
        ("uniform_transition_prior", cfg.alpha_state, priors["uniform_transition_prior"]),
        ("random_transition_prior", cfg.alpha_state, priors["random_transition_prior"]),
        ("occupancy_prior", cfg.alpha_state, priors["occupancy_prior"]),
    ]
    for seed in cfg.seeds:
        print(f"\n=== seed {seed} ===")
        initial = MarkovStateRecommender(
            len(user_to_idx),
            len(item_to_idx),
            cfg.state_clusters,
            cfg.item_clusters,
            cfg.gap_bins,
            len(feature_cols),
            cfg.emb_dim,
            cfg.hidden_dim,
            mu,
            seed,
        )
        for variant, alpha_state, prior in variants:
            print(f"variant={variant}")
            model = initial.copy()
            model, hist = train_model(model, train, val, feature_cols, cfg, seed, alpha_state, prior)
            metrics = evaluate_model(model, test, train, feature_cols, cfg, item_cluster_by_idx, ranking=not cfg.quick)
            metrics_rows.append({"seed": seed, "variant": variant, **{f"test_{k}": v for k, v in metrics.items()}})
            for _, row in hist.iterrows():
                history_rows.append({"seed": seed, "variant": variant, **row.to_dict()})
            pd.DataFrame(metrics_rows).to_csv(cfg.out_dir / "metrics.csv", index=False)
            pd.DataFrame(history_rows).to_csv(cfg.out_dir / "history.csv", index=False)
            summarize(cfg.out_dir)
    return cfg.out_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Run a Markov-state transition-prior recommender.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/ml-100k"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/state_transition_recommender"))
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--emb_dim", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--alpha_state", type=float, default=0.1)
    parser.add_argument("--lambda_trans_kl", type=float, default=0.03)
    parser.add_argument("--lambda_trans_mmd", type=float, default=0.1)
    parser.add_argument("--transition_smoothing", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--state_clusters", type=int, default=12)
    parser.add_argument("--item_clusters", type=int, default=16)
    parser.add_argument("--gap_bins", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.quick:
        seeds = seeds[:1]
        args.epochs = min(args.epochs, 2)
        args.emb_dim = min(args.emb_dim, 8)
        args.hidden_dim = min(args.hidden_dim, 24)
    return Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seeds=seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l2=args.l2,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        alpha_state=args.alpha_state,
        lambda_trans_kl=args.lambda_trans_kl,
        lambda_trans_mmd=args.lambda_trans_mmd,
        transition_smoothing=args.transition_smoothing,
        window=args.window,
        state_clusters=args.state_clusters,
        item_clusters=args.item_clusters,
        gap_bins=args.gap_bins,
        top_k=args.top_k,
        quick=args.quick,
    )


def main():
    cfg = parse_args()
    out_dir = run(cfg)
    print(f"\nWrote Markov-state transition-prior outputs to {out_dir}")
    print("Key files: metrics.csv, summary.csv, winner_screen.csv, metrics_with_gains.csv, priors/*.npz")


if __name__ == "__main__":
    main()
