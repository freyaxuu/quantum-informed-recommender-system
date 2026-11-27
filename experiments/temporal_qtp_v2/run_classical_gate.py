#!/usr/bin/env python3
"""Classical QTP gate: paired E2/E4, with no quantum training.

The reference GRU is trained on an early portion of outer training. Its
remaining chronological training suffix supplies held-out residual targets
for both the empirical prior and the correction head. Validation alone selects
hyperparameters. Test evaluation is opt-in and follows a saved selection lock.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.temporal_v2.run_temporal_v2 import (  # noqa: E402
    V2Config, array_hash, prepare_data, set_seed, write_json,
)

VARIANTS = ("E2_no_prior", "E4_empirical", "E7_marginal", "permuted", "uniform", "random")


@dataclass(frozen=True)
class Config:
    window: int = 10
    hidden: int = 16
    embedding: int = 16
    states: int = 16
    bins: int = 16
    reference_fraction: float = 0.75
    reference_epochs: int = 12
    head_epochs: int = 20
    batch_size: int = 1024
    lr: float = 0.003
    weight_decay: float = 0.0001


def split_reference_train(frame: pd.DataFrame, fraction: float) -> np.ndarray:
    """Keep timestamp blocks intact in the inner train/calibration partition."""
    mask = np.zeros(len(frame), dtype=bool)
    for positions in frame.groupby("user_id", sort=False).indices.values():
        positions = np.asarray(positions)
        timestamps = frame.iloc[positions]["timestamp"].to_numpy()
        starts = np.flatnonzero(np.r_[True, timestamps[1:] != timestamps[:-1]])
        if len(starts) < 2:
            # No strictly later training suffix exists for this user.
            mask[positions] = True
            continue
        cut = int(starts[1:][np.argmin(np.abs(starts[1:] - fraction * len(positions)))])
        mask[positions[:cut]] = True
    return mask


def causal_examples(frame: pd.DataFrame, window: int) -> dict[str, np.ndarray]:
    """Recent, strictly earlier observed interactions; tied events enter together."""
    n = len(frame)
    result = {
        "items": np.zeros((n, window), dtype=np.int64),
        "ratings": np.zeros((n, window), dtype=np.float32),
        "gaps": np.zeros((n, window), dtype=np.float32),
        "length": np.zeros(n, dtype=np.int64),
        "max_history_timestamp": np.full(n, -1, dtype=np.int64),
        "sample_id": frame["interaction_id"].to_numpy(np.int64),
        "user": frame["user_idx"].to_numpy(np.int64),
        "target_item": frame["item_idx"].to_numpy(np.int64) + 1,
        "target": frame["rating"].to_numpy(np.float32),
    }
    timestamps = frame["timestamp"].to_numpy(np.int64)
    item_ids = np.maximum(result["target_item"], 0)
    ratings = result["target"]
    for positions in frame.groupby("user_id", sort=False).indices.values():
        positions = np.asarray(positions)
        ts = timestamps[positions]
        starts = np.flatnonzero(np.r_[True, ts[1:] != ts[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(positions)]):
            targets = positions[start:end]
            history = positions[max(0, start - window):start]
            length = len(history)
            result["length"][targets] = length
            if length:
                result["items"][targets, :length] = item_ids[history]
                result["ratings"][targets, :length] = ratings[history]
                # Token age relative to this target, with a fixed time scale.
                age_days = (timestamps[targets[0]] - timestamps[history]) / 86400.0
                result["gaps"][targets, :length] = np.log1p(age_days) / 8.0
                result["max_history_timestamp"][targets] = timestamps[history[-1]]
    assert np.all(result["max_history_timestamp"] < timestamps)
    return result


class ReferenceGRU(nn.Module):
    def __init__(self, n_users: int, n_items: int, mean: float, cfg: Config):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.item = nn.Embedding(n_items + 1, cfg.embedding, padding_idx=0)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items + 1, 1, padding_idx=0)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        self.encoder = nn.GRU(cfg.embedding + 2, cfg.hidden, batch_first=True)
        self.rating_head = nn.Sequential(nn.Linear(cfg.hidden + cfg.embedding, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, batch: dict[str, torch.Tensor]):
        features = torch.cat((self.item(batch["items"]),
                              ((batch["ratings"] - self.mean) / 2).unsqueeze(-1),
                              batch["gaps"].unsqueeze(-1)), dim=-1)
        packed = pack_padded_sequence(features, batch["length"].clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        _, hidden = self.encoder(packed)
        hidden = hidden[0] * (batch["length"] > 0).unsqueeze(-1)
        x = torch.cat((hidden, self.item(batch["target_item"])), dim=-1)
        prediction = (self.mean + self.user_bias(batch["user"]).squeeze(-1)
                      + self.item_bias(batch["target_item"]).squeeze(-1)
                      + self.rating_head(x).squeeze(-1))
        return prediction, hidden, x


class CorrectionHead(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimension, 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def prior_kl(correction: torch.Tensor, centers: torch.Tensor,
             prior: torch.Tensor, tau: float) -> torch.Tensor:
    log_q = torch.log_softmax(-(correction[:, None] - centers[None, :]).square() / tau, dim=1)
    return (log_q.exp() * (log_q - prior.clamp_min(1e-12).log())).sum(dim=1).mean()


def empirical_table(states: np.ndarray, bins: np.ndarray, k: int, b: int, alpha: float):
    counts = np.zeros((k, b), dtype=np.int64)
    np.add.at(counts, (states, bins), 1)
    return counts, (counts + alpha) / (counts.sum(axis=1, keepdims=True) + b * alpha)


def make_priors(states: np.ndarray, bins: np.ndarray, cfg: Config, alpha: float, seed: int):
    counts, real = empirical_table(states, bins, cfg.states, cfg.bins, alpha)
    rng = np.random.default_rng(seed + 3811)
    permuted_bins = rng.permutation(bins)
    _, permuted = empirical_table(states, permuted_bins, cfg.states, cfg.bins, alpha)
    # Match E4's smoothed joint residual marginal, not a separately smoothed table.
    marginal = (counts.sum(axis=0) + cfg.states * alpha) / (counts.sum() + cfg.states * cfg.bins * alpha)
    random = rng.dirichlet(np.ones(cfg.bins), size=cfg.states)
    return counts, {
        "E4_empirical": real,
        "E7_marginal": np.tile(marginal, (cfg.states, 1)),
        "permuted": permuted,
        "uniform": np.full_like(real, 1 / cfg.bins),
        "random": random,
    }


def tensors(examples: dict[str, np.ndarray], indices: np.ndarray):
    return {key: torch.from_numpy(examples[key][indices])
            for key in ("items", "ratings", "gaps", "length", "user", "target_item", "target")}


def fit_reference(examples, indices, cfg, n_users, n_items, seed):
    set_seed(seed)
    model = ReferenceGRU(n_users, n_items, float(examples["target"][indices].mean()), cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(seed)
    history = []
    for epoch in range(cfg.reference_epochs):
        model.train()
        order = rng.permutation(indices)
        losses = []
        for start in range(0, len(order), cfg.batch_size):
            batch = tensors(examples, order[start:start + cfg.batch_size])
            prediction, _, _ = model(batch)
            loss = (prediction - batch["target"]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()) * len(prediction))
        history.append({"epoch": epoch + 1, "train_mse": sum(losses) / len(indices)})
    model.eval().requires_grad_(False)
    return model, history


@torch.no_grad()
def extract(model, examples, indices, batch_size):
    output = {"base": [], "hidden": [], "x": []}
    for start in range(0, len(indices), batch_size):
        pred, hidden, x = model(tensors(examples, indices[start:start + batch_size]))
        for key, value in zip(output, (pred, hidden, x)):
            output[key].append(value.numpy())
    return {**{key: np.concatenate(value) for key, value in output.items()},
            "target": examples["target"][indices], "user": examples["user"][indices],
            "sample_id": examples["sample_id"][indices]}


def prediction_metrics(target, prediction):
    error = target.astype(np.float64) - np.clip(prediction.astype(np.float64), 1, 5)
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}


@torch.no_grad()
def corrected_prediction(model, features):
    return features["base"] + model(torch.from_numpy(features["x"])).numpy()


def fit_head(train, val, prior, centers, strength, tau, cfg, seed):
    # Every candidate starts from the same weights and sees the same batch order.
    set_seed(seed + 9001)
    model = CorrectionHead(train["x"].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(seed + 9001)
    x, base, y = (torch.from_numpy(train[key]) for key in ("x", "base", "target"))
    center_tensor = torch.tensor(centers, dtype=torch.float32)
    p = None if prior is None else torch.tensor(prior[train["state"]], dtype=torch.float32)
    best, best_epoch, best_rmse = None, 0, float("inf")
    history = []
    for epoch in range(cfg.head_epochs):
        model.train()
        order = rng.permutation(len(y))
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            correction = model(x[idx])
            loss = (base[idx] + correction - y[idx]).square().mean()
            if strength:
                loss = loss + strength * prior_kl(correction, center_tensor, p[idx], tau)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        metrics = prediction_metrics(val["target"], corrected_prediction(model, val))
        history.append({"epoch": epoch + 1, "val_rmse": metrics["rmse"]})
        if metrics["rmse"] < best_rmse:
            best, best_epoch, best_rmse = copy.deepcopy(model.state_dict()), epoch + 1, metrics["rmse"]
    model.load_state_dict(best)
    return model, best_epoch, history


def bootstrap_comparison(target, candidate, comparator, users, seed=42, draws=2000):
    """Paired user-cluster resampling, averaged over the fixed training seeds."""
    # Arrays have (training seed, interaction) axes. A user draw is shared by
    # all seeds, preserving both interaction pairing and user dependence.
    candidate_error = (target[None, :] - np.clip(candidate, 1, 5)) ** 2
    comparator_error = (target[None, :] - np.clip(comparator, 1, 5)) ** 2
    _, inverse = np.unique(users, return_inverse=True)
    n_users = int(inverse.max() + 1)
    counts = np.bincount(inverse, minlength=n_users)
    left = np.array([np.bincount(inverse, weights=e, minlength=n_users) for e in candidate_error])
    right = np.array([np.bincount(inverse, weights=e, minlength=n_users) for e in comparator_error])
    rng = np.random.default_rng(seed)
    user_gains = []
    for _ in range(draws):
        sampled = rng.integers(0, n_users, size=n_users)
        size = counts[sampled].sum()
        user_gains.append(float((np.sqrt(right[:, sampled].sum(axis=1) / size)
                                - np.sqrt(left[:, sampled].sum(axis=1) / size)).mean()))
    per_seed = np.sqrt(comparator_error.mean(axis=1)) - np.sqrt(candidate_error.mean(axis=1))
    seed_interval = [None, None]
    if len(per_seed) > 1:
        sampled = rng.choice(per_seed, size=(draws, len(per_seed)), replace=True).mean(axis=1)
        seed_interval = np.quantile(sampled, [0.025, 0.975]).tolist()
    return {"rmse_gain": float(per_seed.mean()), "positive_seeds": int((per_seed > 0).sum()),
            "n_seeds": len(per_seed), "user_ci_low": float(np.quantile(user_gains, 0.025)),
            "user_ci_high": float(np.quantile(user_gains, 0.975)),
            "seed_ci_low": seed_interval[0], "seed_ci_high": seed_interval[1],
            "mean_paired_squared_error_gain": float((comparator_error - candidate_error).mean())}


def summarize(out_dir, split, seed_features, predictions, metrics, state_diagnostics):
    table = pd.DataFrame(metrics)
    table.to_csv(out_dir / f"{split}_seed_metrics.csv", index=False)
    summary = table.groupby("variant", sort=False).agg(
        mean_rmse=("rmse", "mean"), sd_rmse=("rmse", "std"), mean_mae=("mae", "mean"),
        seeds=("seed", "nunique")).reset_index()
    summary.to_csv(out_dir / f"{split}_summary.csv", index=False)
    first = seed_features[0]
    for features in seed_features[1:]:
        np.testing.assert_array_equal(features["sample_id"], first["sample_id"])
        np.testing.assert_array_equal(features["target"], first["target"])
    candidate = np.stack(predictions["E4_empirical"])
    comparisons = []
    for variant in VARIANTS:
        if variant == "E4_empirical":
            continue
        row = bootstrap_comparison(first["target"], candidate, np.stack(predictions[variant]), first["user"])
        comparisons.append({"candidate": "E4_empirical", "comparator": variant, **row})
    pd.DataFrame(comparisons).to_csv(out_dir / f"{split}_paired_comparisons.csv", index=False)
    # A first screen is not permission to skip a rebuilt-order shuffle control.
    passed = all(row["rmse_gain"] > 0 and row["user_ci_low"] > 0
                 and row["seed_ci_low"] is not None and row["seed_ci_low"] > 0
                 for row in comparisons) and len(seed_features) >= 5
    state_non_degenerate = all(row["distinct_calibration_states"] >= 2 for row in state_diagnostics)
    passed = passed and state_non_degenerate
    write_json(out_dir / f"{split}_gate.json", {
        "classical_screen_pass": passed,
        "state_non_degenerate": state_non_degenerate,
        "temporal_chronology_confirmed": False,
        "qcbm_training_ready": False,
        "reason": ("Rebuilt within-user shuffled-order control is still required before quantum work."
                   if passed else "E4 has not cleared the paired E2 and all-null classical screen."),
        "interval_scope": "Separate user and training-seed intervals; no joint or multiplicity-adjusted claim.",
        "comparisons": comparisons,
    })
    return summary, comparisons


def run(args):
    out = args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(reference_epochs=args.reference_epochs, head_epochs=args.head_epochs,
                 window=args.window, states=args.states, bins=args.bins)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be nonempty and unique")
    if not args.lambdas or any(x <= 0 for x in args.lambdas):
        raise ValueError("Use positive lambda candidates; zero is E2 and is included for each prior family")
    if not args.temperatures or min(args.temperatures) <= 0 or min(args.alphas) <= 0:
        raise ValueError("Temperatures and smoothing must be positive")
    if min(cfg.reference_epochs, cfg.head_epochs, cfg.window, cfg.states, cfg.bins) < 1:
        raise ValueError("Epochs, window, states, and bins must be positive")
    started = time.monotonic()
    # Reuse V2's audited 80/10/10 timestamp-block split, not its legacy
    # test-selected MF hyperparameters or supervised PQC training path.
    data = prepare_data(V2Config(args.data_dir, out, out, Path("unused")))
    frame = data.ratings.copy().reset_index(drop=True)
    train_positions = np.flatnonzero(frame["split"].to_numpy() == "train")
    reference_mask = split_reference_train(frame.iloc[train_positions].reset_index(drop=True), cfg.reference_fraction)
    ref_indices = train_positions[reference_mask]
    head_indices = train_positions[~reference_mask]
    val_indices = np.flatnonzero((frame["split"].to_numpy() == "val") & frame["known_item"].to_numpy())
    test_indices = np.flatnonzero((frame["split"].to_numpy() == "test") & frame["known_item"].to_numpy())
    # Histories may include previously observed validation/test events, but no
    # test target is extracted or scored until the selection manifest exists.
    examples = causal_examples(frame, cfg.window)
    selection_indices = np.r_[ref_indices, head_indices, val_indices]
    examples_hash = array_hash(examples["sample_id"][selection_indices],
                               examples["items"][selection_indices], examples["ratings"][selection_indices],
                               examples["target"][selection_indices])
    manifest = {"config": asdict(cfg), "seeds": args.seeds, "lambdas": args.lambdas,
                "temperatures": args.temperatures, "alphas": args.alphas,
                "data_dir": str(args.data_dir.resolve()), "split": data.split_report,
                "reference_rows": len(ref_indices), "calibration_head_rows": len(head_indices),
                "validation_rows": len(val_indices), "test_rows": len(test_indices),
                "selection_examples_hash": examples_hash,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "residual_protocol": "Frozen prefix-only reference; held-out outer-train suffix for priors/head.",
                "history_policy": "Strictly earlier timestamp; earlier observed evaluation ratings may update history.",
                "test_globally_virgin": False, "test_requested": args.evaluate_test,
                "libraries": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    write_json(out / "run_manifest.json", manifest)
    if not len(head_indices) or not len(val_indices):
        raise ValueError("Empty head-training or validation partition")
    artifacts = out / "artifacts"
    artifacts.mkdir()
    features_by_seed, candidates, checkpoints, references = [], [], {}, {}
    diagnostics, histories, distribution_diagnostics, state_rows = [], [], [], []
    for seed in args.seeds:
        print(f"seed={seed}: reference GRU on {len(ref_indices)} prefix rows", flush=True)
        reference, reference_history = fit_reference(examples, ref_indices, cfg, len(data.user_to_idx), len(data.item_to_idx), seed)
        pd.DataFrame(reference_history).to_csv(artifacts / f"reference_history_seed_{seed}.csv", index=False)
        ref = extract(reference, examples, ref_indices, cfg.batch_size)
        train = extract(reference, examples, head_indices, cfg.batch_size)
        val = extract(reference, examples, val_indices, cfg.batch_size)
        cluster = KMeans(n_clusters=cfg.states, n_init=10, random_state=seed).fit(ref["hidden"])
        for features in (ref, train, val):
            features["state"] = cluster.predict(features["hidden"])
        residual = train["target"] - train["base"]
        edges = np.linspace(float(residual.min()), float(residual.max()), cfg.bins + 1)
        if edges[-1] <= edges[0]:
            raise ValueError("Degenerate residual range")
        centers = (edges[:-1] + edges[1:]) / 2
        bins = np.searchsorted(edges[1:-1], residual, side="right")
        save_arrays = {"cluster_centers": cluster.cluster_centers_, "edges": edges, "centers": centers,
                       "reference_sample_id": ref["sample_id"], "calibration_sample_id": train["sample_id"],
                       "reference_state": ref["state"], "calibration_state": train["state"], "residual_bin": bins}
        counts, _ = empirical_table(train["state"], bins, cfg.states, cfg.bins, args.alphas[0])
        joint = counts / counts.sum()
        independent = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
        used = joint > 0
        mi = float(np.sum(joint[used] * np.log(joint[used] / independent[used])))
        diagnostics.append({"seed": seed, "distinct_reference_states": len(np.unique(ref["state"])),
                            "distinct_calibration_states": len(np.unique(train["state"])),
                            "train_mutual_information_nats": mi, "empty_calibration_states": int((counts.sum(axis=1) == 0).sum()),
                            "table_zero_fraction": float((counts == 0).mean()),
                            "reference_val_rmse": prediction_metrics(val["target"], val["base"])["rmse"]})
        no_prior, epoch, history = fit_head(train, val, None, centers, 0, 1, cfg, seed)
        no_prior_prediction = corrected_prediction(no_prior, val)
        checkpoints[(seed, "E2_no_prior", "none")] = copy.deepcopy(no_prior.state_dict())
        candidates.append({"seed": seed, "variant": "E2_no_prior", "key": "none", "strength": 0,
                           "tau": 1, "alpha": 0, "epoch": epoch,
                           **prediction_metrics(val["target"], no_prior_prediction)})
        histories.extend({"seed": seed, "variant": "E2_no_prior", "key": "none", **row} for row in history)
        for alpha in args.alphas:
            counts, priors = make_priors(train["state"], bins, cfg, alpha, seed)
            save_arrays[f"counts_alpha_{alpha}"] = counts
            val_bins = np.searchsorted(edges[1:-1], val["target"] - val["base"], side="right")
            real_nll = -np.log(priors["E4_empirical"][val["state"], val_bins]).mean()
            marginal_nll = -np.log(priors["E7_marginal"][val["state"], val_bins]).mean()
            distribution_diagnostics.append({"seed": seed, "alpha": alpha,
                "validation_conditional_nll": float(real_nll), "validation_marginal_nll": float(marginal_nll),
                "validation_nll_gain": float(marginal_nll - real_nll),
                "validation_residual_outside_bin_range": int(((val["target"] - val["base"] < edges[0])
                    | (val["target"] - val["base"] > edges[-1])).sum())})
            for state in range(cfg.states):
                row_prior = priors["E4_empirical"][state]
                state_rows.append({"seed": seed, "alpha": alpha, "state": state,
                    "calibration_count": int(counts[state].sum()),
                    "validation_count": int((val["state"] == state).sum()),
                    "row_entropy": float(-np.sum(row_prior * np.log(row_prior)))})
            for variant, prior in priors.items():
                save_arrays[f"{variant}_alpha_{alpha}"] = prior
                # Include lambda=0 in every family's search without training
                # identical copies, so an unhelpful prior can select E2.
                if alpha == args.alphas[0]:
                    candidates.append({"seed": seed, "variant": variant, "key": "none", "strength": 0,
                        "tau": 1, "alpha": 0, "epoch": epoch,
                        **prediction_metrics(val["target"], no_prior_prediction)})
                for strength in args.lambdas:
                    for tau in args.temperatures:
                        key = f"a{alpha}_l{strength}_t{tau}"
                        head, selected_epoch, head_history = fit_head(train, val, prior, centers, strength, tau, cfg, seed)
                        prediction = corrected_prediction(head, val)
                        candidates.append({"seed": seed, "variant": variant, "key": key, "strength": strength,
                                           "tau": tau, "alpha": alpha, "epoch": selected_epoch,
                                           **prediction_metrics(val["target"], prediction)})
                        checkpoints[(seed, variant, key)] = copy.deepcopy(head.state_dict())
                        histories.extend({"seed": seed, "variant": variant, "key": key, **row} for row in head_history)
            print(f"seed={seed}: E2/E4 and null searches complete for alpha={alpha}", flush=True)
        np.savez_compressed(artifacts / f"prior_seed_{seed}.npz", **save_arrays)
        torch.save(reference.state_dict(), artifacts / f"reference_seed_{seed}.pt")
        references[seed] = (reference, cluster)
        features_by_seed.append((train, val))
    pd.DataFrame(diagnostics).to_csv(out / "state_diagnostics.csv", index=False)
    pd.DataFrame(distribution_diagnostics).to_csv(out / "distribution_diagnostics.csv", index=False)
    pd.DataFrame(state_rows).to_csv(out / "state_occupancy.csv", index=False)
    pd.DataFrame(histories).to_csv(out / "head_history.csv", index=False)
    search = pd.DataFrame(candidates)
    search.to_csv(out / "validation_search.csv", index=False)
    ranked = search.groupby(["variant", "key", "strength", "tau", "alpha"], as_index=False)["rmse"].mean()
    # Primary E4 search forces positive lambda to measure actual prior use.
    # Also retain each family's zero-allowed selection as a conservative check.
    selected, optional_zero = {}, {}
    for variant in VARIANTS:
        rows = ranked.loc[ranked["variant"] == variant]
        optional_zero[variant] = rows.sort_values(["rmse", "strength", "tau", "alpha"], kind="stable").iloc[0].to_dict()
        positive = rows if variant == "E2_no_prior" else rows.loc[rows["strength"] > 0]
        selected[variant] = positive.sort_values(["rmse", "strength", "tau", "alpha"], kind="stable").iloc[0].to_dict()
    write_json(out / "selection_manifest.json", {"selection_metric": "mean validation RMSE across matched seeds",
               "selected_positive_prior": selected, "selected_allowing_zero": optional_zero,
               "test_evaluated_at_selection": False,
               "caveat": "Single validation set selects epochs and hyperparameters; exploratory, not nested confirmation."})
    selected_models = {}
    for seed in args.seeds:
        for variant, selection in selected.items():
            key = selection["key"]
            state = checkpoints[(seed, "E2_no_prior" if key == "none" else variant, key)]
            torch.save(state, artifacts / f"{variant}_head_seed_{seed}.pt")
            head = CorrectionHead(cfg.hidden + cfg.embedding)
            head.load_state_dict(state)
            head.eval()
            selected_models[(seed, variant)] = head
    for split in (["validation", "test"] if args.evaluate_test else ["validation"]):
        metrics, features, predictions = [], [], {variant: [] for variant in VARIANTS}
        prediction_arrays = {}
        for i, seed in enumerate(args.seeds):
            if split == "validation":
                current = features_by_seed[i][1]
            else:
                reference, cluster = references[seed]
                current = extract(reference, examples, test_indices, cfg.batch_size)
                current["state"] = cluster.predict(current["hidden"])
            features.append(current)
            prediction_arrays.update({"sample_id": current["sample_id"], "user": current["user"], "target": current["target"]})
            metrics.append({"seed": seed, "variant": "E1_frozen_GRU", **prediction_metrics(current["target"], current["base"])})
            for variant in VARIANTS:
                prediction = corrected_prediction(selected_models[(seed, variant)], current)
                predictions[variant].append(prediction)
                prediction_arrays[f"{variant}_seed_{seed}"] = prediction
                metrics.append({"seed": seed, "variant": variant, **prediction_metrics(current["target"], prediction)})
        np.savez_compressed(artifacts / f"{split}_predictions.npz", **prediction_arrays)
        summary, comparisons = summarize(out, split, features, predictions, metrics, diagnostics)
        print(f"{split}:\n{summary.to_string(index=False)}", flush=True)
    write_json(out / "completion.json", {"runtime_seconds": time.monotonic() - started,
               "test_evaluated": args.evaluate_test, "quantum_training_performed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/ml-100k")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results/temporal_qtp_v2/classical_gate")
    parser.add_argument("--seeds", type=lambda s: [int(v) for v in s.split(",")], default=[0, 1, 2, 3, 4])
    parser.add_argument("--lambdas", type=lambda s: [float(v) for v in s.split(",")], default=[0.001, 0.01, 0.1])
    parser.add_argument("--temperatures", type=lambda s: [float(v) for v in s.split(",")], default=[0.1, 0.3])
    parser.add_argument("--alphas", type=lambda s: [float(v) for v in s.split(",")], default=[0.5])
    parser.add_argument("--reference_epochs", type=int, default=12)
    parser.add_argument("--head_epochs", type=int, default=20)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--bins", type=int, default=16)
    parser.add_argument("--evaluate_test", action="store_true", help="Evaluate only after the validation selection manifest is saved")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
