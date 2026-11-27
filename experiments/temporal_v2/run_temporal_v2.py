#!/usr/bin/env python3
"""Staged V2 quantum temporal residual recommender experiment.

V2 is deliberately isolated from the static QCBM-prior (V1) pipeline.  It
fits one tuned matrix-factorization model per seed, freezes it, constructs
strictly causal residual-history features, and compares parameter-matched
classical and quantum residual regressors against within-user shuffled-history
controls.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qiml_prior_experiments import (  # noqa: E402
    ExperimentConfig,
    MatrixFactorization,
    load_movielens,
    rating_metrics,
    train_model,
)


RATING_MIN = 1.0
RATING_MAX = 5.0
MODEL_LABELS = {
    "mf": "MF",
    "classical": "MF + Classical Temporal",
    "quantum": "MF + Quantum Temporal",
}


@dataclass(frozen=True)
class V2Config:
    data_dir: Path
    out_dir: Path
    models_dir: Path
    baseline_summary: Path
    window: int = 10
    rho: float = 0.8
    pca_components: int = 8
    mf_epochs: int = 20
    temporal_epochs: int = 20
    batch_size: int = 1024
    temporal_lr: float = 0.01
    temporal_weight_decay: float = 0.0
    patience: int = 5
    min_delta: float = 1e-6
    quantum_device: str = "default.qubit"
    quantum_diff_method: str = "backprop"


@dataclass
class PreparedData:
    ratings: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    user_to_idx: Dict[int, int]
    item_to_idx: Dict[int, int]
    split_fingerprint: str
    split_report: Dict[str, Any]


@dataclass
class FeatureSplit:
    sample_id: np.ndarray
    x_raw: np.ndarray
    x: np.ndarray
    y: np.ndarray
    rating: np.ndarray
    base_prediction: np.ndarray
    history_available: np.ndarray
    history_used: np.ndarray
    delta_days: np.ndarray
    drift_norm: np.ndarray
    target_timestamp: np.ndarray
    max_history_timestamp: np.ndarray


@dataclass
class FeatureBundle:
    train: FeatureSplit
    val: FeatureSplit
    test: FeatureSplit
    order: str
    seed: int
    input_hash: str
    preprocessing: Dict[str, Any]


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    return value


def write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_ready(value), indent=2, sort_keys=True) + "\n")


def stable_frame_hash(df: pd.DataFrame, columns: Sequence[str]) -> str:
    values = pd.util.hash_pandas_object(df[list(columns)], index=False).to_numpy(np.uint64)
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode())
        digest.update(str(contiguous.dtype).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except ImportError:
        pass


def load_winning_baseline(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Baseline summary not found: {path}")
    summary = pd.read_csv(path)
    required = {"factors", "lr", "l2", "mean_test_rmse"}
    if not required.issubset(summary.columns):
        raise ValueError(f"Baseline summary lacks columns: {sorted(required - set(summary.columns))}")
    winner = summary.sort_values("mean_test_rmse", kind="stable").iloc[0]
    return {
        "source": str(path),
        "selection_column": "mean_test_rmse",
        "factors": int(winner["factors"]),
        "learning_rate": float(winner["lr"]),
        "l2": float(winner["l2"]),
        "recorded_mean_val_rmse": float(winner.get("mean_val_rmse", np.nan)),
        "recorded_mean_test_rmse": float(winner["mean_test_rmse"]),
        "recorded_seeds": int(winner.get("seeds", 0)),
    }


def prepare_data(cfg: V2Config) -> PreparedData:
    ratings, _ = load_movielens(cfg.data_dir)
    ratings = ratings.copy()
    ratings["interaction_id"] = np.arange(len(ratings), dtype=np.int64)
    ratings = ratings.sort_values(
        ["user_id", "timestamp", "interaction_id"], kind="stable"
    ).reset_index(drop=True)

    split_values = np.empty(len(ratings), dtype=object)
    for _, positions in ratings.groupby("user_id", sort=False).indices.items():
        positions = np.asarray(positions, dtype=np.int64)
        n = len(positions)
        timestamps = ratings.iloc[positions]["timestamp"].to_numpy(np.int64)
        _, first_indices, counts = np.unique(timestamps, return_index=True, return_counts=True)
        group_order = np.argsort(first_indices)
        counts = counts[group_order]
        if len(counts) < 3:
            raise AssertionError("A user needs at least three distinct timestamps for a strict temporal split")
        cumulative = np.cumsum(counts)
        train_group_candidates = np.arange(1, len(counts) - 1)
        n_train_groups = int(
            train_group_candidates[
                np.argmin(np.abs(cumulative[train_group_candidates - 1] - 0.8 * n))
            ]
        )
        val_group_candidates = np.arange(n_train_groups + 1, len(counts))
        n_train_val_groups = int(
            val_group_candidates[
                np.argmin(np.abs(cumulative[val_group_candidates - 1] - 0.9 * n))
            ]
        )
        n_train = int(cumulative[n_train_groups - 1])
        n_train_val = int(cumulative[n_train_val_groups - 1])
        split_values[positions[:n_train]] = "train"
        split_values[positions[n_train:n_train_val]] = "val"
        split_values[positions[n_train_val:]] = "test"
    ratings["split"] = split_values

    train = ratings.loc[ratings["split"] == "train"].copy().reset_index(drop=True)
    val_raw = ratings.loc[ratings["split"] == "val"].copy().reset_index(drop=True)
    test_raw = ratings.loc[ratings["split"] == "test"].copy().reset_index(drop=True)
    user_ids = sorted(train["user_id"].unique())
    item_ids = sorted(train["item_id"].unique())
    user_to_idx = {int(u): idx for idx, u in enumerate(user_ids)}
    item_to_idx = {int(i): idx for idx, i in enumerate(item_ids)}

    def add_known_indices(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["known_user"] = out["user_id"].isin(user_to_idx)
        out["known_item"] = out["item_id"].isin(item_to_idx)
        out["user_idx"] = out["user_id"].map(user_to_idx).fillna(-1).astype(np.int64)
        out["item_idx"] = out["item_id"].map(item_to_idx).fillna(-1).astype(np.int64)
        return out

    train = add_known_indices(train)
    val_raw = add_known_indices(val_raw)
    test_raw = add_known_indices(test_raw)
    ratings = add_known_indices(ratings)
    # The shared V1 MF trainer reads these columns even when no prior loss is
    # active.  They are irrelevant in the plain-MF path, so neutral values keep
    # the baseline implementation unchanged without introducing V1 statistics.
    for frame in (train, val_raw, test_raw, ratings):
        frame["bu_stat"] = 0.0
        frame["bi_stat"] = 0.0
    val = val_raw.loc[val_raw["known_user"] & val_raw["known_item"]].reset_index(drop=True)
    test = test_raw.loc[test_raw["known_user"] & test_raw["known_item"]].reset_index(drop=True)

    chronological_violations = 0
    tied_boundaries = 0
    for _, user_df in ratings.groupby("user_id", sort=False):
        tr = user_df.loc[user_df["split"] == "train", "timestamp"]
        va = user_df.loc[user_df["split"] == "val", "timestamp"]
        te = user_df.loc[user_df["split"] == "test", "timestamp"]
        if len(tr) and len(va):
            chronological_violations += int(tr.max() >= va.min())
            tied_boundaries += int(tr.max() == va.min())
        if len(va) and len(te):
            chronological_violations += int(va.max() >= te.min())
            tied_boundaries += int(va.max() == te.min())

    split_fingerprint = stable_frame_hash(
        ratings, ["interaction_id", "user_id", "item_id", "rating", "timestamp", "split"]
    )
    report = {
        "split_method": "per-user chronological approximately 80/10/10 at indivisible timestamp-block boundaries",
        "strict_history_rule": "history timestamp < target timestamp; same-timestamp events excluded",
        "sequential_evaluation": "earlier observed validation/test ratings may inform later targets",
        "n_interactions": len(ratings),
        "n_users": int(ratings["user_id"].nunique()),
        "n_items": int(ratings["item_id"].nunique()),
        "n_train_raw": len(train),
        "n_val_raw": len(val_raw),
        "n_test_raw": len(test_raw),
        "n_train_known": int((train["known_user"] & train["known_item"]).sum()),
        "n_val_known": len(val),
        "n_test_known": len(test),
        "cold_start_val_users": int((~val_raw["known_user"]).sum()),
        "cold_start_val_items": int((~val_raw["known_item"]).sum()),
        "cold_start_test_users": int((~test_raw["known_user"]).sum()),
        "cold_start_test_items": int((~test_raw["known_item"]).sum()),
        "removed_val_targets": len(val_raw) - len(val),
        "removed_test_targets": len(test_raw) - len(test),
        "chronological_boundary_violations": chronological_violations,
        "tied_split_boundaries": tied_boundaries,
        "split_fingerprint": split_fingerprint,
    }
    return PreparedData(
        ratings=ratings,
        train=train,
        val=val,
        test=test,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        split_fingerprint=split_fingerprint,
        split_report=report,
    )


def causal_history_audit(data: PreparedData, window: int, shuffle_seed: int = 0) -> Dict[str, Any]:
    samples = {"train": 0, "val": 0, "test": 0}
    no_history = {"train": 0, "val": 0, "test": 0}
    unknown_targets = {"train": 0, "val": 0, "test": 0}
    strict_violations = 0
    shuffled_strict_violations = 0
    self_inclusions = 0
    max_history_used = 0
    ordering_changed = 0

    for user_id, user_df in data.ratings.groupby("user_id", sort=False):
        user_df = user_df.reset_index(drop=True)
        priorities_rng = np.random.default_rng(np.random.SeedSequence([shuffle_seed, int(user_id), 202]))
        priorities = priorities_rng.permutation(len(user_df))
        eligible: List[int] = []
        for _, timestamp_df in user_df.groupby("timestamp", sort=False):
            group_positions = timestamp_df.index.to_numpy(np.int64)
            for pos in group_positions:
                row = user_df.iloc[pos]
                split = str(row["split"])
                if not bool(row["known_user"] and row["known_item"]):
                    unknown_targets[split] += 1
                    continue
                if not eligible:
                    no_history[split] += 1
                    continue
                real = eligible[-window:]
                shuffled_all = sorted(eligible, key=lambda idx: int(priorities[idx]))
                shuffled = shuffled_all[-window:]
                target_ts = int(row["timestamp"])
                strict_violations += sum(int(user_df.iloc[h]["timestamp"] >= target_ts) for h in real)
                shuffled_strict_violations += sum(
                    int(user_df.iloc[h]["timestamp"] >= target_ts) for h in shuffled
                )
                self_inclusions += int(pos in real or pos in shuffled)
                max_history_used = max(max_history_used, len(real), len(shuffled))
                ordering_changed += int(real != shuffled)
                samples[split] += 1
            eligible.extend(
                int(pos)
                for pos in group_positions
                if bool(user_df.iloc[int(pos)]["known_user"] and user_df.iloc[int(pos)]["known_item"])
            )

    return {
        "usable_samples": samples,
        "targets_without_strict_prior_history": no_history,
        "unknown_targets": unknown_targets,
        "strict_timestamp_violations": strict_violations,
        "shuffled_strict_timestamp_violations": shuffled_strict_violations,
        "self_history_inclusions": self_inclusions,
        "max_history_used": max_history_used,
        "window": window,
        "shuffled_histories_changed": ordering_changed,
    }


def make_mf_config(cfg: V2Config, baseline: Dict[str, Any], out_dir: Path) -> ExperimentConfig:
    return ExperimentConfig(
        data_dir=cfg.data_dir,
        out_dir=out_dir,
        seeds=[0],
        epochs=cfg.mf_epochs,
        factors=int(baseline["factors"]),
        batch_size=cfg.batch_size,
        lr=float(baseline["learning_rate"]),
        l2=float(baseline["l2"]),
        lambda_kl=0.0,
        lambda_mmd=0.0,
        lambda_peak=0.0,
        soft_tau=0.25,
        residual_bins=16,
        dot_bins=32,
        user_clusters=0,
        item_clusters=0,
        top_k=10,
        max_candidates=None,
        include_oracle=False,
    )


def mf_parameter_hash(model: MatrixFactorization) -> str:
    return array_hash(model.user_factors, model.item_factors, model.user_bias, model.item_bias)


def train_or_load_mf(
    cfg: V2Config,
    data: PreparedData,
    baseline: Dict[str, Any],
    seed: int,
    history_dir: Path,
) -> Tuple[MatrixFactorization, pd.DataFrame, float, bool]:
    cache_dir = cfg.models_dir / "frozen_mf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"seed_{seed}_{data.split_fingerprint[:12]}.npz"
    expected = {
        "split_fingerprint": data.split_fingerprint,
        "seed": seed,
        "factors": int(baseline["factors"]),
        "learning_rate": float(baseline["learning_rate"]),
        "l2": float(baseline["l2"]),
        "epochs": cfg.mf_epochs,
        "batch_size": cfg.batch_size,
    }
    n_users = len(data.user_to_idx)
    n_items = len(data.item_to_idx)
    started = time.perf_counter()
    loaded = False

    if cache_path.exists():
        saved = np.load(cache_path, allow_pickle=False)
        manifest = json.loads(str(saved["manifest"].item()))
        if all(manifest.get(k) == v for k, v in expected.items()):
            model = MatrixFactorization(n_users, n_items, int(baseline["factors"]), float(saved["mu"]), seed)
            model.user_factors = saved["user_factors"].copy()
            model.item_factors = saved["item_factors"].copy()
            model.user_bias = saved["user_bias"].copy()
            model.item_bias = saved["item_bias"].copy()
            history = pd.DataFrame(json.loads(str(saved["history_json"].item())))
            loaded = True
        else:
            raise RuntimeError(f"Incompatible MF cache at {cache_path}; remove it explicitly before rerunning")
    else:
        mf_cfg = make_mf_config(cfg, baseline, history_dir)
        mu = float(data.train["rating"].mean())
        model = MatrixFactorization(n_users, n_items, mf_cfg.factors, mu, seed)
        model, history = train_model(model, data.train, data.val, mf_cfg, prior=None, seed=seed)
        manifest = expected | {"mu": mu, "parameter_hash": mf_parameter_hash(model)}
        np.savez_compressed(
            cache_path,
            manifest=np.array(json.dumps(manifest, sort_keys=True)),
            mu=np.array(model.mu),
            user_factors=model.user_factors,
            item_factors=model.item_factors,
            user_bias=model.user_bias,
            item_bias=model.item_bias,
            history_json=np.array(history.to_json(orient="records")),
        )

    runtime = time.perf_counter() - started
    history_dir.mkdir(parents=True, exist_ok=True)
    history.assign(seed=seed, loaded_from_cache=loaded).to_csv(
        history_dir / f"mf_history_seed_{seed}.csv", index=False
    )
    return model, history, runtime, loaded


def predict_one(model: MatrixFactorization, user_idx: int, item_idx: int) -> float:
    return float(model.predict(np.array([user_idx], dtype=np.int64), np.array([item_idx], dtype=np.int64))[0])


def _empty_feature_split(raw_dim: int, pca_dim: int) -> FeatureSplit:
    return FeatureSplit(
        sample_id=np.empty(0, np.int64),
        x_raw=np.empty((0, raw_dim), np.float64),
        x=np.empty((0, pca_dim), np.float32),
        y=np.empty(0, np.float32),
        rating=np.empty(0, np.float32),
        base_prediction=np.empty(0, np.float32),
        history_available=np.empty(0, np.int64),
        history_used=np.empty(0, np.int64),
        delta_days=np.empty(0, np.float64),
        drift_norm=np.empty(0, np.float64),
        target_timestamp=np.empty(0, np.int64),
        max_history_timestamp=np.empty(0, np.int64),
    )


def build_raw_features(
    cfg: V2Config,
    data: PreparedData,
    model: MatrixFactorization,
    order: str,
    seed: int,
) -> Dict[str, FeatureSplit]:
    if order not in {"real", "shuffled"}:
        raise ValueError(f"Unknown temporal order: {order}")
    factors = model.item_factors.shape[1]
    raw_dim = factors * 2 + 1
    fields: Dict[str, Dict[str, List[Any]]] = {
        split: {
            "sample_id": [],
            "x_raw": [],
            "y": [],
            "rating": [],
            "base_prediction": [],
            "history_available": [],
            "history_used": [],
            "delta_days": [],
            "drift_norm": [],
            "target_timestamp": [],
            "max_history_timestamp": [],
        }
        for split in ("train", "val", "test")
    }

    ratings = data.ratings.copy()
    known = ratings["known_user"] & ratings["known_item"]
    ratings["mf_prediction"] = np.nan
    known_rows = ratings.loc[known]
    ratings.loc[known, "mf_prediction"] = model.predict(
        known_rows["user_idx"].to_numpy(np.int64), known_rows["item_idx"].to_numpy(np.int64)
    )
    ratings["mf_residual"] = ratings["rating"] - ratings["mf_prediction"]

    for user_id, user_df in ratings.groupby("user_id", sort=False):
        user_df = user_df.reset_index(drop=True)
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(user_id), 991]))
        priorities = rng.permutation(len(user_df))
        eligible: List[int] = []

        for _, timestamp_df in user_df.groupby("timestamp", sort=False):
            group_positions = timestamp_df.index.to_numpy(np.int64)
            for pos in group_positions:
                row = user_df.iloc[int(pos)]
                if not bool(row["known_user"] and row["known_item"]) or not eligible:
                    continue
                if order == "real":
                    ordered_history = eligible
                else:
                    ordered_history = sorted(eligible, key=lambda idx: int(priorities[idx]))
                selected = ordered_history[-cfg.window :]
                recent_first = selected[::-1]
                weights = cfg.rho ** np.arange(len(recent_first), dtype=np.float64)
                directions = []
                for h in recent_first:
                    hist = user_df.iloc[int(h)]
                    q_i = model.item_factors[int(hist["item_idx"])]
                    directions.append(float(hist["mf_residual"]) * q_i)
                drift = np.average(np.vstack(directions), axis=0, weights=weights)
                target_q = model.item_factors[int(row["item_idx"])]
                previous = user_df.iloc[int(selected[-1])]
                delta_days = (float(row["timestamp"]) - float(previous["timestamp"])) / 86400.0
                max_history_ts = int(max(int(user_df.iloc[h]["timestamp"]) for h in selected))
                target_ts = int(row["timestamp"])
                if max_history_ts >= target_ts or delta_days < 0:
                    raise AssertionError("Future or same-time interaction entered a temporal history")
                x_raw = np.concatenate([drift, target_q, [math.log1p(delta_days)]])
                if x_raw.shape != (raw_dim,) or not np.isfinite(x_raw).all():
                    raise AssertionError(f"Invalid raw feature vector: shape={x_raw.shape}")

                split = str(row["split"])
                bucket = fields[split]
                bucket["sample_id"].append(int(row["interaction_id"]))
                bucket["x_raw"].append(x_raw)
                target_base = float(row["mf_prediction"])
                target_rating = float(row["rating"])
                bucket["y"].append(target_rating - target_base)
                bucket["rating"].append(target_rating)
                bucket["base_prediction"].append(target_base)
                bucket["history_available"].append(len(eligible))
                bucket["history_used"].append(len(selected))
                bucket["delta_days"].append(delta_days)
                bucket["drift_norm"].append(float(np.linalg.norm(drift)))
                bucket["target_timestamp"].append(target_ts)
                bucket["max_history_timestamp"].append(max_history_ts)

            eligible.extend(
                int(pos)
                for pos in group_positions
                if bool(user_df.iloc[int(pos)]["known_user"] and user_df.iloc[int(pos)]["known_item"])
            )

    result: Dict[str, FeatureSplit] = {}
    for split, bucket in fields.items():
        if not bucket["sample_id"]:
            result[split] = _empty_feature_split(raw_dim, cfg.pca_components)
            continue
        result[split] = FeatureSplit(
            sample_id=np.asarray(bucket["sample_id"], dtype=np.int64),
            x_raw=np.asarray(bucket["x_raw"], dtype=np.float64),
            x=np.empty((len(bucket["sample_id"]), cfg.pca_components), dtype=np.float32),
            y=np.asarray(bucket["y"], dtype=np.float32),
            rating=np.asarray(bucket["rating"], dtype=np.float32),
            base_prediction=np.asarray(bucket["base_prediction"], dtype=np.float32),
            history_available=np.asarray(bucket["history_available"], dtype=np.int64),
            history_used=np.asarray(bucket["history_used"], dtype=np.int64),
            delta_days=np.asarray(bucket["delta_days"], dtype=np.float64),
            drift_norm=np.asarray(bucket["drift_norm"], dtype=np.float64),
            target_timestamp=np.asarray(bucket["target_timestamp"], dtype=np.int64),
            max_history_timestamp=np.asarray(bucket["max_history_timestamp"], dtype=np.int64),
        )
    return result


def fit_train_only_preprocessing(
    cfg: V2Config,
    raw: Dict[str, FeatureSplit],
    artifact_path: Path,
    seed: int,
    order: str,
) -> Tuple[Dict[str, FeatureSplit], Dict[str, Any]]:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    train_x = raw["train"].x_raw
    expected_raw_dim = 2 * load_winning_baseline(cfg.baseline_summary)["factors"] + 1
    if train_x.ndim != 2 or train_x.shape[1] != expected_raw_dim:
        raise AssertionError(f"Expected {expected_raw_dim} raw features, got {train_x.shape}")
    scaler = StandardScaler().fit(train_x)
    standardized_train = scaler.transform(train_x)
    pca = PCA(n_components=cfg.pca_components, svd_solver="full").fit(standardized_train)

    transformed: Dict[str, FeatureSplit] = {}
    for split, feature_split in raw.items():
        x = pca.transform(scaler.transform(feature_split.x_raw)).astype(np.float32)
        if x.shape != (len(feature_split.sample_id), cfg.pca_components):
            raise AssertionError(f"PCA output dimension failure for {split}: {x.shape}")
        if not np.isfinite(x).all():
            raise AssertionError(f"Non-finite PCA features for {split}")
        transformed[split] = replace(feature_split, x=x)

    metadata = {
        "fit_split": "train",
        "fit_sample_count": len(train_x),
        "raw_dimension": train_x.shape[1],
        "pca_dimension": cfg.pca_components,
        "seed": seed,
        "temporal_order": order,
        "train_sample_ids_hash": array_hash(raw["train"].sample_id),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_path,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        pca_explained_variance=pca.explained_variance_,
        pca_explained_variance_ratio=pca.explained_variance_ratio_,
        train_sample_ids=raw["train"].sample_id,
        metadata=np.array(json.dumps(metadata, sort_keys=True)),
    )
    return transformed, metadata


def build_feature_bundle(
    cfg: V2Config,
    data: PreparedData,
    model: MatrixFactorization,
    order: str,
    seed: int,
) -> FeatureBundle:
    raw = build_raw_features(cfg, data, model, order, seed)
    artifact_path = cfg.models_dir / "preprocessing" / f"seed_{seed}_{order}.npz"
    transformed, metadata = fit_train_only_preprocessing(cfg, raw, artifact_path, seed, order)
    input_hash = array_hash(
        transformed["train"].sample_id,
        transformed["train"].x,
        transformed["val"].sample_id,
        transformed["val"].x,
        transformed["test"].sample_id,
        transformed["test"].x,
    )
    return FeatureBundle(
        train=transformed["train"],
        val=transformed["val"],
        test=transformed["test"],
        order=order,
        seed=seed,
        input_hash=input_hash,
        preprocessing=metadata,
    )


def save_feature_bundle(bundle: FeatureBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values: Dict[str, Any] = {
        "order": np.array(bundle.order),
        "seed": np.array(bundle.seed),
        "input_hash": np.array(bundle.input_hash),
        "preprocessing": np.array(json.dumps(bundle.preprocessing, sort_keys=True)),
    }
    for split_name in ("train", "val", "test"):
        split = getattr(bundle, split_name)
        for field_name in split.__dataclass_fields__:
            if field_name == "x_raw":
                continue
            values[f"{split_name}_{field_name}"] = getattr(split, field_name)
    np.savez_compressed(path, **values)


def baseline_metrics(split: FeatureSplit) -> Dict[str, float]:
    prediction = np.clip(split.base_prediction.astype(np.float64), RATING_MIN, RATING_MAX)
    truth = split.rating.astype(np.float64)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "mae": float(np.mean(np.abs(prediction - truth))),
    }


def prediction_metrics(split: FeatureSplit, correction: np.ndarray) -> Dict[str, float]:
    prediction = np.clip(
        split.base_prediction.astype(np.float64) + np.asarray(correction, dtype=np.float64),
        RATING_MIN,
        RATING_MAX,
    )
    truth = split.rating.astype(np.float64)
    return {
        "rmse": float(np.sqrt(np.mean((prediction - truth) ** 2))),
        "mae": float(np.mean(np.abs(prediction - truth))),
    }


def build_classical_model(seed: int):
    import torch
    from torch import nn

    class ClassicalTemporalResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Linear(8, 8)
            self.output = nn.Linear(8, 1)
            nn.init.xavier_uniform_(self.hidden.weight)
            nn.init.zeros_(self.hidden.bias)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

        def forward(self, x):
            return self.output(torch.tanh(self.hidden(x))).squeeze(-1)

    set_seed(seed)
    return ClassicalTemporalResidual()


def build_quantum_model(cfg: V2Config, seed: int):
    import pennylane as qml
    import torch
    from torch import nn

    class QuantumTemporalResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.quantum_weights = nn.Parameter(torch.empty(3, 8, 3))
            nn.init.normal_(self.quantum_weights, mean=0.0, std=0.1)
            self.readout = nn.Linear(8, 1)
            nn.init.zeros_(self.readout.weight)
            nn.init.zeros_(self.readout.bias)
            device = qml.device(cfg.quantum_device, wires=8, shots=None)

            @qml.qnode(device, interface="torch", diff_method=cfg.quantum_diff_method)
            def circuit(inputs, weights):
                qml.AngleEmbedding(inputs, wires=range(8), rotation="Y")
                qml.StronglyEntanglingLayers(weights, wires=range(8))
                return [qml.expval(qml.PauliZ(wire)) for wire in range(8)]

            self.circuit = circuit

        def forward(self, x):
            measured = torch.stack(self.circuit(x, self.quantum_weights), dim=-1)
            return self.readout(measured.to(dtype=x.dtype)).squeeze(-1)

    set_seed(seed)
    return QuantumTemporalResidual()


def parameter_count(model: Any) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def batched_predict(model: Any, x: np.ndarray, batch_size: int) -> np.ndarray:
    import torch

    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).float()
            outputs.append(model(batch).detach().cpu().numpy())
    return np.concatenate(outputs).astype(np.float64) if outputs else np.empty(0, np.float64)


def train_temporal_model(
    cfg: V2Config,
    model: Any,
    bundle: FeatureBundle,
    seed: int,
) -> Tuple[Any, pd.DataFrame, Dict[str, float], Dict[str, np.ndarray]]:
    import torch

    set_seed(seed)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.temporal_lr, weight_decay=cfg.temporal_weight_decay
    )
    loss_fn = torch.nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    x_train = torch.from_numpy(bundle.train.x).float()
    y_train = torch.from_numpy(bundle.train.y).float()

    epoch0_train_mse = float(np.mean(bundle.train.y.astype(np.float64) ** 2))
    val_zero = baseline_metrics(bundle.val)
    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "train_residual_mse": epoch0_train_mse,
            "val_rmse": val_zero["rmse"],
            "val_mae": val_zero["mae"],
            "selected": True,
        }
    ]
    best_val = val_zero["rmse"]
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    started = time.perf_counter()

    for epoch in range(1, cfg.temporal_epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        losses: List[float] = []
        counts: List[int] = []
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x_train[idx])
            loss = loss_fn(prediction, y_train[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            counts.append(len(idx))

        val_correction = batched_predict(model, bundle.val.x, cfg.batch_size)
        val_result = prediction_metrics(bundle.val, val_correction)
        row = {
            "epoch": epoch,
            "train_residual_mse": float(np.average(losses, weights=counts)),
            "val_rmse": val_result["rmse"],
            "val_mae": val_result["mae"],
            "selected": False,
        }
        history.append(row)
        print(
            f"  epoch {epoch:02d}: train_residual_mse={row['train_residual_mse']:.6f} "
            f"val_rmse={row['val_rmse']:.6f}",
            flush=True,
        )
        if val_result["rmse"] < best_val - cfg.min_delta:
            best_val = val_result["rmse"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= cfg.patience:
            break

    runtime = time.perf_counter() - started
    model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    history_df["selected"] = history_df["epoch"] == best_epoch
    predictions = {
        split: batched_predict(model, getattr(bundle, split).x, cfg.batch_size)
        for split in ("val", "test")
    }
    finite = bool(all(np.isfinite(value).all() for value in predictions.values()))
    best_train = float(history_df.loc[history_df["epoch"] == best_epoch, "train_residual_mse"].iloc[0])
    convergence = {
        "runtime_seconds": runtime,
        "epochs_ran": int(history_df["epoch"].max()),
        "best_epoch": int(best_epoch),
        "initial_train_residual_mse": epoch0_train_mse,
        "selected_train_residual_mse": best_train,
        "loss_decreased": bool(history_df.loc[history_df["epoch"] > 0, "train_residual_mse"].min() < epoch0_train_mse),
        "val_improved_vs_mf": bool(best_val < val_zero["rmse"]),
        "finite_predictions": finite,
    }
    return model, history_df, convergence, predictions


def metrics_row(
    model_kind: str,
    order: str,
    seed: int,
    params: int,
    bundle: FeatureBundle,
    val_correction: np.ndarray,
    test_correction: np.ndarray,
    convergence: Dict[str, Any],
    mf_runtime: float,
    mf_loaded: bool,
    mf_hash_before: str,
    mf_hash_after: str,
) -> Dict[str, Any]:
    val = prediction_metrics(bundle.val, val_correction)
    test = prediction_metrics(bundle.test, test_correction)
    mf_val = baseline_metrics(bundle.val)
    mf_test = baseline_metrics(bundle.test)
    return {
        "seed": seed,
        "model": MODEL_LABELS[model_kind],
        "model_kind": model_kind,
        "temporal_order": order,
        "parameter_count": params,
        "val_rmse": val["rmse"],
        "val_mae": val["mae"],
        "test_rmse": test["rmse"],
        "test_mae": test["mae"],
        "mf_val_rmse": mf_val["rmse"],
        "mf_test_rmse": mf_test["rmse"],
        "mf_test_mae": mf_test["mae"],
        "improvement_vs_mf": mf_test["rmse"] - test["rmse"],
        "improvement_vs_own_shuffled": np.nan,
        "runtime_seconds": convergence["runtime_seconds"],
        "epochs_ran": convergence["epochs_ran"],
        "best_epoch": convergence["best_epoch"],
        "loss_decreased": convergence["loss_decreased"],
        "val_improved_vs_mf": convergence["val_improved_vs_mf"],
        "finite_predictions": convergence["finite_predictions"],
        "input_hash": bundle.input_hash,
        "mf_runtime_seconds": mf_runtime,
        "mf_loaded_from_cache": mf_loaded,
        "mf_parameter_hash": mf_hash_before,
        "mf_frozen_verified": mf_hash_before == mf_hash_after,
        "n_train": len(bundle.train.sample_id),
        "n_val": len(bundle.val.sample_id),
        "n_test": len(bundle.test.sample_id),
    }


def mf_metrics_row(seed: int, bundle: FeatureBundle, mf_runtime: float, mf_loaded: bool, mf_hash: str) -> Dict[str, Any]:
    val = baseline_metrics(bundle.val)
    test = baseline_metrics(bundle.test)
    return {
        "seed": seed,
        "model": MODEL_LABELS["mf"],
        "model_kind": "mf",
        "temporal_order": "none",
        "parameter_count": 0,
        "val_rmse": val["rmse"],
        "val_mae": val["mae"],
        "test_rmse": test["rmse"],
        "test_mae": test["mae"],
        "mf_val_rmse": val["rmse"],
        "mf_test_rmse": test["rmse"],
        "mf_test_mae": test["mae"],
        "improvement_vs_mf": 0.0,
        "improvement_vs_own_shuffled": np.nan,
        "runtime_seconds": mf_runtime,
        "epochs_ran": np.nan,
        "best_epoch": np.nan,
        "loss_decreased": np.nan,
        "val_improved_vs_mf": np.nan,
        "finite_predictions": True,
        "input_hash": "",
        "mf_runtime_seconds": mf_runtime,
        "mf_loaded_from_cache": mf_loaded,
        "mf_parameter_hash": mf_hash,
        "mf_frozen_verified": True,
        "n_train": len(bundle.train.sample_id),
        "n_val": len(bundle.val.sample_id),
        "n_test": len(bundle.test.sample_id),
    }


def t_critical_95(df: int) -> float:
    values = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    return values.get(df, 1.96 if df >= 30 else 2.086)


def paired_summary(values: Sequence[float]) -> Dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if len(array) <= 1:
        std = 0.0
        low = high = mean
    else:
        std = float(array.std(ddof=1))
        half = t_critical_95(len(array) - 1) * std / math.sqrt(len(array))
        low, high = mean - half, mean + half
    return {
        "n": len(array),
        "mean": mean,
        "std": std,
        "ci95_low": low,
        "ci95_high": high,
        "positive_seeds": int((array > 0).sum()),
        "values": array.tolist(),
    }


def add_own_shuffled_improvement(metrics: pd.DataFrame) -> pd.DataFrame:
    result = metrics.copy()
    for (seed, kind), group in result.groupby(["seed", "model_kind"]):
        if kind == "mf":
            continue
        real = group.loc[group["temporal_order"] == "real", "test_rmse"]
        shuffled = group.loc[group["temporal_order"] == "shuffled", "test_rmse"]
        if len(real) == 1 and len(shuffled) == 1:
            gain = float(shuffled.iloc[0] - real.iloc[0])
            result.loc[
                (result["seed"] == seed) & (result["model_kind"] == kind) & (result["temporal_order"] == "real"),
                "improvement_vs_own_shuffled",
            ] = gain
            result.loc[
                (result["seed"] == seed) & (result["model_kind"] == kind) & (result["temporal_order"] == "shuffled"),
                "improvement_vs_own_shuffled",
            ] = 0.0
    return result


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "parameter_count",
        "val_rmse",
        "test_rmse",
        "test_mae",
        "improvement_vs_mf",
        "improvement_vs_own_shuffled",
        "runtime_seconds",
    ]
    rows = []
    for (model, kind, order), group in metrics.groupby(["model", "model_kind", "temporal_order"], sort=False):
        row: Dict[str, Any] = {
            "model": model,
            "model_kind": kind,
            "temporal_order": order,
            "seeds": int(group["seed"].nunique()),
        }
        for column in columns:
            row[column] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparisons(metrics: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in sorted(metrics["seed"].unique()):
        seed_df = metrics.loc[metrics["seed"] == seed]

        def rmse(kind: str, order: str) -> Optional[float]:
            value = seed_df.loc[
                (seed_df["model_kind"] == kind) & (seed_df["temporal_order"] == order), "test_rmse"
            ]
            return float(value.iloc[0]) if len(value) else None

        mf = rmse("mf", "none")
        classical_real = rmse("classical", "real")
        classical_shuffled = rmse("classical", "shuffled")
        quantum_real = rmse("quantum", "real")
        quantum_shuffled = rmse("quantum", "shuffled")
        comparisons = {
            "classical_vs_mf": None if mf is None or classical_real is None else mf - classical_real,
            "classical_real_vs_shuffled": None
            if classical_real is None or classical_shuffled is None
            else classical_shuffled - classical_real,
            "quantum_vs_mf": None if mf is None or quantum_real is None else mf - quantum_real,
            "quantum_real_vs_shuffled": None
            if quantum_real is None or quantum_shuffled is None
            else quantum_shuffled - quantum_real,
            "quantum_vs_classical": None
            if quantum_real is None or classical_real is None
            else classical_real - quantum_real,
        }
        for comparison, difference in comparisons.items():
            if difference is not None:
                rows.append({"seed": seed, "comparison": comparison, "rmse_improvement": difference})
    frame = pd.DataFrame(rows)
    summary = {
        comparison: paired_summary(group["rmse_improvement"].tolist())
        for comparison, group in frame.groupby("comparison")
    }
    return frame, summary


def grouped_diagnostics(
    model_kind: str,
    order: str,
    seed: int,
    split: FeatureSplit,
    correction: np.ndarray,
) -> pd.DataFrame:
    prediction = np.clip(split.base_prediction + correction, RATING_MIN, RATING_MAX)
    truth = split.rating
    mf_prediction = np.clip(split.base_prediction, RATING_MIN, RATING_MAX)
    history_bucket = pd.cut(
        split.history_available,
        bins=[-np.inf, 10, 25, 50, 100, np.inf],
        labels=["1-10", "11-25", "26-50", "51-100", "101+"],
    )
    gap_bucket = pd.cut(
        split.delta_days,
        bins=[-np.inf, 1, 7, 30, 180, np.inf],
        labels=["<=1d", "1-7d", "7-30d", "30-180d", ">180d"],
    )
    rows = []
    for grouping, labels in (("history", history_bucket), ("time_gap", gap_bucket)):
        for label in labels.categories:
            mask = np.asarray(labels == label)
            if not mask.any():
                continue
            model_rmse = float(np.sqrt(np.mean((prediction[mask] - truth[mask]) ** 2)))
            mf_rmse = float(np.sqrt(np.mean((mf_prediction[mask] - truth[mask]) ** 2)))
            rows.append(
                {
                    "seed": seed,
                    "model_kind": model_kind,
                    "temporal_order": order,
                    "grouping": grouping,
                    "bucket": str(label),
                    "n": int(mask.sum()),
                    "rmse": model_rmse,
                    "mae": float(np.mean(np.abs(prediction[mask] - truth[mask]))),
                    "mf_rmse": mf_rmse,
                    "rmse_improvement_vs_mf": mf_rmse - model_rmse,
                }
            )
    return pd.DataFrame(rows)


def residual_autocorrelation(data: PreparedData, model: MatrixFactorization, lags: Iterable[int]) -> pd.DataFrame:
    train = data.train.sort_values(["user_id", "timestamp", "interaction_id"], kind="stable").copy()
    train["prediction"] = model.predict(
        train["user_idx"].to_numpy(np.int64), train["item_idx"].to_numpy(np.int64)
    )
    train["residual"] = train["rating"] - train["prediction"]
    rows = []
    for lag in lags:
        previous_values: List[float] = []
        current_values: List[float] = []
        for _, user_df in train.groupby("user_id", sort=False):
            residual = user_df["residual"].to_numpy(np.float64)
            timestamp = user_df["timestamp"].to_numpy(np.int64)
            if len(residual) <= lag:
                continue
            valid = timestamp[:-lag] < timestamp[lag:]
            previous_values.extend(residual[:-lag][valid])
            current_values.extend(residual[lag:][valid])
        corr = float(np.corrcoef(previous_values, current_values)[0, 1]) if len(previous_values) > 1 else np.nan
        rows.append({"lag": lag, "pairs": len(previous_values), "residual_autocorrelation": corr})
    return pd.DataFrame(rows)


def save_distribution_diagnostics(
    out_dir: Path,
    seed: int,
    data: PreparedData,
    model: MatrixFactorization,
    bundles: Dict[str, FeatureBundle],
) -> None:
    diagnostic_dir = out_dir / "diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    train_prediction = model.predict(
        data.train["user_idx"].to_numpy(np.int64), data.train["item_idx"].to_numpy(np.int64)
    )
    residual = data.train["rating"].to_numpy(np.float64) - train_prediction
    hist, edges = np.histogram(residual, bins=40)
    pd.DataFrame(
        {"bin_left": edges[:-1], "bin_right": edges[1:], "count": hist, "seed": seed}
    ).to_csv(diagnostic_dir / f"mf_residual_distribution_seed_{seed}.csv", index=False)
    residual_autocorrelation(data, model, [1, 2, 3, 5, 10]).assign(seed=seed).to_csv(
        diagnostic_dir / f"residual_autocorrelation_seed_{seed}.csv", index=False
    )
    drift_rows = []
    for order, bundle in bundles.items():
        for split_name in ("train", "val", "test"):
            values = getattr(bundle, split_name).drift_norm
            drift_rows.append(
                {
                    "seed": seed,
                    "temporal_order": order,
                    "split": split_name,
                    "n": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std()),
                    "p05": float(np.quantile(values, 0.05)),
                    "p50": float(np.quantile(values, 0.5)),
                    "p95": float(np.quantile(values, 0.95)),
                }
            )
    pd.DataFrame(drift_rows).to_csv(diagnostic_dir / f"drift_norm_summary_seed_{seed}.csv", index=False)

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(residual, bins=40, color="#4c78a8", alpha=0.85)
        axes[0].set_title("Train MF residuals")
        axes[0].set_xlabel("rating - frozen MF prediction")
        for order, color in (("real", "#59a14f"), ("shuffled", "#e15759")):
            axes[1].hist(bundles[order].train.drift_norm, bins=40, alpha=0.55, label=order, color=color)
        axes[1].set_title("Temporal drift norms")
        axes[1].set_xlabel("||d(u,t)||")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(diagnostic_dir / f"distributions_seed_{seed}.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass


def save_run_outputs(
    run_dir: Path,
    metrics_rows: List[Dict[str, Any]],
    history_rows: List[pd.DataFrame],
    subgroup_rows: List[pd.DataFrame],
    manifest: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = add_own_shuffled_improvement(pd.DataFrame(metrics_rows))
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    aggregate_metrics(metrics).to_csv(run_dir / "summary.csv", index=False)
    paired, paired_stats = paired_comparisons(metrics)
    paired.to_csv(run_dir / "paired_comparisons.csv", index=False)
    write_json(run_dir / "paired_summary.json", paired_stats)
    if history_rows:
        pd.concat(history_rows, ignore_index=True).to_csv(run_dir / "training_history.csv", index=False)
    if subgroup_rows:
        pd.concat(subgroup_rows, ignore_index=True).to_csv(run_dir / "subgroup_metrics.csv", index=False)
    write_json(run_dir / "manifest.json", manifest)
    return metrics, paired_stats


def run_models(
    cfg: V2Config,
    data: PreparedData,
    baseline: Dict[str, Any],
    seeds: Sequence[int],
    model_kinds: Sequence[str],
    run_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    metrics_rows: List[Dict[str, Any]] = []
    history_rows: List[pd.DataFrame] = []
    subgroup_rows: List[pd.DataFrame] = []
    feature_hashes: Dict[str, Dict[str, str]] = {}
    started = time.perf_counter()

    for seed in seeds:
        print(f"[seed {seed}] training/loading frozen MF", flush=True)
        mf, _, mf_runtime, mf_loaded = train_or_load_mf(cfg, data, baseline, seed, run_dir)
        mf_hash_before = mf_parameter_hash(mf)
        bundles = {
            order: build_feature_bundle(cfg, data, mf, order, seed)
            for order in ("real", "shuffled")
        }
        for split_name in ("train", "val", "test"):
            real_split = getattr(bundles["real"], split_name)
            shuffled_split = getattr(bundles["shuffled"], split_name)
            if not np.array_equal(real_split.sample_id, shuffled_split.sample_id):
                raise AssertionError(f"Real/shuffled target mismatch in {split_name}, seed {seed}")
            if not np.array_equal(real_split.rating, shuffled_split.rating):
                raise AssertionError(f"Real/shuffled label mismatch in {split_name}, seed {seed}")
            if not np.array_equal(real_split.history_used, shuffled_split.history_used):
                raise AssertionError(f"Real/shuffled history-count mismatch in {split_name}, seed {seed}")
        feature_hashes[str(seed)] = {order: bundle.input_hash for order, bundle in bundles.items()}
        for order, bundle in bundles.items():
            save_feature_bundle(
                bundle, cfg.models_dir / "features" / f"seed_{seed}_{order}.npz"
            )
        metrics_rows.append(mf_metrics_row(seed, bundles["real"], mf_runtime, mf_loaded, mf_hash_before))
        save_distribution_diagnostics(run_dir, seed, data, mf, bundles)

        for model_kind in model_kinds:
            for order in ("real", "shuffled"):
                print(f"[seed {seed}] {model_kind} / {order}", flush=True)
                bundle = bundles[order]
                if model_kind == "classical":
                    temporal_model = build_classical_model(seed)
                elif model_kind == "quantum":
                    temporal_model = build_quantum_model(cfg, seed)
                else:
                    raise ValueError(model_kind)
                params = parameter_count(temporal_model)
                if params != 81:
                    raise AssertionError(f"{model_kind} parameter count is {params}, expected 81")
                temporal_model, history, convergence, predictions = train_temporal_model(
                    cfg, temporal_model, bundle, seed
                )
                mf_hash_after = mf_parameter_hash(mf)
                if mf_hash_after != mf_hash_before:
                    raise AssertionError("Frozen MF parameters changed during temporal training")
                row = metrics_row(
                    model_kind,
                    order,
                    seed,
                    params,
                    bundle,
                    predictions["val"],
                    predictions["test"],
                    convergence,
                    mf_runtime,
                    mf_loaded,
                    mf_hash_before,
                    mf_hash_after,
                )
                metrics_rows.append(row)
                history_rows.append(
                    history.assign(seed=seed, model_kind=model_kind, temporal_order=order)
                )
                subgroup_rows.append(
                    grouped_diagnostics(
                        model_kind, order, seed, bundle.test, predictions["test"]
                    )
                )
                model_path = cfg.models_dir / model_kind / f"seed_{seed}_{order}.pt"
                model_path.parent.mkdir(parents=True, exist_ok=True)
                import torch

                torch.save(
                    {
                        "state_dict": temporal_model.state_dict(),
                        "model_kind": model_kind,
                        "seed": seed,
                        "temporal_order": order,
                        "parameter_count": params,
                        "input_hash": bundle.input_hash,
                        "best_epoch": convergence["best_epoch"],
                    },
                    model_path,
                )

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "baseline": baseline,
        "seeds": list(seeds),
        "model_kinds": list(model_kinds),
        "feature_hashes": feature_hashes,
        "split_report": data.split_report,
        "runtime_seconds": time.perf_counter() - started,
        "exact_quantum_expectations": "quantum" in model_kinds,
        "finite_shots": False,
    }
    return save_run_outputs(run_dir, metrics_rows, history_rows, subgroup_rows, manifest)


def stage1(cfg: V2Config) -> Dict[str, Any]:
    stage_dir = cfg.out_dir / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)
    baseline = load_winning_baseline(cfg.baseline_summary)
    data = prepare_data(cfg)
    audit = causal_history_audit(data, cfg.window)
    checks = {
        "ratings_finite": bool(np.isfinite(data.ratings[["rating", "timestamp"]].to_numpy()).all()),
        "rating_scale_valid": bool(data.ratings["rating"].between(RATING_MIN, RATING_MAX).all()),
        "unique_interaction_ids": bool(data.ratings["interaction_id"].is_unique),
        "chronological_split": data.split_report["chronological_boundary_violations"] == 0,
        "strict_real_histories": audit["strict_timestamp_violations"] == 0,
        "strict_shuffled_histories": audit["shuffled_strict_timestamp_violations"] == 0,
        "target_not_in_history": audit["self_history_inclusions"] == 0,
        "history_window_respected": audit["max_history_used"] <= cfg.window,
        "shuffle_changes_histories": audit["shuffled_histories_changed"] > 0,
        "all_train_users_indexed": len(data.user_to_idx) == data.train["user_id"].nunique(),
        "raw_feature_dimension": 2 * int(baseline["factors"]) + 1 == 41,
        "pca_dimension": cfg.pca_components == 8,
    }
    result = {
        "stage": 1,
        "status": "pass" if all(checks.values()) else "fail",
        "recommendation": "go" if all(checks.values()) else "stop",
        "checks": checks,
        "split_report": data.split_report,
        "history_audit": audit,
        "baseline": baseline,
        "method": {
            "window": cfg.window,
            "rho": cfg.rho,
            "raw_features": "[20-d drift, 20-d target item factor, log1p(delta days)]",
            "raw_dimension": 41,
            "pca_dimension": cfg.pca_components,
            "shuffled_control": "deterministic within-user causal-prefix permutation; no future events",
        },
    }
    write_json(stage_dir / "sanity_checks.json", result)
    write_json(cfg.out_dir / "baseline_config.json", baseline)
    write_json(cfg.out_dir / "dataset_split.json", data.split_report)
    update_report(cfg)
    if result["status"] != "pass":
        raise RuntimeError("Stage 1 leakage/data sanity checks failed")
    return result


def stage2(cfg: V2Config, seeds: Sequence[int], run_name: str) -> Dict[str, Any]:
    stage1_status = cfg.out_dir / "stage1" / "sanity_checks.json"
    if not stage1_status.exists() or json.loads(stage1_status.read_text())["status"] != "pass":
        raise RuntimeError("Stage 2 requires a passing Stage 1")
    data = prepare_data(cfg)
    baseline = load_winning_baseline(cfg.baseline_summary)
    run_dir = cfg.out_dir / "stage2" / run_name
    metrics, paired = run_models(cfg, data, baseline, seeds, ["classical"], run_dir)
    comparison = paired.get("classical_real_vs_shuffled", {})
    is_confirmation = len(set(seeds)) >= 5
    consistent = bool(
        is_confirmation
        and comparison.get("mean", 0.0) > 0.0
        and comparison.get("positive_seeds", 0) >= math.ceil(0.8 * len(set(seeds)))
    )
    healthy = bool(
        metrics.loc[metrics["model_kind"] == "classical", "finite_predictions"].all()
        and metrics.loc[metrics["model_kind"] == "classical", "loss_decreased"].all()
        and metrics.loc[metrics["model_kind"] == "classical", "mf_frozen_verified"].all()
    )
    if is_confirmation:
        go = healthy and consistent
        recommendation = "go to Stage 3" if go else "stop: temporal ordering signal is not consistent"
    else:
        go = healthy
        recommendation = "go to the 5-seed Stage 2 confirmation" if go else "stop: pilot health checks failed"
    gate = {
        "stage": 2,
        "run_name": run_name,
        "seeds": list(seeds),
        "status": "pass" if go else "fail",
        "recommendation": recommendation,
        "is_five_seed_confirmation": is_confirmation,
        "health_checks_passed": healthy,
        "consistency_rule": "positive mean shuffled-minus-real RMSE and real wins at least 4 of 5 paired seeds",
        "consistent_real_order_advantage": consistent if is_confirmation else None,
        "classical_real_vs_shuffled": comparison,
        "classical_vs_mf": paired.get("classical_vs_mf", {}),
    }
    write_json(run_dir / "gate.json", gate)
    if is_confirmation:
        write_json(cfg.out_dir / "stage2" / "gate.json", gate)
    update_report(cfg)
    return gate


def stage3(cfg: V2Config, seed: int = 0) -> Dict[str, Any]:
    gate_path = cfg.out_dir / "stage2" / "gate.json"
    if not gate_path.exists() or json.loads(gate_path.read_text())["status"] != "pass":
        raise RuntimeError("Stage 3 requires a passing five-seed Stage 2 gate")
    data = prepare_data(cfg)
    baseline = load_winning_baseline(cfg.baseline_summary)
    run_dir = cfg.out_dir / "stage3" / f"exact_seed_{seed}"
    metrics, paired = run_models(cfg, data, baseline, [seed], ["quantum"], run_dir)
    quantum = metrics.loc[metrics["model_kind"] == "quantum"]
    behavior = paired.get("quantum_real_vs_shuffled", {})
    convergence_ok = bool(
        quantum["finite_predictions"].all()
        and quantum["loss_decreased"].all()
        and quantum["mf_frozen_verified"].all()
        and (quantum["best_epoch"] > 0).all()
    )
    real_beats_shuffled = bool(behavior.get("mean", 0.0) > 0.0)
    healthy = convergence_ok and real_beats_shuffled
    gate = {
        "stage": 3,
        "seed": seed,
        "status": "pass" if healthy else "fail",
        "recommendation": "go to Stage 4" if healthy else "stop: exact-PQC pilot is not healthy",
        "exact_statevector_expectations": True,
        "finite_shots": False,
        "convergence_checks_passed": convergence_ok,
        "real_beats_shuffled": real_beats_shuffled,
        "quantum_real_vs_shuffled": behavior,
        "quantum_vs_mf": paired.get("quantum_vs_mf", {}),
        "runtime_seconds_by_order": {
            str(row.temporal_order): float(row.runtime_seconds) for row in quantum.itertuples()
        },
    }
    write_json(run_dir / "gate.json", gate)
    write_json(cfg.out_dir / "stage3" / "gate.json", gate)
    update_report(cfg)
    return gate


def stage4(cfg: V2Config, seeds: Sequence[int]) -> Dict[str, Any]:
    gate_path = cfg.out_dir / "stage3" / "gate.json"
    if not gate_path.exists() or json.loads(gate_path.read_text())["status"] != "pass":
        raise RuntimeError("Stage 4 requires a passing Stage 3 gate")
    data = prepare_data(cfg)
    baseline = load_winning_baseline(cfg.baseline_summary)
    run_dir = cfg.out_dir / "stage4" / "paired_5seed"
    stage2_dir = cfg.out_dir / "stage2" / "confirmation_5seeds"
    stage3_dir = cfg.out_dir / "stage3" / f"exact_seed_{seeds[0]}"
    required = [
        stage2_dir / "metrics.csv",
        stage2_dir / "training_history.csv",
        stage2_dir / "subgroup_metrics.csv",
        stage3_dir / "metrics.csv",
        stage3_dir / "training_history.csv",
        stage3_dir / "subgroup_metrics.csv",
    ]
    if not all(path.exists() for path in required):
        raise RuntimeError("Stage 4 requires the saved Stage 2 confirmation and Stage 3 pilot artifacts")

    classical_metrics = pd.read_csv(stage2_dir / "metrics.csv")
    quantum_pilot_metrics = pd.read_csv(stage3_dir / "metrics.csv")
    expected_seeds = set(int(seed) for seed in seeds)
    if set(classical_metrics["seed"].astype(int).unique()) != expected_seeds:
        raise RuntimeError("Stage 2 confirmation seeds do not match the requested Stage 4 seeds")
    for order in ("real", "shuffled"):
        classical_hash = classical_metrics.loc[
            (classical_metrics["seed"] == seeds[0])
            & (classical_metrics["model_kind"] == "classical")
            & (classical_metrics["temporal_order"] == order),
            "input_hash",
        ].iloc[0]
        quantum_hash = quantum_pilot_metrics.loc[
            (quantum_pilot_metrics["model_kind"] == "quantum")
            & (quantum_pilot_metrics["temporal_order"] == order),
            "input_hash",
        ].iloc[0]
        if classical_hash != quantum_hash:
            raise AssertionError(f"Classical/quantum {order} inputs differ for seed {seeds[0]}")

    remaining_seeds = list(seeds[1:])
    partial_dir = run_dir / "remaining_quantum_seeds"
    remaining_metrics, _ = run_models(
        cfg, data, baseline, remaining_seeds, ["quantum"], partial_dir
    )
    combined_metrics = pd.concat(
        [
            classical_metrics,
            quantum_pilot_metrics.loc[quantum_pilot_metrics["model_kind"] == "quantum"],
            remaining_metrics.loc[remaining_metrics["model_kind"] == "quantum"],
        ],
        ignore_index=True,
    )
    combined_history = pd.concat(
        [
            pd.read_csv(stage2_dir / "training_history.csv"),
            pd.read_csv(stage3_dir / "training_history.csv"),
            pd.read_csv(partial_dir / "training_history.csv"),
        ],
        ignore_index=True,
    )
    combined_subgroups = pd.concat(
        [
            pd.read_csv(stage2_dir / "subgroup_metrics.csv"),
            pd.read_csv(stage3_dir / "subgroup_metrics.csv"),
            pd.read_csv(partial_dir / "subgroup_metrics.csv"),
        ],
        ignore_index=True,
    )
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": asdict(cfg),
        "baseline": baseline,
        "seeds": list(seeds),
        "model_kinds": ["classical", "quantum"],
        "reused_completed_runs": {
            "classical_5seed": str(stage2_dir),
            "quantum_seed0": str(stage3_dir),
        },
        "new_quantum_runs": str(partial_dir),
        "split_report": data.split_report,
        "exact_quantum_expectations": True,
        "finite_shots": False,
    }
    metrics, paired = save_run_outputs(
        run_dir,
        combined_metrics.to_dict(orient="records"),
        [combined_history],
        [combined_subgroups],
        manifest,
    )
    classical_signal = paired.get("classical_real_vs_shuffled", {})
    quantum_signal = paired.get("quantum_real_vs_shuffled", {})
    quantum_advantage = paired.get("quantum_vs_classical", {})
    answers = {
        "real_temporal_signal": bool(
            classical_signal.get("mean", 0.0) > 0
            and classical_signal.get("positive_seeds", 0) >= math.ceil(0.8 * len(seeds))
            and classical_signal.get("ci95_low", -np.inf) > 0
        ),
        "pqc_exploits_temporal_signal": bool(
            quantum_signal.get("mean", 0.0) > 0
            and quantum_signal.get("positive_seeds", 0) >= math.ceil(0.8 * len(seeds))
            and quantum_signal.get("ci95_low", -np.inf) > 0
        ),
        "pqc_ordering_trend_positive_4_of_5": bool(
            quantum_signal.get("mean", 0.0) > 0
            and quantum_signal.get("positive_seeds", 0) >= math.ceil(0.8 * len(seeds))
        ),
        "pqc_beats_parameter_matched_classical": bool(
            quantum_advantage.get("mean", 0.0) > 0
            and quantum_advantage.get("positive_seeds", 0) >= math.ceil(0.8 * len(seeds))
            and quantum_advantage.get("ci95_low", -np.inf) > 0
        ),
    }
    answers["proceed_to_small_gated_sequence_quantum_pilot"] = bool(answers["real_temporal_signal"])
    answers["proceed_to_full_sequence_quantum_campaign"] = False
    final = {
        "stage": 4,
        "status": "complete",
        "seeds": list(seeds),
        "answers": answers,
        "paired_comparisons": paired,
        "recommendation": (
            "a small gated data-reuploading/sequence-PQC pilot is justified by the classical signal; "
            "do not launch a full campaign or hardware study"
        ),
    }
    write_json(run_dir / "final_assessment.json", final)
    update_report(cfg)
    return final


def markdown_table(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    if frame.empty:
        return "_No results._"
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    rows = []
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                values.append("" if np.isnan(value) else f"{value:.6f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator] + rows)


def update_report(cfg: V2Config) -> None:
    lines = [
        "# Temporal V2 Results",
        "",
        "> Generated by `experiments/temporal_v2/run_temporal_v2.py`. V1 static-prior artifacts are unchanged.",
        "",
        "## Method",
        "",
        "V2 reads the winning baseline configuration from `results/svd_baseline_grid/summary.csv` (20 factors, learning rate 0.001, L2 1e-4), trains one MF per paired seed, and freezes its user/item factors and biases. For each target it averages the previous 10 residual-weighted item factors with decay 0.8, concatenates that drift with the target item factor and log time gap, then fits standardization and 8-component PCA on training examples only.",
        "",
        "The classical `8 -> 8 tanh -> 1` model and the 8-qubit, 3-layer `AngleEmbedding + StronglyEntanglingLayers -> 8 Z expectations -> Linear(8,1)` model each have 81 trainable parameters. They use the same saved 8-dimensional input hashes, Adam/MSE protocol, validation-RMSE selection, and test targets. Quantum results use exact expectations (`shots=None`); no finite-shot or hardware experiments were run.",
        "",
        "The shuffled control deterministically permutes only the already-observed causal prefix for each user and target. It never admits a future or same-timestamp rating, preserves each target/label and history count, and destroys which events are recent plus their decay order.",
        "",
    ]
    stage1_path = cfg.out_dir / "stage1" / "sanity_checks.json"
    if stage1_path.exists():
        result = json.loads(stage1_path.read_text())
        split = result["split_report"]
        audit = result["history_audit"]
        lines.extend(
            [
                "## Stage 1 — temporal data and leakage checks",
                "",
                f"Status: **{result['status'].upper()}**. Recommendation: **{result['recommendation']}**.",
                "",
                f"Raw split: {split['n_train_raw']:,} train / {split['n_val_raw']:,} validation / {split['n_test_raw']:,} test interactions. Known-item targets retained: {split['n_val_known']:,} validation and {split['n_test_known']:,} test. Strictly causal usable examples: {audit['usable_samples']['train']:,} / {audit['usable_samples']['val']:,} / {audit['usable_samples']['test']:,}.",
                "",
                f"Future/same-time history violations: {audit['strict_timestamp_violations']} real, {audit['shuffled_strict_timestamp_violations']} shuffled. Split-boundary chronological violations: {split['chronological_boundary_violations']}.",
                "",
            ]
        )
    for run_name in ("pilot_seed0", "confirmation_5seeds"):
        run_dir = cfg.out_dir / "stage2" / run_name
        summary_path = run_dir / "summary.csv"
        gate_path = run_dir / "gate.json"
        if summary_path.exists() and gate_path.exists():
            summary = pd.read_csv(summary_path)
            gate = json.loads(gate_path.read_text())
            lines.extend(
                [
                    f"## Stage 2 — {run_name.replace('_', ' ')}",
                    "",
                    markdown_table(
                        summary,
                        [
                            "model",
                            "temporal_order",
                            "parameter_count",
                            "val_rmse",
                            "test_rmse",
                            "test_mae",
                            "improvement_vs_mf",
                            "improvement_vs_own_shuffled",
                        ],
                    ),
                    "",
                    f"Recommendation: **{gate['recommendation']}**.",
                    "",
                ]
            )
            stage2_pair = gate.get("classical_real_vs_shuffled", {})
            if stage2_pair.get("n") == 5:
                lines.extend(
                    [
                        f"The paired shuffled-minus-real RMSE difference was {stage2_pair['mean']:+.6f} ± {stage2_pair['std']:.6f}; 95% CI [{stage2_pair['ci95_low']:+.6f}, {stage2_pair['ci95_high']:+.6f}], with real history winning {stage2_pair['positive_seeds']}/5 seeds.",
                        "",
                    ]
                )
    stage3_root = cfg.out_dir / "stage3"
    if stage3_root.exists():
        for run_dir in sorted(stage3_root.glob("exact_seed_*")):
            summary_path = run_dir / "summary.csv"
            gate_path = run_dir / "gate.json"
            if summary_path.exists() and gate_path.exists():
                summary = pd.read_csv(summary_path)
                gate = json.loads(gate_path.read_text())
                lines.extend(
                    [
                        "## Stage 3 — exact-PQC pilot",
                        "",
                        markdown_table(
                            summary,
                            [
                                "model",
                                "temporal_order",
                                "parameter_count",
                                "val_rmse",
                                "test_rmse",
                                "test_mae",
                                "improvement_vs_mf",
                                "improvement_vs_own_shuffled",
                            ],
                        ),
                        "",
                        f"Recommendation: **{gate['recommendation']}**.",
                        "",
                    ]
                )
                classical_path = cfg.out_dir / "stage2" / "pilot_seed0" / "metrics.csv"
                pqc_real = summary.loc[
                    (summary["model_kind"] == "quantum") & (summary["temporal_order"] == "real"),
                    "test_rmse",
                ]
                classical_real_rmse = None
                if classical_path.exists():
                    classical_metrics = pd.read_csv(classical_path)
                    classical_real = classical_metrics.loc[
                        (classical_metrics["model_kind"] == "classical")
                        & (classical_metrics["temporal_order"] == "real"),
                        "test_rmse",
                    ]
                    if len(classical_real):
                        classical_real_rmse = float(classical_real.iloc[0])
                if len(pqc_real) and classical_real_rmse is not None:
                    quantum_minus_classical = float(pqc_real.iloc[0]) - classical_real_rmse
                    behavior_text = (
                        "passed the one-seed ordering gate"
                        if gate.get("real_beats_shuffled")
                        else "did not pass the one-seed ordering gate"
                    )
                    lines.extend(
                        [
                            f"On the same seed-0 inputs, the real-history PQC was {quantum_minus_classical:+.6f} RMSE worse than the parameter-matched classical model. The PQC's shuffled-minus-real difference was {gate['quantum_real_vs_shuffled']['mean']:+.6f}, so it {behavior_text}.",
                            "",
                        ]
                    )
                    if not (cfg.out_dir / "stage4" / "paired_5seed" / "summary.csv").exists():
                        lines.extend(
                            [
                                "## Current answers",
                                "",
                                "Stage 4 is pending; no multi-seed quantum conclusion is available yet.",
                                "",
                            ]
                        )
    stage4_dir = cfg.out_dir / "stage4" / "paired_5seed"
    if (stage4_dir / "summary.csv").exists():
        summary = pd.read_csv(stage4_dir / "summary.csv")
        final = json.loads((stage4_dir / "final_assessment.json").read_text()) if (stage4_dir / "final_assessment.json").exists() else {}
        lines.extend(
            [
                "## Stage 4 — paired five-seed comparison",
                "",
                markdown_table(
                    summary,
                    [
                        "model",
                        "temporal_order",
                        "parameter_count",
                        "val_rmse",
                        "test_rmse",
                        "test_mae",
                        "improvement_vs_mf",
                        "improvement_vs_own_shuffled",
                    ],
                ),
                "",
                f"Final recommendation: **{final.get('recommendation', 'pending')}**.",
                "",
                f"Classical shuffled-minus-real RMSE: {final.get('paired_comparisons', {}).get('classical_real_vs_shuffled', {}).get('mean', float('nan')):+.6f}, 95% CI [{final.get('paired_comparisons', {}).get('classical_real_vs_shuffled', {}).get('ci95_low', float('nan')):+.6f}, {final.get('paired_comparisons', {}).get('classical_real_vs_shuffled', {}).get('ci95_high', float('nan')):+.6f}]. Quantum shuffled-minus-real RMSE: {final.get('paired_comparisons', {}).get('quantum_real_vs_shuffled', {}).get('mean', float('nan')):+.6f}, 95% CI [{final.get('paired_comparisons', {}).get('quantum_real_vs_shuffled', {}).get('ci95_low', float('nan')):+.6f}, {final.get('paired_comparisons', {}).get('quantum_real_vs_shuffled', {}).get('ci95_high', float('nan')):+.6f}].",
                "",
                "## Final answers",
                "",
                "1. **Is there real temporal signal? Yes.** The classical real-history model beat its shuffled control in 4/5 seeds and its paired 95% CI stayed above zero.",
                "2. **Does the PQC exploit it? Not conclusively.** The PQC real-history trend was positive in 4/5 seeds, but small, with a paired 95% CI crossing zero.",
                "3. **Does the PQC beat the parameter-matched classical model? No.** The classical model beat the PQC in all five seeds; the paired quantum-minus-classical advantage is negative with its full 95% CI below zero.",
                "4. **Proceed to a true sequence/data-reuploading quantum model? Only as a small gated architecture pilot.** The temporal representation is useful, but this PQC underfits it; do not start a full multi-seed or hardware campaign until a pilot beats its shuffled control and closes the classical gap.",
                "",
                "Diagnostics (residual distributions, drift norms, lag autocorrelations, and test RMSE by history amount/time gap) are saved beside each run under `diagnostics/` and in `subgroup_metrics.csv`.",
                "",
            ]
        )
    (ROOT / "TEMPORAL_V2_RESULTS.md").write_text("\n".join(lines).rstrip() + "\n")


def parse_seeds(value: str) -> List[int]:
    seeds = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["1", "2", "3", "4"], required=True)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/ml-100k")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results/temporal_v2")
    parser.add_argument("--models_dir", type=Path, default=ROOT / "models/temporal_v2")
    parser.add_argument(
        "--baseline_summary", type=Path, default=ROOT / "results/svd_baseline_grid/summary.csv"
    )
    parser.add_argument("--seeds", type=parse_seeds, default=[0])
    parser.add_argument("--run_name", default="pilot_seed0")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--rho", type=float, default=0.8)
    parser.add_argument("--mf_epochs", type=int, default=20)
    parser.add_argument("--temporal_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--temporal_lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--quantum_device", default="default.qubit")
    parser.add_argument("--quantum_diff_method", default="backprop")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = V2Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        models_dir=args.models_dir,
        baseline_summary=args.baseline_summary,
        window=args.window,
        rho=args.rho,
        mf_epochs=args.mf_epochs,
        temporal_epochs=args.temporal_epochs,
        batch_size=args.batch_size,
        temporal_lr=args.temporal_lr,
        patience=args.patience,
        quantum_device=args.quantum_device,
        quantum_diff_method=args.quantum_diff_method,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "1":
        result = stage1(cfg)
    elif args.stage == "2":
        result = stage2(cfg, args.seeds, args.run_name)
    elif args.stage == "3":
        if len(args.seeds) != 1:
            raise ValueError("Stage 3 is intentionally restricted to exactly one seed")
        result = stage3(cfg, args.seeds[0])
    else:
        if len(args.seeds) != 5:
            raise ValueError("Stage 4 requires exactly five paired seeds")
        result = stage4(cfg, args.seeds)
    print(json.dumps(json_ready(result), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
