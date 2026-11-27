#!/usr/bin/env python3
"""Classical T1 temporal residual-prior experiment.

This module is the reusable implementation behind ``notebooks/T1_temporal_prior.ipynb``.
It deliberately contains no quantum model.  It reuses the corrected static-v1
four-way split, NumPy MF implementation, checkpoint selection, item features,
and KL/MMD prior loss from the repository's script pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qiml_prior_experiments import (
    ExperimentConfig,
    MatrixFactorization,
    PriorSpec,
    normalize_probs,
    ranking_metrics,
    rating_metrics,
    robust_quantile_bins,
    train_model,
)
from svd_prior_search import (
    build_user_itemtype_prior,
    compute_item_clusters,
    compute_user_clusters,
    load_context,
    split_fingerprint,
)


DEFAULT_SELECTION_MANIFEST = ROOT / (
    "results/static_v1_corrected/svd_prior_search_common_reference/"
    "best_config/selected/selection_manifest.json"
)
DEFAULT_STATIC_PRIOR = ROOT / (
    "results/static_v1_corrected/svd_prior_search_common_reference/"
    "best_config/selected/priors/cond_user_itemtype.npz"
)
DEFAULT_STATIC_SUMMARY = ROOT / "results/static_v1_corrected/qiml_qprior_confirmation/summary.csv"
DEFAULT_TEMPORAL_V2_SUMMARY = ROOT / "results/temporal_v2/stage4/paired_5seed/summary.csv"
PARTITIONS = ("train", "checkpoint_val", "selection_val", "confirmation")
METHODS = (
    "mf_baseline",
    "static_empirical_prior",
    "state_agnostic_prior",
    "real_temporal_prior",
    "shuffled_history_prior",
    "shuffled_mapping_prior",
    "uniform_prior",
    "random_prior",
)


@dataclass(frozen=True)
class T1Config:
    data_dir: Path = ROOT / "data/ml-100k"
    out_dir: Path = ROOT / "results/temporal_prior_t1"
    selection_manifest: Path = DEFAULT_SELECTION_MANIFEST
    static_prior_path: Path = DEFAULT_STATIC_PRIOR
    static_summary_path: Path = DEFAULT_STATIC_SUMMARY
    temporal_v2_summary_path: Path = DEFAULT_TEMPORAL_V2_SUMMARY
    seeds: Tuple[int, ...] = tuple(range(10))
    selection_seeds: Tuple[int, ...] = (0, 1, 2)
    representation_seed: int = 0
    shuffle_seed: int = 991
    cluster_seed: int = 42
    bootstrap_seed: int = 731
    epochs: int = 20
    batch_size: int = 1024
    factors: int = 20
    lr: float = 0.01
    l2: float = 1e-4
    window: int = 10
    rho: float = 0.8
    pca_components: int = 8
    state_clusters: int = 8
    item_clusters: int = 8
    residual_bins: int = 8
    smoothing_grid: Tuple[float, ...] = (0.5, 1.0)
    backoff_grid: Tuple[int, ...] = (5, 10)
    lambda_pairs: Tuple[Tuple[float, float], ...] = ((0.01, 0.05), (0.03, 0.1))
    soft_tau: float = 0.15
    top_k: int = 10
    bootstrap_reps: int = 20_000
    compute_ranking: bool = True
    smoke: bool = False

    def json_dict(self) -> Dict[str, Any]:
        return _json_ready(asdict(self))


@dataclass
class PreparedT1:
    cfg: T1Config
    manifest: Dict[str, Any]
    ctx: Any
    events: pd.DataFrame
    frames: Dict[str, pd.DataFrame]
    split_integrity: Dict[str, Any]


@dataclass
class T1Artifacts:
    prepared: PreparedT1
    reference_mf: MatrixFactorization
    reference_history: pd.DataFrame
    events: pd.DataFrame
    frames: Dict[str, pd.DataFrame]
    residual_edges: np.ndarray
    residual_centers: np.ndarray
    real_counts: np.ndarray
    shuffled_counts: np.ndarray
    item_counts: np.ndarray
    global_counts: np.ndarray
    static_prior: PriorSpec
    audits: Dict[str, Any]
    artifact_paths: Dict[str, str]


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [_json_ready(x) for x in value]
    if isinstance(value, list):
        return [_json_ready(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(dict(value)), indent=2, sort_keys=True) + "\n")


def array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        digest.update(str(data.shape).encode())
        digest.update(str(data.dtype).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def dataframe_method_frames(
    artifacts: T1Artifacts, method: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = [artifacts.frames[name].copy() for name in PARTITIONS]
    if method != "static_empirical_prior":
        for frame in frames:
            frame["bu_stat"] = frame["t1_reference_user_bias"]
            frame["bi_stat"] = frame["t1_reference_item_bias"]
    return tuple(frames)  # type: ignore[return-value]


def make_cfg(smoke: bool = False, out_dir: Optional[Path] = None) -> T1Config:
    if smoke:
        return T1Config(
            out_dir=out_dir or ROOT / "results/temporal_prior_t1_smoke",
            seeds=(0,),
            selection_seeds=(0,),
            epochs=2,
            smoothing_grid=(1.0,),
            backoff_grid=(5,),
            lambda_pairs=((0.01, 0.05),),
            bootstrap_reps=1_000,
            compute_ranking=False,
            smoke=True,
        )
    return T1Config(out_dir=out_dir or ROOT / "results/temporal_prior_t1")


def _experiment_cfg(cfg: T1Config, lambda_kl: float, lambda_mmd: float) -> ExperimentConfig:
    return ExperimentConfig(
        data_dir=cfg.data_dir,
        out_dir=cfg.out_dir,
        seeds=list(cfg.seeds),
        epochs=cfg.epochs,
        factors=cfg.factors,
        batch_size=cfg.batch_size,
        lr=cfg.lr,
        l2=cfg.l2,
        lambda_kl=lambda_kl,
        lambda_mmd=lambda_mmd,
        lambda_peak=0.0,
        soft_tau=cfg.soft_tau,
        residual_bins=cfg.residual_bins,
        dot_bins=32,
        user_clusters=cfg.state_clusters,
        item_clusters=cfg.item_clusters,
        top_k=cfg.top_k,
        max_candidates=None,
        include_oracle=False,
    )


def prepare_experiment(cfg: T1Config) -> PreparedT1:
    """Load the corrected split and verify it against the frozen manifest."""

    if not cfg.selection_manifest.exists():
        raise FileNotFoundError(cfg.selection_manifest)
    manifest = json.loads(cfg.selection_manifest.read_text())
    expected_settings = {
        "factors": cfg.factors,
        "lr": cfg.lr,
        "l2": cfg.l2,
        "epochs": cfg.epochs if not cfg.smoke else manifest["epochs"],
    }
    for key, actual in expected_settings.items():
        if key == "epochs" and cfg.smoke:
            continue
        if not math.isclose(float(manifest[key]), float(actual), rel_tol=0, abs_tol=1e-12):
            raise AssertionError(f"T1 {key}={actual} differs from corrected static-v1 {manifest[key]}")

    ctx = load_context(_experiment_cfg(cfg, 0.0, 0.0))
    observed_counts = {
        "train": len(ctx.train),
        "checkpoint_val": len(ctx.checkpoint_val),
        "selection_val": len(ctx.selection_val),
        "confirmation": len(ctx.confirmation),
    }
    observed_fingerprints = {
        name: split_fingerprint(getattr(ctx, name)) for name in PARTITIONS
    }
    expected_counts = {name: int(manifest[f"n_{name}"]) for name in PARTITIONS}
    expected_fingerprints = manifest["split_fingerprints"]
    assert observed_counts == expected_counts, (observed_counts, expected_counts)
    assert observed_fingerprints == expected_fingerprints, (
        observed_fingerprints,
        expected_fingerprints,
    )

    # Recreate one event stream from the already-verified four partitions.
    event_frames = []
    for rank, name in enumerate(PARTITIONS):
        frame = getattr(ctx, name).copy()
        frame["partition"] = name
        frame["partition_rank"] = rank
        # Preserve the exact corrected-static row order for downstream MF
        # minibatches.  The combined event stream is separately sorted only
        # for causal history construction.
        frame["partition_row"] = np.arange(len(frame), dtype=np.int64)
        event_frames.append(frame)
    events = pd.concat(event_frames, ignore_index=True)
    events = events.sort_values(
        ["user_id", "timestamp", "partition_rank", "item_id", "rating"], kind="stable"
    ).reset_index(drop=True)
    events["event_id"] = np.arange(len(events), dtype=np.int64)
    frames = {
        name: events.loc[events["partition"] == name]
        .sort_values("partition_row", kind="stable")
        .copy()
        .reset_index(drop=True)
        for name in PARTITIONS
    }
    split_integrity = {
        "protocol": "corrected static-v1 four-way per-user chronological split",
        "counts": observed_counts,
        "expected_counts": expected_counts,
        "fingerprints": observed_fingerprints,
        "expected_fingerprints": expected_fingerprints,
        "counts_match": observed_counts == expected_counts,
        "fingerprints_match": observed_fingerprints == expected_fingerprints,
        "confirmation_used_for_selection": False,
        "sequential_history_policy": (
            "strict timestamp prefix; after a timestamp block is evaluated, its observed events "
            "are available to later events, including across checkpoint/selection/confirmation boundaries"
        ),
    }
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(cfg.out_dir / "config.json", cfg.json_dict())
    write_json(cfg.out_dir / "split_integrity.json", split_integrity)
    return PreparedT1(cfg, manifest, ctx, events, frames, split_integrity)


def _save_mf(path: Path, model: MatrixFactorization, history: pd.DataFrame, manifest: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        user_factors=model.user_factors,
        item_factors=model.item_factors,
        user_bias=model.user_bias,
        item_bias=model.item_bias,
        mu=np.array(model.mu),
        history_json=np.array(history.to_json(orient="records")),
        manifest=np.array(json.dumps(_json_ready(manifest), sort_keys=True)),
    )


def _load_mf(path: Path, n_users: int, n_items: int, factors: int, seed: int):
    saved = np.load(path, allow_pickle=False)
    model = MatrixFactorization(n_users, n_items, factors, float(saved["mu"]), seed)
    model.user_factors = saved["user_factors"].copy()
    model.item_factors = saved["item_factors"].copy()
    model.user_bias = saved["user_bias"].copy()
    model.item_bias = saved["item_bias"].copy()
    history = pd.DataFrame(json.loads(str(saved["history_json"].item())))
    manifest = json.loads(str(saved["manifest"].item()))
    return model, history, manifest


def load_or_train_reference_mf(prepared: PreparedT1):
    """Fit the representation MF on train, choosing its epoch on checkpoint-val."""

    cfg = prepared.cfg
    path = cfg.out_dir / "artifacts/mf_reference_seed_0.npz"
    expected = {
        "seed": cfg.representation_seed,
        "factors": cfg.factors,
        "lr": cfg.lr,
        "l2": cfg.l2,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "train_fingerprint": prepared.split_integrity["fingerprints"]["train"],
        "checkpoint_fingerprint": prepared.split_integrity["fingerprints"]["checkpoint_val"],
        "checkpoint_policy": "minimum checkpoint-validation RMSE, restored after training",
    }
    if path.exists():
        model, history, saved_manifest = _load_mf(
            path,
            len(prepared.ctx.user_to_idx),
            len(prepared.ctx.item_to_idx),
            cfg.factors,
            cfg.representation_seed,
        )
        if saved_manifest != expected:
            raise RuntimeError(f"Incompatible reference MF cache: {path}")
        return model, history, path

    mf_cfg = _experiment_cfg(cfg, 0.0, 0.0)
    model = MatrixFactorization(
        len(prepared.ctx.user_to_idx),
        len(prepared.ctx.item_to_idx),
        cfg.factors,
        prepared.ctx.mu,
        cfg.representation_seed,
    )
    model, history = train_model(
        model,
        prepared.ctx.train,
        prepared.ctx.checkpoint_val,
        mf_cfg,
        prior=None,
        seed=cfg.representation_seed,
    )
    assert history["selected"].sum() == 1
    _save_mf(path, model, history, expected)
    history.to_csv(cfg.out_dir / "artifacts/mf_reference_history.csv", index=False)
    return model, history, path


def _build_history_vectors(
    events: pd.DataFrame,
    item_factors: np.ndarray,
    window: int,
    rho: float,
    order: str,
    shuffle_seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build strict-prefix residual-weighted item-factor sums.

    ``order='shuffled'`` follows temporal-v2: deterministically permute only
    the available causal prefix, then take the final ``window`` positions.
    No target, same-time event, or future event can enter either history.
    """

    if order not in {"real", "shuffled"}:
        raise ValueError(order)
    n, factors = len(events), item_factors.shape[1]
    vectors = np.zeros((n, factors), dtype=np.float64)
    used = np.zeros(n, dtype=np.int64)
    available = np.zeros(n, dtype=np.int64)
    max_history_timestamp = np.full(n, -1, dtype=np.int64)
    changed = 0
    strict_violations = 0
    self_inclusions = 0

    for user_id, user_df in events.groupby("user_id", sort=False):
        user_df = user_df.reset_index(drop=True)
        rng = np.random.default_rng(np.random.SeedSequence([shuffle_seed, int(user_id), 991]))
        priorities = rng.permutation(len(user_df))
        eligible: List[int] = []
        for _, timestamp_df in user_df.groupby("timestamp", sort=False):
            group_positions = timestamp_df.index.to_numpy(np.int64)
            for pos in group_positions:
                row = user_df.iloc[int(pos)]
                event_id = int(row["event_id"])
                if order == "real":
                    ordered = eligible
                else:
                    ordered = sorted(eligible, key=lambda idx: int(priorities[idx]))
                selected = ordered[-window:]
                if order == "shuffled":
                    changed += int(selected != eligible[-window:])
                recent_first = selected[::-1]
                available[event_id] = len(eligible)
                used[event_id] = len(recent_first)
                if recent_first:
                    hist = user_df.iloc[recent_first]
                    target_ts = int(row["timestamp"])
                    hist_ts = hist["timestamp"].to_numpy(np.int64)
                    strict_violations += int(np.sum(hist_ts >= target_ts))
                    self_inclusions += int(int(pos) in recent_first)
                    max_history_timestamp[event_id] = int(hist_ts.max())
                    q = item_factors[hist["item_idx"].to_numpy(np.int64)]
                    residual = hist["t1_reference_residual"].to_numpy(np.float64)
                    weights = rho ** np.arange(len(recent_first), dtype=np.float64)
                    vectors[event_id] = np.sum(weights[:, None] * residual[:, None] * q, axis=0)
            # Same-timestamp targets become eligible only after the whole block.
            eligible.extend(int(pos) for pos in group_positions)

    assert strict_violations == 0
    assert self_inclusions == 0
    assert int(used.max()) <= window
    audit = {
        "order": order,
        "events": n,
        "strict_timestamp_violations": strict_violations,
        "target_in_history": self_inclusions,
        "max_history_used": int(used.max()),
        "events_with_no_history": int(np.sum(used == 0)),
        "events_with_short_history": int(np.sum((used > 0) & (used < window))),
        "events_with_full_history": int(np.sum(used == window)),
        "shuffled_histories_changed": int(changed),
        "history_available": available,
        "history_used": used,
        "max_history_timestamp": max_history_timestamp,
    }
    return vectors, audit


def _fit_states(
    vectors: np.ndarray,
    train_mask: np.ndarray,
    pca_components: int,
    state_clusters: int,
    seed: int,
    artifact_prefix: Path,
    order: str,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    train_vectors = vectors[train_mask]
    scaler = StandardScaler().fit(train_vectors)
    pca = PCA(n_components=pca_components, svd_solver="full").fit(
        scaler.transform(train_vectors)
    )
    x = pca.transform(scaler.transform(vectors))
    kmeans = KMeans(n_clusters=state_clusters, random_state=seed, n_init=10).fit(x[train_mask])
    labels = kmeans.predict(x).astype(np.int64)
    assert labels.min() >= 0 and labels.max() < state_clusters
    artifact_prefix.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, artifact_prefix.with_name(artifact_prefix.name + "_scaler.joblib"))
    joblib.dump(pca, artifact_prefix.with_name(artifact_prefix.name + "_pca.joblib"))
    joblib.dump(kmeans, artifact_prefix.with_name(artifact_prefix.name + "_kmeans.joblib"))
    metadata = {
        "order": order,
        "scaler_fit_partition": "train",
        "pca_fit_partition": "train",
        "kmeans_fit_partition": "train",
        "fit_sample_count": int(train_mask.sum()),
        "pca_components": pca_components,
        "state_clusters": state_clusters,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "train_vector_hash": array_hash(train_vectors),
        "train_event_mask_hash": array_hash(np.flatnonzero(train_mask)),
    }
    assert {metadata[k] for k in ("scaler_fit_partition", "pca_fit_partition", "kmeans_fit_partition")} == {"train"}
    return x, labels, metadata


def _count_prior(
    events: pd.DataFrame,
    state_col: str,
    item_col: str,
    bin_col: str,
    n_states: int,
    n_items: int,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train = events.loc[events["partition"] == "train"]
    counts = np.zeros((n_states * n_items, n_bins), dtype=np.int64)
    item_counts = np.zeros((n_items, n_bins), dtype=np.int64)
    global_counts = np.zeros(n_bins, dtype=np.int64)
    s = train[state_col].to_numpy(np.int64)
    i = train[item_col].to_numpy(np.int64)
    b = train[bin_col].to_numpy(np.int64)
    np.add.at(counts, (s * n_items + i, b), 1)
    np.add.at(item_counts, (i, b), 1)
    np.add.at(global_counts, b, 1)
    return counts, item_counts, global_counts


def _probabilities_with_backoff(
    context_counts: np.ndarray,
    item_counts: np.ndarray,
    global_counts: np.ndarray,
    alpha: float,
    threshold: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_contexts, n_bins = context_counts.shape
    n_items = item_counts.shape[0]
    context_support = context_counts.sum(axis=1)
    item_support = item_counts.sum(axis=1)
    global_probs = normalize_probs(global_counts.astype(float) + alpha)
    item_probs = normalize_probs(item_counts.astype(float) + alpha)
    probs = normalize_probs(context_counts.astype(float) + alpha)
    levels = np.full(n_contexts, "context", dtype="U12")
    for context in range(n_contexts):
        if context_support[context] >= threshold:
            continue
        item = context % n_items
        if item_support[item] >= threshold:
            probs[context] = item_probs[item]
            levels[context] = "item"
        else:
            probs[context] = global_probs
            levels[context] = "global"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    return probs, levels


def make_temporal_priors(
    artifacts: T1Artifacts, alpha: float, threshold: int
) -> Dict[str, PriorSpec]:
    cfg = artifacts.prepared.cfg
    real_probs, _ = _probabilities_with_backoff(
        artifacts.real_counts, artifacts.item_counts, artifacts.global_counts, alpha, threshold
    )
    shuffled_probs, _ = _probabilities_with_backoff(
        artifacts.shuffled_counts, artifacts.item_counts, artifacts.global_counts, alpha, threshold
    )
    # State-agnostic P(B|C_i), repeated over S so it can use the same event contexts.
    item_probs = normalize_probs(artifacts.item_counts.astype(float) + alpha)
    global_probs = normalize_probs(artifacts.global_counts.astype(float) + alpha)
    for item in range(cfg.item_clusters):
        if artifacts.item_counts[item].sum() < threshold:
            item_probs[item] = global_probs
    state_agnostic = np.vstack(
        [item_probs[item] for _state in range(cfg.state_clusters) for item in range(cfg.item_clusters)]
    )
    priors = {
        "state_agnostic_prior": PriorSpec(
            "t1_state_agnostic", "residual", artifacts.residual_centers,
            state_agnostic, "sample", ["item_cluster"],
            "P(B_t | C_i), train-only backoff prior", "t1_real_group_idx",
        ),
        "real_temporal_prior": PriorSpec(
            "t1_real_temporal", "residual", artifacts.residual_centers,
            real_probs, "sample", ["state_cluster", "item_cluster"],
            "P(B_t | S_{t-1}, C_i), genuine strict history", "t1_real_group_idx",
        ),
        "shuffled_history_prior": PriorSpec(
            "t1_shuffled_history", "residual", artifacts.residual_centers,
            shuffled_probs, "sample", ["shuffled_state_cluster", "item_cluster"],
            "Train-only prior after causal-prefix history shuffle and refit", "t1_shuffled_group_idx",
        ),
    }
    for prior in priors.values():
        assert np.allclose(prior.probs.sum(axis=1), 1.0, atol=1e-12)
    return priors


def _context_support_rows(
    artifacts: T1Artifacts, alpha: float, threshold: int
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    cfg = artifacts.prepared.cfg
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    for name, counts in (
        ("real_temporal_prior", artifacts.real_counts),
        ("shuffled_history_prior", artifacts.shuffled_counts),
    ):
        probs, levels = _probabilities_with_backoff(
            counts, artifacts.item_counts, artifacts.global_counts, alpha, threshold
        )
        support = counts.sum(axis=1)
        entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
        for context in range(len(support)):
            rows.append(
                {
                    "prior": name,
                    "context": context,
                    "state_cluster": context // cfg.item_clusters,
                    "item_cluster": context % cfg.item_clusters,
                    "support": int(support[context]),
                    "empty": bool(support[context] == 0),
                    "low_count": bool(support[context] < threshold),
                    "backoff_level": str(levels[context]),
                    "entropy": float(entropy[context]),
                    "row_sum": float(probs[context].sum()),
                }
            )
        summary[name] = {
            "contexts": len(support),
            "empty_context_pct": float(100 * np.mean(support == 0)),
            "low_count_context_pct": float(100 * np.mean(support < threshold)),
            "min_support": int(support.min()),
            "median_support": float(np.median(support)),
            "max_support": int(support.max()),
            "mean_prior_entropy": float(entropy.mean()),
            "max_row_normalization_error": float(np.max(np.abs(probs.sum(axis=1) - 1.0))),
        }
    return pd.DataFrame(rows), summary


def prepare_priors(prepared: PreparedT1) -> T1Artifacts:
    cfg = prepared.cfg
    reference_mf, reference_history, reference_path = load_or_train_reference_mf(prepared)
    events = prepared.events.copy()
    events["t1_reference_user_bias"] = reference_mf.user_bias[
        events["user_idx"].to_numpy(np.int64)
    ]
    events["t1_reference_item_bias"] = reference_mf.item_bias[
        events["item_idx"].to_numpy(np.int64)
    ]
    events["t1_reference_residual"] = (
        events["rating"].to_numpy(float)
        - reference_mf.mu
        - events["t1_reference_user_bias"].to_numpy(float)
        - events["t1_reference_item_bias"].to_numpy(float)
    )

    real_vectors, real_audit = _build_history_vectors(
        events, reference_mf.item_factors, cfg.window, cfg.rho, "real", cfg.shuffle_seed
    )
    shuffled_vectors, shuffled_audit = _build_history_vectors(
        events, reference_mf.item_factors, cfg.window, cfg.rho, "shuffled", cfg.shuffle_seed
    )
    assert shuffled_audit["shuffled_histories_changed"] > 0
    # Determinism assertion on a nontrivial user subset.
    sample_users = events["user_id"].drop_duplicates().head(8)
    sample_events = events.loc[events["user_id"].isin(sample_users)].copy().reset_index(drop=True)
    sample_events["event_id"] = np.arange(len(sample_events), dtype=np.int64)
    first, _ = _build_history_vectors(
        sample_events, reference_mf.item_factors, cfg.window, cfg.rho, "shuffled", cfg.shuffle_seed
    )
    second, _ = _build_history_vectors(
        sample_events, reference_mf.item_factors, cfg.window, cfg.rho, "shuffled", cfg.shuffle_seed
    )
    assert array_hash(first) == array_hash(second)

    train_mask = events["partition"].eq("train").to_numpy()
    real_x, real_labels, real_meta = _fit_states(
        real_vectors, train_mask, cfg.pca_components, cfg.state_clusters, cfg.cluster_seed,
        cfg.out_dir / "artifacts/real_history", "real",
    )
    shuffled_x, shuffled_labels, shuffled_meta = _fit_states(
        shuffled_vectors, train_mask, cfg.pca_components, cfg.state_clusters, cfg.cluster_seed,
        cfg.out_dir / "artifacts/shuffled_history", "shuffled",
    )
    events["t1_real_state"] = real_labels
    events["t1_shuffled_state"] = shuffled_labels

    item_map = compute_item_clusters(prepared.ctx, cfg.item_clusters, seed=cfg.cluster_seed)
    events["t1_item_cluster"] = events["item_id"].map(item_map).astype(np.int64)
    events["t1_real_group_idx"] = (
        events["t1_real_state"] * cfg.item_clusters + events["t1_item_cluster"]
    ).astype(np.int64)
    events["t1_shuffled_group_idx"] = (
        events["t1_shuffled_state"] * cfg.item_clusters + events["t1_item_cluster"]
    ).astype(np.int64)

    train_residual = events.loc[train_mask, "t1_reference_residual"].to_numpy(float)
    residual_edges, residual_centers = robust_quantile_bins(train_residual, cfg.residual_bins)
    assert len(residual_centers) == cfg.residual_bins
    events["t1_residual_bin"] = np.clip(
        np.searchsorted(residual_edges[1:-1], events["t1_reference_residual"].to_numpy(float), side="right"),
        0,
        cfg.residual_bins - 1,
    ).astype(np.int64)

    real_counts, item_counts, global_counts = _count_prior(
        events, "t1_real_state", "t1_item_cluster", "t1_residual_bin",
        cfg.state_clusters, cfg.item_clusters, cfg.residual_bins,
    )
    shuffled_counts, shuffled_item_counts, shuffled_global_counts = _count_prior(
        events, "t1_shuffled_state", "t1_item_cluster", "t1_residual_bin",
        cfg.state_clusters, cfg.item_clusters, cfg.residual_bins,
    )
    assert np.array_equal(item_counts, shuffled_item_counts)
    assert np.array_equal(global_counts, shuffled_global_counts)
    assert int(real_counts.sum()) == int(train_mask.sum())

    # Rebuild only the static group mapping, then load its frozen selected probabilities.
    user_map = compute_user_clusters(prepared.ctx, 16, seed=42)
    static_item_map = compute_item_clusters(prepared.ctx, 16, seed=42)
    build_user_itemtype_prior(
        prepared.ctx, user_map, static_item_map, 16, 16, "t1_static_reference"
    )
    static_npz = np.load(cfg.static_prior_path, allow_pickle=False)
    static_prior = PriorSpec(
        "static_empirical_reference",
        str(static_npz["value_kind"].item()),
        static_npz["centers"],
        static_npz["probs"],
        str(static_npz["mode"].item()),
        ["user_cluster", "item_cluster"],
        "Corrected static-v1 frozen empirical prior",
        "t1_static_reference_group_idx",
    )
    assert np.allclose(static_prior.probs.sum(axis=1), 1.0, atol=1e-12)

    static_group_lookup: Dict[Tuple[int, int, int, int], int] = {}
    for name in PARTITIONS:
        frame = getattr(prepared.ctx, name)
        for row in frame.itertuples(index=False):
            key = (int(row.user_id), int(row.item_id), int(row.rating), int(row.timestamp))
            static_group_lookup[key] = int(getattr(row, "t1_static_reference_group_idx"))
    events["t1_static_reference_group_idx"] = [
        static_group_lookup[(int(r.user_id), int(r.item_id), int(r.rating), int(r.timestamp))]
        for r in events.itertuples(index=False)
    ]

    frames = {
        name: events.loc[events["partition"] == name]
        .sort_values("partition_row", kind="stable")
        .copy()
        .reset_index(drop=True)
        for name in PARTITIONS
    }
    artifacts_dir = cfg.out_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifacts_dir / "event_level_temporal_features.npz",
        event_id=events["event_id"].to_numpy(np.int64),
        partition=events["partition"].to_numpy(str),
        real_history=real_vectors,
        shuffled_history=shuffled_vectors,
        real_pca=real_x,
        shuffled_pca=shuffled_x,
        real_state=real_labels,
        shuffled_state=shuffled_labels,
        history_used=real_audit["history_used"],
        history_available=real_audit["history_available"],
        max_history_timestamp=real_audit["max_history_timestamp"],
    )
    np.savez_compressed(
        artifacts_dir / "prior_tensors.npz",
        residual_edges=residual_edges,
        residual_centers=residual_centers,
        real_counts=real_counts,
        shuffled_counts=shuffled_counts,
        item_counts=item_counts,
        global_counts=global_counts,
    )
    write_json(artifacts_dir / "item_clusters.json", {str(k): int(v) for k, v in item_map.items()})
    audits = {
        "history_real": {k: v for k, v in real_audit.items() if not isinstance(v, np.ndarray)},
        "history_shuffled": {k: v for k, v in shuffled_audit.items() if not isinstance(v, np.ndarray)},
        "real_preprocessing": real_meta,
        "shuffled_preprocessing": shuffled_meta,
        "residual_bins_fit_partition": "train",
        "residual_bin_fit_count": int(train_mask.sum()),
        "residual_bin_train_hash": array_hash(train_residual),
        "deterministic_shuffled_fixed_seed": True,
        "empty_history_policy": "include the target with the all-zero history vector (empty sum)",
        "short_history_policy": "use every strict-prefix event available, up to L",
        "decay": "positional alpha(lag)=rho**(lag-1), newest event has weight 1; weighted sum, not average",
    }
    write_json(artifacts_dir / "construction_audit.json", audits)
    artifact_paths = {
        "reference_mf": str(reference_path),
        "event_features": str(artifacts_dir / "event_level_temporal_features.npz"),
        "prior_tensors": str(artifacts_dir / "prior_tensors.npz"),
        "real_pca": str(artifacts_dir / "real_history_pca.joblib"),
        "real_kmeans": str(artifacts_dir / "real_history_kmeans.joblib"),
        "shuffled_pca": str(artifacts_dir / "shuffled_history_pca.joblib"),
        "shuffled_kmeans": str(artifacts_dir / "shuffled_history_kmeans.joblib"),
    }
    return T1Artifacts(
        prepared, reference_mf, reference_history, events, frames,
        residual_edges, residual_centers, real_counts, shuffled_counts,
        item_counts, global_counts, static_prior, audits, artifact_paths,
    )


def _variant_priors(
    artifacts: T1Artifacts, alpha: float, threshold: int, seed: int
) -> Dict[str, Optional[PriorSpec]]:
    base = make_temporal_priors(artifacts, alpha, threshold)
    real = base["real_temporal_prior"]
    return {
        "mf_baseline": None,
        "static_empirical_prior": artifacts.static_prior,
        "state_agnostic_prior": base["state_agnostic_prior"],
        "real_temporal_prior": real,
        "shuffled_history_prior": base["shuffled_history_prior"],
        "shuffled_mapping_prior": real.shuffled(np.random.default_rng(seed + 1001)),
        "uniform_prior": real.uniform(),
        "random_prior": real.random(np.random.default_rng(seed + 2002)),
    }


def _save_checkpoint(path: Path, model: MatrixFactorization, extra: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        user_factors=model.user_factors,
        item_factors=model.item_factors,
        user_bias=model.user_bias,
        item_bias=model.item_bias,
        mu=np.array(model.mu),
        metadata=np.array(json.dumps(_json_ready(dict(extra)), sort_keys=True)),
    )


def _train_and_score(
    artifacts: T1Artifacts,
    method: str,
    prior: Optional[PriorSpec],
    seed: int,
    exp_cfg: ExperimentConfig,
    evaluation_partition: str,
    checkpoint_path: Optional[Path] = None,
    include_ranking: bool = False,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    train, checkpoint, selection, confirmation = dataframe_method_frames(artifacts, method)
    evaluation = selection if evaluation_partition == "selection_val" else confirmation
    initial = MatrixFactorization(
        len(artifacts.prepared.ctx.user_to_idx),
        len(artifacts.prepared.ctx.item_to_idx),
        exp_cfg.factors,
        artifacts.prepared.ctx.mu,
        seed,
    )
    model, history = train_model(
        initial, train, checkpoint, exp_cfg, prior=prior, seed=seed
    )
    metrics = rating_metrics(model, evaluation)
    row: Dict[str, Any] = {
        "seed": seed,
        "method": method,
        "evaluation_partition": evaluation_partition,
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "clipped_rmse": metrics["clipped_rmse"],
        "clipped_mae": metrics["clipped_mae"],
        "best_epoch": int(history.loc[history["selected"], "epoch"].iloc[0]),
        "checkpoint_val_rmse": float(history.loc[history["selected"], "val_rmse"].iloc[0]),
    }
    if include_ranking:
        rank = ranking_metrics(
            model, train, evaluation, len(artifacts.prepared.ctx.item_to_idx), exp_cfg.top_k
        )
        row.update(rank)
    if checkpoint_path is not None:
        _save_checkpoint(checkpoint_path, model, row)
    return row, history


def run_selection(artifacts: T1Artifacts) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Tune only on selection validation; checkpoint validation selects epochs."""

    cfg = artifacts.prepared.cfg
    selection_path = cfg.out_dir / "selection_results.csv"
    manifest_path = cfg.out_dir / "selection_manifest.json"
    if selection_path.exists() and manifest_path.exists():
        return pd.read_csv(selection_path), json.loads(manifest_path.read_text())

    rows: List[Dict[str, Any]] = []
    # Baseline is independent of all selected prior hyperparameters.
    baseline_by_seed: Dict[int, float] = {}
    for seed in cfg.selection_seeds:
        exp_cfg = _experiment_cfg(cfg, 0.0, 0.0)
        row, _ = _train_and_score(
            artifacts, "mf_baseline", None, seed, exp_cfg, "selection_val"
        )
        baseline_by_seed[seed] = row["rmse"]

    candidates: List[Dict[str, Any]] = []
    for alpha, threshold, (lambda_kl, lambda_mmd) in itertools.product(
        cfg.smoothing_grid, cfg.backoff_grid, cfg.lambda_pairs
    ):
        priors = make_temporal_priors(artifacts, alpha, threshold)
        exp_cfg = _experiment_cfg(cfg, lambda_kl, lambda_mmd)
        seed_rows = []
        for seed in cfg.selection_seeds:
            row, _ = _train_and_score(
                artifacts,
                "real_temporal_prior",
                priors["real_temporal_prior"],
                seed,
                exp_cfg,
                "selection_val",
            )
            row["rmse_gain_vs_mf"] = baseline_by_seed[seed] - row["rmse"]
            seed_rows.append(row)
        frame = pd.DataFrame(seed_rows)
        candidate = {
            "phase": "hyperparameter_search",
            "method": "real_temporal_prior",
            "smoothing_alpha": alpha,
            "backoff_threshold": threshold,
            "lambda_kl": lambda_kl,
            "lambda_mmd": lambda_mmd,
            "soft_tau": cfg.soft_tau,
            "seeds": len(seed_rows),
            "mean_selection_rmse": float(frame["rmse"].mean()),
            "std_selection_rmse": float(frame["rmse"].std(ddof=1)) if len(frame) > 1 else 0.0,
            "mean_rmse_gain_vs_mf": float(frame["rmse_gain_vs_mf"].mean()),
            "mean_selection_mae": float(frame["mae"].mean()),
            "mean_best_epoch": float(frame["best_epoch"].mean()),
        }
        candidates.append(candidate)

    ordered = sorted(
        candidates,
        key=lambda row: (row["mean_selection_rmse"], -row["mean_rmse_gain_vs_mf"]),
    )
    selected = dict(ordered[0])
    for row in candidates:
        row["selected"] = bool(row is ordered[0])
    rows.extend(candidates)

    # A validation-only method/control screen for the frozen hyperparameters.
    alpha = float(selected["smoothing_alpha"])
    threshold = int(selected["backoff_threshold"])
    lambda_kl = float(selected["lambda_kl"])
    lambda_mmd = float(selected["lambda_mmd"])
    exp_cfg = _experiment_cfg(cfg, lambda_kl, lambda_mmd)
    screen_seed_rows: List[Dict[str, Any]] = []
    for seed in cfg.selection_seeds:
        priors = _variant_priors(artifacts, alpha, threshold, seed)
        for method in METHODS:
            if method == "mf_baseline":
                screen_seed_rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "rmse": baseline_by_seed[seed],
                        "mae": np.nan,
                    }
                )
                continue
            row, _ = _train_and_score(
                artifacts, method, priors[method], seed, exp_cfg, "selection_val"
            )
            screen_seed_rows.append(row)
    screen_frame = pd.DataFrame(screen_seed_rows)
    base = screen_frame.loc[screen_frame["method"] == "mf_baseline", ["seed", "rmse"]].rename(
        columns={"rmse": "baseline_rmse"}
    )
    for method, group in screen_frame.groupby("method", sort=False):
        merged = group.merge(base, on="seed", how="left")
        rows.append(
            {
                "phase": "selected_method_screen",
                "method": method,
                "smoothing_alpha": alpha,
                "backoff_threshold": threshold,
                "lambda_kl": lambda_kl,
                "lambda_mmd": lambda_mmd,
                "soft_tau": cfg.soft_tau,
                "seeds": len(merged),
                "mean_selection_rmse": float(merged["rmse"].mean()),
                "std_selection_rmse": float(merged["rmse"].std(ddof=1)) if len(merged) > 1 else 0.0,
                "mean_rmse_gain_vs_mf": float((merged["baseline_rmse"] - merged["rmse"]).mean()),
                "mean_selection_mae": float(merged["mae"].mean()),
                "mean_best_epoch": float(merged["best_epoch"].mean()) if "best_epoch" in merged else np.nan,
                "selected": method == "real_temporal_prior",
            }
        )

    results = pd.DataFrame(rows)
    results.to_csv(selection_path, index=False)
    support, support_summary = _context_support_rows(artifacts, alpha, threshold)
    support.to_csv(cfg.out_dir / "context_support.csv", index=False)
    write_json(cfg.out_dir / "prior_diagnostics.json", support_summary)
    priors = make_temporal_priors(artifacts, alpha, threshold)
    np.savez_compressed(
        cfg.out_dir / "artifacts/frozen_priors.npz",
        real_temporal=priors["real_temporal_prior"].probs,
        shuffled_history=priors["shuffled_history_prior"].probs,
        state_agnostic=priors["state_agnostic_prior"].probs,
        centers=artifacts.residual_centers,
    )
    screen_summary = results.loc[results["phase"] == "selected_method_screen"].set_index("method")
    real_rmse = float(screen_summary.loc["real_temporal_prior", "mean_selection_rmse"])
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "T1 classical temporal-prior discovery",
        "selection_policy": "checkpoint_val selects epoch; selection_val selects all T1 hyperparameters",
        "confirmation_metrics_accessed": False,
        "fixed_state_configuration": {
            "window": cfg.window,
            "rho": cfg.rho,
            "pca_components": cfg.pca_components,
            "state_clusters": cfg.state_clusters,
            "item_clusters": cfg.item_clusters,
            "residual_bins": cfg.residual_bins,
        },
        "selected": selected,
        "selection_screen": {
            "real_beats_state_agnostic": real_rmse < float(screen_summary.loc["state_agnostic_prior", "mean_selection_rmse"]),
            "real_beats_shuffled_history": real_rmse < float(screen_summary.loc["shuffled_history_prior", "mean_selection_rmse"]),
            "state_grid_expanded": False,
        },
        "split_fingerprints": artifacts.prepared.split_integrity["fingerprints"],
        "artifact_paths": artifacts.artifact_paths,
        "seeds": list(cfg.seeds),
        "selection_seeds": list(cfg.selection_seeds),
    }
    write_json(manifest_path, manifest)
    return results, manifest


def _paired_bootstrap(values: np.ndarray, reps: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(reps, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(float(values.mean()))
    count = 0
    total = 2 ** len(values)
    for bits in range(total):
        signs = np.array([1.0 if bits & (1 << j) else -1.0 for j in range(len(values))])
        count += int(abs(float(np.mean(values * signs))) >= observed - 1e-15)
    return count / total


def _holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_comparisons(seed_results: pd.DataFrame, cfg: T1Config) -> pd.DataFrame:
    pivot = seed_results.pivot(index="seed", columns="method", values="rmse")
    rows = []
    for j, other in enumerate(method for method in METHODS if method != "real_temporal_prior"):
        # Positive advantage means the real temporal prior has lower RMSE.
        advantage = (pivot[other] - pivot["real_temporal_prior"]).to_numpy(float)
        low, high = _paired_bootstrap(advantage, cfg.bootstrap_reps, cfg.bootstrap_seed + j)
        rows.append(
            {
                "comparison_family": "real temporal prior versus seven prespecified methods",
                "real_method": "real_temporal_prior",
                "comparator": other,
                "n_seeds": len(advantage),
                "mean_rmse_advantage_other_minus_real": float(advantage.mean()),
                "paired_difference_std": float(advantage.std(ddof=1)) if len(advantage) > 1 else 0.0,
                "bootstrap_ci95_low": low,
                "bootstrap_ci95_high": high,
                "raw_sign_flip_p": _exact_sign_flip_p(advantage),
                "winning_seeds": int(np.sum(advantage > 0)),
                "ties": int(np.sum(advantage == 0)),
            }
        )
    result = pd.DataFrame(rows)
    result["holm_adjusted_p"] = _holm_adjust(result["raw_sign_flip_p"].to_numpy())
    result["holm_reject_0p05"] = result["holm_adjusted_p"] <= 0.05
    result["scope_note"] = (
        "Seed-level variation on one fixed MovieLens partition; not population- or cross-dataset significance."
    )
    return result


def summarize_test(seed_results: pd.DataFrame) -> pd.DataFrame:
    base = seed_results.loc[seed_results["method"] == "mf_baseline", ["seed", "rmse"]].rename(
        columns={"rmse": "baseline_rmse"}
    )
    real = seed_results.loc[seed_results["method"] == "real_temporal_prior", ["seed", "rmse"]].rename(
        columns={"rmse": "real_rmse"}
    )
    rows = []
    for method, group in seed_results.groupby("method", sort=False):
        merged = group.merge(base, on="seed", how="left").merge(real, on="seed", how="left")
        gain = merged["baseline_rmse"] - merged["rmse"]
        versus_real = merged["real_rmse"] - merged["rmse"]
        row = {
            "method": method,
            "seeds": len(merged),
            "mean_rmse": float(merged["rmse"].mean()),
            "std_rmse": float(merged["rmse"].std(ddof=1)) if len(merged) > 1 else 0.0,
            "mean_mae": float(merged["mae"].mean()),
            "mean_rmse_gain_vs_mf": float(gain.mean()),
            "std_paired_rmse_gain_vs_mf": float(gain.std(ddof=1)) if len(gain) > 1 else 0.0,
            "winning_seeds_vs_mf": int(np.sum(gain > 0)),
            "winning_seeds_vs_real": int(np.sum(versus_real < 0)),
            "mean_best_epoch": float(merged["best_epoch"].mean()),
        }
        for metric in ("recall_at_k", "ndcg_at_k", "map_at_k"):
            if metric in merged:
                row[f"mean_{metric}"] = float(merged[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def extract_previous_results(cfg: T1Config) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    static = pd.read_csv(cfg.static_summary_path)
    static_labels = {
        "baseline": "MF baseline",
        "empirical_prior": "empirical prior",
        "qcbm_prior": "exact QCBM prior",
        "finite_shot_qcbm_prior": "8,000-shot QCBM prior",
        "shuffled_prior": "shuffled prior",
        "uniform_prior": "uniform prior",
        "random_prior": "random prior",
    }
    for variant, label in static_labels.items():
        match = static.loc[static["variant"] == variant]
        if len(match) != 1:
            raise AssertionError(f"Expected one static result for {variant}, got {len(match)}")
        rows.append(
            {
                "experiment": "corrected static-v1",
                "method": label,
                "rmse": float(match.iloc[0]["mean_test_rmse"]),
                "source_path": str(cfg.static_summary_path.relative_to(ROOT)),
                "comparability": "reference only; corrected four-way split and static-prior protocol",
            }
        )
    temporal = pd.read_csv(cfg.temporal_v2_summary_path)
    temporal_keys = [
        ("mf", "none", "MF baseline"),
        ("classical", "real", "classical temporal, genuine history"),
        ("classical", "shuffled", "classical temporal, shuffled history"),
        ("quantum", "real", "quantum temporal, genuine history"),
        ("quantum", "shuffled", "quantum temporal, shuffled history"),
    ]
    for kind, order, label in temporal_keys:
        match = temporal.loc[
            (temporal["model_kind"] == kind) & (temporal["temporal_order"] == order)
        ]
        if len(match) != 1:
            raise AssertionError(f"Expected one temporal-v2 result for {kind}/{order}")
        rows.append(
            {
                "experiment": "temporal-v2",
                "method": label,
                "rmse": float(match.iloc[0]["test_rmse"]),
                "source_path": str(cfg.temporal_v2_summary_path.relative_to(ROOT)),
                "comparability": (
                    "reference only; temporal-v2 uses an 80/10/10 timestamp-block split, "
                    "strict-history-eligible samples, and a separate residual regressor"
                ),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(cfg.out_dir / "previous_results_reference.csv", index=False)
    return result


def plot_rmse_gains(seed_results: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    base = seed_results.loc[seed_results["method"] == "mf_baseline", ["seed", "rmse"]].rename(
        columns={"rmse": "baseline_rmse"}
    )
    plot_methods = [
        "static_empirical_prior", "state_agnostic_prior", "real_temporal_prior",
        "shuffled_history_prior", "shuffled_mapping_prior", "uniform_prior", "random_prior",
    ]
    merged = seed_results.merge(base, on="seed", how="left")
    data = [
        (merged.loc[merged["method"] == method, "baseline_rmse"] -
         merged.loc[merged["method"] == method, "rmse"]).to_numpy(float)
        for method in plot_methods
    ]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.boxplot(data, labels=[m.replace("_", "\n") for m in plot_methods], showmeans=True)
    rng = np.random.default_rng(17)
    for x, values in enumerate(data, start=1):
        ax.scatter(x + rng.uniform(-0.08, 0.08, len(values)), values, s=18, alpha=0.75)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_ylabel("RMSE gain over paired MF seed")
    ax.set_title("T1 confirmation: seed-level RMSE gains")
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _markdown_table(df: pd.DataFrame, columns: Sequence[str], digits: int = 6) -> str:
    subset = df[list(columns)].copy()
    for col in subset.select_dtypes(include=[np.number]).columns:
        subset[col] = subset[col].map(lambda value: f"{value:.{digits}f}" if pd.notna(value) else "")
    header = "| " + " | ".join(columns) + " |"
    rule = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in subset.itertuples(index=False, name=None)]
    return "\n".join([header, rule] + body)


def _gate(summary: pd.DataFrame, comparisons: pd.DataFrame) -> Dict[str, Any]:
    rmse = summary.set_index("method")["mean_rmse"].to_dict()
    nulls = ["shuffled_history_prior", "shuffled_mapping_prior", "uniform_prior", "random_prior"]
    strongest = min(nulls, key=lambda method: rmse[method])
    comparison = comparisons.loc[comparisons["comparator"] == strongest].iloc[0]
    checks = {
        "improves_over_mf": rmse["real_temporal_prior"] < rmse["mf_baseline"],
        "improves_over_static": rmse["real_temporal_prior"] < rmse["static_empirical_prior"],
        "improves_over_state_agnostic": rmse["real_temporal_prior"] < rmse["state_agnostic_prior"],
        "improves_over_all_null_controls": all(rmse["real_temporal_prior"] < rmse[n] for n in nulls),
        "strongest_control_ci_above_zero": float(comparison["bootstrap_ci95_low"]) > 0.0,
        "wins_at_least_8_of_10_seeds": int(comparison["winning_seeds"]) >= 8,
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "strongest_null_control": strongest,
        "strongest_control_advantage": float(comparison["mean_rmse_advantage_other_minus_real"]),
        "strongest_control_ci95": [
            float(comparison["bootstrap_ci95_low"]), float(comparison["bootstrap_ci95_high"])
        ],
        "strongest_control_winning_seeds": int(comparison["winning_seeds"]),
    }


def write_report(
    cfg: T1Config,
    artifacts: T1Artifacts,
    selection: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    previous: pd.DataFrame,
    gate: Dict[str, Any],
) -> Path:
    failed = [name for name, passed in gate["checks"].items() if not passed]
    decision = (
        "GO: the classical gate passed. Run a separate T2 experiment in which a QCBM learns "
        "P(S_{t-1}, C_i, B_t); no QCBM was trained in T1."
        if gate["passed"]
        else "NO-GO: do not train a QCBM on this temporal distribution. Failed gates: " + ", ".join(failed) + "."
    )
    selected = json.loads((cfg.out_dir / "selection_manifest.json").read_text())["selected"]
    report = f"""# T1 classical temporal residual-prior report

## Protocol

T1 tests `P(B_t | S_{{t-1}}, C_i)` with no quantum model. It reuses the corrected
static-v1 four-way split and MF trainer. Checkpoint validation selects epochs;
selection validation chooses smoothing, backoff, and KL/MMD weights; confirmation
is read only after the selection manifest is frozen.

The history is a strict timestamp prefix. Earlier observed checkpoint, selection,
and confirmation interactions are admitted to later histories during sequential
evaluation, matching temporal-v2. Same-timestamp events never enter one another's
history. Empty histories use the zero vector; short histories use all available
events up to `L={cfg.window}`. The decay is `rho={cfg.rho}` with the newest event
weighted by one, and T1 uses the requested weighted sum.

Split counts and all four SHA-256 fingerprints match the corrected static-v1
selection manifest. PCA, both state K-means fits, item clustering, residual bins,
and every empirical probability table are fitted from training interactions only.

## Frozen selection

- Smoothing alpha: `{selected['smoothing_alpha']}`
- Backoff threshold: `{selected['backoff_threshold']}`
- `lambda_KL`: `{selected['lambda_kl']}`
- `lambda_MMD`: `{selected['lambda_mmd']}`
- `soft_tau`: `{selected['soft_tau']}`
- State configuration: `L={cfg.window}`, `K_S={cfg.state_clusters}`, `K_I={cfg.item_clusters}`, `K_B={cfg.residual_bins}`

## Confirmation summary

{_markdown_table(summary, ['method', 'mean_rmse', 'std_rmse', 'mean_mae', 'mean_rmse_gain_vs_mf', 'std_paired_rmse_gain_vs_mf', 'winning_seeds_vs_mf'])}

## Paired comparisons

The difference is comparator RMSE minus real-temporal RMSE, so positive values
favor the real temporal prior. Bootstrap intervals and exact sign-flip tests
quantify seed-level variation on this one fixed data partition; they do not
establish population-level or cross-dataset significance. Holm correction is
applied across the seven prespecified comparisons.

{_markdown_table(comparisons, ['comparator', 'mean_rmse_advantage_other_minus_real', 'bootstrap_ci95_low', 'bootstrap_ci95_high', 'raw_sign_flip_p', 'holm_adjusted_p', 'winning_seeds'])}

## Previous-result consistency references

{_markdown_table(previous, ['experiment', 'method', 'rmse', 'source_path'])}

Raw RMSE values must not be treated as direct method comparisons across these
experiments: temporal-v2 uses different split boundaries, history eligibility,
and a separate residual-regression protocol, while static-v1 has no temporal
history requirement.

## Assumptions and scoped deviations

- The temporal representation uses one checkpoint-selected seed-0 corrected MF
  and is held fixed across the ten downstream seeds, analogous to fitting one
  train-only empirical prior before paired recommender retraining.
- T1 follows the requested weighted **sum** of residual-weighted item factors.
  Temporal-v2 used a weighted average and appended the target item factor and
  log time gap; those extra features are intentionally absent here.
- The fixed 8x8x8 state configuration is not expanded because its selection
  screen does not beat MF or shuffled history. The compact search covers
  smoothing `{list(cfg.smoothing_grid)}`, backoff `{list(cfg.backoff_grid)}`,
  and KL/MMD pairs `{list(cfg.lambda_pairs)}` over seeds
  `{list(cfg.selection_seeds)}` with `soft_tau={cfg.soft_tau}` fixed from the
  corrected static search.
- The static comparator reuses the frozen corrected 16x16 empirical table but
  is trained with T1's selected loss weights for a common downstream protocol.
  Its authoritative independently selected result is reported separately in
  the previous-results table.
- The corrected confirmation rows were isolated from T1 selection, but
  MovieLens 100K and this holdout have been examined by earlier repository
  experiments; this remains an internal confirmation, not fresh external data.

## Go/no-go decision

**{decision}**

Strongest null control: `{gate['strongest_null_control']}`. Its paired advantage
over the real temporal prior is `{gate['strongest_control_advantage']:+.6f}` with
95% bootstrap CI `[{gate['strongest_control_ci95'][0]:+.6f},
{gate['strongest_control_ci95'][1]:+.6f}]`; real wins
`{gate['strongest_control_winning_seeds']}/{len(cfg.seeds)}` paired seeds.
"""
    path = cfg.out_dir / "REPORT.md"
    path.write_text(report)
    return path


def run_confirmation(
    artifacts: T1Artifacts, selection_manifest: Mapping[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    cfg = artifacts.prepared.cfg
    seed_path = cfg.out_dir / "test_seed_results.csv"
    summary_path = cfg.out_dir / "test_summary.csv"
    comparisons_path = cfg.out_dir / "paired_comparisons.csv"
    if seed_path.exists() and summary_path.exists() and comparisons_path.exists():
        seed_results = pd.read_csv(seed_path)
        summary = pd.read_csv(summary_path)
        comparisons = pd.read_csv(comparisons_path)
        gate = json.loads((cfg.out_dir / "gate.json").read_text())
        return seed_results, summary, comparisons, gate

    if bool(selection_manifest.get("confirmation_metrics_accessed", True)):
        raise AssertionError("Selection manifest does not certify untouched confirmation")
    selected = selection_manifest["selected"]
    alpha = float(selected["smoothing_alpha"])
    threshold = int(selected["backoff_threshold"])
    exp_cfg = _experiment_cfg(
        cfg, float(selected["lambda_kl"]), float(selected["lambda_mmd"])
    )
    rows: List[Dict[str, Any]] = []
    histories: List[pd.DataFrame] = []
    for seed in cfg.seeds:
        priors = _variant_priors(artifacts, alpha, threshold, seed)
        for method in METHODS:
            print(f"[T1 confirmation] seed={seed} method={method}", flush=True)
            checkpoint_path = cfg.out_dir / "artifacts/checkpoints" / f"{method}_seed_{seed}.npz"
            row, history = _train_and_score(
                artifacts,
                method,
                priors[method],
                seed,
                exp_cfg,
                "confirmation",
                checkpoint_path=checkpoint_path,
                include_ranking=cfg.compute_ranking,
            )
            rows.append(row)
            histories.append(history.assign(seed=seed, method=method))
        pd.DataFrame(rows).to_csv(seed_path, index=False)
    seed_results = pd.DataFrame(rows)
    pd.concat(histories, ignore_index=True).to_csv(
        cfg.out_dir / "artifacts/checkpoint_history.csv", index=False
    )
    summary = summarize_test(seed_results)
    comparisons = paired_comparisons(seed_results, cfg)
    gate = _gate(summary, comparisons)
    seed_results.to_csv(seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    comparisons.to_csv(comparisons_path, index=False)
    write_json(cfg.out_dir / "gate.json", gate)
    plot_rmse_gains(seed_results, cfg.out_dir / "rmse_gain_by_seed.png")
    return seed_results, summary, comparisons, gate


def run_all(cfg: T1Config):
    prepared = prepare_experiment(cfg)
    print("Verified split counts:", prepared.split_integrity["counts"], flush=True)
    print("Verified split fingerprints:", prepared.split_integrity["fingerprints"], flush=True)
    artifacts = prepare_priors(prepared)
    selection, manifest = run_selection(artifacts)
    seed_results, summary, comparisons, gate = run_confirmation(artifacts, manifest)
    previous = extract_previous_results(cfg)
    report = write_report(cfg, artifacts, selection, summary, comparisons, previous, gate)
    return {
        "prepared": prepared,
        "artifacts": artifacts,
        "selection": selection,
        "selection_manifest": manifest,
        "seed_results": seed_results,
        "summary": summary,
        "comparisons": comparisons,
        "previous": previous,
        "gate": gate,
        "report": report,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="T1 classical temporal residual-prior experiment")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run_all(make_cfg(smoke=args.smoke, out_dir=args.out_dir))
    print(result["summary"].to_string(index=False))
    print(json.dumps(result["gate"], indent=2))
