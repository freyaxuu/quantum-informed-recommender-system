#!/usr/bin/env python3
"""Exploratory SBERT integration on the corrected static-v1 split.

Selection uses only checkpoint and selection validation. The previously viewed
confirmation partition is evaluated after selection and is explicitly labelled
exploratory. New QCBM training is a separate, gate-protected stage.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qiml_prior_experiments import (  # noqa: E402
    ExperimentConfig,
    MatrixFactorization,
    distribution_metrics,
    ranking_metrics,
    rating_metrics,
    save_prior_spec,
    train_model,
)
from svd_prior_search import (  # noqa: E402
    build_user_itemtype_prior,
    compute_item_clusters,
    compute_user_clusters,
    load_context,
    split_fingerprint,
)
from evaluate_qprior_recommender import (  # noqa: E402
    load_flat_prior_as_table,
    make_prior_like,
    verify_qcbm_checkpoint_report,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BASELINE = "baseline"
PRIOR_NAMES = ("cond_user_itemtype", "cond_user_sbert_item", "cond_sbert_user_item")
VARIANTS = ("real_prior", "shuffled_prior", "uniform_prior", "random_prior")
RATINGS = np.arange(1.0, 6.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def cached_model_revision(model_cache: Path) -> str | None:
    ref = model_cache / "models--sentence-transformers--all-MiniLM-L6-v2" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def load_embeddings(args, required_items: set[int]) -> tuple[dict[int, np.ndarray], dict]:
    movies = pd.read_csv(args.synopsis_csv)
    required_cols = {"item_id", "title", "synopsis"}
    if not required_cols.issubset(movies):
        raise ValueError(f"Synopsis CSV needs columns {sorted(required_cols)}")
    if movies.item_id.duplicated().any() or movies.synopsis.fillna("").str.strip().eq("").any():
        raise ValueError("Synopsis CSV contains duplicate IDs or empty synopses")
    if not required_items.issubset(set(movies.item_id.astype(int))):
        raise ValueError("Synopsis CSV does not cover every training movie")

    csv_hash = sha256(args.synopsis_csv)
    cache = args.out_dir / "embeddings.npz"
    metadata = args.out_dir / "embeddings.json"
    if cache.exists() and metadata.exists():
        manifest = json.loads(metadata.read_text())
        if manifest["synopsis_sha256"] != csv_hash or manifest["model_name"] != MODEL_NAME:
            raise ValueError("Cached embeddings do not match the synopsis CSV/model")
        with np.load(cache) as saved:
            ids = saved["item_ids"].astype(int)
            vectors = saved["vectors"].astype(np.float64)
        if len(ids) != len(movies) or vectors.shape != (len(ids), 384):
            raise ValueError("Embedding cache has the wrong shape")
        if set(ids.tolist()) != set(movies.item_id.astype(int)):
            raise ValueError("Embedding cache movie IDs differ from the synopsis CSV")
        if sha256(cache) != manifest["embedding_sha256"]:
            raise ValueError("Embedding cache SHA-256 differs from its manifest")
        revision = cached_model_revision(args.model_cache)
        if revision and manifest.get("model_revision") not in (None, revision):
            raise ValueError("Cached embeddings use a different SBERT model revision")
        if revision and not manifest.get("model_revision"):
            manifest["model_revision"] = revision
            write_json(metadata, manifest)
        return dict(zip(ids.tolist(), vectors)), manifest

    try:
        import sentence_transformers
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Install sentence-transformers to create the embedding cache") from exc
    encoder = SentenceTransformer(MODEL_NAME, device="cpu", cache_folder=str(args.model_cache))
    vectors = encoder.encode(
        movies.synopsis.astype(str).tolist(),
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    if vectors.shape != (len(movies), 384) or not np.isfinite(vectors).all():
        raise ValueError(f"Unexpected SBERT vectors: {vectors.shape}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids = movies.item_id.to_numpy(np.int64)
    np.savez_compressed(cache, item_ids=ids, vectors=vectors)
    manifest = {
        "synopsis_csv": str(args.synopsis_csv),
        "synopsis_sha256": csv_hash,
        "model_name": MODEL_NAME,
        "model_revision": cached_model_revision(args.model_cache),
        "sentence_transformers_version": sentence_transformers.__version__,
        "n_movies": len(ids),
        "embedding_dim": 384,
        "embedding_sha256": sha256(cache),
        "normalize_embeddings": True,
    }
    write_json(metadata, manifest)
    return dict(zip(ids.tolist(), vectors.astype(np.float64))), manifest


def kira_user_clusters(train: pd.DataFrame, vectors: dict[int, np.ndarray]) -> dict[int, int]:
    """Reproduce the train-only, rating-weighted SBERT user profiles."""
    dim = 384
    users = sorted(train.user_id.unique().astype(int))
    user_pos = {user: pos for pos, user in enumerate(users)}
    sums = np.zeros((len(users), dim), dtype=np.float64)
    counts = np.zeros(len(users), dtype=np.int64)
    for row in train.itertuples():
        pos = user_pos[int(row.user_id)]
        sums[pos] += ((float(row.rating) - 3.0) / 2.0) * vectors[int(row.item_id)]
        counts[pos] += 1
    if (counts == 0).any():
        raise ValueError("Every training user needs an SBERT profile")
    profiles = sums / (counts[:, None] + 5.0)
    standardized = StandardScaler().fit_transform(profiles)
    labels = KMeans(n_clusters=16, random_state=42, n_init=20).fit_predict(standardized)
    return dict(zip(users, labels.astype(int).tolist()))


def semantic_item_clusters(item_to_idx: dict[int, int], vectors: dict[int, np.ndarray]) -> dict[int, int]:
    item_ids = [item for item, _ in sorted(item_to_idx.items(), key=lambda pair: pair[1])]
    matrix = np.vstack([vectors[int(item)] for item in item_ids])
    labels = KMeans(n_clusters=16, random_state=42, n_init=20).fit_predict(matrix)
    return dict(zip(item_ids, labels.astype(int).tolist()))


def kira_component_probs(
    train: pd.DataFrame, vectors: dict[int, np.ndarray], user_map: dict[int, int]
) -> np.ndarray:
    """Kira's P(rating | user cluster, absolute SBERT component)."""
    counts = np.full((16, 384, 5), 10.0, dtype=np.float64)
    for cluster in range(16):
        group = train.loc[train.user_id.map(user_map) == cluster]
        for rating in range(1, 6):
            items = group.loc[group.rating == rating, "item_id"].to_numpy(dtype=int)
            if len(items):
                counts[cluster, :, rating - 1] += np.abs(
                    np.vstack([vectors[int(item)] for item in items])
                ).sum(axis=0) + len(items) * 1e-8
    return counts / counts.sum(axis=2, keepdims=True)


def kira_prior_means(
    user_to_idx: dict[int, int], item_to_idx: dict[int, int],
    vectors: dict[int, np.ndarray], user_map: dict[int, int],
    component_probs: np.ndarray,
) -> np.ndarray:
    """Precompute E[r | user,item] so the existing MF interface can use it."""
    item_ids = [item for item, _ in sorted(item_to_idx.items(), key=lambda pair: pair[1])]
    weights = np.vstack([np.abs(vectors[int(item)]) + 1e-8 for item in item_ids])
    weights /= weights.sum(axis=1, keepdims=True)
    per_cluster = np.stack([(weights @ component_probs[c]) @ RATINGS for c in range(16)])
    user_ids = [user for user, _ in sorted(user_to_idx.items(), key=lambda pair: pair[1])]
    return per_cluster[[user_map[int(user)] for user in user_ids]]


class AdditiveMF(MatrixFactorization):
    """Kira's prediction correction with the current NumPy MF optimizer."""

    def __init__(self, n_users, n_items, factors, mu, seed, prior_means):
        super().__init__(n_users, n_items, factors, mu, seed)
        self.prior_means = prior_means
        self.prior_weight = np.array([0.10], dtype=np.float64)
        self._adam_m["w"] = np.zeros(1, dtype=np.float64)
        self._adam_v["w"] = np.zeros(1, dtype=np.float64)

    def copy(self):
        return copy.deepcopy(self)

    def predict(self, users, items, return_dot=False):
        base, dot = super().predict(users, items, return_dot=True)
        pred = base + self.prior_weight[0] * (self.prior_means[users, items] - self.mu)
        return (pred, dot) if return_dot else pred

    def update(self, users, items, grad_pred, grad_dot, lr, l2):
        weight_grad = np.array([
            np.dot(grad_pred, self.prior_means[users, items] - self.mu)
            + l2 * self.prior_weight[0]
        ])
        super().update(users, items, grad_pred, grad_dot, lr, l2)
        self._adam_step("w", self.prior_weight, weight_grad, lr)


def save_checkpoint(path: Path, model: MatrixFactorization) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "user_factors": model.user_factors,
        "item_factors": model.item_factors,
        "user_bias": model.user_bias,
        "item_bias": model.item_bias,
        "mu": np.array(model.mu),
    }
    if isinstance(model, AdditiveMF):
        payload["prior_weight"] = model.prior_weight
    np.savez_compressed(path, **payload)


def load_checkpoint(path: Path, cfg, ctx, prior_means=None):
    model = (
        AdditiveMF(len(ctx.user_to_idx), len(ctx.item_to_idx), cfg.factors, ctx.mu, 0, prior_means)
        if prior_means is not None else
        MatrixFactorization(len(ctx.user_to_idx), len(ctx.item_to_idx), cfg.factors, ctx.mu, 0)
    )
    with np.load(path) as saved:
        for key in ("user_factors", "item_factors", "user_bias", "item_bias"):
            setattr(model, key, saved[key].copy())
        model.mu = float(saved["mu"])
        if prior_means is not None:
            model.prior_weight = saved["prior_weight"].copy()
    return model


def model_metrics(model, frame, reference=None, cfg=None):
    out = rating_metrics(model, frame)
    if reference is not None:
        pred = model.predict(frame.user_idx.to_numpy(np.int64), frame.item_idx.to_numpy(np.int64))
        residual = pred - model.mu - frame.bu_stat.to_numpy() - frame.bi_stat.to_numpy()
        out["dist_kl"] = distribution_metrics(residual, reference, frame, cfg)["kl"]
    return out


def paired_ci(differences: np.ndarray, seed=42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(differences, size=(10000, len(differences)), replace=True).mean(axis=1)
    return tuple(np.quantile(draws, [0.025, 0.975]).astype(float))


def summarize_selection(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = df.groupby(["candidate", "variant"], dropna=False).agg(
        seeds=("seed", "nunique"),
        mean_selection_rmse=("selection_rmse", "mean"),
        std_selection_rmse=("selection_rmse", "std"),
        mean_selection_mae=("selection_mae", "mean"),
        mean_selection_dist_kl=("selection_dist_kl", "mean"),
        mean_selected_epoch=("selected_epoch", "mean"),
    ).reset_index()
    screens = []
    baseline = df.loc[df.variant == BASELINE, ["seed", "selection_rmse"]].set_index("seed")
    for candidate in PRIOR_NAMES:
        rows = df.loc[df.candidate == candidate].set_index(["seed", "variant"])
        real = rows.xs("real_prior", level="variant")
        base = baseline.loc[real.index, "selection_rmse"]
        real_gain = (base - real.selection_rmse).to_numpy()
        screen = {"candidate": candidate, "mean_rmse_gain": float(real_gain.mean())}
        pass_all = bool(real_gain.mean() > 0)
        for null in ("shuffled_prior", "uniform_prior", "random_prior"):
            other = rows.xs(null, level="variant").loc[real.index]
            margin = (other.selection_rmse - real.selection_rmse).to_numpy()
            kl_margin = (other.selection_dist_kl - real.selection_dist_kl).to_numpy()
            low, high = paired_ci(margin)
            prefix = null.removesuffix("_prior")
            screen[f"{prefix}_rmse_margin"] = float(margin.mean())
            screen[f"{prefix}_rmse_ci_low"] = low
            screen[f"{prefix}_rmse_ci_high"] = high
            screen[f"{prefix}_kl_margin"] = float(kl_margin.mean())
            pass_all &= margin.mean() > 0 and low > 0 and kl_margin.mean() > 0
        screen["passes_control_gate"] = bool(pass_all)
        screens.append(screen)
    return grouped, pd.DataFrame(screens)


def make_cfg(args):
    return ExperimentConfig(
        data_dir=args.data_dir, out_dir=args.out_dir, seeds=args.seeds,
        epochs=args.epochs, factors=20, batch_size=1024, lr=0.01, l2=1e-4,
        lambda_kl=0.03, lambda_mmd=0.1, lambda_peak=0.0, soft_tau=0.15,
        residual_bins=16, dot_bins=32, user_clusters=16, item_clusters=16,
        top_k=10, max_candidates=None, include_oracle=False,
    )


def make_priors(ctx, vectors):
    current_users = compute_user_clusters(ctx, 16)
    current_items = compute_item_clusters(ctx, 16)
    semantic_items = semantic_item_clusters(ctx.item_to_idx, vectors)
    semantic_users = kira_user_clusters(ctx.train, vectors)
    priors = {
        "cond_user_itemtype": build_user_itemtype_prior(
            ctx, current_users, current_items, 16, 16, "cond_user_itemtype"
        ),
        "cond_user_sbert_item": build_user_itemtype_prior(
            ctx, current_users, semantic_items, 16, 16, "cond_user_sbert_item"
        ),
        "cond_sbert_user_item": build_user_itemtype_prior(
            ctx, semantic_users, semantic_items, 16, 16, "cond_sbert_user_item"
        ),
    }
    return priors, semantic_users


def read_rows(path):
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def persist_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def run_selection(args, cfg, ctx, priors, semantic_users, vectors):
    output = args.out_dir / "selection_metrics.csv"
    rows = read_rows(output)
    seen = {(r["candidate"], r["variant"], int(r["seed"])) for r in rows}
    component_probs = kira_component_probs(ctx.train, vectors, semantic_users)
    checkpoint_root = args.out_dir / "checkpoints"
    for seed in args.seeds:
        initial = MatrixFactorization(len(ctx.user_to_idx), len(ctx.item_to_idx), cfg.factors, ctx.mu, seed)
        baseline_ckpt = checkpoint_root / f"baseline_seed{seed}.npz"
        if (BASELINE, BASELINE, seed) not in seen or not baseline_ckpt.exists():
            baseline, history = train_model(initial.copy(), ctx.train, ctx.checkpoint_val, cfg, seed=seed)
            save_checkpoint(baseline_ckpt, baseline)
            selected_epoch = int(history.loc[history.selected, "epoch"].iloc[0])
            metric = model_metrics(baseline, ctx.selection_val)
            rows = [r for r in rows if not (r["candidate"] == BASELINE and int(r["seed"]) == seed)]
            rows.append({"candidate": BASELINE, "variant": BASELINE, "seed": seed,
                         "selected_epoch": selected_epoch,
                         "selection_rmse": metric["rmse"], "selection_mae": metric["mae"],
                         "selection_dist_kl": np.nan})
            persist_rows(output, rows)
        for name, reference in priors.items():
            for variant in VARIANTS:
                key = (name, variant, seed)
                ckpt = checkpoint_root / f"{name}_{variant}_seed{seed}.npz"
                if key in seen and ckpt.exists():
                    continue
                spec = {
                    "real_prior": lambda: reference,
                    "shuffled_prior": lambda: reference.shuffled(np.random.default_rng(seed + 1001)),
                    "uniform_prior": reference.uniform,
                    "random_prior": lambda: reference.random(np.random.default_rng(seed + 2002)),
                }[variant]()
                model, history = train_model(initial.copy(), ctx.train, ctx.checkpoint_val, cfg, prior=spec, seed=seed)
                save_checkpoint(ckpt, model)
                metric = model_metrics(model, ctx.selection_val, reference, cfg)
                selected_epoch = int(history.loc[history.selected, "epoch"].iloc[0])
                rows = [r for r in rows if not (r["candidate"] == name and r["variant"] == variant and int(r["seed"]) == seed)]
                rows.append({"candidate": name, "variant": variant, "seed": seed,
                             "selected_epoch": selected_epoch,
                             "selection_rmse": metric["rmse"], "selection_mae": metric["mae"],
                             "selection_dist_kl": metric["dist_kl"]})
                persist_rows(output, rows)
                print(f"selection {name} {variant} seed={seed}: RMSE={metric['rmse']:.6f}", flush=True)
        for variant in VARIANTS:
            name = "kira_additive"
            key = (name, variant, seed)
            ckpt = checkpoint_root / f"{name}_{variant}_seed{seed}.npz"
            if key in seen and ckpt.exists():
                continue
            probs = {
                "real_prior": lambda: component_probs,
                "shuffled_prior": lambda: component_probs[np.random.default_rng(seed + 1001).permutation(16)],
                "uniform_prior": lambda: np.full_like(component_probs, 0.2),
                "random_prior": lambda: np.random.default_rng(seed + 2002).dirichlet(np.ones(5), size=(16, 384)),
            }[variant]()
            means = kira_prior_means(ctx.user_to_idx, ctx.item_to_idx, vectors, semantic_users, probs)
            model = AdditiveMF(len(ctx.user_to_idx), len(ctx.item_to_idx), cfg.factors, ctx.mu, seed, means)
            model, history = train_model(model, ctx.train, ctx.checkpoint_val, cfg, seed=seed)
            save_checkpoint(ckpt, model)
            metric = model_metrics(model, ctx.selection_val)
            selected_epoch = int(history.loc[history.selected, "epoch"].iloc[0])
            rows = [r for r in rows if not (r["candidate"] == name and r["variant"] == variant and int(r["seed"]) == seed)]
            rows.append({"candidate": name, "variant": variant, "seed": seed,
                         "selected_epoch": selected_epoch,
                         "selection_rmse": metric["rmse"], "selection_mae": metric["mae"],
                         "selection_dist_kl": np.nan, "prior_weight": float(model.prior_weight[0])})
            persist_rows(output, rows)
            print(f"selection {name} {variant} seed={seed}: RMSE={metric['rmse']:.6f}", flush=True)

    metrics = pd.read_csv(output)
    expected = len(args.seeds) * (1 + len(PRIOR_NAMES) * 4 + 4)
    if len(metrics) != expected:
        raise RuntimeError(f"Selection has {len(metrics)} rows; expected {expected}")
    summary, screen = summarize_selection(metrics)
    summary.to_csv(args.out_dir / "selection_summary.csv", index=False)
    screen.to_csv(args.out_dir / "control_gate.csv", index=False)
    eligible = screen.loc[screen.passes_control_gate & screen.candidate.ne("cond_user_itemtype")]
    winner = None if eligible.empty else eligible.sort_values("mean_rmse_gain", ascending=False).iloc[0].candidate
    for name, spec in priors.items():
        save_prior_spec(spec, args.out_dir / "priors")
    decision = {
        "selection_complete": True,
        "selected_new_prior": winner,
        "qcbm_eligible": winner is not None,
        "gate": "positive RMSE gain; positive paired mean and 95% bootstrap lower bound vs each null; lower common-reference KL than each null",
        "confirmation_metrics_accessed_by_this_run": False,
        "split_fingerprints": {key: split_fingerprint(getattr(ctx, key)) for key in
                               ("train", "checkpoint_val", "selection_val", "confirmation")},
        "seeds": args.seeds,
        "config": vars(cfg),
    }
    write_json(args.out_dir / "selection_decision.json", decision)
    return decision


def checked_decision(args, ctx):
    path = args.out_dir / "selection_decision.json"
    if not path.exists():
        raise RuntimeError("Run the complete selection stage before later stages")
    decision = json.loads(path.read_text())
    actual = {key: split_fingerprint(getattr(ctx, key)) for key in
              ("train", "checkpoint_val", "selection_val", "confirmation")}
    if actual != decision["split_fingerprints"]:
        raise ValueError("Static-v1 split differs from the completed selection run")
    if decision["seeds"] != args.seeds or int(decision["config"]["epochs"]) != args.epochs:
        raise ValueError("Seeds/epoch budget differ from the completed selection run")
    return decision


def qcbm_specs(args, reference):
    model_dir = ROOT / "models/qprior_winning/static_v1_sbert" / reference.name
    prior_path = args.out_dir / "priors" / f"{reference.name}.npz"
    if not (model_dir / "qcbm_report.json").exists():
        subprocess.run([
            sys.executable, str(ROOT / "train_winning_qprior.py"),
            "--prior", str(prior_path), "--out_dir", str(model_dir),
            "--n_qubits", "12", "--layers", "6", "--epochs", "300",
            "--lr", "0.02", "--seed", "42", "--shots", "8000",
        ], check=True, cwd=ROOT)
    target = np.load(model_dir / "target_prior.npy")
    saved = np.load(prior_path)
    expected = saved["probs"].reshape(-1)
    expected = expected / expected.sum()
    if not np.allclose(target, expected, atol=1e-12, rtol=0):
        raise ValueError("QCBM target does not match the selected empirical prior")
    learned = np.load(model_dir / "qcbm_prior.npy")
    report = json.loads((model_dir / "qcbm_report.json").read_text())
    verify_qcbm_checkpoint_report(report, learned, expected)
    exact = make_prior_like(
        reference, "qcbm_prior",
        load_flat_prior_as_table(model_dir / "qcbm_prior.npy", reference.probs.shape),
        "QCBM fit to selected SBERT-conditioned empirical prior",
    )
    finite = make_prior_like(
        reference, "finite_shot_qcbm_prior",
        load_flat_prior_as_table(model_dir / "qcbm_prior_finite_shots.npy", reference.probs.shape),
        "8000-shot QCBM prior",
    )
    return {"qcbm_prior": exact, "finite_shot_qcbm_prior": finite}, model_dir


def run_qcbm(args, cfg, ctx, priors):
    decision = checked_decision(args, ctx)
    if not decision["qcbm_eligible"]:
        print("No new SBERT prior passed the paired control gate; QCBM training skipped.", flush=True)
        return
    winner = decision["selected_new_prior"]
    reference = priors[winner]
    specs, model_dir = qcbm_specs(args, reference)
    rows = read_rows(args.out_dir / "qcbm_selection_metrics.csv")
    seen = {(int(r["seed"]), r["variant"]) for r in rows}
    for seed in args.seeds:
        initial = MatrixFactorization(len(ctx.user_to_idx), len(ctx.item_to_idx), cfg.factors, ctx.mu, seed)
        for variant, spec in specs.items():
            checkpoint = args.out_dir / "checkpoints" / f"{winner}_{variant}_seed{seed}.npz"
            if (seed, variant) in seen and checkpoint.exists():
                continue
            model, history = train_model(initial.copy(), ctx.train, ctx.checkpoint_val, cfg, prior=spec, seed=seed)
            save_checkpoint(checkpoint, model)
            metric = model_metrics(model, ctx.selection_val, reference, cfg)
            rows = [r for r in rows if not (int(r["seed"]) == seed and r["variant"] == variant)]
            rows.append({"candidate": winner, "variant": variant, "seed": seed,
                         "selected_epoch": int(history.loc[history.selected, "epoch"].iloc[0]),
                         "selection_rmse": metric["rmse"], "selection_mae": metric["mae"],
                         "selection_dist_kl": metric["dist_kl"]})
            persist_rows(args.out_dir / "qcbm_selection_metrics.csv", rows)
            print(f"QCBM downstream {variant} seed={seed}: RMSE={metric['rmse']:.6f}", flush=True)
    write_json(args.out_dir / "qcbm_stage.json", {
        "selected_prior": winner, "model_dir": str(model_dir),
        "qcbm_report": str(model_dir / "qcbm_report.json"),
        "downstream_seeds": args.seeds,
    })


def additive_means_for_variant(cfg, ctx, vectors, users, component_probs, variant, seed):
    probs = {
        "real_prior": lambda: component_probs,
        "shuffled_prior": lambda: component_probs[np.random.default_rng(seed + 1001).permutation(16)],
        "uniform_prior": lambda: np.full_like(component_probs, 0.2),
        "random_prior": lambda: np.random.default_rng(seed + 2002).dirichlet(np.ones(5), size=(16, 384)),
    }[variant]()
    return kira_prior_means(ctx.user_to_idx, ctx.item_to_idx, vectors, users, probs)


def run_exploratory(args, cfg, ctx, priors, semantic_users, vectors):
    decision = checked_decision(args, ctx)
    if decision["qcbm_eligible"] and not (args.out_dir / "qcbm_stage.json").exists():
        raise RuntimeError("Run the gate-protected QCBM stage before exploratory evaluation")
    rows = []
    ranking_rows = []
    component_probs = kira_component_probs(ctx.train, vectors, semantic_users)
    checkpoint_root = args.out_dir / "checkpoints"
    variants = [(BASELINE, BASELINE)] + [(n, v) for n in PRIOR_NAMES for v in VARIANTS]
    variants += [("kira_additive", v) for v in VARIANTS]
    if decision["qcbm_eligible"]:
        winner = decision["selected_new_prior"]
        variants += [(winner, "qcbm_prior"), (winner, "finite_shot_qcbm_prior")]
    for seed in args.seeds:
        for name, variant in variants:
            ckpt = checkpoint_root / (
                f"baseline_seed{seed}.npz" if name == BASELINE else f"{name}_{variant}_seed{seed}.npz"
            )
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing selected checkpoint: {ckpt}")
            means = (
                additive_means_for_variant(cfg, ctx, vectors, semantic_users, component_probs, variant, seed)
                if name == "kira_additive" else None
            )
            model = load_checkpoint(ckpt, cfg, ctx, means)
            reference = priors.get(name)
            metric = model_metrics(model, ctx.confirmation, reference, cfg)
            rows.append({"candidate": name, "variant": variant, "seed": seed,
                         "confirmation_rmse": metric["rmse"], "confirmation_mae": metric["mae"],
                         "confirmation_dist_kl": metric.get("dist_kl", np.nan)})
            if name == BASELINE or variant in ("real_prior", "qcbm_prior", "finite_shot_qcbm_prior"):
                rank = ranking_metrics(model, ctx.train, ctx.confirmation, len(ctx.item_to_idx), cfg.top_k)
                ranking_rows.append({"candidate": name, "variant": variant, "seed": seed, **rank})
        print(f"exploratory confirmation seed={seed} complete", flush=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(args.out_dir / "exploratory_confirmation_metrics.csv", index=False)
    summary = metrics.groupby(["candidate", "variant"], dropna=False).agg(
        seeds=("seed", "nunique"), mean_confirmation_rmse=("confirmation_rmse", "mean"),
        std_confirmation_rmse=("confirmation_rmse", "std"),
        mean_confirmation_mae=("confirmation_mae", "mean"),
        mean_confirmation_dist_kl=("confirmation_dist_kl", "mean"),
    ).reset_index().sort_values("mean_confirmation_rmse")
    summary.to_csv(args.out_dir / "exploratory_confirmation_summary.csv", index=False)
    ranking = pd.DataFrame(ranking_rows)
    ranking.to_csv(args.out_dir / "exploratory_ranking_metrics.csv", index=False)
    ranking_summary = ranking.groupby(["candidate", "variant"]).agg(
        seeds=("seed", "nunique"),
        recall_at_10=("recall_at_k", "mean"),
        ndcg_at_10=("ndcg_at_k", "mean"),
        map_at_10=("map_at_k", "mean"),
        coverage_at_10=("coverage_at_k", "mean"),
        novelty_at_10=("novelty_at_k", "mean"),
    ).reset_index()
    ranking_summary.to_csv(args.out_dir / "exploratory_ranking_summary.csv", index=False)

    comparison_rows = []
    base = metrics.loc[metrics.candidate == BASELINE].set_index("seed")
    for (name, variant), group in metrics.loc[metrics.candidate != BASELINE].groupby(["candidate", "variant"]):
        paired = group.set_index("seed").loc[base.index]
        margin = (base.confirmation_rmse - paired.confirmation_rmse).to_numpy()
        low, high = paired_ci(margin)
        comparison_rows.append({"candidate": name, "variant": variant,
                                "mean_rmse_gain_vs_baseline": float(margin.mean()),
                                "paired_ci_low": low, "paired_ci_high": high,
                                "winning_seeds": int((margin > 0).sum())})
    pd.DataFrame(comparison_rows).to_csv(args.out_dir / "exploratory_paired_comparisons.csv", index=False)
    make_report(args, decision, summary, pd.read_csv(args.out_dir / "control_gate.csv"), ranking_summary)
    print(f"Exploratory results: {args.out_dir / 'exploratory_confirmation_summary.csv'}", flush=True)


def make_report(args, decision, confirmation, gate, ranking):
    selection = pd.read_csv(args.out_dir / "selection_summary.csv")
    embedding = json.loads((args.out_dir / "embeddings.json").read_text())
    candidate_manifest = json.loads((args.out_dir / "candidate_manifest.json").read_text())
    def rmse(frame, candidate, variant, column):
        return float(frame.loc[(frame.candidate == candidate) & (frame.variant == variant), column].iloc[0])

    lines = [
        "# Static-v1 SBERT integration: exploratory results", "",
        "The corrected static-v1 result remains the historical primary result. This",
        "extension uses its four-way split and fixed MF/loss settings. The confirmation",
        "partition had already been viewed in prior work, so the new comparisons",
        "below are exploratory and do not establish an independent final result.", "",
        "## Data and protocol", "",
        f"- Movie synopsis SHA-256: `{embedding['synopsis_sha256']}`; source provenance remains undocumented.",
        f"- SBERT: `{embedding['model_name']}` at revision `{embedding.get('model_revision')}`; normalized {embedding['embedding_dim']}-dimensional vectors for {embedding['n_movies']} movies.",
        f"- Split sizes: train {candidate_manifest['n_train']}, checkpoint validation {candidate_manifest['n_checkpoint_val']}, selection validation {candidate_manifest['n_selection_val']}, confirmation {candidate_manifest['n_confirmation']}; fingerprints are in `selection_decision.json`.",
        f"- Seeds: `{decision['seeds']}`; MF: 20 factors, learning rate 0.01, L2 1e-4, 20 epochs.",
        "- Residual-prior models retain KL weight 0.03 and MMD weight 0.1. Kira's",
        "  additive rating-prior head is ported into the same NumPy MF optimizer",
        "  with MSE only; its numbers are not a rerun of her original notebook.",
        "- Checkpoint validation selects each run's epoch; selection validation",
        "  selects a new empirical prior. QCBM training is conditional on the paired",
        "  RMSE and common-reference KL control gate.", "",
        "## Selection-validation control gate", "",
        "| Candidate | Real RMSE | Gain vs baseline | Passes controls |",
        "|---|---:|---:|---|",
    ]
    for row in gate.itertuples():
        real = rmse(selection, row.candidate, "real_prior", "mean_selection_rmse")
        lines.append(f"| {row.candidate} | {real:.6f} | {row.mean_rmse_gain:.6f} | {'yes' if row.passes_control_gate else 'no'} |")
    lines += [
        "", f"Paired baseline selection RMSE: {rmse(selection, BASELINE, BASELINE, 'mean_selection_rmse'):.6f}.",
        "Positive null margins favor the real prior. The 95% intervals bootstrap",
        "the ten paired seed differences; common-reference KL margins must also be positive.", "",
        "| Candidate | Null | RMSE margin | 95% paired interval | KL margin |",
        "|---|---|---:|---:|---:|",
    ]
    for row in gate.itertuples():
        for null in ("shuffled", "uniform", "random"):
            margin = getattr(row, f"{null}_rmse_margin")
            low = getattr(row, f"{null}_rmse_ci_low")
            high = getattr(row, f"{null}_rmse_ci_high")
            kl = getattr(row, f"{null}_kl_margin")
            lines.append(f"| {row.candidate} | {null} | {margin:+.8f} | [{low:+.8f}, {high:+.8f}] | {kl:+.6f} |")
    lines += [
        "", "## Additive classical comparator on selection validation", "",
        "| Variant | Mean RMSE |", "|---|---:|",
    ]
    for variant in VARIANTS:
        lines.append(f"| {variant} | {rmse(selection, 'kira_additive', variant, 'mean_selection_rmse'):.6f} |")
    lines += [
        "", "The uniform and random additive controls have lower RMSE than its",
        "real SBERT prior. This does not isolate a benefit from synopsis semantics.",
        "", "## Exploratory confirmation RMSE", "",
              "| Candidate | Variant | Mean RMSE | Mean MAE | Mean reference KL |",
              "|---|---|---:|---:|---:|"]
    for row in confirmation.itertuples():
        kl = "—" if pd.isna(row.mean_confirmation_dist_kl) else f"{row.mean_confirmation_dist_kl:.6f}"
        lines.append(f"| {row.candidate} | {row.variant} | {row.mean_confirmation_rmse:.6f} | {row.mean_confirmation_mae:.6f} | {kl} |")
    lines += [
        "", "## Exploratory confirmation ranking at 10", "",
        "Relevant items have ratings of at least 4; training interactions are",
        "excluded from recommendation candidates. Values average ten paired seeds.", "",
        "| Candidate | Variant | Recall@10 | NDCG@10 | MAP@10 | Coverage@10 | Novelty@10 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in ranking.itertuples():
        lines.append(f"| {row.candidate} | {row.variant} | {row.recall_at_10:.6f} | {row.ndcg_at_10:.6f} | {row.map_at_10:.6f} | {row.coverage_at_10:.6f} | {row.novelty_at_10:.6f} |")
    lines += ["", "## Interpretation", ""]
    if decision["qcbm_eligible"]:
        lines.append(f"The selected new empirical prior is `{decision['selected_new_prior']}`. Its QCBM and finite-shot counterparts were trained and evaluated with the same paired seeds.")
    else:
        lines.append("No new SBERT-conditioned residual prior cleared all paired null controls on selection validation. No new QCBM was trained.")
    current = rmse(confirmation, "cond_user_itemtype", "real_prior", "mean_confirmation_rmse")
    item = rmse(confirmation, "cond_user_sbert_item", "real_prior", "mean_confirmation_rmse")
    full = rmse(confirmation, "cond_sbert_user_item", "real_prior", "mean_confirmation_rmse")
    lines += [
              f"On exploratory confirmation, the current prior reaches {current:.6f} RMSE;",
              f"the SBERT-item and SBERT-user+item priors reach {item:.6f} and {full:.6f}.",
              "Neither improves the current static prior. The additive uniform/random",
              "controls also beat the real additive SBERT prior on confirmation.",
              "Paired seed intervals reflect training sensitivity on one fixed data",
              "set, not sampling uncertainty. Independent confirmation requires a",
              "new untouched data set or holdout.", "",
              "Source tables: `selection_summary.csv`, `control_gate.csv`,",
              "`exploratory_confirmation_summary.csv`,",
              "`exploratory_paired_comparisons.csv`, and",
              "`exploratory_ranking_metrics.csv`.", ""]
    (args.out_dir / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/ml-100k")
    parser.add_argument("--synopsis_csv", type=Path, default=ROOT / "data/movies_with_synopsis_complete.csv")
    parser.add_argument("--model_cache", type=Path, default=ROOT / "models/sbert_cache")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results/static_v1_sbert")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--stage", choices=("prepare", "selection", "qcbm", "exploratory"), default="selection")
    args = parser.parse_args()
    args.seeds = [int(seed) for seed in args.seeds.split(",")]
    cfg = make_cfg(args)
    ctx = load_context(cfg)
    vectors, embeddings_manifest = load_embeddings(args, set(ctx.item_to_idx))
    print(f"SBERT embeddings ready: {embeddings_manifest['n_movies']} movies", flush=True)
    if args.stage == "prepare":
        return
    priors, semantic_users = make_priors(ctx, vectors)
    if args.stage == "selection":
        write_json(args.out_dir / "candidate_manifest.json", {
            "embeddings": embeddings_manifest,
            "candidate_names": list(priors),
            "n_train": len(ctx.train),
            "n_checkpoint_val": len(ctx.checkpoint_val),
            "n_selection_val": len(ctx.selection_val),
            "n_confirmation": len(ctx.confirmation),
            "config": vars(cfg),
        })
        run_selection(args, cfg, ctx, priors, semantic_users, vectors)
    elif args.stage == "qcbm":
        run_qcbm(args, cfg, ctx, priors)
    else:
        run_exploratory(args, cfg, ctx, priors, semantic_users, vectors)


if __name__ == "__main__":
    main()
