#!/usr/bin/env python3
"""Paired significance tests for the corrected static-v1 null controls.

The primary test is an exact paired sign-flip test on the mean seed-level
difference. Positive differences always mean that the named target is better.
Holm adjustments control the family-wise error rate across the three null
controls separately for each endpoint and comparison family.

These tests quantify training/null-seed sensitivity on the fixed confirmation
partition. They do not estimate uncertainty for new users, ratings, or data
sets, because all ten runs evaluate the same confirmation rows.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_METRICS = Path(
    "results/static_v1_corrected/qiml_qprior_confirmation/metrics_with_gains.csv"
)
DEFAULT_OUT_DIR = Path(
    "results/static_v1_corrected/qiml_qprior_confirmation/significance"
)
NULL_CONTROLS = ("shuffled_prior", "uniform_prior", "random_prior")


def _sign_patterns(n: int) -> np.ndarray:
    return np.asarray(list(product((-1.0, 1.0), repeat=n)), dtype=np.float64)


def exact_signflip_pvalues(differences: np.ndarray) -> tuple[float, float]:
    """Return one- and two-sided exact p-values for the paired mean."""

    values = np.asarray(differences, dtype=np.float64)
    observed = float(values.mean())
    null_means = (_sign_patterns(len(values)) * values).mean(axis=1)
    tolerance = 1e-15
    one_sided = float(np.mean(null_means >= observed - tolerance))
    two_sided = float(
        np.mean(np.abs(null_means) >= abs(observed) - tolerance)
    )
    return one_sided, two_sided


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        start = stop
    return ranks


def exact_wilcoxon_p_one_sided(differences: np.ndarray) -> float:
    """Exact paired signed-rank p-value for a positive location shift."""

    values = np.asarray(differences, dtype=np.float64)
    values = values[values != 0.0]
    ranks = _average_ranks(np.abs(values))
    observed = float(ranks[values > 0.0].sum())
    null_statistics = ((_sign_patterns(len(values)) > 0.0) * ranks).sum(axis=1)
    return float(np.mean(null_statistics >= observed - 1e-15))


def exact_sign_p_one_sided(differences: np.ndarray) -> float:
    values = np.asarray(differences, dtype=np.float64)
    values = values[values != 0.0]
    wins = int(np.sum(values > 0.0))
    return float(
        sum(math.comb(len(values), k) for k in range(wins, len(values) + 1))
        / (2 ** len(values))
    )


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction used by the regularized incomplete beta function."""

    max_iterations = 300
    epsilon = 3e-14
    minimum = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < minimum:
        d = minimum
    d = 1.0 / d
    result = d
    for iteration in range(1, max_iterations + 1):
        twice = 2 * iteration
        numerator = iteration * (b - iteration) * x / (
            (qam + twice) * (a + twice)
        )
        d = 1.0 + numerator * d
        if abs(d) < minimum:
            d = minimum
        c = 1.0 + numerator / c
        if abs(c) < minimum:
            c = minimum
        d = 1.0 / d
        result *= d * c

        numerator = -(a + iteration) * (qab + iteration) * x / (
            (a + twice) * (qap + twice)
        )
        d = 1.0 + numerator * d
        if abs(d) < minimum:
            d = minimum
        c = 1.0 + numerator / c
        if abs(c) < minimum:
            c = minimum
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result
    raise RuntimeError("Incomplete-beta continued fraction did not converge")


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_coefficient = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    coefficient = math.exp(log_coefficient)
    if x < (a + 1.0) / (a + b + 2.0):
        return coefficient * _beta_continued_fraction(a, b, x) / a
    return 1.0 - (
        coefficient * _beta_continued_fraction(b, a, 1.0 - x) / b
    )


def paired_t_pvalues(differences: np.ndarray) -> tuple[float, float, float]:
    """Return t statistic and one-/two-sided paired t-test p-values."""

    values = np.asarray(differences, dtype=np.float64)
    standard_error = float(values.std(ddof=1) / math.sqrt(len(values)))
    statistic = float(values.mean() / standard_error)
    degrees_of_freedom = len(values) - 1
    x = degrees_of_freedom / (degrees_of_freedom + statistic * statistic)
    tail_at_absolute_t = 0.5 * _regularized_incomplete_beta(
        x, degrees_of_freedom / 2.0, 0.5
    )
    one_sided = tail_at_absolute_t if statistic >= 0.0 else 1.0 - tail_at_absolute_t
    two_sided = min(1.0, 2.0 * tail_at_absolute_t)
    return statistic, one_sided, two_sided


def bootstrap_mean_interval(
    differences: np.ndarray, seed: int, samples: int = 100_000
) -> tuple[float, float]:
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(low), float(high)


def holm_adjust(pvalues: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values, returned in the original order."""

    values = pvalues.to_numpy(dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=np.float64)
    running_maximum = 0.0
    for rank, original_index in enumerate(order):
        candidate = (len(values) - rank) * values[original_index]
        running_maximum = max(running_maximum, candidate)
        adjusted[original_index] = min(1.0, running_maximum)
    return pd.Series(adjusted, index=pvalues.index)


def comparison_row(
    wide: pd.DataFrame,
    metric: str,
    target: str,
    comparator: str,
    family: str,
    bootstrap_seed: int,
) -> dict[str, object]:
    paired = pd.concat(
        [
            wide[target].rename("target"),
            wide[comparator].rename("comparator"),
        ],
        axis=1,
    ).dropna()
    differences = (paired["comparator"] - paired["target"]).to_numpy()
    signflip_one, signflip_two = exact_signflip_pvalues(differences)
    t_statistic, t_one, t_two = paired_t_pvalues(differences)
    ci_low, ci_high = bootstrap_mean_interval(differences, bootstrap_seed)
    standard_deviation = float(differences.std(ddof=1))
    return {
        "family": family,
        "metric": metric,
        "target_variant": target,
        "comparator_variant": comparator,
        "n_pairs": len(differences),
        "mean_difference_positive_target_better": float(differences.mean()),
        "std_difference": standard_deviation,
        "bootstrap_95_low": ci_low,
        "bootstrap_95_high": ci_high,
        "target_winning_seeds": int(np.sum(differences > 0.0)),
        "min_difference": float(differences.min()),
        "max_difference": float(differences.max()),
        "cohen_dz": float(differences.mean() / standard_deviation),
        "exact_signflip_p_one_sided": signflip_one,
        "exact_signflip_p_two_sided": signflip_two,
        "exact_wilcoxon_p_one_sided": exact_wilcoxon_p_one_sided(differences),
        "exact_sign_p_one_sided": exact_sign_p_one_sided(differences),
        "paired_t_statistic": t_statistic,
        "paired_t_p_one_sided": t_one,
        "paired_t_p_two_sided": t_two,
        "inference_scope": "paired training/null seeds on fixed confirmation data",
    }


def analyze(metrics: pd.DataFrame) -> pd.DataFrame:
    required_variants = {"baseline", "qcbm_prior", *NULL_CONTROLS}
    missing = required_variants - set(metrics["variant"])
    if missing:
        raise ValueError(f"Missing required variants: {sorted(missing)}")
    if metrics.duplicated(["seed", "variant"]).any():
        raise ValueError("Expected exactly one row per seed and variant")

    rows: list[dict[str, object]] = []
    bootstrap_seed = 20_261_009
    for metric in ("test_rmse", "empirical_dist_kl"):
        wide = metrics.pivot(index="seed", columns="variant", values=metric)
        family = f"qcbm_vs_null__{metric}"
        for control in NULL_CONTROLS:
            rows.append(
                comparison_row(
                    wide,
                    metric,
                    target="qcbm_prior",
                    comparator=control,
                    family=family,
                    bootstrap_seed=bootstrap_seed,
                )
            )
            bootstrap_seed += 1

    rmse = metrics.pivot(index="seed", columns="variant", values="test_rmse")
    for control in NULL_CONTROLS:
        rows.append(
            comparison_row(
                rmse,
                "test_rmse",
                target=control,
                comparator="baseline",
                family="null_vs_baseline__test_rmse",
                bootstrap_seed=bootstrap_seed,
            )
        )
        bootstrap_seed += 1

    results = pd.DataFrame(rows)
    results["holm_signflip_p_one_sided_within_family"] = results.groupby(
        "family", group_keys=False
    )["exact_signflip_p_one_sided"].transform(holm_adjust)
    results["holm_signflip_p_two_sided_within_family"] = results.groupby(
        "family", group_keys=False
    )["exact_signflip_p_two_sided"].transform(holm_adjust)
    results["significant_one_sided_0p05"] = (
        results["holm_signflip_p_one_sided_within_family"] < 0.05
    )
    results["significant_two_sided_0p05"] = (
        results["holm_signflip_p_two_sided_within_family"] < 0.05
    )
    qcbm_mask = results["family"].str.startswith("qcbm_vs_null__")
    results["holm_signflip_p_one_sided_qcbm_all_6"] = np.nan
    results["holm_signflip_p_two_sided_qcbm_all_6"] = np.nan
    results.loc[qcbm_mask, "holm_signflip_p_one_sided_qcbm_all_6"] = holm_adjust(
        results.loc[qcbm_mask, "exact_signflip_p_one_sided"]
    )
    results.loc[qcbm_mask, "holm_signflip_p_two_sided_qcbm_all_6"] = holm_adjust(
        results.loc[qcbm_mask, "exact_signflip_p_two_sided"]
    )
    return results


def build_summary(results: pd.DataFrame, metrics_path: Path) -> dict[str, object]:
    primary = results[results["family"] == "qcbm_vs_null__test_rmse"]
    secondary = results[results["family"] == "qcbm_vs_null__empirical_dist_kl"]
    null_baseline = results[results["family"] == "null_vs_baseline__test_rmse"]
    return {
        "source_metrics": str(metrics_path),
        "primary_endpoint": "test_rmse",
        "primary_hypothesis": "exact QCBM has lower RMSE than each null control",
        "primary_test": "exact paired sign-flip test on the mean difference",
        "multiplicity": "Holm correction across the three controls within each endpoint/family",
        "qcbm_rmse_beats_all_nulls_one_sided_holm_0p05": bool(
            primary["significant_one_sided_0p05"].all()
        ),
        "qcbm_rmse_beats_all_nulls_two_sided_holm_0p05": bool(
            primary["significant_two_sided_0p05"].all()
        ),
        "qcbm_kl_beats_all_nulls_one_sided_holm_0p05": bool(
            secondary["significant_one_sided_0p05"].all()
        ),
        "qcbm_kl_beats_all_nulls_two_sided_holm_0p05": bool(
            secondary["significant_two_sided_0p05"].all()
        ),
        "all_6_qcbm_endpoint_control_tests_one_sided_holm_0p05": bool(
            results.loc[
                results["family"].str.startswith("qcbm_vs_null__"),
                "holm_signflip_p_one_sided_qcbm_all_6",
            ].lt(0.05).all()
        ),
        "all_6_qcbm_endpoint_control_tests_two_sided_holm_0p05": bool(
            results.loc[
                results["family"].str.startswith("qcbm_vs_null__"),
                "holm_signflip_p_two_sided_qcbm_all_6",
            ].lt(0.05).all()
        ),
        "all_nulls_beat_baseline_rmse_one_sided_holm_0p05": bool(
            null_baseline["significant_one_sided_0p05"].all()
        ),
        "inference_scope": (
            "Training/null-seed sensitivity on one fixed MovieLens confirmation "
            "partition; not population or new-data significance."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = pd.read_csv(args.metrics)
    results = analyze(metrics)
    summary = build_summary(results, args.metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "null_control_significance.csv"
    json_path = args.out_dir / "null_control_significance_summary.json"
    results.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(results.to_string(index=False))
    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
