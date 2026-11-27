#!/usr/bin/env python3
"""Report the completed V3 pilot, its ablations, uncertainty and latent diagnostics."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.temporal_qtp_v2.analyze_classical_gate import markdown_table  # noqa: E402


MAIN = ["M1", "M2", "M3", "M4_best", "M4_zero"]
LABELS = {"M1": "M1 Bag-of-History", "M2": "M2 GRU", "M3": "M3 Time-Aware GRU",
          "M4_best": "M4 GRU + Transition", "M4_zero": "M4 Zero-Transition Control"}


def combined_metrics(out, test_evaluated, models, selected):
    val = pd.read_csv(out / "validation_summary.csv").rename(columns={"rmse": "Val RMSE", "mae": "Val MAE"})
    result = val[["method", "Val RMSE", "Val MAE"]]
    if test_evaluated:
        test = pd.read_csv(out / "test_summary.csv").rename(columns={"rmse": "Test RMSE", "mae": "Test MAE"})
        result = result.merge(test[["method", "Test RMSE", "Test MAE"]], on="method", validate="one_to_one")
    else:
        result["Test RMSE"], result["Test MAE"] = np.nan, np.nan
    parameters = models.groupby("name")["parameters"].first().to_dict()
    parameters["M4_best"] = parameters[selected]
    for method in result["method"]:
        if method not in parameters:
            parameters[method] = parameters["M2" if method.startswith("M2") else "M3"]
    result["Parameters"] = result["method"].map(parameters)
    return result


def within_user_training_diagnostics(out, manifest):
    """Separate pooled latent spread from within-user change on saved train states."""
    source = json.loads((Path(manifest["source"]) / "run_manifest.json").read_text())
    ratings = pd.read_csv(Path(source["data_dir"]) / "u.data", sep="\t", header=None,
                          names=["user_id", "item_id", "rating", "timestamp"])
    rows = []
    for path in sorted((out / "artifacts").glob("M4*_training_latents_seed_*.npz")):
        method, seed = path.stem.split("_training_latents_seed_")
        with np.load(path) as arrays:
            states = arrays["states"].astype(np.float64)
            source_rows = ratings.iloc[arrays["sample_id"]]
        users = source_rows["user_id"].to_numpy()
        times = source_rows["timestamp"].to_numpy()
        unique_users, inverse = np.unique(users, return_inverse=True)
        counts = np.bincount(inverse)
        sums = np.zeros((len(unique_users), states.shape[1]))
        np.add.at(sums, inverse, states)
        centered = states - sums[inverse] / counts[inverse, None]
        pooled = float(states.var(axis=0).mean())
        within = float((centered ** 2).mean())
        left = np.flatnonzero((users[1:] == users[:-1]) & (times[1:] > times[:-1]))
        correlations = []
        for dim in range(states.shape[1]):
            a, b = centered[left, dim], centered[left + 1, dim]
            if len(a) > 2 and a.std() > 1e-10 and b.std() > 1e-10:
                correlations.append(float(np.corrcoef(a, b)[0, 1]))
        rows.append({"method": method, "seed": int(seed), "samples": len(states),
            "pooled_variance": pooled, "within_user_variance": within,
            "within_user_variance_fraction": within / max(pooled, 1e-20),
            "user_centered_lag_correlation": float(np.mean(correlations)) if correlations else np.nan,
            "scope": "saved training-only sample; adjacent sampled strict-time states"})
    table = pd.DataFrame(rows)
    table.to_csv(out / "training_within_user_diagnostics.csv", index=False)
    return table


def history_time_resolution(out, manifest, test_evaluated):
    """Describe timestamp ties without fitting any model or using target labels."""
    source = json.loads((Path(manifest["source"]) / "run_manifest.json").read_text())
    frame = pd.read_csv(Path(source["data_dir"]) / "u.data", sep="\t", header=None,
                        names=["user_id", "item_id", "rating", "timestamp"])
    frame["sample_id"] = np.arange(len(frame))
    frame = frame.sort_values(["user_id", "timestamp", "sample_id"], kind="stable").reset_index(drop=True)
    counts, unique_times = np.zeros(len(frame), dtype=int), np.zeros(len(frame), dtype=int)
    for positions in frame.groupby("user_id", sort=False).indices.values():
        positions = np.asarray(positions)
        timestamps = frame.iloc[positions]["timestamp"].to_numpy()
        starts = np.flatnonzero(np.r_[True, timestamps[1:] != timestamps[:-1]])
        for start, end in zip(starts, np.r_[starts[1:], len(positions)]):
            selected = positions[start:end]
            history = timestamps[max(0, start - manifest["config"]["window"]):start]
            counts[selected] = len(history)
            unique_times[selected] = len(np.unique(history))
    by_id = np.argsort(frame["sample_id"].to_numpy())
    counts, unique_times = counts[by_id], unique_times[by_id]
    with np.load(Path(manifest["source"]) / "artifacts/prior_seed_0.npz") as arrays:
        training_ids = np.r_[arrays["reference_sample_id"], arrays["calibration_sample_id"]]
    rows = []
    for split in (["train", "validation", "test"] if test_evaluated else ["train", "validation"]):
        if split == "train":
            ids = training_ids
        else:
            with np.load(out / "artifacts" / f"{split}_predictions.npz") as arrays:
                ids = arrays["sample_id"]
        multiple = counts[ids] > 1
        rows.append({"split": split, "targets": len(ids), "multi_token_histories": int(multiple.sum()),
            "fraction_multi_token_histories_one_timestamp": float((unique_times[ids][multiple] == 1).mean()),
            "fraction_multi_token_histories_with_any_tie": float((unique_times[ids][multiple] < counts[ids][multiple]).mean()),
            "mean_distinct_history_timestamps": float(unique_times[ids].mean())})
    result = pd.DataFrame(rows)
    result.to_csv(out / "history_time_resolution.csv", index=False)
    return result


def make_figures(out, evidence, weight_table, history, selected, subgroup):
    primary = evidence.loc[evidence["comparison"].isin(["order", "time", "dynamics"]) & (evidence["metric"] == "rmse")]
    primary = primary.set_index("comparison").loc[["order", "time", "dynamics"]]
    fig, axis = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    value = primary["gain"].to_numpy()
    low, high = primary["user_ci_low"].to_numpy(), primary["user_ci_high"].to_numpy()
    # Drawing intervals as segments also supports unusual small-bootstrap runs
    # whose percentile interval does not contain the point estimate.
    axis.hlines(np.arange(3), low, high, color="#216d8a", linewidth=2)
    axis.scatter(value, np.arange(3), color="#216d8a", zorder=3)
    axis.set_yticks(np.arange(3), ["Chronological order: M2 vs M1", "Historical time gaps: M3 vs M2", "Explicit dynamics: M4 vs M4 zero"])
    axis.axvline(0, color="#666666", linewidth=1)
    axis.set_xlabel("RMSE gain; positive favors the added temporal component")
    axis.set_title("Primary paired user-clustered 95% bootstrap intervals")
    axis.grid(axis="x", alpha=.2)
    fig.savefig(out / "primary_effects.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    weights = weight_table.sort_values("weight")
    axes[0].plot(weights["weight"], weights["Val RMSE"], "o-", label="Validation")
    if weights["Test RMSE"].notna().any():
        axes[0].plot(weights["weight"], weights["Test RMSE"], "s-", label="Test (descriptive)")
    axes[0].set(xlabel="Transition weight", ylabel="RMSE")
    axes[0].legend()
    axes[1].plot(weights["weight"], weights["latent_variance"], "o-", label="Latent variance")
    axes[1].plot(weights["weight"], weights["transition_prediction_mse"], "s-", label="Training transition MSE")
    axes[1].set(xlabel="Transition weight", ylabel="Diagnostic value")
    axes[1].legend()
    for axis in axes:
        axis.set_xscale("symlog", linthresh=.0005)
        axis.set_xticks(weights["weight"], [f"{value:g}" for value in weights["weight"]])
        axis.set_xlim(-.0001, 1.3)
    axes[1].set_yscale("symlog", linthresh=.001)
    axes[1].set_ylim(0, 1.3 * max(weights["latent_variance"].max(), weights["transition_prediction_mse"].max()))
    fig.suptitle("Transition-weight ablation; selection uses validation only")
    fig.savefig(out / "transition_ablation.png", dpi=170)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for method in ["M1", "M2", "M3", "M4_zero", selected]:
        curve = history.loc[history["method"] == method].groupby("epoch")["val_rmse"].mean()
        axis.plot(curve.index, curve, label=method)
    axis.set(xlabel="Epoch", ylabel="Mean validation RMSE", title="Matched training budgets")
    axis.legend(ncol=2)
    axis.grid(alpha=.2)
    fig.savefig(out / "validation_training_curves.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    group_labels = {
        "history_length": {0: "<10", 1: "10–29", 2: "30–99", 3: "100+"},
        "interaction_frequency": {0: "Low", 1: "Medium", 2: "High"},
        "user_activity": {0: "Low", 1: "Medium", 2: "High"},
        "target_time_gap": {0: "<1h", 1: "1h–1d", 2: "1–7d", 3: "7d+"},
    }
    for axis, grouping in zip(axes.ravel(), subgroup["axis"].unique()):
        chosen = subgroup.loc[(subgroup["axis"] == grouping) & (subgroup["metric"] == "rmse")]
        for (candidate, comparator), frame in chosen.groupby(["candidate", "comparator"], sort=False):
            frame = frame.sort_values("group")
            axis.plot(frame["group"], frame["gain"], "o-", label=f"{candidate} vs {comparator}")
            axis.fill_between(frame["group"], frame["user_ci_low"], frame["user_ci_high"], alpha=.10)
        axis.axhline(0, color="#777777", linewidth=1)
        axis.set(title=grouping.replace("_", " "), xlabel="Training-defined group", ylabel="RMSE gain")
        groups = sorted(chosen["group"].unique())
        axis.set_xticks(groups, [group_labels[grouping].get(int(group), str(group)) for group in groups])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Exploratory strata; shaded paired user intervals, no test-based selection")
    fig.savefig(out / "subgroup_effects.png", dpi=160)
    plt.close(fig)


def analyze(out):
    manifest = json.loads((out / "run_manifest.json").read_text())
    selection = json.loads((out / "selection_manifest.json").read_text())
    completion = json.loads((out / "completion.json").read_text())
    decision = json.loads((out / "decision.json").read_text())
    selected = selection["selected_positive_M4"]["name"]
    models = pd.read_csv(out / "model_runs.csv")
    metrics = combined_metrics(out, completion["test_evaluated"], models, selected)
    main = metrics.set_index("method").loc[MAIN].reset_index()
    main["Model"] = main["method"].map(LABELS)
    main = main[["Model", "Val RMSE", "Val MAE", "Test RMSE", "Test MAE", "Parameters"]]
    main.to_csv(out / "main_summary.csv", index=False)
    split = decision["evidence_split"]
    paired = pd.read_csv(out / f"{split}_paired_comparisons.csv")
    diagnostics = pd.read_csv(out / "training_latent_diagnostics.csv")
    within = within_user_training_diagnostics(out, manifest)
    time_resolution = history_time_resolution(out, manifest, completion["test_evaluated"])
    diagnostics = diagnostics.merge(within[["method", "seed", "within_user_variance", "within_user_variance_fraction", "user_centered_lag_correlation"]], on=["method", "seed"], validate="one_to_one")
    averaged_diagnostics = diagnostics.groupby("method", sort=False).agg(
        weight=("weight", "first"), latent_variance=("latent_variance", "mean"), effective_rank=("effective_rank", "mean"),
        within_user_variance=("within_user_variance", "mean"), within_user_fraction=("within_user_variance_fraction", "mean"),
        update_displacement=("observed_update_displacement", "mean"), transition_prediction_mse=("transition_prediction_mse", "mean"),
        lag_correlation=("latent_lag_autocorrelation", "mean"), user_centered_lag=("user_centered_lag_correlation", "mean"),
        displacement_error_correlation=("transition_displacement_squared_error_correlation", "mean"),
        collapsed_seeds=("collapsed", "sum")).reset_index()
    weight_table = averaged_diagnostics.merge(metrics, left_on="method", right_on="method", validate="one_to_one")
    weight_table["selected_positive"] = weight_table["method"] == selected
    weight_table.to_csv(out / "transition_ablation.csv", index=False)
    history_methods = ["M2", "M2_order_perturbed", "M2_shuffled_train", "M3", "M3_order_perturbed", "M3_shuffled_train"]
    time_methods = ["M2", "M3", "M3_constant_perturbed", "M3_gap_perturbed", "M3_constant_train", "M3_random_gap_train"]
    order_table = metrics.set_index("method").loc[history_methods].reset_index()
    time_table = metrics.set_index("method").loc[time_methods].reset_index()
    order_table.to_csv(out / "history_order_ablation.csv", index=False)
    time_table.to_csv(out / "time_gap_ablation.csv", index=False)
    runtime = models.groupby("name", sort=False).agg(parameters=("parameters", "first"),
        inference_parameters=("inference_parameters", "first"), auxiliary_parameters=("auxiliary_parameters", "first"),
        mean_runtime_seconds=("runtime_seconds", "mean"), mean_selected_epoch=("selected_epoch", "mean")).reset_index()
    runtime.to_csv(out / "parameter_runtime_summary.csv", index=False)
    primary = paired.loc[paired["comparison"].isin(["order", "time", "dynamics"])]
    lines = ["# V3 classical temporal dynamics pilot", "", f"**Recommendation: {decision['recommendation']}**", "",
        "Outcome classifications: " + "; ".join(decision["outcomes"]) + ".", "",
        "## Primary results", "", markdown_table(main), "",
        f"M4's nonzero weight selected on validation: {selection['selected_positive_M4']['weight']}; selected candidate `{selected}`. Allowing zero selects `{selection['selected_allowing_zero']['name']}`. No model or hyperparameter is selected from test scores.", "",
        "## Paired primary comparisons", "",
        "Positive gain means the named candidate improves on its comparator. For each interaction all comparisons preserve the same target item, rating and user. User-cluster bootstrap uses the same resampled users across training seeds; separate seed intervals measure training-seed sensitivity on this fixed data set. Neither interval captures joint uncertainty, and comparisons are not multiplicity adjusted.", "",
        markdown_table(primary.drop(columns=["comparison"])), "",
        "Matched-seed differences are saved in `validation_paired_seed_gains.csv` and, when evaluated, `test_paired_seed_gains.csv`. Full per-interaction error differences can be reconstructed from ignored `artifacts/*_predictions.npz` with their identical sample IDs.", "",
        "## What was held fixed", "",
        f"Five-seed defaults: {manifest['config']['seeds']}. Reuse the original V2 timestamp-block split, user/item mappings and known-item evaluation IDs: {manifest['split']['n_train_known']:,} training, {manifest['split']['n_val_known']:,} validation and {manifest['split']['n_test_known']:,} test examples. Strict causality violations: {manifest['strict_causality_violations']}. All V3 models are retrained on the same full training split, with common item embedding size {manifest['config']['embedding']}, hidden/latent size {manifest['config']['hidden']}, rating head, batch size {manifest['config']['batch_size']}, Adam learning rate {manifest['config']['learning_rate']}, weight decay {manifest['config']['weight_decay']}, and {manifest['config']['epochs']} epochs. Each restores its own minimum-validation-RMSE checkpoint. Gradient clipping is 5; metrics clip ratings to [1,5].", "",
        f"The older QTP-V2 reference has {manifest['original_reference_parameters']:,} parameters and trained on {manifest['original_reference_training_rows']:,} prefix-only events for 12 fixed epochs. It also used target-relative event ages. It is documented for provenance and is not a matched V3 performance comparator. M1/M2/M3 differ by only 32/48 encoder parameters. M4's zero and positive controls have identical architecture, initialization, minibatch order and budget. Auxiliary parameters are counted even when lambda is zero.", "",
        "Every model sees at most the same last 10 strictly earlier events. M1 pools them without positions or time, so its set is permutation-invariant but still selected by recency. Tied target peers never enter one another's histories. M3 time features are normalized historical inter-event gaps; no current target timestamp is an input. Earlier observed evaluation events may inform later predictions under the existing online protocol.", "",
        "Timestamp resolution of the shared causal windows:", "", markdown_table(time_resolution), "",
        "Within a historical timestamp tie, the stable interaction-ID order is a deterministic convention, not observed chronological precedence. A window whose events all share one timestamp has no resolved internal chronology. This limits what this data/window protocol can establish about order sensitivity.", "",
        "## History-order controls", "", markdown_table(order_table), "",
        "Chronologically trained model perturbations are evaluated separately from independently trained shuffled-history models. Every permutation contains only the original eligible past tokens. Historical gap travels with its item/rating when token order is perturbed. Use three fixed permutation replicates by default. Aggregate per-interaction squared/absolute loss across replicates, then compute RMSE/MAE; these are not ensemble predictions. Shuffled-trained checkpoints use validation replicate zero, while the table reports expected loss across all replicates. Individual replicate metrics and per-condition paired intervals are saved separately.", "",
        "## Time-gap controls", "", markdown_table(time_table), "",
        "Constant gap is zero after training-only normalization (the mean training log gap). Randomized gaps permute only eligible historical gaps while retaining items/ratings and target labels. Both evaluation-only perturbations and retrained controls are reported. Normalization statistics and their fit-event count are in `run_manifest.json`.", "",
        "## Transition weights and latent diagnostics", "",
        markdown_table(weight_table[["method", "weight", "Val RMSE", "Test RMSE", "Test MAE", "latent_variance", "transition_prediction_mse", "selected_positive"]]), "",
        markdown_table(averaged_diagnostics.drop(columns=["transition_prediction_mse"])), "",
        "The rating head uses the projected LayerNorm state. Transition loss therefore reaches the same encoder/representation used for rating prediction; the entire next-state target is stopped. A batch-variance floor supplements per-sample normalization. Report pooled and within-user latent variance separately: between-user variation alone is not evidence of temporal dynamics. Collapse flags use mean pooled variance below 1e-4 or effective rank below 2; within-user spread is an additional diagnostic rather than an independently tuned threshold.", "",
        "Observed-update displacement, auxiliary error and displacement/rating-error correlation use only a fixed training sample, at most 8,192 events per seed. Future observed ratings are never consumed for validation/test prediction or auxiliary targets. Validation/test latent diagnostics use only pre-target representations and strict-time consecutive timestamp-block states. Training user-centered lag uses adjacent sampled states and can skip intervening events; it is not a full-sequence autocorrelation estimate. Low auxiliary loss does not establish predictive usefulness.", "",
        "The auxiliary target is one observed GRU update from a truncated pre-target history, a local state of up to 11 events. Actual rating histories remain 10 events and exclude tied peers. Thus this pilot tests observed-update representation learning, not autonomous multi-step forecasting or an already deployable transition prior.", "",
        "## Strata", "",
        "Full eligible-history length, past interaction frequency, training-only user activity and target-time gap are analyzed in `*_subgroup_seed_metrics.csv` and `*_subgroup_paired.csv`. Quantile boundaries are fit on training only; exact boundaries are saved in the manifest. Target-time gap is reporting metadata only. Subgroup intervals use 500 user-cluster resamples by default and are exploratory, unadjusted and never used for model selection.", "",
        "## Model size and training runtime", "", markdown_table(runtime), "",
        f"Total trained models: {completion['models_trained']}; end-to-end runtime {completion['runtime_seconds']:.1f} seconds. The saved run configuration, source hashes, initialization hashes and training history preserve reproducibility. No quantum circuit was implemented or trained.", "",
        "## Research conclusions", ""]
    for comparison, question in [("order", "Does chronology improve over an unordered recent-history set?"),
                                 ("time", "Do historical elapsed-time features add value beyond the GRU?"),
                                 ("dynamics", "Does explicit transition learning improve its identical zero-weight control?")]:
        finding = decision["findings"][comparison]
        lines += [f"**{question}** Gain {finding['gain']:+.6f} RMSE, user-clustered 95% interval [{finding['user_ci_low']:+.6f}, {finding['user_ci_high']:+.6f}], positive in {finding['positive_seeds']}/{finding['seeds']} seeds. Credible/consistent gain: {finding['credible_consistent_gain']}; clears the prespecified working .001-RMSE practical screen: {finding['practically_meaningful']}.", ""]
    control_evidence = paired.loc[paired["comparison"].isin(["retrained_order", "retrained_constant_gap", "retrained_random_gap"])
                                 & (paired["metric"] == "rmse")]
    lines += ["Attribution checks using separately retrained controls:", "",
              markdown_table(control_evidence.drop(columns=["comparison", "metric"])), "",
              "A positive M3-versus-M2 result is an architecture comparison. Attribute it specifically to elapsed-time information only if real gaps also beat the constant/random-gap controls. Likewise, interpreting M2-versus-bag as a chronological effect requires the shuffled-trained control; perturbation sensitivity alone is insufficient. The outcome flags above follow the three prespecified primary comparisons, while these controls qualify their interpretation.", ""]
    lines += [f"Selected M4 noncollapsed across held-out seeds by the reported pooled criteria: {decision['noncollapsed_selected_M4']}. This is necessary diagnostic evidence, not sufficient evidence of useful dynamics.", "",
        "In this pilot distinguish three facts: a GRU can be sensitive to perturbing its learned input distribution, a real historical gap need not outperform a constant/randomized gap after retraining, and an auxiliary observed-update task can learn accurate nonconstant states without a credibly positive rating gain. Assess the separate controls and uncertainty before attributing a primary model difference to temporal information.", "",
        "## Decision and next steps", "", decision["recommendation"], ""]
    if decision["propose_future_quantum_transition_study"]:
        lines += ["Proposal only: fit 16 train-only clusters on current/next normalized latent states and four train-only candidate-item context clusters. A 16 x 16 x 4 joint distribution requires 10 qubits (1,024 basis states). Derive the conditional next-state table from that joint. First establish a matched smoothed empirical transition prior and capacity-matched classical conditional generator, holding the recommender fixed and comparing real, shuffled-order, static/occupancy, uniform and random targets. Condition only on information available before the target rating: current state and candidate-item context, never the observed future rating. Validate on an independently locked holdout and check rare-state conditional error before proposing quantum fitting. This pilot does not implement that proposal.", ""]
    else:
        lines += ["Keep quantum work paused. If only order is useful, investigate whether multi-step forecasting or cold-start adaptation creates a task where an explicit transition prior adds value. If historical gaps help, test time-conditioned dynamics classically. If neither effect survives the controls, report a negative result for this configuration rather than adding model complexity.", ""]
    lines += ["## Limits", "",
        "This is a controlled diagnostic pilot, not a benchmark optimization or independent confirmation. Validation selects both checkpoints and transition weight, MovieLens test rows have already been inspected in earlier work, only five model seeds and three perturbation draws are used, and architecture/head/optimizer/window choices were held fixed rather than separately tuned. Bag-versus-GRU differences can still reflect inductive bias or optimization; test-time perturbation is a distribution shift and does not by itself prove benefit from training on chronology. Distinguish statistical consistency, practical magnitude, noncollapsed states and actual out-of-sample predictive value. A quantum generator cannot repair a missing classical transition benefit.", ""]
    lines += ["## Figures and verification", "",
        "Figures: `primary_effects.png`, `transition_ablation.png`, `validation_training_curves.png`, and `subgroup_effects.png`. `verification.json` records the completed run's source, initialization, metric reconstruction and evaluation-ID checks. Nine targeted unit checks passed before the pilot.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))
    history = pd.read_csv(out / "training_history.csv")
    subgroup = pd.read_csv(out / f"{split}_subgroup_paired.csv")
    make_figures(out, paired, weight_table, history, selected, subgroup)
    print(out / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    analyze(parser.parse_args().out_dir)
