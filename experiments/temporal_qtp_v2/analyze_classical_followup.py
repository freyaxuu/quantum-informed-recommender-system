#!/usr/bin/env python3
"""Create a report and uncertainty plot from a completed classical follow-up."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .analyze_classical_gate import markdown_table
except ImportError:
    from analyze_classical_gate import markdown_table


PRIMARY = [("real_KL", "E2"), ("real_KL", "shuffled_KL_matched"),
           ("real_KL", "shuffled_KL_tuned"), ("real_KL", "static_KL_matched"),
           ("real_KL", "static_KL_tuned"), ("real_KL", "marginal_KL"),
           ("real_direct", "reference"), ("real_direct", "E2"), ("real_direct", "real_KL"),
           ("real_direct", "static_direct"), ("real_direct", "shuffled_direct"),
           ("real_direct", "marginal_direct")]


def primary_rows(comparisons, metric):
    return pd.concat([comparisons.loc[(comparisons["candidate"] == left)
        & (comparisons["comparator"] == right) & (comparisons["metric"] == metric)]
        for left, right in PRIMARY], ignore_index=True)


def information_summary(frame):
    frame = frame.copy()
    frame["p_le_005"] = (frame["monte_carlo_p"] <= .05).astype(int)
    return frame.groupby(["state_kind", "permutation_kind"], sort=False).agg(
        observed_mi=("observed_mi_nats", "mean"), H_bin_given_state=("conditional_entropy_nats", "mean"),
        null_mi=("permutation_mean_mi", "mean"), adjusted_mi=("observed_minus_permutation_mean", "mean"),
        seeds_p_le_005=("p_le_005", "sum"), seeds=("seed", "nunique")).reset_index()


def analyze(out):
    manifest = json.loads((out / "run_manifest.json").read_text())
    selected = json.loads((out / "selection_manifest.json").read_text())
    completed = json.loads((out / "completion.json").read_text())
    decision = json.loads((out / "recommendation.json").read_text())
    split = "test" if completed["test_evaluated"] else "validation"
    evidence = pd.read_csv(out / f"{split}_paired_comparisons.csv")
    summary = pd.read_csv(out / f"{split}_summary.csv").set_index("method")
    primary = primary_rows(evidence, "rmse")
    key = primary.loc[(primary["candidate"] == "real_KL") & (primary["comparator"] == "E2")].iloc[0]
    lines = ["# QTP-V2 focused classical validation", "", f"**Recommendation: {decision['recommendation']}.**", "",
        f"Real E4/KL versus E2: {key['gain']:+.8f} {split} RMSE gain; user-clustered 95% interval [{key['user_ci_low']:+.8f}, {key['user_ci_high']:+.8f}]. No QCBM was trained.", "",
        "## Frozen experimental protocol", "",
        f"Matched source seeds: {manifest['seeds']}. Load original reference GRUs, state centers, residual bins, E2/E4 and null heads from `{manifest['source']}`. Preserve {manifest['reference_rows']:,} reference-prefix rows, {manifest['calibration_rows']:,} held-out calibration/head rows, {manifest['validation_rows']:,} validation examples and {manifest['test_rows']:,} test examples. Source checksums, split/history fingerprints and prediction-reproduction audits are saved with this run.", "",
        "The chronological shuffle moves whole training events within each user's existing timestamp slots and rebuilds strictly causal synthetic histories. Original calibration target identities and real-history reference residuals stay fixed, exactly preserving the residual marginal. No validation/test history is shuffled. The frozen GRU and original centers map the artificial histories to training states; downstream head inputs stay real and unchanged.", "",
        "The static representation averages a user's reference-prefix hidden states and maps the result to the original centers. Its latest source timestamp strictly precedes every calibration/validation/test target. Each user's state then remains fixed. This controls for coarse user information without exposing the calibration suffix to its own early predictions.", "",
        "Direct correction adds beta times the table's expected residual using the original bin centers. Every direct family uses the same beta grid, including zero. KL controls use the original lambda/temperature grid, including E2 as zero. Matched KL settings reuse the exact original E4 setting; tuned controls select their own validation winner. Selection for all new heads and strengths was saved before test extraction/scoring. Original E2/E4 were not retuned.", "",
        "## Selected settings", ""]
    settings = []
    for method, selection in selected["selections"].items():
        if selection["kind"] in ("direct", "new_KL"):
            settings.append({"method": method, "strength": selection.get("beta", selection.get("strength")),
                "tau": selection.get("tau", 0), "key": selection.get("key", "")})
    lines += [markdown_table(pd.DataFrame(settings)), "",
        f"Original real E4: lambda={selected['original_E4']['strength']}, tau={selected['original_E4']['tau']}, smoothing={selected['original_E4']['alpha']}. Smoothing, bins and centers remain fixed for every new family.", ""]
    for current in (["validation", "test"] if completed["test_evaluated"] else ["validation"]):
        metrics = pd.read_csv(out / f"{current}_summary.csv")
        comparisons = pd.read_csv(out / f"{current}_paired_comparisons.csv")
        lines += [f"## {current.title()} metrics", "", markdown_table(metrics), "",
            "`prior_nll` is the frozen table's likelihood of the original reference residual bin; smaller is better. E2/reference have no prior, so their NLL column explicitly uses the common marginal as a diagnostic reference. Direct and KL integration using the same table have identical prior NLL. `softbin_nll` evaluates the predicted scalar correction's soft-bin distribution at the original E4 temperature for every method; it is not a calibrated likelihood.", "",
            f"### Paired {current} RMSE gains", "",
            "Positive gain means the named candidate is better. The same user draw is shared across training seeds. Seed intervals condition on the fixed data set; user intervals condition on these fitted seeds. Neither combines both sources of uncertainty. All per-interaction squared-error, absolute-error, prior-NLL and soft-bin-NLL differences and intervals are saved in the paired CSV.", "",
            markdown_table(primary_rows(comparisons, "rmse").drop(columns=["metric"])), "",
            f"### Paired {current} MAE gains", "",
            markdown_table(primary_rows(comparisons, "mae").drop(columns=["metric"])), "",
            f"### Paired {current} conditional NLL gains", "",
            markdown_table(primary_rows(comparisons, "prior_nll").drop(columns=["metric"])), ""]
    for current in ("calibration", "validation"):
        info = pd.read_csv(out / f"{current}_information.csv")
        lines += [f"## {current.title()} information estimates (nats)", "",
                  markdown_table(information_summary(info)), ""]
    lines += ["`observed_mi` is plug-in I(state; residual_bin); the `real_given_static` row is I(real_state; bin | static_state). The conditional-entropy column for that row is H(bin | real_state, static_state). Global permutations estimate finite-sample null association; within-user permutations additionally retain every user's residual frequencies. Negative observed-minus-null estimates are retained. A global-permutation excess can arise from static user differences. Within-user excess is a stronger diagnostic but still does not prove a causal ordering effect. Permutation Monte Carlo p-values are not combined across seeds, corrected for multiple comparisons, or valid causal tests for arbitrary dependent sequences. No test data fit any MI estimator or baseline.", "",
              "## Interpretation", ""]
    def describe(left, right, label):
        row = evidence.loc[(evidence["candidate"] == left) & (evidence["comparator"] == right)
                           & (evidence["metric"] == "rmse")].iloc[0]
        resolved = "positive user interval" if row["user_ci_low"] > 0 else ("negative user interval" if row["user_ci_high"] < 0 else "user interval crosses zero")
        return f"{label}: {row['gain']:+.8f} RMSE gain, [{row['user_ci_low']:+.8f}, {row['user_ci_high']:+.8f}] ({resolved})."
    lines.extend([describe("real_KL", "shuffled_KL_tuned", "Chronological ordering beyond the shuffled prior"), "",
        describe("real_KL", "static_KL_tuned", "Evolving state beyond prefix-only static user state"), "",
        describe("real_direct", "reference", "Information usable through a direct conditional-mean correction"), "",
        describe("real_direct", "real_KL", "Direct correction compared with the existing KL head"), "",
        f"Direct real-prior {split} RMSE is {summary.loc['real_direct', 'rmse']:.6f}, versus {summary.loc['real_KL', 'rmse']:.6f} for the existing KL head and {summary.loc['E2', 'rmse']:.6f} for E2. This comparison separates prior-integration behavior from the large benefit of learning the correction head itself. The direct diagnostic is limited by frozen bins, smoothing, coarse state conditioning, and its scalar strength; it cannot establish that all alternative integrations will fail.", "",
        f"Direct real-prior {split} MAE is {summary.loc['real_direct', 'mae']:.6f}, versus {summary.loc['reference', 'mae']:.6f} for the reference and {summary.loc['E2', 'mae']:.6f} for E2. An RMSE gain therefore needs to be assessed alongside the absolute-error result.", "",
        f"The prespecified working practical threshold is {manifest['minimum_practical_rmse_gain']:.6f} RMSE versus E2 (approximately 0.1% at RMSE 1). It is a transparent research screen, not a universal cutoff. The full go/no-go criteria and per-method outcomes are in `recommendation.json`.", "",
        "## Remaining uncertainty and next action", "",
        "Preserve this as an exploratory classical result. The test set was already inspected by earlier experiments, validation selects both epochs and hyperparameters, intervals are unadjusted for multiplicity, only five model seeds and one chronological shuffle per seed were used, and the static control is one particular prefix-only representation. Bin-center quantization and smoothing can bias direct conditional means. A stronger temporal claim needs a practically larger improvement that survives all controls, repeated shuffle draws and independent data or a newly locked holdout. These limitations are not resolved by fitting a quantum generator to the same table.", "",
        f"No reference model, cluster center or bin boundary was retrained. Runtime: {completed['runtime_seconds']:.1f} seconds. Tests and full reproduction audits are described in the handoff. Reproduce the run using `run_classical_followup.py` and regenerate this report using `analyze_classical_followup.py`.", ""])
    nll_evidence = evidence.loc[(evidence["candidate"] == "real_KL") & (evidence["metric"] == "prior_nll")]
    information_text = []
    for control in ("shuffled_KL_matched", "static_KL_matched"):
        row = nll_evidence.loc[nll_evidence["comparator"] == control].iloc[0]
        information_text.extend([f"Real-prior conditional NLL gain over {control}: {row['gain']:+.6f} nats/interaction, user-clustered 95% interval [{row['user_ci_low']:+.6f}, {row['user_ci_high']:+.6f}]. This measures held-out residual-distribution information, which need not translate into better scalar rating corrections.", ""])
    validation_info = pd.read_csv(out / "validation_information.csv")
    real_info = validation_info.loc[(validation_info["state_kind"] == "real") & (validation_info["permutation_kind"] == "within_user")]
    info_mean = real_info["observed_minus_permutation_mean"].mean()
    information_text.extend([f"On validation, real-state MI exceeds the within-user permutation mean by only {info_mean:.6f} nats on average. {int((real_info['monte_carlo_p'] <= .05).sum())}/{len(real_info)} matched seeds have Monte Carlo p <= .05; {int((real_info['observed_minus_permutation_mean'] < 0).sum())}/{len(real_info)} have negative excess. Much of the larger global-permutation excess is compatible with user-level differences. Together with the conditional NLL result, this supports some distributional association, with uncertain chronological specificity and no robust added rating value.", ""])
    insertion = lines.index("## Remaining uncertainty and next action")
    lines[insertion:insertion] = information_text
    (out / "REPORT.md").write_text("\n".join(lines))
    plot_rows = primary.iloc[:6].iloc[::-1]
    fig, axis = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    gains = plot_rows["gain"].to_numpy()
    errors = np.stack((gains - plot_rows["user_ci_low"], plot_rows["user_ci_high"] - gains))
    labels = [f"{row.candidate} vs {row.comparator}" for row in plot_rows.itertuples()]
    axis.errorbar(gains, np.arange(len(gains)), xerr=errors, fmt="o", color="#266a8c", capsize=4)
    axis.axvline(0, color="#666666", linewidth=1)
    axis.set_yticks(np.arange(len(labels)), labels)
    axis.set_xlabel("RMSE gain (positive favors real temporal prior)")
    axis.set_title(f"{split.title()}: paired user-clustered 95% bootstrap intervals")
    axis.grid(axis="x", alpha=.2)
    fig.savefig(out / "paired_rmse_intervals.png", dpi=160)
    plt.close(fig)
    print(out / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    analyze(parser.parse_args().out_dir)
