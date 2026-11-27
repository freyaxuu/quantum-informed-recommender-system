#!/usr/bin/env python3
"""Render the saved classical E2/E4 evidence without retraining or selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def markdown_table(frame: pd.DataFrame) -> str:
    def fmt(value):
        if isinstance(value, float):
            return "—" if pd.isna(value) else f"{value:.6f}"
        return str(value)
    rows = ["| " + " | ".join(frame.columns) + " |",
            "| " + " | ".join("---" for _ in frame.columns) + " |"]
    rows.extend("| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def analyze(out: Path):
    manifest = json.loads((out / "run_manifest.json").read_text())
    selection = json.loads((out / "selection_manifest.json").read_text())
    completion = json.loads((out / "completion.json").read_text())
    distribution = pd.read_csv(out / "distribution_diagnostics.csv")
    states = pd.read_csv(out / "state_diagnostics.csv")
    selected = pd.DataFrame(selection["selected_positive_prior"].values())
    zero_allowed = pd.DataFrame(selection["selected_allowing_zero"].values())
    cfg = manifest["config"]
    evidence_split = "test" if completion["test_evaluated"] else "validation"
    evidence = pd.read_csv(out / f"{evidence_split}_paired_comparisons.csv")
    primary = evidence.loc[evidence["comparator"] == "E2_no_prior"].iloc[0]
    if primary["rmse_gain"] > 0 and primary["user_ci_low"] > 0:
        verdict = "E4 improves mean RMSE over E2 with a positive user-cluster interval in this experiment. Check all nulls and replication before interpreting this as a temporal result."
    elif primary["rmse_gain"] > 0:
        verdict = "E4 shows a small positive mean RMSE trend over E2, but the user-cluster interval includes zero. Useful rating improvement is not yet established; the classical gate remains closed."
    else:
        verdict = "E4 does not improve mean RMSE over E2 in this configuration. The classical gate remains closed."
    lines = ["# Classical QTP gate: E2 versus E4", "",
        verdict, "",
        "This experiment tests whether empirical temporal-prior regularization improves an identical no-prior correction model. No quantum circuit was trained.", "",
        f"Matched seeds: {manifest['seeds']}. Frozen reference GRU: {manifest['reference_rows']:,} chronological prefix rows, {cfg['reference_epochs']} epochs. Prior and correction-head fitting: {manifest['calibration_head_rows']:,} held-out outer-training suffix rows, {cfg['head_epochs']} head epochs. Validation: {manifest['validation_rows']:,} common rows; test: {manifest['test_rows']:,} common rows.", "",
        f"Window {cfg['window']}; GRU hidden size {cfg['hidden']}; item embedding {cfg['embedding']}; {cfg['states']} train-fitted states; {cfg['bins']} calibration-fitted residual bins. E2 and all prior variants have the same 545-parameter correction head under the default 16/16 dimensions. Histories use strictly earlier timestamps and may include previously observed evaluation ratings. Reference weights, state centers, bin edges, and priors remain frozen.", "",
        "## Validation-only selection", "",
        "Every candidate restores its own minimum-validation-RMSE epoch. One configuration per variant is selected by mean validation RMSE across matched seeds. The following table forces positive lambda for prior families; a separate zero-allowed search follows.", "",
        markdown_table(selected[["variant", "strength", "tau", "alpha", "rmse"]]), "",
        "Selection including lambda zero:", "",
        markdown_table(zero_allowed[["variant", "strength", "tau", "alpha", "rmse"]]), ""]
    for split in (["validation", "test"] if completion["test_evaluated"] else ["validation"]):
        summary = pd.read_csv(out / f"{split}_summary.csv")
        comparisons = pd.read_csv(out / f"{split}_paired_comparisons.csv")
        primary = comparisons.loc[comparisons["comparator"] == "E2_no_prior"].iloc[0]
        gate = json.loads((out / f"{split}_gate.json").read_text())
        lines.extend([f"## {split.title()} results", "", markdown_table(summary), "",
            f"E4 gain over E2: {primary['rmse_gain']:+.8f} RMSE; user-clustered 95% interval [{primary['user_ci_low']:+.8f}, {primary['user_ci_high']:+.8f}]; paired-seed 95% interval [{primary['seed_ci_low']:+.8f}, {primary['seed_ci_high']:+.8f}]; positive in {int(primary['positive_seeds'])}/{int(primary['n_seeds'])} seeds.", "",
            "Positive gain means E4 is better. User-cluster resampling shares each user draw across fitted seeds. Separate seed resampling measures training-seed sensitivity on the fixed data set; neither interval combines both uncertainty sources. Intervals are exploratory and unadjusted for multiple comparisons.", "",
            markdown_table(comparisons.drop(columns=["candidate"])), "",
            f"Classical screen passed: **{gate['classical_screen_pass']}**. {gate['reason']}", ""])
    lines.extend(["## Does the conditional table carry information?", "",
        f"All seeds use {int(states['distinct_calibration_states'].min())}–{int(states['distinct_calibration_states'].max())} calibration states out of {cfg['states']}; the maximum number of empty calibration states is {int(states['empty_calibration_states'].max())}.", "",
        markdown_table(distribution), "",
        "Positive validation NLL gain indicates that conditioning on frozen history states predicts held-out residual bins better than the history-independent marginal. This can coexist with no useful E2-to-E4 rating improvement: the KL loss acts on a scalar correction's soft bin distribution, and distributional information need not improve point predictions. In-sample mutual information alone is not evidence of generalization.", "",
        "## Interpretation and limits", "",
        "The first requirement is a reproducible E4 advantage over E2. A stronger temporal claim additionally requires an advantage over E7 and disrupted-association controls. The implemented permutation preserves state counts and residual frequencies but does not rebuild shuffled user histories; it cannot establish chronological specificity. A rebuilt within-user shuffled-order experiment is still required before any quantum work.", "",
        "This is an initial classical gate. It deliberately uses a prefix-only reference to obtain held-out training residuals, shares validation between checkpoint and hyperparameter selection, and uses MovieLens rows already examined by older experiments. A negative rating result rejects this configuration, not every possible temporal prior. Do not claim quantum advantage or start QCBM optimization from this experiment.", "",
        f"Runtime: {completion['runtime_seconds']:.1f} seconds. Test evaluated after the saved selection lock: {completion['test_evaluated']}. See `run_manifest.json` for source/split fingerprints, settings and library versions; `validation_search.csv` for every candidate; `*_paired_comparisons.csv` for paired statistics. Binary prediction and checkpoint artifacts are local and ignored by Git.", ""])
    (out / "REPORT.md").write_text("\n".join(lines))
    print(out / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    analyze(parser.parse_args().out_dir)
