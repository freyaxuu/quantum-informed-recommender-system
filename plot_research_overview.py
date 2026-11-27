"""Plot saved corrected static-v1 results; no fitting or new test evaluation."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/qprior-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/static_v1_corrected/qiml_qprior_confirmation"
OUT = ROOT / "results/research_graphs"
ORDER = ["empirical_prior", "qcbm_prior", "finite_shot_qcbm_prior",
         "shuffled_prior", "uniform_prior", "random_prior"]
LABELS = dict(zip(ORDER, ["Empirical", "Exact QCBM", "QCBM (8,000 shots)",
                          "Shuffled", "Uniform", "Random"]))
COLORS = dict(zip(ORDER, ["#257b67", "#3066be", "#b86a16",
                          "#89919b", "#89919b", "#89919b"]))


def style(ax, title, xlabel):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=13)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(SOURCE / "summary.csv").set_index("variant")
    metrics = pd.read_csv(SOURCE / "metrics.csv")
    paired = pd.read_csv(SOURCE / "paired_seed_comparisons.csv")
    assert summary.loc[ORDER, "seeds"].eq(10).all()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "figure.facecolor": "#fafbfc", "axes.facecolor": "#fafbfc"})
    fig, axes = plt.subplots(3, 1, figsize=(11, 13))
    fig.subplots_adjust(left=.23, right=.96, top=.90, bottom=.14, hspace=.65)
    fig.suptitle("Does the learned prior help recommendation?", x=.04, y=.98,
                 ha="left", fontsize=20, fontweight="bold")
    fig.text(.04, .948, "Corrected static-v1 | MovieLens 100K | fixed confirmation split | 10 paired seeds",
             fontsize=10, color="#505b68")

    ax = axes[0]
    baseline = metrics[metrics.variant == "baseline"].set_index("seed").test_rmse
    means = []
    all_gains = []
    for y, variant in enumerate(ORDER):
        current = metrics[metrics.variant == variant].set_index("seed").test_rmse
        assert current.index.is_unique and set(current.index) == set(baseline.index)
        gains = (baseline - current.reindex(baseline.index)) * 1000
        mean = gains.mean()
        assert np.isclose(mean, summary.loc[variant, "mean_rmse_gain"] * 1000)
        means.append(mean)
        all_gains.extend(gains.tolist())
        ax.barh(y, mean, height=.58, color=COLORS[variant], alpha=.8)
        ax.scatter(gains, y + np.linspace(-.14, .14, len(gains)),
                   s=16, color="#253343", alpha=.55, zorder=3)
        ax.text(max(mean, gains.max()) + .04, y, f"{mean:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(6), [LABELS[v] for v in ORDER])
    ax.invert_yaxis()
    ax.axvline(0, color="#536170", lw=1)
    ax.set_xlim(min(0, min(all_gains)) - .12, max(all_gains) + .3)
    style(ax, "A  All priors help on average; null controls also help",
          "RMSE gain vs baseline (× 10⁻³) → better   |   dots = individual paired seeds")

    ax = axes[1]
    targets = ORDER[:3]
    nulls = ORDER[3:]
    export = []
    for group, target in enumerate(targets):
        for j, comparator in enumerate(nulls):
            row = paired[(paired.target_variant == target) &
                         (paired.comparator_variant == comparator)].iloc[0]
            mean, low, high = np.array([row.mean_rmse_improvement,
                                       row.rmse_bootstrap_95_low,
                                       row.rmse_bootstrap_95_high]) * 1000
            y = group * 4 + j
            ax.errorbar(mean, y, xerr=[[mean-low], [high-mean]], fmt="o",
                        color=COLORS[target], capsize=4, lw=2)
            ax.text(1.22, y, f"{int(row.rmse_winning_seeds)}/10", va="center", fontsize=9)
            export.append(row.to_dict())
    ys = [g*4+j for g in range(3) for j in range(3)]
    names = [f"{LABELS[t]} vs {LABELS[n]}" for t in targets for n in nulls]
    ax.set_yticks(ys, names, fontsize=9)
    ax.invert_yaxis()
    ax.axvline(0, color="#536170", lw=1, ls="--")
    ax.set_xlim(-.19, 1.40)
    ax.text(1.22, -1, "Wins", fontsize=9, fontweight="bold")
    style(ax, "B  Exact QCBM clears every null; finite shots remain uncertain",
          "RMSE(null) − RMSE(target) (× 10⁻³) → better   |   paired bootstrap 95% intervals")

    ax = axes[2]
    base_kl = summary.loc["baseline", "mean_empirical_dist_kl"]
    y = np.arange(6)
    kl_change = (summary.loc[ORDER, "mean_empirical_dist_kl"] - base_kl) * 1000
    ax.barh(y, kl_change, height=.58, color=[COLORS[v] for v in ORDER], alpha=.8)
    for i, delta in enumerate(kl_change):
        ax.text(delta+.13, i, f"+{delta:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, [LABELS[v] for v in ORDER])
    ax.invert_yaxis()
    ax.axvline(0, color="#536170", lw=1)
    ax.set_xlim(0, 9.4)
    style(ax, "C  Lower rating error does not imply better distribution matching",
          "Downstream empirical-reference KL − baseline KL (× 10⁻³) → worse")

    fig.text(.04, .036,
             "Interpretation: weak simulator result; exact-QCBM RMSE gain is only 0.089% of baseline.\n"
             "Intervals describe seed sensitivity on this fixed dataset, not population uncertainty.\n"
             "Legacy experiments had already used MovieLens 100K; independent replication is still needed.",
             fontsize=9, color="#505b68", linespacing=1.6)
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"static_v1_overview.{suffix}", dpi=180)
    pd.DataFrame(export).to_csv(OUT / "plotted_null_comparisons.csv", index=False)
    summary.loc[ORDER].to_csv(OUT / "plotted_summary.csv")
    (OUT / "README.md").write_text(
        "# Research overview graphs\n\n"
        "Reproduce with `python3 plot_research_overview.py` from the repository root "
        "(requires pandas and matplotlib). No models are trained and no confirmation is rerun.\n\n"
        "Source: `results/static_v1_corrected/qiml_qprior_confirmation/` "
        "(`metrics.csv`, `summary.csv`, `paired_seed_comparisons.csv`). "
        "See `STATIC_V1_CORRECTED_RESULTS.md` for protocol and limitations.\n\n"
        "A: mean paired RMSE gains with all ten seed observations. "
        "B: existing paired-seed bootstrap intervals for all three nulls. "
        "C: downstream empirical-reference KL changes, not QCBM fitting KL. "
        "Axis units are scaled by 1,000; the true effects are small.\n",
        encoding="utf-8")
    print(OUT / "static_v1_overview.png")


if __name__ == "__main__":
    main()
