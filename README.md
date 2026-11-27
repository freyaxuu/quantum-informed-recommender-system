# Q-Prior

Research experiments on learned priors for MovieLens recommendation. The main
question is whether a Quantum Circuit Born Machine (QCBM) can approximate a useful
empirical prior and preserve its benefit in a downstream recommender.

The research sequence is **classical prior discovery → null-control checks →
QCBM fitting → frozen-prior recommender evaluation**. This repository is an
experimental workspace, and the current evidence does not establish quantum
advantage or hardware readiness.

## Current evidence

The primary static result uses the corrected four-way chronological protocol,
separate checkpoint and hyperparameter validation, and ten paired seeds.

| Static Table 1 variant | Confirmation RMSE ↓ |
|---|---:|
| MF baseline | 1.022014 |
| Empirical conditional residual prior | 1.021235 |
| Exact QCBM prior | 1.021105 |
| 8,000-shot QCBM prior | 1.020676 |
| Shuffled prior | 1.021372 |
| Uniform prior | 1.021354 |
| Random prior | 1.021300 |

The exact QCBM uses 12 qubits, six layers and 216 parameters to approximate a
16 × 16 × 16 empirical table. It preserves 116.7% of the empirical RMSE gain
and beats all three nulls in the paired-seed comparisons. Its absolute gain is
only about 0.089% of baseline RMSE. The finite-shot mean is better, but its
paired RMSE interval against the random null crosses zero. Ranking metrics are
mixed, and empirical-reference KL worsens versus baseline even for the empirical
prior, so distribution-gain preservation is undefined.

See the [verified Table 1 reproduction guide](REPRODUCE_STATIC_TABLE1.md),
[per-seed confirmation results](results/static_v1_corrected/qiml_qprior_confirmation/metrics.csv)
and [paired comparisons](results/static_v1_corrected/qiml_qprior_confirmation/paired_seed_comparisons.csv).
Older 12 × 16 and 24 × 24 runs remain historical records.

Later experiments investigate where a stronger classical signal might come from:

| Experiment | Finding | Evidence |
|---|---|---|
| Static SBERT extension | Neither semantic residual prior survives every null control; no new QCBM was trained. | [Report](results/static_v1_sbert/REPORT.md) |
| Temporal residual prior T1 | The real prior worsens RMSE versus MF and fails the classical gate. | [Report](results/temporal_prior_t1/REPORT.md) |
| Supervised temporal V2 | Classical temporal features help within its protocol; the parameter-matched PQC does not beat the classical model. This is a residual regressor, not a learned generative prior. | [Final paired summary](results/temporal_v2/stage4/paired_5seed/summary.csv) |
| QTP-V2 classical prior gate and follow-up | Real conditional priors improve distribution diagnostics, but rating gains do not robustly beat shuffled/static controls. No new QCBM was trained. | [Gate](results/temporal_qtp_v2/classical_gate_5seeds/REPORT.md), [follow-up](results/temporal_qtp_v2/classical_followup_5seeds/REPORT.md) |
| V3 classical dynamics | An unordered recent-history bag has the best mean RMSE. Explicit transition learning has an uncertain positive trend; its user and seed intervals cross zero. | [Report](results/temporal_dynamics_v3/pilot_5seeds/REPORT.md) |

These experiments use different splits, training budgets and prediction policies;
their absolute RMSE values are not a common leaderboard. MovieLens test rows
have been examined across earlier experiments. The static result is an internal
confirmation, and later extensions are exploratory. Stronger claims require new
untouched data or a holdout locked before project-wide analysis. Prior discovery
remains the bottleneck; the current temporal-prior evidence is a **NO-GO for new
QCBM training**.

## Setup and data

Run commands from the repository root. The project targets Python 3.12:

```bash
conda create -n qprior python=3.12
conda activate qprior
python -m pip install -r requirements.txt
python -m pip install pytest
```

Put the standard MovieLens 100K dataset under `data/ml-100k/`, including
`u.data` and `u.item`. Dataset files are excluded from Git.

For the downstream-only replay of the saved static prior, the reproduction guide
also documents the verified NumPy/pandas environment. Historical dependency pins
are not a complete record of the original training environment.

The optional SBERT extension additionally needs:

```bash
python -m pip install -r experiments/static_v1_sbert/requirements.txt
```

It expects `data/movies_with_synopsis_complete.csv`, which is not distributed
here. Its source provenance still needs documentation; MovieLens alone is
insufficient to reproduce that extension. The SBERT model/cache is downloaded
during preparation and stays local.

## Code and reproduction

| Entry point | Purpose |
|---|---|
| `qiml_prior_experiments.py` | Static empirical-prior discovery and shared MF implementation |
| `svd_prior_search.py` | Validation-only baseline, grouping and prior-loss search |
| `rebuild_static_table1_prior.py` | Rebuild the frozen Table 1 empirical prior |
| `train_winning_qprior.py` | Fit a QCBM after a classical prior passes its gate |
| `evaluate_qprior_recommender.py` | Verify provenance and evaluate the frozen static configuration |
| `train_rating_qprior.py` | Standalone train-only global rating-distribution QCBM |
| `temporal_qiml_experiments.py` | Earlier temporal residual-prior discovery |
| `state_transition_recommender.py`, `state_transition_hyperparam_search.py` | Markov-state auxiliary-task and transition-prior experiments |
| [Temporal T1](experiments/temporal_prior_t1.py) | Temporal prior on the corrected static split |
| [Temporal V2](experiments/temporal_v2/README.md) | Supervised classical/PQC temporal residual regressors |
| [QTP-V2](experiments/temporal_qtp_v2/README.md) | Frozen-GRU empirical-prior gate and classical controls |
| [V3 dynamics](experiments/temporal_dynamics_v3/README.md) | Matched history-order, elapsed-time and transition-learning comparisons |
| [Static SBERT](experiments/static_v1_sbert/README.md) | Semantic residual priors and additive classical comparator |

Start with [REPRODUCE_STATIC_TABLE1.md](REPRODUCE_STATIC_TABLE1.md) to replay
the saved static result without rerunning the hyperparameter search. Use a new
output directory for each run; confirmation evaluators reject existing outputs.
Running more experiments on the same confirmation rows does not create an
independent holdout.

Small classical pipeline checks, without test evaluation:

```bash
python experiments/temporal_qtp_v2/run_classical_gate.py \
  --out_dir results/temporal_qtp_v2/smoke_readme \
  --seeds 0 --reference_epochs 2 --head_epochs 2 \
  --lambdas 0.01 --temperatures 0.1

python experiments/temporal_dynamics_v3/run.py \
  --out_dir results/temporal_dynamics_v3/smoke_readme --seeds 0 --epochs 2
```

The QTP follow-up loads frozen artifacts from an earlier gate run. Its full
reproduction therefore requires running that gate first; local binary artifacts
are not included in this update. Per-experiment READMEs describe full runs,
selection rules, controls and limitations.

## Tests and analysis tools

```bash
python -m pytest -q tests experiments/temporal_v2/test_temporal_v2.py
```

The tests cover chronological splits, checkpoint restoration, causal histories,
matched controls, gradients and model shapes. Quantum checks require PennyLane
and Torch; optional sentence-transformer inference is not exercised by unit tests.

`analyze_null_control_significance.py` computes paired null-control statistics.
`plot_research_overview.py` plots the saved static results, and
`draw_qcbm_qiskit.py` verifies and draws the saved circuit. Circuit drawing also
needs `pylatexenc` (`python -m pip install pylatexenc`).

Keep raw data, cached embeddings, per-interaction binary features, local model
checkpoints and smoke outputs outside commits. Published summaries retain seeds,
hyperparameters and selection/provenance records under `results/`.
