# T1 classical temporal residual-prior report

## Protocol

T1 tests `P(B_t | S_{t-1}, C_i)` with no quantum model. It reuses the corrected
static-v1 four-way split and MF trainer. Checkpoint validation selects epochs;
selection validation chooses smoothing, backoff, and KL/MMD weights; confirmation
is read only after the selection manifest is frozen.

The history is a strict timestamp prefix. Earlier observed checkpoint, selection,
and confirmation interactions are admitted to later histories during sequential
evaluation, matching temporal-v2. Same-timestamp events never enter one another's
history. Empty histories use the zero vector; short histories use all available
events up to `L=10`. The decay is `rho=0.8` with the newest event
weighted by one, and T1 uses the requested weighted sum.

Split counts and all four SHA-256 fingerprints match the corrected static-v1
selection manifest. PCA, both state K-means fits, item clustering, residual bins,
and every empirical probability table are fitted from training interactions only.

## Frozen selection

- Smoothing alpha: `0.5`
- Backoff threshold: `5`
- `lambda_KL`: `0.01`
- `lambda_MMD`: `0.05`
- `soft_tau`: `0.15`
- State configuration: `L=10`, `K_S=8`, `K_I=8`, `K_B=8`

## Confirmation summary

| method | mean_rmse | std_rmse | mean_mae | mean_rmse_gain_vs_mf | std_paired_rmse_gain_vs_mf | winning_seeds_vs_mf |
|---|---|---|---|---|---|---|
| mf_baseline | 1.022014 | 0.002467 | 0.812405 | 0.000000 | 0.000000 | 0.000000 |
| static_empirical_prior | 1.021699 | 0.002493 | 0.812061 | 0.000315 | 0.000097 | 10.000000 |
| state_agnostic_prior | 1.022304 | 0.002485 | 0.812638 | -0.000290 | 0.000105 | 0.000000 |
| real_temporal_prior | 1.022276 | 0.002484 | 0.812606 | -0.000262 | 0.000115 | 0.000000 |
| shuffled_history_prior | 1.022286 | 0.002481 | 0.812618 | -0.000272 | 0.000097 | 0.000000 |
| shuffled_mapping_prior | 1.022330 | 0.002492 | 0.812694 | -0.000316 | 0.000112 | 0.000000 |
| uniform_prior | 1.022385 | 0.002470 | 0.812703 | -0.000371 | 0.000106 | 0.000000 |
| random_prior | 1.022443 | 0.002573 | 0.812742 | -0.000429 | 0.000242 | 0.000000 |

## Paired comparisons

The difference is comparator RMSE minus real-temporal RMSE, so positive values
favor the real temporal prior. Bootstrap intervals and exact sign-flip tests
quantify seed-level variation on this one fixed data partition; they do not
establish population-level or cross-dataset significance. Holm correction is
applied across the seven prespecified comparisons.

| comparator | mean_rmse_advantage_other_minus_real | bootstrap_ci95_low | bootstrap_ci95_high | raw_sign_flip_p | holm_adjusted_p | winning_seeds |
|---|---|---|---|---|---|---|
| mf_baseline | -0.000262 | -0.000329 | -0.000194 | 0.001953 | 0.013672 | 0.000000 |
| static_empirical_prior | -0.000577 | -0.000643 | -0.000508 | 0.001953 | 0.013672 | 0.000000 |
| state_agnostic_prior | 0.000028 | 0.000019 | 0.000037 | 0.001953 | 0.013672 | 10.000000 |
| shuffled_history_prior | 0.000009 | -0.000007 | 0.000027 | 0.351562 | 0.351562 | 5.000000 |
| shuffled_mapping_prior | 0.000054 | 0.000028 | 0.000080 | 0.005859 | 0.017578 | 9.000000 |
| uniform_prior | 0.000109 | 0.000093 | 0.000126 | 0.001953 | 0.013672 | 10.000000 |
| random_prior | 0.000167 | 0.000037 | 0.000298 | 0.042969 | 0.085938 | 6.000000 |

## Previous-result consistency references

| experiment | method | rmse | source_path |
|---|---|---|---|
| corrected static-v1 | MF baseline | 1.022014 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | empirical prior | 1.021235 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | exact QCBM prior | 1.021105 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | 8,000-shot QCBM prior | 1.020676 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | shuffled prior | 1.021372 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | uniform prior | 1.021354 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| corrected static-v1 | random prior | 1.021300 | results/static_v1_corrected/qiml_qprior_confirmation/summary.csv |
| temporal-v2 | MF baseline | 1.013317 | results/temporal_v2/stage4/paired_5seed/summary.csv |
| temporal-v2 | classical temporal, genuine history | 0.999192 | results/temporal_v2/stage4/paired_5seed/summary.csv |
| temporal-v2 | classical temporal, shuffled history | 1.001440 | results/temporal_v2/stage4/paired_5seed/summary.csv |
| temporal-v2 | quantum temporal, genuine history | 1.010135 | results/temporal_v2/stage4/paired_5seed/summary.csv |
| temporal-v2 | quantum temporal, shuffled history | 1.010518 | results/temporal_v2/stage4/paired_5seed/summary.csv |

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
  smoothing `[0.5, 1.0]`, backoff `[5, 10]`,
  and KL/MMD pairs `[(0.01, 0.05), (0.03, 0.1)]` over seeds
  `[0, 1, 2]` with `soft_tau=0.15` fixed from the
  corrected static search.
- The static comparator reuses the frozen corrected 16x16 empirical table but
  is trained with T1's selected loss weights for a common downstream protocol.
  Its authoritative independently selected result is reported separately in
  the previous-results table.
- The corrected confirmation rows were isolated from T1 selection, but
  MovieLens 100K and this holdout have been examined by earlier repository
  experiments; this remains an internal confirmation, not fresh external data.

## Go/no-go decision

**NO-GO: do not train a QCBM on this temporal distribution. Failed gates: improves_over_mf, improves_over_static, strongest_control_ci_above_zero, wins_at_least_8_of_10_seeds.**

Strongest null control: `shuffled_history_prior`. Its paired advantage
over the real temporal prior is `+0.000009` with
95% bootstrap CI `[-0.000007,
+0.000027]`; real wins
`5/10` paired seeds.
