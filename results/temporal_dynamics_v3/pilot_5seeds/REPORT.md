# V3 classical temporal dynamics pilot

**Recommendation: NO-GO for a quantum transition prior under the current rating-prediction task.**

Outcome classifications: D: no convincing practically meaningful temporal effect in this pilot.

## Primary results

| Model | Val RMSE | Val MAE | Test RMSE | Test MAE | Parameters |
| --- | --- | --- | --- | --- | --- |
| M1 Bag-of-History | 0.951739 | 0.755046 | 0.992217 | 0.791040 | 31101 |
| M2 GRU | 0.955329 | 0.756931 | 0.995311 | 0.792913 | 31133 |
| M3 Time-Aware GRU | 0.954337 | 0.757419 | 0.994984 | 0.793773 | 31181 |
| M4 GRU + Transition | 0.954923 | 0.758054 | 0.994964 | 0.794188 | 33085 |
| M4 Zero-Transition Control | 0.956366 | 0.758063 | 0.995967 | 0.794569 | 33085 |

M4's nonzero weight selected on validation: 1.0; selected candidate `M4_l1p0`. Allowing zero selects `M4_l1p0`. No model or hyperparameter is selected from test scores.

## Paired primary comparisons

Positive gain means the named candidate improves on its comparator. For each interaction all comparisons preserve the same target item, rating and user. User-cluster bootstrap uses the same resampled users across training seeds; separate seed intervals measure training-seed sensitivity on this fixed data set. Neither interval captures joint uncertainty, and comparisons are not multiplicity adjusted.

| candidate | comparator | metric | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds | positive_seed_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | M1 | rmse | -0.003094 | -0.006165 | 0.000329 | -0.004481 | -0.002095 | 0 | 5 | 0.000000 |
| M2 | M1 | mae | -0.001873 | -0.005351 | 0.002525 | -0.003368 | -0.000632 | 0 | 5 | 0.000000 |
| M2 | M1 | mse | -0.006149 | -0.012283 | 0.000651 | -0.008904 | -0.004166 | 0 | 5 | 0.000000 |
| M3 | M2 | rmse | 0.000327 | -0.001024 | 0.001578 | 0.000065 | 0.000579 | 4 | 5 | 0.800000 |
| M3 | M2 | mae | -0.000860 | -0.002205 | 0.000462 | -0.003344 | 0.000725 | 3 | 5 | 0.600000 |
| M3 | M2 | mse | 0.000650 | -0.002050 | 0.003152 | 0.000129 | 0.001151 | 4 | 5 | 0.800000 |
| M4_best | M4_zero | rmse | 0.001003 | -0.000046 | 0.002006 | -0.000534 | 0.002645 | 4 | 5 | 0.800000 |
| M4_best | M4_zero | mae | 0.000381 | -0.000670 | 0.001415 | -0.000959 | 0.001778 | 3 | 5 | 0.600000 |
| M4_best | M4_zero | mse | 0.001995 | -0.000092 | 0.003997 | -0.001069 | 0.005264 | 4 | 5 | 0.800000 |

Matched-seed differences are saved in `validation_paired_seed_gains.csv` and, when evaluated, `test_paired_seed_gains.csv`. Full per-interaction error differences can be reconstructed from ignored `artifacts/*_predictions.npz` with their identical sample IDs.

## What was held fixed

Five-seed defaults: [0, 1, 2, 3, 4]. Reuse the original V2 timestamp-block split, user/item mappings and known-item evaluation IDs: 79,608 training, 10,066 validation and 10,239 test examples. Strict causality violations: 0. All V3 models are retrained on the same full training split, with common item embedding size 16, hidden/latent size 16, rating head, batch size 1024, Adam learning rate 0.003, weight decay 0.0001, and 20 epochs. Each restores its own minimum-validation-RMSE checkpoint. Gradient clipping is 5; metrics clip ratings to [1,5].

The older QTP-V2 reference has 31,181 parameters and trained on 59,543 prefix-only events for 12 fixed epochs. It also used target-relative event ages. It is documented for provenance and is not a matched V3 performance comparator. M1/M2/M3 differ by only 32/48 encoder parameters. M4's zero and positive controls have identical architecture, initialization, minibatch order and budget. Auxiliary parameters are counted even when lambda is zero.

Every model sees at most the same last 10 strictly earlier events. M1 pools them without positions or time, so its set is permutation-invariant but still selected by recency. Tied target peers never enter one another's histories. M3 time features are normalized historical inter-event gaps; no current target timestamp is an input. Earlier observed evaluation events may inform later predictions under the existing online protocol.

Timestamp resolution of the shared causal windows:

| split | targets | multi_token_histories | fraction_multi_token_histories_one_timestamp | fraction_multi_token_histories_with_any_tie | mean_distinct_history_timestamps |
| --- | --- | --- | --- | --- | --- |
| train | 79608 | 76735 | 0.018583 | 0.972998 | 4.831688 |
| validation | 10066 | 10066 | 0.006755 | 0.974568 | 5.583251 |
| test | 10239 | 10239 | 0.005762 | 0.954292 | 5.897353 |

Within a historical timestamp tie, the stable interaction-ID order is a deterministic convention, not observed chronological precedence. A window whose events all share one timestamp has no resolved internal chronology. This limits what this data/window protocol can establish about order sensitivity.

## History-order controls

| method | Val RMSE | Val MAE | Test RMSE | Test MAE | Parameters |
| --- | --- | --- | --- | --- | --- |
| M2 | 0.955329 | 0.756931 | 0.995311 | 0.792913 | 31133 |
| M2_order_perturbed | 0.955567 | 0.756977 | 0.997686 | 0.794802 | 31133 |
| M2_shuffled_train | 0.953905 | 0.755370 | 0.995729 | 0.792310 | 31133 |
| M3 | 0.954337 | 0.757419 | 0.994984 | 0.793773 | 31181 |
| M3_order_perturbed | 0.954666 | 0.757647 | 0.996926 | 0.795412 | 31181 |
| M3_shuffled_train | 0.952985 | 0.755351 | 0.995191 | 0.792901 | 31181 |

Chronologically trained model perturbations are evaluated separately from independently trained shuffled-history models. Every permutation contains only the original eligible past tokens. Historical gap travels with its item/rating when token order is perturbed. Use three fixed permutation replicates by default. Aggregate per-interaction squared/absolute loss across replicates, then compute RMSE/MAE; these are not ensemble predictions. Shuffled-trained checkpoints use validation replicate zero, while the table reports expected loss across all replicates. Individual replicate metrics and per-condition paired intervals are saved separately.

## Time-gap controls

| method | Val RMSE | Val MAE | Test RMSE | Test MAE | Parameters |
| --- | --- | --- | --- | --- | --- |
| M2 | 0.955329 | 0.756931 | 0.995311 | 0.792913 | 31133 |
| M3 | 0.954337 | 0.757419 | 0.994984 | 0.793773 | 31181 |
| M3_constant_perturbed | 0.954395 | 0.756705 | 0.994863 | 0.792617 | 31181 |
| M3_gap_perturbed | 0.954251 | 0.757370 | 0.994675 | 0.793474 | 31181 |
| M3_constant_train | 0.954365 | 0.756658 | 0.994915 | 0.793166 | 31181 |
| M3_random_gap_train | 0.954141 | 0.756270 | 0.994538 | 0.792239 | 31181 |

Constant gap is zero after training-only normalization (the mean training log gap). Randomized gaps permute only eligible historical gaps while retaining items/ratings and target labels. Both evaluation-only perturbations and retrained controls are reported. Normalization statistics and their fit-event count are in `run_manifest.json`.

## Transition weights and latent diagnostics

| method | weight | Val RMSE | Test RMSE | Test MAE | latent_variance | transition_prediction_mse | selected_positive |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M4_zero | 0.000000 | 0.956366 | 0.995967 | 0.794569 | 0.099354 | 1.984978 | False |
| M4_l0p001 | 0.001000 | 0.956363 | 0.995968 | 0.794563 | 0.099726 | 0.073651 | False |
| M4_l0p01 | 0.010000 | 0.956317 | 0.995933 | 0.794503 | 0.099532 | 0.007546 | False |
| M4_l0p1 | 0.100000 | 0.955775 | 0.995428 | 0.794066 | 0.090897 | 0.003178 | False |
| M4_l1p0 | 1.000000 | 0.954923 | 0.994964 | 0.794188 | 0.121410 | 0.003224 | True |

| method | weight | latent_variance | effective_rank | within_user_variance | within_user_fraction | update_displacement | lag_correlation | user_centered_lag | displacement_error_correlation | collapsed_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4_zero | 0.000000 | 0.099354 | 5.568098 | 0.070388 | 0.699382 | 0.812786 | 0.303635 | 0.096612 | 0.099051 | 0 |
| M4_l0p001 | 0.001000 | 0.099726 | 5.572011 | 0.070699 | 0.699801 | 0.815375 | 0.303104 | 0.096302 | 0.098941 | 0 |
| M4_l0p01 | 0.010000 | 0.099532 | 5.555615 | 0.070698 | 0.701380 | 0.819056 | 0.301312 | 0.095455 | 0.098340 | 0 |
| M4_l0p1 | 0.100000 | 0.090897 | 5.359284 | 0.063449 | 0.692510 | 0.749556 | 0.318858 | 0.107956 | 0.104893 | 0 |
| M4_l1p0 | 1.000000 | 0.121410 | 6.195262 | 0.085920 | 0.704340 | 0.861089 | 0.335176 | 0.115722 | 0.124124 | 0 |

The rating head uses the projected LayerNorm state. Transition loss therefore reaches the same encoder/representation used for rating prediction; the entire next-state target is stopped. A batch-variance floor supplements per-sample normalization. Report pooled and within-user latent variance separately: between-user variation alone is not evidence of temporal dynamics. Collapse flags use mean pooled variance below 1e-4 or effective rank below 2; within-user spread is an additional diagnostic rather than an independently tuned threshold.

Observed-update displacement, auxiliary error and displacement/rating-error correlation use only a fixed training sample, at most 8,192 events per seed. Future observed ratings are never consumed for validation/test prediction or auxiliary targets. Validation/test latent diagnostics use only pre-target representations and strict-time consecutive timestamp-block states. Training user-centered lag uses adjacent sampled states and can skip intervening events; it is not a full-sequence autocorrelation estimate. Low auxiliary loss does not establish predictive usefulness.

The auxiliary target is one observed GRU update from a truncated pre-target history, a local state of up to 11 events. Actual rating histories remain 10 events and exclude tied peers. Thus this pilot tests observed-update representation learning, not autonomous multi-step forecasting or an already deployable transition prior.

## Strata

Full eligible-history length, past interaction frequency, training-only user activity and target-time gap are analyzed in `*_subgroup_seed_metrics.csv` and `*_subgroup_paired.csv`. Quantile boundaries are fit on training only; exact boundaries are saved in the manifest. Target-time gap is reporting metadata only. Subgroup intervals use 500 user-cluster resamples by default and are exploratory, unadjusted and never used for model selection.

## Model size and training runtime

| name | parameters | inference_parameters | auxiliary_parameters | mean_runtime_seconds | mean_selected_epoch |
| --- | --- | --- | --- | --- | --- |
| M1 | 31101 | 31101 | 0 | 6.797496 | 10.000000 |
| M2 | 31133 | 31133 | 0 | 10.621139 | 9.000000 |
| M3 | 31181 | 31181 | 0 | 10.606027 | 9.600000 |
| M4_zero | 33085 | 31437 | 1648 | 11.026292 | 9.000000 |
| M4_l0p001 | 33085 | 31437 | 1648 | 12.606813 | 9.000000 |
| M4_l0p01 | 33085 | 31437 | 1648 | 12.659011 | 9.000000 |
| M4_l0p1 | 33085 | 31437 | 1648 | 12.758878 | 9.000000 |
| M4_l1p0 | 33085 | 31437 | 1648 | 12.835713 | 10.000000 |
| M2_shuffled_train | 31133 | 31133 | 0 | 10.964260 | 9.800000 |
| M3_shuffled_train | 31181 | 31181 | 0 | 11.056153 | 9.800000 |
| M3_constant_train | 31181 | 31181 | 0 | 10.884393 | 9.000000 |
| M3_random_gap_train | 31181 | 31181 | 0 | 10.977538 | 9.800000 |

Total trained models: 60; end-to-end runtime 680.3 seconds. The saved run configuration, source hashes, initialization hashes and training history preserve reproducibility. No quantum circuit was implemented or trained.

## Research conclusions

**Does chronology improve over an unordered recent-history set?** Gain -0.003094 RMSE, user-clustered 95% interval [-0.006165, +0.000329], positive in 0/5 seeds. Credible/consistent gain: False; clears the prespecified working .001-RMSE practical screen: False.

**Do historical elapsed-time features add value beyond the GRU?** Gain +0.000327 RMSE, user-clustered 95% interval [-0.001024, +0.001578], positive in 4/5 seeds. Credible/consistent gain: False; clears the prespecified working .001-RMSE practical screen: False.

**Does explicit transition learning improve its identical zero-weight control?** Gain +0.001003 RMSE, user-clustered 95% interval [-0.000046, +0.002006], positive in 4/5 seeds. Credible/consistent gain: False; clears the prespecified working .001-RMSE practical screen: True.

Attribution checks using separately retrained controls:

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds | positive_seed_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 | M2_shuffled_train | 0.000418 | -0.001394 | 0.002281 | -0.000798 | 0.001924 | 2 | 5 | 0.400000 |
| M3 | M3_constant_train | -0.000069 | -0.001159 | 0.001034 | -0.000759 | 0.000416 | 3 | 5 | 0.600000 |
| M3 | M3_random_gap_train | -0.000446 | -0.001189 | 0.000220 | -0.000956 | -0.000047 | 1 | 5 | 0.200000 |

A positive M3-versus-M2 result is an architecture comparison. Attribute it specifically to elapsed-time information only if real gaps also beat the constant/random-gap controls. Likewise, interpreting M2-versus-bag as a chronological effect requires the shuffled-trained control; perturbation sensitivity alone is insufficient. The outcome flags above follow the three prespecified primary comparisons, while these controls qualify their interpretation.

Selected M4 noncollapsed across held-out seeds by the reported pooled criteria: True. This is necessary diagnostic evidence, not sufficient evidence of useful dynamics.

In this pilot distinguish three facts: a GRU can be sensitive to perturbing its learned input distribution, a real historical gap need not outperform a constant/randomized gap after retraining, and an auxiliary observed-update task can learn accurate nonconstant states without a credibly positive rating gain. Assess the separate controls and uncertainty before attributing a primary model difference to temporal information.

## Decision and next steps

NO-GO for a quantum transition prior under the current rating-prediction task.

Keep quantum work paused. If only order is useful, investigate whether multi-step forecasting or cold-start adaptation creates a task where an explicit transition prior adds value. If historical gaps help, test time-conditioned dynamics classically. If neither effect survives the controls, report a negative result for this configuration rather than adding model complexity.

## Limits

This is a controlled diagnostic pilot, not a benchmark optimization or independent confirmation. Validation selects both checkpoints and transition weight, MovieLens test rows have already been inspected in earlier work, only five model seeds and three perturbation draws are used, and architecture/head/optimizer/window choices were held fixed rather than separately tuned. Bag-versus-GRU differences can still reflect inductive bias or optimization; test-time perturbation is a distribution shift and does not by itself prove benefit from training on chronology. Distinguish statistical consistency, practical magnitude, noncollapsed states and actual out-of-sample predictive value. A quantum generator cannot repair a missing classical transition benefit.

## Figures and verification

Figures: `primary_effects.png`, `transition_ablation.png`, `validation_training_curves.png`, and `subgroup_effects.png`. `verification.json` records the completed run's source, initialization, metric reconstruction and evaluation-ID checks. Nine targeted unit checks passed before the pilot.
