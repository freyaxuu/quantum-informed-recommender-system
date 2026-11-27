# Classical QTP gate: E2 versus E4

E4 shows a small positive mean RMSE trend over E2, but the user-cluster interval includes zero. Useful rating improvement is not yet established; the classical gate remains closed.

This experiment tests whether empirical temporal-prior regularization improves an identical no-prior correction model. No quantum circuit was trained.

Matched seeds: [0, 1, 2, 3, 4]. Frozen reference GRU: 59,543 chronological prefix rows, 12 epochs. Prior and correction-head fitting: 20,065 held-out outer-training suffix rows, 20 head epochs. Validation: 10,066 common rows; test: 10,239 common rows.

Window 10; GRU hidden size 16; item embedding 16; 16 train-fitted states; 16 calibration-fitted residual bins. E2 and all prior variants have the same 545-parameter correction head under the default 16/16 dimensions. Histories use strictly earlier timestamps and may include previously observed evaluation ratings. Reference weights, state centers, bin edges, and priors remain frozen.

## Validation-only selection

Every candidate restores its own minimum-validation-RMSE epoch. One configuration per variant is selected by mean validation RMSE across matched seeds. The following table forces positive lambda for prior families; a separate zero-allowed search follows.

| variant | strength | tau | alpha | rmse |
| --- | --- | --- | --- | --- |
| E2_no_prior | 0.000000 | 1.000000 | 0.000000 | 0.967432 |
| E4_empirical | 0.100000 | 0.300000 | 0.500000 | 0.967279 |
| E7_marginal | 0.010000 | 0.300000 | 0.500000 | 0.967431 |
| permuted | 0.010000 | 0.300000 | 0.500000 | 0.967431 |
| random | 0.001000 | 0.300000 | 0.500000 | 0.967432 |
| uniform | 0.001000 | 0.300000 | 0.500000 | 0.967432 |

Selection including lambda zero:

| variant | strength | tau | alpha | rmse |
| --- | --- | --- | --- | --- |
| E2_no_prior | 0.000000 | 1.000000 | 0.000000 | 0.967432 |
| E4_empirical | 0.100000 | 0.300000 | 0.500000 | 0.967279 |
| E7_marginal | 0.010000 | 0.300000 | 0.500000 | 0.967431 |
| permuted | 0.010000 | 0.300000 | 0.500000 | 0.967431 |
| random | 0.000000 | 1.000000 | 0.000000 | 0.967432 |
| uniform | 0.000000 | 1.000000 | 0.000000 | 0.967432 |

## Validation results

| variant | mean_rmse | sd_rmse | mean_mae | seeds |
| --- | --- | --- | --- | --- |
| E1_frozen_GRU | 0.974512 | 0.003300 | 0.773526 | 5 |
| E2_no_prior | 0.967432 | 0.000949 | 0.770608 | 5 |
| E4_empirical | 0.967279 | 0.000918 | 0.769878 | 5 |
| E7_marginal | 0.967431 | 0.000938 | 0.770544 | 5 |
| permuted | 0.967431 | 0.000937 | 0.770542 | 5 |
| uniform | 0.967432 | 0.000949 | 0.770608 | 5 |
| random | 0.967432 | 0.000955 | 0.770605 | 5 |

E4 gain over E2: +0.00015258 RMSE; user-clustered 95% interval [-0.00015242, +0.00047454]; paired-seed 95% interval [+0.00003459, +0.00025078]; positive in 4/5 seeds.

Positive gain means E4 is better. User-cluster resampling shares each user draw across fitted seeds. Separate seed resampling measures training-seed sensitivity on the fixed data set; neither interval combines both uncertainty sources. Intervals are exploratory and unadjusted for multiple comparisons.

| comparator | rmse_gain | positive_seeds | n_seeds | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | mean_paired_squared_error_gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2_no_prior | 0.000153 | 4 | 5 | -0.000152 | 0.000475 | 0.000035 | 0.000251 | 0.000295 |
| E7_marginal | 0.000151 | 4 | 5 | -0.000135 | 0.000455 | 0.000037 | 0.000238 | 0.000293 |
| permuted | 0.000152 | 4 | 5 | -0.000133 | 0.000454 | 0.000037 | 0.000238 | 0.000293 |
| uniform | 0.000153 | 4 | 5 | -0.000152 | 0.000475 | 0.000035 | 0.000251 | 0.000295 |
| random | 0.000153 | 4 | 5 | -0.000150 | 0.000473 | 0.000033 | 0.000255 | 0.000296 |

Classical screen passed: **False**. E4 has not cleared the paired E2 and all-null classical screen.

## Test results

| variant | mean_rmse | sd_rmse | mean_mae | seeds |
| --- | --- | --- | --- | --- |
| E1_frozen_GRU | 1.010089 | 0.003186 | 0.805059 | 5 |
| E2_no_prior | 1.004684 | 0.002844 | 0.804565 | 5 |
| E4_empirical | 1.004524 | 0.002832 | 0.803725 | 5 |
| E7_marginal | 1.004672 | 0.002826 | 0.804487 | 5 |
| permuted | 1.004673 | 0.002828 | 0.804485 | 5 |
| uniform | 1.004684 | 0.002844 | 0.804565 | 5 |
| random | 1.004687 | 0.002848 | 0.804563 | 5 |

E4 gain over E2: +0.00015955 RMSE; user-clustered 95% interval [-0.00014015, +0.00050988]; paired-seed 95% interval [+0.00006878, +0.00025032]; positive in 5/5 seeds.

Positive gain means E4 is better. User-cluster resampling shares each user draw across fitted seeds. Separate seed resampling measures training-seed sensitivity on the fixed data set; neither interval combines both uncertainty sources. Intervals are exploratory and unadjusted for multiple comparisons.

| comparator | rmse_gain | positive_seeds | n_seeds | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | mean_paired_squared_error_gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E2_no_prior | 0.000160 | 5 | 5 | -0.000140 | 0.000510 | 0.000069 | 0.000250 | 0.000321 |
| E7_marginal | 0.000148 | 5 | 5 | -0.000130 | 0.000474 | 0.000067 | 0.000230 | 0.000298 |
| permuted | 0.000149 | 5 | 5 | -0.000128 | 0.000473 | 0.000066 | 0.000232 | 0.000299 |
| uniform | 0.000160 | 5 | 5 | -0.000140 | 0.000510 | 0.000069 | 0.000250 | 0.000321 |
| random | 0.000163 | 5 | 5 | -0.000136 | 0.000510 | 0.000066 | 0.000259 | 0.000327 |

Classical screen passed: **False**. E4 has not cleared the paired E2 and all-null classical screen.

## Does the conditional table carry information?

All seeds use 16–16 calibration states out of 16; the maximum number of empty calibration states is 0.

| seed | alpha | validation_conditional_nll | validation_marginal_nll | validation_nll_gain | validation_residual_outside_bin_range |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.500000 | 2.129365 | 2.139212 | 0.009847 | 0 |
| 1 | 0.500000 | 2.101103 | 2.108125 | 0.007023 | 0 |
| 2 | 0.500000 | 2.133478 | 2.148303 | 0.014826 | 1 |
| 3 | 0.500000 | 2.123625 | 2.133661 | 0.010036 | 0 |
| 4 | 0.500000 | 2.105804 | 2.118089 | 0.012285 | 0 |

Positive validation NLL gain indicates that conditioning on frozen history states predicts held-out residual bins better than the history-independent marginal. This can coexist with no useful E2-to-E4 rating improvement: the KL loss acts on a scalar correction's soft bin distribution, and distributional information need not improve point predictions. In-sample mutual information alone is not evidence of generalization.

## Interpretation and limits

The first requirement is a reproducible E4 advantage over E2. A stronger temporal claim additionally requires an advantage over E7 and disrupted-association controls. The implemented permutation preserves state counts and residual frequencies but does not rebuild shuffled user histories; it cannot establish chronological specificity. A rebuilt within-user shuffled-order experiment is still required before any quantum work.

This is an initial classical gate. It deliberately uses a prefix-only reference to obtain held-out training residuals, shares validation between checkpoint and hyperparameter selection, and uses MovieLens rows already examined by older experiments. A negative rating result rejects this configuration, not every possible temporal prior. Do not claim quantum advantage or start QCBM optimization from this experiment.

Runtime: 92.6 seconds. Test evaluated after the saved selection lock: True. See `run_manifest.json` for source/split fingerprints, settings and library versions; `validation_search.csv` for every candidate; `*_paired_comparisons.csv` for paired statistics. Binary prediction and checkpoint artifacts are local and ignored by Git.
