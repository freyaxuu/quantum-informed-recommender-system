# QTP-V2 focused classical validation

**Recommendation: NO-GO for QCBM training.**

Real E4/KL versus E2: +0.00015956 test RMSE gain; user-clustered 95% interval [-0.00014015, +0.00050988]. No QCBM was trained.

## Frozen experimental protocol

Matched source seeds: [0, 1, 2, 3, 4]. Load original reference GRUs, state centers, residual bins, E2/E4 and null heads from `/Users/apple/quantum machine learning/Q-prior/results/temporal_qtp_v2/classical_gate_5seeds`. Preserve 59,543 reference-prefix rows, 20,065 held-out calibration/head rows, 10,066 validation examples and 10,239 test examples. Source checksums, split/history fingerprints and prediction-reproduction audits are saved with this run.

The chronological shuffle moves whole training events within each user's existing timestamp slots and rebuilds strictly causal synthetic histories. Original calibration target identities and real-history reference residuals stay fixed, exactly preserving the residual marginal. No validation/test history is shuffled. The frozen GRU and original centers map the artificial histories to training states; downstream head inputs stay real and unchanged.

The static representation averages a user's reference-prefix hidden states and maps the result to the original centers. Its latest source timestamp strictly precedes every calibration/validation/test target. Each user's state then remains fixed. This controls for coarse user information without exposing the calibration suffix to its own early predictions.

Direct correction adds beta times the table's expected residual using the original bin centers. Every direct family uses the same beta grid, including zero. KL controls use the original lambda/temperature grid, including E2 as zero. Matched KL settings reuse the exact original E4 setting; tuned controls select their own validation winner. Selection for all new heads and strengths was saved before test extraction/scoring. Original E2/E4 were not retuned.

## Selected settings

| method | strength | tau | key |
| --- | --- | --- | --- |
| marginal_direct | 1.000000 | 0.000000 | beta_1.0 |
| permuted_direct | 1.000000 | 0.000000 | beta_1.0 |
| random_direct | 0.000000 | 0.000000 | beta_0.0 |
| real_direct | 1.000000 | 0.000000 | beta_1.0 |
| shuffled_KL_matched | 0.100000 | 0.300000 | a0.5_l0.1_t0.3 |
| shuffled_KL_tuned | 0.100000 | 0.300000 | a0.5_l0.1_t0.3 |
| shuffled_direct | 0.500000 | 0.000000 | beta_0.5 |
| static_KL_matched | 0.100000 | 0.300000 | a0.5_l0.1_t0.3 |
| static_KL_tuned | 0.100000 | 0.300000 | a0.5_l0.1_t0.3 |
| static_direct | 1.000000 | 0.000000 | beta_1.0 |
| uniform_direct | 0.250000 | 0.000000 | beta_0.25 |

Original real E4: lambda=0.1, tau=0.3, smoothing=0.5. Smoothing, bins and centers remain fixed for every new family.

## Validation metrics

| method | rmse | rmse_sd | mae | prior_nll | softbin_nll | seeds |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 0.974512 | 0.003300 | 0.773526 | 2.129478 | 3.938115 | 5 |
| E2 | 0.967432 | 0.000949 | 0.770608 | 2.129478 | 3.890722 | 5 |
| real_KL | 0.967279 | 0.000918 | 0.769878 | 2.118675 | 3.889765 | 5 |
| marginal_KL | 0.967431 | 0.000938 | 0.770544 | 2.129478 | 3.890719 | 5 |
| permuted_KL | 0.967431 | 0.000937 | 0.770542 | 2.134612 | 3.890721 | 5 |
| uniform_KL | 0.967432 | 0.000949 | 0.770608 | 2.772589 | 3.890722 | 5 |
| random_KL | 0.967432 | 0.000955 | 0.770605 | 3.357096 | 3.890724 | 5 |
| shuffled_KL_tuned | 0.967219 | 0.000911 | 0.769990 | 2.124736 | 3.889400 | 5 |
| shuffled_KL_matched | 0.967219 | 0.000911 | 0.769990 | 2.124736 | 3.889400 | 5 |
| static_KL_tuned | 0.967359 | 0.000860 | 0.770220 | 2.126223 | 3.890307 | 5 |
| static_KL_matched | 0.967359 | 0.000860 | 0.770220 | 2.126223 | 3.890307 | 5 |
| real_direct | 0.972544 | 0.002404 | 0.774326 | 2.118675 | 3.923584 | 5 |
| shuffled_direct | 0.973753 | 0.003393 | 0.773016 | 2.124736 | 3.933083 | 5 |
| static_direct | 0.972452 | 0.003236 | 0.772935 | 2.126223 | 3.924917 | 5 |
| marginal_direct | 0.973749 | 0.002943 | 0.773569 | 2.129478 | 3.932970 | 5 |
| permuted_direct | 0.973968 | 0.002890 | 0.773941 | 2.134612 | 3.934255 | 5 |
| uniform_direct | 0.974139 | 0.002808 | 0.773372 | 2.772589 | 3.935423 | 5 |
| random_direct | 0.974512 | 0.003300 | 0.773526 | 3.357096 | 3.938115 | 5 |

`prior_nll` is the frozen table's likelihood of the original reference residual bin; smaller is better. E2/reference have no prior, so their NLL column explicitly uses the common marginal as a diagnostic reference. Direct and KL integration using the same table have identical prior NLL. `softbin_nll` evaluates the predicted scalar correction's soft-bin distribution at the original E4 temperature for every method; it is not a calibrated likelihood.

### Paired validation RMSE gains

Positive gain means the named candidate is better. The same user draw is shared across training seeds. Seed intervals condition on the fixed data set; user intervals condition on these fitted seeds. Neither combines both sources of uncertainty. All per-interaction squared-error, absolute-error, prior-NLL and soft-bin-NLL differences and intervals are saved in the paired CSV.

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.000153 | -0.000152 | 0.000475 | 0.000026 | 0.000251 | 4 | 5 |
| real_KL | shuffled_KL_matched | -0.000060 | -0.000204 | 0.000079 | -0.000115 | -0.000002 | 1 | 5 |
| real_KL | shuffled_KL_tuned | -0.000060 | -0.000204 | 0.000079 | -0.000115 | -0.000002 | 1 | 5 |
| real_KL | static_KL_matched | 0.000080 | -0.000103 | 0.000266 | 0.000016 | 0.000144 | 4 | 5 |
| real_KL | static_KL_tuned | 0.000080 | -0.000103 | 0.000266 | 0.000016 | 0.000144 | 4 | 5 |
| real_KL | marginal_KL | 0.000151 | -0.000135 | 0.000455 | 0.000035 | 0.000243 | 4 | 5 |
| real_direct | reference | 0.001968 | -0.000350 | 0.003915 | 0.000872 | 0.003129 | 5 | 5 |
| real_direct | E2 | -0.005112 | -0.006750 | -0.003473 | -0.007169 | -0.003292 | 0 | 5 |
| real_direct | real_KL | -0.005265 | -0.006921 | -0.003640 | -0.007226 | -0.003483 | 0 | 5 |
| real_direct | static_direct | -0.000092 | -0.002825 | 0.002399 | -0.000911 | 0.000728 | 2 | 5 |
| real_direct | shuffled_direct | 0.001209 | -0.001222 | 0.003279 | 0.000158 | 0.002327 | 5 | 5 |
| real_direct | marginal_direct | 0.001205 | -0.001175 | 0.003161 | 0.000395 | 0.002015 | 4 | 5 |

### Paired validation MAE gains

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.000730 | 0.000425 | 0.001058 | 0.000029 | 0.001149 | 4 | 5 |
| real_KL | shuffled_KL_matched | 0.000112 | -0.000028 | 0.000247 | -0.000119 | 0.000507 | 2 | 5 |
| real_KL | shuffled_KL_tuned | 0.000112 | -0.000028 | 0.000247 | -0.000119 | 0.000507 | 2 | 5 |
| real_KL | static_KL_matched | 0.000341 | 0.000174 | 0.000525 | 0.000113 | 0.000754 | 5 | 5 |
| real_KL | static_KL_tuned | 0.000341 | 0.000174 | 0.000525 | 0.000113 | 0.000754 | 5 | 5 |
| real_KL | marginal_KL | 0.000666 | 0.000384 | 0.000974 | -0.000023 | 0.001072 | 4 | 5 |
| real_direct | reference | -0.000800 | -0.003592 | 0.001334 | -0.002326 | 0.000959 | 1 | 5 |
| real_direct | E2 | -0.003718 | -0.005181 | -0.002250 | -0.005513 | -0.001939 | 0 | 5 |
| real_direct | real_KL | -0.004448 | -0.005886 | -0.002991 | -0.005597 | -0.002939 | 0 | 5 |
| real_direct | static_direct | -0.001391 | -0.004654 | 0.001072 | -0.001974 | -0.000803 | 0 | 5 |
| real_direct | shuffled_direct | -0.001310 | -0.004326 | 0.000959 | -0.002260 | -0.000043 | 1 | 5 |
| real_direct | marginal_direct | -0.000757 | -0.003716 | 0.001479 | -0.001518 | 0.000102 | 1 | 5 |

### Paired validation conditional NLL gains

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.010803 | 0.006478 | 0.015449 | 0.008678 | 0.013266 | 5 | 5 |
| real_KL | shuffled_KL_matched | 0.006062 | 0.002613 | 0.009132 | 0.004961 | 0.007578 | 5 | 5 |
| real_KL | shuffled_KL_tuned | 0.006062 | 0.002613 | 0.009132 | 0.004961 | 0.007578 | 5 | 5 |
| real_KL | static_KL_matched | 0.007548 | 0.002884 | 0.012338 | 0.005582 | 0.009609 | 5 | 5 |
| real_KL | static_KL_tuned | 0.007548 | 0.002884 | 0.012338 | 0.005582 | 0.009609 | 5 | 5 |
| real_KL | marginal_KL | 0.010803 | 0.006478 | 0.015449 | 0.008678 | 0.013266 | 5 | 5 |
| real_direct | reference | 0.010803 | 0.006478 | 0.015449 | 0.008678 | 0.013266 | 5 | 5 |
| real_direct | E2 | 0.010803 | 0.006478 | 0.015449 | 0.008678 | 0.013266 | 5 | 5 |
| real_direct | real_KL | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 5 |
| real_direct | static_direct | 0.007548 | 0.002884 | 0.012338 | 0.005582 | 0.009609 | 5 | 5 |
| real_direct | shuffled_direct | 0.006062 | 0.002613 | 0.009132 | 0.004961 | 0.007578 | 5 | 5 |
| real_direct | marginal_direct | 0.010803 | 0.006478 | 0.015449 | 0.008678 | 0.013266 | 5 | 5 |

## Test metrics

| method | rmse | rmse_sd | mae | prior_nll | softbin_nll | seeds |
| --- | --- | --- | --- | --- | --- | --- |
| reference | 1.010089 | 0.003186 | 0.805059 | 2.165956 | 4.178138 | 5 |
| E2 | 1.004684 | 0.002844 | 0.804565 | 2.165956 | 4.140609 | 5 |
| real_KL | 1.004524 | 0.002832 | 0.803725 | 2.152410 | 4.139631 | 5 |
| marginal_KL | 1.004672 | 0.002826 | 0.804487 | 2.165956 | 4.140543 | 5 |
| permuted_KL | 1.004673 | 0.002828 | 0.804485 | 2.171739 | 4.140547 | 5 |
| uniform_KL | 1.004684 | 0.002844 | 0.804565 | 2.772589 | 4.140609 | 5 |
| random_KL | 1.004687 | 0.002848 | 0.804563 | 3.355651 | 4.140633 | 5 |
| shuffled_KL_tuned | 1.004439 | 0.002881 | 0.803797 | 2.160881 | 4.139116 | 5 |
| shuffled_KL_matched | 1.004439 | 0.002881 | 0.803797 | 2.160881 | 4.139116 | 5 |
| static_KL_tuned | 1.004481 | 0.002810 | 0.804062 | 2.161519 | 4.139371 | 5 |
| static_KL_matched | 1.004481 | 0.002810 | 0.804062 | 2.161519 | 4.139371 | 5 |
| real_direct | 1.006729 | 0.002387 | 0.805314 | 2.152410 | 4.153646 | 5 |
| shuffled_direct | 1.009438 | 0.003377 | 0.804392 | 2.160881 | 4.173959 | 5 |
| static_direct | 1.007575 | 0.002759 | 0.804007 | 2.161519 | 4.162236 | 5 |
| marginal_direct | 1.009356 | 0.002709 | 0.805090 | 2.165956 | 4.173015 | 5 |
| permuted_direct | 1.009494 | 0.002397 | 0.805302 | 2.171739 | 4.173772 | 5 |
| uniform_direct | 1.009745 | 0.002473 | 0.804918 | 2.772589 | 4.175695 | 5 |
| random_direct | 1.010089 | 0.003186 | 0.805059 | 3.355651 | 4.178138 | 5 |

`prior_nll` is the frozen table's likelihood of the original reference residual bin; smaller is better. E2/reference have no prior, so their NLL column explicitly uses the common marginal as a diagnostic reference. Direct and KL integration using the same table have identical prior NLL. `softbin_nll` evaluates the predicted scalar correction's soft-bin distribution at the original E4 temperature for every method; it is not a calibrated likelihood.

### Paired test RMSE gains

Positive gain means the named candidate is better. The same user draw is shared across training seeds. Seed intervals condition on the fixed data set; user intervals condition on these fitted seeds. Neither combines both sources of uncertainty. All per-interaction squared-error, absolute-error, prior-NLL and soft-bin-NLL differences and intervals are saved in the paired CSV.

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.000160 | -0.000140 | 0.000510 | 0.000069 | 0.000250 | 5 | 5 |
| real_KL | shuffled_KL_matched | -0.000085 | -0.000220 | 0.000063 | -0.000239 | 0.000011 | 2 | 5 |
| real_KL | shuffled_KL_tuned | -0.000085 | -0.000220 | 0.000063 | -0.000239 | 0.000011 | 2 | 5 |
| real_KL | static_KL_matched | -0.000043 | -0.000231 | 0.000170 | -0.000198 | 0.000088 | 3 | 5 |
| real_KL | static_KL_tuned | -0.000043 | -0.000231 | 0.000170 | -0.000198 | 0.000088 | 3 | 5 |
| real_KL | marginal_KL | 0.000148 | -0.000130 | 0.000474 | 0.000067 | 0.000230 | 5 | 5 |
| real_direct | reference | 0.003360 | 0.000566 | 0.005711 | 0.002121 | 0.004342 | 5 | 5 |
| real_direct | E2 | -0.002045 | -0.004183 | 0.000166 | -0.003967 | -0.000362 | 1 | 5 |
| real_direct | real_KL | -0.002205 | -0.004269 | -0.000016 | -0.004055 | -0.000502 | 1 | 5 |
| real_direct | static_direct | 0.000846 | -0.002327 | 0.003570 | -0.000133 | 0.001763 | 3 | 5 |
| real_direct | shuffled_direct | 0.002709 | -0.000246 | 0.005196 | 0.001381 | 0.003762 | 5 | 5 |
| real_direct | marginal_direct | 0.002627 | -0.000145 | 0.004954 | 0.001574 | 0.003643 | 5 | 5 |

### Paired test MAE gains

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.000840 | 0.000481 | 0.001284 | 0.000053 | 0.001279 | 4 | 5 |
| real_KL | shuffled_KL_matched | 0.000072 | -0.000060 | 0.000212 | -0.000181 | 0.000453 | 2 | 5 |
| real_KL | shuffled_KL_tuned | 0.000072 | -0.000060 | 0.000212 | -0.000181 | 0.000453 | 2 | 5 |
| real_KL | static_KL_matched | 0.000337 | 0.000121 | 0.000615 | 0.000116 | 0.000719 | 5 | 5 |
| real_KL | static_KL_tuned | 0.000337 | 0.000121 | 0.000615 | 0.000116 | 0.000719 | 5 | 5 |
| real_KL | marginal_KL | 0.000762 | 0.000428 | 0.001181 | -0.000011 | 0.001188 | 4 | 5 |
| real_direct | reference | -0.000255 | -0.004703 | 0.002951 | -0.001774 | 0.001004 | 2 | 5 |
| real_direct | E2 | -0.000749 | -0.002569 | 0.001062 | -0.002543 | 0.000677 | 1 | 5 |
| real_direct | real_KL | -0.001589 | -0.003276 | 0.000143 | -0.002589 | -0.000597 | 1 | 5 |
| real_direct | static_direct | -0.001307 | -0.006413 | 0.002342 | -0.002287 | -0.000212 | 1 | 5 |
| real_direct | shuffled_direct | -0.000922 | -0.005685 | 0.002424 | -0.002170 | -0.000179 | 0 | 5 |
| real_direct | marginal_direct | -0.000224 | -0.004832 | 0.002999 | -0.001520 | 0.000855 | 3 | 5 |

### Paired test conditional NLL gains

| candidate | comparator | gain | user_ci_low | user_ci_high | seed_ci_low | seed_ci_high | positive_seeds | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| real_KL | E2 | 0.013545 | 0.008907 | 0.018724 | 0.010448 | 0.015989 | 5 | 5 |
| real_KL | shuffled_KL_matched | 0.008471 | 0.005577 | 0.011520 | 0.005752 | 0.011635 | 5 | 5 |
| real_KL | shuffled_KL_tuned | 0.008471 | 0.005577 | 0.011520 | 0.005752 | 0.011635 | 5 | 5 |
| real_KL | static_KL_matched | 0.009109 | 0.004555 | 0.013532 | 0.006836 | 0.011440 | 5 | 5 |
| real_KL | static_KL_tuned | 0.009109 | 0.004555 | 0.013532 | 0.006836 | 0.011440 | 5 | 5 |
| real_KL | marginal_KL | 0.013545 | 0.008907 | 0.018724 | 0.010448 | 0.015989 | 5 | 5 |
| real_direct | reference | 0.013545 | 0.008907 | 0.018724 | 0.010448 | 0.015989 | 5 | 5 |
| real_direct | E2 | 0.013545 | 0.008907 | 0.018724 | 0.010448 | 0.015989 | 5 | 5 |
| real_direct | real_KL | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0 | 5 |
| real_direct | static_direct | 0.009109 | 0.004555 | 0.013532 | 0.006836 | 0.011440 | 5 | 5 |
| real_direct | shuffled_direct | 0.008471 | 0.005577 | 0.011520 | 0.005752 | 0.011635 | 5 | 5 |
| real_direct | marginal_direct | 0.013545 | 0.008907 | 0.018724 | 0.010448 | 0.015989 | 5 | 5 |

## Calibration information estimates (nats)

| state_kind | permutation_kind | observed_mi | H_bin_given_state | null_mi | adjusted_mi | seeds_p_le_005 | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| real | global | 0.020194 | 2.082519 | 0.005581 | 0.014613 | 5 | 5 |
| shuffled | global | 0.011187 | 2.091526 | 0.005651 | 0.005535 | 5 | 5 |
| static | global | 0.016875 | 2.085838 | 0.005110 | 0.011764 | 5 | 5 |
| real_given_static | global | 0.065131 | 2.020707 | 0.047577 | 0.017554 | 5 | 5 |
| real | within_user | 0.020194 | 2.082519 | 0.016078 | 0.004116 | 5 | 5 |
| shuffled | within_user | 0.011187 | 2.091526 | 0.011329 | -0.000142 | 1 | 5 |
| static | within_user | 0.016875 | 2.085838 | 0.016875 | 0.000000 | 0 | 5 |
| real_given_static | within_user | 0.065131 | 2.020707 | 0.059167 | 0.005963 | 4 | 5 |

## Validation information estimates (nats)

| state_kind | permutation_kind | observed_mi | H_bin_given_state | null_mi | adjusted_mi | seeds_p_le_005 | seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| real | global | 0.026679 | 2.100024 | 0.010295 | 0.016383 | 5 | 5 |
| static | global | 0.020141 | 2.106561 | 0.009594 | 0.010547 | 5 | 5 |
| real_given_static | global | 0.109312 | 1.997249 | 0.083946 | 0.025366 | 5 | 5 |
| real | within_user | 0.026679 | 2.100024 | 0.025127 | 0.001552 | 3 | 5 |
| static | within_user | 0.020141 | 2.106561 | 0.020141 | 0.000000 | 0 | 5 |
| real_given_static | within_user | 0.109312 | 1.997249 | 0.104947 | 0.004365 | 3 | 5 |

`observed_mi` is plug-in I(state; residual_bin); the `real_given_static` row is I(real_state; bin | static_state). The conditional-entropy column for that row is H(bin | real_state, static_state). Global permutations estimate finite-sample null association; within-user permutations additionally retain every user's residual frequencies. Negative observed-minus-null estimates are retained. A global-permutation excess can arise from static user differences. Within-user excess is a stronger diagnostic but still does not prove a causal ordering effect. Permutation Monte Carlo p-values are not combined across seeds, corrected for multiple comparisons, or valid causal tests for arbitrary dependent sequences. No test data fit any MI estimator or baseline.

## Interpretation

Chronological ordering beyond the shuffled prior: -0.00008516 RMSE gain, [-0.00021994, +0.00006348] (user interval crosses zero).

Evolving state beyond prefix-only static user state: -0.00004281 RMSE gain, [-0.00023087, +0.00016962] (user interval crosses zero).

Information usable through a direct conditional-mean correction: +0.00335997 RMSE gain, [+0.00056613, +0.00571102] (positive user interval).

Direct correction compared with the existing KL head: -0.00220488 RMSE gain, [-0.00426921, -0.00001644] (negative user interval).

Direct real-prior test RMSE is 1.006729, versus 1.004524 for the existing KL head and 1.004684 for E2. This comparison separates prior-integration behavior from the large benefit of learning the correction head itself. The direct diagnostic is limited by frozen bins, smoothing, coarse state conditioning, and its scalar strength; it cannot establish that all alternative integrations will fail.

Direct real-prior test MAE is 0.805314, versus 0.805059 for the reference and 0.804565 for E2. An RMSE gain therefore needs to be assessed alongside the absolute-error result.

The prespecified working practical threshold is 0.001000 RMSE versus E2 (approximately 0.1% at RMSE 1). It is a transparent research screen, not a universal cutoff. The full go/no-go criteria and per-method outcomes are in `recommendation.json`.

Real-prior conditional NLL gain over shuffled_KL_matched: +0.008471 nats/interaction, user-clustered 95% interval [+0.005577, +0.011520]. This measures held-out residual-distribution information, which need not translate into better scalar rating corrections.

Real-prior conditional NLL gain over static_KL_matched: +0.009109 nats/interaction, user-clustered 95% interval [+0.004555, +0.013532]. This measures held-out residual-distribution information, which need not translate into better scalar rating corrections.

On validation, real-state MI exceeds the within-user permutation mean by only 0.001552 nats on average. 3/5 matched seeds have Monte Carlo p <= .05; 2/5 have negative excess. Much of the larger global-permutation excess is compatible with user-level differences. Together with the conditional NLL result, this supports some distributional association, with uncertain chronological specificity and no robust added rating value.

## Remaining uncertainty and next action

Preserve this as an exploratory classical result. The test set was already inspected by earlier experiments, validation selects both epochs and hyperparameters, intervals are unadjusted for multiplicity, only five model seeds and one chronological shuffle per seed were used, and the static control is one particular prefix-only representation. Bin-center quantization and smoothing can bias direct conditional means. A stronger temporal claim needs a practically larger improvement that survives all controls, repeated shuffle draws and independent data or a newly locked holdout. These limitations are not resolved by fitting a quantum generator to the same table.

No reference model, cluster center or bin boundary was retrained. Runtime: 26.9 seconds. Tests and full reproduction audits are described in the handoff. Reproduce the run using `run_classical_followup.py` and regenerate this report using `analyze_classical_followup.py`.
