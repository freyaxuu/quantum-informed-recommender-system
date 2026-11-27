# Static-v1 SBERT integration: exploratory results

The corrected static-v1 result remains the historical primary result. This
extension uses its four-way split and fixed MF/loss settings. The confirmation
partition had already been viewed in prior work, so the new comparisons
below are exploratory and do not establish an independent final result.

## Data and protocol

- Movie synopsis SHA-256: `5686ba2d99daf71d56cd5a8e13749005306c47d83456796d8448525f4ebb65b2`; source provenance remains undocumented.
- SBERT: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; normalized 384-dimensional vectors for 1682 movies.
- Split sizes: train 69572, checkpoint validation 9557, selection validation 9550, confirmation 11160; fingerprints are in `selection_decision.json`.
- Seeds: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]`; MF: 20 factors, learning rate 0.01, L2 1e-4, 20 epochs.
- Residual-prior models retain KL weight 0.03 and MMD weight 0.1. Kira's
  additive rating-prior head is ported into the same NumPy MF optimizer
  with MSE only; its numbers are not a rerun of her original notebook.
- Checkpoint validation selects each run's epoch; selection validation
  selects a new empirical prior. QCBM training is conditional on the paired
  RMSE and common-reference KL control gate.

## Selection-validation control gate

| Candidate | Real RMSE | Gain vs baseline | Passes controls |
|---|---:|---:|---|
| cond_user_itemtype | 0.983585 | 0.000833 | yes |
| cond_user_sbert_item | 0.983672 | 0.000746 | no |
| cond_sbert_user_item | 0.983774 | 0.000644 | no |

Paired baseline selection RMSE: 0.984418.
Positive null margins favor the real prior. The 95% intervals bootstrap
the ten paired seed differences; common-reference KL margins must also be positive.

| Candidate | Null | RMSE margin | 95% paired interval | KL margin |
|---|---|---:|---:|---:|
| cond_user_itemtype | shuffled | +0.00020120 | [+0.00012796, +0.00027024] | +0.001720 |
| cond_user_itemtype | uniform | +0.00018357 | [+0.00015376, +0.00020946] | +0.001675 |
| cond_user_itemtype | random | +0.00020147 | [+0.00011697, +0.00028108] | +0.001776 |
| cond_user_sbert_item | shuffled | +0.00012441 | [+0.00004372, +0.00019422] | +0.001331 |
| cond_user_sbert_item | uniform | +0.00009675 | [+0.00005848, +0.00013469] | +0.001427 |
| cond_user_sbert_item | random | -0.00000117 | [-0.00010166, +0.00010609] | +0.001707 |
| cond_sbert_user_item | shuffled | +0.00004651 | [-0.00002641, +0.00012392] | +0.000263 |
| cond_sbert_user_item | uniform | -0.00000538 | [-0.00006024, +0.00005747] | +0.000493 |
| cond_sbert_user_item | random | +0.00002028 | [-0.00008574, +0.00013406] | +0.000870 |

## Additive classical comparator on selection validation

| Variant | Mean RMSE |
|---|---:|
| real_prior | 0.981820 |
| shuffled_prior | 0.981206 |
| uniform_prior | 0.975446 |
| random_prior | 0.975568 |

The uniform and random additive controls have lower RMSE than its
real SBERT prior. This does not isolate a benefit from synopsis semantics.

## Exploratory confirmation RMSE

| Candidate | Variant | Mean RMSE | Mean MAE | Mean reference KL |
|---|---|---:|---:|---:|
| kira_additive | uniform_prior | 1.011733 | 0.806239 | — |
| kira_additive | random_prior | 1.011902 | 0.806353 | — |
| kira_additive | shuffled_prior | 1.018689 | 0.810250 | — |
| kira_additive | real_prior | 1.020239 | 0.810072 | — |
| cond_user_itemtype | real_prior | 1.021235 | 0.811523 | 0.323963 |
| cond_user_sbert_item | real_prior | 1.021263 | 0.811568 | 0.321967 |
| cond_user_itemtype | random_prior | 1.021300 | 0.811686 | 0.325563 |
| cond_sbert_user_item | real_prior | 1.021309 | 0.811626 | 0.324944 |
| cond_sbert_user_item | random_prior | 1.021350 | 0.811698 | 0.325975 |
| cond_user_sbert_item | uniform_prior | 1.021354 | 0.811700 | 0.323202 |
| cond_user_itemtype | uniform_prior | 1.021354 | 0.811700 | 0.325442 |
| cond_sbert_user_item | uniform_prior | 1.021354 | 0.811700 | 0.325502 |
| cond_user_itemtype | shuffled_prior | 1.021372 | 0.811707 | 0.325477 |
| cond_sbert_user_item | shuffled_prior | 1.021377 | 0.811682 | 0.325248 |
| cond_user_sbert_item | shuffled_prior | 1.021395 | 0.811720 | 0.323122 |
| cond_user_sbert_item | random_prior | 1.021398 | 0.811714 | 0.323534 |
| baseline | baseline | 1.022014 | 0.812405 | — |

## Exploratory confirmation ranking at 10

Relevant items have ratings of at least 4; training interactions are
excluded from recommendation candidates. Values average ten paired seeds.

| Candidate | Variant | Recall@10 | NDCG@10 | MAP@10 | Coverage@10 | Novelty@10 |
|---|---|---:|---:|---:|---:|---:|
| baseline | baseline | 0.039260 | 0.037001 | 0.073231 | 0.259048 | 9.580288 |
| cond_sbert_user_item | real_prior | 0.038911 | 0.036765 | 0.072903 | 0.254032 | 9.571513 |
| cond_user_itemtype | real_prior | 0.039133 | 0.036931 | 0.073181 | 0.253714 | 9.575503 |
| cond_user_sbert_item | real_prior | 0.039354 | 0.037013 | 0.073340 | 0.252762 | 9.570907 |
| kira_additive | real_prior | 0.042690 | 0.040954 | 0.081798 | 0.256317 | 9.488433 |

## Interpretation

No new SBERT-conditioned residual prior cleared all paired null controls on selection validation. No new QCBM was trained.
On exploratory confirmation, the current prior reaches 1.021235 RMSE;
the SBERT-item and SBERT-user+item priors reach 1.021263 and 1.021309.
Neither improves the current static prior. The additive uniform/random
controls also beat the real additive SBERT prior on confirmation.
Paired seed intervals reflect training sensitivity on one fixed data
set, not sampling uncertainty. Independent confirmation requires a
new untouched data set or holdout.

Source tables: `selection_summary.csv`, `control_gate.csv`,
`exploratory_confirmation_summary.csv`,
`exploratory_paired_comparisons.csv`, and
`exploratory_ranking_metrics.csv`.
