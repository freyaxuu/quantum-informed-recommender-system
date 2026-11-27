# Focused classical QTP follow-up protocol

This stage reuses `results/temporal_qtp_v2/classical_gate_5seeds/` without
retraining any GRU, cluster centers, bins, or original E2/E4 heads. It preserves
the original train/validation/test split and exactly the original evaluation
IDs and predictions. No quantum circuit is trained. The following choices are
fixed before examining new test results.

## Training-order shuffle

For each matched model seed, permute all interaction identities within each
user's **outer training** sequence onto that user's existing timestamp slots.
Item/rating/interaction-ID travel together. Rebuild histories from strictly
earlier synthetic timestamp blocks; do not admit the target or a tied event.
Apply the original frozen GRU and original cluster centers. Reorder the resulting
states back to the identities of the original 20,065 held-out calibration
targets. Their original real-history frozen-reference residual bins are kept
fixed. Thus the shuffled table changes the history-state/residual association,
while preserving eligible target identities, the residual marginal, and the
leakage-controlled reference-residual definition. Residuals are not recomputed
under artificial histories, which would change both the conditioning variable
and the target distribution.

Only the prior table sees shuffled histories. Head fitting and validation/test
use the original history features and base predictions. Validation/test
sequences, including their real training prefixes, are unchanged. The shuffled
sequence is an artificial training null, not an admissible real-time history;
its original wall-clock order is deliberately destroyed. One shuffle per model
seed is used; repeated shuffle-seed uncertainty remains a limitation.

## Static user-state conditioning

Average each user's frozen-GRU pre-target hidden states over the original
reference-training prefix. Assign this single representation using the same
frozen cluster centers, and keep the state fixed for every subsequent
calibration/validation/test prediction. All prefix timestamps must precede the
first head-training target for that user. No calibration, validation, or test
rating enters this static representation. This is a conservative static control:
using a summary of all outer training for the earlier head-training targets
would expose future observations. The temporal head input remains unchanged;
only the empirical prior's conditioning state becomes static.

## Integration controls and validation-only selection

For shuffled and static priors fit identical KL correction heads on the same
real calibration examples, with the original lambda/temperature grid and
original smoothing. Include zero by reusing E2. Report both a matched-setting
control at the original E4 hyperparameters and a separately validation-tuned
control so that a poor setting cannot artificially favor real E4.

For each empirical/null table use the direct correction
`reference + beta * sum_b P(b | state) * bin_center[b]`.
Select beta from `{0, .05, .1, .25, .5, 1}` using mean validation RMSE across the
same five seeds. Retain bin centers, smoothing, and tables unchanged. Also run
direct static, shuffled, marginal, label-permuted, uniform, and random controls.
The zero-strength option is the frozen reference, not E2. Direct and KL
integration are separately reported; neither method is selected using test.

Write one selection manifest for every newly selected model/strength before
extracting or scoring test targets. Existing E2/E4 and existing null-head
checkpoints remain frozen. Restore each new head's minimum-validation-RMSE
epoch just as in the original protocol. This shares validation for epochs and
hyperparameters, so inference remains exploratory.

## Metrics and information diagnostics

Report RMSE/MAE, empirical-table conditional NLL on original reference-residual
bins, and a separately labeled soft-bin NLL of the predicted scalar correction.
The latter uses the original E4 temperature for all methods and is a diagnostic,
not a calibrated predictive likelihood. E2 and the bare reference have no prior;
their table-NLL reference is explicitly the history-independent marginal. A
direct head and a KL head using the same table have identical table NLL.

Use paired user-cluster bootstrap with 2,000 resamples, the same user draw shared
across matched training seeds, and separate paired-seed intervals. Report RMSE,
MAE, per-interaction squared-error and NLL gains with positive values meaning
the named candidate is better. Do not treat separate user/seed intervals as a
joint uncertainty interval. Intervals are not multiplicity corrected.

On calibration and validation, estimate discrete plug-in mutual information
`I(state; residual_bin)` and `H(bin | state)`, with 200 global label permutations
for finite-sample bias and 200 within-user label permutations that preserve
user-level residual distributions. Also report `I(temporal_state; bin |
static_state)` with the same nulls. Negative observed-minus-null estimates are
retained. Permutations and validation diagnostics never fit the original tables;
test bins never enter any information-estimator fit or hyperparameter search.
Permutation p-values are Monte Carlo association diagnostics, not a test of
causal temporal effects in dependent sequences.

For the QCBM recommendation require a real-order method to beat E2 and all
corresponding static/shuffled/marginal/permuted/uniform/random controls with
positive user and seed interval lower bounds. As a transparent working practical
screen, require at least `0.001` RMSE gain over E2 (about 0.1% at RMSE 1);
this threshold is a research choice, not a universal definition of usefulness.
Also require held-out table-NLL gains over the shuffled and static tables.
If these conditions fail, recommend no-go for QCBM training. Even a pass needs
external replication because this MovieLens test set was inspected previously.
