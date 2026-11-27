# QTP-V2: first establish E2 versus E4

The focused shuffled-order/static-user/direct-correction follow-up is specified
in [FOLLOWUP_PROTOCOL.md](FOLLOWUP_PROTOCOL.md). It loads the saved five-seed
models and keeps the original E2/E4 experiment intact.

```bash
python3 -m unittest discover -s tests -p 'test_temporal_qtp*.py' -v
python3 experiments/temporal_qtp_v2/run_classical_followup.py \
  --out_dir results/temporal_qtp_v2/followup_smoke \
  --seeds 0 --permutations 20 --bootstrap_draws 100
python3 experiments/temporal_qtp_v2/run_classical_followup.py \
  --out_dir results/temporal_qtp_v2/classical_followup_5seeds --evaluate_test
```

The first command after tests is a validation-only pipeline check. The full run
uses 200 MI permutations and 2,000 paired user-bootstrap resamples by default.

Generate the follow-up report and uncertainty plot:

```bash
python3 experiments/temporal_qtp_v2/analyze_classical_followup.py \
  results/temporal_qtp_v2/classical_followup_5seeds
```

The completed follow-up recommends **NO-GO for QCBM training**. Original
predictions reproduce exactly. Real E4/KL test RMSE is `1.004524`, versus
`1.004439` for rebuilt-order shuffled KL and `1.004481` for static-user KL;
real-order advantages over these controls have user intervals crossing zero.
Real prior test NLL does beat both tables, but direct correction (`1.006729`
RMSE) remains worse than E2 (`1.004684`). Validation MI excess above a
within-user permutation baseline is small and inconsistent across seeds.
Full RMSE/MAE/NLL results, all paired intervals, permutation diagnostics and
remaining uncertainty are in the saved follow-up `REPORT.md`.

This is the classical decision gate for the QTP plan. E2 is a frozen GRU plus
a trainable residual correction head with rating loss only. E4 uses the same
GRU, head, initialization, batches, optimizer, epochs, evaluation rows, and
checkpoint rule, adding `lambda * KL(q(correction) || P(bin | history_state))`.
No QCBM is imported or trained by this runner.

## Existing code and deliberate changes

- `experiments/temporal_v2/run_temporal_v2.py` fits supervised classical/PQC
  residual regressors. That experiment does not implement E2/E4 or a frozen
  generative transition prior; its positive temporal regression result does
  not establish that a temporal **prior** helps.
- Reuse its `prepare_data`: approximately 80/10/10 per user, with timestamp
  blocks kept intact and unknown outer-training items excluded as targets in
  validation/test. Reuse its hashing, deterministic seed, and JSON helpers.
- Do not reuse its historical test-selected MF settings. This narrow gate
  trains a compact GRU directly. E0/MF reproduction and quantum experiments
  are deferred; this is not the whole implementation plan.
- Train the reference GRU for a fixed epoch count on the first approximately
  75% of **outer training**, separately within each user at timestamp-block
  boundaries. Freeze it. The remaining outer-training suffix supplies
  held-out reference predictions, residual bin edges, empirical prior counts,
  and head-training examples. No suffix/validation/test labels train the GRU.
  This is a chronological holdout alternative to out-of-fold residuals; it
  deliberately uses less reference-training data than a full-train baseline.
- Fit 16-state K-means on prefix-only causal GRU hidden states. Residuals use
  16 equal-width bins over the calibration residual range; out-of-range
  residuals enter the edge bins. These fits are frozen across all variants
  within a seed, and refitted for each independent reference-training seed.
- Each target sees at most the last 10 strictly earlier observed events.
  Same-time ratings never enter one another's histories. Inputs are item
  embedding, centered rating, and log-scaled age relative to the target.
  Previously observed validation/test events may inform later predictions,
  matching the existing online evaluation policy. These events never fit
  weights, clusters, bins, or prior tables.

## Comparisons and selection

E2 versus E4 is the primary comparison. Also run E7 (history-independent
residual marginal), matched-marginal residual-label permutation, uniform,
and random priors. E7 exactly matches E4's smoothed joint residual marginal.
The permutation preserves state counts and global residual-bin frequencies.
It destroys state/residual alignment; it is **not** the plan's E6, which must
rebuild histories after shuffling each user's training order. E6 remains
required before concluding that chronological structure drives any gain.

All positive-lambda candidates share the same search budget. The manifest
reports both the best positive-lambda candidate and each family's selection
allowing lambda zero. Primary reported E4 uses positive lambda so that selecting
E2 cannot be mistaken for evidence that a temporal prior helps.

For each candidate restore the epoch with lowest validation RMSE, then select
one hyperparameter configuration per variant by mean validation RMSE across
matched seeds. This initial gate uses the same validation set for checkpoint
and hyperparameter selection; it is exploratory, not nested confirmation.
Test scoring is optional and occurs only after `selection_manifest.json` is
written. Existing MovieLens test rows have already been examined in other
experiments; they cannot provide globally untouched confirmation.

## Commands

Run tests:

```bash
python3 -m unittest discover -s tests -p 'test_temporal_qtp_v2.py' -v
```

Small end-to-end smoke check (validation only):

```bash
python3 experiments/temporal_qtp_v2/run_classical_gate.py \
  --out_dir results/temporal_qtp_v2/smoke \
  --seeds 0 --reference_epochs 2 --head_epochs 2 \
  --lambdas 0.01 --temperatures 0.1
```

Initial five-seed classical gate:

```bash
python3 experiments/temporal_qtp_v2/run_classical_gate.py \
  --out_dir results/temporal_qtp_v2/classical_gate \
  --seeds 0,1,2,3,4 --reference_epochs 12 --head_epochs 20
```

Add `--evaluate_test` at invocation to evaluate the validation-frozen models on
test after selection. Output directories must be empty; prior runs are never
overwritten. Use the `qprior` environment or the bundled Codex Python if needed.

Generate the report from a completed run without retraining:

```bash
python3 experiments/temporal_qtp_v2/analyze_classical_gate.py \
  results/temporal_qtp_v2/classical_gate_5seeds
```

The initial five-seed run (`classical_gate_5seeds`, 2026-10-29) selects E4
`lambda=0.1, tau=0.3, alpha=0.5` using validation only. Test RMSE is
`1.004684` for E2 and `1.004524` for E4. All five seeds improve, but the paired
user-cluster interval for the `0.000160` gain is `[-0.000140, 0.000510]`.
Conditional validation NLL improves over the marginal in every seed, while
downstream rating improvement remains unconfirmed. The classical gate fails;
no QCBM should be trained on this evidence. See the saved `REPORT.md`.

## Evidence and decision rule

Outputs include all validation candidates and training histories, the frozen
selection manifest, per-seed RMSE/MAE, paired E4 comparisons, state occupancy
and entropy, conditional-versus-marginal validation NLL, and calibration mutual
information. Training mutual information is descriptive and cannot by itself
establish out-of-sample information. Binary artifacts preserve states, tables,
bin boundaries, reference/head parameters, and per-example selected predictions.

Report positive `RMSE(comparator) - RMSE(E4)` as an E4 gain. Bootstrap users as
clusters, preserving identical examples and the same user draw across seeds.
Also report separate paired training-seed intervals and mean paired squared
error differences. User intervals condition on the fitted seeds; seed intervals
condition on this data set. They are not a joint uncertainty estimate and are
not corrected for multiple comparisons.

A first screen passes only if at least five seeds have positive mean gain and
positive user- and seed-interval lower bounds against E2 and every null, with
non-degenerate calibration states. Passing this exploratory screen still leaves
`qcbm_training_ready=false`: the rebuilt-order control and stronger confirmation
are required before quantum optimization. If E4 does not beat E2, investigate
history states, conditional predictive information, and loss integration first.
