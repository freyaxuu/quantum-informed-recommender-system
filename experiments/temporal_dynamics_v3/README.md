# V3 classical temporal dynamics pilot

This separate pilot tests unordered recent history, chronological ordering,
historical elapsed time, and explicit latent-transition learning. V1/V2 files
and saved models remain unchanged. No quantum code is imported or trained.

## Reused baseline and preprocessing

The QTP-V2 reference GRU has item embeddings of dimension 16, a hidden size of
16, scalar user/item biases, and a `32 -> 32 -> 1` tanh rating head. Its input
is item embedding, centered rating, and target-relative event age. It has
31,181 trainable parameters (source seed-0 checkpoint). It trained for 12 fixed
epochs on 59,543 prefix events with Adam, learning rate .003, weight decay
.0001, and batch size 1,024. QTP correction heads were trained separately.
Those results cannot serve as a matched V3 comparator.

Reuse V2 `prepare_data`, deterministic seeding/hashing, strict causal history
construction, and paired user-bootstrap machinery. The same timestamp-block
80/10/10 split has 79,608 training, 10,066 known-item validation, and 10,239
known-item test targets. Reuse identical ID mappings and verify evaluation IDs
against QTP-V2. Earlier observed validation/test ratings may inform strictly
later predictions, as in V2. Same-time target peers are excluded.

Train every V3 model from scratch on the same **full outer training** set,
since this experiment needs no held-out reference residuals. Keep the rating
target, candidate item, split, history window (10 events), embedding sizes,
optimizer, batching, epochs, checkpoint rule, and clipping policy common. M1
is unordered within the same recent window; selecting a recent window still
provides recency information. This is not an all-history bag versus a truncated
sequence comparison.

M3 replaces target-relative ages with `log1p(historical inter-event gap / day)`.
Normalize using unique outer-training events only. The first event's gap is
zero. A window's oldest token can use its already-observed predecessor's
timestamp. The model never receives the current target timestamp or gap to the
unobserved target. Target-time gaps are retained only for reporting strata.

## Models and fixed experiment choices

- M1: token MLP `17 -> 48`, mean pool valid tokens, then `48 -> 16` tanh.
  The permutation-invariant encoder has 32 fewer parameters than the M2 GRU.
- M2: GRU on item embedding and centered rating, without time inputs.
- M3: M2 plus one normalized historical-gap channel (48 extra parameters).
- M4: M2's encoder, a `16 -> 16` projection and LayerNorm, and the common
  rating head consuming that projected state. A transition MLP consumes the
  projected state plus the observed next interaction (item/rating) during
  training. Its normalized output predicts a stop-gradient projected next-GRU
  state. The auxiliary target is formed by one GRU update after the pre-target
  history. This local update has at most 11 events, while rating histories
  remain the shared 10-event window.

M4's loss is rating MSE plus lambda times transition MSE and a small variance
penalty: `transition_MSE + .1 * mean(relu(.1 - std(z, dim=batch))^2)`.
LayerNorm acts per sample; no validation/test statistics normalize latents.
The rating predictor uses `z`, so the transition loss affects its encoder and
representation. The target is fully detached. The zero-weight control has
exactly the same modules, parameters, initialization and minibatch order.
At validation/test prediction no auxiliary update or current observed target
rating is used. Auxiliary transition error/displacement targets are evaluated
on a fixed training-only diagnostic sample; validation/test diagnostics use
pre-target latent states only.

Use five seeds and the saved JSON defaults. Train all candidates for 20 epochs;
each restores its own lowest validation-RMSE epoch. M4 chooses one strictly
positive lambda by mean validation RMSE across seeds, and separately records
the winner allowing zero. Freeze selection before any test scoring. Validation
is shared for checkpoint and weight selection, so this remains exploratory.

## Controls

For M2/M3 train a separate shuffled-history model using reproducible per-target
permutations of **only the same eligible past tokens**. No event from outside
the original causal window is admitted. A time-aware shuffled token carries its
original observed gap with it; gaps are not reconstructed from a fictitious
chronology. Early checkpoints use replicate zero on validation. Separately
apply three test-time/validation perturbations to each chronologically trained
model and label those as perturbations, not retrained controls. Evaluate the
shuffled-trained models over the same three permutation replicates.

For M3 additionally train constant-gap and randomized-gap models, and evaluate
constant/randomized gaps as perturbations of the real-gap trained model.
Constant normalized gap is zero (the training log-gap mean). Randomized gaps
permute only eligible historical gaps while item/rating order stays unchanged.
The same three replicates are used; padded tokens never become valid history.
For replicate conditions average per-interaction squared/absolute losses over
replicates, then compute metrics. Do not average predictions into an ensemble.
Save individual replicate results separately.

## Statistics and diagnostics

Primary paired gains: M2 over M1, M3 over M2, positive-lambda M4 over its zero
control. Save RMSE/MAE/MSE differences, positive-seed fractions, 2,000 paired
user-cluster bootstrap draws shared across training seeds, and separate seed
intervals. These intervals do not estimate joint user/training uncertainty and
are not multiplicity adjusted. A working meaningful-effect threshold is .001
RMSE, stated separately from interval significance and seed consistency.

Stratify using full eligible history length (not truncated length), strictly
past interaction frequency, train-only user activity, and target-time gap
(reporting only). Fit any numeric quantile boundaries on training only. Save
subgroup metrics and primary paired subgroup intervals; do not tune on them.

Report M4 latent variance, effective rank, train-only one-step displacement and
transition error, strict-time latent lag correlation, and displacement/error
association. Low transition error alone is not success. If M4 has credible,
consistent and practically meaningful gain and noncollapsed states, recommend
a future discretized transition-prior study with matched empirical/classical
baselines; do not implement it. Otherwise classify order/time effects separately
and keep the quantum gate closed. Previously inspected MovieLens test rows
cannot establish independent confirmation.

## Reproduction

```bash
python3 -m unittest discover -s tests -p 'test_temporal_dynamics_v3.py' -v
python3 experiments/temporal_dynamics_v3/run.py \
  --out_dir results/temporal_dynamics_v3/smoke --seeds 0 --epochs 2
python3 experiments/temporal_dynamics_v3/run.py \
  --out_dir results/temporal_dynamics_v3/pilot_5seeds --evaluate_test
python3 experiments/temporal_dynamics_v3/analyze.py \
  results/temporal_dynamics_v3/pilot_5seeds
```

Output directories must be empty. Binary model/prediction artifacts stay local
under ignored `artifacts/`; summaries, configurations, checkpoints' provenance,
histories, metrics, diagnostics, figures and report remain organized under the
new results directory.

## Completed five-seed pilot (2026-10-29)

All 60 models completed 20 epochs (about 680 seconds total). Nine targeted unit
tests passed. Validation/test IDs and labels exactly match QTP-V2, saved metrics
reconstruct from per-replicate predictions, and matched initialization/source
checks pass. M4 selects `lambda=1.0` on validation, including when zero is allowed.

| Model | Val RMSE | Test RMSE | Test MAE | Parameters |
|---|---:|---:|---:|---:|
| M1 Bag | 0.951739 | 0.992217 | 0.791040 | 31,101 |
| M2 GRU | 0.955329 | 0.995311 | 0.792913 | 31,133 |
| M3 Time GRU | 0.954337 | 0.994984 | 0.793773 | 31,181 |
| M4 Transition | 0.954923 | 0.994964 | 0.794188 | 33,085 |
| M4 Zero | 0.956366 | 0.995967 | 0.794569 | 33,085 |

Primary RMSE gains and paired user-clustered 95% intervals:

- Order (M2 over M1): `-0.003094 [-0.006165, +0.000329]`, 0/5 positive seeds.
- Time (M3 over M2): `+0.000327 [-0.001024, +0.001578]`, 4/5 positive seeds.
- Dynamics (M4 over zero): `+0.001003 [-0.000046, +0.002006]`, 4/5 positive seeds.

The latent states did not collapse, but the dynamics interval crosses zero;
the separate seed interval also crosses zero. Real historical gaps do not beat
constant/randomized-gap controls. Test-time order perturbation hurts GRUs, yet
separately retrained shuffled-history comparisons remain inconclusive. This is
outcome D under the prespecified credible/practical screen, with a positive
M4 trend worth distinguishing from a proven absence of effect. **NO-GO for a
quantum transition prior on the present evidence.**

Full report, ablations, strata, diagnostics and four figures:
`results/temporal_dynamics_v3/pilot_5seeds/REPORT.md`.
