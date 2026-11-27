# Static-v1 SBERT integration

This experiment shares the corrected static-v1 four-way chronological split,
MF hyperparameters, paired seeds, and KL/MMD residual-prior training loop. It
adds two synopsis-conditioned residual priors and reimplements Kira's additive
SBERT rating prior as a separate classical comparator. The previously viewed
confirmation partition is **exploratory** for this extension.

The movie synopsis CSV is local data at `data/movies_with_synopsis_complete.csv`.
It is intentionally excluded from commits by the repository's `data/` rule.
Its source provenance still needs to be documented before publication.

Use the `qprior` environment, then install the optional SBERT dependency:

```bash
python -m pip install -r experiments/static_v1_sbert/requirements.txt
python experiments/static_v1_sbert/run.py --stage prepare
python experiments/static_v1_sbert/run.py --stage selection
python experiments/static_v1_sbert/run.py --stage qcbm
python experiments/static_v1_sbert/run.py --stage exploratory
```

`prepare` encodes every synopsis with Kira's `all-MiniLM-L6-v2` model and
caches normalized 384-dimensional movie vectors. `selection` writes one row
per candidate/control/seed after each restored checkpoint, making reruns
resumable. It uses 20 factors, learning rate 0.01, L2 1e-4, batch size 1,024,
20 epochs, and seeds 0–9. The existing `cond_user_itemtype` candidate is rerun
as a paired reference.

`control_gate.csv` requires positive mean baseline RMSE gain, positive paired
mean and 95% bootstrap lower bound against every shuffled/uniform/random null,
and lower common-reference KL than every null. `qcbm` trains a new circuit only
when a new SBERT-conditioned prior passes this gate; otherwise it exits without
training. `exploratory` reads the frozen selection decision and selected model
checkpoints before evaluating the already-viewed confirmation partition.

Main outputs are under `results/static_v1_sbert/`: `selection_metrics.csv`,
`selection_summary.csv`, `control_gate.csv`, `selection_decision.json`,
`exploratory_confirmation_summary.csv`, `exploratory_paired_comparisons.csv`,
`exploratory_ranking_metrics.csv`, `exploratory_ranking_summary.csv`, and
`REPORT.md`. A passing QCBM is saved under
`models/qprior_winning/static_v1_sbert/`.

## Completed ten-seed run

Both new SBERT residual-prior candidates improved selection RMSE against the
paired baseline, but neither passed the shuffled/uniform/random control gate.
The QCBM stage therefore skipped training. Kira's additive comparator improved
RMSE against the baseline, while its uniform and random controls performed
better than its real synopsis prior. The complete selection, exploratory
confirmation, ranking, paired intervals, and interpretation are in
`results/static_v1_sbert/REPORT.md`. The corrected static-v1 result remains the
historical primary result.
