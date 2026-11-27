# Temporal V2 runner

This directory contains the supervised temporal-residual experiment. It does
not import or alter the V1 static QCBM priors.

Run the four gates from the repository root with the `qprior` environment:

```bash
python experiments/temporal_v2/run_temporal_v2.py --stage 1
python experiments/temporal_v2/run_temporal_v2.py --stage 2 --seeds 0 --run_name pilot_seed0
python experiments/temporal_v2/run_temporal_v2.py --stage 2 --seeds 0,1,2,3,4 --run_name confirmation_5seeds
python experiments/temporal_v2/run_temporal_v2.py --stage 3 --seeds 0
python experiments/temporal_v2/run_temporal_v2.py --stage 4 --seeds 0,1,2,3,4
```

Stages 3 and 4 refuse to run unless the preceding saved gate passes. The
quantum runner uses exact expectation values (`shots=None`); it has no
finite-shot or hardware mode.
