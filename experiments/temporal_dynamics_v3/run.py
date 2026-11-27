#!/usr/bin/env python3
"""Run the full classical temporal dynamics pilot using the frozen V2 split."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.temporal_qtp_v2.run_classical_gate import V2Config, array_hash, prepare_data, write_json  # noqa: E402
from experiments.temporal_qtp_v2.followup_controls import PairedUserBootstrap  # noqa: E402
from experiments.temporal_dynamics_v3.data import Batcher, build_examples, stratification  # noqa: E402
from experiments.temporal_dynamics_v3.training import fit, predict, state_statistics, transition_diagnostics  # noqa: E402


def training_specs(config):
    specs = [("M1", "bag", 0., "real", "real"), ("M2", "gru", 0., "real", "real"),
             ("M3", "time", 0., "real", "real"), ("M4_zero", "dynamics", 0., "real", "real")]
    for weight in config["transition_weights"]:
        if weight > 0:
            specs.append((f"M4_l{str(weight).replace('.', 'p')}", "dynamics", weight, "real", "real"))
    specs += [("M2_shuffled_train", "gru", 0., "shuffle", "real"),
              ("M3_shuffled_train", "time", 0., "shuffle", "real"),
              ("M3_constant_train", "time", 0., "real", "constant"),
              ("M3_random_gap_train", "time", 0., "real", "random")]
    return [{"name": name, "kind": kind, "weight": weight, "order": order, "gap": gap}
            for name, kind, weight, order, gap in specs]


def evaluation_specs(specs, selected):
    result = {spec["name"]: {"source": spec["name"], **spec} for spec in specs}
    result["M4_best"] = {**result[selected], "source": selected, "name": "M4_best"}
    for name, source, order, gap in (
        ("M2_order_perturbed", "M2", "shuffle", "real"),
        ("M3_order_perturbed", "M3", "shuffle", "real"),
        ("M3_constant_perturbed", "M3", "real", "constant"),
        ("M3_gap_perturbed", "M3", "real", "random")):
        result[name] = {**result[source], "source": source, "name": name, "order": order, "gap": gap}
    return result


def comparisons(specs):
    primary = [("M2", "M1", "order"), ("M3", "M2", "time"), ("M4_best", "M4_zero", "dynamics")]
    others = [("M2", "M2_order_perturbed", "test_time_order"),
        ("M2", "M2_shuffled_train", "retrained_order"),
        ("M3", "M3_order_perturbed", "time_model_test_time_order"),
        ("M3", "M3_shuffled_train", "time_model_retrained_order"),
        ("M3", "M3_constant_perturbed", "test_time_constant_gap"),
        ("M3", "M3_gap_perturbed", "test_time_random_gap"),
        ("M3", "M3_constant_train", "retrained_constant_gap"),
        ("M3", "M3_random_gap_train", "retrained_random_gap"),
        ("M4_best", "M2", "dynamics_architecture_vs_GRU"),
        ("M4_best", "M3", "dynamics_vs_time_model")]
    others += [(spec["name"], "M4_zero", "transition_weight") for spec in specs
               if spec["kind"] == "dynamics" and spec["weight"] > 0]
    return primary + others


def paired_tables(losses, users, seeds, specs, draws):
    bootstrap = PairedUserBootstrap(users, draws)
    rows, seed_rows = [], []
    for candidate, comparator, comparison in comparisons(specs):
        for metric in ("rmse", "mae", "mse"):
            kind = "mse" if metric == "rmse" else metric
            left, right = losses[(candidate, kind)], losses[(comparator, kind)]
            result = bootstrap.compare(left, right, root=metric == "rmse")
            rows.append({"candidate": candidate, "comparator": comparator, "comparison": comparison, "metric": metric,
                         **result, "positive_seed_fraction": result["positive_seeds"] / result["seeds"]})
            per_seed = (np.sqrt(right.mean(axis=1)) - np.sqrt(left.mean(axis=1)) if metric == "rmse"
                        else right.mean(axis=1) - left.mean(axis=1))
            seed_rows.extend({"seed": seed, "candidate": candidate, "comparator": comparator,
                              "comparison": comparison, "metric": metric, "gain": float(value)}
                             for seed, value in zip(seeds, per_seed))
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


def subgroup_tables(out, split, losses, indices, examples, strata, seeds, config):
    methods = ("M1", "M2", "M3", "M4_best", "M4_zero")
    rows, pairs = [], []
    users = examples["user"][indices]
    for axis, all_groups in strata.items():
        groups = all_groups[indices]
        for group in np.unique(groups):
            mask = groups == group
            for method in methods:
                for i, seed in enumerate(seeds):
                    rows.append({"axis": axis, "group": int(group), "method": method, "seed": seed,
                        "n": int(mask.sum()), "users": len(np.unique(users[mask])),
                        "rmse": float(np.sqrt(losses[(method, "mse")][i, mask].mean())),
                        "mae": float(losses[(method, "mae")][i, mask].mean())})
            bootstrap = PairedUserBootstrap(users[mask], config["subgroup_bootstrap_draws"])
            for candidate, comparator in (("M2", "M1"), ("M3", "M2"), ("M4_best", "M4_zero")):
                for metric in ("rmse", "mae"):
                    kind = "mse" if metric == "rmse" else metric
                    result = bootstrap.compare(losses[(candidate, kind)][:, mask], losses[(comparator, kind)][:, mask], root=metric == "rmse")
                    pairs.append({"axis": axis, "group": int(group), "candidate": candidate,
                        "comparator": comparator, "metric": metric, "n": int(mask.sum()),
                        "users": len(np.unique(users[mask])), **result})
    pd.DataFrame(rows).to_csv(out / f"{split}_subgroup_seed_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / f"{split}_subgroup_paired.csv", index=False)


def evaluate(split, out, indices, examples, strata, bundles, config, specs, selected, source):
    if split == "test" and not (out / "selection_manifest.json").exists():
        raise RuntimeError("Save validation selection before test evaluation")
    old = np.load(source / "artifacts" / f"{split}_predictions.npz")
    np.testing.assert_array_equal(examples["sample_id"][indices], old["sample_id"])
    np.testing.assert_array_equal(examples["target"][indices], old["target"])
    old.close()
    evaluation = evaluation_specs(specs, selected)
    rows, replicate_rows, diagnostic_rows, predictions, losses = [], [], [], {}, {}
    for seed in config["seeds"]:
        bundle = bundles[seed]
        for name, spec in evaluation.items():
            model = bundle["models"][spec["source"]]
            repeats = config["permutation_replicates"] if spec["order"] == "shuffle" or spec["gap"] == "random" else 1
            squared_errors, absolute_errors, raw_predictions = [], [], []
            for replicate in range(repeats):
                prediction, states = predict(model, bundle["batcher"], indices, config["batch_size"], spec["order"], spec["gap"], replicate)
                error = examples["target"][indices].astype(np.float64) - np.clip(prediction.astype(np.float64), 1, 5)
                squared_errors.append(error ** 2)
                absolute_errors.append(np.abs(error))
                raw_predictions.append(prediction)
                replicate_rows.append({"seed": seed, "method": name, "replicate": replicate,
                    "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))})
                if spec["kind"] == "dynamics" and name != "M4_best":
                    diagnostic_rows.append({"seed": seed, "method": name, "weight": spec["weight"],
                        "scope": f"{split}_pre_target_only", **state_statistics(states, examples["user"][indices],
                        examples["timestamp"][indices], error ** 2)})
            mse, mae = np.mean(squared_errors, axis=0), np.mean(absolute_errors, axis=0)
            losses.setdefault((name, "mse"), []).append(mse)
            losses.setdefault((name, "mae"), []).append(mae)
            predictions[f"{name}_seed_{seed}"] = np.stack(raw_predictions)
            rows.append({"seed": seed, "method": name, "rmse": float(np.sqrt(mse.mean())),
                         "mae": float(mae.mean()), "permutation_replicates": repeats})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / f"{split}_seed_metrics.csv", index=False)
    pd.DataFrame(replicate_rows).to_csv(out / f"{split}_replicate_metrics.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(out / f"{split}_latent_diagnostics.csv", index=False)
    summary = metrics.groupby("method", sort=False).agg(rmse=("rmse", "mean"), rmse_sd=("rmse", "std"),
        mae=("mae", "mean"), mae_sd=("mae", "std"), seeds=("seed", "nunique")).reset_index()
    summary.to_csv(out / f"{split}_summary.csv", index=False)
    losses = {key: np.stack(value) for key, value in losses.items()}
    paired, per_seed = paired_tables(losses, examples["user"][indices], config["seeds"], specs, config["bootstrap_draws"])
    paired.to_csv(out / f"{split}_paired_comparisons.csv", index=False)
    per_seed.to_csv(out / f"{split}_paired_seed_gains.csv", index=False)
    subgroup_tables(out, split, losses, indices, examples, strata, config["seeds"], config)
    # Pairing can be reconstructed from the saved individual replicate predictions.
    np.savez_compressed(out / "artifacts" / f"{split}_predictions.npz",
        sample_id=examples["sample_id"][indices], user=examples["user"][indices], target=examples["target"][indices], **predictions)
    primary = summary.loc[summary["method"].isin(["M1", "M2", "M3", "M4_zero", "M4_best"])]
    print(f"{split}:\n{primary.to_string(index=False)}", flush=True)
    return paired


def decision(evidence, config, diagnostics, selected):
    findings = {}
    for comparison in ("order", "time", "dynamics"):
        row = evidence.loc[(evidence["comparison"] == comparison) & (evidence["metric"] == "rmse")].iloc[0]
        credible = bool(row["user_ci_low"] > 0 and row["seed_ci_low"] > 0 and row["positive_seed_fraction"] >= .8 and row["seeds"] >= 5)
        findings[comparison] = {"gain": float(row["gain"]), "user_ci_low": float(row["user_ci_low"]),
            "user_ci_high": float(row["user_ci_high"]), "credible_consistent_gain": credible,
            "practically_meaningful": bool(row["gain"] >= config["practical_rmse_gain"]),
            "positive_seeds": int(row["positive_seeds"]), "seeds": int(row["seeds"])}
    latent = diagnostics.loc[diagnostics["method"] == selected]
    noncollapsed = bool(len(latent) and not latent["collapsed"].any())
    dynamics = findings["dynamics"]["credible_consistent_gain"] and findings["dynamics"]["practically_meaningful"] and noncollapsed
    order = findings["order"]["credible_consistent_gain"] and findings["order"]["practically_meaningful"]
    time_effect = findings["time"]["credible_consistent_gain"] and findings["time"]["practically_meaningful"]
    outcomes = []
    if dynamics:
        outcomes.append("A: explicit transitions justify a future matched classical/quantum-target proposal")
    if order and not dynamics:
        outcomes.append("B: order helps; explicit transition benefit is unconfirmed")
    if time_effect:
        outcomes.append("C: historical elapsed time helps")
    if not outcomes:
        outcomes.append("D: no convincing practically meaningful temporal effect in this pilot")
    return {"outcomes": outcomes, "findings": findings, "noncollapsed_selected_M4": noncollapsed,
        "propose_future_quantum_transition_study": dynamics, "quantum_training_performed": False,
        "recommendation": ("Propose discretization and a matched classical transition-prior baseline; do not implement quantum models."
                           if dynamics else "NO-GO for a quantum transition prior under the current rating-prediction task."),
        "practical_rmse_threshold": config["practical_rmse_gain"],
        "limits": ["Shared validation for checkpoints and transition weight selection.",
                   "Previously inspected MovieLens test and five training seeds.",
                   "Separate user/seed intervals, no multiplicity adjustment or joint uncertainty.",
                   "M1 is unordered only within the common recent-history window; permutation perturbations are distribution shifts."]}


def run(args):
    started = time.monotonic()
    out, source = args.out_dir.resolve(), args.source.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    config = json.loads(args.config.read_text())
    if args.seeds is not None:
        config["seeds"] = args.seeds
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.bootstrap_draws is not None:
        config["bootstrap_draws"] = args.bootstrap_draws
    config["threads"] = 1
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Seeds must be nonempty and unique")
    if config["epochs"] < 1 or config["permutation_replicates"] < 2:
        raise ValueError("Need positive epochs and multiple perturbation replicates")
    if 0 not in config["transition_weights"] or not any(weight > 0 for weight in config["transition_weights"]):
        raise ValueError("Transition grid must contain zero and positive candidates")
    out.mkdir(parents=True, exist_ok=True)
    (out / "artifacts").mkdir()
    original = json.loads((source / "run_manifest.json").read_text())
    data = prepare_data(V2Config(Path(original["data_dir"]), out, out, Path("unused")))
    if data.split_fingerprint != original["split"]["split_fingerprint"]:
        raise ValueError("The V2 data/split fingerprint changed")
    frame = data.ratings.copy().reset_index(drop=True)
    examples, time_statistics = build_examples(frame, config["window"])
    strata, stratum_definitions = stratification(frame, examples)
    splits = {split: np.flatnonzero((frame["split"].to_numpy() == split) & frame["known_user"].to_numpy() & frame["known_item"].to_numpy())
              for split in ("train", "val", "test")}
    specs = training_specs(config)
    source_checkpoint = source / "artifacts/reference_seed_0.pt"
    state = torch.load(source_checkpoint, weights_only=True, map_location="cpu")
    original_parameters = sum(value.numel() for key, value in state.items() if key != "mean")
    manifest = {"config": config, "source": str(source), "split": data.split_report,
        "user_mapping_hash": array_hash(np.array(sorted(data.user_to_idx.items()))),
        "item_mapping_hash": array_hash(np.array(sorted(data.item_to_idx.items()))),
        "training_targets_hash": array_hash(examples["sample_id"][splits["train"]], examples["target"][splits["train"]]),
        "history_hash": array_hash(examples["history_positions"], examples["items"], examples["ratings"]),
        "time_normalization": time_statistics, "stratum_definitions": stratum_definitions,
        "original_reference_parameters": original_parameters,
        "original_reference_training_rows": original["reference_rows"],
        "source_checkpoint_sha256": hashlib.sha256(source_checkpoint.read_bytes()).hexdigest(),
        "source_run_manifest_sha256": hashlib.sha256((source / "run_manifest.json").read_bytes()).hexdigest(),
        "source_files_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("run.py", "training.py", "models.py", "data.py", "config.json")},
        "training_plan": specs, "test_globally_virgin": False, "test_requested": args.evaluate_test,
        "libraries": {"numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__},
        "strict_causality_violations": int((examples["max_history_timestamp"] >= examples["timestamp"]).sum())}
    write_json(out / "run_manifest.json", manifest)
    write_json(out / "config.json", config)
    models, model_rows, histories, latent_rows = {}, [], [], []
    for seed in config["seeds"]:
        batcher = Batcher(examples, seed, config["permutation_replicates"])
        bundle = {"batcher": batcher, "models": {}}
        rng = np.random.default_rng(seed + 881)
        diagnostic_indices = np.sort(rng.choice(splits["train"], min(config["diagnostic_train_samples"], len(splits["train"])), replace=False))
        for spec in specs:
            print(f"seed={seed}: train {spec['name']} ({config['epochs']} epochs)", flush=True)
            model, history, metadata = fit(spec, config, batcher, splits["train"], splits["val"], len(data.user_to_idx), len(data.item_to_idx), seed)
            bundle["models"][spec["name"]] = model
            torch.save(model.state_dict(), out / "artifacts" / f"{spec['name']}_seed_{seed}.pt")
            model_rows.append({"seed": seed, **spec, **metadata})
            histories.extend({"seed": seed, "method": spec["name"], **row} for row in history)
            # Persist after each model so a resource interruption retains results.
            pd.DataFrame(model_rows).to_csv(out / "model_runs.csv", index=False)
            pd.DataFrame(histories).to_csv(out / "training_history.csv", index=False)
            if spec["kind"] == "dynamics":
                diagnostic, arrays = transition_diagnostics(model, batcher, diagnostic_indices, config)
                latent_rows.append({"seed": seed, "method": spec["name"], "weight": spec["weight"],
                                    "scope": "training_only_observed_update", **diagnostic})
                np.savez_compressed(out / "artifacts" / f"{spec['name']}_training_latents_seed_{seed}.npz", **arrays)
            print(f"seed={seed}: {spec['name']} best epoch={metadata['selected_epoch']}, val RMSE={metadata['checkpoint_val_rmse']:.6f}, runtime={metadata['runtime_seconds']:.1f}s", flush=True)
        models[seed] = bundle
    model_table = pd.DataFrame(model_rows)
    dynamics = model_table.loc[model_table["kind"] == "dynamics"]
    ranked = dynamics.groupby(["name", "weight"], as_index=False)["checkpoint_val_rmse"].mean()
    positive = ranked.loc[ranked["weight"] > 0].sort_values(["checkpoint_val_rmse", "weight"], kind="stable").iloc[0]
    allowing_zero = ranked.sort_values(["checkpoint_val_rmse", "weight"], kind="stable").iloc[0]
    selected = str(positive["name"])
    write_json(out / "selection_manifest.json", {"selected_positive_M4": positive.to_dict(),
        "selected_allowing_zero": allowing_zero.to_dict(), "selection_metric": "mean validation RMSE across matched seeds",
        "test_evaluated_at_selection": False, "checkpoint_rule": "restore each candidate's minimum validation RMSE epoch"})
    pd.DataFrame(latent_rows).to_csv(out / "training_latent_diagnostics.csv", index=False)
    evidence = evaluate("validation", out, splits["val"], examples, strata, models, config, specs, selected, source)
    diagnostics = pd.read_csv(out / "validation_latent_diagnostics.csv")
    if args.evaluate_test:
        evidence = evaluate("test", out, splits["test"], examples, strata, models, config, specs, selected, source)
        diagnostics = pd.read_csv(out / "test_latent_diagnostics.csv")
    write_json(out / "decision.json", {"evidence_split": "test" if args.evaluate_test else "validation",
        **decision(evidence, config, diagnostics, selected)})
    write_json(out / "completion.json", {"runtime_seconds": time.monotonic() - started,
        "models_trained": len(model_rows), "test_evaluated": args.evaluate_test,
        "quantum_training_performed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/temporal_qtp_v2/classical_gate_5seeds")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results/temporal_dynamics_v3/pilot_5seeds")
    parser.add_argument("--seeds", type=lambda s: [int(value) for value in s.split(",")])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--bootstrap_draws", type=int)
    parser.add_argument("--evaluate_test", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
