#!/usr/bin/env python3
"""Follow-up controls for the saved five-seed QTP classical experiment."""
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

from experiments.temporal_qtp_v2.run_classical_gate import (  # noqa: E402
    Config, CorrectionHead, ReferenceGRU, V2Config, array_hash, causal_examples,
    corrected_prediction, empirical_table, extract, fit_head, prediction_metrics,
    prepare_data, set_seed, split_reference_train, write_json,
)
from experiments.temporal_qtp_v2.followup_controls import (  # noqa: E402
    PairedUserBootstrap, assign_states, information_diagnostics, prior_nll,
    shuffle_training_order, softbin_nll, static_user_states,
)

ORIGINAL = {"E2": "E2_no_prior", "real_KL": "E4_empirical", "marginal_KL": "E7_marginal",
            "permuted_KL": "permuted", "uniform_KL": "uniform", "random_KL": "random"}
FAMILIES = ("real", "shuffled", "static", "marginal", "permuted", "uniform", "random")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_head(path, dimension):
    model = CorrectionHead(dimension)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def contrast_list():
    contrasts = [("real_KL", name) for name in ("E2", "shuffled_KL_matched", "shuffled_KL_tuned",
                 "static_KL_matched", "static_KL_tuned", "marginal_KL", "permuted_KL", "uniform_KL", "random_KL")]
    contrasts += [("real_direct", name) for name in ("reference", "E2", "real_KL", "static_direct",
                  "shuffled_direct", "marginal_direct", "permuted_direct", "uniform_direct", "random_direct")]
    contrasts += [(name, "E2") for name in ("static_KL_tuned", "shuffled_KL_tuned", "static_direct", "shuffled_direct")]
    return contrasts


def evaluate_split(split, out, source, cfg, seeds, bundles, selections, evaluate_test,
                   examples, test_indices, args):
    if split == "test" and not (evaluate_test and (out / "selection_manifest.json").exists()):
        raise RuntimeError("Test evaluation requires a frozen selection manifest")
    rows, information_rows, information_raw, predictions = [], [], {}, {}
    losses = {}
    identity = None
    audit = []
    with np.load(source / "artifacts" / f"{split}_predictions.npz") as old_predictions:
        for seed in seeds:
            bundle = bundles[seed]
            if split == "validation":
                features = bundle["val"]
            else:
                features = extract(bundle["reference"], examples, test_indices, cfg.batch_size)
                features["state"] = assign_states(features["hidden"], bundle["centers"])
            np.testing.assert_array_equal(features["sample_id"], old_predictions["sample_id"])
            np.testing.assert_array_equal(features["target"], old_predictions["target"])
            if identity is None:
                identity = {key: features[key] for key in ("sample_id", "user", "target")}
            else:
                for key in identity:
                    np.testing.assert_array_equal(identity[key], features[key])
            bins = np.searchsorted(bundle["edges"][1:-1], features["target"] - features["base"], side="right")
            states = {family: (bundle["static_lookup"][features["user"]] if family == "static" else features["state"])
                      for family in FAMILIES}
            table_nll = {family: prior_nll(prior, states[family], bins) for family, prior in bundle["priors"].items()}
            for method, selection in selections.items():
                family = selection["family"]
                if selection["kind"] == "reference":
                    pred = features["base"]
                elif selection["kind"] == "direct":
                    expectation = bundle["priors"][family] @ bundle["bin_centers"]
                    pred = features["base"] + selection["beta"] * expectation[states[family]]
                else:
                    head = bundle["heads"][method] if selection["kind"] == "original" else bundle["new_heads"][(family, selection["key"])]
                    pred = corrected_prediction(head, features)
                if method in ORIGINAL:
                    saved = old_predictions[f"{ORIGINAL[method]}_seed_{seed}"]
                    np.testing.assert_allclose(pred, saved, rtol=0, atol=1e-7)
                    audit.append({"seed": seed, "split": split, "method": method,
                                  "max_abs_original_prediction_difference": float(np.max(np.abs(pred - saved)))})
                scalar_nll = softbin_nll(pred - features["base"], bundle["bin_centers"], bins, bundle["diagnostic_tau"])
                error = features["target"].astype(np.float64) - np.clip(pred.astype(np.float64), 1, 5)
                values = {"rmse": error ** 2, "mse": error ** 2, "mae": np.abs(error),
                          "prior_nll": table_nll[family], "softbin_nll": scalar_nll}
                for metric, value in values.items():
                    losses.setdefault((method, metric), []).append(value)
                predictions[f"{method}_seed_{seed}"] = pred
                rows.append({"seed": seed, "method": method, "prior_family": family,
                             **prediction_metrics(features["target"], pred),
                             "prior_nll": float(table_nll[family].mean()), "softbin_nll": float(scalar_nll.mean())})
            predictions[f"reference_base_seed_{seed}"] = features["base"]
            if split == "validation":
                info, raw = information_diagnostics({"real": features["state"],
                     "static": states["static"]}, bins, features["user"], cfg.bins, cfg.states,
                     seed + 10000, args.permutations)
                information_rows.extend({"seed": seed, "split": split, **row} for row in info)
                information_raw.update({f"seed_{seed}_{key}": value for key, value in raw.items()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / f"{split}_seed_metrics.csv", index=False)
    summary = metrics.groupby("method", sort=False).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
        prior_nll=("prior_nll", "mean"), softbin_nll=("softbin_nll", "mean"), seeds=("seed", "nunique")).reset_index()
    summary.to_csv(out / f"{split}_summary.csv", index=False)
    bootstrap = PairedUserBootstrap(identity["user"], args.bootstrap_draws)
    losses = {key: np.stack(value) for key, value in losses.items()}
    comparisons = []
    for candidate, comparator in contrast_list():
        for metric in ("rmse", "mae", "mse", "prior_nll", "softbin_nll"):
            result = bootstrap.compare(losses[(candidate, metric)], losses[(comparator, metric)], root=metric == "rmse")
            comparisons.append({"candidate": candidate, "comparator": comparator, "metric": metric, **result})
    pd.DataFrame(comparisons).to_csv(out / f"{split}_paired_comparisons.csv", index=False)
    pd.DataFrame(audit).to_csv(out / f"{split}_reproduction_audit.csv", index=False)
    np.savez_compressed(out / "artifacts" / f"{split}_predictions.npz", **identity, **predictions)
    if information_rows:
        pd.DataFrame(information_rows).to_csv(out / f"{split}_information.csv", index=False)
        np.savez_compressed(out / "artifacts" / f"{split}_permutation_mi.npz", **information_raw)
    print(f"{split}:\n{summary.to_string(index=False)}", flush=True)
    return pd.DataFrame(comparisons)


def recommendation(comparisons, minimum_gain):
    findings = {}
    for method in ("real_KL", "real_direct"):
        comparators = (["E2", "shuffled_KL_matched", "shuffled_KL_tuned", "static_KL_matched", "static_KL_tuned",
                        "marginal_KL", "permuted_KL", "uniform_KL", "random_KL"] if method == "real_KL" else
                       ["E2", "reference", "static_direct", "shuffled_direct", "marginal_direct",
                        "permuted_direct", "uniform_direct", "random_direct"])
        rows = comparisons.loc[(comparisons["candidate"] == method) & (comparisons["metric"] == "rmse")
                               & comparisons["comparator"].isin(comparators)]
        primary = rows.loc[rows["comparator"] == "E2"].iloc[0]
        nll_controls = ["shuffled_KL_matched", "static_KL_matched"] if method == "real_KL" else ["shuffled_direct", "static_direct"]
        nll = comparisons.loc[(comparisons["candidate"] == method) & (comparisons["metric"] == "prior_nll")
                              & comparisons["comparator"].isin(nll_controls)]
        findings[method] = {
            "beats_all_rating_controls_with_user_and_seed_intervals": bool(len(rows) == len(comparators)
                and ((rows["user_ci_low"] > 0) & (rows["seed_ci_low"] > 0) & (rows["seeds"] >= 5)).all()),
            "clears_practical_gain_over_E2": bool(primary["gain"] >= minimum_gain),
            "heldout_nll_beats_static_and_shuffle": bool(len(nll) == 2 and (nll["user_ci_low"] > 0).all()),
            "gain_over_E2": float(primary["gain"])}
    passed = any(all(value[key] for key in ("beats_all_rating_controls_with_user_and_seed_intervals",
                 "clears_practical_gain_over_E2", "heldout_nll_beats_static_and_shuffle")) for value in findings.values())
    return {"recommendation": "GO for a gated simulator study, subject to external replication" if passed else "NO-GO for QCBM training",
            "classical_temporal_gate_pass": passed, "minimum_practical_rmse_gain": minimum_gain,
            "findings": findings, "quantum_training_performed": False,
            "limits": ["Previously inspected MovieLens test; single shared validation set.",
                       "Separate user/seed intervals, no joint or multiplicity-adjusted inference.",
                       "One order shuffle per training seed; static representation restricted to early prefix."]}


def run(args):
    started = time.monotonic()
    source, out = args.source.resolve(), args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    original = json.loads((source / "run_manifest.json").read_text())
    old_selection = json.loads((source / "selection_manifest.json").read_text())
    if file_hash(Path(__file__).with_name("run_classical_gate.py")) != original["source_sha256"]:
        raise ValueError("Original runner has changed since the saved source experiment")
    cfg = Config(**original["config"])
    seeds = original["seeds"] if args.seeds is None else args.seeds
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds).issubset(original["seeds"]):
        raise ValueError("Use unique matched seeds from the existing experiment")
    if args.permutations < 1 or args.bootstrap_draws < 1:
        raise ValueError("Permutation/bootstrap counts must be positive")
    if not args.betas or min(args.betas) < 0 or not np.isfinite(args.betas).all() or 0 not in args.betas:
        raise ValueError("Direct strength grid must be nonnegative and include zero")
    out.mkdir(parents=True, exist_ok=True)
    artifacts = out / "artifacts"
    artifacts.mkdir()
    data_dir = Path(original["data_dir"])
    data = prepare_data(V2Config(data_dir, out, out, Path("unused")))
    if data.split_fingerprint != original["split"]["split_fingerprint"]:
        raise ValueError("Dataset or temporal split differs from the source experiment")
    frame = data.ratings.copy().reset_index(drop=True)
    train_indices = np.flatnonzero(frame["split"].to_numpy() == "train")
    ref_mask = split_reference_train(frame.iloc[train_indices].reset_index(drop=True), cfg.reference_fraction)
    ref_indices, head_indices = train_indices[ref_mask], train_indices[~ref_mask]
    val_indices = np.flatnonzero((frame["split"].to_numpy() == "val") & frame["known_item"].to_numpy())
    test_indices = np.flatnonzero((frame["split"].to_numpy() == "test") & frame["known_item"].to_numpy())
    examples = causal_examples(frame, cfg.window)
    selection_indices = np.r_[ref_indices, head_indices, val_indices]
    selection_hash = array_hash(examples["sample_id"][selection_indices], examples["items"][selection_indices],
                                examples["ratings"][selection_indices], examples["target"][selection_indices])
    if selection_hash != original["selection_examples_hash"]:
        raise ValueError("Selection histories/labels do not reproduce the source experiment")
    e4 = old_selection["selected_positive_prior"]["E4_empirical"]
    alpha, matched_key = e4["alpha"], e4["key"]
    source_files = [source / "run_manifest.json", source / "selection_manifest.json"]
    for seed in seeds:
        source_files.extend([source / "artifacts" / f"reference_seed_{seed}.pt", source / "artifacts" / f"prior_seed_{seed}.npz"])
        source_files.extend(source / "artifacts" / f"{variant}_head_seed_{seed}.pt" for variant in ORIGINAL.values())
    write_json(out / "run_manifest.json", {"source": str(source), "seeds": seeds, "config": original["config"],
        "source_sha256": {str(path): file_hash(path) for path in source_files},
        "followup_source_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in
             ("run_classical_followup.py", "followup_controls.py", "FOLLOWUP_PROTOCOL.md")},
        "selection_examples_hash": selection_hash, "split_fingerprint": data.split_fingerprint,
        "reference_rows": len(ref_indices), "calibration_rows": len(head_indices),
        "validation_rows": len(val_indices), "test_rows": len(test_indices),
        "betas": args.betas, "lambdas": original["lambdas"], "temperatures": original["temperatures"],
        "smoothing": alpha, "permutations": args.permutations, "bootstrap_draws": args.bootstrap_draws,
        "minimum_practical_rmse_gain": args.minimum_practical_gain, "evaluate_test": args.evaluate_test,
        "residual_shuffle_policy": "Retain real-history held-out event residuals; rebuild training conditioning states.",
        "static_policy": "Per-user mean prefix-only hidden state; frozen original cluster centers.",
        "test_globally_virgin": False})
    bundles, candidates, history_rows, diagnostics, occupancy_rows = {}, [], [], [], []
    info_rows, info_raw = [], {}
    with np.load(source / "artifacts" / "validation_predictions.npz") as old_val:
        for seed in seeds:
            print(f"seed={seed}: load frozen source models; rebuild shuffled and static pairs", flush=True)
            set_seed(seed)
            reference = ReferenceGRU(len(data.user_to_idx), len(data.item_to_idx), 0, cfg)
            reference.load_state_dict(torch.load(source / "artifacts" / f"reference_seed_{seed}.pt", weights_only=True, map_location="cpu"))
            reference.eval().requires_grad_(False)
            reference_hash = array_hash(*(param.detach().numpy() for param in reference.state_dict().values()))
            saved = dict(np.load(source / "artifacts" / f"prior_seed_{seed}.npz"))
            ref = extract(reference, examples, ref_indices, cfg.batch_size)
            train = extract(reference, examples, head_indices, cfg.batch_size)
            val = extract(reference, examples, val_indices, cfg.batch_size)
            centers, edges, bin_centers = saved["cluster_centers"], saved["edges"], saved["centers"]
            for features in (ref, train, val):
                features["state"] = assign_states(features["hidden"], centers)
            np.testing.assert_array_equal(train["sample_id"], saved["calibration_sample_id"])
            np.testing.assert_array_equal(train["state"], saved["calibration_state"])
            np.testing.assert_array_equal(ref["state"], saved["reference_state"])
            bins = np.searchsorted(edges[1:-1], train["target"] - train["base"], side="right")
            np.testing.assert_array_equal(bins, saved["residual_bin"])
            static_lookup, static_means, static_max = static_user_states(ref["hidden"], ref["user"],
                frame.iloc[ref_indices]["timestamp"].to_numpy(),
                frame.iloc[np.r_[head_indices, val_indices, test_indices]]["user_idx"].to_numpy(),
                frame.iloc[np.r_[head_indices, val_indices, test_indices]]["timestamp"].to_numpy(), centers)
            shuffled = shuffle_training_order(frame.iloc[train_indices].reset_index(drop=True), seed)
            shuffled_examples = causal_examples(shuffled, cfg.window)
            identity_to_position = pd.Series(np.arange(len(shuffled)), index=shuffled["interaction_id"])
            shuffled_positions = identity_to_position.loc[train["sample_id"]].to_numpy()
            shuffled_features = extract(reference, shuffled_examples, shuffled_positions, cfg.batch_size)
            np.testing.assert_array_equal(shuffled_features["sample_id"], train["sample_id"])
            shuffled_states = assign_states(shuffled_features["hidden"], centers)
            state_sets = {"real": train["state"], "shuffled": shuffled_states,
                          "static": static_lookup[train["user"]]}
            priors = {"real": saved[f"E4_empirical_alpha_{alpha}"], "marginal": saved[f"E7_marginal_alpha_{alpha}"],
                      **{name: saved[f"{name}_alpha_{alpha}"] for name in ("permuted", "uniform", "random")}}
            arrays = {"calibration_sample_id": train["sample_id"], "static_user_means": static_means,
                "static_user_state": static_lookup, "static_max_history_timestamp": static_max,
                "shuffled_target_synthetic_timestamp": shuffled.iloc[shuffled_positions]["timestamp"].to_numpy(),
                "shuffled_source_event_ids": shuffled["interaction_id"].to_numpy(), "residual_bin": bins}
            for family, state in state_sets.items():
                counts, prior = empirical_table(state, bins, cfg.states, cfg.bins, alpha)
                if family == "real":
                    np.testing.assert_allclose(prior, priors["real"], rtol=0, atol=0)
                else:
                    priors[family] = prior
                np.testing.assert_array_equal(counts.sum(axis=0), np.bincount(bins, minlength=cfg.bins))
                arrays.update({f"{family}_counts": counts, f"{family}_prior": prior, f"{family}_state": state})
                for cluster in range(cfg.states):
                    occupancy_rows.append({"seed": seed, "family": family, "state": cluster,
                        "count": int(counts[cluster].sum()),
                        "row_entropy": float(-(prior[cluster] * np.log(prior[cluster])).sum())})
            information, raw = information_diagnostics(state_sets, bins, train["user"], cfg.bins, cfg.states,
                                                       seed, args.permutations)
            info_rows.extend({"seed": seed, "split": "calibration", **row} for row in information)
            info_raw.update({f"seed_{seed}_{key}": value for key, value in raw.items()})
            heads = {name: load_head(source / "artifacts" / f"{variant}_head_seed_{seed}.pt", cfg.hidden + cfg.embedding)
                     for name, variant in ORIGINAL.items()}
            for name in ("E2", "real_KL"):
                np.testing.assert_allclose(corrected_prediction(heads[name], val), old_val[f"{ORIGINAL[name]}_seed_{seed}"], rtol=0, atol=1e-7)
            new_heads = {}
            for family in ("shuffled", "static"):
                train_control = {**train, "state": state_sets[family] if family == "static" else train["state"]}
                new_heads[(family, "zero")] = heads["E2"]
                candidates.append({"seed": seed, "family": family, "kind": "KL", "key": "zero",
                    "strength": 0., "tau": 1., "epoch": 0,
                    **prediction_metrics(val["target"], corrected_prediction(heads["E2"], val))})
                for strength in original["lambdas"]:
                    for tau in original["temperatures"]:
                        key = f"a{alpha}_l{strength}_t{tau}"
                        head, epoch, history = fit_head(train_control, val, priors[family], bin_centers, strength, tau, cfg, seed)
                        new_heads[(family, key)] = head.eval().requires_grad_(False)
                        candidates.append({"seed": seed, "family": family, "kind": "KL", "key": key,
                            "strength": strength, "tau": tau, "epoch": epoch,
                            **prediction_metrics(val["target"], corrected_prediction(head, val))})
                        history_rows.extend({"seed": seed, "family": family, "key": key, **row} for row in history)
            for family, prior in priors.items():
                state = static_lookup[val["user"]] if family == "static" else val["state"]
                expectation = prior @ bin_centers
                for beta in args.betas:
                    pred = val["base"] + beta * expectation[state]
                    candidates.append({"seed": seed, "family": family, "kind": "direct", "key": f"beta_{beta}",
                        "strength": beta, "tau": 0., "epoch": 0, **prediction_metrics(val["target"], pred)})
            after_hash = array_hash(*(param.detach().numpy() for param in reference.state_dict().values()))
            if after_hash != reference_hash:
                raise AssertionError("Frozen reference changed")
            diagnostics.append({"seed": seed, "reference_parameter_hash": reference_hash,
                "reference_unchanged": True, "shuffled_state_changed_fraction": float((shuffled_states != train["state"]).mean()),
                "static_state_changed_fraction": float((state_sets["static"] != train["state"]).mean()),
                "static_occupied_states": len(np.unique(state_sets["static"])),
                "shuffled_occupied_states": len(np.unique(shuffled_states)),
                "synthetic_causality_violations": int((shuffled_examples["max_history_timestamp"] >= shuffled["timestamp"].to_numpy()).sum())})
            np.savez_compressed(artifacts / f"controls_seed_{seed}.npz", **arrays)
            bundles[seed] = {"reference": reference, "train": train, "val": val, "heads": heads, "new_heads": new_heads,
                "priors": priors, "static_lookup": static_lookup, "centers": centers,
                "edges": edges, "bin_centers": bin_centers, "diagnostic_tau": e4["tau"]}
            print(f"seed={seed}: controls trained; held-out information diagnostics complete", flush=True)
    pd.DataFrame(diagnostics).to_csv(out / "control_audit.csv", index=False)
    pd.DataFrame(occupancy_rows).to_csv(out / "state_occupancy.csv", index=False)
    pd.DataFrame(info_rows).to_csv(out / "calibration_information.csv", index=False)
    np.savez_compressed(artifacts / "calibration_permutation_mi.npz", **info_raw)
    pd.DataFrame(history_rows).to_csv(out / "head_history.csv", index=False)
    search = pd.DataFrame(candidates)
    search.to_csv(out / "validation_search.csv", index=False)
    ranked = search.groupby(["family", "kind", "key", "strength", "tau"], as_index=False)["rmse"].mean()
    selections = {"reference": {"family": "marginal", "kind": "reference"}}
    for name in ORIGINAL:
        family = "marginal" if name == "E2" else name.removesuffix("_KL")
        selections[name] = {"family": family, "kind": "original", "source_variant": ORIGINAL[name]}
    for family in ("shuffled", "static"):
        choices = ranked.loc[(ranked["family"] == family) & (ranked["kind"] == "KL")]
        best = choices.sort_values(["rmse", "strength", "tau"], kind="stable").iloc[0].to_dict()
        selections[f"{family}_KL_tuned"] = {**best, "kind": "new_KL"}
        selections[f"{family}_KL_matched"] = {"family": family, "kind": "new_KL", "key": matched_key,
                                              "strength": e4["strength"], "tau": e4["tau"]}
    for family in FAMILIES:
        choices = ranked.loc[(ranked["family"] == family) & (ranked["kind"] == "direct")]
        best = choices.sort_values(["rmse", "strength"], kind="stable").iloc[0].to_dict()
        selections[f"{family}_direct"] = {**best, "beta": best["strength"]}
    write_json(out / "selection_manifest.json", {"metric": "mean validation RMSE across matched source seeds",
        "selections": selections, "test_evaluated_at_selection": False, "original_E4": e4,
        "original_selection_sha256": file_hash(source / "selection_manifest.json")})
    for seed, bundle in bundles.items():
        for method, selected in selections.items():
            if selected["kind"] == "new_KL":
                torch.save(bundle["new_heads"][(selected["family"], selected["key"])].state_dict(), artifacts / f"{method}_seed_{seed}.pt")
    validation = evaluate_split("validation", out, source, cfg, seeds, bundles, selections, args.evaluate_test,
                                 examples, test_indices, args)
    evidence = validation
    if args.evaluate_test:
        evidence = evaluate_split("test", out, source, cfg, seeds, bundles, selections, True, examples, test_indices, args)
    write_json(out / "recommendation.json", {"evidence_split": "test" if args.evaluate_test else "validation",
               **recommendation(evidence, args.minimum_practical_gain)})
    write_json(out / "completion.json", {"runtime_seconds": time.monotonic() - started,
        "test_evaluated": args.evaluate_test, "quantum_training_performed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results/temporal_qtp_v2/classical_gate_5seeds")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results/temporal_qtp_v2/classical_followup_5seeds")
    parser.add_argument("--seeds", type=lambda s: [int(value) for value in s.split(",")])
    parser.add_argument("--betas", type=lambda s: [float(value) for value in s.split(",")], default=[0., .05, .1, .25, .5, 1.])
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--bootstrap_draws", type=int, default=2000)
    parser.add_argument("--minimum_practical_gain", type=float, default=0.001)
    parser.add_argument("--evaluate_test", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
