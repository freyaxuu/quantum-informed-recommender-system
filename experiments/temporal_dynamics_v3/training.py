"""Matched training, prediction-only evaluation and scoped latent diagnostics."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from experiments.temporal_qtp_v2.run_classical_gate import array_hash, prediction_metrics, set_seed
from experiments.temporal_dynamics_v3.models import TemporalRecommender, parameter_counts


@torch.no_grad()
def predict(model, batcher, indices, batch_size, order="real", gap="real", replicate=0):
    model.eval()
    predictions, representations = [], []
    for start in range(0, len(indices), batch_size):
        batch = batcher.batch(indices[start:start + batch_size], order, gap, replicate)
        rating, _, representation = model.predict(batch)
        predictions.append(rating.numpy())
        representations.append(representation.numpy())
    return np.concatenate(predictions), np.concatenate(representations)


def fit(spec, config, batcher, train_indices, val_indices, n_users, n_items, seed):
    started = time.monotonic()
    set_seed(seed)
    torch.set_num_threads(config.get("threads", 1))
    examples = batcher.examples
    model = TemporalRecommender(spec["kind"], n_users, n_items, float(examples["target"][train_indices].mean()), config)
    initial_hash = array_hash(*(parameter.detach().numpy() for parameter in model.parameters()))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    rng = np.random.default_rng(seed + 761)
    best_rmse, best_epoch, best_state, history = float("inf"), 0, None, []
    for epoch in range(config["epochs"]):
        model.train()
        order = rng.permutation(train_indices)
        totals = np.zeros(3, dtype=np.float64)
        for start in range(0, len(order), config["batch_size"]):
            idx = order[start:start + config["batch_size"]]
            batch = batcher.batch(idx, spec["order"], spec["gap"])
            rating, hidden, state = model.predict(batch)
            rating_loss = (rating - batch["target"]).square().mean()
            loss, transition_mse, variance = rating_loss, torch.tensor(0.), torch.tensor(0.)
            if spec["weight"] > 0:
                auxiliary, transition_mse, variance, _, _ = model.auxiliary(batch, hidden, state)
                loss = loss + spec["weight"] * auxiliary
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            totals += len(idx) * np.array([float(rating_loss.detach()), float(transition_mse.detach()), float(variance.detach())])
        val_prediction, _ = predict(model, batcher, val_indices, config["batch_size"], spec["order"], spec["gap"])
        metrics = prediction_metrics(examples["target"][val_indices], val_prediction)
        if not np.isfinite(metrics["rmse"]):
            raise FloatingPointError(f"Nonfinite validation metric: {spec['name']}, seed {seed}, epoch {epoch + 1}")
        history.append({"epoch": epoch + 1, "train_rating_mse": totals[0] / len(train_indices),
            "train_transition_mse": totals[1] / len(train_indices), "train_variance_penalty": totals[2] / len(train_indices),
            "val_rmse": metrics["rmse"], "val_mae": metrics["mae"]})
        if metrics["rmse"] < best_rmse:
            best_rmse, best_epoch, best_state = metrics["rmse"], epoch + 1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, history, {"selected_epoch": best_epoch, "checkpoint_val_rmse": best_rmse,
        "runtime_seconds": time.monotonic() - started, "initial_parameter_hash": initial_hash,
        "final_parameter_hash": array_hash(*(parameter.detach().numpy() for parameter in model.parameters())),
        **parameter_counts(model)}


def correlation(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if len(left) < 3 or left.std() < 1e-10 or right.std() < 1e-10:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def state_statistics(states, users, timestamps, squared_errors):
    variance = states.astype(np.float64).var(axis=0)
    if len(states) > 1:
        eigenvalues = np.linalg.eigvalsh(np.cov(states.astype(np.float64), rowvar=False)).clip(0)
        probabilities = eigenvalues / max(eigenvalues.sum(), 1e-20)
        positive = probabilities > 0
        rank = float(np.exp(-(probabilities[positive] * np.log(probabilities[positive])).sum())) if positive.any() else 0.
    else:
        rank = 0.
    # One pre-target state per timestamp block, then strict consecutive blocks.
    first = np.flatnonzero(np.r_[True, (users[1:] != users[:-1]) | (timestamps[1:] != timestamps[:-1])])
    left, right = first[:-1], first[1:]
    valid = (users[left] == users[right]) & (timestamps[left] < timestamps[right])
    left, right = left[valid], right[valid]
    displacement = np.linalg.norm(states[right] - states[left], axis=1)
    correlations = [correlation(states[left, dim], states[right, dim]) for dim in range(states.shape[1])]
    finite = [value for value in correlations if np.isfinite(value)]
    return {"latent_variance": float(variance.mean()), "minimum_dimension_variance": float(variance.min()),
        "effective_rank": rank, "dimensions_std_below_001": int((np.sqrt(variance) < .01).sum()),
        "collapsed": bool(variance.mean() < 1e-4 or rank < 2),
        "strict_time_state_displacement": float(displacement.mean()) if len(displacement) else float("nan"),
        "latent_lag_autocorrelation": float(np.mean(finite)) if finite else float("nan"),
        "displacement_squared_error_correlation": correlation(displacement, squared_errors[right]),
        "strict_time_pairs": len(left), "samples": len(states)}


@torch.no_grad()
def transition_diagnostics(model, batcher, indices, config):
    """Targets consume observed interactions only on a training-only sample."""
    prediction, states = predict(model, batcher, indices, config["batch_size"])
    ex = batcher.examples
    error = (ex["target"][indices] - np.clip(prediction, 1, 5)) ** 2
    statistics = state_statistics(states, ex["user"][indices], ex["timestamp"][indices], error)
    errors, displacements, variance_terms, predicted_all, target_all = [], [], [], [], []
    for start in range(0, len(indices), config["batch_size"]):
        selected = indices[start:start + config["batch_size"]]
        batch = batcher.batch(selected)
        _, hidden, state = model.predict(batch)
        _, _, variance, predicted, target = model.auxiliary(batch, hidden, state)
        errors.extend((predicted - target).square().mean(dim=1).numpy())
        displacements.extend(torch.linalg.vector_norm(target - state, dim=1).numpy())
        variance_terms.append(float(variance))
        predicted_all.append(predicted.numpy())
        target_all.append(target.numpy())
    statistics.update({"transition_prediction_mse": float(np.mean(errors)),
        "observed_update_displacement": float(np.mean(displacements)),
        "transition_displacement_squared_error_correlation": correlation(displacements, error),
        "variance_penalty": float(np.mean(variance_terms)),
        "target_scope": "training-only observed one-interaction update"})
    return statistics, {"states": states, "next_state_target": np.concatenate(target_all),
                        "next_state_prediction": np.concatenate(predicted_all), "sample_id": ex["sample_id"][indices]}
