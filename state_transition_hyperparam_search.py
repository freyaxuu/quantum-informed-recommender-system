#!/usr/bin/env python3
"""Small staged hyperparameter search for the Markov-state transition prior."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path
from typing import Iterable, List

import pandas as pd

from state_transition_recommender import Config, run


def parse_float_grid(text: str) -> List[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> List[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def config_id(alpha: float, kl: float, mmd: float) -> str:
    return f"alpha{alpha:g}_kl{kl:g}_mmd{mmd:g}".replace(".", "p")


def run_one(base: Config, out_dir: Path, alpha: float, kl: float, mmd: float):
    cid = config_id(alpha, kl, mmd)
    cfg = replace(
        base,
        out_dir=out_dir / cid,
        alpha_state=alpha,
        lambda_trans_kl=kl,
        lambda_trans_mmd=mmd,
    )
    summary_path = cfg.out_dir / "summary.csv"
    winner_path = cfg.out_dir / "winner_screen.csv"
    if not summary_path.exists() or not winner_path.exists():
        run(cfg)
    summary = pd.read_csv(summary_path)
    winner = pd.read_csv(winner_path) if winner_path.exists() else pd.DataFrame()
    real = summary[summary["variant"] == "real_transition_prior"].iloc[0].to_dict()
    row = {
        "config_id": cid,
        "out_dir": str(cfg.out_dir),
        "alpha_state": alpha,
        "lambda_trans_kl": kl,
        "lambda_trans_mmd": mmd,
        **{f"real_{k}": v for k, v in real.items() if k != "variant"},
    }
    if not winner.empty:
        for key in [
            "beats_all_controls_rmse",
            "beats_all_controls_transition_kl",
            "beats_all_controls_rollout_kl",
            "meaningful_transition_candidate",
        ]:
            if key in winner.columns:
                row[key] = bool(winner.iloc[0][key])
    return row


def write_log(rows: Iterable[dict], out_dir: Path):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["rank_score"] = (
        df["real_mean_rmse_gain"].fillna(-1.0)
        - 0.001 * df["real_mean_transition_rowwise_kl"].fillna(999.0)
        - 0.001 * df["real_mean_rollout_occupancy_kl"].fillna(999.0)
    )
    df = df.sort_values(
        [
            "meaningful_transition_candidate",
            "real_mean_rmse_gain",
            "real_mean_transition_rowwise_kl",
            "real_mean_rollout_occupancy_kl",
        ],
        ascending=[False, False, True, True],
    )
    df.to_csv(out_dir / "search_log.csv", index=False)
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Run a small transition-prior hyperparameter search.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/ml-100k"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/state_transition_hyperparam_search"))
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--emb_dim", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--alpha_grid", default="0.05,0.1")
    parser.add_argument("--lambda_trans_kl_grid", default="0.01,0.03,0.1")
    parser.add_argument("--lambda_trans_mmd_grid", default="0.1")
    parser.add_argument("--transition_smoothing", type=float, default=1e-3)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--state_clusters", type=int, default=12)
    parser.add_argument("--item_clusters", type=int, default=16)
    parser.add_argument("--gap_bins", type=int, default=4)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        seeds=parse_int_list(args.seeds),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l2=args.l2,
        emb_dim=args.emb_dim,
        hidden_dim=args.hidden_dim,
        alpha_state=0.1,
        lambda_trans_kl=0.03,
        lambda_trans_mmd=0.1,
        transition_smoothing=args.transition_smoothing,
        window=args.window,
        state_clusters=args.state_clusters,
        item_clusters=args.item_clusters,
        gap_bins=args.gap_bins,
        top_k=args.top_k,
        quick=False,
    )
    manifest = {
        "base_config": base.__dict__ | {"data_dir": str(base.data_dir), "out_dir": str(base.out_dir)},
        "alpha_grid": args.alpha_grid,
        "lambda_trans_kl_grid": args.lambda_trans_kl_grid,
        "lambda_trans_mmd_grid": args.lambda_trans_mmd_grid,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    for alpha, kl, mmd in itertools.product(
        parse_float_grid(args.alpha_grid),
        parse_float_grid(args.lambda_trans_kl_grid),
        parse_float_grid(args.lambda_trans_mmd_grid),
    ):
        print(f"\n=== search alpha={alpha:g} kl={kl:g} mmd={mmd:g} ===")
        rows.append(run_one(base, args.out_dir, alpha, kl, mmd))
        df = write_log(rows, args.out_dir)
        print(df[["config_id", "real_mean_rmse_gain", "real_mean_transition_rowwise_kl", "meaningful_transition_candidate"]].head(10).to_string(index=False))
    print(f"\nWrote search log to {args.out_dir / 'search_log.csv'}")


if __name__ == "__main__":
    main()
