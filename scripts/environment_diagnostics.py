"""Environment-level diagnostics for thesis evaluation.

This script creates diagnostic tables to explain why different warm-start
strategies perform better in different environments.

Outputs:
- results/environment_diagnostics_wide.csv
- results/environment_method_diagnostics.csv
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from config import RESULTS_CSV, TEST_DIR
from src.build_graphs_1 import get_gpu_memory_limits, get_gpu_speeds
from src.policies import (
    earliest_available,
    earliest_completion,
    hybrid_ec_ml,
    load_policy_model,
    ml_top1,
    ml_topk_best,
)


ARMS = ["EA", "EC", "ML", "MLTopK", "Hybrid"]
RESULTS_DIR = "results"

ARM_LABELS = {
    "EA": "Greedy earliest-available",
    "EC": "Greedy earliest-completion",
    "ML": "Naive ML top-1",
    "MLTopK": "ML top-3 reranked",
    "Hybrid": "Hybrid EC + ML top-3",
}


def fval(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def memory_req(req: dict) -> float:
    return fval(req.get("actual_memory_req", req.get("memory_req")))


def load_results() -> pd.DataFrame:
    if not os.path.exists(RESULTS_CSV):
        raise FileNotFoundError(f"Could not find {RESULTS_CSV}. Run evaluation first.")

    df = pd.read_csv(RESULTS_CSV)

    for col in df.columns:
        if any(key in col for key in ["Obj", "Runtime", "Nodes", "MIPGap", "FirstFeas", "ms"]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace(-1, np.nan)

    final_cols = [f"{arm}_Final_Obj" for arm in ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]]
    final_cols = [c for c in final_cols if c in df.columns]

    if not final_cols:
        raise ValueError("No final objective columns found in results CSV.")

    df["Best_Observed_Obj"] = df[final_cols].min(axis=1)

    for arm in ARMS:
        col = f"{arm}_Final_Obj"
        if col in df.columns:
            df[f"{arm}_Gap_to_BestObserved_%"] = (
                (df[col] - df["Best_Observed_Obj"]) / df["Best_Observed_Obj"]
            ) * 100

    return df


def load_instance_json(filename: str) -> tuple[list[dict], dict]:
    path = os.path.join(TEST_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing JSON instance: {path}")

    with open(path, "r") as f:
        data = json.load(f)

    reqs = sorted(data["requests"], key=lambda r: fval(r.get("arrival_time")))
    env = data["environment"]

    return reqs, env


def memory_pressure_metrics(reqs: list[dict], env: dict) -> dict:
    n_gpus = int(env["gpus"])
    memories = get_gpu_memory_limits(env, n_gpus)

    feasible_count = 0
    total_pairs = 0
    feasible_slacks = []
    all_slacks = []
    large_req_count = 0

    for req in reqs:
        m = memory_req(req)

        if m > 40:
            large_req_count += 1

        for cap in memories:
            slack = cap - m
            all_slacks.append(slack)
            total_pairs += 1

            if m <= cap + 1e-9:
                feasible_count += 1
                feasible_slacks.append(slack)

    return {
        "Feasible_pair_share_%": 100 * feasible_count / max(total_pairs, 1),
        "Avg_feasible_memory_slack_GB": float(np.mean(feasible_slacks)) if feasible_slacks else np.nan,
        "Avg_all_pair_memory_slack_GB": float(np.mean(all_slacks)) if all_slacks else np.nan,
        "Share_requests_gt_40GB_%": 100 * large_req_count / max(len(reqs), 1),
    }


def assignment_speed_metrics(assignments: dict, reqs: list[dict], env: dict) -> dict:
    n_gpus = int(env["gpus"])
    speeds = get_gpu_speeds(env, n_gpus)
    max_speed = max(speeds)

    assigned_speeds = []
    fastest_count = 0
    counts = np.zeros(n_gpus, dtype=float)

    for req in reqs:
        i = int(req["request_id"])
        g = assignments.get(i, None)

        if g is None:
            continue

        try:
            g = int(g)
        except Exception:
            continue

        if g < 0 or g >= n_gpus:
            continue

        assigned_speeds.append(speeds[g])
        counts[g] += 1

        if abs(speeds[g] - max_speed) <= 1e-9:
            fastest_count += 1

    if assigned_speeds:
        avg_speed = float(np.mean(assigned_speeds))
        share_fastest = 100 * fastest_count / len(assigned_speeds)
    else:
        avg_speed = np.nan
        share_fastest = np.nan

    mean_count = np.mean(counts)

    if mean_count > 0:
        load_imbalance_cv = float(np.std(counts) / mean_count)
    else:
        load_imbalance_cv = np.nan

    return {
        "Avg_assigned_GPU_speed": avg_speed,
        "Share_assigned_to_fastest_GPU_%": share_fastest,
        "Load_imbalance_CV": load_imbalance_cv,
    }


def compute_policy_assignments(reqs: list[dict], env: dict, model, stats, lookahead_k) -> dict:
    """Recompute policy assignments for assignment-level diagnostics."""
    out = {}

    out["EA"] = earliest_available(reqs, env)
    out["EC"] = earliest_completion(reqs, env)

    if model is None:
        out["ML"] = {}
        out["MLTopK"] = {}
        out["Hybrid"] = out["EC"]
        return out

    out["ML"] = ml_top1(reqs, env, model, stats, lookahead_k)

    topk_assign, _, _ = ml_topk_best(reqs, env, model, stats, lookahead_k)
    out["MLTopK"] = topk_assign

    h_assign, _, _, _ = hybrid_ec_ml(reqs, env, model, stats, lookahead_k)
    out["Hybrid"] = h_assign

    return out


def env_sort_key(env_id):
    text = str(env_id)
    digits = "".join(ch for ch in text if ch.isdigit())
    return int(digits) if digits else text


def main() -> None:
    df = load_results()

    print("=" * 80)
    print("Loading trained policy model for assignment diagnostics")
    print("=" * 80)

    try:
        model, stats, lookahead_k = load_policy_model()
    except Exception as exc:
        print(f"Warning: could not load ML policy model. ML assignment diagnostics skipped. Error: {exc}")
        model, stats, lookahead_k = None, None, None

    # -------------------------------------------------------------------------
    # 1. Average gap by environment and method
    # -------------------------------------------------------------------------
    gap_cols = [f"{arm}_Gap_to_BestObserved_%" for arm in ARMS if f"{arm}_Gap_to_BestObserved_%" in df.columns]

    gap_by_env = (
        df.groupby("Env_ID")[gap_cols]
        .mean()
        .rename(columns={f"{arm}_Gap_to_BestObserved_%": f"{arm}_Mean_gap_%" for arm in ARMS})
    )

    # -------------------------------------------------------------------------
    # 2. Win rate by environment
    # A method is counted as a winner if its final objective matches the best
    # observed final objective for that instance. Ties are counted for all tied
    # methods.
    # -------------------------------------------------------------------------
    win_rows = []

    for _, row in df.iterrows():
        env_id = row["Env_ID"]
        best = row["Best_Observed_Obj"]

        out = {"Env_ID": env_id}

        for arm in ARMS:
            col = f"{arm}_Final_Obj"

            if col not in row or pd.isna(row[col]) or pd.isna(best):
                out[f"{arm}_Win"] = 0
            else:
                out[f"{arm}_Win"] = int(np.isclose(row[col], best, rtol=1e-9, atol=1e-6))

        win_rows.append(out)

    wins_df = pd.DataFrame(win_rows)

    win_by_env = wins_df.groupby("Env_ID").sum()
    counts_by_env = df.groupby("Env_ID")["Instance"].count().rename("Instances")

    for arm in ARMS:
        win_by_env[f"{arm}_Win_rate_%"] = 100 * win_by_env[f"{arm}_Win"] / counts_by_env

    # -------------------------------------------------------------------------
    # 3. Hybrid source by environment
    # -------------------------------------------------------------------------
    hybrid_source_by_env = pd.DataFrame(index=counts_by_env.index)

    if "Hybrid_Source" in df.columns:
        source_counts = (
            df.groupby(["Env_ID", "Hybrid_Source"])
            .size()
            .unstack(fill_value=0)
        )

        hybrid_source_by_env = hybrid_source_by_env.join(source_counts, how="left").fillna(0)

        for col in hybrid_source_by_env.columns:
            hybrid_source_by_env[f"Hybrid_source_{col}_%"] = (
                100 * hybrid_source_by_env[col] / counts_by_env
            )

    # -------------------------------------------------------------------------
    # 4 and 5. Memory pressure + assignment speed/load metrics
    # -------------------------------------------------------------------------
    memory_rows = []
    method_rows = []

    print("=" * 80)
    print("Computing memory and assignment diagnostics per instance")
    print("=" * 80)

    for idx, row in df.iterrows():
        filename = row["Instance"]
        env_id = row["Env_ID"]

        try:
            reqs, env = load_instance_json(filename)
        except Exception as exc:
            print(f"Skipping {filename}: {exc}")
            continue

        mem_metrics = memory_pressure_metrics(reqs, env)
        memory_rows.append(
            {
                "Env_ID": env_id,
                "Instance": filename,
                **mem_metrics,
            }
        )

        assignments_by_arm = compute_policy_assignments(reqs, env, model, stats, lookahead_k)

        for arm, assignments in assignments_by_arm.items():
            speed_metrics = assignment_speed_metrics(assignments, reqs, env)

            method_rows.append(
                {
                    "Env_ID": env_id,
                    "Instance": filename,
                    "Method": arm,
                    **speed_metrics,
                }
            )

        if (idx + 1) % 25 == 0:
            print(f"Processed {idx + 1}/{len(df)} instances")

    memory_df = pd.DataFrame(memory_rows)

    memory_by_env = (
        memory_df.groupby("Env_ID")[
            [
                "Feasible_pair_share_%",
                "Avg_feasible_memory_slack_GB",
                "Avg_all_pair_memory_slack_GB",
                "Share_requests_gt_40GB_%",
            ]
        ]
        .mean()
    )

    method_df = pd.DataFrame(method_rows)

    method_by_env = (
        method_df.groupby(["Env_ID", "Method"])[
            [
                "Avg_assigned_GPU_speed",
                "Share_assigned_to_fastest_GPU_%",
                "Load_imbalance_CV",
            ]
        ]
        .mean()
        .reset_index()
    )

    # Save method-level table separately because it is easier to read in long format.
    method_by_env = method_by_env.sort_values(
        by=["Env_ID", "Method"],
        key=lambda col: col.map(env_sort_key) if col.name == "Env_ID" else col,
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    method_by_env.to_csv(
        os.path.join(RESULTS_DIR, "environment_method_diagnostics.csv"),
        index=False,
    )

    # -------------------------------------------------------------------------
    # 6. One wide table combining all diagnostics
    # -------------------------------------------------------------------------
    wide = pd.DataFrame(index=counts_by_env.index)
    wide = wide.join(counts_by_env)
    wide = wide.join(gap_by_env)
    wide = wide.join(win_by_env)
    wide = wide.join(hybrid_source_by_env)
    wide = wide.join(memory_by_env)

    # Add method-level assignment speed metrics as wide columns.
    method_wide = method_by_env.pivot(index="Env_ID", columns="Method")
    method_wide.columns = [f"{method}_{metric}" for metric, method in method_wide.columns]
    wide = wide.join(method_wide)

    wide = wide.reset_index()
    wide = wide.sort_values("Env_ID", key=lambda col: col.map(env_sort_key))

    # Round for readability.
    rounded = wide.copy()

    for col in rounded.columns:
        if col not in ["Env_ID"]:
            rounded[col] = pd.to_numeric(rounded[col], errors="ignore")

    rounded = rounded.round(3)

    rounded.to_csv(
        os.path.join(RESULTS_DIR, "environment_diagnostics_wide.csv"),
        index=False,
    )

    print("\nSaved:")
    print("  - results/environment_diagnostics_wide.csv")
    print("  - results/environment_method_diagnostics.csv")

    print("\nPreview of key environment diagnostics:")
    preview_cols = [
        "Env_ID",
        "Instances",
        "EA_Mean_gap_%",
        "EC_Mean_gap_%",
        "ML_Mean_gap_%",
        "MLTopK_Mean_gap_%",
        "Hybrid_Mean_gap_%",
        "EA_Win_rate_%",
        "EC_Win_rate_%",
        "MLTopK_Win_rate_%",
        "Hybrid_Win_rate_%",
        "Feasible_pair_share_%",
        "Share_requests_gt_40GB_%",
    ]

    preview_cols = [c for c in preview_cols if c in rounded.columns]

    print(rounded[preview_cols].to_string(index=False))


if __name__ == "__main__":
    main()
