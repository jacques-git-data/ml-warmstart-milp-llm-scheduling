"""Evaluate cold-start and warm-start MILP variants on test instances."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter

import gurobipy as gp
from gurobipy import GRB

import numpy as np
import pandas as pd

from src.build_graphs_1 import get_gpu_memory_limits, get_gpu_speeds
from config import (
    BIG_M,
    ENRICHED_CSV,
    EVAL_MIP_GAP,
    EVAL_TIME_LIMIT,
    LAMBDA_SLA,
    RESULTS_CSV,
    TEST_DIR,
    TIME_POINTS,
)
from src.policies import (
    earliest_available,
    earliest_completion,
    evaluate_assignment_objective,
    hybrid_ec_ml,
    load_policy_model,
    ml_top1,
    ml_topk_best,
)


MAX_TEST_PER_ENV = None


def fval(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def status_name(code: int) -> str:
    return {
        1: "LOADED",
        2: "OPTIMAL",
        3: "INFEASIBLE",
        4: "INF_OR_UNBD",
        5: "UNBOUNDED",
        6: "CUTOFF",
        7: "ITERATION_LIMIT",
        8: "NODE_LIMIT",
        9: "TIME_LIMIT",
        10: "SOLUTION_LIMIT",
        11: "INTERRUPTED",
        12: "NUMERIC",
        13: "SUBOPTIMAL",
        14: "INPROGRESS",
        15: "USER_OBJ_LIMIT",
    }.get(int(code), f"UNKNOWN_{code}")


def safe_out(x, digits: int = 4):
    try:
        if x is None:
            return -1
        return round(float(x), digits)
    except Exception:
        return -1


def service_time(req: dict, speed: float) -> float:
    base = fval(req.get("base_service_time", req.get("service_time")))
    return base / speed


def memory_req(req: dict) -> float:
    return fval(req.get("actual_memory_req", req.get("memory_req")))


def due_time(req: dict) -> float:
    arrival = fval(req.get("arrival_time"))
    sla = fval(req.get("sla"))
    return fval(req.get("due_time", arrival + sla))


def priority(req: dict) -> float:
    return fval(req.get("priority_weight", 1.0), 1.0)


def select_files() -> list[str]:
    files = sorted(f for f in os.listdir(TEST_DIR) if f.endswith(".json"))

    if MAX_TEST_PER_ENV is None:
        return files

    selected = []
    counts = Counter()

    for name in files:
        env = name.split("_")[0]

        if counts[env] < MAX_TEST_PER_ENV:
            selected.append(name)
            counts[env] += 1

    print("Subset:")
    for env in sorted(counts):
        print(f"  {env}: {counts[env]}")

    return selected


def callback(model, where):
    if where != GRB.Callback.MIPSOL:
        return

    runtime = model.cbGet(GRB.Callback.RUNTIME)
    obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)

    if model._first_feasible is None:
        model._first_feasible = runtime

    if not model._trajectory or obj < model._trajectory[-1][1] - 1e-9:
        model._trajectory.append((runtime, obj))


def build_model(reqs, env, name: str):
    reqs = sorted(reqs, key=lambda r: fval(r.get("arrival_time")))

    n_gpus = int(env["gpus"])
    memory = get_gpu_memory_limits(env, n_gpus)
    speed = get_gpu_speeds(env, n_gpus)
    lambda_sla = fval(env.get("lambda_sla", LAMBDA_SLA), LAMBDA_SLA)

    G = range(n_gpus)

    feasible = {}
    proc = {}

    for req in reqs:
        i = int(req["request_id"])
        req_mem = memory_req(req)

        for g in G:
            feasible[i, g] = req_mem <= memory[g] + 1e-9
            proc[i, g] = service_time(req, speed[g])

        if not any(feasible[i, g] for g in G):
            return None, None

    model = gp.Model(name)
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = EVAL_TIME_LIMIT
    model.Params.MIPGap = EVAL_MIP_GAP

    x = {}
    y = {}
    t = {}
    c = {}
    late = {}

    # Variables
    for req in reqs:
        i = int(req["request_id"])

        t[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"t_{i}")
        c[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"C_{i}")
        late[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"T_{i}")

        for g in G:
            x[i, g] = model.addVar(vtype=GRB.BINARY, name=f"x_{i}_{g}")

    # Order vars
    for a, req_i in enumerate(reqs):
        i = int(req_i["request_id"])

        for b, req_j in enumerate(reqs):
            if a >= b:
                continue

            j = int(req_j["request_id"])

            for g in G:
                y[i, j, g] = model.addVar(vtype=GRB.BINARY, name=f"y_{i}_{j}_{g}")

    # Objective
    model.setObjective(
        gp.quicksum(c[int(req["request_id"])] for req in reqs)
        + lambda_sla
        * gp.quicksum(
            priority(req) * late[int(req["request_id"])]
            for req in reqs
        ),
        GRB.MINIMIZE,
    )

    # Main constraints
    for req in reqs:
        i = int(req["request_id"])
        arrival = fval(req.get("arrival_time"))

        model.addConstr(gp.quicksum(x[i, g] for g in G) == 1, name=f"assign_{i}")
        model.addConstr(t[i] >= arrival, name=f"release_{i}")

        model.addConstr(
            c[i] == t[i] + gp.quicksum(proc[i, g] * x[i, g] for g in G),
            name=f"complete_{i}",
        )

        model.addConstr(
            late[i] >= c[i] - due_time(req),
            name=f"late_{i}",
        )

        for g in G:
            if not feasible[i, g]:
                model.addConstr(x[i, g] == 0, name=f"mem_{i}_{g}")

    # Non-overlap
    for a, req_i in enumerate(reqs):
        i = int(req_i["request_id"])

        for b, req_j in enumerate(reqs):
            if a >= b:
                continue

            j = int(req_j["request_id"])

            for g in G:
                model.addConstr(
                    t[j]
                    >= c[i]
                    - BIG_M * (1 - y[i, j, g])
                    - BIG_M * (2 - x[i, g] - x[j, g]),
                    name=f"seq_{i}_{j}_{g}",
                )

                model.addConstr(
                    t[i]
                    >= c[j]
                    - BIG_M * y[i, j, g]
                    - BIG_M * (2 - x[i, g] - x[j, g]),
                    name=f"seq_{j}_{i}_{g}",
                )

    model.update()
    model._first_feasible = None
    model._trajectory = []

    return model, x


def inject_start(x, reqs, env, assignments) -> None:
    n_gpus = int(env["gpus"])

    for req in reqs:
        i = int(req["request_id"])
        assigned = int(assignments.get(i, -1))

        for g in range(n_gpus):
            x[i, g].Start = 1.0 if g == assigned else 0.0


def extract_history(model) -> dict:
    if model is None or not model._trajectory:
        return {t: None for t in TIME_POINTS}

    hist = {}
    trajectory = sorted(model._trajectory, key=lambda z: z[0])

    for point in TIME_POINTS:
        vals = [obj for ts, obj in trajectory if ts <= point]
        hist[point] = vals[-1] if vals else None

    return hist


def solve_arm(reqs, env, name: str, assignments=None):
    model, x = build_model(reqs, env, name)

    if model is None:
        return None, {t: None for t in TIME_POINTS}

    if assignments is not None:
        inject_start(x, reqs, env, assignments)
        model.Params.MIPFocus = 1

    model.optimize(callback)

    return model, extract_history(model)


def model_status(model) -> str:
    if model is None:
        return "SKIPPED"
    return status_name(model.Status)


def model_values(model, hist) -> list:
    if model is None:
        return [-1, -1, -1, -1] + [-1] * len(TIME_POINTS) + [-1]

    has_sol = model.SolCount > 0

    return [
        safe_out(model.Runtime),
        safe_out(model.NodeCount),
        safe_out(model.MIPGap if has_sol else None),
        safe_out(model._first_feasible),
        *[safe_out(hist[t]) for t in TIME_POINTS],
        safe_out(model.ObjVal if has_sol else None),
    ]


def policy_rollouts(reqs, env, model, stats, lookahead_k):
    out = {}

    t0 = time.perf_counter()
    out["EA_assign"] = earliest_available(reqs, env)
    out["EA_ms"] = (time.perf_counter() - t0) * 1000
    out["EA_obj"] = evaluate_assignment_objective(reqs, env, out["EA_assign"])

    t0 = time.perf_counter()
    out["EC_assign"] = earliest_completion(reqs, env)
    out["EC_ms"] = (time.perf_counter() - t0) * 1000
    out["EC_obj"] = evaluate_assignment_objective(reqs, env, out["EC_assign"])

    if model is None:
        out["ML_assign"] = {}
        out["ML_obj"] = -1
        out["ML_ms"] = -1
        out["MLTopK_assign"] = {}
        out["MLTopK_obj"] = -1
        out["MLTopK_ms"] = -1
        out["MLTopK_source"] = "SKIPPED"
        out["Hybrid_assign"] = out["EC_assign"]
        out["Hybrid_obj"] = out["EC_obj"]
        out["Hybrid_ms"] = out["EC_ms"]
        out["Hybrid_source"] = "EC"
        return out

    t0 = time.perf_counter()
    out["ML_assign"] = ml_top1(reqs, env, model, stats, lookahead_k)
    out["ML_ms"] = (time.perf_counter() - t0) * 1000
    out["ML_obj"] = evaluate_assignment_objective(reqs, env, out["ML_assign"])

    t0 = time.perf_counter()
    topk_assign, topk_obj, topk_source = ml_topk_best(reqs, env, model, stats, lookahead_k)
    out["MLTopK_ms"] = (time.perf_counter() - t0) * 1000
    out["MLTopK_assign"] = topk_assign
    out["MLTopK_obj"] = topk_obj
    out["MLTopK_source"] = topk_source

    t0 = time.perf_counter()
    h_assign, h_obj, h_source, _ = hybrid_ec_ml(reqs, env, model, stats, lookahead_k)
    out["Hybrid_ms"] = (time.perf_counter() - t0) * 1000
    out["Hybrid_assign"] = h_assign
    out["Hybrid_obj"] = h_obj
    out["Hybrid_source"] = h_source

    return out


def columns(arms: list[str]) -> list[str]:
    cols = [
        "Instance",
        "Env_ID",
        "Env_Description",
        "Requests",
        "GPUs",
    ]

    cols += [f"{arm}_Status" for arm in arms]

    cols += [
        "EA_Policy_Obj",
        "EC_Policy_Obj",
        "ML_Policy_Obj",
        "MLTopK_Policy_Obj",
        "Hybrid_Policy_Obj",
        "MLTopK_Best_Source",
        "Hybrid_Source",
        "EA_Rollout_ms",
        "EC_Rollout_ms",
        "ML_Rollout_ms",
        "MLTopK_Rollout_ms",
        "Hybrid_Rollout_ms",
    ]

    for arm in arms:
        cols += [
            f"{arm}_Runtime",
            f"{arm}_Nodes",
            f"{arm}_MIPGap",
            f"{arm}_FirstFeas",
        ]
        cols += [f"{arm}_Obj_{int(t)}s" for t in TIME_POINTS]
        cols += [f"{arm}_Final_Obj"]

    return cols


def run_evaluation() -> None:
    model, stats, lookahead_k = load_policy_model()
    files = select_files()

    arms = ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]

    print("=" * 72)
    print("Thesis evaluation")
    print("=" * 72)
    print(f"Test dir : {TEST_DIR}")
    print(f"Files    : {len(files)}")
    print(f"Limit    : {EVAL_TIME_LIMIT:.0f}s")
    print("=" * 72)

    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns(arms))

        for idx, filename in enumerate(files, start=1):
            path = os.path.join(TEST_DIR, filename)

            with open(path, "r") as jf:
                data = json.load(jf)

            reqs = sorted(data["requests"], key=lambda r: fval(r.get("arrival_time")))
            env = data["environment"]
            env_id = env.get("id", "NA")

            print(f"\n[{idx}/{len(files)}] {filename}")

            pol = policy_rollouts(reqs, env, model, stats, lookahead_k)

            print(
                f"  policies | "
                f"EA={pol['EA_obj']:.2f} | "
                f"EC={pol['EC_obj']:.2f} | "
                f"ML={pol['ML_obj']:.2f} | "
                f"TopK={pol['MLTopK_obj']:.2f} | "
                f"Hybrid={pol['Hybrid_obj']:.2f}"
            )

            arm_assignments = {
                "Base": None,
                "EA": pol["EA_assign"],
                "EC": pol["EC_assign"],
                "ML": pol["ML_assign"],
                "MLTopK": pol["MLTopK_assign"],
                "Hybrid": pol["Hybrid_assign"],
            }

            models = {}
            histories = {}

            for arm in arms:
                m, hist = solve_arm(reqs, env, arm, arm_assignments[arm])
                models[arm] = m
                histories[arm] = hist

            row = [
                filename,
                env_id,
                env.get("description", ""),
                len(reqs),
                int(env["gpus"]),
            ]

            row += [model_status(models[arm]) for arm in arms]

            row += [
                safe_out(pol["EA_obj"]),
                safe_out(pol["EC_obj"]),
                safe_out(pol["ML_obj"]),
                safe_out(pol["MLTopK_obj"]),
                safe_out(pol["Hybrid_obj"]),
                pol["MLTopK_source"],
                pol["Hybrid_source"],
                safe_out(pol["EA_ms"]),
                safe_out(pol["EC_ms"]),
                safe_out(pol["ML_ms"]),
                safe_out(pol["MLTopK_ms"]),
                safe_out(pol["Hybrid_ms"]),
            ]

            for arm in arms:
                row += model_values(models[arm], histories[arm])

            writer.writerow(row)
            f.flush()

            print("  done")

    print(f"\nSaved {RESULTS_CSV}")


def clean_results(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for col in df.columns:
        if any(key in col for key in ["Obj", "Runtime", "Nodes", "MIPGap", "FirstFeas", "ms"]):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace(-1, np.nan)
    return df


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    arms = ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]

    final_cols = [f"{arm}_Final_Obj" for arm in arms]
    final_cols = [c for c in final_cols if c in df.columns]

    df["Reference_Obj"] = df[final_cols].min(axis=1)

    for arm in arms:
        final_col = f"{arm}_Final_Obj"
        node_col = f"{arm}_Nodes"

        if final_col in df.columns:
            df[f"{arm}_Gap_to_Reference_Pct"] = (
                (df[final_col] - df["Reference_Obj"]) / df["Reference_Obj"]
            ) * 100

        if node_col in df.columns and "Base_Nodes" in df.columns:
            df[f"{arm}_Node_Red_vs_Base_Pct"] = (
                (df["Base_Nodes"] - df[node_col])
                / df["Base_Nodes"].replace(0, np.nan)
            ) * 100

    return df


def print_summary(df: pd.DataFrame) -> None:
    arms = ["Base", "EA", "EC", "ML", "MLTopK", "Hybrid"]

    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)

    gap_cols = [f"{arm}_Gap_to_Reference_Pct" for arm in arms]
    gap_cols = [c for c in gap_cols if c in df.columns]

    print("\nMean final gap to reference (%)")
    print(df[gap_cols].mean().round(4).to_string())

    node_cols = [
        f"{arm}_Node_Red_vs_Base_Pct"
        for arm in arms
        if arm != "Base" and f"{arm}_Node_Red_vs_Base_Pct" in df.columns
    ]

    print("\nMean node reduction vs Base (%)")
    print(df[node_cols].mean().round(2).to_string())

    print("\nMean policy regret vs EC (%)")
    for col in ["ML_Policy_Obj", "MLTopK_Policy_Obj", "Hybrid_Policy_Obj"]:
        if col in df.columns:
            reg = ((df[col] - df["EC_Policy_Obj"]) / df["EC_Policy_Obj"]) * 100
            print(f"{col}: {reg.mean():.3f}%")

    print("\nWin/tie/loss vs EC final")
    for arm in ["ML", "MLTopK", "Hybrid"]:
        col = f"{arm}_Final_Obj"

        if col not in df.columns:
            continue

        temp = df.dropna(subset=[col, "EC_Final_Obj"])
        wins = (temp[col] < temp["EC_Final_Obj"] - 1e-6).sum()
        ties = np.isclose(temp[col], temp["EC_Final_Obj"], atol=1e-6).sum()
        losses = (temp[col] > temp["EC_Final_Obj"] + 1e-6).sum()
        total = len(temp)

        print(
            f"{arm}: wins={wins}/{total} ({wins / total:.1%}), "
            f"ties={ties}/{total} ({ties / total:.1%}), "
            f"losses={losses}/{total} ({losses / total:.1%})"
        )

    print("\nBy environment")
    env_cols = {}

    for arm in ["EC", "ML", "MLTopK", "Hybrid"]:
        col = f"{arm}_Gap_to_Reference_Pct"
        if col in df.columns:
            env_cols[f"{arm}_Gap"] = (col, "mean")

    for arm in ["ML", "MLTopK", "Hybrid"]:
        col = f"{arm}_Node_Red_vs_Base_Pct"
        if col in df.columns:
            env_cols[f"{arm}_Node_Red"] = (col, "mean")

    env_summary = df.groupby(["Env_ID", "Env_Description"]).agg(
        Instances=("Instance", "count"),
        **env_cols,
        Hybrid_MLTopK_Count=("Hybrid_Source", lambda s: (s == "MLTopK").sum()),
    )

    print(env_summary.round(3).to_string())


def analyse_results() -> None:
    if not os.path.exists(RESULTS_CSV):
        print(f"Missing {RESULTS_CSV}")
        return

    df = pd.read_csv(RESULTS_CSV)
    df = clean_results(df)
    df = add_metrics(df)

    df.to_csv(ENRICHED_CSV, index=False)
    print(f"Saved {ENRICHED_CSV}")

    print_summary(df)


def main() -> None:
    run_evaluation()
    analyse_results()


if __name__ == "__main__":
    main()
