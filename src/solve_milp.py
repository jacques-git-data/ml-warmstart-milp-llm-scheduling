"""Build and solve the MILP used for labels and warm-start evaluation."""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Tuple

import gurobipy as gp
from gurobipy import GRB

from config import (
    BIG_M,
    LABELED_DIR,
    LAMBDA_SLA,
    RAW_DIR,
    TRAIN_MIP_GAP,
    TRAIN_TIME_LIMIT,
)


STATS_DIR = "milp_solve_stats"


def fval(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def gpu_memory(env: dict) -> List[float]:
    n = int(env.get("gpus", len(env.get("gpu_memory_limits", [])) or 1))

    if "gpu_memory_limits" in env:
        vals = [fval(v) for v in env["gpu_memory_limits"]]
    else:
        vals = [fval(env.get("memory", 80.0))] * n

    if len(vals) != n:
        raise ValueError("Bad memory vector")

    return vals


def gpu_speeds(env: dict) -> List[float]:
    n = int(env.get("gpus", len(env.get("gpu_speeds", [])) or 1))

    if "gpu_speeds" in env:
        vals = [fval(v, 1.0) for v in env["gpu_speeds"]]
    else:
        vals = [1.0] * n

    if len(vals) != n:
        raise ValueError("Bad speed vector")

    if any(v <= 0 for v in vals):
        raise ValueError("Invalid GPU speed")

    return vals


def fmt_time(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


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


def labelled_count() -> int:
    if not os.path.exists(LABELED_DIR):
        return 0

    return sum(
        1 for name in os.listdir(LABELED_DIR)
        if name.endswith(".json")
    )


def build_model(data: dict):
    reqs = sorted(data["requests"], key=lambda r: fval(r.get("arrival_time")))
    env = data["environment"]

    n_gpus = int(env["gpus"])
    mem = gpu_memory(env)
    speed = gpu_speeds(env)
    lambda_sla = fval(env.get("lambda_sla", LAMBDA_SLA), LAMBDA_SLA)

    G = range(n_gpus)

    feasible: Dict[Tuple[int, int], bool] = {}
    proc: Dict[Tuple[int, int], float] = {}

    for req in reqs:
        i = int(req["request_id"])
        req_mem = fval(req.get("actual_memory_req", req.get("memory_req")))
        base_time = fval(req.get("base_service_time", req.get("service_time")))

        for g in G:
            feasible[i, g] = req_mem <= mem[g] + 1e-9
            proc[i, g] = base_time / speed[g]

        if not any(feasible[i, g] for g in G):
            return None, None, None, None, None, "INFEASIBLE_MEMORY"

    model = gp.Model("llm_schedule")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = TRAIN_TIME_LIMIT
    model.Params.MIPGap = TRAIN_MIP_GAP

    x, y, t, c, tard = {}, {}, {}, {}, {}

    # Variables
    for req in reqs:
        i = int(req["request_id"])

        t[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"t_{i}")
        c[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"C_{i}")
        tard[i] = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"T_{i}")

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
            fval(req.get("priority_weight", 1.0), 1.0)
            * tard[int(req["request_id"])]
            for req in reqs
        ),
        GRB.MINIMIZE,
    )

    # Main constraints
    for req in reqs:
        i = int(req["request_id"])
        arrival = fval(req.get("arrival_time"))
        sla = fval(req.get("sla", 0.0))
        due = fval(req.get("due_time", arrival + sla))

        model.addConstr(
            gp.quicksum(x[i, g] for g in G) == 1,
            name=f"assign_{i}",
        )

        model.addConstr(
            t[i] >= arrival,
            name=f"release_{i}",
        )

        model.addConstr(
            c[i] == t[i] + gp.quicksum(proc[i, g] * x[i, g] for g in G),
            name=f"complete_{i}",
        )

        model.addConstr(
            tard[i] >= c[i] - due,
            name=f"late_{i}",
        )

        for g in G:
            if not feasible[i, g]:
                model.addConstr(
                    x[i, g] == 0,
                    name=f"mem_{i}_{g}",
                )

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

    return model, x, t, c, tard, "OK"


def callback(model, where):
    if where != GRB.Callback.MIPSOL:
        return

    runtime = model.cbGet(GRB.Callback.RUNTIME)
    obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)

    if model._first_feasible is None:
        model._first_feasible = runtime

    if not model._trajectory or obj < model._trajectory[-1][1] - 1e-9:
        model._trajectory.append((runtime, obj))


def extract_labels(reqs, x, t, c, tard, n_gpus: int) -> dict:
    assignments = {}
    starts = {}
    completions = {}
    tardiness = {}
    flat = {}

    for req in reqs:
        i = int(req["request_id"])
        assigned = None

        for g in range(n_gpus):
            val = float(x[i, g].X)
            flat[f"optimal_assignment_{i}_{g}"] = int(round(val))

            if val > 0.5:
                assigned = g

        if assigned is None:
            assigned = max(range(n_gpus), key=lambda g: x[i, g].X)

        assignments[str(i)] = int(assigned)
        starts[str(i)] = round(float(t[i].X), 6)
        completions[str(i)] = round(float(c[i].X), 6)
        tardiness[str(i)] = round(float(tard[i].X), 6)

    return {
        "optimal_assignment_x_ig": assignments,
        "optimal_start_time_t_i": starts,
        "optimal_completion_time_C_i": completions,
        "optimal_tardiness_T_i": tardiness,
        **flat,
    }


def solve_file(filename: str, idx: int, total: int, start_time: float) -> str:
    os.makedirs(LABELED_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    out_path = os.path.join(LABELED_DIR, filename)

    if os.path.exists(out_path):
        done = labelled_count()
        elapsed = time.time() - start_time

        print(
            f"[{idx}/{total}] skip {filename} | "
            f"labelled={done}/{total} | elapsed={fmt_time(elapsed)}",
            flush=True,
        )

        return "skipped_existing"

    in_path = os.path.join(RAW_DIR, filename)

    with open(in_path, "r") as f:
        data = json.load(f)

    done = labelled_count()
    print(
        f"\n[{idx}/{total}] solve {filename} | labelled={done}/{total}",
        flush=True,
    )

    wall_start = time.time()
    model, x, t, c, tard, status = build_model(data)

    if status != "OK":
        print(f"  skipped: {status}", flush=True)
        return "skipped_infeasible"

    model.optimize(callback)
    wall_runtime = time.time() - wall_start

    if model.SolCount == 0:
        elapsed = time.time() - start_time
        print(
            f"  no solution | status={status_name(model.Status)} | "
            f"runtime={model.Runtime:.2f}s | elapsed={fmt_time(elapsed)}",
            flush=True,
        )
        return "no_solution"

    reqs = sorted(data["requests"], key=lambda r: fval(r.get("arrival_time")))
    n_gpus = int(data["environment"]["gpus"])

    data["labels"] = extract_labels(reqs, x, t, c, tard, n_gpus)

    data["solver_statistics"] = {
        "status_code": int(model.Status),
        "status": status_name(model.Status),
        "runtime_sec": round(float(model.Runtime), 6),
        "wall_runtime_sec": round(float(wall_runtime), 6),
        "time_to_first_feasible_sec": (
            round(float(model._first_feasible), 6)
            if model._first_feasible is not None
            else None
        ),
        "nodes_explored": float(model.NodeCount),
        "objective_value": round(float(model.ObjVal), 6),
        "best_bound": round(float(model.ObjBound), 6),
        "mip_gap": round(float(model.MIPGap), 6),
        "target_mip_gap": TRAIN_MIP_GAP,
        "time_limit_sec": TRAIN_TIME_LIMIT,
        "formulation_version": "heterogeneous_sla",
    }

    with open(out_path, "w") as f:
        json.dump(data, f, indent=4)

    stats_path = os.path.join(STATS_DIR, f"stats_{filename}")
    with open(stats_path, "w") as f:
        json.dump(data["solver_statistics"], f, indent=4)

    elapsed = time.time() - start_time
    done_now = labelled_count()

    ratio = idx / max(total, 1)
    est_total = elapsed / max(ratio, 1e-9)
    eta = max(0.0, est_total - elapsed)

    print(
        f"  solved | obj={model.ObjVal:.2f} | "
        f"gap={model.MIPGap:.4f} | nodes={model.NodeCount:.0f} | "
        f"status={status_name(model.Status)}",
        flush=True,
    )

    print(
        f"  progress {done_now}/{total} | "
        f"elapsed={fmt_time(elapsed)} | eta={fmt_time(eta)}",
        flush=True,
    )

    return "solved"


def main() -> None:
    os.makedirs(LABELED_DIR, exist_ok=True)
    os.makedirs(STATS_DIR, exist_ok=True)

    if not os.path.exists(RAW_DIR):
        raise FileNotFoundError(f"Missing {RAW_DIR}. Run Simulator.py first.")

    files = sorted(
        name for name in os.listdir(RAW_DIR)
        if name.endswith(".json")
    )

    if not files:
        raise FileNotFoundError(f"No JSON files in {RAW_DIR}.")

    total = len(files)
    start_time = time.time()

    print("=" * 72)
    print("MILP labelling")
    print("=" * 72)
    print(f"Input   : {RAW_DIR}")
    print(f"Output  : {LABELED_DIR}")
    print(f"Stats   : {STATS_DIR}")
    print(f"Files   : {total}")
    print(f"Done    : {labelled_count()}/{total}")
    print(f"Limit   : {TRAIN_TIME_LIMIT:.0f}s")
    print(f"Gap     : {TRAIN_MIP_GAP:.2%}")
    print("=" * 72)

    counts = {
        "solved": 0,
        "skipped_existing": 0,
        "skipped_infeasible": 0,
        "no_solution": 0,
    }

    for idx, filename in enumerate(files, start=1):
        try:
            result = solve_file(filename, idx, total, start_time)
            counts[result] = counts.get(result, 0) + 1

        except KeyboardInterrupt:
            print("\nInterrupted. Existing labels are saved.")
            break

        except Exception as exc:
            elapsed = time.time() - start_time
            print(
                f"  error {filename}: {exc} | elapsed={fmt_time(elapsed)}",
                flush=True,
            )

    elapsed = time.time() - start_time

    print("\n" + "=" * 72)
    print("Labelling finished")
    print("=" * 72)
    print(f"Input files       : {total}")
    print(f"Labelled files    : {labelled_count()}/{total}")
    print(f"Solved new        : {counts.get('solved', 0)}")
    print(f"Skipped existing  : {counts.get('skipped_existing', 0)}")
    print(f"Skipped infeasible: {counts.get('skipped_infeasible', 0)}")
    print(f"No solution       : {counts.get('no_solution', 0)}")
    print(f"Elapsed           : {fmt_time(elapsed)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
