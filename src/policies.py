"""Warm-start assignment policies used by the evaluation pipeline."""

from __future__ import annotations

import os
from typing import List

import numpy as np
import torch

from src.build_graphs_1 import (
    BuildConfig,
    build_instance_serial,
    get_gpu_memory_limits,
    get_gpu_speeds,
)
from config import (
    DEVICE,
    LAMBDA_SLA,
    MAX_GPUS,
    MODEL_PATH,
    NORM_PATH,
    NUM_SAMPLES,
    TEMPERATURE,
    TEST_DIR,
    TOP_K,
)
from src.model_2 import LLMSchedulerPolicy


def fval(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def memory_req(req: dict) -> float:
    return fval(req.get("actual_memory_req", req.get("memory_req")))


def service_time(req: dict, speed: float) -> float:
    base = fval(req.get("base_service_time", req.get("service_time")))
    return base / speed


def due_time(req: dict) -> float:
    arrival = fval(req.get("arrival_time"))
    sla = fval(req.get("sla"))
    return fval(req.get("due_time", arrival + sla))


def priority(req: dict) -> float:
    return fval(req.get("priority_weight", 1.0), 1.0)


def policy_gpu_state(req, arrival, available, jobs, memory, speed):
    # GPU features
    base_time = fval(req.get("base_service_time", req.get("service_time")))
    req_mem = memory_req(req)

    feats = []
    keys = []
    feasible = []

    for g in range(len(memory)):
        ok = req_mem <= memory[g] + 1e-9
        proc = base_time / speed[g]
        start = max(arrival, available[g])
        comp = start + proc
        time_free = max(0.0, available[g] - arrival)
        wait = start - arrival
        slack = memory[g] - req_mem

        feats.append(
            [
                available[g],
                time_free,
                float(jobs[g]),
                start,
                comp,
                wait,
                memory[g],
                speed[g],
                1.0 if ok else 0.0,
                slack,
            ]
        )

        keys.append(
            (
                0 if ok else 1,
                comp,
                time_free,
                available[g],
                -memory[g],
                g,
            )
        )

        feasible.append(ok)

    return feats, keys, feasible


def evaluate_assignment_objective(reqs, env, assignments) -> float:
    if not assignments:
        return -1.0

    reqs = sorted(reqs, key=lambda r: fval(r.get("arrival_time")))

    n_gpus = int(env["gpus"])
    memory = get_gpu_memory_limits(env, n_gpus)
    speed = get_gpu_speeds(env, n_gpus)
    lambda_sla = fval(env.get("lambda_sla", LAMBDA_SLA), LAMBDA_SLA)

    available = [0.0] * n_gpus
    obj = 0.0

    for req in reqs:
        req_id = int(req["request_id"])

        if req_id not in assignments:
            return -1.0

        g = int(assignments[req_id])

        if g < 0 or g >= n_gpus:
            return -1.0

        if memory_req(req) > memory[g] + 1e-9:
            return -1.0

        arrival = fval(req.get("arrival_time"))
        start = max(arrival, available[g])
        comp = start + service_time(req, speed[g])
        late = max(0.0, comp - due_time(req))

        obj += comp + lambda_sla * priority(req) * late
        available[g] = comp

    return float(obj)


def earliest_available(reqs, env) -> dict:
    reqs = sorted(reqs, key=lambda r: fval(r.get("arrival_time")))

    n_gpus = int(env["gpus"])
    memory = get_gpu_memory_limits(env, n_gpus)
    speed = get_gpu_speeds(env, n_gpus)

    available = [0.0] * n_gpus
    assignments = {}

    for req in reqs:
        arrival = fval(req.get("arrival_time"))

        feasible = [
            g for g in range(n_gpus)
            if memory_req(req) <= memory[g] + 1e-9
        ]

        if not feasible:
            return {}

        g = min(feasible, key=lambda k: (max(arrival, available[k]), k))

        assignments[int(req["request_id"])] = g
        available[g] = max(arrival, available[g]) + service_time(req, speed[g])

    return assignments


def earliest_completion(reqs, env) -> dict:
    reqs = sorted(reqs, key=lambda r: fval(r.get("arrival_time")))

    n_gpus = int(env["gpus"])
    memory = get_gpu_memory_limits(env, n_gpus)
    speed = get_gpu_speeds(env, n_gpus)

    available = [0.0] * n_gpus
    assignments = {}

    for req in reqs:
        arrival = fval(req.get("arrival_time"))

        feasible = [
            g for g in range(n_gpus)
            if memory_req(req) <= memory[g] + 1e-9
        ]

        if not feasible:
            return {}

        g = min(
            feasible,
            key=lambda k: (
                max(arrival, available[k]) + service_time(req, speed[k]),
                max(arrival, available[k]),
                k,
            ),
        )

        assignments[int(req["request_id"])] = g
        available[g] = max(arrival, available[g]) + service_time(req, speed[g])

    return assignments


def load_policy_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(NORM_PATH):
        return None, None, None

    stats = torch.load(NORM_PATH, map_location=DEVICE, weights_only=False)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)

    cfg = dict(ckpt.get("policy_cfg", {}))
    lookahead_k = int(cfg.pop("lookahead_k", 16))

    cfg.pop("max_gpus", None)
    cfg.pop("formulation_version", None)

    cfg.setdefault("req_dim", 10)
    cfg.setdefault("future_dim", 10)
    cfg.setdefault("gpu_dim", 10)

    model = LLMSchedulerPolicy(**cfg).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, stats, lookahead_k


def norm_tensor(x, mean, std):
    return (x - mean.to(x.device)) / std.to(x.device)


def step_logits(
    model,
    stats,
    req,
    req_x_raw,
    future_x_raw,
    future_mask_raw,
    env,
    available: List[float],
    jobs: List[int],
):
    n_gpus = int(env["gpus"])
    memory = get_gpu_memory_limits(env, n_gpus)
    speed = get_gpu_speeds(env, n_gpus)

    arrival = fval(req.get("arrival_time"))

    feats, keys, feasible = policy_gpu_state(
        req=req,
        arrival=arrival,
        available=available,
        jobs=jobs,
        memory=memory,
        speed=speed,
    )

    perm = sorted(range(n_gpus), key=lambda g: keys[g])

    raw_gpu_x = torch.zeros((1, MAX_GPUS, 10), dtype=torch.float32, device=DEVICE)
    gpu_mask = torch.zeros((1, MAX_GPUS), dtype=torch.bool, device=DEVICE)
    gpu_action_mask = torch.zeros((1, MAX_GPUS), dtype=torch.bool, device=DEVICE)

    for pos, g in enumerate(perm):
        raw_gpu_x[0, pos] = torch.tensor(feats[g], dtype=torch.float32, device=DEVICE)

        # Real slot
        gpu_mask[0, pos] = True

        # Feasible action
        gpu_action_mask[0, pos] = bool(feasible[g])

    req_x = req_x_raw.unsqueeze(0).to(DEVICE)
    future_x = future_x_raw.unsqueeze(0).to(DEVICE)
    future_mask = future_mask_raw.unsqueeze(0).to(DEVICE)

    req_x = norm_tensor(req_x, stats["req_mean"], stats["req_std"])
    future_x = norm_tensor(future_x, stats["future_mean"], stats["future_std"])
    gpu_x = norm_tensor(raw_gpu_x, stats["gpu_mean"], stats["gpu_std"])

    future_x = torch.where(
        future_mask.unsqueeze(-1),
        future_x,
        torch.zeros_like(future_x),
    )

    gpu_x = torch.where(
        gpu_mask.unsqueeze(-1),
        gpu_x,
        torch.zeros_like(gpu_x),
    )

    with torch.no_grad():
        logits = model(
            req_x,
            future_x,
            future_mask,
            gpu_x,
            gpu_mask,
            gpu_action_mask,
        )

    return logits.squeeze(0), perm, gpu_action_mask.squeeze(0)


def rollout_ml(
    reqs,
    env,
    model,
    stats,
    lookahead_k,
    mode: str = "top1",
    seed: int = 0,
):
    rng = np.random.default_rng(seed)

    reqs = sorted(reqs, key=lambda r: fval(r.get("arrival_time")))
    n_gpus = int(env["gpus"])
    speed = get_gpu_speeds(env, n_gpus)

    cfg = BuildConfig(
        input_dir=TEST_DIR,
        output_dir="tmp_eval",
        lookahead_k=lookahead_k,
    )

    tensors = build_instance_serial(
        reqs=reqs,
        labels_dict={},
        num_gpus=n_gpus,
        env_or_mem=env,
        cfg=cfg,
        is_training=False,
    )

    available = [0.0] * n_gpus
    jobs = [0] * n_gpus
    assignments = {}

    for idx, req in enumerate(reqs):
        logits, perm, action_mask = step_logits(
            model=model,
            stats=stats,
            req=req,
            req_x_raw=tensors["req_x"][idx],
            future_x_raw=tensors["future_x"][idx],
            future_mask_raw=tensors["future_mask"][idx],
            env=env,
            available=available,
            jobs=jobs,
        )

        valid = action_mask.bool()
        valid_idx = torch.where(valid)[0]

        if len(valid_idx) == 0:
            return {}

        k = min(TOP_K, len(valid_idx))
        masked_logits = logits.masked_fill(~valid, float("-inf"))
        top_pos = torch.topk(masked_logits, k=k).indices.cpu().numpy().tolist()

        if mode == "top1":
            chosen_pos = int(top_pos[0])

        elif mode == "sample_topk":
            vals = logits[top_pos] / max(float(TEMPERATURE), 1e-12)
            probs = torch.softmax(vals, dim=0).detach().cpu().numpy()
            chosen_pos = int(rng.choice(top_pos, p=probs))

        elif mode == "immediate_best_topk":
            arrival = fval(req.get("arrival_time"))
            best = None

            for pos in top_pos:
                g = perm[pos]
                comp = max(arrival, available[g]) + service_time(req, speed[g])
                cand = (comp, max(arrival, available[g]), g, pos)

                if best is None or cand < best:
                    best = cand

            chosen_pos = int(best[-1])

        else:
            raise ValueError(f"Unknown mode: {mode}")

        g = int(perm[chosen_pos])
        assignments[int(req["request_id"])] = g

        arrival = fval(req.get("arrival_time"))
        available[g] = max(arrival, available[g]) + service_time(req, speed[g])
        jobs[g] += 1

    return assignments


def ml_top1(reqs, env, model, stats, lookahead_k) -> dict:
    return rollout_ml(
        reqs=reqs,
        env=env,
        model=model,
        stats=stats,
        lookahead_k=lookahead_k,
        mode="top1",
        seed=0,
    )


def ml_topk_best(reqs, env, model, stats, lookahead_k):
    candidates = []

    assign = rollout_ml(reqs, env, model, stats, lookahead_k, "top1", 0)
    obj = evaluate_assignment_objective(reqs, env, assign)
    candidates.append(("ML_top1", obj, assign))

    assign = rollout_ml(reqs, env, model, stats, lookahead_k, "immediate_best_topk", 1)
    obj = evaluate_assignment_objective(reqs, env, assign)
    candidates.append(("ML_immediate_best_topk", obj, assign))

    for s in range(NUM_SAMPLES):
        assign = rollout_ml(reqs, env, model, stats, lookahead_k, "sample_topk", 1000 + s)
        obj = evaluate_assignment_objective(reqs, env, assign)
        candidates.append((f"ML_sample_{s}", obj, assign))

    candidates = [
        item for item in candidates
        if item[1] is not None and item[1] >= 0
    ]

    if not candidates:
        return {}, -1.0, "NONE"

    name, obj, assign = min(candidates, key=lambda z: z[1])
    return assign, obj, name


def hybrid_ec_ml(reqs, env, model, stats, lookahead_k):
    ec_assign = earliest_completion(reqs, env)
    ec_obj = evaluate_assignment_objective(reqs, env, ec_assign)

    ml_assign, ml_obj, ml_name = ml_topk_best(
        reqs,
        env,
        model,
        stats,
        lookahead_k,
    )

    if ml_obj >= 0 and ml_obj < ec_obj:
        return ml_assign, ml_obj, "MLTopK", ml_name

    return ec_assign, ec_obj, "EC", ml_name
