"""Generate synthetic LLM-serving scheduling instances."""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List

import numpy as np

from config import (
    INSTANCE_SIZES,
    LAMBDA_SLA,
    RAW_DIR,
    SEED,
    TRAIN_INSTANCES_PER_ENV,
)


random.seed(SEED)
np.random.seed(SEED)

REQUEST_CLASSES: Dict[str, Dict[str, float]] = {
    "interactive": {
        "type_code": 0,
        "prob": 0.55,
        "prompt_low": 64,
        "prompt_high": 900,
        "gen_low": 16,
        "gen_high": 160,
        "memory_scale": 0.012,
        "service_prefill": 0.0010,
        "service_decode": 0.035,
        "sla_multiplier": 2.2,
        "sla_min": 4.0,
        "priority_weight": 3.0,
    },
    "normal": {
        "type_code": 1,
        "prob": 0.30,
        "prompt_low": 256,
        "prompt_high": 2200,
        "gen_low": 80,
        "gen_high": 450,
        "memory_scale": 0.014,
        "service_prefill": 0.0011,
        "service_decode": 0.050,
        "sla_multiplier": 3.4,
        "sla_min": 10.0,
        "priority_weight": 1.5,
    },
    "batch": {
        "type_code": 2,
        "prob": 0.15,
        "prompt_low": 1200,
        "prompt_high": 6000,
        "gen_low": 350,
        "gen_high": 1400,
        "memory_scale": 0.016,
        "service_prefill": 0.0013,
        "service_decode": 0.060,
        "sla_multiplier": 5.5,
        "sla_min": 35.0,
        "priority_weight": 0.7,
    },
}


ENVIRONMENTS = [
    {
        "id": "E1",
        "gpus": 8,
        "arrival": "smooth",
        "gpu_memory_limits": [80, 80, 80, 80, 80, 80, 80, 80],
        "gpu_speeds": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "description": "homogeneous 8x80GB smooth",
    },
    {
        "id": "E2",
        "gpus": 8,
        "arrival": "bursty",
        "gpu_memory_limits": [80, 80, 80, 80, 80, 80, 80, 80],
        "gpu_speeds": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "description": "homogeneous 8x80GB bursty",
    },
    {
        "id": "E3",
        "gpus": 8,
        "arrival": "smooth",
        "gpu_memory_limits": [40, 40, 40, 40, 80, 80, 80, 80],
        "gpu_speeds": [0.85, 0.90, 0.95, 1.00, 1.10, 1.15, 1.20, 1.25],
        "description": "mixed-memory heterogeneous 8 GPU smooth",
    },
    {
        "id": "E4",
        "gpus": 8,
        "arrival": "bursty",
        "gpu_memory_limits": [40, 40, 40, 40, 80, 80, 80, 80],
        "gpu_speeds": [0.85, 0.90, 0.95, 1.00, 1.10, 1.15, 1.20, 1.25],
        "description": "mixed-memory heterogeneous 8 GPU bursty",
    },
    {
        "id": "E5",
        "gpus": 4,
        "arrival": "smooth",
        "gpu_memory_limits": [80, 80, 80, 80],
        "gpu_speeds": [0.90, 1.00, 1.10, 1.20],
        "description": "4 GPU speed-heterogeneous smooth",
    },
    {
        "id": "E6",
        "gpus": 4,
        "arrival": "bursty",
        "gpu_memory_limits": [80, 80, 80, 80],
        "gpu_speeds": [0.90, 1.00, 1.10, 1.20],
        "description": "4 GPU speed-heterogeneous bursty",
    },
    {
        "id": "E7",
        "gpus": 4,
        "arrival": "smooth",
        "gpu_memory_limits": [40, 40, 80, 80],
        "gpu_speeds": [0.85, 0.95, 1.10, 1.25],
        "description": "small mixed 4 GPU smooth",
    },
    {
        "id": "E8",
        "gpus": 4,
        "arrival": "bursty",
        "gpu_memory_limits": [40, 40, 80, 80],
        "gpu_speeds": [0.85, 0.95, 1.10, 1.25],
        "description": "small mixed 4 GPU bursty",
    },
]


def normalize_environment(env: dict) -> dict:
    env = dict(env)
    env["memory"] = max(env["gpu_memory_limits"])
    env["lambda_sla"] = LAMBDA_SLA
    return env


def generate_arrivals(n: int, mode: str) -> List[float]:
    arrivals = []
    current = 0.0

    for i in range(n):
        if mode == "smooth":
            step = np.random.exponential(scale=0.9)
        elif mode == "bursty":
            step = np.random.exponential(scale=0.15 if (i // 10) % 2 == 0 else 2.2)
        else:
            raise ValueError(f"Unknown arrival mode: {mode}")

        current += step
        arrivals.append(round(float(current), 3))

    return arrivals


def sample_class() -> str:
    names = list(REQUEST_CLASSES)
    probs = np.array([REQUEST_CLASSES[name]["prob"] for name in names], dtype=float)
    probs = probs / probs.sum()
    return str(np.random.choice(names, p=probs))


def generate_request(i: int, arrival: float, max_memory: float) -> dict:
    while True:
        cls_name = sample_class()
        cfg = REQUEST_CLASSES[cls_name]

        prompt_len = int(np.random.uniform(cfg["prompt_low"], cfg["prompt_high"]))
        gen_len = int(np.random.uniform(cfg["gen_low"], cfg["gen_high"]))
        total_tokens = prompt_len + gen_len

        base_service = (
            prompt_len * cfg["service_prefill"]
            + gen_len * cfg["service_decode"]
        )
        base_service *= float(np.random.lognormal(mean=0.0, sigma=0.10))
        base_service = round(float(base_service), 3)

        pred_mem = total_tokens * cfg["memory_scale"]
        growth = float(np.random.lognormal(mean=0.0, sigma=0.12))
        actual_mem = pred_mem * growth

        pred_mem = round(float(pred_mem), 3)
        actual_mem = round(float(actual_mem), 3)

        if actual_mem <= max_memory * 0.98:
            break

    sla = round(max(cfg["sla_min"], cfg["sla_multiplier"] * base_service), 3)
    due_time = round(arrival + sla, 3)

    return {
        "request_id": i,
        "arrival_time": arrival,
        "request_type": cls_name,
        "type_code": int(cfg["type_code"]),
        "priority_weight": float(cfg["priority_weight"]),
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "total_tokens": total_tokens,
        "predicted_memory_req": pred_mem,
        "actual_memory_req": actual_mem,
        "memory_growth_factor": round(float(growth), 4),
        "memory_req": actual_mem,
        "base_service_time": base_service,
        "service_time": base_service,
        "sla": sla,
        "due_time": due_time,
    }


def generate_instance(env: dict, instance_id: int, n: int) -> dict:
    env = normalize_environment(env)
    arrivals = generate_arrivals(n, env["arrival"])
    max_memory = max(env["gpu_memory_limits"])

    requests = [
        generate_request(i=i, arrival=arrivals[i], max_memory=max_memory)
        for i in range(n)
    ]

    return {
        "instance_id": f"{env['id']}_{instance_id}",
        "formulation_version": "heterogeneous_sla",
        "objective": "sum_completion_plus_weighted_sla_tardiness",
        "N": n,
        "environment": env,
        "requests": requests,
    }


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)

    total = 0

    for env in ENVIRONMENTS:
        for instance_id in range(TRAIN_INSTANCES_PER_ENV):
            n = int(np.random.choice(INSTANCE_SIZES))
            data = generate_instance(env, instance_id, n)

            filename = f"{env['id']}_instance_{instance_id}.json"
            path = os.path.join(RAW_DIR, filename)

            with open(path, "w") as f:
                json.dump(data, f, indent=4)

            total += 1

    print(
        f"Generated {total} training instances in '{RAW_DIR}'. "
        f"Sizes={INSTANCE_SIZES}."
    )


if __name__ == "__main__":
    main()
