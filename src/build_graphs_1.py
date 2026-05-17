"""Convert labelled JSON scheduling instances into PyTorch tensors."""

from __future__ import annotations

import json
import os
import shutil
from typing import List, Tuple

import torch

from config import LOOKAHEAD_K, MAX_GPUS, SOLVER_LABELLED_TRAIN_DIR, TENSOR_DIR


REQ_KEYS = [
    "arrival_time",
    "prompt_len",
    "gen_len",
    "total_tokens",
    "predicted_memory_req",
    "actual_memory_req",
    "base_service_time",
    "sla",
    "priority_weight",
    "type_code",
]

REQ_DIM = len(REQ_KEYS)
FUTURE_DIM = REQ_DIM
GPU_DIM = 10


class BuildConfig:
    def __init__(
        self,
        input_dir: str = SOLVER_LABELLED_TRAIN_DIR,
        output_dir: str = TENSOR_DIR,
        lookahead_k: int = LOOKAHEAD_K,
    ):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.lookahead_k = lookahead_k


def _safe_float(x, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float(default)


def get_gpu_memory_limits(env: dict, num_gpus: int) -> List[float]:
    # GPU memory
    if "gpu_memory_limits" in env:
        vals = [_safe_float(v) for v in env["gpu_memory_limits"]]
    else:
        vals = [_safe_float(env.get("memory", 80.0))] * num_gpus

    if len(vals) != num_gpus:
        raise ValueError("Bad memory vector")

    return vals


def get_gpu_speeds(env: dict, num_gpus: int) -> List[float]:
    # GPU speed
    if "gpu_speeds" in env:
        vals = [_safe_float(v, 1.0) for v in env["gpu_speeds"]]
    else:
        vals = [1.0] * num_gpus

    if len(vals) != num_gpus:
        raise ValueError("Bad speed vector")

    if any(v <= 0 for v in vals):
        raise ValueError("Invalid speed")

    return vals


def request_features(req: dict) -> List[float]:
    # Request vector
    return [
        _safe_float(req.get("arrival_time")),
        _safe_float(req.get("prompt_len")),
        _safe_float(req.get("gen_len")),
        _safe_float(req.get("total_tokens")),
        _safe_float(req.get("predicted_memory_req", req.get("memory_req"))),
        _safe_float(req.get("actual_memory_req", req.get("memory_req"))),
        _safe_float(req.get("base_service_time", req.get("service_time"))),
        _safe_float(req.get("sla")),
        _safe_float(req.get("priority_weight", 1.0)),
        _safe_float(req.get("type_code")),
    ]


def sort_key(
    feasible: bool,
    pred_completion: float,
    time_free: float,
    available: float,
    memory: float,
    gpu_id: int,
) -> Tuple[int, float, float, float, float, int]:
    # Canonical order
    return (
        0 if feasible else 1,
        float(pred_completion),
        float(time_free),
        float(available),
        -float(memory),
        int(gpu_id),
    )


def gpu_state(
    req: dict,
    arrival: float,
    available: List[float],
    jobs: List[int],
    memory: List[float],
    speed: List[float],
):
    # GPU features
    base_time = _safe_float(req.get("base_service_time", req.get("service_time")))
    req_mem = _safe_float(req.get("actual_memory_req", req.get("memory_req")))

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
            sort_key(
                ok,
                comp,
                time_free,
                available[g],
                memory[g],
                g,
            )
        )

        feasible.append(ok)

    return feats, keys, feasible


def get_label(labels: dict, req_id: int, num_gpus: int) -> int:
    # Label lookup
    assign = labels.get("optimal_assignment_x_ig", {})

    if str(req_id) in assign:
        return int(assign[str(req_id)])

    if req_id in assign:
        return int(assign[req_id])

    for g in range(num_gpus):
        key = f"optimal_assignment_{req_id}_{g}"
        if _safe_float(labels.get(key, 0.0)) > 0.5:
            return g

    raise ValueError(f"Missing label for request {req_id}")


def build_instance_serial(
    reqs,
    labels_dict,
    num_gpus,
    env_or_mem,
    cfg,
    is_training: bool = True,
):
    if num_gpus > MAX_GPUS:
        raise ValueError(f"Too many GPUs: {num_gpus}")

    # Environment
    if isinstance(env_or_mem, dict):
        env = env_or_mem
    else:
        env = {"gpus": num_gpus, "memory": float(env_or_mem)}

    memory = get_gpu_memory_limits(env, num_gpus)
    speed = get_gpu_speeds(env, num_gpus)

    reqs = sorted(reqs, key=lambda r: _safe_float(r.get("arrival_time")))

    labels = labels_dict.get("optimal_assignment_x_ig", {}) if labels_dict else {}
    full_labels = labels_dict or {}

    req_x_list = []
    future_x_list = []
    future_mask_list = []
    gpu_x_list = []
    gpu_slot_mask_list = []
    gpu_action_mask_list = []
    target_list = []

    available = [0.0] * num_gpus
    jobs = [0] * num_gpus

    for i, req in enumerate(reqs):
        req_id = int(req["request_id"])
        arrival = _safe_float(req.get("arrival_time"))

        # Current request
        req_x_list.append(request_features(req))

        # Future window
        future_x = []
        future_mask = []

        for k in range(1, cfg.lookahead_k + 1):
            if i + k < len(reqs):
                future_x.append(request_features(reqs[i + k]))
                future_mask.append(True)
            else:
                future_x.append([0.0] * FUTURE_DIM)
                future_mask.append(False)

        future_x_list.append(future_x)
        future_mask_list.append(future_mask)

        # GPU state
        raw_feats, raw_keys, raw_feasible = gpu_state(
            req=req,
            arrival=arrival,
            available=available,
            jobs=jobs,
            memory=memory,
            speed=speed,
        )

        perm = sorted(range(num_gpus), key=lambda g: raw_keys[g])

        step_gpu_x = [[0.0] * GPU_DIM for _ in range(MAX_GPUS)]
        step_slot_mask = [False] * MAX_GPUS
        step_action_mask = [False] * MAX_GPUS

        for pos, g in enumerate(perm):
            step_gpu_x[pos] = raw_feats[g]
            step_slot_mask[pos] = True
            step_action_mask[pos] = bool(raw_feasible[g])

        gpu_x_list.append(step_gpu_x)
        gpu_slot_mask_list.append(step_slot_mask)
        gpu_action_mask_list.append(step_action_mask)

        if is_training:
            # MILP target
            assigned_gpu = get_label(full_labels, req_id, num_gpus)

            if not raw_feasible[assigned_gpu]:
                raise ValueError(f"Infeasible label for request {req_id}")

            target_list.append(perm.index(assigned_gpu))

            # Teacher forcing
            base_time = _safe_float(req.get("base_service_time", req.get("service_time")))
            proc = base_time / speed[assigned_gpu]
            available[assigned_gpu] = max(arrival, available[assigned_gpu]) + proc
            jobs[assigned_gpu] += 1

    gpu_slot_mask = torch.tensor(gpu_slot_mask_list, dtype=torch.bool)
    gpu_action_mask = torch.tensor(gpu_action_mask_list, dtype=torch.bool)

    out = {
        "req_x": torch.tensor(req_x_list, dtype=torch.float32),
        "future_x": torch.tensor(future_x_list, dtype=torch.float32),
        "future_mask": torch.tensor(future_mask_list, dtype=torch.bool),
        "gpu_x": torch.tensor(gpu_x_list, dtype=torch.float32),
        "gpu_slot_mask": gpu_slot_mask,
        "gpu_action_mask": gpu_action_mask,
        "gpu_mask": gpu_slot_mask,
    }

    if is_training:
        out["target"] = torch.tensor(target_list, dtype=torch.long)

    return out


def process_file(path: str, cfg: BuildConfig) -> None:
    # Read instance
    with open(path, "r") as f:
        data = json.load(f)

    reqs = data.get("requests", [])
    env = data.get("environment", {})
    labels = data.get("labels", {})

    tensors = build_instance_serial(
        reqs=reqs,
        labels_dict=labels,
        num_gpus=int(env.get("gpus", 8)),
        env_or_mem=env,
        cfg=cfg,
        is_training=True,
    )

    name = os.path.basename(path).replace(".json", ".pt")
    out_path = os.path.join(cfg.output_dir, name)
    torch.save(tensors, out_path)


def main() -> None:
    cfg = BuildConfig()

    if not os.path.exists(cfg.input_dir):
        raise FileNotFoundError(f"Missing {cfg.input_dir}")

    # Reset output
    if os.path.exists(cfg.output_dir):
        shutil.rmtree(cfg.output_dir)

    os.makedirs(cfg.output_dir, exist_ok=True)

    files = sorted(
        os.path.join(cfg.input_dir, f)
        for f in os.listdir(cfg.input_dir)
        if f.endswith(".json")
    )

    print(f"Generating tensors for {len(files)} labelled instances...")

    success = 0
    skipped = 0

    for path in files:
        try:
            process_file(path, cfg)
            success += 1
        except Exception as exc:
            skipped += 1
            print(f"Skipped {os.path.basename(path)}: {exc}")

    print(f"Build finished. Success={success}, Skipped={skipped}")


if __name__ == "__main__":
    main()
