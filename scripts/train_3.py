"""Train the assignment policy from pre-built PyTorch event tensors."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from config import (
    DEVICE,
    LOOKAHEAD_K,
    MAX_GPUS,
    MODEL_PATH,
    NORM_PATH,
    SEED,
    TENSOR_DIR,
)
from src.model_2 import LLMSchedulerPolicy


BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)
elif torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


class StepDataset(Dataset):
    def __init__(self, files, stats=None):
        self.req_x = []
        self.future_x = []
        self.future_mask = []
        self.gpu_x = []
        self.gpu_mask = []
        self.gpu_action_mask = []
        self.target = []

        for path in files:
            blob = torch.load(path, weights_only=False)

            self.req_x.append(blob["req_x"])
            self.future_x.append(blob["future_x"])
            self.future_mask.append(blob["future_mask"])
            self.gpu_x.append(blob["gpu_x"])

            # Slot mask
            slot_mask = blob.get("gpu_slot_mask", blob.get("gpu_mask"))
            action_mask = blob.get("gpu_action_mask", blob.get("gpu_mask"))

            self.gpu_mask.append(slot_mask)
            self.gpu_action_mask.append(action_mask)
            self.target.append(blob["target"])

        self.req_x = torch.cat(self.req_x, dim=0)
        self.future_x = torch.cat(self.future_x, dim=0)
        self.future_mask = torch.cat(self.future_mask, dim=0)
        self.gpu_x = torch.cat(self.gpu_x, dim=0)
        self.gpu_mask = torch.cat(self.gpu_mask, dim=0)
        self.gpu_action_mask = torch.cat(self.gpu_action_mask, dim=0)
        self.target = torch.cat(self.target, dim=0)

        if stats is None:
            self.stats = self.compute_stats()
        else:
            self.stats = stats

    def compute_stats(self):
        # Train stats
        stats = {
            "req_mean": self.req_x.mean(dim=0),
            "req_std": self.req_x.std(dim=0).clamp(min=1e-6),
        }

        # Real GPUs
        gpu_valid = self.gpu_mask.bool()
        stats["gpu_mean"] = self.gpu_x[gpu_valid].mean(dim=0)
        stats["gpu_std"] = self.gpu_x[gpu_valid].std(dim=0).clamp(min=1e-6)

        # Real future
        future_valid = self.future_mask.bool()

        if future_valid.any():
            stats["future_mean"] = self.future_x[future_valid].mean(dim=0)
            stats["future_std"] = self.future_x[future_valid].std(dim=0).clamp(min=1e-6)
        else:
            stats["future_mean"] = torch.zeros(self.future_x.shape[-1])
            stats["future_std"] = torch.ones(self.future_x.shape[-1])

        return stats

    def __len__(self):
        return self.target.shape[0]

    def __getitem__(self, idx):
        req_x = (self.req_x[idx] - self.stats["req_mean"]) / self.stats["req_std"]

        future_x = (
            self.future_x[idx] - self.stats["future_mean"]
        ) / self.stats["future_std"]

        future_x = torch.where(
            self.future_mask[idx].unsqueeze(-1),
            future_x,
            torch.zeros_like(future_x),
        )

        gpu_x = (
            self.gpu_x[idx] - self.stats["gpu_mean"]
        ) / self.stats["gpu_std"]

        gpu_x = torch.where(
            self.gpu_mask[idx].unsqueeze(-1),
            gpu_x,
            torch.zeros_like(gpu_x),
        )

        return {
            "req_x": req_x,
            "future_x": future_x,
            "future_mask": self.future_mask[idx],
            "gpu_x": gpu_x,
            "gpu_mask": self.gpu_mask[idx],
            "gpu_action_mask": self.gpu_action_mask[idx],
            "target": self.target[idx],
        }


def collate_fn(batch):
    return {
        key: torch.stack([item[key] for item in batch], dim=0)
        for key in batch[0]
    }


def topk_hits(logits, target, k: int) -> int:
    k = min(k, logits.shape[1])
    pred = torch.topk(logits, k=k, dim=1).indices
    return (pred == target.unsqueeze(1)).any(dim=1).sum().item()


def run_epoch(model, loader, optimizer=None):
    train = optimizer is not None
    model.train(train)

    loss_sum = 0.0
    total = 0
    top1 = 0
    top2 = 0
    top3 = 0

    for batch in loader:
        req_x = batch["req_x"].to(DEVICE)
        future_x = batch["future_x"].to(DEVICE)
        future_mask = batch["future_mask"].to(DEVICE)
        gpu_x = batch["gpu_x"].to(DEVICE)
        gpu_mask = batch["gpu_mask"].to(DEVICE)
        gpu_action_mask = batch["gpu_action_mask"].to(DEVICE)
        target = batch["target"].to(DEVICE)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(
                req_x,
                future_x,
                future_mask,
                gpu_x,
                gpu_mask,
                gpu_action_mask,
            )

            loss = F.cross_entropy(logits, target)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        bs = target.size(0)
        loss_sum += loss.item() * bs
        total += bs

        top1 += topk_hits(logits, target, 1)
        top2 += topk_hits(logits, target, 2)
        top3 += topk_hits(logits, target, 3)

    return {
        "loss": loss_sum / total,
        "top1": top1 / total,
        "top2": top2 / total,
        "top3": top3 / total,
    }


def main() -> None:
    files = sorted(
        os.path.join(TENSOR_DIR, f)
        for f in os.listdir(TENSOR_DIR)
        if f.endswith(".pt")
    )

    if not files:
        raise ValueError(f"No .pt files found in {TENSOR_DIR}. Run build_graphs_1.py first.")

    random.shuffle(files)

    split = int(0.8 * len(files))
    train_files = files[:split]
    val_files = files[split:]

    if not train_files or not val_files:
        raise ValueError("Dataset too small for split.")

    print(f"Training instances: {len(train_files)}")
    print(f"Validation instances: {len(val_files)}")
    print(f"Device: {DEVICE}")

    train_ds = StepDataset(train_files)
    torch.save(train_ds.stats, NORM_PATH)
    print(f"Saved {NORM_PATH}")

    val_ds = StepDataset(val_files, stats=train_ds.stats)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
    )

    req_dim = train_ds.req_x.shape[-1]
    future_dim = train_ds.future_x.shape[-1]
    gpu_dim = train_ds.gpu_x.shape[-1]

    model = LLMSchedulerPolicy(
        req_dim=req_dim,
        future_dim=future_dim,
        gpu_dim=gpu_dim,
    ).to(DEVICE)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_top1 = -1.0

    print("\nStarting training")
    print("=" * 88)

    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, optimizer=optimizer)

        with torch.no_grad():
            va = run_epoch(model, val_loader, optimizer=None)

        print(
            f"Epoch {epoch:02d} | "
            f"Tr Loss {tr['loss']:.4f} | "
            f"Tr@1 {tr['top1']:.4f} | "
            f"Val Loss {va['loss']:.4f} | "
            f"Val@1 {va['top1']:.4f} | "
            f"Val@2 {va['top2']:.4f} | "
            f"Val@3 {va['top3']:.4f}"
        )

        if va["top1"] > best_top1:
            best_top1 = va["top1"]

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "policy_cfg": {
                    "req_dim": req_dim,
                    "future_dim": future_dim,
                    "gpu_dim": gpu_dim,
                    "lookahead_k": LOOKAHEAD_K,
                    "max_gpus": MAX_GPUS,
                    "formulation_version": "heterogeneous_sla",
                },
            }

            torch.save(checkpoint, MODEL_PATH)
            print(f"  saved best model | Val@1 {best_top1:.4f}")

    print("=" * 88)
    print(f"Best validation Top-1: {best_top1:.4f}")


if __name__ == "__main__":
    main()
