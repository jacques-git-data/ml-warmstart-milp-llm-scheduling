"""Shared configuration for the public thesis release."""

from __future__ import annotations

import torch


SEED = 42

RAW_DIR = "synthetic_data"
LABELED_DIR = "training_data"
FILTERED_DIR = "training_data_filtered_balanced"
SOLVER_LABELLED_TRAIN_DIR = "data/solver_labelled_train"
TENSOR_DIR = "pytorch_events"
TEST_DIR = "test_data_final"

RESULTS_CSV = "results/thesis_evaluation_results.csv"
ENRICHED_CSV = "results/thesis_evaluation_results_enriched.csv"

MODEL_PATH = "llm_scheduler_policy_best.pt"
NORM_PATH = "llm_scheduler_norm.pt"

MAX_GPUS = 8
LOOKAHEAD_K = 16

TRAIN_INSTANCES_PER_ENV = 100
TEST_INSTANCES_PER_ENV = 25
INSTANCE_SIZES = [20, 50]

FILTER_MAX_GAP = 0.10

LAMBDA_SLA = 10.0
BIG_M = 100000.0

TRAIN_TIME_LIMIT = 420.0
TRAIN_MIP_GAP = 0.05

EVAL_TIME_LIMIT = 10.0
EVAL_MIP_GAP = 0.01

TOP_K = 3
NUM_SAMPLES = 6
TEMPERATURE = 0.8

TIME_POINTS = [1.0, 2.0, 5.0, 10.0]

DEVICE = torch.device(
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)
