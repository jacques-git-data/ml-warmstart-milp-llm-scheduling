"""Filter labelled MILP instances by solver gap for policy training."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter, defaultdict

from config import FILTER_MAX_GAP, FILTERED_DIR, LABELED_DIR


def read_gap(path: str) -> float | None:
    with open(path, "r") as f:
        data = json.load(f)

    stats = data.get("solver_statistics", {})
    gap = stats.get("mip_gap")

    if gap is None:
        return None

    return float(gap)


def read_env_and_size(path: str) -> tuple[str, int]:
    with open(path, "r") as f:
        data = json.load(f)

    env = data.get("environment", {}).get("id", "NA")
    n_req = int(data.get("N", len(data.get("requests", []))))

    return env, n_req


def reset_output() -> None:
    if os.path.exists(FILTERED_DIR):
        shutil.rmtree(FILTERED_DIR)

    os.makedirs(FILTERED_DIR, exist_ok=True)


def main() -> None:
    if not os.path.exists(LABELED_DIR):
        raise FileNotFoundError(f"Missing {LABELED_DIR}. Run solve_milp.py first.")

    reset_output()

    files = sorted(
        f for f in os.listdir(LABELED_DIR)
        if f.endswith(".json")
    )

    kept = 0
    dropped = 0
    gaps = []

    kept_by_env = Counter()
    all_by_env = Counter()
    kept_by_env_size = Counter()
    raw_gaps = defaultdict(list)

    for filename in files:
        path = os.path.join(LABELED_DIR, filename)
        env, n_req = read_env_and_size(path)

        all_by_env[env] += 1

        gap = read_gap(path)

        if gap is None:
            dropped += 1
            continue

        gaps.append(gap)
        raw_gaps[env].append(gap)

        if gap <= FILTER_MAX_GAP:
            shutil.copy(path, os.path.join(FILTERED_DIR, filename))
            kept += 1
            kept_by_env[env] += 1
            kept_by_env_size[(env, n_req)] += 1
        else:
            dropped += 1

    print("=" * 72)
    print("Label filtering")
    print("=" * 72)
    print(f"Input        : {LABELED_DIR}")
    print(f"Output       : {FILTERED_DIR}")
    print(f"Max gap      : {FILTER_MAX_GAP:.2%}")
    print(f"Raw files    : {len(files)}")
    print(f"Kept         : {kept}")
    print(f"Dropped      : {dropped}")

    if gaps:
        print(f"Average gap  : {sum(gaps) / len(gaps):.4f}")
        print(f"Min gap      : {min(gaps):.4f}")
        print(f"Max gap      : {max(gaps):.4f}")

    print("\nEnvironment balance")
    print("-" * 72)

    for env in sorted(all_by_env):
        raw_count = all_by_env[env]
        kept_count = kept_by_env[env]
        rate = kept_count / raw_count if raw_count else 0.0
        avg_gap = sum(raw_gaps[env]) / len(raw_gaps[env]) if raw_gaps[env] else 0.0

        print(
            f"{env}: kept={kept_count:3d}/{raw_count:3d} "
            f"({rate:5.1%}) | raw_avg_gap={avg_gap:.4f}"
        )

    print("\nKept by environment and size")
    print("-" * 72)

    for env in sorted(all_by_env):
        n20 = kept_by_env_size[(env, 20)]
        n50 = kept_by_env_size[(env, 50)]
        print(f"{env}: N20={n20:3d} | N50={n50:3d}")

    print("=" * 72)


if __name__ == "__main__":
    main()
