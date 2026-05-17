"""Generate held-out synthetic test instances."""

from __future__ import annotations

import json
import os
import random

import numpy as np

from config import INSTANCE_SIZES, TEST_DIR, TEST_INSTANCES_PER_ENV
from src.simulator import ENVIRONMENTS, generate_instance


TEST_SEED = 2027

random.seed(TEST_SEED)
np.random.seed(TEST_SEED)

def main() -> None:
    os.makedirs(TEST_DIR, exist_ok=True)

    total = 0

    for env in ENVIRONMENTS:
        for i in range(TEST_INSTANCES_PER_ENV):
            n = int(np.random.choice(INSTANCE_SIZES))
            data = generate_instance(env, i, n)
            data["instance_id"] = f"{env['id']}_test_{i}"

            filename = f"{env['id']}_test_instance_{i}.json"
            path = os.path.join(TEST_DIR, filename)

            with open(path, "w") as f:
                json.dump(data, f, indent=4)

            total += 1

    print(f"Generated {total} final test instances in '{TEST_DIR}'.")


if __name__ == "__main__":
    main()
