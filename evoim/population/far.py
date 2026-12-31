"""Draw of 50 systems outside the ranges of the training population."""
from __future__ import annotations

import math

import numpy as np

from evoim.population.envs import System
from evoim.population.sample import PRICE, RANGES

SEED = 20261226
SUBSETS = {"size": 4, "inspect": 3, "failure": 3, "campaign": 3, "speed": 4, "detection": 3, "far": 5}      # per family
OUTSIDE = {"inspect_factor": ((1 / (3 * PRICE), 1 / PRICE), (PRICE, 3 * PRICE)), "failure_factor": ((1 / (3 * PRICE), 1 / PRICE), (PRICE, 3 * PRICE)),
           "campaign_factor": ((1 / (3 * PRICE), 1 / PRICE), (PRICE, 3 * PRICE)), "speed": ((0.3, 0.6), (1.6, 2.5)), "detection": ((0.3, 0.6), (1.4, 2.0))}
FACTOR = {"inspect": "inspect_factor", "failure": "failure_factor", "campaign": "campaign_factor", "speed": "speed", "detection": "detection"}


def draw(seed: int = SEED) -> list[System]:
    """The stratum of a system is its subset. Low and high side alternate in the subset of a factor; in "far" each factor draws its side."""
    rng = np.random.default_rng(seed)
    out, side = [], dict.fromkeys(OUTSIDE, 0)
    log = lambda low, high: float(f"{low * (high / low) ** rng.random():.4g}")              # noqa: E731
    for family in ("struct_uc", "owf"):
        row = 0
        for subset, count in SUBSETS.items():
            for _ in range(count):
                low, high = (101, 200) if subset in ("size", "far") else (4 if family == "owf" else 3, 100)
                n = min(high, int(low * ((high + 1) / low) ** rng.random()))
                if family == "owf":
                    n, k = 2 * min(high // 2, max(math.ceil(low / 2), round(n / 2))), 0
                else:
                    k = n - 1 - int(rng.random() * max(1 + (n >= 5), math.ceil(0.06 * n)))
                values = {}
                for name in OUTSIDE:
                    if subset == "far" or FACTOR.get(subset) == name:
                        half = int(rng.integers(2)) if subset == "far" else side[name] % 2
                        values[name] = log(*OUTSIDE[name][half])
                        side[name] += subset != "far"
                    else:
                        values[name] = log(*RANGES[name])
                campaign = subset in ("campaign", "far") or bool(row % 2)
                out.append(System(f"far_{family}_{row:02d}", family, n, k, campaign, group="far", stratum=subset, **values))
                row += 1
    return out
