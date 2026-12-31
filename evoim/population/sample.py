"""Draw of the training and unseen systems."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import qmc

from evoim.population.envs import System
from evoim.settings import STRUCT_K

SEED = 20261224
STRATA = {"small": (3, 10), "medium": (11, 40), "large": (41, 100)}
COUNTS = {"train": (2, 2, 2), "test": (9, 8, 8)}
PRICE = math.sqrt(10.0)
RANGES = {"inspect_factor": (1 / PRICE, PRICE), "failure_factor": (1 / PRICE, PRICE), "campaign_factor": (1 / PRICE, PRICE),
          "speed": (0.6, 1.6), "detection": (0.6, 1.4)}


def _log(u, low, high):
    return float(f"{low * (high / low) ** u:.4g}")


def draw(seed: int = SEED) -> list[System]:
    rng = np.random.default_rng(seed)
    out = []
    for group, counts in COUNTS.items():
        for family in ("struct_uc", "owf"):
            cube = qmc.LatinHypercube(len(RANGES), seed=rng).random(sum(counts))
            row = 0
            for (stratum, (low, high)), count in zip(STRATA.items(), counts):
                for _ in range(count):
                    u, v = rng.random(2)
                    if family == "owf":                # turbines; the bounds hold for the components
                        a, b = math.ceil(max(low, 4) / 2), high // 2
                        n, k = 2 * min(b, int(a * ((b + 1) / a) ** u)), 0
                    else:
                        n = min(high, int(low * ((high + 1) / low) ** u))
                        most = max(1 + (n >= 5), math.ceil(0.06 * n))
                        k = n - 1 - int(v * most)
                    values = {name: _log(x, *RANGES[name]) for name, x in zip(RANGES, cube[row])}
                    out.append(System(f"pop_{group}_{family}_{row:02d}", family, n, k, bool(row % 2), group=group,
                                      stratum=stratum, **values))
                    row += 1
    return out


def benchmark() -> list[System]:
    """The uncorrelated k-out-of-n settings of the benchmark as members of the population."""
    out = []
    for campaign in (False, True):
        for n, k in STRUCT_K.items():
            name = f"struct_uc_{n}" + ("_cc" if campaign else "")
            stratum = next(s for s, (low, high) in STRATA.items() if low <= n <= high)
            out.append(System(name, "struct_uc", n, k, campaign, group="benchmark", stratum=stratum))
    return out
