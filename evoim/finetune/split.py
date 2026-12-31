"""Split of the settings into training and held-out settings. It is made by setting, never by call."""
from __future__ import annotations

TRAIN = tuple(
    [f"struct_{c}_{n}{cc}" for c in ("uc", "c") for n in (3, 5, 10) for cc in ("", "_cc")]
    + [f"owf_{n}{suffix}" for n in (1, 2, 5) for suffix in ("", "_cc", "_per_level")]
    + ["ToyExample-v2", "ToyExample-v2-unconstrained"])

HELD_OUT = tuple(
    [f"struct_{c}_{n}{cc}" for c in ("uc", "c") for n in (50, 100) for cc in ("", "_cc")]
    + [f"owf_{n}{suffix}" for n in (25, 50) for suffix in ("", "_cc", "_per_level")]
    + ["Cologne-v1", "Cologne-v1-critical-budget", "Cologne-v1-moderate-budget", "Cologne-v1-unconstrained",
       "CologneBonnDusseldorf-v1", "CologneBonnDusseldorf-v1-unconstrained"])


def part(setting: str) -> str:
    """``train`` or ``held-out``. A setting that is not listed, and every population search, is held out."""
    return "train" if setting in TRAIN else "held-out"


def family(setting: str) -> str:
    if setting.startswith(("population", "pop_")):
        return "population"
    if setting.startswith("struct_uc"):
        return "k-out-of-n, independent"
    if setting.startswith("struct_c"):
        return "k-out-of-n, correlated"
    if setting.startswith("owf"):
        return "wind farm"
    return "road network"
