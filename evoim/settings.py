"""Registry of the benchmark settings.

``make_env(name)`` builds the batched environment of a setting and ``get_setting(name)`` returns its description:
size, flags, episodes per stage, the expert heuristic with its published constants and the published reference
values. ``SETTINGS`` holds the published settings by name.

Names of IMP-MARL settings follow ``results/reference/impmarl_reference.csv``: ``struct_uc_10``,
``struct_c_50_cc``, ``owf_5_cc``. The suffix ``_per_level`` selects the wind farm variant in which an inspection
changes the failure probability of the inspected level only; it has no published values and is therefore not
listed in ``SETTINGS``, but ``get_setting`` and ``make_env`` accept it.

Other families
--------------
A family is added with a module ``evoim/envs/<family>_settings.py`` that calls ``register(Setting(...))`` once per
setting when it is imported. The modules listed in ``FAMILY_MODULES`` are imported at the end of this file if they
exist. A setting needs a ``factory`` ("module:function", called with ``options``) and an ``expert`` text; all other
fields have defaults.
"""
from __future__ import annotations

import csv
import importlib
import importlib.util
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "reference"
FAMILY_MODULES = ("evoim.envs.road_settings", "evoim.envs.bridge_settings", "evoim.envs.sewer_settings",
                  "evoim.envs.infralib_settings")


@dataclass(frozen=True)
class Episodes:
    """Episodes per stage of the evaluation cascade."""

    screen: int = 100          # stage 1, constants as proposed
    tune: int = 200            # stage 2, per evaluation of the tuner
    score: int = 2_000         # stage 3
    final: int = 10_000        # stage 4, test stream and official code


@dataclass(frozen=True)
class Setting:
    """Description of one setting. ``n`` counts the components that a rule controls."""

    name: str
    family: str
    n: int
    horizon: int
    discount: float
    factory: str                                       # "module:function" that returns the environment
    options: dict = field(default_factory=dict)
    k: int | None = None                               # components that must work, k-out-of-n systems
    units: int | None = None                           # number of turbines, wind farm
    correlated: bool = False
    campaign_cost: bool = False
    size_class: str = "small"
    episodes: Episodes = Episodes()
    expert_constants: dict = field(default_factory=dict)
    expert: str | None = None                          # program text; built from the constants when empty
    reference_name: str | None = None                  # row of the reference table, if values are published

    def make_env(self, **changes):
        """Build the environment; ``changes`` replaces or adds options."""
        module, function = self.factory.split(":")
        return getattr(importlib.import_module(module), function)(**{**self.options, **changes})

    @cached_property
    def heuristic(self) -> str:
        """Expert heuristic of the benchmark as a policy program with its published constants."""
        if self.expert is not None:
            return self.expert
        from evoim.prompts.initial import heuristic_program
        return heuristic_program(self.family, self.n, self.horizon, self.expert_constants)

    @property
    def no_action(self) -> str:
        """Baseline B0 as a policy program."""
        from evoim.prompts.initial import NO_ACTION
        return NO_ACTION

    @property
    def reference(self) -> dict:
        """Published costs: ``heuristic``, ``best_method``, ``marl_median``, ``marl_best_seed``; may be empty."""
        return dict(reference_table().get(self.reference_name, {}))


SETTINGS: dict[str, Setting] = {}


def register(setting: Setting) -> Setting:
    """Add a setting to the registry; a name can be used once."""
    if setting.name in SETTINGS:
        raise ValueError(f"the setting {setting.name!r} exists already")
    SETTINGS[setting.name] = setting
    return setting


def get_setting(name: str) -> Setting:
    """Description of a published setting or of a wind farm variant."""
    if name in SETTINGS:
        return SETTINGS[name]
    base = SETTINGS.get(name.removesuffix(PER_LEVEL))
    if base is not None and base.family == "owf":
        return replace(base, name=name, options={**base.options, "accounting": "per_level"}, reference_name=None)
    raise KeyError(f"unknown setting {name!r}")


def make_env(name: str, **options):
    """Batched environment of a setting."""
    return get_setting(name).make_env(**options)


@lru_cache(maxsize=None)
def reference_table() -> dict:
    """Published costs per IMP-MARL setting, read from ``results/reference/impmarl_reference.csv``."""
    path = REFERENCE / "impmarl_reference.csv"
    if not path.exists():
        return {}
    keep = ("heuristic", "best_method", "marl_median", "marl_best_seed")
    with path.open(newline="") as f:
        return {row[""]: {key: row[key] if key == "best_method" else float(row[key]) for key in keep}
                for row in csv.DictReader(f)}


# ------------------------------------------------------------------------------------------ IMP-MARL
PER_LEVEL = "_per_level"
STRUCT_K = {3: 2, 5: 4, 10: 9, 50: 48, 100: 95}
TURBINES = (1, 2, 5, 25, 50)

# Expert heuristic: (inspection interval, components per inspection step) found by the grid search of the
# benchmark authors (Zenodo record 8032339, folder heur_search).
EXPERT = {
    "struct_uc_3": (10, 2), "struct_uc_5": (10, 5), "struct_uc_10": (8, 10), "struct_uc_50": (5, 24),
    "struct_uc_100": (16, 100),
    "struct_uc_3_cc": (15, 3), "struct_uc_5_cc": (10, 5), "struct_uc_10_cc": (8, 10), "struct_uc_50_cc": (8, 47),
    "struct_uc_100_cc": (16, 100),
    "struct_c_3": (10, 3), "struct_c_5": (6, 3), "struct_c_10": (8, 10), "struct_c_50": (10, 50),
    "struct_c_100": (16, 86),
    "struct_c_3_cc": (16, 3), "struct_c_5_cc": (10, 5), "struct_c_10_cc": (8, 10), "struct_c_50_cc": (10, 50),
    "struct_c_100_cc": (16, 91),
    "owf_1": (5, 2), "owf_2": (5, 4), "owf_5": (5, 10), "owf_25": (5, 50), "owf_50": (5, 100),
    "owf_1_cc": (5, 2), "owf_2_cc": (5, 4), "owf_5_cc": (4, 10), "owf_25_cc": (1, 25), "owf_50_cc": (1, 52),
}


def _episodes(small: bool, correlated: bool) -> Episodes:
    if small:
        return Episodes(tune=1_000 if correlated else 200)
    return Episodes(tune=500 if correlated else 200, score=1_000)


def _register_imp_marl() -> None:
    for correlated in (False, True):
        for campaign in (False, True):
            for n, k in STRUCT_K.items():
                family = "struct_c" if correlated else "struct_uc"
                name = f"{family}_{n}" + ("_cc" if campaign else "")
                register(Setting(
                    name=name, family=family, n=n, k=k, horizon=30, discount=0.95, correlated=correlated,
                    campaign_cost=campaign, factory="evoim.envs.struct:StructEnv",
                    options={"n": n, "k": k, "correlated": correlated, "campaign_cost": campaign},
                    size_class="small" if n <= 10 else "large", episodes=_episodes(n <= 10, correlated),
                    expert_constants=dict(zip(("interval", "count"), EXPERT[name])), reference_name=name))
    for campaign in (False, True):
        for turbines in TURBINES:
            name = f"owf_{turbines}" + ("_cc" if campaign else "")
            register(Setting(
                name=name, family="owf", n=2 * turbines, units=turbines, horizon=20, discount=0.95,
                campaign_cost=campaign, factory="evoim.envs.owf:WindFarmEnv",
                options={"turbines": turbines, "campaign_cost": campaign},
                size_class="small" if turbines <= 5 else "large", episodes=_episodes(turbines <= 5, False),
                expert_constants=dict(zip(("interval", "count"), EXPERT[name])), reference_name=name))


_register_imp_marl()
IMP_MARL = tuple(SETTINGS)

for _module in FAMILY_MODULES:
    if importlib.util.find_spec(_module) is not None:
        importlib.import_module(_module)
