"""Statistics of the reported numbers: intervals, comparison with learned policies, tests between variants.

Costs are discounted costs per episode; lower is better.

Rules
    ``estimate`` gives the mean cost of one rule with a 95% percentile interval from 10,000 resamples of the
    episodes. All rules of a setting are evaluated on the same test episodes, so every comparison between them
    resamples whole episodes: ``ratio`` (cost relative to another rule), ``median_over_runs`` (median over the
    search runs of a setting, each run represented by its reported rule) and ``evoim.checks.paired_bootstrap``
    (difference of two rules). The interval of the median describes the uncertainty from the test episodes with
    the search runs as they are; the spread between the runs is reported separately.

Learned policies of IMP-MARL
    The episodes are not published, but the logs hold the mean and the standard deviation over 10,000 test
    episodes for every checkpoint (``scripts/impmarl/learned_runs.py``). The standard error of every published
    mean is therefore known and does not have to be borrowed from other policies. The values are
    chosen as follows: the best checkpoint of every training seed, the median over the ten seeds per method, and then the
    method with the lowest median. The checkpoint and the method are chosen on the published test episodes
    themselves, whereas a rule is chosen on other episodes than the ones it is reported on. The convention
    therefore favors the learned policies. The interval of a median comes from the normal distributions of the
    ten means. The episodes differ from ours, so the comparison is not paired.

Learned policies of IMP-act
    The benchmark publishes one value per method, the best over ten seeds and one hundred checkpoints, with a 95%
    interval. A median over seeds is not available. The outcome class then compares the median of our search
    runs with the best training seed of the best method, which is stricter than the comparison for IMP-MARL.

Outcome classes are those of ``evoim.checks.outcome_class``.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache

import numba as nb
import numpy as np
from scipy.stats import wilcoxon as _wilcoxon

from evoim.checks import RESAMPLES, outcome_class
from evoim.settings import REFERENCE

LEVEL = 0.95
Z = 1.959963984540054                     # two-sided 95% point of the normal distribution
CLASSES = ("better", "equal", "within 5%", "worse")


# ------------------------------------------------------------------------------------------ resampling
@dataclass(frozen=True)
class Estimate:
    """A mean, or a statistic of means, with its standard error and its 95% interval."""

    value: float
    se: float
    low: float
    high: float
    episodes: int = 0

    @property
    def interval(self) -> tuple[float, float]:
        return self.low, self.high

    def scaled(self, factor: float) -> "Estimate":
        return Estimate(self.value * factor, self.se * factor, self.low * factor, self.high * factor, self.episodes)


@nb.njit(cache=True)
def _resampled_means(x, resamples, rng):
    """Means of the columns of ``x`` (episodes, rules) over resampled rows; the same rows for all rules."""
    episodes, rules = x.shape
    out = np.zeros((resamples, rules))
    for b in range(resamples):
        for _ in range(episodes):
            e = int(rng.random() * episodes)
            for r in range(rules):
                out[b, r] += x[e, r]
    return out / episodes


def _table(costs) -> np.ndarray:
    """Costs of several rules on common episodes as an array (episodes, rules)."""
    costs = [np.asarray(c, dtype=float) for c in costs]
    if any(c.ndim != 1 or c.size != costs[0].size for c in costs) or costs[0].size < 2:
        raise ValueError("the rules need the costs of the same episodes, at least two")
    return np.ascontiguousarray(np.stack(costs, axis=1))


def _bootstrap(costs, statistic, resamples: int, seed: int) -> Estimate:
    """``statistic`` maps means (..., rules) to values (...)."""
    x = _table(costs)
    draws = statistic(_resampled_means(x, resamples, np.random.default_rng(seed)))
    low, high = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return Estimate(float(statistic(x.mean(axis=0))), float(draws.std(ddof=1)), float(low), float(high), len(x))


def estimate(cost, resamples: int = RESAMPLES, seed: int = 0) -> Estimate:
    """Mean cost of one rule. The standard error is that of the mean, not the one of the resamples."""
    cost = np.asarray(cost, dtype=float)
    result = _bootstrap([cost], lambda m: m[..., 0], resamples, seed)
    return Estimate(result.value, float(cost.std(ddof=1) / math.sqrt(cost.size)), result.low, result.high, cost.size)


def ratio(cost, reference, resamples: int = RESAMPLES, seed: int = 0) -> Estimate:
    """Mean cost divided by the mean cost of another rule on the same episodes (normalized cost)."""
    return _bootstrap([cost, reference], lambda m: m[..., 0] / m[..., 1], resamples, seed)


def median_over_runs(costs, reference=None, resamples: int = RESAMPLES, seed: int = 0) -> Estimate:
    """Median over search runs of the mean cost, divided by the cost of ``reference`` when it is given."""
    if reference is None:
        return _bootstrap(costs, lambda m: np.median(m, axis=-1), resamples, seed)
    return _bootstrap([*costs, reference], lambda m: np.median(m[..., :-1], axis=-1) / m[..., -1], resamples, seed)


# ------------------------------------------------------------------------------------------ published values
def published(cost: float, se: float, episodes: int = 10_000) -> Estimate:
    """A published mean with its standard error and the interval of the normal distribution."""
    return Estimate(cost, se, cost - Z * se, cost + Z * se, episodes)


def median_of_published(costs, ses, episodes: int = 10_000, resamples: int = RESAMPLES, seed: int = 0) -> Estimate:
    """Median of independent published means; the interval comes from draws of the means."""
    costs, ses = np.asarray(costs, dtype=float), np.asarray(ses, dtype=float)
    noise = np.random.default_rng(seed).standard_normal((resamples, costs.size))
    draws = np.median(costs + ses * noise, axis=1)
    low, high = np.quantile(draws, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])
    return Estimate(float(np.median(costs)), float(draws.std(ddof=1)), float(low), float(high), episodes)


@dataclass(frozen=True)
class LearnedPolicies:
    """Published learned policies of one setting."""

    methods: dict                          # method -> value of the convention, see the module text
    best_method: str
    reference: Estimate                    # value that enters the outcome class
    best_seed: Estimate                    # lowest cost of any training run
    best_seed_method: str
    runs: int                              # published training runs behind the values
    convention: str                        # "median over seeds" or "best seed"


@lru_cache(maxsize=None)
def _rows(name: str) -> tuple:
    path = REFERENCE / name
    if not path.exists():
        return ()
    with path.open(newline="") as handle:
        return tuple(csv.DictReader(handle))


@lru_cache(maxsize=None)
def learned_policies(setting: str) -> LearnedPolicies | None:
    """Published learned policies of a setting, or None when there are none."""
    runs = [r for r in _rows("impmarl_learned_runs.csv") if r["setting"] == setting]
    if runs:
        methods = {}
        for method in sorted({r["method"] for r in runs}):
            mine = [r for r in runs if r["method"] == method]
            methods[method] = median_of_published([float(r["cost"]) for r in mine], [float(r["se"]) for r in mine])
        best = min(methods, key=lambda m: methods[m].value)
        top = min(runs, key=lambda r: float(r["cost"]))
        return LearnedPolicies(methods, best, methods[best], published(float(top["cost"]), float(top["se"])),
                               top["method"], len(runs), "median over seeds")
    rows = [r for r in _rows("road_marl_table.csv") if r["setting"] == setting and r["method"] != "H_PS"]
    if not rows:
        return None
    methods = {}
    for r in rows:
        low, high = float(r["cost_ci_low"]), float(r["cost_ci_high"])
        methods[r["method"]] = Estimate(float(r["cost"]), (high - low) / (2 * Z), low, high, 10_000)
    best = min(methods, key=lambda m: methods[m].value)
    trained = len(methods) - ("VDN_BA" in methods)        # VDN_BA is VDN with another selection at execution time
    return LearnedPolicies(methods, best, methods[best], methods[best], best, 10 * trained, "best seed")


# ------------------------------------------------------------------------------------------ classes and tests
def classify(rule: Estimate, reference: Estimate) -> str:
    """Outcome class of a rule against a reference value."""
    return outcome_class(rule.value, rule.interval, reference.value, reference.interval)


def count_classes(classes) -> dict[str, int]:
    classes = list(classes)
    return {name: classes.count(name) for name in CLASSES}


def holm(p_values) -> list[float]:
    """Adjusted p-values of the step-down procedure of Holm."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate(p[order] * (p.size - np.arange(p.size)))
    out = np.empty(p.size)
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()


def signed_rank(x, y) -> dict:
    """Two-sided Wilcoxon signed-rank test of paired values. Pairs without a difference are ranked and then
    dropped (method of Pratt). With no difference at all the p-value is 1."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("the test needs paired values")
    if np.array_equal(x, y):
        return {"pairs": x.size, "statistic": 0.0, "p": 1.0}
    result = _wilcoxon(x, y, zero_method="pratt", alternative="two-sided", method="auto")
    return {"pairs": int(x.size), "statistic": float(result.statistic), "p": float(result.pvalue)}


def compare_variants(values: dict, base: str) -> dict[str, dict]:
    """Every variant against ``base`` with Holm correction.

    ``values[variant]`` maps a pair (setting, seed) to a normalized cost. A test uses the pairs that both
    variants have. The seed only pairs runs with the same random choices of the search; the runs of one setting
    share the setting, so the median ratio per setting is reported next to the p-value (``settings_lower``:
    settings in which the median cost of the variant is below the one of ``base``).
    """
    out = {}
    for name, costs in values.items():
        common = sorted(set(costs) & set(values[base]))
        if name == base or not common:
            continue
        x, y = (np.array([v[k] for k in common]) for v in (costs, values[base]))
        settings = sorted({s for s, _ in common})
        medians = [[np.median(v[[k[0] == s for k in common]]) for s in settings] for v in (x, y)]
        out[name] = {**signed_rank(x, y), "median_ratio": float(np.median(x / y)), "settings": len(settings),
                     "settings_lower": int(np.sum(np.array(medians[0]) < np.array(medians[1])))}
    for row, p in zip(out.values(), holm([row["p"] for row in out.values()])):
        row["p_holm"] = p
    return out
