"""Statistics of the reported numbers."""
import csv
import math

import numpy as np
import pytest
from scipy.stats import wilcoxon

from evoim import stats
from evoim.checks import bootstrap_interval, paired_bootstrap
from evoim.settings import IMP_MARL, REFERENCE, SETTINGS


def test_estimate_agrees_with_theory_and_with_the_earlier_bootstrap():
    x = np.random.default_rng(1).gamma(2.0, 10.0, 4000)
    e = stats.estimate(x)
    assert e.value == pytest.approx(x.mean()) and e.se == pytest.approx(x.std(ddof=1) / math.sqrt(4000))
    assert e.low == pytest.approx(x.mean() - 1.96 * e.se, abs=0.1 * e.se)
    assert np.allclose(e.interval, bootstrap_interval(x), atol=0.1 * e.se)
    assert stats.estimate(x) == e                                               # fixed random numbers


def test_interval_of_the_mean_has_its_nominal_coverage():
    rng, hits = np.random.default_rng(2), 0
    for _ in range(400):
        e = stats.estimate(rng.exponential(5.0, 400), resamples=400)
        hits += e.low <= 5.0 <= e.high
    assert 0.91 <= hits / 400 <= 0.98


def test_ratio_uses_the_pairing():
    rng = np.random.default_rng(3)
    reference = rng.gamma(2.0, 10.0, 5000)
    cost = 0.9 * reference + rng.normal(0.0, 0.5, 5000)
    r = stats.ratio(cost, reference)
    assert r.value == pytest.approx(cost.mean() / reference.mean())
    assert r.high - r.low < 0.01 < stats.estimate(cost).high / reference.mean() - r.value
    p = paired_bootstrap(cost, reference)
    assert (r.low - 1) * reference.mean() == pytest.approx(p["low"], abs=0.1)


def test_median_over_runs_for_odd_and_even_numbers_of_runs():
    x = np.random.default_rng(4).normal(10.0, 1.0, 3000)
    runs = [x, x + 1.0, x + 5.0]
    assert stats.median_over_runs(runs).value == pytest.approx(x.mean() + 1.0)
    assert stats.median_over_runs(runs + [x + 2.0]).value == pytest.approx(x.mean() + 1.5)
    assert stats.median_over_runs(runs, reference=x + 1.0).value == pytest.approx(1.0)
    with pytest.raises(ValueError, match="same episodes"):
        stats.median_over_runs([x, x[:-1]])


def test_median_of_published_values():
    exact = stats.median_of_published([3.0, 1.0, 2.0, 10.0], [0.0] * 4)
    assert (exact.value, exact.low, exact.high) == (2.5, 2.5, 2.5)
    one = stats.median_of_published([5.0], [0.1])
    assert one.low == pytest.approx(5.0 - 1.96 * 0.1, abs=0.01) and one.se == pytest.approx(0.1, rel=0.05)


def test_learned_policies_equal_the_reference_tables():
    with (REFERENCE / "impmarl_reference.csv").open(newline="") as f:
        table = {row[""]: row for row in csv.DictReader(f)}
    for name in IMP_MARL:
        learned, row = stats.learned_policies(name), table[name]
        assert learned.best_method == row["best_method"] and learned.runs == int(row["n_runs"])
        assert learned.reference.value == pytest.approx(float(row["marl_median"]), rel=1e-12)
        assert learned.best_seed.value == pytest.approx(float(row["marl_best_seed"]), rel=1e-12)
        assert learned.reference.low <= learned.reference.value <= learned.reference.high
    for name in (n for n, s in SETTINGS.items() if s.family == "road"):
        learned = stats.learned_policies(name)
        assert learned.convention == "best seed" and learned.runs == 40
        assert learned.reference.value == min(m.value for m in learned.methods.values())
    assert stats.learned_policies("owf_5_per_level") is None


def test_published_standard_deviation_is_zero_for_policies_that_never_act():
    """Without inspections nothing is random, so runs that collapsed to "no action" have the spread 0."""
    with (REFERENCE / "impmarl_learned_runs.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["setting"] == "owf_25" and abs(float(r["cost"]) - 2892.5311163) < 1e-6]
    assert len(rows) >= 10 and all(float(r["sd"]) < 1e-9 for r in rows)


@pytest.mark.parametrize("cost, width, expected", [(97.0, 0.1, "better"), (99.0, 0.1, "equal"), (97.0, 4.0, "equal"),
                                                   (104.0, 0.1, "within 5%"), (106.0, 0.1, "worse")])
def test_classes(cost, width, expected):
    reference = stats.Estimate(100.0, 0.05, 99.9, 100.1)
    assert stats.classify(stats.Estimate(cost, 0.0, cost - width, cost + width), reference) == expected


def test_holm_and_signed_rank():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.9, 0.8]) == [1.0, 1.0]
    rng = np.random.default_rng(5)
    x = rng.normal(1.0, 0.1, 30)
    y = x + rng.normal(0.05, 0.05, 30)
    assert stats.signed_rank(x, y)["p"] == pytest.approx(wilcoxon(x, y).pvalue)
    assert stats.signed_rank(x, x)["p"] == 1.0


def test_comparison_of_variants_uses_common_pairs():
    rng = np.random.default_rng(6)
    pairs = [(s, seed) for s in "abcdef" for seed in range(1, 6)]
    full = {p: 0.8 + rng.normal(0, 0.01) for p in pairs}
    worse = {p: v * 1.1 + rng.normal(0, 0.01) for p, v in full.items()}
    del worse["a", 1]
    same = {p: v + rng.normal(0, 0.01) for p, v in full.items()}
    result = stats.compare_variants({"full": full, "worse": worse, "same": same}, "full")
    assert set(result) == {"worse", "same"}
    assert result["worse"]["pairs"] == 29 and result["worse"]["p_holm"] < 1e-6
    assert result["worse"]["median_ratio"] == pytest.approx(1.1, abs=0.02) and result["worse"]["settings_lower"] == 0
    assert result["same"]["p_holm"] >= result["same"]["p"] > 0.01
