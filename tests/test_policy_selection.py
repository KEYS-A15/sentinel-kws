"""The pre-registered policy selection rule, on invented counts."""

from __future__ import annotations

import pytest

from sentinel_kws import policy, policy_selection
from sentinel_kws.policy_selection import point

SUBSETS = ("speech", "music", "noise")
REFERENCE = "mean5@0.85"


def _inputs(thresholds=("0.5", "0.85"), hits=100, count=10, seconds=1000.0):
    """Every point alike: `hits` per seed, `count` pooled firings per subset."""
    points = [point(p.label, t) for p in policy.GRID for t in thresholds]
    val = {name: [hits] * 3 for name in points}
    dev = {s: dict.fromkeys(points, count) for s in SUBSETS}
    secs = {s: {p.label: seconds for p in policy.GRID} for s in SUBSETS}
    return val, dev, secs


def _choose(val, dev, secs):
    return policy_selection.select(val, dev, secs, REFERENCE)


def test_the_reference_point_is_always_feasible():
    val, dev, secs = _inputs()
    for subset in SUBSETS:
        dev[subset] = dict.fromkeys(dev[subset], 11)
        dev[subset][REFERENCE] = 10
    feasible, chosen = _choose(val, dev, secs)
    assert feasible == [REFERENCE]
    assert chosen == REFERENCE


def test_one_subset_over_the_reference_makes_a_point_infeasible():
    val, dev, secs = _inputs()
    best = "max3@0.5"
    val[best] = [200] * 3
    dev["noise"][best] = 11
    feasible, chosen = _choose(val, dev, secs)
    assert best not in feasible and chosen != best


def test_rates_are_compared_over_each_policys_own_scored_seconds():
    val, dev, secs = _inputs()
    val["mean1@0.5"] = [200] * 3
    # One more firing than the reference, over proportionally more audio: equal rate.
    dev["speech"]["mean1@0.5"] = 11
    secs["speech"]["mean1"] = 1100.0
    assert _choose(val, dev, secs)[1] == "mean1@0.5"
    secs["speech"]["mean1"] = 1099.0
    assert _choose(val, dev, secs)[1] != "mean1@0.5"


def test_the_highest_summed_validation_hits_win():
    val, dev, secs = _inputs()
    val["vote2of3@0.5"] = [101, 101, 101]
    val["max5@0.5"] = [304, 0, 0]
    assert _choose(val, dev, secs)[1] == "max5@0.5"


@pytest.mark.parametrize(
    ("tied", "winner"),
    [
        (("mean1@0.5", "max5@0.85"), "max5@0.85"),  # highest threshold first
        (("max5@0.99", "vote3of5@0.99", "max3@0.99"), "max3@0.99"),  # then smallest n
        (("vote3of5@0.99", "max5@0.99", "mean5@0.99"), "mean5@0.99"),  # mean, max, vote
        (("vote2of3@0.99", "max3@0.99"), "max3@0.99"),
    ],
)
def test_ties_go_to_threshold_then_smoothing_then_family(tied, winner):
    val, dev, secs = _inputs(thresholds=("0.5", "0.85", "0.99"))
    for name in tied:
        val[name] = [150] * 3
    assert _choose(val, dev, secs)[1] == winner


def test_a_point_without_dev_counts_raises():
    val, dev, secs = _inputs()
    del dev["music"]["max3@0.5"]
    with pytest.raises(ValueError, match="different points"):
        _choose(val, dev, secs)
