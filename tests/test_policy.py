import dataclasses

import numpy as np
import pytest

from sentinel_kws import policy, streaming
from sentinel_kws.labels import NUM_CLASSES
from sentinel_kws.replay import activations_by_policy, activations_by_threshold


def test_the_grid_is_the_eight_pre_registered_policies():
    assert [p.label for p in policy.GRID] == [
        "mean1", "mean2", "mean3", "mean5", "max3", "max5", "vote2of3", "vote3of5",
    ]


def test_the_current_policy_is_a_grid_point_and_the_default_stream():
    assert policy.CURRENT in policy.GRID
    base = streaming.StreamConfig()
    assert policy.CURRENT.apply(base) == base


def test_apply_changes_the_aggregation_and_never_the_threshold():
    base = streaming.StreamConfig(threshold=0.7, cooldown_seconds=2.0)
    applied = policy.by_label("vote3of5").apply(base)
    assert (applied.aggregator, applied.votes, applied.smoothing_windows) == ("vote", 3, 5)
    assert (applied.threshold, applied.cooldown_seconds) == (0.7, 2.0)


def test_a_policy_streamconfig_would_refuse_cannot_be_built():
    with pytest.raises(ValueError, match="votes"):
        policy.Policy("vote", 3, 4)


def test_a_policy_longer_than_the_instrument_is_refused():
    with pytest.raises(ValueError, match="instrument"):
        policy.within(policy.Policy("mean", 6), streaming.StreamConfig())
    for p in policy.GRID:
        policy.within(p, streaming.StreamConfig())


def test_an_unknown_label_is_an_error():
    with pytest.raises(ValueError, match="no policy"):
        policy.by_label("mean4")


def _random(seed, count=300):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 4.0, size=(count, NUM_CLASSES))
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return 1.0 + 0.1 * np.arange(count), exp / exp.sum(axis=1, keepdims=True)


def test_mean5_through_the_policy_sweep_is_the_threshold_sweep():
    """The parity the committed detail files are held to, at unit scale."""
    times, posteriors = _random(0)
    stream = streaming.StreamConfig()
    thresholds = (0.5, 0.85, 0.99)
    by_policy = activations_by_policy(times, posteriors, stream, policy.GRID, thresholds)
    expected = activations_by_threshold(times, posteriors, stream, thresholds)
    assert by_policy["mean5"] == expected


def test_every_policy_runs_at_every_threshold():
    times, posteriors = _random(1, 120)
    out = activations_by_policy(
        times, posteriors, streaming.StreamConfig(), policy.GRID, (0.5, 0.9)
    )
    assert set(out) == {p.label for p in policy.GRID}
    for per_threshold in out.values():
        assert set(per_threshold) == {0.5, 0.9}


def test_a_shorter_buffer_fires_no_later_than_its_first_warm_window():
    times, posteriors = _random(2)
    stream = streaming.StreamConfig(threshold=0.5)
    out = activations_by_policy(times, posteriors, stream, policy.GRID, (0.5,))
    for p in policy.GRID:
        first_warm = times[p.smoothing_windows - 1]
        assert all(d.timestamp >= first_warm for d in out[p.label][0.5]), p.label


def test_duplicate_policies_are_refused():
    times, posteriors = _random(3, 30)
    grid = (policy.CURRENT, dataclasses.replace(policy.CURRENT))
    with pytest.raises(ValueError, match="duplicate"):
        activations_by_policy(times, posteriors, streaming.StreamConfig(), grid, (0.5,))
