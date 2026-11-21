from itertools import pairwise

import numpy as np
import pytest

from sentinel_kws.labels import NUM_CLASSES, SILENCE_INDEX, UNKNOWN_INDEX
from sentinel_kws.streaming import (
    ActivationMeasurement,
    StreamConfig,
    TriggerPolicy,
    false_activations_per_hour,
    poisson_rate_interval,
    scored_seconds,
    window_offsets,
    window_times,
)

YES = 0


def posterior(index: int, confidence: float = 0.99) -> np.ndarray:
    """A softmax-shaped vector peaked on one class."""
    vector = np.full(NUM_CLASSES, (1.0 - confidence) / (NUM_CLASSES - 1), dtype=np.float64)
    vector[index] = confidence
    return vector


def feed(policy: TriggerPolicy, vectors, hop: float = 0.1, start: float = 0.0):
    return [
        detection
        for i, vector in enumerate(vectors)
        if (detection := policy.update(vector, start + i * hop)) is not None
    ]


# --- config validation --------------------------------------------------------


def test_config_rejects_hop_larger_than_window():
    with pytest.raises(ValueError, match="hop_seconds"):
        StreamConfig(window_seconds=1.0, hop_seconds=1.5)


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.01, 2.0])
def test_config_rejects_threshold_outside_unit_interval(threshold):
    with pytest.raises(ValueError, match="threshold"):
        StreamConfig(threshold=threshold)


@pytest.mark.parametrize("smoothing", [0, -1])
def test_config_rejects_smoothing_below_one(smoothing):
    with pytest.raises(ValueError, match="smoothing_windows"):
        StreamConfig(smoothing_windows=smoothing)


def test_config_rejects_other_nonsense():
    with pytest.raises(ValueError, match="sample_rate"):
        StreamConfig(sample_rate=0)
    with pytest.raises(ValueError, match="window_seconds"):
        StreamConfig(window_seconds=0.0)
    with pytest.raises(ValueError, match="cooldown_seconds"):
        StreamConfig(cooldown_seconds=-1.0)
    with pytest.raises(ValueError, match="muted class index"):
        StreamConfig(muted_indices=frozenset({NUM_CLASSES}))


def test_config_derives_sample_counts():
    config = StreamConfig(sample_rate=16000, window_seconds=1.0, hop_seconds=0.1)
    assert config.window_samples == 16000
    assert config.hop_samples == 1600


# --- warm-up ------------------------------------------------------------------


def test_nothing_fires_until_the_smoothing_buffer_is_full():
    """Partial averages overweight early windows and burst at stream start."""
    config = StreamConfig(smoothing_windows=5, cooldown_seconds=0.0)
    policy = TriggerPolicy(config)
    for i in range(4):
        assert policy.update(posterior(YES), i * 0.1) is None
        assert not policy.is_warm
    assert policy.update(posterior(YES), 0.4) is not None
    assert policy.is_warm


def test_warmup_is_required_again_after_reset():
    policy = TriggerPolicy(StreamConfig(smoothing_windows=3, cooldown_seconds=0.0))
    assert feed(policy, [posterior(YES)] * 3)
    policy.reset()
    assert not policy.is_warm
    assert policy.update(posterior(YES), 0.0) is None


# --- what may and may not fire ------------------------------------------------


def test_unknown_and_silence_never_fire():
    """A confident _unknown_ is a rejection, not an activation."""
    for index in (UNKNOWN_INDEX, SILENCE_INDEX):
        policy = TriggerPolicy(StreamConfig(cooldown_seconds=0.0))
        assert feed(policy, [posterior(index, 1.0)] * 30) == []


def test_muting_every_class_fires_nothing():
    """With no candidate left, the empty case must not fall through to index 0."""
    config = StreamConfig(
        cooldown_seconds=0.0, muted_indices=frozenset(range(NUM_CLASSES))
    )
    policy = TriggerPolicy(config)
    assert feed(policy, [posterior(YES, 1.0)] * 30) == []


def test_a_confident_command_fires_with_its_label_and_score():
    policy = TriggerPolicy(StreamConfig(smoothing_windows=3))
    detections = feed(policy, [posterior(YES)] * 3)
    assert len(detections) == 1
    assert detections[0].index == YES
    assert detections[0].label == "yes"
    assert detections[0].score == pytest.approx(0.99, abs=1e-6)
    assert detections[0].timestamp == pytest.approx(0.2)
    assert detections[0].to_dict()["label"] == "yes"


def test_below_threshold_does_not_fire():
    policy = TriggerPolicy(StreamConfig(smoothing_windows=3, threshold=0.85))
    assert feed(policy, [posterior(YES, 0.8)] * 30) == []


def test_smoothing_suppresses_one_isolated_confident_window():
    """One confident window inside unknown audio must not fire."""
    policy = TriggerPolicy(StreamConfig(smoothing_windows=5, cooldown_seconds=0.0))
    stream = [posterior(UNKNOWN_INDEX)] * 10
    stream[5] = posterior(YES, 1.0)
    assert feed(policy, stream) == []


def test_a_held_word_fires_a_handful_of_times_spaced_by_the_cooldown():
    """Without a refractory period one word fires on every overlapping window."""
    config = StreamConfig(smoothing_windows=5, hop_seconds=0.1, cooldown_seconds=1.0)
    policy = TriggerPolicy(config)
    detections = feed(policy, [posterior(YES)] * 30, hop=config.hop_seconds)
    assert 1 <= len(detections) <= 5
    gaps = [b.timestamp - a.timestamp for a, b in pairwise(detections)]
    assert all(gap >= config.cooldown_seconds - 1e-9 for gap in gaps)


def test_zero_cooldown_is_the_pathological_case_the_cooldown_prevents():
    config = StreamConfig(smoothing_windows=5, cooldown_seconds=0.0)
    without = feed(TriggerPolicy(config), [posterior(YES)] * 30)
    with_cooldown = feed(
        TriggerPolicy(StreamConfig(smoothing_windows=5, cooldown_seconds=1.0)),
        [posterior(YES)] * 30,
    )
    assert len(without) == 26
    assert len(with_cooldown) < len(without) / 5


# --- input validation ---------------------------------------------------------


def test_logits_are_rejected_with_a_message_naming_softmax():
    policy = TriggerPolicy()
    logits = np.array([4.0, -1.0] + [0.0] * (NUM_CLASSES - 2))
    with pytest.raises(ValueError, match="softmax"):
        policy.update(logits, 0.0)


def test_negative_values_are_rejected_even_when_they_sum_to_one():
    policy = TriggerPolicy()
    vector = np.zeros(NUM_CLASSES)
    vector[0] = 2.0
    vector[1] = -1.0
    with pytest.raises(ValueError, match="softmax"):
        policy.update(vector, 0.0)


@pytest.mark.parametrize("size", [NUM_CLASSES - 1, NUM_CLASSES + 1, 0])
def test_wrong_length_posteriors_are_rejected(size):
    policy = TriggerPolicy()
    vector = np.full(size, 1.0 / size) if size else np.zeros(0)
    with pytest.raises(ValueError, match=f"expected {NUM_CLASSES} posteriors"):
        policy.update(vector, 0.0)


def test_two_dimensional_input_is_rejected():
    policy = TriggerPolicy()
    with pytest.raises(ValueError, match="1-D"):
        policy.update(posterior(YES)[None, :], 0.0)


def test_non_finite_posteriors_are_rejected():
    policy = TriggerPolicy()
    vector = posterior(YES)
    vector[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        policy.update(vector, 0.0)


def test_timestamps_must_be_non_decreasing():
    policy = TriggerPolicy()
    policy.update(posterior(YES), 1.0)
    policy.update(posterior(YES), 1.0)  # equal is fine
    with pytest.raises(ValueError, match="non-decreasing"):
        policy.update(posterior(YES), 0.9)


def test_non_finite_timestamp_is_rejected():
    policy = TriggerPolicy()
    with pytest.raises(ValueError, match="finite"):
        policy.update(posterior(YES), float("nan"))


def test_window_indices_are_rejected_as_timestamps():
    """Indices are non-decreasing too, and silently rescale the cooldown.

    Passing them makes cooldown_seconds=1.0 mean one window rather than one
    second, so a run of confident windows yields roughly ten times the
    detections with no error raised anywhere.
    """
    config = StreamConfig(smoothing_windows=5, hop_seconds=0.1, cooldown_seconds=1.0)
    policy = TriggerPolicy(config)
    with pytest.raises(ValueError, match="seconds, not window indices"):
        feed(policy, [posterior(YES)] * 30, hop=1.0)


def test_a_dropped_buffer_sized_gap_is_tolerated():
    """A live daemon drops buffers; the bound catches units, not hiccups."""
    config = StreamConfig(smoothing_windows=3, hop_seconds=0.1, cooldown_seconds=0.0)
    policy = TriggerPolicy(config)
    assert policy.update(posterior(YES), 0.0) is None
    assert policy.update(posterior(YES), 0.1) is None
    # Five hops missing, as if the callback lost half a second of audio.
    detection = policy.update(posterior(YES), 0.7)
    assert detection is not None
    assert detection.timestamp == pytest.approx(0.7)


# --- reset --------------------------------------------------------------------


def test_reset_clears_history_cooldown_and_the_timestamp_guard():
    config = StreamConfig(smoothing_windows=3, cooldown_seconds=1.0)
    policy = TriggerPolicy(config)
    first = feed(policy, [posterior(YES)] * 3)
    assert len(first) == 1

    policy.reset()
    # A rewound clock is accepted again, the buffer is empty, and the cooldown
    # from the previous recording does not suppress the next one's first word.
    detections = feed(policy, [posterior(YES)] * 3, start=0.0)
    assert len(detections) == 1
    assert detections[0].timestamp == pytest.approx(0.2)


# --- windowing ----------------------------------------------------------------


def test_window_offsets_cover_a_clip_with_only_full_windows():
    config = StreamConfig(sample_rate=16000, window_seconds=1.0, hop_seconds=0.1)
    offsets = window_offsets(16000 * 2, config)
    assert offsets[0] == 0
    assert offsets[1] == 1600
    assert offsets[-1] + config.window_samples <= 32000
    assert len(offsets) == 11


def test_clip_shorter_than_a_window_yields_nothing():
    config = StreamConfig()
    assert window_offsets(8000, config) == ()
    assert window_times(8000, config) == ()


def test_window_offsets_validates_length():
    with pytest.raises(ValueError, match="num_samples"):
        window_offsets(-1, StreamConfig())


def test_window_times_are_window_ends_in_seconds():
    config = StreamConfig(sample_rate=16000, window_seconds=1.0, hop_seconds=0.5)
    times = window_times(16000 * 3, config)
    assert times == pytest.approx((1.0, 1.5, 2.0, 2.5, 3.0))


def test_replaying_a_clip_uses_the_same_hop_the_daemon_uses():
    config = StreamConfig(sample_rate=16000, window_seconds=1.0, hop_seconds=0.1)
    offsets = window_offsets(16000 * 10, config)
    gaps = {b - a for a, b in pairwise(offsets)}
    assert gaps == {config.hop_samples}


# --- rate and interval --------------------------------------------------------


def test_rate_per_hour():
    assert false_activations_per_hour(6, 3600.0) == pytest.approx(6.0)
    assert false_activations_per_hour(3, 1800.0) == pytest.approx(6.0)
    assert false_activations_per_hour(0, 7200.0) == 0.0


def test_rate_requires_a_positive_duration_and_non_negative_count():
    with pytest.raises(ValueError, match="duration_seconds"):
        false_activations_per_hour(1, 0.0)
    with pytest.raises(ValueError, match="count"):
        false_activations_per_hour(-1, 10.0)


def test_interval_brackets_the_rate():
    low, high = poisson_rate_interval(9, 3600.0)
    rate = false_activations_per_hour(9, 3600.0)
    assert low < rate < high
    # sqrt interval: 9 +/- 1.96*3 events in one hour
    assert low == pytest.approx(9 - 1.959964 * 3, abs=1e-3)
    assert high == pytest.approx(9 + 1.959964 * 3, abs=1e-3)


def test_interval_never_goes_negative():
    low, _ = poisson_rate_interval(1, 3600.0)
    assert low == 0.0


def test_zero_count_falls_back_to_the_rule_of_three():
    """A zero count from a finite recording is a bound, not a measured zero."""
    low, high = poisson_rate_interval(0, 3600.0)
    assert low == 0.0
    assert high == pytest.approx(3.0, abs=0.01)
    assert poisson_rate_interval(0, 7200.0)[1] == pytest.approx(1.5, abs=0.01)


def test_a_longer_measurement_tightens_the_interval():
    """Same rate, more hours: the interval must narrow."""
    short = poisson_rate_interval(4, 3600.0)
    long = poisson_rate_interval(16, 4 * 3600.0)
    assert false_activations_per_hour(4, 3600.0) == pytest.approx(
        false_activations_per_hour(16, 4 * 3600.0)
    )
    assert (long[1] - long[0]) < (short[1] - short[0])

    # And with no events at all, a longer recording buys a lower bound.
    assert poisson_rate_interval(0, 10 * 3600.0)[1] < poisson_rate_interval(0, 3600.0)[1]


def test_interval_validates_its_arguments():
    with pytest.raises(ValueError, match="count"):
        poisson_rate_interval(-1, 3600.0)
    with pytest.raises(ValueError, match="duration_seconds"):
        poisson_rate_interval(1, 0.0)
    with pytest.raises(ValueError, match="confidence"):
        poisson_rate_interval(1, 3600.0, confidence=1.0)


def test_measurement_carries_its_duration_into_the_results_record():
    """A rate cannot be serialised without the duration that produced it."""
    record = ActivationMeasurement(
        source="podcast_speech_2h", count=5, duration_seconds=7200.0
    )
    payload = record.to_dict()
    assert payload["duration_hours"] == pytest.approx(2.0)
    assert payload["rate_per_hour"] == pytest.approx(2.5)
    assert payload["source"] == "podcast_speech_2h"
    assert payload["is_upper_bound_only"] is False
    low, high = payload["interval_per_hour"]
    assert low < payload["rate_per_hour"] < high


def test_measurement_marks_a_zero_count_as_an_upper_bound():
    record = ActivationMeasurement(
        source="room_tone_8h", count=0, duration_seconds=8 * 3600.0
    )
    payload = record.to_dict()
    assert payload["rate_per_hour"] == 0.0
    assert payload["is_upper_bound_only"] is True
    assert payload["interval_per_hour"][1] == pytest.approx(3.0 / 8.0, abs=0.01)


# --- scored_seconds: the denominator of a false-activation rate -----------------


def test_scored_seconds_excludes_the_warm_up_at_the_shipped_settings():
    """10 s of audio: 91 windows, the first four make no decision, 87 hops of 0.1 s."""
    config = StreamConfig()
    assert scored_seconds(10 * config.sample_rate, config) == pytest.approx(8.7)


def test_scored_seconds_counts_exactly_the_decisions_the_policy_makes():
    """Cross-checked against the policy itself, not against the formula restated."""
    config = StreamConfig(smoothing_windows=3, hop_seconds=0.25)
    samples = int(7.3 * config.sample_rate)
    policy = TriggerPolicy(config)
    warm = 0
    for t in window_times(samples, config):
        policy.update(posterior(SILENCE_INDEX), t)
        warm += policy.is_warm
    assert scored_seconds(samples, config) == pytest.approx(warm * config.hop_seconds)


@pytest.mark.parametrize("seconds", [0.0, 0.5, 1.0, 1.3])
def test_a_recording_too_short_to_warm_the_policy_scores_nothing(seconds):
    config = StreamConfig()
    assert scored_seconds(int(seconds * config.sample_rate), config) == 0.0


# --- aggregators: mean (shipped), max, vote -------------------------------------

NO = 1


def _naive_mean_trigger(vectors, config: StreamConfig, hop: float = 0.1):
    """The shipped trigger, re-derived with no shared code: the bit-for-bit anchor."""
    fired, last = [], None
    for i, _ in enumerate(vectors):
        if i + 1 < config.smoothing_windows:
            continue
        mean = np.mean(np.stack(vectors[i + 1 - config.smoothing_windows : i + 1]), axis=0)
        candidates = [c for c in range(NUM_CLASSES) if c not in config.muted_indices]
        best = max(candidates, key=lambda c: mean[c])
        t = i * hop
        if mean[best] < config.threshold:
            continue
        if last is not None and t - last < config.cooldown_seconds:
            continue
        last = t
        fired.append((best, float(mean[best]), t))
    return fired


@pytest.mark.parametrize("seed", range(10))
def test_the_default_policy_is_the_shipped_mean_trigger_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 4.0, size=(300, NUM_CLASSES))
    vectors = list(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))
    config = StreamConfig(threshold=0.6)
    got = [(d.index, d.score, d.timestamp) for d in feed(TriggerPolicy(config), vectors)]
    assert got == _naive_mean_trigger(vectors, config)
    assert config.aggregator == "mean" and config.votes == 0


def test_a_config_rejects_an_unknown_aggregator():
    with pytest.raises(ValueError, match="aggregator"):
        StreamConfig(aggregator="median")


@pytest.mark.parametrize("votes", [0, 4])
def test_the_vote_aggregator_needs_votes_within_the_buffer(votes):
    with pytest.raises(ValueError, match="votes"):
        StreamConfig(aggregator="vote", smoothing_windows=3, votes=votes)


@pytest.mark.parametrize("aggregator", ["mean", "max"])
def test_votes_on_an_aggregator_that_ignores_them_is_rejected(aggregator):
    with pytest.raises(ValueError, match="votes"):
        StreamConfig(aggregator=aggregator, votes=2)


def test_max_fires_on_one_peak_that_the_mean_dilutes():
    quiet, peak = posterior(YES, 0.2), posterior(YES, 0.97)
    window = [quiet, quiet, peak, quiet, quiet]
    mean = StreamConfig(smoothing_windows=5, threshold=0.85)
    peaked = StreamConfig(smoothing_windows=5, threshold=0.85, aggregator="max")
    assert feed(TriggerPolicy(mean), window) == []
    fired = feed(TriggerPolicy(peaked), window)
    assert [(d.index, round(d.score, 2)) for d in fired] == [(YES, 0.97)]


def test_max_still_waits_for_a_full_buffer():
    config = StreamConfig(smoothing_windows=3, threshold=0.85, aggregator="max")
    assert feed(TriggerPolicy(config), [posterior(YES)] * 2) == []


def test_max_never_fires_a_muted_class():
    config = StreamConfig(smoothing_windows=2, threshold=0.5, aggregator="max")
    assert feed(TriggerPolicy(config), [posterior(UNKNOWN_INDEX)] * 4) == []


def _vote(n, k, threshold=0.85):
    return StreamConfig(smoothing_windows=n, threshold=threshold, aggregator="vote", votes=k)


def test_a_vote_needs_k_windows_clearing_the_threshold_on_one_class():
    loud, quiet = posterior(YES, 0.95), posterior(YES, 0.3)
    assert feed(TriggerPolicy(_vote(3, 2)), [loud, quiet, quiet]) == []
    fired = feed(TriggerPolicy(_vote(3, 2)), [loud, quiet, loud])
    assert len(fired) == 1 and fired[0].index == YES
    assert fired[0].score == pytest.approx(0.95)


def test_votes_for_different_classes_do_not_add_up():
    config = _vote(3, 2)
    assert feed(TriggerPolicy(config), [posterior(YES), posterior(NO), posterior(2)]) == []


def test_a_tie_on_votes_goes_to_the_higher_mean_score():
    fired = feed(
        TriggerPolicy(_vote(4, 2)),
        [posterior(YES, 0.9), posterior(NO, 0.99), posterior(YES, 0.9), posterior(NO, 0.99)],
    )
    assert [d.index for d in fired] == [NO]


def test_a_vote_score_is_at_least_the_threshold():
    rng = np.random.default_rng(3)
    logits = rng.normal(0.0, 4.0, size=(400, NUM_CLASSES))
    vectors = list(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))
    fired = feed(TriggerPolicy(_vote(5, 3, threshold=0.6)), vectors)
    assert fired and all(d.score >= 0.6 for d in fired)


@pytest.mark.parametrize("aggregator,votes", [("mean", 0), ("max", 0), ("vote", 2)])
def test_every_aggregator_honours_the_cooldown(aggregator, votes):
    config = StreamConfig(
        smoothing_windows=3, threshold=0.85, aggregator=aggregator, votes=votes
    )
    fired = feed(TriggerPolicy(config), [posterior(YES)] * 30)
    assert len(fired) >= 2
    assert all(b.timestamp - a.timestamp >= 1.0 for a, b in pairwise(fired))
