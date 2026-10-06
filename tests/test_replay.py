"""Replay tests: the offline path must call streaming.py's own functions, never a
parallel reimplementation of them -- that is the whole premise an offline
false-activation measurement depends on, per CLAUDE.md.
"""

from __future__ import annotations

import dataclasses
import time
from unittest.mock import patch

import numpy as np
import pytest

from sentinel_kws import streaming
from sentinel_kws.config import load_config
from sentinel_kws.labels import NUM_CLASSES
from sentinel_kws.replay import (
    activations_by_threshold,
    percentile_ms,
    replay_waveform,
    stream_config_from,
    window_posteriors,
)

YES = 0
SAMPLE_RATE = 16000


def _posterior(index: int, confidence: float = 0.99) -> np.ndarray:
    vector = np.full(NUM_CLASSES, (1.0 - confidence) / (NUM_CLASSES - 1), dtype=np.float64)
    vector[index] = confidence
    return vector


def _waveform(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.01 * rng.standard_normal(int(seconds * SAMPLE_RATE))).astype(np.float32)


class ConstantRuntime:
    """Returns the same posterior vector for every window; records how many came in."""

    def __init__(self, posteriors: np.ndarray) -> None:
        self.posteriors = posteriors
        self.calls = 0

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray:
        self.calls += 1
        return self.posteriors


class SlowRuntime:
    """Adds a known delay per window, giving the measured latency a floor to check."""

    def __init__(self, delay_seconds: float) -> None:
        self._delay = delay_seconds

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray:
        time.sleep(self._delay)
        return _posterior(YES, 0.5)  # below threshold: never fires, never complicates timing


@pytest.fixture(scope="module")
def features_config():
    return load_config().features


@pytest.fixture
def stream():
    return streaming.StreamConfig(
        sample_rate=SAMPLE_RATE,
        window_seconds=1.0,
        hop_seconds=0.5,
        smoothing_windows=2,
        threshold=0.85,
        cooldown_seconds=0.5,
    )


# --- stream_config_from -----------------------------------------------------------


def test_stream_config_from_reads_sample_rate_and_the_stream_section():
    config = load_config()
    built = stream_config_from(config)
    assert built.sample_rate == config.data.sample_rate
    assert built.window_seconds == config.stream.window_seconds
    assert built.hop_seconds == config.stream.hop_seconds
    assert built.smoothing_windows == config.stream.smoothing_windows
    assert built.threshold == config.stream.threshold
    assert built.cooldown_seconds == config.stream.cooldown_seconds


# --- replay calls streaming.py's own functions, not a parallel path --------------


def test_replay_calls_through_to_streamings_own_windowing(features_config, stream):
    """A spy on the module-level functions, not a reimplementation with the same
    name: proof that replay.py calls `streaming.window_offsets`/`window_times` by
    module attribute, the same way a daemon built against this module would.
    `window_times` itself calls `window_offsets`, so the latter is seen twice."""
    waveform = _waveform(3.0)
    runtime = ConstantRuntime(_posterior(YES, 0.5))

    with (
        patch.object(
            streaming, "window_offsets", wraps=streaming.window_offsets
        ) as offsets_spy,
        patch.object(streaming, "window_times", wraps=streaming.window_times) as times_spy,
    ):
        replay_waveform(waveform, SAMPLE_RATE, features_config, stream, runtime)

    offsets_spy.assert_called_with(waveform.size, stream)
    times_spy.assert_called_once_with(waveform.size, stream)


def test_replay_feeds_every_scheduled_window_to_the_runtime(features_config, stream):
    waveform = _waveform(3.0)
    runtime = ConstantRuntime(_posterior(YES, 0.99))
    expected = len(streaming.window_offsets(waveform.size, stream))

    result = replay_waveform(waveform, SAMPLE_RATE, features_config, stream, runtime)

    assert runtime.calls == expected
    assert result.window_count == expected


def test_replay_matches_feeding_the_same_posteriors_straight_into_trigger_policy(
    features_config, stream
):
    """replay_waveform must call TriggerPolicy.update, not reproduce its decision."""
    waveform = _waveform(3.0)
    posteriors = _posterior(YES, 0.99)
    runtime = ConstantRuntime(posteriors)

    result = replay_waveform(waveform, SAMPLE_RATE, features_config, stream, runtime)

    times = streaming.window_times(waveform.size, stream)
    policy = streaming.TriggerPolicy(stream)
    expected = [d for t in times if (d := policy.update(posteriors, t)) is not None]

    assert [d.to_dict() for d in result.detections] == [d.to_dict() for d in expected]


# --- timestamps are seconds, not window indices -----------------------------------


def test_replay_detection_timestamps_are_window_end_seconds(features_config, stream):
    waveform = _waveform(3.0)
    result = replay_waveform(
        waveform, SAMPLE_RATE, features_config, stream, ConstantRuntime(_posterior(YES, 0.99))
    )

    times = set(streaming.window_times(waveform.size, stream))
    assert result.detections
    for detection in result.detections:
        assert detection.timestamp in times


def test_a_units_error_in_the_window_schedule_is_caught_not_swallowed(features_config):
    """If the schedule ever fed indices instead of seconds, replay must surface the
    error streaming.py already raises for it -- not hide it behind a parallel path.

    A dedicated, tighter-hop config: `streaming._check_monotonic` tolerates a gap
    of up to eight hops before it calls the units wrong, and the module-level
    `stream` fixture's 0.5 s hop makes a one-unit index step too small to cross
    that bound.
    """
    tight = streaming.StreamConfig(
        sample_rate=SAMPLE_RATE, window_seconds=1.0, hop_seconds=0.1, smoothing_windows=2
    )
    waveform = _waveform(3.0)
    offsets = streaming.window_offsets(waveform.size, tight)
    bad_times = tuple(float(i) for i in range(len(offsets)))  # indices, not seconds

    runtime = ConstantRuntime(_posterior(YES))
    with patch.object(streaming, "window_times", return_value=bad_times):
        with pytest.raises(ValueError, match="seconds, not window indices"):
            replay_waveform(waveform, SAMPLE_RATE, features_config, tight, runtime)


# --- input validation --------------------------------------------------------------


def test_replay_rejects_a_waveform_sample_rate_that_disagrees_with_the_stream_config(
    features_config, stream
):
    waveform = _waveform(1.0)
    with pytest.raises(ValueError, match="sample_rate"):
        replay_waveform(
            waveform, 8000, features_config, stream, ConstantRuntime(_posterior(YES))
        )


def test_replay_rejects_a_two_dimensional_waveform(features_config, stream):
    waveform = np.zeros((2, SAMPLE_RATE * 2), dtype=np.float32)
    with pytest.raises(ValueError, match="1-D"):
        replay_waveform(
            waveform, SAMPLE_RATE, features_config, stream, ConstantRuntime(_posterior(YES))
        )


# --- latency ------------------------------------------------------------------------


def test_latency_per_window_reflects_the_runtimes_own_delay(features_config, stream):
    waveform = _waveform(3.0)
    delay = 0.01
    runtime = SlowRuntime(delay)
    result = replay_waveform(waveform, SAMPLE_RATE, features_config, stream, runtime)

    assert result.window_seconds
    assert min(result.window_seconds) >= delay
    assert percentile_ms(result.window_seconds, 50) >= delay * 1000.0


def test_percentile_ms_matches_numpy_percentile_in_milliseconds():
    seconds = [0.001, 0.002, 0.003, 0.1]
    expected_ms = float(np.percentile(seconds, 50)) * 1000.0
    assert percentile_ms(seconds, 50) == pytest.approx(expected_ms)


def test_percentile_ms_rejects_an_empty_sequence():
    with pytest.raises(ValueError, match="no window timings"):
        percentile_ms([], 50)


# --- the threshold sweep: one inference pass, the trigger replayed per threshold --


class SequenceRuntime:
    """Hands out a scripted posterior per window; counts the calls."""

    def __init__(self, vectors: np.ndarray) -> None:
        self._vectors = vectors
        self.calls = 0

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray:
        vector = self._vectors[self.calls % len(self._vectors)]
        self.calls += 1
        return vector


def _random_posteriors(rng: np.random.Generator, count: int) -> np.ndarray:
    """Peaky softmax rows, so a wide spread of thresholds sees some firing."""
    logits = rng.normal(0.0, 4.0, size=(count, NUM_CLASSES))
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


THRESHOLDS = (0.3, 0.5, 0.7, 0.85, 0.95)


def test_n_thresholds_give_n_results_from_one_inference_pass(features_config, stream):
    waveform = _waveform(6.0)
    runtime = SequenceRuntime(_random_posteriors(np.random.default_rng(0), 7))

    times, posteriors = window_posteriors(
        waveform, SAMPLE_RATE, features_config, stream, runtime
    )
    calls_after_inference = runtime.calls
    swept = activations_by_threshold(times, posteriors, stream, THRESHOLDS)

    assert calls_after_inference == len(streaming.window_offsets(waveform.size, stream))
    assert runtime.calls == calls_after_inference, "the sweep must not run the model again"
    assert sorted(swept) == sorted(THRESHOLDS)


def test_each_threshold_matches_replay_waveform_run_at_that_threshold(
    features_config, stream
):
    """The sweep is the daemon's own path at each threshold, not an approximation."""
    waveform = _waveform(6.0)
    vectors = _random_posteriors(np.random.default_rng(1), 11)

    times, posteriors = window_posteriors(
        waveform, SAMPLE_RATE, features_config, stream, SequenceRuntime(vectors)
    )
    swept = activations_by_threshold(times, posteriors, stream, THRESHOLDS)

    for threshold in THRESHOLDS:
        at = dataclasses.replace(stream, threshold=threshold)
        replayed = replay_waveform(
            waveform, SAMPLE_RATE, features_config, at, SequenceRuntime(vectors)
        )
        assert [d.to_dict() for d in swept[threshold]] == [
            d.to_dict() for d in replayed.detections
        ]


def test_the_sweep_runs_streamings_own_trigger_policy(stream):
    times = np.asarray([1.0, 1.5, 2.0, 2.5])
    posteriors = np.stack([_posterior(YES)] * 4)
    with patch.object(streaming, "TriggerPolicy", wraps=streaming.TriggerPolicy) as spy:
        activations_by_threshold(times, posteriors, stream, (0.5, 0.9))
    assert [call.args[0].threshold for call in spy.call_args_list] == [0.5, 0.9]


@pytest.mark.parametrize("seed", range(40))
def test_a_higher_threshold_never_fires_more_than_a_lower_one(seed):
    """Holds with the cooldown, not merely without it; see activations_by_threshold."""
    rng = np.random.default_rng(seed)
    stream = streaming.StreamConfig(
        sample_rate=SAMPLE_RATE,
        window_seconds=1.0,
        hop_seconds=0.1,
        smoothing_windows=int(rng.integers(1, 4)),
        threshold=0.85,
        cooldown_seconds=float(rng.choice([0.0, 0.3, 1.0, 2.5])),
    )
    count = 400
    times = 1.0 + 0.1 * np.arange(count)
    posteriors = _random_posteriors(rng, count)
    thresholds = sorted(float(t) for t in rng.uniform(0.05, 1.0, size=8))

    swept = activations_by_threshold(times, posteriors, stream, thresholds)
    counts = [len(swept[t]) for t in thresholds]

    assert counts == sorted(counts, reverse=True), counts


def test_a_cooldown_that_shifts_which_window_fires_still_cannot_add_one():
    """The case that makes monotonicity non-obvious: the lower threshold fires early,
    and its cooldown suppresses a window the higher threshold is free to fire on."""
    stream = streaming.StreamConfig(
        sample_rate=SAMPLE_RATE, smoothing_windows=1, threshold=0.85,
        hop_seconds=0.1, cooldown_seconds=1.0,
    )
    scores = {1.0: 0.6, 1.5: 0.95, 2.0: 0.4, 2.4: 0.95, 2.6: 0.95}
    times = 1.0 + 0.1 * np.arange(17)
    posteriors = np.stack(
        [_posterior(YES, scores.get(round(float(t), 1), 0.2)) for t in times]
    )
    swept = activations_by_threshold(times, posteriors, stream, (0.5, 0.9))
    assert [d.timestamp for d in swept[0.5]] == [1.0, pytest.approx(2.4)]
    assert [d.timestamp for d in swept[0.9]] == [1.5, pytest.approx(2.6)]


def test_sweep_timestamps_are_window_end_seconds(features_config, stream):
    waveform = _waveform(3.0)
    times, _ = window_posteriors(
        waveform, SAMPLE_RATE, features_config, stream, ConstantRuntime(_posterior(YES))
    )
    assert times.tolist() == list(streaming.window_times(waveform.size, stream))


def test_the_sweep_refuses_window_indices_for_timestamps(stream):
    """Indices would silently rescale the cooldown; the policy's own guard catches it."""
    posteriors = np.stack([_posterior(YES)] * 5)
    with pytest.raises(ValueError, match="seconds"):
        activations_by_threshold(np.arange(5.0) * 10, posteriors, stream, (0.5,))


def test_the_sweep_refuses_mismatched_times_and_posteriors(stream):
    with pytest.raises(ValueError, match="timestamps for"):
        activations_by_threshold(np.arange(3.0), np.zeros((2, NUM_CLASSES)), stream, (0.5,))


def test_a_recording_shorter_than_a_window_has_no_posteriors(features_config, stream):
    times, posteriors = window_posteriors(
        _waveform(0.5), SAMPLE_RATE, features_config, stream, ConstantRuntime(_posterior(YES))
    )
    assert times.shape == (0,)
    assert posteriors.shape == (0, NUM_CLASSES)


def test_window_posteriors_rejects_a_sample_rate_disagreement(features_config, stream):
    with pytest.raises(ValueError, match="sample_rate"):
        window_posteriors(
            _waveform(2.0), 8000, features_config, stream, ConstantRuntime(_posterior(YES))
        )
