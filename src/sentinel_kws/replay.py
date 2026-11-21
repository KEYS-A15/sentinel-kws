"""Offline replay: one recording, through mel_numpy and a runtime, into the trigger.

This is what makes the false-activation rate in `CLAUDE.md` measurable at all: the
state machine in `streaming.py` owns no model, no microphone and no clock, so
feeding it a recorded file exercises the identical windowing and the identical
`TriggerPolicy` the live daemon will use. Every call here goes through the
`streaming` module rather than a local reimplementation of its logic -- imported
and called as `streaming.window_offsets(...)`, not `from ... import window_offsets`
-- so a test can patch `sentinel_kws.streaming` and observe this module actually
call through to it.

`InferenceRuntime` is the one interface both a PyTorch checkpoint and an ONNX
Runtime session are made to satisfy (see `export.py`), so the identical replay --
same windows, same trigger, same code -- measures both. That is what later lets a
quantized model be compared on this harness rather than on accuracy alone.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sentinel_kws import policy as policies
from sentinel_kws import streaming
from sentinel_kws.config import Config, FeatureConfig
from sentinel_kws.features import mel_numpy
from sentinel_kws.labels import NUM_CLASSES


class InferenceRuntime(Protocol):
    """One window of log-mel features in, one vector of posteriors out.

    `features` is `(n_mels, n_frames)`, unbatched -- the streaming daemon only ever
    has one window at a time. The returned vector must be post-softmax posteriors:
    `TriggerPolicy.update` rejects anything that does not sum to 1, which is what
    catches an implementation that forgot to apply it.
    """

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ReplayResult:
    """One file's replay: every detection, and every window's latency.

    Both come from the same pass over the same windows, not two. Timing a second
    pass would measure a cache-warm run the live daemon -- which only ever sees a
    window once -- cannot reproduce.
    """

    detections: tuple[streaming.Detection, ...]
    window_seconds: tuple[float, ...]

    @property
    def window_count(self) -> int:
        return len(self.window_seconds)


def stream_config_from(config: Config) -> streaming.StreamConfig:
    """The runtime `StreamConfig` a loaded `Config`'s `stream` section describes.

    `StreamConfigSection` has no sample rate of its own -- windowing is specified in
    seconds, and turning seconds into samples needs `data.sample_rate` -- which is
    why this takes the whole config rather than just the `stream` section.
    """
    section = config.stream
    return streaming.StreamConfig(
        sample_rate=config.data.sample_rate,
        window_seconds=section.window_seconds,
        hop_seconds=section.hop_seconds,
        smoothing_windows=section.smoothing_windows,
        threshold=section.threshold,
        cooldown_seconds=section.cooldown_seconds,
    )


def _check_waveform(
    waveform: np.ndarray, sample_rate: int, stream: streaming.StreamConfig
) -> None:
    """`replay_waveform`'s input checks, for `window_posteriors`.

    Duplicated rather than shared: `replay_waveform` is the latency harness and is
    left byte-for-byte as it was measured.
    """
    if waveform.ndim != 1:
        raise ValueError(f"expected a 1-D waveform, got shape {waveform.shape}")
    if sample_rate != stream.sample_rate:
        raise ValueError(
            f"waveform sample_rate ({sample_rate}) does not match "
            f"stream.sample_rate ({stream.sample_rate}): replaying at the wrong "
            "rate changes the window size the daemon would actually use"
        )


def replay_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    features: FeatureConfig,
    stream: streaming.StreamConfig,
    runtime: InferenceRuntime,
) -> ReplayResult:
    """Run one recording through `mel_numpy`, `runtime`, and `TriggerPolicy.update`.

    Window-by-window at `stream.hop_seconds`, scheduled by `streaming.window_offsets`
    and `streaming.window_times` -- the exact functions the live daemon will call --
    so an offline measurement over this file is a measurement of the daemon's actual
    behaviour, not of a parallel approximation of it.

    One window's latency is timed from the start of its feature extraction through
    the trigger's decision on it, inclusive of both: never `model.forward` alone,
    which would miss the feature cost the live callback pays on every window.
    """
    if waveform.ndim != 1:
        raise ValueError(f"expected a 1-D waveform, got shape {waveform.shape}")
    if sample_rate != stream.sample_rate:
        raise ValueError(
            f"waveform sample_rate ({sample_rate}) does not match "
            f"stream.sample_rate ({stream.sample_rate}): replaying at the wrong "
            "rate changes the window size the daemon would actually use"
        )

    bank = mel_numpy.mel_filterbank(features, sample_rate)
    offsets = streaming.window_offsets(waveform.size, stream)
    times = streaming.window_times(waveform.size, stream)

    policy = streaming.TriggerPolicy(stream)
    detections: list[streaming.Detection] = []
    elapsed: list[float] = []
    for offset, timestamp in zip(offsets, times, strict=True):
        start = time.perf_counter()
        window = np.asarray(
            waveform[offset : offset + stream.window_samples], dtype=np.float32
        )
        spectrogram = mel_numpy.log_mel_spectrogram(
            window, features, sample_rate, filterbank=bank
        )
        posteriors = runtime.predict_posteriors(spectrogram)
        detection = policy.update(posteriors, timestamp)
        elapsed.append(time.perf_counter() - start)
        if detection is not None:
            detections.append(detection)
    return ReplayResult(detections=tuple(detections), window_seconds=tuple(elapsed))


def window_posteriors(
    waveform: np.ndarray,
    sample_rate: int,
    features: FeatureConfig,
    stream: streaming.StreamConfig,
    runtime: InferenceRuntime,
) -> tuple[np.ndarray, np.ndarray]:
    """`(times, posteriors)` for every window of one recording: inference, no trigger.

    The same windows, the same `mel_numpy` front end and the same runtime as
    :func:`replay_waveform`, scheduled by the same `streaming` functions -- but the
    posteriors are kept rather than fed to one policy and discarded. That is what
    lets a threshold sweep run inference once: the trigger is a pure function of
    posteriors and timestamps, so :func:`activations_by_threshold` can replay these
    at any number of thresholds without touching the model again.

    `replay_waveform` is deliberately not rebuilt on top of this. Its timed region
    covers the trigger's decision on each window, which is what the live callback
    pays; splitting inference from the trigger there would time something the daemon
    never does.

    `times` are seconds, each window's end, from `streaming.window_times`.
    """
    _check_waveform(waveform, sample_rate, stream)
    bank = mel_numpy.mel_filterbank(features, sample_rate)
    offsets = streaming.window_offsets(waveform.size, stream)
    times = np.asarray(streaming.window_times(waveform.size, stream), dtype=np.float64)
    vectors = []
    for offset in offsets:
        window = np.asarray(
            waveform[offset : offset + stream.window_samples], dtype=np.float32
        )
        spectrogram = mel_numpy.log_mel_spectrogram(
            window, features, sample_rate, filterbank=bank
        )
        vectors.append(runtime.predict_posteriors(spectrogram))
    posteriors = (
        np.stack([np.asarray(v, dtype=np.float64) for v in vectors])
        if vectors
        else np.zeros((0, NUM_CLASSES), dtype=np.float64)
    )
    return times, posteriors


def activations_by_threshold(
    times: np.ndarray,
    posteriors: np.ndarray,
    stream: streaming.StreamConfig,
    thresholds: Sequence[float],
) -> dict[float, tuple[streaming.Detection, ...]]:
    """Every detection one recording's posteriors produce, at each threshold.

    One fresh `streaming.TriggerPolicy` per threshold, differing from `stream` in the
    threshold alone -- the identical state machine the daemon runs, not a vectorised
    re-derivation of it, so the smoothing, the muted classes, the cooldown and the
    seconds-not-indices timestamp check all apply exactly as they do live.

    A higher threshold never yields more detections than a lower one on the same
    posteriors, cooldown included. Smoothing does not depend on the threshold, so
    the windows above a higher threshold are a subset of those above a lower one;
    the cooldown picks earliest-first with a minimum spacing, which is the largest
    such-spaced set; and the largest spaced set from a subset is never larger.
    """
    if len(times) != len(posteriors):
        raise ValueError(
            f"{len(times)} timestamps for {len(posteriors)} posterior vectors"
        )
    if not thresholds:
        raise ValueError("no thresholds to replay at")
    detections: dict[float, tuple[streaming.Detection, ...]] = {}
    for threshold in thresholds:
        at = dataclasses.replace(stream, threshold=float(threshold))
        policy = streaming.TriggerPolicy(at)
        fired = (
            policy.update(vector, float(t))
            for vector, t in zip(posteriors, times, strict=True)
        )
        detections[float(threshold)] = tuple(d for d in fired if d is not None)
    return detections


def activations_by_policy(
    times: np.ndarray,
    posteriors: np.ndarray,
    stream: streaming.StreamConfig,
    grid: Sequence[policies.Policy],
    thresholds: Sequence[float],
) -> dict[str, dict[float, tuple[streaming.Detection, ...]]]:
    """Every detection one recording's posteriors produce, per policy and threshold.

    Each policy goes through :func:`activations_by_threshold`, so every point is the
    identical `streaming.TriggerPolicy` the daemon runs and `mean5` is not a second
    implementation of the shipped trigger. `stream` is the instrument: its window,
    hop and cooldown are every policy's, and no policy may smooth over more windows
    than it (`policy.within`).
    """
    labels = [p.label for p in grid]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate policies in the grid: {labels}")
    out: dict[str, dict[float, tuple[streaming.Detection, ...]]] = {}
    for policy in grid:
        policies.within(policy, stream)
        out[policy.label] = activations_by_threshold(
            times, posteriors, policy.apply(stream), thresholds
        )
    return out


def percentile_ms(seconds: Sequence[float], percentile: float) -> float:
    """`percentile` of a sequence of second-denominated window timings, in ms."""
    if not seconds:
        raise ValueError("no window timings to take a percentile of")
    return float(np.percentile(np.asarray(seconds, dtype=np.float64), percentile) * 1000.0)
