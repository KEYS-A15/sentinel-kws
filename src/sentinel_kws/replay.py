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

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from sentinel_kws import streaming
from sentinel_kws.config import Config, FeatureConfig
from sentinel_kws.features import mel_numpy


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


def percentile_ms(seconds: Sequence[float], percentile: float) -> float:
    """`percentile` of a sequence of second-denominated window timings, in ms."""
    if not seconds:
        raise ValueError("no window timings to take a percentile of")
    return float(np.percentile(np.asarray(seconds, dtype=np.float64), percentile) * 1000.0)
