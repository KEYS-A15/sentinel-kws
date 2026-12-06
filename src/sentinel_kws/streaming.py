"""Windowing and the trigger state machine.

This module owns no model, no microphone and no clock. Posteriors and timestamps
come in as arguments; detections come out. That is deliberate and it is the
reason the module exists separately:

    An offline replay of a recorded file exercises the identical code path as
    the live daemon, so the false-activation rate measured offline is the rate
    the daemon actually has.

A trigger policy embedded in the daemon could only be measured by running the
daemon, in real time, with a microphone attached — which means it would not be
measured.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

from sentinel_kws.labels import LABELS, NON_COMMAND_INDICES, NUM_CLASSES

#: Tolerance on the posterior sum. Loose enough for float32 softmax output,
#: tight enough that logits (which sum to anything) are rejected.
_POSTERIOR_SUM_TOLERANCE = 1e-3

_SECONDS_PER_HOUR = 3600.0

#: Largest gap between consecutive timestamps, in hops, that is accepted as a
#: live stream rather than a units error. Deliberately below ten: a caller
#: passing window indices instead of seconds produces a gap of exactly ten hops
#: at the default 0.1 s hop, so a ten-hop bound would sit on the boundary and
#: let the error through. Eight hops still tolerates a daemon dropping several
#: consecutive buffers.
_MAX_TIMESTAMP_GAP_HOPS = 8.0

#: How the last `smoothing_windows` posterior vectors become one decision.
#: `mean` is the shipped policy; the others exist to test whether a different
#: aggregator beats its trade-off frontier (see `policy.py`).
AGGREGATORS = ("mean", "max", "vote")


@dataclass(frozen=True)
class StreamConfig:
    """Windowing and trigger parameters.

    Frozen: the configuration that produced a false-activation number is part of
    the number, and a policy whose threshold can be edited mid-run has no single
    threshold to report.
    """

    sample_rate: int = 16000
    window_seconds: float = 1.0
    hop_seconds: float = 0.1
    smoothing_windows: int = 5
    threshold: float = 0.85
    cooldown_seconds: float = 1.0
    #: Classes that can never fire. _unknown_ and _silence_ describe the absence
    #: of a command; a confident _unknown_ is a rejection, not an activation.
    muted_indices: frozenset[int] = field(default=NON_COMMAND_INDICES)
    #: `mean`: average the buffer. `max`: each class's peak over the buffer.
    #: `vote`: fire when `votes` of the buffered windows each put a threshold-clearing
    #: posterior on the same class. The default is the policy every published record
    #: was measured under, so a config that names neither field is that policy.
    aggregator: str = "mean"
    votes: int = 0

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {self.window_seconds}")
        if self.hop_seconds <= 0:
            raise ValueError(f"hop_seconds must be positive, got {self.hop_seconds}")
        if self.hop_seconds > self.window_seconds:
            # A hop larger than the window skips audio entirely, so a word can
            # fall between two windows and never be scored.
            raise ValueError(
                f"hop_seconds ({self.hop_seconds}) must not exceed window_seconds "
                f"({self.window_seconds}): a larger hop leaves gaps in the stream"
            )
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if self.smoothing_windows < 1:
            raise ValueError(
                f"smoothing_windows must be at least 1, got {self.smoothing_windows}"
            )
        if self.cooldown_seconds < 0:
            raise ValueError(
                f"cooldown_seconds must be non-negative, got {self.cooldown_seconds}"
            )
        if self.aggregator not in AGGREGATORS:
            raise ValueError(
                f"aggregator must be one of {AGGREGATORS}, got {self.aggregator!r}"
            )
        if self.aggregator == "vote":
            if not 1 <= self.votes <= self.smoothing_windows:
                raise ValueError(
                    f"votes must be in [1, smoothing_windows={self.smoothing_windows}] "
                    f"for the vote aggregator, got {self.votes}"
                )
        elif self.votes != 0:
            # A vote count on an aggregator that ignores it would make two configs
            # that behave identically compare unequal, and put a number in a record
            # that nothing read.
            raise ValueError(
                f"votes applies to the vote aggregator only, got {self.votes} with "
                f"{self.aggregator!r}"
            )
        object.__setattr__(self, "muted_indices", frozenset(self.muted_indices))
        for index in self.muted_indices:
            if not 0 <= index < NUM_CLASSES:
                raise ValueError(f"muted class index {index} out of range")

    @property
    def window_samples(self) -> int:
        return int(round(self.window_seconds * self.sample_rate))

    @property
    def hop_samples(self) -> int:
        return int(round(self.hop_seconds * self.sample_rate))


@dataclass(frozen=True)
class Detection:
    """One firing of the trigger."""

    index: int
    label: str
    score: float
    timestamp: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "label": self.label,
            "score": self.score,
            "timestamp": self.timestamp,
        }


class TriggerPolicy:
    """Posterior smoothing, thresholding and a refractory period.

    Feed it one posterior vector per window, in order, with the timestamp of that
    window. It returns a :class:`Detection` when the policy fires and ``None``
    otherwise.
    """

    def __init__(self, config: StreamConfig | None = None) -> None:
        self._config = config if config is not None else StreamConfig()
        self._history: deque[np.ndarray] = deque(maxlen=self._config.smoothing_windows)
        self._last_detection_time: float | None = None
        self._last_timestamp: float | None = None

    @property
    def config(self) -> StreamConfig:
        return self._config

    @property
    def is_warm(self) -> bool:
        """Whether enough windows have been seen to score a full average."""
        return len(self._history) == self._config.smoothing_windows

    def reset(self) -> None:
        """Clear history, cooldown and the timestamp guard.

        Called between recordings in an offline replay. Without it the last
        window of one file smooths into the first window of the next, and its
        timestamp makes the next file's first timestamp look like a rewind.
        """
        self._history.clear()
        self._last_detection_time = None
        self._last_timestamp = None

    def update(self, posteriors: np.ndarray, timestamp: float) -> Detection | None:
        """Advance the state machine by one window.

        Nothing fires until the smoothing buffer is full. Averaging over a
        partial buffer gives each early window more weight than it will ever have
        again, which produces a burst of spurious detections at the start of
        every stream — and the start of every stream is exactly where a
        false-activation measurement begins counting.
        """
        vector = self._validated(posteriors)
        self._check_monotonic(timestamp)
        self._last_timestamp = float(timestamp)
        self._history.append(vector)

        if not self.is_warm:
            return None

        stacked = np.stack(self._history)
        candidates = [
            index for index in range(NUM_CLASSES) if index not in self._config.muted_indices
        ]
        if not candidates:
            # With every class muted there is nothing that may fire, and the
            # empty case has to be rejected before the argmax rather than
            # expressed as a mask: writing -inf over every entry and taking an
            # argmax silently returns index 0, so the policy would report a
            # detection on a muted class carrying that class's own score.
            return None

        if self._config.aggregator == "vote":
            decision = self._vote(stacked, candidates)
            if decision is None:
                return None
            best, score = decision
        else:
            # `mean` is the expression every record was measured with; it is left
            # as it was so the shipped policy stays bit-for-bit reproducible.
            pooled = (
                np.mean(stacked, axis=0)
                if self._config.aggregator == "mean"
                else np.max(stacked, axis=0)
            )
            best = max(candidates, key=lambda index: pooled[index])
            score = float(pooled[best])
            if score < self._config.threshold:
                return None

        # The refractory period is not cosmetic. At a 1.0 s window and 0.1 s hop
        # a single spoken word sits inside roughly nine consecutive windows and
        # would fire on every one of them, inflating any activation count by an
        # order of magnitude.
        if self._last_detection_time is not None:
            if timestamp - self._last_detection_time < self._config.cooldown_seconds:
                return None

        self._last_detection_time = float(timestamp)
        return Detection(
            index=best, label=LABELS[best], score=score, timestamp=float(timestamp)
        )

    def _vote(
        self, stacked: np.ndarray, candidates: list[int]
    ) -> tuple[int, float] | None:
        """The class with enough threshold-clearing windows, and its score.

        A window votes for its best non-muted class, as the mean path picks its
        class, and only if that posterior clears the threshold. Counting windows
        rather than averaging them is the point: one confident window among
        several quiet ones still counts, which a mean dilutes.

        The score is the mean posterior of the voting windows, so it is at least the
        threshold by construction. Ties on vote count go to the higher score, then
        the lower class index, so the choice is deterministic.
        """
        threshold = self._config.threshold
        voters: dict[int, list[float]] = {}
        for vector in stacked:
            top = max(candidates, key=lambda index: vector[index])
            if vector[top] >= threshold:
                voters.setdefault(top, []).append(float(vector[top]))
        eligible = [(c, v) for c, v in voters.items() if len(v) >= self._config.votes]
        if not eligible:
            return None
        best, values = max(
            eligible, key=lambda item: (len(item[1]), sum(item[1]) / len(item[1]), -item[0])
        )
        return best, sum(values) / len(values)

    def _validated(self, posteriors: np.ndarray) -> np.ndarray:
        array = np.asarray(posteriors, dtype=np.float64)
        if array.ndim != 1 or array.size != NUM_CLASSES:
            raise ValueError(
                f"expected {NUM_CLASSES} posteriors as a 1-D vector, got shape {array.shape}"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("posteriors contain non-finite values")
        total = float(array.sum())
        if abs(total - 1.0) > _POSTERIOR_SUM_TOLERANCE or float(array.min()) < 0.0:
            raise ValueError(
                f"expected post-softmax posteriors summing to 1, got sum {total:.6g}. "
                "Apply softmax to the model output before calling update(); "
                "thresholding raw logits makes the configured threshold meaningless."
            )
        return array

    def _check_monotonic(self, timestamp: float) -> None:
        value = float(timestamp)
        if not math.isfinite(value):
            raise ValueError(f"timestamp must be finite, got {timestamp!r}")
        if self._last_timestamp is None:
            return
        if value < self._last_timestamp:
            # Out-of-order windows would let a detection precede its own
            # cooldown and be counted twice.
            raise ValueError(
                f"timestamps must be non-decreasing: got {value} after {self._last_timestamp}"
            )
        # Order alone does not pin the unit. Window indices are non-decreasing
        # too, and feeding them makes cooldown_seconds=1.0 mean one window
        # instead of one second, so the refractory period stops suppressing the
        # windows that overlap a single word and the activation count inflates
        # by an order of magnitude — with no error raised anywhere.
        max_gap = _MAX_TIMESTAMP_GAP_HOPS * self._config.hop_seconds
        gap = value - self._last_timestamp
        if gap > max_gap:
            raise ValueError(
                f"timestamp gap {gap:.6g} exceeds {max_gap:.6g} s "
                f"({_MAX_TIMESTAMP_GAP_HOPS:g} hops of {self._config.hop_seconds:g} s): "
                "timestamps must be in seconds, not window indices or samples. "
                "Window indices silently rescale cooldown_seconds and inflate the "
                "false-activation count."
            )


def window_offsets(num_samples: int, config: StreamConfig) -> tuple[int, ...]:
    """Start sample of every full window in a clip of `num_samples`.

    Only complete windows are emitted: a short final window would be padded, and
    padded audio scored as if it were recorded audio is a source of detections
    that the live daemon — which always has a full window — cannot produce.

    Replaying a file through these offsets runs the same windowing as the
    microphone path, which is what makes an offline measurement transferable.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    window = config.window_samples
    hop = config.hop_samples
    if num_samples < window:
        return ()
    return tuple(range(0, num_samples - window + 1, hop))


def window_times(
    num_samples: int, config: StreamConfig, start_sample: int = 0
) -> tuple[float, ...]:
    """Timestamp of each window, taken at its **end**.

    The end of the window is when the daemon could first have scored it, so this
    is the timestamp a latency measurement must be referenced to.

    `start_sample` is where these samples begin in a longer stream. It is added as an
    integer, before the one division, so a stream scheduled in pieces gets bit for bit
    the times of the same stream scheduled whole.
    """
    end = start_sample + config.window_samples
    return tuple(
        (offset + end) / config.sample_rate for offset in window_offsets(num_samples, config)
    )


class Windower:
    """A stream arriving in chunks, cut into the windows the whole stream would be.

    It schedules with :func:`window_offsets` and :func:`window_times` on what it holds,
    so there is no second copy of the windowing for a daemon to drift from. A replay is
    the same object fed one chunk. Only the samples a later window still needs are kept.
    """

    def __init__(self, config: StreamConfig) -> None:
        self._config = config
        self.reset()

    def reset(self) -> None:
        """Drop the held samples and restart the clock: after a gap in the audio, the
        samples either side of it must never share a window."""
        self._held: np.ndarray | None = None
        self._start = 0

    def push(self, chunk: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Every window `chunk` completes, oldest first, as `(samples, end time)`."""
        samples = np.asarray(chunk)
        if samples.ndim != 1:
            raise ValueError(f"expected a 1-D chunk, got shape {samples.shape}")
        if self._held is not None:
            samples = np.concatenate([self._held, samples])
        offsets = window_offsets(samples.size, self._config)
        # Passed only when nonzero: a whole recording pushed at once is scheduled by
        # exactly the call a replay has always made.
        later = {"start_sample": self._start} if self._start else {}
        times = window_times(samples.size, self._config, **later)
        width = self._config.window_samples
        windows = [
            (samples[offset : offset + width], time)
            for offset, time in zip(offsets, times, strict=True)
        ]
        used = len(offsets) * self._config.hop_samples
        self._start += used
        # A copy: the caller may reuse its buffer, and a view would pin a whole recording.
        self._held = samples[used:].copy()
        return windows


def scored_seconds(num_samples: int, config: StreamConfig) -> float:
    """How much of a recording the trigger could have fired in, in seconds.

    Every decision the warm policy makes stands for one hop of audio; the first
    `smoothing_windows - 1` windows of a recording make none, because
    :meth:`TriggerPolicy.update` waits for a full buffer and :meth:`TriggerPolicy.reset`
    runs between recordings. At the shipped 1.0 s window, 0.1 s hop and five-window
    smoothing that is the first 1.4 s of every file.

    This, not the recording's length, is the denominator of a false-activation rate.
    Over a corpus of short files -- MUSAN's noise subset averages under half a
    minute -- the total duration includes seconds in which nothing could fire, and
    the rate it gives is lower than the rate the trigger actually has.
    """
    decisions = len(window_offsets(num_samples, config)) - (config.smoothing_windows - 1)
    return max(0, decisions) * config.hop_seconds


def false_activations_per_hour(count: int, duration_seconds: float) -> float:
    """Activation rate, per hour.

    A count alone is meaningless; the duration is a required argument rather than
    an optional annotation because a rate reported without its measurement
    duration cannot be compared against anything.
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if duration_seconds <= 0:
        raise ValueError(f"duration_seconds must be positive, got {duration_seconds}")
    return count * _SECONDS_PER_HOUR / duration_seconds


def poisson_rate_interval(
    count: int, duration_seconds: float, confidence: float = 0.95
) -> tuple[float, float]:
    """Confidence interval on an activation rate, per hour.

    Activations in non-command audio are treated as a Poisson process, so the
    standard error of a count is its square root and the interval is
    `(count ± z·sqrt(count)) / T`.

    At zero observed activations that interval collapses to a point, which would
    claim a measurement of exactly zero from a finite recording. The rule of
    three is used instead: with no events in `T`, the rate is below
    `-ln(1 - confidence) / T` — the familiar `3 / T` at 95%. A zero count is a
    bound, never a zero.
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if duration_seconds <= 0:
        raise ValueError(f"duration_seconds must be positive, got {duration_seconds}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    hours = duration_seconds / _SECONDS_PER_HOUR
    if count == 0:
        return (0.0, -math.log(1.0 - confidence) / hours)

    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    margin = z * math.sqrt(count)
    return (max(0.0, (count - margin) / hours), (count + margin) / hours)


@dataclass(frozen=True)
class ActivationMeasurement:
    """A false-activation rate together with everything needed to read it.

    The duration and the audio source are fields, not commentary, so a results
    JSON physically cannot carry a rate without them.
    """

    source: str
    count: int
    duration_seconds: float
    confidence: float = 0.95

    @property
    def duration_hours(self) -> float:
        return self.duration_seconds / _SECONDS_PER_HOUR

    @property
    def rate_per_hour(self) -> float:
        return false_activations_per_hour(self.count, self.duration_seconds)

    @property
    def interval_per_hour(self) -> tuple[float, float]:
        return poisson_rate_interval(self.count, self.duration_seconds, self.confidence)

    def to_dict(self) -> dict[str, object]:
        low, high = self.interval_per_hour
        return {
            "source": self.source,
            "count": self.count,
            "duration_seconds": self.duration_seconds,
            "duration_hours": self.duration_hours,
            "rate_per_hour": self.rate_per_hour,
            "interval_per_hour": [low, high],
            "confidence": self.confidence,
            "is_upper_bound_only": self.count == 0,
        }
