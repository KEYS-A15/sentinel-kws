"""Detection rate: command clips in a continuous stream, scored against the trigger.

A false-activation rate alone rewards a trigger that never fires. Its other half is
how often the trigger fires on the command it was given, at the same thresholds.
Isolated one-second clips cannot measure that: the trigger waits for a full
five-window smoothing buffer, and a lone clip never fills one, so every clip would
score as a miss at every threshold.

So the clips are laid end to end in one stream, separated by gaps of the split's
own background noise, and the stream goes through `replay.window_posteriors` and
`replay.activations_by_threshold` -- the identical windowing and `TriggerPolicy` a
false-activation run and the live daemon use.

Decisions, and what each guards against:

- **The tolerance is derived, not typed.** The last trigger decision a clip starting
  at `s` can influence is at `s + clip + window + (smoothing - 1) * hop`: the last
  window overlapping it ends a window after the clip does, and smoothing carries it
  a further four hops. A detection in `(s, s + tolerance]` is the clip's. Typed, it
  would drift from the stream settings it depends on.
- **The gap is `window + (smoothing - 1) * hop + cooldown`, so clips are scored
  independently.** A clip's latest possible firing is at `s + tolerance`, and its
  cooldown ends a cooldown later -- exactly when the next clip starts. One clip's
  refractory period therefore never masks the next clip, and no two tolerance
  windows overlap. The stream also opens with one gap, so the smoothing buffer is
  warm on noise before the first clip.
- **Cooldown is label-agnostic, and so is the scoring.** A wrong command firing
  inside a clip's tolerance can suppress the right one for a second. That is what
  the daemon does, so it is scored as it happens: a hit is the right label firing
  anywhere in the tolerance; a substitution is only wrong labels firing; a miss is
  nothing firing.
- **Gaps are background at silence level, from this split's recordings only.**
  `sampling.SILENCE_MAX_GAIN`, the level `_silence_` is trained at: the gap stands
  for a quiet room between commands, not for a noise condition, which is the SNR
  sweep's job. Firings in the gaps are counted, over the decisions made outside
  every tolerance, and are a rate on low-level test noise -- not a headline number.
- **The plan is a pure function of `(manifest, split, eval seed, stream)`,** like
  `sampling.build_eval_plan`, and has no epoch to pass in.

numpy and the standard library only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sentinel_kws import streaming
from sentinel_kws.data.cache import BackgroundBank, WaveformCache
from sentinel_kws.data.sampling import SILENCE_MAX_GAIN, _generator
from sentinel_kws.labels import TARGET_WORDS
from sentinel_kws.splits import DatasetSplits


def tolerance_samples(stream: streaming.StreamConfig, clip_samples: int) -> int:
    """How long after a clip starts a detection may still be that clip's.

    In samples, not seconds: attribution compares detection times with these bounds,
    and a float sum like `2.4 + 2.4` can land a detection on the wrong side of one.
    """
    return (
        clip_samples
        + stream.window_samples
        + (stream.smoothing_windows - 1) * stream.hop_samples
    )


def gap_samples(stream: streaming.StreamConfig) -> int:
    """Background between clips: long enough that neither a clip's influence on the
    trigger nor its cooldown reaches the next clip."""
    return (
        stream.window_samples
        + (stream.smoothing_windows - 1) * stream.hop_samples
        + int(round(stream.cooldown_seconds * stream.sample_rate))
    )


@dataclass(frozen=True)
class Gap:
    background_name: str
    background_offset: int
    gain: float


@dataclass(frozen=True)
class DetectionPlan:
    """Every clip in stream order, the gap before each one, and the closing gap.

    `gaps[i]` precedes `clip_keys[i]`; `gaps[-1]` closes the stream, so the last
    clip's tolerance lies inside it.
    """

    split: str
    clip_keys: tuple[str, ...]
    labels: tuple[str, ...]
    gaps: tuple[Gap, ...]
    clip_samples: int
    gap_samples: int

    def starts(self) -> np.ndarray:
        """Each clip's first sample in the stream."""
        stride = self.clip_samples + self.gap_samples
        return self.gap_samples + stride * np.arange(len(self.clip_keys), dtype=np.int64)

    @property
    def total_samples(self) -> int:
        return len(self.clip_keys) * (self.clip_samples + self.gap_samples) + self.gap_samples

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "clip_keys": list(self.clip_keys),
            "gaps": [[g.background_name, g.background_offset, g.gain] for g in self.gaps],
            "clip_samples": self.clip_samples,
            "gap_samples": self.gap_samples,
        }


def build_plan(
    splits: DatasetSplits,
    backgrounds: BackgroundBank,
    stream: streaming.StreamConfig,
    clip_samples: int,
    split: str = "test",
    eval_seed: int = 0,
) -> DetectionPlan:
    """Every target-word clip of `split`, in key order, with a gap before each."""
    if split == "train":
        raise ValueError("detection is measured on val or test, never on train")
    if backgrounds.split != split:
        raise ValueError(
            f"detection on {split!r} must draw its gaps from that split's noise, got "
            f"{backgrounds.split!r}"
        )
    entries = splits.targets(split)
    if not entries:
        raise ValueError(f"split {split!r} has no target-word clips")
    rng = _generator("detection", split, eval_seed)
    gaps = []
    for _ in range(len(entries) + 1):
        name = backgrounds.names[int(rng.integers(len(backgrounds.names)))]
        gaps.append(
            Gap(
                background_name=name,
                background_offset=int(rng.integers(backgrounds.length_of(name))),
                gain=float(rng.uniform(0.0, SILENCE_MAX_GAIN)),
            )
        )
    return DetectionPlan(
        split=split,
        clip_keys=tuple(e.key for e in entries),
        labels=tuple(e.label for e in entries),
        gaps=tuple(gaps),
        clip_samples=clip_samples,
        gap_samples=gap_samples(stream),
    )


def render(
    plan: DetectionPlan, cache: WaveformCache, backgrounds: BackgroundBank
) -> np.ndarray:
    """The stream as one float32 waveform. Pure: the plan made every choice."""
    if backgrounds.split != plan.split:
        raise ValueError(f"plan for {plan.split!r} rendered with {backgrounds.split!r} noise")
    out = np.empty(plan.total_samples, dtype=np.float32)
    position = 0
    for index, gap in enumerate(plan.gaps):
        segment = backgrounds.segment(
            gap.background_name, gap.background_offset, plan.gap_samples
        )
        out[position : position + plan.gap_samples] = segment * gap.gain
        position += plan.gap_samples
        if index < len(plan.clip_keys):
            out[position : position + plan.clip_samples] = cache.waveform(
                plan.clip_keys[index]
            )
            position += plan.clip_samples
    return out


def _owner(
    plan: DetectionPlan, stream: streaming.StreamConfig
) -> Callable[[float], int | None]:
    """The clip whose tolerance holds a timestamp, or None for a gap."""
    starts = plan.starts()
    tolerance = tolerance_samples(stream, plan.clip_samples)

    def owner(t: float) -> int | None:
        at = int(round(t * stream.sample_rate))
        index = int(np.searchsorted(starts, at, side="left")) - 1
        if index >= 0 and at <= starts[index] + tolerance:
            return index
        return None

    return owner


def gap_decisions(
    plan: DetectionPlan,
    times: np.ndarray,
    stream: streaming.StreamConfig,
    smoothing_windows: int,
) -> int:
    """Warm trigger decisions outside every tolerance, for a policy smoothing over
    `smoothing_windows` on a stream laid out for `stream`."""
    owner = _owner(plan, stream)
    warm = np.asarray(times)[smoothing_windows - 1 :]
    return sum(1 for t in warm if owner(float(t)) is None)


def latencies(
    plan: DetectionPlan,
    stream: streaming.StreamConfig,
    fired: Sequence[streaming.Detection],
) -> list[float | None]:
    """Per clip, the first right-label firing time minus the clip's end, in seconds;
    None for a clip never hit.

    The clip's end, not the word's: Speech Commands does not say where the word sits
    inside its clip. A firing before the end is negative.
    """
    owner = _owner(plan, stream)
    ends = (plan.starts() + plan.clip_samples) / stream.sample_rate
    first: list[float | None] = [None] * len(plan.clip_keys)
    for d in sorted(fired, key=lambda d: d.timestamp):
        index = owner(d.timestamp)
        if index is not None and first[index] is None and d.label == plan.labels[index]:
            first[index] = float(d.timestamp - ends[index])
    return first


def score(
    plan: DetectionPlan,
    times: np.ndarray,
    detections: Mapping[float, Sequence[streaming.Detection]],
    stream: streaming.StreamConfig,
) -> dict[str, Any]:
    """The `detection` record's metrics, every threshold, from one pass's detections.

    `times` are the pass's window timestamps; the decisions are the warm ones, and
    those outside every tolerance window are the gap time firings are counted over.
    """
    rate = stream.sample_rate
    tolerance = tolerance_samples(stream, plan.clip_samples)
    owner = _owner(plan, stream)
    outside = gap_decisions(plan, times, stream, stream.smoothing_windows)
    clips_by_word = {w: plan.labels.count(w) for w in TARGET_WORDS}

    hits, substitutions, misses, in_tolerance, gap_fires, hits_by_word = (
        {} for _ in range(6)
    )
    for threshold, fired in detections.items():
        key = f"{float(threshold):g}"
        right = [False] * len(plan.clip_keys)
        wrong = [False] * len(plan.clip_keys)
        inside = 0
        for d in fired:
            index = owner(d.timestamp)
            if index is None:
                continue
            inside += 1
            if d.label == plan.labels[index]:
                right[index] = True
            else:
                wrong[index] = True
        hits[key] = sum(right)
        substitutions[key] = sum(1 for r, w in zip(right, wrong, strict=True) if w and not r)
        misses[key] = len(right) - hits[key] - substitutions[key]
        in_tolerance[key] = inside
        gap_fires[key] = len(fired) - inside
        hits_by_word[key] = {
            w: sum(1 for r, label in zip(right, plan.labels, strict=True) if r and label == w)
            for w in TARGET_WORDS
        }
    return {
        "split": plan.split,
        "clips": len(plan.clip_keys),
        "clips_by_word": clips_by_word,
        "audio_seconds": plan.total_samples / rate,
        "tolerance_seconds": tolerance / rate,
        "gap_seconds": plan.gap_samples / rate,
        "gap_scored_seconds": outside * stream.hop_seconds,
        "threshold": stream.threshold,
        "hits_by_threshold": hits,
        "substitutions_by_threshold": substitutions,
        "misses_by_threshold": misses,
        "fires_in_tolerance_by_threshold": in_tolerance,
        "gap_fires_by_threshold": gap_fires,
        "hits_by_word_by_threshold": hits_by_word,
    }
