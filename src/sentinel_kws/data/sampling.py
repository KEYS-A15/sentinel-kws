"""Sampling policy: what each split draws, and with what randomness.

The design rule this module exists to enforce:

    **Sampling resolves every random choice into a plan. Rendering is a pure
    function of that plan.**

An :class:`Example` carries the clip key, the shift, the chosen background
recording, its offset, the SNR and the silence gain -- all as concrete numbers.
:func:`render` turns one into a waveform with no generator in sight. Three
things follow, and each of them is an invariant the tests hold:

- A val or test pass is byte-reproducible, because the plan it renders is a pure
  function of `(manifest, eval seed, split, snr)`. Nothing about "which epoch" is
  an input; the builder has no epoch parameter to pass one through.
- A train epoch differs from the next, because the epoch index is mixed into the
  train generator -- and only into the train generator.
- Noise leakage is structurally impossible rather than merely untested: a plan is
  built against one split's :class:`~sentinel_kws.data.cache.BackgroundBank`, and
  the builder re-checks every name it emitted against that split's recordings
  before returning.

Composition policy, per split:

- **Train** draws `_unknown_` fresh each epoch from the *whole* train unknown
  pool. The manifest keeps that pool intact (see `splits.build_splits`) so a run
  sees a different tenth of the 25 non-target words every epoch instead of the
  same tenth thirty times.
- **Train** synthesises `_silence_` per epoch from train background recordings
  only, at random offsets and low random gain -- room tone, not digital zero,
  for the reason in `audio.synthesize_silence`.
- **Val and test** take the unknown set already fixed in the manifest, and
  synthesise silence deterministically from their own recordings. That silence is
  a function of `(split, eval seed)` and *not* of the SNR, so an SNR sweep varies
  the speech condition and nothing else.

numpy and the standard library only. The plan has to be buildable without torch
so an offline replay can reproduce exactly what the loader fed the model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from sentinel_kws import audio
from sentinel_kws.config import AugmentConfig, DataConfig
from sentinel_kws.data.cache import BackgroundBank, WaveformCache
from sentinel_kws.labels import SILENCE_INDEX, UNKNOWN_INDEX, UNKNOWN_LABEL
from sentinel_kws.splits import ClipEntry, DatasetSplits

if TYPE_CHECKING:
    from sentinel_kws.data.music_bank import MusicBank

#: Upper end of the gain applied to a background segment when it stands in for a
#: _silence_ clip. Matches `audio.synthesize_silence`'s default: silence in this
#: dataset is quiet room tone, and a model trained on loud "silence" learns the
#: level rather than the absence of a word.
SILENCE_MAX_GAIN = 0.1

_TRAIN = "train"


@dataclass(frozen=True)
class Example:
    """One training or evaluation item, with every random choice already made.

    Frozen and fully resolved so that rendering is reproducible and so that a
    plan can be serialised into a results record: "this is the audio the number
    was measured on" is then a statement that can be checked.
    """

    label_index: int
    #: Cache key of the source clip; None for a synthesised _silence_ example.
    clip_key: str | None = None
    shift_samples: int = 0
    #: Background recording used for noise or for silence; None means clean.
    background_name: str | None = None
    background_offset: int = 0
    snr_db: float | None = None
    silence_gain: float | None = None
    #: A train track of the MUSAN music split, as `_unknown_`; None for every other
    #: example. See `data.music_bank`.
    music_name: str | None = None
    music_offset: int = 0

    @property
    def is_silence(self) -> bool:
        return self.clip_key is None and self.music_name is None

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "label_index": self.label_index,
            "clip_key": self.clip_key,
            "shift_samples": self.shift_samples,
            "background_name": self.background_name,
            "background_offset": self.background_offset,
            "snr_db": self.snr_db,
            "silence_gain": self.silence_gain,
        }
        # Only when set, so a plan without music serializes as it always has.
        if self.music_name is not None:
            payload["music_name"] = self.music_name
            payload["music_offset"] = self.music_offset
        return payload


def _generator(*parts: object) -> np.random.Generator:
    """A generator seeded by the meaning of its inputs, not by call order.

    Derived from a SHA-256 of the parts rather than from `hash()`, which is
    salted per process: a val plan built in two different runs has to come out
    identical, and a process-dependent seed would make "same clips every run" a
    claim that happens to hold within one process only.
    """
    material = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.sha256(material).digest()
    return np.random.default_rng(list(np.frombuffer(digest, dtype=np.uint32)))


def render(
    example: Example,
    cache: WaveformCache,
    backgrounds: BackgroundBank,
    music: MusicBank | None = None,
) -> np.ndarray:
    """Turn one :class:`Example` into a waveform. Pure.

    No generator, no clock, no global state: the same example and the same cache
    always produce the same samples, which is what makes an evaluation pass
    byte-reproducible and a training epoch auditable after the fact.
    """
    length = cache.clip_samples

    if example.music_name is not None:
        if music is None:
            raise ValueError(f"{example.music_name} needs the music bank to render")
        return music.segment(example.music_name, example.music_offset, length)

    if example.is_silence:
        if example.background_name is None or example.silence_gain is None:
            raise ValueError("a silence example needs a background recording and a gain")
        segment = backgrounds.segment(
            example.background_name, example.background_offset, length
        )
        return (segment * example.silence_gain).astype(np.float32)

    waveform = cache.waveform(example.clip_key)
    if example.shift_samples:
        waveform = audio.time_shift(waveform, example.shift_samples)
    if example.background_name is None:
        return waveform
    if example.snr_db is None:
        raise ValueError("a noisy example needs an snr_db")
    noise = backgrounds.segment(example.background_name, example.background_offset, length)
    return audio.mix_at_snr(waveform, noise, example.snr_db)


def _silence_count(n_speech: int, silence_ratio: float) -> int:
    """How many _silence_ clips to add so they are `silence_ratio` of the whole."""
    if silence_ratio <= 0.0:
        return 0
    return max(1, int(round(silence_ratio * n_speech / (1.0 - silence_ratio))))


def _check_backgrounds(examples: Sequence[Example], backgrounds: BackgroundBank) -> None:
    """Refuse a plan naming a recording outside this split's partition.

    The split builder already partitions the recordings, and the plan builders
    already draw from one bank. This is the third check because the failure it
    catches -- held-out noise mixed into training, or training noise mixed into
    the evaluation set -- is invisible in the resulting numbers, which simply come
    out better than they should.
    """
    allowed = set(backgrounds.names)
    used = {e.background_name for e in examples if e.background_name is not None}
    leaked = sorted(used - allowed)
    if leaked:
        raise ValueError(
            f"plan for split {backgrounds.split!r} draws noise from {leaked}, which is "
            f"not in its partition {backgrounds.names}"
        )


def _check_music(examples: Sequence[Example], music: MusicBank | None) -> None:
    """Refuse a plan naming a music track the bank does not hold.

    The third check, as for noise: the manifest assigns tracks to sides, the bank
    opens only against the train side, and this holds every plan to the bank. A
    held-out track in training is invisible in the held-out rate, which simply comes
    out lower than it should.
    """
    used = {e.music_name for e in examples if e.music_name is not None}
    allowed = set(music.names) if music is not None else set()
    if leaked := sorted(used - allowed):
        raise ValueError(f"plan draws music from {leaked[:5]}, not train tracks of the split")


def build_train_epoch(
    splits: DatasetSplits,
    backgrounds: BackgroundBank,
    data: DataConfig,
    augment: AugmentConfig,
    epoch: int,
    seed: int,
    music: MusicBank | None = None,
) -> tuple[Example, ...]:
    """The plan for one training epoch.

    `epoch` is mixed into the generator, so successive epochs draw a different
    tenth of the unknown pool, different shifts, different noise and different
    silence. Two runs at the same `(seed, epoch)` draw the same thing, which is
    what makes a training run reproducible rather than merely random.

    With `augment.music_unknown_share` set, that share of the `_unknown_` count is
    music segments instead of unknown words, so the class keeps its size and the
    other classes keep theirs. Unset, the generator makes exactly the draws it
    always made, and a baseline epoch is the baseline epoch it was.
    """
    if backgrounds.split != _TRAIN:
        raise ValueError(
            f"train epochs must draw noise from the train partition, got "
            f"{backgrounds.split!r}"
        )
    if epoch < 0:
        raise ValueError(f"epoch must be non-negative, got {epoch}")

    rng = _generator("train", seed, epoch)
    targets = splits.targets(_TRAIN)
    pool = splits.unknown_pool(_TRAIN)

    # Unknown is thinned to its share of the epoch, not of the pool: the pool is
    # roughly 70% of train, and left alone the model learns to answer "unknown".
    denominator = 1.0 - data.unknown_ratio - data.silence_ratio
    if denominator <= 0.0:
        raise ValueError(
            f"unknown_ratio ({data.unknown_ratio}) and silence_ratio "
            f"({data.silence_ratio}) leave no room for target words"
        )
    epoch_size = len(targets) / denominator
    unknown_count = min(len(pool), int(round(data.unknown_ratio * epoch_size)))
    silence_count = int(round(data.silence_ratio * epoch_size))
    share = augment.music_unknown_share
    if share and music is None:
        raise ValueError("augment.music_unknown_share is set but no music bank was given")
    music_count = int(round(share * unknown_count)) if share else 0
    word_count = unknown_count - music_count

    chosen_unknown = (
        [pool[i] for i in rng.choice(len(pool), size=word_count, replace=False)]
        if word_count
        else []
    )

    max_shift = int(round(augment.time_shift_ms * data.sample_rate / 1000.0))
    low, high = float(augment.snr_db_range[0]), float(augment.snr_db_range[1])

    examples: list[Example] = []
    for entry in (*targets, *chosen_unknown):
        shift = int(rng.integers(-max_shift, max_shift + 1)) if max_shift else 0
        if rng.random() < augment.noise_prob:
            name = backgrounds.names[int(rng.integers(len(backgrounds.names)))]
            examples.append(
                Example(
                    label_index=entry.label_index,
                    clip_key=entry.key,
                    shift_samples=shift,
                    background_name=name,
                    background_offset=int(rng.integers(backgrounds.length_of(name))),
                    snr_db=float(rng.uniform(low, high)),
                )
            )
        else:
            examples.append(
                Example(
                    label_index=entry.label_index,
                    clip_key=entry.key,
                    shift_samples=shift,
                )
            )

    for _ in range(silence_count):
        name = backgrounds.names[int(rng.integers(len(backgrounds.names)))]
        examples.append(
            Example(
                label_index=SILENCE_INDEX,
                background_name=name,
                background_offset=int(rng.integers(backgrounds.length_of(name))),
                silence_gain=float(rng.uniform(0.0, SILENCE_MAX_GAIN)),
            )
        )

    if music_count:
        assert music is not None
        # Weighted by length, so every second of training music is equally likely.
        spans = np.array([music.length_of(n) - data.clip_samples + 1 for n in music.names])
        for track in rng.choice(len(spans), size=music_count, p=spans / spans.sum()):
            examples.append(
                Example(
                    label_index=UNKNOWN_INDEX,
                    music_name=music.names[int(track)],
                    music_offset=int(rng.integers(spans[int(track)])),
                )
            )

    rng.shuffle(examples)
    _check_backgrounds(examples, backgrounds)
    _check_music(examples, music)
    return tuple(examples)


def build_eval_plan(
    splits: DatasetSplits,
    backgrounds: BackgroundBank,
    data: DataConfig,
    split: str,
    eval_seed: int = 0,
    snr_db: float | None = None,
) -> tuple[Example, ...]:
    """The plan for one evaluation pass. A pure function of its arguments.

    **There is no `epoch` parameter, and that is the point.** Val and test must be
    the same clips, the same silence offsets and the same noise on every run and
    in every epoch; an epoch that could reach them would make a validation curve
    a measurement of two moving things at once. A caller that wants variation has
    to change `eval_seed` deliberately.

    `snr_db` of None is the clean condition. A value mixes noise from **this
    split's** recordings at that exact SNR, which is what the sweep in
    `configs/base.yaml` walks. It reaches the speech examples only: the
    `_silence_` examples are identical across every row of the sweep, because
    they are built from a generator that `snr_db` is not part of.

    Augmentation is not applied: no time shift, no random SNR, no per-epoch
    redraw. An evaluation set that is augmented is not measuring the model on the
    data it claims to.
    """
    _check_eval_split(split, backgrounds)
    entries = splits.clips[split]
    rng = _generator("eval", split, eval_seed, snr_db)
    # Silence draws from its own generator, seeded without snr_db, because a
    # _silence_ example is never mixed at the eval SNR -- it is background at low
    # gain, and snr_db does not appear in its rendering. Sharing the speech
    # generator made the silence clips change at every row of the sweep, twice
    # over: the seed included snr_db, and the entry loop consumes no draws in the
    # clean condition against two per entry in a noisy one, so the stream sat
    # somewhere else entirely by the time silence was built. That moved roughly a
    # tenth of the evaluation set underneath the one axis the sweep isolates.
    silence_rng = _generator("eval-silence", split, eval_seed)

    examples = _eval_speech(entries, backgrounds, rng, snr_db)
    for _ in range(_silence_count(len(entries), data.silence_ratio)):
        name = backgrounds.names[int(silence_rng.integers(len(backgrounds.names)))]
        examples.append(
            Example(
                label_index=SILENCE_INDEX,
                background_name=name,
                background_offset=int(silence_rng.integers(backgrounds.length_of(name))),
                silence_gain=float(silence_rng.uniform(0.0, SILENCE_MAX_GAIN)),
            )
        )

    _check_backgrounds(examples, backgrounds)
    # Sorted by a stable key rather than shuffled: evaluation order is an output
    # too, and a metric computed over a shuffled list is only reproducible if the
    # shuffle is.
    return tuple(
        sorted(examples, key=lambda e: (e.clip_key is None, e.clip_key or "", e.label_index))
    )


def build_rejection_plan(
    splits: DatasetSplits,
    backgrounds: BackgroundBank,
    split: str,
    eval_seed: int = 0,
    snr_db: float | None = None,
) -> tuple[Example, ...]:
    """Every `_unknown_` clip in a split, thinned-out ones included, at one condition.

    The plan the `_unknown_` false-positive rate is measured on. The thinned
    twelve-class plan holds a few hundred unknown clips, which quantises the rate and
    puts a binomial interval of several points on it; the whole pool is an order of
    magnitude larger and already sits in the waveform cache.

    No `_silence_` and no targets: this pass measures one row of the confusion
    matrix. Top-1 stays on :func:`build_eval_plan`'s set, where it is comparable to
    published numbers. The same rules otherwise hold -- a pure function of its
    arguments, noise from this split's recordings only, no augmentation -- and the
    generator is named apart from `build_eval_plan`'s so neither plan's noise draws
    depend on the other's clip count.
    """
    _check_eval_split(split, backgrounds)
    rng = _generator("eval-rejection", split, eval_seed, snr_db)
    examples = _eval_speech(splits.unthinned_unknown(split), backgrounds, rng, snr_db)
    _check_backgrounds(examples, backgrounds)
    return tuple(sorted(examples, key=lambda e: (e.clip_key or "", e.label_index)))


def _check_eval_split(split: str, backgrounds: BackgroundBank) -> None:
    if split == _TRAIN:
        raise ValueError(
            "evaluation plans are for val and test; train draws per epoch via "
            "build_train_epoch"
        )
    if backgrounds.split != split:
        raise ValueError(
            f"evaluation of split {split!r} must draw noise from its own partition, "
            f"got {backgrounds.split!r}. Mixing train noise into an evaluation pass "
            "makes the noise-robustness number a memorisation score."
        )


def _eval_speech(
    entries: Sequence[ClipEntry],
    backgrounds: BackgroundBank,
    rng: np.random.Generator,
    snr_db: float | None,
) -> list[Example]:
    """Speech examples at one fixed condition: clean, or noise at exactly `snr_db`."""
    examples: list[Example] = []
    for entry in entries:
        if snr_db is None:
            examples.append(Example(label_index=entry.label_index, clip_key=entry.key))
            continue
        name = backgrounds.names[int(rng.integers(len(backgrounds.names)))]
        examples.append(
            Example(
                label_index=entry.label_index,
                clip_key=entry.key,
                background_name=name,
                background_offset=int(rng.integers(backgrounds.length_of(name))),
                snr_db=float(snr_db),
            )
        )
    return examples


def class_counts(examples: Sequence[Example]) -> dict[int, int]:
    """Examples per class index, for the manifest block of a results record."""
    counts: dict[int, int] = {}
    for example in examples:
        counts[example.label_index] = counts.get(example.label_index, 0) + 1
    return counts


def unknown_fraction(examples: Sequence[Example]) -> float:
    """Share of a plan that is `_unknown_`, for checking a composition at a glance."""
    from sentinel_kws.labels import LABEL_TO_INDEX

    if not examples:
        return 0.0
    unknown_index = LABEL_TO_INDEX[UNKNOWN_LABEL]
    return sum(1 for e in examples if e.label_index == unknown_index) / len(examples)
