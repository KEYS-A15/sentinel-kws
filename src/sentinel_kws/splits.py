"""Speaker-disjoint train/val/test splits for Speech Commands v0.02.

This module reads **paths only** and never opens a waveform. That keeps split
construction fast enough to run at the top of every job, and testable against a
tree of empty files without the 2 GB archive on disk.

The split policy is the shipped `validation_list.txt` and `testing_list.txt`,
used verbatim. Those files partition clips by a hash of the speaker id, and that
is the property the whole project rests on:

    A random split, even a seeded one, puts the same voice in train and test.
    Speakers contributed many utterances each, so the model gets credit for
    recognising a voice rather than a word. Reported accuracy rises by several
    points and the model degrades on deployment, where every speaker is unseen.

Nothing here trusts that property: speaker ids are parsed out of the filenames
and disjointness is asserted before the splits are returned.

Paths from the official lists are POSIX-relative (`yes/0a7c..._nohash_0.wav`).
They are parsed with :class:`PurePosixPath` and rejoined through `pathlib`, so no
separator is ever written literally — development is on Windows, deployment on
Linux, and the repo this replaces was broken by exactly that.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from sentinel_kws.labels import (
    TARGET_WORDS,
    UNKNOWN_LABEL,
    index_for_directory,
    label_for_directory,
)

#: Split names in a fixed order, used as dictionary keys and in results JSON.
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

BACKGROUND_DIRNAME = "_background_noise_"
VALIDATION_LIST = "validation_list.txt"
TESTING_LIST = "testing_list.txt"

_SPEAKER_SEPARATOR = "_nohash_"

#: Fraction of background recordings routed to val and test respectively. The
#: remainder trains. Bucketed on a hash of the filename rather than on position,
#: so adding a seventh recording does not reshuffle the first six.
_BACKGROUND_BUCKETS = 100
_BACKGROUND_VAL_CUTOFF = 15
_BACKGROUND_TEST_CUTOFF = 30


@dataclass(frozen=True)
class ClipEntry:
    """One clip, identified by path and already resolved to a class.

    Frozen because a manifest that mutates after the disjointness check has been
    run is a manifest whose check means nothing.
    """

    path: Path
    key: str  # POSIX-relative path, the identity used by the official lists
    word: str  # the recorded word, e.g. "bed" -- not the class
    label: str  # one of the twelve classes
    label_index: int
    speaker: str


@dataclass(frozen=True)
class DatasetSplits:
    """Clips and background recordings for each split."""

    root: Path
    seed: int
    clips: dict[str, tuple[ClipEntry, ...]]
    background: dict[str, tuple[Path, ...]]
    #: The unknown fraction val and test were thinned to, and the fraction the
    #: train sampler must draw its epoch pool down to. Carried here so a consumer
    #: cannot read the full train pool as if it were already balanced.
    unknown_ratio: float = 0.1

    def unknown_pool(self, split: str) -> tuple[ClipEntry, ...]:
        """Every _unknown_ clip available in a split.

        For train this is the full pool, deliberately: the epoch sampler draws
        from it. For val and test it is the already-thinned set.
        """
        return tuple(e for e in self.clips[split] if e.label == UNKNOWN_LABEL)

    def targets(self, split: str) -> tuple[ClipEntry, ...]:
        """Every target-word clip in a split."""
        return tuple(e for e in self.clips[split] if e.label != UNKNOWN_LABEL)

    def speakers(self, split: str) -> frozenset[str]:
        return frozenset(entry.speaker for entry in self.clips[split])

    def counts(self, split: str) -> dict[str, int]:
        """Clip count per class label, for the manifest section of results JSON."""
        counts: dict[str, int] = {}
        for entry in self.clips[split]:
            counts[entry.label] = counts.get(entry.label, 0) + 1
        return counts


def speaker_id_from_filename(filename: str) -> str:
    """Extract the speaker id, the segment before `_nohash_`.

    Raises on anything it cannot parse rather than falling back to the whole
    filename or an empty string. A silently wrong speaker id defeats the
    disjointness check, which is the only thing making the reported accuracy an
    estimate of performance on unseen speakers.
    """
    stem = PurePosixPath(filename).name
    if _SPEAKER_SEPARATOR not in stem:
        raise ValueError(
            f"cannot parse a speaker id from {filename!r}: "
            f"expected a {_SPEAKER_SEPARATOR!r} segment"
        )
    speaker = stem.split(_SPEAKER_SEPARATOR, 1)[0]
    if not speaker:
        raise ValueError(f"cannot parse a speaker id from {filename!r}: empty speaker segment")
    return speaker


def _stable_hash(text: str) -> int:
    """Order-independent, process-independent hash.

    `hash()` is salted per process, so a split built with it would differ between
    runs of the same command.
    """
    return int.from_bytes(hashlib.sha1(text.encode("utf-8")).digest()[:8], "big")


def _read_official_list(root: Path, name: str) -> list[str]:
    """Read one of the shipped split lists as POSIX-relative keys."""
    list_path = root / name
    if not list_path.is_file():
        raise FileNotFoundError(
            f"missing official split list {name!r} at {list_path}. "
            "Splits must come from the shipped lists, not from a re-split."
        )
    keys = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if entry:
            keys.append(PurePosixPath(entry).as_posix())
    return keys


def _entry_for_key(root: Path, key: str) -> ClipEntry:
    relative = PurePosixPath(key)
    parts = relative.parts
    if len(parts) != 2:
        raise ValueError(f"expected a '<word>/<file>.wav' path, got {key!r}")
    word = parts[0]
    label = label_for_directory(word)
    return ClipEntry(
        path=root.joinpath(*parts),
        key=key,
        word=word,
        label=label,
        label_index=index_for_directory(word),
        speaker=speaker_id_from_filename(parts[1]),
    )


def _discover_clip_keys(root: Path) -> list[str]:
    """Every `<word>/<file>.wav` under the dataset root, as POSIX keys."""
    keys = []
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if word_dir.name == BACKGROUND_DIRNAME:
            continue
        for wav in sorted(word_dir.glob("*.wav")):
            keys.append(PurePosixPath(word_dir.name, wav.name).as_posix())
    return keys


def partition_background(root: Path) -> dict[str, tuple[Path, ...]]:
    """Partition the `_background_noise_` recordings across splits, by file.

    Noise mixed into a validation clip must never have been mixed into a training
    clip, or the SNR sweep measures memorisation of six specific recordings
    instead of robustness to noise.

    Assignment buckets a hash of the filename, so it is independent of directory
    order and stable when a recording is added. Because hashing alone cannot
    guarantee coverage of three splits from six files, an empty split is filled
    deterministically from the lowest-hashed training recording — every split is
    guaranteed at least one.
    """
    background_dir = root / BACKGROUND_DIRNAME
    if not background_dir.is_dir():
        raise FileNotFoundError(
            f"missing background noise directory at {background_dir}. "
            "_silence_ clips and the SNR sweep both depend on it."
        )
    files = sorted(background_dir.glob("*.wav"), key=lambda p: p.name)
    if len(files) < len(SPLIT_NAMES):
        raise ValueError(
            f"need at least {len(SPLIT_NAMES)} background recordings to give every "
            f"split one, found {len(files)} in {background_dir}"
        )

    assigned: dict[str, list[Path]] = {name: [] for name in SPLIT_NAMES}
    for path in files:
        bucket = _stable_hash(path.name) % _BACKGROUND_BUCKETS
        if bucket < _BACKGROUND_VAL_CUTOFF:
            assigned["val"].append(path)
        elif bucket < _BACKGROUND_TEST_CUTOFF:
            assigned["test"].append(path)
        else:
            assigned["train"].append(path)

    for name in SPLIT_NAMES:
        if assigned[name]:
            continue
        donor = max(
            (split for split in SPLIT_NAMES if len(assigned[split]) > 1),
            key=lambda split: (len(assigned[split]), split),
            default=None,
        )
        if donor is None:
            raise ValueError(
                f"cannot give split {name!r} a background recording without emptying "
                "another split"
            )
        moved = min(assigned[donor], key=lambda p: _stable_hash(p.name))
        assigned[donor].remove(moved)
        assigned[name].append(moved)

    return {
        name: tuple(sorted(assigned[name], key=lambda p: p.name)) for name in SPLIT_NAMES
    }


def _subsample_unknown(
    entries: Sequence[ClipEntry], unknown_ratio: float, seed: int, split: str
) -> tuple[ClipEntry, ...]:
    """Thin `_unknown_` down to roughly `unknown_ratio` of the split.

    25 non-target words against 10 targets makes unknown about 70% of the clips,
    and the cheapest way to minimise the loss is then to answer "unknown" to
    everything.

    Subsampling happens **inside an already-built split**, so it cannot move a
    clip across a split boundary and cannot disturb speaker disjointness. The
    seed is mixed with the split name so the three splits do not draw the same
    positions, and it affects nothing else: the target-word clips of a split are
    identical across seeds.

    At least one unknown clip is always kept; a split with none cannot measure
    rejection at all.
    """
    if not 0.0 <= unknown_ratio < 1.0:
        raise ValueError(f"unknown_ratio must be in [0, 1), got {unknown_ratio}")

    targets = [entry for entry in entries if entry.label != UNKNOWN_LABEL]
    unknowns = sorted(
        (entry for entry in entries if entry.label == UNKNOWN_LABEL), key=lambda e: e.key
    )
    if not unknowns:
        return tuple(sorted(entries, key=lambda e: e.key))

    wanted = int(round(unknown_ratio * len(targets) / (1.0 - unknown_ratio)))
    keep_count = max(1, min(len(unknowns), wanted))
    rng = random.Random(_stable_hash(f"{seed}:{split}"))
    kept = rng.sample(unknowns, keep_count)
    return tuple(sorted([*targets, *kept], key=lambda e: e.key))


def _assert_speaker_disjoint(clips: dict[str, tuple[ClipEntry, ...]]) -> None:
    speakers = {name: {entry.speaker for entry in entries} for name, entries in clips.items()}
    for i, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[i + 1 :]:
            shared = speakers[left] & speakers[right]
            if shared:
                sample = sorted(shared)[:5]
                raise ValueError(
                    f"speaker leakage between {left!r} and {right!r}: "
                    f"{len(shared)} shared speaker(s), e.g. {sample}"
                )


def _assert_class_coverage(clips: dict[str, tuple[ClipEntry, ...]]) -> None:
    for name in SPLIT_NAMES:
        present = {entry.label for entry in clips[name]}
        missing = [word for word in TARGET_WORDS if word not in present]
        if missing:
            raise ValueError(f"split {name!r} is missing target word(s) {missing}")
        if UNKNOWN_LABEL not in present:
            raise ValueError(f"split {name!r} contains no {UNKNOWN_LABEL} clips")


def _assert_background_disjoint(background: dict[str, tuple[Path, ...]]) -> None:
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        if not background[name]:
            raise ValueError(f"split {name!r} has no background recording")
        for path in background[name]:
            previous = seen.get(path.name)
            if previous is not None:
                raise ValueError(
                    f"background recording {path.name!r} appears in both "
                    f"{previous!r} and {name!r}"
                )
            seen[path.name] = name


def build_splits(
    root: Path | str,
    seed: int = 0,
    unknown_ratio: float = 0.1,
) -> DatasetSplits:
    """Build speaker-disjoint splits from the shipped official lists.

    Every listed clip must exist on disk. A missing file is an error rather than
    a skip: silently dropping it shrinks the test set and makes the reported
    accuracy a number measured on an unknown subset.
    """
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {dataset_root}")

    validation_keys = _read_official_list(dataset_root, VALIDATION_LIST)
    testing_keys = _read_official_list(dataset_root, TESTING_LIST)

    validation_set = set(validation_keys)
    testing_set = set(testing_keys)
    overlap = validation_set & testing_set
    if overlap:
        raise ValueError(
            f"{VALIDATION_LIST} and {TESTING_LIST} overlap on {len(overlap)} path(s), "
            f"e.g. {sorted(overlap)[:5]}. The official lists must partition."
        )

    discovered = _discover_clip_keys(dataset_root)
    discovered_set = set(discovered)
    missing = sorted((validation_set | testing_set) - discovered_set)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} path(s) listed in the official split lists are absent "
            f"from {dataset_root}, e.g. {missing[:5]}"
        )

    assignments: dict[str, list[ClipEntry]] = {name: [] for name in SPLIT_NAMES}
    for key in discovered:
        entry = _entry_for_key(dataset_root, key)
        if key in validation_set:
            assignments["val"].append(entry)
        elif key in testing_set:
            assignments["test"].append(entry)
        else:
            assignments["train"].append(entry)

    if not 0.0 <= unknown_ratio < 1.0:
        raise ValueError(f"unknown_ratio must be in [0, 1), got {unknown_ratio}")

    # Train keeps the WHOLE unknown pool in the manifest and thins it per epoch
    # instead, so a training run sees a different 10% of the 25 non-target words
    # every epoch rather than the same fixed slice for all 30. Val and test are
    # thinned once, here, because an evaluation set that changes between runs is
    # not an evaluation set.
    clips = {
        "train": tuple(sorted(assignments["train"], key=lambda e: e.key)),
        "val": _subsample_unknown(assignments["val"], unknown_ratio, seed, "val"),
        "test": _subsample_unknown(assignments["test"], unknown_ratio, seed, "test"),
    }

    _assert_speaker_disjoint(clips)
    _assert_class_coverage(clips)
    background = partition_background(dataset_root)
    _assert_background_disjoint(background)

    return DatasetSplits(
        root=dataset_root,
        seed=seed,
        clips=clips,
        background=background,
        unknown_ratio=unknown_ratio,
    )


def summarize(splits: DatasetSplits) -> dict[str, dict[str, object]]:
    """Split sizes and per-class counts, for the manifest block of results JSON.

    A results file that does not record which manifest produced it cannot be
    checked later, so this travels with every number.
    """
    return {
        name: {
            "clips": len(splits.clips[name]),
            "speakers": len(splits.speakers(name)),
            "per_class": splits.counts(name),
            "background": [path.name for path in splits.background[name]],
        }
        for name in SPLIT_NAMES
    }


def iter_clips(
    splits: DatasetSplits, names: Iterable[str] | None = None
) -> Iterable[ClipEntry]:
    """Iterate clips across the named splits, in split order."""
    for name in names if names is not None else SPLIT_NAMES:
        if name not in splits.clips:
            raise KeyError(f"unknown split {name!r}, expected one of {SPLIT_NAMES}")
        yield from splits.clips[name]
