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
from dataclasses import dataclass, field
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

#: Which split each `_background_noise_` recording belongs to, written out.
#:
#: Six recordings is an enumeration, not a sample, and hashing them produced 4/1/1
#: -- val on white noise alone and the whole SNR sweep measured against a single
#: exercise bike, so the validation curve predicted nothing about the test curve.
#: Each split now spans one synthetic stationary generator and one real
#: non-stationary recording, which is the only property that makes the three
#: conditions comparable to each other:
#:
#: - train: `doing_the_dishes` (real, non-stationary) + `pink_noise` (synthetic)
#: - val:   `running_tap` (real, broadband, near-stationary) + `white_noise`
#: - test:  `dude_miaowing` (real, sparse and highly non-stationary) +
#:          `exercise_bike` (real, periodic mechanical)
#:
#: Written out rather than derived. A rule that happens to produce this assignment
#: is a rule that will produce a different one the moment anything about the input
#: changes, and the assignment is the decision -- so it is stated, and
#: :func:`partition_background` refuses an archive it does not describe.
BACKGROUND_ASSIGNMENT: dict[str, tuple[str, ...]] = {
    "train": ("doing_the_dishes.wav", "pink_noise.wav"),
    "val": ("running_tap.wav", "white_noise.wav"),
    "test": ("dude_miaowing.wav", "exercise_bike.wav"),
}

#: Every recording the assignment covers, for checking an archive against it.
EXPECTED_BACKGROUND_FILES: frozenset[str] = frozenset(
    name for names in BACKGROUND_ASSIGNMENT.values() for name in names
)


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
    #: Unknown clips thinned out of val and test. Kept rather than discarded so
    #: the waveform cache can cover them: the cache then stays valid across seeds
    #: instead of needing a multi-gigabyte rebuild every time the draw moves.
    dropped_unknown: dict[str, tuple[ClipEntry, ...]] = field(default_factory=dict)

    def all_entries(self) -> tuple[ClipEntry, ...]:
        """Every clip the manifest touched, thinned-out unknowns included.

        This is what the waveform cache is built over. Caching only the selected
        clips would tie the cache to the seed, and a seed sweep would then pay
        for a full rebuild per seed.
        """
        seen: dict[str, ClipEntry] = {}
        for name in SPLIT_NAMES:
            for entry in (*self.clips[name], *self.dropped_unknown.get(name, ())):
                seen.setdefault(entry.key, entry)
        return tuple(seen[key] for key in sorted(seen))

    def unknown_pool(self, split: str) -> tuple[ClipEntry, ...]:
        """Every _unknown_ clip available in a split.

        For train this is the full pool, deliberately: the epoch sampler draws
        from it. For val and test it is the already-thinned set.
        """
        return tuple(e for e in self.clips[split] if e.label == UNKNOWN_LABEL)

    def unthinned_unknown(self, split: str) -> tuple[ClipEntry, ...]:
        """Every _unknown_ clip the split owns, including the ones thinning dropped.

        For the rejection pass, which measures the false-positive rate over the whole
        pool: the thinned set's few hundred clips cannot resolve a trend across SNR
        conditions. Read-only by construction -- it reads `dropped_unknown` and
        leaves `clips` alone, so the twelve-class composition the accuracy records
        were measured on does not move. Sorted by key, like every manifest list.
        """
        pool = (*self.unknown_pool(split), *self.dropped_unknown.get(split, ()))
        return tuple(sorted(pool, key=lambda e: e.key))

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

    The assignment is :data:`BACKGROUND_ASSIGNMENT`, written out. It replaces a
    hash-bucketed partition that gave 4/1/1: val held white noise alone and test
    held one exercise bike, so the sweep's headline number was a statement about a
    single stationary mechanical hum, and the validation curve -- measured against
    synthetic white noise -- predicted nothing about it. Two recordings per split,
    one synthetic and one real in each, is the best of the finitely many
    assignments of six files, and with six files the assignment is a decision to
    make once rather than a rule to compute.

    **An archive whose background set is not the expected six raises, naming the
    files.** Falling back to some other partition would be worse than crashing: a
    partition nobody chose still produces plausible accuracies, and the fact that
    the noise conditions had silently changed would not surface until somebody
    tried to reproduce a number and could not.
    """
    background_dir = root / BACKGROUND_DIRNAME
    if not background_dir.is_dir():
        raise FileNotFoundError(
            f"missing background noise directory at {background_dir}. "
            "_silence_ clips and the SNR sweep both depend on it."
        )
    found = {path.name: path for path in background_dir.glob("*.wav")}
    missing = sorted(EXPECTED_BACKGROUND_FILES - set(found))
    unexpected = sorted(set(found) - EXPECTED_BACKGROUND_FILES)
    if missing or unexpected:
        raise ValueError(
            f"background recordings in {background_dir} do not match the partition "
            f"this project is built on (see splits.BACKGROUND_ASSIGNMENT and "
            f"DATASET.md): missing {missing}, unexpected {unexpected}. Assigning an "
            "archive this code has not been told how to split would change the noise "
            "conditions of every reported number without changing anything visible."
        )

    return {
        name: tuple(found[filename] for filename in sorted(BACKGROUND_ASSIGNMENT[name]))
        for name in SPLIT_NAMES
    }


def _subsample_unknown(
    entries: Sequence[ClipEntry], unknown_ratio: float, seed: int, split: str
) -> tuple[tuple[ClipEntry, ...], tuple[ClipEntry, ...]]:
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

    Returns `(kept, dropped)`. The dropped clips are not discarded: the waveform
    cache stores them too, so changing the seed does not invalidate the cache.
    """
    if not 0.0 <= unknown_ratio < 1.0:
        raise ValueError(f"unknown_ratio must be in [0, 1), got {unknown_ratio}")

    targets = [entry for entry in entries if entry.label != UNKNOWN_LABEL]
    unknowns = sorted(
        (entry for entry in entries if entry.label == UNKNOWN_LABEL), key=lambda e: e.key
    )
    if not unknowns:
        return tuple(sorted(entries, key=lambda e: e.key)), ()

    wanted = int(round(unknown_ratio * len(targets) / (1.0 - unknown_ratio)))
    keep_count = max(1, min(len(unknowns), wanted))
    rng = random.Random(_stable_hash(f"{seed}:{split}"))
    kept = rng.sample(unknowns, keep_count)
    kept_keys = {entry.key for entry in kept}
    dropped = tuple(entry for entry in unknowns if entry.key not in kept_keys)
    return tuple(sorted([*targets, *kept], key=lambda e: e.key)), dropped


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
    val_kept, val_dropped = _subsample_unknown(assignments["val"], unknown_ratio, seed, "val")
    test_kept, test_dropped = _subsample_unknown(
        assignments["test"], unknown_ratio, seed, "test"
    )
    clips = {
        "train": tuple(sorted(assignments["train"], key=lambda e: e.key)),
        "val": val_kept,
        "test": test_kept,
    }
    dropped_unknown = {"train": (), "val": val_dropped, "test": test_dropped}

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
        dropped_unknown=dropped_unknown,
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


def manifest_hash(splits: DatasetSplits) -> str:
    """Identity of a split assignment, for the provenance block of results JSON.

    Covers every clip in every split, its class, and the background partition, so
    two runs claiming the same manifest really saw the same data. The seed and
    the unknown ratio are included through their effect on the val and test clip
    lists rather than as separate inputs, so the hash changes exactly when the
    data does.

    This is **not** the hash the waveform cache validates against -- see
    :func:`cache_hash`, which covers the stored bytes instead.
    """
    digest = hashlib.sha256()
    for name in SPLIT_NAMES:
        digest.update(f"split:{name}\n".encode())
        for entry in splits.clips[name]:
            digest.update(f"{entry.key}:{entry.label_index}\n".encode())
        for path in splits.background[name]:
            digest.update(f"bg:{path.name}\n".encode())
    return digest.hexdigest()


def cache_hash(splits: DatasetSplits, sample_rate: int, clip_samples: int) -> str:
    """Identity of the *bytes* a waveform cache built from these splits holds.

    Covers the clip keys stored, the background recordings, and the audio
    geometry. It deliberately does not depend on which split a clip landed in or
    on the seed: neither changes a single stored sample, and tying a
    multi-gigabyte cache to the seed would make a three-seed sweep rebuild it
    three times.

    What it does catch is the case that matters -- a cache built from a different
    dataset, a different sample rate, or a different clip length being served to
    the current splits.

    The background recordings are hashed as one globally sorted set rather than
    walked split by split, for the same reason. Which split a recording is assigned
    to does not change a single stored sample, and iterating per split made the
    digest depend on the assignment: re-partitioning the six recordings invalidated
    a multi-gigabyte cache holding byte-identical audio.
    """
    digest = hashlib.sha256()
    digest.update(f"sample_rate={sample_rate};clip_samples={clip_samples}\n".encode())
    for entry in splits.all_entries():
        digest.update(f"{entry.key}\n".encode())
    for filename in sorted(
        path.name for name in SPLIT_NAMES for path in splits.background[name]
    ):
        digest.update(f"bg:{filename}\n".encode())
    return digest.hexdigest()
