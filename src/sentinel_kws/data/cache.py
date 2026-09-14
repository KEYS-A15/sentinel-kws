"""Waveform cache: decode once, memmap thereafter.

Speech Commands is ~105k individual WAV files. Decoding them per epoch makes the
loader the bottleneck and puts the run at the mercy of filesystem latency, which
varies between machines and makes a training-time measurement unreproducible.
This module decodes once into a single int16 memmap with a sidecar index.

Decisions this file makes, and what each guards against:

- **int16, not float32.** Half the bytes, and it is what was recorded -- storing
  float32 would round every sample on write for no gain. Conversion to float
  happens on read, at the point of use.
- **One memmap, not one file per clip.** 105k small reads per epoch is a syscall
  storm; one strided read is not. It also means the OS page cache, not this code,
  decides what stays in RAM.
- **The index is written last.** A crash mid-build leaves a partial waveform
  file with no index, and the next run rebuilds. Writing the index first would leave a
  cache that looks complete and is not.
- **Rebuild is idempotent.** A matching index means the work is done; nothing is
  rewritten.
- **A cache that does not cover the current splits is refused, not patched.**
  Serving a clip the manifest did not ask for -- or silently skipping one it did
  -- makes the evaluation set something other than what the results JSON claims.

numpy and the standard library only: the cache builder and the on-device reader
share this code, and a torch import here would be dead weight on both.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sentinel_kws import audio
from sentinel_kws.data import wavio
from sentinel_kws.splits import (
    SPLIT_NAMES,
    ClipEntry,
    DatasetSplits,
    cache_hash,
    manifest_hash,
)

#: Bumped when the on-disk layout changes in a way older caches cannot satisfy.
CACHE_FORMAT_VERSION = 1

WAVEFORM_FILENAME = "waveforms.npy"
INDEX_FILENAME = "index.json"
BACKGROUND_DIRNAME = "background"

STORED_DTYPE = np.int16


@dataclass(frozen=True)
class CacheIndex:
    """The sidecar: what the memmap holds and what it was built from."""

    version: int
    cache_hash: str
    manifest_hash: str
    sample_rate: int
    clip_samples: int
    keys: tuple[str, ...]
    background: dict[str, int]

    def __repr__(self) -> str:
        """Counts and hashes, never the key list.

        The dataclass default prints all 105,829 clip keys. A cache index reaches a
        traceback whenever a mismatch is raised -- which is the moment the index is
        most worth reading -- and a repr that floods the terminal with a hundred
        thousand paths makes the exception message itself unfindable. What a reader
        needs there is how much is in the cache and which manifest it was built
        from, so that is what this prints.
        """
        return (
            f"CacheIndex(version={self.version}, clips={len(self.keys)}, "
            f"background={len(self.background)}, sample_rate={self.sample_rate}, "
            f"clip_samples={self.clip_samples}, cache_hash={self.cache_hash[:12]!r}, "
            f"manifest_hash={self.manifest_hash[:12]!r})"
        )

    def row_of(self) -> dict[str, int]:
        return {key: row for row, key in enumerate(self.keys)}

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "cache_hash": self.cache_hash,
            "manifest_hash": self.manifest_hash,
            "sample_rate": self.sample_rate,
            "clip_samples": self.clip_samples,
            "keys": list(self.keys),
            "background": dict(self.background),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> CacheIndex:
        missing = sorted(
            {
                "version",
                "cache_hash",
                "manifest_hash",
                "sample_rate",
                "clip_samples",
                "keys",
                "background",
            }
            - set(payload)
        )
        if missing:
            raise ValueError(f"cache index is missing field(s) {missing}")
        return cls(
            version=int(payload["version"]),
            cache_hash=str(payload["cache_hash"]),
            manifest_hash=str(payload["manifest_hash"]),
            sample_rate=int(payload["sample_rate"]),
            clip_samples=int(payload["clip_samples"]),
            keys=tuple(payload["keys"]),
            background={str(k): int(v) for k, v in payload["background"].items()},
        )


def _index_path(cache_dir: Path) -> Path:
    return cache_dir / INDEX_FILENAME


def _waveform_path(cache_dir: Path) -> Path:
    return cache_dir / WAVEFORM_FILENAME


def _background_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / BACKGROUND_DIRNAME / f"{name}.npy"


def read_index(cache_dir: Path) -> CacheIndex | None:
    """Read the sidecar, or None when no completed build is present."""
    path = _index_path(cache_dir)
    if not path.is_file():
        return None
    return CacheIndex.from_dict(json.loads(path.read_text(encoding="utf-8")))


def load_clip(entry: ClipEntry, sample_rate: int, clip_samples: int) -> np.ndarray:
    """Decode one clip to exactly `clip_samples` int16 samples.

    Centre padding, not end padding: many clips are shorter than a second, and
    end-padding all of them puts the word at t=0 in every training example, after
    which the model misses words spoken late in a streaming window. See
    `audio.pad_or_trim`.

    int16 values round-trip exactly through float32 (they need 15 bits, float32
    carries 24), so reusing the tested float padding loses nothing.
    """
    samples = wavio.read_wav_checked(entry.path, sample_rate)
    fitted = audio.pad_or_trim(samples, clip_samples, mode="center")
    return fitted.astype(STORED_DTYPE)


def build_cache(
    splits: DatasetSplits,
    cache_dir: Path | str,
    sample_rate: int,
    clip_samples: int,
    force: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> CacheIndex:
    """Decode the manifest into `cache_dir`. Idempotent.

    Returns immediately when a completed cache already covers these splits, so
    the call can sit unconditionally at the top of every job.
    """
    directory = Path(cache_dir)
    expected_hash = cache_hash(splits, sample_rate, clip_samples)

    if not force:
        existing = read_index(directory)
        if (
            existing is not None
            and existing.version == CACHE_FORMAT_VERSION
            and existing.cache_hash == expected_hash
            and _waveform_path(directory).is_file()
        ):
            return existing

    entries = splits.all_entries()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / BACKGROUND_DIRNAME).mkdir(parents=True, exist_ok=True)

    # Remove any previous index first: from here until the new one is written the
    # cache is incomplete, and a stale index would describe it as finished.
    _index_path(directory).unlink(missing_ok=True)

    memmap = np.lib.format.open_memmap(
        _waveform_path(directory),
        mode="w+",
        dtype=STORED_DTYPE,
        shape=(len(entries), clip_samples),
    )
    try:
        for row, entry in enumerate(entries):
            memmap[row] = load_clip(entry, sample_rate, clip_samples)
            if progress is not None:
                progress(row + 1, len(entries))
        memmap.flush()
    finally:
        del memmap

    background_lengths: dict[str, int] = {}
    for name in SPLIT_NAMES:
        for path in splits.background[name]:
            samples = wavio.read_wav_checked(path, sample_rate)
            if samples.size < clip_samples:
                raise ValueError(
                    f"background recording {path} is shorter than one clip "
                    f"({samples.size} < {clip_samples} samples): it cannot supply "
                    "a noise segment"
                )
            np.save(_background_path(directory, path.stem), samples.astype(STORED_DTYPE))
            background_lengths[path.stem] = int(samples.size)

    index = CacheIndex(
        version=CACHE_FORMAT_VERSION,
        cache_hash=expected_hash,
        manifest_hash=manifest_hash(splits),
        sample_rate=sample_rate,
        clip_samples=clip_samples,
        keys=tuple(entry.key for entry in entries),
        background=background_lengths,
    )
    _index_path(directory).write_text(
        json.dumps(index.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    return index


class WaveformCache:
    """Read-only view over a built cache."""

    def __init__(self, cache_dir: Path | str, index: CacheIndex) -> None:
        self._dir = Path(cache_dir)
        self._index = index
        self._row_of = index.row_of()
        self._waveforms = np.load(_waveform_path(self._dir), mmap_mode="r")
        if self._waveforms.shape != (len(index.keys), index.clip_samples):
            raise ValueError(
                f"cache at {self._dir} holds {self._waveforms.shape} samples but its "
                f"index describes {(len(index.keys), index.clip_samples)}"
            )

    @classmethod
    def open(
        cls,
        cache_dir: Path | str,
        splits: DatasetSplits,
        sample_rate: int,
        clip_samples: int,
    ) -> WaveformCache:
        """Open a cache, refusing one that does not match the current splits.

        A mismatch is an error rather than a silent rebuild: rebuilding here would
        turn a config typo into an hour of decoding, and serving anyway would make
        the evaluation set something other than what the results JSON records.
        """
        directory = Path(cache_dir)
        index = read_index(directory)
        if index is None:
            raise FileNotFoundError(
                f"no completed waveform cache at {directory}; run build_cache first"
            )
        if index.version != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"cache at {directory} is format version {index.version}, this build "
                f"expects {CACHE_FORMAT_VERSION}: rebuild with force=True"
            )
        expected = cache_hash(splits, sample_rate, clip_samples)
        if index.cache_hash != expected:
            raise ValueError(
                f"cache at {directory} was built for a different manifest "
                f"(cache_hash {index.cache_hash[:12]}, splits need {expected[:12]}): "
                "rebuild with force=True rather than serving stale audio"
            )
        return cls(directory, index)

    @property
    def index(self) -> CacheIndex:
        return self._index

    @property
    def directory(self) -> Path:
        """Where this cache lives, so a caller can open its BackgroundBank.

        Public because the training loop is handed a cache and has to build the
        per-split background banks itself; reaching into a private attribute to do
        it would make the one path that enforces noise disjointness depend on an
        implementation detail.
        """
        return self._dir

    @property
    def clip_samples(self) -> int:
        return self._index.clip_samples

    @property
    def sample_rate(self) -> int:
        return self._index.sample_rate

    def __len__(self) -> int:
        return len(self._index.keys)

    def __contains__(self, key: str) -> bool:
        return key in self._row_of

    def waveform(self, key: str) -> np.ndarray:
        """One clip as float32 in [-1, 1), always a fresh array.

        A copy, not a view on the memmap: callers augment in place, and an
        in-place write through a memmap view would corrupt the cache on disk.
        """
        row = self._row_of.get(key)
        if row is None:
            raise KeyError(f"clip {key!r} is not in the cache at {self._dir}")
        return wavio.int16_to_float32(np.asarray(self._waveforms[row]))

    def waveforms(self, keys: Iterable[str]) -> np.ndarray:
        """A batch of clips, shape `(n, clip_samples)`."""
        stacked = [self.waveform(key) for key in keys]
        if not stacked:
            return np.zeros((0, self.clip_samples), dtype=np.float32)
        return np.stack(stacked)


class BackgroundBank:
    """The background recordings of one split, in memory.

    Held per split, and constructed only from `splits.background[split]`. The
    partition is what keeps noise mixed into a validation clip from having been
    mixed into a training clip; loading them all into one pool would undo it in a
    single line, so there is no all-splits constructor to reach for.
    """

    def __init__(self, recordings: dict[str, np.ndarray], split: str) -> None:
        if not recordings:
            raise ValueError(f"split {split!r} has no background recordings")
        self._recordings = recordings
        self._split = split
        self._names = tuple(sorted(recordings))

    @classmethod
    def open(cls, cache_dir: Path | str, splits: DatasetSplits, split: str) -> BackgroundBank:
        directory = Path(cache_dir)
        if split not in splits.background:
            raise KeyError(f"unknown split {split!r}, expected one of {SPLIT_NAMES}")
        recordings = {}
        for path in splits.background[split]:
            stored = _background_path(directory, path.stem)
            if not stored.is_file():
                raise FileNotFoundError(
                    f"background recording {path.stem!r} is missing from the cache at "
                    f"{directory}; rebuild with force=True"
                )
            recordings[path.stem] = np.load(stored)
        return cls(recordings, split)

    @property
    def split(self) -> str:
        return self._split

    @property
    def names(self) -> tuple[str, ...]:
        """Recording names available to this split, in a fixed order.

        Sorted rather than filesystem order, so a sampler that indexes into this
        tuple draws the same recording on every machine.
        """
        return self._names

    def __len__(self) -> int:
        return len(self._recordings)

    def length_of(self, name: str) -> int:
        return int(self._raw(name).size)

    def _raw(self, name: str) -> np.ndarray:
        recording = self._recordings.get(name)
        if recording is None:
            raise KeyError(
                f"background recording {name!r} is not in the {self._split!r} split "
                f"(it has {self._names}). Drawing noise from another split's "
                "recordings would leak held-out noise into training."
            )
        return recording

    def segment(self, name: str, offset: int, length: int) -> np.ndarray:
        """A float32 slice of one recording, tiled if the recording is short.

        The offset is an argument rather than drawn here: the sampler resolves
        every random choice up front, which is what makes rendering a pure
        function and an evaluation pass byte-reproducible.
        """
        if length <= 0:
            raise ValueError(f"length must be positive, got {length}")
        recording = self._raw(name)
        if offset < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        if recording.size < length:
            repeats = -(-length // recording.size)
            recording = np.tile(recording, repeats)
        start = offset % recording.size
        if start + length > recording.size:
            # Wrap rather than clamp: clamping would make high offsets collapse
            # onto the same final segment and over-sample the tail of every file.
            recording = np.concatenate([recording, recording])
        return wavio.int16_to_float32(recording[start : start + length])
