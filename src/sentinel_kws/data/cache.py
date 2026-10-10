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
- **Two digests, and they answer different questions.**
  `source_archive_sha256` says *which archive these clips were decoded from*: it
  is checked against :data:`EXPECTED_ARCHIVE_SHA256` at build time, and every
  extracted file decoded is checked against its archive member, so a cache built
  from some other download of "Speech Commands" -- or from an edited tree beside
  the right tarball -- is refused rather than served. `stored_bytes_sha256` says
  only *that the stored bytes have not moved since the build*: it is corruption
  detection, and it would be equally valid on a cache decoded from the wrong
  archive. Neither substitutes for the other, and
  the field names are deliberately not interchangeable.
- **The byte digest is never verified on open.** Hashing three gigabytes on every
  `sentinel train` and `sentinel eval` would be a visible tax on every job to
  answer a question that is almost always "yes". `sentinel data cache --verify`
  asks it deliberately.

numpy and the standard library only: the cache builder and the on-device reader
share this code, and a torch import here would be dead weight on both.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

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
#:
#: Deliberately not bumped when the digest fields were added. An index written
#: before them is still a usable cache; it simply cannot say where it came from, and
#: it loads as `unverified` with no byte digest rather than being refused. Forcing a
#: multi-gigabyte rebuild to acquire a field would have been a worse answer than
#: saying plainly that the field is missing.
CACHE_FORMAT_VERSION = 1

#: SHA-256 of the Speech Commands v0.02 archive this project is built against, as
#: recorded in `DATASET.md`. A build checks the archive against it and refuses a
#: mismatch: an archive that is not this one changes what every reported number was
#: measured on, and "speech_commands_v0.02.tar.gz" is a filename, not an identity.
EXPECTED_ARCHIVE_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"

#: What `source_archive_origin` may say. `verified` means the archive was present at
#: build time and matched :data:`EXPECTED_ARCHIVE_SHA256`. `unverified` means it was
#: not there to check -- the clips may be from the right archive or not, and this
#: index cannot tell you which. The value is always written, because an absent field
#: reads as "nobody thought about it" rather than as "unknown".
ARCHIVE_VERIFIED = "verified"
ARCHIVE_UNVERIFIED = "unverified"

#: Rows hashed per update when digesting the stored clips. A whole 3 GiB array does
#: not want to be one `tobytes()`.
_DIGEST_CHUNK_ROWS = 512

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
    #: Which archive the clips were decoded from, when it could be checked.
    source_archive_sha256: str | None = None
    #: Whether that check happened. See :data:`ARCHIVE_VERIFIED`.
    source_archive_origin: str = ARCHIVE_UNVERIFIED
    #: That the stored bytes have not changed since the build. Says nothing about
    #: where they came from.
    stored_bytes_sha256: str | None = None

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
            f"manifest_hash={self.manifest_hash[:12]!r}, "
            f"source_archive_origin={self.source_archive_origin!r})"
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
            "source_archive_sha256": self.source_archive_sha256,
            "source_archive_origin": self.source_archive_origin,
            "stored_bytes_sha256": self.stored_bytes_sha256,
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
            # Absent in an index written before these fields. Such a cache is
            # readable and its origin is genuinely unknown, which is what it then
            # says -- rather than being refused, or silently reading as verified.
            source_archive_sha256=(
                str(payload["source_archive_sha256"])
                if payload.get("source_archive_sha256")
                else None
            ),
            source_archive_origin=str(
                payload.get("source_archive_origin", ARCHIVE_UNVERIFIED)
            ),
            stored_bytes_sha256=(
                str(payload["stored_bytes_sha256"])
                if payload.get("stored_bytes_sha256")
                else None
            ),
        )


#: `(done, total)` for one phase of a long read; display only.
Ticker = Callable[[int, int], None]


def _phase(progress: Callable[[str, int, int], None] | None, name: str) -> Ticker | None:
    if progress is None:
        return None
    return lambda done, total: progress(name, done, total)


def file_sha256(
    path: Path | str, chunk_bytes: int = 8 << 20, progress: Ticker | None = None
) -> str:
    """SHA-256 of a file, read in chunks. For the archive, which is gigabytes."""
    digest = hashlib.sha256()
    size = Path(path).stat().st_size
    done = 0
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, size)
    return digest.hexdigest()


def stored_bytes_sha256(cache_dir: Path | str, progress: Ticker | None = None) -> str:
    """SHA-256 of the stored clips, in index order.

    Corruption detection and nothing more: it attests that the bytes are the bytes
    the build wrote, not that the build decoded the right archive. See
    :data:`EXPECTED_ARCHIVE_SHA256` for the question this one does not answer.
    """
    array = np.load(_waveform_path(Path(cache_dir)), mmap_mode="r")
    digest = hashlib.sha256()
    for start in range(0, len(array), _DIGEST_CHUNK_ROWS):
        chunk = array[start : start + _DIGEST_CHUNK_ROWS]
        digest.update(np.ascontiguousarray(chunk).tobytes())
        if progress is not None:
            progress(min(start + _DIGEST_CHUNK_ROWS, len(array)), len(array))
    return digest.hexdigest()


def default_archive_path(splits: DatasetSplits) -> Path:
    """Where the archive is expected to sit: beside the extracted tree it produced."""
    root = Path(splits.root)
    return root.with_name(root.name + ".tar.gz")


def _member_key(name: str) -> str:
    """A tar member name as a tree-relative POSIX path: `./yes/a.wav` -> `yes/a.wav`."""
    parts = (part for part in PurePosixPath(name).parts if part != ".")
    return PurePosixPath(*parts).as_posix()


def _member_digests(archive: Path, progress: Ticker | None = None) -> dict[str, str]:
    """`{member path: sha256}` for every wav in the tarball.

    The archive digest alone binds nothing: the build decodes the *extracted tree*,
    so a correct tarball sitting beside a wrong or edited tree would record
    `verified` over the wrong clips. These are what let the build check each file it
    decodes against the archive it claims to come from.
    """
    members: dict[str, str] = {}
    size = archive.stat().st_size
    with archive.open("rb") as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
        for member in tar:
            extracted = tar.extractfile(member) if member.isfile() else None
            if extracted is not None and member.name.endswith(".wav"):
                members[_member_key(member.name)] = hashlib.sha256(
                    extracted.read()
                ).hexdigest()
            if progress is not None:
                progress(raw.tell(), size)
    return members


def _archive_identity(
    archive: Path | None, progress: Callable[[str, int, int], None] | None = None
) -> tuple[str | None, str, dict[str, str] | None]:
    """`(digest, origin, member digests)` for a build's archive, refusing a wrong one.

    A mismatch raises rather than being recorded: every number this project reports
    is measured on these clips, and a cache built from a different download is a
    different dataset wearing the same filenames. An absent archive is not an error
    -- a cache built on a machine where the tarball was deleted is still usable --
    but it is recorded as unverified rather than left to look checked.
    """
    if archive is None or not Path(archive).is_file():
        return (None, ARCHIVE_UNVERIFIED, None)
    # Hashed as a file first, then read again as a tar: two passes over 2.3 GB once
    # per build, so that a wrong archive is refused by its digest before anything
    # tries to parse it.
    digest = file_sha256(archive, progress=_phase(progress, "hashing archive"))
    if digest != EXPECTED_ARCHIVE_SHA256:
        raise ValueError(
            f"archive {archive} hashes to {digest}, but this project is built against "
            f"{EXPECTED_ARCHIVE_SHA256} (see DATASET.md). Building from it would change "
            "what every reported number was measured on, with nothing in the cache to "
            "show that it had."
        )
    members = _member_digests(Path(archive), _phase(progress, "reading archive members"))
    return (digest, ARCHIVE_VERIFIED, members)


def _check_extracted(path: Path, root: Path, members: dict[str, str] | None) -> None:
    """Refuse an extracted file that is not byte-identical to its archive member."""
    if members is None:
        return
    key = path.relative_to(root).as_posix()
    if key not in members:
        raise ValueError(
            f"{path} is not in the source archive; the extracted tree is not its output"
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != members[key]:
        raise ValueError(
            f"{path} differs from {key} in the source archive: the extracted tree has "
            "been edited or came from another download, and recording the archive as "
            "this cache's origin would be false"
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
    progress: Callable[[str, int, int], None] | None = None,
    archive: Path | str | None = None,
) -> CacheIndex:
    """Decode the manifest into `cache_dir`. Idempotent.

    Returns immediately when a completed cache already covers these splits, so
    the call can sit unconditionally at the top of every job.

    `archive` is the tarball the extracted tree came from, defaulting to the one
    beside it. It is hashed and checked against :data:`EXPECTED_ARCHIVE_SHA256`, every
    extracted file the build reads is checked byte-for-byte against its member, and
    the result is recorded in the index: this is the only moment the binding between
    a cache and its source archive can be established, which is why a digest added
    to an existing cache afterwards would attest to nothing but itself.

    `progress`, when given, is called as `(phase, done, total)` through each long
    phase: hashing the archive, reading its members, decoding the clips.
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

    archive_path = default_archive_path(splits) if archive is None else Path(archive)
    archive_digest, archive_origin, members = _archive_identity(archive_path, progress)
    root = Path(splits.root)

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
    stored_digest = hashlib.sha256()
    try:
        for row, entry in enumerate(entries):
            _check_extracted(Path(entry.path), root, members)
            memmap[row] = load_clip(entry, sample_rate, clip_samples)
            if progress is not None:
                progress("decoding clips", row + 1, len(entries))
        memmap.flush()
        # Hashed from the written array in index order, in the same chunks
        # `stored_bytes_sha256` reads later, so the two agree by construction.
        for start in range(0, len(entries), _DIGEST_CHUNK_ROWS):
            stored_digest.update(
                np.ascontiguousarray(memmap[start : start + _DIGEST_CHUNK_ROWS]).tobytes()
            )
    finally:
        del memmap

    background_lengths: dict[str, int] = {}
    for name in SPLIT_NAMES:
        for path in splits.background[name]:
            _check_extracted(Path(path), root, members)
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
        source_archive_sha256=archive_digest,
        source_archive_origin=archive_origin,
        stored_bytes_sha256=stored_digest.hexdigest(),
    )
    _index_path(directory).write_text(
        json.dumps(index.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    return index


def verify_cache(
    cache_dir: Path | str,
    archive: Path | str | None = None,
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`(problems, warnings)` for a built cache, checked deliberately and off the hot path.

    A problem is a digest that disagrees: the cache has changed since its build, or
    the archive beside it is not the one it was built from. A warning is a question
    the index cannot answer -- an `unverified` origin, or no byte digest -- which is
    the honest state of every cache built before those fields existed. Failing on it
    would make `--verify` fail on a cache that is exactly what it says it is, and a
    check that fails on honest states teaches people to stop running it.

    Two independent questions, reported separately because a reader must not take
    one for the other:

    - **Where did it come from?** Answered only if the index recorded a verified
      archive at build time. An index that says `unverified` cannot be upgraded by
      hashing an archive now: that would attest to the tarball sitting here today,
      not to the one the clips were decoded from.
    - **Have the bytes moved?** Answered by re-reading the stored clips. A cache
      with no recorded byte digest cannot answer it at all, which is reported rather
      than passed over, as a warning.

    Never called from `WaveformCache.open`: this reads every stored byte.
    """
    directory = Path(cache_dir)
    index = read_index(directory)
    if index is None:
        return ((f"no completed waveform cache at {directory}",), ())

    problems: list[str] = []
    warnings: list[str] = []
    if index.source_archive_origin != ARCHIVE_VERIFIED:
        warnings.append(
            f"cache at {directory} does not record which archive it was built from "
            f"(source_archive_origin={index.source_archive_origin!r}); only a rebuild "
            "can establish that, since hashing an archive now would describe today's "
            "file rather than the build's input"
        )
    elif archive is not None and Path(archive).is_file():
        present = file_sha256(archive, progress=_phase(progress, "hashing archive"))
        if present != index.source_archive_sha256:
            problems.append(
                f"archive {archive} hashes to {present}, but this cache was built from "
                f"{index.source_archive_sha256}"
            )

    if index.stored_bytes_sha256 is None:
        warnings.append(
            f"cache at {directory} records no byte digest, so corruption cannot be "
            "detected; a rebuild records one"
        )
    elif (
        stored_bytes_sha256(directory, _phase(progress, "hashing stored clips"))
        != index.stored_bytes_sha256
    ):
        problems.append(
            f"the stored clips in {directory} no longer match the digest written at "
            "build time: the cache has been modified or corrupted since"
        )
    return tuple(problems), tuple(warnings)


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
