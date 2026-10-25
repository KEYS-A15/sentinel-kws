"""The training side of the MUSAN music split, decoded once into one int16 memmap.

`augment.music_unknown_share` draws one-second segments of these tracks as
`_unknown_`. The tracks come from the committed split manifest and nowhere else:
a held-out track that reached training would make the held-out rate an
in-distribution number, and nothing in that number would show it.

Decisions, and what each guards against:

- **Built from the manifest's train side, refused on open unless it still is.**
  The index names the manifest by digest and lists its tracks. :meth:`MusicBank.open`
  refuses an index whose manifest digest or track list differs from the manifest
  it is opened against, so a bank built under an older split cannot be served
  under a newer one. The sampler checks every plan against the bank's tracks too.
- **Every track's length is checked against the manifest.** The manifest recorded
  each length from an MD5-checked pass; a track decoding to another length is not
  the track the split assigned.
- **Written while streaming, index last.** The train side is about 3.4 GB of int16,
  too much to hold in RAM. Samples are appended as the archive streams, and the
  index is written only after the archive's MD5 matched, so a crash or a wrong
  archive leaves no index and nothing opens.
- **Raw, as recorded.** No gain, shift or noise: the variant tests whether the
  model rejects music, not music at a level chosen here.

numpy and the standard library only.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from sentinel_kws.data import music_split, wavio
from sentinel_kws.data.musan import MusanArchive
from sentinel_kws.results import normalised_digest

#: The bank's directory inside the waveform cache.
DIRNAME = "music"
SAMPLES_FILENAME = "music.int16"
INDEX_FILENAME = "index.json"
FORMAT_VERSION = 1


def build(
    archive: MusanArchive,
    manifest_path: Path | str,
    directory: Path | str,
    sample_rate: int,
    clip_samples: int,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Decode the manifest's train tracks from `archive` into `directory`."""
    manifest = music_split.load(manifest_path)
    if found := music_split.problems(manifest):
        raise ValueError(f"{manifest_path} fails its own checks: {found}")
    wanted = {r["member"]: r for r in manifest["tracks"] if r["split"] == music_split.TRAIN}
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / INDEX_FILENAME
    index_path.unlink(missing_ok=True)

    tracks: list[list[Any]] = []
    position = 0
    with (out / SAMPLES_FILENAME).open("wb") as handle:
        for recording in archive.recordings(sample_rate):
            row = wanted.get(recording.name)
            if row is None:
                continue
            samples = np.asarray(recording.samples)
            if samples.dtype != np.int16:
                raise TypeError(f"{recording.name} decoded as {samples.dtype}, not int16")
            if samples.size != row["samples"]:
                raise ValueError(
                    f"{recording.name} decodes to {samples.size} samples; the manifest "
                    f"records {row['samples']}"
                )
            if samples.size < clip_samples:
                raise ValueError(f"{recording.name} is shorter than one clip")
            handle.write(samples.tobytes())
            tracks.append([recording.name, position, int(samples.size)])
            position += int(samples.size)
            if progress is not None:
                progress(len(tracks), len(wanted))

    # Set by the exhausted generator, which raised on a wrong MD5.
    if archive.sha256 != manifest["archive_sha256"]:
        raise ValueError(
            f"the manifest was built from archive {manifest['archive_sha256'][:12]}, "
            f"this one is {str(archive.sha256)[:12]}"
        )
    if missing := sorted(set(wanted) - {t[0] for t in tracks}):
        raise ValueError(f"train tracks absent from the archive: {missing[:5]}")
    index = {
        "version": FORMAT_VERSION,
        "manifest_sha256": normalised_digest(manifest_path),
        "archive_sha256": archive.sha256,
        "sample_rate": sample_rate,
        "tracks": sorted(tracks),
    }
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True), encoding="utf-8")
    return index_path


class MusicBank:
    """Read-only view over a built bank, opened against the manifest it must match."""

    def __init__(self, directory: Path, index: dict[str, Any]) -> None:
        self._dir = directory
        self.index = index
        self._spans = {name: (start, length) for name, start, length in index["tracks"]}
        self._names = tuple(sorted(self._spans))
        total = sum(length for _, length in self._spans.values())
        self._samples = np.memmap(
            directory / SAMPLES_FILENAME, dtype=np.int16, mode="r", shape=(total,)
        )

    @classmethod
    def open(
        cls, directory: Path | str, manifest_path: Path | str, sample_rate: int
    ) -> MusicBank:
        directory = Path(directory)
        index_path = directory / INDEX_FILENAME
        if not index_path.is_file():
            raise FileNotFoundError(
                f"no completed music bank at {directory}; run `sentinel data music-bank`"
            )
        index = json.loads(index_path.read_text(encoding="utf-8"))
        manifest = music_split.load(manifest_path)
        problems = []
        if index.get("version") != FORMAT_VERSION:
            problems.append(f"format version {index.get('version')}, not {FORMAT_VERSION}")
        if index.get("sample_rate") != sample_rate:
            problems.append(f"sample rate {index.get('sample_rate')}, not {sample_rate}")
        if index.get("manifest_sha256") != normalised_digest(manifest_path):
            problems.append(f"built from another manifest than {manifest_path}")
        train = music_split.members(manifest, music_split.TRAIN)
        if {t[0] for t in index.get("tracks", ())} != train:
            problems.append(f"its tracks are not the train side of {manifest_path}")
        if problems:
            raise ValueError(
                f"music bank at {directory}: {'; '.join(problems)}. Rebuild it with "
                "`sentinel data music-bank`."
            )
        return cls(directory, index)

    @property
    def names(self) -> tuple[str, ...]:
        """Track members, sorted so a sampler indexing into them is machine-independent."""
        return self._names

    def length_of(self, name: str) -> int:
        return self._span(name)[1]

    def _span(self, name: str) -> tuple[int, int]:
        span = self._spans.get(name)
        if span is None:
            raise KeyError(
                f"{name!r} is not a train track of the music split; a held-out track "
                "in training would make the held-out rate an in-distribution number"
            )
        return span

    def segment(self, name: str, offset: int, length: int) -> np.ndarray:
        """`length` samples of one track from `offset`, float32, a fresh array."""
        start, size = self._span(name)
        if offset < 0 or offset + length > size:
            raise ValueError(f"[{offset}, {offset + length}) is outside {name} ({size})")
        first = start + offset
        return wavio.int16_to_float32(np.asarray(self._samples[first : first + length]))
