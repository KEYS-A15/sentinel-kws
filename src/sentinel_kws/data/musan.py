"""MUSAN (OpenSLR SLR17), read straight out of its tarball.

The continuous non-command audio the false-activation rate is measured on. See
`DATASET.md` for the corpus, its licence and what each digest establishes.

Decisions this file makes, and what each guards against:

- **No extracted tree, no cache.** Recordings are decoded from the tarball as it
  streams past, so there is no second copy of the audio that could drift from the
  archive. The Speech Commands cache has to check every extracted file against its
  archive member because a correct tarball beside an edited tree would otherwise be
  recorded as the source; reading the tarball itself makes that failure impossible
  rather than detected. A run is one sequential pass over 11 GB, which is cheap next
  to the inference it feeds.
- **The digests come from the bytes the run read.** MD5 and SHA-256 are taken from
  the same stream the recordings are decoded from, not from a separate pass that
  could read a different file. The MD5 is checked against the publisher's; the
  SHA-256 is computed here, recorded, and is local by construction.
- **A wrong archive is refused after the pass, before anything is written.** The MD5
  of a stream is only known once it ends, so the check runs when the last recording
  has been yielded, and the caller's loop raises before it reaches the code that
  writes a record. The size is checked up front, which catches a truncated download
  before the pass starts.
- **Parse, do not guess.** A `.wav` outside `musan/<speech|music|noise>/` raises,
  naming it. Assigning it a subset by guesswork would move audio between the three
  measurements, which are reported separately because they say different things.

numpy and the standard library only.
"""

from __future__ import annotations

import hashlib
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO

import numpy as np

from sentinel_kws.data import wavio

#: The distributor's own host. Mirrors listed on the OpenSLR page are not the source
#: the published MD5 was fetched from.
MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"

CORPUS = "MUSAN"

#: MUSAN publishes no version number. The OpenSLR resource id is the only stable
#: name the corpus has; the archive digests are its identity.
VERSION = "openslr-17"

#: The three measurements, in the order the README reports them.
SUBSETS: tuple[str, ...] = ("speech", "music", "noise")

#: From https://www.openslr.org/resources/17/checksum.md5, fetched 2026-10-06. MD5
#: only: the publisher gives no SHA-256.
PUBLISHED_MD5 = "0c472d4fc0c5141eca47ad1ffeb2a7df"

#: Content-Length of MUSAN_URL, 2026-10-06.
ARCHIVE_BYTES = 11_086_114_085

_ROOT = "musan"
_READ_CHUNK = 1 << 20


@dataclass(frozen=True)
class Recording:
    """One MUSAN file: which subset, which member, and its int16 samples."""

    subset: str
    name: str
    samples: np.ndarray


class _HashingReader:
    """A read-only file wrapper that digests every byte handed out, in order."""

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.md5 = hashlib.md5()
        self.sha256 = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        chunk = self._handle.read(size)
        self.md5.update(chunk)
        self.sha256.update(chunk)
        return chunk

    def drain(self) -> None:
        """Digest whatever the tar reader left unread: the end-of-archive padding
        and the gzip trailer are part of the file the publisher's MD5 covers."""
        while self.read(_READ_CHUNK):
            pass


def _subset_of(member: str) -> str:
    parts = [part for part in PurePosixPath(member).parts if part != "."]
    if len(parts) < 3 or parts[0] != _ROOT or parts[1] not in SUBSETS:
        raise ValueError(
            f"{member} is not under {_ROOT}/<{'|'.join(SUBSETS)}>/: the archive is not "
            "laid out as MUSAN is, and guessing a subset would move audio between "
            "measurements reported separately"
        )
    return parts[1]


class MusanArchive:
    """The MUSAN tarball, checked against the publisher's size and MD5.

    `md5` and `sha256` are `None` until :meth:`recordings` has been read to the end
    and the MD5 has matched; a caller that has them has a verified pass.
    """

    def __init__(
        self,
        path: Path | str,
        expected_md5: str | None = None,
        expected_bytes: int | None = None,
    ) -> None:
        # Read at call time, not bound as defaults, so the module's published values
        # are the single place a test or a future re-publication changes them.
        expected_md5 = PUBLISHED_MD5 if expected_md5 is None else expected_md5
        expected_bytes = ARCHIVE_BYTES if expected_bytes is None else expected_bytes
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"no MUSAN archive at {self.path}; download {MUSAN_URL} (see DATASET.md)"
            )
        size = self.path.stat().st_size
        if size != expected_bytes:
            raise ValueError(
                f"{self.path} is {size} bytes; the published archive is {expected_bytes}. "
                "A partial or different download would change what the rate was "
                "measured on."
            )
        self._expected_md5 = expected_md5
        self.md5: str | None = None
        self.sha256: str | None = None

    def recordings(self, sample_rate: int) -> Iterator[Recording]:
        """Every `.wav` in archive order, decoded and checked; then the MD5.

        Raises after the last recording if the archive's MD5 is not the publisher's.
        A caller writes nothing until this generator is exhausted.
        """
        with self.path.open("rb") as handle:
            reader = _HashingReader(handle)
            with tarfile.open(fileobj=reader, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    subset = _subset_of(member.name)
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        raise ValueError(f"{member.name} has no readable content")
                    samples = wavio.read_wav_bytes_checked(
                        extracted.read(), member.name, sample_rate
                    )
                    yield Recording(subset=subset, name=member.name, samples=samples)
            reader.drain()

        md5 = reader.md5.hexdigest()
        if md5 != self._expected_md5:
            raise ValueError(
                f"{self.path} has MD5 {md5}; the publisher's is {self._expected_md5}. "
                "This is not the archive OpenSLR distributes, and nothing measured on "
                "it may be recorded as MUSAN."
            )
        self.md5, self.sha256 = md5, reader.sha256.hexdigest()
