"""MUSAN archive reading, against a miniature tarball with the real layout.

The real archive is 11 GB and is never touched by a test. These check the machinery:
the subset comes from the path, the digests come from the bytes read, and a wrong
archive is refused before a caller could write anything.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from helpers import MUSAN_MEMBERS, SAMPLE_RATE, build_musan_tarball, tone
from sentinel_kws.data import musan

MEMBERS = MUSAN_MEMBERS


def _tarball(
    tmp_path: Path, members: dict[str, tuple[str, int]], rate: int = SAMPLE_RATE, **kwargs
):
    return build_musan_tarball(tmp_path, members, rate=rate, seconds=2.0, **kwargs)


def _open(archive: Path) -> musan.MusanArchive:
    payload = archive.read_bytes()
    return musan.MusanArchive(
        archive,
        expected_md5=hashlib.md5(payload).hexdigest(),
        expected_bytes=len(payload),
    )


def test_recordings_carry_their_subset_and_samples(tmp_path):
    archive = _open(_tarball(tmp_path, MEMBERS))
    seen = {r.name: r for r in archive.recordings(SAMPLE_RATE)}

    assert sorted(seen) == sorted(MEMBERS)
    for name, (subset, seed) in MEMBERS.items():
        assert seen[name].subset == subset
        assert np.array_equal(seen[name].samples, tone(seed, 2 * SAMPLE_RATE))


def test_digests_are_of_the_whole_file_and_only_set_after_the_pass(tmp_path):
    path = _tarball(tmp_path, MEMBERS)
    archive = _open(path)
    assert archive.md5 is None and archive.sha256 is None

    for _ in archive.recordings(SAMPLE_RATE):
        assert archive.sha256 is None, "a digest before the end describes part of a file"

    payload = path.read_bytes()
    assert archive.md5 == hashlib.md5(payload).hexdigest()
    assert archive.sha256 == hashlib.sha256(payload).hexdigest()


def test_an_md5_mismatch_raises_after_the_last_recording(tmp_path):
    path = _tarball(tmp_path, MEMBERS)
    archive = musan.MusanArchive(
        path, expected_md5="0" * 32, expected_bytes=path.stat().st_size
    )
    yielded = []
    with pytest.raises(ValueError, match="not the archive OpenSLR distributes"):
        for recording in archive.recordings(SAMPLE_RATE):
            yielded.append(recording.name)
    assert len(yielded) == len(MEMBERS)
    assert archive.md5 is None and archive.sha256 is None


def test_a_size_mismatch_is_refused_before_the_pass(tmp_path):
    path = _tarball(tmp_path, MEMBERS)
    with pytest.raises(ValueError, match="bytes"):
        musan.MusanArchive(path)  # the published size, which this is not


def test_a_missing_archive_names_where_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="openslr.org"):
        musan.MusanArchive(tmp_path / "absent.tar.gz")


def test_a_wav_outside_the_three_subsets_raises_naming_it(tmp_path):
    stray = {**MEMBERS, "musan/other/x.wav": ("other", 4)}
    archive = _open(_tarball(tmp_path, stray))
    with pytest.raises(ValueError, match="musan/other/x.wav"):
        list(archive.recordings(SAMPLE_RATE))


def test_a_recording_at_the_wrong_rate_is_refused_not_resampled(tmp_path):
    archive = _open(_tarball(tmp_path, MEMBERS, rate=8000))
    with pytest.raises(ValueError, match="8000 Hz"):
        list(archive.recordings(SAMPLE_RATE))


def test_the_published_identity_is_the_distributors():
    assert musan.MUSAN_URL.startswith("https://www.openslr.org/")
    assert len(musan.PUBLISHED_MD5) == 32
    assert int(musan.PUBLISHED_MD5, 16) >= 0
    assert musan.SUBSETS == ("speech", "music", "noise")


def test_music_tracks_are_grouped_by_their_vocals_annotation_after_the_pass(tmp_path):
    archive = _open(_tarball(tmp_path, MEMBERS))
    with pytest.raises(RuntimeError, match="only after the pass"):
        archive.music_group("musan/music/fma/music-fma-0000.wav")
    list(archive.recordings(SAMPLE_RATE))

    assert archive.music_group("musan/music/fma/music-fma-0000.wav") == "vocals"
    assert archive.music_group("musan/music/fma/music-fma-0001.wav") == "instrumental"
    assert archive.music_group("musan/music/fma/music-fma-0002.wav") == "unannotated"
    # The genre field verbatim, for the detail file; an unannotated track has none.
    assert archive.genres == {"music-fma-0000": "pop", "music-fma-0001": "blues"}
    assert archive.artists == {"music-fma-0000": "Someone", "music-fma-0001": "Someone_Else"}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("music-fma-0000 pop maybe Someone\n", "no Y/N vocals field"),
        ("music-fma-0000 pop Y\n", "no artist field"),
        ("music-fma-0000 pop Y A\nmusic-fma-0000 pop N A\n", "twice"),
        ("music-fma-9999 pop Y Someone\n", "not music recordings"),
    ],
)
def test_annotations_that_cannot_be_read_as_vocals_raise(tmp_path, text, match):
    annotations = {"musan/music/fma/ANNOTATIONS": text}
    archive = _open(_tarball(tmp_path, MEMBERS, annotations=annotations))
    with pytest.raises(ValueError, match=match):
        list(archive.recordings(SAMPLE_RATE))
    assert archive.vocals is None
