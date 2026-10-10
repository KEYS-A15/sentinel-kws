from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from helpers import CLIP_SAMPLES, SAMPLE_RATE, build_tree, write_wav
from sentinel_kws import splits as splits_module
from sentinel_kws.data import cache as cache_module
from sentinel_kws.data import wavio


@pytest.fixture(scope="module")
def built_cache(tmp_path_factory, dataset_root, built_splits, data_config):
    directory = tmp_path_factory.mktemp("cache")
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    return directory


# --- wav decoding -------------------------------------------------------------


def test_reads_a_mono_16k_clip(tmp_path):
    samples = np.arange(-100, 100, dtype=np.int16)
    write_wav(tmp_path / "a.wav", samples)
    decoded, rate = wavio.read_wav_int16(tmp_path / "a.wav")
    assert rate == SAMPLE_RATE
    assert np.array_equal(decoded, samples)


def test_a_wrong_sample_rate_raises_rather_than_resampling(tmp_path):
    """A clip at the wrong rate means a wrong dataset, not a resampling job."""
    write_wav(tmp_path / "b.wav", np.zeros(100, dtype=np.int16), sample_rate=8000)
    with pytest.raises(ValueError, match="8000 Hz"):
        wavio.read_wav_checked(tmp_path / "b.wav", SAMPLE_RATE)


def test_stereo_is_refused(tmp_path):
    import wave as wave_module

    path = tmp_path / "stereo.wav"
    with wave_module.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(np.zeros(200, dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="channel"):
        wavio.read_wav_int16(path)


def test_eight_bit_audio_is_refused(tmp_path):
    import wave as wave_module

    path = tmp_path / "eight.wav"
    with wave_module.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(1)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"\x00" * 100)
    with pytest.raises(ValueError, match="8-bit"):
        wavio.read_wav_int16(path)


def test_a_missing_file_raises_naming_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="absent.wav"):
        wavio.read_wav_int16(tmp_path / "absent.wav")


def test_int16_float_round_trip_is_exact():
    samples = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
    back = wavio.float32_to_int16(wavio.int16_to_float32(samples))
    assert np.array_equal(back, samples)


# --- building -----------------------------------------------------------------


def test_cache_covers_every_clip_the_manifest_touched(built_cache, built_splits):
    index = cache_module.read_index(built_cache)
    assert set(index.keys) == {entry.key for entry in built_splits.all_entries()}
    assert len(index.keys) == len(set(index.keys))


def test_cache_covers_clips_thinned_out_of_val_and_test(built_cache, built_splits):
    """Caching only the selected clips would tie the cache to the seed."""
    dropped = {e.key for name in ("val", "test") for e in built_splits.dropped_unknown[name]}
    assert dropped, "the fixture must exercise thinning"
    index = cache_module.read_index(built_cache)
    assert dropped <= set(index.keys)


def test_stored_clips_are_exactly_one_second(built_cache, built_splits, data_config):
    cache = cache_module.WaveformCache.open(
        built_cache, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    for entry in built_splits.clips["val"][:10]:
        assert cache.waveform(entry.key).shape == (data_config.clip_samples,)


def test_short_clips_are_centre_padded_not_end_padded(built_cache, built_splits, data_config):
    """End-padding every short clip teaches the model that words start at t=0."""
    cache = cache_module.WaveformCache.open(
        built_cache, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    padded = None
    for entry in built_splits.all_entries():
        raw = wavio.read_wav_checked(entry.path, data_config.sample_rate)
        if raw.size < data_config.clip_samples:
            padded = cache.waveform(entry.key)
            break
    assert padded is not None, "the fixture must contain a short clip"
    head = int(np.flatnonzero(padded)[0])
    tail = padded.size - int(np.flatnonzero(padded)[-1]) - 1
    assert head > 0 and tail > 0, "signal must be padded on both sides"


def test_rebuilding_is_idempotent(built_cache, built_splits, data_config):
    before = _snapshot(built_cache)
    cache_module.build_cache(
        built_splits, built_cache, data_config.sample_rate, data_config.clip_samples
    )
    assert _snapshot(built_cache) == before


def _snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(directory)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def test_the_index_is_written_last(tmp_path, built_splits, data_config, monkeypatch):
    """A crash mid-build must leave no index, so the next run rebuilds."""
    directory = tmp_path / "partial"
    boom = RuntimeError("disk full")

    def explode(*args, **kwargs):
        raise boom

    monkeypatch.setattr(cache_module, "load_clip", explode)
    with pytest.raises(RuntimeError):
        cache_module.build_cache(
            built_splits, directory, data_config.sample_rate, data_config.clip_samples
        )
    assert cache_module.read_index(directory) is None


def test_force_rebuilds(built_cache, built_splits, data_config):
    index = cache_module.build_cache(
        built_splits,
        built_cache,
        data_config.sample_rate,
        data_config.clip_samples,
        force=True,
    )
    assert index.cache_hash == splits_module.cache_hash(
        built_splits, data_config.sample_rate, data_config.clip_samples
    )


def test_build_reports_progress(tmp_path, built_splits, data_config):
    seen: list[tuple[int, int]] = []
    cache_module.build_cache(
        built_splits,
        tmp_path / "progress",
        data_config.sample_rate,
        data_config.clip_samples,
        progress=lambda phase, done, total: seen.append((done, total)),
    )
    assert seen[0][0] == 1
    assert seen[-1][0] == seen[-1][1] == len(built_splits.all_entries())


def test_a_background_shorter_than_a_clip_is_refused(tmp_path, data_config):
    root = build_tree(tmp_path / "short_bg")
    background = root / splits_module.BACKGROUND_DIRNAME / "pink_noise.wav"
    write_wav(background, np.zeros(100, dtype=np.int16))
    built = splits_module.build_splits(root)
    with pytest.raises(ValueError, match="shorter than one clip"):
        cache_module.build_cache(
            built, tmp_path / "short_cache", data_config.sample_rate, data_config.clip_samples
        )


# --- serving ------------------------------------------------------------------


def test_opening_without_a_build_raises(tmp_path, built_splits, data_config):
    with pytest.raises(FileNotFoundError, match="no completed waveform cache"):
        cache_module.WaveformCache.open(
            tmp_path / "nothing",
            built_splits,
            data_config.sample_rate,
            data_config.clip_samples,
        )


def test_a_cache_for_a_different_manifest_is_refused(built_cache, tmp_path, data_config):
    """Serving stale audio would make the evaluation set something else."""
    other_root = build_tree(tmp_path / "other", train_speakers=9)
    other = splits_module.build_splits(other_root)
    with pytest.raises(ValueError, match="different manifest"):
        cache_module.WaveformCache.open(
            built_cache, other, data_config.sample_rate, data_config.clip_samples
        )


def test_a_cache_for_a_different_clip_length_is_refused(
    built_cache, built_splits, data_config
):
    with pytest.raises(ValueError, match="different manifest"):
        cache_module.WaveformCache.open(
            built_cache, built_splits, data_config.sample_rate, data_config.clip_samples // 2
        )


def test_a_cache_from_an_older_format_is_refused(
    tmp_path, built_splits, data_config
):
    directory = tmp_path / "oldfmt"
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    path = directory / cache_module.INDEX_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["version"] = cache_module.CACHE_FORMAT_VERSION + 1
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="format version"):
        cache_module.WaveformCache.open(
            directory, built_splits, data_config.sample_rate, data_config.clip_samples
        )


def test_a_truncated_index_raises(tmp_path):
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / cache_module.INDEX_FILENAME).write_text('{"version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="missing field"):
        cache_module.read_index(directory)


def test_a_cache_survives_a_seed_change(built_cache, dataset_root, data_config):
    """A seed sweep must not pay for a multi-gigabyte rebuild per seed."""
    other_seed = splits_module.build_splits(
        dataset_root, seed=data_config.seed + 1, unknown_ratio=data_config.unknown_ratio
    )
    cache = cache_module.WaveformCache.open(
        built_cache, other_seed, data_config.sample_rate, data_config.clip_samples
    )
    for entry in other_seed.clips["val"][:5]:
        assert cache.waveform(entry.key).shape == (data_config.clip_samples,)


def test_an_unknown_key_raises(built_cache, built_splits, data_config):
    cache = cache_module.WaveformCache.open(
        built_cache, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    with pytest.raises(KeyError, match="not in the cache"):
        cache.waveform("yes/nobody_nohash_0.wav")


def test_waveforms_are_copies_not_views_on_the_memmap(built_cache, built_splits, data_config):
    """In-place augmentation must not be able to corrupt the cache on disk."""
    cache = cache_module.WaveformCache.open(
        built_cache, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    key = built_splits.clips["val"][0].key
    first = cache.waveform(key)
    first += 1.0
    assert not np.array_equal(cache.waveform(key), first)


def test_batch_read(built_cache, built_splits, data_config):
    cache = cache_module.WaveformCache.open(
        built_cache, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    keys = [e.key for e in built_splits.clips["test"][:4]]
    assert cache.waveforms(keys).shape == (4, data_config.clip_samples)
    assert cache.waveforms([]).shape == (0, data_config.clip_samples)


def test_index_records_the_manifest_hash_for_provenance(built_cache, built_splits):
    index = cache_module.read_index(built_cache)
    assert index.manifest_hash == splits_module.manifest_hash(built_splits)


# --- background bank ----------------------------------------------------------


def test_a_bank_holds_only_its_own_split(built_cache, built_splits):
    for name in splits_module.SPLIT_NAMES:
        bank = cache_module.BackgroundBank.open(built_cache, built_splits, name)
        assert set(bank.names) == {p.stem for p in built_splits.background[name]}


def test_banks_do_not_overlap(built_cache, built_splits):
    seen: set[str] = set()
    for name in splits_module.SPLIT_NAMES:
        names = set(cache_module.BackgroundBank.open(built_cache, built_splits, name).names)
        assert not names & seen
        seen |= names


def test_reaching_for_another_splits_recording_raises(built_cache, built_splits):
    """Held-out noise leaking into training is invisible in the resulting numbers."""
    train = cache_module.BackgroundBank.open(built_cache, built_splits, "train")
    foreign = built_splits.background["test"][0].stem
    with pytest.raises(KeyError, match="would leak"):
        train.segment(foreign, 0, CLIP_SAMPLES)


def test_segments_are_deterministic_for_a_given_offset(built_cache, built_splits):
    bank = cache_module.BackgroundBank.open(built_cache, built_splits, "val")
    name = bank.names[0]
    first = bank.segment(name, 1234, CLIP_SAMPLES)
    assert np.array_equal(first, bank.segment(name, 1234, CLIP_SAMPLES))
    assert first.shape == (CLIP_SAMPLES,)


def test_segment_offsets_wrap_rather_than_clamp(built_cache, built_splits):
    """Clamping would collapse high offsets onto the same final segment."""
    bank = cache_module.BackgroundBank.open(built_cache, built_splits, "val")
    name = bank.names[0]
    length = bank.length_of(name)
    near_end = bank.segment(name, length - 10, CLIP_SAMPLES)
    assert near_end.shape == (CLIP_SAMPLES,)
    assert not np.array_equal(near_end, bank.segment(name, length - 1000, CLIP_SAMPLES))


def test_an_unknown_split_raises(built_cache, built_splits):
    with pytest.raises(KeyError, match="unknown split"):
        cache_module.BackgroundBank.open(built_cache, built_splits, "holdout")


def test_a_missing_background_file_raises(tmp_path, built_splits, data_config):
    directory = tmp_path / "nobg"
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    stem = built_splits.background["val"][0].stem
    (directory / cache_module.BACKGROUND_DIRNAME / f"{stem}.npy").unlink()
    with pytest.raises(FileNotFoundError, match="missing from the cache"):
        cache_module.BackgroundBank.open(directory, built_splits, "val")


# --- which archive, and whether the bytes moved -----------------------------------


def _tar_tree(path: Path, root: Path, replace: dict[str, bytes] | None = None) -> Path:
    """A tar.gz of `root` laid out like the real one (`./word/clip.wav`), with the
    bytes of any member named in `replace` swapped out."""
    import io
    import tarfile

    replace = replace or {}
    with tarfile.open(path, "w:gz") as tar:
        for file in sorted(root.rglob("*")):
            if not file.is_file():
                continue
            key = file.relative_to(root).as_posix()
            payload = replace.get(key, file.read_bytes())
            info = tarfile.TarInfo(f"./{key}")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


@pytest.fixture
def archive(tmp_path, monkeypatch, dataset_root) -> Path:
    """A real tarball of the miniature tree, with the expected digest pointed at it.

    The real 2.3 GB tarball is not available to the test suite, and the property
    under test is the check, not the digest of any particular file.
    """
    path = _tar_tree(tmp_path / "speech_commands_v0.02.tar.gz", dataset_root)
    monkeypatch.setattr(
        cache_module, "EXPECTED_ARCHIVE_SHA256", cache_module.file_sha256(path)
    )
    return path


def _build(directory, built_splits, data_config, **kwargs):
    return cache_module.build_cache(
        built_splits,
        directory,
        data_config.sample_rate,
        data_config.clip_samples,
        **kwargs,
    )


def test_a_matching_archive_is_recorded_as_the_source(
    tmp_path, built_splits, data_config, archive
):
    index = _build(tmp_path / "c", built_splits, data_config, archive=archive)
    assert index.source_archive_origin == cache_module.ARCHIVE_VERIFIED
    assert index.source_archive_sha256 == cache_module.file_sha256(archive)


def test_a_cache_built_from_the_wrong_archive_is_refused(
    tmp_path, built_splits, data_config, archive
):
    """The tampering this field exists to catch: same filename, different dataset."""
    other = tmp_path / "speech_commands_v0.02.tar.gz.other"
    other.write_bytes(b"a different download wearing the same name")
    with pytest.raises(ValueError, match="built against"):
        _build(tmp_path / "wrong", built_splits, data_config, archive=other)


def test_the_right_archive_beside_an_edited_tree_is_refused(
    tmp_path, monkeypatch, built_splits, data_config, dataset_root
):
    """The hole a digest of the tarball alone leaves: the build decodes the extracted
    tree, so a correct archive next to a wrong tree would record `verified` over the
    wrong clips."""
    edited = built_splits.all_entries()[0].path.relative_to(dataset_root).as_posix()
    path = _tar_tree(
        tmp_path / "speech_commands_v0.02.tar.gz",
        dataset_root,
        replace={edited: b"the archive's version of this clip"},
    )
    monkeypatch.setattr(
        cache_module, "EXPECTED_ARCHIVE_SHA256", cache_module.file_sha256(path)
    )
    with pytest.raises(ValueError, match="differs from"):
        _build(tmp_path / "edited", built_splits, data_config, archive=path)


def test_an_absent_archive_is_recorded_as_unverified_not_left_absent(
    tmp_path, built_splits, data_config
):
    """Unknown must be written down; a missing field reads as an oversight."""
    directory = tmp_path / "noarchive"
    index = _build(directory, built_splits, data_config, archive=tmp_path / "gone")
    assert index.source_archive_origin == cache_module.ARCHIVE_UNVERIFIED
    assert index.source_archive_sha256 is None
    payload = json.loads(
        (directory / cache_module.INDEX_FILENAME).read_text(encoding="utf-8")
    )
    assert payload["source_archive_origin"] == cache_module.ARCHIVE_UNVERIFIED
    assert payload["source_archive_sha256"] is None


def test_the_byte_digest_is_written_at_build_and_verifies(
    tmp_path, built_splits, data_config, archive
):
    directory = tmp_path / "bytes"
    index = _build(directory, built_splits, data_config, archive=archive)
    assert index.stored_bytes_sha256 == cache_module.stored_bytes_sha256(directory)
    assert cache_module.verify_cache(directory, archive=archive) == ((), ())


def test_a_modified_stored_clip_is_caught_by_verify(
    tmp_path, built_splits, data_config, archive
):
    """The tampering this field exists to catch: the bytes moved after the build."""
    directory = tmp_path / "corrupt"
    _build(directory, built_splits, data_config, archive=archive)
    stored = np.load(directory / cache_module.WAVEFORM_FILENAME, mmap_mode="r+")
    stored[0, 0] = int(stored[0, 0]) + 1
    stored.flush()
    del stored
    problems, _ = cache_module.verify_cache(directory, archive=archive)
    assert any("no longer match the digest" in problem for problem in problems)


def test_a_corrupt_cache_still_opens_because_open_never_verifies(
    tmp_path, built_splits, data_config, archive
):
    """Hashing 3 GiB on every train and eval would tax every job to ask a settled
    question; --verify asks it deliberately."""
    directory = tmp_path / "opens"
    _build(directory, built_splits, data_config, archive=archive)
    stored = np.load(directory / cache_module.WAVEFORM_FILENAME, mmap_mode="r+")
    stored[0, 0] = int(stored[0, 0]) + 1
    stored.flush()
    del stored
    opened = cache_module.WaveformCache.open(
        directory, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    assert len(opened) == len(built_splits.all_entries())


def test_an_index_from_before_the_digest_fields_loads_as_unverified(
    tmp_path, built_splits, data_config, archive
):
    """An older cache is usable and says plainly that it cannot name its source."""
    directory = tmp_path / "legacy"
    _build(directory, built_splits, data_config, archive=archive)
    path = directory / cache_module.INDEX_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    for field in ("source_archive_sha256", "source_archive_origin", "stored_bytes_sha256"):
        payload.pop(field)
    path.write_text(json.dumps(payload), encoding="utf-8")

    index = cache_module.read_index(directory)
    assert index.source_archive_origin == cache_module.ARCHIVE_UNVERIFIED
    assert index.source_archive_sha256 is None
    assert index.stored_bytes_sha256 is None
    # Still openable: a rebuild is the price of the fields, not of using the cache.
    cache_module.WaveformCache.open(
        directory, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    # Honest states on a cache that predates the check: warned, never failed.
    problems, warnings = cache_module.verify_cache(directory)
    assert problems == ()
    assert any("does not record which archive" in warning for warning in warnings)
    assert any("no byte digest" in warning for warning in warnings)


def test_the_two_digests_are_not_interchangeable(tmp_path, built_splits, data_config, archive):
    """One says where the clips came from, the other that they have not moved."""
    directory = tmp_path / "distinct"
    index = _build(directory, built_splits, data_config, archive=archive)
    assert index.source_archive_sha256 != index.stored_bytes_sha256
