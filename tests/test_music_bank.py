"""The music bank: train tracks only, checked against the manifest, drawn as _unknown_."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from sentinel_kws.config import load_config
from sentinel_kws.data import music_bank, music_split
from sentinel_kws.data.cache import BackgroundBank
from sentinel_kws.data.musan import Recording
from sentinel_kws.data.music_split import HELDOUT, TRAIN, Track
from sentinel_kws.data.sampling import Example, _check_music, build_train_epoch, render
from sentinel_kws.labels import UNKNOWN_INDEX

CLIP = 16000
ARCHIVE_SHA = "ab" * 32
NAMES = (
    "Alder",
    "Birch",
    "Cedar",
    "Dogwood",
    "Elm",
    "Fir",
    "Ginkgo",
    "Hazel",
    "Ivy",
    "Juniper",
)


def _tracks() -> list[Track]:
    return [
        Track(
            f"t{i}",
            f"musan/music/x/t{i}.wav",
            name,
            "westernart" if i < 5 else "pop",
            CLIP * (2 + i),
        )
        for i, name in enumerate(NAMES)
    ]


def _samples(track: Track) -> np.ndarray:
    return (np.arange(track.samples) % 3000 - 1500).astype(np.int16) * (int(track.id[1:]) + 1)


class _Archive:
    """Stands in for `MusanArchive`: yields the tracks, then names its digest."""

    def __init__(self, tracks, sha256=ARCHIVE_SHA, short=None):
        self.tracks, self.sha256_after, self.short, self.sha256 = tracks, sha256, short, None

    def recordings(self, sample_rate):
        for t in self.tracks:
            samples = _samples(t)
            yield Recording(
                subset="music",
                name=t.member,
                samples=samples[:-1] if t.id == self.short else samples,
            )
        self.sha256 = self.sha256_after


@pytest.fixture
def manifest_path(tmp_path):
    path = tmp_path / "split.json"
    path.write_bytes(music_split.encode(music_split.build(_tracks(), ARCHIVE_SHA)))
    return path


@pytest.fixture
def bank(manifest_path, tmp_path):
    music_bank.build(_Archive(_tracks()), manifest_path, tmp_path / "music", 16000, CLIP)
    return music_bank.MusicBank.open(tmp_path / "music", manifest_path, 16000)


def test_the_bank_holds_the_train_side_exactly_and_reads_it_back(bank, manifest_path):
    manifest = music_split.load(manifest_path)
    assert set(bank.names) == music_split.members(manifest, TRAIN)
    held = music_split.members(manifest, HELDOUT)
    assert held and not held & set(bank.names)
    track = next(t for t in _tracks() if t.member == bank.names[0])
    expected = _samples(track)[CLIP : 2 * CLIP].astype(np.float32) / 32768
    assert np.array_equal(bank.segment(track.member, CLIP, CLIP), expected)
    with pytest.raises(KeyError, match="not a train track"):
        bank.segment(sorted(held)[0], 0, CLIP)


def test_a_bank_built_under_another_manifest_is_refused(bank, manifest_path, tmp_path):
    other = tmp_path / "other.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["tracks"] = [r for r in manifest["tracks"] if r["id"] != "t9"]
    other.write_bytes(music_split.encode(manifest))
    with pytest.raises(ValueError, match="another manifest"):
        music_bank.MusicBank.open(tmp_path / "music", other, 16000)


def test_a_track_of_the_wrong_length_or_archive_leaves_no_index(manifest_path, tmp_path):
    train = sorted(music_split.members(music_split.load(manifest_path), TRAIN))
    short = next(t.id for t in _tracks() if t.member == train[0])
    with pytest.raises(ValueError, match="the manifest records"):
        music_bank.build(
            _Archive(_tracks(), short=short), manifest_path, tmp_path / "a", 16000, CLIP
        )
    with pytest.raises(ValueError, match="built from archive"):
        music_bank.build(
            _Archive(_tracks(), sha256="cd" * 32), manifest_path, tmp_path / "b", 16000, CLIP
        )
    for name in ("a", "b"):
        assert not (tmp_path / name / music_bank.INDEX_FILENAME).exists()


@pytest.fixture
def train_bank(smoke_cache_dir, built_splits):
    return BackgroundBank.open(smoke_cache_dir, built_splits, "train")


def _epoch(built_splits, train_bank, share, bank=None):
    config = load_config()
    augment = dataclasses.replace(config.augment, music_unknown_share=share)
    return build_train_epoch(built_splits, train_bank, config.data, augment, 0, 0, bank)


def test_music_takes_its_share_of_unknown_and_the_class_keeps_its_size(
    built_splits, train_bank, bank
):
    baseline = _epoch(built_splits, train_bank, None)
    music = _epoch(built_splits, train_bank, 0.25, bank)
    unknown = [e for e in baseline if e.label_index == UNKNOWN_INDEX]
    drawn = [e for e in music if e.music_name is not None]
    assert len(music) == len(baseline)
    assert sum(e.label_index == UNKNOWN_INDEX for e in music) == len(unknown)
    assert drawn and len(drawn) == round(0.25 * len(unknown))
    assert all(e.label_index == UNKNOWN_INDEX for e in drawn)
    assert {e.music_name for e in drawn} <= set(bank.names)
    for e in drawn:
        assert 0 <= e.music_offset <= bank.length_of(e.music_name) - CLIP


def test_an_unset_share_draws_the_baseline_epoch_even_with_a_bank(
    built_splits, train_bank, bank
):
    baseline = _epoch(built_splits, train_bank, None)
    assert _epoch(built_splits, train_bank, None, bank) == baseline
    assert all("music_name" not in e.to_dict() for e in baseline)


def test_a_plan_naming_a_track_outside_the_bank_is_refused(
    bank, manifest_path, built_splits, train_bank
):
    held = sorted(music_split.members(music_split.load(manifest_path), HELDOUT))[0]
    with pytest.raises(ValueError, match="not train tracks"):
        _check_music([Example(UNKNOWN_INDEX, music_name=held)], bank)
    with pytest.raises(ValueError, match="no music bank"):
        _epoch(built_splits, train_bank, 0.25)


def test_a_music_example_renders_raw_from_the_bank(bank, smoke_cache, train_bank):
    name = bank.names[0]
    example = Example(UNKNOWN_INDEX, music_name=name, music_offset=123)
    assert np.array_equal(
        render(example, smoke_cache, train_bank, bank), bank.segment(name, 123, CLIP)
    )
    with pytest.raises(ValueError, match="needs the music bank"):
        render(example, smoke_cache, train_bank)


def test_a_variant_run_trains_on_music_and_hashes_the_split_into_its_input(
    smoke_config, built_splits, smoke_cache, bank
):
    from sentinel_kws.splits import manifest_hash
    from sentinel_kws.train.loop import train_one_seed

    augment = dataclasses.replace(smoke_config.augment, music_unknown_share=0.25)
    config = dataclasses.replace(
        smoke_config, augment=augment, train=dataclasses.replace(smoke_config.train, epochs=1)
    )
    result = train_one_seed(config, built_splits, smoke_cache, seed=0, music=bank)
    assert result.input_hash != manifest_hash(built_splits)
    assert result.checkpoint_path is None
