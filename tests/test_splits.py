"""Split tests.

The fixture is a tree of empty .wav files: splits.py reads paths only, so the
invariants that matter are all testable without the 2 GB archive.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest

from sentinel_kws import splits
from sentinel_kws.labels import TARGET_WORDS, UNKNOWN_LABEL

UNKNOWN_WORDS = ("bed", "bird", "cat", "dog", "happy", "house", "marvin", "tree")
BACKGROUND_FILES = (
    "doing_the_dishes.wav",
    "dude_miaowing.wav",
    "exercise_bike.wav",
    "pink_noise.wav",
    "running_tap.wav",
    "white_noise.wav",
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _key(word: str, speaker: str, index: int) -> str:
    return PurePosixPath(word, f"{speaker}_nohash_{index}.wav").as_posix()


def make_dataset(
    root: Path,
    train_speakers: int = 18,
    val_speakers: int = 6,
    test_speakers: int = 6,
    utterances: int = 2,
    background: tuple[str, ...] = BACKGROUND_FILES,
) -> Path:
    """A miniature Speech Commands tree with speaker-partitioned official lists."""
    speakers = [f"spk{i:03d}" for i in range(train_speakers + val_speakers + test_speakers)]
    val = speakers[train_speakers : train_speakers + val_speakers]
    test = speakers[train_speakers + val_speakers :]

    val_keys: list[str] = []
    test_keys: list[str] = []
    for speaker in speakers:
        for word in (*TARGET_WORDS, *UNKNOWN_WORDS):
            for index in range(utterances):
                key = _key(word, speaker, index)
                _touch(root.joinpath(*PurePosixPath(key).parts))
                if speaker in val:
                    val_keys.append(key)
                elif speaker in test:
                    test_keys.append(key)

    for name in background:
        _touch(root / splits.BACKGROUND_DIRNAME / name)

    (root / splits.VALIDATION_LIST).write_text("\n".join(val_keys) + "\n", encoding="utf-8")
    (root / splits.TESTING_LIST).write_text("\n".join(test_keys) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    return make_dataset(tmp_path / "speech_commands")


# --- speaker id parsing -------------------------------------------------------


def test_speaker_id_is_the_segment_before_nohash():
    assert splits.speaker_id_from_filename("0a7c2a8d_nohash_0.wav") == "0a7c2a8d"
    assert splits.speaker_id_from_filename("yes/0a7c2a8d_nohash_12.wav") == "0a7c2a8d"


@pytest.mark.parametrize(
    "filename", ["0a7c2a8d.wav", "random.wav", "_nohash_0.wav", "nohash_0.wav"]
)
def test_unparseable_filename_raises_rather_than_guessing(filename):
    """A silently wrong speaker id defeats the disjointness check entirely."""
    with pytest.raises(ValueError, match="speaker id"):
        splits.speaker_id_from_filename(filename)


# --- the core invariants ------------------------------------------------------


def test_speakers_never_appear_in_more_than_one_split(dataset):
    built = splits.build_splits(dataset)
    train, val, test = (built.speakers(name) for name in splits.SPLIT_NAMES)
    assert not train & val
    assert not train & test
    assert not val & test
    assert train and val and test


def test_background_recordings_never_appear_in_more_than_one_split(dataset):
    built = splits.build_splits(dataset)
    names = [path.name for name in splits.SPLIT_NAMES for path in built.background[name]]
    assert len(names) == len(set(names))
    assert sorted(names) == sorted(BACKGROUND_FILES)


def test_every_split_gets_at_least_one_background_recording(dataset):
    built = splits.build_splits(dataset)
    assert all(built.background[name] for name in splits.SPLIT_NAMES)


def test_background_partition_is_independent_of_file_order(tmp_path):
    """Adding a recording must not reshuffle the ones already assigned."""
    six = make_dataset(tmp_path / "six")
    seven = make_dataset(
        tmp_path / "seven", background=(*BACKGROUND_FILES, "zzz_new_recording.wav")
    )
    before = splits.partition_background(six)
    after = splits.partition_background(seven)

    def where(table, filename):
        return next(
            name
            for name in splits.SPLIT_NAMES
            if filename in [p.name for p in table[name]]
        )

    for filename in BACKGROUND_FILES:
        assert where(before, filename) == where(after, filename)


def test_every_split_has_all_targets_and_some_unknown(dataset):
    built = splits.build_splits(dataset)
    for name in splits.SPLIT_NAMES:
        present = {entry.label for entry in built.clips[name]}
        assert set(TARGET_WORDS) <= present
        assert UNKNOWN_LABEL in present


def test_build_is_deterministic_under_a_fixed_seed(dataset):
    a = splits.build_splits(dataset, seed=3)
    b = splits.build_splits(dataset, seed=3)
    for name in splits.SPLIT_NAMES:
        assert [e.key for e in a.clips[name]] == [e.key for e in b.clips[name]]
        assert a.background[name] == b.background[name]


def test_seed_controls_unknown_subsampling_only(dataset):
    """Target clips must be identical across seeds, or a multi-seed run measures
    split variance instead of training variance."""
    a = splits.build_splits(dataset, seed=0)
    b = splits.build_splits(dataset, seed=1)
    changed = False
    for name in splits.SPLIT_NAMES:
        assert [e.key for e in a.targets(name)] == [e.key for e in b.targets(name)]
        unknown_a = {e.key for e in a.unknown_pool(name)}
        unknown_b = {e.key for e in b.unknown_pool(name)}
        assert len(unknown_a) == len(unknown_b)
        if name != "train":
            changed = changed or unknown_a != unknown_b
    assert changed, "different seeds should draw different val/test unknown clips"


def test_train_keeps_the_whole_unknown_pool_for_per_epoch_drawing(dataset):
    """Thinning train once would show the model the same 10% for every epoch."""
    built = splits.build_splits(dataset, unknown_ratio=0.1)
    on_disk = {
        PurePosixPath(word, path.name).as_posix()
        for word in UNKNOWN_WORDS
        for path in (dataset / word).glob("*.wav")
    }
    listed = set((dataset / splits.VALIDATION_LIST).read_text(encoding="utf-8").split()) | set(
        (dataset / splits.TESTING_LIST).read_text(encoding="utf-8").split()
    )
    assert {e.key for e in built.unknown_pool("train")} == on_disk - listed


def test_train_unknown_pool_is_identical_across_seeds(dataset):
    """The seed must not be able to move a train clip in or out of the manifest."""
    a = splits.build_splits(dataset, seed=0)
    b = splits.build_splits(dataset, seed=7)
    assert [e.key for e in a.clips["train"]] == [e.key for e in b.clips["train"]]


def test_val_and_test_are_thinned_to_roughly_the_requested_ratio(dataset):
    """Val and test are fixed sets: an evaluation set that moves is not one."""
    built = splits.build_splits(dataset, unknown_ratio=0.1)
    for name in ("val", "test"):
        entries = built.clips[name]
        unknown = sum(1 for e in entries if e.label == UNKNOWN_LABEL)
        assert unknown / len(entries) == pytest.approx(0.1, abs=0.02)


def test_unknown_ratio_is_carried_on_the_splits_object(dataset):
    """The train sampler needs it; reading the full pool as balanced would skew
    every epoch towards _unknown_."""
    assert splits.build_splits(dataset, unknown_ratio=0.25).unknown_ratio == 0.25


@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.4])
def test_subsampling_cannot_move_a_clip_across_splits(dataset, ratio):
    """Unknown is thinned inside an already-built split, never across splits."""
    official = {
        "val": set((dataset / splits.VALIDATION_LIST).read_text(encoding="utf-8").split()),
        "test": set((dataset / splits.TESTING_LIST).read_text(encoding="utf-8").split()),
    }
    built = splits.build_splits(dataset, unknown_ratio=ratio)
    for name in splits.SPLIT_NAMES:
        keys = {e.key for e in built.clips[name]}
        if name == "train":
            assert not keys & (official["val"] | official["test"])
        else:
            assert keys <= official[name]
    assert not built.speakers("train") & built.speakers("test")


def test_unknown_ratio_is_validated(dataset):
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="unknown_ratio"):
            splits.build_splits(dataset, unknown_ratio=bad)


# --- error paths --------------------------------------------------------------


@pytest.mark.parametrize("listname", [splits.VALIDATION_LIST, splits.TESTING_LIST])
def test_missing_official_list_is_an_error_naming_the_file(dataset, listname):
    (dataset / listname).unlink()
    with pytest.raises(FileNotFoundError, match=listname):
        splits.build_splits(dataset)


def test_overlapping_official_lists_are_an_error(dataset):
    validation = (dataset / splits.VALIDATION_LIST).read_text(encoding="utf-8").splitlines()
    with (dataset / splits.TESTING_LIST).open("a", encoding="utf-8") as handle:
        handle.write(validation[0] + "\n")
    with pytest.raises(ValueError, match="overlap"):
        splits.build_splits(dataset)


def test_listed_path_absent_from_disk_is_an_error(dataset):
    listed = (dataset / splits.TESTING_LIST).read_text(encoding="utf-8").splitlines()[0]
    dataset.joinpath(*PurePosixPath(listed).parts).unlink()
    with pytest.raises(FileNotFoundError, match="absent"):
        splits.build_splits(dataset)


def test_unparseable_clip_on_disk_raises(dataset):
    _touch(dataset / "yes" / "mystery.wav")
    with pytest.raises(ValueError, match="speaker id"):
        splits.build_splits(dataset)


def test_missing_background_directory_is_an_error(dataset):
    for path in (dataset / splits.BACKGROUND_DIRNAME).glob("*.wav"):
        path.unlink()
    (dataset / splits.BACKGROUND_DIRNAME).rmdir()
    with pytest.raises(FileNotFoundError, match="background"):
        splits.build_splits(dataset)


def test_too_few_background_recordings_is_an_error(tmp_path):
    root = make_dataset(tmp_path / "thin", background=("pink_noise.wav", "white_noise.wav"))
    with pytest.raises(ValueError, match="at least 3 background"):
        splits.build_splits(root)


def test_missing_dataset_root_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset root"):
        splits.build_splits(tmp_path / "not_here")


def test_split_missing_a_target_word_is_an_error(dataset):
    listed = set((dataset / splits.VALIDATION_LIST).read_text(encoding="utf-8").split()) | set(
        (dataset / splits.TESTING_LIST).read_text(encoding="utf-8").split()
    )
    # Remove only training clips, so the failure under test is a missing class
    # rather than a listed path that is absent from disk.
    for path in (dataset / "go").glob("*.wav"):
        if PurePosixPath("go", path.name).as_posix() not in listed:
            path.unlink()
    with pytest.raises(ValueError, match="missing target word"):
        splits.build_splits(dataset)


# --- reporting helpers --------------------------------------------------------


def test_summarize_reports_sizes_speakers_and_background(dataset):
    built = splits.build_splits(dataset)
    summary = splits.summarize(built)
    assert set(summary) == set(splits.SPLIT_NAMES)
    for name in splits.SPLIT_NAMES:
        assert summary[name]["clips"] == len(built.clips[name])
        assert summary[name]["speakers"] == len(built.speakers(name))
        assert summary[name]["background"]


def test_iter_clips_walks_requested_splits(dataset):
    built = splits.build_splits(dataset)
    assert len(list(splits.iter_clips(built))) == sum(
        len(built.clips[name]) for name in splits.SPLIT_NAMES
    )
    assert len(list(splits.iter_clips(built, ["test"]))) == len(built.clips["test"])
    with pytest.raises(KeyError, match="unknown split"):
        list(splits.iter_clips(built, ["nope"]))


def test_entries_use_pathlib_paths_that_exist(dataset):
    built = splits.build_splits(dataset)
    for entry in list(splits.iter_clips(built, ["val"]))[:20]:
        assert isinstance(entry.path, Path)
        assert entry.path.is_file()
        assert "\\" not in entry.key
