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


def test_the_partition_is_the_written_out_assignment(dataset):
    """Not a rule that happens to produce it. Six files is an enumeration."""
    built = splits.build_splits(dataset)
    for name in splits.SPLIT_NAMES:
        assert [path.name for path in built.background[name]] == sorted(
            splits.BACKGROUND_ASSIGNMENT[name]
        )


def test_no_split_is_one_recording_or_only_synthetic_noise(dataset):
    """The two properties the assignment exists for.

    The hash partition it replaces gave val `white_noise` alone -- a split whose
    entire noise condition was a synthetic stationary generator -- and test
    `exercise_bike` alone. A curve measured against one of those predicts nothing
    about the other, which made the validation curve useless as a guide to the
    sweep. Two recordings per split, never both synthetic.

    Only two of the six recordings are synthetic, so `test` gets two real ones;
    the invariant is "not only synthetic", not "exactly one synthetic".
    """
    synthetic = {"pink_noise.wav", "white_noise.wav"}
    built = splits.build_splits(dataset)
    for name in splits.SPLIT_NAMES:
        names = {path.name for path in built.background[name]}
        assert len(names) == 2
        assert names - synthetic


def test_the_assignment_covers_every_recording_exactly_once():
    assigned = [n for names in splits.BACKGROUND_ASSIGNMENT.values() for n in names]
    assert sorted(assigned) == sorted(BACKGROUND_FILES)
    assert len(assigned) == len(set(assigned))
    assert set(splits.BACKGROUND_ASSIGNMENT) == set(splits.SPLIT_NAMES)


def test_an_unexpected_background_recording_raises_and_names_it(tmp_path):
    """A partition nobody chose still produces plausible accuracies."""
    root = make_dataset(
        tmp_path / "extra", background=(*BACKGROUND_FILES, "zzz_new_recording.wav")
    )
    with pytest.raises(ValueError, match="zzz_new_recording.wav"):
        splits.build_splits(root)


def test_a_missing_background_recording_raises_and_names_it(tmp_path):
    kept = tuple(n for n in BACKGROUND_FILES if n != "running_tap.wav")
    root = make_dataset(tmp_path / "short", background=kept)
    with pytest.raises(ValueError, match="running_tap.wav"):
        splits.build_splits(root)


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
    with pytest.raises(ValueError, match="do not match the partition"):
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


# --- the unthinned unknown pool -----------------------------------------------

#: `manifest_hash` of `make_dataset`'s default tree at seed 0 and ratio 0.1, taken
#: from the code as it stood before `unthinned_unknown` existed (commit 89033b2). A
#: fixture identity, not a measurement.
THINNED_MANIFEST_SEED_0 = "aaf50b3a73f38ead5f4856d1f4fb0e62e73e4d8bafa5138a9fb89b6eb70c97e7"


def test_the_unthinned_pool_is_larger_than_the_thinned_one_and_contains_it(dataset):
    built = splits.build_splits(dataset, unknown_ratio=0.1)
    for name in ("val", "test"):
        listed = (dataset / (splits.VALIDATION_LIST if name == "val" else splits.TESTING_LIST))
        expected = {
            key
            for key in listed.read_text(encoding="utf-8").split()
            if PurePosixPath(key).parts[0] in UNKNOWN_WORDS
        }
        full = [e.key for e in built.unthinned_unknown(name)]
        thinned = {e.key for e in built.unknown_pool(name)}
        assert len(full) == len(set(full))
        assert set(full) == expected
        assert thinned < set(full)
    assert built.unthinned_unknown("train") == built.unknown_pool("train")


def test_the_thinned_manifest_is_unchanged(dataset):
    """The accuracy records describe this composition; reading the pool must not move it."""
    built = splits.build_splits(dataset, seed=0, unknown_ratio=0.1)
    built.unthinned_unknown("test")
    assert splits.manifest_hash(built) == THINNED_MANIFEST_SEED_0


def test_the_real_thinned_manifest_still_matches_the_committed_accuracy_records():
    """Against the archive itself, where one is on disk. Skipped in CI, which has none."""
    from sentinel_kws import results
    from sentinel_kws.config import load_config

    repo = next(p for p in Path(splits.__file__).resolve().parents if (p / "results").is_dir())
    config = load_config()
    root = repo / config.data.root_path
    if not root.is_dir():
        pytest.skip(f"no dataset at {root}")
    # The baseline task only: a variant's input hash also covers its training music.
    accuracy = [r for r in results.load_records(repo / "results") if r.task == "accuracy"]
    if not accuracy:
        pytest.skip("no committed accuracy records")
    built = splits.build_splits(
        root, seed=config.data.seed, unknown_ratio=config.data.unknown_ratio
    )
    assert {r.provenance.input_hash for r in accuracy} == {splits.manifest_hash(built)}
