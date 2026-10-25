from pathlib import Path

import pytest
import yaml

from sentinel_kws import results
from sentinel_kws.config import (
    AugmentConfig,
    DataConfig,
    FeatureConfig,
    default_config_path,
    from_mapping,
    intervention_config_path,
    load_config,
    to_mapping,
    variant_suffix,
)


def test_the_shipped_config_parses():
    config = load_config()
    assert config.source == default_config_path()
    assert config.model.name
    assert config.train.seeds
    assert config.eval.snr_db_sweep[0] is None, "the sweep must start with the clean condition"


def test_default_path_is_found_from_the_package_not_the_cwd(tmp_path, monkeypatch):
    """A job launched from any directory must read the same configuration."""
    monkeypatch.chdir(tmp_path)
    assert default_config_path().is_file()


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.fixture
def raw() -> dict:
    return yaml.safe_load(default_config_path().read_text(encoding="utf-8"))


def test_a_missing_key_raises_naming_it(tmp_path, raw):
    del raw["features"]["n_mels"]
    with pytest.raises(KeyError, match="n_mels"):
        load_config(_write(tmp_path, raw))


def test_an_unknown_key_raises_naming_it(tmp_path, raw):
    """A typo'd key looks like it is in effect and is not."""
    raw["features"]["n_mel"] = 40
    with pytest.raises(KeyError, match="n_mel"):
        load_config(_write(tmp_path, raw))


def test_a_missing_section_raises_naming_it(tmp_path, raw):
    del raw["augment"]
    with pytest.raises(KeyError, match="augment"):
        load_config(_write(tmp_path, raw))


def test_an_unknown_section_raises(tmp_path, raw):
    raw["quantisation"] = {"bits": 8}
    with pytest.raises(KeyError, match="quantisation"):
        load_config(_write(tmp_path, raw))


def test_a_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_config(tmp_path / "absent.yaml")


def test_a_non_mapping_section_raises(tmp_path, raw):
    raw["features"] = [1, 2, 3]
    with pytest.raises(TypeError, match="must be a mapping"):
        load_config(_write(tmp_path, raw))


def test_clip_samples_derives_from_sample_rate():
    data = DataConfig(
        root="data/x", sample_rate=16000, clip_seconds=1.0, seed=0,
        unknown_ratio=0.1, silence_ratio=0.1,
    )
    assert data.clip_samples == 16000


def test_root_path_parses_posix_config_values_on_any_platform():
    """The config stores POSIX separators; deployment is Linux, dev is Windows."""
    data = DataConfig(
        root="data/speech_commands_v0.02", sample_rate=16000, clip_seconds=1.0,
        seed=0, unknown_ratio=0.1, silence_ratio=0.1,
    )
    assert data.root_path.parts == ("data", "speech_commands_v0.02")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("sample_rate", 0, "sample_rate"),
        ("clip_seconds", 0.0, "clip_seconds"),
        ("unknown_ratio", 1.0, "unknown_ratio"),
        ("silence_ratio", -0.1, "silence_ratio"),
    ],
)
def test_data_config_validates(field, value, message):
    kwargs = dict(
        root="d", sample_rate=16000, clip_seconds=1.0, seed=0,
        unknown_ratio=0.1, silence_ratio=0.1,
    )
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        DataConfig(**kwargs)


def test_feature_config_rejects_a_window_larger_than_the_transform():
    with pytest.raises(ValueError, match="win_length"):
        FeatureConfig(
            n_fft=256, hop_length=160, win_length=400, n_mels=40, f_min=20, f_max=7600
        )


def test_feature_config_rejects_an_inverted_band():
    with pytest.raises(ValueError, match="f_max"):
        FeatureConfig(
            n_fft=512, hop_length=160, win_length=400, n_mels=40, f_min=8000, f_max=20
        )


def test_feature_config_rejects_nonpositive_sizes():
    with pytest.raises(ValueError, match="n_mels"):
        FeatureConfig(
            n_fft=512, hop_length=160, win_length=400, n_mels=0, f_min=20, f_max=7600
        )


def test_n_freqs_matches_the_rfft_width():
    config = FeatureConfig(
        n_fft=512, hop_length=160, win_length=400, n_mels=40, f_min=20, f_max=7600
    )
    assert config.n_freqs == 257


def test_augment_config_validates():
    with pytest.raises(ValueError, match="snr_db_range"):
        AugmentConfig(100, 0.8, [20, 0], 0.0)
    with pytest.raises(ValueError, match="noise_prob"):
        AugmentConfig(100, 1.5, [0, 20], 0.0)
    with pytest.raises(ValueError, match="time_shift_ms"):
        AugmentConfig(-1, 0.8, [0, 20], 0.0)
    with pytest.raises(ValueError, match="music_unknown_share"):
        AugmentConfig(100, 0.8, [0, 20], 1.0)


def test_the_variant_config_is_the_base_config_with_one_key_added():
    base = to_mapping(load_config())
    variant = to_mapping(load_config(intervention_config_path()))
    assert "music_unknown_share" not in base["augment"]
    assert variant["augment"].pop("music_unknown_share") == 0.25
    assert variant == base


def test_the_variant_suffix_is_empty_for_the_baseline():
    assert load_config().augment.music_unknown_share is None
    assert variant_suffix(to_mapping(load_config())) == ""
    assert variant_suffix(to_mapping(load_config(intervention_config_path()))) == "-music0.25"


def test_an_unset_or_zero_share_serializes_as_if_the_key_did_not_exist(tmp_path):
    raw = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    raw["augment"]["music_unknown_share"] = 0.0
    zero = tmp_path / "zero.yaml"
    zero.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert to_mapping(load_config(zero)) == to_mapping(load_config())


def test_the_baseline_config_still_hashes_as_its_committed_records():
    """A config change that would orphan the baseline's records fails here, not when
    `sentinel reproduce` or a comparison refuses them later. The records pinned are
    the measurement passes run under `--config configs/base.yaml`; accuracy and
    export records carry the config of an older checkpoint instead."""
    path = default_config_path()
    measured = [
        r
        for r in results.load_records(path.parents[1] / "results")
        if r.kind in (results.KIND_DETECTION.name, results.KIND_FALSE_ACTIVATION.name)
        and not variant_suffix(r.provenance.config)
    ]
    assert measured
    expected = results.hash_mapping(to_mapping(load_config(path)))
    assert {r.provenance.config_hash for r in measured} == {expected}


# --- eval.threshold_sweep -----------------------------------------------------


def test_the_shipped_threshold_sweep_includes_the_configured_threshold():
    config = load_config()
    assert config.stream.threshold in config.eval.threshold_sweep


def test_a_threshold_sweep_without_the_configured_threshold_raises(tmp_path, raw):
    """A sweep that skips the deployed operating point measures everything but it."""
    raw["eval"]["threshold_sweep"] = [0.5, 0.9]
    with pytest.raises(ValueError, match="stream.threshold"):
        load_config(_write(tmp_path, raw))


def test_a_config_file_cannot_leave_the_threshold_sweep_null(tmp_path, raw):
    raw["eval"]["threshold_sweep"] = None
    with pytest.raises(KeyError, match="threshold_sweep"):
        load_config(_write(tmp_path, raw))


@pytest.mark.parametrize(
    ("sweep", "message"),
    [([], "empty"), ([0.0, 0.85], r"\(0, 1\]"), ([0.85, 1.5], r"\(0, 1\]"),
     ([0.85, 0.85], "twice")],
)
def test_a_malformed_threshold_sweep_raises(tmp_path, raw, sweep, message):
    raw["eval"]["threshold_sweep"] = sweep
    with pytest.raises(ValueError, match=message):
        load_config(_write(tmp_path, raw))


def test_a_checkpoint_config_from_before_the_threshold_sweep_still_loads():
    """Adding the key must not make the already-trained checkpoints unloadable.

    The absent key comes back as None -- the training run had no such setting --
    never as the shipped default, which would claim a setting the run did not have.
    """
    stored = to_mapping(load_config())
    del stored["eval"]["threshold_sweep"]
    rebuilt = from_mapping(stored)
    assert rebuilt.eval.threshold_sweep is None
    assert rebuilt.model == load_config().model


def test_a_checkpoint_config_missing_any_other_key_still_raises():
    """The allowance is for named, later, non-model keys only."""
    stored = to_mapping(load_config())
    del stored["features"]["n_mels"]
    with pytest.raises(KeyError, match="n_mels"):
        from_mapping(stored)
