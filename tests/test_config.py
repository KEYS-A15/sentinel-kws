from pathlib import Path

import pytest
import yaml

from sentinel_kws.config import (
    AugmentConfig,
    DataConfig,
    FeatureConfig,
    default_config_path,
    load_config,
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
        AugmentConfig(time_shift_ms=100, noise_prob=0.8, snr_db_range=[20, 0])
    with pytest.raises(ValueError, match="noise_prob"):
        AugmentConfig(time_shift_ms=100, noise_prob=1.5, snr_db_range=[0, 20])
    with pytest.raises(ValueError, match="time_shift_ms"):
        AugmentConfig(time_shift_ms=-1, noise_prob=0.8, snr_db_range=[0, 20])
