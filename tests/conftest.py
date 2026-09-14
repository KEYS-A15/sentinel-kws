"""Session fixtures shared across the dataset-layer tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import build_tree
from sentinel_kws import splits as splits_module
from sentinel_kws.config import DataConfig, load_config


@pytest.fixture(scope="session")
def dataset_root(tmp_path_factory) -> Path:
    return build_tree(tmp_path_factory.mktemp("speech_commands"))


@pytest.fixture(scope="session")
def data_config() -> DataConfig:
    """Ratios and geometry from configs/base.yaml, nothing hardcoded here."""
    return load_config().data


@pytest.fixture(scope="session")
def built_splits(dataset_root, data_config):
    return splits_module.build_splits(
        dataset_root, seed=data_config.seed, unknown_ratio=data_config.unknown_ratio
    )


@pytest.fixture(scope="session")
def smoke_config_path(tmp_path_factory, dataset_root) -> Path:
    """`configs/base.yaml` retargeted at the miniature tree and shrunk to smoke size.

    Derived from the shipped config rather than written out, so a key added to the
    real config reaches these tests instead of leaving them passing against a
    config shape nothing else uses.

    The model is small and the run is two epochs because these tests check
    machinery -- that loss moves, that a seed reproduces, that a record validates --
    and none of that needs a model that could learn anything. There are no accuracy
    thresholds here for the same reason.
    """
    import yaml

    from sentinel_kws.config import default_config_path

    raw = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    raw["data"]["root"] = dataset_root.as_posix()
    raw["model"]["width"] = 8
    raw["model"]["blocks"] = 1
    raw["train"]["epochs"] = 2
    raw["train"]["warmup_epochs"] = 0
    raw["train"]["batch_size"] = 32
    # A rate the shipped config does not use: fourteen steps at 1e-3 move a loss by
    # less than the noise between two of them, and a test that cannot tell training
    # from not-training is not testing training.
    raw["train"]["lr"] = 1.0e-2
    raw["eval"]["snr_db_sweep"] = [None, 10, 0]
    target = tmp_path_factory.mktemp("smoke_config") / "smoke.yaml"
    target.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return target


@pytest.fixture(scope="session")
def smoke_config(smoke_config_path):
    return load_config(smoke_config_path)


@pytest.fixture(scope="session")
def smoke_cache_dir(tmp_path_factory, built_splits, data_config) -> Path:
    """A built waveform cache over the miniature tree, shared by the training tests."""
    from sentinel_kws.data import cache as cache_module

    directory = tmp_path_factory.mktemp("train_cache")
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    return directory


@pytest.fixture
def smoke_cache(smoke_cache_dir, built_splits, data_config):
    from sentinel_kws.data import cache as cache_module

    return cache_module.WaveformCache.open(
        smoke_cache_dir, built_splits, data_config.sample_rate, data_config.clip_samples
    )
