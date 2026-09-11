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
