"""The torch loader. Thin by design: the policy it renders lives in `sampling`."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="the loader needs the train extra installed")

from torch.utils.data import DataLoader  # noqa: E402

from sentinel_kws.config import load_config  # noqa: E402
from sentinel_kws.data import cache as cache_module  # noqa: E402
from sentinel_kws.data import sampling  # noqa: E402
from sentinel_kws.data.dataset import PlanDataset  # noqa: E402
from sentinel_kws.features import mel_torch  # noqa: E402
from sentinel_kws.labels import NUM_CLASSES  # noqa: E402


@pytest.fixture(scope="module")
def loader_parts(tmp_path_factory, built_splits, data_config):
    directory = tmp_path_factory.mktemp("loader_cache")
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    cache = cache_module.WaveformCache.open(
        directory, built_splits, data_config.sample_rate, data_config.clip_samples
    )
    bank = cache_module.BackgroundBank.open(directory, built_splits, "val")
    plan = sampling.build_eval_plan(built_splits, bank, data_config, "val")
    return plan, cache, bank


def test_dataset_yields_waveforms_and_labels(loader_parts, data_config):
    plan, cache, bank = loader_parts
    dataset = PlanDataset(plan, cache, bank)
    assert len(dataset) == len(plan)
    waveform, label = dataset[0]
    assert waveform.shape == (data_config.clip_samples,)
    assert waveform.dtype == torch.float32
    assert 0 <= label < NUM_CLASSES


def test_dataset_yields_waveforms_not_features(loader_parts):
    """A per-item front end here would be a second feature path to keep in sync."""
    plan, cache, bank = loader_parts
    waveform, _ = PlanDataset(plan, cache, bank)[0]
    assert waveform.ndim == 1


def test_batches_stack_and_feed_the_batched_front_end(loader_parts, data_config):
    plan, cache, bank = loader_parts
    loader = DataLoader(PlanDataset(plan, cache, bank), batch_size=8, shuffle=False)
    waveforms, labels = next(iter(loader))
    assert waveforms.shape == (8, data_config.clip_samples)
    assert labels.shape == (8,)

    features = load_config().features
    spectrogram = mel_torch.LogMelSpectrogram(features, data_config.sample_rate)(waveforms)
    assert spectrogram.shape[:2] == (8, features.n_mels)


def test_two_passes_over_an_eval_dataset_are_identical(loader_parts):
    """The determinism of the plan has to survive the loader."""
    plan, cache, bank = loader_parts
    dataset = PlanDataset(plan, cache, bank)
    first = torch.stack([dataset[i][0] for i in range(16)])
    second = torch.stack([dataset[i][0] for i in range(16)])
    assert torch.equal(first, second)


def test_items_never_alias_the_memmap(loader_parts):
    """In-place augmentation downstream must not be able to reach the cache."""
    plan, cache, bank = loader_parts
    dataset = PlanDataset(plan, cache, bank)
    waveform, _ = dataset[0]
    waveform += 5.0
    again, _ = dataset[0]
    assert not torch.equal(waveform, again)


def test_a_transform_is_applied(loader_parts):
    plan, cache, bank = loader_parts
    dataset = PlanDataset(plan, cache, bank, transform=lambda w: np.zeros_like(w))
    waveform, _ = dataset[0]
    assert torch.all(waveform == 0)


def test_labels_come_back_in_plan_order(loader_parts):
    plan, cache, bank = loader_parts
    dataset = PlanDataset(plan, cache, bank)
    assert dataset.labels().tolist() == [e.label_index for e in plan]


def test_an_empty_plan_is_refused(loader_parts):
    _, cache, bank = loader_parts
    with pytest.raises(ValueError, match="plan is empty"):
        PlanDataset([], cache, bank)
