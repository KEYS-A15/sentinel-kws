"""Checkpoint tests: a `.pt` describes itself, and it reproduces its own logits.

The failure these guard against is silent. A checkpoint that does not carry its
config gets rebuilt under whatever config is on disk at load time, the weights load
without complaint, the front end is built at a different `n_mels`, and the accuracy
is simply wrong. Nothing raises, and it looks like a training problem.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="checkpoints need the train extra installed")

import dataclasses  # noqa: E402

from sentinel_kws.config import to_mapping  # noqa: E402
from sentinel_kws.labels import LABELS  # noqa: E402
from sentinel_kws.models import model_from_config  # noqa: E402
from sentinel_kws.train.checkpoint import (  # noqa: E402
    CHECKPOINT_VERSION,
    checkpoint_name,
    config_matches,
    load_checkpoint,
    save_checkpoint,
)


@pytest.fixture
def written(smoke_config, tmp_path):
    torch.manual_seed(0)
    model = model_from_config(smoke_config)
    model.eval()
    path = save_checkpoint(
        tmp_path / "best.pt", model, smoke_config, seed=4, epoch=1, val_accuracy=0.5
    )
    return model, path


def _features(config) -> torch.Tensor:
    from sentinel_kws.features.mel_numpy import num_frames

    generator = torch.Generator().manual_seed(11)
    frames = num_frames(config.data.clip_samples, config.features)
    return torch.randn(3, config.features.n_mels, frames, generator=generator)


def test_a_checkpoint_round_trips_and_reproduces_its_logits(written, smoke_config):
    """Bit-identical, not close. A checkpoint that nearly reproduces its own output
    is a checkpoint that has lost something, and 'nearly' is how a dtype or a
    buffer-loading bug hides."""
    model, path = written
    features = _features(smoke_config)
    with torch.no_grad():
        before = model(features)
        after = load_checkpoint(path).model(features)
    assert torch.equal(before, after)


def test_the_file_carries_the_config_and_the_seed(written, smoke_config):
    _, path = written
    loaded = load_checkpoint(path)
    assert loaded.seed == 4
    assert loaded.epoch == 1
    assert loaded.val_accuracy == pytest.approx(0.5)
    assert to_mapping(loaded.config) == to_mapping(smoke_config)
    assert loaded.version == CHECKPOINT_VERSION


def test_the_loaded_config_forgets_where_the_file_lived(written):
    """`source` is not part of the settings; carrying it would make two identical
    configs read from different checkouts hash differently."""
    _, path = written
    assert load_checkpoint(path).config.source is None


def test_the_model_comes_back_in_eval_mode(written):
    _, path = written
    assert not load_checkpoint(path).model.training


def test_the_class_order_is_stored_and_checked(written):
    _, path = written
    assert load_checkpoint(path).labels == LABELS

    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["labels"] = list(reversed(LABELS))
    torch.save(payload, path)
    with pytest.raises(ValueError, match="class order"):
        load_checkpoint(path)


def test_a_newer_schema_version_is_refused_rather_than_half_read(written):
    _, path = written
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["version"] = CHECKPOINT_VERSION + 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="version"):
        load_checkpoint(path)


def test_a_missing_field_names_itself(written):
    _, path = written
    payload = torch.load(path, map_location="cpu", weights_only=True)
    del payload["seed"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="missing field"):
        load_checkpoint(path)


def test_a_config_section_the_build_does_not_know_raises(written):
    """Rather than constructing a Config with a silently defaulted field."""
    _, path = written
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["config"]["nonsense"] = {"a": 1}
    torch.save(payload, path)
    with pytest.raises(KeyError, match="unknown section"):
        load_checkpoint(path)


def test_a_missing_file_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no checkpoint"):
        load_checkpoint(tmp_path / "absent.pt")


def test_the_filename_carries_the_seed_so_a_sweep_does_not_collide():
    assert checkpoint_name(0) != checkpoint_name(1)
    assert "seed2" in checkpoint_name(2)


def test_a_variant_checkpoint_cannot_overwrite_the_baselines():
    assert checkpoint_name(0) == "best_seed0.pt"
    assert checkpoint_name(0, "-music0.25") == "best_seed0-music0.25.pt"


def test_training_under_a_music_share_is_refused_until_sampling_draws_music(smoke_config):
    from dataclasses import replace

    from sentinel_kws.train.loop import train_one_seed

    augment = replace(smoke_config.augment, music_unknown_share=0.25)
    with pytest.raises(NotImplementedError, match="music_unknown_share"):
        train_one_seed(replace(smoke_config, augment=augment), None, None, seed=0)


def test_config_drift_names_the_sections_that_differ(written, smoke_config):
    _, path = written
    loaded = load_checkpoint(path)
    assert config_matches(loaded, smoke_config) == []

    widened = dataclasses.replace(
        smoke_config, model=dataclasses.replace(smoke_config.model, width=16)
    )
    assert config_matches(loaded, widened) == ["model"]
