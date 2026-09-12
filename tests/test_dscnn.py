"""DS-CNN structural tests.

No accuracy assertions anywhere in this file. Nothing is trained yet, and a
threshold asserted against random weights is a number invented to be passed. What
is checked here is shape, determinism, parameter accounting and gradient flow --
the properties a training run needs in order to be worth executing at all.
"""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch", reason="the model needs the train extra installed")

from sentinel_kws.config import load_config  # noqa: E402
from sentinel_kws.labels import NUM_CLASSES  # noqa: E402
from sentinel_kws.models import ARCHITECTURES, build_model, model_from_config  # noqa: E402
from sentinel_kws.models.dscnn import DSCNN  # noqa: E402


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def n_frames(config):
    """Frames in a one-second clip, derived from the config, never a literal."""
    from sentinel_kws.features.mel_numpy import num_frames

    return num_frames(config.data.clip_samples, config.features)


@pytest.fixture
def model(config):
    return model_from_config(config)


def _features(batch: int, n_mels: int, frames: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(batch, n_mels, frames, generator=generator)


# --- shape --------------------------------------------------------------------


def test_forward_maps_a_batch_to_twelve_logits(model, config, n_frames):
    out = model(_features(8, config.features.n_mels, n_frames))
    assert out.shape == (8, NUM_CLASSES)


def test_the_graph_emits_logits_not_posteriors(model, config, n_frames):
    """The trigger policy applies softmax at the call site and checks it was applied."""
    out = model(_features(4, config.features.n_mels, n_frames))
    sums = out.sum(dim=1)
    assert not torch.allclose(sums, torch.ones_like(sums), atol=1e-3)
    assert not any(isinstance(m, torch.nn.Softmax) for m in model.modules())
    assert model.describe()["emits"] == "logits"


def test_pooling_is_global_so_frame_count_is_free(model, config, n_frames):
    """A longer streaming window must not need a reshaped classifier."""
    short = model(_features(2, config.features.n_mels, n_frames))
    long = model(_features(2, config.features.n_mels, n_frames * 3))
    assert short.shape == long.shape == (2, NUM_CLASSES)


def test_a_transposed_spectrogram_is_refused(model, config, n_frames):
    """(batch, n_frames, n_mels) is what most libraries emit and is not this layout."""
    with pytest.raises(ValueError, match="transposed"):
        model(_features(2, n_frames, config.features.n_mels))


def test_a_two_dimensional_input_is_refused(model, config, n_frames):
    with pytest.raises(ValueError, match=r"batch, n_mels, n_frames"):
        model(torch.randn(config.features.n_mels, n_frames))


# --- parameter accounting -----------------------------------------------------


def test_parameter_count_is_stable_across_construction(config):
    first = model_from_config(config)
    second = model_from_config(config)
    assert first.parameter_count() == second.parameter_count()
    assert first.parameter_count() == sum(p.numel() for p in first.parameters())
    assert first.parameter_count(trainable_only=True) == first.parameter_count()


def test_parameter_count_is_a_pure_function_of_config(config):
    """Width and depth decide the count; nothing else may.

    A count that moved with input length or with a source constant would make two
    rows of a results table incomparable, and the params column of the README is
    generated from exactly this number.
    """
    base = model_from_config(config).parameter_count()

    wider = dataclasses.replace(config.model, width=config.model.width * 2)
    deeper = dataclasses.replace(config.model, blocks=config.model.blocks + 1)
    n_mels = config.features.n_mels
    assert build_model(wider, n_mels=n_mels).parameter_count() > base
    assert build_model(deeper, n_mels=n_mels).parameter_count() > base

    # Same config, different input length: identical count, because the pooling is
    # global and the classifier never sees n_frames.
    model = model_from_config(config)
    model(_features(1, n_mels, 40))
    assert model.parameter_count() == base


def test_describe_reports_the_graph_that_was_built(config):
    model = model_from_config(config)
    described = model.describe()
    assert described["architecture"] == config.model.name
    assert described["width"] == config.model.width
    assert described["blocks"] == config.model.blocks
    assert described["stem_kernel"] == list(config.model.stem_kernel)
    assert described["stem_stride"] == list(config.model.stem_stride)
    assert described["block_kernel"] == list(config.model.block_kernel)
    assert described["n_mels"] == config.features.n_mels
    assert described["num_classes"] == NUM_CLASSES
    assert described["parameters"] == model.parameter_count()


# --- batch norm and eval mode -------------------------------------------------


def test_eval_mode_accepts_a_batch_of_one(model, config, n_frames):
    """Streaming feeds one window at a time; batch norm must not object.

    In train mode a batch of one is a degenerate statistic. The daemon always runs
    in eval mode, so this is the path that has to work, and it is the path a
    forgotten `model.eval()` breaks.
    """
    model.eval()
    with torch.no_grad():
        out = model(_features(1, config.features.n_mels, n_frames))
    assert out.shape == (1, NUM_CLASSES)
    assert torch.isfinite(out).all()


def test_train_mode_on_a_batch_of_one_is_not_silently_wrong(model, config, n_frames):
    """Batch norm over a batch of one still has spatial statistics to use.

    Asserted rather than assumed: BatchNorm1d would raise here, and if the
    architecture ever pooled before its last normalisation this test is what
    notices.
    """
    model.train()
    out = model(_features(1, config.features.n_mels, n_frames))
    assert torch.isfinite(out).all()


def test_eval_mode_is_deterministic_for_fixed_weights(model, config, n_frames):
    """Dropout and batch-norm running stats must both be frozen.

    Two identical inputs giving two different answers in eval mode would make a
    latency measurement and an accuracy measurement disagree about what the model
    predicted, with no way to tell which was right.
    """
    model.eval()
    x = _features(4, config.features.n_mels, n_frames)
    with torch.no_grad():
        first = model(x)
        second = model(x)
    assert torch.equal(first, second)


def test_forward_is_deterministic_given_fixed_weights(config, n_frames):
    """Same seed, same weights, same logits -- across two separate constructions."""
    x = _features(4, config.features.n_mels, n_frames)
    torch.manual_seed(1234)
    first = model_from_config(config)
    torch.manual_seed(1234)
    second = model_from_config(config)
    first.eval()
    second.eval()
    with torch.no_grad():
        assert torch.equal(first(x), second(x))


def test_eval_mode_does_not_move_batch_norm_running_statistics(model, config, n_frames):
    """An evaluation pass that updates running stats changes the model it measures."""
    model.eval()
    before = model.stem_norm.running_mean.clone()
    with torch.no_grad():
        model(_features(8, config.features.n_mels, n_frames))
    assert torch.equal(before, model.stem_norm.running_mean)


# --- gradients ----------------------------------------------------------------


def test_gradients_reach_every_parameter(model, config, n_frames):
    """A parameter with no gradient is dead weight that still costs bytes on device.

    Named in the failure message, because "some parameter has no grad" is not
    actionable and "blocks.3.depthwise.weight has no grad" is.
    """
    model.train()
    out = model(_features(4, config.features.n_mels, n_frames))
    out.sum().backward()

    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == [], f"no gradient reached {missing}"
    dead = [
        name
        for name, p in model.named_parameters()
        if p.grad is not None and not bool(p.grad.abs().sum() > 0)
    ]
    assert dead == [], f"zero gradient reached {dead}"


def test_gradients_are_finite(model, config, n_frames):
    model.train()
    out = model(_features(4, config.features.n_mels, n_frames))
    out.sum().backward()
    for name, p in model.named_parameters():
        assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"


# --- dispatch and validation --------------------------------------------------


def test_build_model_dispatches_on_the_configured_name(config):
    assert config.model.name in ARCHITECTURES
    assert isinstance(model_from_config(config), DSCNN)


def test_an_unknown_architecture_raises_rather_than_defaulting(config):
    """Falling back to a default would report one architecture and run another."""
    unknown = dataclasses.replace(config.model, name="transformer-xl")
    with pytest.raises(ValueError, match="unknown model.name"):
        build_model(unknown, n_mels=config.features.n_mels)


def test_dscnn_refuses_a_config_naming_another_architecture(config):
    unknown = dataclasses.replace(config.model, name="not-dscnn")
    with pytest.raises(ValueError, match="build_model"):
        DSCNN(unknown, n_mels=config.features.n_mels)


def test_a_stem_kernel_wider_than_the_mel_axis_raises(config):
    """The stem would never see a complete window, and every band would be padding."""
    too_tall = dataclasses.replace(
        config.model, stem_kernel=[config.features.n_mels + 1, 4]
    )
    with pytest.raises(ValueError, match="exceeds n_mels"):
        build_model(too_tall, n_mels=config.features.n_mels)


@pytest.mark.parametrize(
    "field, value",
    [
        ("width", 0),
        ("blocks", 0),
        ("dropout", 1.0),
        ("stem_kernel", [3]),
        ("stem_stride", [1, 0]),
        ("block_kernel", [3, 3, 3]),
    ],
)
def test_model_config_validates_its_shape(config, field, value):
    with pytest.raises(ValueError, match=f"model.{field}"):
        dataclasses.replace(config.model, **{field: value})
