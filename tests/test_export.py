"""ONNX export and its parity check against PyTorch.

A silent divergence between the export and the checkpoint it came from would be the
same kind of failure the mel parity test guards against: both halves look correct
in isolation, and the symptom shows up later as an accuracy drop nobody can
localise. `check_parity` exists so that failure is caught at export time instead.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="export needs the train extra installed")
onnx = pytest.importorskip("onnx", reason="export needs the onnx extra installed")
pytest.importorskip("onnxruntime", reason="export needs the onnx extra installed")

from sentinel_kws.export import (  # noqa: E402
    DEFAULT_OPSET,
    DEFAULT_PARITY_TOLERANCE,
    OnnxRuntime,
    PyTorchRuntime,
    check_parity,
    export_onnx,
    parity_inputs,
)
from sentinel_kws.features.mel_numpy import num_frames  # noqa: E402
from sentinel_kws.labels import LABELS, NUM_CLASSES  # noqa: E402
from sentinel_kws.models import model_from_config  # noqa: E402
from sentinel_kws.replay import replay_waveform, stream_config_from  # noqa: E402
from sentinel_kws.train.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402

YES = 0


@pytest.fixture
def checkpoint(smoke_config, tmp_path):
    torch.manual_seed(0)
    model = model_from_config(smoke_config)
    model.eval()
    path = save_checkpoint(
        tmp_path / "best.pt", model, smoke_config, seed=7, epoch=3, val_accuracy=0.5
    )
    return load_checkpoint(path), path


@pytest.fixture
def n_frames(smoke_config):
    stream = stream_config_from(smoke_config)
    return num_frames(stream.window_samples, smoke_config.features)


@pytest.fixture
def exported(checkpoint, n_frames, tmp_path):
    loaded, path = checkpoint
    target = export_onnx(loaded, path, n_frames=n_frames, output=tmp_path / "model.onnx")
    return loaded, target


# --- export shape ---------------------------------------------------------------


def test_export_produces_a_loadable_model_with_the_expected_shapes(
    exported, smoke_config, n_frames
):
    _, onnx_path = exported
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)

    input_dims = proto.graph.input[0].type.tensor_type.shape.dim
    assert input_dims[0].dim_param  # batch: a symbolic name, not a fixed value
    assert input_dims[1].dim_value == smoke_config.features.n_mels
    assert input_dims[2].dim_value == n_frames

    output_dims = proto.graph.output[0].type.tensor_type.shape.dim
    assert output_dims[0].dim_param
    assert output_dims[1].dim_value == NUM_CLASSES


def test_export_accepts_a_batch_other_than_one(exported, smoke_config, n_frames):
    """Batch is the dynamic axis; the model must run at a batch it was not traced on."""
    import numpy as np
    import onnxruntime as ort

    _, onnx_path = exported
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    batch = np.zeros((5, smoke_config.features.n_mels, n_frames), dtype=np.float32)
    (logits,) = session.run(None, {"features": batch})
    assert logits.shape[0] == 5


def test_export_rejects_a_non_positive_frame_count(checkpoint, tmp_path):
    loaded, path = checkpoint
    with pytest.raises(ValueError, match="n_frames"):
        export_onnx(loaded, path, n_frames=0, output=tmp_path / "bad.onnx")


# --- metadata --------------------------------------------------------------------


def test_the_artifact_names_its_opset_and_checkpoint(exported, checkpoint):
    loaded, path = checkpoint
    _, onnx_path = exported
    proto = onnx.load(str(onnx_path))
    props = {entry.key: entry.value for entry in proto.metadata_props}

    assert props["opset"] == str(DEFAULT_OPSET)
    assert props["checkpoint_seed"] == str(loaded.seed)
    assert props["checkpoint_epoch"] == str(loaded.epoch)
    assert len(props["checkpoint_sha256"]) == 64

    import hashlib

    assert props["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    # The opset is also in the graph's own opset_import, not only in the stamped
    # metadata -- ONNX already tracks it, this just adds what it does not.
    assert proto.opset_import[0].version == DEFAULT_OPSET


# --- parity ------------------------------------------------------------------------


def test_parity_holds_for_this_checkpoint_on_the_described_inputs(exported, smoke_config):
    loaded, onnx_path = exported
    stream = stream_config_from(smoke_config)
    inputs = parity_inputs(
        smoke_config.features, smoke_config.data.sample_rate, stream.window_samples
    )
    result = check_parity(loaded.model, onnx_path, inputs)
    assert result.windows == len(inputs)
    assert result.passed, f"max abs diff {result.max_abs_diff} exceeds {result.tolerance}"
    assert result.max_abs_diff < DEFAULT_PARITY_TOLERANCE


def test_parity_rejects_an_export_of_a_different_checkpoint(
    exported, smoke_config, n_frames, tmp_path
):
    """A mismatched model and export must disagree loudly, not pass by coincidence."""
    _, onnx_path = exported
    torch.manual_seed(999)
    other = model_from_config(smoke_config)
    other.eval()

    stream = stream_config_from(smoke_config)
    inputs = parity_inputs(
        smoke_config.features, smoke_config.data.sample_rate, stream.window_samples
    )
    result = check_parity(other, onnx_path, inputs, tolerance=1e-6)
    assert not result.passed
    assert result.max_abs_diff > 1e-6


def test_parity_needs_at_least_one_input(exported):
    loaded, onnx_path = exported
    with pytest.raises(ValueError, match="at least one input"):
        check_parity(loaded.model, onnx_path, [])


def test_parity_inputs_match_the_export_window(smoke_config, n_frames):
    """Inputs must be the same (n_mels, n_frames) shape the export was fixed to."""
    stream = stream_config_from(smoke_config)
    inputs = parity_inputs(
        smoke_config.features, smoke_config.data.sample_rate, stream.window_samples
    )
    assert len(inputs) >= 6
    for features in inputs:
        assert features.shape == (smoke_config.features.n_mels, n_frames)


def test_a_wrong_n_mels_is_rejected_by_both_runtimes_with_a_comparable_message(
    exported, smoke_config, n_frames
):
    """`DSCNN.forward`'s n_mels guard is traced into a constant (see the
    TracerWarning at import time): the exported graph carries no node for it.
    `OnnxRuntime.predict_posteriors` checks the shape itself, against the dims
    `export_onnx` fixed into the graph, before calling `session.run` -- so both
    runtimes now raise `ValueError`, naming n_mels and the usual cause, instead of
    the PyTorch message on one side and a bare ONNX Runtime `InvalidArgument` (which
    names neither) on the other. `parity_inputs` only ever built well-formed
    windows, so this asymmetry was invisible to the existing parity test.
    """
    import numpy as np

    loaded, onnx_path = exported
    wrong = np.zeros((smoke_config.features.n_mels + 1, n_frames), dtype=np.float32)

    with pytest.raises(ValueError, match="n_mels"):
        PyTorchRuntime(loaded.model).predict_posteriors(wrong)

    with pytest.raises(ValueError, match="n_mels"):
        OnnxRuntime(onnx_path, threads=1).predict_posteriors(wrong)


# --- runtimes behind one interface -------------------------------------------------


def test_pytorch_and_onnx_runtimes_emit_posteriors(exported, smoke_config, n_frames):
    import numpy as np

    loaded, onnx_path = exported
    features = np.zeros((smoke_config.features.n_mels, n_frames), dtype=np.float32)

    torch_posteriors = PyTorchRuntime(loaded.model).predict_posteriors(features)
    onnx_posteriors = OnnxRuntime(onnx_path, threads=1).predict_posteriors(features)

    for posteriors in (torch_posteriors, onnx_posteriors):
        assert posteriors.shape == (len(LABELS),)
        assert posteriors.min() >= 0.0
        assert abs(float(posteriors.sum()) - 1.0) < 1e-6


def test_onnx_runtime_rejects_a_thread_count_below_one(exported):
    _, onnx_path = exported
    with pytest.raises(ValueError, match="threads"):
        OnnxRuntime(onnx_path, threads=0)


def test_onnx_runtime_sets_the_requested_thread_count(exported):
    _, onnx_path = exported
    runtime = OnnxRuntime(onnx_path, threads=2)
    assert runtime._session.get_session_options().intra_op_num_threads == 2


# --- the same replay measures either runtime ---------------------------------------


def test_pytorch_and_onnx_runtimes_produce_identical_detections_on_the_same_file(
    checkpoint, n_frames, smoke_config, tmp_path
):
    """`replay.replay_waveform` is one code path; this is what lets it measure
    either runtime and have the comparison mean something."""
    import numpy as np

    loaded, path = checkpoint
    # A deliberately lopsided classifier: logits[YES] dominates regardless of the
    # (untrained, near-random) conv features, so the two runtimes have real,
    # non-trivial detections to agree or disagree on, not two empty lists.
    with torch.no_grad():
        loaded.model.classifier.bias.zero_()
        loaded.model.classifier.bias[YES] = 50.0

    onnx_path = export_onnx(loaded, path, n_frames=n_frames, output=tmp_path / "model.onnx")

    stream = stream_config_from(smoke_config)
    rng = np.random.default_rng(0)
    waveform = (0.01 * rng.standard_normal(stream.sample_rate * 5)).astype(np.float32)

    pytorch_result = replay_waveform(
        waveform,
        stream.sample_rate,
        smoke_config.features,
        stream,
        PyTorchRuntime(loaded.model),
    )
    onnx_result = replay_waveform(
        waveform,
        stream.sample_rate,
        smoke_config.features,
        stream,
        OnnxRuntime(onnx_path, threads=1),
    )

    assert pytorch_result.detections  # the lopsided bias must actually make it fire
    assert len(pytorch_result.detections) == len(onnx_result.detections)
    for a, b in zip(pytorch_result.detections, onnx_result.detections, strict=True):
        assert a.index == b.index
        assert a.label == b.label
        assert a.timestamp == pytest.approx(b.timestamp)
        assert a.score == pytest.approx(b.score, abs=1e-3)
