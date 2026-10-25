"""ONNX export of the pure-conv graph, and its parity check against PyTorch.

**The log-mel front end stays out of the export, as it stays out of the model** --
see `models/dscnn.py`. The exported graph takes `(batch, n_mels, n_frames)` features,
not a waveform; `mel_numpy` still runs in Python on both sides of the comparison.

**Batch is the only dynamic axis.** `n_mels` and `n_frames` are fixed by the config a
checkpoint carries, and the streaming daemon only ever feeds the model one window at
a time -- a graph that let the time axis vary would be solving a problem the deployed
model does not have, at the cost of an export that is harder to quantize.

**The legacy TorchScript-based exporter, not the default `dynamo=True` path.** The
newer exporter needs `onnxscript`, an extra dependency this project's `onnx` extra
does not carry, and the project is CPU-first and dependency-averse by design (see
`pyproject.toml`). The legacy path emits a deprecation warning and nothing else; it
is still the one exercised by `torch.onnx.export`'s own test suite as of the torch
version this project pins.

**Two runtimes behind one interface.** `PyTorchRuntime` and `OnnxRuntime` both
implement `replay.InferenceRuntime`, so `replay.replay_waveform` measures either one
through the identical windowing and the identical trigger. Softmax is applied in
both wrappers, in numpy or in torch, never inside the graph -- the exported model
emits logits, exactly as the trained one does.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sentinel_kws import __version__
from sentinel_kws.config import FeatureConfig
from sentinel_kws.features.mel_numpy import log_mel_spectrogram, mel_filterbank
from sentinel_kws.models.dscnn import DSCNN
from sentinel_kws.train.checkpoint import Checkpoint

#: Opset every export targets by default. Supported by every torch>=2.2 and
#: onnxruntime>=1.17 this project pins against; pass a different one for a specific
#: deployment target.
DEFAULT_OPSET = 17

#: Absolute tolerance on exported ONNX logits against the PyTorch checkpoint that
#: produced them, chosen analytically rather than fit to one run. These are logits,
#: not probabilities -- float32 does not accumulate identically across a multi-block
#: depthwise-separable stack run by two different kernels, and the gap grows roughly
#: with depth, not with the softmax-scale intuition that serves the 1e-4 mel-parity
#: tolerance. 1e-3 absolute, against logits that in practice span single digits, is
#: loose enough to tolerate that reassociation and tight enough to catch a real
#: divergence: a transposed axis, a dropped op, an opset incompatibility. It holds
#: for the checkpoint it was checked against; a materially different architecture or
#: width may need this re-justified, not loosened silently at the call site.
DEFAULT_PARITY_TOLERANCE = 1e-3

#: Seed for the synthetic parity inputs, fixed so two exports of the same checkpoint
#: are checked against the same inputs and a changed max_abs_diff means the export
#: changed, not that the inputs did.
DEFAULT_PARITY_SEED = 20261002


def export_onnx(
    checkpoint: Checkpoint,
    checkpoint_path: Path | str,
    n_frames: int,
    output: Path | str,
    opset: int = DEFAULT_OPSET,
) -> Path:
    """Export `checkpoint.model` to ONNX and stamp the artifact with its provenance.

    `checkpoint_path` is the file on disk, not reconstructible from `checkpoint`
    itself -- a loaded :class:`Checkpoint` does not know where it came from -- and
    its digest becomes part of the exported artifact's own metadata, so a reader
    holding only the `.onnx` file, with no results record in hand, can still name
    the checkpoint that produced it and recompute its hash to check.
    """
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    model = checkpoint.model.eval()
    dummy = torch.zeros(1, model.n_mels, n_frames, dtype=torch.float32)

    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(target),
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        # See the module docstring: the dynamo-based default needs onnxscript,
        # which this project does not depend on.
        dynamo=False,
    )
    _stamp_metadata(target, checkpoint, checkpoint_path, opset)
    return target


def _stamp_metadata(
    target: Path, checkpoint: Checkpoint, checkpoint_path: Path | str, opset: int
) -> None:
    """Attach checkpoint identity to the exported graph.

    The opset is already in the graph's own `opset_import`; what ONNX does not
    track on its own is which checkpoint, and which build of this project, produced
    the file -- so that is what gets added here.
    """
    import onnx

    digest = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
    proto = onnx.load(str(target))
    onnx.helper.set_model_props(
        proto,
        {
            "sentinel_kws_version": __version__,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": digest,
            "checkpoint_seed": str(checkpoint.seed),
            "checkpoint_epoch": str(checkpoint.epoch),
            "opset": str(opset),
        },
    )
    onnx.save(proto, str(target))


@dataclass(frozen=True)
class ParityResult:
    """Agreement between a PyTorch checkpoint and its ONNX export, over one batch.

    Established for the checkpoint and the inputs actually used here -- not a
    property of the export code in general. A different checkpoint, or a
    materially different width, can produce a different `max_abs_diff` from the
    identical export path and the identical inputs.
    """

    max_abs_diff: float
    windows: int
    tolerance: float

    @property
    def passed(self) -> bool:
        return self.max_abs_diff <= self.tolerance


def check_parity(
    model: DSCNN,
    onnx_path: Path | str,
    inputs: Sequence[np.ndarray],
    tolerance: float = DEFAULT_PARITY_TOLERANCE,
) -> ParityResult:
    """Max absolute difference between PyTorch and ONNX Runtime logits over `inputs`.

    Each input is `(n_mels, n_frames)`, run through both at batch size 1. A failure
    is a finding to report and stop on: the caller must not loosen `tolerance` to
    make a disagreeing export pass, which would publish an export nobody actually
    checked.
    """
    import onnxruntime as ort

    if not inputs:
        raise ValueError("parity needs at least one input")
    model = model.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    worst = 0.0
    with torch.no_grad():
        for features in inputs:
            batch = np.asarray(features, dtype=np.float32)[None, :, :]
            expected = model(torch.from_numpy(batch)).numpy()
            (actual,) = session.run(None, {input_name: batch})
            worst = max(worst, float(np.max(np.abs(actual - expected))))
    return ParityResult(max_abs_diff=worst, windows=len(inputs), tolerance=tolerance)


def parity_inputs(
    features: FeatureConfig,
    sample_rate: int,
    window_samples: int,
    seed: int = DEFAULT_PARITY_SEED,
) -> list[np.ndarray]:
    """Log-mel feature tensors shaped like the real ones the export will be fed.

    Built the way `tests/test_mel_parity.py` builds its edge cases: real waveforms
    through the real `mel_numpy` transform, not feature values invented directly --
    digital silence, full scale, and leading/trailing silence are the shapes that
    broke a front end in ways random noise did not, and they are worth re-checking
    after an export for the same reason.
    """
    bank = mel_filterbank(features, sample_rate)
    waveforms = _parity_waveforms(window_samples, sample_rate, seed)
    return [
        log_mel_spectrogram(wave, features, sample_rate, filterbank=bank)
        for wave in waveforms
    ]


def _parity_waveforms(n: int, sample_rate: int, seed: int) -> list[np.ndarray]:
    """Edge-case and seeded-random waveforms of `n` samples, mirroring mel parity."""
    silence = np.zeros(n, dtype=np.float32)
    full_scale = np.ones(n, dtype=np.float32)
    alternating = np.where(np.arange(n) % 2 == 0, 1.0, -1.0).astype(np.float32)

    leading_silence = np.zeros(n, dtype=np.float32)
    t = np.arange(n - n // 2) / sample_rate
    leading_silence[n // 2 :] = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    trailing_silence = leading_silence[::-1].copy()

    cases = [silence, full_scale, alternating, leading_silence, trailing_silence]

    rng = np.random.default_rng(seed)
    for _ in range(6):
        t = np.arange(n) / sample_rate
        envelope = np.exp(-((t - rng.uniform(0.2, 0.8)) ** 2) / rng.uniform(0.005, 0.05))
        tone = sum(
            rng.uniform(0.1, 1.0) * np.sin(2 * np.pi * rng.uniform(80, 7000) * t)
            for _ in range(3)
        )
        wave = (tone * envelope + rng.uniform(0.0, 0.05) * rng.standard_normal(n)).astype(
            np.float32
        )
        cases.append(wave)
    return cases


class PyTorchRuntime:
    """`replay.InferenceRuntime` over a loaded PyTorch checkpoint.

    Softmax is applied here, in torch, and nowhere upstream -- see `models/dscnn.py`
    on why the graph itself never does.
    """

    def __init__(self, model: DSCNN) -> None:
        self._model = model.eval()

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray:
        batch = torch.from_numpy(np.asarray(features, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            posteriors = torch.softmax(self._model(batch), dim=-1)
        return posteriors.squeeze(0).double().numpy()


class OnnxRuntime:
    """`replay.InferenceRuntime` over an ONNX Runtime session.

    Posteriors come from a numpy softmax, applied here: the exported graph is pure
    convolution by construction and carries none.

    `threads` sets `intra_op_num_threads` explicitly rather than leaving ONNX
    Runtime to choose one. `CLAUDE.md` requires a latency number to name the thread
    count it ran with, and a count the runtime picked for itself is not one this
    code can report with confidence.

    Checks the input shape itself, against the dims `export_onnx` fixed into the
    graph, before calling `session.run`. `DSCNN.forward`'s own n_mels guard is
    traced into a constant (see the TracerWarning at `dscnn.py`), so it carries no
    equivalent check -- without this, a wrong-shaped window would be caught only by
    ONNX Runtime's own input binding, as a bare `InvalidArgument` naming neither
    n_mels nor the usual cause, and only for as long as `export_onnx` keeps n_mels
    and n_frames out of `dynamic_axes`.
    """

    def __init__(self, path: Path | str, threads: int) -> None:
        import onnxruntime as ort

        if threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        #: What `export_onnx` stamped: names the checkpoint the graph came from.
        self.metadata = dict(self._session.get_modelmeta().custom_metadata_map)
        _, self._n_mels, self._n_frames = self._session.get_inputs()[0].shape

    def predict_posteriors(self, features: np.ndarray) -> np.ndarray:
        if features.shape != (self._n_mels, self._n_frames):
            raise ValueError(
                f"expected shape (n_mels={self._n_mels}, n_frames={self._n_frames}), "
                f"got {tuple(features.shape)}. A transposed spectrogram, "
                "(n_frames, n_mels), is the usual cause."
            )
        batch = np.asarray(features, dtype=np.float32)[None, :, :]
        (logits,) = self._session.run(None, {self._input_name: batch})
        shifted = logits[0] - np.max(logits[0])
        weights = np.exp(shifted)
        return (weights / weights.sum()).astype(np.float64)
