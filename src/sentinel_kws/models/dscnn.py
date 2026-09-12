"""DS-CNN keyword spotter, after Zhang et al. (2017).

> Zhang, Y., Suda, N., Lai, L. and Chandra, V. (2017). *Hello Edge: Keyword
> Spotting on Microcontrollers.* arXiv:1711.07128.

A strided convolution over the spectrogram, a stack of depthwise-separable blocks
each with batch norm and ReLU, global average pooling, and a linear classifier.
Width and depth come from `configs/base.yaml` through
:class:`~sentinel_kws.config.ModelConfig`; nothing here is a constant, so a width
sweep is a config edit and the results record describes the graph that ran.

**The log-mel front end stays outside this graph. That is a decision, not an
omission.** The model takes `(batch, n_mels, n_frames)` and knows nothing about
audio -- no sample rate, no FFT, no filterbank. Three reasons, recorded here so
nobody has to relitigate them:

- The Phase 3 MCU tier cannot run an FFT inside a TFLite Micro graph. A front end
  fused into the model would have to be unfused again to deploy there, and the
  unfusing is exactly where a trained-vs-deployed feature mismatch gets
  introduced.
- `features.mel_numpy` is already canonical and parity-tested against
  `features.mel_torch`, so the deployed feature path is settled. Adding a third
  implementation inside the graph would reopen a question that is closed.
- A graph that is pure convolution quantizes to INT8 without an argument about how
  to quantize a spectrogram op. Log-mel has a wide dynamic range and a logarithm
  in it; convolution and batch norm do not.

The cost is real and permanent: **the parity test is load-bearing for the life of
the project.** If `mel_numpy` and `mel_torch` ever drift, this model is trained on
one front end and deployed on another, and the symptom is an accuracy drop after
export that looks like an export bug and is not. No runtime check can catch it,
because both halves are correct in isolation.

**No softmax in the graph.** The forward pass returns twelve logits. The trigger
policy in `streaming.py` requires posteriors and rejects anything that does not sum
to 1, so the softmax belongs at the call site, where it is applied once and
checked -- not baked in here, where a second application would go unnoticed and a
temperature could never be applied.

See `mel_numpy`'s module docstring for why this project feeds 40 log-mel bands
rather than the reference's 10 MFCCs: accuracy here is **not** directly comparable
to the published DS-CNN numbers, and a gap against that baseline is a different
front end, not a bug.
"""

from __future__ import annotations

import torch
from torch import nn

from sentinel_kws.config import ModelConfig
from sentinel_kws.labels import NUM_CLASSES

#: Architecture name this module implements, matched against `model.name`.
ARCHITECTURE = "dscnn"


def _same_padding(kernel: tuple[int, int]) -> tuple[int, int]:
    """Padding that keeps an odd-kernel convolution's spatial size at stride 1.

    An even kernel loses a row or column here rather than padding asymmetrically.
    That is deliberate: asymmetric padding is the one convolution detail that ONNX
    exporters and TFLite Micro disagree about, and a graph that never needs it
    exports to the same shape everywhere.
    """
    return (kernel[0] // 2, kernel[1] // 2)


class SeparableBlock(nn.Module):
    """Depthwise convolution, then pointwise, each followed by batch norm and ReLU.

    This block is where the reference architecture's parameter budget comes from: a
    full 3x3 convolution at width 64 costs 64*64*9 weights, the separable pair
    costs 64*9 + 64*64. Batch norm sits between each convolution and its
    nonlinearity, per the reference, and both convolutions omit their bias -- the
    batch norm that follows has one, and a redundant bias is a parameter that
    trains to nothing while still being exported and quantized.
    """

    def __init__(self, channels: int, kernel: tuple[int, int]) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel,
            padding=_same_padding(kernel),
            groups=channels,
            bias=False,
        )
        self.depthwise_norm = nn.BatchNorm2d(channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.pointwise_norm = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.depthwise_norm(self.depthwise(x)))
        return self.activation(self.pointwise_norm(self.pointwise(x)))


class DSCNN(nn.Module):
    """DS-CNN over a log-mel spectrogram.

    Input is `(batch, n_mels, n_frames)` -- the layout
    :func:`~sentinel_kws.features.mel_numpy.log_mel_spectrogram` emits, batched.
    Output is `(batch, num_classes)` logits.

    `n_mels` is a constructor argument rather than something inferred at the first
    forward pass, so a transposed input -- `(batch, n_frames, n_mels)`, which is
    what most spectrogram libraries emit -- raises immediately instead of training
    to a plausible-looking accuracy along the wrong axis.
    """

    def __init__(
        self,
        config: ModelConfig,
        n_mels: int,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        if config.name != ARCHITECTURE:
            raise ValueError(
                f"DSCNN cannot be built from model.name {config.name!r}; "
                "use models.build_model to dispatch on the configured name"
            )
        if n_mels <= 0:
            raise ValueError(f"n_mels must be positive, got {n_mels}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be at least 2, got {num_classes}")

        self._config = config
        self._n_mels = int(n_mels)
        self._num_classes = int(num_classes)

        kernel = config.stem_kernel_size
        if kernel[0] > self._n_mels:
            raise ValueError(
                f"model.stem_kernel frequency extent {kernel[0]} exceeds n_mels "
                f"({self._n_mels}): the stem would never see a complete window"
            )

        self.stem = nn.Conv2d(
            1,
            config.width,
            kernel_size=kernel,
            stride=config.stem_stride_size,
            padding=_same_padding(kernel),
            bias=False,
        )
        self.stem_norm = nn.BatchNorm2d(config.width)
        self.activation = nn.ReLU(inplace=False)
        self.blocks = nn.ModuleList(
            SeparableBlock(config.width, config.block_kernel_size)
            for _ in range(config.blocks)
        )
        # Dropout before the classifier only. Dropout between convolutional blocks
        # fights the batch norm inside each of them, and the reference puts it here.
        self.dropout = nn.Dropout(config.dropout)
        # Global average pooling rather than a flatten: it makes the parameter
        # count independent of n_frames, so a model trained on one-second clips can
        # be fed a longer streaming window without reshaping the classifier.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(config.width, self._num_classes)

    @property
    def config(self) -> ModelConfig:
        return self._config

    @property
    def n_mels(self) -> int:
        return self._n_mels

    @property
    def num_classes(self) -> int:
        return self._num_classes

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Logits for a batch of log-mel spectrograms.

        No softmax: see the module docstring. The caller applies it once, and the
        trigger policy checks that it was applied.
        """
        if features.ndim != 3:
            raise ValueError(
                f"expected (batch, n_mels, n_frames), got shape {tuple(features.shape)}"
            )
        if features.shape[1] != self._n_mels:
            raise ValueError(
                f"expected n_mels={self._n_mels} on dim 1, got {features.shape[1]} in "
                f"shape {tuple(features.shape)}. A transposed spectrogram, "
                "(batch, n_frames, n_mels), is the usual cause."
            )

        x = features.unsqueeze(1)
        x = self.activation(self.stem_norm(self.stem(x)))
        for block in self.blocks:
            x = block(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))

    def parameter_count(self, trainable_only: bool = False) -> int:
        """Total parameters, for the metrics block of a results record.

        A pure function of the configuration: the count is decided by width, depth
        and the kernel sizes alone, with no dependence on `n_frames` because the
        pooling is global. A parameter count that shifted with input length would
        make two rows of a results table incomparable.
        """
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad or not trainable_only
        )

    def describe(self) -> dict[str, object]:
        """Architecture summary for a results record, read off the built modules.

        Taken from the live graph rather than restated from the config, so a record
        cannot describe an architecture that was not the one constructed.
        """
        return {
            "architecture": ARCHITECTURE,
            "n_mels": self._n_mels,
            "num_classes": self._num_classes,
            "width": self._config.width,
            "blocks": len(self.blocks),
            "stem_kernel": list(self.stem.kernel_size),
            "stem_stride": list(self.stem.stride),
            "block_kernel": list(self.blocks[0].depthwise.kernel_size),
            "dropout": float(self.dropout.p),
            "parameters": self.parameter_count(),
            "trainable_parameters": self.parameter_count(trainable_only=True),
            "emits": "logits",
        }
