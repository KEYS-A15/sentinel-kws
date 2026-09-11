"""Batched log-mel front end for training.

A mirror of :mod:`sentinel_kws.features.mel_numpy`, which is canonical. This
module exists only because training wants a batched, autograd-friendly version;
every convention it implements is decided there, and `tests/test_mel_parity.py`
holds the two to 1e-4 on real-shaped inputs.

The mel filterbank is **built by the numpy module and converted**, not
reimplemented. Two independent filterbank constructions would agree until
somebody changed a rounding rule in one of them, and the resulting mismatch
between the trained model and the deployed front end would show up as an
accuracy drop after export that nobody could localise.

`torch.stft` is not used: it centre-pads by default and pads a short window
symmetrically inside `n_fft`. Both conventions differ from the streaming front
end, which has no future samples to centre on. Explicit unfold and `rfft` keep
the two implementations line-for-line comparable.

The transform runs in **float64** and the result is cast to float32, mirroring
the canonical module. A quiet mel band is a near-cancellation of much larger bin
energies, and in float32 the residual is numerical noise that differs between
FFT implementations -- enough to put the two front ends out of agreement by more
than the parity tolerance. The cost is one double-precision 512-point transform
per 10 ms frame, which is not where training time goes. `compute_dtype` is
exposed for anyone who decides otherwise; the parity test pins the default.

See the numpy module's docstring for why this project feeds log-mel rather than
the MFCCs of the published DS-CNN baseline.
"""

from __future__ import annotations

import torch

from sentinel_kws.config import FeatureConfig
from sentinel_kws.features.mel_numpy import LOG_FLOOR, hann_window, mel_filterbank, num_frames

#: Precision the transform runs in. See the module docstring: float32 leaves the
#: two front ends disagreeing by more than the parity tolerance.
COMPUTE_DTYPE = torch.float64


def mel_filterbank_tensor(
    config: FeatureConfig,
    sample_rate: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The canonical filterbank as a tensor, shape `(n_mels, n_freqs)`."""
    bank = mel_filterbank(config, sample_rate)
    return torch.as_tensor(bank, dtype=dtype, device=device)


def hann_window_tensor(
    win_length: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The canonical periodic Hann window as a tensor."""
    return torch.as_tensor(hann_window(win_length), dtype=dtype, device=device)


class LogMelSpectrogram(torch.nn.Module):
    """Log-mel front end as a module, so the filterbank is built once.

    The window and filterbank are registered as non-persistent buffers: they move
    with `.to(device)` but stay out of the checkpoint. Saving them would let a
    checkpoint carry a filterbank that disagrees with the config it is loaded
    under, and the mismatch would be invisible.
    """

    def __init__(
        self,
        config: FeatureConfig,
        sample_rate: int,
        log_floor: float = LOG_FLOOR,
        compute_dtype: torch.dtype = COMPUTE_DTYPE,
    ) -> None:
        super().__init__()
        if log_floor <= 0.0:
            raise ValueError(f"log_floor must be positive, got {log_floor}")
        self.config = config
        self.sample_rate = int(sample_rate)
        self.log_floor = float(log_floor)
        self.compute_dtype = compute_dtype
        self.register_buffer(
            "window",
            hann_window_tensor(config.win_length, dtype=compute_dtype),
            persistent=False,
        )
        self.register_buffer(
            "filterbank",
            mel_filterbank_tensor(config, sample_rate, dtype=compute_dtype),
            persistent=False,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return log_mel_spectrogram(
            waveform,
            self.config,
            self.sample_rate,
            log_floor=self.log_floor,
            window=self.window,
            filterbank=self.filterbank,
            compute_dtype=self.compute_dtype,
        )


def log_mel_spectrogram(
    waveform: torch.Tensor,
    config: FeatureConfig,
    sample_rate: int,
    log_floor: float = LOG_FLOOR,
    window: torch.Tensor | None = None,
    filterbank: torch.Tensor | None = None,
    compute_dtype: torch.dtype = COMPUTE_DTYPE,
) -> torch.Tensor:
    """Log-mel spectrogram of a batch of waveforms.

    Accepts `(samples,)` or `(batch, samples)` and returns `(n_mels, n_frames)`
    or `(batch, n_mels, n_frames)` to match, always in float32 -- the dtype the
    model and the exported graph consume, whatever the transform ran in.
    """
    if log_floor <= 0.0:
        raise ValueError(f"log_floor must be positive, got {log_floor}")
    if waveform.ndim not in (1, 2):
        raise ValueError(
            f"expected (samples,) or (batch, samples), got shape {tuple(waveform.shape)}"
        )

    unbatched = waveform.ndim == 1
    batch = (waveform.unsqueeze(0) if unbatched else waveform).to(compute_dtype)

    count = num_frames(batch.shape[-1], config)
    if count == 0:
        raise ValueError(
            f"waveform of {batch.shape[-1]} sample(s) is shorter than win_length "
            f"({config.win_length}): no full frame can be taken"
        )

    if window is None:
        window = hann_window_tensor(
            config.win_length, device=batch.device, dtype=compute_dtype
        )
    if filterbank is None:
        filterbank = mel_filterbank_tensor(
            config, sample_rate, device=batch.device, dtype=compute_dtype
        )
    window = window.to(dtype=batch.dtype, device=batch.device)
    filterbank = filterbank.to(dtype=batch.dtype, device=batch.device)

    # unfold drops the partial trailing frame, matching frame_signal.
    frames = batch.unfold(dimension=-1, size=config.win_length, step=config.hop_length)
    windowed = frames * window

    padding = config.n_fft - config.win_length
    if padding:
        windowed = torch.nn.functional.pad(windowed, (0, padding))

    spectrum = torch.fft.rfft(windowed, n=config.n_fft, dim=-1)
    power = spectrum.real**2 + spectrum.imag**2  # (batch, n_frames, n_freqs)

    mel_energy = power @ filterbank.transpose(0, 1)
    output = torch.log(torch.clamp(mel_energy, min=log_floor)).transpose(-2, -1)
    output = output.to(torch.float32)
    return output.squeeze(0) if unbatched else output
