"""Canonical log-mel front end, numpy and the standard library only.

This is the implementation that runs on device, inside the microphone callback
path. `mel_torch` mirrors it for batched training and is held to it by a parity
test; when the two disagree, this file is right.

**Deliberate deviation from the DS-CNN reference.** Zhang et al. (2017),
*Hello Edge: Keyword Spotting on Microcontrollers*, feed the DS-CNN 10 MFCCs per
frame. This project feeds 40 log-mel bands instead: the DCT that turns log-mel
into MFCC is a fixed orthogonal rotation that a convolutional first layer can
learn for itself, and dropping it keeps the front end one matrix multiply
shorter in the callback path. The consequence is that accuracy here is **not**
directly comparable to the published DS-CNN numbers — a gap against that
baseline is a different front end, not a bug. Any results JSON that cites the
reference must say so.

Conventions, fixed here and mirrored exactly in `mel_torch`:

- **No centre padding.** Frames start at sample 0 and run forward. `librosa` and
  `torch.stft` centre by default, which requires samples from the future of the
  frame; a streaming window does not have them, so centring would make the
  daemon's first frames unreproducible offline.
- **Frames are `win_length` long and zero-padded on the right to `n_fft`.**
  Trailing rather than symmetric padding, so the sample-to-frame mapping stays
  arithmetic and a detection timestamp can be traced back to a sample index.
- **Periodic Hann**, the STFT convention and `torch.hann_window`'s default. A
  symmetric window (`np.hanning`) differs by one sample of phase and would put a
  small, permanent bias between the two implementations.
- **HTK mel scale, unnormalised triangular filters.** Slaney-style area
  normalisation would rescale the bands, and a checkpoint trained under one
  convention produces nonsense under the other.
- **Double precision inside, float32 out.** The window and filterbank hold
  float32 values, but the FFT, the band sum and the logarithm run in float64. A
  quiet mel band is a near-cancellation of much larger bin energies; in float32
  what survives is numerical noise, which differs between any two FFT
  implementations. Computing in double is what lets `mel_torch` agree with this
  module to a tolerance worth asserting.
"""

from __future__ import annotations

import numpy as np

from sentinel_kws.config import FeatureConfig

#: Floor applied before the logarithm. log(0) is -inf, which becomes NaN in the
#: first batch-norm it reaches and takes the whole run down with no indication of
#: which clip was silent. A digital-silence clip is a legitimate input here --
#: see the _silence_ class -- so this floor is load-bearing, not defensive.
LOG_FLOOR = 1e-10

#: HTK mel scale constants (Young et al., HTK Book).
_MEL_SCALE = 2595.0
_MEL_BREAK = 700.0


def hz_to_mel(frequency_hz: np.ndarray | float) -> np.ndarray:
    """HTK mel scale."""
    return _MEL_SCALE * np.log10(1.0 + np.asarray(frequency_hz, dtype=np.float64) / _MEL_BREAK)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    """Inverse of :func:`hz_to_mel`."""
    return _MEL_BREAK * (10.0 ** (np.asarray(mel, dtype=np.float64) / _MEL_SCALE) - 1.0)


def hann_window(win_length: int) -> np.ndarray:
    """Periodic Hann window.

    Periodic, not symmetric: `np.hanning` is symmetric and would disagree with
    `torch.hann_window`'s default by one sample, putting a permanent bias between
    the canonical front end and the training one.
    """
    if win_length <= 0:
        raise ValueError(f"win_length must be positive, got {win_length}")
    n = np.arange(win_length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / win_length)).astype(np.float32)


def mel_filterbank(config: FeatureConfig, sample_rate: int) -> np.ndarray:
    """Triangular HTK mel filterbank, shape `(n_mels, n_freqs)`.

    Built from the config rather than from constants so the training front end
    and the deployed one cannot be parameterised differently.

    Raises if a band comes out empty, which happens when `n_mels` is too large
    for the FFT resolution. An empty band is a row of zeros that logs to the
    floor for every input, i.e. a dead feature the model can never use and nobody
    notices.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    nyquist = sample_rate / 2.0
    if config.f_max > nyquist:
        raise ValueError(
            f"features.f_max ({config.f_max}) exceeds the Nyquist frequency "
            f"({nyquist}) for sample_rate {sample_rate}"
        )

    n_freqs = config.n_freqs
    bin_frequencies = np.linspace(0.0, nyquist, n_freqs, dtype=np.float64)

    mel_points = np.linspace(
        float(hz_to_mel(config.f_min)),
        float(hz_to_mel(config.f_max)),
        config.n_mels + 2,
        dtype=np.float64,
    )
    hz_points = mel_to_hz(mel_points)

    filterbank = np.zeros((config.n_mels, n_freqs), dtype=np.float64)
    for index in range(config.n_mels):
        lower, centre, upper = hz_points[index], hz_points[index + 1], hz_points[index + 2]
        rising = (bin_frequencies - lower) / max(centre - lower, np.finfo(np.float64).tiny)
        falling = (upper - bin_frequencies) / max(upper - centre, np.finfo(np.float64).tiny)
        filterbank[index] = np.maximum(0.0, np.minimum(rising, falling))

    empty = [int(i) for i in np.flatnonzero(filterbank.sum(axis=1) <= 0.0)]
    if empty:
        raise ValueError(
            f"mel band(s) {empty} are empty at n_fft={config.n_fft}, "
            f"sample_rate={sample_rate}: reduce n_mels or widen [f_min, f_max]"
        )
    return filterbank.astype(np.float32)


def num_frames(num_samples: int, config: FeatureConfig) -> int:
    """Frame count for a signal of `num_samples`, with no centre padding."""
    if num_samples < config.win_length:
        return 0
    return 1 + (num_samples - config.win_length) // config.hop_length


def frame_signal(waveform: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Split into overlapping frames of `win_length`, shape `(n_frames, win_length)`.

    Partial trailing frames are dropped rather than zero-padded. A padded final
    frame is part recorded audio and part invention, and scoring it produces
    detections the live daemon -- which only ever sees full windows -- cannot
    produce.
    """
    signal = np.asarray(waveform, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError(f"expected a 1-D waveform, got shape {signal.shape}")
    count = num_frames(signal.size, config)
    if count == 0:
        raise ValueError(
            f"waveform of {signal.size} sample(s) is shorter than win_length "
            f"({config.win_length}): no full frame can be taken"
        )
    strides = (signal.strides[0] * config.hop_length, signal.strides[0])
    return np.lib.stride_tricks.as_strided(
        signal, shape=(count, config.win_length), strides=strides, writeable=False
    )


def log_mel_spectrogram(
    waveform: np.ndarray,
    config: FeatureConfig,
    sample_rate: int,
    log_floor: float = LOG_FLOOR,
    filterbank: np.ndarray | None = None,
) -> np.ndarray:
    """Log-mel spectrogram of one waveform, shape `(n_mels, n_frames)`.

    `filterbank` may be passed in to avoid rebuilding it per call in the
    streaming loop; it is otherwise derived from `config`.
    """
    if log_floor <= 0.0:
        raise ValueError(f"log_floor must be positive, got {log_floor}")

    frames = frame_signal(waveform, config)
    window = hann_window(config.win_length)
    # Promote before windowing, not after: doing the multiply in float32 and the
    # transform in float64 would still round every frame to single precision, and
    # mel_torch -- which promotes first -- would disagree by more than the parity
    # tolerance. The promotion point is part of the convention, not an implementation detail.
    windowed = frames.astype(np.float64) * window.astype(np.float64)

    padding = config.n_fft - config.win_length
    if padding:
        windowed = np.pad(windowed, ((0, 0), (0, padding)), mode="constant")

    # Double precision through the transform and the filterbank, float32 only at
    # the output. A mel band is often a near-cancellation of much larger bin
    # energies, and in float32 the residual is numerical noise -- which differs
    # between any two FFT implementations and would put the training front end
    # and this one permanently out of agreement. mel_torch mirrors this.
    spectrum = np.fft.rfft(windowed, n=config.n_fft, axis=-1)
    power = spectrum.real**2 + spectrum.imag**2

    bank = mel_filterbank(config, sample_rate) if filterbank is None else filterbank
    if bank.shape != (config.n_mels, config.n_freqs):
        raise ValueError(
            f"filterbank shape {bank.shape} does not match config "
            f"({config.n_mels}, {config.n_freqs})"
        )

    mel_energy = power @ bank.astype(np.float64).T  # (n_frames, n_mels)
    return np.log(np.maximum(mel_energy, log_floor)).astype(np.float32).T
