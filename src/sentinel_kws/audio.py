"""Waveform operations shared by the dataset pipeline and the streaming daemon.

numpy and the standard library only: these run inside the microphone callback
path as well as inside training, and the two must not diverge. A torch import
here would make the deployed preprocessing a different implementation from the
trained one.

Every function takes and returns a 1-D float array. Multi-channel input raises
rather than being silently flattened or broadcast, because a stereo clip mixed
down by accident changes the level and therefore every SNR in the results table.
"""

from __future__ import annotations

import numpy as np

#: Waveforms are float32 end to end: it is what ONNX Runtime and the audio device
#: want, so converting anywhere else would add a copy in the callback path.
DTYPE = np.float32

_EPS = 1e-12


def _as_waveform(x: np.ndarray) -> np.ndarray:
    """Validate and coerce to a 1-D float32 waveform."""
    array = np.asarray(x, dtype=DTYPE)
    if array.ndim != 1:
        raise ValueError(f"expected a 1-D waveform, got shape {array.shape}")
    return array


def rms(x: np.ndarray) -> float:
    """Root-mean-square level.

    Returns 0.0 for empty and all-zero input instead of NaN. A NaN here would
    propagate silently through SNR mixing and normalisation and only surface much
    later as a NaN loss, with no trace of which clip caused it.
    """
    array = _as_waveform(x)
    if array.size == 0:
        return 0.0
    power = float(np.mean(np.square(array, dtype=np.float64)))
    if power <= 0.0:
        return 0.0
    return float(np.sqrt(power))


def pad_or_trim(x: np.ndarray, length: int, mode: str = "center") -> np.ndarray:
    """Force a waveform to exactly `length` samples.

    `mode="center"` pads (and trims) symmetrically; `mode="end"` pads at the end
    and keeps the head.

    Centre padding is the training default deliberately. Many Speech Commands
    clips are shorter than one second, and end-padding every one of them places
    the word at t=0 in every example, which the model learns as a feature. In a
    streaming window a word can start anywhere, so such a model misses words
    spoken late in the window.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if mode not in ("center", "end"):
        raise ValueError(f"mode must be 'center' or 'end', got {mode!r}")

    array = _as_waveform(x)
    if array.size == length:
        return array
    if array.size > length:
        start = (array.size - length) // 2 if mode == "center" else 0
        return array[start : start + length]

    missing = length - array.size
    before = missing // 2 if mode == "center" else 0
    return np.pad(array, (before, missing - before), mode="constant")


def random_crop(x: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Crop `length` samples at a random offset.

    The generator is an explicit argument rather than module-level state so a run
    is reproducible from its seed alone, and so two dataloader workers cannot
    share and interleave one global stream.

    Input shorter than `length` is centre-padded, for the reason in
    :func:`pad_or_trim`.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    array = _as_waveform(x)
    if array.size <= length:
        return pad_or_trim(array, length, mode="center")
    start = int(rng.integers(0, array.size - length + 1))
    return array[start : start + length]


def peak_normalize(x: np.ndarray, peak: float = 1.0) -> np.ndarray:
    """Scale so the largest absolute sample equals `peak`.

    All-zero and empty input is returned unchanged rather than divided by its own
    zero peak.
    """
    if peak <= 0.0:
        raise ValueError(f"peak must be positive, got {peak}")
    array = _as_waveform(x)
    if array.size == 0:
        return array
    current = float(np.max(np.abs(array)))
    if current <= _EPS:
        return array
    return (array * (peak / current)).astype(DTYPE)


def time_shift(x: np.ndarray, shift_samples: int) -> np.ndarray:
    """Shift in time with zero fill, preserving length.

    Positive shifts delay the signal. Shifts at or beyond the signal length
    return silence rather than wrapping: wrapping would splice the tail of a word
    onto its own head and produce an utterance nobody spoke.
    """
    array = _as_waveform(x)
    if shift_samples == 0 or array.size == 0:
        return array
    out = np.zeros_like(array)
    if abs(shift_samples) >= array.size:
        return out
    if shift_samples > 0:
        out[shift_samples:] = array[:-shift_samples]
    else:
        out[:shift_samples] = array[-shift_samples:]
    return out


def fit_noise(
    noise: np.ndarray,
    length: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Resize a noise recording to `length` samples by tiling or offset cropping.

    Short recordings are tiled; long ones are cropped at a random offset, so the
    same few seconds of a background file are not mixed into every clip — which
    would let the model memorise one noise segment instead of learning to ignore
    noise. Without a generator the offset is 0, which keeps evaluation mixes
    reproducible without threading a seed through every call.
    """
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    array = _as_waveform(noise)
    if array.size == 0:
        raise ValueError("cannot fit an empty noise recording")
    if array.size < length:
        repeats = -(-length // array.size)  # ceiling division
        array = np.tile(array, repeats)
    if array.size == length:
        return array
    start = 0 if rng is None else int(rng.integers(0, array.size - length + 1))
    return array[start : start + length]


def mix_at_snr(
    signal: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add noise to a signal at a requested signal-to-noise ratio, in dB.

    The **noise** is scaled; the signal is never touched. The SNR sweep in the
    results table is supposed to vary one axis, and rescaling the signal to hit a
    target ratio would also change its absolute level, which changes the
    features — so the sweep would be measuring two things at once.

    The unclipped sum is returned for the same reason. Clipping the mix makes the
    effective SNR differ from the one requested, so a row labelled "0 dB" would
    not be a 0 dB measurement. Callers that need a playable waveform clip at the
    point of playback, after any measurement.

    A silent signal or a silent noise recording returns the signal unchanged: no
    scaling of the noise can realise a ratio against zero power, and inventing
    one would divide by zero.
    """
    clean = _as_waveform(signal)
    if clean.size == 0:
        return clean
    fitted = fit_noise(noise, clean.size, rng=rng)

    signal_power = float(np.mean(np.square(clean, dtype=np.float64)))
    noise_power = float(np.mean(np.square(fitted, dtype=np.float64)))
    if signal_power <= _EPS or noise_power <= _EPS:
        return clean

    target_noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    scale = np.sqrt(target_noise_power / noise_power)
    return (clean.astype(np.float64) + fitted.astype(np.float64) * scale).astype(DTYPE)


def measure_snr_db(signal: np.ndarray, mixture: np.ndarray) -> float:
    """SNR of `signal` against the residual `mixture - signal`, in dB.

    The inverse of :func:`mix_at_snr`. Exposed rather than left in the test file
    so evaluation scripts can verify the SNR they actually applied instead of
    trusting the one they asked for.
    """
    clean = _as_waveform(signal)
    mixed = _as_waveform(mixture)
    if clean.size != mixed.size:
        raise ValueError(f"length mismatch: signal {clean.size}, mixture {mixed.size}")
    signal_power = float(np.mean(np.square(clean, dtype=np.float64)))
    residual = mixed.astype(np.float64) - clean.astype(np.float64)
    noise_power = float(np.mean(np.square(residual)))
    if signal_power <= _EPS or noise_power <= _EPS:
        raise ValueError("SNR is undefined for a silent signal or an empty residual")
    return 10.0 * float(np.log10(signal_power / noise_power))


def synthesize_silence(
    background: np.ndarray,
    length: int,
    rng: np.random.Generator,
    max_gain: float = 0.1,
) -> np.ndarray:
    """Build a _silence_ clip from a background recording at low random gain.

    Silence in this dataset is quiet room tone, not digital zero. A model trained
    on zeros learns that "not zero" means "command" and then fires on any faint
    noise in a real room — which is precisely the failure the false-activation
    measurement exists to catch, so it must not be trained in here.

    The gain is drawn per clip so the model sees a range of room levels rather
    than one.
    """
    if max_gain <= 0.0:
        raise ValueError(f"max_gain must be positive, got {max_gain}")
    segment = fit_noise(background, length, rng=rng)
    gain = float(rng.uniform(0.0, max_gain))
    return (segment * gain).astype(DTYPE)
