"""WAV decoding, standard library and numpy only.

Speech Commands v0.02 ships 16-bit PCM mono WAV at 16 kHz, which `wave` reads
without a third-party decoder. Avoiding `soundfile`/`torchaudio` here keeps the
decode path importable on device and inside the cache builder, where a torch
import would be dead weight.

Every property this project depends on -- sample rate, channel count, sample
width -- is **checked and raised on**, naming the file. A resampled or stereo
clip that silently slips through changes the feature scale for that one example
and shows up only as an unexplained accuracy dent.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

#: Everything downstream assumes signed 16-bit PCM.
EXPECTED_SAMPLE_WIDTH_BYTES = 2
EXPECTED_CHANNELS = 1

#: Divisor taking int16 to [-1, 1). 32768 rather than 32767, so the scaling is a
#: power of two and the conversion is exact in both directions.
INT16_SCALE = 32768.0


def read_wav_int16(path: Path) -> tuple[np.ndarray, int]:
    """Read a mono 16-bit PCM WAV as int16 samples plus its sample rate.

    Returns the raw int16 rather than float so the cache can store what was
    recorded. Converting to float at read time and back to int16 at write time
    would round every sample twice for no benefit.
    """
    if not path.is_file():
        raise FileNotFoundError(f"audio file not found: {path}")
    return _decode(str(path), path)


def read_wav_bytes_checked(data: bytes, name: str, sample_rate: int) -> np.ndarray:
    """Decode an in-memory WAV -- a tar member -- with every check a file read gets.

    MUSAN is read straight out of its tarball rather than from an extracted tree,
    so its recordings arrive as bytes. `name` stands in for the path in every error.
    """
    samples, actual = _decode(io.BytesIO(data), name)
    if actual != sample_rate:
        raise ValueError(
            f"{name} is sampled at {actual} Hz, expected {sample_rate} Hz. "
            "Resampling is not performed: a wrong rate means a wrong dataset."
        )
    return samples


def _decode(source: str | BinaryIO, path: object) -> tuple[np.ndarray, int]:
    with wave.open(source, "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.getnframes()
        if channels != EXPECTED_CHANNELS:
            raise ValueError(
                f"{path} has {channels} channel(s), expected mono: a stereo clip "
                "mixed down by accident changes the level and every SNR derived from it"
            )
        if width != EXPECTED_SAMPLE_WIDTH_BYTES:
            raise ValueError(
                f"{path} has {width * 8}-bit samples, expected "
                f"{EXPECTED_SAMPLE_WIDTH_BYTES * 8}-bit PCM"
            )
        raw = handle.readframes(frames)

    # '<i2' explicitly: WAV is little-endian regardless of the host, and a
    # big-endian host reading native order would decode noise.
    samples = np.frombuffer(raw, dtype="<i2")
    if samples.size != frames:
        raise ValueError(
            f"{path} declares {frames} frame(s) but carries {samples.size}: truncated file"
        )
    return samples.astype(np.int16, copy=True), sample_rate


def read_wav_checked(path: Path, sample_rate: int) -> np.ndarray:
    """Read a WAV, requiring the expected sample rate.

    Resampling is deliberately not offered. A clip at the wrong rate is a broken
    download or a wrong dataset version, and silently resampling it would hide
    that behind a plausible-looking spectrogram.
    """
    samples, actual = read_wav_int16(path)
    if actual != sample_rate:
        raise ValueError(
            f"{path} is sampled at {actual} Hz, expected {sample_rate} Hz. "
            "Resampling is not performed: a wrong rate means a wrong dataset."
        )
    return samples


def int16_to_float32(samples: np.ndarray) -> np.ndarray:
    """Scale int16 samples to float32 in [-1, 1)."""
    return (np.asarray(samples, dtype=np.float32) / INT16_SCALE).astype(np.float32)


def float32_to_int16(waveform: np.ndarray) -> np.ndarray:
    """Scale float32 in [-1, 1) back to int16, clipping at the rails.

    Clipping here is correct: this is the point where audio becomes a stored
    16-bit sample, which is the same rail a real recording hits. It must never be
    used on a mixture that is about to be measured -- see `audio.mix_at_snr`.
    """
    scaled = np.asarray(waveform, dtype=np.float64) * INT16_SCALE
    return np.clip(np.rint(scaled), -INT16_SCALE, INT16_SCALE - 1).astype(np.int16)
