"""Log-mel front end.

`mel_numpy` is canonical and runs on device. `mel_torch` mirrors it for batched
training and is checked against it by a parity test, so the deployed feature path
is the trained feature path rather than a second implementation that happens to
look similar.
"""

from sentinel_kws.features.mel_numpy import (
    LOG_FLOOR,
    frame_signal,
    hann_window,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    num_frames,
)

__all__ = [
    "LOG_FLOOR",
    "frame_signal",
    "hann_window",
    "hz_to_mel",
    "log_mel_spectrogram",
    "mel_filterbank",
    "mel_to_hz",
    "num_frames",
]
