"""The live path without a microphone: audio fed in callback-sized chunks must give
replay's posteriors and detections exactly. Every posterior here is invented."""

from __future__ import annotations

import io

import numpy as np
import pytest

from sentinel_kws import progress, streaming
from sentinel_kws.config import load_config

SAMPLE_RATE = 16000
CHUNKS = (1, 160, 441, 512, 1600, 4096, 16000, "random")


def _pieces(audio, size, seed=0):
    rng = np.random.default_rng(seed)
    at = 0
    while at < audio.size:
        n = int(rng.integers(1, 5000)) if size == "random" else size
        yield audio[at : at + n]
        at += n


@pytest.fixture(scope="module")
def stream():
    config = load_config()
    return streaming.StreamConfig(sample_rate=config.data.sample_rate)


@pytest.mark.parametrize("size", CHUNKS)
def test_chunked_windows_are_the_whole_recordings_schedule(stream, size):
    audio = np.arange(int(3.35 * SAMPLE_RATE), dtype=np.int32)
    if size == 1:
        audio = audio[: SAMPLE_RATE + 2 * stream.hop_samples + 7]
    windower = streaming.Windower(stream)
    got = [pair for piece in _pieces(audio, size) for pair in windower.push(piece)]
    offsets = streaming.window_offsets(audio.size, stream)
    assert [t for _, t in got] == list(streaming.window_times(audio.size, stream))
    assert len(got) == len(offsets)
    for (window, _), offset in zip(got, offsets, strict=True):
        assert np.array_equal(window, audio[offset : offset + stream.window_samples])


def test_reset_restarts_the_clock_and_forgets_the_tail(stream):
    windower = streaming.Windower(stream)
    windower.push(np.zeros(stream.window_samples + 5000))
    windower.reset()
    assert windower.push(np.zeros(stream.window_samples - 1)) == []
    ((_, t),) = windower.push(np.zeros(1))
    assert t == stream.window_seconds


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_live_line_redraws_over_a_longer_one_and_stays_out_of_a_log():
    screen = _Terminal()
    line = progress.LiveLine(screen)
    line.draw("a long status")
    line.draw("short")
    assert screen.getvalue().endswith("\rshort        ")
    line.clear()
    assert screen.getvalue().endswith("\r" + " " * len("short") + "\r")

    log = io.StringIO()
    quiet = progress.LiveLine(log)
    quiet.draw("a status")
    quiet.clear()
    assert log.getvalue() == ""
