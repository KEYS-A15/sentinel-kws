"""The progress line: in place on a terminal, plain lines in a log, an ETA from throughput."""

from __future__ import annotations

import io

import pytest

from sentinel_kws import progress
from sentinel_kws.progress import Phases, Progress


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])
    return now


def test_a_log_gets_plain_lines_and_no_carriage_returns(clock):
    log = io.StringIO()
    bar = Progress("decoding", 100, stream=log, plain_every=30.0)
    for done in range(1, 101):
        clock[0] += 1.0
        bar.update(done)
    bar.write("epoch   0  done")
    bar.close()

    text = log.getvalue()
    assert "\r" not in text
    lines = text.splitlines()
    # The first update, one every 30 s after it, the written line, the final line.
    assert len(lines) == 6
    assert "epoch   0  done" in lines
    assert lines[-1].startswith("decoding  100/100") and lines[-1].endswith("done")


def test_a_terminal_redraws_in_place_and_keeps_written_lines(clock):
    screen = _Terminal()
    bar = Progress("train", 10, unit="steps", stream=screen)
    bar.update(1)
    bar.write("epoch   0  val acc 0.9000")
    clock[0] += 1.0
    bar.update(5)
    bar.close()

    text = screen.getvalue()
    assert "\r" in text
    # The written line ends in a newline of its own, so no redraw can reach it.
    assert "epoch   0  val acc 0.9000\n" in text
    assert text.endswith("\n")


def test_the_eta_is_from_throughput_since_the_first_update(clock):
    bar = Progress("x", 100, stream=io.StringIO())
    clock[0] += 50.0  # setup before the loop: not part of the rate
    bar.update(10)
    clock[0] += 10.0
    bar.update(20)
    # 10 units in 10 s, 80 left.
    assert bar.eta(clock[0]) == pytest.approx(80.0)


def test_phases_are_sequential_bars_never_nested(clock):
    log = io.StringIO()
    phases = Phases({"hashing archive": ("GB", 1e9)}, stream=log)
    phases("hashing archive", 2 * 10**9, 2 * 10**9)
    phases("decoding clips", 5, 5)
    phases.close()

    finals = [line for line in log.getvalue().splitlines() if line.endswith("done")]
    assert [line.split("  ")[0] for line in finals] == ["hashing archive", "decoding clips"]
    assert "2.00/2.00 GB" in finals[0]
