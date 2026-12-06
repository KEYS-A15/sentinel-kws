"""One live progress line with an ETA, or periodic plain lines when not on a terminal.

Display only. Nothing here is read back by anything that measures or writes a
record, and callers update it outside any timed window.

Decisions this file makes, and what each guards against:

- **Carriage return and spaces, no ANSI escapes.** `\\r` and padding redraw a line
  in conhost, Windows Terminal and mintty alike; an escape sequence prints as
  garbage in a Windows PowerShell 5.1 console without VT mode. ASCII only, for the
  same console's legacy code page.
- **Plain lines when stdout is not a terminal.** A redirected log, CI or a pipe gets
  one ordinary line every `plain_every` seconds and one at the end, never a `\\r`.
- **mintty is a terminal.** Git Bash's default window hands Python a named pipe, so
  `isatty()` says no. The pipe's name says otherwise; see :func:`interactive`.
- **ETA from measured throughput.** Rate is counted from the first update, not from
  construction, so setup time before the loop does not drag the estimate.
- **Throttled.** A redraw at most every `redraw_every` seconds, so a per-batch
  update costs one clock read.
"""

from __future__ import annotations

import shutil
import sys
import time
from typing import TextIO


def _is_msys_pty(stream: TextIO) -> bool:
    """Whether a Windows stream is an MSYS/Cygwin pty pipe (mintty, Git Bash).

    Those pipes are named `\\msys-<hash>-pty<N>-to-master` (or `cygwin-...`); a
    redirect to a file or an ordinary pipe is not, and gets plain lines.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    import msvcrt

    try:
        handle = msvcrt.get_osfhandle(stream.fileno())
    except (OSError, ValueError, AttributeError):
        return False
    get_info = ctypes.windll.kernel32.GetFileInformationByHandleEx
    get_info.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong)
    buffer = ctypes.create_string_buffer(4 + 2 * 512)
    file_name_info = 2
    if not get_info(handle, file_name_info, buffer, ctypes.sizeof(buffer)):
        return False
    length = int.from_bytes(buffer.raw[:4], "little")
    name = buffer.raw[4 : 4 + length].decode("utf-16-le", errors="replace")
    return ("msys-" in name or "cygwin-" in name) and "-pty" in name


def interactive(stream: TextIO) -> bool:
    """Whether `stream` is something a person is watching, so `\\r` redraws."""
    try:
        if stream.isatty():
            return True
    except (AttributeError, ValueError):
        return False
    return _is_msys_pty(stream)


def _duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


class LiveLine:
    """One line of a terminal, redrawn in place. Does nothing on a stream nobody watches."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.live = interactive(stream)
        self._width = 0

    def draw(self, text: str) -> None:
        if not self.live:
            return
        text = text[: shutil.get_terminal_size().columns - 1]
        self.stream.write("\r" + text.ljust(self._width))
        self._width = len(text)
        self.stream.flush()

    def clear(self) -> None:
        """Blank the line and return to its start, so ordinary output can take it."""
        if self.live and self._width:
            self.stream.write("\r" + " " * self._width + "\r")
            self._width = 0


class Progress:
    """`label  done/total unit  pct% [#####-----]  ETA 3m12s`, kept on one line.

    `scale` divides counts for display (1e9 with unit "GB" for bytes). Use as a
    context manager, or call :meth:`close`; :meth:`write` prints a line above the bar.
    """

    def __init__(
        self,
        label: str,
        total: float,
        unit: str = "",
        scale: float = 1.0,
        stream: TextIO | None = None,
        redraw_every: float = 0.1,
        plain_every: float = 30.0,
    ) -> None:
        self.label, self.total, self.unit, self.scale = label, total, unit, scale
        self.stream = sys.stdout if stream is None else stream
        self._line = LiveLine(self.stream)
        self.live = self._line.live
        self._every = redraw_every if self.live else plain_every
        self._done = 0.0
        self._start: tuple[float, float] | None = None
        self._next = 0.0
        self._drawn: float | None = None
        self._started = time.monotonic()

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def eta(self, now: float) -> float | None:
        """Seconds left at the throughput measured since the first update."""
        if self._start is None:
            return None
        t0, d0 = self._start
        if now <= t0 or self._done <= d0:
            return None
        rate = (self._done - d0) / (now - t0)
        return max(0.0, self.total - self._done) / rate

    def line(self, now: float) -> str:
        total = max(self.total, 1e-12)
        fraction = min(1.0, self._done / total)
        digits = 0 if self.scale == 1.0 else 2
        counts = f"{self._done / self.scale:.{digits}f}/{self.total / self.scale:.{digits}f}"
        bar = "#" * int(20 * fraction)
        eta = self.eta(now)
        if self._done >= self.total:
            tail = "done"
        else:
            tail = "ETA --" if eta is None else f"ETA {_duration(eta)}"
        unit = f" {self.unit}" if self.unit else ""
        return (
            f"{self.label}  {counts}{unit}  {100 * fraction:3.0f}% [{bar:<20}]  "
            f"{_duration(now - self._started)} elapsed, {tail}"
        )

    def update(self, done: float) -> None:
        now = time.monotonic()
        if self._start is None:
            self._start = (now, done)
        self._done = done
        if now >= self._next:
            self._next = now + self._every
            self._draw(now)

    def _draw(self, now: float) -> None:
        self._drawn = self._done
        text = self.line(now)
        if self.live:
            self._line.draw(text)
        else:
            self.stream.write(text + "\n")
            self.stream.flush()

    def write(self, text: str) -> None:
        """Print `text` as its own line above the bar, then redraw the bar."""
        self._line.clear()
        self.stream.write(text + "\n")
        if self.live:
            self._draw(time.monotonic())
        else:
            self.stream.flush()

    def close(self) -> None:
        """Leave the final state on its own line, in both modes, once."""
        if not self.live and self._drawn == self._done:
            return
        self._line.clear()
        self.stream.write(self.line(time.monotonic()) + "\n")
        self.stream.flush()


class Phases:
    """Sequential bars for a callback of `(phase, done, total)`, one at a time.

    A new phase closes the previous bar before opening its own: one after another,
    never nested. `units` maps a phase to `(unit, scale)`; others count plainly.
    """

    def __init__(
        self, units: dict[str, tuple[str, float]] | None = None, stream: TextIO | None = None
    ) -> None:
        self._units = units or {}
        self._stream = stream
        self._phase: str | None = None
        self._bar: Progress | None = None

    def __call__(self, phase: str, done: int, total: int) -> None:
        if phase != self._phase:
            self.close()
            unit, scale = self._units.get(phase, ("", 1.0))
            self._phase, self._bar = phase, Progress(phase, total, unit, scale, self._stream)
        assert self._bar is not None
        self._bar.update(done)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
        self._phase, self._bar = None, None
