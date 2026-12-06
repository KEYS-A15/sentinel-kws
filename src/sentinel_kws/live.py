"""The live microphone daemon: `sentinel listen`.

It adds a microphone and a screen to the replay's machinery and nothing else. Audio
goes through `streaming.Windower`, and each window through `replay.decide` -- the
windowing, front end, runtime and trigger every published rate was measured with.

It writes no record and measures nothing.

Decisions, and what each guards against:

- **The audio callback only copies.** PortAudio runs it at real-time priority; features
  and inference there would drop audio. The main thread does the work.
- **A gap resets everything.** After dropped audio the samples either side are not
  adjacent; splicing them would score a window nobody spoke, and smooth across it.
- **A bounded queue.** If this machine cannot keep up, audio is dropped and said so,
  rather than detections arriving later and later.
- **No resampler,** as everywhere in this project. A device that refuses the rate is
  named beside the ones that accept it.
- **A dead microphone is an error, a muted one a hint.** Both otherwise look like a
  quiet room.

`sounddevice` is passed in rather than imported, so everything here runs without it.
"""

from __future__ import annotations

import queue
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TextIO

import numpy as np

from sentinel_kws import policy as policies
from sentinel_kws import progress, replay, reporting, results, streaming
from sentinel_kws.config import FeatureConfig
from sentinel_kws.data.wavio import int16_to_float32
from sentinel_kws.labels import LABELS
from sentinel_kws.policy_selection import point

COMPARISON_URL = (
    "https://github.com/KEYS-A15/sentinel-kws"
    "#trigger-policy-does-any-aggregator-beat-mean5s-trade-off-frontier"
)

#: Blocks held between the callback and the main thread: five seconds at a 0.1 s hop.
_QUEUE_BLOCKS = 50
_STALL_SECONDS = 2.0
_SILENCE_HINT_SECONDS = 3.0
_METER_FLOOR_DB, _METER_WIDTH = -60.0, 20


class MicrophoneError(RuntimeError):
    """The microphone could not be opened, or stopped delivering audio."""


@dataclass(frozen=True)
class Scored:
    """One window of the live stream."""

    timestamp: float
    posteriors: np.ndarray
    detection: streaming.Detection | None


class Listener:
    """Chunks of float32 audio in, scored windows out."""

    def __init__(
        self,
        features: FeatureConfig,
        stream: streaming.StreamConfig,
        runtime: replay.InferenceRuntime,
    ) -> None:
        self.stream = stream
        self._scorer = replay.WindowScorer(features, stream.sample_rate, runtime)
        self._windower = streaming.Windower(stream)
        self._policy = streaming.TriggerPolicy(stream)

    def reset(self) -> None:
        self._windower.reset()
        self._policy.reset()

    def push(self, chunk: np.ndarray) -> list[Scored]:
        scored = []
        for window, timestamp in self._windower.push(chunk):
            posteriors, detection = replay.decide(
                window, timestamp, self._scorer, self._policy
            )
            scored.append(Scored(timestamp, posteriors, detection))
        return scored


# --- display ------------------------------------------------------------------


def _ascii(text: str) -> str:
    """Device names are the OS's: a legacy console cannot print all of them, and some
    carry line breaks."""
    return " ".join(text.split()).encode("ascii", "replace").decode("ascii")


def _status(samples: np.ndarray, posteriors: np.ndarray | None) -> str:
    """Input level, and the latest single window's top class -- not the trigger's
    smoothed score, so it can read high without anything firing."""
    power = np.mean(np.square(samples, dtype=np.float64)) if samples.size else 0.0
    rms = float(np.sqrt(power))
    level = 20.0 * np.log10(max(rms, 1.0 / 32768.0))
    filled = int(round(_METER_WIDTH * min(1.0, max(0.0, 1.0 - level / _METER_FLOOR_DB))))
    meter = ("#" * filled).ljust(_METER_WIDTH, "-")
    now = "--"
    if posteriors is not None:
        top = int(np.argmax(posteriors))
        now = f"{LABELS[top]} {posteriors[top]:.2f}"
    return f"mic [{meter}] {level:4.0f} dBFS   now: {now}"


def _clock() -> str:
    return time.strftime("%H:%M:%S")


def run(
    blocks: Iterable[tuple[np.ndarray, bool]],
    listener: Listener,
    out: TextIO,
    clock: Callable[[], str] = _clock,
) -> None:
    """Print a line per detection until `blocks` ends, with one status line on a terminal.

    `blocks` are `(int16 samples, whether audio was lost just before them)`.
    """
    line = progress.LiveLine(out)

    def say(text: str) -> None:
        line.clear()
        out.write(f"{clock()}  {text}\n")
        out.flush()

    heard = False
    silent_samples: int | None = 0  # None once the hint has been given
    latest: np.ndarray | None = None
    try:
        for samples, dropped in blocks:
            if dropped and heard:
                listener.reset()
                latest = None
                say("audio dropped: buffer and trigger reset")
            heard = True
            audio = int16_to_float32(samples)
            if silent_samples is not None:
                silent_samples = 0 if np.any(samples) else silent_samples + samples.size
                if silent_samples >= _SILENCE_HINT_SECONDS * listener.stream.sample_rate:
                    say("digital silence: check the OS microphone permission and mute")
                    silent_samples = None
            for scored in listener.push(audio):
                latest = scored.posteriors
                if scored.detection is not None:
                    say(f"{scored.detection.label:<5}  {scored.detection.score:.2f}")
            line.draw(_status(audio, latest))
    finally:
        line.clear()


def policy_lines(
    stream: streaming.StreamConfig, records: Sequence[Any]
) -> tuple[str, str]:
    """The policy being run, and whether it is the one the comparison kept.

    "Kept" is read off the committed selection record, with the grid's own timing, so a
    different config is never announced as the policy that was compared.
    """
    label = policies.Policy(stream.aggregator, stream.smoothing_windows, stream.votes).label
    running = point(label, results.threshold_label(stream.threshold))
    first = f"policy {running}, {stream.cooldown_seconds:g} s cooldown"
    found = [r for r in records if r.task == reporting.TASK_POLICY_SELECTION]
    if not found:
        return first, f"no selection record found; the comparison: {COMPARISON_URL}"
    metrics = found[0].metrics
    kept = point(metrics["selected_policy"], metrics["selected_threshold"])
    default = streaming.StreamConfig()
    timing = ("window_seconds", "hop_seconds", "cooldown_seconds")
    if running == kept and all(getattr(stream, f) == getattr(default, f) for f in timing):
        return first, f"kept after the trigger-policy comparison: {COMPARISON_URL}"
    return first, (
        f"not the policy the trigger-policy comparison kept ({kept}): {COMPARISON_URL}"
    )


# --- the microphone -----------------------------------------------------------


def describe_inputs(sd: Any, sample_rate: int) -> list[str]:
    """Every input device with its host API, and whether a probe says it takes
    `sample_rate`. MME and DirectSound usually resample in the OS; WASAPI shared mode
    usually does not."""
    hosts = sd.query_hostapis()
    rate = f"{sample_rate / 1000:g} kHz"
    lines = [f"  id  {rate:<7} {'host API':<20} name"]
    for device in sd.query_devices():
        if device["max_input_channels"] < 1:
            continue
        try:
            sd.check_input_settings(
                device=device["index"], channels=1, dtype="int16", samplerate=sample_rate
            )
            accepts = "yes"
        except (sd.PortAudioError, ValueError):
            accepts = "no"
        host = hosts[device["hostapi"]]["name"]
        lines.append(f"{device['index']:>4}  {accepts:<7} {host:<20} {_ascii(device['name'])}")
    if len(lines) == 1:
        lines.append("  (no input devices)")
    lines.append(
        f"'{rate}' is a probe of each device. MME and DirectSound usually resample in "
        "the OS; WASAPI shared mode usually does not. Choose one with --input-device ID."
    )
    return lines


def _blocks(
    held: queue.Queue, stream: Any, stall_seconds: float = _STALL_SECONDS
) -> Iterator[tuple[np.ndarray, bool]]:
    """The callback's blocks, in order. The short timeout is also what lets Ctrl+C
    through on Windows, where an untimed `get` cannot be interrupted."""
    last = time.monotonic()
    while True:
        try:
            block = held.get(timeout=0.1)
        except queue.Empty:
            if not stream.active:
                raise MicrophoneError("the audio stream stopped") from None
            if time.monotonic() - last > stall_seconds:
                raise MicrophoneError(
                    f"no audio from the microphone for {stall_seconds:g} s: was it unplugged?"
                ) from None
            continue
        yield block
        last = time.monotonic()


@contextmanager
def microphone(
    device: int | str | None, sample_rate: int, blocksize: int, sd: Any
) -> Iterator[tuple[str, Iterator[tuple[np.ndarray, bool]]]]:
    """`(device name, blocks)` from `device`, or the default input. Mono int16 at
    `sample_rate`, one block per `blocksize` samples."""
    held: queue.Queue = queue.Queue(maxsize=_QUEUE_BLOCKS)
    lost = False

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        nonlocal lost
        lost = lost or bool(status.input_overflow)
        try:
            held.put_nowait((indata[:, 0].copy(), lost))
            lost = False
        except queue.Full:
            lost = True

    stream = None
    try:
        stream = sd.InputStream(
            device=device,
            samplerate=sample_rate,
            blocksize=blocksize,
            channels=1,
            dtype="int16",
            callback=callback,
        )
        stream.start()
        name = _ascii(sd.query_devices(device, "input")["name"])
    except (sd.PortAudioError, ValueError) as error:
        if stream is not None:
            stream.close()
        wanted = "the default input" if device is None else f"input {device!r}"
        listing = "\n".join(describe_inputs(sd, sample_rate))
        raise MicrophoneError(
            f"could not open {wanted} at {sample_rate} Hz: {error}\n{listing}"
        ) from error
    try:
        yield name, _blocks(held, stream)
    finally:
        stream.close()
