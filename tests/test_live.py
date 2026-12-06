"""The live path without a microphone: audio fed in callback-sized chunks must give
replay's posteriors and detections exactly. Every posterior here is invented."""

from __future__ import annotations

import io
import queue
import re
from pathlib import Path

import numpy as np
import pytest

from sentinel_kws import cli, live, progress, replay, reporting, streaming
from sentinel_kws.config import load_config
from sentinel_kws.data.wavio import float32_to_int16, int16_to_float32, read_wav_checked
from sentinel_kws.labels import LABELS, NUM_CLASSES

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


ROOT = Path(__file__).parents[1]


class LoudnessRuntime:
    """Posteriors that are a pure function of the features, loud enough to fire: any
    sample out of place changes them."""

    def predict_posteriors(self, features):
        level = float(features.mean())
        vector = np.full(NUM_CLASSES, 0.001)
        vector[int(abs(level) * 7) % 10] = 1.0 + abs(level) % 0.1
        return vector / vector.sum()


@pytest.fixture(scope="module")
def features():
    return load_config().features


def _recording(seconds=9.0, seed=3):
    """int16, as a microphone or a WAV delivers it: bursts over a quiet floor."""
    rng = np.random.default_rng(seed)
    audio = 0.001 * rng.standard_normal(int(seconds * SAMPLE_RATE))
    for start in range(SAMPLE_RATE, audio.size - SAMPLE_RATE, 2 * SAMPLE_RATE):
        audio[start : start + 8000] += 0.4 * rng.standard_normal(8000)
    return float32_to_int16(audio.astype(np.float32))


def _live(pcm, size, features, stream, runtime):
    listener = live.Listener(features, stream, runtime)
    return [
        scored
        for piece in _pieces(pcm, size)
        for scored in listener.push(int16_to_float32(piece))
    ]


def _assert_equals_replay(pcm, size, features, stream, runtime):
    audio = int16_to_float32(pcm)
    replayed = replay.replay_waveform(audio, SAMPLE_RATE, features, stream, runtime)
    times, posteriors = replay.window_posteriors(
        audio, SAMPLE_RATE, features, stream, runtime
    )
    got = _live(pcm, size, features, stream, runtime)
    assert [g.timestamp for g in got] == list(times)
    assert np.array_equal(np.stack([g.posteriors for g in got]), posteriors)
    fired = tuple(g.detection for g in got if g.detection is not None)
    assert fired == replayed.detections
    return fired


@pytest.mark.parametrize("size", CHUNKS[1:])
def test_chunked_audio_gives_replays_posteriors_and_detections_exactly(
    size, features, stream
):
    fired = _assert_equals_replay(_recording(), size, features, stream, LoudnessRuntime())
    assert len(fired) > 1


@pytest.mark.parametrize("size", (512, 1600, "random"))
def test_real_clips_through_the_exported_model_equal_replay(size):
    onnx = ROOT / "artifacts" / "dscnn_seed0.onnx"
    words = ROOT / "data" / "speech_commands_v0.02"
    if not onnx.is_file() or not words.is_dir():
        pytest.skip("needs the local export and dataset")
    pytest.importorskip("onnxruntime")
    from sentinel_kws.export import OnnxRuntime

    config = load_config()
    clips = [
        read_wav_checked(sorted((words / word).glob("*.wav"))[i], SAMPLE_RATE)
        for word in ("yes", "stop", "on")
        for i in range(3)
    ]
    gap = np.zeros(SAMPLE_RATE, dtype=np.float32)
    pcm = float32_to_int16(np.concatenate([x for clip in clips for x in (gap, clip)]))
    fired = _assert_equals_replay(
        pcm, size, config.features, replay.stream_config_from(config), OnnxRuntime(onnx, 1)
    )
    assert fired


class _Always:
    def predict_posteriors(self, features):
        vector = np.zeros(NUM_CLASSES)
        vector[LABELS.index("yes")] = 1.0
        return vector


def _run(blocks, features, stream, out=None):
    out = io.StringIO() if out is None else out
    live.run(blocks, live.Listener(features, stream, _Always()), out, clock=lambda: "12:00:00")
    return out.getvalue()


def _blocks(count, value=1000, dropped=()):
    return [(np.full(1600, value, dtype=np.int16), i in dropped) for i in range(count)]


def test_a_detection_is_one_line_and_a_log_gets_nothing_else(features, stream):
    assert _run(_blocks(20), features, stream) == "12:00:00  yes    1.00\n"


def test_a_terminal_gets_a_status_line_under_80_columns_in_ascii(features, stream):
    text = _run(_blocks(20), features, stream, _Terminal())
    frames = [f for f in re.split(r"[\r\n]", text) if f.startswith("mic ")]
    assert any("dBFS" in f and "now: yes 1.00" in f for f in frames)
    assert any("now: --" in f for f in frames)
    assert text.isascii() and max(len(f) for f in frames) < 80


def test_dropped_audio_resets_so_nothing_is_spliced_across_the_gap(features, stream):
    # 14 blocks are the first scored window; a drop at 10 means 24 are needed.
    assert "yes" not in _run(_blocks(23, dropped={10}), features, stream)
    text = _run(_blocks(24, dropped={10}), features, stream)
    assert text.splitlines() == [
        "12:00:00  audio dropped: buffer and trigger reset",
        "12:00:00  yes    1.00",
    ]


def test_digital_silence_gets_one_hint(features, stream):
    text = _run(_blocks(80, value=0), features, stream)
    assert text.count("digital silence") == 1
    assert "digital silence" not in _run(_blocks(80), features, stream)


class _Stream:
    def __init__(self, active=True):
        self.active = active


def test_a_microphone_that_stops_delivering_is_an_error_not_a_hang():
    with pytest.raises(live.MicrophoneError, match="stopped"):
        next(live._blocks(queue.Queue(), _Stream(active=False)))
    with pytest.raises(live.MicrophoneError, match="no audio"):
        next(live._blocks(queue.Queue(), _Stream(), stall_seconds=0.2))


class FakeSounddevice:
    class PortAudioError(Exception):
        pass

    def query_devices(self):
        return [
            {"index": 0, "name": "Speakers", "hostapi": 0, "max_input_channels": 0},
            {"index": 1, "name": "Mikrofon é", "hostapi": 0, "max_input_channels": 2},
            # WDM-KS names carry line breaks.
            {"index": 2, "name": "Array\r\n;(x)", "hostapi": 1, "max_input_channels": 1},
        ]

    def query_hostapis(self):
        return [{"name": "MME"}, {"name": "Windows WASAPI"}]

    def check_input_settings(self, device, channels, dtype, samplerate):
        assert (channels, dtype, samplerate) == (1, "int16", SAMPLE_RATE)
        if device == 2:
            raise self.PortAudioError("Invalid sample rate")

    def InputStream(self, **kwargs):
        raise self.PortAudioError("Invalid sample rate")


def test_a_microphone_that_will_not_open_lists_inputs_with_host_api_and_probe():
    with pytest.raises(live.MicrophoneError) as error:
        with live.microphone(None, SAMPLE_RATE, 1600, FakeSounddevice()):
            pass
    text = str(error.value)
    assert "Invalid sample rate" in text and "Speakers" not in text
    assert re.search(r"1 +yes +MME +Mikrofon \?", text)
    assert re.search(r"2 +no +Windows WASAPI +Array ;\(x\)", text)
    assert "WASAPI shared mode usually does not" in text and text.isascii()


class _Selection:
    task = reporting.TASK_POLICY_SELECTION
    metrics = {"selected_policy": "mean5", "selected_threshold": "0.85"}


def test_kept_is_printed_only_for_the_point_the_comparison_selected():
    running = streaming.StreamConfig()
    first, second = live.policy_lines(running, [_Selection()])
    assert first == "policy mean5@0.85, 1 s cooldown"
    assert second == 'kept after the trigger-policy comparison: README "Trigger policy"'
    for other in (
        streaming.StreamConfig(threshold=0.8),
        streaming.StreamConfig(aggregator="vote", votes=3),
        streaming.StreamConfig(cooldown_seconds=0.5),
    ):
        line = live.policy_lines(other, [_Selection()])[1]
        assert line.startswith("not the kept policy (mean5@0.85)")
    assert "no selection record" in live.policy_lines(running, [])[1]


def test_the_startup_lines_fit_80_columns_and_name_a_readme_section_that_exists():
    running = streaming.StreamConfig()
    other = streaming.StreamConfig(aggregator="vote", votes=3)
    cases = ((running, [_Selection()]), (other, [_Selection()]), (running, []))
    lines = [line for case in cases for line in live.policy_lines(*case)]
    assert all(len(line) < 80 and "http" not in line for line in lines), lines
    readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith(f"### {live.README_SECTION}:") for line in readme)


def test_listen_requires_threads_and_has_no_way_to_write_a_record(capsys):
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["listen", "--checkpoint", "x.pt"])
    args = parser.parse_args(["listen", "--checkpoint", "x.pt", "--threads", "1"])
    assert args.runtime == "onnxruntime"
    assert not {"results_dir", "overwrite", "notes"} & set(vars(args))
    assert parser.parse_args(
        ["listen", "--checkpoint", "x.pt", "--threads", "1", "--input-device", "3"]
    ).input_device == 3


def test_ctrl_c_ends_listen_cleanly(monkeypatch, capsys):
    def interrupted(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_listen", interrupted)
    assert cli.main(["listen", "--checkpoint", "x.pt", "--threads", "1"]) == 0
    assert capsys.readouterr().out.strip() == "stopped."
