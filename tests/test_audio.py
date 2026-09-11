import numpy as np
import pytest

from sentinel_kws import audio


def _speech_like(n: int = 16000, seed: int = 0) -> np.ndarray:
    """A non-stationary broadband signal; stands in for a clip without loading one."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / 16000.0
    envelope = np.exp(-((t - 0.5) ** 2) / 0.02)
    tone = np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 1300 * t)
    return ((tone * envelope) + 0.01 * rng.standard_normal(n)).astype(np.float32)


# --- rms ---------------------------------------------------------------------


def test_rms_of_empty_and_zero_is_zero_not_nan():
    for x in (np.zeros(0, dtype=np.float32), np.zeros(1000, dtype=np.float32)):
        value = audio.rms(x)
        assert value == 0.0
        assert not np.isnan(value)


def test_rms_of_constant_signal():
    assert audio.rms(np.full(100, 0.5, dtype=np.float32)) == pytest.approx(0.5, abs=1e-6)


def test_rms_rejects_multichannel():
    with pytest.raises(ValueError, match="1-D"):
        audio.rms(np.zeros((2, 100), dtype=np.float32))


# --- pad_or_trim --------------------------------------------------------------


def test_pad_end_puts_signal_at_the_head():
    out = audio.pad_or_trim(np.ones(4, dtype=np.float32), 10, mode="end")
    assert out.size == 10
    assert np.array_equal(out[:4], np.ones(4, dtype=np.float32))
    assert np.all(out[4:] == 0)


def test_pad_center_puts_signal_in_the_middle():
    out = audio.pad_or_trim(np.ones(4, dtype=np.float32), 10, mode="center")
    assert out.size == 10
    assert np.all(out[:3] == 0)
    assert np.array_equal(out[3:7], np.ones(4, dtype=np.float32))
    assert np.all(out[7:] == 0)


def test_pad_center_handles_odd_padding_without_losing_a_sample():
    out = audio.pad_or_trim(np.ones(4, dtype=np.float32), 9, mode="center")
    assert out.size == 9
    assert out.sum() == pytest.approx(4.0)


def test_trim_modes_keep_different_regions():
    x = np.arange(10, dtype=np.float32)
    assert np.array_equal(audio.pad_or_trim(x, 4, mode="end"), x[:4])
    assert np.array_equal(audio.pad_or_trim(x, 4, mode="center"), x[3:7])


def test_exact_length_is_a_passthrough():
    x = np.arange(8, dtype=np.float32)
    assert np.array_equal(audio.pad_or_trim(x, 8), x)


def test_pad_or_trim_rejects_bad_arguments():
    with pytest.raises(ValueError, match="mode"):
        audio.pad_or_trim(np.ones(4, dtype=np.float32), 8, mode="left")
    with pytest.raises(ValueError, match="non-negative"):
        audio.pad_or_trim(np.ones(4, dtype=np.float32), -1)


# --- random_crop --------------------------------------------------------------


def test_random_crop_is_reproducible_from_the_generator():
    x = np.arange(100, dtype=np.float32)
    a = audio.random_crop(x, 10, np.random.default_rng(7))
    b = audio.random_crop(x, 10, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_random_crop_returns_a_contiguous_slice_and_moves_around():
    x = np.arange(100, dtype=np.float32)
    rng = np.random.default_rng(0)
    starts = set()
    for _ in range(50):
        crop = audio.random_crop(x, 10, rng)
        assert crop.size == 10
        assert np.array_equal(crop, np.arange(crop[0], crop[0] + 10, dtype=np.float32))
        starts.add(float(crop[0]))
    assert len(starts) > 1


def test_random_crop_pads_short_input():
    out = audio.random_crop(np.ones(4, dtype=np.float32), 10, np.random.default_rng(0))
    assert out.size == 10


# --- peak_normalize -----------------------------------------------------------


def test_peak_normalize_hits_the_requested_peak():
    out = audio.peak_normalize(np.array([0.1, -0.2, 0.05], dtype=np.float32))
    assert float(np.max(np.abs(out))) == pytest.approx(1.0, abs=1e-6)
    out_half = audio.peak_normalize(np.array([0.1, -0.2, 0.05], dtype=np.float32), peak=0.5)
    assert float(np.max(np.abs(out_half))) == pytest.approx(0.5, abs=1e-6)


def test_peak_normalize_leaves_silence_alone():
    for x in (np.zeros(10, dtype=np.float32), np.zeros(0, dtype=np.float32)):
        out = audio.peak_normalize(x)
        assert out.size == x.size
        assert not np.any(np.isnan(out))


def test_peak_normalize_rejects_nonpositive_peak():
    with pytest.raises(ValueError, match="peak"):
        audio.peak_normalize(np.ones(4, dtype=np.float32), peak=0.0)


# --- time_shift ---------------------------------------------------------------


def test_time_shift_delays_with_zero_fill():
    out = audio.time_shift(np.arange(1, 6, dtype=np.float32), 2)
    assert np.array_equal(out, np.array([0, 0, 1, 2, 3], dtype=np.float32))


def test_time_shift_advances_with_zero_fill():
    out = audio.time_shift(np.arange(1, 6, dtype=np.float32), -2)
    assert np.array_equal(out, np.array([3, 4, 5, 0, 0], dtype=np.float32))


def test_time_shift_never_wraps():
    x = np.arange(1, 6, dtype=np.float32)
    for shift in (5, -5, 50, -50):
        assert np.all(audio.time_shift(x, shift) == 0)


def test_time_shift_preserves_length():
    x = np.arange(1, 6, dtype=np.float32)
    for shift in range(-6, 7):
        assert audio.time_shift(x, shift).size == x.size


# --- fit_noise ----------------------------------------------------------------


def test_fit_noise_tiles_short_recordings():
    out = audio.fit_noise(np.array([1, 2, 3], dtype=np.float32), 8)
    assert np.array_equal(out, np.array([1, 2, 3, 1, 2, 3, 1, 2], dtype=np.float32))


def test_fit_noise_offsets_long_recordings_and_varies_with_the_generator():
    noise = np.arange(1000, dtype=np.float32)
    rng = np.random.default_rng(0)
    starts = {float(audio.fit_noise(noise, 100, rng=rng)[0]) for _ in range(50)}
    assert len(starts) > 1
    assert float(audio.fit_noise(noise, 100)[0]) == 0.0


def test_fit_noise_rejects_empty_and_nonpositive_length():
    with pytest.raises(ValueError, match="empty"):
        audio.fit_noise(np.zeros(0, dtype=np.float32), 10)
    with pytest.raises(ValueError, match="positive"):
        audio.fit_noise(np.ones(10, dtype=np.float32), 0)


# --- mix_at_snr ---------------------------------------------------------------


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 5.0, 10.0, 20.0])
def test_measured_snr_matches_the_request(snr_db):
    """The sweep axis must mean what it says: within 0.1 dB of the request."""
    signal = _speech_like()
    noise = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    mixture = audio.mix_at_snr(signal, noise, snr_db)
    assert audio.measure_snr_db(signal, mixture) == pytest.approx(snr_db, abs=0.1)


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 5.0, 10.0, 20.0])
def test_measured_snr_holds_for_tiled_and_cropped_noise(snr_db):
    signal = _speech_like()
    short = np.random.default_rng(2).standard_normal(3000).astype(np.float32)
    long = np.random.default_rng(3).standard_normal(50000).astype(np.float32)
    for noise in (short, long):
        mixture = audio.mix_at_snr(signal, noise, snr_db, rng=np.random.default_rng(4))
        assert audio.measure_snr_db(signal, mixture) == pytest.approx(snr_db, abs=0.1)


def test_mix_does_not_touch_the_signal():
    """Only the noise is scaled, or the sweep would vary two things at once."""
    signal = _speech_like()
    noise = np.random.default_rng(5).standard_normal(16000).astype(np.float32)
    mixture = audio.mix_at_snr(signal, noise, 0.0)
    residual = mixture.astype(np.float64) - signal.astype(np.float64)
    # The residual is the fitted noise under one scalar gain, so subtracting that
    # gain times the noise recovers the original signal sample for sample.
    fitted = audio.fit_noise(noise, signal.size).astype(np.float64)
    gain = float(np.dot(residual, fitted) / np.dot(fitted, fitted))
    assert np.allclose(mixture - fitted * gain, signal, atol=1e-5)


def test_mix_is_not_clipped():
    """Clipping would make the effective SNR differ from the requested one."""
    signal = audio.peak_normalize(_speech_like())
    noise = np.random.default_rng(6).standard_normal(16000).astype(np.float32)
    mixture = audio.mix_at_snr(signal, noise, 0.0)
    assert float(np.max(np.abs(mixture))) > 1.0


def test_mix_handles_silent_signal_and_silent_noise():
    silence = np.zeros(1000, dtype=np.float32)
    noise = np.random.default_rng(7).standard_normal(1000).astype(np.float32)
    assert np.array_equal(audio.mix_at_snr(silence, noise, 10.0), silence)
    signal = _speech_like(1000)
    assert np.array_equal(audio.mix_at_snr(signal, silence, 10.0), signal)
    assert not np.any(np.isnan(audio.mix_at_snr(silence, silence, 10.0)))


def test_measure_snr_db_rejects_undefined_cases():
    x = np.ones(10, dtype=np.float32)
    with pytest.raises(ValueError, match="length mismatch"):
        audio.measure_snr_db(x, np.ones(11, dtype=np.float32))
    with pytest.raises(ValueError, match="undefined"):
        audio.measure_snr_db(x, x)


# --- synthesize_silence -------------------------------------------------------


def test_silence_is_room_tone_not_zeros():
    """Training _silence_ on digital zero teaches 'any faint noise is a command'."""
    background = (
        0.05 * np.random.default_rng(8).standard_normal(48000)
    ).astype(np.float32)
    rng = np.random.default_rng(9)
    clips = [audio.synthesize_silence(background, 16000, rng) for _ in range(20)]
    assert all(clip.size == 16000 for clip in clips)
    assert any(audio.rms(clip) > 0.0 for clip in clips)
    loudest = float(np.max(np.abs(background)))
    assert all(float(np.max(np.abs(clip))) <= loudest for clip in clips)
    # Gains are drawn per clip, so the level varies across the split.
    levels = {round(audio.rms(clip), 9) for clip in clips}
    assert len(levels) > 1


def test_synthesize_silence_is_reproducible_and_validates_gain():
    background = np.random.default_rng(10).standard_normal(48000).astype(np.float32)
    a = audio.synthesize_silence(background, 1600, np.random.default_rng(11))
    b = audio.synthesize_silence(background, 1600, np.random.default_rng(11))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="max_gain"):
        audio.synthesize_silence(background, 1600, np.random.default_rng(0), max_gain=0.0)
