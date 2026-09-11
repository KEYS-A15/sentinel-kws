import numpy as np
import pytest

from sentinel_kws.config import FeatureConfig, load_config
from sentinel_kws.features import mel_numpy


@pytest.fixture(scope="module")
def config() -> FeatureConfig:
    """Parameters come from configs/base.yaml, never from constants in a test."""
    return load_config().features


@pytest.fixture(scope="module")
def sample_rate() -> int:
    return load_config().data.sample_rate


def test_config_supplies_the_documented_parameters(config, sample_rate):
    """If base.yaml changes, these tests follow it -- nothing here is hardcoded."""
    assert config.n_freqs == config.n_fft // 2 + 1
    assert config.win_length <= config.n_fft
    assert config.f_max <= sample_rate / 2


def test_mel_scale_round_trips():
    hz = np.array([0.0, 20.0, 700.0, 1000.0, 7600.0])
    assert np.allclose(mel_numpy.mel_to_hz(mel_numpy.hz_to_mel(hz)), hz, atol=1e-6)


def test_mel_scale_is_htk_at_the_break_frequency():
    """HTK: 700 Hz is 2595*log10(2) mel. Slaney's scale is linear there instead."""
    assert float(mel_numpy.hz_to_mel(700.0)) == pytest.approx(2595.0 * np.log10(2.0))


def test_hann_window_is_periodic_not_symmetric():
    window = mel_numpy.hann_window(4)
    assert window[0] == pytest.approx(0.0)
    # A symmetric Hann of length 4 would end at 0.0; the periodic one does not.
    assert window[-1] > 0.0
    assert np.allclose(window, [0.0, 0.5, 1.0, 0.5], atol=1e-6)


def test_hann_window_rejects_nonpositive_length():
    with pytest.raises(ValueError, match="win_length"):
        mel_numpy.hann_window(0)


def test_filterbank_shape_and_no_dead_bands(config, sample_rate):
    bank = mel_numpy.mel_filterbank(config, sample_rate)
    assert bank.shape == (config.n_mels, config.n_freqs)
    assert np.all(bank >= 0.0)
    assert np.all(bank.sum(axis=1) > 0.0)


def test_filterbank_bands_are_triangular_and_ordered(config, sample_rate):
    bank = mel_numpy.mel_filterbank(config, sample_rate)
    peaks = np.argmax(bank, axis=1)
    assert np.all(np.diff(peaks) >= 0), "band centres must increase with index"


def test_filterbank_stays_inside_the_requested_band(config, sample_rate):
    bank = mel_numpy.mel_filterbank(config, sample_rate)
    bin_hz = np.linspace(0.0, sample_rate / 2, config.n_freqs)
    active = bin_hz[np.flatnonzero(bank.sum(axis=0) > 0.0)]
    assert active.min() >= config.f_min - (sample_rate / config.n_fft)
    assert active.max() <= config.f_max + (sample_rate / config.n_fft)


def test_empty_band_is_an_error_not_a_dead_feature(sample_rate):
    """A band with no bins logs to the floor forever and nobody notices."""
    absurd = FeatureConfig(
        n_fft=64, hop_length=160, win_length=64, n_mels=60, f_min=20, f_max=7600
    )
    with pytest.raises(ValueError, match="empty"):
        mel_numpy.mel_filterbank(absurd, sample_rate)


def test_f_max_above_nyquist_is_an_error(config):
    with pytest.raises(ValueError, match="Nyquist"):
        mel_numpy.mel_filterbank(config, 8000)


def test_frame_count_has_no_centre_padding(config, sample_rate):
    """Centring needs samples from the future of the frame; a stream has none."""
    n = sample_rate
    expected = 1 + (n - config.win_length) // config.hop_length
    assert mel_numpy.num_frames(n, config) == expected
    assert mel_numpy.frame_signal(np.zeros(n, dtype=np.float32), config).shape == (
        expected,
        config.win_length,
    )


def test_frames_start_at_sample_zero_and_hop_forward(config):
    signal = np.arange(2000, dtype=np.float32)
    frames = mel_numpy.frame_signal(signal, config)
    assert frames[0, 0] == 0.0
    assert frames[1, 0] == float(config.hop_length)
    assert frames[2, 0] == float(2 * config.hop_length)


def test_partial_trailing_frame_is_dropped(config):
    """A padded final frame is part recorded audio and part invention."""
    n = config.win_length + config.hop_length + config.hop_length // 2
    assert mel_numpy.num_frames(n, config) == 2


def test_waveform_shorter_than_a_window_raises(config):
    assert mel_numpy.num_frames(config.win_length - 1, config) == 0
    with pytest.raises(ValueError, match="shorter than win_length"):
        mel_numpy.frame_signal(np.zeros(config.win_length - 1, dtype=np.float32), config)


def test_frame_signal_rejects_multichannel(config):
    with pytest.raises(ValueError, match="1-D"):
        mel_numpy.frame_signal(np.zeros((2, 16000), dtype=np.float32), config)


def test_log_mel_shape(config, sample_rate):
    out = mel_numpy.log_mel_spectrogram(
        np.zeros(sample_rate, dtype=np.float32), config, sample_rate
    )
    assert out.shape == (config.n_mels, mel_numpy.num_frames(sample_rate, config))
    assert out.dtype == np.float32


def test_digital_silence_hits_the_floor_and_never_produces_nan(config, sample_rate):
    """_silence_ clips can be digitally silent; log(0) would NaN the first batch-norm."""
    out = mel_numpy.log_mel_spectrogram(
        np.zeros(sample_rate, dtype=np.float32), config, sample_rate
    )
    assert np.all(np.isfinite(out))
    assert np.allclose(out, np.log(mel_numpy.LOG_FLOOR))


def test_a_tone_lands_in_the_expected_mel_band(config, sample_rate):
    tone_hz = 1000.0
    t = np.arange(sample_rate) / sample_rate
    out = mel_numpy.log_mel_spectrogram(
        np.sin(2 * np.pi * tone_hz * t).astype(np.float32), config, sample_rate
    )
    loudest = int(np.argmax(out.mean(axis=1)))
    bank = mel_numpy.mel_filterbank(config, sample_rate)
    bin_hz = np.linspace(0.0, sample_rate / 2, config.n_freqs)
    centre_hz = bin_hz[int(np.argmax(bank[loudest]))]
    assert abs(centre_hz - tone_hz) < 150.0


def test_passing_a_prebuilt_filterbank_matches_building_one(config, sample_rate):
    rng = np.random.default_rng(0)
    wave = rng.standard_normal(sample_rate).astype(np.float32)
    bank = mel_numpy.mel_filterbank(config, sample_rate)
    assert np.array_equal(
        mel_numpy.log_mel_spectrogram(wave, config, sample_rate),
        mel_numpy.log_mel_spectrogram(wave, config, sample_rate, filterbank=bank),
    )


def test_mismatched_filterbank_is_rejected(config, sample_rate):
    with pytest.raises(ValueError, match="filterbank shape"):
        mel_numpy.log_mel_spectrogram(
            np.zeros(sample_rate, dtype=np.float32),
            config,
            sample_rate,
            filterbank=np.zeros((config.n_mels, 3), dtype=np.float32),
        )


def test_log_floor_is_validated(config, sample_rate):
    with pytest.raises(ValueError, match="log_floor"):
        mel_numpy.log_mel_spectrogram(
            np.zeros(sample_rate, dtype=np.float32), config, sample_rate, log_floor=0.0
        )


def test_front_end_is_deterministic(config, sample_rate):
    rng = np.random.default_rng(1)
    wave = rng.standard_normal(sample_rate).astype(np.float32)
    first = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
    second = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
    assert first.tobytes() == second.tobytes()
