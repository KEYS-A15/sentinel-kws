"""mel_numpy and mel_torch must not drift.

mel_numpy runs on device; mel_torch trains the weights. A silent divergence
between them shows up only after export, as an accuracy drop nobody can localise
because both halves look correct in isolation.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="parity needs the train extra installed")

from sentinel_kws.config import load_config  # noqa: E402
from sentinel_kws.features import mel_numpy, mel_torch  # noqa: E402

TOLERANCE = 1e-4
N_INPUTS = 256


@pytest.fixture(scope="module")
def config():
    return load_config().features


@pytest.fixture(scope="module")
def sample_rate():
    return load_config().data.sample_rate


def _edge_cases(n: int) -> list[np.ndarray]:
    """Inputs that break a front end in ways random noise does not."""
    silence = np.zeros(n, dtype=np.float32)
    full_scale_positive = np.ones(n, dtype=np.float32)
    full_scale_alternating = np.where(np.arange(n) % 2 == 0, 1.0, -1.0).astype(np.float32)

    # A clip with leading silence: the real shape of a Speech Commands utterance,
    # and the case where a floor applied in one implementation but not the other
    # shows up as a whole block of disagreeing frames.
    leading_silence = np.zeros(n, dtype=np.float32)
    t = np.arange(n - n // 2) / 16000.0
    leading_silence[n // 2 :] = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    trailing_silence = leading_silence[::-1].copy()
    tiny = np.full(n, 1e-8, dtype=np.float32)
    return [
        silence,
        full_scale_positive,
        full_scale_alternating,
        leading_silence,
        trailing_silence,
        tiny,
    ]


def _inputs(n: int) -> list[np.ndarray]:
    """256 real-shaped waveforms: the edge cases plus seeded random speech-like ones."""
    cases = _edge_cases(n)
    rng = np.random.default_rng(20260910)
    while len(cases) < N_INPUTS:
        index = len(cases)
        t = np.arange(n) / 16000.0
        envelope = np.exp(-((t - rng.uniform(0.2, 0.8)) ** 2) / rng.uniform(0.005, 0.05))
        tone = sum(
            rng.uniform(0.1, 1.0) * np.sin(2 * np.pi * rng.uniform(80, 7000) * t)
            for _ in range(3)
        )
        wave = (tone * envelope + rng.uniform(0.0, 0.05) * rng.standard_normal(n)).astype(
            np.float32
        )
        # Every tenth input is driven into clipping range, where the power
        # spectrum is largest and float32 error is worst.
        if index % 10 == 0:
            wave *= 30.0
        cases.append(wave)
    return cases[:N_INPUTS]


def test_parity_on_256_real_shaped_inputs(config, sample_rate):
    waves = _inputs(sample_rate)
    assert len(waves) == N_INPUTS

    module = mel_torch.LogMelSpectrogram(config, sample_rate)
    worst = 0.0
    for index, wave in enumerate(waves):
        expected = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
        actual = module(torch.from_numpy(wave)).detach().numpy()
        assert actual.shape == expected.shape, f"shape mismatch on input {index}"
        worst = max(worst, float(np.max(np.abs(actual - expected))))
        assert worst <= TOLERANCE, f"input {index} diverged by {worst}"


def test_parity_holds_for_the_named_edge_cases(config, sample_rate):
    for wave in _edge_cases(sample_rate):
        expected = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
        actual = mel_torch.log_mel_spectrogram(
            torch.from_numpy(wave), config, sample_rate
        ).numpy()
        assert np.max(np.abs(actual - expected)) <= TOLERANCE


def test_digital_silence_floors_identically_in_both(config, sample_rate):
    wave = np.zeros(sample_rate, dtype=np.float32)
    expected = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
    actual = mel_torch.log_mel_spectrogram(torch.from_numpy(wave), config, sample_rate).numpy()
    assert np.all(np.isfinite(actual))
    assert np.allclose(actual, expected, atol=0.0)


def test_batched_torch_matches_per_item_numpy(config, sample_rate):
    waves = _inputs(sample_rate)[:16]
    batch = torch.from_numpy(np.stack(waves))
    batched = mel_torch.log_mel_spectrogram(batch, config, sample_rate).numpy()
    assert batched.shape[0] == len(waves)
    for index, wave in enumerate(waves):
        expected = mel_numpy.log_mel_spectrogram(wave, config, sample_rate)
        assert np.max(np.abs(batched[index] - expected)) <= TOLERANCE


def test_the_two_share_one_filterbank(config, sample_rate):
    """Not two constructions that agree today: literally the same array."""
    numpy_bank = mel_numpy.mel_filterbank(config, sample_rate)
    torch_bank = mel_torch.mel_filterbank_tensor(config, sample_rate).numpy()
    assert np.array_equal(numpy_bank, torch_bank)
    assert np.array_equal(
        mel_numpy.hann_window(config.win_length),
        mel_torch.hann_window_tensor(config.win_length).numpy(),
    )


def test_torch_front_end_rejects_the_same_short_input(config, sample_rate):
    short = torch.zeros(config.win_length - 1)
    with pytest.raises(ValueError, match="shorter than win_length"):
        mel_torch.log_mel_spectrogram(short, config, sample_rate)


def test_torch_front_end_rejects_three_dimensional_input(config, sample_rate):
    with pytest.raises(ValueError, match="expected"):
        mel_torch.log_mel_spectrogram(torch.zeros(2, 2, sample_rate), config, sample_rate)


def test_filterbank_and_window_stay_out_of_the_checkpoint(config, sample_rate):
    """A saved filterbank could contradict the config it is loaded under."""
    module = mel_torch.LogMelSpectrogram(config, sample_rate)
    assert module.state_dict() == {}


def test_module_is_differentiable(config, sample_rate):
    """Training needs gradients through the front end for augmentation in-graph."""
    wave = torch.randn(2, sample_rate, requires_grad=True)
    module = mel_torch.LogMelSpectrogram(config, sample_rate)
    module(wave).sum().backward()
    assert wave.grad is not None
    assert torch.all(torch.isfinite(wave.grad))
