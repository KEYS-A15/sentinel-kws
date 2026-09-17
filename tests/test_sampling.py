"""Sampling-policy invariants.

The three the brief names, and what each guards against:

- two passes over val produce byte-identical waveforms -- otherwise a validation
  curve moves for reasons that have nothing to do with the model;
- two epochs of train do not -- otherwise per-epoch redrawing is not happening
  and the model sees the same tenth of the unknown pool thirty times;
- no val or test example ever draws from a train background recording --
  otherwise the noise-robustness number is a memorisation score.
"""

from __future__ import annotations

import numpy as np
import pytest

from sentinel_kws.config import load_config
from sentinel_kws.data import cache as cache_module
from sentinel_kws.data import sampling
from sentinel_kws.labels import SILENCE_INDEX, UNKNOWN_INDEX
from sentinel_kws.splits import SPLIT_NAMES


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory, built_splits, data_config):
    directory = tmp_path_factory.mktemp("sampling_cache")
    cache_module.build_cache(
        built_splits, directory, data_config.sample_rate, data_config.clip_samples
    )
    return directory


@pytest.fixture(scope="module")
def cache(cache_dir, built_splits, data_config):
    return cache_module.WaveformCache.open(
        cache_dir, built_splits, data_config.sample_rate, data_config.clip_samples
    )


@pytest.fixture(scope="module")
def banks(cache_dir, built_splits):
    return {
        name: cache_module.BackgroundBank.open(cache_dir, built_splits, name)
        for name in SPLIT_NAMES
    }


@pytest.fixture(scope="module")
def augment():
    return load_config().augment


def _render_all(plan, cache, bank):
    return [sampling.render(example, cache, bank) for example in plan]


def _fingerprint(plan, cache, bank) -> bytes:
    return b"".join(w.tobytes() for w in _render_all(plan, cache, bank))


# --- evaluation determinism ---------------------------------------------------


@pytest.mark.parametrize("split", ["val", "test"])
def test_two_passes_produce_byte_identical_waveforms(
    split, built_splits, banks, cache, data_config
):
    first = sampling.build_eval_plan(built_splits, banks[split], data_config, split)
    second = sampling.build_eval_plan(built_splits, banks[split], data_config, split)
    assert first == second
    bank = banks[split]
    assert _fingerprint(first, cache, bank) == _fingerprint(second, cache, bank)


@pytest.mark.parametrize("snr_db", [20.0, 5.0, 0.0, -5.0])
def test_noisy_evaluation_passes_are_also_byte_identical(
    snr_db, built_splits, banks, cache, data_config
):
    """The SNR sweep must compare the model, not two different noise draws."""
    kwargs = dict(split="val", snr_db=snr_db)
    first = sampling.build_eval_plan(built_splits, banks["val"], data_config, **kwargs)
    second = sampling.build_eval_plan(built_splits, banks["val"], data_config, **kwargs)
    bank = banks["val"]
    assert _fingerprint(first, cache, bank) == _fingerprint(second, cache, bank)


@pytest.mark.parametrize("split", ["val", "test"])
def test_silence_is_identical_across_every_row_of_the_snr_sweep(
    split, built_splits, banks, cache, data_config
):
    """Silence is background at low gain, never mixed at the eval SNR.

    So it must not move with snr_db. Sharing the speech generator moved it twice
    over -- snr_db was in the seed, and the entry loop consumes a different number
    of draws in the clean condition than in a noisy one -- which put roughly a
    tenth of the evaluation set on the axis the sweep exists to isolate. The
    determinism tests above compare two passes at one SNR and cannot see this.
    """
    bank = banks[split]

    def silence(snr_db):
        plan = sampling.build_eval_plan(
            built_splits, bank, data_config, split, snr_db=snr_db
        )
        return [e for e in plan if e.is_silence]

    rows = {snr: silence(snr) for snr in (None, 20.0, 5.0, 0.0, -5.0)}
    baseline = rows[None]
    assert baseline
    assert all(e.snr_db is None for e in baseline)
    for snr, examples in rows.items():
        assert examples == baseline, f"silence moved at snr_db={snr}"
        assert _fingerprint(examples, cache, bank) == _fingerprint(
            baseline, cache, bank
        ), f"silence waveforms moved at snr_db={snr}"


def test_the_eval_builder_has_no_epoch_parameter():
    """Structural, not incidental: an epoch must not be able to reach val or test."""
    import inspect

    parameters = set(inspect.signature(sampling.build_eval_plan).parameters)
    assert "epoch" not in parameters
    with pytest.raises(TypeError):
        sampling.build_eval_plan(epoch=1)  # type: ignore[call-arg]


def test_changing_the_eval_seed_is_the_only_way_to_move_an_eval_plan(
    built_splits, banks, data_config
):
    a = sampling.build_eval_plan(built_splits, banks["val"], data_config, "val", eval_seed=0)
    b = sampling.build_eval_plan(built_splits, banks["val"], data_config, "val", eval_seed=1)
    assert [e.clip_key for e in a] == [e.clip_key for e in b]
    silence_a = [e.background_offset for e in a if e.is_silence]
    silence_b = [e.background_offset for e in b if e.is_silence]
    assert silence_a != silence_b


def test_eval_clips_are_exactly_the_manifest(built_splits, banks, data_config):
    for split in ("val", "test"):
        plan = sampling.build_eval_plan(built_splits, banks[split], data_config, split)
        keys = [e.clip_key for e in plan if not e.is_silence]
        assert keys == sorted(e.key for e in built_splits.clips[split])


def test_clean_evaluation_applies_no_noise_and_no_shift(built_splits, banks, data_config):
    """An augmented evaluation set is not measuring the data it claims to."""
    plan = sampling.build_eval_plan(built_splits, banks["test"], data_config, "test")
    speech = [e for e in plan if not e.is_silence]
    assert all(e.background_name is None for e in speech)
    assert all(e.snr_db is None for e in speech)
    assert all(e.shift_samples == 0 for e in plan)


def test_evaluation_still_contains_silence(built_splits, banks, data_config):
    plan = sampling.build_eval_plan(built_splits, banks["val"], data_config, "val")
    assert any(e.label_index == SILENCE_INDEX for e in plan)


def test_train_cannot_be_built_through_the_eval_path(built_splits, banks, data_config):
    with pytest.raises(ValueError, match="build_train_epoch"):
        sampling.build_eval_plan(built_splits, banks["train"], data_config, "train")


# --- train variation ----------------------------------------------------------


def _train(built_splits, banks, data_config, augment, epoch, seed=0):
    return sampling.build_train_epoch(
        built_splits, banks["train"], data_config, augment, epoch=epoch, seed=seed
    )


def test_two_epochs_of_train_are_not_identical(
    built_splits, banks, cache, data_config, augment
):
    first = _train(built_splits, banks, data_config, augment, 0)
    second = _train(built_splits, banks, data_config, augment, 1)
    assert first != second
    assert _fingerprint(first, cache, banks["train"]) != _fingerprint(
        second, cache, banks["train"]
    )


def test_the_same_epoch_and_seed_reproduce(built_splits, banks, data_config, augment):
    """Per-epoch variation must still be reproducible, or a run cannot be repeated."""
    assert _train(built_splits, banks, data_config, augment, 3) == _train(
        built_splits, banks, data_config, augment, 3
    )


def test_a_different_seed_gives_a_different_epoch(built_splits, banks, data_config, augment):
    assert _train(built_splits, banks, data_config, augment, 0, seed=0) != _train(
        built_splits, banks, data_config, augment, 0, seed=1
    )


def test_unknown_is_redrawn_across_epochs(built_splits, banks, data_config, augment):
    """Thinning once would show the model the same tenth for every epoch."""
    draws = [
        {e.clip_key for e in _train(built_splits, banks, data_config, augment, epoch)
         if e.label_index == UNKNOWN_INDEX}
        for epoch in range(3)
    ]
    assert draws[0] != draws[1] != draws[2]
    pool = {e.key for e in built_splits.unknown_pool("train")}
    assert all(draw <= pool for draw in draws)
    assert len(draws[0] | draws[1] | draws[2]) > len(draws[0])


def test_target_clips_are_the_same_every_epoch(built_splits, banks, data_config, augment):
    """Only the unknown draw and the augmentation move; the words do not."""
    targets = {e.key for e in built_splits.targets("train")}
    for epoch in range(3):
        plan = _train(built_splits, banks, data_config, augment, epoch)
        present = {
            e.clip_key
            for e in plan
            if e.clip_key is not None and e.label_index not in (UNKNOWN_INDEX, SILENCE_INDEX)
        }
        assert present == targets


def test_train_composition_tracks_the_configured_ratios(
    built_splits, banks, data_config, augment
):
    plan = _train(built_splits, banks, data_config, augment, 0)
    counts = sampling.class_counts(plan)
    total = len(plan)
    unknown_ratio = data_config.unknown_ratio
    silence_ratio = data_config.silence_ratio
    assert counts[UNKNOWN_INDEX] / total == pytest.approx(unknown_ratio, abs=0.02)
    assert counts[SILENCE_INDEX] / total == pytest.approx(silence_ratio, abs=0.02)
    assert sampling.unknown_fraction(plan) == pytest.approx(unknown_ratio, abs=0.02)


def test_silence_is_synthesised_fresh_each_epoch(built_splits, banks, data_config, augment):
    offsets = [
        [e.background_offset for e in _train(built_splits, banks, data_config, augment, epoch)
         if e.is_silence]
        for epoch in range(2)
    ]
    assert offsets[0] != offsets[1]


def test_silence_is_room_tone_at_low_gain_not_digital_zero(
    built_splits, banks, cache, data_config, augment
):
    """A model trained on zeros treats any faint noise in a real room as a command."""
    plan = _train(built_splits, banks, data_config, augment, 0)
    silences = [e for e in plan if e.is_silence]
    assert silences
    rendered = [sampling.render(e, cache, banks["train"]) for e in silences[:20]]
    assert any(np.any(w != 0.0) for w in rendered)
    assert all(e.silence_gain <= sampling.SILENCE_MAX_GAIN for e in silences)
    assert len({round(float(np.max(np.abs(w))), 6) for w in rendered}) > 1


def test_noise_augmentation_is_applied_at_roughly_the_configured_probability(
    built_splits, banks, data_config, augment
):
    # Pooled over several epochs: one epoch of this fixture is a few hundred
    # draws, where binomial noise alone moves the rate by several points.
    speech, noisy = [], []
    for epoch in range(8):
        plan = _train(built_splits, banks, data_config, augment, epoch)
        for example in plan:
            if example.is_silence:
                continue
            speech.append(example)
            if example.background_name is not None:
                noisy.append(example)
    assert len(noisy) / len(speech) == pytest.approx(augment.noise_prob, abs=0.03)
    low, high = augment.snr_db_range
    assert all(low <= e.snr_db <= high for e in noisy)
    assert len({round(e.snr_db, 6) for e in noisy}) > 1


def test_time_shift_stays_inside_the_configured_bound(
    built_splits, banks, data_config, augment
):
    plan = _train(built_splits, banks, data_config, augment, 0)
    bound = int(round(augment.time_shift_ms * data_config.sample_rate / 1000.0))
    shifts = [e.shift_samples for e in plan if not e.is_silence]
    assert all(abs(shift) <= bound for shift in shifts)
    assert len(set(shifts)) > 1


def test_train_rejects_a_foreign_background_bank(built_splits, banks, data_config, augment):
    with pytest.raises(ValueError, match="train partition"):
        sampling.build_train_epoch(
            built_splits, banks["val"], data_config, augment, epoch=0, seed=0
        )


def test_a_negative_epoch_is_refused(built_splits, banks, data_config, augment):
    with pytest.raises(ValueError, match="epoch"):
        _train(built_splits, banks, data_config, augment, -1)


# --- the leakage invariant ----------------------------------------------------


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("snr_db", [None, 10.0, 0.0])
def test_no_eval_example_ever_draws_from_a_train_background(
    split, snr_db, built_splits, banks, data_config
):
    """Held-out noise leaking into an evaluation pass is invisible in the number:
    the accuracy simply comes out better than it should."""
    train_names = {p.stem for p in built_splits.background["train"]}
    plan = sampling.build_eval_plan(
        built_splits, banks[split], data_config, split, snr_db=snr_db
    )
    used = {e.background_name for e in plan if e.background_name is not None}
    assert used
    assert not used & train_names
    assert used <= set(banks[split].names)


def test_train_examples_only_draw_from_train_backgrounds(
    built_splits, banks, data_config, augment
):
    held_out = {
        p.stem for name in ("val", "test") for p in built_splits.background[name]
    }
    plan = _train(built_splits, banks, data_config, augment, 0)
    used = {e.background_name for e in plan if e.background_name is not None}
    assert used
    assert not used & held_out


def test_a_plan_naming_a_foreign_recording_is_refused(banks):
    """The last line of defence, since the failure is invisible in the numbers."""
    foreign = banks["train"].names[0]
    fabricated = [sampling.Example(label_index=0, clip_key="yes/a_nohash_0.wav",
                                   background_name=foreign, snr_db=0.0)]
    with pytest.raises(ValueError, match="not in its partition"):
        sampling._check_backgrounds(fabricated, banks["val"])


def test_rendering_a_foreign_recording_raises_at_the_bank(banks, cache, built_splits):
    foreign = built_splits.background["train"][0].stem
    example = sampling.Example(
        label_index=SILENCE_INDEX, background_name=foreign, silence_gain=0.05
    )
    with pytest.raises(KeyError, match="would leak"):
        sampling.render(example, cache, banks["val"])


# --- render is pure -----------------------------------------------------------


def test_render_is_a_pure_function(built_splits, banks, cache, data_config, augment):
    plan = _train(built_splits, banks, data_config, augment, 0)
    for example in plan[:25]:
        first = sampling.render(example, cache, banks["train"])
        second = sampling.render(example, cache, banks["train"])
        assert first.tobytes() == second.tobytes()
        assert first.dtype == np.float32
        assert first.shape == (data_config.clip_samples,)


def test_a_noisy_example_really_lands_at_its_requested_snr(
    built_splits, banks, cache, data_config
):
    """The plan records the SNR; the rendered audio has to match it."""
    from sentinel_kws.audio import measure_snr_db

    plan = sampling.build_eval_plan(
        built_splits, banks["val"], data_config, "val", snr_db=10.0
    )
    example = next(e for e in plan if not e.is_silence)
    clean = cache.waveform(example.clip_key)
    mixed = sampling.render(example, cache, banks["val"])
    assert measure_snr_db(clean, mixed) == pytest.approx(10.0, abs=0.1)


def test_an_inconsistent_example_is_refused(cache, banks):
    with pytest.raises(ValueError, match="silence example"):
        sampling.render(sampling.Example(label_index=SILENCE_INDEX), cache, banks["val"])
    with pytest.raises(ValueError, match="snr_db"):
        sampling.render(
            sampling.Example(
                label_index=0,
                clip_key=next(iter(cache.index.keys)),
                background_name=banks["val"].names[0],
            ),
            cache,
            banks["val"],
        )


def test_examples_serialise_for_a_results_record(built_splits, banks, data_config):
    plan = sampling.build_eval_plan(built_splits, banks["val"], data_config, "val", snr_db=5.0)
    payload = plan[0].to_dict()
    assert set(payload) == {
        "label_index",
        "clip_key",
        "shift_samples",
        "background_name",
        "background_offset",
        "snr_db",
        "silence_gain",
    }


# --- the rejection plan -------------------------------------------------------


@pytest.mark.parametrize("snr_db", [None, 5.0])
def test_the_rejection_plan_is_every_unknown_clip_in_the_split(built_splits, banks, snr_db):
    plan = sampling.build_rejection_plan(built_splits, banks["test"], "test", snr_db=snr_db)
    assert [e.clip_key for e in plan] == [
        e.key for e in built_splits.unthinned_unknown("test")
    ]
    assert all(e.label_index == UNKNOWN_INDEX for e in plan)
    assert all(e.snr_db == snr_db for e in plan)
    names = {e.background_name for e in plan} - {None}
    assert names <= set(banks["test"].names)
    assert plan == sampling.build_rejection_plan(
        built_splits, banks["test"], "test", snr_db=snr_db
    )


def test_the_rejection_plan_refuses_train_and_foreign_noise(built_splits, banks):
    with pytest.raises(ValueError, match="build_train_epoch"):
        sampling.build_rejection_plan(built_splits, banks["train"], "train")
    with pytest.raises(ValueError, match="own partition"):
        sampling.build_rejection_plan(built_splits, banks["train"], "test", snr_db=5.0)


def test_each_sweep_condition_builds_its_own_rejection_plan(built_splits, banks, cache):
    """Two conditions must not share a plan, or the sweep reports one pass twice.

    Equal false-positive counts at two conditions are possible by coincidence -- the
    count is an integer over a fixed pool -- so the reassurance has to come from the
    plans rather than from the numbers. Clean carries no noise at all; two noisy
    conditions differ in the SNR and in every offset drawn.
    """
    plans = {
        snr: sampling.build_rejection_plan(built_splits, banks["test"], "test", snr_db=snr)
        for snr in (None, 15.0, 10.0)
    }
    keys = [[e.clip_key for e in plan] for plan in plans.values()]
    assert keys[0] == keys[1] == keys[2], "the pool itself must not move between conditions"

    assert all(e.background_name is None for e in plans[None])
    assert not set(plans[None]) & set(plans[15.0])
    noisy = [(e.background_name, e.background_offset) for e in plans[15.0]]
    assert noisy != [(e.background_name, e.background_offset) for e in plans[10.0]]

    fingerprints = {_fingerprint(plan[:20], cache, banks["test"]) for plan in plans.values()}
    assert len(fingerprints) == len(plans)
