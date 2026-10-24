"""The detection harness: the stream, the attribution of firings, and the record."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from sentinel_kws import detection, results, streaming
from sentinel_kws.data.cache import BackgroundBank
from sentinel_kws.labels import LABELS, TARGET_WORDS
from sentinel_kws.replay import activations_by_threshold

STREAM = streaming.StreamConfig()
CLIP = STREAM.sample_rate


def _plan(labels=("yes", "no", "yes")) -> detection.DetectionPlan:
    return detection.DetectionPlan(
        split="test",
        clip_keys=tuple(f"{w}/s_nohash_{i}.wav" for i, w in enumerate(labels)),
        labels=tuple(labels),
        gaps=tuple(detection.Gap("noise", 0, 0.0) for _ in range(len(labels) + 1)),
        clip_samples=CLIP,
        gap_samples=detection.gap_samples(STREAM),
    )


def _at(plan, clip, seconds_after_start):
    return float(plan.starts()[clip]) / STREAM.sample_rate + seconds_after_start


def _fire(label, t):
    return streaming.Detection(LABELS.index(label), label, 0.9, t)


def test_a_clip_cannot_reach_the_next_one_through_its_influence_or_its_cooldown():
    tolerance = detection.tolerance_samples(STREAM, CLIP)
    stride = CLIP + detection.gap_samples(STREAM)
    cooldown = int(round(STREAM.cooldown_seconds * STREAM.sample_rate))
    # The latest firing a clip owns, plus its cooldown, ends where the next clip
    # starts; and no two tolerance windows overlap.
    assert tolerance + cooldown <= stride
    assert tolerance < stride


def test_hits_substitutions_misses_and_gap_firings_are_told_apart():
    plan = _plan()
    fired = [
        _fire("off", _at(plan, 0, 0.6)),  # wrong word first...
        _fire("yes", _at(plan, 0, 1.7)),  # ...then the right one: a hit
        _fire("up", _at(plan, 1, 0.8)),  # only a wrong word: a substitution
        _fire("go", _at(plan, 1, 2.9)),  # past the tolerance: a gap firing
    ]  # clip 2 never fires: a miss
    m = detection.score(plan, np.arange(0.0, 20.0, 0.1), {0.85: fired}, STREAM)
    assert m["hits_by_threshold"] == {"0.85": 1}
    assert m["substitutions_by_threshold"] == {"0.85": 1}
    assert m["misses_by_threshold"] == {"0.85": 1}
    assert m["fires_in_tolerance_by_threshold"] == {"0.85": 3}
    assert m["gap_fires_by_threshold"] == {"0.85": 1}
    assert m["hits_by_word_by_threshold"]["0.85"]["yes"] == 1
    assert m["clips_by_word"]["yes"] == 2


def test_a_firing_on_the_tolerance_boundary_is_the_clips_and_one_past_it_is_not():
    plan = _plan(("yes",))
    edge = detection.tolerance_samples(STREAM, CLIP) / STREAM.sample_rate
    times = np.arange(0.0, 10.0, 0.1)
    on = detection.score(plan, times, {0.85: [_fire("yes", _at(plan, 0, edge))]}, STREAM)
    late = [_fire("yes", _at(plan, 0, edge + 0.1))]
    past = detection.score(plan, times, {0.85: late}, STREAM)
    assert on["hits_by_threshold"]["0.85"] == 1
    assert past["hits_by_threshold"]["0.85"] == 0
    assert past["gap_fires_by_threshold"]["0.85"] == 1


def test_the_real_trigger_scores_every_clip_once_through_the_stream():
    """Posteriors confident on each clip's word for a second after it starts: the
    smoothing, the threshold and the cooldown are the daemon's, and every clip
    should be one hit with nothing spilling into a neighbour or a gap."""
    plan = _plan(("yes", "no", "left", "left"))
    times = np.asarray(streaming.window_times(plan.total_samples, STREAM))
    starts = plan.starts() / STREAM.sample_rate
    silence = LABELS.index("_silence_")
    posteriors = np.zeros((len(times), len(LABELS)))
    posteriors[:, silence] = 1.0
    for start, word in zip(starts, plan.labels, strict=True):
        live = (times > start + 0.5) & (times < start + 1.5)
        posteriors[live] = 0.0
        posteriors[live, LABELS.index(word)] = 1.0
    swept = activations_by_threshold(times, posteriors, STREAM, [0.85])
    m = detection.score(plan, times, swept, STREAM)
    assert m["hits_by_threshold"] == {"0.85": 4}
    assert m["fires_in_tolerance_by_threshold"] == {"0.85": 4}
    assert m["gap_fires_by_threshold"] == {"0.85": 0}
    results.KINDS["detection"].validate_metrics(m)


@pytest.fixture
def test_bank(smoke_cache_dir, built_splits):
    return BackgroundBank.open(smoke_cache_dir, built_splits, "test")


def test_the_plan_is_every_test_target_and_a_pure_function(
    built_splits, test_bank, data_config
):
    plan = detection.build_plan(built_splits, test_bank, STREAM, data_config.clip_samples)
    again = detection.build_plan(built_splits, test_bank, STREAM, data_config.clip_samples)
    assert plan == again
    assert plan.clip_keys == tuple(e.key for e in built_splits.targets("test"))
    assert len(plan.gaps) == len(plan.clip_keys) + 1
    assert {g.background_name for g in plan.gaps} <= set(test_bank.names)
    assert all(0.0 <= g.gain <= 0.1 for g in plan.gaps)


def test_the_plan_refuses_train_and_another_splits_noise(built_splits, smoke_cache_dir):
    val = BackgroundBank.open(smoke_cache_dir, built_splits, "val")
    with pytest.raises(ValueError, match="never on train"):
        detection.build_plan(built_splits, val, STREAM, CLIP, split="train")
    with pytest.raises(ValueError, match="that split's noise"):
        detection.build_plan(built_splits, val, STREAM, CLIP, split="test")


def test_the_stream_holds_each_clip_at_its_start(
    built_splits, test_bank, smoke_cache, data_config
):
    plan = detection.build_plan(built_splits, test_bank, STREAM, data_config.clip_samples)
    stream = detection.render(plan, smoke_cache, test_bank)
    assert stream.size == plan.total_samples
    for key, start in list(zip(plan.clip_keys, plan.starts(), strict=True))[:5]:
        placed = stream[start : start + plan.clip_samples]
        assert np.array_equal(placed, smoke_cache.waveform(key))


def _metrics():
    plan = _plan()
    fired = [_fire("yes", _at(plan, 0, 0.9)), _fire("no", _at(plan, 1, 0.9))]
    return detection.score(
        plan, np.arange(0.0, 20.0, 0.1), {0.5: fired, 0.85: fired[:1]}, STREAM
    )


def test_a_consistent_record_validates():
    results.KINDS["detection"].validate_metrics(_metrics())


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda m: m["misses_by_threshold"].update({"0.85": 0}), "do not partition"),
        (lambda m: m["hits_by_word_by_threshold"]["0.85"].update({"yes": 0}), "hits_by_word"),
        (lambda m: m["gap_fires_by_threshold"].update({"0.85": 9}), "firings rise"),
        (lambda m: m["clips_by_word"].pop("go"), "every command word"),
    ],
)
def test_metrics_that_do_not_add_up_are_refused(edit, match):
    metrics = copy.deepcopy(_metrics())
    edit(metrics)
    with pytest.raises(ValueError, match=match):
        results.KINDS["detection"].validate_metrics(metrics)


def test_every_command_word_is_counted():
    assert sorted(_metrics()["clips_by_word"]) == sorted(TARGET_WORDS)
