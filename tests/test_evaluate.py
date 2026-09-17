"""Evaluation tests: the confusion matrix accounts for the split, and the sweep covers
every configured condition.

No accuracy thresholds. The model under test here is untrained, so what it predicts
is not a fact about anything -- but *that the counting is right* is, and it is what
every published number in this project will be derived from. A confusion matrix
whose rows do not sum to the plan's composition is silently measuring a different
set from the one the record will claim.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="evaluation needs the train extra installed")

from sentinel_kws import reporting  # noqa: E402
from sentinel_kws.data import cache as cache_module  # noqa: E402
from sentinel_kws.data.sampling import build_eval_plan, class_counts  # noqa: E402
from sentinel_kws.features.mel_torch import LogMelSpectrogram  # noqa: E402
from sentinel_kws.labels import (  # noqa: E402
    LABELS,
    NON_COMMAND_INDICES,
    NUM_CLASSES,
    SILENCE_LABEL,
    UNKNOWN_LABEL,
)
from sentinel_kws.models import model_from_config  # noqa: E402
from sentinel_kws.train.evaluate import (  # noqa: E402
    EvaluationResult,
    condition_label,
    evaluate_split,
    format_confusion,
    snr_sweep,
    sweep_metrics,
)


@pytest.fixture(scope="module")
def evaluator(smoke_config, built_splits, smoke_cache_dir):
    torch.manual_seed(0)
    model = model_from_config(smoke_config)
    front_end = LogMelSpectrogram(smoke_config.features, smoke_config.data.sample_rate)
    cache = cache_module.WaveformCache.open(
        smoke_cache_dir,
        built_splits,
        smoke_config.data.sample_rate,
        smoke_config.data.clip_samples,
    )
    backgrounds = cache_module.BackgroundBank.open(smoke_cache_dir, built_splits, "test")
    return model, front_end, cache, backgrounds


@pytest.fixture(scope="module")
def clean(evaluator, smoke_config, built_splits):
    model, front_end, cache, backgrounds = evaluator
    return evaluate_split(
        model, front_end, smoke_config, built_splits, cache, backgrounds, split="test"
    )


@pytest.fixture(scope="module")
def sweep(evaluator, smoke_config, built_splits):
    model, front_end, cache, backgrounds = evaluator
    return snr_sweep(
        model, front_end, smoke_config, built_splits, cache, backgrounds, split="test"
    )


@pytest.fixture(scope="module")
def rejection(evaluator, smoke_config, built_splits):
    model, front_end, cache, backgrounds = evaluator
    return snr_sweep(
        model,
        front_end,
        smoke_config,
        built_splits,
        cache,
        backgrounds,
        split="test",
        rejection=True,
    )


# --- the confusion matrix accounts for the split ------------------------------


def test_the_confusion_rows_sum_to_the_plans_composition(
    clean, smoke_config, built_splits, smoke_cache_dir
):
    """Row sums are the true-class counts, so they must be the plan's own counts.

    This is the check that ties every derived number to the set it was measured on.
    A row that is short by a batch means examples were dropped -- a `drop_last`, a
    short final batch, a silently skipped clip -- and every accuracy in the record
    would then be over a set nobody can name.
    """
    backgrounds = cache_module.BackgroundBank.open(smoke_cache_dir, built_splits, "test")
    plan = build_eval_plan(
        built_splits,
        backgrounds,
        smoke_config.data,
        split="test",
        eval_seed=smoke_config.data.seed,
        snr_db=None,
    )
    expected = class_counts(plan)
    rows = clean.confusion.sum(axis=1)
    for index in range(NUM_CLASSES):
        assert int(rows[index]) == expected.get(index, 0)
    assert clean.examples == len(plan)


def test_the_matrix_is_square_over_the_twelve_classes(clean):
    assert clean.confusion.shape == (NUM_CLASSES, NUM_CLASSES)
    assert clean.confusion.dtype == np.int64


def test_top1_is_the_trace_over_the_total(clean):
    assert clean.top1 == pytest.approx(np.trace(clean.confusion) / clean.confusion.sum())


def test_support_is_the_row_sums_by_label(clean):
    assert list(clean.support) == list(LABELS)
    assert sum(clean.support.values()) == clean.examples


def test_per_class_accuracy_is_recall_from_the_same_matrix(clean):
    for index, label in enumerate(LABELS):
        total = int(clean.confusion[index].sum())
        expected = clean.confusion[index, index] / total if total else None
        assert clean.per_class_accuracy[label] == (
            pytest.approx(expected) if expected is not None else None
        )


def test_a_class_with_no_examples_reports_none_not_zero():
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    confusion[0, 0] = 5
    result = EvaluationResult(split="test", snr_db=None, confusion=confusion, loss=0.0)
    assert result.per_class_accuracy[LABELS[1]] is None


def test_an_empty_matrix_is_refused():
    with pytest.raises(ValueError, match="counted no examples"):
        EvaluationResult(
            split="test",
            snr_db=None,
            confusion=np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
            loss=0.0,
        )


# --- the unknown false-positive rate ------------------------------------------


def test_unknown_misread_as_silence_is_not_a_false_positive():
    """The trigger fires on neither class, so leakage between them costs nothing.

    One minus recall would count it, which is why the rate is defined as leakage
    into the command columns instead.
    """
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    unknown = LABELS.index(UNKNOWN_LABEL)
    silence = LABELS.index(SILENCE_LABEL)
    confusion[unknown, unknown] = 6
    confusion[unknown, silence] = 4
    result = EvaluationResult(split="test", snr_db=None, confusion=confusion, loss=0.0)
    assert result.unknown_false_positive_rate == pytest.approx(0.0)


def test_unknown_predicted_as_a_command_is_a_false_positive():
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    unknown = LABELS.index(UNKNOWN_LABEL)
    confusion[unknown, unknown] = 7
    confusion[unknown, LABELS.index("yes")] = 3
    result = EvaluationResult(split="test", snr_db=None, confusion=confusion, loss=0.0)
    assert result.unknown_false_positive_rate == pytest.approx(0.3)


def test_a_false_positive_rate_is_not_defined_for_a_command_word(clean):
    with pytest.raises(ValueError, match="command word"):
        clean.false_positive_rate("yes")


def test_the_silence_rate_uses_the_same_definition(clean):
    assert LABELS.index(SILENCE_LABEL) in NON_COMMAND_INDICES
    rate = clean.silence_false_positive_rate
    assert rate is None or 0.0 <= rate <= 1.0


def test_the_unknown_rate_is_measured_on_the_real_split(clean):
    rate = clean.unknown_false_positive_rate
    assert rate is not None
    assert 0.0 <= rate <= 1.0


# --- the sweep ----------------------------------------------------------------


def test_the_sweep_produces_one_entry_per_configured_condition(sweep, smoke_config):
    expected = [condition_label(snr) for snr in smoke_config.eval.snr_db_sweep]
    assert list(sweep) == expected


def test_each_sweep_entry_records_the_condition_it_ran_at(sweep, smoke_config):
    for snr in smoke_config.eval.snr_db_sweep:
        entry = sweep[condition_label(snr)]
        assert entry.snr_db == snr
        assert entry.split == "test"


def test_every_condition_evaluates_the_same_number_of_examples(sweep):
    """The SNR moves the audio, not the set. A condition with a different example
    count would mean the sweep varies two things at once."""
    counts = {entry.examples for entry in sweep.values()}
    assert len(counts) == 1


def test_an_empty_sweep_is_refused(evaluator, smoke_config, built_splits):
    import dataclasses

    model, front_end, cache, backgrounds = evaluator
    emptied = dataclasses.replace(
        smoke_config, eval=dataclasses.replace(smoke_config.eval, snr_db_sweep=[])
    )
    with pytest.raises(ValueError, match="empty"):
        snr_sweep(model, front_end, emptied, built_splits, cache, backgrounds, split="test")


def test_evaluating_a_split_against_another_splits_noise_is_refused(
    evaluator, smoke_config, built_splits, smoke_cache_dir
):
    """Held-out noise is the whole point of the partition; `build_eval_plan` re-checks
    it, and this asserts the evaluation path cannot get around that."""
    model, front_end, cache, _ = evaluator
    train_noise = cache_module.BackgroundBank.open(smoke_cache_dir, built_splits, "train")
    with pytest.raises(ValueError, match="own partition"):
        evaluate_split(
            model, front_end, smoke_config, built_splits, cache, train_noise, split="test"
        )


# --- the shape the record consumes --------------------------------------------


def test_sweep_metrics_keys_match_the_columns_reporting_builds(sweep, rejection, smoke_config):
    """A measured condition whose key does not match its column renders as PENDING,
    which reads as unmeasured when the measurement did run."""
    metrics = sweep_metrics(sweep, rejection)
    for metric, conditions in metrics.items():
        columns = reporting.snr_sweep_columns(smoke_config.eval.snr_db_sweep, metric)
        keys = {c.key for c in columns}
        for condition in conditions:
            assert f"{metric}.{condition}" in keys


def test_sweep_metrics_carries_exactly_the_kinds_declared_metrics(sweep, rejection):
    from sentinel_kws import results

    results.KIND_SNR_SWEEP.validate_metrics(sweep_metrics(sweep, rejection))


def test_sweep_metrics_takes_top1_from_the_thinned_pass_and_the_rate_from_the_pool(
    sweep, rejection
):
    metrics = sweep_metrics(sweep, rejection)
    assert (
        set(metrics["accuracy_by_snr"])
        == set(metrics["unknown_false_positive_by_snr"])
        == set(metrics["unknown_clips_by_snr"])
    )
    for condition, accuracy in metrics["accuracy_by_snr"].items():
        assert accuracy == pytest.approx(sweep[condition].top1)
        assert metrics["unknown_false_positive_by_snr"][condition] == pytest.approx(
            rejection[condition].unknown_false_positive_rate
        )
        assert metrics["unknown_clips_by_snr"][condition] == rejection[condition].examples


def test_sweep_metrics_refuses_sweeps_over_different_conditions(sweep, rejection):
    partial = dict(list(rejection.items())[:-1])
    with pytest.raises(ValueError, match="rejection sweep ran"):
        sweep_metrics(sweep, partial)


# --- the rejection pass -------------------------------------------------------


def test_the_rejection_pass_covers_every_configured_condition(
    rejection, smoke_config, built_splits
):
    """Every condition, and at each one every _unknown_ clip in the split."""
    pool = len(built_splits.unthinned_unknown("test"))
    assert pool > len(built_splits.unknown_pool("test"))
    assert list(rejection) == [condition_label(s) for s in smoke_config.eval.snr_db_sweep]
    for snr in smoke_config.eval.snr_db_sweep:
        entry = rejection[condition_label(snr)]
        assert entry.snr_db == snr
        assert entry.examples == entry.unknown_examples == pool


def test_evaluate_and_the_schema_share_one_condition_label():
    from sentinel_kws import results

    assert condition_label is results.condition_label


def test_the_clean_condition_is_named_clean_not_none():
    assert condition_label(None) == "clean"
    assert condition_label(-5) == "-5"
    assert condition_label(20.0) == "20"


def test_the_confusion_prints_as_a_table_with_a_row_per_class(clean):
    lines = format_confusion(clean).splitlines()
    assert len(lines) == NUM_CLASSES + 1
    for label, line in zip(LABELS, lines[1:], strict=True):
        assert line.startswith(label)
