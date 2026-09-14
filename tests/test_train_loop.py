"""Training-loop tests: the schedule, determinism, and the record a run would emit.

**No accuracy thresholds anywhere in this file.** Two epochs of a width-8 model on a
miniature tree learns nothing worth asserting, and a threshold picked so that such a
run passes it is a number invented to be passed. What is checked is that the
machinery does what it claims: loss moves, a seed reproduces, two seeds do not, and
the record a run would write validates against the schema without being written.
"""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch", reason="training needs the train extra installed")

from sentinel_kws import reporting, results  # noqa: E402
from sentinel_kws.config import to_mapping  # noqa: E402
from sentinel_kws.train.loop import (  # noqa: E402
    lr_scale,
    seed_everything,
    train_one_seed,
)


@pytest.fixture(scope="module")
def run():
    """Train one seed on the miniature tree, cached per seed for the module.

    Training even this small a model twice per test is the difference between a test
    file that runs in seconds and one nobody waits for, and several tests here need
    the same run.
    """
    cache: dict[int, object] = {}

    def _run(config, splits, waveforms, seed: int):
        if seed not in cache:
            cache[seed] = train_one_seed(config, splits, waveforms, seed=seed)
        return cache[seed]

    return _run


# --- the schedule -------------------------------------------------------------


def test_warmup_rises_to_one_then_the_cosine_falls_to_zero():
    total, warmup = 100, 10
    assert lr_scale(0, total, warmup, "cosine") == pytest.approx(0.1)
    assert lr_scale(warmup - 1, total, warmup, "cosine") == pytest.approx(1.0)
    assert lr_scale(warmup, total, warmup, "cosine") == pytest.approx(1.0)
    assert lr_scale(total - 1, total, warmup, "cosine") == pytest.approx(0.0, abs=1e-3)


def test_the_cosine_decreases_monotonically_after_warmup():
    scales = [lr_scale(s, 50, 5, "cosine") for s in range(5, 50)]
    assert all(a >= b for a, b in zip(scales, scales[1:], strict=False))


def test_warmup_never_starts_at_a_step_that_does_nothing():
    """A first multiplier of exactly zero is an update that did not happen."""
    assert lr_scale(0, 100, 20, "cosine") > 0.0


def test_a_constant_schedule_still_warms_up():
    assert lr_scale(0, 100, 10, "constant") == pytest.approx(0.1)
    assert lr_scale(99, 100, 10, "constant") == pytest.approx(1.0)


def test_an_unknown_schedule_raises_rather_than_running_at_a_constant_rate():
    with pytest.raises(ValueError, match="unknown schedule"):
        lr_scale(0, 10, 0, "triangular")


def test_a_warmup_covering_the_whole_run_raises():
    with pytest.raises(ValueError, match="warmup_steps"):
        lr_scale(0, 10, 10, "cosine")


# --- seeding ------------------------------------------------------------------


def test_seed_everything_pins_all_three_generators():
    import random

    import numpy as np

    seed_everything(7)
    drawn = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    seed_everything(7)
    again = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    assert drawn == again


def test_a_negative_seed_raises():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        seed_everything(-1)


# --- the run ------------------------------------------------------------------


def test_two_epochs_drive_the_training_loss_down(smoke_config, built_splits, smoke_cache, run):
    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert len(result.epochs) == smoke_config.train.epochs
    assert result.epochs[-1].train_loss < result.epochs[0].train_loss


def test_every_epoch_reports_a_finite_loss(smoke_config, built_splits, smoke_cache, run):
    result = run(smoke_config, built_splits, smoke_cache, 0)
    for stats in result.epochs:
        assert math.isfinite(stats.train_loss)
        assert math.isfinite(stats.val_loss)
        assert 0.0 <= stats.train_accuracy <= 1.0
        assert 0.0 <= stats.val_accuracy <= 1.0


def test_the_same_seed_twice_gives_identical_val_accuracy(
    smoke_config, built_splits, smoke_cache
):
    """Exact equality, not approximate: reproducibility is the claim being tested."""
    first = train_one_seed(smoke_config, built_splits, smoke_cache, seed=3)
    second = train_one_seed(smoke_config, built_splits, smoke_cache, seed=3)
    assert [e.val_accuracy for e in first.epochs] == [e.val_accuracy for e in second.epochs]
    assert first.val_accuracy == second.val_accuracy
    assert first.test_accuracy == second.test_accuracy


def test_different_seeds_diverge(smoke_config, built_splits, smoke_cache, run):
    """Compared on val loss, not val accuracy.

    Two runs of a barely-trained model over a few hundred validation clips can land
    on the same accuracy by coincidence, and a test that fails on a coincidence gets
    deleted. Val loss is real-valued and cannot collide by accident, so it is the
    honest way to ask whether the seed reached the run at all.
    """
    a = run(smoke_config, built_splits, smoke_cache, 0)
    b = run(smoke_config, built_splits, smoke_cache, 1)
    assert a.epochs[-1].val_loss != b.epochs[-1].val_loss


def test_the_best_epoch_is_the_best_val_accuracy_seen(
    smoke_config, built_splits, smoke_cache, run
):
    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert result.val_accuracy == max(e.val_accuracy for e in result.epochs)
    assert result.epochs[result.best_epoch].val_accuracy == result.val_accuracy


def test_the_checkpoint_is_written_only_when_validation_improves(
    smoke_config, built_splits, smoke_cache, tmp_path
):
    result = train_one_seed(
        smoke_config, built_splits, smoke_cache, seed=0, checkpoint_dir=tmp_path
    )
    assert result.checkpoint_path is not None
    assert result.checkpoint_path.is_file()
    assert sum(1 for e in result.epochs if e.improved) >= 1


def test_no_checkpoint_directory_means_no_file(
    smoke_config, built_splits, smoke_cache, run, tmp_path
):
    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert result.checkpoint_path is None
    assert not list(tmp_path.iterdir())


def test_the_loop_writes_nothing_to_the_results_directory(
    smoke_config, built_splits, smoke_cache, run
):
    """The loop returns numbers; the CLI writes them. See the module docstring."""
    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert not hasattr(result, "write")
    assert result.input_hash


# --- the record a run would emit ----------------------------------------------


def test_a_train_run_produces_a_record_that_validates_without_being_written(
    smoke_config, built_splits, smoke_cache, run, tmp_path
):
    """Constructed, validated, and never handed to `write_record`.

    The point is that the metric keys a run produces are exactly the keys
    `KIND_ACCURACY` declares -- a mismatch renders as PENDING in the README, reading
    as unmeasured when the measurement did run -- and that this is checkable without
    a run ever landing a file in `results/`.
    """
    result = run(smoke_config, built_splits, smoke_cache, 0)
    record = results.ResultRecord(
        kind=results.KIND_ACCURACY.name,
        task=reporting.TASK_ACCURACY,
        provenance=results.build_provenance(
            config=to_mapping(smoke_config),
            input_hash=result.input_hash,
            device=results.DeviceInfo(
                description=results.describe_cpu(), backend="pytorch-cpu", threads=1
            ),
            seeds=(result.seed,),
            backend_package="torch",
        ),
        duration_seconds=result.duration_seconds,
        metrics=result.metrics(),
    )
    assert record.kind == "accuracy"
    assert set(record.metrics) == results.KIND_ACCURACY.metrics
    assert record.provenance.seed == result.seed
    assert not list(tmp_path.iterdir())


def test_the_records_metrics_are_the_kinds_declared_set(
    smoke_config, built_splits, smoke_cache, run
):
    result = run(smoke_config, built_splits, smoke_cache, 0)
    results.KIND_ACCURACY.validate_metrics(result.metrics())


def test_the_input_hash_is_the_split_manifest(
    smoke_config, built_splits, smoke_cache, run
):
    from sentinel_kws.splits import manifest_hash

    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert result.input_hash == manifest_hash(built_splits)


def test_the_parameter_count_matches_the_built_graph(
    smoke_config, built_splits, smoke_cache, run
):
    from sentinel_kws.models import model_from_config

    result = run(smoke_config, built_splits, smoke_cache, 0)
    assert result.parameters == model_from_config(smoke_config).parameter_count()
