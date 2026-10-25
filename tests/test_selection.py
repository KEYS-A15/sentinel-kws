"""The validation threshold rule, its record, and `sentinel select-threshold`.

Every count here is invented test data.
"""

from __future__ import annotations

import dataclasses

import pytest

from sentinel_kws import reporting, results, selection
from sentinel_kws.config import intervention_config_path, load_config, to_mapping
from sentinel_kws.labels import TARGET_WORDS

CLIPS = 10
BASELINE = to_mapping(load_config())
VARIANT = to_mapping(load_config(intervention_config_path()))
SUFFIX = "-music0.25"
TASK = reporting.detection_task("val")


def _detection(hits: dict[str, int], seed: int, config=BASELINE, task=TASK, split="val",
               input_hash="a" * 64) -> results.ResultRecord:
    return results.ResultRecord(
        kind="detection",
        task=task,
        provenance=results.Provenance(
            git_commit="0" * 40,
            git_dirty=False,
            config=config,
            config_hash=results.hash_mapping(config),
            input_hash=input_hash,
            seeds=(seed,),
            runtime=results.RuntimeVersions(
                python="3.11.9", numpy="1.26.4", torch="2.4.1", backend_version="1.18.0"
            ),
            device=results.DeviceInfo(description="test-cpu", backend="onnxruntime-cpu",
                                      threads=4),
            timestamp="2026-10-25T10:00:00+00:00",
        ),
        duration_seconds=1.0,
        metrics={
            "split": split,
            "clips": CLIPS,
            "clips_by_word": {w: CLIPS if w == "yes" else 0 for w in TARGET_WORDS},
            "audio_seconds": 100.0,
            "tolerance_seconds": 2.4,
            "gap_seconds": 2.4,
            "gap_scored_seconds": 10.0,
            "threshold": 0.85,
            "hits_by_threshold": hits,
            "substitutions_by_threshold": {t: 0 for t in hits},
            "misses_by_threshold": {t: CLIPS - h for t, h in hits.items()},
            "fires_in_tolerance_by_threshold": hits,
            "gap_fires_by_threshold": {t: 0 for t in hits},
            "hits_by_word_by_threshold": {
                t: {w: h if w == "yes" else 0 for w in TARGET_WORDS} for t, h in hits.items()
            },
        },
    )


#: The variant reaches the baseline's 0.85 mean only at 0.5.
_PICKS_LOWER = ({"0.5": 9, "0.85": 6}, {"0.5": 8, "0.85": 4})
#: The variant reaches it nowhere.
_NONE_QUALIFY = ({"0.5": 9, "0.85": 9}, {"0.5": 8, "0.85": 4})


def _six(baseline: dict[str, int], variant: dict[str, int]) -> list[results.ResultRecord]:
    return [_detection(baseline, s) for s in selection.SEEDS] + [
        _detection(variant, s, config=VARIANT, task=TASK + SUFFIX) for s in selection.SEEDS
    ]


# --- the rule -----------------------------------------------------------------


def test_the_variant_takes_the_highest_threshold_at_or_above_the_baseline_mean():
    baseline = {"0.5": [9, 9, 9], "0.85": [6, 6, 6], "0.9": [5, 5, 5]}
    variant = {"0.5": [9, 9, 9], "0.85": [5, 5, 5], "0.9": [4, 4, 4]}
    assert selection.select(baseline, variant, "0.85") == "0.5"
    # Equal means qualify: "at least".
    variant["0.85"] = [7, 6, 5]
    assert selection.select(baseline, variant, "0.85") == "0.85"


def test_no_qualifying_threshold_is_an_outcome_not_an_error():
    baseline = {"0.5": [9, 9, 9], "0.85": [6, 6, 6]}
    variant = {"0.5": [6, 6, 5], "0.85": [1, 1, 1]}
    assert selection.select(baseline, variant, "0.85") is None


def test_the_rule_refuses_grids_that_differ_or_a_missing_seed():
    with pytest.raises(ValueError, match="different thresholds"):
        selection.select({"0.85": [1, 1, 1]}, {"0.9": [1, 1, 1]}, "0.85")
    with pytest.raises(ValueError, match="3-seed mean"):
        selection.select({"0.85": [1, 1]}, {"0.85": [1, 1, 1]}, "0.85")


# --- gathering the six records ------------------------------------------------


def test_gather_reads_three_seeds_per_model_and_names_every_record():
    metrics = selection.gather(_six(*_PICKS_LOWER), TASK, SUFFIX)
    assert metrics["selected_threshold"] == "0.5"
    assert metrics["reference_threshold"] == "0.85"
    assert metrics["baseline_hits_by_threshold"] == {"0.5": [9, 9, 9], "0.85": [6, 6, 6]}
    assert len(metrics["source_records"]) == 6
    results.KIND_THRESHOLD_SELECTION.validate_metrics(metrics)


def test_gather_ignores_test_split_detection_records():
    test = _detection({"0.5": 1, "0.85": 1}, 0, task=reporting.TASK_DETECTION, split="test")
    records = [*_six({"0.5": 9, "0.85": 6}, {"0.5": 8, "0.85": 4}), test]
    assert selection.gather(records, TASK, SUFFIX)["selected_threshold"] == "0.5"


@pytest.mark.parametrize(
    "spoil, message",
    [
        (lambda rs: rs[:-1], "has seeds"),
        (lambda rs: [*rs, rs[0]], "two records"),
        (lambda rs: [_detection(_PICKS_LOWER[0], 0, split="test"), *rs[1:]], "validation"),
        (lambda rs: [_detection({"0.5": 9, "0.85": 6}, 0, input_hash="b" * 64), *rs[1:]],
         "one plan"),
    ],
)
def test_gather_refuses_records_that_would_change_the_comparison(spoil, message):
    records = spoil(_six({"0.5": 9, "0.85": 6}, {"0.5": 8, "0.85": 4}))
    with pytest.raises(ValueError, match=message):
        selection.gather(records, TASK, SUFFIX)


def test_a_selection_record_its_own_counts_disagree_with_is_refused():
    metrics = selection.gather(_six(*_PICKS_LOWER), TASK, SUFFIX)
    metrics["selected_threshold"] = "0.85"
    with pytest.raises(ValueError, match="select 0.5"):
        results.KIND_THRESHOLD_SELECTION.validate_metrics(metrics)


# --- the command and the README -----------------------------------------------


def test_select_threshold_writes_a_record_the_readme_renders(tmp_path):
    torch = pytest.importorskip("torch", reason="the CLI imports the training stack")
    del torch
    from sentinel_kws import cli

    for record in _six({"0.5": 9, "0.85": 6}, {"0.5": 6, "0.85": 3}):
        results.write_record(record, tmp_path)
    args = ["select-threshold", "--config", str(intervention_config_path()),
            "--results-dir", str(tmp_path)]
    assert cli.main(args) == 0

    (record,) = [r for r in results.load_records(tmp_path)
                 if r.kind == results.KIND_THRESHOLD_SELECTION.name]
    assert record.task == reporting.TASK_THRESHOLD_SELECTION + SUFFIX
    assert record.metrics["selected_threshold"] == "0.5"
    assert record.metrics["rule"] == selection.RULE

    section = reporting.threshold_selection(results.load_records(tmp_path), ("", SUFFIX))
    assert "[music0.25] takes 0.5" in section
    assert "| [music0.25] @ 0.5 |" in section


def test_none_qualifying_renders_as_a_failure_not_as_pending(tmp_path):
    metrics = selection.gather(_six(*_NONE_QUALIFY), TASK, SUFFIX)
    assert metrics["selected_threshold"] is None
    detection = _detection({"0.5": 9, "0.85": 9}, 0, config=VARIANT)
    record = dataclasses.replace(
        detection,
        kind=results.KIND_THRESHOLD_SELECTION.name,
        task=reporting.TASK_THRESHOLD_SELECTION + SUFFIX,
        provenance=dataclasses.replace(detection.provenance, seeds=()),
        metrics=metrics,
    )
    section = reporting.threshold_selection([record], ("", SUFFIX))
    assert "so [music0.25] fails" in section
    assert "| [music0.25] | none qualifies |" in section


def test_select_threshold_refuses_the_baseline_config(tmp_path, capsys):
    pytest.importorskip("torch", reason="the CLI imports the training stack")
    from sentinel_kws import cli

    assert cli.main(["select-threshold", "--config", "configs/base.yaml",
                     "--results-dir", str(tmp_path)]) == 2
    assert "is the baseline" in capsys.readouterr().err


def test_validation_detection_has_its_own_task():
    """Filed under `detection`, a val record would collide with the test record."""
    assert reporting.detection_task("test") == reporting.TASK_DETECTION
    assert reporting.detection_task("val") == "detection-val"
