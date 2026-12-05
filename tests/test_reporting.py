"""Rendering tests: aggregation, PENDING, and the README tables.

Every metric value here is invented test data. None of it is a measurement and none
of it may ever be copied into the README: these numbers exist to prove that an
aggregate is computed from records rather than stored, and that an unmeasured cell
says PENDING.

The schema itself -- what a record must carry and what it refuses -- is
`test_results.py`.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sentinel_kws import reporting, results
from sentinel_kws.config import load_config
from sentinel_kws.labels import TARGET_WORDS
from sentinel_kws.reporting import PENDING, Column, Row
from sentinel_kws.results import (
    DeviceInfo,
    Provenance,
    ResultRecord,
    RuntimeVersions,
    hash_mapping,
)
from sentinel_kws.streaming import poisson_rate_interval

COMMIT = "0123456789abcdef0123456789abcdef01234567"
TIMESTAMP = "2026-09-12T14:30:00+00:00"
CONFIG = {"model": {"name": "dscnn", "width": 64}}
INPUT_HASH = "a" * 64

#: Metric payloads that satisfy each kind exactly. Invented, not measured.
KIND_METRICS: dict[str, dict] = {
    "accuracy": {"test_accuracy": 0.5, "val_accuracy": 0.5, "parameters": 1234},
    "snr-sweep": {
        "accuracy_by_snr": {"clean": 0.5, "0": 0.25},
        "unknown_false_positive_by_snr": {"clean": 0.05, "0": 0.2},
        "unknown_clips_by_snr": {"clean": 20, "0": 20},
    },
    "latency": {"p50_ms": 1.0, "p95_ms": 2.0, "p99_ms": 3.0, "windows": 100},
    "false-activation": {
        "audio_corpus": "MUSAN",
        "audio_subset": "noise",
        "audio_version": "openslr-17",
        "audio_archive_md5": "b" * 32,
        "audio_archive_sha256": "c" * 64,
        "audio_files": 3,
        "audio_seconds": 4000.0,
        "scored_seconds": 3600.0,
        "threshold": 0.85,
        "count_by_threshold": {"0.5": 5, "0.85": 2},
        "labels_by_threshold": {"0.5": {"on": 4, "go": 1}, "0.85": {"on": 2}},
    },
    "export-parity": {"max_abs_diff": 0.001, "windows": 64},
    "reproduction": {
        "reference_source": "invented_reference.json",
        "candidate_source": "invented_candidate.json",
        "test_accuracy": 0.9,
        "val_accuracy": 0.9,
        "test_accuracy_delta": 0.0,
        "val_accuracy_delta": 0.0,
    },
}

_TORCH_ONLY = RuntimeVersions(python="3.11.9", numpy="1.26.4", torch="2.4.1")
_WITH_BACKEND = RuntimeVersions(
    python="3.11.9", numpy="1.26.4", torch="2.4.1", backend_version="1.18.0"
)

#: Runtime versions sufficient for each kind's required provenance.
KIND_RUNTIME: dict[str, RuntimeVersions] = {
    "accuracy": _TORCH_ONLY,
    "snr-sweep": _TORCH_ONLY,
    "latency": _WITH_BACKEND,
    "false-activation": _WITH_BACKEND,
    "export-parity": _WITH_BACKEND,
    "reproduction": _TORCH_ONLY,
}

_TIMED_KINDS = ("latency", "false-activation")


#: The duration a false-activation rate column may not be rendered without.
SCORED = Column(header="Scored (h)", key="#scored_hours", precision=2)


def _sweeps() -> tuple:
    """The shipped SNR and threshold sweeps, the two the README tables are built from."""
    config = load_config()
    return config.eval.snr_db_sweep, config.eval.threshold_sweep


def results_poisson(count: int, seconds: float = 3600.0) -> tuple[float, float]:
    """The bound the renderer should show, from the function it calls."""
    return poisson_rate_interval(count, seconds, reporting.CONFIDENCE)


def _device(kind: str = "accuracy", **overrides) -> DeviceInfo:
    fields = {
        "description": "Intel(R) Core(TM) i7-1185G7",
        "backend": "pytorch-cpu",
        "threads": 4 if kind in _TIMED_KINDS else None,
    }
    fields.update(overrides)
    return DeviceInfo(**fields)


def _provenance(kind: str = "accuracy", **overrides) -> Provenance:
    fields = {
        "git_commit": COMMIT,
        "git_dirty": False,
        "config": CONFIG,
        "config_hash": hash_mapping(CONFIG),
        "input_hash": INPUT_HASH,
        "seeds": (0,),
        "runtime": KIND_RUNTIME[kind],
        "device": _device(kind),
        "timestamp": TIMESTAMP,
    }
    fields.update(overrides)
    return Provenance(**fields)


def _record(kind: str = "accuracy", **overrides) -> ResultRecord:
    fields = {
        "kind": kind,
        "task": kind,
        "provenance": _provenance(kind),
        "duration_seconds": 12.5,
        "metrics": dict(KIND_METRICS[kind]),
    }
    fields.update(overrides)
    return ResultRecord(**fields)


def _accuracy_at(seed: int, value: float) -> ResultRecord:
    """One per-seed accuracy record. The value is invented test data."""
    return _record(
        "accuracy",
        provenance=_provenance("accuracy", seeds=(seed,)),
        metrics={"test_accuracy": value, "val_accuracy": value, "parameters": 1234},
    )


_MUSIC = {**CONFIG, "augment": {"music_unknown_share": 0.25}}


def _music_accuracy(task: str) -> ResultRecord:
    provenance = _provenance("accuracy", config=_MUSIC, config_hash=hash_mapping(_MUSIC))
    return _record("accuracy", task=task, provenance=provenance)


def test_a_record_filed_under_another_variants_task_is_refused():
    with pytest.raises(ValueError, match="names variant '-music0.25'"):
        reporting.check_variants([_music_accuracy("accuracy")])
    with pytest.raises(ValueError, match="names variant 'baseline'"):
        reporting.check_variants([_record("accuracy", task="accuracy-music0.25")])
    reporting.check_variants([_music_accuracy("accuracy-music0.25"), _record("accuracy")])


def test_a_variant_renders_on_its_own_row_beside_the_baseline():
    tables = reporting.readme_tables([_music_accuracy("accuracy-music0.25")], *_sweeps())
    baseline, variant = tables["accuracy"].splitlines()[2:]
    assert baseline.startswith("| DS-CNN | PENDING")
    assert variant.startswith("| DS-CNN [music0.25] |")
    assert PENDING not in variant.split("|")[3]


# --- aggregation at render time -----------------------------------------------


def test_three_single_seed_records_aggregate_to_a_mean_and_an_interval():
    """The headline number is computed from the records, never read out of one."""
    values = [0.90, 0.92, 0.94]
    records = [_accuracy_at(seed, v) for seed, v in enumerate(values)]
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=3, aggregate="mean"),
        Column(
            header="95% interval", key="test_accuracy", precision=3, aggregate="interval"
        ),
        Column(header="Runs", key="@seed", aggregate="n"),
        Column(header="Seeds", key="@seed", aggregate="unique"),
    )
    rows = (Row(label="DS-CNN", task="accuracy"),)
    line = reporting.markdown_table(columns, rows, records).splitlines()[2]
    cells = [c.strip() for c in line.strip().strip("|").split("|")]

    assert cells[1] == "0.920"  # the mean of the three invented values
    low, high = (float(x) for x in cells[2].strip("[]").split(","))
    assert low < 0.920 < high
    assert cells[3] == "3"
    assert cells[4] == "0 / 1 / 2"


def test_the_interval_narrows_as_records_are_added():
    values = [0.90, 0.92, 0.94, 0.91, 0.93]
    column = Column(header="i", key="test_accuracy", precision=6, aggregate="interval")
    rows = (Row(label="DS-CNN", task="accuracy"),)

    widths = []
    for count in (2, 3, 4, 5):
        records = [_accuracy_at(s, v) for s, v in enumerate(values[:count])]
        cell = reporting.markdown_table((column,), rows, records).splitlines()[2]
        low, high = (float(x) for x in cell.split("|")[2].strip().strip("[]").split(","))
        widths.append(high - low)

    assert widths == sorted(widths, reverse=True), widths


def test_one_record_gives_a_mean_but_no_interval():
    """A single run supports no variance estimate, and must not imply one."""
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=2, aggregate="mean"),
        Column(
            header="95% interval", key="test_accuracy", precision=2, aggregate="interval"
        ),
    )
    rows = (Row(label="DS-CNN", task="accuracy"),)
    line = reporting.markdown_table(columns, rows, [_accuracy_at(0, 0.9)]).splitlines()[2]
    assert "0.90" in line
    assert PENDING in line


def test_confidence_interval_is_none_below_two_values():
    assert reporting.confidence_interval([0.9]) is None
    assert reporting.confidence_interval([]) is None
    assert reporting.confidence_interval([0.9, 0.91]) is not None


def test_confidence_interval_uses_a_t_value_not_a_normal_one():
    """At three seeds a normal quantile publishes a tighter interval than the data supports."""
    values = [0.90, 0.92, 0.94]
    low, high = reporting.confidence_interval(values)
    half = (high - low) / 2
    normal_half = 1.96 * float(np.std(values, ddof=1)) / float(np.sqrt(len(values)))
    assert half > normal_half


def test_only_the_tabulated_confidence_is_accepted():
    with pytest.raises(ValueError, match="tabulated"):
        reporting.confidence_interval([0.9, 0.91], confidence=0.99)


def test_a_disagreement_across_records_is_shown_not_hidden():
    """Two seeds reporting different parameter counts is information, not noise."""
    records = [
        _accuracy_at(0, 0.9),
        _record(
            "accuracy",
            provenance=_provenance("accuracy", seeds=(1,)),
            metrics={"test_accuracy": 0.9, "val_accuracy": 0.9, "parameters": 9999},
        ),
    ]
    columns = (Column(header="Params", key="parameters", aggregate="unique"),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    assert "1234 / 9999" in reporting.markdown_table(columns, rows, records)


def test_a_default_column_surfaces_disagreement_instead_of_averaging_it():
    """A metric's default shows every record's value, because averaging must be
    asked for.

    Two records reporting different parameter counts average to a number describing
    no run that happened, and nothing in the rendered cell would distinguish it from
    a measurement.
    """
    records = [
        _accuracy_at(0, 0.9),
        _record(
            "accuracy",
            provenance=_provenance("accuracy", seeds=(1,)),
            metrics={"test_accuracy": 0.9, "val_accuracy": 0.9, "parameters": 91234},
        ),
    ]
    rows = (Row(label="DS-CNN", task="accuracy"),)
    default = Column(header="Params", key="parameters")  # no aggregate= given
    assert default.aggregate == "each"
    assert Column(header="Commit", key="@commit").aggregate == "unique"

    cell = reporting.markdown_table((default,), rows, records).splitlines()[2]
    assert "1234 / 91234" in cell
    # 57234 is the mean of the two invented counts. It must not appear.
    assert "57234" not in cell


def test_every_seed_keeps_its_value_in_seed_order_even_when_equal():
    """Three seeds firing 19, 27, 27 once rendered `19 / 27` beside `0 / 1 / 2`.

    A dropped duplicate shifts every value after it onto the wrong seed, or reads
    as a seed with no record. Records arrive here out of seed order on purpose.
    """
    records = [_accuracy_at(s, a) for s, a in ((2, 0.8), (0, 0.9), (1, 0.8))]
    columns = (
        Column(header="Test accuracy", key="test_accuracy"),
        Column(header="Seed", key="@seed"),
    )
    rows = (Row(label="DS-CNN", task="accuracy"),)
    cells = reporting.markdown_table(columns, rows, records).splitlines()[2]
    assert cells == "| DS-CNN | 0.9 / 0.8 / 0.8 | 0 / 1 / 2 |"


def test_averaging_is_only_ever_explicit():
    """The mean of two disagreeing records is available, but only when asked for."""
    records = [
        _accuracy_at(0, 0.90),
        _accuracy_at(1, 0.92),
    ]
    rows = (Row(label="DS-CNN", task="accuracy"),)
    asked = Column(header="Acc", key="test_accuracy", precision=2, aggregate="mean")
    assert "| 0.91 |" in reporting.markdown_table((asked,), rows, records)


def test_there_is_no_decide_for_me_aggregate():
    """An `auto` aggregate existed, defaulted to averaging, and hid contradictions."""
    assert "auto" not in reporting.AGGREGATES
    with pytest.raises(ValueError, match="unknown aggregate"):
        Column(header="Oops", key="parameters", aggregate="auto")


def test_every_declared_column_states_its_aggregate():
    """A README column must not inherit a default that later changes under it."""
    declared = [
        *reporting.ACCURACY_COLUMNS,
        *reporting.LATENCY_COLUMNS,
        *reporting.FALSE_ACTIVATION_COLUMNS,
        *reporting.snr_sweep_columns(load_config().eval.snr_db_sweep),
    ]
    assert declared
    assert all(c.aggregate in reporting.AGGREGATES for c in declared)


def test_agreeing_records_render_the_value_once_under_unique():
    records = [_accuracy_at(0, 0.9), _accuracy_at(1, 0.9)]
    columns = (Column(header="Params", key="parameters", aggregate="unique"),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    assert "| DS-CNN | 1234 |" in reporting.markdown_table(columns, rows, records)


def test_two_records_for_one_seed_under_one_task_raise_rather_than_average():
    """A rerun of a seed must not be silently pooled in as a fourth seed."""
    records = [_accuracy_at(0, 0.90), _accuracy_at(0, 0.90)]
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=2),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    with pytest.raises(ValueError, match="two records for seed 0"):
        reporting.markdown_table(columns, rows, records)


def test_the_seed_collision_check_names_both_filenames():
    first = _accuracy_at(0, 0.90)
    second = _accuracy_at(0, 0.90)
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=2),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    with pytest.raises(ValueError) as excinfo:
        reporting.markdown_table(columns, rows, [first, second])
    assert first.filename in str(excinfo.value)
    assert second.filename in str(excinfo.value)


def test_a_seed_collision_in_a_different_task_does_not_raise():
    """Two tasks each seeing seed 0 once is not a collision within either one."""
    records = [_accuracy_at(0, 0.90), _record("accuracy", task="dirty")]
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=2),)
    rows = (Row(label="clean", task="accuracy"), Row(label="dirty", task="dirty"))
    reporting.markdown_table(columns, rows, records)  # must not raise


def test_unseeded_records_may_repeat_without_colliding():
    """A false-activation measurement with no seed may have several, by design."""
    records = [
        _record("false-activation", provenance=_provenance("false-activation", seeds=()))
        for _ in range(3)
    ]
    columns = (Column(header="Count", key="count_by_threshold.0.85"),)
    rows = (Row(label="Non-command audio", task="false-activation"),)
    reporting.markdown_table(columns, rows, records)  # must not raise


def test_a_derived_rate_is_computed_from_count_and_scored_duration():
    """No stored rate: a reader checks the published one against its two inputs."""
    columns = (
        Column(header="Rate", key="#rate_per_scored_hour.0.85", precision=2),
        Column(header="Scored (h)", key="#scored_hours", precision=2),
        Column(
            header="95% interval",
            key="#rate_interval.0.85",
            precision=2,
            aggregate="interval",
        ),
    )
    rows = (Row(label="Non-command audio", task="false-activation"),)
    table = reporting.markdown_table(columns, rows, [_record("false-activation")])
    line = table.splitlines()[2]
    # 2 activations in 3600 scored seconds of invented audio: 2.00 per scored hour.
    assert "| 2.00 |" in line
    assert "| 1.00 |" in line
    assert "[" in line
    # Over the 4000 s of total audio it would be 1.80, the understated rate.
    assert "1.80" not in line


def test_several_ready_made_intervals_are_all_rendered():
    """Three false-activation records must not render as the first one's interval.

    Each record carries its own Poisson bound on its own count, so there is no pooled
    interval to show -- there are three, and silently keeping the first is the failure
    the evidence rule exists to prevent, in the project's headline metric.
    """
    records = [
        _record(
            "false-activation",
            provenance=_provenance("false-activation", seeds=(seed,)),
            metrics={
                **KIND_METRICS["false-activation"],
                "count_by_threshold": {"0.85": count},
                "labels_by_threshold": {"0.85": {"on": count}},
            },
        )
        for seed, count in enumerate((2, 7, 19))
    ]
    column = Column(
        header="95% interval", key="#rate_interval.0.85", precision=2, aggregate="interval"
    )
    rows = (Row(label="Non-command audio", task="false-activation"),)
    cell = reporting.markdown_table((SCORED, column), rows, records).splitlines()[2]

    assert cell.count("[") == 3, cell
    # Each record's own bound, computed from its own count.
    for count in (2, 7, 19):
        bounds = results_poisson(count)
        assert f"[{bounds[0]:.2f}, {bounds[1]:.2f}]" in cell


def test_identical_intervals_across_records_render_once_per_seed():
    """Three seeds, three intervals, even when they agree: a collapsed cell reads as
    one seed beside a Seed cell listing three."""
    records = [
        _record(
            "false-activation", provenance=_provenance("false-activation", seeds=(seed,))
        )
        for seed in (0, 1, 2)
    ]
    column = Column(
        header="95% interval", key="#rate_interval.0.85", precision=2, aggregate="interval"
    )
    rows = (Row(label="Non-command audio", task="false-activation"),)
    cell = reporting.markdown_table((SCORED, column), rows, records).splitlines()[2]
    assert cell.count("[") == 3


def test_a_ready_made_interval_cannot_be_pooled_with_a_point_value():
    """Mixing the two shapes has no meaning, so it raises rather than picking one."""
    column = Column(header="i", key="#rate_interval.0.85", aggregate="interval")
    with pytest.raises(ValueError, match="mixes ready-made intervals"):
        reporting._combine([(1.0, 2.0), 3.0], column)


# --- PENDING behaviour --------------------------------------------------------


def test_a_task_with_no_records_renders_pending_rather_than_vanishing():
    """A row that disappears when unmeasured makes the table look complete."""
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=4),
        Column(header="Commit", key="@commit"),
    )
    rows = (
        Row(label="DS-CNN", task="accuracy"),
        Row(label="DS-CNN INT8", task="accuracy-int8"),
    )
    lines = reporting.markdown_table(columns, rows, [_accuracy_at(0, 0.9)]).splitlines()
    assert len(lines) == 4
    assert "DS-CNN INT8" in lines[3]
    assert lines[3].count(PENDING) == 2


def test_an_empty_record_set_renders_a_full_table_of_pending():
    columns = (Column(header="p50 (ms)", key="p50_ms", precision=2),)
    rows = (Row(label="PyTorch", task="latency-pytorch"),)
    assert reporting.markdown_table(columns, rows, []).splitlines()[2] == (
        f"| PyTorch | {PENDING} |"
    )


def test_an_explicit_null_metric_renders_pending_not_zero():
    """'The run did not produce this' must not read as a measurement of zero."""
    record = _record(
        "accuracy", metrics={"test_accuracy": None, "val_accuracy": 0.5, "parameters": 1}
    )
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=4),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    assert PENDING in reporting.markdown_table(columns, rows, [record])


def test_iter_pending_names_every_unmeasured_cell():
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=3),
        Column(header="Params", key="parameters"),
    )
    rows = (Row(label="DS-CNN", task="accuracy"), Row(label="INT8", task="accuracy-int8"))
    pending = set(reporting.iter_pending(columns, rows, [_accuracy_at(0, 0.9)]))
    assert pending == {("INT8", "Test accuracy"), ("INT8", "Params")}


def test_format_cell_renders_pending_for_none():
    assert reporting.format_cell(None) == PENDING
    assert reporting.format_cell(0.0, precision=2) == "0.00"
    assert reporting.format_cell(True) == "yes"


# --- columns ------------------------------------------------------------------


def test_an_unknown_provenance_column_raises_at_definition():
    with pytest.raises(ValueError, match="unknown provenance column"):
        Column(header="Oops", key="@nonexistent")


def test_an_unknown_derived_column_raises_at_definition():
    with pytest.raises(ValueError, match="unknown derived column"):
        Column(header="Oops", key="#nonexistent")


def test_an_unknown_aggregate_raises_at_definition():
    with pytest.raises(ValueError, match="unknown aggregate"):
        Column(header="Oops", key="parameters", aggregate="median")


def test_provenance_columns_are_generated_from_the_record():
    """The Source cell must name the file it came from, not a hand-typed guess."""
    record = _record("latency")
    columns = (
        Column(header="Device", key="@device"),
        Column(header="Threads", key="@threads"),
        Column(header="Runtime version", key="@backend_version"),
        Column(header="Source", key="@source"),
    )
    rows = (Row(label="PyTorch", task="latency"),)
    line = reporting.markdown_table(columns, rows, [record]).splitlines()[2]
    assert record.provenance.device.description in line
    assert "| 4 |" in line
    assert "1.18.0" in line
    assert record.filename in line


def test_rows_may_override_the_column_set():
    """A latency table and an accuracy table share a renderer, not a column list."""
    record = _accuracy_at(0, 0.9)
    shared = (Column(header="A", key="parameters"),)
    rows = (
        Row(label="default", task="accuracy"),
        Row(label="override", task="accuracy", columns=(Column(header="A", key="@seed"),)),
    )
    lines = reporting.markdown_table(shared, rows, [record]).splitlines()
    assert lines[2] == "| default | 1234 |"
    assert lines[3] == "| override | 0 |"


def test_header_and_rule_widths_match():
    columns = (Column(header="One", key="a"), Column(header="Two", key="b"))
    rows = (Row(label="r", task="t"),)
    lines = reporting.markdown_table(columns, rows, []).splitlines()
    assert lines[0].count("|") == lines[1].count("|") == lines[2].count("|")


# --- the dirty flag in a rendered cell ----------------------------------------


def test_a_dirty_tree_is_visible_in_a_rendered_commit_cell():
    """A clean SHA shown for a dirty run overstates reproducibility."""
    clean = _accuracy_at(0, 0.9)
    dirty = _record(
        "accuracy", task="dirty", provenance=_provenance(git_dirty=True, seeds=(1,))
    )
    columns = (Column(header="Commit", key="@commit"),)
    rows = (Row(label="clean", task="accuracy"), Row(label="dirty", task="dirty"))
    table = reporting.markdown_table(columns, rows, [clean, dirty])
    assert f"| clean | {COMMIT[:7]} |" in table
    assert f"| dirty | {COMMIT[:7]}-dirty |" in table


# --- the README tables --------------------------------------------------------


#: Sections that read the same with no records: the pre-registered criteria, which
#: is the point of them, and the split manifest's own count.
FIXED_SECTIONS = (
    "criteria_intervention",
    "criteria_follow_up",
    "heldout_note",
    "policy_criteria",
)


def test_readme_tables_render_all_pending_with_no_records():
    """The honest rendering of an unmeasured project, and the current one.

    If this fails because a cell is populated, a record was committed -- which is the
    only way a number is allowed to reach the README.
    """
    tables = reporting.readme_tables([], *_sweeps())
    assert set(tables) == {
        "policy_framing",
        "policy_halves",
        "policy_criteria",
        "policy_selection",
        "policy_verdict",
        "policy_latency",
        "policy_points",
        "headline",
        "headline_outcome",
        "accuracy",
        "confusion",
        "detection_note",
        "snr_sweep",
        "snr_sweep_floor",
        "latency",
        "false_activation",
        "false_activation_labels",
        "false_activation_source",
        "false_activation_heldout",
        "detection",
        "detection_val",
        "threshold_selection",
        "criteria_intervention",
        "verdict_intervention",
        "criteria_follow_up",
        "verdict_follow_up",
        "breakdown_note",
        "matched_detection",
        "outcome",
        "latency_budget",
        "scored_note",
        "vocals_note",
        "heldout_note",
        "detection_lengths",
        "accuracy_dirty_note",
        "intervention_intro",
        "selection_rule",
        "false_activation_breakdown",
        "false_activation_genre",
        "tradeoff",
        "export_parity",
        "accuracy_reproduction",
    }
    for name, table in tables.items():
        if name in FIXED_SECTIONS:
            continue
        if not table.startswith("|"):
            # A prose section, which says PENDING in words rather than in cells.
            assert PENDING in table, f"{name} does not report itself unmeasured"
            continue
        body = table.splitlines()[2:]
        assert body, f"{name} rendered no rows"
        for line in body:
            cells = [c.strip() for c in line.strip().strip("|").split("|")][1:]
            assert all(c == PENDING for c in cells), f"{name} has a non-PENDING cell"


def test_the_snr_sweep_table_has_one_column_per_configured_condition():
    """A condition added to the config must not leave a measured number homeless."""
    sweep = load_config().eval.snr_db_sweep
    columns = reporting.snr_sweep_columns(sweep)
    assert len(columns) == len(sweep)
    assert columns[0].header == "clean"
    assert columns[0].key == "accuracy_by_snr.clean"
    assert [c.header for c in columns[1:]] == [f"{s:g}" for s in sweep[1:]]


def test_the_sweep_columns_match_the_keys_the_sweep_kind_accepts():
    """A column nothing can fill, and a metric nothing renders, are the same bug twice."""
    sweep = load_config().eval.snr_db_sweep
    for metric in results.KIND_SNR_SWEEP.variable_metrics:
        conditions = {
            c.key.split(".", 1)[1] for c in reporting.snr_sweep_columns(sweep, metric)
        }
        record = _record(
            "snr-sweep",
            metrics={
                key: dict.fromkeys(conditions, 0.5)
                for key in results.KIND_SNR_SWEEP.variable_metrics
            },
        )
        assert set(record.metrics[metric]) == conditions


def test_every_false_activation_row_carries_its_scored_duration():
    """CLAUDE.md: a rate without its measurement duration is not reportable -- and
    the header says which duration, since per hour of audio and per hour of scored
    audio are different numbers."""
    for row in reporting.false_activation_rows(load_config().eval.threshold_sweep):
        keys = {c.key for c in row.columns}
        assert "#scored_hours" in keys, row.label
        headers = [c.header for c in row.columns]
        assert "Scored audio (h)" in headers
        assert "Rate (per scored h)" in headers
        assert "95% interval" in headers


def test_a_table_rendering_a_rate_without_its_duration_is_refused():
    columns = (Column(header="Rate", key="#rate_per_scored_hour.0.85", precision=2),)
    rows = (Row(label="noise", task="false-activation"),)
    with pytest.raises(ValueError, match="#scored_hours"):
        reporting.markdown_table(columns, rows, [_record("false-activation")])


def test_the_false_activation_table_has_a_row_per_subset_per_configured_threshold():
    """A threshold added to the config must not leave a measured count homeless."""
    sweep = load_config().eval.threshold_sweep
    rows = reporting.false_activation_rows(sweep)
    assert len(rows) == 6 * len(sweep)
    assert [r.label for r in rows[: len(sweep)]] == [f"speech @ {t:g}" for t in sweep]
    assert {r.task for r in rows} == {
        "false-activation-musan-speech",
        "false-activation-musan-music",
        "false-activation-musan-music-vocals",
        "false-activation-musan-music-instrumental",
        "false-activation-musan-music-unannotated",
        "false-activation-musan-noise",
    }


def test_an_unknown_subset_has_no_task():
    with pytest.raises(ValueError, match="subset"):
        reporting.false_activation_task("podcasts")


def _musan(subset: str, counts: dict, labels: dict) -> ResultRecord:
    """A per-subset false-activation record. Invented test data."""
    return _record(
        "false-activation",
        task=reporting.false_activation_task(subset),
        metrics={
            **KIND_METRICS["false-activation"],
            "audio_subset": subset,
            "count_by_threshold": counts,
            "labels_by_threshold": labels,
        },
    )


def test_a_subset_record_fills_its_own_rows_and_no_others():
    record = _musan("speech", {"0.85": 3}, {"0.85": {"go": 1, "on": 2}})
    table = reporting.markdown_table(
        reporting.FALSE_ACTIVATION_COLUMNS, reporting.false_activation_rows([0.85]), [record]
    )
    speech = next(line for line in table.splitlines() if line.startswith("| speech @ 0.85"))
    music = next(line for line in table.splitlines() if line.startswith("| music @ 0.85"))
    assert PENDING not in speech
    assert "on 2, go 1" in speech, "labels most frequent first"
    assert set(music.strip("| ").split(" | ")[1:]) == {PENDING}


def test_a_measured_zero_reads_as_none_and_an_unmeasured_threshold_as_pending():
    record = _musan("noise", {"0.5": 1, "0.85": 0}, {"0.5": {"up": 1}, "0.85": {}})
    table = reporting.markdown_table(
        reporting.FALSE_ACTIVATION_COLUMNS,
        reporting.false_activation_rows([0.5, 0.85, 0.9]),
        [record],
    )
    at = {line.split(" | ")[0].strip("| "): line for line in table.splitlines()[2:]}
    assert "| 0 |" in at["noise @ 0.85"] and "| none |" in at["noise @ 0.85"]
    assert "0.00" in at["noise @ 0.85"], "zero events is a rate of zero with a bound"
    # The record exists, so its duration renders; nothing was measured at 0.9.
    assert at["noise @ 0.9"].strip("| ").split(" | ")[1:] == ["1.00"] + [PENDING] * 4


def _word_cells(table: str, row: str) -> dict[str, str]:
    lines = table.splitlines()
    headers = lines[0].strip("| ").split(" | ")
    line = next(line for line in lines if line.startswith(f"| {row} |"))
    return dict(zip(headers, line.strip("| ").split(" | "), strict=True))


def test_every_command_word_has_a_column_and_one_that_never_fired_reads_zero():
    """A sparse record (as written before the counts were stored densely) omits
    the words that never fired; the table must still say 0 for each of them."""
    record = _musan("noise", {"0.5": 3, "0.85": 0}, {"0.5": {"up": 2, "on": 1}, "0.85": {}})
    table = reporting.markdown_table(
        reporting.FALSE_ACTIVATION_LABEL_COLUMNS,
        reporting.false_activation_label_rows([0.5, 0.85, 0.9]),
        [record],
    )
    cells = _word_cells(table, "noise @ 0.5")
    assert {w: cells[w] for w in TARGET_WORDS} == {
        w: {"up": "2", "on": "1"}.get(w, "0") for w in TARGET_WORDS
    }
    assert all(_word_cells(table, "noise @ 0.85")[w] == "0" for w in TARGET_WORDS)
    # Unmeasured threshold and unmeasured subset stay PENDING, not 0.
    assert all(_word_cells(table, "noise @ 0.9")[w] == PENDING for w in TARGET_WORDS)
    assert all(_word_cells(table, "music @ 0.5")[w] == PENDING for w in TARGET_WORDS)


def test_the_word_columns_sum_to_the_count_on_every_row():
    record = _musan(
        "speech",
        {"0.5": 7, "0.85": 3},
        {"0.5": {"on": 4, "go": 2, "left": 1}, "0.85": {"on": 2, "go": 1}},
    )
    table = reporting.markdown_table(
        reporting.FALSE_ACTIVATION_LABEL_COLUMNS,
        reporting.false_activation_label_rows([0.5, 0.85]),
        [record],
    )
    for row in ("speech @ 0.5", "speech @ 0.85"):
        cells = _word_cells(table, row)
        assert sum(int(cells[w]) for w in TARGET_WORDS) == int(cells["Count"]), row


def test_the_latency_table_names_device_threads_and_runtime_version():
    """CLAUDE.md: never a latency number without all three."""
    keys = {c.key for c in reporting.LATENCY_COLUMNS}
    assert {"@device", "@threads", "@backend_version"} <= keys


def test_the_accuracy_table_reports_an_interval_not_a_stored_std():
    aggregates = {c.aggregate for c in reporting.ACCURACY_COLUMNS}
    assert "interval" in aggregates
    assert all("_std" not in c.key for c in reporting.ACCURACY_COLUMNS)


def test_records_fill_the_row_their_task_names():
    records = [_accuracy_at(seed, 0.9 + seed / 100) for seed in (0, 1, 2)]
    tables = reporting.readme_tables(records, *_sweeps())
    assert PENDING not in tables["accuracy"].splitlines()[2]
    # Other sections stay PENDING: one measurement does not populate four tables.
    assert PENDING in tables["latency"]


def test_the_readme_carries_the_rendered_tables_verbatim():
    """The README claims its tables are rendered; this is what makes that true.

    Without it, "generated rather than typed" degrades into a comment while the
    tables drift by hand -- which is how a number with no record behind it reaches a
    README.
    """
    for parent in Path(results.__file__).resolve().parents:
        readme = parent / "README.md"
        if readme.is_file():
            break
    else:
        pytest.fail("no README.md found in the repository")

    text = readme.read_text(encoding="utf-8")
    committed = results.load_records(readme.parent / "results")
    tables = reporting.readme_tables(committed, *_sweeps())
    # Equality after splicing, not containment: a stale copy of a table left beside
    # the generated one would pass a containment check.
    assert reporting.splice_tables(text, tables) == text, (
        "README tables differ from the committed records; run `uv run sentinel report`"
    )


def _committed_readme() -> Path:
    for parent in Path(results.__file__).resolve().parents:
        if (parent / "README.md").is_file():
            return parent / "README.md"
    pytest.fail("no README.md found in the repository")


_NUMBER = re.compile(r"\d+(?:\.\d+)?")


#: Rendered sections that are prose reading the tables, not tables: each may state
#: only numbers some table renders.
PROSE_SECTIONS = (
    "headline",
    "headline_outcome",
    "detection_note",
    "breakdown_note",
    "matched_detection",
    "outcome",
    "criteria_intervention",
    "verdict_intervention",
    "criteria_follow_up",
    "verdict_follow_up",
)


def test_every_number_in_rendered_prose_appears_in_a_table():
    """Rendered prose summarises the tables; it must not say anything they do not.

    A figure computed for a sentence alone -- a mean the tables never show, a rate
    rounded differently -- is a number a reader cannot find and check.
    """
    committed = results.load_records(_committed_readme().parent / "results")
    tables = reporting.readme_tables(committed, *_sweeps())
    below = set(
        _NUMBER.findall(" ".join(t for n, t in tables.items() if n not in PROSE_SECTIONS))
    )
    for name in PROSE_SECTIONS:
        text = re.sub(r"\]\([^)]*\)", "]", tables[name])  # link targets are not claims
        missing = sorted(set(_NUMBER.findall(text)) - below)
        assert not missing, f"{name} states {missing}, which no table below renders"


#: The one digit-bearing token the opening's hand-written prose may carry: the
#: dataset's name, which is not a result.
_PROSE_EXEMPT = "Speech Commands v0.02"


def test_the_openings_hand_written_prose_carries_no_digits():
    """`report --check` guards what sits between markers, not the prose around them,
    so a number typed into the opening is exactly the unguarded number the evidence
    rule forbids. Everything before Status is rendered or digit-free."""
    text = _committed_readme().read_text(encoding="utf-8").split("## Status", 1)[0]
    for name in ("headline", "headline_outcome"):
        begin, end = reporting.section_markers(name)
        text = text.split(begin, 1)[0] + text.split(end, 1)[1]
    text = re.sub(r"\]\([^)]*\)", "]", text).replace(_PROSE_EXEMPT, "")
    typed = re.findall(r"\S*\d\S*", text)
    assert not typed, f"hand-written prose in the opening carries {typed}"


def _github_slugs(markdown: str) -> set[str]:
    """Heading anchors as GitHub generates them: lowercased, punctuation other than
    `-` and `_` dropped, spaces to hyphens, `-1`, `-2` on repeats. Fenced code is
    skipped, so a `# comment` in a shell block is not taken for a heading."""
    prose = re.sub(r"^```.*?^```", "", markdown, flags=re.M | re.S)
    slugs: set[str] = set()
    for heading in re.findall(r"^#{1,6} +(.+?) *#*$", prose, flags=re.M):
        base = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
        slug, n = base, 0
        while slug in slugs:
            n += 1
            slug = f"{base}-{n}"
        slugs.add(slug)
    return slugs


def test_every_anchor_link_in_the_readme_resolves_to_a_heading():
    """A renamed heading breaks every link to it silently: GitHub renders a dead
    anchor as an ordinary link that scrolls nowhere. Rendered sections are covered
    too, since the committed README is the rendered one."""
    readme = _committed_readme()
    text = readme.read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)\s#]*)#([^)\s]+)\)", text)
    assert links, "no anchor links found; the pattern no longer matches the README"
    for target, anchor in links:
        page = readme.parent / target if target else readme
        assert anchor in _github_slugs(page.read_text(encoding="utf-8")), (
            f"[...]({target}#{anchor}) names no heading in {page.name}"
        )


def test_the_committed_results_directory_holds_only_valid_records():
    """Whatever is in results/ must load. It is the evidence behind the README."""
    for parent in Path(results.__file__).resolve().parents:
        directory = parent / "results"
        if directory.is_dir():
            for record in results.load_records(directory):
                assert record.task
            return
    pytest.fail("no results/ directory found in the repository")


# --- the rejection-pass rate, its count and its interval ----------------------


def _sweep_record(labels, rate, clips) -> ResultRecord:
    """A sweep record over `labels`. Values are invented test data."""
    return _record(
        "snr-sweep",
        metrics={
            "accuracy_by_snr": dict.fromkeys(labels, 0.5),
            "unknown_false_positive_by_snr": dict.fromkeys(labels, rate),
            "unknown_clips_by_snr": dict.fromkeys(labels, clips),
        },
    )


def test_the_binomial_interval_narrows_as_the_denominator_grows():
    """Same proportion, more clips: the reason the rejection pass exists."""
    bounds = [reporting.binomial_interval(13 * k, 100 * k) for k in (1, 10, 100)]
    widths = [high - low for low, high in bounds]
    assert widths[0] > widths[1] > widths[2]
    for low, high in bounds:
        assert low < 0.13 < high


def test_the_binomial_interval_stays_inside_zero_and_one():
    assert reporting.binomial_interval(0, 50)[0] == 0.0
    assert reporting.binomial_interval(50, 50)[1] == 1.0


def test_a_rate_rendered_without_its_count_raises_rather_than_rendering_bare():
    sweep = [None, 5]
    rate = Row(
        label="rate",
        task="snr-sweep",
        columns=reporting.snr_sweep_columns(sweep, "unknown_false_positive_by_snr"),
    )
    with pytest.raises(ValueError, match="without its denominator"):
        reporting.markdown_table((), (rate,), [_sweep_record(["clean", "5"], 0.25, 40)])

    # Per condition: a count at clean does not license a rate at 5 dB.
    count_at_clean_only = Row(
        label="count",
        task="snr-sweep",
        columns=reporting.snr_sweep_columns([None], "unknown_clips_by_snr"),
    )
    with pytest.raises(ValueError, match="unknown_clips_by_snr.5"):
        reporting.markdown_table((), (rate, count_at_clean_only), [])


def test_a_dotted_derived_key_resolves_against_the_label_condition_label_produces():
    """-5.0 must be looked up as `-5`, and 2.5 as `2.5` rather than as `2`."""
    sweep = [None, -5.0, 2.5]
    labels = [results.condition_label(snr) for snr in sweep]
    assert labels == ["clean", "-5", "2.5"]
    record = _sweep_record(labels, 0.25, 40)
    for label in labels:
        assert reporting._value(record, f"#unknown_fp_interval.{label}") == (
            reporting.binomial_interval(10, 40)
        )
        # A plain metric key is split the same way, or a fractional SNR would be
        # looked up as `2` and render PENDING beside a run that measured it.
        assert reporting._value(record, f"unknown_false_positive_by_snr.{label}") == 0.25
    assert reporting._value(record, "unknown_false_positive_by_snr.7") is None


def test_the_count_row_surfaces_seeds_that_disagree_on_the_denominator():
    """One split, one pool: two counts is a bug to show, never a mean to take."""
    first = _sweep_record(["clean"], 0.25, 40)
    second = _record(
        "snr-sweep",
        provenance=_provenance("snr-sweep", seeds=(1,)),
        metrics={
            "accuracy_by_snr": {"clean": 0.5},
            "unknown_false_positive_by_snr": {"clean": 0.25},
            "unknown_clips_by_snr": {"clean": 44},
        },
    )
    table = reporting.readme_tables([first, second], [None], [0.85])["snr_sweep"]
    count_row = next(line for line in table.splitlines() if "clips" in line)
    assert "40 / 44" in count_row


def test_an_interval_is_refused_for_a_rate_that_is_not_a_count_over_its_denominator():
    record = _sweep_record(["clean"], 0.3, 7)
    with pytest.raises(ValueError, match="whole number"):
        reporting.readme_tables([record], [None], [0.85])


# --- the rate's interval is a spread across seeds ------------------------------


def _sweep_at(seed: int, rate: float) -> ResultRecord:
    """One seed's sweep record at the clean condition. Invented test data."""
    return _record(
        "snr-sweep",
        provenance=_provenance("snr-sweep", seeds=(seed,)),
        metrics={
            "accuracy_by_snr": {"clean": 0.9},
            "unknown_false_positive_by_snr": {"clean": rate},
            "unknown_clips_by_snr": {"clean": 400},
        },
    )


def test_the_rate_interval_is_a_student_t_interval_across_the_seeds():
    """It must describe the mean rate published beside it, not one seed's precision.

    Three per-seed binomial intervals in one cell state how precisely each run
    measured itself and say nothing about the number in the rate row.
    """
    rates = [0.10, 0.12, 0.14]
    records = [_sweep_at(seed, rate) for seed, rate in enumerate(rates)]
    table = reporting.readme_tables(records, [None], [0.85])["snr_sweep"]
    interval_row = next(line for line in table.splitlines() if "interval" in line)
    expected = reporting._format_interval(reporting.confidence_interval(rates), 4)
    assert expected in interval_row
    # One interval, not one per seed.
    assert "/" not in interval_row
    for rate in rates:
        assert reporting.format_cell(rate, 4) not in interval_row.split("|")[2]


def test_the_seeds_are_never_pooled_into_one_binomial():
    rates = [0.10, 0.12, 0.14]
    records = [_sweep_at(seed, rate) for seed, rate in enumerate(rates)]
    table = reporting.readme_tables(records, [None], [0.85])["snr_sweep"]
    interval_row = next(line for line in table.splitlines() if "interval" in line)
    pooled = reporting._format_interval(reporting.binomial_interval(48, 1200), 4)
    assert pooled not in interval_row


# --- the sampling floor, rendered rather than typed ---------------------------


def test_the_sampling_floor_note_is_derived_from_the_committed_records():
    records = [_sweep_at(seed, rate) for seed, rate in enumerate((0.10, 0.12, 0.14))]
    note = reporting.sampling_floor_note(records)
    # The widest of the three seeds' floors, which is the one the note reports.
    low, high = reporting.binomial_interval(56, 400)
    assert f"±{(high - low) / 2 * 100:.2f}" in note
    assert "400 `_unknown_` clips" in note
    # 4 points of spread against a floor width of about 6.4: the floor still wins.
    assert "4.00 points" in note
    assert "0 of 1 condition." in note


def test_the_sampling_floor_note_counts_the_conditions_seed_spread_beats():
    wide = [
        _record(
            "snr-sweep",
            provenance=_provenance("snr-sweep", seeds=(seed,)),
            metrics={
                "accuracy_by_snr": {"clean": 0.9, "0": 0.8},
                "unknown_false_positive_by_snr": {"clean": 0.10 + seed / 100, "0": rate},
                "unknown_clips_by_snr": {"clean": 400, "0": 400},
            },
        )
        for seed, rate in enumerate((0.20, 0.40, 0.60))
    ]
    assert "1 of 2 conditions" in reporting.sampling_floor_note(wide)


def test_the_sampling_floor_note_says_pending_with_no_records():
    assert PENDING in reporting.sampling_floor_note([])


@pytest.mark.parametrize(
    ("seeds", "expected"),
    [(1, "1 seed the rates"), (2, "2 seeds the rates"), (3, "3 seeds the rates")],
)
def test_the_floor_note_agrees_with_the_seed_count(seeds, expected):
    """It is a sentence in the README, not a log line: "3 seed(s)" reads unfinished."""
    records = [_sweep_at(seed, 0.10 + seed / 100) for seed in range(seeds)]
    note = reporting.sampling_floor_note(records)
    assert expected in note
    assert "seed(s)" not in note


# --- the reproduction note, rendered from both records -------------------------

COMMIT2 = "f" + COMMIT[1:]


def _reproduction_of(
    reference: ResultRecord, seed: int, timestamp: str, commit: str = COMMIT2
) -> ResultRecord:
    return _record(
        "reproduction",
        task=reporting.TASK_ACCURACY_REPRODUCTION,
        provenance=_provenance(
            "reproduction", seeds=(seed,), timestamp=timestamp, git_commit=commit
        ),
        metrics={
            "reference_source": reference.filename,
            "candidate_source": "invented_candidate.json",
            "test_accuracy": 0.9,
            "val_accuracy": 0.9,
            "test_accuracy_delta": 0.0,
            "val_accuracy_delta": 0.0,
        },
    )


def test_reproduction_note_says_pending_with_no_records():
    assert PENDING in reporting.reproduction_note([])


def test_reproduction_note_is_derived_from_both_records():
    reference = _accuracy_at(0, 0.9)  # TIMESTAMP is 2026-09-12, commit is COMMIT
    reproduction = _reproduction_of(reference, seed=0, timestamp="2026-10-03T09:00:00+00:00")

    note = reporting.reproduction_note([reference, reproduction])
    assert "seed 0" in note
    assert "2026-09-12" in note
    assert "2026-10-03" in note
    assert COMMIT[:7] in note
    assert COMMIT2[:7] in note


def test_reproduction_note_raises_if_the_reference_is_not_among_the_records():
    """A note that quoted a date it could not find would be typed, not rendered."""
    reference = _accuracy_at(0, 0.9)
    reproduction = _reproduction_of(reference, seed=0, timestamp="2026-10-03T09:00:00+00:00")
    with pytest.raises(ValueError, match="reference_source"):
        reporting.reproduction_note([reproduction])  # reference omitted


def test_reproduction_note_covers_several_reproductions():
    first_reference = _accuracy_at(0, 0.9)
    second_reference = _accuracy_at(1, 0.9)
    records = [
        first_reference,
        second_reference,
        _reproduction_of(first_reference, seed=0, timestamp="2026-10-01T00:00:00+00:00"),
        _reproduction_of(second_reference, seed=1, timestamp="2026-10-02T00:00:00+00:00"),
    ]
    note = reporting.reproduction_note(records)
    assert "seed 0" in note
    assert "seed 1" in note
    assert note.count(";") == 1


def test_two_reproductions_of_one_seed_do_not_collide():
    """Reproducing a seed on purpose, twice, is the evidence this kind records --
    not the silent-averaging failure the one-record-per-seed check exists to catch."""
    reference = _accuracy_at(0, 0.9)
    first = _reproduction_of(reference, seed=0, timestamp="2026-10-01T00:00:00+00:00")
    second = _reproduction_of(reference, seed=0, timestamp="2026-11-01T00:00:00+00:00")
    note = reporting.reproduction_note([reference, first, second])
    assert note.count("seed 0") == 2


def test_two_reproductions_of_one_seed_still_both_render():
    reference = _accuracy_at(0, 0.9)
    first = _reproduction_of(reference, seed=0, timestamp="2026-10-01T00:00:00+00:00")
    second = _reproduction_of(reference, seed=0, timestamp="2026-11-01T00:00:00+00:00")
    columns = (Column(header="Delta", key="test_accuracy_delta"),)
    rows = (Row(label="reproductions", task=reporting.TASK_ACCURACY_REPRODUCTION),)
    reporting.markdown_table(columns, rows, [reference, first, second])  # must not raise


def test_reproduction_note_appears_in_readme_tables():
    reference = _accuracy_at(0, 0.9)
    reproduction = _reproduction_of(reference, seed=0, timestamp="2026-10-03T09:00:00+00:00")
    tables = reporting.readme_tables([reference, reproduction], *_sweeps())
    assert PENDING not in tables["accuracy_reproduction"]
    assert "seed 0" in tables["accuracy_reproduction"]


def test_the_floor_note_agrees_with_the_condition_count():
    one = reporting.sampling_floor_note([_sweep_at(0, 0.1)])
    assert "of 1 condition." in one
    two = reporting.sampling_floor_note(
        [
            _record(
                "snr-sweep",
                metrics={
                    "accuracy_by_snr": {"clean": 0.9, "0": 0.8},
                    "unknown_false_positive_by_snr": {"clean": 0.1, "0": 0.2},
                    "unknown_clips_by_snr": {"clean": 400, "0": 400},
                },
            )
        ]
    )
    assert "of 2 conditions." in two


def test_genre_rows_rank_by_rate_and_never_render_a_zero_rate():
    """Invented test data. A zero count renders as `none fired`, never 0.0."""
    config = {"stream": {"threshold": 0.85}}
    record = ResultRecord(
        kind="false-activation-breakdown",
        task=reporting.breakdown_task("music-instrumental"),
        provenance=_provenance(
            "accuracy", config=config, config_hash=hash_mapping(config)
        ),
        duration_seconds=1.0,
        metrics={
            "source_record": "x.json",
            "audio_subset": "music-instrumental",
            "word": "on",
            "tracks": 2,
            "scored_seconds": 7200.0,
            "windows": 10,
            "mean_posterior": 0.2,
            "track_mean_posterior_quantiles": {"p25": 0.1, "median": 0.2, "p75": 0.3},
            "argmax_windows": 3,
            "genres": {
                "jazz": {"tracks": 1, "scored_seconds": 3600.0},
                "rock": {"tracks": 1, "scored_seconds": 3600.0},
            },
            "count_by_threshold": {"0.85": 4},
            "tracks_firing_by_threshold": {"0.85": 1},
            "tracks_for_half_by_threshold": {"0.85": 1},
            "top_tracks_by_threshold": {"0.85": [["t1", 4, 3600.0]]},
            "genre_count_by_threshold": {"0.85": {"jazz": 0, "rock": 4}},
        },
    )
    rows = reporting.genre_rows([record])
    table = reporting.markdown_table(reporting.GENRE_COLUMNS, rows, [record])
    lines = table.splitlines()[2:]
    assert lines[0].startswith("| music-instrumental / rock | 1 | 1.00 | 0.85 | 4 | 4.0 |")
    assert lines[1].endswith("| 0 | none fired |")
    assert lines[2] == f"| music-vocals / {PENDING} | " + " | ".join([PENDING] * 5) + " |"
    summary = reporting.readme_tables([record], [None], [0.85])["false_activation_breakdown"]
    assert "| music-instrumental / on | 2 | 2.00 | 10 | 0.200 |" in summary
    assert "| 30.0 | 0.85 | 4 | 2.0 | 1 | 1 |" in summary


# --- command-only isolated accuracy -------------------------------------------

#: Invented: ten clips per command word, so a per-word count is a rate in tenths.
_STREAMED = {word: 10 for word in TARGET_WORDS}
_STREAM_CONFIG = {**CONFIG, "stream": {"threshold": 0.85}}


def _stream_provenance(kind: str, seed: int) -> Provenance:
    runtime = _WITH_BACKEND if kind == "detection" else _TORCH_ONLY
    return _provenance(
        "accuracy",
        seeds=(seed,),
        config=_STREAM_CONFIG,
        config_hash=hash_mapping(_STREAM_CONFIG),
        runtime=runtime,
        device=_device("accuracy", threads=4 if kind == "detection" else None),
    )


def _matrix(right_per_word: int) -> list[list[int]]:
    """Each command word `right_per_word` of ten right, the rest called `_unknown_`;
    five `_unknown_` and five `_silence_` clips, all right."""
    from sentinel_kws.labels import LABELS, SILENCE_LABEL, UNKNOWN_LABEL

    unknown = LABELS.index(UNKNOWN_LABEL)
    rows = [[0] * len(LABELS) for _ in LABELS]
    for i, label in enumerate(LABELS):
        if label in (UNKNOWN_LABEL, SILENCE_LABEL):
            rows[i][i] = 5
        else:
            rows[i][i] = right_per_word
            rows[i][unknown] = _STREAMED[label] - right_per_word
    return rows


def _streaming_records(seed: int, right_per_word: int, hits_per_word: int, **edits):
    matrix = edits.pop("matrix", _matrix(right_per_word))
    top1 = sum(matrix[i][i] for i in range(len(matrix))) / sum(map(sum, matrix))
    clips = sum(_STREAMED.values())
    hits = hits_per_word * len(_STREAMED)
    confusion = ResultRecord(
        kind="confusion",
        task=reporting.TASK_CONFUSION,
        provenance=_stream_provenance("confusion", seed),
        duration_seconds=1.0,
        metrics={
            "split": "test",
            "condition": "clean",
            "labels": list(reporting.LABELS),
            "confusion": matrix,
        },
    )
    accuracy = ResultRecord(
        kind="accuracy",
        task=reporting.TASK_ACCURACY,
        provenance=_stream_provenance("accuracy", seed),
        duration_seconds=1.0,
        metrics={
            "test_accuracy": edits.pop("test_accuracy", top1),
            "val_accuracy": 0.5,
            "parameters": 1234,
        },
    )
    detection = ResultRecord(
        kind="detection",
        task=reporting.TASK_DETECTION,
        provenance=_stream_provenance("detection", seed),
        duration_seconds=1.0,
        metrics={
            "split": "test",
            "clips": clips,
            "clips_by_word": edits.pop("clips_by_word", _STREAMED),
            "audio_seconds": 1000.0,
            "tolerance_seconds": 2.4,
            "gap_seconds": 2.4,
            "gap_scored_seconds": 100.0,
            "threshold": 0.85,
            "hits_by_threshold": {"0.85": hits},
            "substitutions_by_threshold": {"0.85": 0},
            "misses_by_threshold": {"0.85": clips - hits},
            "fires_in_tolerance_by_threshold": {"0.85": hits},
            "gap_fires_by_threshold": {"0.85": 0},
            "hits_by_word_by_threshold": {
                "0.85": {word: hits_per_word for word in _STREAMED}
            },
        },
    )
    return [confusion, accuracy, detection]


def test_the_clause_appears_while_isolated_error_is_under_half_the_trigger_miss():
    # Isolated error 0.1 against a best-seed miss of 0.4: under half.
    records = _streaming_records(0, 9, 6) + _streaming_records(1, 9, 5)
    text = reporting.headline(records)
    assert "0.9000–0.9000 command-only accuracy on the same clips" in text
    assert reporting._LOSES_MOST in text
    assert reporting._LOSES_MOST in reporting.detection_note(records)


def test_the_clause_is_withheld_when_isolated_error_is_not_under_half():
    # Isolated error 0.3 on the worst seed against a best-seed miss of 0.4.
    records = _streaming_records(0, 9, 6) + _streaming_records(1, 7, 5)
    assert reporting._LOSES_MOST not in reporting.headline(records)
    assert "do not say which loses more" in reporting.detection_note(records)


def test_command_only_accuracy_leaves_out_the_classes_that_never_fire():
    (confusion, *_) = _streaming_records(0, 9, 6)
    assert reporting._command_clips(confusion) == 100
    assert reporting._command_accuracy(confusion) == 0.9
    assert reporting._class_recall(confusion, "_silence_") == 1.0


def test_a_confusion_record_off_its_seeds_training_accuracy_is_refused():
    records = _streaming_records(0, 9, 6, test_accuracy=0.5)
    with pytest.raises(ValueError, match="not the evaluation training recorded"):
        reporting.check_confusion(records)


def test_a_confusion_record_over_other_clips_than_detection_streamed_is_refused():
    other = {**_STREAMED, "yes": 9, "no": 11}
    records = _streaming_records(0, 9, 6, clips_by_word=other)
    with pytest.raises(ValueError, match="not be over the same clips"):
        reporting.check_confusion(records)


@pytest.mark.parametrize("dropped", [1, 2], ids=["accuracy", "detection"])
def test_a_confusion_record_with_nothing_to_check_it_against_is_refused(dropped):
    records = _streaming_records(0, 9, 6)
    del records[dropped]
    with pytest.raises(ValueError, match="renders only beside both"):
        reporting.check_confusion(records)


# --- the pre-registered criteria ----------------------------------------------


def _committed_records():
    return results.load_records(_committed_readme().parent / "results")


def test_a_baseline_that_moved_from_its_bar_refuses_to_render():
    """The file is authoritative; the message must say the records moved and must
    never invite editing the file to match them."""
    criteria = reporting.load_criteria()
    criteria["bars"]["hit_worst"] = {**criteria["bars"]["hit_worst"], "value": "0.6000"}
    with pytest.raises(reporting.CriteriaDrift) as raised:
        reporting.check_criteria(_committed_records(), criteria)
    message = str(raised.value)
    assert "is authoritative and the records have moved" in message
    assert "hit_worst: fixed at 0.6000" in message
    assert not re.search(r"(edit|regenerate|update the file|to match)", message.lower())


def test_the_criteria_render_from_the_file_not_from_records():
    criteria = reporting.load_criteria()
    criteria["bars"]["heldout_best"] = {**criteria["bars"]["heldout_best"], "value": "99.99"}
    assert "99.99 per scored hour" in reporting.criteria_intervention(criteria)
    assert "99.99 per scored hour" in reporting.criteria_follow_up(criteria)


def test_every_committed_bar_matches_the_baseline_records():
    reporting.check_criteria(_committed_records(), reporting.load_criteria())


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=_committed_readme().parent, capture_output=True, text=True
    )


@pytest.mark.parametrize("block", ["intervention", "follow_up"])
def test_each_bar_was_committed_before_the_records_it_judges(block):
    """Pre-registration as a checkable fact rather than a sentence: the commit that
    first stated the bars carries every one of them in its README, and is an ancestor
    of every record the block says it precedes."""
    criteria = reporting.load_criteria()
    entry = criteria["preregistrations"][block]
    shown = _git("show", f"{entry['commit']}:README.md")
    assert shown.returncode == 0, shown.stderr
    for name in entry["bars"]:
        assert criteria["bars"][name]["value"] in shown.stdout, (
            f"{name} = {criteria['bars'][name]['value']} is not in README.md at "
            f"{entry['commit'][:12]}"
        )
    grouped = reporting._by_task(_committed_records())
    for task in entry["precedes"]:
        assert grouped.get(task), f"no committed record for {task!r}"
        for record in grouped[task]:
            ancestry = _git(
                "merge-base", "--is-ancestor", entry["commit"], record.provenance.git_commit
            )
            assert ancestry.returncode == 0, (
                f"{record.filename} was written at {record.provenance.git_commit[:12]}, "
                f"which does not descend from the {block} criteria at {entry['commit'][:12]}"
            )


def test_a_value_on_an_at_or_below_bar_passes():
    judged = reporting._against(
        4, "x", {0: 40.9}, 2, "40.90", "", lambda v, b: v <= b, "above"
    )
    assert judged.passed


# --- the breakdown prose --------------------------------------------------------


def test_the_correction_is_withdrawn_once_the_reversal_it_rests_on_is_gone():
    """The correction's claim is a direction in the genre counts; a rerun that
    reversed it must take the claim down rather than leave it standing typed."""
    import copy
    import dataclasses

    records = list(_committed_records())
    text = reporting.breakdown_note(records)
    assert "Both readings were wrong" in text
    vocals = reporting.breakdown_task("music-vocals")
    for i, record in enumerate(records):
        if record.task == vocals:
            metrics = copy.deepcopy(dict(record.metrics))
            for counts in metrics["genre_count_by_threshold"].values():
                counts[reporting.GENRE_HIGH] = 0
            records[i] = dataclasses.replace(record, metrics=metrics)
    text = reporting.breakdown_note(records)
    assert "Both readings were wrong" not in text
    assert "the correction is withdrawn" in text
    assert "splits by genre, not by vocals" not in text


def test_the_outcome_heading_follows_the_follow_up_judgement():
    """Typed, "is not adopted" would outlast records that reached the opposite."""
    records = _committed_records()
    variants = reporting._default_variants()
    criteria = reporting.load_criteria()
    assert reporting.outcome(records, criteria, variants).startswith(
        "### Outcome: music as `_unknown_` is not adopted"
    )
    for name in ("speech_worst", "noise_worst"):
        criteria["bars"][name] = {**criteria["bars"][name], "value": "1000.00"}
    assert reporting.outcome(records, criteria, variants).startswith(
        "### Outcome: music as `_unknown_` is adopted"
    )


#: The digit-bearing passages Results prose may carry outside rendered sections,
#: each a whole paragraph, by opening. The deterministic-pass paragraph cites
#: superseded records, which the renderer never reads, and is rendered once a
#: record states the reproduction; the fix commit is named by no record.
_RESULTS_EXEMPT = ("**The pass is deterministic.**", "Fixed in 7be76ed.")


def test_results_prose_outside_rendered_sections_carries_no_digits():
    """`report --check` guards what sits between markers, so a digit typed anywhere
    else in Results is an unguarded number. Headings, code and link targets are not
    prose; the named exemptions are the only paragraphs left that carry one."""
    text = _committed_readme().read_text(encoding="utf-8")
    results_part = text.split("\n## Results\n", 1)[1].split("\n## Install\n", 1)[0]
    prose = re.sub(
        r"<!-- sentinel:report (\S+) begin -->.*?<!-- sentinel:report \1 end -->",
        "",
        results_part,
        flags=re.S,
    )
    prose = re.sub(r"^```.*?^```", "", prose, flags=re.M | re.S)
    typed = []
    for block in prose.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(_RESULTS_EXEMPT):
            continue
        for line in block.splitlines():
            if line.startswith("#"):
                continue
            line = re.sub(r"`[^`]*`", "", re.sub(r"\]\([^)]*\)", "]", line))
            typed += re.findall(r"\S*\d\S*", line)
    assert not typed, f"Results prose outside rendered sections carries {typed}"


def test_each_results_exemption_still_matches_a_paragraph():
    """An exemption whose paragraph is gone exempts nothing and should be removed."""
    text = _committed_readme().read_text(encoding="utf-8")
    for opening in _RESULTS_EXEMPT:
        assert f"\n{opening}" in text, f"exemption {opening!r} matches no paragraph"
