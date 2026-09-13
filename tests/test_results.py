"""The results schema is the enforcement point for the evidence rule.

Every metric value in this file is invented test data. None of it is a measurement
and none of it may ever be copied into the README: the numbers here exist to prove
that a record round-trips and that an incomplete one is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sentinel_kws import results
from sentinel_kws.config import load_config
from sentinel_kws.results import (
    NOT_APPLICABLE,
    PENDING,
    Column,
    DeviceInfo,
    Provenance,
    ResultRecord,
    Row,
    RuntimeVersions,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
TIMESTAMP = "2026-09-12T14:30:00+00:00"


@pytest.fixture(scope="module")
def config_dict():
    config = load_config()
    return {"model": {"name": config.model.name, "width": config.model.width}}


def _device(**overrides) -> DeviceInfo:
    fields = {
        "description": "Intel(R) Core(TM) i7-1185G7",
        "backend": "pytorch-cpu",
        "threads": 4,
    }
    fields.update(overrides)
    return DeviceInfo(**fields)


def _provenance(config_dict, **overrides) -> Provenance:
    fields = {
        "git_commit": COMMIT,
        "git_dirty": False,
        "config": config_dict,
        "manifest_hash": "a" * 64,
        "seeds": (0, 1, 2),
        "runtime": RuntimeVersions(python="3.11.9", numpy="1.26.4", torch="2.4.1"),
        "device": _device(),
        "timestamp": TIMESTAMP,
    }
    fields.update(overrides)
    return Provenance(**fields)


def _record(config_dict, **overrides) -> ResultRecord:
    fields = {
        "task": "accuracy",
        "provenance": _provenance(config_dict),
        "duration_seconds": 12.5,
        "metrics": {"test_accuracy": 0.5, "params": 1234},
    }
    fields.update(overrides)
    return ResultRecord(**fields)


# --- round trip ---------------------------------------------------------------


def test_a_record_round_trips_through_json(config_dict, tmp_path):
    record = _record(config_dict)
    path = results.write_record(record, tmp_path)
    assert results.load_record(path) == record


def test_round_trip_preserves_nested_metrics_and_numpy_values(config_dict, tmp_path):
    """Metrics arrive from numpy code; a np.float32 must survive as a number."""
    metrics = {
        "accuracy": {"clean": np.float32(0.5), "snr_0": np.float64(0.25)},
        "confusion": np.arange(4).reshape(2, 2),
        "seeds_used": [np.int64(0), np.int64(1)],
    }
    path = results.write_record(_record(config_dict, metrics=metrics), tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert raw["metrics"]["accuracy"]["clean"] == pytest.approx(0.5)
    assert raw["metrics"]["confusion"] == [[0, 1], [2, 3]]
    assert raw["metrics"]["seeds_used"] == [0, 1]
    assert isinstance(raw["metrics"]["accuracy"]["snr_0"], float)


def test_written_json_is_stable_and_readable(config_dict, tmp_path):
    """Sorted keys and indentation, so a results diff in review is reviewable."""
    path = results.write_record(_record(config_dict), tmp_path)
    text = Path(path).read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert '"git_commit"' in text
    assert text.index('"duration_seconds"') < text.index('"metrics"')


def test_load_records_returns_nothing_before_the_first_run(tmp_path):
    """The pre-measurement state is an empty directory, not an error."""
    assert results.load_records(tmp_path / "results") == ()


def test_load_records_sorts_by_timestamp(config_dict, tmp_path):
    early = _record(
        config_dict,
        task="early",
        provenance=_provenance(config_dict, timestamp="2026-01-01T00:00:00+00:00"),
    )
    late = _record(config_dict, task="late")
    results.write_record(late, tmp_path)
    results.write_record(early, tmp_path)
    assert [r.task for r in results.load_records(tmp_path)] == ["early", "late"]


# --- provenance is refused when incomplete ------------------------------------


@pytest.mark.parametrize("missing", results.REQUIRED_PROVENANCE_FIELDS)
def test_a_record_missing_a_provenance_field_is_refused_by_name(
    config_dict, tmp_path, missing
):
    """Named, not just refused: "invalid record" sends a reader to the wrong place."""
    payload = _record(config_dict).to_dict()
    del payload["provenance"][missing]
    path = tmp_path / "hand_edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=missing):
        results.load_record(path)


@pytest.mark.parametrize("missing", ["task", "provenance", "duration_seconds", "metrics"])
def test_a_record_missing_a_top_level_field_is_refused_by_name(
    config_dict, tmp_path, missing
):
    payload = _record(config_dict).to_dict()
    del payload[missing]
    path = tmp_path / "hand_edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        results.load_record(path)


def test_an_empty_commit_is_refused(config_dict):
    with pytest.raises(ValueError, match="git_commit"):
        _provenance(config_dict, git_commit="   ")


@pytest.mark.parametrize("placeholder", ["unknown", "HEAD", "not-a-sha", "abc"])
def test_a_placeholder_commit_is_refused(config_dict, placeholder):
    """A non-empty placeholder passes an emptiness check and tells a reader nothing."""
    with pytest.raises(ValueError, match="hex SHA"):
        _provenance(config_dict, git_commit=placeholder)


def test_an_empty_config_is_refused(config_dict):
    """A record naming a config file rather than carrying it cannot be read later."""
    with pytest.raises(ValueError, match="config"):
        _provenance(config_dict, config={})


def test_an_empty_manifest_hash_is_refused_and_names_the_escape_hatch(config_dict):
    with pytest.raises(ValueError, match="NOT_APPLICABLE"):
        _provenance(config_dict, manifest_hash="")


def test_a_measurement_with_no_manifest_must_say_so_explicitly(config_dict):
    """'Does not apply' is recorded; 'was forgotten' is refused."""
    provenance = _provenance(config_dict, manifest_hash=NOT_APPLICABLE)
    assert provenance.manifest_hash == NOT_APPLICABLE


def test_a_record_with_no_metrics_is_refused(config_dict):
    with pytest.raises(ValueError, match="no metrics"):
        _record(config_dict, metrics={})


def test_a_thread_count_is_required(config_dict):
    """CLAUDE.md: a latency number without a thread count is uninterpretable."""
    with pytest.raises(ValueError, match="threads"):
        _device(threads=0)


def test_a_backend_is_required(config_dict):
    with pytest.raises(ValueError, match="backend"):
        _device(backend="  ")


def test_a_future_schema_version_is_refused(config_dict, tmp_path):
    payload = _record(config_dict).to_dict()
    payload["schema_version"] = results.SCHEMA_VERSION + 1
    path = tmp_path / "future.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        results.load_record(path)


# --- the dirty flag -----------------------------------------------------------


def test_the_dirty_flag_is_recorded_not_rejected(config_dict, tmp_path):
    """A dirty run is legitimate; publishing one as evidence is the reader's call."""
    record = _record(config_dict, provenance=_provenance(config_dict, git_dirty=True))
    path = results.write_record(record, tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert raw["provenance"]["git_dirty"] is True
    assert results.load_record(path).provenance.git_dirty is True


def test_a_dirty_tree_is_visible_in_a_rendered_commit_cell(config_dict):
    """A clean SHA shown for a dirty run overstates reproducibility."""
    clean = _record(config_dict)
    dirty = _record(
        config_dict, task="dirty", provenance=_provenance(config_dict, git_dirty=True)
    )
    columns = (Column(header="Commit", key="@commit"),)
    rows = (Row(label="clean", task="accuracy"), Row(label="dirty", task="dirty"))
    table = results.markdown_table(columns, rows, [clean, dirty])
    assert f"| clean | {COMMIT[:7]} |" in table
    assert f"| dirty | {COMMIT[:7]}-dirty |" in table


def test_dirty_flag_must_be_a_bool(config_dict):
    """A truthy string would record every run as dirty and read as if checked."""
    with pytest.raises(ValueError, match="git_dirty"):
        _provenance(config_dict, git_dirty="no")


# --- filenames ----------------------------------------------------------------


def test_filename_is_task_backend_device_date(config_dict):
    record = _record(config_dict)
    assert record.filename == "accuracy_pytorch-cpu_intel-r-core-tm-i7-1185g7_20260912.json"


def test_filename_slugs_a_device_description_safely(config_dict):
    """A device string with spaces and parentheses must not break a checkout."""
    device = _device(description="Intel(R) Core(TM) i7 @ 3.00GHz", backend="onnxruntime-cpu")
    record = _record(config_dict, provenance=_provenance(config_dict, device=device))
    name = record.filename
    assert name == "accuracy_onnxruntime-cpu_intel-r-core-tm-i7-3-00ghz_20260912.json"
    assert not any(c in name for c in ' ()@:"\\/')


def test_filename_date_comes_from_the_record_timestamp(config_dict):
    provenance = _provenance(config_dict, timestamp="2027-01-02T03:04:05+00:00")
    assert _record(config_dict, provenance=provenance).filename.endswith("_20270102.json")


def test_the_written_path_matches_the_derived_filename(config_dict, tmp_path):
    record = _record(config_dict)
    assert results.write_record(record, tmp_path).name == record.filename


def test_a_same_day_rerun_will_not_silently_replace_its_predecessor(config_dict, tmp_path):
    """Overwriting destroys the evidence that two measurements disagreed."""
    record = _record(config_dict)
    results.write_record(record, tmp_path)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        results.write_record(record, tmp_path)
    assert results.write_record(record, tmp_path, overwrite=True).exists()


def test_write_creates_the_results_directory(config_dict, tmp_path):
    target = tmp_path / "nested" / "results"
    assert results.write_record(_record(config_dict), target).parent == target


# --- markdown rendering -------------------------------------------------------


def test_a_metric_with_no_record_renders_pending_rather_than_vanishing(config_dict):
    """A row that disappears when unmeasured makes the table look complete."""
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=4),
        Column(header="Source", key="@source"),
    )
    rows = (
        Row(label="DS-CNN", task="accuracy"),
        Row(label="DS-CNN INT8", task="accuracy-int8"),
    )
    table = results.markdown_table(columns, rows, [_record(config_dict)])
    lines = table.splitlines()

    assert len(lines) == 4  # header, rule, two rows
    assert "DS-CNN INT8" in lines[3]
    assert lines[3].count(PENDING) == 2


def test_an_empty_record_set_renders_a_full_table_of_pending(config_dict):
    columns = (Column(header="p50 (ms)", key="latency.p50_ms", precision=2),)
    rows = (Row(label="PyTorch", task="latency-pytorch"),)
    table = results.markdown_table(columns, rows, [])
    assert table.splitlines()[2] == f"| PyTorch | {PENDING} |"


def test_a_missing_nested_metric_renders_pending(config_dict):
    """A record that measured the clean condition but not an SNR row."""
    record = _record(config_dict, metrics={"accuracy": {"clean": 0.5}})
    columns = (
        Column(header="clean", key="accuracy.clean", precision=3),
        Column(header="0", key="accuracy.snr_0", precision=3),
    )
    rows = (Row(label="Accuracy", task="accuracy"),)
    table = results.markdown_table(columns, rows, [record])
    assert table.splitlines()[2] == f"| Accuracy | 0.500 | {PENDING} |"


def test_an_explicit_null_metric_renders_pending_not_zero(config_dict):
    """'The run did not produce this' must not read as a measurement of zero."""
    record = _record(config_dict, metrics={"test_accuracy": None, "params": 1})
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=4),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    assert PENDING in results.markdown_table(columns, rows, [record])


def test_provenance_columns_are_generated_from_the_record(config_dict):
    """The Source cell must name the file it came from, not a hand-typed guess."""
    record = _record(config_dict)
    columns = (
        Column(header="Device", key="@device"),
        Column(header="Threads", key="@threads"),
        Column(header="Seeds", key="@seeds"),
        Column(header="Source", key="@source"),
    )
    rows = (Row(label="PyTorch", task="accuracy"),)
    line = results.markdown_table(columns, rows, [record]).splitlines()[2]
    assert record.provenance.device.description in line
    assert "| 4 |" in line
    assert "0, 1, 2" in line
    assert record.filename in line


def test_an_unknown_provenance_column_raises_at_definition(config_dict):
    with pytest.raises(ValueError, match="unknown provenance column"):
        Column(header="Oops", key="@nonexistent")


def test_the_latest_record_for_a_task_wins(config_dict):
    old = _record(
        config_dict,
        metrics={"test_accuracy": 0.1},
        provenance=_provenance(config_dict, timestamp="2026-01-01T00:00:00+00:00"),
    )
    new = _record(config_dict, metrics={"test_accuracy": 0.2})
    columns = (Column(header="Test accuracy", key="test_accuracy", precision=1),)
    rows = (Row(label="DS-CNN", task="accuracy"),)
    table = results.markdown_table(columns, rows, [old, new])
    assert "0.2" in table
    assert "0.1" not in table


def test_rows_may_override_the_column_set(config_dict):
    """A latency table and an accuracy table share a renderer, not a column list."""
    record = _record(config_dict)
    shared = (Column(header="A", key="params"),)
    rows = (
        Row(label="default", task="accuracy"),
        Row(label="override", task="accuracy", columns=(Column(header="A", key="@threads"),)),
    )
    lines = results.markdown_table(shared, rows, [record]).splitlines()
    assert lines[2] == "| default | 1234 |"
    assert lines[3] == "| override | 4 |"


def test_header_and_rule_widths_match(config_dict):
    columns = (Column(header="One", key="a"), Column(header="Two", key="b"))
    rows = (Row(label="r", task="t"),)
    lines = results.markdown_table(columns, rows, []).splitlines()
    assert lines[0].count("|") == lines[1].count("|") == lines[2].count("|")


def test_iter_pending_names_every_unmeasured_cell(config_dict):
    columns = (
        Column(header="Test accuracy", key="test_accuracy", precision=3),
        Column(header="Params", key="params"),
    )
    rows = (Row(label="DS-CNN", task="accuracy"), Row(label="INT8", task="accuracy-int8"))
    pending = set(results.iter_pending(columns, rows, [_record(config_dict)]))
    assert pending == {("INT8", "Test accuracy"), ("INT8", "Params")}


def test_format_cell_renders_pending_for_none():
    assert results.format_cell(None) == PENDING
    assert results.format_cell(0.0, precision=2) == "0.00"
    assert results.format_cell(True) == "yes"


# --- collected provenance -----------------------------------------------------


def test_git_provenance_comes_from_the_real_checkout(config_dict):
    """The SHA is read from git, never defaulted: a placeholder is the failure mode."""
    provenance = results.build_provenance(
        config=config_dict,
        manifest_hash="b" * 64,
        seeds=[0],
        device=_device(),
    )
    assert len(provenance.git_commit) == 40
    assert isinstance(provenance.git_dirty, bool)
    assert provenance.runtime.python and provenance.runtime.numpy
    assert provenance.timestamp.endswith("+00:00")


def test_runtime_versions_read_torch_without_importing_it():
    """results.py must stay importable on device, where torch is not installed."""
    import sys

    versions = RuntimeVersions.collect()
    assert versions.python == ".".join(str(v) for v in sys.version_info[:3])
    assert versions.numpy == np.__version__
    assert versions.torch is None or isinstance(versions.torch, str)


def test_results_module_does_not_import_torch():
    """Structural: the on-device write path cannot depend on a training stack.

    Parsed rather than grepped -- the module docstring discusses torch by name, and
    a substring search on its own source finds that instead of an import.
    """
    import ast

    tree = ast.parse(Path(results.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert imported <= {
        "__future__",
        "json",
        "platform",
        "subprocess",
        "collections",
        "dataclasses",
        "datetime",
        "importlib",
        "pathlib",
        "typing",
        "numpy",
    }, f"results.py may only import numpy and the standard library, got {sorted(imported)}"


def test_a_missing_torch_is_recorded_as_an_explicit_null(config_dict, tmp_path):
    """'No torch here' and 'nobody wrote this down' must not look the same."""
    provenance = _provenance(
        config_dict, runtime=RuntimeVersions(python="3.11.9", numpy="1.26.4", torch=None)
    )
    path = results.write_record(_record(config_dict, provenance=provenance), tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert "torch" in raw["provenance"]["runtime"]
    assert raw["provenance"]["runtime"]["torch"] is None


def test_utc_timestamp_is_iso_and_utc():
    from datetime import datetime

    parsed = datetime.fromisoformat(results.utc_timestamp())
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0


# --- the committed results directory ------------------------------------------


def test_the_committed_results_directory_holds_only_valid_records():
    """Whatever is in results/ must load. It is the evidence behind the README."""
    for parent in Path(results.__file__).resolve().parents:
        directory = parent / "results"
        if directory.is_dir():
            for record in results.load_records(directory):
                assert record.task
            return
    pytest.fail("no results/ directory found in the repository")


# --- the README tables --------------------------------------------------------


def test_readme_tables_render_all_pending_with_no_records():
    """The honest rendering of an unmeasured project, and the current one.

    If this test ever fails because a cell is populated, a record was committed --
    which is the only way a number is allowed to reach the README.
    """
    config = load_config()
    tables = results.readme_tables([], config.eval.snr_db_sweep)
    assert set(tables) == {"accuracy", "snr_sweep", "latency", "false_activation"}
    for name, table in tables.items():
        body = table.splitlines()[2:]
        assert body, f"{name} rendered no rows"
        for line in body:
            cells = [c.strip() for c in line.strip().strip("|").split("|")][1:]
            assert all(c == PENDING for c in cells), f"{name} has a non-PENDING cell"


def test_the_snr_sweep_table_has_one_column_per_configured_condition():
    """A condition added to the config must not leave a measured number homeless."""
    sweep = load_config().eval.snr_db_sweep
    columns = results.snr_sweep_columns(sweep)
    assert len(columns) == len(sweep)
    assert columns[0].header == "clean"
    assert columns[0].key == "accuracy.clean"
    assert [c.header for c in columns[1:]] == [f"{s:g}" for s in sweep[1:]]


def test_the_false_activation_table_cannot_omit_its_duration():
    """CLAUDE.md: a rate without its measurement duration is not reportable."""
    headers = [c.header for c in results.FALSE_ACTIVATION_COLUMNS]
    assert "Duration (h)" in headers
    assert "95% interval" in headers


def test_the_latency_table_names_device_threads_and_runtime_version():
    """CLAUDE.md: never a latency number without all three."""
    keys = {c.key for c in results.LATENCY_COLUMNS}
    assert {"@device", "@threads", "runtime_version"} <= keys


def test_a_record_fills_the_row_its_task_names():
    """The task constants are the contract between a script and a README row."""
    record = _record(
        config_dict={"model": {"name": "dscnn"}},
        task=results.TASK_ACCURACY,
        metrics={"parameters": 1, "test_accuracy_mean": 0.5, "test_accuracy_std": 0.01},
    )
    tables = results.readme_tables([record], load_config().eval.snr_db_sweep)
    assert PENDING not in tables["accuracy"].splitlines()[2]
    # Other sections stay PENDING: one measurement does not populate four tables.
    assert PENDING in tables["latency"]


def test_the_readme_carries_the_rendered_tables_verbatim():
    """The README claims its tables are rendered; this is what makes that true.

    Without this, "generated rather than typed" degrades into a comment while the
    tables drift by hand -- which is exactly how a number with no record behind it
    reaches a README.
    """
    for parent in Path(results.__file__).resolve().parents:
        readme = parent / "README.md"
        if readme.is_file():
            break
    else:
        pytest.fail("no README.md found in the repository")

    config = load_config()
    text = readme.read_text(encoding="utf-8")
    committed = results.load_records(readme.parent / "results")
    for name, table in results.readme_tables(committed, config.eval.snr_db_sweep).items():
        assert table in text, f"README does not carry the rendered {name} table"
