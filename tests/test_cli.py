"""CLI tests: the wiring, and the records the two measuring commands write.

Records are written to `tmp_path`, never to `results/`. A test that drops a file in
the repository's evidence directory is a test that manufactures evidence, which is
exactly the failure `CLAUDE.md` is about -- and these runs are two epochs of an
untrained model on a synthetic tree, so their numbers describe nothing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="the CLI's measuring commands need torch")

from sentinel_kws import cli, detail, reporting, results  # noqa: E402
from sentinel_kws.labels import TARGET_WORDS  # noqa: E402


def test_no_arguments_prints_help_and_succeeds(capsys):
    assert cli.main([]) == 0
    assert "SentinelKWS" in capsys.readouterr().out


def test_the_three_subcommands_are_wired():
    parser = cli.build_parser()
    for argv in (
        ["data", "cache"],
        ["train"],
        ["eval", "--checkpoint", "x.pt"],
    ):
        assert getattr(parser.parse_args(argv), "handler", None) is not None


def test_train_takes_one_seed_per_invocation():
    """`train.seeds` lists the runs to make; it is not a loop inside one process."""
    args = cli.build_parser().parse_args(["train", "--seed", "2"])
    assert args.seed == 2
    assert cli.build_parser().parse_args(["train"]).seed is None


def test_eval_requires_a_checkpoint():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["eval"])


def test_the_device_is_not_auto_detected():
    """CLAUDE.md: a GPU is not assumed faster at this batch size, and a run that
    silently moved to one would write a record naming a device nobody chose."""
    assert cli.build_parser().parse_args(["train"]).device == "cpu"


# --- end to end ---------------------------------------------------------------


def test_data_cache_builds_a_cache_and_prints_a_short_index(
    smoke_config_path, tmp_path, capsys
):
    assert (
        cli.main(
            ["data", "cache", "--config", str(smoke_config_path), "--cache-dir", str(tmp_path)]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert (tmp_path / "index.json").is_file()
    # The repr fix: counts and hashes, never the key list.
    assert "CacheIndex(version=" in out
    assert "clips=" in out
    assert ".wav" not in out.rsplit("CacheIndex", 1)[-1]


@pytest.fixture(scope="module")
def trained(smoke_config_path, smoke_cache_dir, tmp_path_factory):
    """One `sentinel train` invocation, its outputs kept for the tests below."""
    workspace = tmp_path_factory.mktemp("cli_train")
    code = cli.main(
        [
            "train",
            "--config",
            str(smoke_config_path),
            "--cache-dir",
            str(smoke_cache_dir),
            "--seed",
            "0",
            "--checkpoint-dir",
            str(workspace / "checkpoints"),
            "--results-dir",
            str(workspace / "results"),
        ]
    )
    return code, workspace


def test_train_writes_one_accuracy_record_for_its_seed(trained):
    code, workspace = trained
    assert code == 0
    written = list((workspace / "results").glob("*.json"))
    assert len(written) == 1

    record = results.load_record(written[0])
    assert record.kind == results.KIND_ACCURACY.name
    assert record.task == reporting.TASK_ACCURACY
    assert record.provenance.seeds == (0,)
    assert set(record.metrics) == results.KIND_ACCURACY.metrics


def test_the_record_carries_provenance_that_can_be_checked(trained):
    _, workspace = trained
    record = results.load_record(next((workspace / "results").glob("*.json")))
    assert len(record.provenance.git_commit) >= 7
    assert record.provenance.config_hash == results.hash_mapping(record.provenance.config)
    assert record.provenance.runtime.torch == torch.__version__
    assert record.provenance.device.description
    assert record.provenance.device.threads >= 1


def test_the_records_filename_names_the_seed_so_a_sweep_does_not_collide(trained):
    _, workspace = trained
    assert "seed0" in next((workspace / "results").glob("*.json")).name


def test_train_writes_a_self_describing_checkpoint(trained):
    from sentinel_kws.train.checkpoint import load_checkpoint

    _, workspace = trained
    checkpoints = list((workspace / "checkpoints").glob("*.pt"))
    assert len(checkpoints) == 1
    assert load_checkpoint(checkpoints[0]).seed == 0


def test_a_second_run_refuses_to_overwrite_the_first(trained):
    """Two measurements that disagree are information; silently replacing one
    destroys it. Exercised on the record the CLI wrote rather than by training a
    second time: it is `write_record` that refuses, and retraining to reach it would
    double the runtime of this file to test the same line.
    """
    _, workspace = trained
    directory = workspace / "results"
    record = results.load_record(next(directory.glob("*.json")))
    with pytest.raises(FileExistsError):
        results.write_record(record, directory)
    assert results.write_record(record, directory, overwrite=True).is_file()


def test_eval_writes_one_snr_sweep_record(trained, smoke_config_path, smoke_cache_dir):
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    out = workspace / "eval-results"
    assert (
        cli.main(
            [
                "eval",
                "--config",
                str(smoke_config_path),
                "--cache-dir",
                str(smoke_cache_dir),
                "--checkpoint",
                str(checkpoint),
                "--results-dir",
                str(out),
            ]
        )
        == 0
    )
    written = list(out.glob("*.json"))
    assert len(written) == 1

    record = results.load_record(written[0])
    assert record.kind == results.KIND_SNR_SWEEP.name
    assert record.task == reporting.TASK_SNR_SWEEP
    assert record.provenance.seeds == (0,)


def test_the_sweep_record_has_one_entry_per_configured_condition(
    trained, smoke_config, smoke_config_path, smoke_cache_dir
):
    from sentinel_kws.train.evaluate import condition_label

    _, workspace = trained
    record = results.load_record(next((workspace / "eval-results").glob("*.json")))
    expected = {condition_label(snr) for snr in smoke_config.eval.snr_db_sweep}
    assert set(record.metrics["accuracy_by_snr"]) == expected
    assert set(record.metrics["unknown_false_positive_by_snr"]) == expected
    assert set(record.metrics["unknown_clips_by_snr"]) == expected


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")][1:]


def test_the_sweep_record_renders_into_the_readme_table(trained, smoke_config):
    """The rendered rows must not say PENDING for a condition that was measured.

    The interval row is the exception, and not an omission: one seed gives no
    estimate of the spread across seeds, exactly as in the accuracy table.
    """
    _, workspace = trained
    record = results.load_record(next((workspace / "eval-results").glob("*.json")))
    rendered = reporting.readme_tables(
        [record], smoke_config.eval.snr_db_sweep, smoke_config.eval.threshold_sweep
    )["snr_sweep"]
    interval_row = next(line for line in rendered.splitlines() if "interval" in line)
    assert set(_cells(interval_row)) == {reporting.PENDING}
    table = "\n".join(line for line in rendered.splitlines() if line != interval_row)
    assert reporting.PENDING not in table


def test_confusion_reproduces_the_accuracy_training_recorded(
    trained, smoke_config_path, smoke_cache_dir
):
    """The cross-check `reporting` enforces, at its source: `sentinel confusion`
    evaluates the plan `sentinel train` scored test on, so its trace over its sum is
    that record's `test_accuracy` exactly, not approximately."""
    _, workspace = trained
    out = workspace / "confusion-results"
    code = cli.main(
        [
            "confusion",
            "--config",
            str(smoke_config_path),
            "--cache-dir",
            str(smoke_cache_dir),
            "--checkpoint",
            str(next((workspace / "checkpoints").glob("*.pt"))),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 0
    (written,) = out.glob("*.json")
    record = results.load_record(written)
    assert record.kind == results.KIND_CONFUSION.name
    assert record.task == reporting.TASK_CONFUSION
    assert record.provenance.seeds == (0,)

    accuracy = results.load_record(next((workspace / "results").glob("*.json")))
    matrix = record.metrics["confusion"]
    trace = sum(matrix[i][i] for i in range(len(matrix)))
    assert trace / sum(map(sum, matrix)) == accuracy.metrics["test_accuracy"]


def test_eval_refuses_a_checkpoint_trained_under_a_different_model(
    trained, smoke_config, smoke_cache_dir, tmp_path
):
    """A silent mismatch would report numbers for a model that was never trained."""
    import dataclasses

    import yaml

    from sentinel_kws.config import to_mapping

    _, workspace = trained
    widened = dataclasses.replace(
        smoke_config, model=dataclasses.replace(smoke_config.model, width=16)
    )
    drifted = tmp_path / "drifted.yaml"
    drifted.write_text(yaml.safe_dump(to_mapping(widened)), encoding="utf-8")

    code = cli.main(
        [
            "eval",
            "--config",
            str(drifted),
            "--cache-dir",
            str(smoke_cache_dir),
            "--checkpoint",
            str(next((workspace / "checkpoints").glob("*.pt"))),
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )
    assert code == 2
    assert not (tmp_path / "results").exists()


def test_the_written_json_is_readable_without_this_package(trained):
    """A results file is evidence, and evidence a reader needs the code to open is
    not much of a record."""
    _, workspace = trained
    payload = json.loads(
        next((workspace / "results").glob("*.json")).read_text(encoding="utf-8")
    )
    assert payload["kind"] == "accuracy"
    assert payload["provenance"]["config"]["model"]["name"] == "dscnn"


def test_export_and_latency_are_wired():
    parser = cli.build_parser()
    for argv in (
        ["export", "--checkpoint", "x.pt", "--output", "x.onnx"],
        ["latency", "--checkpoint", "x.pt", "--threads", "1"],
    ):
        assert getattr(parser.parse_args(argv), "handler", None) is not None


def test_latency_requires_threads():
    """CLAUDE.md: a latency number without its thread count is uninterpretable."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["latency", "--checkpoint", "x.pt"])


# --- sentinel export -----------------------------------------------------------


@pytest.fixture
def exported(trained, tmp_path):
    """One `sentinel export` invocation over the CLI-trained smoke checkpoint."""
    pytest.importorskip("onnx", reason="export needs the onnx extra installed")
    pytest.importorskip("onnxruntime", reason="export needs the onnx extra installed")

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    output = tmp_path / "model.onnx"
    results_dir = tmp_path / "export-results"
    code = cli.main(
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--results-dir",
            str(results_dir),
        ]
    )
    return code, output, results_dir


def test_export_writes_a_loadable_onnx_file_and_one_parity_record(exported):
    code, output, results_dir = exported
    assert code == 0
    assert output.is_file()

    written = list(results_dir.glob("*.json"))
    assert len(written) == 1
    record = results.load_record(written[0])
    assert record.kind == results.KIND_EXPORT_PARITY.name
    assert record.task == reporting.TASK_EXPORT_PARITY
    assert set(record.metrics) == results.KIND_EXPORT_PARITY.metrics
    assert record.metrics["max_abs_diff"] >= 0.0


def test_export_stops_and_writes_nothing_on_a_parity_failure(trained, tmp_path):
    """A failing export is a finding: the CLI reports it and refuses to write a
    record claiming the export was checked and passed."""
    pytest.importorskip("onnx", reason="export needs the onnx extra installed")
    pytest.importorskip("onnxruntime", reason="export needs the onnx extra installed")

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "results"
    code = cli.main(
        [
            "export",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(tmp_path / "model.onnx"),
            "--results-dir",
            str(results_dir),
            "--tolerance",
            "0.0",  # float32 cross-runtime agreement is never exactly bit-identical
        ]
    )
    assert code == 1
    assert not results_dir.exists()


# --- sentinel latency -----------------------------------------------------------


def test_latency_writes_a_pytorch_record(trained, tmp_path):
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "results"
    code = cli.main(
        [
            "latency",
            "--checkpoint",
            str(checkpoint),
            "--runtime",
            "pytorch",
            "--threads",
            "1",
            "--seconds",
            "2",
            "--results-dir",
            str(results_dir),
        ]
    )
    assert code == 0

    written = list(results_dir.glob("*.json"))
    assert len(written) == 1
    record = results.load_record(written[0])
    assert record.kind == results.KIND_LATENCY.name
    assert record.task == reporting.TASK_LATENCY_PYTORCH
    assert set(record.metrics) == results.KIND_LATENCY.metrics
    assert record.provenance.device.threads == 1
    assert record.provenance.runtime.backend_version == torch.__version__


def test_latency_writes_an_onnxruntime_record(trained, exported, tmp_path):
    code, onnx_path, _ = exported
    assert code == 0

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "onnx-latency-results"
    code = cli.main(
        [
            "latency",
            "--checkpoint",
            str(checkpoint),
            "--runtime",
            "onnxruntime",
            "--onnx",
            str(onnx_path),
            "--threads",
            "1",
            "--seconds",
            "2",
            "--results-dir",
            str(results_dir),
        ]
    )
    assert code == 0

    written = list(results_dir.glob("*.json"))
    assert len(written) == 1
    record = results.load_record(written[0])
    assert record.kind == results.KIND_LATENCY.name
    assert record.task == reporting.TASK_LATENCY_ONNX
    assert record.provenance.device.threads == 1


def test_latency_requires_onnx_path_for_the_onnxruntime_runtime(trained, tmp_path):
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    code = cli.main(
        [
            "latency",
            "--checkpoint",
            str(checkpoint),
            "--runtime",
            "onnxruntime",
            "--threads",
            "1",
            "--results-dir",
            str(tmp_path / "results"),
        ]
    )
    assert code == 2


def test_reproduce_is_wired():
    args = cli.build_parser().parse_args(
        ["reproduce", "--reference", "a.json", "--candidate", "b.json"]
    )
    assert args.handler is not None


_REPRODUCE_COMMIT = "0123456789abcdef0123456789abcdef01234567"
_REPRODUCE_CONFIG = {"model": {"name": "dscnn", "width": 64}}


def _accuracy_record(
    seed: int,
    test_accuracy: float,
    val_accuracy: float,
    timestamp: str,
    config: dict | None = None,
    commit: str = _REPRODUCE_COMMIT,
) -> results.ResultRecord:
    """A minimal, invented accuracy record for `sentinel reproduce` tests."""
    config = _REPRODUCE_CONFIG if config is None else config
    return results.ResultRecord(
        kind=results.KIND_ACCURACY.name,
        task=reporting.TASK_ACCURACY,
        provenance=results.Provenance(
            git_commit=commit,
            git_dirty=False,
            config=config,
            config_hash=results.hash_mapping(config),
            input_hash="a" * 64,
            seeds=(seed,),
            runtime=results.RuntimeVersions(python="3.11.9", numpy="1.26.4", torch="2.4.1"),
            device=results.DeviceInfo(description="test-cpu", backend="pytorch-cpu"),
            timestamp=timestamp,
        ),
        duration_seconds=1.0,
        metrics={
            "test_accuracy": test_accuracy,
            "val_accuracy": val_accuracy,
            "parameters": 1234,
        },
    )


def _reproduction_record(timestamp: str) -> results.ResultRecord:
    return results.ResultRecord(
        kind=results.KIND_REPRODUCTION.name,
        task=reporting.TASK_ACCURACY_REPRODUCTION,
        provenance=results.Provenance(
            git_commit=_REPRODUCE_COMMIT,
            git_dirty=False,
            config=_REPRODUCE_CONFIG,
            config_hash=results.hash_mapping(_REPRODUCE_CONFIG),
            input_hash="a" * 64,
            seeds=(0,),
            runtime=results.RuntimeVersions(python="3.11.9", numpy="1.26.4"),
            device=results.DeviceInfo(description="test-cpu", backend="comparison"),
            timestamp=timestamp,
        ),
        duration_seconds=0.0,
        metrics={
            "reference_source": "x",
            "candidate_source": "y",
            "test_accuracy": 0.9,
            "val_accuracy": 0.9,
            "test_accuracy_delta": 0.0,
            "val_accuracy_delta": 0.0,
        },
    )


def test_reproduce_writes_a_reproduction_record_on_exact_agreement(tmp_path):
    reference = _accuracy_record(
        0, 0.9439363817097416, 0.9420258149201488, "2026-09-13T10:00:00+00:00"
    )
    candidate = _accuracy_record(
        0,
        0.9439363817097416,
        0.9420258149201488,
        "2026-10-03T10:00:00+00:00",
        commit="f" + _REPRODUCE_COMMIT[1:],
    )
    originals = tmp_path / "originals"
    ref_path = results.write_record(reference, originals)
    cand_path = results.write_record(candidate, originals)

    out = tmp_path / "results"
    code = cli.main(
        [
            "reproduce",
            "--reference",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 0

    written = list(out.glob("*.json"))
    assert len(written) == 1
    record = results.load_record(written[0])
    assert record.kind == results.KIND_REPRODUCTION.name
    assert record.task == reporting.TASK_ACCURACY_REPRODUCTION
    assert record.metrics == {
        "reference_source": reference.filename,
        "candidate_source": candidate.filename,
        "test_accuracy": 0.9439363817097416,
        "val_accuracy": 0.9420258149201488,
        "test_accuracy_delta": 0.0,
        "val_accuracy_delta": 0.0,
    }
    assert record.provenance.seeds == (0,)
    # The candidate's own provenance, not a fresh one for today: the record
    # reports on the candidate run, so it carries that run's commit and date.
    assert record.provenance.git_commit == candidate.provenance.git_commit
    assert record.provenance.timestamp == candidate.provenance.timestamp


def test_reproduce_refuses_a_nonzero_delta_and_writes_nothing(tmp_path):
    """A rerun that drifts is a determinism finding, not something to average past."""
    reference = _accuracy_record(0, 0.9439, 0.9420, "2026-09-13T10:00:00+00:00")
    candidate = _accuracy_record(0, 0.9440, 0.9420, "2026-10-03T10:00:00+00:00")
    originals = tmp_path / "originals"
    ref_path = results.write_record(reference, originals)
    cand_path = results.write_record(candidate, originals)

    out = tmp_path / "results"
    code = cli.main(
        [
            "reproduce",
            "--reference",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 1
    assert not out.exists()


def test_reproduce_refuses_two_different_seeds(tmp_path):
    reference = _accuracy_record(0, 0.9439, 0.9420, "2026-09-13T10:00:00+00:00")
    candidate = _accuracy_record(1, 0.9439, 0.9420, "2026-10-03T10:00:00+00:00")
    originals = tmp_path / "originals"
    ref_path = results.write_record(reference, originals)
    cand_path = results.write_record(candidate, originals)

    out = tmp_path / "results"
    code = cli.main(
        [
            "reproduce",
            "--reference",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 2
    assert not out.exists()


def test_reproduce_refuses_two_different_configs(tmp_path):
    reference = _accuracy_record(0, 0.9439, 0.9420, "2026-09-13T10:00:00+00:00")
    candidate = _accuracy_record(
        0,
        0.9439,
        0.9420,
        "2026-10-03T10:00:00+00:00",
        config={"model": {"name": "dscnn", "width": 128}},
    )
    originals = tmp_path / "originals"
    ref_path = results.write_record(reference, originals)
    cand_path = results.write_record(candidate, originals)

    out = tmp_path / "results"
    code = cli.main(
        [
            "reproduce",
            "--reference",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 2
    assert not out.exists()


def test_reproduce_refuses_a_candidate_that_is_not_an_accuracy_record(tmp_path):
    reference = _accuracy_record(0, 0.9439, 0.9420, "2026-09-13T10:00:00+00:00")
    candidate = _reproduction_record("2026-10-03T10:00:00+00:00")
    originals = tmp_path / "originals"
    ref_path = results.write_record(reference, originals)
    cand_path = results.write_record(candidate, originals)

    out = tmp_path / "results"
    code = cli.main(
        [
            "reproduce",
            "--reference",
            str(ref_path),
            "--candidate",
            str(cand_path),
            "--results-dir",
            str(out),
        ]
    )
    assert code == 2
    assert not out.exists()


def test_data_cache_verify_warns_on_an_unbound_cache_and_passes(
    smoke_config_path, smoke_cache_dir, capsys
):
    """A cache built with no archive present cannot say where its clips came from.

    That is reported, not glossed -- but as a warning with exit 0, because it is an
    honest state, not a disagreement. Only a digest that disagrees exits 1.
    """
    capsys.readouterr()
    code = cli.main(
        [
            "data",
            "cache",
            "--config",
            str(smoke_config_path),
            "--cache-dir",
            str(smoke_cache_dir),
            "--verify",
        ]
    )
    assert code == 0
    assert "warning: " in (err := capsys.readouterr().err)
    assert "does not record which archive" in err


# --- sentinel false-activation ------------------------------------------------------


@pytest.fixture
def musan_archive(tmp_path, monkeypatch):
    """A miniature MUSAN, with the published identity pointed at it for this test."""
    import hashlib

    from helpers import build_musan_tarball
    from sentinel_kws.data import musan

    archive = build_musan_tarball(tmp_path)
    payload = archive.read_bytes()
    monkeypatch.setattr(musan, "PUBLISHED_MD5", hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(musan, "ARCHIVE_BYTES", len(payload))
    return archive


def _false_activation_args(checkpoint, config, archive, results_dir, *extra):
    return [
        "false-activation",
        "--checkpoint", str(checkpoint),
        "--config", str(config),
        "--archive", str(archive),
        "--runtime", "pytorch",
        "--threads", "1",
        "--results-dir", str(results_dir),
        *extra,
    ]


def test_false_activation_writes_one_record_per_subset(
    trained, smoke_config_path, smoke_config, musan_archive, tmp_path
):
    import hashlib

    from sentinel_kws import streaming
    from sentinel_kws.data import musan
    from sentinel_kws.replay import stream_config_from

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "fa-results"
    code = cli.main(
        _false_activation_args(checkpoint, smoke_config_path, musan_archive, results_dir)
    )
    assert code == 0

    records = {r.task: r for r in results.load_records(results_dir)}
    assert sorted(records) == sorted(
        reporting.false_activation_task(s) for s in musan.RECORDED_SUBSETS
    )
    payload = musan_archive.read_bytes()
    stream = stream_config_from(smoke_config)
    expected_labels = {results.threshold_label(t) for t in smoke_config.eval.threshold_sweep}
    for record in records.values():
        metrics = record.metrics
        assert metrics["audio_archive_md5"] == hashlib.md5(payload).hexdigest()
        assert metrics["audio_archive_sha256"] == hashlib.sha256(payload).hexdigest()
        files = 3 if metrics["audio_subset"] == "music" else 1
        assert metrics["audio_files"] == files
        assert metrics["audio_seconds"] == pytest.approx(3.0 * files)
        assert metrics["scored_seconds"] == pytest.approx(
            files * streaming.scored_seconds(3 * smoke_config.data.sample_rate, stream)
        )
        assert set(metrics["count_by_threshold"]) == expected_labels
        # Every word at every threshold, zeros included, summing to the count.
        for threshold, count in metrics["count_by_threshold"].items():
            by_word = metrics["labels_by_threshold"][threshold]
            assert set(by_word) == set(TARGET_WORDS)
            assert sum(by_word.values()) == count
        assert record.provenance.device.threads == 1

    # The three groups partition the music record, word by word.
    music = records[reporting.false_activation_task("music")].metrics
    groups = [
        records[reporting.false_activation_task(f"music-{g}")].metrics
        for g in musan.MUSIC_GROUPS
    ]
    for threshold, by_word in music["labels_by_threshold"].items():
        for word, count in by_word.items():
            assert sum(g["labels_by_threshold"][threshold][word] for g in groups) == count

    # One detail file, bound into every record, agreeing with every record.
    assert len({r.detail for r in records.values()}) == 1
    reference = next(iter(records.values())).detail
    assert reference is not None
    assert detail.problems(results_dir) == ()
    _, rows = detail.decode((results_dir / reference.path).read_bytes())
    assert len(rows) == sum(records[reporting.false_activation_task(s)].metrics[
        "audio_files"] for s in musan.SUBSETS)
    by_name = {Path(r["name"]).stem: r for r in rows}
    assert (by_name["music-fma-0000"]["group"], by_name["music-fma-0000"]["genres"]) == (
        "vocals",
        "pop",
    )
    assert by_name["music-fma-0002"]["group"] == "unannotated"
    assert by_name["music-fma-0002"]["genres"] is None
    for row in rows:
        assert sum(row["argmax_counts"]) == row["windows"] > 0
        assert sum(row["mean_posterior"]) == pytest.approx(1.0)
        if row["subset"] != "music":
            assert row["group"] is None


def test_false_activation_writes_nothing_on_an_md5_mismatch(
    trained, smoke_config_path, musan_archive, tmp_path, monkeypatch
):
    from sentinel_kws.data import musan

    monkeypatch.setattr(musan, "PUBLISHED_MD5", "0" * 32)
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "fa-results"
    with pytest.raises(ValueError, match="not the archive OpenSLR distributes"):
        cli.main(
            _false_activation_args(checkpoint, smoke_config_path, musan_archive, results_dir)
        )
    assert not results_dir.exists() or not list(results_dir.iterdir())


def test_false_activation_refuses_to_replace_any_record_without_overwrite(
    trained, smoke_config_path, musan_archive, tmp_path
):
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "fa-results"
    args = _false_activation_args(checkpoint, smoke_config_path, musan_archive, results_dir)
    assert cli.main(args) == 0
    before = {p: p.read_bytes() for p in results_dir.rglob("*") if p.is_file()}
    assert any(p.name.endswith(results.DETAIL_SUFFIX) for p in before)

    assert cli.main(args) == 1
    assert {p: p.read_bytes() for p in results_dir.rglob("*") if p.is_file()} == before


def test_false_activation_requires_threads():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["false-activation", "--checkpoint", "x.pt"])


# --- sentinel data musan-split and sentinel heldout ---------------------------


#: Eight annotated music tracks over eight artists, four of them western art and one
#: with vocals, and one unannotated: the miniature split holds one artist out of each
#: stratum. Names no two of which the near-duplicate check would confuse.
_SPLIT_MEMBERS = {
    "musan/speech/librivox/speech-librivox-0000.wav": ("speech", 1),
    "musan/noise/free-sound/noise-free-sound-0000.wav": ("noise", 3),
    **{f"musan/music/fma/music-fma-{i:04d}.wav": ("music", 10 + i) for i in range(9)},
}
_SPLIT_ARTISTS = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel")
_SPLIT_ANNOTATIONS = {
    "musan/music/fma/ANNOTATIONS": "".join(
        f"music-fma-{i:04d} {'westernart' if i < 4 else 'pop'} {'Y' if i == 7 else 'N'} "
        f"{artist}\n"
        for i, artist in enumerate(_SPLIT_ARTISTS)
    )
}


@pytest.fixture
def split_run(trained, smoke_config_path, tmp_path, monkeypatch):
    """A false-activation run over a miniature MUSAN, and its split manifest."""
    import hashlib

    from helpers import build_musan_tarball
    from sentinel_kws.data import musan

    archive = build_musan_tarball(
        tmp_path, _SPLIT_MEMBERS, seconds=3.0, annotations=_SPLIT_ANNOTATIONS
    )
    payload = archive.read_bytes()
    monkeypatch.setattr(musan, "PUBLISHED_MD5", hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(musan, "ARCHIVE_BYTES", len(payload))
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "fa-results"
    assert cli.main(
        _false_activation_args(checkpoint, smoke_config_path, archive, results_dir)
    ) == 0
    manifest = tmp_path / "split.json"
    assert cli.main(
        [
            "data", "musan-split",
            "--config", str(smoke_config_path),
            "--archive", str(archive),
            "--output", str(manifest),
        ]
    ) == 0
    music = next(results_dir.glob("false-activation-musan-music_*.json"))
    return music, manifest, results_dir


def _heldout_records(results_dir):
    return [r for r in results.load_records(results_dir) if r.task == reporting.heldout_task()]


def test_heldout_sums_the_held_out_tracks_of_the_music_run(split_run):
    from sentinel_kws.data import music_split

    music, manifest_path, results_dir = split_run
    manifest = music_split.load(manifest_path)
    held = sorted(music_split.members(manifest, music_split.HELDOUT))
    assert len(held) == 2
    code = cli.main(
        ["heldout", "--record", str(music), "--split", str(manifest_path),
         "--results-dir", str(results_dir)]
    )
    assert code == 0

    (record,) = _heldout_records(results_dir)
    assert record.kind == results.KIND_FALSE_ACTIVATION_DERIVED.name
    assert record.metrics["audio_tracks"] == held
    assert record.metrics["split_sha256"] == results.normalised_digest(manifest_path)
    assert record.provenance.input_hash != results.load_record(music).provenance.input_hash

    _, rows = detail.decode((results_dir / record.detail.path).read_bytes())
    mine = [r for r in rows if r["name"] in held]
    for threshold, count in record.metrics["count_by_threshold"].items():
        assert count == sum(len(r["detections"][threshold]) for r in mine)
    # Bound to the same detail file, and re-added from it by the checksum check.
    assert detail.problems(results_dir) == ()


def test_heldout_refuses_a_hand_edited_manifest(split_run, capsys):
    from sentinel_kws.data import music_split

    music, manifest_path, results_dir = split_run
    manifest = music_split.load(manifest_path)
    row = next(r for r in manifest["tracks"] if r["split"] == music_split.TRAIN)
    row["split"] = music_split.HELDOUT
    manifest_path.write_bytes(music_split.encode(manifest))
    code = cli.main(
        ["heldout", "--record", str(music), "--split", str(manifest_path),
         "--results-dir", str(results_dir)]
    )
    assert code == 1
    assert "not where the rule puts them" in capsys.readouterr().err
    assert not _heldout_records(results_dir)


def test_heldout_refuses_a_manifest_of_another_archive(split_run, capsys):
    from sentinel_kws.data import music_split

    music, manifest_path, results_dir = split_run
    manifest = music_split.load(manifest_path)
    manifest["archive_sha256"] = "0" * 64
    manifest_path.write_bytes(music_split.encode(manifest))
    code = cli.main(
        ["heldout", "--record", str(music), "--split", str(manifest_path),
         "--results-dir", str(results_dir)]
    )
    assert code == 1
    assert "was built from archive" in capsys.readouterr().err


def test_musan_split_never_silently_replaces_a_different_manifest(split_run, capsys):
    music, manifest_path, _ = split_run
    manifest_path.write_text("{}\n", encoding="utf-8")
    archive = manifest_path.parent / "musan.tar.gz"  # where split_run built it
    assert cli.main(
        ["data", "musan-split", "--archive", str(archive), "--output", str(manifest_path)]
    ) == 1
    assert "pass --replace" in capsys.readouterr().err


# --- sentinel detection -------------------------------------------------------


def test_a_checkpoint_run_under_another_variants_config_is_refused(
    trained, smoke_config_path, smoke_cache_dir, tmp_path, capsys
):
    import yaml

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    raw = yaml.safe_load(smoke_config_path.read_text(encoding="utf-8"))
    raw["augment"]["music_unknown_share"] = 0.25
    variant_config = tmp_path / "music.yaml"
    variant_config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    code = cli.main(
        [
            "detection",
            "--checkpoint", str(checkpoint),
            "--config", str(variant_config),
            "--cache-dir", str(smoke_cache_dir),
            "--runtime", "pytorch",
            "--threads", "1",
            "--allow-config-drift",
            "--results-dir", str(tmp_path / "results"),
        ]
    )
    assert code == 2
    assert "variant 'baseline'" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_an_onnx_file_exported_from_another_checkpoint_is_refused(trained, tmp_path, capsys):
    import argparse
    from types import SimpleNamespace

    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    args = argparse.Namespace(checkpoint=checkpoint, onnx=tmp_path / "other.onnx")
    stamped = SimpleNamespace(metadata={"checkpoint_sha256": "0" * 64})
    assert not cli._export_of(stamped, args)
    assert "export this checkpoint" in capsys.readouterr().err


def test_detection_writes_one_record_that_partitions_the_test_clips(
    trained, smoke_config_path, smoke_config, smoke_cache_dir, built_splits, tmp_path
):
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    results_dir = tmp_path / "detection-results"
    code = cli.main(
        [
            "detection",
            "--checkpoint", str(checkpoint),
            "--config", str(smoke_config_path),
            "--cache-dir", str(smoke_cache_dir),
            "--runtime", "pytorch",
            "--threads", "1",
            "--results-dir", str(results_dir),
        ]
    )
    assert code == 0
    (record,) = results.load_records(results_dir)
    assert record.kind == results.KIND_DETECTION.name
    assert record.task == reporting.TASK_DETECTION
    assert record.provenance.device.threads == 1
    metrics = record.metrics
    assert metrics["clips"] == len(built_splits.targets("test"))
    expected = {results.threshold_label(t) for t in smoke_config.eval.threshold_sweep}
    assert set(metrics["hits_by_threshold"]) == expected
    for t in expected:
        assert (
            metrics["hits_by_threshold"][t]
            + metrics["substitutions_by_threshold"][t]
            + metrics["misses_by_threshold"][t]
            == metrics["clips"]
        )
    assert "PENDING" not in reporting.readme_tables(
        [record], [None], smoke_config.eval.threshold_sweep
    )["detection"].splitlines()[2]


# --- sentinel half ----------------------------------------------------------------


def _half_records(results_dir, label):
    task = f"false-activation-musan-{label}"
    return [r for r in results.load_records(results_dir) if r.task == task]


def test_half_sums_music_dev_and_eval_so_that_they_partition_the_run(split_run):
    from sentinel_kws.data import music_split

    music, manifest_path, results_dir = split_run
    manifest = music_split.load(manifest_path)
    for half, side in (("dev", music_split.TRAIN), ("eval", music_split.HELDOUT)):
        assert cli.main(
            ["half", "--record", str(music), "--half", half, "--music-split",
             str(manifest_path), "--results-dir", str(results_dir)]
        ) == 0
        (record,) = _half_records(results_dir, f"music-{half}")
        assert record.kind == results.KIND_FALSE_ACTIVATION_DERIVED.name
        assert record.metrics["audio_tracks"] == sorted(music_split.members(manifest, side))

    (dev,) = _half_records(results_dir, "music-dev")
    (held,) = _half_records(results_dir, "music-eval")
    source = results.load_record(music)
    for threshold, count in source.metrics["count_by_threshold"].items():
        halves = dev.metrics["count_by_threshold"][threshold] + (
            held.metrics["count_by_threshold"][threshold]
        )
        # The unannotated track is on neither side, so the halves never exceed the run.
        assert halves <= count
    assert detail.problems(results_dir) == ()


def test_music_eval_is_the_held_out_record_by_another_name(split_run):
    music, manifest_path, results_dir = split_run
    for command in (["heldout", "--split"], ["half", "--half", "eval", "--music-split"]):
        assert cli.main(
            [command[0], "--record", str(music), *command[1:], str(manifest_path),
             "--results-dir", str(results_dir)]
        ) == 0
    (held,) = _heldout_records(results_dir)
    (eval_half,) = _half_records(results_dir, "music-eval")
    for key in ("audio_files", "audio_seconds", "scored_seconds", "count_by_threshold",
                "labels_by_threshold", "audio_tracks", "split_sha256"):
        assert eval_half.metrics[key] == held.metrics[key], key


def test_half_refuses_a_subset_with_no_halves_manifest(split_run, capsys, tmp_path):
    music, _, results_dir = split_run
    speech = next(results_dir.glob("false-activation-musan-speech_*.json"))
    code = cli.main(
        ["half", "--record", str(speech), "--half", "dev",
         "--halves", str(tmp_path / "absent.json"), "--results-dir", str(results_dir)]
    )
    assert code == 2
    assert "no split manifest" in capsys.readouterr().err
    assert not _half_records(results_dir, "speech-dev")


def test_half_refuses_a_subgroup_record(split_run, capsys):
    _, _, results_dir = split_run
    vocals = next(results_dir.glob("false-activation-musan-music-vocals_*.json"))
    assert cli.main(
        ["half", "--record", str(vocals), "--half", "dev", "--results-dir", str(results_dir)]
    ) == 2
    assert "halves are summed from" in capsys.readouterr().err
