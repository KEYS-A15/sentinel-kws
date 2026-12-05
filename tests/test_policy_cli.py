"""The policy runs end to end on a miniature corpus, in the order the phase runs them:
published runs, dev-side grid passes, selection, then the gated eval and test passes."""

from __future__ import annotations

import dataclasses
import hashlib

import pytest

from helpers import build_musan_tarball
from sentinel_kws import (
    cli,
    detail,
    policy,
    policy_eval,
    policy_report,
    replay,
    reporting,
    results,
    streaming,
)
from sentinel_kws.config import load_config
from sentinel_kws.data import half_split, musan
from sentinel_kws.labels import LABELS
from test_cli import _SPLIT_ANNOTATIONS, _SPLIT_MEMBERS, trained  # noqa: F401

_MEMBERS = {
    **{k: v for k, v in _SPLIT_MEMBERS.items() if "/music/" in k},
    **{f"musan/speech/us-gov/speech-us-gov-{i:04d}.wav": ("speech", 30 + i) for i in range(4)},
    **{
        f"musan/noise/free-sound/noise-free-sound-{i:04d}.wav": ("noise", 40 + i)
        for i in range(4)
    },
}
_ANNOTATIONS = {
    **_SPLIT_ANNOTATIONS,
    half_split.LIBRIVOX_ANNOTATIONS: "",
    half_split.SOUND_BIBLE_LICENSE: "",
}


@pytest.fixture
def published(trained, smoke_config_path, smoke_cache_dir, tmp_path, monkeypatch):  # noqa: F811
    """The published false-activation and detection runs, and both split manifests."""
    archive = build_musan_tarball(tmp_path, _MEMBERS, seconds=3.0, annotations=_ANNOTATIONS)
    payload = archive.read_bytes()
    monkeypatch.setattr(musan, "PUBLISHED_MD5", hashlib.md5(payload).hexdigest())
    monkeypatch.setattr(musan, "ARCHIVE_BYTES", len(payload))
    _, workspace = trained
    checkpoint = next((workspace / "checkpoints").glob("*.pt"))
    out = tmp_path / "results"
    common = [
        "--checkpoint", str(checkpoint), "--config", str(smoke_config_path),
        "--runtime", "pytorch", "--threads", "1", "--results-dir", str(out),
    ]
    halves, music = tmp_path / "halves.json", tmp_path / "music.json"
    for command, path in (("musan-halves", halves), ("musan-split", music)):
        assert cli.main(
            ["data", command, "--config", str(smoke_config_path), "--archive", str(archive),
             "--output", str(path)]
        ) == 0
    fa = ["false-activation", *common, "--archive", str(archive)]
    det = ["detection", *common, "--cache-dir", str(smoke_cache_dir)]
    assert cli.main(fa) == 0
    for split in ("val", "test"):
        assert cli.main([*det, "--split", split]) == 0
    return {
        "out": out,
        "fa": [*fa, "--halves", str(halves), "--music-split", str(music)],
        "det": [*det, "--policies"],
    }


def _of(out, task):
    return [r for r in results.load_records(out) if r.task == task]


def _as_other_seeds(out, task):
    """Seeds the fixture did not train, as copies: the rule needs three."""
    (record,) = _of(out, task)
    for seed in (s for s in (0, 1, 2) if s != record.provenance.seed):
        provenance = dataclasses.replace(record.provenance, seeds=(seed,))
        results.write_record(dataclasses.replace(record, provenance=provenance), out)


def test_eval_side_runs_refuse_without_registration_and_write_nothing(
    published, monkeypatch, capsys
):
    monkeypatch.setattr(
        policy_eval, "preregistration_problems", lambda *_: ("not registered",)
    )
    before = sorted(published["out"].rglob("*"))
    assert cli.main([*published["fa"], "--half", "eval"]) == 2
    assert cli.main([*published["det"], "--split", "test"]) == 2
    assert capsys.readouterr().err.count("not registered") == 2
    assert sorted(published["out"].rglob("*")) == before


def test_eval_side_runs_refuse_without_a_committed_selection(published, monkeypatch, capsys):
    monkeypatch.setattr(policy_eval, "preregistration_problems", lambda *_: ())
    assert cli.main([*published["fa"], "--half", "eval"]) == 2
    assert "policy-selection record" in capsys.readouterr().err


def test_the_phase_runs_end_to_end(published, monkeypatch, smoke_config_path):
    out = published["out"]
    assert cli.main([*published["det"], "--split", "val"]) == 0
    assert cli.main([*published["fa"], "--half", "dev"]) == 0

    val = reporting.policy_detection_task("val")
    dev = {s: reporting.policy_false_activation_task(s, "dev")
           for s in ("speech", "music", "noise")}
    (record,) = _of(out, val)
    assert record.kind == results.KIND_DETECTION_POLICY.name
    assert sorted(record.metrics["hits_by_policy"]) == sorted(p.label for p in policy.GRID)
    assert record.metrics["latency_common"] is None
    (speech,) = _of(out, dev["speech"])
    assert speech.metrics["audio_files"] == 2
    scored = speech.metrics["scored_seconds_by_policy"]
    assert scored["mean1"] - scored["mean5"] == pytest.approx(2 * 4 * 0.1)
    assert detail.problems(out) == ()

    for task in (val, *dev.values()):
        _as_other_seeds(out, task)
    assert cli.main(["select-policy", "--config", str(smoke_config_path),
                     "--results-dir", str(out)]) == 0
    (chosen,) = _of(out, reporting.TASK_POLICY_SELECTION)
    assert f"{policy.CURRENT.label}@0.85" in chosen.metrics["feasible_points"]
    assert len(chosen.metrics["source_records"]) == 12

    monkeypatch.setattr(policy_eval, "preregistration_problems", lambda *_: ())
    monkeypatch.setattr(policy_eval, "is_committed", lambda *_: True)
    assert cli.main([*published["fa"], "--half", "eval"]) == 0
    assert cli.main([*published["det"], "--split", "test"]) == 0
    (test,) = _of(out, reporting.policy_detection_task("test"))
    assert test.metrics["latency_common"]["chosen_point"] == (
        f"{chosen.metrics['selected_policy']}@{chosen.metrics['selected_threshold']}"
    )
    assert _of(out, reporting.policy_false_activation_task("noise", "eval"))
    assert detail.problems(out) == ()
    # `sentinel report` runs after the measurements, so it must render these records.
    records = results.load_records(out)
    sweep = load_config(smoke_config_path).eval.threshold_sweep
    criteria = reporting.load_criteria(reporting.criteria_path(reporting.POLICY_CRITERIA_NAME))
    sections = policy_report.sections(records, criteria, sweep)
    assert reporting.PENDING not in sections["policy_selection"]
    assert policy_report.frontier_svg(records, sweep).count('class="ring') > 0


def test_a_grid_pass_that_cannot_reproduce_the_published_run_writes_nothing(
    published, monkeypatch, capsys
):
    real = replay.activations_by_policy

    def one_extra_mean5_firing(*args):
        swept = real(*args)
        extra = streaming.Detection(LABELS.index("up"), "up", 1.0, 1.5)
        return {**swept, "mean5": {t: (extra, *f) for t, f in swept["mean5"].items()}}

    monkeypatch.setattr(replay, "activations_by_policy", one_extra_mean5_firing)
    before = sorted(published["out"].rglob("*"))
    assert cli.main([*published["det"], "--split", "val"]) == 1
    assert cli.main([*published["fa"], "--half", "dev"]) == 1
    assert capsys.readouterr().err.count("does not reproduce") == 2
    assert sorted(published["out"].rglob("*")) == before
