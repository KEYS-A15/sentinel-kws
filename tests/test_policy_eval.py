"""Per-policy scoring, latency, the parity refusals and the pre-registration guard."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from sentinel_kws import detection, policy_eval, streaming
from sentinel_kws.labels import LABELS

INSTRUMENT = streaming.StreamConfig()
CLIP = INSTRUMENT.sample_rate


def _plan(labels=("yes", "no")):
    gap = detection.Gap("white_noise", 0, 0.0)
    return detection.DetectionPlan(
        split="test",
        clip_keys=tuple(f"{w}/{i}.wav" for i, w in enumerate(labels)),
        labels=labels,
        gaps=(gap,) * (len(labels) + 1),
        clip_samples=CLIP,
        gap_samples=detection.gap_samples(INSTRUMENT),
    )


def _fire(label, t):
    return streaming.Detection(LABELS.index(label), label, 0.9, t)


def _times(plan):
    return np.asarray(streaming.window_times(plan.total_samples, INSTRUMENT))


def test_latency_is_first_right_label_firing_minus_clip_end_and_may_be_negative():
    plan = _plan()
    ends = (plan.starts() + CLIP) / INSTRUMENT.sample_rate
    fired = (
        _fire("yes", ends[0] - 0.4),
        _fire("up", ends[1] + 0.1),  # wrong label: not a hit, no latency
        _fire("no", ends[1] + 0.5),
    )
    got = detection.latencies(plan, INSTRUMENT, fired)
    assert got == [pytest.approx(-0.4), pytest.approx(0.5)]
    assert detection.latencies(plan, INSTRUMENT, fired[1:2]) == [None, None]


def test_latency_summary_is_over_hits_only():
    summary = policy_eval.latency_summary([None, 0.1, 0.2, 0.3, None])
    assert summary["hits"] == 3
    assert summary["median"] == pytest.approx(0.2)
    assert summary["p10"] == pytest.approx(0.12)
    assert policy_eval.latency_summary([None]) == {
        "hits": 0, "median": None, "p10": None, "p90": None,
    }


def test_the_common_comparison_covers_only_clips_both_points_hit():
    plan = _plan()
    ends = (plan.starts() + CLIP) / INSTRUMENT.sample_rate
    swept = {
        "mean5": {"0.85": (_fire("yes", ends[0] + 0.5),)},
        "max3": {"0.5": (_fire("yes", ends[0] + 0.1), _fire("no", ends[1] + 0.9))},
    }
    common = policy_eval.latency_common(plan, INSTRUMENT, swept, "mean5@0.85", "max3@0.5")
    assert common["clips"] == 1
    assert common["reference_latency"]["median"] == pytest.approx(0.5)
    assert common["chosen_latency"]["median"] == pytest.approx(0.1)


def test_each_policys_gap_audio_follows_its_own_warm_up():
    plan = _plan()
    times = _times(plan)
    swept = {label: {"0.85": ()} for label in ("mean1", "mean5")}
    scored = policy_eval.score_detection(plan, times, swept, INSTRUMENT)
    extra = scored["gap_scored_seconds_by_policy"]
    assert extra["mean1"] - extra["mean5"] == pytest.approx(4 * INSTRUMENT.hop_seconds)
    reference = detection.score(plan, times, swept["mean5"], INSTRUMENT)
    assert extra["mean5"] == pytest.approx(reference["gap_scored_seconds"])
    assert scored["misses_by_policy"]["mean1"]["0.85"] == 2


def _row(**detections):
    return {
        "name": "musan/noise/x.wav",
        "samples": 48000,
        "scored_seconds": 1.7,
        "detections": detections,
    }


def test_recording_parity_accepts_the_published_counts_and_refuses_any_other():
    row = _row(**{"0.5": [["up", 0.7, 1.4]], "0.85": []})
    swept = {0.5: (_fire("up", 1.4),), 0.85: ()}
    policy_eval.check_recording_parity(row, 48000, 1.7, swept)
    for broken in (
        {0.5: (), 0.85: ()},
        {0.5: (_fire("on", 1.4),), 0.85: ()},
        {0.5: swept[0.5], 0.85: swept[0.5]},
        {0.5: swept[0.5]},
    ):
        with pytest.raises(policy_eval.ParityError, match="x.wav"):
            policy_eval.check_recording_parity(row, 48000, 1.7, broken)
    with pytest.raises(policy_eval.ParityError, match="x.wav"):
        policy_eval.check_recording_parity(row, 47999, 1.7, swept)


# --- the pre-registration guard -----------------------------------------------


def _git(repo, *args):
    return subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
        cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


@pytest.fixture
def registered(tmp_path):
    _git(tmp_path, "init", "-q")
    criteria = tmp_path / "manifests" / "policy-criteria.json"
    criteria.parent.mkdir()
    body = {"criteria": ["no worse than its own"], "preregistrations": {"policy": {}}}
    criteria.write_text(json.dumps(body))
    (tmp_path / "README.md").write_text("1. no worse than its own\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "criteria")
    body["preregistrations"]["policy"] = {"commit": _git(tmp_path, "rev-parse", "HEAD")}
    criteria.write_text(json.dumps(body))
    _git(tmp_path, "commit", "-qam", "name the commit")
    return tmp_path, criteria, body


def test_a_registered_criteria_file_has_no_problems(registered):
    repo, criteria, _ = registered
    assert policy_eval.preregistration_problems(repo, criteria) == ()


def test_a_criterion_edited_after_registration_is_refused(registered):
    repo, criteria, body = registered
    body["criteria"] = ["anything"]
    criteria.write_text(json.dumps(body))
    (problem,) = policy_eval.preregistration_problems(repo, criteria)
    assert "differs from what" in problem


def test_a_criterion_the_readme_did_not_state_is_refused(registered):
    repo, criteria, body = registered
    body["criteria"] = ["never written down"]
    criteria.write_text(json.dumps(body))
    body["preregistrations"]["policy"] = {}
    _git(repo, "commit", "-qam", "unstated")
    body["preregistrations"]["policy"] = {"commit": _git(repo, "rev-parse", "HEAD")}
    criteria.write_text(json.dumps(body))
    (problem,) = policy_eval.preregistration_problems(repo, criteria)
    assert "criterion 1 is not in README.md" in problem


@pytest.mark.parametrize("commit", [None, "0" * 40])
def test_a_missing_or_unknown_registration_commit_is_refused(registered, commit):
    repo, criteria, body = registered
    body["preregistrations"]["policy"] = {"commit": commit}
    criteria.write_text(json.dumps(body))
    assert policy_eval.preregistration_problems(repo, criteria)


def test_a_registration_on_another_branch_is_refused(registered):
    repo, criteria, body = registered
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "side", "HEAD~1")
    (repo / "other").write_text("x")
    _git(repo, "add", "other")
    _git(repo, "commit", "-qm", "side")
    side = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", head)
    body["preregistrations"]["policy"] = {"commit": side}
    criteria.write_text(json.dumps(body))
    (problem,) = policy_eval.preregistration_problems(repo, criteria)
    assert "not in the history of HEAD" in problem


def test_only_a_file_committed_as_it_stands_counts_as_committed(registered):
    repo, criteria, _ = registered
    assert policy_eval.is_committed(repo, criteria)
    criteria.write_text("{}")
    assert not policy_eval.is_committed(repo, criteria)
    new = repo / "results.json"
    new.write_text("{}")
    assert not policy_eval.is_committed(repo, new)
    assert not policy_eval.is_committed(repo, repo.parent / "outside.json")
