"""Rendering of the trigger-policy phase. Every number here is invented."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from sentinel_kws import (
    policy,
    policy_eval,
    policy_report,
    policy_selection,
    reporting,
    results,
)
from test_results import KIND_METRICS, _per_policy, _provenance, _record

THRESHOLDS = (0.5, 0.85)
SUBSETS = policy_selection.SUBSETS

CRITERIA = {
    "threshold": "0.85",
    "question": "Does it?",
    "grid": "A grid.",
    "rule": policy_selection.RULE,
    "criteria": ["bar 0.5000", "bars 20.00", "frontier"],
    "verdicts": {
        "adopted": "ADOPTED",
        "cost": "AT A COST",
        "mean5": "THRESHOLD ALONE",
        "other": "NOT ADOPTED",
    },
    "bars": {
        "hit_best": {"value": "0.5000"},
        **{f"{s}_eval_worst": {"value": "20.00"} for s in SUBSETS},
    },
}


def _at(task, kind, seed, metrics):
    provenance = _provenance(kind, seeds=(seed,))
    return _record(kind, task=task, metrics=metrics, provenance=provenance)


def _detection(seed, hits, clips=1000):
    def both(value):
        return {"0.5": value, "0.85": value}

    return _at(
        reporting.policy_detection_task("test"),
        "detection-policy",
        seed,
        {
            **KIND_METRICS["detection-policy"],
            "split": "test",
            "clips": clips,
            "clips_by_word": {**KIND_METRICS["detection-policy"]["clips_by_word"],
                              "yes": clips},
            "latency_common": {
                "reference_point": "mean5@0.85",
                "chosen_point": "max3@0.85",
                "clips": 7,
                "reference_latency": {"hits": 7, "median": 0.5, "p10": 0.4, "p90": 0.6},
                "chosen_latency": {"hits": 7, "median": 0.2, "p10": 0.1, "p90": 0.3},
            },
            "hits_by_policy": _per_policy(both(hits)),
            "substitutions_by_policy": _per_policy(both(0)),
            "misses_by_policy": _per_policy(both(clips - hits)),
            "fires_in_tolerance_by_policy": _per_policy(both(hits)),
            "gap_fires_by_policy": _per_policy(both(0)),
            "latency_by_policy": _per_policy(
                both({"hits": hits, "median": 0.25, "p10": -0.125, "p90": 0.75})
            ),
        },
    )


def _false_activation(subset, seed, count):
    def both(value):
        return {"0.5": value, "0.85": value}

    return _at(
        reporting.policy_false_activation_task(subset, "eval"),
        "false-activation-policy",
        seed,
        {
            **KIND_METRICS["false-activation-policy"],
            "audio_subset": f"{subset}-eval",
            "half": "eval",
            "count_by_policy": _per_policy(both(count)),
            "labels_by_policy": _per_policy(both({"on": count})),
        },
    )


def _selection(chosen):
    metrics = KIND_METRICS["policy-selection"]
    val = {n: ([3, 3, 3] if n == f"{chosen}@0.85" else [2, 2, 2]) for n in metrics["val_hits"]}
    return _record(
        "policy-selection",
        task=reporting.TASK_POLICY_SELECTION,
        metrics={**metrics, "val_hits": val, "selected_policy": chosen},
    )


def _phase(chosen="max3", hits=600, counts=(10, 10, 10)):
    return [
        _selection(chosen),
        *(_detection(seed, hits) for seed in range(3)),
        *(
            _false_activation(subset, seed, counts[seed] if subset == "noise" else 10)
            for subset in SUBSETS
            for seed in range(3)
        ),
    ]


def _sections(records):
    return policy_report.sections(records, CRITERIA, THRESHOLDS)


def _committed():
    return reporting.load_criteria(reporting.criteria_path(reporting.POLICY_CRITERIA_NAME))


def test_the_committed_manifest_states_the_rule_the_code_applies():
    assert _committed()["rule"] == policy_selection.RULE


def test_every_committed_bar_matches_the_baseline_records_and_is_stated():
    criteria = _committed()
    records = results.load_records(Path(__file__).parents[1] / "results")
    reporting.check_criteria(records, criteria)
    grouped = reporting._by_task(records)
    stated = " ".join(criteria["criteria"])
    for name, bar in criteria["bars"].items():
        now = reporting._bar_now(grouped, bar, criteria["threshold"])
        assert now == bar["value"], name
        assert bar["value"] in stated, name


def test_the_bars_are_registered_and_precede_every_record_they_judge():
    """The same check an eval-side run makes before starting, and, once those records
    exist, that each was written from a commit descending from the registration."""
    root = Path(__file__).parents[1]
    path = reporting.criteria_path(reporting.POLICY_CRITERIA_NAME)
    assert policy_eval.preregistration_problems(root, path) == ()
    entry = _committed()["preregistrations"][policy_eval.BLOCK]
    assert sorted(entry["bars"]) == sorted(_committed()["bars"])
    assert sorted(entry["precedes"]) == sorted(
        [reporting.policy_detection_task("test")]
        + [reporting.policy_false_activation_task(s, "eval") for s in SUBSETS]
    )
    for record in results.load_records(root / "results"):
        if record.task in entry["precedes"]:
            ancestry = subprocess.run(
                ["git", "merge-base", "--is-ancestor", entry["commit"],
                 record.provenance.git_commit],
                cwd=root,
            )
            assert ancestry.returncode == 0, record.filename


def test_before_any_run_everything_measured_is_pending():
    sections = _sections([])
    for name in ("policy_selection", "policy_verdict", "policy_latency", "policy_points"):
        assert reporting.PENDING in sections[name], name
    assert "bars 20.00" in sections["policy_criteria"]
    assert policy_selection.RULE in sections["policy_criteria"]
    assert reporting.PENDING in policy_report.frontier_svg([], THRESHOLDS)


@pytest.mark.parametrize(
    ("kwargs", "verdict"),
    [
        ({}, "ADOPTED"),
        ({"counts": (10, 25, 10)}, "AT A COST"),
        ({"hits": 500}, "NOT ADOPTED"),  # strictly above the bar, so equal fails
        ({"hits": 500, "counts": (25, 25, 25)}, "NOT ADOPTED"),
        ({"chosen": "mean5"}, "THRESHOLD ALONE"),
        ({"chosen": "mean3"}, "ADOPTED"),
    ],
)
def test_the_verdict_follows_the_registered_criteria(kwargs, verdict):
    text = _sections(_phase(**kwargs))["policy_verdict"]
    assert text.splitlines()[0] == f"#### Verdict: {verdict}"


def test_a_failing_seed_is_named_with_its_rate():
    text = _sections(_phase(counts=(10, 25, 10)))["policy_verdict"]
    assert "2. False activations: fails." in text
    assert "noise: seed 1 at 25.00" in text


def test_a_mean5_selection_is_the_verdict_even_before_the_eval_runs():
    text = _sections([_selection("mean5")])["policy_verdict"]
    assert text.startswith("#### Verdict: THRESHOLD ALONE")


def test_an_unjudged_aggregator_is_pending():
    text = _sections([_selection("max3")])["policy_verdict"]
    assert text.startswith(f"#### Verdict: {reporting.PENDING}")


def test_latency_is_reported_per_policy_and_over_the_common_clips():
    text = _sections(_phase())["policy_latency"]
    for p in policy.GRID:
        assert f"{p.label}@0.85" in text
    assert "-0.12" in text and "clip end" in text
    assert "7 / 7 / 7" in text


def test_the_figure_marks_every_point_and_seed_and_is_deterministic():
    records = _phase()
    svg = policy_report.frontier_svg(records, THRESHOLDS)
    assert svg == policy_report.frontier_svg(records, THRESHOLDS)
    # Three panels, eight policies, two thresholds, three seeds; four in the legend.
    assert svg.count('class="pt ') == 3 * 8 * 2 * 3 + 4
    assert svg.count('class="ring') == 3 * 2 * 3  # mean5@0.85 and the chosen, per seed
    assert "max3@0.85" in svg
