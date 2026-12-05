"""Rendering of the trigger-policy phase. Every number here is invented."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from sentinel_kws import (
    policy,
    policy_eval,
    policy_report,
    policy_selection,
    reporting,
    results,
    streaming,
)
from sentinel_kws.labels import LABELS, NUM_CLASSES
from test_results import KIND_METRICS, _per_policy, _provenance, _record

THRESHOLDS = (0.5, 0.85)
SUBSETS = policy_selection.SUBSETS

CRITERIA = {
    "threshold": "0.85",
    "question": "Does it?",
    "grid": "A grid.",
    "rule": policy_selection.RULE,
    "criteria": ["detection", "false activations", "frontier"],
    "verdicts": {
        "adopted": "ADOPTED",
        "cost": "AT A COST",
        "mean5": "THRESHOLD ALONE",
        "other": "NOT ADOPTED",
    },
}


def _at(task, kind, seed, metrics):
    provenance = _provenance(kind, seeds=(seed,))
    return _record(kind, task=task, metrics=metrics, provenance=provenance)


def _detection(seed, hits, ref_hits, clips=1000):
    """Every point hits `hits`, except `mean5`, which hits `ref_hits`."""

    def both(value):
        return {"0.5": value, "0.85": value}

    def per_policy(of):
        return {**_per_policy(both(of(hits))), "mean5": both(of(ref_hits))}

    return _at(
        reporting.policy_detection_task("test"),
        "detection-policy",
        seed,
        {
            **KIND_METRICS["detection-policy"],
            "split": "test",
            "clips": clips,
            "clips_by_word": {
                **KIND_METRICS["detection-policy"]["clips_by_word"],
                "yes": clips,
            },
            "latency_common": {
                "reference_point": "mean5@0.85",
                "chosen_point": "max3@0.85",
                "clips": 7,
                "reference_latency": {"hits": 7, "median": 0.5, "p10": 0.4, "p90": 0.6},
                "chosen_latency": {"hits": 7, "median": 0.2, "p10": 0.1, "p90": 0.3},
            },
            "hits_by_policy": per_policy(lambda n: n),
            "substitutions_by_policy": per_policy(lambda n: 0),
            "misses_by_policy": per_policy(lambda n: clips - n),
            "fires_in_tolerance_by_policy": per_policy(lambda n: n),
            "gap_fires_by_policy": per_policy(lambda n: 0),
            "latency_by_policy": per_policy(
                lambda n: {"hits": n, "median": 0.25, "p10": -0.125, "p90": 0.75}
            ),
        },
    )


def _false_activation(subset, seed, count, ref_count):
    """Every point fires `count` times, except `mean5`, which fires `ref_count`."""

    def both(value):
        return {"0.5": value, "0.85": value}

    def per_policy(of):
        return {**_per_policy(both(of(count))), "mean5": both(of(ref_count))}

    return _at(
        reporting.policy_false_activation_task(subset, "eval"),
        "false-activation-policy",
        seed,
        {
            **KIND_METRICS["false-activation-policy"],
            "audio_subset": f"{subset}-eval",
            "half": "eval",
            "count_by_policy": per_policy(lambda n: n),
            "labels_by_policy": per_policy(lambda n: {"on": n}),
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


def _phase(
    chosen="max3",
    hits=(600, 600, 600),
    counts=(10, 10, 10),
    ref_hits=(500, 500, 500),
    ref_counts=(20, 20, 20),
):
    """Per-seed values; the counts vary on noise only."""
    return [
        _selection(chosen),
        *(_detection(seed, hits[seed], ref_hits[seed]) for seed in range(3)),
        *(
            _false_activation(
                subset,
                seed,
                counts[seed] if subset == "noise" else 10,
                ref_counts[seed] if subset == "noise" else 20,
            )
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


def test_the_committed_criteria_are_paired_and_fix_no_bar():
    criteria = _committed()
    assert "bars" not in criteria
    detection, false_activations, _ = criteria["criteria"]
    assert "that same seed's mean5@0.85 hit rate" in detection
    assert "that same seed's mean5@0.85 rate on that half" in false_activations


def test_the_criteria_are_registered_and_precede_every_record_they_judge():
    """The same check an eval-side run makes before starting; that the registration in
    force replaced the first one rather than restating it; and, once the records it
    judges exist, that each was written from a commit descending from it."""
    root = Path(__file__).parents[1]
    path = reporting.criteria_path(reporting.POLICY_CRITERIA_NAME)
    assert policy_eval.preregistration_problems(root, path) == ()
    entry = _committed()["preregistrations"][policy_eval.BLOCK]
    assert sorted(entry["precedes"]) == sorted(
        [reporting.policy_detection_task("test")]
        + [reporting.policy_false_activation_task(s, "eval") for s in SUBSETS]
    )

    def descends(ancestor, commit):
        command = ["git", "merge-base", "--is-ancestor", ancestor, commit]
        return subprocess.run(command, cwd=root).returncode == 0

    assert entry["commit"] != entry["supersedes"]
    assert descends(entry["supersedes"], entry["commit"])
    for record in results.load_records(root / "results"):
        if record.task in entry["precedes"]:
            assert descends(entry["commit"], record.provenance.git_commit), record.filename


def test_before_any_run_everything_measured_is_pending():
    sections = _sections([])
    for name in ("policy_selection", "policy_verdict", "policy_latency", "policy_points"):
        assert reporting.PENDING in sections[name], name
    assert "false activations" in sections["policy_criteria"]
    assert policy_selection.RULE in sections["policy_criteria"]
    assert reporting.PENDING in policy_report.frontier_svg([], THRESHOLDS)


@pytest.mark.parametrize(
    ("kwargs", "verdict"),
    [
        ({}, "ADOPTED"),
        ({"counts": (10, 25, 10)}, "AT A COST"),
        ({"counts": (20, 20, 20)}, "ADOPTED"),  # at most, so equal passes
        ({"hits": (500, 500, 500)}, "NOT ADOPTED"),  # strictly above, so equal fails
        ({"hits": (500, 500, 500), "counts": (25, 25, 25)}, "NOT ADOPTED"),
        # Each seed against its own mean5: above the other seeds' is not enough.
        ({"ref_hits": (500, 650, 500)}, "NOT ADOPTED"),
        ({"ref_counts": (20, 5, 20)}, "AT A COST"),
        # ...and below the best seed's is no failure.
        ({"hits": (600, 900, 900), "ref_hits": (500, 800, 800)}, "ADOPTED"),
        ({"chosen": "mean5"}, "THRESHOLD ALONE"),
        ({"chosen": "mean3"}, "ADOPTED"),
    ],
)
def test_the_verdict_follows_the_registered_criteria(kwargs, verdict):
    text = _sections(_phase(**kwargs))["policy_verdict"]
    assert text.splitlines()[0] == f"#### Verdict: {verdict}"


def test_a_failing_seed_is_named_beside_its_own_reference():
    text = _sections(_phase(counts=(10, 25, 10)))["policy_verdict"]
    assert "2. False activations: fails." in text
    assert "noise: seed 1 at 25.00 against its own 20.00" in text
    text = _sections(_phase(ref_hits=(500, 650, 500)))["policy_verdict"]
    assert "1. Detection: fails." in text
    assert "seed 1 at 0.6000 against its own 0.6500" in text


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


def test_a_current_policy_selection_is_not_judged_against_itself():
    sections = _sections(_phase(chosen="mean5"))
    verdict = sections["policy_verdict"]
    reason = "not applicable: the selected point is the current policy"
    assert f"- **1. Detection: {reason}.**\n" in verdict
    assert f"- **2. False activations: {reason}.**\n" in verdict
    assert "against" not in verdict
    assert "3. Frontier: fails." in verdict
    assert verdict.startswith("#### Verdict: THRESHOLD ALONE")
    selection = sections["policy_selection"]
    assert "**`mean5@0.85`**" in selection and "points were feasible" in selection
    assert "against" not in selection
    assert "Over the clips both" not in sections["policy_latency"]
    assert "clip end" in sections["policy_latency"]


def test_another_mean5_threshold_is_still_compared():
    selection = _selection("mean5")
    selection.metrics["selected_threshold"] = "0.5"
    selection.metrics["val_hits"]["mean5@0.5"] = [2, 2, 2]
    records = [selection, *_phase()[1:]]
    sections = _sections(records)
    assert "not applicable" not in sections["policy_verdict"]
    assert "against" in sections["policy_selection"]
    assert "Over the clips both" in sections["policy_latency"]


def test_the_max_sentence_reads_hits_and_false_activations_from_the_records():
    text = _sections(_phase())["policy_latency"]
    assert "match `mean1` on hits at every threshold" in text
    assert "false-activation counts at 0.85 are identical" in text

    records = _phase()
    for record in records:
        if record.task == reporting.policy_detection_task("test"):
            record.metrics["hits_by_policy"]["max5"]["0.5"] += 4
        if record.task == reporting.policy_false_activation_task("noise", "eval"):
            record.metrics["count_by_policy"]["max3"]["0.85"] += 3
    text = _sections(records)["policy_latency"]
    assert "on hits at 0.85 on every seed and differ at 0.5 (by at most 4 clips)" in text
    assert "every threshold" not in text
    assert "differ by 0 to 3" in text


def test_the_smoothing_sentence_claims_a_direction_only_if_every_seed_shows_it():
    records = _phase()
    assert "Shorter smoothing fires earlier" not in _sections(records)["policy_latency"]
    for record in records:
        if record.task == reporting.policy_detection_task("test"):
            record.metrics["latency_by_policy"]["mean1"]["0.85"]["median"] = -0.5
        if record.task == reporting.policy_false_activation_task("speech", "eval"):
            record.metrics["count_by_policy"]["mean1"]["0.85"] = 900
    text = _sections(records)["policy_latency"]
    assert "Shorter smoothing fires earlier" in text
    assert "-0.50 / -0.50 / -0.50 s for `mean1` against 0.25 / 0.25 / 0.25 s" in text
    assert "costs false activations" in text


@pytest.mark.parametrize("n", [3, 5])
def test_a_max_agrees_with_mean1_until_the_cooldown_ends(n):
    """The mechanism the rendered max sentence states: same first firing, then a max
    still holds a window from inside the cooldown when it ends."""

    def fired(aggregator, smoothing):
        trigger = streaming.TriggerPolicy(
            streaming.StreamConfig(aggregator=aggregator, smoothing_windows=smoothing)
        )
        times = []
        for hop in range(30):
            vector = np.zeros(NUM_CLASSES)
            vector[LABELS.index("yes" if hop in (10, 19) else "_silence_")] = 1.0
            if trigger.update(vector, hop / 10) is not None:
                times.append(hop)
        return times

    assert fired("mean", 1) == [10]
    assert fired("max", n) == [10, 20]
