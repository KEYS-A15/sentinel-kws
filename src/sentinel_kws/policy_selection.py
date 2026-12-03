"""One trigger policy point, chosen on validation detection and the dev halves, by a
rule committed before any of those runs.

A point is `(policy, threshold)`, spelled `mean5@0.85`. The rule is :data:`RULE`;
`manifests/policy-criteria.json` carries the same string, and a test holds them equal.

Decisions, and what each guards against:

- **Feasibility is compared as exact fractions** of summed counts over summed scored
  seconds. Policies with shorter smoothing score more seconds per file, so counts
  alone would not compare, and a float tie could land on either side.
- **Exactly seeds 0, 1 and 2, one record each,** for the reason `selection` gives.
- **The record kind re-applies the rule** to the counts it stores, so a record whose
  choice disagrees with its own counts is refused on load.

Standard library only. Records are read by attribute, so this imports nothing from
`results`, which imports it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from sentinel_kws import policy as policies

#: The rule, as the manifest, the README and the record state it.
RULE = (
    "A policy point is feasible if, for each of speech, music and noise, its 3-seed "
    "pooled dev false-activation rate (summed counts over summed scored seconds, "
    "compared as exact fractions) is at most that of mean5@0.85 on the same dev half. "
    "Choose the feasible point with the highest 3-seed sum of validation hits. Ties go "
    "to the highest threshold, then the smallest n, then the family order mean, max, "
    "vote. One policy for all seeds. mean5@0.85 is always feasible."
)

SEEDS: tuple[int, ...] = (0, 1, 2)
SUBSETS: tuple[str, ...] = ("speech", "music", "noise")
FAMILIES: tuple[str, ...] = ("mean", "max", "vote")


def point(policy_label: str, threshold_label: str) -> str:
    return f"{policy_label}@{threshold_label}"


def parse(name: str) -> tuple[policies.Policy, str]:
    label, _, threshold = name.partition("@")
    return policies.by_label(label), threshold


def select(
    val_hits: Mapping[str, Sequence[int]],
    dev_counts: Mapping[str, Mapping[str, int]],
    dev_scored_seconds: Mapping[str, Mapping[str, float]],
    reference: str,
) -> tuple[list[str], str]:
    """`(feasible points, chosen point)`.

    `dev_counts[subset][point]` is pooled over the seeds;
    `dev_scored_seconds[subset][policy]` likewise.
    """
    if reference not in val_hits:
        raise ValueError(f"no validation hits at the reference point {reference}")
    for subset in SUBSETS:
        if set(dev_counts[subset]) != set(val_hits):
            raise ValueError(
                f"validation detection and the {subset} dev half were scored at "
                "different points"
            )
    for name, hits in val_hits.items():
        if len(hits) != len(SEEDS):
            raise ValueError(f"{name}: the rule sums {len(SEEDS)} seeds, got {len(hits)}")

    def rate(subset: str, name: str) -> Fraction:
        policy, _ = parse(name)
        seconds = Fraction(dev_scored_seconds[subset][policy.label])
        if seconds <= 0:
            raise ValueError(f"{subset} scored no audio under {policy.label}")
        return Fraction(dev_counts[subset][name]) / seconds

    bars = {subset: rate(subset, reference) for subset in SUBSETS}
    feasible = sorted(n for n in val_hits if all(rate(s, n) <= bars[s] for s in SUBSETS))

    def preference(name: str) -> tuple[int, float, int, int]:
        policy, threshold = parse(name)
        return (
            sum(val_hits[name]),
            float(threshold),
            -policy.smoothing_windows,
            -FAMILIES.index(policy.aggregator),
        )

    return feasible, max(feasible, key=preference)


def _one_per_seed(records: Iterable[Any], task: str) -> list[Any]:
    by_seed: dict[int, Any] = {}
    for record in records:
        if record.task != task:
            continue
        seed = record.provenance.seed
        if seed in by_seed:
            raise ValueError(
                f"two records for task {task!r} at seed {seed}: {by_seed[seed].filename} "
                f"and {record.filename}; move the one the rule should not read to "
                "results/superseded/"
            )
        by_seed[seed] = record
    if tuple(sorted(by_seed)) != SEEDS:
        raise ValueError(
            f"task {task!r} has seeds {sorted(by_seed)}, the rule needs {list(SEEDS)}"
        )
    return [by_seed[s] for s in SEEDS]


def gather(
    records: Iterable[Any], val_task: str, dev_tasks: Mapping[str, str], reference: str
) -> dict[str, Any]:
    """The selection record's metrics, from the validation and dev-half policy records."""
    records = tuple(records)
    val = _one_per_seed(records, val_task)
    dev = {s: _one_per_seed(records, dev_tasks[s]) for s in SUBSETS}
    if {r.metrics["split"] for r in val} != {"val"}:
        raise ValueError("the rule reads validation detection only")
    for group in (val, *dev.values()):
        if len({r.provenance.input_hash for r in group}) != 1:
            raise ValueError(
                f"the {group[0].task!r} records did not score one input (their input "
                "hashes differ)"
            )
    grids = {r.metrics["grid_version"] for g in (val, *dev.values()) for r in g}
    if grids != {policies.GRID_VERSION}:
        raise ValueError(
            f"records are of grid(s) {sorted(grids)}, not {policies.GRID_VERSION}"
        )
    if {r.metrics["half"] for g in dev.values() for r in g} != {"dev"}:
        raise ValueError("the rule reads dev halves only")

    val_hits = {
        point(label, t): [r.metrics["hits_by_policy"][label][t] for r in val]
        for label, by_threshold in val[0].metrics["hits_by_policy"].items()
        for t in by_threshold
    }
    dev_counts = {
        s: {
            point(label, t): sum(r.metrics["count_by_policy"][label][t] for r in group)
            for label, by_threshold in group[0].metrics["count_by_policy"].items()
            for t in by_threshold
        }
        for s, group in dev.items()
    }
    dev_seconds = {
        s: {
            label: math.fsum(r.metrics["scored_seconds_by_policy"][label] for r in group)
            for label in group[0].metrics["scored_seconds_by_policy"]
        }
        for s, group in dev.items()
    }
    feasible, chosen = select(val_hits, dev_counts, dev_seconds, reference)
    policy, threshold = parse(chosen)
    return {
        "rule": RULE,
        "grid_version": policies.GRID_VERSION,
        "seeds": list(SEEDS),
        "clips": val[0].metrics["clips"],
        "reference_point": reference,
        "selected_policy": policy.label,
        "selected_threshold": threshold,
        "feasible_points": feasible,
        "val_hits": val_hits,
        "dev_counts": dev_counts,
        "dev_scored_seconds": dev_seconds,
        "source_records": [r.filename for g in (val, *dev.values()) for r in g],
    }
