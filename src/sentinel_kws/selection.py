"""One trigger threshold per model, chosen on validation-split detection by a rule
committed before any validation run.

Training on music shifted the variant's posteriors, so one fixed threshold compares
the two models at different operating points. Picking a better one by reading the
test and held-out rows would be choosing on the evaluation set. The rule here reads
only `detection --split val` records:

- The baseline keeps its configured threshold.
- The variant takes the highest threshold of the sweep whose 3-seed mean validation
  hit rate is at least the baseline's at that threshold.
- One threshold per model, not per seed: a deployed model gets one threshold.
- None qualifying is an outcome, not an error, and it fails the variant.

Decisions, and what each guards against:

- **Hits are compared as sums, not as mean rates.** Every record scored one plan,
  which `gather` checks by input hash, so all clip counts are equal and the seed
  sets are the same. Then `sum >= sum` is the mean comparison exactly, with no float
  rounding to put a tie on the wrong side.
- **Exactly seeds 0, 1 and 2 per model, one record each.** The rule is a 3-seed
  mean. A missing seed, or a rerun beside the original, would quietly make it a
  different mean.
- **The grid is the sweep the records carry, and both models must carry the same
  one.** A threshold only one model was scored at cannot be compared.

The record kind (`results.KIND_THRESHOLD_SELECTION`) re-applies `select` to the
counts it stores, so a record whose selection disagrees with its own counts is
refused on load.

Standard library only. Records are read by attribute, so this imports nothing from
`results`, which imports it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: The rule, as the record names it.
RULE = (
    "Per model, the 3-seed mean validation hit rate at each threshold of the sweep. "
    "The baseline keeps its configured threshold. The variant takes the highest "
    "threshold whose mean is at least the baseline's at that threshold. One "
    "threshold per model. If none qualifies, the variant fails."
)

#: The seeds the rule's mean is over.
SEEDS: tuple[int, ...] = (0, 1, 2)

SPLIT = "val"


def select(
    baseline_hits: Mapping[str, Sequence[int]],
    variant_hits: Mapping[str, Sequence[int]],
    reference: str,
) -> str | None:
    """The variant's threshold label, or None if no threshold qualifies."""
    if set(baseline_hits) != set(variant_hits):
        raise ValueError(
            f"the models were scored at different thresholds: {sorted(baseline_hits)} "
            f"and {sorted(variant_hits)}"
        )
    if reference not in baseline_hits:
        raise ValueError(f"the baseline has no hits at its threshold {reference}")
    for hits in (*baseline_hits.values(), *variant_hits.values()):
        if len(hits) != len(SEEDS):
            raise ValueError(f"the rule is a {len(SEEDS)}-seed mean, got {len(hits)} seeds")
    bar = sum(baseline_hits[reference])
    for label in sorted(variant_hits, key=float, reverse=True):
        if sum(variant_hits[label]) >= bar:
            return label
    return None


def gather(records: Iterable[Any], task: str, variant: str) -> dict[str, Any]:
    """The selection record's metrics, from the validation detection records.

    `task` is the baseline's validation detection task. `variant` is the suffix its
    variant's task carries. Raises on anything that would make the comparison not
    the one the rule describes.
    """
    by_model: dict[str, dict[int, Any]] = {"": {}, variant: {}}
    for record in records:
        model = record.task[len(task) :] if record.task.startswith(task) else None
        if model not in by_model:
            continue
        seed = record.provenance.seed
        if seed in by_model[model]:
            raise ValueError(
                f"two records for task {record.task!r} at seed {seed}: "
                f"{by_model[model][seed].filename} and {record.filename}; move the one "
                "the rule should not read to results/superseded/"
            )
        by_model[model][seed] = record

    problems = []
    for model, seeds in by_model.items():
        if tuple(sorted(seeds)) != SEEDS:
            problems.append(
                f"task {task + model!r} has seeds {sorted(seeds)}, the rule needs "
                f"{list(SEEDS)}"
            )
    if problems:
        raise ValueError("; ".join(problems))

    chosen = [by_model[m][s] for m in ("", variant) for s in SEEDS]
    if splits := {r.metrics["split"] for r in chosen} - {SPLIT}:
        raise ValueError(f"the rule reads validation detection only, got {sorted(splits)}")
    if len({r.provenance.input_hash for r in chosen}) != 1:
        raise ValueError(
            "the records did not score one plan (their input hashes differ), so their "
            "hit counts are not over the same clips"
        )
    references = {r.metrics["threshold"] for r in by_model[""].values()}
    if len(references) != 1:
        raise ValueError(f"the baseline records disagree on their threshold: {references}")
    reference = f"{float(references.pop()):g}"

    def hits(model: str) -> dict[str, list[int]]:
        labels = by_model[model][SEEDS[0]].metrics["hits_by_threshold"]
        return {
            t: [by_model[model][s].metrics["hits_by_threshold"][t] for s in SEEDS]
            for t in labels
        }

    baseline, intervention = hits(""), hits(variant)
    return {
        "rule": RULE,
        "split": SPLIT,
        "seeds": list(SEEDS),
        "clips": chosen[0].metrics["clips"],
        "reference_threshold": reference,
        "selected_threshold": select(baseline, intervention, reference),
        "baseline_hits_by_threshold": baseline,
        "variant_hits_by_threshold": intervention,
        "source_records": [r.filename for r in chosen],
    }
