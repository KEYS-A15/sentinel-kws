"""The trigger-policy phase's README sections and frontier figure.

Rendered from records and from `manifests/policy-criteria.json`, and held by
`sentinel report --check` like everything else. Split from `reporting` only for size;
it renders through the same helpers.

Decisions, and what each guards against:

- **The criteria render from the manifest, never from records,** as the music
  criteria do. They fix no number: each seed is judged against its own `mean5`, read
  from the same record as the point it judges.
- **The whole frontier is drawn, whatever the verdict,** so a reader sees every
  point rather than the one the rule chose.
- **The verdict is read off records at the selected point only.** A point that looks
  better on the eval rows was not selected, and nothing here promotes it.
- **A selected current policy is compared with nothing.** Criteria 1 and 2 would read
  `mean5@0.85` against itself, and a "passes" or "fails" there would say nothing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from sentinel_kws import policy as policies
from sentinel_kws import reporting
from sentinel_kws.policy_selection import SUBSETS, parse, point
from sentinel_kws.reporting import PENDING, format_cell
from sentinel_kws.results import ResultRecord, threshold_label

_HOUR = 3600.0
_CURRENT = policies.CURRENT.label
_NOT_APPLICABLE = "not applicable: the selected point is the current policy"


def _hit_rate(record: ResultRecord, name: str) -> float:
    policy, t = parse(name)
    return record.metrics["hits_by_policy"][policy.label][t] / record.metrics["clips"]


def _rate(record: ResultRecord, name: str) -> float:
    policy, t = parse(name)
    hours = record.metrics["scored_seconds_by_policy"][policy.label] / _HOUR
    return record.metrics["count_by_policy"][policy.label][t] / hours


class _Runs:
    """The phase's records, by seed."""

    def __init__(self, records: Iterable[ResultRecord]) -> None:
        grouped = reporting._by_task(records)

        def by_seed(task: str) -> dict[int, ResultRecord]:
            return {r.provenance.seed: r for r in grouped.get(task, ())}

        self.test = by_seed(reporting.policy_detection_task("test"))
        self.eval = {
            s: by_seed(reporting.policy_false_activation_task(s, "eval")) for s in SUBSETS
        }
        found = grouped.get(reporting.TASK_POLICY_SELECTION, [])
        self.selection = found[0] if found else None

    @property
    def chosen(self) -> str | None:
        if self.selection is None:
            return None
        m = self.selection.metrics
        return point(m["selected_policy"], m["selected_threshold"])

    def chose_current(self, threshold: str) -> bool:
        return self.chosen == point(_CURRENT, threshold)


def _seeds(values: Mapping[int, float], precision: int) -> str:
    if not values:
        return PENDING
    return " / ".join(format_cell(values[s], precision) for s in sorted(values))


# --- criteria and selection ---------------------------------------------------


def _criteria(criteria: Mapping[str, Any]) -> str:
    numbered = "\n".join(f"{i}. {text}" for i, text in enumerate(criteria["criteria"], 1))
    verdicts = criteria["verdicts"]
    return (
        f"**The grid.** {criteria['grid']}\n\n"
        f"**The selection rule.** {criteria['rule']}\n\n"
        "**The criteria,** applied to the selected point, per seed:\n\n"
        f"{numbered}\n\n"
        "**Verdicts.**\n\n"
        f"- 1, 2 and 3 pass: {verdicts['adopted']}.\n"
        f"- 1 and 3 pass, 2 fails: {verdicts['cost']}.\n"
        f"- 3 fails: {verdicts['mean5']}.\n"
        f"- Anything else: {verdicts['other']}."
    )


def _selection(runs: _Runs, threshold: str) -> str:
    if runs.selection is None:
        return f"Selected point: {PENDING}."
    m = runs.selection.metrics
    chosen, reference = runs.chosen, m["reference_point"]
    total = len(m["val_hits"])
    clips = m["clips"] * len(m["seeds"])
    against = ""
    if not runs.chose_current(threshold):
        against = f", against {sum(m['val_hits'][reference])} for `{reference}`"
    return (
        f"The rule selected **`{chosen}`**: {sum(m['val_hits'][chosen])} validation hits "
        f"summed over the seeds, of {clips}{against}. {len(m['feasible_points'])} of the "
        f"{total} points were feasible on the dev halves. Source: "
        f"`{runs.selection.filename}`."
    )


def _framing(records: Sequence[ResultRecord], criteria: Mapping[str, Any]) -> str:
    """The phase's question, with the two readings that motivate it taken from the
    published detection records."""
    group = reporting._by_task(records).get(reporting.TASK_DETECTION, ())

    def span(threshold: str) -> str:
        values = reporting._by_seed(group, f"#hit_rate.{threshold}").values()
        return reporting._span(values, 4) if values else PENDING

    low, configured = threshold_label(reporting.MATCHED_READING), criteria["threshold"]
    return (
        f"**{criteria['question']}** At {low}, `{_CURRENT}` already hits {span(low)} of "
        f"test commands, against {span(configured)} at the shipped {configured}, so "
        "lowering the threshold alone recovers most detections, at a false-activation "
        "cost. The question is whether max, a vote or shorter smoothing reaches a better "
        "(hit rate, false-activation rate) point than any threshold of "
        f"`{_CURRENT}`."
    )


def _half_task(subset: str, half: str) -> str:
    """The task `sentinel half` files a derived record under."""
    return f"false-activation-musan-{subset}-{half}"


def _halves(records: Sequence[ResultRecord], criteria: Mapping[str, Any]) -> str:
    """`mean5` on every half at the configured threshold: the rates a point is held
    to, and how little audio some of them rest on."""
    threshold = criteria["threshold"]
    grouped = reporting._by_task(records)
    noise = []
    for half in ("dev", "eval"):
        group = grouped.get(_half_task("noise", half), ())
        hours = reporting._value(group[0], "#scored_hours") if group else None
        noise.append(PENDING if hours is None else format_cell(hours, 2))
    rows = tuple(
        reporting.Row(
            label=f"{subset}-{half} @ {threshold}",
            task=_half_task(subset, half),
        )
        for subset in SUBSETS
        for half in ("dev", "eval")
    )
    # Without the per-word columns: six rows of three seeds' words is unreadable.
    columns = tuple(
        c for c in reporting._heldout_columns(threshold) if c.header not in ("Fired as", "on")
    )
    table = reporting.markdown_table(columns, rows, records, label_header="Half @ threshold")
    return (
        f"The noise sides are small, {noise[0]} scored hours for dev and {noise[1]} for "
        f"eval, so their intervals are wide. `{_CURRENT}` at {threshold} on every half, "
        f"summed by `sentinel half`:\n\n{table}"
    )


# --- the verdict --------------------------------------------------------------


def _judge_detection(runs: _Runs, threshold: str) -> tuple[bool | None, str]:
    chosen = runs.chosen
    if chosen is None or len(runs.test) < 3:
        return None, "No record yet."
    reference = point(_CURRENT, threshold)
    values = {s: _hit_rate(r, chosen) for s, r in runs.test.items()}
    own = {s: _hit_rate(r, reference) for s, r in runs.test.items()}
    failing = [s for s in sorted(values) if not values[s] > own[s]]
    detail = (
        f"Test hit rate {_seeds(values, 4)} against each seed's own `{reference}` at "
        f"{_seeds(own, 4)}."
    )
    if failing:
        theirs = ", ".join(
            f"seed {s} at {format_cell(values[s], 4)} against its own "
            f"{format_cell(own[s], 4)}"
            for s in failing
        )
        detail += f" Not strictly above: {theirs}."
    return not failing, detail


def _exact_rate(record: ResultRecord, name: str) -> Fraction:
    """Count over scored seconds, exactly: shorter smoothing scores more seconds of
    the same files, so counts alone do not compare and a float tie could fall either
    way."""
    policy, t = parse(name)
    return Fraction(record.metrics["count_by_policy"][policy.label][t]) / Fraction(
        record.metrics["scored_seconds_by_policy"][policy.label]
    )


def _judge_false_activations(runs: _Runs, threshold: str) -> tuple[bool | None, str]:
    chosen = runs.chosen
    if chosen is None or any(len(runs.eval[s]) < 3 for s in SUBSETS):
        return None, "No record yet."
    reference = point(_CURRENT, threshold)
    passed, parts = True, []
    for subset in SUBSETS:
        records = runs.eval[subset]
        values = {s: _rate(r, chosen) for s, r in records.items()}
        own = {s: _rate(r, reference) for s, r in records.items()}
        failing = [
            s
            for s in sorted(records)
            if _exact_rate(records[s], chosen) > _exact_rate(records[s], reference)
        ]
        if failing:
            passed = False
            theirs = ", ".join(
                f"seed {s} at {format_cell(values[s], 2)} against its own "
                f"{format_cell(own[s], 2)}"
                for s in failing
            )
            parts.append(f"{subset}: {theirs} per scored hour")
        else:
            parts.append(
                f"{subset}: {_seeds(values, 2)} per scored hour, each at most its own "
                f"{_seeds(own, 2)}"
            )
    return passed, "; ".join(parts) + "."


def _verdict(runs: _Runs, criteria: Mapping[str, Any]) -> str:
    detection = _judge_detection(runs, criteria["threshold"])
    false = _judge_false_activations(runs, criteria["threshold"])
    chosen = runs.chosen
    if chosen is None:
        frontier = (None, "No selection record yet.")
    elif parse(chosen)[0].label == _CURRENT:
        frontier = (False, f"The rule selected `{chosen}`, a {_CURRENT} point.")
    else:
        frontier = (True, f"The rule selected `{chosen}`.")

    verdicts = criteria["verdicts"]
    if frontier[0] is False:
        heading = verdicts["mean5"]
    elif None in (frontier[0], detection[0], false[0]):
        heading = PENDING
    elif detection[0]:
        heading = verdicts["adopted" if false[0] else "cost"]
    else:
        heading = verdicts["other"]

    lines = []
    for number, (name, (passed, text)) in enumerate(
        (("Detection", detection), ("False activations", false), ("Frontier", frontier)), 1
    ):
        state = PENDING if passed is None else ("passes" if passed else "fails")
        if number < 3 and runs.chose_current(criteria["threshold"]):
            lines.append(f"- **{number}. {name}: {_NOT_APPLICABLE}.**")
            continue
        lines.append(f"- **{number}. {name}: {state}.** {text}")
    return f"#### Verdict: {heading}\n\n" + "\n".join(lines)


# --- latency and the full table -----------------------------------------------


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _latency(runs: _Runs, reference: str, thresholds: Sequence[float]) -> str:
    names = [point(p.label, reference) for p in policies.GRID]
    if runs.chosen is not None and runs.chosen not in names:
        names.append(runs.chosen)
    header = ["Point", "Hits", "Median (s)", "p10 (s)", "p90 (s)", "Seeds"]

    def cells(name: str) -> list[str]:
        if not runs.test:
            return [f"`{name}`", *[PENDING] * 5]
        policy, t = parse(name)
        found = {
            s: r.metrics["latency_by_policy"][policy.label][t] for s, r in runs.test.items()
        }
        columns = []
        for key, precision in (("hits", None), ("median", 2), ("p10", 2), ("p90", 2)):
            columns.append(
                " / ".join(
                    "none" if found[s][key] is None else format_cell(found[s][key], precision)
                    for s in sorted(found)
                )
            )
        return [f"`{name}`", *columns, " / ".join(map(str, sorted(found)))]

    parts = [_table(header, [cells(n) for n in names])]
    definition = (
        "Latency is the first right-label firing minus the clip end, over hits; the "
        "dataset does not say where the word ends."
    )
    if runs.chose_current(reference):
        parts.append(definition)
    else:
        parts.append(f"{_common_note(runs)} {definition}")
    parts.append(_smoothing(runs, reference))
    parts.append(_max_against_mean1(runs, reference, thresholds))
    return "\n\n".join(parts)


def _common_note(runs: _Runs) -> str:
    common = {s: r.metrics["latency_common"] for s, r in sorted(runs.test.items())}
    if not common:
        return f"Over the clips both the current and the selected point hit: {PENDING}."
    first = next(iter(common.values()))

    def over(key: str, stat: str) -> str:
        return " / ".join(
            "none" if c[key][stat] is None else format_cell(c[key][stat], 2)
            for c in common.values()
        )

    shared = " / ".join(str(c["clips"]) for c in common.values())
    return (
        f"Over the clips both `{first['reference_point']}` and "
        f"`{first['chosen_point']}` hit ({shared} "
        f"clips per seed), the median is {over('reference_latency', 'median')} s for the "
        f"first and {over('chosen_latency', 'median')} s for the second."
    )


def _smoothing(runs: _Runs, threshold: str) -> str:
    """What shorter smoothing buys and costs. The direction is claimed only if every
    seed shows it, so a rerun cannot leave the words contradicting the numbers."""
    speech = runs.eval["speech"]
    if not runs.test or not speech:
        return f"Shorter smoothing, latency against false activations: {PENDING}."
    short, long = point("mean1", threshold), point(_CURRENT, threshold)

    def median(record: ResultRecord, name: str) -> float | None:
        policy, t = parse(name)
        return record.metrics["latency_by_policy"][policy.label][t]["median"]

    def medians(name: str) -> str:
        found = (median(runs.test[s], name) for s in sorted(runs.test))
        return " / ".join("none" if v is None else format_cell(v, 2) for v in found)

    earlier = all(
        None not in (median(r, short), median(r, long)) and median(r, short) < median(r, long)
        for r in runs.test.values()
    )
    costlier = all(_exact_rate(r, short) > _exact_rate(r, long) for r in speech.values())
    claim = "Shorter smoothing fires earlier and costs false activations: at"
    if not (earlier and costlier):
        claim = "Shorter smoothing against the current policy: at"

    def rates(name: str) -> str:
        return _seeds({s: _rate(r, name) for s, r in speech.items()}, 2)

    return (
        f"{claim} {threshold} the median latency is {medians(short)} s for `mean1` against "
        f"{medians(long)} s for `{_CURRENT}`, and the speech eval rate is {rates(short)} "
        f"against {rates(long)} per scored hour (per seed)."
    )


def _max_against_mean1(runs: _Runs, threshold: str, thresholds: Sequence[float]) -> str:
    """Why the `max` rows repeat `mean1`'s hits, and where they stop doing so.

    Both halves are read off the records: equal hits at one threshold say nothing about
    another, or about the false-activation counts.
    """
    if not runs.test or not all(runs.eval.values()):
        return f"`max3` and `max5` against `mean1`: {PENDING}."
    maxima = ("max3", "max5")
    same, differ, worst = [], [], 0
    for label in map(threshold_label, thresholds):
        found = [r.metrics["hits_by_policy"] for r in runs.test.values()]
        gap = max(abs(h[p][label] - h["mean1"][label]) for h in found for p in maxima)
        (differ if gap else same).append(label)
        worst = max(worst, gap)
    if not differ:
        hits = "at every threshold on every seed"
    else:
        others = f"differ at {', '.join(differ)} (by at most {worst} clips)"
        hits = f"at {', '.join(same)} on every seed and {others}" if same else None
    opening = (
        f"On test, `max3` and `max5` match `mean1` on hits {hits}"
        if hits
        else f"On test, `max3` and `max5` {others} from `mean1` on hits"
    )
    counted = [
        r.metrics["count_by_policy"] for subset in SUBSETS for r in runs.eval[subset].values()
    ]
    gaps = [c[p][threshold] - c["mean1"][threshold] for c in counted for p in maxima]
    low, high = min(gaps), max(gaps)
    if low == high == 0:
        counts = "are identical"
    else:
        counts = f"differ by {low}" if low == high else f"differ by {low} to {high}"
        counts += " (max minus `mean1`, over both policies, the three subsets and the seeds)"
    return (
        f"{opening}: a max over the last n windows first crosses a threshold on the same "
        "window `mean1` does, so the first firing agrees, but when the cooldown ends it "
        "still holds windows from inside it and can fire where `mean1` does not. Their "
        f"eval-half false-activation counts at {threshold} {counts}."
    )


def _points(runs: _Runs, thresholds: Sequence[float]) -> str:
    columns = (f"{s.capitalize()} eval (per scored h)" for s in SUBSETS)
    header = ["Point", "Test hit rate", *columns]
    rows = []
    for policy in policies.GRID:
        for t in thresholds:
            name = point(policy.label, threshold_label(t))
            rows.append(
                [
                    f"`{name}`",
                    _seeds({s: _hit_rate(r, name) for s, r in runs.test.items()}, 4),
                    *(
                        _seeds({s: _rate(r, name) for s, r in runs.eval[sub].items()}, 2)
                        for sub in SUBSETS
                    ),
                ]
            )
    return (
        "<details><summary>Every point, per seed (the figure's table view)</summary>\n\n"
        f"{_table(header, rows)}\n\n</details>"
    )


def sections(
    records: Iterable[ResultRecord],
    criteria: Mapping[str, Any],
    thresholds: Sequence[float],
) -> dict[str, str]:
    records = tuple(records)
    runs = _Runs(records)
    return {
        "policy_framing": _framing(records, criteria),
        "policy_halves": _halves(records, criteria),
        "policy_criteria": _criteria(criteria),
        "policy_selection": _selection(runs, criteria["threshold"]),
        "policy_verdict": _verdict(runs, criteria),
        "policy_latency": _latency(runs, criteria["threshold"], thresholds),
        "policy_points": _points(runs, thresholds),
    }


# --- the frontier figure ------------------------------------------------------

_WIDTH, _PANEL, _LEFT, _RIGHT = 720, 300, 78, 700
_TOP, _BOTTOM, _FLOOR = 34, 222, 246  # within a panel
_HEAD = 40

# Three categorical hues, validated all-pairs light and dark, with a shape each as
# the second encoding; the current policy is the neutral ink line the rest must beat.
_STYLE = """<style>
  svg { --surface:#fcfcfb; --ink:#1a1a19; --muted:#5f5e5a; --grid:#e4e3df;
        --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; }
  @media (prefers-color-scheme: dark) {
    svg { --surface:#1a1a19; --ink:#f0efec; --muted:#c3c2b7; --grid:#3a3a37;
          --s1:#3987e5; --s2:#d95926; --s3:#199e70; }
  }
  .bg { fill:var(--surface); } .grid { stroke:var(--grid); stroke-width:1; }
  text { fill:var(--muted); font:12px system-ui,sans-serif; } .ink { fill:var(--ink); }
  .pt { stroke:var(--surface); stroke-width:1; }
  .mean { fill:var(--s1); } .max { fill:var(--s2); } .vote { fill:var(--s3); }
  .mean5 { fill:var(--ink); }
  .line { fill:none; stroke:var(--ink); stroke-width:1.5; stroke-linejoin:round; }
  .ring { fill:none; stroke:var(--ink); stroke-width:2; }
</style>"""


def _mark(kind: str, x: float, y: float, title: str) -> str:
    inner = f"<title>{title}</title>"
    if kind == "max":
        return (
            f'<rect class="pt {kind}" x="{x - 3.5:.1f}" y="{y - 3.5:.1f}" width="7" '
            f'height="7">{inner}</rect>'
        )
    if kind == "vote":
        low, left, right = y + 3.5, x - 4.5, x + 4.5
        corners = f"{x:.1f},{y - 4.5:.1f} {right:.1f},{low:.1f} {left:.1f},{low:.1f}"
        return f'<polygon class="pt {kind}" points="{corners}">{inner}</polygon>'
    return f'<circle class="pt {kind}" cx="{x:.1f}" cy="{y:.1f}" r="3.5">{inner}</circle>'


def frontier_svg(records: Iterable[ResultRecord], thresholds: Sequence[float]) -> str:
    """One panel per MUSAN subset: test hit rate against that eval half's false
    activations (log), every point of the grid at every seed.

    Each seed's `mean5` points are joined: that line is the frontier an aggregator
    has to beat. Zero counts sit on a labelled floor, as in the trade-off figure.
    """
    runs = _Runs(records)
    height = _HEAD + len(SUBSETS) * _PANEL
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_WIDTH} {height}" '
        f'width="{_WIDTH}" height="{height}" role="img">\n'
        "<title>Trigger policies: eval-half false activations against test hit rate"
        f"</title>\n{_STYLE}\n"
        f'<rect class="bg" width="{_WIDTH}" height="{height}"/>'
    ]
    if not runs.test or not any(runs.eval.values()):
        out.append(
            f'<text class="ink" x="{_WIDTH / 2:.1f}" y="{height / 2:.1f}" '
            f'text-anchor="middle">{PENDING}</text>'
        )
        return "\n".join(out) + "\n</svg>\n"

    legend = (("mean5", "mean5 (current)"), ("mean", "mean 1-3"), ("max", "max"),
              ("vote", "vote"))
    for index, (kind, label) in enumerate(legend):
        at = _LEFT + index * 140
        out.append(_mark(kind, at, 16, label))
        out.append(f'<text class="ink" x="{at + 10}" y="20">{label}</text>')

    configured = next(iter(runs.test.values())).metrics["threshold"]
    ringed = {point(_CURRENT, threshold_label(configured)), runs.chosen}
    for number, subset in enumerate(SUBSETS):
        base = _HEAD + number * _PANEL
        data: dict[tuple[str, str, int], tuple[float, float]] = {}
        for seed, detected in runs.test.items():
            measured = runs.eval[subset].get(seed)
            if measured is None:
                continue
            for policy in policies.GRID:
                for t in thresholds:
                    label = threshold_label(t)
                    name = point(policy.label, label)
                    data[(policy.label, label, seed)] = (
                        _hit_rate(detected, name),
                        _rate(measured, name),
                    )
        positive = [rate for _, rate in data.values() if rate > 0]
        low = math.floor(math.log10(min(positive))) if positive else 0
        high = max(math.ceil(math.log10(max(positive))) if positive else 1, low + 1)

        def x(hit: float) -> float:
            return _LEFT + hit * (_RIGHT - _LEFT)

        def y(rate: float, base: int = base, low: int = low, high: int = high) -> float:
            if rate <= 0:
                return base + _FLOOR
            return base + _BOTTOM - (math.log10(rate) - low) / (high - low) * (_BOTTOM - _TOP)

        out.append(
            f'<text class="ink" x="{_LEFT}" y="{base + 20}">{subset.capitalize()} eval half: '
            "false activations per scored hour</text>"
        )
        for decade in range(low, high + 1):
            at = y(10.0**decade)
            out.append(
                f'<line class="grid" x1="{_LEFT}" x2="{_RIGHT}" y1="{at:.1f}" y2="{at:.1f}"/>'
            )
            out.append(
                f'<text x="{_LEFT - 8}" y="{at + 4:.1f}" text-anchor="end">'
                f"{format_cell(10.0**decade, max(0, -decade))}</text>"
            )
        out.append(
            f'<text x="{_LEFT - 8}" y="{base + _FLOOR + 4}" text-anchor="end">0 fired</text>'
        )
        for tick in range(6):
            at = x(tick / 5)
            out.append(
                f'<line class="grid" x1="{at:.1f}" x2="{at:.1f}" y1="{base + _TOP}" '
                f'y2="{base + _BOTTOM}"/>'
            )
            out.append(
                f'<text x="{at:.1f}" y="{base + _FLOOR + 22}" text-anchor="middle">'
                f"{tick / 5:.1f}</text>"
            )
        for seed in sorted({k[2] for k in data}):
            line = [
                data[(_CURRENT, threshold_label(t), seed)] for t in sorted(thresholds)
            ]
            run = " ".join(f"{x(h):.1f},{y(r):.1f}" for h, r in line if r > 0)
            out.append(f'<polyline class="line" points="{run}"/>')
        for (label, t, seed), (hit, rate) in sorted(data.items()):
            kind = "mean5" if label == _CURRENT else policies.by_label(label).aggregator
            name = point(label, t)
            out.append(
                _mark(
                    kind,
                    x(hit),
                    y(rate),
                    f"{name} seed {seed}: hit rate {hit:.4f}, {rate:.2f} per scored hour",
                )
            )
            if name in ringed:
                at_x, at_y = x(hit), y(rate)
                out.append(f'<circle class="ring" cx="{at_x:.1f}" cy="{at_y:.1f}" r="8"/>')
    out.append(
        f'<text class="ink" x="{(_LEFT + _RIGHT) / 2:.1f}" y="{height - 6}" '
        'text-anchor="middle">Test hit rate (continuous stream). Rings: mean5@0.85 and '
        "the selected point.</text>"
    )
    return "\n".join(out) + "\n</svg>\n"
