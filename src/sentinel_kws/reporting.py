"""Rendering results records as the tables the README publishes.

Split from :mod:`sentinel_kws.results`, which owns the record itself. The two halves
answer different questions -- "is this record trustworthy?" and "how does a reader
see it?" -- and keeping them in one file made it hard to tell which invariants were
about evidence and which about presentation.

**Aggregates are computed here, never stored.** One record per `(task, seed)`; the
mean and the confidence interval across seeds are derived from those records at
render time. A stored mean is a number a reader cannot check against its inputs,
and a stored mean that disagrees with them is undetectable.

**An unmeasured cell says PENDING and nothing else.** A row with no records still
renders, every cell PENDING, because a row that vanishes when unmeasured makes the
table look complete. `None` and a missing key render identically: "the run did not
produce this" and "there was no run" are both unmeasured, and neither is zero.

numpy and the standard library only, like the schema it renders: the daemon writes
records on device and may need to print them there too.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from statistics import mean as _mean
from statistics import stdev as _stdev
from typing import Any

import numpy as np

from sentinel_kws.config import (
    intervention_config_path,
    load_config,
    to_mapping,
    variant_suffix,
)
from sentinel_kws.data.musan import RECORDED_SUBSETS as MUSAN_SUBSETS
from sentinel_kws.labels import LABELS, NON_COMMAND_INDICES, TARGET_WORDS
from sentinel_kws.results import (
    ResultRecord,
    condition_label,
    record_filename,
    threshold_label,
)
from sentinel_kws.streaming import false_activations_per_hour, poisson_rate_interval

#: What an unmeasured cell says in the README, and nothing else. Never an estimate,
#: never a citation of someone else's number.
PENDING = "PENDING"

#: Confidence level for every interval this module renders.
CONFIDENCE = 0.95

#: How several records for one task may be combined into one cell. `each` is the
#: default for a metric and `unique` for provenance; `mean` has to be asked for by
#: name. There is deliberately no "decide for me" option -- one existed, defaulted to
#: averaging on disagreement, and turned a contradiction between two records into a
#: plausible-looking number.
AGGREGATES: frozenset[str] = frozenset({"each", "unique", "mean", "interval", "n"})

#: Two-sided 95% critical values of Student's t by degrees of freedom. A table
#: rather than a computed quantile because the standard library has no t
#: distribution and this module may not import scipy. A normal quantile would be
#: wrong in the direction that matters: at the three seeds `configs/base.yaml`
#: configures, z=1.96 understates the interval by roughly a factor of two, which
#: would publish a tighter interval than the data supports.
_T_95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
    27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}
_T_95_LARGE = 1.960


def confidence_interval(
    values: Sequence[float], confidence: float = CONFIDENCE
) -> tuple[float, float] | None:
    """Student-t interval on the mean of per-seed values, or None below two seeds.

    `None` rather than a zero-width interval at one seed: a single measurement gives
    no estimate of variance, and an interval of `[x, x]` claims a precision that one
    run cannot support. The renderer shows PENDING for it, which is the truth.
    """
    if confidence != CONFIDENCE:
        raise ValueError(
            f"only {CONFIDENCE} intervals are tabulated, got {confidence}"
        )
    numbers = [float(v) for v in values]
    if len(numbers) < 2:
        return None
    centre = _mean(numbers)
    spread = _stdev(numbers)
    half = _T_95.get(len(numbers) - 1, _T_95_LARGE) * spread / math.sqrt(len(numbers))
    return (centre - half, centre + half)


def binomial_interval(
    successes: int, trials: int, confidence: float = CONFIDENCE
) -> tuple[float, float]:
    """Wilson score interval on a proportion.

    Wilson rather than the normal approximation, which gives a negative lower bound
    for a rate near zero -- a model that almost never leaks is exactly where this
    project wants to be. Wilson rather than Clopper-Pearson, which needs a beta
    quantile this module cannot import.
    """
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError(
            f"a binomial interval needs 0 <= successes <= trials and trials >= 1, got "
            f"{successes} of {trials}"
        )
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = successes / trials
    scale = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / scale
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / scale
    return (max(0.0, centre - half), min(1.0, centre + half))


#: Rate metrics that may only be published beside their denominator, by the metric
#: holding it. A rate without its count is the same error as a false-activation rate
#: without its duration: the reader cannot tell 3 of 23 from 300 of 2300.
RATE_DENOMINATORS: dict[str, str] = {
    "unknown_false_positive_by_snr": "unknown_clips_by_snr",
}

#: Rates per unit time that may only be published beside the duration they are per,
#: by the column holding it. One duration serves every threshold in a record, so
#: this is checked per table rather than per condition.
DURATION_DENOMINATORS: dict[str, str] = {
    "#rate_per_scored_hour": "#scored_hours",
    "#rate_interval": "#scored_hours",
    "#breakdown_rate": "#scored_hours",
}


def _unknown_fp_interval(record: ResultRecord, condition: str) -> tuple[float, float] | None:
    """Binomial interval on the `_unknown_` false-positive rate at one condition.

    Derived from the stored rate and count, never stored itself. The successes are
    recovered as rate x count and must come out integral; one that does not means
    the rate was not measured over that count, and rendering an interval on it would
    publish a precision nobody measured.
    """
    rate_metric = "unknown_false_positive_by_snr"
    rate = record.metrics.get(rate_metric, {}).get(condition)
    trials = record.metrics.get(RATE_DENOMINATORS[rate_metric], {}).get(condition)
    if rate is None and trials is None:
        return None
    if rate is None or trials is None:
        raise ValueError(
            f"{record.task} at {condition!r} has a rate of {rate} over a count of "
            f"{trials}; an interval needs both"
        )
    successes = float(rate) * int(trials)
    if abs(successes - round(successes)) > 1e-6:
        raise ValueError(
            f"{record.task} at {condition!r}: a rate of {rate} is not a whole number of "
            f"clips out of {trials}"
        )
    return binomial_interval(round(successes), int(trials))


_PROVENANCE: dict[str, Callable[[ResultRecord], Any]] = {
    "@source": record_filename,
    "@task": lambda r: r.task,
    "@kind": lambda r: r.kind,
    # Short SHA plus an explicit marker when the tree was dirty: a cell showing a
    # clean SHA for a dirty run overstates reproducibility.
    "@commit": lambda r: r.provenance.git_commit[:7]
    + ("-dirty" if r.provenance.git_dirty else ""),
    "@dirty": lambda r: r.provenance.git_dirty,
    "@device": lambda r: r.provenance.device.description,
    "@backend": lambda r: r.provenance.device.backend,
    "@threads": lambda r: r.provenance.device.threads,
    "@backend_version": lambda r: r.provenance.runtime.backend_version,
    "@torch": lambda r: r.provenance.runtime.torch,
    "@timestamp": lambda r: r.provenance.timestamp,
    "@duration": lambda r: r.duration_seconds,
    "@seed": lambda r: r.provenance.seed,
    "@input_hash": lambda r: r.provenance.input_hash[:12],
    "@config_hash": lambda r: r.provenance.config_hash[:12],
    "@notes": lambda r: r.notes or None,
}

#: Derived values by name. A key may carry an argument after its first dot --
#: `#unknown_fp_interval.5` calls the registered function with `"5"` -- so a
#: per-condition value needs one entry here rather than one per configured condition,
#: and a condition added to the config appears without touching this table.
def _count_at(record: ResultRecord, threshold: str) -> int | None:
    count = record.metrics.get("count_by_threshold", {}).get(threshold)
    return None if count is None else int(count)


def _rate_per_scored_hour(record: ResultRecord, threshold: str) -> float | None:
    """Activations per hour of scored audio at one threshold; None if unmeasured there.

    Over `scored_seconds`, never `audio_seconds`: the trigger cannot fire during the
    first 1.4 s of a file, and dividing by time in which nothing could happen gives
    a lower rate than the trigger has.
    """
    count = _count_at(record, threshold)
    if count is None:
        return None
    return false_activations_per_hour(count, float(record.metrics["scored_seconds"]))


def _rate_interval(record: ResultRecord, threshold: str) -> tuple[float, float] | None:
    """Poisson interval on the per-scored-hour rate at one threshold."""
    count = _count_at(record, threshold)
    if count is None:
        return None
    return poisson_rate_interval(count, float(record.metrics["scored_seconds"]), CONFIDENCE)


def _labels(record: ResultRecord, threshold: str) -> str | None:
    """Which labels fired at one threshold, most frequent first: `on 31, go 12`.

    `none` for a measured zero, so it does not read as PENDING. Ties break on the
    label, so two renders of one record cannot differ.
    """
    by_label = record.metrics.get("labels_by_threshold", {}).get(threshold)
    if by_label is None:
        return None
    ordered = sorted(by_label.items(), key=lambda item: (-int(item[1]), item[0]))
    return ", ".join(f"{label} {int(n)}" for label, n in ordered if n) or "none"


def _fired(record: ResultRecord, argument: str) -> int | None:
    """How often one word fired at one threshold; `argument` is `0.85:on`.

    A word missing from a measured threshold is 0, not PENDING. Records written
    before the counts were stored densely omit the words that never fired, and the
    validator (labels within the command set, summing to the count) leaves zero as
    the only thing an absence there can mean.
    """
    threshold, _, word = argument.rpartition(":")
    by_label = record.metrics.get("labels_by_threshold", {}).get(threshold)
    return None if by_label is None else int(by_label.get(word, 0))


def _configured(record: ResultRecord) -> str:
    """The trigger threshold the source run was configured with, as a sweep label."""
    return threshold_label(record.provenance.config["stream"]["threshold"])


def _at_configured(record: ResultRecord, metric: str) -> Any:
    return record.metrics.get(metric, {}).get(_configured(record))


def _breakdown_rate(record: ResultRecord) -> float:
    return false_activations_per_hour(
        int(_at_configured(record, "count_by_threshold")),
        float(record.metrics["scored_seconds"]),
    )


def _argmax_share(record: ResultRecord) -> float:
    return 100.0 * int(record.metrics["argmax_windows"]) / int(record.metrics["windows"])


def _genre_count(record: ResultRecord, genre: str) -> int:
    return int(_at_configured(record, "genre_count_by_threshold")[genre])


def _genre_hours(record: ResultRecord, genre: str) -> float:
    return float(record.metrics["genres"][genre]["scored_seconds"]) / 3600.0


def _genre_rate(record: ResultRecord, genre: str) -> float | str:
    """`none fired` for a zero count: this table carries no interval (see
    `GENRE_COLUMNS`), and a zero count is a bound, never a rate of zero."""
    count = _genre_count(record, genre)
    if not count:
        return "none fired"
    return false_activations_per_hour(
        count, float(record.metrics["genres"][genre]["scored_seconds"])
    )


def _hits(record: ResultRecord, threshold: str) -> int | None:
    hits = record.metrics.get("hits_by_threshold", {}).get(threshold)
    return None if hits is None else int(hits)


def _hit_rate(record: ResultRecord, threshold: str) -> float | None:
    hits = _hits(record, threshold)
    return None if hits is None else hits / int(record.metrics["clips"])


def _hit_interval(record: ResultRecord, threshold: str) -> tuple[float, float] | None:
    """Wilson interval on one record's hit rate: the clips are the trials."""
    hits = _hits(record, threshold)
    return None if hits is None else binomial_interval(hits, int(record.metrics["clips"]))


#: Rows of a `confusion` matrix that are command words, in `LABELS` order: the clips
#: a detection can hit, and so the denominator command-only accuracy shares with it.
_COMMAND_ROWS = tuple(i for i in range(len(LABELS)) if i not in NON_COMMAND_INDICES)


def _matrix(record: ResultRecord) -> np.ndarray:
    return np.asarray(record.metrics["confusion"], dtype=np.int64)


def _class_recall(record: ResultRecord, label: str) -> float | None:
    """Recall of one class; None for a class the plan held none of, never zero."""
    matrix, index = _matrix(record), LABELS.index(label)
    total = int(matrix[index].sum())
    return int(matrix[index, index]) / total if total else None


def _command_clips(record: ResultRecord) -> int:
    return int(_matrix(record)[list(_COMMAND_ROWS)].sum())


def _command_accuracy(record: ResultRecord) -> float:
    """Command clips classified as their own word, over command clips.

    Pooled rather than a mean of per-class recalls, because pooled is what shares
    the detection hit rate's denominator -- the same command clips -- and comparing
    the two is the reason this number exists. `_silence_` and `_unknown_` are left
    out on both sides: neither can fire.
    """
    matrix = _matrix(record)
    return sum(int(matrix[i, i]) for i in _COMMAND_ROWS) / _command_clips(record)


def _command_macro(record: ResultRecord) -> float | None:
    """Mean recall over the ten command words, each word weighted equally; None
    when a word has no clips, since a mean over nine is not a mean over ten."""
    recalls = [_class_recall(record, LABELS[i]) for i in _COMMAND_ROWS]
    return None if None in recalls else _mean(recalls)


_DERIVED: dict[str, Callable[..., Any]] = {
    # Derived, never stored: a reader can check these against the count and the
    # duration in the same record.
    "#audio_hours": lambda r: float(r.metrics["audio_seconds"]) / 3600.0,
    "#scored_hours": lambda r: float(r.metrics["scored_seconds"]) / 3600.0,
    "#rate_per_scored_hour": _rate_per_scored_hour,
    "#rate_interval": _rate_interval,
    "#labels": _labels,
    "#fired": _fired,
    "#unknown_fp_interval": _unknown_fp_interval,
    "#configured": _configured,
    "#at_configured": _at_configured,
    "#breakdown_rate": _breakdown_rate,
    "#argmax_share": _argmax_share,
    "#genre_tracks": lambda r, g: int(r.metrics["genres"][g]["tracks"]),
    "#genre_hours": _genre_hours,
    "#genre_count": _genre_count,
    "#genre_rate": _genre_rate,
    "#hit_rate": _hit_rate,
    "#hit_interval": _hit_interval,
    "#gap_scored_hours": lambda r: float(r.metrics["gap_scored_seconds"]) / 3600.0,
    "#class_recall": _class_recall,
    "#command_clips": _command_clips,
    "#command_accuracy": _command_accuracy,
    "#command_macro": _command_macro,
}


def _value(record: ResultRecord, key: str) -> Any:
    if key.startswith("@"):
        return _PROVENANCE[key](record)
    # Split on the first dot only. A condition label is itself dotted at a fractional
    # SNR (`2.5`), and splitting on every dot would look up `2` and render PENDING.
    name, dotted, argument = key.partition(".")
    if key.startswith("#"):
        return _DERIVED[name](record, argument) if dotted else _DERIVED[name](record)
    target: Any = record.metrics
    for part in (name, argument) if dotted else (name,):
        if not isinstance(target, Mapping) or part not in target:
            return None
        target = target[part]
    return target


# --- markdown rendering -------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One column of a README table.

    `key` is a dotted path into `metrics` (`accuracy_by_snr.clean`), an
    `@`-prefixed provenance key, or a `#`-prefixed derived value. Provenance and
    derived columns exist so a Source cell, or a rate, is generated from the record
    that supplied the row rather than typed next to it where it can come to name
    something else.

    `aggregate` says how several records for one task combine: `each` (every record's
    value, in seed order, equal or not), `unique` (every distinct value, so a
    disagreement between records is surfaced rather than resolved), `mean`,
    `interval`, or `n` (how many records). Unset, it is `unique` for a provenance key
    and `each` for anything else.

    **A per-seed measurement is `each`, never `unique`.** Three seeds firing 19, 27
    and 27 times once rendered as `19 / 27` beside a Seed cell of `0 / 1 / 2`, which
    reads as two seeds, or as seed 2 missing. `unique` is for a value every record
    should share -- a corpus, a duration, a clip count -- where a second value is a
    contradiction to show, not a seed to line up.

    **The default is deliberately not an average.** Averaging has to be asked for. A
    column that averaged whatever it was handed would render two records reporting
    23180 and 91234 parameters as their mean -- a number describing no run that
    happened -- and the reader would have no way to tell it apart from a number that
    was measured. `unique` shows both and leaves the contradiction visible.
    """

    header: str
    key: str
    precision: int | None = None
    aggregate: str | None = None

    def __post_init__(self) -> None:
        if self.aggregate is None:
            default = "unique" if self.key.startswith("@") else "each"
            object.__setattr__(self, "aggregate", default)
        if self.key.startswith("@") and self.key not in _PROVENANCE:
            raise ValueError(
                f"unknown provenance column {self.key!r}; known keys are "
                f"{sorted(_PROVENANCE)}"
            )
        if self.key.startswith("#") and self.key.partition(".")[0] not in _DERIVED:
            raise ValueError(
                f"unknown derived column {self.key!r}; known keys are {sorted(_DERIVED)}"
            )
        if self.aggregate not in AGGREGATES:
            raise ValueError(f"unknown aggregate {self.aggregate!r}")


@dataclass(frozen=True)
class Row:
    """One row of a README table, bound to the task whose records fill it.

    A row whose task has no records still renders, with every cell `PENDING`. That
    is the point: an unmeasured row that vanishes from the table reads as a table
    with nothing missing.
    """

    label: str
    task: str
    columns: tuple[Column, ...] = field(default_factory=tuple)


def format_cell(value: Any, precision: int | None = None) -> str:
    """Render one value, or `PENDING` when there is nothing to render.

    `None` and a missing key render identically, on purpose: "the run did not
    produce this metric" and "there was no run" are both unmeasured, and both must
    read as unmeasured rather than as zero.
    """
    if value is None:
        return PENDING
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{precision}f}" if precision is not None else repr(float(value))
    if isinstance(value, (list, tuple)):
        return ", ".join(format_cell(v, precision) for v in value)
    return str(value)


def _format_interval(bounds: tuple[float, float] | None, precision: int | None) -> str:
    if bounds is None:
        return PENDING
    low, high = bounds
    return f"[{format_cell(low, precision)}, {format_cell(high, precision)}]"


def _distinct(cells: Iterable[str]) -> list[str]:
    """Rendered cells with duplicates dropped, in the order the records came in."""
    seen: list[str] = []
    for cell in cells:
        if cell not in seen:
            seen.append(cell)
    return seen


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _combine_intervals(present: Sequence[Any], column: Column) -> str:
    """One cell for an `interval` column.

    Two shapes reach here. A derived key such as `#rate_interval` carries a
    ready-made interval per record -- a Poisson bound on that record's own count --
    and several records mean several intervals, every one of which is rendered.
    A plain metric key carries one number per record, and the interval is the spread
    across those numbers.

    Rendering only the first of several ready-made intervals is what this replaces:
    three false-activation measurements of one task showed as one interval, with
    nothing to indicate the other two existed. That is the failure the evidence rule
    exists to prevent, and it was sitting in the project's headline metric.
    """
    intervals = [v for v in present if isinstance(v, tuple)]
    if intervals and len(intervals) != len(present):
        raise ValueError(
            f"column {column.header!r} mixes ready-made intervals with plain values; "
            "one record's interval cannot be pooled with another record's point value"
        )
    if intervals:
        return " / ".join(_format_interval(bounds, column.precision) for bounds in intervals)
    return _format_interval(confidence_interval(present), column.precision)


def _combine(values: Sequence[Any], column: Column) -> str:
    """Reduce one column's per-record values to one cell."""
    present = [v for v in values if v is not None]
    if not present:
        return PENDING
    if column.aggregate == "n":
        return str(len(present))
    if column.aggregate == "interval":
        return _combine_intervals(present, column)
    if column.aggregate == "mean":
        if not all(_is_number(v) for v in present):
            raise ValueError(
                f"column {column.header!r} cannot average non-numeric values"
            )
        return format_cell(_mean(float(v) for v in present), column.precision)
    cells = [format_cell(v, column.precision) for v in present]
    if column.aggregate == "each":
        return " / ".join(cells)
    # `unique`: a disagreement is shown rather than hidden, because two records
    # reporting different parameter counts is information, and their average is a
    # number neither of them measured.
    return " / ".join(_distinct(cells))


def _by_task(records: Iterable[ResultRecord]) -> dict[str, list[ResultRecord]]:
    """Records grouped by task, refusing a task that pools two records for one seed.

    Every column's `mean`/`interval`/`n` aggregate treats one record as one
    independent observation; a second record at a seed a task has already seen
    would be silently averaged in as a fourth seed, biasing the mean toward
    whichever seed got rerun. A record with no seed (`None`) is not checked here --
    an unseeded measurement, like a false-activation pass over a named audio
    source, may legitimately have several.

    A kind marked `RecordKind.repeatable_per_seed` is exempt, not merely tolerated:
    `reproduction` is reproduced on purpose, possibly several times, and none of
    that is a numeric aggregate anywhere -- `reproduction_note` renders one
    sentence per record instead. The check and the renderer have to agree on which
    of these a kind is; letting a kind declare it, rather than naming a task here,
    is what keeps them from drifting apart again.

    Raising here, in the one function every table and `iter_pending` call groups
    through, catches it regardless of which column or table renders the pooled
    task first.
    """
    grouped: dict[str, list[ResultRecord]] = {}
    seen_seeds: dict[str, dict[int, ResultRecord]] = {}
    for record in records:
        seed = record.provenance.seed
        if seed is not None and not record.record_kind.repeatable_per_seed:
            by_seed = seen_seeds.setdefault(record.task, {})
            earlier = by_seed.get(seed)
            if earlier is not None:
                raise ValueError(
                    f"task {record.task!r} has two records for seed {seed}: "
                    f"{earlier.filename} and {record.filename}. Pooling both would "
                    "silently bias the mean toward the repeated seed; if the second "
                    "run is a genuine reproduction of the first, its kind should "
                    "declare repeatable_per_seed, not share this task's aggregation."
                )
            by_seed[seed] = record
        grouped.setdefault(record.task, []).append(record)
    return grouped


def _cells(row: Row, columns: Sequence[Column], group: Sequence[ResultRecord]) -> list[str]:
    """One row's cells, from its records in seed order, so the values in an `each`
    cell line up with the Seed cell beside them. Unseeded records keep their order."""
    group = sorted(group, key=lambda r: (r.provenance.seed is None, r.provenance.seed or 0))
    return [
        _combine([_value(r, column.key) for r in group], column)
        for column in (row.columns or tuple(columns))
    ]


def _check_denominators(columns: Sequence[Column], rows: Sequence[Row]) -> None:
    """Refuse a table that publishes a rate at some condition without its count there.

    Per condition, not per metric: a count column at `clean` does not make a rate at
    `5` checkable.
    """
    keys = {c.key for row in rows for c in (row.columns or tuple(columns))}
    for key in sorted(keys):
        metric, dotted, condition = key.partition(".")
        count = RATE_DENOMINATORS.get(metric)
        needed = f"{count}.{condition}" if dotted else count
        if count is not None and needed not in keys:
            raise ValueError(
                f"table renders {key!r} without {needed!r}: a rate published without "
                "its denominator cannot be checked"
            )
        duration = DURATION_DENOMINATORS.get(metric)
        if duration is not None and duration not in keys:
            raise ValueError(
                f"table renders {key!r} without {duration!r}: a false-activation rate "
                "without its measurement duration cannot be checked"
            )


def markdown_table(
    columns: Sequence[Column],
    rows: Sequence[Row],
    records: Iterable[ResultRecord],
    label_header: str = "Metric",
) -> str:
    """Render rows as the markdown table the README consumes.

    Generated rather than typed, so a README number cannot drift from the records
    behind it. Every requested row appears whether or not a record exists for it; a
    row with no records renders as `PENDING` across the board, because a row that
    disappears when unmeasured makes the table look complete.

    All records sharing a task are aggregated, not deduplicated: three per-seed
    records become one row carrying a mean and an interval computed here, from them.
    """
    _check_denominators(columns, rows)
    grouped = _by_task(records)
    header = [label_header, *(c.header for c in columns)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        cells = _cells(row, columns, grouped.get(row.task, ()))
        lines.append("| " + " | ".join([row.label, *cells]) + " |")
    return "\n".join(lines)


def iter_pending(
    columns: Sequence[Column],
    rows: Sequence[Row],
    records: Iterable[ResultRecord],
) -> Iterator[tuple[str, str]]:
    """Yield `(row label, column header)` for every cell that is still unmeasured.

    So a phase can be checked for what it has not measured without parsing the
    rendered table, and so "everything is measured" is a testable claim rather than
    an impression.
    """
    grouped = _by_task(records)
    for row in rows:
        group = grouped.get(row.task, ())
        for column, cell in zip(
            row.columns or tuple(columns), _cells(row, columns, group), strict=True
        ):
            if cell == PENDING:
                yield (row.label, column.header)


# --- the README tables --------------------------------------------------------
#
# Defined here rather than typed into README.md, so a cell cannot claim a number
# that no record supports. Every one renders as PENDING until a run produces the
# records it names -- which is the correct rendering today, and why these
# definitions carry no numbers at all.

#: Task names records must use to land in a README row. A results script takes its
#: task from here rather than inventing a string, because a task name that matches
#: no row writes a record no table ever shows.
TASK_ACCURACY = "accuracy"
TASK_SNR_SWEEP = "snr-sweep"
TASK_LATENCY_PYTORCH = "latency-pytorch"
TASK_LATENCY_ONNX = "latency-onnx"
TASK_EXPORT_PARITY = "export-parity"
TASK_ACCURACY_REPRODUCTION = "accuracy-reproduction"
TASK_CONFUSION = "confusion"

ACCURACY_COLUMNS: tuple[Column, ...] = (
    Column(header="Params", key="parameters", aggregate="unique"),
    Column(header="Test accuracy", key="test_accuracy", precision=4, aggregate="mean"),
    Column(header="95% interval", key="test_accuracy", precision=4, aggregate="interval"),
    Column(header="Seeds", key="@seed", aggregate="unique"),
    Column(header="Runs", key="@seed", aggregate="n"),
    Column(header="Commit", key="@commit", aggregate="unique"),
)

ACCURACY_ROWS: tuple[Row, ...] = (Row(label="DS-CNN", task=TASK_ACCURACY),)


#: Command-only isolated accuracy, per seed, from each seed's `confusion` record. The
#: per-class recalls include the two classes that never fire, so the matrix's
#: twelve-class trace can be read off the same row.
CONFUSION_COLUMNS: tuple[Column, ...] = (
    Column(header="Command clips", key="#command_clips", aggregate="unique"),
    Column(header="Command-only accuracy", key="#command_accuracy", precision=4),
    Column(header="Macro mean, ten commands", key="#command_macro", precision=4),
    *(
        Column(header=label, key=f"#class_recall.{label}", precision=4)
        for label in LABELS
    ),
    Column(header="Seed", key="@seed"),
    Column(header="Commit", key="@commit", aggregate="unique"),
)

CONFUSION_ROWS: tuple[Row, ...] = (Row(label="DS-CNN", task=TASK_CONFUSION),)


def check_confusion(records: Iterable[ResultRecord]) -> None:
    """Refuse a `confusion` record that is not the evaluation it stands beside.

    Two links, both exact. Its trace over its sum must be its seed's `accuracy`
    record's `test_accuracy`: `sentinel confusion` evaluates the plan training scored
    test on, so anything else is a different checkpoint or a different plan. Its
    command rows must hold the clips the seed's `detection` record streamed, word by
    word: command-only accuracy is published beside the hit rate as the same clips
    scored two ways, and that is only true if they are the same clips.

    A missing counterpart is refused too, not skipped: an unchecked matrix rendered
    beside checked numbers would look exactly as trustworthy as they do.
    """
    materialised = tuple(records)
    index = {(r.task, r.provenance.seed): r for r in materialised}
    for record in materialised:
        if record.kind != "confusion":
            continue
        variant = record.task.removeprefix(TASK_CONFUSION)
        seed = record.provenance.seed
        accuracy = index.get((TASK_ACCURACY + variant, seed))
        detection = index.get((TASK_DETECTION + variant, seed))
        if accuracy is None or detection is None:
            missing = TASK_ACCURACY if accuracy is None else TASK_DETECTION
            raise ValueError(
                f"{record.filename} has no {missing + variant!r} record at seed {seed} to "
                "be checked against; a confusion matrix renders only beside both"
            )
        matrix = _matrix(record)
        top1 = int(np.trace(matrix)) / int(matrix.sum())
        if top1 != float(accuracy.metrics["test_accuracy"]):
            raise ValueError(
                f"{record.filename} has top-1 {top1!r}, but {accuracy.filename} recorded "
                f"{accuracy.metrics['test_accuracy']!r}: the matrix is not the evaluation "
                "training recorded"
            )
        rows = {LABELS[i]: int(matrix[i].sum()) for i in _COMMAND_ROWS}
        streamed = {w: int(n) for w, n in detection.metrics["clips_by_word"].items()}
        if rows != streamed:
            raise ValueError(
                f"{record.filename} holds command clips {rows}, but {detection.filename} "
                f"streamed {streamed}: isolated and streaming accuracy would not be over "
                "the same clips"
            )


def _date_only(timestamp: str) -> str:
    """`YYYY-MM-DD` from an ISO 8601 timestamp, parsed rather than sliced."""
    return datetime.fromisoformat(timestamp).date().isoformat()


def reproduction_note(records: Iterable[ResultRecord]) -> str:
    """Whether the pipeline reproduces from a seed, as a sentence derived from a
    `reproduction`-task record and the accuracy record its `reference_source`
    names.

    Rendered, not typed, from both records' own provenance: the dates and the
    commits come from the records being rendered, so the sentence cannot claim a
    reproduction the two records do not back, or name a date neither carries.
    `KIND_REPRODUCTION` only ever reaches `results/` when `sentinel reproduce`
    found both deltas exactly zero -- there is nothing left for this function to
    check beyond locating the record it names.
    """
    materialised = tuple(records)
    by_filename = {record.filename: record for record in materialised}
    reproductions = [r for r in materialised if r.task == TASK_ACCURACY_REPRODUCTION]
    if not reproductions:
        return (
            f"Reproduction across a rerun is {PENDING}: no committed record compares "
            "two accuracy runs of the same seed."
        )

    sentences = []
    for reproduction in sorted(reproductions, key=lambda r: r.provenance.timestamp):
        reference_name = reproduction.metrics["reference_source"]
        reference = by_filename.get(reference_name)
        if reference is None:
            raise ValueError(
                f"{reproduction.filename} names reference_source {reference_name!r}, "
                "which is not among the records being rendered"
            )
        sentences.append(
            f"seed {reproduction.provenance.seed} reproduced bit-for-bit between "
            f"{_date_only(reference.provenance.timestamp)} "
            f"(commit {reference.provenance.git_commit[:7]}) and "
            f"{_date_only(reproduction.provenance.timestamp)} "
            f"(commit {reproduction.provenance.git_commit[:7]})"
        )
    return "Reproduction: " + "; ".join(sentences) + "."

LATENCY_COLUMNS: tuple[Column, ...] = (
    Column(header="Device", key="@device", aggregate="unique"),
    Column(header="Threads", key="@threads", aggregate="unique"),
    Column(header="Runtime version", key="@backend_version", aggregate="unique"),
    Column(header="p50 (ms)", key="p50_ms", precision=2, aggregate="mean"),
    Column(header="p95 (ms)", key="p95_ms", precision=2, aggregate="mean"),
    Column(header="p99 (ms)", key="p99_ms", precision=2, aggregate="mean"),
    Column(header="Source", key="@source", aggregate="unique"),
)

LATENCY_ROWS: tuple[Row, ...] = (
    Row(label="PyTorch", task=TASK_LATENCY_PYTORCH),
    Row(label="ONNX Runtime", task=TASK_LATENCY_ONNX),
)

def false_activation_task(subset: str) -> str:
    """The task a false-activation record for one MUSAN subset is filed under.

    One task per subset, so each gets its own filename and its own rows: a pooled
    "MUSAN rate" would be an average weighted by how many hours each subset happens
    to hold, describing no audio anyone listens to. The music groups
    (`music-vocals` and so on) are tasks of their own for the same reason.
    """
    if subset not in MUSAN_SUBSETS:
        raise ValueError(f"unknown MUSAN subset {subset!r}; expected one of {MUSAN_SUBSETS}")
    return f"false-activation-musan-{subset}"


def _false_activation_columns(label: str) -> tuple[Column, ...]:
    return (
        Column(
            header="Scored audio (h)", key="#scored_hours", precision=2, aggregate="unique"
        ),
        Column(header="Count", key=f"count_by_threshold.{label}"),
        Column(
            header="Rate (per scored h)", key=f"#rate_per_scored_hour.{label}", precision=2
        ),
        Column(
            header="95% interval",
            key=f"#rate_interval.{label}",
            precision=2,
            aggregate="interval",
        ),
        Column(header="Fired as", key=f"#labels.{label}"),
    )


def false_activation_rows(thresholds: Sequence[float]) -> tuple[Row, ...]:
    """One row per subset per threshold in `eval.threshold_sweep`.

    Built from the config, like the SNR sweep's columns, so a threshold added there
    gets a row instead of a measured count with nowhere to appear.

    The duration column is on every row, not stated once above the table. CLAUDE.md:
    a false-activation rate without its measurement duration is not reportable, and a
    row quoted on its own must still carry it. It is the *scored* duration -- the
    header says so -- because "per hour of audio" and "per hour of scored audio" are
    different numbers and a reader will assume the first.
    """
    return tuple(
        Row(
            label=f"{subset} @ {threshold_label(threshold)}",
            task=false_activation_task(subset),
            columns=_false_activation_columns(threshold_label(threshold)),
        )
        for subset in MUSAN_SUBSETS
        for threshold in thresholds
    )


def _false_activation_label_columns(label: str) -> tuple[Column, ...]:
    return (
        Column(
            header="Scored audio (h)", key="#scored_hours", precision=2, aggregate="unique"
        ),
        Column(header="Count", key=f"count_by_threshold.{label}"),
        *(Column(header=word, key=f"#fired.{label}:{word}") for word in TARGET_WORDS),
    )


def false_activation_label_rows(thresholds: Sequence[float]) -> tuple[Row, ...]:
    """The sweep table's rows, broken down by command word, one column each.

    Every word has a column, so one that never fired reads `0` rather than being
    left out of a "Fired as" list, where never fired and not recorded look alike.
    """
    return tuple(
        Row(
            label=f"{subset} @ {threshold_label(threshold)}",
            task=false_activation_task(subset),
            columns=_false_activation_label_columns(threshold_label(threshold)),
        )
        for subset in MUSAN_SUBSETS
        for threshold in thresholds
    )


FALSE_ACTIVATION_LABEL_COLUMNS: tuple[Column, ...] = _false_activation_label_columns("1")

#: Headers of the sweep table. Every row supplies its own keys, at its threshold.
FALSE_ACTIVATION_COLUMNS: tuple[Column, ...] = _false_activation_columns("1")

#: Where each subset's numbers came from: the audio, both durations, the runtime.
FALSE_ACTIVATION_SOURCE_COLUMNS: tuple[Column, ...] = (
    Column(header="Corpus", key="audio_corpus", aggregate="unique"),
    Column(header="Version", key="audio_version", aggregate="unique"),
    Column(header="Files", key="audio_files", aggregate="unique"),
    Column(header="Audio (h)", key="#audio_hours", precision=2, aggregate="unique"),
    Column(header="Scored audio (h)", key="#scored_hours", precision=2, aggregate="unique"),
    Column(header="Configured threshold", key="threshold", aggregate="unique"),
    Column(header="Archive MD5 (publisher)", key="audio_archive_md5", aggregate="unique"),
    Column(header="Archive SHA-256 (local)", key="audio_archive_sha256", aggregate="unique"),
    Column(header="Runtime", key="@backend"),
    Column(header="Runtime version", key="@backend_version"),
    Column(header="Threads", key="@threads"),
    Column(header="Commit", key="@commit"),
    Column(header="Source", key="@source"),
)

FALSE_ACTIVATION_SOURCE_ROWS: tuple[Row, ...] = tuple(
    Row(label=subset, task=false_activation_task(subset)) for subset in MUSAN_SUBSETS
)

#: The held-out side of the MUSAN music split (`data.music_split`), as a subset name.
#: Its records are derived by `sentinel heldout` from a music run's detail file.
HELDOUT_SUBSET = "music-heldout"


def heldout_task() -> str:
    return f"false-activation-musan-{HELDOUT_SUBSET}"


def _heldout_columns(label: str) -> tuple[Column, ...]:
    return (
        Column(header="Tracks", key="audio_files", aggregate="unique"),
        *_false_activation_columns(label),
        Column(header="on", key=f"#fired.{label}:on"),
        Column(header="Seed", key="@seed"),
    )


def heldout_rows(thresholds: Sequence[float]) -> tuple[Row, ...]:
    """One row per threshold. The only music rate a model trained on MUSAN music
    can be judged by: every other music row includes tracks it may have heard."""
    return tuple(
        Row(
            label=f"{HELDOUT_SUBSET} @ {threshold_label(t)}",
            task=heldout_task(),
            columns=_heldout_columns(threshold_label(t)),
        )
        for t in thresholds
    )


HELDOUT_COLUMNS: tuple[Column, ...] = _heldout_columns("1")


TASK_DETECTION = "detection"


def detection_task(split: str) -> str:
    """`detection` for the test split, `detection-<split>` for any other.

    Its own task per split, because one task per seed is what `_by_task` allows: a
    validation record filed under `detection` collides with the test record at its
    seed, or, at a seed the test side lacks, renders as a test number.
    """
    return TASK_DETECTION if split == "test" else f"{TASK_DETECTION}-{split}"


def _detection_columns(label: str, mean: bool = False) -> tuple[Column, ...]:
    """`mean` adds the 3-seed mean hit rate, the quantity the threshold rule reads."""
    averaged: tuple[Column, ...] = ()
    if mean:
        averaged = (
            Column(
                header="Mean hit rate", key=f"#hit_rate.{label}", precision=4, aggregate="mean"
            ),
        )
    return (
        Column(header="Clips", key="clips", aggregate="unique"),
        Column(header="Hits", key=f"hits_by_threshold.{label}"),
        Column(header="Hit rate", key=f"#hit_rate.{label}", precision=4),
        *averaged,
        Column(
            header="95% interval",
            key=f"#hit_interval.{label}",
            precision=4,
            aggregate="interval",
        ),
        Column(header="Substitutions", key=f"substitutions_by_threshold.{label}"),
        Column(header="Misses", key=f"misses_by_threshold.{label}"),
        Column(header="Gap firings", key=f"gap_fires_by_threshold.{label}"),
        Column(
            header="Gap scored (h)", key="#gap_scored_hours", precision=2, aggregate="unique"
        ),
        Column(header="Seed", key="@seed"),
    )


def detection_rows(thresholds: Sequence[float], split: str = "test") -> tuple[Row, ...]:
    """One row per threshold of the sweep, the false-activation table's other half.

    Each seed's interval is its own Wilson interval over the clips, shown side by
    side: the clips are one fixed set, so the spread between seeds is the model's,
    and pooling the seeds into one binomial would hide it.
    """
    return tuple(
        Row(
            label=f"{split} @ {threshold_label(t)}",
            task=detection_task(split),
            columns=_detection_columns(threshold_label(t), mean=split != "test"),
        )
        for t in thresholds
    )


DETECTION_COLUMNS: tuple[Column, ...] = _detection_columns("1")
VAL_DETECTION_COLUMNS: tuple[Column, ...] = _detection_columns("1", mean=True)


#: The word and subsets `sentinel breakdown` has been run for. A subset listed here
#: renders PENDING until its breakdown record exists.
BREAKDOWN_WORD = "on"
BREAKDOWN_SUBSETS = ("music-instrumental", "music-vocals", "speech")


def breakdown_task(subset: str, word: str = BREAKDOWN_WORD) -> str:
    return f"false-activation-breakdown-musan-{subset}-{word}"


#: Where a subset's recordings sit in one word's posterior, and how its firings at
#: the configured threshold spread across recordings. The posterior columns cover
#: every window, fired or not; the firing columns only the threshold.
BREAKDOWN_COLUMNS: tuple[Column, ...] = (
    Column(header="Recordings", key="tracks"),
    Column(header="Scored audio (h)", key="#scored_hours", precision=2, aggregate="unique"),
    Column(header="Windows", key="windows"),
    Column(header="Mean P(word)", key="mean_posterior", precision=3),
    Column(
        header="Recording-mean P, p25", key="track_mean_posterior_quantiles.p25", precision=3
    ),
    Column(header="median", key="track_mean_posterior_quantiles.median", precision=3),
    Column(header="p75", key="track_mean_posterior_quantiles.p75", precision=3),
    Column(header="Windows with word as argmax", key="argmax_windows"),
    Column(header="Argmax share (%)", key="#argmax_share", precision=1),
    Column(header="Threshold", key="#configured"),
    Column(header="Firings", key="#at_configured.count_by_threshold"),
    Column(header="Rate (per scored h)", key="#breakdown_rate", precision=1),
    Column(header="Recordings firing", key="#at_configured.tracks_firing_by_threshold"),
    Column(
        header="Fewest recordings holding half",
        key="#at_configured.tracks_for_half_by_threshold",
    ),
    Column(header="Commit", key="@commit"),
    Column(header="Source", key="@source"),
)

BREAKDOWN_ROWS: tuple[Row, ...] = tuple(
    Row(label=f"{subset} / {BREAKDOWN_WORD}", task=breakdown_task(subset))
    for subset in BREAKDOWN_SUBSETS
)

#: The per-genre table carries no interval, on purpose. A Poisson interval treats
#: every firing as independent, and they are not: firings cluster within recordings
#: (the breakdown table's "fewest recordings holding half"), so the interval would
#: be too narrow, most of all for a genre of a handful of tracks. Genres also
#: overlap -- MUSAN lists several per track and a track counts under each -- so the
#: rows are not independent of one another either.
GENRE_COLUMNS: tuple[Column, ...] = (
    Column(header="Tracks", key="#genre_tracks"),
    Column(header="Scored audio (h)", key="#genre_hours"),
    Column(header="Threshold", key="#configured"),
    Column(header="Firings", key="#genre_count"),
    Column(header="Rate (per scored h)", key="#genre_rate"),
)


def genre_rows(records: Iterable[ResultRecord]) -> tuple[Row, ...]:
    """One row per genre per music breakdown, highest rate first.

    Built from the records because the genres are MUSAN's, not config's. A music
    subset with no breakdown record still gets one row, PENDING across.
    """
    rows: list[Row] = []
    grouped = _by_task(records)
    for subset in (s for s in BREAKDOWN_SUBSETS if s.startswith("music")):
        task = breakdown_task(subset)
        found = grouped.get(task, ())
        if not found:
            rows.append(Row(label=f"{subset} / {PENDING}", task=task))
            continue
        genres = {g for r in found for g in r.metrics["genres"]}
        ranked = sorted(
            genres,
            key=lambda g: (
                -max(_genre_count(r, g) / _genre_hours(r, g) for r in found),
                g,
            ),
        )
        rows += [
            Row(
                label=f"{subset} / {genre}",
                task=task,
                columns=(
                    Column(header="Tracks", key=f"#genre_tracks.{genre}"),
                    Column(
                        header="Scored audio (h)", key=f"#genre_hours.{genre}", precision=2
                    ),
                    Column(header="Threshold", key="#configured"),
                    Column(header="Firings", key=f"#genre_count.{genre}"),
                    Column(
                        header="Rate (per scored h)", key=f"#genre_rate.{genre}", precision=1
                    ),
                ),
            )
            for genre in ranked
        ]
    return tuple(rows)


#: The two genres the breakdown prose sets side by side: the one the `on` firings
#: concentrate in, and a large one where they almost do not. Named here, read from
#: the records; which way the comparison comes out is the records' to say.
GENRE_HIGH, GENRE_LOW = "westernart", "hiphop"


def breakdown_note(records: Iterable[ResultRecord]) -> str:
    """The breakdown and genre tables read as prose, including the correction.

    Each claim the prose makes about direction -- vocal tracks of one genre firing
    more than instrumental ones while the pooled groups go the other way, `on`
    being one seed's word rather than every seed's -- is computed here and the
    sentence carrying it appears only while the records bear it out. A typed
    correction would stand even after a rerun had unmade it.
    """
    materialised = tuple(records)
    grouped = _by_task(materialised)
    word = BREAKDOWN_WORD
    found = {s: grouped.get(breakdown_task(s), ()) for s in BREAKDOWN_SUBSETS}
    if not all(found.values()):
        return f"The `{word}` breakdown is {PENDING}: no committed breakdown record."
    inst, voc, speech = (found[s][0] for s in BREAKDOWN_SUBSETS)
    seeds = sorted({r.provenance.seed for group in found.values() for r in group})
    seed = seeds[0]
    label = _configured(inst)
    q = inst.metrics["track_mean_posterior_quantiles"]

    def rate(record: ResultRecord, genre: str) -> float:
        return _genre_count(record, genre) / _genre_hours(record, genre)

    def f(value: float, precision: int) -> str:
        return format_cell(value, precision)

    pooled = _breakdown_rate(inst), _breakdown_rate(voc)
    within = rate(inst, GENRE_HIGH), rate(voc, GENRE_HIGH)
    reverses = pooled[0] > pooled[1] and within[1] > within[0]
    heading = (
        f"**For seed {seed}, `{word}` sits high across all of the music, and it splits by "
        "genre, not by vocals.**" if reverses else
        f"**For seed {seed}, `{word}` sits high across all of the music.**"
    )
    paragraphs = [
        f"{heading}\nOn instrumental tracks the mean posterior for `{word}` is "
        f"{f(inst.metrics['mean_posterior'], 3)} over every window, fired or not. The "
        f"median track sits at {f(q['median'], 3)} and the middle half at "
        f"{f(q['p25'], 3)} to {f(q['p75'], 3)}. `{word}` is the most probable class in "
        f"{f(_argmax_share(inst), 1)}% of all windows. On the speech subset the mean is "
        f"{f(speech.metrics['mean_posterior'], 3)} and the share is "
        f"{f(_argmax_share(speech), 1)}%. The firings at {label} are the upper tail of a "
        "distribution that sits high across the whole subset, not isolated spikes on a "
        f"few tracks: {_at_configured(inst, 'tracks_firing_by_threshold')} of the "
        f"{inst.metrics['tracks']} instrumental tracks fire `{word}` at least once, and it "
        f"takes {_at_configured(inst, 'tracks_for_half_by_threshold')} of them to account "
        "for half the firings.",
        f"At {label}, instrumental western art music fires `{word}` {f(within[0], 1)} "
        f"times per scored hour against {f(rate(inst, GENRE_LOW), 1)} on instrumental "
        f"hip-hop. Western art music *with* vocals fires "
        f"{'more still' if within[1] > within[0] else 'less'}, at {f(within[1], 1)}.",
    ]

    if reverses:
        music = {r.provenance.seed: r
                 for r in grouped.get(false_activation_task("music-vocals"), ())}
        plain = {r.provenance.seed: r
                 for r in grouped.get(false_activation_task("music-instrumental"), ())}

        def word_rate(record: ResultRecord, fired: str) -> float:
            return _fired(record, f"{label}:{fired}") / float(record.metrics["scored_seconds"])

        sung = [w for w in ("yes", "right") if seed in music and seed in plain
                and word_rate(music[seed], w) > word_rate(plain[seed], w)]
        sung_clause = (
            f" {' and '.join(f'`{w}`' for w in sung)} "
            f"{'do' if len(sung) > 1 else 'does'} fire more on vocal tracks, which is "
            f"consistent with sung words being heard, but that says nothing about `{word}`."
            if sung else ""
        )
        paragraphs.append(
            "**Correction.** An earlier version of this section read the gap between "
            f"instrumental tracks ({f(pooled[0], 1)} per scored hour) and vocal tracks "
            f"({f(pooled[1], 1)}) as evidence that `{word}` is a decision boundary "
            "something in the music crosses, separate from words being sung. It also "
            "claimed the vocals split ruled out an artifact of how the tracks were grouped. "
            "Both readings were wrong. Within western art music the direction reverses: "
            f"vocal tracks fire more than instrumental ones ({f(within[1], 1)} against "
            f"{f(within[0], 1)}). The pooled gap comes from the groups' genre mix. Western "
            f"art music is {f(_genre_hours(inst, GENRE_HIGH), 2)} of the instrumental "
            f"group's {f(_value(inst, '#scored_hours'), 2)} scored hours, but only "
            f"{f(_genre_hours(voc, GENRE_HIGH), 2)} of the vocal group's "
            f"{f(_value(voc, '#scored_hours'), 2)}.{sung_clause} These records do not say "
            f"what in western art music raises the `{word}` posterior."
        )
    else:
        paragraphs.append(
            "**Correction.** An earlier version of this section was corrected on the "
            "strength of a reversal within western art music that these records no longer "
            "show; the correction is withdrawn until it is re-derived."
        )

    others = sorted(r.provenance.seed for r in grouped.get(false_activation_task("music"), ())
                    if r.provenance.seed not in seeds)
    top = {}
    for record in grouped.get(false_activation_task("music"), ()):
        fired = record.metrics["labels_by_threshold"][label]
        top[record.provenance.seed] = sorted(fired, key=lambda w: (-fired[w], w))[:2]
    elsewhere = {tuple(top[s]) for s in others}
    if others and len(elsewhere) == 1 and word not in top[others[0]] and word == top[seed][0]:
        first, second = top[others[0]]
        paragraphs.append(
            f"**The breakdown and genre tables are seed {seed} only, and `{word}` is seed "
            f"{seed}'s failure, not the architecture's.** {_seed_list(others).capitalize()} "
            f"fail on `{first}` and `{second}` instead, and `{word}` is not among their two "
            "most frequent words: see \"Fired as\" in the held-out table and the per-subset "
            "table further down. Music fires every seed; which word it fires as changes "
            f"with the seed. Neither table has been derived for {_seed_list(others)}."
        )
    else:
        paragraphs.append(
            f"**The breakdown and genre tables are seed {seed} only.** Neither table has "
            f"been derived for {_seed_list(others) if others else 'any other seed'}."
        )
    paragraphs.append(
        f"The breakdown below is derived from seed {seed}'s per-recording detail file by "
        "`sentinel breakdown`, which writes a record of its own."
    )
    return "\n\n".join(paragraphs)


EXPORT_PARITY_COLUMNS: tuple[Column, ...] = (
    Column(header="Checkpoint seed", key="@seed", aggregate="unique"),
    Column(header="Max abs diff", key="max_abs_diff", precision=6, aggregate="unique"),
    Column(header="Windows", key="windows", aggregate="unique"),
    Column(header="Notes", key="@notes", aggregate="unique"),
    Column(header="Commit", key="@commit", aggregate="unique"),
    Column(header="Source", key="@source", aggregate="unique"),
)

EXPORT_PARITY_ROWS: tuple[Row, ...] = (Row(label="DS-CNN", task=TASK_EXPORT_PARITY),)


def snr_sweep_columns(
    sweep: Sequence[float | None],
    metric: str = "accuracy_by_snr",
    precision: int | None = 4,
    aggregate: str = "mean",
) -> tuple[Column, ...]:
    """Columns for one SNR-sweep metric, one per condition in the configured sweep.

    Built from `eval.snr_db_sweep` rather than written out, so adding a condition to
    the config adds a column instead of leaving a measured number with nowhere to
    appear. Labels come from `condition_label`, the function that names the measured
    keys, so a column cannot spell `-5` as `-5.0` and render PENDING beside a run
    that measured it. `metric` may be a derived `#` key, which receives the label.
    """
    return tuple(
        Column(
            header=condition_label(snr),
            key=f"{metric}.{condition_label(snr)}",
            precision=precision,
            aggregate=aggregate,
        )
        for snr in sweep
    )


def snr_sweep_rows(sweep: Sequence[float | None]) -> tuple[Row, ...]:
    """The rows of the sweep table.

    The false-positive row is not an extra: top-1 accuracy over a twelve-class set
    that is 90% command words barely moves when the model starts answering "yes" to
    unknown speech, and it is that behaviour, not top-1, that the deployed trigger
    exhibits. Published beside the accuracy it was measured with, so the two cannot
    be quoted from different runs.

    The rate's interval is a Student-t interval across the seeds, as in the accuracy
    table. A per-seed binomial interval describes a different quantity from the mean
    rate it would sit beside -- three of them rendered in one cell state the
    sampling precision of three runs and say nothing about the number published --
    and pooling the seeds into one binomial would claim a precision the run-to-run
    spread contradicts. The within-seed sampling floor is reported as prose by
    :func:`sampling_floor_note`, from the same records.

    The count is `unique`, not averaged: every seed evaluates the same split, so
    seeds disagreeing on it is a bug to show rather than a spread to average away.
    """
    return (
        Row(
            label="Accuracy",
            task=TASK_SNR_SWEEP,
            columns=snr_sweep_columns(sweep, "accuracy_by_snr"),
        ),
        Row(
            label="_unknown_ false-positive rate",
            task=TASK_SNR_SWEEP,
            columns=snr_sweep_columns(sweep, "unknown_false_positive_by_snr"),
        ),
        Row(
            label="_unknown_ false-positive 95% interval",
            task=TASK_SNR_SWEEP,
            columns=snr_sweep_columns(
                sweep, "unknown_false_positive_by_snr", aggregate="interval"
            ),
        ),
        Row(
            label="_unknown_ clips",
            task=TASK_SNR_SWEEP,
            columns=snr_sweep_columns(
                sweep, "unknown_clips_by_snr", precision=None, aggregate="unique"
            ),
        ),
    )


def sampling_floor_note(records: Iterable[ResultRecord]) -> str:
    """The within-seed binomial sampling floor, as a sentence for the README.

    Rendered rather than typed, like every other number the README carries: it is
    derived from the rate and the count in the committed records and moves when they
    do. It says what the Student-t interval in the table cannot -- how precise one
    seed's rate is on its own -- so a reader can see which of the two sources of
    spread dominates, and at how many conditions. Whether seed variance wins is
    counted here, never asserted.
    """
    floors: dict[str, list[float]] = {}
    rates: dict[str, list[float]] = {}
    counts: set[int] = set()
    for record in records:
        if record.task != TASK_SNR_SWEEP:
            continue
        for condition, rate in record.metrics["unknown_false_positive_by_snr"].items():
            bounds = _unknown_fp_interval(record, condition)
            if bounds is None:
                continue
            floors.setdefault(condition, []).append((bounds[1] - bounds[0]) / 2)
            rates.setdefault(condition, []).append(float(rate))
            counts.add(int(record.metrics["unknown_clips_by_snr"][condition]))
    if not floors:
        return (
            f"The within-seed sampling floor is {PENDING}: no committed record measures "
            "the _unknown_ false-positive rate."
        )

    floor = {name: max(widths) * 100.0 for name, widths in floors.items()}
    spread = {
        name: (max(values) - min(values)) * 100.0 for name, values in rates.items()
    }
    seeds = max(len(values) for values in rates.values())
    widest = max(spread, key=lambda name: spread[name])
    narrowest = min(spread, key=lambda name: spread[name])
    beaten = sum(1 for name in spread if spread[name] > 2 * floor[name])
    clips = " / ".join(str(n) for n in sorted(counts))
    tightest, loosest = min(floor.values()), max(floor.values())
    return (
        f"{clips} `_unknown_` clips put a binomial sampling floor of ±{tightest:.2f} "
        f"to ±{loosest:.2f} points on one seed's rate (Wilson, 95%). Across "
        f"{seeds} {_plural(seeds, 'seed')} the rates span {spread[narrowest]:.2f} "
        f"points at {narrowest} and {spread[widest]:.2f} points at {widest}, "
        f"exceeding that floor's width at {beaten} of {len(spread)} "
        f"{_plural(len(spread), 'condition')}."
    )


#: A variant suffix as `config.variant_suffix` writes one, at the end of a task.
_VARIANT_IN_TASK = re.compile(r"-music[0-9.]+$")


def check_variants(records: Iterable[ResultRecord]) -> None:
    """Refuse a record whose task does not carry the variant its own config names.

    The task decides which row a record lands in, so a music-trained run filed under
    the baseline's task would render as a fourth baseline seed -- or, at a seed the
    baseline already has, as nothing at all after `_by_task` refused it.
    """
    for record in records:
        named = _VARIANT_IN_TASK.search(record.task)
        expected = variant_suffix(record.provenance.config)
        if (named.group(0) if named else "") != expected:
            raise ValueError(
                f"{record.filename} is filed under task {record.task!r}, but its config "
                f"names variant {expected or 'baseline'!r}"
            )


def _per_variant(rows: Sequence[Row], variants: Sequence[str]) -> tuple[Row, ...]:
    """Each row once per variant, side by side, the baseline's label unchanged."""
    return tuple(
        replace(row, label=f"{row.label} [{v[1:]}]" if v else row.label, task=row.task + v)
        for row in rows
        for v in variants
    )


def tradeoff_table(
    records: Iterable[ResultRecord], thresholds: Sequence[float], variants: Sequence[str]
) -> str:
    """Held-out music rate beside hit rate, per threshold and variant.

    The two halves come from different records, `sentinel heldout` and `sentinel
    detection`, so this joins two rows' cells rather than one row's. A variant that
    lowers the music rate only by firing less shows up here as a lower hit rate at
    the same threshold, and two variants can be compared at matched hit rate.
    """
    grouped = _by_task(records)
    header = [
        "Threshold",
        "Held-out scored (h)",
        "Held-out rate (per scored h)",
        "Held-out seeds",
        "Clips",
        "Hit rate",
        "Detection seeds",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for threshold in thresholds:
        label = threshold_label(threshold)
        heldout = (
            Column(header="", key="#scored_hours", precision=2, aggregate="unique"),
            Column(header="", key=f"#rate_per_scored_hour.{label}", precision=2),
            Column(header="", key="@seed"),
        )
        detected = (
            Column(header="", key="clips", aggregate="unique"),
            Column(header="", key=f"#hit_rate.{label}", precision=4),
            Column(header="", key="@seed"),
        )
        _check_denominators(heldout, [Row(label="", task="", columns=heldout)])
        for variant in variants:
            cells = []
            for task, columns in ((heldout_task(), heldout), (TASK_DETECTION, detected)):
                row = Row(label="", task=task + variant, columns=columns)
                cells += _cells(row, columns, grouped.get(row.task, ()))
            name = f"{label} [{variant[1:]}]" if variant else label
            lines.append("| " + " | ".join([name, *cells]) + " |")
    return "\n".join(lines)


TASK_THRESHOLD_SELECTION = "threshold-selection"

TASK_POLICY_SELECTION = "policy-selection"
POLICY_CRITERIA_NAME = "policy-criteria.json"


def policy_false_activation_task(subset: str, half: str) -> str:
    return f"false-activation-policy-musan-{subset}-{half}"


def policy_detection_task(split: str) -> str:
    return "detection-policy" if split == "test" else f"detection-policy-{split}"



def _mean_hit_rate(metrics: Mapping[str, Any], key: str, label: str) -> str:
    """A selection record's 3-seed mean hit rate at one threshold, from its counts."""
    hits = metrics[key][label]
    return f"{sum(hits) / (len(hits) * metrics['clips']):.4f}"


def threshold_selection(records: Iterable[ResultRecord], variants: Sequence[str]) -> str:
    """The rule's outcome as a sentence, then each model's rows at its threshold.

    The table puts every criterion's per-seed numbers in one row per model, taken
    from the same records the tables above render, at the threshold the selection
    record names -- so the criteria are read off one row, not looked up in four
    tables at a threshold a reader carries over by hand.
    """
    materialised = tuple(records)
    grouped = _by_task(materialised)
    checks = (
        (heldout_task(), "#scored_hours", "#rate_per_scored_hour"),
        (TASK_DETECTION, None, "#hit_rate"),
        (false_activation_task("speech"), "#scored_hours", "#rate_per_scored_hour"),
        (false_activation_task("noise"), "#scored_hours", "#rate_per_scored_hour"),
    )
    header = [
        "Model @ threshold",
        "Held-out scored (h)",
        "Held-out rate (per scored h)",
        "Test hit rate",
        "Speech scored (h)",
        "Speech rate (per scored h)",
        "Noise scored (h)",
        "Noise rate (per scored h)",
        "Seeds",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]

    def filled(name: str, text: str) -> None:
        lines.append("| " + " | ".join([name, *[text] * (len(header) - 1)]) + " |")

    def row(name: str, variant: str, label: str) -> None:
        cells = []
        for task, hours, rate in checks:
            columns: tuple[Column, ...] = (
                Column(header="", key=f"{rate}.{label}", precision=2 if hours else 4),
            )
            if hours:
                columns = (Column(header="", key=hours, precision=2, aggregate="unique"),
                           *columns)
            cells += _cells(Row(label="", task=task + variant, columns=columns), columns,
                            grouped.get(task + variant, ()))
        seeds = (Column(header="", key="@seed"),)
        cells += _cells(Row(label="", task=TASK_DETECTION + variant, columns=seeds),
                        seeds, grouped.get(TASK_DETECTION + variant, ()))
        lines.append("| " + " | ".join([f"{name} @ {label}", *cells]) + " |")

    notes = []
    for variant in (v for v in variants if v):
        found = [r for r in materialised if r.task == TASK_THRESHOLD_SELECTION + variant]
        if len(found) > 1:
            raise ValueError(
                f"{len(found)} records for {TASK_THRESHOLD_SELECTION + variant!r}: "
                f"{[r.filename for r in found]}; one threshold per model"
            )
        name = f"[{variant[1:]}]"
        if not found:
            notes.append(f"The {name} threshold is {PENDING}: no committed selection record.")
            filled("baseline", PENDING)
            filled(name, PENDING)
            continue
        m = found[0].metrics
        reference, selected = m["reference_threshold"], m["selected_threshold"]

        bar = _mean_hit_rate(m, "baseline_hits_by_threshold", reference)
        seeds = " / ".join(str(s) for s in m["seeds"])
        if selected is None:
            notes.append(
                f"Applied to {len(m['source_records'])} validation records (seeds {seeds}, "
                f"{m['clips']} clips each): no threshold's 3-seed mean validation hit rate "
                f"reaches the baseline's {bar} at {reference}, so {name} fails."
            )
        else:
            notes.append(
                f"Applied to {len(m['source_records'])} validation records (seeds {seeds}, "
                f"{m['clips']} clips each): the baseline keeps {reference}; {name} takes "
                f"{selected}, the highest threshold whose 3-seed mean validation hit rate, "
                f"{_mean_hit_rate(m, 'variant_hits_by_threshold', selected)}, is at least the "
                f"baseline's {bar} at {reference}. Source: `{found[0].filename}`."
            )
        row("baseline", "", reference)
        if selected is None:
            filled(name, "none qualifies")
        else:
            row(name, variant, selected)
    return " ".join(notes) + "\n\n" + "\n".join(lines)


# --- the README's opening -----------------------------------------------------
#
# `sentinel report --check` guards what sits between markers and nothing else, so
# the opening's numbers render here rather than being typed above the tables they
# summarise. Each figure is formatted exactly as the table it comes from formats it,
# so a reader can find it verbatim further down.

_ANCHOR_ACCURACY = "#classification-accuracy-12-class-speaker-disjoint-test-split"
_ANCHOR_FALSE_ACTIVATION = "#false-activations-on-continuous-non-command-audio"
_ANCHOR_LATENCY = "#end-to-end-streaming-latency"
_ANCHOR_SELECTION = "#follow-up-one-threshold-per-model-chosen-on-validation"
_ANCHOR_OUTCOME = "#outcome-music-as-_unknown_-is-not-adopted"


def _cell(group: Sequence[ResultRecord], key: str, precision: int | None = None,
          aggregate: str | None = None) -> str:
    column = Column(header="", key=key, precision=precision, aggregate=aggregate)
    return _combine([_value(r, key) for r in group], column)


def _by_seed(group: Sequence[ResultRecord], key: str) -> dict[int, float]:
    values = {r.provenance.seed: _value(r, key) for r in group}
    return {seed: float(v) for seed, v in values.items() if v is not None}


def _span(values: Iterable[float], precision: int) -> str:
    """`low–high` of per-seed values. Never a mean: the tables show each seed, and
    a span is the one summary whose both ends appear in them verbatim."""
    present = list(values)
    if not present:
        return PENDING
    return f"{format_cell(min(present), precision)}–{format_cell(max(present), precision)}"


def _configured_in(group: Sequence[ResultRecord]) -> str:
    """The one threshold these records ran at. Two would make a sentence quoting
    "the configured threshold" describe a run that did not happen."""
    labels = {_configured(r) for r in group}
    if len(labels) > 1:
        raise ValueError(f"records disagree on the configured threshold: {sorted(labels)}")
    return next(iter(labels), PENDING)


def _seeds_above(higher: Mapping[int, float], lower: Mapping[int, float]) -> str:
    """`2 of 3`: seeds, of those both sides measured, where `higher` exceeds `lower`."""
    shared = sorted(set(higher) & set(lower))
    if not shared:
        return PENDING
    return f"{sum(higher[s] > lower[s] for s in shared)} of {len(shared)}"


@dataclass(frozen=True)
class _Streaming:
    """The baseline's streaming hit rates beside its isolated command accuracy."""

    hits: dict[int, float]
    isolated: dict[int, float]
    clips: str

    @property
    def trigger_loses_most(self) -> bool | None:
        """Whether the classifier's isolated error is under half of what the trigger
        misses, worst classifier seed against best trigger seed; None if unmeasured.

        Under half is what makes "most" true: every clip the classifier gets wrong in
        isolation could also be a streaming miss, so the trigger policy accounts for
        at least the rest of the misses. Worst against best so a favourable pairing
        of seeds cannot produce the claim.
        """
        if not self.hits or not self.isolated:
            return None
        error = 1.0 - min(self.isolated.values())
        missed = 1.0 - max(self.hits.values())
        return error < missed / 2


def _streaming(grouped: Mapping[str, Sequence[ResultRecord]], label: str) -> _Streaming:
    detection = grouped.get(TASK_DETECTION, ())
    return _Streaming(
        hits=_by_seed(detection, f"#hit_rate.{label}"),
        isolated=_by_seed(grouped.get(TASK_CONFUSION, ()), "#command_accuracy"),
        clips=_cell(detection, "clips", aggregate="unique"),
    )


_LOSES_MOST = "so the trigger policy, not the classifier, is where most detections are lost"


def detection_note(records: Iterable[ResultRecord]) -> str:
    """The detection table's reading, against command-only isolated accuracy.

    Read against the twelve-class figure it once was, the comparison had two
    denominators: detection counts command clips only, and `_silence_` and
    `_unknown_` are among the easiest classes. Both sides here are the same clips.
    """
    grouped = _by_task(records)
    label = _configured_in(grouped.get(TASK_DETECTION, ()))
    s = _streaming(grouped, label)
    isolated = _span(s.isolated.values(), 4)
    if s.trigger_loses_most is None:
        return (
            f"At {label} the trigger hits {_span(s.hits.values(), 4)} of {s.clips} test "
            f"commands. Command-only accuracy on the same clips in isolation is {isolated}."
        )
    reading = (
        f"The worst seed's isolated error is under half the best seed's streaming miss "
        f"rate, {_LOSES_MOST}."
        if s.trigger_loses_most
        else "The worst seed's isolated error is not under half the best seed's "
        "streaming miss rate, so these records do not say which loses more."
    )
    return (
        f"At {label} the trigger hits {_span(s.hits.values(), 4)} of {s.clips} test "
        f"commands. The same {s.clips} clips, classified one at a time, are "
        f"{isolated} correct ([command-only accuracy]({_ANCHOR_ACCURACY})). {reading}"
    )


def headline(records: Iterable[ResultRecord]) -> str:
    """The README's results block: one line per headline figure, each with its
    denominator and a link to the table it is read from.

    The detection line sets the hit rate beside command-only isolated accuracy,
    over the same command clips (`check_confusion` holds them to it). Its
    conclusion is conditional: it appears only while `_Streaming.trigger_loses_most`
    holds, so it cannot outlive the records that support it.
    """
    materialised = tuple(records)
    grouped = _by_task(materialised)
    accuracy = grouped.get(TASK_ACCURACY, ())
    detection = grouped.get(TASK_DETECTION, ())
    speech = grouped.get(false_activation_task("speech"), ())
    music = grouped.get(false_activation_task("music"), ())
    label = _configured_in([*detection, *speech, *music])

    mean = _cell(accuracy, "test_accuracy", 4, "mean")
    lines = [
        f"- **Accuracy, twelve-class:** {mean} on the speaker-disjoint test split, 95% "
        f"interval {_cell(accuracy, 'test_accuracy', 4, 'interval')} over "
        f"{_cell(accuracy, '@seed', aggregate='n')} seeds. [Table]({_ANCHOR_ACCURACY})"
    ]

    s = _streaming(grouped, label)
    clause = f", {_LOSES_MOST}" if s.trigger_loses_most else ""
    lines.append(
        f"- **Streaming detection at {label}:** the trigger hits {_span(s.hits.values(), 4)} "
        f"of {s.clips} test commands played as one continuous stream, against "
        f"{_span(s.isolated.values(), 4)} command-only accuracy on the same clips in "
        f"isolation{clause}. [Table]({_ANCHOR_FALSE_ACTIVATION})"
    )

    speech_rates = _by_seed(speech, f"#rate_per_scored_hour.{label}")
    music_rates = _by_seed(music, f"#rate_per_scored_hour.{label}")
    lines.append(
        f"- **False activations at {label}, MUSAN:** {_span(speech_rates.values(), 2)} per "
        f"scored hour on speech ({_cell(speech, '#scored_hours', 2, 'unique')} h scored) "
        f"and {_span(music_rates.values(), 2)} on music "
        f"({_cell(music, '#scored_hours', 2, 'unique')} h scored); music fires more than "
        f"speech on {_seeds_above(music_rates, speech_rates)} seeds. "
        f"[Table]({_ANCHOR_FALSE_ACTIVATION})"
    )

    onnx = grouped.get(TASK_LATENCY_ONNX, ())
    torch = grouped.get(TASK_LATENCY_PYTORCH, ())
    for key in ("@device", "@threads"):
        if len({_value(r, key) for r in (*onnx, *torch)}) > 1:
            raise ValueError(
                f"latency records disagree on {key}; a headline comparing two runtimes "
                "must compare them on one device at one thread count"
            )

    def timing(group: Sequence[ResultRecord]) -> str:
        return (f"{_cell(group, '@backend_version')}: {_cell(group, 'p50_ms', 2, 'mean')} / "
                f"{_cell(group, 'p99_ms', 2, 'mean')} ms")

    lines.append(
        f"- **Latency, end to end with feature extraction, p50 / p99:** ONNX Runtime "
        f"{timing(onnx)} against PyTorch {timing(torch)}, on "
        f"{_cell((*onnx, *torch), '@device')}, {_cell((*onnx, *torch), '@threads')} "
        f"threads, one run each. [Table]({_ANCHOR_LATENCY})"
    )
    lines.append(f"- {reproduction_note(materialised)} [Records]({_ANCHOR_ACCURACY})")
    return "\n".join(lines)


def headline_outcome(records: Iterable[ResultRecord], variants: Sequence[str]) -> str:
    """The intervention's result in one sentence, at the threshold the selection
    record names -- read from that record, not typed, so the sentence follows the
    rule's output rather than a reading of it.

    Neutral "from ... to": which way the music rate moved is the numbers' to say.
    """
    materialised = tuple(records)
    grouped = _by_task(materialised)
    sentences = []
    for variant in (v for v in variants if v):
        found = [r for r in materialised if r.task == TASK_THRESHOLD_SELECTION + variant]
        if not found:
            sentences.append(
                f"The music-as-`_unknown_` result is {PENDING}: no committed selection record."
            )
            continue
        m = found[0].metrics
        reference, selected = m["reference_threshold"], m["selected_threshold"]
        if selected is None:
            sentences.append(
                "Music as `_unknown_`: no threshold detects at least as well as the "
                f"baseline at {reference} on validation, so it fails."
            )
            continue

        def rates(task: str, label: str) -> dict[int, float]:
            return _by_seed(grouped.get(task, ()), f"#rate_per_scored_hour.{label}")

        heldout = heldout_task()
        above = []
        for subset in ("speech", "noise"):
            task = false_activation_task(subset)
            worst = max(rates(task, reference).values(), default=None)
            mine = rates(task + variant, selected)
            bar = dict.fromkeys(mine, worst)
            above.append(PENDING if worst is None else _seeds_above(mine, bar))
        speech, noise = above
        # Read off the counts: the committed criteria fail the intervention on any
        # seed above the worst baseline seed's speech or noise rate.
        failed = any(c != PENDING and not c.startswith("0 ") for c in above)
        verdict = (
            " That fails the pre-registered no-collateral-damage criterion, so it was "
            f"not adopted ([outcome]({_ANCHOR_OUTCOME}))."
            if failed else ""
        )
        sentences.append(
            f"**Result.** At {selected}, a threshold "
            f"[chosen on validation]({_ANCHOR_SELECTION}) to detect at least as well as "
            f"the baseline at {reference}, held-out music "
            f"false activations go from {_span(rates(heldout, reference).values(), 2)} to "
            f"{_span(rates(heldout + variant, selected).values(), 2)} per scored hour "
            f"({_cell(grouped.get(heldout, ()), '#scored_hours', 2, 'unique')} h scored), "
            f"while speech false activations exceed the worst baseline seed's on "
            f"{speech} seeds, and noise on {noise}.{verdict}"
        )
    return " ".join(sentences)


# --- the pre-registered criteria ----------------------------------------------
#
# The bars were typed into the README before the runs they judge, and they stay
# where they were typed: `manifests/music-criteria.json` holds them as the strings
# that were committed, and the criteria render from it, never from records. A bar
# recomputed from current records would move with any rerun of the baseline, which
# is precisely what a pre-registered bar must not do.

CRITERIA_NAME = "music-criteria.json"


def criteria_path(name: str = CRITERIA_NAME) -> Path:
    """`manifests/<name>`, found by walking up from this file like the configs are,
    so a render from any directory reads the committed bars."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "manifests" / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"could not locate manifests/{name}")


def load_criteria(path: Path | str | None = None) -> dict[str, Any]:
    return json.loads(Path(path or criteria_path()).read_text(encoding="utf-8"))


class CriteriaDrift(ValueError):
    """The baseline records no longer give a bar the criteria file fixed."""


def _bar_now(grouped: Mapping[str, Sequence[ResultRecord]], bar: Mapping[str, Any],
             threshold: str) -> str | None:
    """A bar as the current baseline records would give it, formatted as typed."""
    group = grouped.get(bar["task"], ())
    if not group:
        return None
    precision = bar.get("precision")
    if bar["pick"] in ("unique", "interval"):
        return _cell(group, bar["metric"], precision, bar["pick"])
    values = _by_seed(group, f"{bar['metric']}.{threshold}").values()
    pick = min if bar["pick"] == "min" else max
    return format_cell(pick(values), precision) if values else None


def check_criteria(records: Iterable[ResultRecord], criteria: Mapping[str, Any]) -> None:
    """Refuse to render while the baseline records disagree with a fixed bar.

    The file wins. A disagreement means the records under a bar were rerun or
    replaced since it was committed, and the verdicts above it were reached against
    the old value. The message says so and never suggests editing the file: a bar
    edited to match a rerun is a criterion chosen after the fact.
    """
    grouped = _by_task(records)
    problems = []
    for name, bar in criteria["bars"].items():
        now = _bar_now(grouped, bar, criteria["threshold"])
        # Unmeasured is not drift: a bar with no records under it has nothing to
        # disagree with, and renders its verdicts PENDING.
        if now not in (None, PENDING) and now != bar["value"]:
            problems.append(
                f"{name}: fixed at {bar['value']} before the runs it judges, but the "
                f"current {bar['task']!r} records give {now}"
            )
    if problems:
        raise CriteriaDrift(
            f"{criteria.get('name', CRITERIA_NAME)} is authoritative and the records "
            "have moved: "
            + "; ".join(problems)
            + ". The bars were committed before the runs they judge and are not updated "
            "to follow a rerun. Find out why the baseline records changed."
        )


_COUNT_WORDS = (
    "none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"
)


def _seed_list(seeds: Sequence[int]) -> str:
    """`seed 2`, `seeds 0 and 1`, `seeds 0, 1 and 2`."""
    names = [str(s) for s in seeds]
    joined = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"{_plural(len(names), 'seed')} {joined}"


@dataclass(frozen=True)
class _Judged:
    """One criterion read against its bar."""

    number: int
    name: str
    passed: bool | None
    text: str

    def line(self) -> str:
        state = PENDING if self.passed is None else ("passes" if self.passed else "fails")
        return f"- **{self.number}. {self.name}: {state}.** {self.text}"


def _against(number: int, name: str, values: Mapping[int, float], precision: int,
             bar: str, unit: str, ok: Callable[[float, float], bool], side: str) -> _Judged:
    """Every seed's value against one bar; the failing seeds named, with theirs.

    Compared unrounded against the bar as typed: the bar is the fixed string, and a
    value is judged as measured, not as rounded for display."""
    if not values:
        return _Judged(number, name, None, f"No record yet; the bar is {bar}.")
    shown = " / ".join(format_cell(values[s], precision) for s in sorted(values))
    failing = sorted(s for s, v in values.items() if not ok(v, float(bar)))
    if not failing:
        return _Judged(number, name, True, f"{shown}{unit}, against a bar of {bar}.")
    theirs = " and ".join(format_cell(values[s], precision) for s in failing)
    return _Judged(
        number, name, False,
        f"{_seed_list(failing).capitalize()} at {theirs}{unit}, {side} the bar of {bar} "
        f"(all seeds {shown}).",
    )


def _collateral(number: int, grouped: Mapping[str, Sequence[ResultRecord]],
                criteria: Mapping[str, Any], variant: str, label: str) -> _Judged:
    """Speech and noise against the worst baseline seed's, with what fired on a
    failing seed and whether that seed was also the baseline's worst there."""
    bars = criteria["bars"]
    reference = criteria["threshold"]
    subsets = (("speech", bars["speech_worst"]["value"]),
               ("noise", bars["noise_worst"]["value"]))
    hours = {s: _value(grouped[false_activation_task(s)][0], "#scored_hours")
             for s in ("speech", "music", "noise") if grouped.get(false_activation_task(s))}
    smallest = min(hours, key=lambda s: hours[s]) if len(hours) == 3 else None
    passed: bool | None = True
    parts: list[str] = []
    for subset, bar in subsets:
        group = grouped.get(false_activation_task(subset) + variant, ())
        rates = _by_seed(group, f"#rate_per_scored_hour.{label}")
        if not rates:
            passed = None
            parts = [f"No record yet; the bars are {subsets[0][1]} and {subsets[1][1]}."]
            break
        judged = _against(number, "", rates, 2, bar, " per scored hour",
                          lambda v, b: v <= b, "above")
        if judged.passed:
            parts.append(f"{subset.capitalize()} passes, at {judged.text}")
            continue
        passed = False
        parts.append(f"{subset.capitalize()} fails: {judged.text[0].lower()}{judged.text[1:]}")
        baseline = _by_seed(grouped.get(false_activation_task(subset), ()),
                            f"#rate_per_scored_hour.{reference}")
        worst = max(baseline, key=lambda s: baseline[s]) if baseline else None
        for record in sorted(group, key=lambda r: r.provenance.seed):
            seed = record.provenance.seed
            if rates[seed] <= float(bar):
                continue
            fired = record.metrics["labels_by_threshold"][label]
            word = max(sorted(fired), key=lambda w: fired[w])
            parts.append(f"`{word}` makes up {fired[word]} of seed {seed}'s "
                         f"{_count_at(record, label)} firings.")
            if seed == worst:
                parts.append(f"Seed {seed} was also the worst baseline seed on {subset}.")
        if subset == smallest:
            parts.append(f"{subset.capitalize()} is the smallest of the three MUSAN subsets "
                         f"({format_cell(hours[subset], 2)} scored hours).")
    return _Judged(number, "No collateral damage", passed, " ".join(parts))


def _verdict(judged: Sequence[_Judged], noun: str, opening: str) -> str:
    """The heading and count, then failures first and passes after, each in
    criterion order. The heading is rendered too: typed, it would state a verdict
    the records beneath it might no longer reach."""
    if any(j.passed is None for j in judged):
        head = f"#### Verdict: {PENDING}\n\n{opening}, the verdict is {PENDING}."
    else:
        failed = [j for j in judged if not j.passed]
        total = _COUNT_WORDS[len(judged)]
        head = (
            f"#### Verdict: the {noun} {'fails' if failed else 'passes'}\n\n"
            + (f"{opening}, it fails {_COUNT_WORDS[len(failed)]} of the {total} criteria."
               if failed else f"{opening}, it passes all {total} criteria.")
        )
    ordered = sorted(judged, key=lambda j: (j.passed is not False, j.number))
    return head + "\n\n" + "\n".join(j.line() for j in ordered)


def criteria_intervention(criteria: Mapping[str, Any]) -> str:
    """The four criteria, with the bars as the file holds them and nothing else."""
    bars = {name: bar["value"] for name, bar in criteria["bars"].items()}
    lower = bars["accuracy_interval"].strip("[]").split(",")[0].strip()
    return (
        "1. **Primary.** Every intervention seed's held-out music false-activation rate "
        f"is below the best baseline seed's, {bars['heldout_best']} per scored hour. It "
        f"is measured on the same {bars['heldout_tracks']} held-out tracks, by "
        "`sentinel heldout` under the same manifest hash.\n"
        "2. **Detection.** No intervention seed's hit rate falls below the worst "
        f"baseline seed's, {bars['hit_worst']}.\n"
        "3. **Accuracy.** The intervention's 3-seed test-accuracy interval overlaps or "
        f"sits above the baseline's {bars['accuracy_interval']}. It fails if its upper "
        f"bound is below {lower}.\n"
        "4. **No collateral damage.** Every intervention seed's speech and noise "
        "false-activation rates are at or below the worst baseline seed's for that "
        f"subset: {bars['speech_worst']} per scored hour on speech and "
        f"{bars['noise_worst']} on noise."
    )


def criteria_follow_up(criteria: Mapping[str, Any]) -> str:
    bars = {name: bar["value"] for name, bar in criteria["bars"].items()}
    return (
        "**The criteria,** applied at the variant's selected threshold. Each bar is a "
        f"baseline figure at {criteria['threshold']}, from the tables above. The variant "
        "passes only if all three hold:\n\n"
        "1. Every variant seed's held-out music rate is below the best baseline seed's, "
        f"{bars['heldout_best']} per scored hour.\n"
        "2. Every variant seed's test hit rate is at or above the worst baseline seed's, "
        f"{bars['hit_worst']}.\n"
        "3. Every variant seed's speech and noise rates are at or below the worst "
        f"baseline seed's: {bars['speech_worst']} per scored hour on speech and "
        f"{bars['noise_worst']} on noise."
    )


def _variant_of(variants: Sequence[str]) -> str:
    named = [v for v in variants if v]
    if len(named) != 1:
        raise ValueError(f"the criteria judge one variant, got {named}")
    return named[0]


def _judge_intervention(grouped: Mapping[str, Sequence[ResultRecord]],
                        criteria: Mapping[str, Any], variant: str) -> list[_Judged]:
    """The four criteria read off the variant's records at the configured threshold."""
    label = criteria["threshold"]
    bars = {name: bar["value"] for name, bar in criteria["bars"].items()}

    def rates(task: str, key: str) -> dict[int, float]:
        return _by_seed(grouped.get(task + variant, ()), f"{key}.{label}")

    accuracy = [float(r.metrics["test_accuracy"])
                for r in grouped.get(TASK_ACCURACY + variant, ())]
    bounds = confidence_interval(accuracy)
    lower, upper = (float(b) for b in bars["accuracy_interval"].strip("[]").split(","))
    if bounds is None:
        third = _Judged(3, "Accuracy", None,
                        f"No interval yet; the bar is {bars['accuracy_interval']}.")
    elif bounds[1] >= lower:
        where = "sits above" if bounds[0] >= upper else "overlaps"
        third = _Judged(3, "Accuracy", True, f"The interval {_format_interval(bounds, 4)} "
                                             f"{where} the baseline's "
                                             f"{bars['accuracy_interval']}.")
    else:
        third = _Judged(3, "Accuracy", False, f"The interval {_format_interval(bounds, 4)} "
                                              f"has its upper bound below "
                                              f"{format_cell(lower, 4)}.")
    return [
        _against(1, "Primary", rates(heldout_task(), "#rate_per_scored_hour"), 2,
                 bars["heldout_best"], " per scored hour", lambda v, b: v < b, "not below"),
        _against(2, "Detection", rates(TASK_DETECTION, "#hit_rate"), 4, bars["hit_worst"],
                 "", lambda v, b: v >= b, "below"),
        third,
        _collateral(4, grouped, criteria, variant, label),
    ]


def verdict_intervention(records: Iterable[ResultRecord], criteria: Mapping[str, Any],
                         variants: Sequence[str]) -> str:
    variant = _variant_of(variants)
    judged = _judge_intervention(_by_task(records), criteria, variant)
    return _verdict(judged, "intervention",
                    f"At {criteria['threshold']}, on the `[{variant[1:]}]` rows above")


def _selected(records: Sequence[ResultRecord], variant: str) -> str | None:
    """The variant's selected threshold; PENDING with no selection record, None when
    the rule found none."""
    found = [r for r in records if r.task == TASK_THRESHOLD_SELECTION + variant]
    return found[0].metrics["selected_threshold"] if found else PENDING


def _judge_follow_up(grouped: Mapping[str, Sequence[ResultRecord]],
                     criteria: Mapping[str, Any], variant: str,
                     selected: str) -> list[_Judged]:
    """The three follow-up criteria at the threshold the selection record names."""
    bars = {name: bar["value"] for name, bar in criteria["bars"].items()}

    def rates(task: str, key: str) -> dict[int, float]:
        return _by_seed(grouped.get(task + variant, ()), f"{key}.{selected}")

    return [
        _against(1, "Held-out music", rates(heldout_task(), "#rate_per_scored_hour"), 2,
                 bars["heldout_best"], " per scored hour", lambda v, b: v < b, "not below"),
        _against(2, "Test detection", rates(TASK_DETECTION, "#hit_rate"), 4,
                 bars["hit_worst"], "", lambda v, b: v >= b, "below"),
        _collateral(3, grouped, criteria, variant, selected),
    ]


def verdict_follow_up(records: Iterable[ResultRecord], criteria: Mapping[str, Any],
                      variants: Sequence[str]) -> str:
    materialised = tuple(records)
    variant = _variant_of(variants)
    selected = _selected(materialised, variant)
    if selected == PENDING:
        return f"#### Verdict: {PENDING}\n\nNo committed selection record."
    if selected is None:
        return ("#### Verdict: the variant fails\n\nNo threshold qualifies under the rule, "
                "so the variant fails.")
    judged = _judge_follow_up(_by_task(materialised), criteria, variant, selected)
    return _verdict(
        judged, "variant",
        f"The rule selected {selected} for the variant. At {selected}, on the "
        f"`[{variant[1:]}]` row below",
    )


#: The threshold the matched-detection reading is taken at, picked by eye from the
#: test rows. Which is exactly why the section it renders claims no operating point.
MATCHED_READING = 0.5


def matched_detection(records: Iterable[ResultRecord], criteria: Mapping[str, Any],
                      variants: Sequence[str]) -> str:
    """The trade-off table read at one low threshold for the variant against the
    baseline at its configured one, in the precision the table prints."""
    grouped = _by_task(records)
    variant = _variant_of(variants)
    reading, reference = threshold_label(MATCHED_READING), criteria["threshold"]

    def at(task: str, key: str, label: str, precision: int) -> str:
        return _span(_by_seed(grouped.get(task, ()), f"{key}.{label}").values(), precision)

    return (
        f"At {reading} the intervention hits "
        f"{at(TASK_DETECTION + variant, '#hit_rate', reading, 4)}, with held-out music at "
        f"{at(heldout_task() + variant, '#rate_per_scored_hour', reading, 2)} per scored "
        f"hour. The baseline, at its shipped {reference}, hits "
        f"{at(TASK_DETECTION, '#hit_rate', reference, 4)} at "
        f"{at(heldout_task(), '#rate_per_scored_hour', reference, 2)} per scored hour.\n\n"
        "Training on music shifted the posteriors, so one fixed threshold puts the two "
        f"models at different operating points. But {reading} was read off these rows: "
        "test-split detection and held-out music. Choosing it from them would be choosing "
        "an operating point on the evaluation set, so no operating point is claimed here, "
        "and the verdict above stands."
    )


def outcome(records: Iterable[ResultRecord], criteria: Mapping[str, Any],
            variants: Sequence[str]) -> str:
    """The Outcome heading and paragraph, from the follow-up's judgements.

    The heading is rendered with the paragraph: it states the decision, and a typed
    decision would outlast the records that reached it.
    """
    materialised = tuple(records)
    grouped = _by_task(materialised)
    variant = _variant_of(variants)
    selected = _selected(materialised, variant)
    title = "### Outcome: music as `_unknown_`"
    if selected == PENDING:
        return f"{title} is {PENDING}\n\nNo committed selection record."
    if selected is None:
        return (f"{title} is not adopted\n\nNo threshold detects at least as well as the "
                "baseline on validation, so it is not adopted.")
    judged = _judge_follow_up(grouped, criteria, variant, selected)
    if any(j.passed is None for j in judged):
        return f"{title} is {PENDING}\n\nThe follow-up verdict is {PENDING}."
    if all(j.passed for j in judged):
        return (f"{title} is adopted\n\nAt {selected}, a threshold chosen on validation, "
                "it passes every pre-registered criterion of the follow-up.")
    music, detection, collateral = judged
    accuracy = _judge_intervention(grouped, criteria, variant)[2]
    reference = criteria["threshold"]
    bars = {name: bar["value"] for name, bar in criteria["bars"].items()}

    def rates(task: str, label: str) -> dict[int, float]:
        return _by_seed(grouped.get(task, ()), f"#rate_per_scored_hour.{label}")

    before = rates(heldout_task(), reference)
    after = rates(heldout_task() + variant, selected)
    cuts = bool(after and before) and max(after.values()) < min(before.values())
    held = [name for name, j in (("accuracy", accuracy), ("test detection", detection))
            if j.passed]
    holds = f", and holds {' and '.join(held)}" if held else ""
    above = []
    for subset, bar in (("speech", bars["speech_worst"]), ("noise", bars["noise_worst"])):
        mine = rates(false_activation_task(subset) + variant, selected)
        above.append((subset, sum(v > float(bar) for v in mine.values()), len(mine)))
    pushed = [(subset, n, total) for subset, n, total in above if n]
    but = ""
    if pushed:
        (first, n, total), *rest = pushed
        but = (f" But it pushes {first} false activations above the worst baseline seed's "
               f"on {_COUNT_WORDS[n]} of {_COUNT_WORDS[total]} seeds"
               + "".join(f", and {s} on {_COUNT_WORDS[k]}" for s, k, _ in rest) + ".")
    trade = (" It trades music errors for speech errors, and is not adopted."
             if music.passed and above[0][1] else " It is not adopted.")
    return (
        f"{title} is not adopted\n\n"
        "At a threshold chosen on validation to detect at least as well as the baseline, "
        f"music training {'cuts' if cuts else 'moves'} held-out music false activations "
        f"from {_span(before.values(), 2)} to {_span(after.values(), 2)} per scored "
        f"hour{holds}.{but}{trade}"
    )


# --- prose that states a setting or a count -----------------------------------
#
# Sentences in the Results section that carry a number read from a record: the
# stream settings a run was configured with, a file count, a tolerance. Rendered
# for the reason the tables are. A setting typed into prose describes the config
# on the day it was typed, and the records may since have run under another.
# These numbers are settings and counts rather than results, so no table need
# repeat them, and the prose-numbers test does not ask it to.


def _setting(group: Sequence[ResultRecord], section: str, key: str) -> Any:
    """One config value every record in `group` ran with, or None for no records."""
    values = {json.dumps(r.provenance.config[section][key]) for r in group}
    if len(values) > 1:
        raise ValueError(f"records disagree on {section}.{key}: {sorted(values)}")
    return json.loads(next(iter(values))) if values else None


def _seconds(value: float) -> str:
    """A length in seconds as a setting is written: `1.4`, not `1.4000000000000001`."""
    return f"{round(float(value), 6):g}"


def latency_budget(records: Iterable[ResultRecord]) -> str:
    grouped = _by_task(records)
    group = (*grouped.get(TASK_LATENCY_ONNX, ()), *grouped.get(TASK_LATENCY_PYTORCH, ()))
    hop = _setting(group, "stream", "hop_seconds")
    if hop is None:
        return f"The per-window budget is {PENDING}: no committed latency record."
    return (
        f"The hop is {_seconds(hop)} s — a {_seconds(hop * 1000)} ms budget per window — "
        "so divide a runtime's p99 above by it to read the real-time margin; a "
        "millisecond figure alone does not say whether the system keeps up."
    )


def _musan(grouped: Mapping[str, Sequence[ResultRecord]]) -> tuple[ResultRecord, ...]:
    return tuple(r for s in MUSAN_SUBSETS for r in grouped.get(false_activation_task(s), ()))


def scored_note(records: Iterable[ResultRecord]) -> str:
    """The warm-up the scored duration leaves out, from the stream the runs used:
    the trigger's first decision waits for a full smoothing buffer."""
    group = _musan(_by_task(records))
    window = _setting(group, "stream", "window_seconds")
    if window is None:
        warm = PENDING
    else:
        warm = _seconds(
            window + (_setting(group, "stream", "smoothing_windows") - 1)
            * _setting(group, "stream", "hop_seconds")
        )
    return (
        "**Rates are per hour of scored audio, not per hour of recording.** The trigger "
        f"cannot fire until its smoothing buffer is full, which is the first {warm} s of "
        "every file, so that time is left out of the denominator "
        "(`streaming.scored_seconds`). Dividing by total recording time would give a "
        "lower rate than the trigger has. Both durations are in the source table below. "
        "A count of zero is reported as an upper bound, never as a rate of zero."
    )


def vocals_note(records: Iterable[ResultRecord]) -> str:
    grouped = _by_task(records)
    music = _cell(grouped.get(false_activation_task("music"), ()), "audio_files",
                  aggregate="unique")
    bare = _cell(grouped.get(false_activation_task("music-unannotated"), ()), "audio_files",
                 aggregate="unique")
    return (
        "**Music is also split by whether a track has vocals.** MUSAN annotates each "
        f"music track `Y` or `N` for vocals; {bare} of its {music} tracks carry no "
        "annotation and form a third group, so `music-vocals`, `music-instrumental` and "
        "`music-unannotated` add up to `music`, word by word. Compare per-word counts "
        "across groups as rates, against each row's own scored hours: the groups are not "
        "the same size. The groups also differ in genre mix, which the split does not "
        "control for; see the correction below."
    )


def _music_split() -> Mapping[str, Any]:
    """The committed artist split, found like the criteria are."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "manifests" / "musan-music-split.json"
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError("could not locate manifests/musan-music-split.json")


def heldout_note() -> str:
    """The split's own count of tracks it keeps off both sides, read from the
    manifest that defines it rather than restated."""
    excluded = sum(t["split"] == "excluded" for t in _music_split()["tracks"])
    return (
        "**Held-out music.** Training on MUSAN music as `_unknown_` would turn the music "
        "rate into a rate on audio the model has heard. So the music is split by artist "
        "before any training uses it. The split is in `manifests/musan-music-split.json`, "
        "written by `sentinel data musan-split` under a hash rule in "
        "`src/sentinel_kws/data/music_split.py`. It is stratified on western art music "
        "and never reads a firing rate. Its own rows are re-checked in CI. No artist is "
        "on both sides, two spellings of one artist are merged, and the "
        f"{excluded} tracks without an artist are on neither side. The rows below are "
        "summed by `sentinel heldout` from a music run's detail file, over the held-out "
        "tracks alone. A model trained on the other side is judged on these rows only, "
        "against the same tracks under the baseline."
    )


def detection_lengths(records: Iterable[ResultRecord]) -> str:
    """The two lengths a detection run derives from its stream, as it recorded them."""
    group = _by_task(records).get(TASK_DETECTION, ())
    tolerance = _cell(group, "tolerance_seconds", aggregate="unique")
    gap = _cell(group, "gap_seconds", aggregate="unique")
    return (
        "Two lengths come from the stream settings, not from a typed constant. A "
        "detection belongs to a clip if it falls within "
        "`clip + window + (smoothing − 1) × hop` of the clip's start, "
        f"{tolerance} s at the shipped settings: past that point the clip can no longer "
        "reach the trigger. Each gap is that influence plus the cooldown, "
        f"{'also ' if gap == tolerance else ''}{gap} s, so one clip's cooldown ends "
        "exactly when the next clip starts and cannot mask it."
    )


def accuracy_dirty_note(records: Iterable[ResultRecord]) -> str:
    """Which baseline accuracy records carry `git_dirty`, and what they share.

    The explanation of the cause is the investigation's, typed here once; the seeds,
    the commit and the config hash are the records'. Empty when no record is dirty.
    """
    group = sorted(_by_task(records).get(TASK_ACCURACY, ()), key=lambda r: r.provenance.seed)
    if not group:
        return f"Dirty-tree flags on the accuracy records are {PENDING}: no record."
    dirty = [r.provenance.seed for r in group if r.provenance.git_dirty]
    if not dirty:
        return ""
    commits = {r.provenance.git_commit[:7] for r in group}
    hashes = {r.provenance.config_hash[:12] for r in group}
    shared = (
        f" All {_COUNT_WORDS[len(group)]} ran from commit {next(iter(commits))} with config "
        f"hash {next(iter(hashes))}; no source changed between them."
        if len(commits) == len(hashes) == 1 else ""
    )
    return (
        f"{_seed_list(dirty).capitalize()} {'was' if len(dirty) == 1 else 'were'} flagged "
        "git_dirty by a since-fixed bug: the dirtiness check counted the previous seed's "
        f"own results file as an untracked modification.{shared}"
    )


def intervention_intro(records: Iterable[ResultRecord], criteria: Mapping[str, Any],
                       variants: Sequence[str]) -> str:
    """The intervention's share and seeds, from the config its runs recorded."""
    group = _by_task(records).get(TASK_ACCURACY + _variant_of(variants), ())
    share = _setting(group, "augment", "music_unknown_share")
    seeds = sorted(r.provenance.seed for r in group)
    return (
        "The intervention adds the training side of `manifests/musan-music-split.json` to "
        f"`_unknown_`, at a fixed {PENDING if share is None else f'{share:g}'} of that "
        f"class, and retrains {_seed_list(seeds) if seeds else PENDING}. These criteria "
        "were committed before any training code for it existed. Each baseline figure is "
        "quoted from a table above. Unless stated otherwise, everything is at the "
        f"configured threshold of {criteria['threshold']}."
    )


def selection_rule(records: Iterable[ResultRecord], variants: Sequence[str]) -> str:
    """The rule as committed, its seed count and reference threshold read from the
    selection record that applied it."""
    found = [r for r in records if r.task == TASK_THRESHOLD_SELECTION + _variant_of(variants)]
    if found:
        seeds = f"{len(found[0].metrics['seeds'])}-seed"
        reference = found[0].metrics["reference_threshold"]
        grid = _COUNT_WORDS[len(found[0].metrics["baseline_hits_by_threshold"])]
    else:
        seeds = reference = grid = PENDING
    return (
        f"- For each model, take the {seeds} mean validation hit rate at each of the {grid} "
        "thresholds in `eval.threshold_sweep`, from `sentinel detection --split val`. The "
        f"grid is those {grid} and no others.\n"
        f"- The baseline's operating point stays {reference}.\n"
        f"- The variant's is the highest threshold whose {seeds} mean validation hit rate "
        f"is at least the baseline's {seeds} mean validation hit rate at {reference}.\n"
        "- One threshold per model, not per seed: a deployed model gets one threshold.\n"
        "- If no threshold qualifies, the rule says so and the variant fails."
    )


# --- the trade-off figure -----------------------------------------------------
#
# The tradeoff table as a picture, written by `sentinel report` beside the README
# and compared by `--check`, so it is held to the records exactly as the tables are.
# Hand-built SVG with fixed-precision coordinates: a plotting library's output
# varies by version, and a figure `--check` compares must render byte-identically.

_SVG_W, _SVG_H = 720, 430
_PLOT = (78, 20, 700, 340)  # left, top, right, bottom of the log-scaled area
_FLOOR_Y = 372  # the row for measured zeros, which a log axis cannot place

_SVG_STYLE = """<style>
  svg { --surface:#fcfcfb; --ink:#1a1a19; --muted:#5f5e5a; --grid:#e4e3df;
        --s1:#2a78d6; --s2:#eb6834; }
  @media (prefers-color-scheme: dark) {
    svg { --surface:#1a1a19; --ink:#f0efec; --muted:#c3c2b7; --grid:#3a3a37;
          --s1:#3987e5; --s2:#d95926; }
  }
  .bg { fill:var(--surface); } .grid { stroke:var(--grid); stroke-width:1; }
  text { fill:var(--muted); font:12px system-ui,sans-serif; } .ink { fill:var(--ink); }
  .m0 { stroke:var(--s1); fill:var(--s1); } .m1 { stroke:var(--s2); fill:var(--s2); }
  .line { fill:none; stroke-width:2; stroke-linejoin:round; }
  .dash { stroke-dasharray:6 4; } .ring { fill:none; stroke-width:2; }
</style>"""


def tradeoff_svg(
    records: Iterable[ResultRecord],
    thresholds: Sequence[float],
    variants: Sequence[str] | None = None,
) -> str:
    """Held-out music rate (log) against test hit rate: one line per model per seed
    through every threshold, each model's operating point ringed.

    A zero count is drawn on a labelled floor below the axis, never at a small
    positive value: a log axis has no place for zero, and nudging one up would draw
    a rate nobody measured. Lines break across a zero rather than diving to it.
    """
    variants = _default_variants() if variants is None else variants
    materialised = tuple(records)
    grouped = _by_task(materialised)
    labels = [threshold_label(t) for t in thresholds]
    operating = {"": None}
    for r in materialised:
        if r.task.startswith(TASK_THRESHOLD_SELECTION):
            operating[""] = r.metrics["reference_threshold"]
            operating[r.task.removeprefix(TASK_THRESHOLD_SELECTION)] = (
                r.metrics["selected_threshold"]
            )

    # (model index, seed) -> [(threshold, hit rate, rate)], in sweep order.
    series: dict[tuple[int, int], list[tuple[str, float, float]]] = {}
    for index, variant in enumerate(variants):
        detection = grouped.get(TASK_DETECTION + variant, ())
        heldout = grouped.get(heldout_task() + variant, ())
        for label in labels:
            hits = _by_seed(detection, f"#hit_rate.{label}")
            rates = _by_seed(heldout, f"#rate_per_scored_hour.{label}")
            for seed in sorted(set(hits) & set(rates)):
                series.setdefault((index, seed), []).append((label, hits[seed], rates[seed]))

    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_SVG_W} {_SVG_H}" '
        f'width="{_SVG_W}" height="{_SVG_H}" role="img">\n'
        "<title>Held-out music false activations against test hit rate</title>\n"
        f"{_SVG_STYLE}\n"
        f'<rect class="bg" width="{_SVG_W}" height="{_SVG_H}"/>'
    )
    positive = [rate for points in series.values() for _, _, rate in points if rate > 0]
    if not positive:
        return (
            f'{head}\n<text class="ink" x="{_SVG_W / 2:.1f}" y="{_SVG_H / 2:.1f}" '
            f'text-anchor="middle">{PENDING}</text>\n</svg>\n'
        )

    left, top, right, bottom = _PLOT
    low = math.floor(math.log10(min(positive)))
    high = math.ceil(math.log10(max(positive)))

    def x(hit: float) -> float:
        return left + hit * (right - left)

    def y(rate: float) -> float:
        if rate <= 0:
            return _FLOOR_Y
        return bottom - (math.log10(rate) - low) / (high - low) * (bottom - top)

    out = [head]
    for decade in range(low, high + 1):
        at = y(10.0**decade)
        out.append(
            f'<line class="grid" x1="{left}" x2="{right}" y1="{at:.1f}" y2="{at:.1f}"/>'
        )
        out.append(
            f'<text x="{left - 8}" y="{at + 4:.1f}" text-anchor="end">'
            f"{format_cell(10.0**decade, max(0, -decade))}</text>"
        )
    out.append(f'<text x="{left - 8}" y="{_FLOOR_Y + 4}" text-anchor="end">0 fired</text>')
    for tick in range(6):
        at = x(tick / 5)
        out.append(
            f'<line class="grid" x1="{at:.1f}" x2="{at:.1f}" y1="{top}" y2="{bottom}"/>'
        )
        out.append(
            f'<text x="{at:.1f}" y="{_FLOOR_Y + 24}" text-anchor="middle">'
            f"{tick / 5:.1f}</text>"
        )
    out.append(
        f'<text class="ink" x="{(left + right) / 2:.1f}" y="{_SVG_H - 8}" '
        'text-anchor="middle">Test hit rate (continuous stream)</text>'
    )
    out.append(
        f'<text class="ink" transform="translate(16 {(top + bottom) / 2:.1f}) rotate(-90)" '
        'text-anchor="middle">Held-out music false activations per scored hour</text>'
    )

    for (index, _seed), points in sorted(series.items()):
        dash = " dash" if index else ""
        run: list[str] = []
        for _, hit, rate in [*points, ("", 0.0, 0.0)]:  # a trailing zero flushes the run
            if rate > 0:
                run.append(f"{x(hit):.1f},{y(rate):.1f}")
                continue
            if len(run) > 1:
                out.append(f'<polyline class="line m{index}{dash}" points="{" ".join(run)}"/>')
            run = []
        for label, hit, rate in points:
            shape = (
                f'<circle class="m{index}" cx="{x(hit):.1f}" cy="{y(rate):.1f}" r="3.5"/>'
                if index == 0
                else f'<rect class="m{index}" x="{x(hit) - 3.5:.1f}" y="{y(rate) - 3.5:.1f}" '
                'width="7" height="7"/>'
            )
            out.append(shape)
            if label == operating.get(variants[index]):
                out.append(
                    f'<circle class="ring m{index}" cx="{x(hit):.1f}" '
                    f'cy="{y(rate):.1f}" r="8"/>'
                )

    for index, variant in enumerate(variants):
        name = f"[{variant[1:]}]" if variant else "baseline"
        point = operating.get(variant)
        # Top left, which the data leaves empty: a high rate at a low hit rate is
        # the corner no threshold of a working model reaches.
        at = top + 20 + index * 20
        out.append(
            f'<line class="line m{index}{" dash" if index else ""}" x1="{left + 14}" '
            f'x2="{left + 40}" y1="{at - 4}" y2="{at - 4}"/>'
        )
        suffix = f" @ {point}" if point else ""
        out.append(f'<text class="ink" x="{left + 46}" y="{at}">{name}{suffix}</text>')
    out.append(
        f'<text x="{left + 14}" y="{top + 20 + len(variants) * 20}">'
        "ring: operating point, one per seed</text>"
    )
    return "\n".join(out) + "\n</svg>\n"


def _plural(count: int, noun: str) -> str:
    """`seed` or `seeds`, to agree with the count rendered beside it.

    A rendered sentence is prose a reader reads, not a log line: "3 seed(s)" reads
    as a template nobody finished.
    """
    return noun if count == 1 else f"{noun}s"


def _default_variants() -> tuple[str, ...]:
    """The baseline and `configs/music-unknown.yaml`'s variant, read from the file."""
    intervention = load_config(intervention_config_path())
    return ("", variant_suffix(to_mapping(intervention)))


def readme_tables(
    records: Iterable[ResultRecord],
    snr_sweep: Sequence[float | None],
    threshold_sweep: Sequence[float],
    variants: Sequence[str] | None = None,
    criteria: Mapping[str, Any] | None = None,
    policy_criteria: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Every README results section, rendered from the records that exist.

    Keyed by section name. Not all of them are tables: `snr_sweep_floor` is a
    sentence, generated for the same reason the tables are -- a number typed beside
    a table drifts from the records the table is rendered from. A section with no
    records renders a full row of `PENDING`, which is the honest rendering of an
    unmeasured phase.

    `variants` are the task suffixes (`config.variant_suffix`) given rows of their
    own, beside the baseline's, in the tables the intervention's criteria read. By
    default the baseline and `configs/music-unknown.yaml`'s, read from the file
    rather than typed, so the README's rows follow the config that names them.

    `criteria` are the pre-registered bars, by default `manifests/music-criteria.json`.
    Whether the records still give them is :func:`check_criteria`'s question, asked
    by `sentinel report` of the committed records rather than here, where a test's
    invented baseline would disagree with real bars by design.
    """
    if variants is None:
        variants = _default_variants()
    if criteria is None:
        criteria = load_criteria()
    if policy_criteria is None:
        policy_criteria = load_criteria(criteria_path(POLICY_CRITERIA_NAME))
    # Imported here: `policy_report` renders through this module's helpers.
    from sentinel_kws import policy_report

    materialised = tuple(records)
    check_variants(materialised)
    check_confusion(materialised)

    def each(rows: Sequence[Row]) -> tuple[Row, ...]:
        return _per_variant(rows, variants)

    return {
        **policy_report.sections(materialised, policy_criteria, threshold_sweep),
        "headline": headline(materialised),
        "headline_outcome": headline_outcome(materialised, variants),
        "accuracy": markdown_table(
            ACCURACY_COLUMNS, each(ACCURACY_ROWS), materialised, label_header="Model"
        ),
        "confusion": markdown_table(
            CONFUSION_COLUMNS, each(CONFUSION_ROWS), materialised, label_header="Model"
        ),
        "detection_note": detection_note(materialised),
        "snr_sweep": markdown_table(
            snr_sweep_columns(snr_sweep),
            snr_sweep_rows(snr_sweep),
            materialised,
            label_header="SNR (dB)",
        ),
        "snr_sweep_floor": sampling_floor_note(materialised),
        "latency": markdown_table(
            LATENCY_COLUMNS, LATENCY_ROWS, materialised, label_header="Runtime"
        ),
        "false_activation": markdown_table(
            FALSE_ACTIVATION_COLUMNS,
            each(false_activation_rows(threshold_sweep)),
            materialised,
            label_header="Subset @ threshold",
        ),
        "false_activation_labels": markdown_table(
            FALSE_ACTIVATION_LABEL_COLUMNS,
            each(false_activation_label_rows(threshold_sweep)),
            materialised,
            label_header="Subset @ threshold",
        ),
        "false_activation_source": markdown_table(
            FALSE_ACTIVATION_SOURCE_COLUMNS,
            each(FALSE_ACTIVATION_SOURCE_ROWS),
            materialised,
            label_header="Subset",
        ),
        "detection": markdown_table(
            DETECTION_COLUMNS,
            each(detection_rows(threshold_sweep)),
            materialised,
            label_header="Split @ threshold",
        ),
        "detection_val": markdown_table(
            VAL_DETECTION_COLUMNS,
            each(detection_rows(threshold_sweep, split="val")),
            materialised,
            label_header="Split @ threshold",
        ),
        "threshold_selection": threshold_selection(materialised, variants),
        "criteria_intervention": criteria_intervention(criteria),
        "verdict_intervention": verdict_intervention(materialised, criteria, variants),
        "criteria_follow_up": criteria_follow_up(criteria),
        "verdict_follow_up": verdict_follow_up(materialised, criteria, variants),
        "false_activation_heldout": markdown_table(
            HELDOUT_COLUMNS,
            each(heldout_rows(threshold_sweep)),
            materialised,
            label_header="Subset @ threshold",
        ),
        "breakdown_note": breakdown_note(materialised),
        "latency_budget": latency_budget(materialised),
        "scored_note": scored_note(materialised),
        "vocals_note": vocals_note(materialised),
        "heldout_note": heldout_note(),
        "detection_lengths": detection_lengths(materialised),
        "accuracy_dirty_note": accuracy_dirty_note(materialised),
        "intervention_intro": intervention_intro(materialised, criteria, variants),
        "selection_rule": selection_rule(materialised, variants),
        "matched_detection": matched_detection(materialised, criteria, variants),
        "outcome": outcome(materialised, criteria, variants),
        "false_activation_breakdown": markdown_table(
            BREAKDOWN_COLUMNS, BREAKDOWN_ROWS, materialised, label_header="Subset / word"
        ),
        "false_activation_genre": markdown_table(
            GENRE_COLUMNS,
            genre_rows(materialised),
            materialised,
            label_header="Subset / genre",
        ),
        "tradeoff": tradeoff_table(materialised, threshold_sweep, variants),
        "export_parity": markdown_table(
            EXPORT_PARITY_COLUMNS, each(EXPORT_PARITY_ROWS), materialised, label_header="Model"
        ),
        "accuracy_reproduction": reproduction_note(materialised),
    }


# --- splicing the tables into README.md ---------------------------------------

#: Any marker comment, whether or not it names a section this module renders. HTML
#: comments, so GitHub shows nothing for them and the prose around each table reads
#: exactly as it was written.
_MARKER = re.compile(r"<!-- sentinel:report ([A-Za-z0-9_-]+) (begin|end) -->")


class ReadmeSectionError(ValueError):
    """A generated README section cannot be located unambiguously."""


def section_markers(name: str) -> tuple[str, str]:
    """The begin and end marker comments delimiting section `name` in the README."""
    return (
        f"<!-- sentinel:report {name} begin -->",
        f"<!-- sentinel:report {name} end -->",
    )


def splice_tables(text: str, tables: Mapping[str, str]) -> str:
    """Replace each section's content between its markers, and nothing else.

    Only the text strictly between a pair of markers is replaced, so hand-written
    prose around a table survives every render.

    **A section whose markers are missing raises, naming it.** Skipping it would
    leave that table exactly as it was, and from then on it drifts from the records
    with no failure anywhere -- the drift rendering exists to make impossible. A
    marker naming a section nothing renders raises for the same reason: it is a
    table that has quietly stopped being generated, typically after a section was
    renamed on one side only. A duplicated or reversed pair raises rather than
    guessing which region was meant.
    """
    unknown = sorted({m.group(1) for m in _MARKER.finditer(text)} - set(tables))
    if unknown:
        raise ReadmeSectionError(
            f"README carries markers for {unknown}, which no table renders; the "
            f"rendered sections are {sorted(tables)}. A section nothing regenerates "
            "is a table that has stopped tracking its records."
        )
    for name, table in tables.items():
        begin, end = section_markers(name)
        counts = (text.count(begin), text.count(end))
        if counts != (1, 1):
            raise ReadmeSectionError(
                f"README section {name!r} needs exactly one {begin!r} and one "
                f"{end!r}, found {counts[0]} and {counts[1]}. Without both, the {name} "
                "table stops regenerating and drifts from results/ unnoticed."
            )
        start, stop = text.index(begin), text.index(end)
        if stop < start:
            raise ReadmeSectionError(
                f"README section {name!r} has its end marker before its begin marker"
            )
        text = f"{text[: start + len(begin)]}\n{table}\n{text[stop:]}"
    return text
