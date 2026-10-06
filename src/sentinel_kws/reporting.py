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

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from statistics import NormalDist
from statistics import mean as _mean
from statistics import stdev as _stdev
from typing import Any

import numpy as np

from sentinel_kws.results import ResultRecord, condition_label, record_filename
from sentinel_kws.streaming import false_activations_per_hour, poisson_rate_interval

#: What an unmeasured cell says in the README, and nothing else. Never an estimate,
#: never a citation of someone else's number.
PENDING = "PENDING"

#: Confidence level for every interval this module renders.
CONFIDENCE = 0.95

#: How several records for one task may be combined into one cell. `unique` is the
#: default; `mean` has to be asked for by name. There is deliberately no "decide for
#: me" option -- one existed, defaulted to averaging on disagreement, and turned a
#: contradiction between two records into a plausible-looking number.
AGGREGATES: frozenset[str] = frozenset({"unique", "mean", "interval", "n"})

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
_DERIVED: dict[str, Callable[..., Any]] = {
    # Derived, never stored: a reader can check these against the count and the
    # duration in the same record.
    "#audio_hours": lambda r: float(r.metrics["audio_seconds"]) / 3600.0,
    "#rate_per_hour": lambda r: false_activations_per_hour(
        int(r.metrics["count"]), float(r.metrics["audio_seconds"])
    ),
    "#rate_interval": lambda r: poisson_rate_interval(
        int(r.metrics["count"]), float(r.metrics["audio_seconds"]), CONFIDENCE
    ),
    "#unknown_fp_interval": _unknown_fp_interval,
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

    `aggregate` says how several records for one task combine: `unique` (the default
    -- every distinct value is shown, so a disagreement between records is surfaced
    rather than resolved), `mean`, `interval`, or `n` (how many records).

    **The default is deliberately not an average.** Averaging has to be asked for. A
    column that averaged whatever it was handed would render two records reporting
    23180 and 91234 parameters as their mean -- a number describing no run that
    happened -- and the reader would have no way to tell it apart from a number that
    was measured. `unique` shows both and leaves the contradiction visible.
    """

    header: str
    key: str
    precision: int | None = None
    aggregate: str = "unique"

    def __post_init__(self) -> None:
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
        return " / ".join(
            _distinct(_format_interval(bounds, column.precision) for bounds in intervals)
        )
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
    # `unique`: a disagreement is shown rather than hidden, because two records
    # reporting different parameter counts is information, and their average is a
    # number neither of them measured.
    return " / ".join(_distinct(format_cell(v, column.precision) for v in present))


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
TASK_FALSE_ACTIVATION = "false-activation"
TASK_EXPORT_PARITY = "export-parity"
TASK_ACCURACY_REPRODUCTION = "accuracy-reproduction"

ACCURACY_COLUMNS: tuple[Column, ...] = (
    Column(header="Params", key="parameters", aggregate="unique"),
    Column(header="Test accuracy", key="test_accuracy", precision=4, aggregate="mean"),
    Column(header="95% interval", key="test_accuracy", precision=4, aggregate="interval"),
    Column(header="Seeds", key="@seed", aggregate="unique"),
    Column(header="Runs", key="@seed", aggregate="n"),
    Column(header="Commit", key="@commit", aggregate="unique"),
)

ACCURACY_ROWS: tuple[Row, ...] = (Row(label="DS-CNN", task=TASK_ACCURACY),)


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

FALSE_ACTIVATION_COLUMNS: tuple[Column, ...] = (
    Column(header="Audio source", key="audio_source", aggregate="unique"),
    # Duration and interval are columns, not commentary. CLAUDE.md: a
    # false-activation rate without its measurement duration is not reportable, and
    # a table able to render the rate without them would let one through.
    Column(header="Duration (h)", key="#audio_hours", precision=2, aggregate="unique"),
    Column(header="Count", key="count", aggregate="unique"),
    Column(header="Rate (/h)", key="#rate_per_hour", precision=2, aggregate="unique"),
    Column(header="95% interval", key="#rate_interval", precision=2, aggregate="interval"),
    Column(header="Threshold", key="threshold", precision=2, aggregate="unique"),
    Column(header="Source", key="@source", aggregate="unique"),
)

FALSE_ACTIVATION_ROWS: tuple[Row, ...] = (
    Row(label="Non-command audio", task=TASK_FALSE_ACTIVATION),
)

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


def _plural(count: int, noun: str) -> str:
    """`seed` or `seeds`, to agree with the count rendered beside it.

    A rendered sentence is prose a reader reads, not a log line: "3 seed(s)" reads
    as a template nobody finished.
    """
    return noun if count == 1 else f"{noun}s"


def readme_tables(
    records: Iterable[ResultRecord],
    snr_sweep: Sequence[float | None],
) -> dict[str, str]:
    """Every README results section, rendered from the records that exist.

    Keyed by section name. Not all of them are tables: `snr_sweep_floor` is a
    sentence, generated for the same reason the tables are -- a number typed beside
    a table drifts from the records the table is rendered from. A section with no
    records renders a full row of `PENDING`, which is the honest rendering of an
    unmeasured phase.
    """
    materialised = tuple(records)
    return {
        "accuracy": markdown_table(
            ACCURACY_COLUMNS, ACCURACY_ROWS, materialised, label_header="Model"
        ),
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
            FALSE_ACTIVATION_ROWS,
            materialised,
            label_header="Measurement",
        ),
        "export_parity": markdown_table(
            EXPORT_PARITY_COLUMNS, EXPORT_PARITY_ROWS, materialised, label_header="Model"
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
