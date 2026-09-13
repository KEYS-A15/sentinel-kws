"""The results-record schema. Every number this project publishes passes through here.

The evidence rule in `CLAUDE.md` says an accuracy, latency, throughput or
false-activation figure must come from a committed JSON file under `results/`,
written by a script in this repo, on a run a human executed. This module is what
makes that enforceable rather than aspirational: a record cannot be written
without its provenance, and the README table is rendered from the records rather
than typed by hand.

**Why writing refuses an incomplete record.** A results file you cannot trace to a
commit and a manifest is a number you will have to measure again. Six months on,
"93.4% test accuracy" with no commit SHA is indistinguishable from a typo, and the
only way to find out is to re-run the whole sweep. So :func:`write_record` raises,
naming the field, rather than writing a record with a hole in it.

**Why the dirty-tree flag is a field and not a comment.** A record written from a
modified working tree is not reproducible: the commit SHA names code that is not
the code that ran. The flag makes that visible in the JSON instead of silently
absent, so a reader can discount the number rather than trust it. It is recorded,
not rejected -- an exploratory run from a dirty tree is legitimate, publishing one
as evidence is not, and that is a judgement for the reader.

**numpy and the standard library only.** No torch. This module has to be
importable on device, where the daemon writes its own latency and false-activation
records and a training stack is not installed. The torch version is read from
package metadata rather than by importing torch, so a record can name the torch
that trained a checkpoint from a process that cannot import it.
"""

from __future__ import annotations

import json
import platform
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

#: What an unmeasured cell says in the README, and nothing else. Never an
#: estimate, never a citation of someone else's number.
PENDING = "PENDING"

#: Explicit stand-in for a provenance field that genuinely does not apply -- a
#: latency sweep on synthesised audio has no split manifest. Required to be
#: passed deliberately: an absent field is indistinguishable from a forgotten
#: one, and this is not.
NOT_APPLICABLE = "n/a"

#: Bumped when the on-disk shape changes incompatibly, so a loader can tell a
#: record it understands from one it does not.
SCHEMA_VERSION = 1

#: Pseudo-keys a table column may pull from provenance instead of from metrics.
_PROVENANCE_KEYS = frozenset(
    {
        "@source",
        "@task",
        "@commit",
        "@dirty",
        "@device",
        "@backend",
        "@threads",
        "@timestamp",
        "@duration",
        "@seeds",
        "@manifest",
    }
)

_FILENAME_DATE_FORMAT = "%Y%m%d"


def _slug(text: str) -> str:
    """Filename-safe form of a free-text field.

    Device descriptions carry spaces, commas and parentheses ("Intel(R) Core(TM)
    i7-1185G7 @ 3.00GHz"). Those reach a filename on one platform and not another,
    and a results file that cannot be checked out on Windows is a results file the
    Windows half of this project cannot read.
    """
    kept = [c if c.isalnum() else "-" for c in text.strip().lower()]
    slug = "".join(kept)
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug.strip("-")


@dataclass(frozen=True)
class RuntimeVersions:
    """Interpreter and library versions of the process that produced a number.

    `torch` is `None` when torch is not installed, which is a legitimate state for
    an on-device record and is recorded as an explicit null rather than an absent
    key -- "no torch here" and "nobody wrote this down" must not look the same in
    the JSON.
    """

    python: str
    numpy: str
    torch: str | None = None

    @classmethod
    def collect(cls, torch_version: str | None = None) -> RuntimeVersions:
        """Read versions from the running process.

        The torch version comes from package metadata, not from `import torch`:
        this module must stay importable without a training stack, and metadata
        gives the same string.
        """
        resolved = torch_version
        if resolved is None:
            try:
                resolved = metadata.version("torch")
            except metadata.PackageNotFoundError:
                resolved = None
        return cls(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=resolved,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"python": self.python, "numpy": self.numpy, "torch": self.torch}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RuntimeVersions:
        return cls(
            python=str(raw["python"]),
            numpy=str(raw["numpy"]),
            torch=None if raw.get("torch") is None else str(raw["torch"]),
        )


@dataclass(frozen=True)
class DeviceInfo:
    """What the number was measured on.

    `threads` is required, not optional. `CLAUDE.md`: a latency number without a
    thread count is uninterpretable, because a four-thread CPU result and a
    one-thread CPU result on the same machine differ by more than most
    architectural changes do. Requiring it on every record means a latency record
    cannot be written without it, and an accuracy record carries it for free.
    """

    description: str
    backend: str
    threads: int

    def __post_init__(self) -> None:
        if not self.description.strip():
            raise ValueError("device.description must be a non-empty description")
        if not self.backend.strip():
            raise ValueError(
                "device.backend must name the runtime (e.g. 'pytorch-cpu', "
                "'onnxruntime-cpu'): it is part of the filename and of any "
                "comparison between two rows"
            )
        if self.threads < 1:
            raise ValueError(f"device.threads must be at least 1, got {self.threads}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "backend": self.backend,
            "threads": self.threads,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> DeviceInfo:
        return cls(
            description=str(raw["description"]),
            backend=str(raw["backend"]),
            threads=int(raw["threads"]),
        )


@dataclass(frozen=True)
class Provenance:
    """Everything needed to reproduce a number, or to know that you cannot.

    Every field is required. The ones that look like bookkeeping are the ones that
    make a record worth keeping: without `manifest_hash` a number cannot be tied to
    the data it was measured on, and without `git_dirty` a SHA implies a
    reproducibility it may not have.
    """

    git_commit: str
    git_dirty: bool
    config: Mapping[str, Any]
    manifest_hash: str
    seeds: tuple[int, ...]
    runtime: RuntimeVersions
    device: DeviceInfo
    timestamp: str

    def __post_init__(self) -> None:
        commit = self.git_commit.strip()
        if not commit:
            raise ValueError(
                "provenance.git_commit is required: a results file that cannot be "
                "traced to a commit is a number you will have to measure again"
            )
        # Checked for shape, not just emptiness. A placeholder like "unknown" or
        # "HEAD" would satisfy a non-empty test and tell a later reader nothing.
        if commit != NOT_APPLICABLE and (
            len(commit) < 7 or any(c not in "0123456789abcdefABCDEF" for c in commit)
        ):
            raise ValueError(
                f"provenance.git_commit must be a hex SHA of at least 7 characters, "
                f"got {self.git_commit!r}"
            )
        if not isinstance(self.git_dirty, bool):
            raise ValueError(
                f"provenance.git_dirty must be a bool, got {type(self.git_dirty).__name__}"
            )
        if not self.config:
            raise ValueError(
                "provenance.config is required and must be the full config as "
                "loaded: a record naming a config file rather than carrying its "
                "values cannot be read after that file changes"
            )
        if not str(self.manifest_hash).strip():
            raise ValueError(
                "provenance.manifest_hash is required: pass "
                f"results.NOT_APPLICABLE ({NOT_APPLICABLE!r}) explicitly for a "
                "measurement with no split manifest, so that 'does not apply' and "
                "'was forgotten' do not look the same"
            )
        if not str(self.timestamp).strip():
            raise ValueError("provenance.timestamp is required")
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))

    def to_dict(self) -> dict[str, Any]:
        return {
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "config": dict(self.config),
            "manifest_hash": self.manifest_hash,
            "seeds": list(self.seeds),
            "runtime": self.runtime.to_dict(),
            "device": self.device.to_dict(),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Provenance:
        missing = sorted(set(REQUIRED_PROVENANCE_FIELDS) - set(raw))
        if missing:
            raise ValueError(f"results record provenance is missing field(s) {missing}")
        return cls(
            git_commit=str(raw["git_commit"]),
            git_dirty=bool(raw["git_dirty"]),
            config=dict(raw["config"]),
            manifest_hash=str(raw["manifest_hash"]),
            seeds=tuple(int(s) for s in raw["seeds"]),
            runtime=RuntimeVersions.from_dict(raw["runtime"]),
            device=DeviceInfo.from_dict(raw["device"]),
            timestamp=str(raw["timestamp"]),
        )


#: Provenance keys a record on disk must carry. Checked on load as well as on
#: construction, so a hand-edited file is rejected rather than half-read.
REQUIRED_PROVENANCE_FIELDS: tuple[str, ...] = (
    "git_commit",
    "git_dirty",
    "config",
    "manifest_hash",
    "seeds",
    "runtime",
    "device",
    "timestamp",
)


@dataclass(frozen=True)
class ResultRecord:
    """One measurement, with its provenance attached rather than alongside it.

    `metrics` is free-form because a latency sweep and a confusion matrix do not
    share a shape, but it may not be empty: a record with provenance and no numbers
    is a file that looks like evidence and is not.
    """

    task: str
    provenance: Provenance
    duration_seconds: float
    metrics: Mapping[str, Any]
    notes: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.task.strip():
            raise ValueError("task is required: it names the row of the README table")
        if self.duration_seconds < 0:
            raise ValueError(
                f"duration_seconds must be non-negative, got {self.duration_seconds}"
            )
        if not self.metrics:
            raise ValueError(
                f"record for task {self.task!r} carries no metrics: a results file "
                "with provenance and no numbers looks like evidence and is not"
            )

    @property
    def filename(self) -> str:
        """`<task>_<backend>_<device>_<YYYYMMDD>.json`, derived not chosen."""
        return record_filename(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task": self.task,
            "provenance": self.provenance.to_dict(),
            "duration_seconds": self.duration_seconds,
            "metrics": _jsonable(self.metrics),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResultRecord:
        for required in ("task", "provenance", "duration_seconds", "metrics"):
            if required not in raw:
                raise ValueError(f"results record is missing field {required!r}")
        version = int(raw.get("schema_version", SCHEMA_VERSION))
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"results record is schema version {version}, this code understands "
                f"{SCHEMA_VERSION}: reading it would silently drop fields"
            )
        return cls(
            task=str(raw["task"]),
            provenance=Provenance.from_dict(raw["provenance"]),
            duration_seconds=float(raw["duration_seconds"]),
            metrics=dict(raw["metrics"]),
            notes=str(raw.get("notes", "")),
            schema_version=version,
        )


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars and arrays to JSON-native types.

    A `np.float32` accuracy serialises as a string under the default encoder on
    some versions and raises on others; either way the number stops being a
    number. Metrics arrive from numpy code, so the conversion happens here rather
    than at every call site.
    """
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, bytes)):
        return value.decode() if isinstance(value, bytes) else value
    if isinstance(value, Iterable):
        return [_jsonable(v) for v in value]
    return value


# --- git provenance -----------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    """Run one git command, raising on anything that is not a clean success.

    No bare except and no silent fallback to a placeholder SHA: a record that
    records "unknown" where a commit belongs is the failure this module exists to
    prevent, so a broken git invocation stops the write instead.
    """
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo),
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "git executable not found; a results record cannot be written without "
            "a commit SHA"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {repo}: {exc.stderr.strip()}"
        ) from exc
    return completed.stdout.strip()


def git_commit_sha(repo: Path | str | None = None) -> str:
    """Full SHA of `HEAD`."""
    return _git(_repo_path(repo), "rev-parse", "HEAD")


def git_tree_is_dirty(repo: Path | str | None = None) -> bool:
    """Whether tracked files differ from `HEAD`.

    Untracked files count. A results script that is itself untracked produces a
    number no one else can reproduce, and that is exactly the case a
    tracked-files-only check would call clean.
    """
    return bool(_git(_repo_path(repo), "status", "--porcelain"))


def _repo_path(repo: Path | str | None) -> Path:
    """Repository root to interrogate, defaulting to this package's own checkout."""
    if repo is not None:
        return Path(repo)
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError(
        f"no git repository found above {Path(__file__).resolve()}; a results "
        "record cannot be written without a commit SHA"
    )


def utc_timestamp() -> str:
    """Current time, ISO 8601 in UTC.

    UTC rather than local time: two records written on two machines have to be
    orderable, and a table sorted by a mix of timezones is sorted by nothing.
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_provenance(
    config: Mapping[str, Any],
    manifest_hash: str,
    seeds: Sequence[int],
    device: DeviceInfo,
    repo: Path | str | None = None,
    torch_version: str | None = None,
) -> Provenance:
    """Collect provenance from the running process and its git checkout."""
    return Provenance(
        git_commit=git_commit_sha(repo),
        git_dirty=git_tree_is_dirty(repo),
        config=dict(config),
        manifest_hash=manifest_hash,
        seeds=tuple(seeds),
        runtime=RuntimeVersions.collect(torch_version),
        device=device,
        timestamp=utc_timestamp(),
    )


# --- reading and writing ------------------------------------------------------


def record_filename(record: ResultRecord) -> str:
    """`<task>_<backend>_<device>_<YYYYMMDD>.json`.

    Derived from the record rather than chosen by the caller, so the name of a
    results file cannot disagree with its contents -- a file called
    `latency_onnx_cpu_...` holding a CUDA measurement is worse than one with an
    unhelpful name.
    """
    stamp = _date_stamp(record.provenance.timestamp)
    parts = [
        _slug(record.task),
        _slug(record.provenance.device.backend),
        _slug(record.provenance.device.description),
        stamp,
    ]
    return "_".join(parts) + ".json"


def _date_stamp(timestamp: str) -> str:
    """`YYYYMMDD` from an ISO 8601 timestamp, parsed rather than sliced."""
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as exc:
        raise ValueError(
            f"provenance.timestamp {timestamp!r} is not ISO 8601; the filename date "
            "is derived from it"
        ) from exc
    return parsed.strftime(_FILENAME_DATE_FORMAT)


def write_record(
    record: ResultRecord,
    directory: Path | str,
    overwrite: bool = False,
) -> Path:
    """Write one record as JSON and return the path.

    Refuses to overwrite an existing file unless asked. Two runs of the same task
    on the same backend and device on the same day land on the same filename, and
    silently replacing the first one destroys evidence that a second measurement
    disagreed with it.
    """
    target = Path(directory) / record_filename(record)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists; pass overwrite=True to replace it. A "
            "same-day rerun replacing its predecessor destroys the evidence that "
            "two measurements disagreed."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n"
    target.write_text(payload, encoding="utf-8")
    return target


def load_record(path: Path | str) -> ResultRecord:
    """Read one record, validating its provenance on the way in.

    Validated on load as well as on construction: a record can be hand-edited
    after it is written, and a file with a field deleted should fail loudly rather
    than render a table with a hole in it.
    """
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{source} does not contain a JSON object")
    try:
        return ResultRecord.from_dict(raw)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"{source} is not a valid results record: {exc}") from exc


def load_records(directory: Path | str) -> tuple[ResultRecord, ...]:
    """Every record in a directory, sorted by timestamp then task.

    A missing directory yields nothing rather than raising: before the first run
    there are no results, and that is the state the README renders as `PENDING`.
    """
    root = Path(directory)
    if not root.is_dir():
        return ()
    records = [load_record(path) for path in sorted(root.glob("*.json"))]
    return tuple(
        sorted(records, key=lambda r: (r.provenance.timestamp, r.task))
    )


# --- markdown rendering -------------------------------------------------------


@dataclass(frozen=True)
class Column:
    """One column of a README table.

    `key` is a dotted path into `metrics` (`accuracy.clean`), or one of the
    `@`-prefixed provenance keys (`@source`, `@commit`, `@device`, `@threads`,
    `@dirty`, `@backend`, `@timestamp`, `@duration`, `@seeds`, `@manifest`,
    `@task`). Provenance columns exist so a table's Source cell is generated from
    the record that supplied the row rather than typed next to it, where it can
    come to name a different file.
    """

    header: str
    key: str
    precision: int | None = None

    def __post_init__(self) -> None:
        if self.key.startswith("@") and self.key not in _PROVENANCE_KEYS:
            raise ValueError(
                f"unknown provenance column {self.key!r}; known keys are "
                f"{sorted(_PROVENANCE_KEYS)}"
            )


@dataclass(frozen=True)
class Row:
    """One row of a README table, bound to the task whose record fills it.

    A row whose task has no record still renders, with every cell `PENDING`. That
    is the whole point: an unmeasured row that vanishes from the table reads as a
    table with nothing missing.
    """

    label: str
    task: str
    columns: tuple[Column, ...] = field(default_factory=tuple)


def _lookup(record: ResultRecord | None, column: Column) -> Any:
    if record is None:
        return None
    if column.key.startswith("@"):
        return _provenance_value(record, column.key)
    value: Any = record.metrics
    for part in column.key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def _provenance_value(record: ResultRecord, key: str) -> Any:
    provenance = record.provenance
    if key == "@source":
        return record_filename(record)
    if key == "@task":
        return record.task
    if key == "@commit":
        # Short SHA plus an explicit marker when the tree was dirty: a table cell
        # that shows a clean SHA for a dirty run overstates reproducibility.
        short = provenance.git_commit[:7]
        return f"{short}-dirty" if provenance.git_dirty else short
    if key == "@dirty":
        return provenance.git_dirty
    if key == "@device":
        return provenance.device.description
    if key == "@backend":
        return provenance.device.backend
    if key == "@threads":
        return provenance.device.threads
    if key == "@timestamp":
        return provenance.timestamp
    if key == "@duration":
        return record.duration_seconds
    if key == "@seeds":
        return ", ".join(str(s) for s in provenance.seeds) or None
    if key == "@manifest":
        return provenance.manifest_hash[:12]
    raise ValueError(f"unknown provenance column {key!r}")


def format_cell(value: Any, precision: int | None = None) -> str:
    """Render one cell, or `PENDING` when there is nothing to render.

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


def markdown_table(
    columns: Sequence[Column],
    rows: Sequence[Row],
    records: Iterable[ResultRecord],
    label_header: str = "Metric",
) -> str:
    """Render rows as the markdown table the README consumes.

    Generated rather than typed, so a README number cannot drift from the record
    that backs it. Every requested row appears whether or not a record exists for
    it; a row with no record renders as `PENDING` across the board, because a row
    that disappears when unmeasured makes the table look complete.

    Where several records share a task, the latest by timestamp wins, and the
    record's own filename is available as the `@source` column so a reader can
    check which one that was.
    """
    by_task: dict[str, ResultRecord] = {}
    for record in records:
        previous = by_task.get(record.task)
        if previous is None or record.provenance.timestamp >= previous.provenance.timestamp:
            by_task[record.task] = record

    header = [label_header, *(c.header for c in columns)]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in rows:
        record = by_task.get(row.task)
        cells = [row.label]
        for column in row.columns or tuple(columns):
            cells.append(format_cell(_lookup(record, column), column.precision))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def iter_pending(
    columns: Sequence[Column],
    rows: Sequence[Row],
    records: Iterable[ResultRecord],
) -> Iterator[tuple[str, str]]:
    """Yield `(row label, column header)` for every cell that is still unmeasured.

    So a phase can be checked for what it has not measured yet without reading the
    rendered table, and so "everything is measured" is a testable claim rather than
    an impression.
    """
    materialised = tuple(records)
    rendered = markdown_table(columns, rows, materialised).splitlines()[2:]
    for row, line in zip(rows, rendered, strict=True):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        for column, cell in zip(row.columns or tuple(columns), cells[1:], strict=True):
            if cell == PENDING:
                yield (row.label, column.header)


# --- the README tables --------------------------------------------------------
#
# Defined here rather than typed into README.md, so a cell cannot claim a number
# that no record supports. Every one of these renders as PENDING until a run
# produces the record it names -- which is the correct rendering today, and is why
# these definitions carry no numbers at all.

#: Task names records must use to land in a README row. A results script picks its
#: task from here rather than inventing a string, because a task name that does not
#: match a row writes a record no table ever shows.
TASK_ACCURACY = "accuracy"
TASK_SNR_SWEEP = "snr-sweep"
TASK_LATENCY_PYTORCH = "latency-pytorch"
TASK_LATENCY_ONNX = "latency-onnx"
TASK_FALSE_ACTIVATION = "false-activation"

ACCURACY_COLUMNS: tuple[Column, ...] = (
    Column(header="Params", key="parameters"),
    Column(header="Test accuracy", key="test_accuracy_mean", precision=4),
    Column(header="Std", key="test_accuracy_std", precision=4),
    Column(header="Seeds", key="@seeds"),
    Column(header="Source", key="@source"),
)

ACCURACY_ROWS: tuple[Row, ...] = (Row(label="DS-CNN", task=TASK_ACCURACY),)

LATENCY_COLUMNS: tuple[Column, ...] = (
    Column(header="Device", key="@device"),
    Column(header="Threads", key="@threads"),
    Column(header="Runtime version", key="runtime_version"),
    Column(header="p50 (ms)", key="p50_ms", precision=2),
    Column(header="p95 (ms)", key="p95_ms", precision=2),
    Column(header="Source", key="@source"),
)

LATENCY_ROWS: tuple[Row, ...] = (
    Row(label="PyTorch", task=TASK_LATENCY_PYTORCH),
    Row(label="ONNX Runtime", task=TASK_LATENCY_ONNX),
)

FALSE_ACTIVATION_COLUMNS: tuple[Column, ...] = (
    Column(header="Audio source", key="source"),
    # Duration and interval are columns, not commentary. CLAUDE.md: a
    # false-activation rate without its measurement duration is not reportable, and
    # a table that can render the rate without them would let one through.
    Column(header="Duration (h)", key="duration_hours", precision=2),
    Column(header="Count", key="count"),
    Column(header="Rate (/h)", key="rate_per_hour", precision=2),
    Column(header="95% interval", key="interval_per_hour", precision=2),
    Column(header="Threshold", key="threshold", precision=2),
    Column(header="Source", key="@source"),
)

FALSE_ACTIVATION_ROWS: tuple[Row, ...] = (
    Row(label="Non-command audio", task=TASK_FALSE_ACTIVATION),
)


def snr_sweep_columns(sweep: Sequence[float | None]) -> tuple[Column, ...]:
    """Columns for the SNR sweep, one per condition in the configured sweep.

    Built from `eval.snr_db_sweep` rather than written out, so adding a condition
    to the config adds a column instead of leaving a measured number with nowhere
    to appear.
    """
    columns = []
    for snr in sweep:
        label = "clean" if snr is None else f"{snr:g}"
        key = "accuracy.clean" if snr is None else f"accuracy.snr_{snr:g}"
        columns.append(Column(header=label, key=key, precision=4))
    return tuple(columns)


def snr_sweep_rows() -> tuple[Row, ...]:
    return (Row(label="Accuracy", task=TASK_SNR_SWEEP),)


def readme_tables(
    records: Iterable[ResultRecord],
    snr_sweep: Sequence[float | None],
) -> dict[str, str]:
    """Every README results table, rendered from the records that exist.

    Keyed by section name. A section with no records renders a full column of
    `PENDING`, which is the honest rendering of an unmeasured phase and the one the
    README currently carries.
    """
    materialised = tuple(records)
    sweep_columns = snr_sweep_columns(snr_sweep)
    return {
        "accuracy": markdown_table(
            ACCURACY_COLUMNS, ACCURACY_ROWS, materialised, label_header="Model"
        ),
        "snr_sweep": markdown_table(
            sweep_columns, snr_sweep_rows(), materialised, label_header="SNR (dB)"
        ),
        "latency": markdown_table(
            LATENCY_COLUMNS, LATENCY_ROWS, materialised, label_header="Runtime"
        ),
        "false_activation": markdown_table(
            FALSE_ACTIVATION_COLUMNS,
            FALSE_ACTIVATION_ROWS,
            materialised,
            label_header="Measurement",
        ),
    }
