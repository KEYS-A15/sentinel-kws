"""The results-record schema. Every number this project publishes passes through here.

The evidence rule in `CLAUDE.md` says an accuracy, latency, throughput or
false-activation figure must come from a committed JSON file under `results/`,
written by a script in this repo, on a run a human executed. This module makes that
enforceable rather than aspirational: a record cannot be written without its
provenance. Turning records into the tables the README publishes is
:mod:`sentinel_kws.reporting`'s job, not this module's -- "is this record
trustworthy?" and "how does a reader see it?" are different questions, and answering
both in one file made it hard to tell which invariants were about evidence and which
about presentation.

Four decisions shape the schema, each guarding a specific failure:

**Records are typed by kind, and validation is per kind.** A latency measurement
and an accuracy measurement need different provenance and produce different
metrics. A single schema requiring the union of both forces every record to carry
fields that mean nothing to it, and a field that means nothing gets filled with
junk -- a thread count on an accuracy record, a seed on a parity check. Each
:class:`RecordKind` declares exactly the provenance it needs and exactly the metric
keys it produces.

**A record's metric keys must match its kind's declared set exactly.** An
unexpected or misspelled key is refused at construction. The alternative is worse
than a crash: a typo renders as `PENDING`, which reads as "not measured" when the
measurement did run. That inverts the evidence rule instead of enforcing it.

**Every record hashes the input data it actually ran on.** `input_hash` covers the
split manifest for an accuracy run, or the generator spec -- shape, count, seed --
for a latency sweep over synthesised audio. There is deliberately no
does-not-apply sentinel: a sentinel gets copied into records where it is not true,
and then the field means nothing everywhere.

**Aggregates are never stored.** One record per `(task, seed)`, each carrying that
seed's own numbers and its own duration. The mean and the confidence interval across
seeds are derived in `reporting`, from these records. A stored mean is a number a
reader cannot check against its inputs, and a stored mean that disagrees with them is
undetectable. No kind declares a `_mean` or `_std` key, and a test asserts none ever
will.

**Why the dirty-tree flag is a field and not a comment.** A record written from a
modified working tree is not reproducible: the commit SHA names code that is not
the code that ran. The flag makes that visible in the JSON instead of silently
absent. It is recorded, not rejected -- an exploratory run from a dirty tree is
legitimate, publishing one as evidence is not, and that is a judgement for the
reader.

**numpy and the standard library only.** No torch. This module has to be importable
on device, where the daemon writes its own latency and false-activation records and
a training stack is not installed. The torch version is read from package metadata
rather than by importing torch, so a record can name the torch that trained a
checkpoint from a process that cannot import it.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from sentinel_kws import policy as policies
from sentinel_kws import policy_selection, selection
from sentinel_kws.labels import LABELS, NON_COMMAND_INDICES, TARGET_WORDS

#: Bumped when the on-disk shape changes incompatibly, so a loader can tell a record
#: it understands from one it does not. 4 added the optional `detail` field: older
#: code reading a version-4 record would drop it, and with it the binding to its
#: detail file.
SCHEMA_VERSION = 4

_FILENAME_DATE = "%Y%m%d"
_NON_SLUG = re.compile(r"[^a-z0-9]+")

#: Where records are written, relative to the repository root. Committed, because a
#: number without a committed results file is not a result. Also what
#: :func:`git_tree_is_dirty` leaves out, so one run's record does not mark the next
#: run dirty.
DEFAULT_RESULTS_DIR = Path("results")


def _slug(text: str) -> str:
    """Filename-safe form of a free-text field.

    Device descriptions carry spaces, commas and parentheses ("Intel(R) Core(TM)
    i7-1185G7 @ 3.00GHz"). Those reach a filename on one platform and not another,
    and a results file that cannot be checked out on Windows is a results file the
    Windows half of this project cannot read.
    """
    return _NON_SLUG.sub("-", text.strip().lower()).strip("-")


def _canonical_json(payload: Mapping[str, Any]) -> str:
    """Key-sorted, separator-fixed JSON, so hashing is stable across processes."""
    return json.dumps(_jsonable(payload), sort_keys=True, separators=(",", ":"))


def hash_mapping(payload: Mapping[str, Any]) -> str:
    """SHA-256 of a mapping, for a config or an input-data identity.

    Canonicalised first: `dict` iteration order and float repr must not change the
    hash, or two records of the same run would claim different inputs.
    """
    if not payload:
        raise ValueError("refusing to hash an empty mapping: it identifies nothing")
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars and arrays to JSON-native types.

    A `np.float32` accuracy serialises as a string under the default encoder on some
    versions and raises on others; either way the number stops being a number.
    Metrics arrive from numpy code, so the conversion happens here rather than at
    every call site.
    """
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable):
        return [_jsonable(v) for v in value]
    return value


# --- provenance ---------------------------------------------------------------


@dataclass(frozen=True)
class RuntimeVersions:
    """Versions of the process that produced a number.

    `torch` and `backend_version` are `None` when they do not apply, and they are
    recorded as explicit nulls rather than absent keys -- "no torch here" and
    "nobody wrote this down" must not look the same in the JSON. Which of them a
    record is *required* to carry is the kind's business, not this class's.

    `backend_version` is the version of the runtime named by `DeviceInfo.backend`:
    torch for a PyTorch timing, onnxruntime for an ONNX one. `CLAUDE.md` requires a
    latency number to name its runtime version, and a single field means the
    latency kind can require it without knowing which runtime ran.
    """

    python: str
    numpy: str
    torch: str | None = None
    backend_version: str | None = None

    @classmethod
    def collect(
        cls,
        torch_version: str | None = None,
        backend_package: str | None = None,
    ) -> RuntimeVersions:
        """Read versions from the running process.

        Versions come from package metadata, not from importing the packages: this
        module must stay importable without a training stack, and metadata gives the
        same string.
        """
        return cls(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch_version if torch_version is not None else _installed("torch"),
            backend_version=_installed(backend_package) if backend_package else None,
        )


def _installed(package: str | None) -> str | None:
    if package is None:
        return None
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class DeviceInfo:
    """What the number was measured on.

    `threads` is optional here and required by the kinds that time anything.
    `CLAUDE.md`: a latency number without a thread count is uninterpretable, since a
    four-thread and a one-thread result on the same CPU differ by more than most
    architectural changes do. It is not required on an accuracy record, where it
    would be a field nobody sets deliberately.
    """

    description: str
    backend: str
    threads: int | None = None

    def __post_init__(self) -> None:
        if not self.description.strip():
            raise ValueError("device.description must be a non-empty description")
        if not self.backend.strip():
            raise ValueError(
                "device.backend must name the runtime (e.g. 'pytorch-cpu', "
                "'onnxruntime-cpu'): it is part of the filename and of any "
                "comparison between two rows"
            )
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"device.threads must be at least 1, got {self.threads}")


@dataclass(frozen=True)
class Provenance:
    """Everything needed to reproduce a number, or to know that you cannot.

    The core fields here are required on every record. A kind may require more --
    see :attr:`RecordKind.required_provenance` -- but never fewer.
    """

    git_commit: str
    git_dirty: bool
    config: Mapping[str, Any]
    config_hash: str
    input_hash: str
    seeds: tuple[int, ...]
    runtime: RuntimeVersions
    device: DeviceInfo
    timestamp: str

    def __post_init__(self) -> None:
        commit = self.git_commit.strip()
        # Checked for shape, not just emptiness. A placeholder like "unknown" or
        # "HEAD" satisfies a non-empty test and tells a later reader nothing.
        if len(commit) < 7 or any(c not in "0123456789abcdefABCDEF" for c in commit):
            raise ValueError(
                "provenance.git_commit must be a hex SHA of at least 7 characters, "
                f"got {self.git_commit!r}: a results file that cannot be traced to a "
                "commit is a number you will have to measure again"
            )
        if not isinstance(self.git_dirty, bool):
            raise ValueError(
                f"provenance.git_dirty must be a bool, got {type(self.git_dirty).__name__}"
            )
        if not self.config:
            raise ValueError(
                "provenance.config is required and must be the full config as loaded: "
                "a record naming a config file rather than carrying its values cannot "
                "be read after that file changes"
            )
        # The hash is not decoration. It is what makes a hand-edited config body
        # detectable; without the check, the body could be edited and the record
        # would still claim to describe the run.
        expected = hash_mapping(self.config)
        if self.config_hash != expected:
            raise ValueError(
                f"provenance.config_hash {self.config_hash!r} does not match the "
                f"config body, which hashes to {expected!r}: one of the two has been "
                "edited since the record was written"
            )
        if not _is_hash(self.input_hash):
            raise ValueError(
                "provenance.input_hash must be a hex digest of the input data the "
                f"measurement ran on, got {self.input_hash!r}. Hash the split "
                "manifest, or the generator spec (shape, count, seed) for "
                "synthesised audio, with results.hash_mapping."
            )
        if not str(self.timestamp).strip():
            raise ValueError("provenance.timestamp is required")
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))

    @property
    def seed(self) -> int | None:
        """The single seed this record covers, or None for a seedless measurement."""
        return self.seeds[0] if self.seeds else None


def _is_hash(value: object) -> bool:
    text = str(value).strip()
    return len(text) >= 16 and all(c in "0123456789abcdef" for c in text.lower())


#: Provenance fields every record carries, checked on load so a hand-edited file is
#: rejected rather than half-read.
CORE_PROVENANCE_FIELDS: tuple[str, ...] = (
    "git_commit",
    "git_dirty",
    "config",
    "config_hash",
    "input_hash",
    "seeds",
    "runtime",
    "device",
    "timestamp",
)


# --- record kinds -------------------------------------------------------------


def condition_label(snr_db: float | None) -> str:
    """The name one sweep condition goes by, in a metric key and in a table column.

    `None` is the clean condition; a number renders with `%g`, so -5.0 is `-5`. Lives
    here rather than in `train.evaluate` because `reporting` needs it too and neither
    module may import torch; `train.evaluate` re-exports it. One function and not two
    copies: a column that spells a condition differently from the measured key
    renders PENDING beside a run that measured it.
    """
    return "clean" if snr_db is None else f"{float(snr_db):g}"


def _snr_condition(label: str) -> bool:
    """Whether a key names a condition of the SNR sweep.

    `clean`, or a number. A misspelling like `snr_o` fails here rather than
    rendering as an unmeasured cell in a sweep that was in fact measured.
    """
    if label == "clean":
        return True
    try:
        float(label)
    except ValueError:
        return False
    return True


def threshold_label(threshold: float) -> str:
    """The name one trigger threshold goes by, in a metric key and in a table row.

    `%g`, so 0.85 is `0.85` and 1.0 is `1`. One function for the writer and the
    renderer, for the reason :func:`condition_label` is one function.
    """
    return f"{float(threshold):g}"


def _threshold_condition(label: str) -> bool:
    """Whether a key names a threshold in (0, 1], spelled as `threshold_label` spells it.

    The spelling is checked as well as the value: `0.850` is the same threshold as
    `0.85`, and a record keyed by the first renders PENDING in a row keyed by the
    second.
    """
    try:
        value = float(label)
    except ValueError:
        return False
    return 0.0 < value <= 1.0 and threshold_label(value) == label


#: Labels a detection can carry. Everything except the classes that never fire.
_FIRING_LABELS = frozenset(
    label for index, label in enumerate(LABELS) if index not in NON_COMMAND_INDICES
)

_MD5_HEX = re.compile(r"[0-9a-f]{32}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value >= 0


def _check_false_activation(metrics: Mapping[str, Any]) -> None:
    """Refuse a false-activation record that cannot be read as a rate.

    The key set alone does not do it: a record whose duration is zero, whose audio
    source is an empty string, or whose per-label breakdown does not add up to its
    count has every key and still states nothing a reader could check.
    """
    for key in ("audio_corpus", "audio_subset", "audio_version"):
        if not isinstance(metrics[key], str) or not metrics[key].strip():
            raise ValueError(
                f"false-activation metric {key!r} must name the audio source, got "
                f"{metrics[key]!r}: a rate on unnamed audio cannot be compared to anything"
            )
    if not _MD5_HEX.fullmatch(str(metrics["audio_archive_md5"])):
        raise ValueError(
            f"audio_archive_md5 {metrics['audio_archive_md5']!r} is not an MD5 hex digest"
        )
    if not _SHA256_HEX.fullmatch(str(metrics["audio_archive_sha256"])):
        raise ValueError(
            f"audio_archive_sha256 {metrics['audio_archive_sha256']!r} is not a SHA-256 "
            "hex digest"
        )
    if not _is_count(metrics["audio_files"]) or metrics["audio_files"] < 1:
        raise ValueError(
            f"audio_files must be a positive count, got {metrics['audio_files']!r}"
        )
    audio, scored = float(metrics["audio_seconds"]), float(metrics["scored_seconds"])
    if not 0.0 < scored <= audio:
        raise ValueError(
            f"scored_seconds ({scored}) must be positive and no more than audio_seconds "
            f"({audio}): a rate needs a duration, and the trigger cannot have scored "
            "more audio than there was"
        )

    counts = metrics["count_by_threshold"]
    labels = metrics["labels_by_threshold"]
    configured = threshold_label(metrics["threshold"])
    if configured not in counts:
        raise ValueError(
            f"the configured threshold {configured} is not among the measured "
            f"thresholds {sorted(counts)}"
        )
    previous = None
    for key in sorted(counts, key=float):
        count, by_label = counts[key], labels[key]
        if not _is_count(count):
            raise ValueError(f"count at threshold {key} must be a count, got {count!r}")
        if not isinstance(by_label, Mapping):
            raise ValueError(f"labels at threshold {key} must map label to count")
        # _unknown_ and _silence_ never fire (CLAUDE.md); a record saying otherwise
        # was not produced by this trigger.
        stray = sorted(set(by_label) - _FIRING_LABELS)
        if stray:
            raise ValueError(f"labels at threshold {key} include {stray}, which cannot fire")
        if not all(_is_count(n) for n in by_label.values()) or sum(by_label.values()) != count:
            raise ValueError(
                f"labels at threshold {key} sum to {sum(by_label.values())}, not to the "
                f"count {count}"
            )
        # Guaranteed by the trigger (see replay.activations_by_threshold); a record
        # that breaks it was not written by that trigger.
        if previous is not None and count > previous:
            raise ValueError(
                f"count rises from {previous} to {count} at threshold {key}: a higher "
                "threshold cannot fire more often on the same posteriors"
            )
        previous = count


@dataclass(frozen=True)
class RecordKind:
    """What one class of measurement must carry and must produce.

    `metrics` is the exact set of top-level metric keys. `variable_metrics` are keys
    whose value is a mapping whose own keys come from config rather than from here
    -- the SNR sweep has one entry per configured condition, and hardcoding those
    would mean a condition added to the config had nowhere to appear.

    `required_provenance` names dotted paths into :class:`Provenance` that must be
    present and non-None beyond the core. Per kind, because a field required on
    records where it means nothing gets filled with junk.

    `condition_groups` are sets of variable metrics measured together, which must
    carry identical condition keys. Without the rule a record could hold a rate at
    5 dB and no count at 5 dB: it would pass here and fail only at render time, one
    condition later and far from the run that wrote it.

    `check` validates values once the keys are known to be right -- for a kind whose
    metrics constrain each other, like a count that must equal the sum of its
    per-label breakdown.

    `repeatable_per_seed` marks a kind whose records are never pooled into a
    numeric aggregate -- rendered individually instead, one sentence or row per
    record, the way :func:`~sentinel_kws.reporting.reproduction_note` renders
    `reproduction`. `reporting._by_task`'s one-record-per-(task, seed) check exists
    only to catch the failure mode this kind does not have: a second record at a
    seed a `mean`/`interval`/`n` column has already seen, silently counted as
    another independent sample. A kind that is reproduced on purpose, possibly
    several times, is not that failure -- it is the evidence the pipeline
    reproduces, and a check that refused the second confirmation would be refusing
    the thing this kind exists to record.
    """

    name: str
    metrics: frozenset[str] = frozenset()
    variable_metrics: frozenset[str] = frozenset()
    required_provenance: tuple[str, ...] = ()
    variable_key_check: Callable[[str], bool] | None = None
    condition_groups: tuple[frozenset[str], ...] = ()
    repeatable_per_seed: bool = False
    check: Callable[[Mapping[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        for group in self.condition_groups:
            stray = sorted(group - self.variable_metrics)
            if len(group) < 2 or stray:
                raise ValueError(
                    f"condition group {sorted(group)} of kind {self.name!r} must name "
                    f"two or more declared variable metrics; not declared: {stray}"
                )

    def validate_metrics(self, metrics: Mapping[str, Any]) -> None:
        """Refuse a metric key set that is not exactly this kind's.

        Both directions matter. An unexpected key is usually a typo, and a typo that
        is tolerated renders as PENDING -- reading as "not measured" when the
        measurement ran. A missing key is a record that claims to be of this kind
        and is not.
        """
        declared = self.metrics | self.variable_metrics
        given = set(metrics)
        unexpected = sorted(given - declared)
        missing = sorted(declared - given)
        if unexpected:
            raise ValueError(
                f"record kind {self.name!r} does not declare metric key(s) "
                f"{unexpected}; declared keys are {sorted(declared)}. A tolerated "
                "typo renders as PENDING, which reads as unmeasured when the "
                "measurement did run."
            )
        if missing:
            raise ValueError(
                f"record kind {self.name!r} requires metric key(s) {missing}"
            )
        for key in sorted(self.variable_metrics):
            value = metrics[key]
            if not isinstance(value, Mapping) or not value:
                raise ValueError(
                    f"metric {key!r} of kind {self.name!r} must be a non-empty "
                    f"mapping of condition to value, got {type(value).__name__}"
                )
            if self.variable_key_check is None:
                continue
            bad = sorted(k for k in value if not self.variable_key_check(str(k)))
            if bad:
                raise ValueError(
                    f"metric {key!r} of kind {self.name!r} has unrecognised "
                    f"condition key(s) {bad}"
                )
        for group in self.condition_groups:
            keysets = {key: frozenset(map(str, metrics[key])) for key in sorted(group)}
            if len(set(keysets.values())) > 1:
                shown = {key: sorted(keys) for key, keys in keysets.items()}
                raise ValueError(
                    f"metrics {sorted(group)} of kind {self.name!r} are measured "
                    f"together and must share condition keys, got {shown}"
                )
        if self.check is not None:
            self.check(metrics)

    def validate_provenance(self, provenance: Provenance) -> None:
        """Refuse provenance missing a field this kind depends on."""
        for path in self.required_provenance:
            target: Any = provenance
            for part in path.split("."):
                target = getattr(target, part, None)
            if target is None:
                raise ValueError(
                    f"record kind {self.name!r} requires provenance field {path!r}, "
                    "which is missing"
                )


KIND_ACCURACY = RecordKind(
    name="accuracy",
    metrics=frozenset({"test_accuracy", "val_accuracy", "parameters"}),
    required_provenance=("runtime.torch",),
)

KIND_SNR_SWEEP = RecordKind(
    name="snr-sweep",
    # The unknown-class false-positive rate travels with the sweep rather than in a
    # kind of its own, because it is measured at the same conditions, and a rate
    # separated from the accuracy it was measured beside invites the two to be quoted
    # from different runs. It is declared, not optional: top-1 hides it, and it is
    # the number that predicts what the deployed trigger does on speech that is not
    # a command.
    #
    # Top-1 is over the thinned twelve-class set, comparable to published Speech
    # Commands numbers. The false-positive rate is over every _unknown_ clip in the
    # split, and `unknown_clips_by_snr` is its denominator: the thinned set's few
    # hundred clips put a binomial interval of about three points on the rate, wider
    # than the differences between adjacent conditions. The count is stored and the
    # interval derived at render time, as the false-activation kind does.
    variable_metrics=frozenset(
        {"accuracy_by_snr", "unknown_false_positive_by_snr", "unknown_clips_by_snr"}
    ),
    required_provenance=("runtime.torch",),
    variable_key_check=_snr_condition,
    condition_groups=(
        frozenset(
            {"accuracy_by_snr", "unknown_false_positive_by_snr", "unknown_clips_by_snr"}
        ),
    ),
)

KIND_LATENCY = RecordKind(
    name="latency",
    metrics=frozenset({"p50_ms", "p95_ms", "p99_ms", "windows"}),
    # CLAUDE.md: never a latency number without the device, the runtime version and
    # the thread count. The device description is core; these two are not.
    required_provenance=("device.threads", "runtime.backend_version"),
)

KIND_FALSE_ACTIVATION = RecordKind(
    name="false-activation",
    # One record per audio subset, every threshold of the sweep inside it: the
    # posteriors behind each count are the same, so the counts belong in one record
    # rather than in records that could come from different runs.
    #
    # Counts and durations are stored; the rate and its interval are derived at
    # render time, so a reader can check a published rate against the two numbers
    # it comes from. The denominator is `scored_seconds` -- the audio the trigger
    # could have fired in, see `streaming.scored_seconds` -- and `audio_seconds` is
    # stored beside it so the difference is visible rather than implied.
    #
    # The audio source is five fields, not one string: DATASET.md requires a
    # headline number on external audio to name the corpus and its version, and a
    # free-text "MUSAN" names no particular download. The MD5 is the publisher's;
    # the SHA-256 is computed locally on the archive the run read.
    metrics=frozenset(
        {
            "audio_corpus",
            "audio_subset",
            "audio_version",
            "audio_archive_md5",
            "audio_archive_sha256",
            "audio_files",
            "audio_seconds",
            "scored_seconds",
            "threshold",
        }
    ),
    # Per label as well as in total: on speech, a firing may be the model correctly
    # hearing "on" or "go" in a sentence not addressed to it. That still counts as
    # a false activation, and the breakdown is what shows whether it is the story.
    variable_metrics=frozenset({"count_by_threshold", "labels_by_threshold"}),
    required_provenance=("device.threads", "runtime.backend_version"),
    variable_key_check=_threshold_condition,
    condition_groups=(frozenset({"count_by_threshold", "labels_by_threshold"}),),
    check=_check_false_activation,
)

KIND_EXPORT_PARITY = RecordKind(
    name="export-parity",
    metrics=frozenset({"max_abs_diff", "windows"}),
    required_provenance=("runtime.torch", "runtime.backend_version"),
)

KIND_REPRODUCTION = RecordKind(
    name="reproduction",
    # test_accuracy/val_accuracy are the candidate's own measured values, carried
    # here rather than left to exist only in the uncommitted file that produced
    # them -- a record naming an artifact by filename (candidate_source) without
    # also carrying what that artifact said identifies no verifiable artifact,
    # once the file itself is gone. The deltas are the comparison itself:
    # `sentinel reproduce` computes them and refuses to write this record at all
    # unless both are exactly zero; see its docstring for why a tolerance would
    # weaken the claim rather than widen it.
    metrics=frozenset(
        {
            "reference_source",
            "candidate_source",
            "test_accuracy",
            "val_accuracy",
            "test_accuracy_delta",
            "val_accuracy_delta",
        }
    ),
    # Reproducing a seed on purpose, more than once, is the evidence this kind
    # exists to record -- not a second independent sample of the same
    # measurement. See RecordKind.repeatable_per_seed.
    repeatable_per_seed=True,
)

KIND_FALSE_ACTIVATION_BREAKDOWN = RecordKind(
    name="false-activation-breakdown",
    # Derived, not measured: `sentinel breakdown` reads one false-activation record's
    # detail file and does arithmetic on it (see `detail.breakdown`). It exists
    # because CLAUDE.md lets a number from a detail file reach a reader only through
    # a record a script wrote. `input_hash` is the detail file's digest; the commit
    # is the one the derivation ran at.
    metrics=frozenset(
        {
            "source_record",
            "audio_subset",
            "word",
            "tracks",
            "scored_seconds",
            "windows",
            "mean_posterior",
            "track_mean_posterior_quantiles",
            "argmax_windows",
            "genres",
        }
    ),
    variable_metrics=frozenset(
        {
            "count_by_threshold",
            "tracks_firing_by_threshold",
            "tracks_for_half_by_threshold",
            "top_tracks_by_threshold",
            "genre_count_by_threshold",
        }
    ),
    variable_key_check=_threshold_condition,
    condition_groups=(
        frozenset(
            {
                "count_by_threshold",
                "tracks_firing_by_threshold",
                "tracks_for_half_by_threshold",
                "top_tracks_by_threshold",
                "genre_count_by_threshold",
            }
        ),
    ),
)

def _check_false_activation_derived(metrics: Mapping[str, Any]) -> None:
    _check_false_activation(metrics)
    tracks = metrics["audio_tracks"]
    if (
        not isinstance(tracks, list)
        or len(set(tracks)) != len(tracks)
        or len(tracks) != metrics["audio_files"]
    ):
        raise ValueError(
            f"audio_tracks must list each of the {metrics['audio_files']} recordings "
            "once: it is what the counts were summed over"
        )
    if not _SHA256_HEX.fullmatch(str(metrics["split_sha256"])):
        raise ValueError(f"split_sha256 {metrics['split_sha256']!r} is not a SHA-256")


KIND_FALSE_ACTIVATION_DERIVED = RecordKind(
    name="false-activation-derived",
    # A false-activation record over a subset of another run's recordings, summed
    # from that run's detail file by `sentinel heldout`: same metrics, same checks,
    # so the same columns render it. Derived, not measured -- no runtime ran -- so it
    # requires no thread count, and the source run's is one `source_record` away.
    #
    # `audio_tracks` names every recording summed, so `detail.problems` can re-add
    # them, and `split_sha256` names the manifest that chose them. A different split
    # is a different experiment, and the digest is what makes that visible.
    metrics=KIND_FALSE_ACTIVATION.metrics
    | frozenset({"source_record", "split_sha256", "audio_tracks"}),
    variable_metrics=KIND_FALSE_ACTIVATION.variable_metrics,
    variable_key_check=_threshold_condition,
    condition_groups=KIND_FALSE_ACTIVATION.condition_groups,
    check=_check_false_activation_derived,
)


def _check_detection(metrics: Mapping[str, Any]) -> None:
    """Refuse detection metrics that do not add up: a hit rate over clips the counts do
    not partition is not a rate anyone measured."""
    clips = metrics["clips"]
    if not _is_count(clips) or clips < 1:
        raise ValueError(f"clips must be a positive count, got {clips!r}")
    if sum(metrics["clips_by_word"].values()) != clips:
        raise ValueError("clips_by_word does not sum to clips")
    if sorted(metrics["clips_by_word"]) != sorted(TARGET_WORDS):
        raise ValueError("clips_by_word must name every command word")
    if not 0.0 < float(metrics["gap_scored_seconds"]) <= float(metrics["audio_seconds"]):
        raise ValueError("gap_scored_seconds must be positive and within the stream")
    previous = None
    for key in sorted(metrics["hits_by_threshold"], key=float):
        hits = metrics["hits_by_threshold"][key]
        subs = metrics["substitutions_by_threshold"][key]
        misses = metrics["misses_by_threshold"][key]
        if min(hits, subs, misses) < 0 or hits + subs + misses != clips:
            raise ValueError(
                f"at threshold {key} hits {hits}, substitutions {subs} and misses "
                f"{misses} do not partition {clips} clips"
            )
        if metrics["fires_in_tolerance_by_threshold"][key] < hits + subs:
            raise ValueError(f"at threshold {key} fewer firings than clips that fired")
        by_word = metrics["hits_by_word_by_threshold"][key]
        if sum(by_word.values()) != hits or any(
            n > metrics["clips_by_word"][w] for w, n in by_word.items()
        ):
            raise ValueError(f"at threshold {key} hits_by_word does not add up to hits")
        # Hits need not fall as the threshold rises -- removing a wrong firing can
        # un-suppress a right one -- but the number of firings must
        # (`replay.activations_by_threshold`).
        fires = metrics["fires_in_tolerance_by_threshold"][key] + (
            metrics["gap_fires_by_threshold"][key]
        )
        if previous is not None and fires > previous:
            raise ValueError(f"firings rise to {fires} at threshold {key}")
        previous = fires
    if not float(metrics["tolerance_seconds"]) > 0.0:
        raise ValueError("tolerance_seconds must be positive")


KIND_DETECTION = RecordKind(
    name="detection",
    # Test-split command clips in one continuous stream, scored at every threshold of
    # the sweep from one inference pass (see `detection`). Counts are stored; the hit
    # rate and its Wilson interval are derived at render time. Timed inference, so it
    # names its threads and runtime like a false-activation record.
    metrics=frozenset(
        {
            "split",
            "clips",
            "clips_by_word",
            "audio_seconds",
            "tolerance_seconds",
            "gap_seconds",
            "gap_scored_seconds",
            "threshold",
        }
    ),
    variable_metrics=frozenset(
        {
            "hits_by_threshold",
            "substitutions_by_threshold",
            "misses_by_threshold",
            "fires_in_tolerance_by_threshold",
            "gap_fires_by_threshold",
            "hits_by_word_by_threshold",
        }
    ),
    required_provenance=("device.threads", "runtime.backend_version"),
    variable_key_check=_threshold_condition,
    condition_groups=(
        frozenset(
            {
                "hits_by_threshold",
                "substitutions_by_threshold",
                "misses_by_threshold",
                "fires_in_tolerance_by_threshold",
                "gap_fires_by_threshold",
                "hits_by_word_by_threshold",
            }
        ),
    ),
    check=_check_detection,
)

def _check_threshold_selection(metrics: Mapping[str, Any]) -> None:
    """Refuse a selection that its own stored counts do not produce."""
    clips = metrics["clips"]
    seeds = metrics["seeds"]
    if not _is_count(clips) or clips < 1:
        raise ValueError(f"clips must be a positive count, got {clips!r}")
    if len(metrics["source_records"]) != 2 * len(seeds):
        raise ValueError("source_records must name one record per model per seed")
    for key in ("baseline_hits_by_threshold", "variant_hits_by_threshold"):
        for label, hits in metrics[key].items():
            if len(hits) != len(seeds) or any(not _is_count(h) or h > clips for h in hits):
                raise ValueError(f"{key} at {label} must be one count per seed, each <= clips")
    selected = selection.select(
        metrics["baseline_hits_by_threshold"],
        metrics["variant_hits_by_threshold"],
        metrics["reference_threshold"],
    )
    if selected != metrics["selected_threshold"]:
        raise ValueError(
            f"the stored counts select {selected}, the record says "
            f"{metrics['selected_threshold']}"
        )


KIND_THRESHOLD_SELECTION = RecordKind(
    name="threshold-selection",
    # Derived, not measured: `sentinel select-threshold` applies `selection.RULE` to
    # six validation detection records and stores the hit counts it compared, so the
    # check above can re-apply the rule. `selected_threshold` is None when no
    # threshold qualifies, which fails the variant.
    metrics=frozenset(
        {
            "rule",
            "split",
            "seeds",
            "clips",
            "reference_threshold",
            "selected_threshold",
            "source_records",
        }
    ),
    variable_metrics=frozenset({"baseline_hits_by_threshold", "variant_hits_by_threshold"}),
    variable_key_check=_threshold_condition,
    condition_groups=(
        frozenset({"baseline_hits_by_threshold", "variant_hits_by_threshold"}),
    ),
    check=_check_threshold_selection,
)

_GRID_LABELS = tuple(p.label for p in policies.GRID)


def _grid_label(label: str) -> bool:
    return label in _GRID_LABELS


def _check_grid(metrics: Mapping[str, Any], keys: Iterable[str]) -> None:
    """A grid record carries the whole pre-registered grid: a policy left out is a
    point the frontier silently does not have."""
    if metrics["grid_version"] != policies.GRID_VERSION:
        raise ValueError(
            f"grid_version {metrics['grid_version']!r} is not {policies.GRID_VERSION!r}"
        )
    for key in keys:
        if set(metrics[key]) != set(_GRID_LABELS):
            raise ValueError(f"{key} must cover exactly the grid {list(_GRID_LABELS)}")


_FALSE_ACTIVATION_BY_POLICY = (
    "scored_seconds_by_policy",
    "count_by_policy",
    "labels_by_policy",
)


def _check_false_activation_policy(metrics: Mapping[str, Any]) -> None:
    _check_grid(metrics, _FALSE_ACTIVATION_BY_POLICY)
    for label in _GRID_LABELS:
        _check_false_activation_derived(
            {
                **metrics,
                "scored_seconds": metrics["scored_seconds_by_policy"][label],
                "count_by_threshold": metrics["count_by_policy"][label],
                "labels_by_threshold": metrics["labels_by_policy"][label],
            }
        )
    if metrics["half"] not in ("dev", "eval"):
        raise ValueError(f"half must be dev or eval, got {metrics['half']!r}")


KIND_FALSE_ACTIVATION_POLICY = RecordKind(
    name="false-activation-policy",
    # One inference pass over one half of one MUSAN subset, every policy of the grid
    # replayed over it. Each policy has its own scored seconds: a shorter buffer is
    # warm sooner in every file. `parity_source` is the published record whose
    # per-recording counts the pass reproduced at `mean5` before writing anything.
    metrics=frozenset(
        {
            "audio_corpus",
            "audio_subset",
            "audio_version",
            "audio_archive_md5",
            "audio_archive_sha256",
            "audio_files",
            "audio_seconds",
            "audio_tracks",
            "split_sha256",
            "threshold",
            "half",
            "grid_version",
            "parity_source",
        }
    ),
    variable_metrics=frozenset(_FALSE_ACTIVATION_BY_POLICY),
    required_provenance=("device.threads", "runtime.backend_version"),
    variable_key_check=_grid_label,
    check=_check_false_activation_policy,
)


_DETECTION_BY_POLICY = (
    "hits_by_policy",
    "substitutions_by_policy",
    "misses_by_policy",
    "fires_in_tolerance_by_policy",
    "gap_fires_by_policy",
    "gap_scored_seconds_by_policy",
    "latency_by_policy",
)


def _check_detection_policy(metrics: Mapping[str, Any]) -> None:
    _check_grid(metrics, _DETECTION_BY_POLICY)
    clips = metrics["clips"]
    if not _is_count(clips) or clips < 1:
        raise ValueError(f"clips must be a positive count, got {clips!r}")
    for label in _GRID_LABELS:
        if not float(metrics["gap_scored_seconds_by_policy"][label]) > 0.0:
            raise ValueError(f"{label}: gap_scored_seconds must be positive")
        for t, hits in metrics["hits_by_policy"][label].items():
            parts = (
                hits,
                metrics["substitutions_by_policy"][label][t],
                metrics["misses_by_policy"][label][t],
            )
            if min(parts) < 0 or sum(parts) != clips:
                raise ValueError(f"{label} at {t}: {parts} do not partition {clips} clips")
            if metrics["latency_by_policy"][label][t]["hits"] != hits:
                raise ValueError(f"{label} at {t}: latency is not over the {hits} hits")


KIND_DETECTION_POLICY = RecordKind(
    name="detection-policy",
    # The detection stream of the shipped instrument, every policy of the grid
    # replayed over one pass. `latency_common` compares the selected point with the
    # current one over clips both hit; null on validation, which precedes selection.
    metrics=frozenset(
        {
            "split",
            "clips",
            "clips_by_word",
            "audio_seconds",
            "tolerance_seconds",
            "gap_seconds",
            "threshold",
            "grid_version",
            "parity_source",
            "latency_common",
        }
    ),
    variable_metrics=frozenset(_DETECTION_BY_POLICY),
    required_provenance=("device.threads", "runtime.backend_version"),
    variable_key_check=_grid_label,
    check=_check_detection_policy,
)


def _check_policy_selection(metrics: Mapping[str, Any]) -> None:
    """Refuse a selection that its own stored counts do not produce."""
    if metrics["rule"] != policy_selection.RULE:
        raise ValueError("the record's rule is not the committed rule")
    per_seed = 1 + len(policy_selection.SUBSETS)
    if len(metrics["source_records"]) != len(metrics["seeds"]) * per_seed:
        raise ValueError("source_records must name the validation and dev records per seed")
    feasible, chosen = policy_selection.select(
        metrics["val_hits"],
        metrics["dev_counts"],
        metrics["dev_scored_seconds"],
        metrics["reference_point"],
    )
    stored = policy_selection.point(metrics["selected_policy"], metrics["selected_threshold"])
    if chosen != stored or feasible != metrics["feasible_points"]:
        raise ValueError(f"the stored counts select {chosen}, the record says {stored}")


KIND_POLICY_SELECTION = RecordKind(
    name="policy-selection",
    # Derived, not measured: `sentinel select-policy` applies `policy_selection.RULE`
    # to the validation and dev-half grid records and stores what it compared.
    metrics=frozenset(
        {
            "rule",
            "grid_version",
            "seeds",
            "clips",
            "reference_point",
            "selected_policy",
            "selected_threshold",
            "feasible_points",
            "val_hits",
            "dev_counts",
            "dev_scored_seconds",
            "source_records",
        }
    ),
    check=_check_policy_selection,
)


def _check_confusion(metrics: Mapping[str, Any]) -> None:
    """Refuse a matrix that cannot be read in `labels.LABELS` order as counts."""
    if list(metrics["labels"]) != list(LABELS):
        raise ValueError(
            f"labels must be {list(LABELS)} in that order, got {list(metrics['labels'])}: "
            "a matrix read against a different order assigns every count to a wrong class"
        )
    if not isinstance(metrics["split"], str) or not metrics["split"].strip():
        raise ValueError(f"split must name the evaluated split, got {metrics['split']!r}")
    if not _snr_condition(str(metrics["condition"])):
        raise ValueError(f"condition {metrics['condition']!r} is not an SNR condition")
    rows = metrics["confusion"]
    if (
        not isinstance(rows, list)
        or len(rows) != len(LABELS)
        or any(not isinstance(r, list) or len(r) != len(LABELS) for r in rows)
        or not all(_is_count(n) for r in rows for n in r)
    ):
        raise ValueError(
            f"confusion must be a {len(LABELS)}x{len(LABELS)} list of counts, rows the "
            "true class"
        )
    if not sum(n for r in rows for n in r):
        raise ValueError("confusion counts no examples: an empty matrix measures nothing")


KIND_CONFUSION = RecordKind(
    name="confusion",
    # The confusion matrix of one evaluation pass, counts only: per-class recall and
    # command-only accuracy are derived at render time, so each can be checked
    # against the matrix in the same record. Written by `sentinel confusion` on the
    # plan `sentinel train` evaluates test on, so the renderer can require its trace
    # over its sum to equal that seed's `accuracy` record exactly -- the one link
    # that shows the matrix is that evaluation and not another.
    #
    # A kind of its own rather than keys on `accuracy` or `snr-sweep`: either would
    # invalidate every committed record of that kind, and `accuracy` is written by
    # training.
    metrics=frozenset({"split", "condition", "labels", "confusion"}),
    required_provenance=("runtime.torch",),
    check=_check_confusion,
)

#: Where a record's detail file lives, relative to the record's own directory, so a
#: record and its detail move to `superseded/` together and still resolve. A detail
#: current records still name stays put; `detail.problems` falls back to the root.
DETAIL_DIR = "detail"

#: The detail file's suffix, and it is load-bearing: `unreachable_commits` globs
#: every `*.json` under `results/` and reads `provenance.git_commit` from it, and
#: `load_records` loads every top-level `*.json` as a record. A detail file named
#: `.json` would crash the first and, moved up a level, break the second.
#: `.jsonl.gz` matches neither glob. Do not rename it to anything ending `.json`.
DETAIL_SUFFIX = ".jsonl.gz"


@dataclass(frozen=True)
class DetailFile:
    """A record's binding to the per-recording detail file its run wrote.

    The digest is the binding: a detail file is committed evidence that nothing
    renders, and without the digest it could be regenerated or swapped while every
    record still looked valid. `sentinel checksum --check` recomputes it (see
    :mod:`sentinel_kws.detail`).
    """

    path: str
    sha256: str

    def __post_init__(self) -> None:
        parts = PurePosixPath(self.path).parts
        if len(parts) != 2 or parts[0] != DETAIL_DIR or not parts[1].endswith(DETAIL_SUFFIX):
            raise ValueError(
                f"detail path {self.path!r} must be {DETAIL_DIR}/<name>{DETAIL_SUFFIX}, "
                "relative to the record"
            )
        if not _SHA256_HEX.fullmatch(self.sha256):
            raise ValueError(f"detail sha256 {self.sha256!r} is not a SHA-256 hex digest")


#: Every kind, by name. A record naming an unknown kind raises: a kind that
#: validates nothing is a record that promises nothing.
KINDS: dict[str, RecordKind] = {
    kind.name: kind
    for kind in (
        KIND_ACCURACY,
        KIND_SNR_SWEEP,
        KIND_LATENCY,
        KIND_FALSE_ACTIVATION,
        KIND_EXPORT_PARITY,
        KIND_REPRODUCTION,
        KIND_FALSE_ACTIVATION_BREAKDOWN,
        KIND_FALSE_ACTIVATION_DERIVED,
        KIND_DETECTION,
        KIND_THRESHOLD_SELECTION,
        KIND_CONFUSION,
        KIND_FALSE_ACTIVATION_POLICY,
        KIND_DETECTION_POLICY,
        KIND_POLICY_SELECTION,
    )
}


# --- the record ---------------------------------------------------------------


@dataclass(frozen=True)
class ResultRecord:
    """One measurement of one kind, at one seed, with its provenance attached.

    One record per `(task, seed)`. `duration_seconds` is the wall clock of *this*
    record's run and covers that one seed; a duration averaged over a sweep hides
    the slow seed, and a total cannot be compared between machines.
    """

    kind: str
    task: str
    provenance: Provenance
    duration_seconds: float
    metrics: Mapping[str, Any]
    notes: str = ""
    schema_version: int = SCHEMA_VERSION
    detail: DetailFile | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(
                f"unknown record kind {self.kind!r}; known kinds are {sorted(KINDS)}"
            )
        if not self.task.strip():
            raise ValueError("task is required: it names the row of the README table")
        if self.duration_seconds < 0:
            raise ValueError(
                f"duration_seconds must be non-negative, got {self.duration_seconds}"
            )
        if len(self.provenance.seeds) > 1:
            raise ValueError(
                f"record for task {self.task!r} carries seeds "
                f"{list(self.provenance.seeds)}; write one record per (task, seed) so "
                "the renderer can aggregate across them and a reader can check the "
                "mean against its inputs"
            )
        self.record_kind.validate_metrics(self.metrics)
        self.record_kind.validate_provenance(self.provenance)

    @property
    def record_kind(self) -> RecordKind:
        return KINDS[self.kind]

    @property
    def filename(self) -> str:
        return record_filename(self)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["provenance"]["seeds"] = list(self.provenance.seeds)
        payload["metrics"] = _jsonable(self.metrics)
        if self.detail is None:
            del payload["detail"]
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ResultRecord:
        for required in ("kind", "task", "provenance", "duration_seconds", "metrics"):
            if required not in raw:
                raise ValueError(f"results record is missing field {required!r}")
        version = int(raw.get("schema_version", SCHEMA_VERSION))
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"results record is schema version {version}, this code understands "
                f"{SCHEMA_VERSION}: reading it would silently drop fields"
            )
        provenance = raw["provenance"]
        missing = sorted(set(CORE_PROVENANCE_FIELDS) - set(provenance))
        if missing:
            raise ValueError(f"results record provenance is missing field(s) {missing}")
        return cls(
            kind=str(raw["kind"]),
            task=str(raw["task"]),
            provenance=Provenance(
                git_commit=str(provenance["git_commit"]),
                git_dirty=bool(provenance["git_dirty"]),
                config=dict(provenance["config"]),
                config_hash=str(provenance["config_hash"]),
                input_hash=str(provenance["input_hash"]),
                seeds=tuple(int(s) for s in provenance["seeds"]),
                runtime=RuntimeVersions(**provenance["runtime"]),
                device=DeviceInfo(**provenance["device"]),
                timestamp=str(provenance["timestamp"]),
            ),
            duration_seconds=float(raw["duration_seconds"]),
            metrics=dict(raw["metrics"]),
            notes=str(raw.get("notes", "")),
            schema_version=version,
            detail=DetailFile(**raw["detail"]) if raw.get("detail") else None,
        )


# --- git provenance -----------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    """Run one git command, raising on anything that is not a clean success.

    No bare except and no silent fallback to a placeholder SHA: a record recording
    "unknown" where a commit belongs is the failure this module exists to prevent,
    so a broken git invocation stops the write instead.
    """
    try:
        completed = subprocess.run(
            ["git", *args], cwd=str(repo), capture_output=True, text=True, check=True
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "git executable not found; a results record cannot be written without a "
            "commit SHA"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {repo}: {exc.stderr.strip()}"
        ) from exc
    return completed.stdout.strip()


def _repo_path(repo: Path | str | None) -> Path:
    """Repository root to interrogate, defaulting to this package's own checkout."""
    if repo is not None:
        return Path(repo)
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    raise RuntimeError(
        f"no git repository found above {Path(__file__).resolve()}; a results record "
        "cannot be written without a commit SHA"
    )


def git_commit_sha(repo: Path | str | None = None) -> str:
    """Full SHA of `HEAD`."""
    return _git(_repo_path(repo), "rev-parse", "HEAD")


def repo_relative_results_dir(
    results_dir: Path | str | None, repo: Path | str | None = None
) -> Path | None:
    """`results_dir` as a path a pathspec can exclude, or None when it is outside.

    `--results-dir` is an ordinary path: absolute in most invocations, and often
    outside the checkout entirely -- every CLI test writes to a `tmp_path`. Neither
    form can be handed to :func:`git_tree_is_dirty`, which requires a path relative
    to the repository root and refuses anything else, so the resolution happens here
    instead of loosening that check.

    None means "exclude nothing", which is what a directory outside the repository
    warrants: nothing written there can appear in `git status`, so there is nothing
    to leave out, and excluding some unrelated path would quietly narrow the check.
    """
    if results_dir is None:
        return DEFAULT_RESULTS_DIR
    root = _repo_path(repo).resolve()
    try:
        relative = Path(results_dir).resolve().relative_to(root)
    except ValueError:
        return None
    # The repository root itself would exclude the whole tree, which is not an
    # exclusion but a disabled check.
    return relative if relative != Path() else None


def git_tree_is_dirty(
    repo: Path | str | None = None, exclude: Path | str | None = DEFAULT_RESULTS_DIR
) -> bool:
    """Whether the working tree differs from `HEAD`, outside the results directory.

    Untracked files count. A results script that is itself untracked produces a
    number nobody else can reproduce, and that is exactly the case a
    tracked-files-only check would call clean.

    `exclude`, relative to the repository root, does not count, tracked or not. A run
    writes its record there before the next run collects provenance, so without the
    exclusion every seed after the first in a sweep was flagged dirty by the previous
    seed's own output: runs from one commit and one config, recorded as though they
    might not be reproducible. A record changes no code a run executes, so a modified
    tracked record is left out on the same grounds as a new one.

    A relative path only. An absolute one names nothing a pathspec can exclude, and
    an empty one or one climbing out with `..` would exclude the whole tree or
    nothing -- in every case the check would silently stop meaning what it says.
    Callers holding a `--results-dir` resolve it through
    :func:`repo_relative_results_dir` first. `None` excludes nothing, which is the
    right answer for a results directory outside the repository.
    """
    pathspecs = [":(top)"]
    if exclude is not None:
        excluded = Path(exclude)
        if excluded.anchor or excluded == Path() or ".." in excluded.parts:
            raise ValueError(
                f"exclude must be a path inside the repository, relative to its root; "
                f"got {str(exclude)!r}"
            )
        # Pathspecs are anchored at the repository root rather than the cwd, and
        # always use forward slashes, whatever the host OS.
        pathspecs.append(f":(top,exclude){excluded.as_posix()}")
    return bool(_git(_repo_path(repo), "status", "--porcelain", "--", *pathspecs))


def describe_cpu() -> str:
    """A human-readable name for the processor a measurement ran on.

    `CLAUDE.md` requires every latency record to name its device, and a placeholder
    would satisfy `DeviceInfo`'s non-empty check while telling a later reader
    nothing. The sources are tried in order of how specific they are:
    `platform.processor()` is a model string on Windows and macOS but frequently the
    bare architecture or empty on Linux, where `/proc/cpuinfo` carries the real
    name.

    Falls back to the architecture rather than raising: a run on a machine whose CPU
    cannot be named is still a run, and `platform.machine()` is at least true.
    """
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            text = cpuinfo.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        for line in text.splitlines():
            name, _, value = line.partition(":")
            if name.strip() in ("model name", "Model") and value.strip():
                return value.strip()
    processor = platform.processor().strip()
    if processor and processor != platform.machine():
        return processor
    return platform.machine() or platform.system()


def utc_timestamp() -> str:
    """Current time, ISO 8601 in UTC.

    UTC rather than local time: two records written on two machines have to be
    orderable, and a table sorted by a mix of timezones is sorted by nothing.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def build_provenance(
    config: Mapping[str, Any],
    input_hash: str,
    device: DeviceInfo,
    seeds: Sequence[int] = (),
    repo: Path | str | None = None,
    torch_version: str | None = None,
    backend_package: str | None = None,
    results_dir: Path | str | None = None,
) -> Provenance:
    """Collect provenance from the running process and its git checkout.

    `config_hash` is derived here rather than accepted, so it cannot be passed a
    value that does not match the body it travels with.

    `results_dir` is the directory this run will write its record to, and it is what
    the dirty check leaves out. Defaulting to `results/` while the caller writes
    somewhere else inside the repository flags the tree dirty over the previous
    seed's own output -- the failure the exclusion exists to prevent, reintroduced by
    a flag. It errs toward over-flagging rather than under-flagging, so passing it is
    an accuracy fix and not a correctness one.
    """
    return Provenance(
        git_commit=git_commit_sha(repo),
        git_dirty=git_tree_is_dirty(
            repo, exclude=repo_relative_results_dir(results_dir, repo)
        ),
        config=dict(config),
        config_hash=hash_mapping(config),
        input_hash=input_hash,
        seeds=tuple(seeds),
        runtime=RuntimeVersions.collect(torch_version, backend_package),
        device=device,
        timestamp=utc_timestamp(),
    )


@dataclass(frozen=True)
class GitState:
    """The checkout as a command found it: `HEAD` and whether the tree was dirty."""

    commit: str
    dirty: bool

    @classmethod
    def collect(
        cls, repo: Path | str | None = None, results_dir: Path | str | None = None
    ) -> GitState:
        """Read the same two facts `build_provenance` records, the same way."""
        return cls(
            commit=git_commit_sha(repo),
            dirty=git_tree_is_dirty(
                repo, exclude=repo_relative_results_dir(results_dir, repo)
            ),
        )

    def describe(self) -> str:
        return f"{self.commit[:12]} ({'dirty' if self.dirty else 'clean'})"


class CheckoutMoved(RuntimeError):
    """The checkout changed between a command's start and its record being written."""


def check_checkout_unmoved(started: GitState, record: ResultRecord) -> None:
    """Refuse a record whose git provenance is not the checkout the run started on.

    Provenance is read when the record is written, at the end of a run; the code
    that ran was loaded at its start. A branch switched in between leaves a process
    running one commit's code and a record naming another, with `git_dirty: false`
    -- confidently wrong, and invisible in the numbers. It happened: a MUSAN pass
    recorded a commit that did not contain the command that wrote it.

    Known holes (see CLAUDE.md): a switch away and back within one run leaves both
    ends identical and passes; and nothing here can tell whether the commit the run
    started on was the one intended.
    """
    ended = GitState(record.provenance.git_commit, record.provenance.git_dirty)
    if ended != started:
        raise CheckoutMoved(
            f"the checkout moved during this run: it started at {started.describe()} "
            f"and is now at {ended.describe()}. The code that ran is not the code the "
            "record would name, so nothing was written and this run's measurement is "
            "lost. Rerunning is the only option: run it again from a checkout that "
            "stays put until the record is written, and do other branch work in a "
            "separate `git worktree`."
        )


def unreachable_commits(
    directory: Path | str, repo: Path | str | None = None
) -> tuple[str, ...]:
    """Records whose `git_commit` is not in the history of `HEAD`; empty when all are.

    A record committed on a branch must name a commit that branch contains. One that
    names a sibling branch's commit was written by a process whose checkout moved
    under it, before :func:`check_checkout_unmoved` existed; one naming a commit git
    does not know was rebased away, or the clone is shallow. Every record file under
    `directory` is checked, `superseded/` included: history still has to be real.

    Known hole: an ancestor of `HEAD` passes, including one older than the command
    that wrote the record. That case is stopped at write time, not here.
    """
    root = _repo_path(repo)
    problems = []
    for path in sorted(Path(directory).rglob("*.json")):
        commit = str(json.loads(path.read_text(encoding="utf-8"))["provenance"]["git_commit"])
        completed = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        if completed.returncode == 1:
            problems.append(
                f"{path.name} names commit {commit[:12]}, which is not in the history of "
                "HEAD: the record says it was written by code this branch never had"
            )
        elif completed.returncode != 0:
            problems.append(
                f"{path.name} names commit {commit[:12]}, which git cannot find "
                f"({completed.stderr.strip()}); a shallow clone needs fetch-depth: 0"
            )
    return tuple(problems)


# --- reading and writing ------------------------------------------------------


def record_filename(record: ResultRecord) -> str:
    """`<task>_<backend>_<device>[_seed<N>]_<YYYYMMDD>.json`.

    Derived from the record rather than chosen by the caller, so a results
    filename cannot disagree with its contents -- a file called
    `latency_onnx_cpu_...` holding a CUDA measurement is worse than one with an
    unhelpful name.

    The seed segment appears only when the record carries a seed, and it is what
    keeps one-record-per-(task, seed) writable: without it, three seeds of one task
    measured on one machine on one day collide on a single filename and two of the
    three cannot be written.
    """
    return _filename_stem(record.task, record.provenance) + ".json"


def detail_filename(task: str, provenance: Provenance) -> str:
    """A detail file's name: the record naming scheme, one task for the whole run.

    One run writes several records (one per MUSAN subset) and one detail file
    covering them all, so the task is the run's rather than any one record's.
    """
    return _filename_stem(task, provenance) + DETAIL_SUFFIX


def _filename_stem(task: str, provenance: Provenance) -> str:
    parts = [
        _slug(task),
        _slug(provenance.device.backend),
        _slug(provenance.device.description),
    ]
    if provenance.seed is not None:
        parts.append(f"seed{provenance.seed}")
    parts.append(_date_stamp(provenance.timestamp))
    return "_".join(parts)


def _date_stamp(timestamp: str) -> str:
    """`YYYYMMDD` from an ISO 8601 timestamp, parsed rather than sliced."""
    try:
        return datetime.fromisoformat(timestamp).strftime(_FILENAME_DATE)
    except ValueError as exc:
        raise ValueError(
            f"provenance.timestamp {timestamp!r} is not ISO 8601; the filename date is "
            "derived from it"
        ) from exc


def write_record(
    record: ResultRecord,
    directory: Path | str,
    overwrite: bool = False,
) -> Path:
    """Write one record as JSON and return the path.

    Refuses to overwrite an existing file unless asked. Two runs of the same task at
    the same seed on the same backend and device on the same day land on the same
    filename, and silently replacing the first destroys the evidence that a second
    measurement disagreed with it.
    """
    target = Path(directory) / record_filename(record)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists; pass overwrite=True to replace it. A same-day "
            "rerun replacing its predecessor destroys the evidence that two "
            "measurements disagreed."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


# --- the checksum manifest ----------------------------------------------------

#: Name of the manifest, which lives in the results directory it covers.
CHECKSUM_FILENAME = "SHA256SUMS"

#: What the manifest says about itself, at the top of the file it is written to.
#: The limits are stated in the artefact rather than only in a commit message,
#: because the person who needs them is a reader opening the file years later and
#: deciding how much it proves.
CHECKSUM_HEADER = """\
# SHA-256 of every file under this directory, superseded/ included.
#
# CATCHES: a committed record edited afterwards -- including the fields no README
# table renders, which the README comparison cannot see -- a record deleted, and a
# record added without regenerating this file. `sentinel report --check` verifies
# it, so a stale manifest fails CI rather than passing quietly.
#
# DOES NOT CATCH: an edit that updates a record and this file together. Nothing
# here is a signature, and the script that regenerates it ships in this repo. What
# it buys is that such an edit becomes a visible line in the diff, beside the
# record it re-hashes, for a reviewer to question. It is a tripwire against a
# silent edit, not a defence against a determined one.
#
# Digests are over LF-normalised bytes. A Windows checkout carries CRLF where git
# stores LF, and a raw digest would disagree with CI over a difference git does not
# see; `sha256sum -c` will disagree with this file on such a checkout for the same
# reason.
#
# Generated by `uv run sentinel checksum`. Never edited by hand.
"""


def normalised_digest(path: Path | str) -> str:
    """SHA-256 of a file's bytes with CRLF collapsed to LF.

    Normalised for the reason `cli._read_text_keeping_newlines` normalises: git
    stores LF and checks out CRLF on Windows, so a raw digest would make the same
    committed record hash differently on two machines and fail CI for a difference
    git does not see.
    """
    return normalised_digest_of(Path(path).read_bytes())


def normalised_digest_of(payload: bytes) -> str:
    """:func:`normalised_digest` of bytes in hand, so a detail file's binding digest
    is computed exactly as `SHA256SUMS` computes it."""
    return hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()


def checksum_entries(directory: Path | str) -> dict[str, str]:
    """Digest of every file under `directory`, keyed by POSIX-relative path.

    Recursive, so `superseded/` is covered: those records are the ones the loader
    deliberately ignores, which would otherwise leave them the only files in the
    repository nothing watches. The manifest itself is excluded -- a file cannot
    state its own digest.
    """
    root = Path(directory)
    return {
        path.relative_to(root).as_posix(): normalised_digest(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != CHECKSUM_FILENAME
    }


def render_checksums(directory: Path | str) -> str:
    """The manifest text for a results directory, header included."""
    entries = checksum_entries(directory)
    lines = [f"{digest}  {name}" for name, digest in sorted(entries.items())]
    return CHECKSUM_HEADER + "\n".join(lines) + "\n"


def parse_checksums(text: str) -> dict[str, str]:
    """Digests by path from a manifest, ignoring comments and blank lines."""
    entries: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        digest, _, name = stripped.partition("  ")
        if not _is_hash(digest) or not name:
            raise ValueError(
                f"cannot parse checksum line {line!r}: expected '<sha256>  <path>'"
            )
        entries[name.strip()] = digest
    return entries


def verify_checksums(directory: Path | str) -> tuple[str, ...]:
    """Problems with a results directory against its manifest; empty when it agrees.

    Three kinds, all of which a stale manifest produces: a listed file that is gone,
    a present file nothing lists, and a digest that no longer matches. A manifest
    that only checked the files it happens to list would pass on a record committed
    without regenerating it, which is the commonest way this goes stale.
    """
    root = Path(directory)
    manifest = root / CHECKSUM_FILENAME
    if not manifest.is_file():
        return (
            f"no {CHECKSUM_FILENAME} in {root}; run `sentinel checksum` and commit it",
        )
    listed = parse_checksums(manifest.read_text(encoding="utf-8"))
    present = checksum_entries(root)
    problems = [
        f"{name} is listed in {CHECKSUM_FILENAME} but missing from {root}"
        for name in sorted(set(listed) - set(present))
    ]
    problems += [
        f"{name} is in {root} but not listed in {CHECKSUM_FILENAME}"
        for name in sorted(set(present) - set(listed))
    ]
    problems += [
        f"{name} does not match its digest in {CHECKSUM_FILENAME}: it has been "
        f"edited since the manifest was generated"
        for name in sorted(set(listed) & set(present))
        if listed[name] != present[name]
    ]
    return tuple(problems)


def write_checksums(directory: Path | str) -> Path:
    """Regenerate the manifest and return its path."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"no results directory at {root}")
    target = root / CHECKSUM_FILENAME
    target.write_text(render_checksums(root), encoding="utf-8", newline="\n")
    return target


def load_record(path: Path | str) -> ResultRecord:
    """Read one record, validating it on the way in.

    Validated on load as well as on construction: a record can be hand-edited after
    it is written, and a file with a field deleted should fail loudly rather than
    render a table with a hole in it.
    """
    source = Path(path)
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{source} does not contain a JSON object")
    try:
        return ResultRecord.from_dict(raw)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{source} is not a valid results record: {exc}") from exc


def load_records(directory: Path | str) -> tuple[ResultRecord, ...]:
    """Every record in a directory, sorted by timestamp then task then seed.

    A missing directory yields nothing rather than raising: before the first run
    there are no results, and that is the state the README renders as `PENDING`.

    Top level only, deliberately. `results/superseded/` holds records kept as history
    that back no current claim -- typically ones a schema change made invalid -- and
    a recursive glob would put them back into the tables.
    """
    root = Path(directory)
    if not root.is_dir():
        return ()
    records = [load_record(path) for path in sorted(root.glob("*.json"))]
    return tuple(
        sorted(
            records,
            key=lambda r: (r.provenance.timestamp, r.task, r.provenance.seeds),
        )
    )
