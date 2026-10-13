"""Per-recording detail files: committed evidence that no table renders.

A pass computes more than its records store. The false-activation pass had every
track's detections in hand and kept only per-subset totals, so "are the firings
spread across tracks or concentrated in a few?" cost a rerun. A detail file is the
run's per-recording breakdown, written beside its records under
`results/detail/`.

It is evidence, not a side file, and is held to the same rules:

- **Bound by digest.** Every record of the run names the file and its SHA-256
  (:class:`~sentinel_kws.results.DetailFile`). :func:`problems` recomputes it, so a
  detail file regenerated, edited or swapped after the fact fails
  `sentinel checksum --check`, and so does one that no record names.
- **Consistent with its records.** :func:`problems` also re-adds the per-recording
  rows and requires them to equal each record's file count, scored duration and
  per-threshold, per-word counts. The digest proves the file is the one the record
  named; the sums prove it describes the same pass.
- **Never rendered.** `results.load_records` reads top-level `*.json` only. A number
  from a detail file reaches the README only through a script that derives it and
  writes a record of its own -- never by hand.

Format: gzipped JSON Lines. The first line is a header (`format`, the class order of
the posterior vectors, the thresholds, and the field order of a detection); each
further line is one recording. Compressed with `mtime=0`, so the bytes are a pure
function of the content and a bit-for-bit rerun produces a bit-for-bit file.

numpy and the standard library only.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from sentinel_kws import results, streaming
from sentinel_kws.labels import LABELS, NUM_CLASSES

#: Bumped when a row's shape changes.
FORMAT = 1

#: The order of each detection's fields in a row: a list per detection rather than
#: an object, because there are ~10^5 of them and the keys would dominate the file.
DETECTION_FIELDS = ("label", "score", "timestamp")


def header(threshold_labels: Sequence[str]) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "classes": list(LABELS),
        "thresholds": list(threshold_labels),
        "detection_fields": list(DETECTION_FIELDS),
    }


def recording_row(
    *,
    name: str,
    subset: str,
    group: str | None,
    genres: str | None,
    samples: int,
    scored_seconds: float,
    posteriors: np.ndarray,
    detections: Mapping[str, Sequence[streaming.Detection]],
) -> dict[str, Any]:
    """One recording's line.

    `mean_posterior` and `argmax_counts` are over every window's raw, unsmoothed
    posteriors, not just the ones that fired. Firings show where a threshold was
    crossed; these show where the recording sits relative to each class across all
    of it, which is the question a threshold cannot answer. `mean_posterior` is
    `None` for a recording too short to hold one window.
    """
    windows = len(posteriors)
    return {
        "name": name,
        "subset": subset,
        "group": group,
        "genres": genres,
        "samples": int(samples),
        "scored_seconds": float(scored_seconds),
        "windows": windows,
        "mean_posterior": posteriors.mean(axis=0).tolist() if windows else None,
        "argmax_counts": np.bincount(
            posteriors.argmax(axis=1), minlength=NUM_CLASSES
        ).tolist()
        if windows
        else [0] * NUM_CLASSES,
        "detections": {
            threshold: [[d.label, float(d.score), float(d.timestamp)] for d in fired]
            for threshold, fired in detections.items()
        },
    }


def encode(head: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [json.dumps(line, sort_keys=True, separators=(",", ":")) for line in (head, *rows)]
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


def decode(payload: bytes) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    head, *rows = (json.loads(line) for line in gzip.decompress(payload).splitlines())
    if head.get("format") != FORMAT:
        raise ValueError(f"detail format {head.get('format')!r}; this code reads {FORMAT}")
    return head, rows


def problems(directory: Path | str) -> tuple[str, ...]:
    """Every way the detail files under `directory` fail to match their records.

    Raw JSON rather than `results.load_record`: this walks `superseded/` too, where a
    record may no longer validate under the current kinds and still names a detail
    file that has to be real.
    """
    root = Path(directory)
    found: list[str] = []
    bound: set[Path] = set()
    for record_path in sorted(root.rglob("*.json")):
        raw = json.loads(record_path.read_text(encoding="utf-8"))
        ref = raw.get("detail")
        if not ref:
            continue
        target = record_path.parent.joinpath(*PurePosixPath(ref["path"]).parts)
        bound.add(target.resolve())
        if not target.is_file():
            found.append(f"{record_path.name} names detail {ref['path']}, which is missing")
            continue
        payload = target.read_bytes()
        if results.normalised_digest_of(payload) != ref["sha256"]:
            found.append(
                f"{record_path.name} names detail {ref['path']} with a digest the file "
                "does not have: it is not the file this run wrote"
            )
            continue
        if raw["kind"] == results.KIND_FALSE_ACTIVATION.name:
            found += _false_activation_disagreements(
                record_path.name, raw["metrics"], decode(payload)[1]
            )
    for orphan in sorted(root.rglob(f"*{results.DETAIL_SUFFIX}")):
        if orphan.resolve() not in bound:
            found.append(
                f"{orphan.relative_to(root).as_posix()} is named by no record: a detail "
                "file nothing binds to a run has no provenance"
            )
    return tuple(found)


def _false_activation_disagreements(
    name: str, metrics: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Where a false-activation record and the detail rows of its subset disagree."""
    subset = metrics["audio_subset"]
    mine = [
        r
        for r in rows
        if r["subset"] == subset
        or (r["group"] is not None and f"{r['subset']}-{r['group']}" == subset)
    ]
    found = []
    if len(mine) != metrics["audio_files"]:
        found.append(
            f"{name} counts {metrics['audio_files']} file(s); its detail has {len(mine)}"
        )
    scored = math.fsum(r["scored_seconds"] for r in mine)
    if not math.isclose(scored, metrics["scored_seconds"], rel_tol=1e-9):
        found.append(
            f"{name} scored {metrics['scored_seconds']} s; its detail sums to {scored} s"
        )
    for threshold, by_word in metrics["labels_by_threshold"].items():
        fired = Counter(d[0] for r in mine for d in r["detections"].get(threshold, ()))
        expected = Counter({word: n for word, n in by_word.items() if n})
        if fired != expected:
            found.append(
                f"{name} at threshold {threshold} counts {dict(expected)}; its detail "
                f"has {dict(fired)}"
            )
    return found
