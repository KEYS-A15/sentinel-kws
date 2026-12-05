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

#: A policy-grid pass stores per-recording counts, not detections: at 64 points a
#: detection list runs to tens of MB per seed.
FORMAT_POLICY = 2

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


def policy_header(grid_version: str, threshold_labels: Sequence[str]) -> dict[str, Any]:
    return {
        "format": FORMAT_POLICY,
        "grid_version": grid_version,
        "thresholds": list(threshold_labels),
    }


def policy_row(
    *,
    name: str,
    subset: str,
    samples: int,
    scored_seconds_by_policy: Mapping[str, float],
    detections: Mapping[str, Mapping[str, Sequence[streaming.Detection]]],
) -> dict[str, Any]:
    """One recording's firings per policy, threshold and word."""
    return {
        "name": name,
        "subset": subset,
        "samples": int(samples),
        "scored_seconds_by_policy": dict(scored_seconds_by_policy),
        "counts": {
            policy: {t: dict(Counter(d.label for d in fired)) for t, fired in swept.items()}
            for policy, swept in detections.items()
        },
    }


def encode(head: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [json.dumps(line, sort_keys=True, separators=(",", ":")) for line in (head, *rows)]
    return gzip.compress(("\n".join(lines) + "\n").encode("utf-8"), mtime=0)


def decode(payload: bytes) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    head, *rows = (json.loads(line) for line in gzip.decompress(payload).splitlines())
    if head.get("format") not in (FORMAT, FORMAT_POLICY):
        raise ValueError(
            f"detail format {head.get('format')!r}; this code reads {FORMAT} and "
            f"{FORMAT_POLICY}"
        )
    return head, rows


def problems(directory: Path | str) -> tuple[str, ...]:
    """Every way the detail files under `directory` fail to match their records.

    Raw JSON rather than `results.load_record`: this walks `superseded/` too, where a
    record may no longer validate under the current kinds and still names a detail
    file that has to be real.

    A detail path resolves against the record's own directory, then against `directory`.
    The fallback is for a superseded record whose detail file current records still
    name: a clean rerun derived from the same pass leaves the file where it is.
    """
    root = Path(directory)
    found: list[str] = []
    bound: set[Path] = set()
    for record_path in sorted(root.rglob("*.json")):
        raw = json.loads(record_path.read_text(encoding="utf-8"))
        ref = raw.get("detail")
        if not ref:
            continue
        parts = PurePosixPath(ref["path"]).parts
        target = record_path.parent.joinpath(*parts)
        if not target.is_file():
            target = root.joinpath(*parts)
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
        metrics = raw["metrics"]
        if raw["kind"] == results.KIND_FALSE_ACTIVATION.name:
            found += _false_activation_disagreements(
                record_path.name,
                metrics,
                subset_rows(decode(payload)[1], metrics["audio_subset"]),
            )
        elif raw["kind"] == results.KIND_FALSE_ACTIVATION_DERIVED.name:
            # Summed over the recordings it names, not a subset label: a held-out
            # set is the split manifest's choice, and the record carries that choice.
            named = set(metrics["audio_tracks"])
            found += _false_activation_disagreements(
                record_path.name,
                metrics,
                [r for r in decode(payload)[1] if r["name"] in named],
            )
        elif raw["kind"] == results.KIND_FALSE_ACTIVATION_POLICY.name:
            named = set(metrics["audio_tracks"])
            found += _policy_disagreements(
                record_path.name,
                metrics,
                [r for r in decode(payload)[1] if r["name"] in named],
            )
    for orphan in sorted(root.rglob(f"*{results.DETAIL_SUFFIX}")):
        if orphan.resolve() not in bound:
            found.append(
                f"{orphan.relative_to(root).as_posix()} is named by no record: a detail "
                "file nothing binds to a run has no provenance"
            )
    return tuple(found)


def _false_activation_disagreements(
    name: str, metrics: Mapping[str, Any], mine: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Where a false-activation record and the detail rows it covers disagree."""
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


def _policy_disagreements(
    name: str, metrics: Mapping[str, Any], mine: Sequence[Mapping[str, Any]]
) -> list[str]:
    """Where a policy-grid record and the detail rows it covers disagree."""
    found = []
    if len(mine) != metrics["audio_files"]:
        found.append(
            f"{name} counts {metrics['audio_files']} file(s); its detail has {len(mine)}"
        )
    for policy, scored in metrics["scored_seconds_by_policy"].items():
        added = math.fsum(r["scored_seconds_by_policy"][policy] for r in mine)
        if not math.isclose(added, scored, rel_tol=1e-9):
            found.append(f"{name} {policy} scored {scored} s; its detail sums to {added} s")
        for threshold, by_word in metrics["labels_by_policy"][policy].items():
            fired: Counter[str] = Counter()
            for r in mine:
                fired.update(r["counts"][policy][threshold])
            expected = Counter({word: n for word, n in by_word.items() if n})
            if fired != expected:
                found.append(
                    f"{name} {policy} at {threshold} counts {dict(expected)}; its detail "
                    f"has {dict(fired)}"
                )
    return found


def subset_rows(
    rows: Sequence[Mapping[str, Any]], subset: str
) -> list[Mapping[str, Any]]:
    """The rows a record of `subset` covers: `music` holds every group's rows,
    `music-vocals` only its own."""
    return [
        r
        for r in rows
        if r["subset"] == subset
        or (r["group"] is not None and f"{r['subset']}-{r['group']}" == subset)
    ]


#: How many tracks a breakdown names per threshold. Enough to see whether a handful
#: dominate; the full ranking is the detail file itself.
TOP_TRACKS = 10

#: The genre key for a recording MUSAN gives no genre.
NO_GENRE = "(none)"


def breakdown(
    rows: Sequence[Mapping[str, Any]], head: Mapping[str, Any], word: str
) -> dict[str, Any]:
    """Where one word's firings sit across a subset's recordings, and where the
    recordings sit in that word's posterior whether they fired or not.

    Counts, not shares: a share is derived from the count beside it, so a reader can
    check it. Genres come from MUSAN's comma-separated annotation and a track counts
    under every genre it lists, so genre counts overlap and do not sum to the total.
    `mean_posterior` weights every window equally; the quantiles are over per-track
    means, so one long track cannot hide that most tracks sit elsewhere.
    """
    index = list(head["classes"]).index(word)
    genres_of = [(r["genres"] or NO_GENRE).split(",") for r in rows]
    genre_tracks: Counter[str] = Counter(g for gs in genres_of for g in gs)
    genre_seconds: dict[str, float] = {}
    for r, gs in zip(rows, genres_of, strict=True):
        for g in gs:
            genre_seconds[g] = genre_seconds.get(g, 0.0) + r["scored_seconds"]

    count, firing, for_half, top, by_genre = {}, {}, {}, {}, {}
    for threshold in head["thresholds"]:
        per_track = [
            sum(1 for d in r["detections"].get(threshold, ()) if d[0] == word) for r in rows
        ]
        ranked = sorted(zip(per_track, rows, strict=True), key=lambda p: (-p[0], p[1]["name"]))
        total = sum(per_track)
        count[threshold] = total
        firing[threshold] = sum(1 for n in per_track if n)
        running, needed = 0, 0
        for n, _ in ranked:
            if 2 * running >= total:
                break
            running, needed = running + n, needed + 1
        for_half[threshold] = needed
        top[threshold] = [
            [r["name"], n, r["scored_seconds"]] for n, r in ranked[:TOP_TRACKS] if n
        ]
        fired_by_genre: Counter[str] = Counter()
        for n, gs in zip(per_track, genres_of, strict=True):
            for g in gs:
                fired_by_genre[g] += n
        by_genre[threshold] = {g: fired_by_genre[g] for g in sorted(genre_tracks)}

    windowed = [r for r in rows if r["windows"]]
    windows = sum(r["windows"] for r in windowed)
    track_means = np.array([r["mean_posterior"][index] for r in windowed])
    return {
        "word": word,
        "tracks": len(rows),
        "scored_seconds": math.fsum(r["scored_seconds"] for r in rows),
        "windows": windows,
        "mean_posterior": math.fsum(
            r["mean_posterior"][index] * r["windows"] for r in windowed
        )
        / windows,
        "track_mean_posterior_quantiles": dict(
            zip(
                ("min", "p25", "median", "p75", "max"),
                np.quantile(track_means, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(),
                strict=True,
            )
        ),
        "argmax_windows": sum(r["argmax_counts"][index] for r in rows),
        "genres": {
            g: {"tracks": genre_tracks[g], "scored_seconds": genre_seconds[g]}
            for g in sorted(genre_tracks)
        },
        "count_by_threshold": count,
        "tracks_firing_by_threshold": firing,
        "tracks_for_half_by_threshold": for_half,
        "top_tracks_by_threshold": top,
        "genre_count_by_threshold": by_genre,
    }
