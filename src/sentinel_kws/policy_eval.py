"""What a policy-grid pass computes and what it refuses.

One inference pass, the whole of `policy.GRID` replayed over it. This module holds
the parts that are not I/O: scoring a detection stream per policy, latency, the two
parity checks against published records, and the pre-registration guard.

Decisions, and what each guards against:

- **Parity is a refusal, not a report.** The grid's `mean5` point must reproduce the
  published counts exactly, recording by recording. If it does not, the posteriors
  or the trigger differ from the published baseline's, and every other policy's
  number would be compared against a baseline that was not rerun.
- **Detection is scored on one instrument.** Every policy reads the stream laid out
  for five-window smoothing (`policy.within`); only its own warm-up changes how much
  gap audio it scored.
- **Eval and test refuse to run unregistered.** The criteria must be committed,
  unedited since, in the history of `HEAD`; the file is compared with what that commit
  holds, so a criterion moved after a dev run cannot reach an eval run.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from sentinel_kws import detection, streaming
from sentinel_kws import policy as policies
from sentinel_kws.policy_selection import parse
from sentinel_kws.results import threshold_label

#: The `preregistrations` block of `manifests/policy-criteria.json`.
BLOCK = "policy"


class ParityError(ValueError):
    """The replayed current policy does not reproduce the published counts."""


# --- detection ----------------------------------------------------------------


def latency_summary(latencies: Sequence[float | None]) -> dict[str, Any]:
    """Median and p10/p90 over the hits; None for each when nothing was hit."""
    hit = [v for v in latencies if v is not None]
    if not hit:
        return {"hits": 0, "median": None, "p10": None, "p90": None}
    p10, median, p90 = np.percentile(np.asarray(hit, dtype=np.float64), [10, 50, 90])
    return {"hits": len(hit), "median": float(median), "p10": float(p10), "p90": float(p90)}


def score_detection(
    plan: detection.DetectionPlan,
    times: np.ndarray,
    swept: Mapping[str, Mapping[Any, Sequence[streaming.Detection]]],
    instrument: streaming.StreamConfig,
) -> dict[str, dict[str, Any]]:
    """The `*_by_policy` metrics of a detection-policy record, from
    `replay.activations_by_policy`'s output."""
    keys = (
        "hits",
        "substitutions",
        "misses",
        "fires_in_tolerance",
        "gap_fires",
        "gap_scored_seconds",
        "latency",
    )
    out: dict[str, dict[str, Any]] = {f"{k}_by_policy": {} for k in keys}
    for label, by_threshold in swept.items():
        scored = detection.score(plan, times, by_threshold, instrument)
        for key in keys[:5]:
            out[f"{key}_by_policy"][label] = scored[f"{key}_by_threshold"]
        smoothing = policies.by_label(label).smoothing_windows
        out["gap_scored_seconds_by_policy"][label] = (
            detection.gap_decisions(plan, times, instrument, smoothing)
            * instrument.hop_seconds
        )
        out["latency_by_policy"][label] = {
            threshold_label(t): latency_summary(
                detection.latencies(plan, instrument, fired)
            )
            for t, fired in by_threshold.items()
        }
    return out


def latency_common(
    plan: detection.DetectionPlan,
    instrument: streaming.StreamConfig,
    swept: Mapping[str, Mapping[Any, Sequence[streaming.Detection]]],
    reference: str,
    chosen: str,
) -> dict[str, Any]:
    """Both points' latency over the clips both hit: each policy hits different
    clips, so their own medians are not over the same words."""

    def of(name: str) -> list[float | None]:
        policy, threshold = parse(name)
        by_threshold = {threshold_label(t): f for t, f in swept[policy.label].items()}
        return detection.latencies(plan, instrument, by_threshold[threshold])

    first, second = of(reference), of(chosen)
    both = [(a, b) for a, b in zip(first, second, strict=True)
            if a is not None and b is not None]
    return {
        "reference_point": reference,
        "chosen_point": chosen,
        "clips": len(both),
        "reference_latency": latency_summary([a for a, _ in both]),
        "chosen_latency": latency_summary([b for _, b in both]),
    }


#: What a published detection record and the replayed `mean5` must agree on.
_DETECTION_PARITY = (
    "split",
    "clips",
    "audio_seconds",
    "gap_scored_seconds",
    "hits_by_threshold",
    "substitutions_by_threshold",
    "misses_by_threshold",
    "fires_in_tolerance_by_threshold",
    "gap_fires_by_threshold",
    "hits_by_word_by_threshold",
)


def check_detection_parity(replayed: Mapping[str, Any], published: Any) -> None:
    """`replayed` is `detection.score` of the current policy; `published` a record."""
    differ = [k for k in _DETECTION_PARITY if replayed[k] != published.metrics[k]]
    if differ:
        raise ParityError(
            f"{policies.CURRENT.label} does not reproduce {published.filename}: "
            f"{differ} differ"
        )


def check_recording_parity(
    row: Mapping[str, Any],
    samples: int,
    scored_seconds: float,
    swept: Mapping[float, Sequence[streaming.Detection]],
) -> None:
    """One recording of the current policy against its published detail row, word by
    word at every published threshold."""
    problems = []
    if samples != row["samples"] or not math.isclose(
        scored_seconds, row["scored_seconds"], rel_tol=1e-9
    ):
        problems.append("length or scored seconds differ")
    mine = {threshold_label(t): sorted(d.label for d in fired) for t, fired in swept.items()}
    theirs = {t: sorted(d[0] for d in fired) for t, fired in row["detections"].items()}
    if set(mine) != set(theirs):
        problems.append(f"thresholds {sorted(mine)} against {sorted(theirs)}")
    problems += [
        f"at {t}: {mine[t]} against {theirs[t]}"
        for t in sorted(set(mine) & set(theirs))
        if mine[t] != theirs[t]
    ]
    if problems:
        raise ParityError(
            f"{policies.CURRENT.label} does not reproduce the published run on "
            f"{row['name']}: {'; '.join(problems)}"
        )


# --- pre-registration ---------------------------------------------------------


def _run(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(repo), capture_output=True)


def preregistration_problems(repo: Path, criteria: Path) -> tuple[str, ...]:
    """Why an eval-side run may not start; empty when the criteria are registered."""
    if not criteria.is_file():
        return (f"no criteria file at {criteria}",)
    now = json.loads(criteria.read_text(encoding="utf-8"))
    commit = now.get("preregistrations", {}).get(BLOCK, {}).get("commit")
    if not commit:
        return (f"{criteria.name} names no pre-registration commit",)
    if _run(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return (f"pre-registration commit {commit[:12]} is not in the history of HEAD",)
    relative = criteria.resolve().relative_to(repo.resolve()).as_posix()
    then = _run(repo, "show", f"{commit}:{relative}")
    readme = _run(repo, "show", f"{commit}:README.md")
    if then.returncode != 0 or readme.returncode != 0:
        return (f"{commit[:12]} does not hold {relative} and README.md",)
    registered = json.loads(then.stdout.decode("utf-8"))
    for held in (now, registered):
        held.pop("preregistrations", None)
    if now != registered:
        return (f"{criteria.name} differs from what {commit[:12]} registered",)
    text = readme.stdout.decode("utf-8")
    return tuple(
        f"criterion {number} is not in README.md at {commit[:12]}"
        for number, criterion in enumerate(now["criteria"], 1)
        if criterion not in text
    )


def is_committed(repo: Path, path: Path) -> bool:
    """Whether `path` is tracked at `HEAD` and unchanged since. Records are left out
    of the dirty check, so an uncommitted one has to be asked about by name."""
    try:
        relative = path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return False
    if _run(repo, "cat-file", "-e", f"HEAD:{relative}").returncode != 0:
        return False
    return _run(repo, "diff", "--quiet", "HEAD", "--", relative).returncode == 0
