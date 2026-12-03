"""The results schema is the enforcement point for the evidence rule.

Every metric value in this file is invented test data. None of it is a measurement
and none of it may ever be copied into the README: the numbers here exist to prove
that a record round-trips and that an incomplete or misspelled one is refused.

Rendering -- aggregation across seeds, PENDING, the README tables -- is
`test_reporting.py`.
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sentinel_kws import policy, policy_selection, results
from sentinel_kws.labels import LABELS, TARGET_WORDS
from sentinel_kws.results import (
    KINDS,
    DeviceInfo,
    Provenance,
    ResultRecord,
    RuntimeVersions,
    hash_mapping,
)

COMMIT = "0123456789abcdef0123456789abcdef01234567"
TIMESTAMP = "2026-09-12T14:30:00+00:00"
CONFIG = {"model": {"name": "dscnn", "width": 64}}
INPUT_HASH = "a" * 64

_FA_METRICS = {
    "audio_corpus": "MUSAN",
    "audio_subset": "noise",
    "audio_version": "openslr-17",
    "audio_archive_md5": "b" * 32,
    "audio_archive_sha256": "c" * 64,
    "audio_files": 3,
    "audio_seconds": 4000.0,
    "scored_seconds": 3600.0,
    "threshold": 0.85,
    "count_by_threshold": {"0.5": 5, "0.85": 2},
    "labels_by_threshold": {"0.5": {"on": 4, "go": 1}, "0.85": {"on": 2}},
}

_GRID = [p.label for p in policy.GRID]


def _per_policy(value):
    return {label: copy.deepcopy(value) for label in _GRID}


_GRID_FA = {
    **{k: v for k, v in _FA_METRICS.items() if not k.endswith(("by_threshold", "seconds"))},
    "audio_subset": "noise-dev",
    "audio_seconds": 4000.0,
    "audio_tracks": ["t1", "t2", "t3"],
    "split_sha256": "d" * 64,
    "half": "dev",
    "grid_version": policy.GRID_VERSION,
    "parity_source": "false-activation-musan-noise_invented_seed0_20261014.json",
    "scored_seconds_by_policy": _per_policy(3600.0),
    "count_by_policy": _per_policy(_FA_METRICS["count_by_threshold"]),
    "labels_by_policy": _per_policy(_FA_METRICS["labels_by_threshold"]),
}

_POINTS = [f"{label}@0.85" for label in _GRID]


#: Metric payloads that satisfy each kind exactly. Invented, not measured.
KIND_METRICS: dict[str, dict] = {
    "accuracy": {"test_accuracy": 0.5, "val_accuracy": 0.5, "parameters": 1234},
    "snr-sweep": {
        "accuracy_by_snr": {"clean": 0.5, "0": 0.25},
        "unknown_false_positive_by_snr": {"clean": 0.05, "0": 0.2},
        "unknown_clips_by_snr": {"clean": 20, "0": 20},
    },
    "latency": {"p50_ms": 1.0, "p95_ms": 2.0, "p99_ms": 3.0, "windows": 100},
    "false-activation": _FA_METRICS,
    "export-parity": {"max_abs_diff": 0.001, "windows": 64},
    "reproduction": {
        "reference_source": "accuracy_pytorch-cpu_invented_seed0_20260913.json",
        "candidate_source": "accuracy_pytorch-cpu_invented_seed0_20261003.json",
        "test_accuracy": 0.9439363817097416,
        "val_accuracy": 0.9420258149201488,
        "test_accuracy_delta": 0.0,
        "val_accuracy_delta": 0.0,
    },
    "false-activation-breakdown": {
        "source_record": "false-activation-musan-noise_invented_seed0_20261014.json",
        "audio_subset": "noise",
        "word": "on",
        "tracks": 3,
        "scored_seconds": 3600.0,
        "windows": 36000,
        "mean_posterior": 0.1,
        "track_mean_posterior_quantiles": {"min": 0.0, "median": 0.1, "max": 0.2},
        "argmax_windows": 100,
        "genres": {"(none)": {"tracks": 3, "scored_seconds": 3600.0}},
        "count_by_threshold": {"0.5": 4},
        "tracks_firing_by_threshold": {"0.5": 2},
        "tracks_for_half_by_threshold": {"0.5": 1},
        "top_tracks_by_threshold": {"0.5": [["t1", 3, 1200.0], ["t2", 1, 1200.0]]},
        "genre_count_by_threshold": {"0.5": {"(none)": 4}},
    },
    "false-activation-derived": {
        **{k: v for k, v in _FA_METRICS.items() if k != "audio_files"},
        "audio_subset": "music-heldout",
        "audio_files": 3,
        "source_record": "false-activation-musan-music_invented_seed0_20261014.json",
        "split_sha256": "d" * 64,
        "audio_tracks": ["t1", "t2", "t3"],
    },
    "detection": {
        "split": "test",
        "clips": 3,
        "clips_by_word": {w: (3 if w == "yes" else 0) for w in TARGET_WORDS},
        "audio_seconds": 12.6,
        "tolerance_seconds": 2.4,
        "gap_seconds": 2.4,
        "gap_scored_seconds": 3.0,
        "threshold": 0.85,
        "hits_by_threshold": {"0.5": 2, "0.85": 1},
        "substitutions_by_threshold": {"0.5": 1, "0.85": 0},
        "misses_by_threshold": {"0.5": 0, "0.85": 2},
        "fires_in_tolerance_by_threshold": {"0.5": 3, "0.85": 1},
        "gap_fires_by_threshold": {"0.5": 1, "0.85": 0},
        "hits_by_word_by_threshold": {
            t: {w: (n if w == "yes" else 0) for w in TARGET_WORDS}
            for t, n in (("0.5", 2), ("0.85", 1))
        },
    },
    "threshold-selection": {
        "rule": "invented",
        "split": "val",
        "seeds": [0, 1, 2],
        "clips": 3,
        "reference_threshold": "0.85",
        "selected_threshold": "0.5",
        "baseline_hits_by_threshold": {"0.5": [3, 3, 3], "0.85": [2, 2, 2]},
        "variant_hits_by_threshold": {"0.5": [2, 2, 2], "0.85": [1, 1, 1]},
        "source_records": ["a.json", "b.json", "c.json", "d.json", "e.json", "f.json"],
    },
    "false-activation-policy": _GRID_FA,
    "detection-policy": {
        "split": "val",
        "clips": 3,
        "clips_by_word": {w: (3 if w == "yes" else 0) for w in TARGET_WORDS},
        "audio_seconds": 12.6,
        "tolerance_seconds": 2.4,
        "gap_seconds": 2.4,
        "threshold": 0.85,
        "grid_version": policy.GRID_VERSION,
        "parity_source": "detection-val_invented_seed0_20261025.json",
        "latency_common": None,
        "hits_by_policy": _per_policy({"0.85": 2}),
        "substitutions_by_policy": _per_policy({"0.85": 0}),
        "misses_by_policy": _per_policy({"0.85": 1}),
        "fires_in_tolerance_by_policy": _per_policy({"0.85": 2}),
        "gap_fires_by_policy": _per_policy({"0.85": 0}),
        "gap_scored_seconds_by_policy": _per_policy(3.0),
        "latency_by_policy": _per_policy(
            {"0.85": {"hits": 2, "median": 0.1, "p10": 0.0, "p90": 0.2}}
        ),
    },
    "policy-selection": {
        "rule": policy_selection.RULE,
        "grid_version": policy.GRID_VERSION,
        "seeds": [0, 1, 2],
        "clips": 3,
        "reference_point": "mean5@0.85",
        "selected_policy": "mean1",
        "selected_threshold": "0.85",
        "feasible_points": sorted(_POINTS),
        "val_hits": {n: ([3, 3, 3] if n == "mean1@0.85" else [2, 2, 2]) for n in _POINTS},
        "dev_counts": {s: dict.fromkeys(_POINTS, 1) for s in policy_selection.SUBSETS},
        "dev_scored_seconds": {
            s: dict.fromkeys(_GRID, 3600.0) for s in policy_selection.SUBSETS
        },
        "source_records": [f"{i}.json" for i in range(12)],
    },
    "confusion": {
        "split": "test",
        "condition": "clean",
        "labels": list(LABELS),
        "confusion": [
            [3 if t == p else 0 for p in range(len(LABELS))] for t in range(len(LABELS))
        ],
    },
}

_TORCH_ONLY = RuntimeVersions(python="3.11.9", numpy="1.26.4", torch="2.4.1")
_WITH_BACKEND = RuntimeVersions(
    python="3.11.9", numpy="1.26.4", torch="2.4.1", backend_version="1.18.0"
)

#: Runtime versions sufficient for each kind's required provenance.
KIND_RUNTIME: dict[str, RuntimeVersions] = {
    "accuracy": _TORCH_ONLY,
    "snr-sweep": _TORCH_ONLY,
    "latency": _WITH_BACKEND,
    "false-activation": _WITH_BACKEND,
    "export-parity": _WITH_BACKEND,
    "reproduction": _TORCH_ONLY,
    "false-activation-breakdown": _TORCH_ONLY,
    "false-activation-derived": _TORCH_ONLY,
    "detection": _WITH_BACKEND,
    "threshold-selection": _TORCH_ONLY,
    "confusion": _TORCH_ONLY,
    "false-activation-policy": _WITH_BACKEND,
    "detection-policy": _WITH_BACKEND,
    "policy-selection": _TORCH_ONLY,
}

_TIMED_KINDS = (
    "latency",
    "false-activation",
    "detection",
    "false-activation-policy",
    "detection-policy",
)


def _device(kind: str = "accuracy", **overrides) -> DeviceInfo:
    fields = {
        "description": "Intel(R) Core(TM) i7-1185G7",
        "backend": "pytorch-cpu",
        "threads": 4 if kind in _TIMED_KINDS else None,
    }
    fields.update(overrides)
    return DeviceInfo(**fields)


def _provenance(kind: str = "accuracy", **overrides) -> Provenance:
    fields = {
        "git_commit": COMMIT,
        "git_dirty": False,
        "config": CONFIG,
        "config_hash": hash_mapping(CONFIG),
        "input_hash": INPUT_HASH,
        "seeds": (0,),
        "runtime": KIND_RUNTIME[kind],
        "device": _device(kind),
        "timestamp": TIMESTAMP,
    }
    fields.update(overrides)
    return Provenance(**fields)


def _record(kind: str = "accuracy", **overrides) -> ResultRecord:
    fields = {
        "kind": kind,
        "task": kind,
        "provenance": _provenance(kind),
        "duration_seconds": 12.5,
        "metrics": dict(KIND_METRICS[kind]),
    }
    fields.update(overrides)
    return ResultRecord(**fields)


def _accuracy_at(seed: int, value: float) -> ResultRecord:
    """One per-seed accuracy record. The value is invented test data."""
    return _record(
        "accuracy",
        provenance=_provenance("accuracy", seeds=(seed,)),
        metrics={"test_accuracy": value, "val_accuracy": value, "parameters": 1234},
    )


# --- every kind round trips ---------------------------------------------------


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_each_kind_accepts_its_required_fields_and_round_trips(kind, tmp_path):
    record = _record(kind)
    path = results.write_record(record, tmp_path)
    assert results.load_record(path) == record


@pytest.mark.parametrize("kind", sorted(k for k in KINDS if KINDS[k].required_provenance))
def test_each_kind_raises_naming_a_missing_required_provenance_field(kind):
    """Named, not merely refused: "invalid record" sends a reader to the wrong place.

    Parametrized only over kinds that declare extra provenance -- `reproduction`
    deliberately declares none, being pure arithmetic over two already-committed
    records, and a field required where it means nothing gets filled with junk.
    """
    required = KINDS[kind].required_provenance
    for path in required:
        section, attribute = path.split(".")
        if section == "device":
            stripped = _provenance(kind, device=_device(kind, **{attribute: None}))
        else:
            runtime = KIND_RUNTIME[kind]
            stripped = _provenance(
                kind,
                runtime=RuntimeVersions(
                    python=runtime.python,
                    numpy=runtime.numpy,
                    torch=None if attribute == "torch" else runtime.torch,
                    backend_version=(
                        None if attribute == "backend_version" else runtime.backend_version
                    ),
                ),
            )
        with pytest.raises(ValueError, match=path):
            _record(kind, provenance=stripped)


def test_repeatable_per_seed_defaults_to_false_and_only_reproduction_sets_it():
    """A kind opts into repeating a seed; the default is the aggregation-safe one."""
    assert {name for name, kind in KINDS.items() if kind.repeatable_per_seed} == {
        "reproduction"
    }


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_kind_declares_at_least_one_metric_key(kind):
    declared = KINDS[kind].metrics | KINDS[kind].variable_metrics
    assert declared, f"kind {kind} declares no metrics and so promises nothing"


def test_an_unknown_kind_is_refused():
    """A kind that validates nothing is a record that promises nothing."""
    with pytest.raises(ValueError, match="unknown record kind"):
        ResultRecord(
            kind="vibes",
            task="accuracy",
            provenance=_provenance(),
            duration_seconds=1.0,
            metrics=dict(KIND_METRICS["accuracy"]),
        )


@pytest.mark.parametrize("missing", results.CORE_PROVENANCE_FIELDS)
def test_a_record_missing_a_core_provenance_field_is_refused_by_name(tmp_path, missing):
    payload = _record().to_dict()
    del payload["provenance"][missing]
    path = tmp_path / "hand_edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        results.load_record(path)


@pytest.mark.parametrize(
    "missing", ["kind", "task", "provenance", "duration_seconds", "metrics"]
)
def test_a_record_missing_a_top_level_field_is_refused_by_name(tmp_path, missing):
    payload = _record().to_dict()
    del payload[missing]
    path = tmp_path / "hand_edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        results.load_record(path)


# --- metric keys must match the kind exactly ----------------------------------


def test_a_misspelled_metric_key_raises_rather_than_rendering_pending():
    """The inversion this guards: PENDING reads as unmeasured when the run happened."""
    metrics = {"test_acuracy": 0.5, "val_accuracy": 0.5, "parameters": 1234}
    with pytest.raises(ValueError, match="test_acuracy"):
        _record("accuracy", metrics=metrics)


def test_an_extra_metric_key_raises_and_names_it():
    metrics = {**KIND_METRICS["accuracy"], "train_accuracy": 0.9}
    with pytest.raises(ValueError, match="train_accuracy"):
        _record("accuracy", metrics=metrics)


def test_a_missing_metric_key_raises_and_names_it():
    metrics = dict(KIND_METRICS["accuracy"])
    del metrics["val_accuracy"]
    with pytest.raises(ValueError, match="val_accuracy"):
        _record("accuracy", metrics=metrics)


def test_an_empty_metrics_dict_is_refused():
    with pytest.raises(ValueError, match="requires metric key"):
        _record("accuracy", metrics={})


def test_a_metric_key_from_another_kind_is_refused():
    """Latency keys on an accuracy record is the copy-paste this catches."""
    with pytest.raises(ValueError, match="p50_ms"):
        _record("accuracy", metrics=dict(KIND_METRICS["latency"]))


def test_a_misspelled_sweep_condition_is_refused():
    """A sweep key that is neither 'clean' nor a number was measured and misfiled."""
    with pytest.raises(ValueError, match="snr_o"):
        _record(
            "snr-sweep",
            metrics={
                "accuracy_by_snr": {"clean": 0.5, "snr_o": 0.25},
                "unknown_false_positive_by_snr": {"clean": 0.1},
                "unknown_clips_by_snr": {"clean": 10},
            },
        )


def test_sweep_conditions_accept_clean_and_numbers():
    record = _record(
        "snr-sweep",
        metrics={
            "accuracy_by_snr": {"clean": 0.5, "20": 0.4, "-5": 0.1},
            "unknown_false_positive_by_snr": {"clean": 0.02, "20": 0.05, "-5": 0.3},
            "unknown_clips_by_snr": {"clean": 100, "20": 100, "-5": 100},
        },
    )
    assert set(record.metrics["accuracy_by_snr"]) == {"clean", "20", "-5"}


def test_a_variable_metric_must_be_a_non_empty_mapping():
    with pytest.raises(ValueError, match="mapping of condition"):
        _record(
            "snr-sweep",
            metrics={
                "accuracy_by_snr": 0.5,
                "unknown_false_positive_by_snr": {"clean": 0.1},
                "unknown_clips_by_snr": {"clean": 10},
            },
        )


def test_a_hand_edited_metric_key_is_caught_on_load(tmp_path):
    payload = _record().to_dict()
    payload["metrics"]["test_accuracy_mean"] = payload["metrics"].pop("test_accuracy")
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="test_accuracy_mean"):
        results.load_record(path)


def test_no_kind_declares_a_stored_aggregate():
    """Aggregates are computed at render time; a stored one cannot be checked."""
    for kind in KINDS.values():
        for key in kind.metrics | kind.variable_metrics:
            assert not key.endswith(("_mean", "_std", "_stdev")), (
                f"kind {kind.name} stores an aggregate in {key!r}"
            )


# --- input and config hashes --------------------------------------------------


@pytest.mark.parametrize("bad", ["", "n/a", "the test split", "abc"])
def test_an_input_hash_is_required_and_must_look_like_a_digest(bad):
    with pytest.raises(ValueError, match="input_hash"):
        _provenance(input_hash=bad)


def test_there_is_no_does_not_apply_sentinel():
    """A sentinel gets copied into records where it is not true."""
    assert not hasattr(results, "NOT_APPLICABLE")


def test_a_synthesised_input_spec_hashes_like_any_other_input():
    """A latency sweep hashes its generator spec, not a manifest it never read."""
    spec = {"kind": "synthetic", "shape": [1, 40, 98], "count": 1000, "seed": 0}
    provenance = _provenance("latency", input_hash=hash_mapping(spec))
    assert len(provenance.input_hash) == 64
    assert hash_mapping(spec) == hash_mapping(dict(reversed(list(spec.items()))))


def test_hashing_an_empty_mapping_is_refused():
    with pytest.raises(ValueError, match="identifies nothing"):
        hash_mapping({})


def test_config_hash_must_match_the_config_body():
    """A body edited after the fact would otherwise still claim to describe the run."""
    with pytest.raises(ValueError, match="does not match the config body"):
        _provenance(config_hash=hash_mapping({"model": {"name": "other"}}))


def test_a_hand_edited_config_body_is_caught_on_load(tmp_path):
    payload = _record().to_dict()
    payload["provenance"]["config"]["model"]["width"] = 128
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="config_hash"):
        results.load_record(path)


def test_build_provenance_derives_the_config_hash_itself():
    provenance = results.build_provenance(
        config=CONFIG, input_hash=INPUT_HASH, device=_device(), seeds=[0]
    )
    assert provenance.config_hash == hash_mapping(CONFIG)
    assert len(provenance.git_commit) == 40
    assert isinstance(provenance.git_dirty, bool)
    assert provenance.timestamp.endswith("+00:00")


# --- the dirty check, against a real repository ----------------------------------


def _run_git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path) -> Path:
    """A committed checkout shaped like this one: source, plus a tracked results/."""
    _run_git(tmp_path, "init", "-q")
    for key, value in (
        ("user.email", "test@example.invalid"),
        ("user.name", "test"),
        ("commit.gpgsign", "false"),
        ("core.autocrlf", "false"),
    ):
        _run_git(tmp_path, "config", key, value)
    (tmp_path / "train.py").write_text("print('train')\n", encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "README.md").write_text("records\n", encoding="utf-8")
    _run_git(tmp_path, "add", ".")
    _run_git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def _untracked(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n", encoding="utf-8")


def test_a_committed_tree_is_clean(repo):
    assert results.git_tree_is_dirty(repo) is False


def test_an_untracked_source_file_is_dirty(repo):
    """The case the check exists for: code the record's commit does not contain."""
    _untracked(repo / "augment.py")
    assert results.git_tree_is_dirty(repo) is True


def test_an_untracked_results_file_alone_is_clean(repo):
    """Seed 0's record must not mark seed 1 dirty: same commit, same config."""
    _untracked(repo / "results" / "accuracy_seed0.json")
    assert results.git_tree_is_dirty(repo) is False


def test_an_untracked_source_file_beside_a_results_file_is_dirty(repo):
    _untracked(repo / "results" / "accuracy_seed0.json")
    _untracked(repo / "augment.py")
    assert results.git_tree_is_dirty(repo) is True


def test_a_modified_tracked_source_file_is_dirty(repo):
    (repo / "train.py").write_text("print('changed')\n", encoding="utf-8")
    assert results.git_tree_is_dirty(repo) is True


def test_a_results_file_is_clean_before_anything_in_results_is_tracked(repo):
    """git collapses a wholly untracked directory to one `?? results/` line."""
    _run_git(repo, "rm", "-q", str(Path("results") / "README.md"))
    _run_git(repo, "commit", "-q", "-m", "no tracked records yet")
    _untracked(repo / "results" / "accuracy_seed0.json")
    assert results.git_tree_is_dirty(repo) is False


def test_a_file_merely_named_like_the_results_directory_still_counts(repo):
    """The exclusion is a path, not a prefix of a filename."""
    _untracked(repo / "results_scratch.py")
    assert results.git_tree_is_dirty(repo) is True


def test_the_excluded_directory_is_a_parameter(repo):
    _untracked(repo / "records" / "accuracy_seed0.json")
    assert results.git_tree_is_dirty(repo) is True
    assert results.git_tree_is_dirty(repo, exclude=Path("records")) is False
    # Naming another directory stops excluding the default one.
    _untracked(repo / "results" / "accuracy_seed0.json")
    assert results.git_tree_is_dirty(repo, exclude=Path("records")) is True


@pytest.mark.parametrize("exclude", ["", ".", "..", str(Path.cwd().resolve())])
def test_an_exclusion_that_is_not_a_path_inside_the_repo_raises(repo, exclude):
    with pytest.raises(ValueError, match="exclude"):
        results.git_tree_is_dirty(repo, exclude=exclude)


# --- one record per (task, seed) ----------------------------------------------


def test_a_record_carrying_several_seeds_is_refused():
    """The old multi-seed shape would be counted once and aggregate to itself."""
    with pytest.raises(ValueError, match="one record per"):
        _record("accuracy", provenance=_provenance(seeds=(0, 1, 2)))


def test_a_seedless_record_is_allowed():
    """An export parity check has no training seed to name."""
    record = _record("export-parity", provenance=_provenance("export-parity", seeds=()))
    assert record.provenance.seed is None


def test_duration_is_scalar_and_covers_one_seed():
    first = _accuracy_at(0, 0.5)
    second = _record(
        "accuracy",
        provenance=_provenance("accuracy", seeds=(1,)),
        duration_seconds=99.0,
    )
    assert first.duration_seconds != second.duration_seconds
    assert isinstance(first.duration_seconds, float)


def test_the_seed_appears_in_the_filename_so_seeds_do_not_collide(tmp_path):
    """Without it, three seeds of one task on one day overwrite each other."""
    written = {
        results.write_record(_accuracy_at(seed, 0.5), tmp_path).name for seed in (0, 1, 2)
    }
    assert len(written) == 3
    assert all("seed" in name for name in written)
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_a_seedless_record_keeps_the_plain_filename():
    record = _record("export-parity", provenance=_provenance("export-parity", seeds=()))
    assert "seed" not in record.filename
    assert record.filename.endswith("_20260912.json")


# --- the dirty flag -----------------------------------------------------------


def test_the_dirty_flag_is_recorded_not_rejected(tmp_path):
    """A dirty run is legitimate; publishing one as evidence is the reader's call."""
    record = _record("accuracy", provenance=_provenance(git_dirty=True))
    path = results.write_record(record, tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert raw["provenance"]["git_dirty"] is True
    assert results.load_record(path).provenance.git_dirty is True


def test_dirty_flag_must_be_a_bool():
    """A truthy string would record every run as dirty and read as if checked."""
    with pytest.raises(ValueError, match="git_dirty"):
        _provenance(git_dirty="no")


@pytest.mark.parametrize("placeholder", ["unknown", "HEAD", "not-a-sha", "abc", "   "])
def test_a_placeholder_commit_is_refused(placeholder):
    """A non-empty placeholder passes an emptiness check and tells a reader nothing."""
    with pytest.raises(ValueError, match="git_commit"):
        _provenance(git_commit=placeholder)


# --- serialisation ------------------------------------------------------------


def test_round_trip_preserves_numpy_values(tmp_path):
    """Metrics arrive from numpy code; a np.float32 must survive as a number."""
    metrics = {
        "test_accuracy": np.float32(0.5),
        "val_accuracy": np.float64(0.25),
        "parameters": np.int64(1234),
    }
    path = results.write_record(_record("accuracy", metrics=metrics), tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert raw["metrics"]["test_accuracy"] == pytest.approx(0.5)
    assert isinstance(raw["metrics"]["val_accuracy"], float)
    assert raw["metrics"]["parameters"] == 1234


def test_written_json_is_stable_and_readable(tmp_path):
    """Sorted keys and indentation, so a results diff in review is reviewable."""
    path = results.write_record(_record(), tmp_path)
    text = Path(path).read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert '"git_commit"' in text
    assert text.index('"duration_seconds"') < text.index('"metrics"')


def test_a_future_schema_version_is_refused(tmp_path):
    payload = _record().to_dict()
    payload["schema_version"] = results.SCHEMA_VERSION + 1
    path = tmp_path / "future.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version"):
        results.load_record(path)


def test_load_records_returns_nothing_before_the_first_run(tmp_path):
    """The pre-measurement state is an empty directory, not an error."""
    assert results.load_records(tmp_path / "results") == ()


def test_load_records_sorts_by_timestamp_then_seed(tmp_path):
    for seed in (2, 0, 1):
        results.write_record(_accuracy_at(seed, 0.9), tmp_path)
    assert [r.provenance.seed for r in results.load_records(tmp_path)] == [0, 1, 2]


def test_a_same_day_rerun_will_not_silently_replace_its_predecessor(tmp_path):
    """Overwriting destroys the evidence that two measurements disagreed."""
    record = _record()
    results.write_record(record, tmp_path)
    with pytest.raises(FileExistsError, match="overwrite=True"):
        results.write_record(record, tmp_path)
    assert results.write_record(record, tmp_path, overwrite=True).exists()


def test_filename_slugs_a_device_description_safely():
    """A device string with spaces and parentheses must not break a checkout."""
    device = _device("latency", description="Intel(R) Core(TM) i7 @ 3.00GHz")
    record = _record("latency", provenance=_provenance("latency", device=device))
    name = record.filename
    assert name == "latency_pytorch-cpu_intel-r-core-tm-i7-3-00ghz_seed0_20260912.json"
    assert not any(c in name for c in ' ()@:"\\/')


def test_filename_date_comes_from_the_record_timestamp():
    provenance = _provenance(timestamp="2027-01-02T03:04:05+00:00")
    assert _record(provenance=provenance).filename.endswith("_20270102.json")


def test_the_written_path_matches_the_derived_filename(tmp_path):
    record = _record()
    assert results.write_record(record, tmp_path).name == record.filename


def test_write_creates_the_results_directory(tmp_path):
    target = tmp_path / "nested" / "results"
    assert results.write_record(_record(), target).parent == target


# --- no torch -----------------------------------------------------------------


def test_results_module_does_not_import_torch():
    """Structural: the on-device write path cannot depend on a training stack.

    Parsed rather than grepped -- the module docstring discusses torch by name, and a
    substring search on its own source finds that instead of an import.
    """
    import ast

    tree = ast.parse(Path(results.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported
    assert imported <= {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "hashlib",
        "importlib",
        "json",
        "math",
        "numpy",
        "pathlib",
        "platform",
        "re",
        "sentinel_kws",
        "statistics",
        "subprocess",
        "typing",
    }, f"results.py may only import numpy and the standard library, got {sorted(imported)}"


def test_runtime_versions_read_packages_without_importing_them():
    import sys

    versions = RuntimeVersions.collect(backend_package="numpy")
    assert versions.python == ".".join(str(v) for v in sys.version_info[:3])
    assert versions.numpy == np.__version__
    assert versions.backend_version == np.__version__
    assert versions.torch is None or isinstance(versions.torch, str)


def test_an_absent_package_is_recorded_as_an_explicit_null(tmp_path):
    """'Not installed here' and 'nobody wrote this down' must not look the same."""
    assert RuntimeVersions.collect(backend_package="definitely-not-installed") \
        .backend_version is None
    path = results.write_record(_record(), tmp_path)
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert "backend_version" in raw["provenance"]["runtime"]
    assert raw["provenance"]["runtime"]["backend_version"] is None


def test_utc_timestamp_is_iso_and_utc():
    from datetime import datetime

    parsed = datetime.fromisoformat(results.utc_timestamp())
    assert parsed.utcoffset() is not None
    assert parsed.utcoffset().total_seconds() == 0


# --- grouped condition keys ---------------------------------------------------


def test_grouped_sweep_metrics_with_mismatched_conditions_are_refused_at_construction():
    """A rate at 5 dB with no count at 5 dB must fail when written, not when rendered."""
    with pytest.raises(ValueError, match="share condition keys"):
        _record(
            "snr-sweep",
            metrics={
                "accuracy_by_snr": {"clean": 0.5, "5": 0.4},
                "unknown_false_positive_by_snr": {"clean": 0.1, "5": 0.2},
                "unknown_clips_by_snr": {"clean": 10},
            },
        )


def test_a_condition_group_must_name_declared_variable_metrics():
    with pytest.raises(ValueError, match="not declared"):
        results.RecordKind(
            name="invented",
            variable_metrics=frozenset({"a_by_snr", "b_by_snr"}),
            condition_groups=(frozenset({"a_by_snr", "c_by_snr"}),),
        )


def test_the_sweep_kind_groups_the_rate_with_its_count():
    assert any(
        {"unknown_false_positive_by_snr", "unknown_clips_by_snr"} <= group
        for group in results.KIND_SNR_SWEEP.condition_groups
    )


def test_load_records_ignores_records_in_subdirectories(tmp_path):
    """results/superseded/ holds history that backs no claim; it must never render.

    The stale file is not even valid JSON for a record: a recursive loader would
    raise on it, and a lenient one would render it.
    """
    results.write_record(_accuracy_at(0, 0.9), tmp_path)
    results.write_record(_accuracy_at(1, 0.9), tmp_path / "superseded")
    (tmp_path / "superseded" / "stale.json").write_text("{}", encoding="utf-8")
    assert [r.provenance.seed for r in results.load_records(tmp_path)] == [0]


# --- the results directory a run actually writes to -------------------------------


def test_a_non_default_results_dir_is_the_directory_the_dirty_check_consults(repo):
    """`--results-dir out` must exclude `out`, not `results`."""
    _untracked(repo / "out" / "accuracy_seed0.json")
    assert results.git_tree_is_dirty(repo) is True
    excluded = results.repo_relative_results_dir(repo / "out", repo)
    assert excluded == Path("out")
    assert results.git_tree_is_dirty(repo, exclude=excluded) is False


def test_a_results_dir_outside_the_repository_excludes_nothing(repo, tmp_path_factory):
    """Nothing written outside the tree can appear in `git status`.

    Excluding some unrelated path instead would quietly narrow the check.
    """
    outside = tmp_path_factory.mktemp("elsewhere")
    assert results.repo_relative_results_dir(outside, repo) is None
    assert results.git_tree_is_dirty(repo, exclude=None) is False
    _untracked(repo / "augment.py")
    assert results.git_tree_is_dirty(repo, exclude=None) is True


def test_the_repository_root_as_a_results_dir_excludes_nothing(repo):
    """Excluding the root is a disabled check, not an exclusion."""
    assert results.repo_relative_results_dir(repo, repo) is None


def test_an_unset_results_dir_keeps_the_default_exclusion(repo):
    assert results.repo_relative_results_dir(None, repo) == results.DEFAULT_RESULTS_DIR


def test_build_provenance_excludes_the_directory_it_will_write_to(repo):
    """The record a run is about to write must not mark that same run dirty."""
    _untracked(repo / "out" / "accuracy_seed0.json")
    device = DeviceInfo(description="test cpu", backend="pytorch-cpu")
    common = {
        "config": CONFIG,
        "input_hash": INPUT_HASH,
        "device": device,
        "repo": repo,
    }
    assert results.build_provenance(**common, results_dir=repo / "out").git_dirty is False
    # Without it, the previous seed's own output flags the next run.
    assert results.build_provenance(**common).git_dirty is True


# --- the checksum manifest --------------------------------------------------------


@pytest.fixture
def covered(tmp_path) -> Path:
    """A results directory with a record, a superseded record, and a fresh manifest."""
    directory = tmp_path / "results"
    results.write_record(_accuracy_at(0, 0.9), directory)
    results.write_record(_accuracy_at(1, 0.9), directory / "superseded")
    results.write_checksums(directory)
    return directory


def test_a_fresh_manifest_verifies(covered):
    assert results.verify_checksums(covered) == ()


def test_the_manifest_covers_the_superseded_directory(covered):
    listed = results.parse_checksums(
        (covered / results.CHECKSUM_FILENAME).read_text(encoding="utf-8")
    )
    assert any(name.startswith("superseded/") for name in listed)


def test_an_edited_record_is_caught_even_in_a_field_no_table_renders(covered):
    """The half the README comparison cannot see: val_accuracy renders nowhere."""
    record = next(covered.glob("*.json"))
    payload = json.loads(record.read_text(encoding="utf-8"))
    payload["metrics"]["val_accuracy"] = 0.99
    record.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    problems = results.verify_checksums(covered)
    assert any(record.name in problem and "edited" in problem for problem in problems)


def test_an_edited_superseded_record_is_caught(covered):
    """Those files are never edited; the manifest is what enforces the sentence."""
    record = next((covered / "superseded").glob("*.json"))
    record.write_text("{}\n", encoding="utf-8")
    assert any("superseded/" in problem for problem in results.verify_checksums(covered))


def test_a_record_added_without_regenerating_is_a_stale_manifest(covered):
    """The commonest way it goes stale, and it must not pass."""
    results.write_record(_accuracy_at(2, 0.9), covered)
    assert any("not listed" in problem for problem in results.verify_checksums(covered))


def test_a_deleted_record_is_a_stale_manifest(covered):
    next(covered.glob("*.json")).unlink()
    assert any("missing from" in problem for problem in results.verify_checksums(covered))


def test_a_directory_with_no_manifest_is_refused(tmp_path):
    results.write_record(_accuracy_at(0, 0.9), tmp_path / "results")
    problems = results.verify_checksums(tmp_path / "results")
    assert problems and results.CHECKSUM_FILENAME in problems[0]


def test_crlf_and_lf_copies_of_one_record_hash_alike(tmp_path):
    """git stores LF and checks out CRLF on Windows; CI must not fail over that."""
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{\n  "a": 1\n}\n')
    crlf.write_bytes(b'{\r\n  "a": 1\r\n}\r\n')
    assert results.normalised_digest(lf) == results.normalised_digest(crlf)


def test_the_manifest_states_what_it_does_and_does_not_catch():
    assert "CATCHES:" in results.CHECKSUM_HEADER
    assert "DOES NOT CATCH:" in results.CHECKSUM_HEADER


def test_a_manifest_line_that_cannot_be_parsed_raises():
    with pytest.raises(ValueError, match="cannot parse checksum line"):
        results.parse_checksums("not-a-digest  results.json\n")


def test_the_committed_results_directory_matches_its_manifest():
    """The evidence behind every README number, as committed."""
    for parent in Path(results.__file__).resolve().parents:
        directory = parent / "results"
        if directory.is_dir():
            assert results.verify_checksums(directory) == ()
            return
    pytest.fail("no results/ directory found in the repository")


# --- the false-activation record ------------------------------------------------


def _false_activation(**metrics) -> ResultRecord:
    return _record(
        "false-activation", metrics={**KIND_METRICS["false-activation"], **metrics}
    )


def test_a_detail_reference_round_trips_and_is_absent_when_unset(tmp_path):
    import dataclasses

    from sentinel_kws.results import DetailFile

    plain = _false_activation()
    assert "detail" not in plain.to_dict()
    bound = dataclasses.replace(
        plain, detail=DetailFile(path="detail/run.jsonl.gz", sha256="a" * 64)
    )
    loaded = results.load_record(results.write_record(bound, tmp_path))
    assert loaded.detail == bound.detail


@pytest.mark.parametrize(
    "key",
    ["audio_corpus", "audio_subset", "audio_version", "audio_archive_md5",
     "audio_archive_sha256", "audio_seconds", "scored_seconds"],
)
def test_a_false_activation_record_is_refused_without_its_source_or_duration(key):
    metrics = dict(KIND_METRICS["false-activation"])
    del metrics[key]
    with pytest.raises(ValueError, match=key):
        _record("false-activation", metrics=metrics)


@pytest.mark.parametrize("key", ["audio_corpus", "audio_subset", "audio_version"])
def test_an_empty_audio_source_field_is_refused(key):
    with pytest.raises(ValueError, match=key):
        _false_activation(**{key: "  "})


@pytest.mark.parametrize(
    ("key", "value"),
    [("audio_archive_md5", "c" * 64), ("audio_archive_sha256", "b" * 32),
     ("audio_archive_md5", "not-a-digest")],
)
def test_the_archive_digests_must_be_what_they_claim_to_be(key, value):
    with pytest.raises(ValueError, match=key):
        _false_activation(**{key: value})


@pytest.mark.parametrize(
    ("audio", "scored"), [(4000.0, 0.0), (4000.0, -1.0), (3600.0, 4000.0)]
)
def test_the_scored_duration_must_be_positive_and_within_the_audio(audio, scored):
    with pytest.raises(ValueError, match="scored_seconds"):
        _false_activation(audio_seconds=audio, scored_seconds=scored)


def test_a_rate_or_an_interval_is_never_stored():
    """Derived at render time from count and duration, so a reader can check them."""
    declared = KINDS["false-activation"].metrics | KINDS["false-activation"].variable_metrics
    assert not any("rate" in key or "interval" in key for key in declared)
    with pytest.raises(ValueError, match="rate_per_hour"):
        _false_activation(rate_per_hour=2.0)


def test_the_configured_threshold_must_be_among_those_measured():
    with pytest.raises(ValueError, match="configured threshold"):
        _false_activation(threshold=0.9)


def test_a_threshold_key_must_be_spelled_as_threshold_label_spells_it():
    """`0.850` would render PENDING in the `0.85` row."""
    with pytest.raises(ValueError, match="0.850"):
        _false_activation(
            count_by_threshold={"0.5": 5, "0.850": 2},
            labels_by_threshold={"0.5": {"on": 5}, "0.850": {"on": 2}},
        )


def test_counts_and_labels_must_cover_the_same_thresholds():
    with pytest.raises(ValueError, match="share condition keys"):
        _false_activation(labels_by_threshold={"0.85": {"on": 2}})


def test_the_labels_must_add_up_to_the_count():
    with pytest.raises(ValueError, match="sum to 3"):
        _false_activation(
            labels_by_threshold={"0.5": {"on": 4, "go": 1}, "0.85": {"on": 3}}
        )


@pytest.mark.parametrize("label", ["_unknown_", "_silence_", "marvin"])
def test_a_label_the_trigger_cannot_fire_is_refused(label):
    with pytest.raises(ValueError, match="cannot fire"):
        _false_activation(
            labels_by_threshold={"0.5": {"on": 4, label: 1}, "0.85": {"on": 2}}
        )


def test_a_count_that_rises_with_the_threshold_is_refused():
    """The trigger guarantees the opposite; a record breaking it did not come from it."""
    with pytest.raises(ValueError, match="cannot fire more often"):
        _false_activation(
            count_by_threshold={"0.5": 1, "0.85": 2},
            labels_by_threshold={"0.5": {"on": 1}, "0.85": {"on": 2}},
        )


def test_a_measured_zero_is_a_valid_record():
    _false_activation(
        count_by_threshold={"0.5": 0, "0.85": 0},
        labels_by_threshold={"0.5": {}, "0.85": {}},
    )


# --- the confusion kind -------------------------------------------------------


def _confusion(**metrics) -> ResultRecord:
    return _record("confusion", metrics={**KIND_METRICS["confusion"], **metrics})


def test_a_confusion_matrix_in_another_label_order_is_refused():
    """Read against a different order, every count lands on a wrong class."""
    with pytest.raises(ValueError, match="in that order"):
        _confusion(labels=list(reversed(LABELS)))


@pytest.mark.parametrize(
    "matrix",
    [
        [[1] * len(LABELS)] * (len(LABELS) - 1),
        [[1] * (len(LABELS) - 1)] * len(LABELS),
        [[0.5] * len(LABELS)] * len(LABELS),
        [[-1] * len(LABELS)] * len(LABELS),
    ],
    ids=["short", "narrow", "fractional", "negative"],
)
def test_a_confusion_matrix_that_is_not_square_counts_is_refused(matrix):
    with pytest.raises(ValueError, match="list of counts"):
        _confusion(confusion=matrix)


def test_an_empty_confusion_matrix_is_refused():
    with pytest.raises(ValueError, match="counts no examples"):
        _confusion(confusion=[[0] * len(LABELS)] * len(LABELS))


@pytest.mark.parametrize(
    ("kind", "change", "match"),
    [
        ("false-activation-policy", {"grid_version": "other"}, "grid_version"),
        ("false-activation-policy", {"count_by_policy": {"mean5": {}}}, "exactly the grid"),
        ("detection-policy", {"misses_by_policy": _per_policy({"0.85": 0})}, "partition"),
        ("policy-selection", {"selected_policy": "max3"}, "stored counts select"),
        ("policy-selection", {"rule": "another"}, "committed rule"),
    ],
)
def test_a_grid_record_that_contradicts_itself_is_refused(kind, change, match):
    with pytest.raises(ValueError, match=match):
        _record(kind, metrics={**KIND_METRICS[kind], **change})
