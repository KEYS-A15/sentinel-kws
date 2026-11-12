"""Detail files: the digest binding, the sums against the record, and the globs."""

from __future__ import annotations

import json
from pathlib import PurePosixPath

import numpy as np
import pytest

from sentinel_kws import detail, results, streaming
from sentinel_kws.labels import NUM_CLASSES

NAME = "false-activation-musan_x_y_seed0_20261013.jsonl.gz"


def _row(name, subset, group, fired):
    posteriors = np.full((4, NUM_CLASSES), 1.0 / NUM_CLASSES)
    return detail.recording_row(
        name=name,
        subset=subset,
        group=group,
        genres=None,
        samples=16000,
        scored_seconds=1.5,
        posteriors=posteriors,
        detections={
            "0.5": [streaming.Detection(i, w, 0.9, 1.0 + i) for i, w in enumerate(fired)]
        },
    )


def _write_run(root, rows=None):
    """One music track with vocals firing `on` twice, and the two records over it."""
    rows = rows or [_row("musan/music/a/t1.wav", "music", "vocals", ["on", "on"])]
    payload = detail.encode(detail.header(["0.5"]), rows)
    (root / results.DETAIL_DIR).mkdir(parents=True, exist_ok=True)
    (root / results.DETAIL_DIR / NAME).write_bytes(payload)
    reference = {
        "path": PurePosixPath(results.DETAIL_DIR, NAME).as_posix(),
        "sha256": results.normalised_digest_of(payload),
    }
    for subset in ("music", "music-vocals"):
        record = {
            "kind": "false-activation",
            "metrics": {
                "audio_subset": subset,
                "audio_files": 1,
                "scored_seconds": 1.5,
                "labels_by_threshold": {"0.5": {"on": 2, "off": 0}},
            },
            "detail": reference,
        }
        (root / f"{subset}.json").write_text(json.dumps(record), encoding="utf-8")


def test_a_bound_consistent_detail_file_passes(tmp_path):
    _write_run(tmp_path)
    assert detail.problems(tmp_path) == ()


def test_an_edited_detail_file_fails_its_digest(tmp_path):
    _write_run(tmp_path)
    target = tmp_path / results.DETAIL_DIR / NAME
    target.write_bytes(target.read_bytes() + b"\0")
    found = detail.problems(tmp_path)
    assert len(found) == 2
    assert all("not the file this run wrote" in p for p in found)


def test_a_missing_detail_file_is_reported(tmp_path):
    _write_run(tmp_path)
    (tmp_path / results.DETAIL_DIR / NAME).unlink()
    assert all("which is missing" in p for p in detail.problems(tmp_path))


def test_a_superseded_record_resolves_a_detail_file_current_records_still_name(tmp_path):
    _write_run(tmp_path)
    (tmp_path / "superseded").mkdir()
    (tmp_path / "music.json").rename(tmp_path / "superseded" / "music.json")
    assert detail.problems(tmp_path) == ()


def test_a_detail_found_by_the_root_fallback_still_has_its_digest_checked(tmp_path, capsys):
    """The fallback widens where a detail file is looked for, not what it must be.

    A superseded record whose detail file sits at the root, edited since, must fail
    `checksum --check` exactly as a record beside its own detail file would. The
    manifest is regenerated after the edit, so the digest binding is the only check
    left that can catch it.
    """
    from sentinel_kws import cli

    _write_run(tmp_path)
    head = results.git_commit_sha()
    for record_path in tmp_path.glob("*.json"):
        raw = json.loads(record_path.read_text(encoding="utf-8"))
        raw["provenance"] = {"git_commit": head}
        record_path.write_text(json.dumps(raw), encoding="utf-8")
    (tmp_path / "superseded").mkdir()
    (tmp_path / "music.json").rename(tmp_path / "superseded" / "music.json")
    target = tmp_path / results.DETAIL_DIR / NAME
    target.write_bytes(target.read_bytes() + b"\0")
    results.write_checksums(tmp_path)

    assert cli.main(["checksum", "--results-dir", str(tmp_path), "--check"]) == 1
    errors = capsys.readouterr().err
    assert "music.json names detail" in errors
    assert "not the file this run wrote" in errors


def test_a_detail_file_no_record_names_is_reported(tmp_path):
    _write_run(tmp_path)
    stray = tmp_path / results.DETAIL_DIR / ("other" + results.DETAIL_SUFFIX)
    stray.write_bytes(detail.encode(detail.header(["0.5"]), []))
    (found,) = detail.problems(tmp_path)
    assert "is named by no record" in found


def test_a_detail_that_disagrees_with_its_record_is_reported(tmp_path):
    # Correctly bound by digest, but not the pass the records describe: one firing
    # fewer. The digest alone would accept it.
    _write_run(tmp_path, [_row("musan/music/a/t1.wav", "music", "vocals", ["on"])])
    found = detail.problems(tmp_path)
    assert len(found) == 2
    assert all("at threshold 0.5" in p for p in found)


def test_a_group_record_counts_only_its_group(tmp_path):
    rows = [
        _row("musan/music/a/t1.wav", "music", "vocals", ["on", "on"]),
        _row("musan/music/a/t2.wav", "music", "instrumental", []),
    ]
    _write_run(tmp_path, rows)
    # The music record now has two files on disk and says one; the vocals record
    # is still right.
    (found,) = (p for p in detail.problems(tmp_path) if "file(s)" in p)
    assert found.startswith("music.json")


def test_a_detail_file_is_invisible_to_the_record_globs(tmp_path):
    """Why the suffix is `.jsonl.gz`: both record globs must skip it."""
    _write_run(tmp_path)
    for record in tmp_path.glob("*.json"):
        record.unlink()
    (tmp_path / NAME).write_bytes((tmp_path / results.DETAIL_DIR / NAME).read_bytes())
    assert results.load_records(tmp_path) == ()
    assert results.unreachable_commits(tmp_path) == ()


def test_encoding_is_byte_stable():
    rows = [_row("musan/music/a/t1.wav", "music", "vocals", ["on"])]
    assert detail.encode(detail.header(["0.5"]), rows) == detail.encode(
        detail.header(["0.5"]), rows
    )


@pytest.mark.parametrize(
    "path",
    ["x.jsonl.gz", "detail/x.json", "detail/sub/x.jsonl.gz", "other/x.jsonl.gz"],
)
def test_a_detail_reference_outside_the_scheme_is_refused(path):
    with pytest.raises(ValueError, match="must be detail/"):
        results.DetailFile(path=path, sha256="0" * 64)


def test_a_breakdown_counts_one_word_per_track_and_genre():
    rows = [
        _row("t1", "music", "instrumental", ["on", "on", "on", "off"]),
        _row("t2", "music", "instrumental", ["on"]),
        _row("t3", "music", "instrumental", []),
    ]
    rows[0]["genres"], rows[1]["genres"] = "jazz,blues", "jazz"
    out = detail.breakdown(rows, detail.header(["0.5"]), "on")
    assert out["count_by_threshold"] == {"0.5": 4}
    assert out["tracks_firing_by_threshold"] == {"0.5": 2}
    assert out["tracks_for_half_by_threshold"] == {"0.5": 1}
    assert out["top_tracks_by_threshold"]["0.5"] == [["t1", 3, 1.5], ["t2", 1, 1.5]]
    assert out["genre_count_by_threshold"]["0.5"] == {
        "(none)": 0, "blues": 3, "jazz": 4
    }
    assert out["genres"]["jazz"] == {"tracks": 2, "scored_seconds": 3.0}
    assert out["mean_posterior"] == pytest.approx(1.0 / NUM_CLASSES)
    assert out["windows"] == 12
