"""The MUSAN music split: by artist, stratified, re-checkable from its own rows."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from sentinel_kws.data import music_split
from sentinel_kws.data.music_split import EXCLUDED, HELDOUT, TRAIN, Track

COMMITTED = Path(__file__).resolve().parents[1] / music_split.DEFAULT_MANIFEST


#: Artist names no two of which the near-duplicate check would confuse.
TREES = (
    "Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel", "Ivy", "Juniper",
    "Kauri", "Larch", "Maple", "Nutmeg", "Oak", "Pine", "Quince", "Rowan", "Spruce", "Teak",
)


def _tracks() -> list[Track]:
    """Ten one-track western-art artists, ten others, one artist bigger than any
    quota, an alias of an artist, and an unannotated track."""
    tracks = [
        Track(f"wa-{i}", f"musan/music/x/wa-{i}.wav", TREES[i], "westernart", 100)
        for i in range(10)
    ]
    tracks += [
        Track(f"pop-{i}", f"musan/music/x/pop-{i}.wav", TREES[10 + i], "pop", 100)
        for i in range(10)
    ]
    tracks += [
        Track(f"big-{i}", f"musan/music/x/big-{i}.wav", "Kevin_MacLeod", "jazz", 100)
        for i in range(10)
    ]
    tracks.append(Track("alias", "musan/music/x/alias.wav", "Kevin_MacLoad", "jazz", 100))
    tracks.append(Track("none", "musan/music/x/none.wav", None, None, 100))
    return tracks


def test_no_artist_is_on_both_sides_and_an_alias_follows_its_artist():
    split = music_split.assign(_tracks())
    sides: dict[str, set[str]] = {TRAIN: set(), HELDOUT: set()}
    for t in _tracks():
        if t.artist is not None:
            sides[split[t.id]].add(music_split.canonical_artist(t.artist))
    assert not sides[TRAIN] & sides[HELDOUT]
    assert split["alias"] == split["big-0"]


def test_an_artist_bigger_than_the_quota_trains_and_unannotated_is_excluded():
    split = music_split.assign(_tracks())
    assert all(split[f"big-{i}"] == TRAIN for i in range(10))
    assert split["none"] == EXCLUDED


def test_each_stratum_holds_out_its_share():
    split = music_split.assign(_tracks())
    # 1000 samples a stratum, quota 300: exactly three one-track artists fit.
    assert sum(split[f"wa-{i}"] == HELDOUT for i in range(10)) == 3
    # 2100 samples with the big artist (11 tracks) counted, quota 630: the big artist
    # never fits, so six of the bands do, whatever the hash order.
    assert sum(split[f"pop-{i}"] == HELDOUT for i in range(10)) == 6


def test_the_assignment_does_not_depend_on_input_order():
    tracks = _tracks()
    assert music_split.assign(tracks) == music_split.assign(list(reversed(tracks)))


def test_a_built_manifest_passes_its_own_checks():
    assert music_split.problems(music_split.build(_tracks(), "a" * 64)) == ()


def test_a_hand_moved_track_is_caught():
    manifest = music_split.build(_tracks(), "a" * 64)
    row = next(r for r in manifest["tracks"] if r["split"] == TRAIN and r["id"] != "alias")
    row["split"] = HELDOUT
    found = music_split.problems(manifest)
    assert any("not where the rule puts them" in p for p in found)


def test_an_unaliased_near_duplicate_artist_is_caught():
    tracks = _tracks() + [Track("dup", "musan/music/x/dup.wav", "ROWAN", "pop", 100)]
    found = music_split.problems(music_split.build(tracks, "a" * 64))
    assert any("near-identical and not aliased" in p for p in found)


def test_a_manifest_from_another_rule_is_caught():
    manifest = music_split.build(_tracks(), "a" * 64)
    other = copy.deepcopy(manifest)
    other["heldout_share"] = "1/2"
    assert any("holds out 1/2" in p for p in music_split.problems(other))


def test_the_committed_manifest_is_the_rule_applied_to_its_own_rows():
    manifest = music_split.load(COMMITTED)
    assert music_split.problems(manifest) == ()
    train = {r["canonical_artist"] for r in manifest["tracks"] if r["split"] == TRAIN}
    held = {r["canonical_artist"] for r in manifest["tracks"] if r["split"] == HELDOUT}
    assert train and held and not train & held
    assert all(r["artist"] is None for r in manifest["tracks"] if r["split"] == EXCLUDED)


@pytest.mark.parametrize("split", ["nope", ""])
def test_members_of_an_unknown_side_raise(split):
    with pytest.raises(ValueError, match="unknown split"):
        music_split.members(music_split.build(_tracks(), "a" * 64), split)
