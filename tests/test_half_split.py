import dataclasses

import pytest

from sentinel_kws.data import half_split
from sentinel_kws.data.half_split import DEV, EVAL, EXCLUDED, Item

RATE = 16000

SOUND_BIBLE = """\
noise-sound-bible-0001
Title: A
License: Attribution 3.0
Recorded by Alice
http://soundbible.com/1.html
========================================================================
noise-sound-bible-0002
Title: B
Recorded by  alice
License: Attribution 3.0
Recorded by Alice
========================================================================
noise-sound-bible-0003
Title: C
Recorded by Bob
========================================================================
noise-sound-bible-0004
Title: D
License: Public Domain
========================================================================
"""

LIBRIVOX = "".join(
    f"speech-librivox-{i:04d} f {'english' if i < 10 else 'german'}\n" for i in range(20)
)


def _members():
    out = {}
    for i in range(12):
        out[f"musan/speech/us-gov/speech-us-gov-{i:04d}.wav"] = (10 + i) * RATE
    for i in (*range(20), 99):
        out[f"musan/speech/librivox/speech-librivox-{i:04d}.wav"] = 20 * RATE
    for i in range(20):
        out[f"musan/noise/free-sound/noise-free-sound-{i:04d}.wav"] = (3 + i % 4) * RATE
    for i in (1, 2, 3, 4):
        out[f"musan/noise/sound-bible/noise-sound-bible-{i:04d}.wav"] = 5 * RATE
    out["musan/music/fma/music-fma-0001.wav"] = RATE  # not this rule's subset
    return out


def _items():
    return half_split.items_of(_members(), LIBRIVOX, SOUND_BIBLE)


def test_sound_bible_recorders_are_whitespace_and_case_folded():
    parsed, unattributable = half_split.parse_sound_bible(SOUND_BIBLE)
    assert parsed == {
        "noise-sound-bible-0001": "alice",
        "noise-sound-bible-0002": "alice",
        "noise-sound-bible-0003": "bob",
    }
    assert unattributable == {}


def test_a_single_title_block_naming_two_recorders_raises():
    text = "noise-sound-bible-0001\nTitle: A\nRecorded by Alice\nRecorded by Bob\n"
    with pytest.raises(ValueError, match="two recorders"):
        half_split.parse_sound_bible(text)


# The shape of block 0085: one header, three titles, two recorders.
BLOCK_0085 = """\
noise-sound-bible-0085
Title: Woop Woop
Recorded by Mike Koenig
Title: Ambulance
Recorded by Mike Koenig
Title: Vehicle Alarm
Recorded by nps.gov
========================================================================
noise-sound-bible-0001
Title: A
Recorded by Mike Koenig
"""


def test_a_multi_entry_block_is_unattributable_and_its_file_excluded():
    parsed, unattributable = half_split.parse_sound_bible(BLOCK_0085)
    assert parsed == {"noise-sound-bible-0001": "mike koenig"}
    assert list(unattributable) == ["noise-sound-bible-0085"]
    stem = "musan/noise/sound-bible/noise-sound-bible-{:04d}.wav"
    members = {stem.format(i): RATE for i in (1, 85)}
    split = half_split.assign(half_split.items_of(members, "", BLOCK_0085))
    assert split["noise/noise-sound-bible-0085"] == EXCLUDED
    assert split["noise/noise-sound-bible-0001"] != EXCLUDED


def test_a_multi_title_block_with_one_recorder_is_still_unattributable():
    text = "noise-sound-bible-0001\nTitle: A\nTitle: B\nRecorded by Alice\n"
    _, unattributable = half_split.parse_sound_bible(text)
    assert list(unattributable) == ["noise-sound-bible-0001"]


def test_a_block_with_a_recorder_and_no_title_is_excluded_like_a_missing_block():
    text = "noise-sound-bible-0002\nRecorded by Alice\n"
    parsed, unattributable = half_split.parse_sound_bible(text)
    assert parsed == {} and list(unattributable) == ["noise-sound-bible-0002"]
    # 0000 is absent from the LICENSE altogether; both end up with no unit.
    stem = "musan/noise/sound-bible/noise-sound-bible-{:04d}.wav"
    members = {stem.format(i): RATE for i in (0, 2)}
    split = half_split.assign(half_split.items_of(members, "", text))
    assert {split["noise/noise-sound-bible-0000"], split["noise/noise-sound-bible-0002"]} == {
        EXCLUDED
    }


def test_a_librivox_line_without_a_language_raises():
    with pytest.raises(ValueError, match="no language"):
        half_split.parse_librivox_annotations("speech-librivox-0001 f\n")


def test_a_source_the_rule_has_no_stratum_for_raises():
    with pytest.raises(ValueError, match="no stratum"):
        half_split.items_of({"musan/speech/mystery/speech-mystery-0001.wav": 1}, "", "")


def test_music_is_not_this_rules_business():
    assert all(i.subset in half_split.SUBSETS for i in _items())


def test_unannotated_units_are_excluded_from_both_sides():
    split = half_split.assign(_items())
    assert split["speech/speech-librivox-0099"] == EXCLUDED  # no language
    assert split["noise/noise-sound-bible-0004"] == EXCLUDED  # no recorder


def test_a_recorders_files_stay_on_one_side():
    split = half_split.assign(_items())
    assert split["noise/noise-sound-bible-0001"] == split["noise/noise-sound-bible-0002"]


def test_strata_are_split_on_both_sides_and_eval_never_exceeds_its_share():
    manifest = half_split.build(_items(), "0" * 64)
    assert half_split.problems(manifest) == ()
    for stratum in ("us-gov", "librivox-english", "librivox-other", "free-sound"):
        rows = [r for r in manifest["recordings"] if r["stratum"] == stratum]
        total = sum(r["samples"] for r in rows)
        held = sum(r["samples"] for r in rows if r["split"] == EVAL)
        assert held * 2 <= total
        assert {r["split"] for r in rows} == {DEV, EVAL}


def test_the_assignment_is_a_pure_function_of_the_items():
    assert half_split.assign(_items()) == half_split.assign(reversed(_items()))


def test_the_rule_never_reads_the_sample_order_it_is_given():
    items = list(_items())
    by_size = sorted(items, key=lambda i: -i.samples)
    assert half_split.assign(items) == half_split.assign(by_size)


def test_a_hand_edited_manifest_is_refused():
    manifest = half_split.build(_items(), "0" * 64)
    row = next(r for r in manifest["recordings"] if r["split"] == DEV and r["stratum"])
    row["split"] = EVAL
    assert any("not where the rule puts them" in p for p in half_split.problems(manifest))


def test_a_unit_on_both_sides_is_refused():
    manifest = half_split.build(_items(), "0" * 64)
    one, two = (r for r in manifest["recordings"] if r["unit"] == "sound-bible:alice")
    two["split"] = DEV if one["split"] == EVAL else EVAL
    assert any("both sides" in p for p in half_split.problems(manifest))


def test_another_rule_version_is_refused():
    manifest = half_split.build(_items(), "0" * 64)
    manifest["rule"] = "musan-half-split-v0"
    assert any("is not" in p for p in half_split.problems(manifest))


def test_members_names_one_half_of_one_subset():
    manifest = half_split.build(_items(), "0" * 64)
    dev = half_split.members(manifest, "speech", DEV)
    held = half_split.members(manifest, "speech", EVAL)
    assert dev and held and not dev & held
    assert all("/speech/" in m for m in dev | held)
    with pytest.raises(ValueError, match="not split here"):
        half_split.members(manifest, "music", DEV)


def test_music_dev_is_its_train_side_and_eval_its_held_out_side():
    manifest = {
        "tracks": [
            {"member": "a", "split": "train"},
            {"member": "b", "split": "heldout"},
            {"member": "c", "split": "excluded"},
        ]
    }
    assert half_split.music_members(manifest, DEV) == {"a"}
    assert half_split.music_members(manifest, EVAL) == {"b"}
    with pytest.raises(ValueError, match="dev and an eval"):
        half_split.music_members(manifest, EXCLUDED)


def test_an_item_with_no_unit_is_excluded_exactly():
    item = Item("x", "musan/speech/us-gov/x.wav", "speech", "us-gov", None, None, RATE)
    other = dataclasses.replace(item, id="y", unit="us-gov:y", stratum="us-gov")
    assert half_split.assign([item, other])["speech/x"] == EXCLUDED
