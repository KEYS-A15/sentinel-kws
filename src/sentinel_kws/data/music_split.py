"""MUSAN music split into training tracks and held-out tracks, by artist.

Music is about to train the model as `_unknown_`. Once it does, a false-activation
rate measured on the tracks it trained on is an in-distribution number and says
nothing about music the deployed model has not heard. The fix is judged on the
held-out tracks only, and this module decides which those are.

Decisions, and what each guards against:

- **By artist, not by track.** Two tracks by one artist on both sides is the leak a
  speaker on both sides of Speech Commands is: the model gets credit for recognising
  a performer, not for rejecting music. Disjointness is asserted on every check, the
  way `splits._assert_speaker_disjoint` asserts it for speakers.
- **Aliases are written out.** MUSAN spells two artists two ways (`Kevin_MacLoad`,
  `mounier`). Compared as raw strings, a disjointness check passes while one
  performer sits on both sides. :data:`ARTIST_ALIASES` names them, and
  :func:`problems` refuses any near-identical pair of names it does not reconcile.
- **By performer only, not composer.** Tying performers through shared composers
  merges 44% of the music hours into one block, which leaves no split to stratify.
  Composer overlap between the sides is allowed.
- **Unannotated tracks are excluded from both sides.** With no artist, their
  disjointness cannot be shown; several sit numbered among an annotated artist's
  tracks and plausibly share it.
- **A rule, not a list.** Within each stratum (western art or not, by the majority
  of an artist's duration) artists are walked in SHA-256 order of a versioned key,
  and each one whose duration still fits the held-out quota goes to held-out. An
  artist that does not fit goes to train, which keeps the one artist holding a
  fifth of the corpus from being a quarter of the judging set. The rule reads
  artist, genre tag and duration only: never a firing rate. A split tuned on the
  baseline's errors would decide the result before the experiment ran.
- **Stratified on western art** because the baseline's music firings cluster by
  genre and western art music is where they cluster; a held-out set that happened to
  hold none would make any fix look like it worked.
- **The manifest is committed and re-checked from its own columns.** It is
  generated from the archive once, and :func:`problems` re-derives every assignment
  from the rows it carries, so CI holds it to the rule without the 11 GB archive and
  a hand edit fails.

numpy-free; the standard library only.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

#: Bumped with any change to the rule below. It is part of every artist's sort key,
#: so a new version is a new split rather than an edited one.
RULE = "musan-music-split-v1"

#: The share of each stratum's duration held out.
HELDOUT_SHARE = Fraction(3, 10)

#: The same performer spelled two ways in MUSAN's ANNOTATIONS, mapped to one name.
ARTIST_ALIASES: dict[str, str] = {
    "Kevin_MacLoad": "Kevin_MacLeod",
    "mounier": "JPMOUNIER",
}

#: Where the committed manifest lives, relative to the repository root. Not under
#: `data/`, which `.gitignore` excludes.
DEFAULT_MANIFEST = Path("manifests") / "musan-music-split.json"

TRAIN, HELDOUT, EXCLUDED = "train", "heldout", "excluded"
SPLITS = (TRAIN, HELDOUT, EXCLUDED)

_WESTERN_ART = "westernart"

#: Two distinct artist names this similar must be reconciled by an alias. Tuned to
#: catch both MUSAN pairs and nothing else among its 80 names.
_NEAR_DUPLICATE = 0.8

_NON_ALNUM = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class Track:
    """One music recording: what the rule may read about it, and nothing else."""

    id: str
    member: str
    artist: str | None
    genres: str | None
    samples: int


def canonical_artist(artist: str) -> str:
    return ARTIST_ALIASES.get(artist, artist)


def _sort_key(artist: str) -> str:
    return hashlib.sha256(f"{RULE}:{artist}".encode()).hexdigest()


def assign(tracks: Iterable[Track]) -> dict[str, str]:
    """Track id -> `train`, `heldout` or `excluded`. A pure function of the tracks."""
    tracks = tuple(tracks)
    samples: dict[str, int] = {}
    western: dict[str, int] = {}
    for track in tracks:
        if track.artist is None:
            continue
        artist = canonical_artist(track.artist)
        samples[artist] = samples.get(artist, 0) + track.samples
        if _WESTERN_ART in (track.genres or "").split(","):
            western[artist] = western.get(artist, 0) + track.samples

    held: set[str] = set()
    for stratum in (True, False):
        members = sorted(
            (a for a in samples if (2 * western.get(a, 0) > samples[a]) == stratum),
            key=_sort_key,
        )
        remaining = HELDOUT_SHARE * sum(samples[a] for a in members)
        for artist in members:
            if samples[artist] <= remaining:
                held.add(artist)
                remaining -= samples[artist]

    return {
        t.id: EXCLUDED
        if t.artist is None
        else HELDOUT
        if canonical_artist(t.artist) in held
        else TRAIN
        for t in tracks
    }


def build(tracks: Iterable[Track], archive_sha256: str) -> dict[str, Any]:
    """The manifest for one archive: the rule's identity and every track's row."""
    tracks = sorted(tracks, key=lambda t: t.id)
    split = assign(tracks)
    return {
        "rule": RULE,
        "heldout_share": str(HELDOUT_SHARE),
        "aliases": dict(sorted(ARTIST_ALIASES.items())),
        "archive_sha256": archive_sha256,
        "tracks": [
            {
                "id": t.id,
                "member": t.member,
                "artist": t.artist,
                "canonical_artist": None if t.artist is None else canonical_artist(t.artist),
                "genres": t.genres,
                "samples": t.samples,
                "split": split[t.id],
            }
            for t in tracks
        ],
    }


def encode(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")


def load(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tracks_of(manifest: Mapping[str, Any]) -> tuple[Track, ...]:
    return tuple(
        Track(
            id=row["id"],
            member=row["member"],
            artist=row["artist"],
            genres=row["genres"],
            samples=int(row["samples"]),
        )
        for row in manifest["tracks"]
    )


def members(manifest: Mapping[str, Any], split: str) -> frozenset[str]:
    """Archive member names of one side, e.g. `musan/music/fma/music-fma-0001.wav`."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return frozenset(r["member"] for r in manifest["tracks"] if r["split"] == split)


def _near_duplicates(names: Iterable[str]) -> list[tuple[str, str]]:
    folded = {n: _NON_ALNUM.sub("", n.lower()) for n in names}
    ordered = sorted(folded)
    return [
        (a, b)
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
        if difflib.SequenceMatcher(None, folded[a], folded[b]).ratio() >= _NEAR_DUPLICATE
    ]


def problems(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Every way a manifest fails to be this rule applied to its own rows."""
    found: list[str] = []
    if manifest.get("rule") != RULE:
        found.append(f"manifest rule {manifest.get('rule')!r} is not {RULE!r}")
    if manifest.get("heldout_share") != str(HELDOUT_SHARE):
        found.append(
            f"manifest holds out {manifest.get('heldout_share')}; the rule holds out "
            f"{HELDOUT_SHARE}"
        )
    if manifest.get("aliases") != dict(sorted(ARTIST_ALIASES.items())):
        found.append("manifest aliases are not ARTIST_ALIASES")

    rows: Sequence[Mapping[str, Any]] = manifest.get("tracks", [])
    ids = [r["id"] for r in rows]
    if twice := sorted({i for i in ids if ids.count(i) > 1}):
        found.append(f"tracks listed more than once: {twice}")
    for row in rows:
        expected = None if row["artist"] is None else canonical_artist(row["artist"])
        if row["canonical_artist"] != expected:
            found.append(
                f"{row['id']} has canonical artist {row['canonical_artist']!r}; its "
                f"artist {row['artist']!r} canonicalises to {expected!r}"
            )
        if row["split"] not in SPLITS:
            found.append(f"{row['id']} is in unknown split {row['split']!r}")

    derived = assign(tracks_of(manifest))
    moved = sorted(r["id"] for r in rows if derived.get(r["id"]) != r["split"])
    if moved:
        found.append(
            f"{len(moved)} track(s) are not where the rule puts them, e.g. {moved[:5]}: "
            "the manifest was edited or written by another rule"
        )

    sides: dict[str, set[str]] = {TRAIN: set(), HELDOUT: set()}
    for row in rows:
        if row["split"] in sides and row["canonical_artist"] is not None:
            sides[row["split"]].add(row["canonical_artist"])
    if shared := sorted(sides[TRAIN] & sides[HELDOUT]):
        found.append(f"artist leakage between train and heldout: {shared}")
    if any(r["split"] != EXCLUDED and r["artist"] is None for r in rows):
        found.append("a track with no artist is outside the excluded split")

    for a, b in _near_duplicates({r["artist"] for r in rows if r["artist"] is not None}):
        if canonical_artist(a) != canonical_artist(b):
            found.append(
                f"artists {a!r} and {b!r} are near-identical and not aliased: if they "
                "are one performer, the split leaks them; add them to ARTIST_ALIASES "
                "and bump RULE"
            )

    held_western = any(
        r["split"] == HELDOUT and _WESTERN_ART in (r["genres"] or "").split(",")
        for r in rows
    )
    if rows and not held_western:
        found.append("the held-out side holds no western art music")
    return tuple(found)
