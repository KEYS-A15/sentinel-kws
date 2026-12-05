"""MUSAN speech and noise split into a development half and an evaluation half.

The trigger-policy phase chooses a policy and then judges it. Choosing on the rows it
is judged on would be choosing on the evaluation set, so each subset gets a dev half
(the policy is chosen against it) and an eval half (it is judged on it, once). Music
already has an artist split (`music_split`); this module does the same job for the two
subsets that have none.

What the corpus can and cannot support, because the rule is bounded by it:

- **Speech is file-disjoint, not speaker-disjoint.** MUSAN carries no speaker id.
  LibriVox files have a gender and a language and nothing else; the US government
  hearings have no annotation at all. The same reader, book or hearing can sit on both
  sides, and no figure here says how often. Nothing downstream may call this split
  speaker-disjoint.
- **Noise is file-disjoint, with one exception.** Free Sound files carry no source.
  Sound Bible files name a recorder in the subset's `LICENSE`, so they are split by
  recorder: one recorder's files stay on one side.
- **Each noise side is about three hours.** The intervals on it are wide, and that is
  stated wherever its rate is.

Decisions, and what each guards against:

- **A rule, not a list, and it never reads a firing rate.** Within each stratum the
  units are walked in SHA-256 order of a versioned key, and each one that still fits
  the eval quota goes to eval. A split tuned on the baseline's firings would decide
  the result before the experiment ran.
- **Strata, so neither side is one kind of audio.** Speech: US government, LibriVox
  English, LibriVox other. Noise: Free Sound, Sound Bible. The LibriVox language comes
  from the corpus's own annotation, never a guess.
- **Unannotated units are excluded from both sides.** A LibriVox file with no language
  and a Sound Bible file with no recorder cannot be placed in a stratum or shown
  disjoint; the music split excludes its unannotated tracks for the same reason.
- **Parse, do not guess.** A file under an unknown source directory, an annotation line
  with too few fields and a one-title Sound Bible block naming two recorders all raise.
  A misaligned Sound Bible block (several titles, none, or several recorders) is
  excluded, and `musan-halves` names it.
- **The manifest is committed and re-checked from its own columns,** so CI holds it to
  the rule without the 11 GB archive and a hand edit fails.

numpy-free; the standard library only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel_kws.data import music_split

#: Bumped with any change to the rule below. It is part of every unit's sort key, so a
#: new version is a new split rather than an edited one.
RULE = "musan-half-split-v2"

#: The share of each stratum's duration given to eval.
EVAL_SHARE = Fraction(1, 2)

#: Where the committed manifest lives. Not under `data/`, which `.gitignore` excludes.
DEFAULT_MANIFEST = Path("manifests") / "musan-halves-split.json"

DEV, EVAL, EXCLUDED = "dev", "eval", "excluded"
HALVES = (DEV, EVAL, EXCLUDED)

#: The subsets this module splits. Music is split by `music_split`.
SUBSETS = ("speech", "noise")

#: The archive members the strata come from, as the tarball names them.
LIBRIVOX_ANNOTATIONS = "musan/speech/librivox/ANNOTATIONS"
SOUND_BIBLE_LICENSE = "musan/noise/sound-bible/LICENSE"

#: Music's own sides, named as this phase's halves. Held-out is eval: it was already
#: used to judge the music variant, so it is reused, not fresh.
MUSIC_SIDE = {DEV: music_split.TRAIN, EVAL: music_split.HELDOUT}

_SOUND_BIBLE_ID = re.compile(r"noise-sound-bible-\d+")
_TITLE = re.compile(r"Title\s*:", re.IGNORECASE)
_RECORDED_BY = re.compile(r"Recorded by\s+(.+)", re.IGNORECASE)


@dataclass(frozen=True)
class Item:
    """One recording: what the rule may read about it, and nothing else.

    `unit` is what stays whole on one side (a file, or a Sound Bible recorder) and
    `stratum` is what each side is balanced within. Both are `None` for a recording
    the corpus does not annotate enough to place.
    """

    id: str
    member: str
    subset: str
    source: str
    unit: str | None
    stratum: str | None
    samples: int


def parse_librivox_annotations(text: str) -> dict[str, str]:
    """`<id> <gender> <language>` per line; id -> language, lower-cased."""
    parsed: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) < 3:
            raise ValueError(f"{LIBRIVOX_ANNOTATIONS} line {number} has no language: {line!r}")
        if fields[0] in parsed:
            raise ValueError(f"{LIBRIVOX_ANNOTATIONS} annotates {fields[0]} twice")
        parsed[fields[0]] = fields[2].lower()
    return parsed


def parse_sound_bible(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Sound Bible `(id -> recorder, id -> why it is unattributable)`, from the `LICENSE`.

    A block opens at a bare `noise-sound-bible-NNNN` line and should hold one `Title:`
    and one `Recorded by X`. The file as shipped has one block with three titles and two
    recorders (0085) and one with a recorder and no title (0002): a misaligned block, so
    which entry belongs to which file is unknowable. Such a block, with more than one
    title, no title, or more than one distinct recorder, is returned as unattributable
    and its file is excluded. A block with exactly one title naming two recorders is a
    contradiction rather than a misalignment, and raises. A recording with no block is
    in neither result. The recorder is whitespace- and case-folded, because the file
    spells one person more than one way (`Matthiew11 ` with a trailing space).
    """
    blocks: dict[str, tuple[int, list[str]]] = {}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if _SOUND_BIBLE_ID.fullmatch(stripped):
            current = stripped
            blocks[current] = (0, [])
            continue
        if current is None:
            continue
        titles, recorders = blocks[current]
        if _TITLE.match(stripped):
            blocks[current] = (titles + 1, recorders)
        elif match := _RECORDED_BY.fullmatch(stripped):
            recorders.append(" ".join(match.group(1).split()).casefold())

    found: dict[str, str] = {}
    unattributable: dict[str, str] = {}
    for block, (titles, recorders) in blocks.items():
        distinct = sorted(set(recorders))
        if titles == 1 and len(distinct) > 1:
            raise ValueError(
                f"{SOUND_BIBLE_LICENSE} names two recorders for {block}: {distinct}"
            )
        if recorders and (titles != 1 or len(distinct) > 1):
            unattributable[block] = f"{titles} title(s), recorder(s) {distinct}"
        elif recorders:
            found[block] = distinct[0]
    return found, unattributable


def items_of(
    samples_by_member: Mapping[str, int], librivox_text: str, sound_bible_text: str
) -> tuple[Item, ...]:
    """Every speech and noise recording of the archive, placed in a stratum."""
    languages = parse_librivox_annotations(librivox_text)
    recorders, _ = parse_sound_bible(sound_bible_text)
    items = []
    for member, samples in sorted(samples_by_member.items()):
        parts = PurePosixPath(member).parts
        if len(parts) != 4 or parts[0] != "musan" or parts[1] not in SUBSETS:
            continue
        subset, source, stem = parts[1], parts[2], PurePosixPath(member).stem
        unit: str | None
        stratum: str | None
        if (subset, source) == ("speech", "us-gov"):
            unit, stratum = f"{source}:{stem}", "us-gov"
        elif (subset, source) == ("speech", "librivox"):
            language = languages.get(stem)
            unit = None if language is None else f"{source}:{stem}"
            stratum = (
                None
                if language is None
                else "librivox-english" if language == "english" else "librivox-other"
            )
        elif (subset, source) == ("noise", "free-sound"):
            unit, stratum = f"{source}:{stem}", "free-sound"
        elif (subset, source) == ("noise", "sound-bible"):
            recorder = recorders.get(stem)
            unit = None if recorder is None else f"{source}:{recorder}"
            stratum = None if recorder is None else "sound-bible"
        else:
            raise ValueError(
                f"{member} is under {subset}/{source}, a source this rule has no stratum "
                "for: guessing one would move audio between sides"
            )
        items.append(Item(stem, member, subset, source, unit, stratum, int(samples)))
    return tuple(items)


def _sort_key(unit: str) -> str:
    return hashlib.sha256(f"{RULE}:{unit}".encode()).hexdigest()


def assign(items: Iterable[Item]) -> dict[str, str]:
    """Recording id -> `dev`, `eval` or `excluded`. A pure function of the items."""
    items = tuple(items)
    unit_samples: dict[str, int] = {}
    unit_stratum: dict[str, str] = {}
    for item in items:
        if item.unit is None or item.stratum is None:
            continue
        unit_samples[item.unit] = unit_samples.get(item.unit, 0) + item.samples
        if unit_stratum.setdefault(item.unit, item.stratum) != item.stratum:
            raise ValueError(f"unit {item.unit!r} is in more than one stratum")

    held: set[str] = set()
    for stratum in sorted(set(unit_stratum.values())):
        units = sorted((u for u in unit_samples if unit_stratum[u] == stratum), key=_sort_key)
        remaining = EVAL_SHARE * sum(unit_samples[u] for u in units)
        for unit in units:
            if unit_samples[unit] <= remaining:
                held.add(unit)
                remaining -= unit_samples[unit]

    return {
        f"{i.subset}/{i.id}": EXCLUDED
        if i.unit is None
        else EVAL
        if i.unit in held
        else DEV
        for i in items
    }


def build(items: Iterable[Item], archive_sha256: str) -> dict[str, Any]:
    """The manifest for one archive: the rule's identity and every recording's row."""
    items = sorted(items, key=lambda i: (i.subset, i.id))
    split = assign(items)
    return {
        "rule": RULE,
        "eval_share": str(EVAL_SHARE),
        "archive_sha256": archive_sha256,
        "recordings": [
            {
                "id": i.id,
                "member": i.member,
                "subset": i.subset,
                "source": i.source,
                "unit": i.unit,
                "stratum": i.stratum,
                "samples": i.samples,
                "split": split[f"{i.subset}/{i.id}"],
            }
            for i in items
        ],
    }


def encode(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")


def load(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def items_from(manifest: Mapping[str, Any]) -> tuple[Item, ...]:
    return tuple(
        Item(
            id=r["id"],
            member=r["member"],
            subset=r["subset"],
            source=r["source"],
            unit=r["unit"],
            stratum=r["stratum"],
            samples=int(r["samples"]),
        )
        for r in manifest["recordings"]
    )


def members(manifest: Mapping[str, Any], subset: str, half: str) -> frozenset[str]:
    """Archive member names of one half of a speech or noise subset."""
    if subset not in SUBSETS:
        raise ValueError(f"{subset!r} is not split here; expected one of {SUBSETS}")
    if half not in HALVES:
        raise ValueError(f"unknown half {half!r}; expected one of {HALVES}")
    return frozenset(
        r["member"]
        for r in manifest["recordings"]
        if r["subset"] == subset and r["split"] == half
    )


def music_members(music_manifest: Mapping[str, Any], half: str) -> frozenset[str]:
    """Archive member names of music's dev (train side) or eval (held-out side)."""
    if half not in MUSIC_SIDE:
        raise ValueError(f"music has a dev and an eval half, not {half!r}")
    return music_split.members(music_manifest, MUSIC_SIDE[half])


def problems(manifest: Mapping[str, Any]) -> tuple[str, ...]:
    """Every way a manifest fails to be this rule applied to its own rows."""
    found: list[str] = []
    if manifest.get("rule") != RULE:
        found.append(f"manifest rule {manifest.get('rule')!r} is not {RULE!r}")
    if manifest.get("eval_share") != str(EVAL_SHARE):
        found.append(
            f"manifest gives eval {manifest.get('eval_share')}; the rule gives {EVAL_SHARE}"
        )
    rows: Sequence[Mapping[str, Any]] = manifest.get("recordings", [])
    keys = [(r["subset"], r["id"]) for r in rows]
    if twice := sorted({k for k in keys if keys.count(k) > 1}):
        found.append(f"recordings listed more than once: {twice}")
    for row in rows:
        if row["split"] not in HALVES:
            found.append(f"{row['id']} is in unknown half {row['split']!r}")
        if row["subset"] not in SUBSETS:
            found.append(f"{row['id']} is in subset {row['subset']!r}, not split here")
        if (row["unit"] is None) != (row["split"] == EXCLUDED):
            found.append(f"{row['id']}: excluded exactly when it has no unit")

    try:
        derived = assign(items_from(manifest))
    except ValueError as error:
        return (*found, str(error))
    moved = sorted(
        r["id"] for r in rows if derived.get(f"{r['subset']}/{r['id']}") != r["split"]
    )
    if moved:
        found.append(
            f"{len(moved)} recording(s) are not where the rule puts them, e.g. {moved[:5]}: "
            "the manifest was edited or written by another rule"
        )

    side_of: dict[str, set[str]] = {}
    for row in rows:
        if row["unit"] is not None and row["split"] in (DEV, EVAL):
            side_of.setdefault(row["unit"], set()).add(row["split"])
    if split_units := sorted(u for u, sides in side_of.items() if len(sides) > 1):
        found.append(f"units on both sides: {split_units[:5]}")

    strata = {r["stratum"] for r in rows if r["stratum"] is not None}
    for stratum in sorted(strata):
        present = {r["split"] for r in rows if r["stratum"] == stratum}
        if not {DEV, EVAL} <= present:
            found.append(f"stratum {stratum!r} has no recording on both sides")
    return tuple(found)
