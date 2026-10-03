# Dataset

## Citation

> Warden, P. (2018). *Speech Commands: A Dataset for Limited-Vocabulary Speech
> Recognition.* arXiv:1804.03209.

Licensed **CC-BY 4.0**. This repository ships no audio; `data/` is gitignored and
the archive is downloaded by the user. Version used: **v0.02** (105,829 one-second
clips, 35 words, plus a `_background_noise_` directory).

## Archive identity

```
speech_commands_v0.02.tar.gz
2428923189 bytes
sha256  af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58
```

This is the digest of the archive this project was built against, computed from the
local copy with `sha256sum` on 2026-09-17. It is **not** quoted from the publisher:
if you download the archive yourself, compare against whatever checksum the download
source gives you as well, because this file can only tell you that your copy matches
the one these results came from.

`data.cache.EXPECTED_ARCHIVE_SHA256` carries the same value, and `build_cache`
refuses an archive that does not match it. It also checks every extracted file it
decodes against that file's member in the archive, byte for byte, because the clips
are read from the extracted tree rather than the tarball: a correct archive next to
an edited tree would otherwise record `verified` over the wrong clips. "Speech Commands v0.02" is a filename, not
an identity: a different download with the same name and the same words in it would
change what every number in the README was measured on, with nothing in the cache to
show that it had.

The cache index records the answer in `source_archive_sha256` / `source_archive_origin`
— where the clips came from — separately from `stored_bytes_sha256`, which only says
the stored bytes have not moved since the build. A cache built before those fields
existed reads as `unverified`; only a rebuild can bind it to an archive, because a
digest taken afterwards would describe the tarball on disk today rather than the one
the clips were decoded from.

## Class scheme

Twelve classes, in this fixed order:

```
yes no up down left right on off stop go _unknown_ _silence_
```

The ten target words are the canonical Speech Commands 12-class task. Every one of
the remaining 25 recorded words (`bed`, `bird`, `cat`, `dog`, `happy`, `house`,
`marvin`, `sheila`, `tree`, `wow`, the digits, and the v0.02 additions `backward`,
`follow`, `forward`, `learn`, `visual`) maps to `_unknown_`.

`_silence_` is synthesised from the background recordings at low random gain — not
from digital zero. Silence in this dataset is quiet room tone. A model trained on
zeros learns that "not-zero" means "command", and then classifies any faint noise
in a real room as a keyword.

### Unknown subsampling

25 non-target words against 10 targets means `_unknown_` is roughly 70% of the
clips if left alone, and the cheapest way to minimise the loss is to answer
"unknown" to everything. Unknown is therefore held to approximately 10%
(`data.unknown_ratio` in `configs/base.yaml`), but train and evaluation get there
by different routes:

- **Train keeps the whole unknown pool in the manifest** and draws its 10% fresh
  each epoch. Thinning once would show the model the same tenth of the 25
  non-target words for all thirty epochs, which is a much narrower view of
  "not a command" than the data supports.
- **Val and test are thinned once**, at manifest build time, and stay fixed. An
  evaluation set that changes between runs is not an evaluation set.

Thinning happens **within an already-built split**, so it can never move a clip
across a split boundary. The seed controls this thinning and nothing else: the set
of target-word clips in a split is identical across seeds, and so is the train
unknown pool, which is what makes a multi-seed run a measurement of training
variance rather than of split variance.

Clips thinned out of val and test are recorded rather than discarded, so the
waveform cache can store them. The cache then stays valid across seeds instead of
needing a full rebuild whenever the draw moves.

## Split policy

Splits come from the two files shipped with the archive, `validation_list.txt` and
`testing_list.txt`. Everything not listed in either is training data.

Those lists are not arbitrary. They partition clips by a hash of the **speaker id**
— the filename segment before `_nohash_`, e.g. `0a7c2a8d` in
`yes/0a7c2a8d_nohash_0.wav`. This matters because speakers contributed many
utterances each:

> A random split, even a seeded one, puts the same voice in train and test. The
> model then gets credit for recognising a voice rather than a word. Reported
> accuracy rises by several points and the model degrades on deployment, where
> every speaker is unseen.

`splits.py` enforces the property rather than trusting it: it asserts that no
speaker id appears in more than one split, and raises on any filename it cannot
parse a speaker id from. Guessing a speaker id would silently defeat the check.

Hash-based assignment also means adding clips later does not reshuffle existing
ones.

## Background noise partition

`_background_noise_` contains six long recordings. They are partitioned **by file**
across train/val/test, so the noise mixed into a validation clip was never mixed
into a training clip. Otherwise noise robustness measures memorisation of six
specific recordings.

The assignment is written out in `splits.BACKGROUND_ASSIGNMENT`, two recordings per
split:

| Split | Recordings | Character |
| --- | --- | --- |
| train | `doing_the_dishes`, `pink_noise` | real non-stationary + synthetic stationary |
| val | `running_tap`, `white_noise` | real broadband + synthetic stationary |
| test | `dude_miaowing`, `exercise_bike` | real sparse/non-stationary + real periodic |

### Why it is written out rather than computed

It used to be computed, from a hash of the filename bucketed into three ranges.
That was the right instinct for a large corpus and the wrong one here: it produced
**4/1/1**. Val held `white_noise` alone and test held `exercise_bike` alone, so the
entire SNR sweep — the sharpest number this project reports about noise — was a
statement about one recording of one stationary mechanical hum, and the validation
curve, measured against synthetic white noise, predicted nothing whatsoever about
it. Two curves that cannot be compared to each other are not two measurements of
the same thing.

Six recordings is an **enumeration, not a sample**. There is no distribution to draw
from, no seventh file coming, and nothing for a hash function to buy. The
assignment is a decision made once, so it is stated once, and
`partition_background` raises — naming the missing and unexpected files — if the
archive on disk is not the six it describes. Falling back to some other partition
would be worse than crashing: a partition nobody chose still produces plausible
accuracies, and the fact that the noise conditions had silently changed would not
surface until someone tried to reproduce a number and could not.

Each split now spans more than one kind of noise, and no split is only synthetic.
Only two of the six recordings are synthetic generators, so `test` carries two real
ones; the invariant that holds and is tested is "two recordings, not both
synthetic", not "exactly one synthetic each".

### What six files still cannot support

The re-partition makes val predictive of test. It does **not** make either of them a
robustness result.

Six recordings — two of them synthetic generators, and the four real ones a kitchen,
a tap, a cat and an exercise bike — are a thin basis for any claim about noise. Two
held-out recordings is a sample size of two. The in-repo SNR sweep is an internal
regression check: it tells you whether a change made this model worse under these
six conditions, and nothing about a room it has never heard.

**Headline noise-robustness numbers belong on an external corpus**: MUSAN, DEMAND or
WHAM!. That is the eventual fix, and it is a fix, not a nicety — no rearrangement of
six files substitutes for it. Whichever corpus is used must be named, with its
version, in the `results/` JSON that backs the number, and the in-repo sweep must
stay labelled as what it is.

### How the partition is enforced at sampling time

A sampling plan is built against a single split's `BackgroundBank`, which loads
only that split's recordings; asking it for another split's recording raises. The
plan builder then re-checks every recording it emitted against that partition
before returning. Three layers, because the failure is invisible in the output —
noise leaking across the partition does not produce an error or an obviously
wrong number, it produces an accuracy that is quietly better than it should be.

## The waveform cache

`data/cache.py` decodes the manifest once into one int16 memmap with a sidecar
JSON index keyed by clip key, and re-decodes nothing thereafter. Decoding ~105k
WAV files per epoch makes the loader the bottleneck and puts training-time
measurements at the mercy of filesystem latency, which varies per machine.

Clips are centre-padded or centre-trimmed to exactly one second on the way in —
end-padding every short clip would put the word at t=0 in every training example,
after which the model misses words spoken late in a streaming window.

The index is written **last**, so a crash mid-build leaves no index and the next
run rebuilds rather than serving a cache that looks complete. A cache whose
contents do not cover the current splits is **refused, not silently rebuilt or
partially served**: serving anyway would make the evaluation set something other
than what the results JSON claims it was.

`_silence_` clips are never stored. They are synthesised per plan from background
recordings at a random offset and low random gain, because silence in this dataset
is quiet room tone and a model trained on digital zero treats any faint noise in a
real room as a command.

## What this dataset cannot support

- **No accent, dialect, gender, age or regional claims.** Speech Commands ships no
  demographic labels of any kind. Speaker ids are opaque hashes. Any such claim
  would be unfalsifiable from this data, so this project makes none.
- **No far-field or reverberation claims.** Clips were collected through consumer
  microphones at close range with no controlled room impulse responses.
- **No open-set vocabulary claims.** `_unknown_` covers 25 recorded words. It is
  not a model of arbitrary speech, so the in-domain unknown rejection rate says
  little about rejection of continuous conversation.
- **No conclusions about false activations from the test split.** The test split is
  one-second clips. A false-activation rate is a property of continuous audio and
  is measured separately, on long non-command recordings, reported with the
  measurement duration and a confidence interval.
