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
  measurement duration and a confidence interval. Those recordings are MUSAN, below.

# MUSAN: the continuous audio false activations are measured on

## Citation

> Snyder, D., Chen, G. and Povey, D. (2015). *MUSAN: A Music, Speech, and Noise
> Corpus.* arXiv:1510.08484.

Licensed **CC BY 4.0**, distributed by OpenSLR as resource **SLR17**. This
repository ships none of it; the archive is downloaded by the user:

```bash
curl -L -o data/musan.tar.gz https://www.openslr.org/resources/17/musan.tar.gz
```

MUSAN has no version number. The OpenSLR resource id, `openslr-17`, is the only name
it has, and the archive digests below are its identity.

## Archive identity

```
musan.tar.gz
11086114085 bytes
md5     0c472d4fc0c5141eca47ad1ffeb2a7df   published by OpenSLR
sha256  computed locally by every run       recorded in each results record
```

**The publisher gives an MD5 only.** It is listed in
`https://www.openslr.org/resources/17/checksum.md5` on the distributor's own host,
not a mirror, fetched 2026-10-06. There is no published SHA-256.

The two digests establish different things:

- **The MD5 is the publisher's.** A run refuses an archive whose MD5 is not this
  one, so it establishes that your copy is the file OpenSLR distributes — not a
  truncated download, not a corrupted one, not some other archive with the same
  name. That is what this check is for. It does **not** resist a deliberate
  forgery: MD5 collisions are practical to construct. Nobody is forging an 11 GB
  audio corpus to move a portfolio project's false-activation rate, and the check
  is not claimed to defend against it.
- **The SHA-256 is local.** It is computed from the archive the run read and is
  **not** quoted from the publisher. It establishes that two records were measured
  on byte-identical audio — whatever that audio is — so a later run can be
  compared with this one. It says nothing about where the file came from; the MD5
  is what ties it to OpenSLR.

The SHA-256 is not written into this file. It is in every false-activation record
as `audio_archive_sha256`, computed from the bytes that run actually read, and a
copy here could only drift from them.

## How the archive is read

There is no extraction and no cache. `data/musan.py` decodes each recording straight
out of the tarball as it streams past, and takes both digests from that same stream.
The Speech Commands cache has to check every extracted file against its archive
member, because a correct tarball sitting beside an edited tree would otherwise be
recorded as the source of the wrong clips; reading the tarball itself removes that
failure rather than detecting it.

An MD5 is only known once the stream ends, so the check runs after the last
recording, and `sentinel false-activation` writes nothing until it has passed. The
size is checked before the pass starts, so a truncated download is refused without
an hour of inference spent on it first. The MD5 is the second gate, and the one the
size check cannot replace: it refuses a complete file of the right length that is
not the right file.

Every recording goes through `wavio`'s checks. The paper says only that MUSAN is
"16kHz WAV"; it does not state channel count or bit depth. A recording that is not
mono 16-bit PCM at 16 kHz stops the run, naming the file, rather than being
converted.

A `.wav` outside `musan/speech/`, `musan/music/` or `musan/noise/` raises. The three
subsets are separate measurements, and a file assigned to one by guesswork would
move audio between them.

## What the three subsets contain

From the paper. These are its figures and its descriptions; none of them has been
measured here.

| Subset | Duration (paper) | Contents |
| --- | --- | --- |
| speech | about 60 h | 20 h 21 min of LibriVox read speech, one book chapter per file, **about half English and the rest in eleven other languages**; 40 h 01 min of US federal and state government hearings, committees and debates, **entirely English** |
| music | 42 h 31 min | Western art music and popular genres; **some tracks have vocals** (annotated per file) |
| noise | about 6 h, 929 files | technical (DTMF, dial tones, fax) and ambient (car idling, rain, footsteps, animals); no intelligible speech, though some crowd recordings carry indistinct voices |

**The speech subset contains the command words.** By the paper's figures about five
sixths of it is running English — all 40 h of hearings and roughly half of the 20 h
of LibriVox — and "on", "go", "no", "up", "off", "right" and "stop" occur constantly
in hearings and audiobooks. A firing there may be the model correctly hearing a
command word in a sentence that was not addressed to it. For a system that acts on
what it hears, that is still a false activation and it is counted as one — but a
reader who assumes the speech subset holds no command words will misread the rate
entirely. That is why each record breaks its count down by the label that fired.

The rest of the speech subset is not English. Firings there are on speech in which
the target words, as English words, do not occur — a different failure from the
English part, pooled with it because the subset is what MUSAN defines. MUSAN's
per-file language annotations would allow the two to be separated; that is not done
here.

Sung lyrics in the music subset can contain command words for the same reason.

## What MUSAN cannot support

- **No claim about any particular room.** These are broadcast-quality and studio
  recordings, not a microphone on a kitchen counter. The rate is measured on this
  audio and transfers to a deployment only as far as that audio resembles it.
- **No rate per hour of recording.** Every rate is per hour of *scored* audio — the
  time in which the trigger could have fired, which excludes the first 1.4 s of each
  file (see `streaming.scored_seconds`). Each record carries both durations.
- **No pooled "MUSAN rate".** Speech, music and noise are reported separately. Their
  rates say different things about the trigger, and an average weighted by however
  many hours each happens to contain describes no audio anyone listens to.
