# SentinelKWS

A local streaming voice-command system on Google Speech Commands v0.02: twelve
classes, speaker-disjoint splits, held-out noise evaluation, and continuous
microphone inference with an explicit trigger policy.

The output that distinguishes this from a classifier with a demo attached is a
**measured false-activation rate on continuous non-command audio**, reported with
its measurement duration and a confidence interval.

> **Every number in this README comes from a committed JSON file under
> `results/`, written by a script in this repo, on a run a human executed.**
> A cell reading `PENDING` has not been measured. It will not be filled in with an
> estimate, a citation of someone else's result, or a plausible-looking figure.
>
> The tables below are **rendered** from those records by `sentinel report`, not
> typed. Each sits between `sentinel:report` marker comments and is replaced
> wholesale on every render. CI runs `sentinel report --check` and fails when a
> table differs from what the committed records produce, so a cell can only stop
> reading `PENDING` when a record backing it is committed.

## Status

| Phase | State |
| --- | --- |
| Core utilities (labels, audio, splits, streaming) | Implemented, tested |
| Config loading | Implemented, tested |
| Dataset layer (cache, sampling policy, loader) | Implemented, tested |
| Log-mel features (numpy + torch, parity-tested) | Implemented, tested |
| DS-CNN model | Implemented, tested |
| Results-record schema (typed kinds, provenance, loader) | Implemented, tested |
| Reporting (render-time aggregation, README tables) | Implemented, tested |
| Training (multi-seed, checkpointing, record emission) | Implemented, tested |
| Evaluation (SNR sweep, held-out noise, whole-pool rejection pass) | Implemented, tested |
| ONNX export and parity check | Implemented, tested |
| Offline replay (latency harness, same trigger state machine) | Implemented, tested |
| Streaming daemon | Not started |
| False-activation measurement (MUSAN, threshold sweep) | Implemented, tested, measured |
| Detection rate on command audio, per threshold | Not started |

## Results

### Classification accuracy (12-class, speaker-disjoint test split)

Mean across per-seed records, with a Student-t 95% interval computed from them at
render time. The Seeds and Runs columns name the records that went in.

<!-- sentinel:report accuracy begin -->
| Model | Params | Test accuracy | 95% interval | Seeds | Runs | Commit |
| --- | --- | --- | --- | --- | --- | --- |
| DS-CNN | 23180 | 0.9456 | [0.9411, 0.9501] | 0 / 1 / 2 | 3 | 7e58d92 / 7e58d92-dirty |
<!-- sentinel:report accuracy end -->

Seeds 1 and 2 were flagged git_dirty by a since-fixed bug: the dirtiness check counted the previous seed's own results file as an untracked modification. All three ran from commit 7e58d92 with config hash 34d3fb7b4688; no source changed between them. Fixed in 7be76ed.

<!-- sentinel:report accuracy_reproduction begin -->
Reproduction: seed 0 reproduced bit-for-bit between 2026-09-13 (commit 7e58d92) and 2026-10-03 (commit 347c1d5).
<!-- sentinel:report accuracy_reproduction end -->

### Noise robustness (SNR sweep, held-out background recordings)

In-repo sweep over the test split's two held-out `_background_noise_` recordings
(`dude_miaowing`, `exercise_bike`), which the model never trains on. Two recordings
is a sample size of two: this is a regression check, not a robustness headline —
see `DATASET.md`. A headline number requires an external corpus (MUSAN / DEMAND /
WHAM!) named in the results JSON.

Accuracy is over the thinned twelve-class test set, the composition comparable to
published Speech Commands numbers. The `_unknown_` false-positive rate is over every
`_unknown_` clip in the test split, measured in a separate rejection pass: the
thinned set is too small for the rate to separate a trend across conditions from
sampling error. `_unknown_` predicted as `_silence_` is not a false positive; the
trigger fires on neither.

The rate's interval is a Student-t interval across the seeds, as in the accuracy
table, and the denominator it was measured over is published beside it. The seeds
are never pooled into one binomial: that would report a precision the run-to-run
spread contradicts.

<!-- sentinel:report snr_sweep_floor begin -->
6931 `_unknown_` clips put a binomial sampling floor of ±0.85 to ±1.18 points on one seed's rate (Wilson, 95%). Across 3 seeds the rates span 1.56 points at clean and 11.54 points at -5, exceeding that floor's width at 6 of 7 conditions.
<!-- sentinel:report snr_sweep_floor end -->

<!-- sentinel:report snr_sweep begin -->
| SNR (dB) | clean | 20 | 15 | 10 | 5 | 0 | -5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | 0.9456 | 0.9242 | 0.9077 | 0.8896 | 0.8583 | 0.8015 | 0.6867 |
| _unknown_ false-positive rate | 0.1481 | 0.1444 | 0.1494 | 0.1732 | 0.2115 | 0.2872 | 0.4115 |
| _unknown_ false-positive 95% interval | [0.1261, 0.1700] | [0.1212, 0.1675] | [0.1258, 0.1730] | [0.1468, 0.1996] | [0.1699, 0.2531] | [0.2146, 0.3597] | [0.2655, 0.5574] |
| _unknown_ clips | 6931 | 6931 | 6931 | 6931 | 6931 | 6931 | 6931 |
<!-- sentinel:report snr_sweep end -->

### ONNX export parity

PyTorch logits against ONNX Runtime logits for the same checkpoint, over a fixed set
of log-mel inputs shaped like real ones (digital silence, full scale, leading and
trailing silence, and seeded random speech-like clips) -- the same style of edge
case `tests/test_mel_parity.py` checks the front end against. Established for the
checkpoint tested, not for every checkpoint `sentinel export` might ever be given; a
failing parity check is a finding, not something the tolerance is loosened around.

<!-- sentinel:report export_parity begin -->
| Model | Checkpoint seed | Max abs diff | Windows | Notes | Commit | Source |
| --- | --- | --- | --- | --- | --- | --- |
| DS-CNN | 0 | 0.000002 | 11 | opset 17, tolerance 0.001, checkpoint checkpoints\best_seed0.pt | 7bcb8af | export-parity_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json |
<!-- sentinel:report export_parity end -->

### End-to-end streaming latency

Measured from microphone callback to detection, feature extraction included —
never `model.forward` in isolation.

<!-- sentinel:report latency begin -->
| Runtime | Device | Threads | Runtime version | p50 (ms) | p95 (ms) | p99 (ms) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD | 16 | 2.14.0+cpu | 1.68 | 2.14 | 2.50 | latency-pytorch_pytorch-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json |
| ONNX Runtime | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD | 16 | 1.30.0 | 0.57 | 0.79 | 0.96 | latency-onnx_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json |
<!-- sentinel:report latency end -->

The hop is 0.1 s — a 100 ms budget per window — so divide a runtime's p99 above
by it to read the real-time margin; a millisecond figure alone does not say
whether the system keeps up.

Each row is a single run, not an average over repeats. This repo holds accuracy
reproduction to a bit-for-bit standard (see below); latency has no equivalent
multi-run record yet, so two decimal places here is a formatting choice, not a
claim that a rerun reproduces those digits.

GPU is not assumed faster. At batch 1 with a model this small, kernel launch
overhead and host-to-device copies routinely exceed the compute; ONNX Runtime on
CPU beating CUDA is a normal outcome here.

### False activations on continuous non-command audio

Measured on MUSAN (OpenSLR SLR17), one record per subset. Speech, music and noise are
reported separately and never pooled: their rates say different things about the
trigger. Every threshold in `eval.threshold_sweep` comes from the same inference
pass: the posteriors are computed once and replayed through the trigger at each one.

**Rates are per hour of scored audio, not per hour of recording.** The trigger
cannot fire until its smoothing buffer is full, which is the first 1.4 s of every
file, so that time is left out of the denominator (`streaming.scored_seconds`).
Dividing by total recording time would give a lower rate than the trigger has. Both
durations are in the source table below. A count of zero is reported as an upper
bound, never as a rate of zero.

**The speech subset contains the command words.** By the corpus paper's figures
about five sixths of it is running English: government hearings, and the English
half of its LibriVox audiobooks. The rest is LibriVox in eleven other languages (see
`DATASET.md`). A firing there may be the model correctly hearing "on" or "go" in a
sentence that was not addressed to it. That still counts, because a system that acts
on it has activated falsely, but it is a different failure from mistaking a cough
for a command. "Fired as" breaks each count down by the label that fired, so the
table shows which of the two it is.

**Music is also split by whether a track has vocals.** MUSAN annotates each music
track `Y` or `N` for vocals; 15 of its 660 tracks carry no annotation and form a
third group, so `music-vocals`, `music-instrumental` and `music-unannotated` add up
to `music`, word by word. Compare per-word counts across groups as rates, against
each row's own scored hours: the groups are not the same size. The groups also
differ in genre mix, which the split does not control for; see the correction
below.

**`on` sits high across all of the music, and it splits by genre, not by vocals.**
On instrumental tracks the mean posterior for `on` is 0.194 over every window,
fired or not. The median track sits at 0.174 and the middle half at 0.114 to 0.245.
`on` is the most probable class in 26.4% of all windows. On the speech subset the
mean is 0.021 and the share is 1.4%. The firings at 0.85 are the upper tail of a
distribution that sits high across the whole subset, not isolated spikes on a few
tracks: 156 of the 419 instrumental tracks fire `on` at least once, and it takes 26
of them to account for half the firings.

At 0.85, instrumental western art music fires `on` 56.4 times per scored hour
against 4.4 on instrumental hip-hop. Western art music *with* vocals fires more
still, at 105.0.

**Correction.** An earlier version of this section read the gap between
instrumental tracks (30.3 per scored hour) and vocal tracks (19.8) as evidence that
`on` is a decision boundary something in the music crosses, separate from words
being sung. It also claimed the vocals split ruled out an artifact of how the
tracks were grouped. Both readings were wrong. Within western art music the
direction reverses: vocal tracks fire more than instrumental ones (105.0 against
56.4). The pooled gap comes from the groups' genre mix. Western art music is 10.84
of the instrumental group's 27.40 scored hours, but only 0.86 of the vocal group's
14.07. `yes` and `right` do fire more on vocal tracks,
which is consistent with sung words being heard, but that says nothing about `on`.
These records do not say what in western art music raises the `on` posterior.

The breakdown below is derived from the run's per-recording detail file by
`sentinel breakdown`, which writes a record of its own. Genres are MUSAN's
annotations. A track can list several genres and counts under each one, so genre
rows overlap and do not sum to a total. The genre table has no interval: firings
cluster within tracks, so a Poisson interval would be too narrow, and genres of a
handful of tracks have no usable one at all. Compare genre rates only loosely, and
not at all for a genre of a few tracks.

<!-- sentinel:report false_activation_breakdown begin -->
| Subset / word | Recordings | Scored audio (h) | Windows | Mean P(word) | Recording-mean P, p25 | median | p75 | Windows with word as argmax | Argmax share (%) | Threshold | Firings | Rate (per scored h) | Recordings firing | Fewest recordings holding half | Commit | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| music-instrumental / on | 419 | 27.40 | 988188 | 0.194 | 0.114 | 0.174 | 0.245 | 261092 | 26.4 | 0.85 | 831 | 30.3 | 156 | 26 | 730698b | false-activation-breakdown-musan-music-instrumental-on_python_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| music-vocals / on | 226 | 14.07 | 507365 | 0.125 | 0.061 | 0.106 | 0.158 | 72814 | 14.4 | 0.85 | 278 | 19.8 | 55 | 10 | 730698b | false-activation-breakdown-musan-music-vocals-on_python_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| speech / on | 426 | 60.29 | 2172117 | 0.021 | 0.013 | 0.018 | 0.027 | 29679 | 1.4 | 0.85 | 117 | 1.9 | 95 | 37 | 730698b | false-activation-breakdown-musan-speech-on_python_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
<!-- sentinel:report false_activation_breakdown end -->

<!-- sentinel:report false_activation_genre begin -->
| Subset / genre | Tracks | Scored audio (h) | Threshold | Firings | Rate (per scored h) |
| --- | --- | --- | --- | --- | --- |
| music-instrumental / romantic | 72 | 4.68 | 0.85 | 312 | 66.6 |
| music-instrumental / experimental | 2 | 0.12 | 0.85 | 7 | 59.3 |
| music-instrumental / westernart | 150 | 10.84 | 0.85 | 611 | 56.4 |
| music-instrumental / classical | 36 | 3.19 | 0.85 | 166 | 52.1 |
| music-instrumental / baroque | 43 | 3.13 | 0.85 | 133 | 42.5 |
| music-instrumental / pop | 36 | 2.05 | 0.85 | 82 | 40.0 |
| music-instrumental / adventure | 9 | 0.88 | 0.85 | 18 | 20.5 |
| music-instrumental / electronica | 110 | 7.02 | 0.85 | 128 | 18.2 |
| music-instrumental / folk | 21 | 1.25 | 0.85 | 20 | 16.0 |
| music-instrumental / jazz | 58 | 4.29 | 0.85 | 54 | 12.6 |
| music-instrumental / blues | 24 | 1.99 | 0.85 | 23 | 11.5 |
| music-instrumental / indierock | 10 | 0.62 | 0.85 | 4 | 6.4 |
| music-instrumental / rock | 65 | 3.60 | 0.85 | 23 | 6.4 |
| music-instrumental / country | 4 | 0.16 | 0.85 | 1 | 6.1 |
| music-instrumental / hiphop | 19 | 0.92 | 0.85 | 4 | 4.4 |
| music-instrumental / dance | 5 | 0.41 | 0.85 | 1 | 2.4 |
| music-instrumental / funk | 3 | 0.28 | 0.85 | 0 | none fired |
| music-instrumental / latin | 1 | 0.08 | 0.85 | 0 | none fired |
| music-instrumental / metal | 1 | 0.01 | 0.85 | 0 | none fired |
| music-instrumental / mondernist | 1 | 0.03 | 0.85 | 0 | none fired |
| music-instrumental / rap | 13 | 0.51 | 0.85 | 0 | none fired |
| music-instrumental / rnb | 1 | 0.10 | 0.85 | 0 | none fired |
| music-instrumental / soul | 2 | 0.14 | 0.85 | 0 | none fired |
| music-vocals / classical | 1 | 0.07 | 0.85 | 8 | 119.5 |
| music-vocals / westernart | 18 | 0.86 | 0.85 | 90 | 105.0 |
| music-vocals / baroque | 17 | 0.79 | 0.85 | 82 | 103.7 |
| music-vocals / adventure | 6 | 0.52 | 0.85 | 28 | 53.7 |
| music-vocals / gospel | 6 | 0.57 | 0.85 | 14 | 24.6 |
| music-vocals / pop | 93 | 6.00 | 0.85 | 129 | 21.5 |
| music-vocals / folk | 30 | 1.82 | 0.85 | 23 | 12.7 |
| music-vocals / jazz | 5 | 0.33 | 0.85 | 4 | 12.1 |
| music-vocals / blues | 17 | 1.09 | 0.85 | 4 | 3.7 |
| music-vocals / indierock | 10 | 0.59 | 0.85 | 2 | 3.4 |
| music-vocals / country | 13 | 0.80 | 0.85 | 2 | 2.5 |
| music-vocals / electronica | 9 | 0.51 | 0.85 | 1 | 2.0 |
| music-vocals / hiphop | 54 | 3.38 | 0.85 | 5 | 1.5 |
| music-vocals / metal | 21 | 1.14 | 0.85 | 1 | 0.9 |
| music-vocals / rock | 22 | 1.28 | 0.85 | 1 | 0.8 |
| music-vocals / rap | 60 | 3.59 | 0.85 | 2 | 0.6 |
| music-vocals / dance | 13 | 0.91 | 0.85 | 0 | none fired |
| music-vocals / funk | 6 | 0.38 | 0.85 | 0 | none fired |
| music-vocals / latin | 1 | 0.06 | 0.85 | 0 | none fired |
| music-vocals / rnb | 4 | 0.22 | 0.85 | 0 | none fired |
| music-vocals / soul | 3 | 0.19 | 0.85 | 0 | none fired |
<!-- sentinel:report false_activation_genre end -->

**Held-out music.** Training on MUSAN music as `_unknown_` would turn the music
rate into a rate on audio the model has heard. So the music is split by artist
before any training uses it. The split is in `manifests/musan-music-split.json`,
written by `sentinel data musan-split` under a hash rule in
`src/sentinel_kws/data/music_split.py`. It is stratified on western art music and
never reads a firing rate. Its own rows are re-checked in CI. No artist is on both
sides, two spellings of one artist are merged, and the 15 tracks without an artist
are on neither side. The rows below are summed by `sentinel heldout` from a music
run's detail file, over the held-out tracks alone. A model trained on the other
side is judged on these rows only, against the same tracks under the baseline.

<!-- sentinel:report false_activation_heldout begin -->
| Subset @ threshold | Tracks | Scored audio (h) | Count | Rate (per scored h) | 95% interval | Fired as | on | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| music-heldout @ 0.5 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.6 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.85 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.9 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.95 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| music-heldout @ 0.99 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
<!-- sentinel:report false_activation_heldout end -->

**The pass is deterministic.** The 2026-10-14 records below (commit `679c0df`)
reproduce two independent earlier passes exactly: equal counts, per-word counts and
durations at every threshold, on the same archive, ONNX Runtime version, thread
count and CPU. Speech, music and noise match both the 2026-10-08 pass (commit
`ec57ae3`) and the 2026-10-10 pass (commit `7bfc219`), three runs on three dates.
The three music groups were first measured on 2026-10-10 and match that pass, two
runs on two dates. The earlier records are in `results/superseded/`, kept as the
other side of that comparison and cited for nothing else.

**What a threshold costs is in the detection table, not this one.** A threshold of
1.0 almost never fires and would look perfect here. The other half is how often the
trigger fires on a command at each threshold. A lone one-second clip never fills the
five-window smoothing buffer, so isolated test clips would score no detections at
any threshold. `sentinel detection` therefore lays every test-split command clip
end to end in one stream instead. Between clips go gaps of the test split's own
background noise, at the level `_silence_` is trained at. The stream runs through
the same windowing and trigger as the MUSAN runs.

Two lengths come from the stream settings, not from a typed constant. A detection
belongs to a clip if it falls within *clip + window + (smoothing − 1) × hop* of the
clip's start, 2.4 s at the shipped settings: past that point the clip can no longer
reach the trigger. Each gap is that influence plus the cooldown, also 2.4 s, so one
clip's cooldown ends exactly when the next clip starts and cannot mask it. A clip
scores a hit if its own word fires within that window. It scores a substitution if
only another command fires, and a miss if nothing does. The cooldown ignores which
word fired, so a wrong word can suppress the right one, and that counts as the
daemon would count it. Gap firings are a rate on low-level test noise, not a
false-activation figure.

<!-- sentinel:report detection begin -->
| Split @ threshold | Clips | Hits | Hit rate | 95% interval | Substitutions | Misses | Gap firings | Gap scored (h) | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test @ 0.5 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.6 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.7 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.8 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.85 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.9 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.95 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| test @ 0.99 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
<!-- sentinel:report detection end -->

<!-- sentinel:report false_activation begin -->
| Subset @ threshold | Scored audio (h) | Count | Rate (per scored h) | 95% interval | Fired as |
| --- | --- | --- | --- | --- | --- |
| speech @ 0.5 | 60.29 | 14054 | 233.11 | [229.26, 236.96] | right 3328, yes 1650, left 1605, on 1600, stop 1469, up 1248, no 1198, go 832, down 714, off 410 |
| speech @ 0.6 | 60.29 | 8610 | 142.81 | [139.79, 145.83] | right 2131, yes 1008, on 996, left 941, stop 893, up 762, no 761, go 469, down 399, off 250 |
| speech @ 0.7 | 60.29 | 4905 | 81.36 | [79.08, 83.63] | right 1280, yes 583, on 519, left 503, stop 491, no 470, up 446, go 265, down 205, off 143 |
| speech @ 0.8 | 60.29 | 2497 | 41.42 | [39.79, 43.04] | right 694, yes 298, stop 260, no 248, up 241, left 237, on 216, go 148, down 91, off 64 |
| speech @ 0.85 | 60.29 | 1607 | 26.65 | [25.35, 27.96] | right 477, yes 201, stop 173, up 164, no 162, left 141, on 117, go 83, down 45, off 44 |
| speech @ 0.9 | 60.29 | 909 | 15.08 | [14.10, 16.06] | right 286, yes 120, stop 102, up 93, no 87, left 78, on 51, go 48, down 22, off 22 |
| speech @ 0.95 | 60.29 | 363 | 6.02 | [5.40, 6.64] | right 123, up 45, yes 42, stop 41, no 37, left 34, go 16, on 11, off 8, down 6 |
| speech @ 0.99 | 60.29 | 42 | 0.70 | [0.49, 0.91] | right 16, up 10, no 4, yes 3, go 2, left 2, stop 2, down 1, off 1, on 1 |
| music @ 0.5 | 42.37 | 31222 | 736.94 | [728.77, 745.12] | on 14958, down 5892, no 3560, go 3308, off 1088, stop 880, up 624, yes 460, right 353, left 99 |
| music @ 0.6 | 42.37 | 18200 | 429.58 | [423.34, 435.82] | on 9055, down 3282, go 1978, no 1963, off 550, stop 492, up 361, yes 252, right 220, left 47 |
| music @ 0.7 | 42.37 | 9509 | 224.44 | [219.93, 228.96] | on 4849, down 1706, go 1059, no 951, stop 261, off 236, up 200, yes 119, right 111, left 17 |
| music @ 0.8 | 42.37 | 4132 | 97.53 | [94.56, 100.50] | on 2068, down 772, go 490, no 368, stop 138, up 104, off 92, right 51, yes 43, left 6 |
| music @ 0.85 | 42.37 | 2299 | 54.26 | [52.05, 56.48] | on 1132, down 444, go 280, no 195, stop 87, up 66, off 43, right 30, yes 20, left 2 |
| music @ 0.9 | 42.37 | 1108 | 26.15 | [24.61, 27.69] | on 505, down 222, go 159, no 81, stop 52, up 44, right 19, off 17, yes 9 |
| music @ 0.95 | 42.37 | 319 | 7.53 | [6.70, 8.36] | on 104, down 81, go 65, stop 21, up 20, no 19, right 6, yes 2, off 1 |
| music @ 0.99 | 42.37 | 23 | 0.54 | [0.32, 0.76] | down 8, go 6, stop 4, up 4, on 1 |
| music-vocals @ 0.5 | 14.07 | 9236 | 656.51 | [643.12, 669.90] | on 3286, down 2275, no 1329, go 629, stop 473, yes 409, off 339, right 318, up 131, left 47 |
| music-vocals @ 0.6 | 14.07 | 5424 | 385.55 | [375.29, 395.81] | on 1965, down 1301, no 776, go 400, stop 268, yes 230, right 202, off 186, up 70, left 26 |
| music-vocals @ 0.7 | 14.07 | 2858 | 203.15 | [195.70, 210.60] | on 1040, down 685, no 406, go 234, stop 151, yes 111, right 105, off 77, up 37, left 12 |
| music-vocals @ 0.8 | 14.07 | 1276 | 90.70 | [85.72, 95.68] | on 458, down 308, no 168, go 125, stop 71, right 47, yes 40, off 38, up 16, left 5 |
| music-vocals @ 0.85 | 14.07 | 754 | 53.60 | [49.77, 57.42] | on 278, down 180, no 99, go 87, stop 41, right 26, yes 19, off 17, up 5, left 2 |
| music-vocals @ 0.9 | 14.07 | 386 | 27.44 | [24.70, 30.17] | on 154, down 84, go 49, no 40, stop 25, right 15, yes 9, off 7, up 3 |
| music-vocals @ 0.95 | 14.07 | 112 | 7.96 | [6.49, 9.44] | on 37, down 28, go 27, no 7, stop 7, right 4, yes 2 |
| music-vocals @ 0.99 | 14.07 | 5 | 0.36 | [0.04, 0.67] | go 4, stop 1 |
| music-instrumental @ 0.5 | 27.40 | 21373 | 779.95 | [769.49, 790.40] | on 11473, down 3565, go 2520, no 2078, off 716, up 488, stop 404, yes 50, left 45, right 34 |
| music-instrumental @ 0.6 | 27.40 | 12412 | 452.94 | [444.97, 460.91] | on 6966, down 1958, go 1471, no 1103, off 348, up 289, stop 222, yes 22, right 18, left 15 |
| music-instrumental @ 0.7 | 27.40 | 6446 | 235.23 | [229.49, 240.97] | on 3731, down 1011, go 760, no 504, up 163, off 152, stop 109, yes 8, right 6, left 2 |
| music-instrumental @ 0.8 | 27.40 | 2754 | 100.50 | [96.75, 104.25] | on 1575, down 459, go 325, no 181, up 88, stop 66, off 52, right 4, yes 3, left 1 |
| music-instrumental @ 0.85 | 27.40 | 1482 | 54.08 | [51.33, 56.83] | on 831, down 261, go 169, no 83, up 61, stop 46, off 26, right 4, yes 1 |
| music-instrumental @ 0.9 | 27.40 | 686 | 25.03 | [23.16, 26.91] | on 342, down 135, go 93, up 41, no 34, stop 27, off 10, right 4 |
| music-instrumental @ 0.95 | 27.40 | 192 | 7.01 | [6.02, 8.00] | on 64, down 51, go 29, up 20, stop 14, no 11, right 2, off 1 |
| music-instrumental @ 0.99 | 27.40 | 17 | 0.62 | [0.33, 0.92] | down 7, up 4, stop 3, go 2, on 1 |
| music-unannotated @ 0.5 | 0.90 | 613 | 684.56 | [630.36, 738.75] | on 199, go 159, no 153, down 52, off 33, left 7, up 5, stop 3, right 1, yes 1 |
| music-unannotated @ 0.6 | 0.90 | 364 | 406.49 | [364.73, 448.25] | on 124, go 107, no 84, down 23, off 16, left 6, stop 2, up 2 |
| music-unannotated @ 0.7 | 0.90 | 205 | 228.93 | [197.59, 260.27] | on 78, go 65, no 41, down 10, off 7, left 3, stop 1 |
| music-unannotated @ 0.8 | 0.90 | 102 | 113.91 | [91.80, 136.01] | go 40, on 35, no 19, down 5, off 2, stop 1 |
| music-unannotated @ 0.85 | 0.90 | 63 | 70.35 | [52.98, 87.73] | go 24, on 23, no 13, down 3 |
| music-unannotated @ 0.9 | 0.90 | 36 | 40.20 | [27.07, 53.33] | go 17, on 9, no 7, down 3 |
| music-unannotated @ 0.95 | 0.90 | 15 | 16.75 | [8.27, 25.23] | go 9, on 3, down 2, no 1 |
| music-unannotated @ 0.99 | 0.90 | 1 | 1.12 | [0.00, 3.31] | down 1 |
| noise @ 0.5 | 5.89 | 1770 | 300.49 | [286.49, 314.49] | off 502, on 310, stop 302, up 226, go 110, no 104, yes 88, down 82, right 26, left 20 |
| noise @ 0.6 | 5.89 | 1089 | 184.88 | [173.90, 195.86] | off 321, stop 192, on 181, up 161, go 75, no 50, yes 47, down 41, right 15, left 6 |
| noise @ 0.7 | 5.89 | 603 | 102.37 | [94.20, 110.54] | off 146, stop 123, up 112, on 104, go 49, down 23, no 17, yes 17, right 10, left 2 |
| noise @ 0.8 | 5.89 | 268 | 45.50 | [40.05, 50.94] | stop 76, up 73, on 46, off 34, go 25, yes 6, down 5, left 1, no 1, right 1 |
| noise @ 0.85 | 5.89 | 188 | 31.92 | [27.35, 36.48] | up 62, stop 53, on 31, off 18, go 13, yes 5, down 4, left 1, right 1 |
| noise @ 0.9 | 5.89 | 115 | 19.52 | [15.96, 23.09] | up 43, stop 31, on 19, off 9, go 6, yes 3, down 2, left 1, right 1 |
| noise @ 0.95 | 5.89 | 60 | 10.19 | [7.61, 12.76] | up 31, stop 16, on 9, off 2, go 1, yes 1 |
| noise @ 0.99 | 5.89 | 19 | 3.23 | [1.78, 4.68] | up 13, stop 3, on 2, yes 1 |
<!-- sentinel:report false_activation end -->

The same counts, one column per command word. A word that never fired reads `0`:

<!-- sentinel:report false_activation_labels begin -->
| Subset @ threshold | Scored audio (h) | Count | yes | no | up | down | left | right | on | off | stop | go |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| speech @ 0.5 | 60.29 | 14054 | 1650 | 1198 | 1248 | 714 | 1605 | 3328 | 1600 | 410 | 1469 | 832 |
| speech @ 0.6 | 60.29 | 8610 | 1008 | 761 | 762 | 399 | 941 | 2131 | 996 | 250 | 893 | 469 |
| speech @ 0.7 | 60.29 | 4905 | 583 | 470 | 446 | 205 | 503 | 1280 | 519 | 143 | 491 | 265 |
| speech @ 0.8 | 60.29 | 2497 | 298 | 248 | 241 | 91 | 237 | 694 | 216 | 64 | 260 | 148 |
| speech @ 0.85 | 60.29 | 1607 | 201 | 162 | 164 | 45 | 141 | 477 | 117 | 44 | 173 | 83 |
| speech @ 0.9 | 60.29 | 909 | 120 | 87 | 93 | 22 | 78 | 286 | 51 | 22 | 102 | 48 |
| speech @ 0.95 | 60.29 | 363 | 42 | 37 | 45 | 6 | 34 | 123 | 11 | 8 | 41 | 16 |
| speech @ 0.99 | 60.29 | 42 | 3 | 4 | 10 | 1 | 2 | 16 | 1 | 1 | 2 | 2 |
| music @ 0.5 | 42.37 | 31222 | 460 | 3560 | 624 | 5892 | 99 | 353 | 14958 | 1088 | 880 | 3308 |
| music @ 0.6 | 42.37 | 18200 | 252 | 1963 | 361 | 3282 | 47 | 220 | 9055 | 550 | 492 | 1978 |
| music @ 0.7 | 42.37 | 9509 | 119 | 951 | 200 | 1706 | 17 | 111 | 4849 | 236 | 261 | 1059 |
| music @ 0.8 | 42.37 | 4132 | 43 | 368 | 104 | 772 | 6 | 51 | 2068 | 92 | 138 | 490 |
| music @ 0.85 | 42.37 | 2299 | 20 | 195 | 66 | 444 | 2 | 30 | 1132 | 43 | 87 | 280 |
| music @ 0.9 | 42.37 | 1108 | 9 | 81 | 44 | 222 | 0 | 19 | 505 | 17 | 52 | 159 |
| music @ 0.95 | 42.37 | 319 | 2 | 19 | 20 | 81 | 0 | 6 | 104 | 1 | 21 | 65 |
| music @ 0.99 | 42.37 | 23 | 0 | 0 | 4 | 8 | 0 | 0 | 1 | 0 | 4 | 6 |
| music-vocals @ 0.5 | 14.07 | 9236 | 409 | 1329 | 131 | 2275 | 47 | 318 | 3286 | 339 | 473 | 629 |
| music-vocals @ 0.6 | 14.07 | 5424 | 230 | 776 | 70 | 1301 | 26 | 202 | 1965 | 186 | 268 | 400 |
| music-vocals @ 0.7 | 14.07 | 2858 | 111 | 406 | 37 | 685 | 12 | 105 | 1040 | 77 | 151 | 234 |
| music-vocals @ 0.8 | 14.07 | 1276 | 40 | 168 | 16 | 308 | 5 | 47 | 458 | 38 | 71 | 125 |
| music-vocals @ 0.85 | 14.07 | 754 | 19 | 99 | 5 | 180 | 2 | 26 | 278 | 17 | 41 | 87 |
| music-vocals @ 0.9 | 14.07 | 386 | 9 | 40 | 3 | 84 | 0 | 15 | 154 | 7 | 25 | 49 |
| music-vocals @ 0.95 | 14.07 | 112 | 2 | 7 | 0 | 28 | 0 | 4 | 37 | 0 | 7 | 27 |
| music-vocals @ 0.99 | 14.07 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 4 |
| music-instrumental @ 0.5 | 27.40 | 21373 | 50 | 2078 | 488 | 3565 | 45 | 34 | 11473 | 716 | 404 | 2520 |
| music-instrumental @ 0.6 | 27.40 | 12412 | 22 | 1103 | 289 | 1958 | 15 | 18 | 6966 | 348 | 222 | 1471 |
| music-instrumental @ 0.7 | 27.40 | 6446 | 8 | 504 | 163 | 1011 | 2 | 6 | 3731 | 152 | 109 | 760 |
| music-instrumental @ 0.8 | 27.40 | 2754 | 3 | 181 | 88 | 459 | 1 | 4 | 1575 | 52 | 66 | 325 |
| music-instrumental @ 0.85 | 27.40 | 1482 | 1 | 83 | 61 | 261 | 0 | 4 | 831 | 26 | 46 | 169 |
| music-instrumental @ 0.9 | 27.40 | 686 | 0 | 34 | 41 | 135 | 0 | 4 | 342 | 10 | 27 | 93 |
| music-instrumental @ 0.95 | 27.40 | 192 | 0 | 11 | 20 | 51 | 0 | 2 | 64 | 1 | 14 | 29 |
| music-instrumental @ 0.99 | 27.40 | 17 | 0 | 0 | 4 | 7 | 0 | 0 | 1 | 0 | 3 | 2 |
| music-unannotated @ 0.5 | 0.90 | 613 | 1 | 153 | 5 | 52 | 7 | 1 | 199 | 33 | 3 | 159 |
| music-unannotated @ 0.6 | 0.90 | 364 | 0 | 84 | 2 | 23 | 6 | 0 | 124 | 16 | 2 | 107 |
| music-unannotated @ 0.7 | 0.90 | 205 | 0 | 41 | 0 | 10 | 3 | 0 | 78 | 7 | 1 | 65 |
| music-unannotated @ 0.8 | 0.90 | 102 | 0 | 19 | 0 | 5 | 0 | 0 | 35 | 2 | 1 | 40 |
| music-unannotated @ 0.85 | 0.90 | 63 | 0 | 13 | 0 | 3 | 0 | 0 | 23 | 0 | 0 | 24 |
| music-unannotated @ 0.9 | 0.90 | 36 | 0 | 7 | 0 | 3 | 0 | 0 | 9 | 0 | 0 | 17 |
| music-unannotated @ 0.95 | 0.90 | 15 | 0 | 1 | 0 | 2 | 0 | 0 | 3 | 0 | 0 | 9 |
| music-unannotated @ 0.99 | 0.90 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| noise @ 0.5 | 5.89 | 1770 | 88 | 104 | 226 | 82 | 20 | 26 | 310 | 502 | 302 | 110 |
| noise @ 0.6 | 5.89 | 1089 | 47 | 50 | 161 | 41 | 6 | 15 | 181 | 321 | 192 | 75 |
| noise @ 0.7 | 5.89 | 603 | 17 | 17 | 112 | 23 | 2 | 10 | 104 | 146 | 123 | 49 |
| noise @ 0.8 | 5.89 | 268 | 6 | 1 | 73 | 5 | 1 | 1 | 46 | 34 | 76 | 25 |
| noise @ 0.85 | 5.89 | 188 | 5 | 0 | 62 | 4 | 1 | 1 | 31 | 18 | 53 | 13 |
| noise @ 0.9 | 5.89 | 115 | 3 | 0 | 43 | 2 | 1 | 1 | 19 | 9 | 31 | 6 |
| noise @ 0.95 | 5.89 | 60 | 1 | 0 | 31 | 0 | 0 | 0 | 9 | 2 | 16 | 1 |
| noise @ 0.99 | 5.89 | 19 | 1 | 0 | 13 | 0 | 0 | 0 | 2 | 0 | 3 | 0 |
<!-- sentinel:report false_activation_labels end -->

Where each subset's rows came from:

<!-- sentinel:report false_activation_source begin -->
| Subset | Corpus | Version | Files | Audio (h) | Scored audio (h) | Configured threshold | Archive MD5 (publisher) | Archive SHA-256 (local) | Runtime | Runtime version | Threads | Commit | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| speech | MUSAN | openslr-17 | 426 | 60.45 | 60.29 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-speech_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| music | MUSAN | openslr-17 | 660 | 42.61 | 42.37 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-music_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| music-vocals | MUSAN | openslr-17 | 226 | 14.15 | 14.07 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-music-vocals_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| music-instrumental | MUSAN | openslr-17 | 419 | 27.56 | 27.40 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-music-instrumental_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| music-unannotated | MUSAN | openslr-17 | 15 | 0.90 | 0.90 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-music-unannotated_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
| noise | MUSAN | openslr-17 | 930 | 6.23 | 5.89 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df | false-activation-musan-noise_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json |
<!-- sentinel:report false_activation_source end -->

## Install

```bash
uv venv
uv sync --extra dev
```

Optional extras, added as each phase lands:

```bash
uv sync --extra dev --extra train   # torch + torchaudio, pinned to the CPU index
uv sync --extra dev --extra onnx    # onnx + onnxruntime
uv sync --extra dev --extra mic     # sounddevice, for the live daemon
```

`torch` and `torchaudio` are pinned to `https://download.pytorch.org/whl/cpu` in
`[tool.uv.sources]`, so `--extra train` does not pull several gigabytes of CUDA
wheels onto a CPU-first project.

## Commands

```bash
uv run pytest                      # tests
uv run ruff check src tests        # lint
uv run sentinel --help             # CLI entry point
uv run sentinel report             # re-render the README tables from results/
uv run sentinel report --check     # exit 1, with a diff, if they are stale
uv run sentinel checksum           # regenerate results/SHA256SUMS
uv run sentinel checksum --check   # exit 1 if a record was edited, added or removed
uv run sentinel data cache --verify  # re-read the cache against the digests in its index
uv run sentinel export --checkpoint checkpoints/best_seed0.pt --output artifacts/dscnn_seed0.onnx
                                    # export to ONNX, check it against PyTorch, record the parity
uv run sentinel latency --checkpoint checkpoints/best_seed0.pt --runtime pytorch --threads 1
                                    # replay synthetic audio and record per-window latency
uv run sentinel false-activation --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # replay MUSAN at every eval.threshold_sweep value;
                                    # one record per subset (see DATASET.md for the download)
```

`results/SHA256SUMS` covers every file under `results/`, `superseded/` included, and
CI verifies it. Its header states what it catches and what it does not. `data cache
--verify` is never run on open: it reads the whole cache, and the index records
where the clips came from (`source_archive_sha256`) separately from whether the bytes
have moved since (`stored_bytes_sha256`). See `DATASET.md`.

The dataset itself is not committed. Download Speech Commands v0.02 into the
`data.root` named in `configs/base.yaml`, then build the waveform cache once:

```python
from sentinel_kws.config import load_config
from sentinel_kws.data.cache import build_cache
from sentinel_kws.splits import build_splits

config = load_config()
splits = build_splits(config.data.root_path, seed=config.data.seed,
                      unknown_ratio=config.data.unknown_ratio)
build_cache(splits, "data/cache", config.data.sample_rate, config.data.clip_samples)
```

`build_cache` is idempotent, so it can sit unconditionally at the top of a job.

Dataset, training, evaluation and daemon subcommands arrive with their phases.

## Design notes

**Splits partition by speaker, not by clip.** The archive ships
`validation_list.txt` and `testing_list.txt`, which assign clips by a hash of the
speaker id. Those files are used verbatim rather than re-splitting. Speakers
contributed many utterances each, so a random split — even a seeded one — puts the
same voice in train and test, and the model is rewarded for recognising a voice
rather than a word. Reported accuracy rises by several points and the model
degrades on deployment, where every speaker is unseen. `splits.py` does not trust
the property, it enforces it: speaker ids are parsed out of the filenames and
disjointness across splits is asserted. A filename it cannot parse raises, because
a silently wrong speaker id defeats the check that justifies the whole policy.

**Clips are centre-padded, not end-padded.** Speech Commands clips are nominally
one second but many are shorter. End-padding every short clip places the word at
`t=0` in every training example, and the model learns that position as a feature.
In a streaming window a word can begin anywhere, so such a model misses words
spoken late in the window. `audio.pad_or_trim` offers both modes and training uses
`center`.

**SNR mixing scales the noise, never the signal.** The evaluation sweep varies one
axis, so mixing must vary only that axis; rescaling the signal to hit a target SNR
also changes its level, which changes the features. The mix is returned unclipped
for the same reason: clipping the sum makes the effective SNR differ from the
requested one, and the results table would then be labelled with numbers that are
not the numbers that were run. Short noise is tiled, long noise is offset at
random, and silent signal or silent noise is handled without dividing by zero.

**Sampling produces a plan; rendering is a pure function of it.** Every random
choice an example involves — which unknown clip, how far it is shifted, which
background recording, at what offset, at what SNR, at what silence gain — is
resolved into an `Example` when the plan is built. Rendering one takes a plan, a
cache and a background bank, and no generator at all. Three properties follow.
A val or test pass is byte-reproducible, because its plan is a pure function of
`(manifest, eval seed, split, snr)` and the builder has no `epoch` parameter for
an epoch to reach it through — a validation curve that moved for sampling reasons
would be measuring two things at once. A train epoch differs from the next,
because the epoch index is mixed into the train generator and only that one, so
the model sees a different tenth of the unknown pool each epoch rather than the
same tenth thirty times. And noise cannot leak across the split partition: a plan
is built against one split's background bank and re-checked against it before
being returned, which matters because leaked noise produces no error and no
obviously wrong number — just an accuracy quietly better than it should be.

**The front end is implemented twice and pinned together.** `mel_numpy` is
canonical and runs on device; `mel_torch` mirrors it for batched training and
converts the numpy filterbank rather than building its own. A parity test holds
them to 1e-4 across 256 real-shaped inputs, including digital silence, full scale
and clips with leading and trailing silence. Both compute the transform in float64
and emit float32: a quiet mel band is a near-cancellation of much larger bin
energies, and in float32 the residual is numerical noise that differs between FFT
implementations. Without the parity test a divergence would surface only after
export, as an accuracy drop nobody could localise because both halves look correct
in isolation. Note that the DS-CNN reference feeds MFCCs and this project feeds
log-mel by choice — a gap against the published baseline is a different front end,
not a bug.

**The trigger policy is a pure state machine.** `streaming.py` owns no model, no
microphone and no clock — posteriors and timestamps come in as arguments,
detections come out. That is what lets an offline replay of a recorded file
exercise the identical code path as the live daemon, so the false-activation rate
measured offline is the rate the daemon actually has. Inside it: posteriors are
averaged over the last N windows, nothing fires until that buffer is full (early
windows average over fewer samples and produce a burst of spurious detections at
the start of every stream), `_unknown_` and `_silence_` never fire, and a
refractory period follows each detection. The cooldown is not cosmetic — without
it, one spoken word fires on every overlapping window containing it, roughly nine
detections per utterance at a 1.0 s window and 0.1 s hop, inflating any activation
count by an order of magnitude.

## What this does not claim

- **No accent, dialect, gender, age or regional robustness.** Speech Commands
  carries no demographic labels, so no such claim is supportable from this data.
- **No far-field or reverberant performance.** Not measured, and not measurable
  from this corpus.
- **No headline noise robustness from six background files.** The in-repo sweep is
  a regression check; a headline needs an external corpus named in the results
  JSON.
- **No number that is not in `results/`.** Anything marked `PENDING` above is
  unmeasured, and is stated as unmeasured rather than estimated.

## License and data

Code: MIT, © 2026 Shrey Gajjar. See `LICENSE`.
Dataset: Warden (2018), arXiv:1804.03209, CC-BY 4.0. See `DATASET.md`.
