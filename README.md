# SentinelKWS

Streaming keyword spotting on Google Speech Commands v0.02, built around one
measurement: how often the trigger fires on continuous audio that contains no
command.

<!-- sentinel:report headline begin -->
- **Accuracy, twelve-class:** 0.9456 on the speaker-disjoint test split, 95% interval [0.9411, 0.9501] over 3 seeds. [Table](#classification-accuracy-12-class-speaker-disjoint-test-split)
- **Streaming detection at 0.85:** the trigger hits 0.6021–0.6289 of 4074 test commands played as one continuous stream, against 0.9453–0.9541 command-only accuracy on the same clips in isolation, so the trigger policy, not the classifier, is where most detections are lost. [Table](#false-activations-on-continuous-non-command-audio)
- **False activations at 0.85, MUSAN:** 26.65–40.90 per scored hour on speech (60.29 h scored) and 35.10–74.49 on music (42.37 h scored); music fires more than speech on 2 of 3 seeds. [Table](#false-activations-on-continuous-non-command-audio)
- **Latency per window in replay, features through trigger, p50 / p99:** ONNX Runtime 1.30.0: 0.57 / 0.96 ms against PyTorch 2.14.0+cpu: 1.68 / 2.50 ms, on AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD, 16 threads, one run each. [Table](#per-window-replay-latency)
- Reproduction: seed 0 reproduced bit-for-bit between 2026-09-13 (commit 7e58d92) and 2026-10-03 (commit 347c1d5). [Records](#classification-accuracy-12-class-speaker-disjoint-test-split)
<!-- sentinel:report headline end -->

![Held-out music false activations per scored hour, on a log axis, against test hit rate, for both models and every seed across the threshold sweep](docs/tradeoff.svg)

*One line per model per seed through every threshold; rings mark operating points,
and points that never fired sit on the floor row. Drawn from the records by
`sentinel report`, held to them by `--check`.*

**The investigation.** Two explanations of music's false activations were wrong: a
vocals effect was a genre confound, and the word `on` was one seed's failure, not
the architecture's ([corrections](#false-activations-on-continuous-non-command-audio)). A
[pre-registered](#music-as-_unknown_-passfail-fixed-before-retraining) intervention
then added music to `_unknown_`, judged on tracks by held-out artists.

<!-- sentinel:report headline_outcome begin -->
**Result.** At 0.8, a threshold [chosen on validation](#follow-up-one-threshold-per-model-chosen-on-validation) to detect at least as well as the baseline at 0.85, held-out music false activations go from 36.14–57.30 to 1.54–2.19 per scored hour (12.34 h scored), while speech false activations exceed the worst baseline seed's on 2 of 3 seeds, and noise on 1 of 3. That fails the pre-registered no-collateral-damage criterion, so it was not adopted ([outcome](#outcome-music-as-_unknown_-is-not-adopted)).
<!-- sentinel:report headline_outcome end -->

**Method.** Every result in this opening is rendered from a committed record under
`results/` by `sentinel report`, never typed
([the evidence rule](CLAUDE.md#the-evidence-rule-outranks-everything-else-in-this-file)).
CI fails when a rendered table or sentence drifts from its records. Both
pre-registered criteria were committed before the runs they judge; the second is
[not a blind test](#follow-up-one-threshold-per-model-chosen-on-validation), and
says why.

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
| Streaming daemon (`sentinel listen`) | Implemented; tested without a microphone |
| False-activation measurement (MUSAN, threshold sweep) | Implemented, tested, measured |
| Detection rate on command audio, per threshold | Implemented, tested, measured |
| MUSAN music as `_unknown_` (artist split, retrain) | Measured; verdicts under [Music as `_unknown_`](#music-as-_unknown_-passfail-fixed-before-retraining) |

## Results

### Classification accuracy (12-class, speaker-disjoint test split)

Mean across per-seed records, with a Student-t interval computed from them at
render time. The Seeds and Runs columns name the records that went in.

<!-- sentinel:report accuracy begin -->
| Model | Params | Test accuracy | 95% interval | Seeds | Runs | Commit |
| --- | --- | --- | --- | --- | --- | --- |
| DS-CNN | 23180 | 0.9456 | [0.9411, 0.9501] | 0 / 1 / 2 | 3 | 7e58d92 / 7e58d92-dirty |
| DS-CNN [music0.25] | 23180 | 0.9417 | [0.9361, 0.9474] | 0 / 1 / 2 | 3 | 2abc2dd |
<!-- sentinel:report accuracy end -->

<!-- sentinel:report accuracy_dirty_note begin -->
Seeds 1 and 2 were flagged git_dirty by a since-fixed bug: the dirtiness check counted the previous seed's own results file as an untracked modification. All three ran from commit 7e58d92 with config hash 34d3fb7b4688; no source changed between them.
<!-- sentinel:report accuracy_dirty_note end -->

Fixed in 7be76ed.

<!-- sentinel:report accuracy_reproduction begin -->
Reproduction: seed 0 reproduced bit-for-bit between 2026-09-13 (commit 7e58d92) and 2026-10-03 (commit 347c1d5).
<!-- sentinel:report accuracy_reproduction end -->

Command-only accuracy is the share of command clips classified as their own word,
one clip at a time: the same clips the detection table streams, so the two compare
like with like. Each seed's row comes from its `confusion` record, whose matrix
reproduces that seed's twelve-class test accuracy exactly; `sentinel report`
refuses to render it otherwise. The macro mean weights the ten commands equally,
and the per-class columns, `_silence_` and `_unknown_` included, are recall.

<!-- sentinel:report confusion begin -->
| Model | Command clips | Command-only accuracy | Macro mean, ten commands | yes | no | up | down | left | right | on | off | stop | go | _unknown_ | _silence_ | Seed | Commit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DS-CNN | 4074 | 0.9453 / 0.9497 / 0.9541 | 0.9450 / 0.9494 / 0.9539 | 0.9785 / 0.9737 / 0.9785 | 0.9778 / 0.9605 / 0.9728 | 0.9388 / 0.9482 / 0.9600 | 0.8966 / 0.9360 / 0.9261 | 0.9830 / 0.9757 / 0.9636 | 0.9394 / 0.9470 / 0.9495 | 0.9217 / 0.9293 / 0.9571 | 0.9229 / 0.9303 / 0.9279 | 0.9757 / 0.9805 / 0.9878 | 0.9154 / 0.9129 / 0.9154 | 0.8698 / 0.8455 / 0.8300 | 1.0000 / 1.0000 / 1.0000 | 0 / 1 / 2 | a0ca610 |
| DS-CNN [music0.25] | 4074 | 0.9455 / 0.9482 / 0.9489 | 0.9452 / 0.9480 / 0.9486 | 0.9690 / 0.9833 / 0.9833 | 0.9704 / 0.9679 / 0.9753 | 0.9482 / 0.9341 / 0.9624 | 0.8966 / 0.9261 / 0.8818 | 0.9782 / 0.9757 / 0.9757 | 0.9571 / 0.9369 / 0.9495 | 0.9268 / 0.9318 / 0.9343 | 0.9179 / 0.9229 / 0.9154 | 0.9830 / 0.9805 / 0.9805 | 0.9055 / 0.9204 / 0.9279 | 0.8146 / 0.8300 / 0.8300 | 1.0000 / 1.0000 / 1.0000 | 0 / 1 / 2 | a0ca610 |
<!-- sentinel:report confusion end -->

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
| DS-CNN | 0 / 1 / 2 | 0.000002 / 0.000007 | 11 | opset 17, tolerance 0.001, checkpoint checkpoints\best_seed0.pt / opset 17, tolerance 0.001, checkpoint checkpoints\best_seed1.pt / opset 17, tolerance 0.001, checkpoint checkpoints\best_seed2.pt | 7bcb8af / 81d9462 | export-parity_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json / export-parity_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / export-parity_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261024.json |
| DS-CNN [music0.25] | 0 / 1 / 2 | 0.000005 / 0.000004 | 11 | opset 17, tolerance 0.001, checkpoint checkpoints\best_seed0-music0.25.pt / opset 17, tolerance 0.001, checkpoint checkpoints\best_seed1-music0.25.pt / opset 17, tolerance 0.001, checkpoint checkpoints\best_seed2-music0.25.pt | 2abc2dd | export-parity-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / export-parity-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / export-parity-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
<!-- sentinel:report export_parity end -->

### Per-window replay latency

Measured per window in offline replay of synthetic audio (`replay.replay_waveform`):
feature extraction, the runtime and the trigger's decision, never `model.forward` in
isolation. This is not microphone-to-detection latency. No audio device, block
buffering or queueing is in it, and that has not been measured.

Records from commit `5a64174` on time features, runtime and trigger, with the window
slice outside the timer. Records from earlier commits had the slice, a view of the
recording, inside it. Each row's record names its commit.

<!-- sentinel:report latency begin -->
| Runtime | Device | Threads | Runtime version | p50 (ms) | p95 (ms) | p99 (ms) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PyTorch | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD | 16 | 2.14.0+cpu | 1.68 | 2.14 | 2.50 | latency-pytorch_pytorch-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json |
| ONNX Runtime | AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD | 16 | 1.30.0 | 0.57 | 0.79 | 0.96 | latency-onnx_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261005.json |
<!-- sentinel:report latency end -->

<!-- sentinel:report latency_budget begin -->
The hop is 0.1 s — a 100 ms budget per window — so divide a runtime's p99 above by it to read the real-time margin; a millisecond figure alone does not say whether the system keeps up.
<!-- sentinel:report latency_budget end -->

Each row is a single run, not an average over repeats. This repo holds accuracy
reproduction to a bit-for-bit standard (see below); latency has no equivalent
multi-run record yet, so two decimal places here is a formatting choice, not a
claim that a rerun reproduces those digits.

GPU is not assumed faster. At a batch of one with a model this small, kernel launch
overhead and host-to-device copies routinely exceed the compute; ONNX Runtime on
CPU beating CUDA is a normal outcome here.

### False activations on continuous non-command audio

Measured on MUSAN (OpenSLR `SLR17`), one record per subset. Speech, music and noise are
reported separately and never pooled: their rates say different things about the
trigger. Every threshold in `eval.threshold_sweep` comes from the same inference
pass: the posteriors are computed once and replayed through the trigger at each one.

<!-- sentinel:report scored_note begin -->
**Rates are per hour of scored audio, not per hour of recording.** The trigger cannot fire until its smoothing buffer is full, which is the first 1.4 s of every file, so that time is left out of the denominator (`streaming.scored_seconds`). Dividing by total recording time would give a lower rate than the trigger has. Both durations are in the source table below. A count of zero is reported as an upper bound, never as a rate of zero.
<!-- sentinel:report scored_note end -->

**The speech subset contains the command words.** By the corpus paper's figures
about five sixths of it is running English: government hearings, and the English
half of its LibriVox audiobooks. The rest is LibriVox in eleven other languages (see
`DATASET.md`). A firing there may be the model correctly hearing "on" or "go" in a
sentence that was not addressed to it. That still counts, because a system that acts
on it has activated falsely, but it is a different failure from mistaking a cough
for a command. "Fired as" breaks each count down by the label that fired, so the
table shows which of the two it is.

<!-- sentinel:report vocals_note begin -->
**Music is also split by whether a track has vocals.** MUSAN annotates each music track `Y` or `N` for vocals; 15 of its 660 tracks carry no annotation and form a third group, so `music-vocals`, `music-instrumental` and `music-unannotated` add up to `music`, word by word. Compare per-word counts across groups as rates, against each row's own scored hours: the groups are not the same size. The groups also differ in genre mix, which the split does not control for; see the correction below.
<!-- sentinel:report vocals_note end -->

<!-- sentinel:report breakdown_note begin -->
**For seed 0, `on` sits high across all of the music, and it splits by genre, not by vocals.**
On instrumental tracks the mean posterior for `on` is 0.194 over every window, fired or not. The median track sits at 0.174 and the middle half at 0.114 to 0.245. `on` is the most probable class in 26.4% of all windows. On the speech subset the mean is 0.021 and the share is 1.4%. The firings at 0.85 are the upper tail of a distribution that sits high across the whole subset, not isolated spikes on a few tracks: 156 of the 419 instrumental tracks fire `on` at least once, and it takes 26 of them to account for half the firings.

At 0.85, instrumental western art music fires `on` 56.4 times per scored hour against 4.4 on instrumental hip-hop. Western art music *with* vocals fires more still, at 105.0.

**Correction.** An earlier version of this section read the gap between instrumental tracks (30.3 per scored hour) and vocal tracks (19.8) as evidence that `on` is a decision boundary something in the music crosses, separate from words being sung. It also claimed the vocals split ruled out an artifact of how the tracks were grouped. Both readings were wrong. Within western art music the direction reverses: vocal tracks fire more than instrumental ones (105.0 against 56.4). The pooled gap comes from the groups' genre mix. Western art music is 10.84 of the instrumental group's 27.40 scored hours, but only 0.86 of the vocal group's 14.07. `yes` and `right` do fire more on vocal tracks, which is consistent with sung words being heard, but that says nothing about `on`. These records do not say what in western art music raises the `on` posterior.

**The breakdown and genre tables are seed 0 only, and `on` is seed 0's failure, not the architecture's.** Seeds 1 and 2 fail on `go` and `down` instead, and `on` is not among their two most frequent words: see "Fired as" in the held-out table and the per-subset table further down. Music fires every seed; which word it fires as changes with the seed. Neither table has been derived for seeds 1 and 2.

The breakdown below is derived from seed 0's per-recording detail file by `sentinel breakdown`, which writes a record of its own.
<!-- sentinel:report breakdown_note end -->

Genres are MUSAN's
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

<!-- sentinel:report heldout_note begin -->
**Held-out music.** Training on MUSAN music as `_unknown_` would turn the music rate into a rate on audio the model has heard. So the music is split by artist before any training uses it. The split is in `manifests/musan-music-split.json`, written by `sentinel data musan-split` under a hash rule in `src/sentinel_kws/data/music_split.py`. It is stratified on western art music and never reads a firing rate. Its own rows are re-checked in CI. No artist is on both sides, two spellings of one artist are merged, and the 15 tracks without an artist are on neither side. The rows below are summed by `sentinel heldout` from a music run's detail file, over the held-out tracks alone. A model trained on the other side is judged on these rows only, against the same tracks under the baseline.
<!-- sentinel:report heldout_note end -->

<!-- sentinel:report false_activation_heldout begin -->
| Subset @ threshold | Tracks | Scored audio (h) | Count | Rate (per scored h) | 95% interval | Fired as | on | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| music-heldout @ 0.5 | 172 | 12.34 | 8794 / 7070 / 9548 | 712.69 / 572.97 / 773.79 | [697.79, 727.58] / [559.61, 586.32] / [758.27, 789.31] | on 4081, down 1703, no 1242, go 925, off 234, stop 205, up 159, yes 142, right 77, left 26 / down 2042, go 1806, on 1288, no 1001, stop 341, right 149, yes 140, up 114, left 110, off 79 / down 2723, go 2342, on 1970, no 1601, off 258, up 208, right 156, stop 125, yes 123, left 42 | 4081 / 1288 / 1970 | 0 / 1 / 2 |
| music-heldout @ 0.5 [music0.25] | 172 | 12.34 | 292 / 351 / 257 | 23.66 / 28.45 / 20.83 | [20.95, 26.38] / [25.47, 31.42] / [18.28, 23.37] | on 117, down 68, no 26, yes 18, go 16, up 15, off 12, stop 8, left 6, right 6 / down 81, on 75, no 51, go 46, stop 23, up 20, yes 18, off 16, left 13, right 8 / on 59, no 47, down 31, up 28, yes 28, go 26, right 20, stop 9, off 8, left 1 | 117 / 75 / 59 | 0 / 1 / 2 |
| music-heldout @ 0.6 | 172 | 12.34 | 4972 / 3748 / 5382 | 402.94 / 303.75 / 436.17 | [391.74, 414.14] / [294.02, 313.47] / [424.52, 447.82] | on 2415, down 890, no 662, go 541, off 129, stop 113, up 88, yes 76, right 49, left 9 / go 1141, down 931, on 671, no 506, stop 195, right 91, yes 70, left 55, up 49, off 39 / down 1538, go 1528, on 1011, no 801, off 161, up 112, right 93, yes 63, stop 56, left 19 | 2415 / 671 / 1011 | 0 / 1 / 2 |
| music-heldout @ 0.6 [music0.25] | 172 | 12.34 | 132 / 166 / 125 | 10.70 / 13.45 / 10.13 | [8.87, 12.52] / [11.41, 15.50] / [8.35, 11.91] | on 46, down 35, no 14, yes 10, off 7, up 7, go 6, right 4, stop 2, left 1 / down 49, on 32, no 26, go 20, up 14, stop 9, yes 6, right 4, left 3, off 3 / on 28, no 21, up 17, down 16, yes 14, right 9, go 8, stop 7, off 4, left 1 | 46 / 32 / 28 | 0 / 1 / 2 |
| music-heldout @ 0.7 | 172 | 12.34 | 2497 / 1857 / 2763 | 202.36 / 150.50 / 223.92 | [194.43, 210.30] / [143.65, 157.34] / [215.57, 232.27] | on 1302, down 385, no 308, go 281, off 63, stop 57, up 43, yes 35, right 19, left 4 / go 664, down 401, on 300, no 229, stop 103, right 51, yes 34, up 31, left 28, off 16 / go 946, down 766, on 430, no 368, off 94, up 51, right 47, stop 27, yes 23, left 11 | 1302 / 300 / 430 | 0 / 1 / 2 |
| music-heldout @ 0.7 [music0.25] | 172 | 12.34 | 49 / 71 / 64 | 3.97 / 5.75 / 5.19 | [2.86, 5.08] / [4.42, 7.09] / [3.92, 6.46] | on 15, down 14, no 5, off 5, up 3, go 2, right 2, yes 2, stop 1 / down 18, no 15, go 11, up 9, on 7, stop 6, off 2, left 1, right 1, yes 1 / on 13, up 13, down 10, no 9, yes 6, off 4, go 3, right 3, stop 3 | 15 / 7 / 13 | 0 / 1 / 2 |
| music-heldout @ 0.8 | 172 | 12.34 | 1049 / 763 / 1215 | 85.01 / 61.84 / 98.47 | [79.87, 90.16] / [57.45, 66.22] / [92.93, 104.00] | on 575, down 153, no 125, go 109, off 30, stop 23, up 12, yes 12, right 7, left 3 / go 307, down 176, on 99, no 78, stop 38, right 20, up 14, left 13, yes 12, off 6 / go 493, down 321, on 148, no 131, off 47, up 24, right 22, stop 11, yes 11, left 7 | 575 / 99 / 148 | 0 / 1 / 2 |
| music-heldout @ 0.8 [music0.25] | 172 | 12.34 | 19 / 27 / 27 | 1.54 / 2.19 / 2.19 | [0.85, 2.23] / [1.36, 3.01] / [1.36, 3.01] | on 7, down 6, no 2, up 2, go 1, off 1 / down 8, no 7, up 5, go 3, on 2, off 1, right 1 / up 7, no 5, down 4, off 3, on 3, yes 3, right 1, stop 1 | 7 / 2 / 3 | 0 / 1 / 2 |
| music-heldout @ 0.85 | 172 | 12.34 | 567 / 446 / 707 | 45.95 / 36.14 / 57.30 | [42.17, 49.73] / [32.79, 39.50] / [53.07, 61.52] | on 335, down 77, no 62, go 49, off 16, stop 13, up 8, right 3, yes 3, left 1 / go 182, down 113, on 48, no 43, stop 26, right 11, up 9, yes 7, left 5, off 2 / go 321, down 176, no 68, on 64, off 34, up 15, right 12, yes 8, stop 7, left 2 | 335 / 48 / 64 | 0 / 1 / 2 |
| music-heldout @ 0.85 [music0.25] | 172 | 12.34 | 8 / 12 / 15 | 0.65 / 0.97 / 1.22 | [0.20, 1.10] / [0.42, 1.52] / [0.60, 1.83] | on 5, down 2, go 1 / down 4, no 3, up 2, go 1, off 1, on 1 / up 4, no 3, down 2, on 2, yes 2, off 1, right 1 | 5 / 1 / 2 | 0 / 1 / 2 |
| music-heldout @ 0.9 | 172 | 12.34 | 276 / 207 / 352 | 22.37 / 16.78 / 28.53 | [19.73, 25.01] / [14.49, 19.06] / [25.55, 31.51] | on 166, down 36, no 33, go 21, stop 10, up 6, off 4 / go 87, down 58, on 21, stop 15, no 13, up 5, right 4, yes 2, left 1, off 1 / go 186, down 78, no 28, on 22, off 19, up 8, right 6, stop 4, yes 1 | 166 / 21 / 22 | 0 / 1 / 2 |
| music-heldout @ 0.9 [music0.25] | 172 | 12.34 | 2 / 4 / 3 | 0.16 / 0.32 / 0.24 | [0.00, 0.39] / [0.01, 0.64] / [0.00, 0.52] | down 1, on 1 / down 1, go 1, no 1, up 1 / no 1, right 1, up 1 | 1 / 0 / 0 | 0 / 1 / 2 |
| music-heldout @ 0.95 | 172 | 12.34 | 74 / 75 / 122 | 6.00 / 6.08 / 9.89 | [4.63, 7.36] / [4.70, 7.45] / [8.13, 11.64] | on 44, down 10, no 8, go 7, stop 3, up 2 / go 40, down 23, on 4, no 3, stop 2, up 2, yes 1 / go 74, down 21, no 9, off 6, on 5, right 3, up 3, stop 1 | 44 / 4 / 5 | 0 / 1 / 2 |
| music-heldout @ 0.95 [music0.25] | 172 | 12.34 | 1 / 1 / 1 | 0.08 / 0.08 / 0.08 | [0.00, 0.24] / [0.00, 0.24] / [0.00, 0.24] | down 1 / up 1 / no 1 | 0 / 0 / 0 | 0 / 1 / 2 |
| music-heldout @ 0.99 | 172 | 12.34 | 1 / 4 / 12 | 0.08 / 0.32 / 0.97 | [0.00, 0.24] / [0.01, 0.64] / [0.42, 1.52] | down 1 / go 3, down 1 / go 10, down 1, up 1 | 0 / 0 / 0 | 0 / 1 / 2 |
| music-heldout @ 0.99 [music0.25] | 172 | 12.34 | 0 / 1 / 0 | 0.00 / 0.08 / 0.00 | [0.00, 0.24] / [0.00, 0.24] / [0.00, 0.24] | none / up 1 / none | 0 / 0 / 0 | 0 / 1 / 2 |
<!-- sentinel:report false_activation_heldout end -->

**The pass is deterministic.** The 2026-10-14 records below (commit `679c0df`)
reproduce two independent earlier passes exactly: equal counts, per-word counts and
durations at every threshold, on the same archive, ONNX Runtime version, thread
count and CPU. Speech, music and noise match both the 2026-10-08 pass (commit
`ec57ae3`) and the 2026-10-10 pass (commit `7bfc219`), three runs on three dates.
The three music groups were first measured on 2026-10-10 and match that pass, two
runs on two dates. The earlier records are in `results/superseded/`, kept as the
other side of that comparison and cited for nothing else.

**What a threshold costs is in the detection table, not this one.** A threshold near
the top almost never fires and would look perfect here. The other half is how often the
trigger fires on a command at each threshold. A lone one-second clip never fills the
five-window smoothing buffer, so isolated test clips would score no detections at
any threshold. `sentinel detection` therefore lays every test-split command clip
end to end in one stream instead. Between clips go gaps of the test split's own
background noise, at the level `_silence_` is trained at. The stream runs through
the same windowing and trigger as the MUSAN runs.

<!-- sentinel:report detection_lengths begin -->
Two lengths come from the stream settings, not from a typed constant. A detection belongs to a clip if it falls within `clip + window + (smoothing − 1) × hop` of the clip's start, 2.4 s at the shipped settings: past that point the clip can no longer reach the trigger. Each gap is that influence plus the cooldown, also 2.4 s, so one clip's cooldown ends exactly when the next clip starts and cannot mask it.
<!-- sentinel:report detection_lengths end -->

A clip
scores a hit if its own word fires within that window. It scores a substitution if
only another command fires, and a miss if nothing does. The cooldown ignores which
word fired, so a wrong word can suppress the right one, and that counts as the
daemon would count it. Gap firings are a rate on low-level test noise, not a
false-activation figure.

<!-- sentinel:report detection begin -->
| Split @ threshold | Clips | Hits | Hit rate | 95% interval | Substitutions | Misses | Gap firings | Gap scored (h) | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test @ 0.5 | 4074 | 3646 / 3672 / 3689 | 0.8949 / 0.9013 / 0.9055 | [0.8852, 0.9040] / [0.8918, 0.9101] / [0.8961, 0.9141] | 63 / 59 / 45 | 365 / 343 / 340 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.5 [music0.25] | 4074 | 3612 / 3647 / 3679 | 0.8866 / 0.8952 / 0.9030 | [0.8765, 0.8960] / [0.8854, 0.9042] / [0.8936, 0.9118] | 53 / 67 / 59 | 409 / 360 / 336 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.6 | 4074 | 3490 / 3509 / 3535 | 0.8567 / 0.8613 / 0.8677 | [0.8456, 0.8671] / [0.8504, 0.8716] / [0.8569, 0.8778] | 36 / 30 / 25 | 548 / 535 / 514 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.6 [music0.25] | 4074 | 3423 / 3498 / 3499 | 0.8402 / 0.8586 / 0.8589 | [0.8286, 0.8511] / [0.8476, 0.8690] / [0.8478, 0.8692] | 30 / 37 / 29 | 621 / 539 / 546 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.7 | 4074 | 3254 / 3285 / 3257 | 0.7987 / 0.8063 / 0.7995 | [0.7861, 0.8108] / [0.7939, 0.8182] / [0.7869, 0.8115] | 21 / 18 / 11 | 799 / 771 / 806 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.7 [music0.25] | 4074 | 3152 / 3221 / 3250 | 0.7737 / 0.7906 / 0.7977 | [0.7606, 0.7863] / [0.7779, 0.8028] / [0.7851, 0.8098] | 17 / 18 / 14 | 905 / 835 / 810 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.8 | 4074 | 2849 / 2877 / 2823 | 0.6993 / 0.7062 / 0.6929 | [0.6850, 0.7132] / [0.6920, 0.7200] / [0.6786, 0.7069] | 9 / 5 / 3 | 1216 / 1192 / 1248 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.8 [music0.25] | 4074 | 2698 / 2768 / 2818 | 0.6622 / 0.6794 / 0.6917 | [0.6476, 0.6766] / [0.6649, 0.6936] / [0.6773, 0.7057] | 7 / 3 / 10 | 1369 / 1303 / 1246 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.85 | 4074 | 2530 / 2562 / 2453 | 0.6210 / 0.6289 / 0.6021 | [0.6060, 0.6358] / [0.6139, 0.6436] / [0.5870, 0.6170] | 4 / 3 / 2 | 1540 / 1509 / 1619 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.85 [music0.25] | 4074 | 2368 / 2415 / 2534 | 0.5812 / 0.5928 / 0.6220 | [0.5660, 0.5963] / [0.5776, 0.6078] / [0.6070, 0.6368] | 5 / 1 / 5 | 1701 / 1658 / 1535 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.9 | 4074 | 2052 / 2042 / 1932 | 0.5037 / 0.5012 / 0.4742 | [0.4883, 0.5190] / [0.4859, 0.5166] / [0.4589, 0.4896] | 2 / 0 / 1 | 2020 / 2032 / 2141 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.9 [music0.25] | 4074 | 1844 / 1930 / 2036 | 0.4526 / 0.4737 / 0.4998 | [0.4374, 0.4679] / [0.4584, 0.4891] / [0.4844, 0.5151] | 3 / 1 / 1 | 2227 / 2143 / 2037 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.95 | 4074 | 1261 / 1197 / 1092 | 0.3095 / 0.2938 / 0.2680 | [0.2955, 0.3239] / [0.2800, 0.3080] / [0.2547, 0.2819] | 0 / 0 / 0 | 2813 / 2877 / 2982 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.95 [music0.25] | 4074 | 1072 / 1055 / 1258 | 0.2631 / 0.2590 / 0.3088 | [0.2498, 0.2769] / [0.2457, 0.2726] / [0.2948, 0.3231] | 1 / 1 / 0 | 3001 / 3018 / 2816 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.99 | 4074 | 146 / 85 / 97 | 0.0358 / 0.0209 / 0.0238 | [0.0306, 0.0420] / [0.0169, 0.0257] / [0.0196, 0.0290] | 0 / 0 / 0 | 3928 / 3989 / 3977 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
| test @ 0.99 [music0.25] | 4074 | 137 / 88 / 155 | 0.0336 / 0.0216 / 0.0380 | [0.0285, 0.0396] / [0.0176, 0.0265] / [0.0326, 0.0444] | 0 / 0 / 0 | 3937 / 3986 / 3919 | 0 / 0 / 0 | 1.13 | 0 / 1 / 2 |
<!-- sentinel:report detection end -->

<!-- sentinel:report detection_note begin -->
At 0.85 the trigger hits 0.6021–0.6289 of 4074 test commands. The same 4074 clips, classified one at a time, are 0.9453–0.9541 correct ([command-only accuracy](#classification-accuracy-12-class-speaker-disjoint-test-split)). The worst seed's isolated error is under half the best seed's streaming miss rate, so the trigger policy, not the classifier, is where most detections are lost.
<!-- sentinel:report detection_note end -->

<!-- sentinel:report false_activation begin -->
| Subset @ threshold | Scored audio (h) | Count | Rate (per scored h) | 95% interval | Fired as |
| --- | --- | --- | --- | --- | --- |
| speech @ 0.5 | 60.29 | 14054 / 19174 / 17804 | 233.11 / 318.03 / 295.31 | [229.26, 236.96] / [313.53, 322.54] / [290.97, 299.65] | right 3328, yes 1650, left 1605, on 1600, stop 1469, up 1248, no 1198, go 832, down 714, off 410 / right 5050, left 3943, stop 2467, yes 2423, on 1631, up 994, down 985, no 826, go 594, off 261 / right 4175, stop 2995, left 1923, on 1864, yes 1560, up 1355, go 1190, no 1189, down 1129, off 424 |
| speech @ 0.5 [music0.25] | 60.29 | 13644 / 15819 / 12476 | 226.31 / 262.39 / 206.94 | [222.51, 230.11] / [258.30, 266.47] / [203.30, 210.57] | right 5281, left 2323, go 1092, no 1019, on 990, up 792, stop 770, yes 655, down 484, off 238 / left 3522, right 2962, stop 2443, yes 1392, on 1153, up 1118, no 1116, go 980, down 813, off 320 / right 2719, left 2314, yes 1460, stop 1197, on 1133, no 1080, up 935, go 668, down 602, off 368 |
| speech @ 0.6 | 60.29 | 8610 / 12140 / 11082 | 142.81 / 201.36 / 183.81 | [139.79, 145.83] / [197.78, 204.94] / [180.39, 187.24] | right 2131, yes 1008, on 996, left 941, stop 893, up 762, no 761, go 469, down 399, off 250 / right 3283, left 2474, stop 1633, yes 1533, on 1033, up 613, down 553, no 520, go 352, off 146 / right 2696, stop 1948, left 1167, on 1108, yes 1006, up 840, no 729, go 698, down 645, off 245 |
| speech @ 0.6 [music0.25] | 60.29 | 8334 / 9733 / 7700 | 138.23 / 161.44 / 127.72 | [135.27, 141.20] / [158.23, 164.65] / [124.86, 130.57] | right 3369, left 1422, go 663, no 660, on 577, stop 441, up 441, yes 374, down 262, off 125 / left 2195, right 1806, stop 1605, yes 853, no 725, up 677, on 648, go 580, down 460, off 184 / right 1767, left 1405, yes 916, stop 716, on 713, no 697, up 566, go 391, down 321, off 208 |
| speech @ 0.7 | 60.29 | 4905 / 7224 / 6492 | 81.36 / 119.82 / 107.68 | [79.08, 83.63] / [117.06, 122.59] / [105.06, 110.30] | right 1280, yes 583, on 519, left 503, stop 491, no 470, up 446, go 265, down 205, off 143 / right 2031, left 1457, stop 988, yes 961, on 564, up 361, no 290, down 289, go 197, off 86 / right 1651, stop 1247, left 630, on 612, yes 575, up 521, no 415, go 375, down 328, off 138 |
| speech @ 0.7 [music0.25] | 60.29 | 4782 / 5685 / 4519 | 79.32 / 94.30 / 74.96 | [77.07, 81.57] / [91.84, 96.75] / [72.77, 77.14] | right 1988, left 801, no 390, go 376, on 305, stop 250, up 245, yes 208, down 149, off 70 / left 1288, right 1036, stop 984, yes 486, no 451, up 401, on 364, go 330, down 251, off 94 / right 1136, left 835, yes 528, no 432, stop 391, on 388, up 306, go 217, down 164, off 122 |
| speech @ 0.8 | 60.29 | 2497 / 3796 / 3294 | 41.42 / 62.96 / 54.64 | [39.79, 43.04] / [60.96, 64.97] / [52.77, 56.50] | right 694, yes 298, stop 260, no 248, up 241, left 237, on 216, go 148, down 91, off 64 / right 1125, left 745, stop 561, yes 518, on 242, up 187, no 169, down 116, go 94, off 39 / right 888, stop 717, left 303, yes 272, up 271, on 264, no 210, go 163, down 148, off 58 |
| speech @ 0.8 [music0.25] | 60.29 | 2477 / 2917 / 2258 | 41.09 / 48.38 / 37.45 | [39.47, 42.70] / [46.63, 50.14] / [35.91, 39.00] | right 1061, left 442, no 215, go 205, up 131, on 124, stop 107, yes 93, down 63, off 36 / left 618, stop 582, right 531, yes 253, no 249, up 204, go 181, on 152, down 108, off 39 / right 616, left 415, yes 271, no 222, stop 191, on 161, up 157, go 96, off 69, down 60 |
| speech @ 0.85 | 60.29 | 1607 / 2466 / 2158 | 26.65 / 40.90 / 35.79 | [25.35, 27.96] / [39.29, 42.52] / [34.28, 37.30] | right 477, yes 201, stop 173, up 164, no 162, left 141, on 117, go 83, down 45, off 44 / right 770, left 476, stop 387, yes 341, on 128, up 124, no 97, down 66, go 51, off 26 / right 581, stop 499, left 196, up 180, yes 175, on 147, no 141, go 105, down 95, off 39 |
| speech @ 0.85 [music0.25] | 60.29 | 1606 / 1888 / 1459 | 26.64 / 31.32 / 24.20 | [25.34, 27.94] / [29.90, 32.73] / [22.96, 25.44] | right 707, left 279, no 151, go 136, up 88, on 68, stop 66, yes 57, down 36, off 18 / left 397, stop 385, right 352, no 172, yes 169, up 136, go 109, on 85, down 61, off 22 / right 407, left 269, yes 166, no 136, stop 118, up 116, on 106, go 57, off 47, down 37 |
| speech @ 0.9 | 60.29 | 909 / 1388 / 1206 | 15.08 / 23.02 / 20.00 | [14.10, 16.06] / [21.81, 24.23] / [18.87, 21.13] | right 286, yes 120, stop 102, up 93, no 87, left 78, on 51, go 48, down 22, off 22 / right 431, left 259, stop 241, yes 190, up 74, on 59, no 56, down 35, go 25, off 18 / right 350, stop 294, up 114, yes 101, left 96, no 76, go 54, on 52, down 46, off 23 |
| speech @ 0.9 [music0.25] | 60.29 | 850 / 989 / 831 | 14.10 / 16.40 / 13.78 | [13.15, 15.05] / [15.38, 17.43] / [12.85, 14.72] | right 404, left 155, no 75, go 55, up 46, on 34, stop 29, yes 26, down 18, off 8 / left 208, stop 193, right 191, no 97, yes 95, up 71, go 53, down 36, on 33, off 12 / right 245, left 158, yes 93, no 78, up 69, stop 65, on 43, go 32, off 27, down 21 |
| speech @ 0.95 | 60.29 | 363 / 566 / 458 | 6.02 / 9.39 / 7.60 | [5.40, 6.64] / [8.61, 10.16] / [6.90, 8.29] | right 123, up 45, yes 42, stop 41, no 37, left 34, go 16, on 11, off 8, down 6 / right 196, stop 101, left 92, yes 74, up 42, no 17, down 15, on 12, go 9, off 8 / right 157, stop 111, up 55, yes 33, left 32, no 20, go 18, down 15, on 13, off 4 |
| speech @ 0.95 [music0.25] | 60.29 | 328 / 388 / 323 | 5.44 / 6.44 / 5.36 | [4.85, 6.03] / [5.80, 7.08] / [4.77, 5.94] | right 161, left 70, no 26, up 19, go 17, stop 12, down 9, yes 6, off 4, on 4 / left 82, right 78, stop 78, yes 40, up 39, no 37, go 14, down 8, on 7, off 5 / right 107, left 58, yes 36, up 34, no 29, stop 18, on 14, off 12, go 9, down 6 |
| speech @ 0.99 | 60.29 | 42 / 77 / 45 | 0.70 / 1.28 / 0.75 | [0.49, 0.91] / [0.99, 1.56] / [0.53, 0.96] | right 16, up 10, no 4, yes 3, go 2, left 2, stop 2, down 1, off 1, on 1 / right 31, up 16, stop 11, left 8, yes 8, no 2, down 1 / right 19, up 15, stop 8, go 1, no 1, off 1 |
| speech @ 0.99 [music0.25] | 60.29 | 31 / 41 / 40 | 0.51 / 0.68 / 0.66 | [0.33, 0.70] / [0.47, 0.89] / [0.46, 0.87] | right 17, up 5, left 4, go 2, no 2, down 1 / up 16, left 6, right 6, stop 6, no 2, yes 2, down 1, go 1, off 1 / up 14, right 12, left 6, go 2, no 2, down 1, off 1, stop 1, yes 1 |
| music @ 0.5 | 42.37 | 31222 / 24156 / 35568 | 736.94 / 570.16 / 839.52 | [728.77, 745.12] / [562.97, 577.35] / [830.80, 848.25] | on 14958, down 5892, no 3560, go 3308, off 1088, stop 880, up 624, yes 460, right 353, left 99 / down 6263, go 6146, on 5339, no 2655, stop 1031, right 678, up 604, yes 531, off 477, left 432 / down 10061, go 9553, on 6619, no 5593, up 1013, off 913, right 636, stop 624, yes 354, left 202 |
| music @ 0.5 [music0.25] | 42.37 | 1001 / 1274 / 970 | 23.63 / 30.07 / 22.90 | [22.16, 25.09] / [28.42, 31.72] / [21.45, 24.34] | on 248, down 211, go 116, no 93, right 81, up 60, stop 50, off 49, left 48, yes 45 / on 238, down 227, go 190, no 156, stop 125, up 124, off 75, right 58, left 45, yes 36 / on 164, go 142, up 126, no 125, down 112, right 89, yes 75, stop 63, left 37, off 37 |
| music @ 0.6 | 42.37 | 18200 / 12810 / 20805 | 429.58 / 302.36 / 491.07 | [423.34, 435.82] / [297.12, 307.59] / [484.39, 497.74] | on 9055, down 3282, go 1978, no 1963, off 550, stop 492, up 361, yes 252, right 220, left 47 / go 3736, down 2923, on 2818, no 1288, stop 592, right 414, up 333, yes 284, off 212, left 210 / go 6397, down 5804, on 3367, no 3046, up 626, off 514, right 406, stop 364, yes 173, left 108 |
| music @ 0.6 [music0.25] | 42.37 | 484 / 647 / 489 | 11.42 / 15.27 / 11.54 | [10.41, 12.44] / [14.09, 16.45] / [10.52, 12.57] | down 111, on 91, go 57, right 52, no 44, up 36, stop 26, left 23, off 22, yes 22 / down 127, on 106, go 92, up 83, no 76, stop 70, off 32, right 30, left 19, yes 12 / go 70, up 70, on 67, down 61, no 60, right 47, stop 40, yes 40, off 18, left 16 |
| music @ 0.7 | 42.37 | 9509 / 6344 / 11320 | 224.44 / 149.74 / 267.19 | [219.93, 228.96] / [146.05, 153.42] / [262.27, 272.11] | on 4849, down 1706, go 1059, no 951, stop 261, off 236, up 200, yes 119, right 111, left 17 / go 2079, on 1305, down 1279, no 579, stop 323, right 246, up 203, yes 139, left 98, off 93 / go 4082, down 3084, no 1481, on 1478, up 354, off 269, right 242, stop 203, yes 75, left 52 |
| music @ 0.7 [music0.25] | 42.37 | 226 / 321 / 253 | 5.33 / 7.58 / 5.97 | [4.64, 6.03] / [6.75, 8.41] / [5.24, 6.71] | down 57, right 35, on 28, go 26, up 22, stop 19, no 15, off 12, left 9, yes 3 / down 65, up 59, go 48, no 40, stop 40, on 28, right 18, off 11, left 8, yes 4 / up 42, go 38, down 34, on 30, right 30, no 26, stop 23, yes 16, off 8, left 6 |
| music @ 0.8 | 42.37 | 4132 / 2572 / 5206 | 97.53 / 60.71 / 122.88 | [94.56, 100.50] / [58.36, 63.05] / [119.54, 126.22] | on 2068, down 772, go 490, no 368, stop 138, up 104, off 92, right 51, yes 43, left 6 / go 927, down 518, on 424, no 206, stop 149, right 110, up 105, yes 51, left 46, off 36 / go 2214, down 1352, no 589, on 493, up 177, right 121, off 109, stop 98, yes 32, left 21 |
| music @ 0.8 [music0.25] | 42.37 | 89 / 156 / 119 | 2.10 / 3.68 / 2.81 | [1.66, 2.54] / [3.10, 4.26] / [2.30, 3.31] | down 27, up 14, right 12, go 11, on 9, stop 7, no 5, off 3, left 1 / up 35, down 32, stop 25, go 24, no 18, right 8, on 6, off 5, left 3 / up 22, go 20, down 18, stop 13, right 12, yes 10, no 9, on 9, left 3, off 3 |
| music @ 0.85 | 42.37 | 2299 / 1487 / 3156 | 54.26 / 35.10 / 74.49 | [52.05, 56.48] / [33.31, 36.88] / [71.89, 77.09] | on 1132, down 444, go 280, no 195, stop 87, up 66, off 43, right 30, yes 20, left 2 / go 568, down 319, on 193, no 103, stop 95, up 73, right 63, yes 33, left 23, off 17 / go 1478, down 802, no 291, on 231, up 120, off 76, right 75, stop 53, yes 21, left 9 |
| music @ 0.85 [music0.25] | 42.37 | 53 / 94 / 75 | 1.25 / 2.22 / 1.77 | [0.91, 1.59] / [1.77, 2.67] / [1.37, 2.17] | down 15, right 10, up 8, go 6, stop 6, on 5, off 2, no 1 / up 26, stop 20, down 14, go 10, no 8, right 6, on 5, off 3, left 2 / up 15, go 12, down 11, stop 10, right 9, no 6, yes 6, on 4, left 1, off 1 |
| music @ 0.9 | 42.37 | 1108 / 736 / 1600 | 26.15 / 17.37 / 37.77 | [24.61, 27.69] / [16.12, 18.63] / [35.91, 39.62] | on 505, down 222, go 159, no 81, stop 52, up 44, right 19, off 17, yes 9 / go 286, down 174, on 77, stop 56, up 39, right 37, no 34, yes 14, left 11, off 8 / go 834, down 375, no 123, on 75, up 72, right 44, off 38, stop 28, yes 8, left 3 |
| music @ 0.9 [music0.25] | 42.37 | 29 / 50 / 33 | 0.68 / 1.18 / 0.78 | [0.44, 0.93] / [0.85, 1.51] / [0.51, 1.04] | down 10, right 6, up 6, go 5, on 1, stop 1 / stop 16, up 15, down 7, go 6, off 2, right 2, left 1, no 1 / up 10, stop 8, go 5, down 4, right 2, left 1, no 1, on 1, yes 1 |
| music @ 0.95 | 42.37 | 319 / 247 / 548 | 7.53 / 5.83 / 12.93 | [6.70, 8.36] / [5.10, 6.56] / [11.85, 14.02] | on 104, down 81, go 65, stop 21, up 20, no 19, right 6, yes 2, off 1 / go 103, down 64, up 23, stop 20, on 12, right 10, yes 7, no 6, left 2 / go 315, down 118, up 44, no 20, right 16, off 13, on 10, stop 10, yes 2 |
| music @ 0.95 [music0.25] | 42.37 | 10 / 33 / 19 | 0.24 / 0.78 / 0.45 | [0.09, 0.38] / [0.51, 1.04] / [0.25, 0.65] | down 4, go 2, right 2, up 2 / stop 13, up 13, down 3, go 3, off 1 / up 8, stop 5, down 2, go 2, left 1, no 1 |
| music @ 0.99 | 42.37 | 23 / 32 / 55 | 0.54 / 0.76 / 1.30 | [0.32, 0.76] / [0.49, 1.02] / [0.96, 1.64] | down 8, go 6, stop 4, up 4, on 1 / down 9, up 8, go 6, stop 4, yes 4, right 1 / go 24, up 20, down 10, stop 1 |
| music @ 0.99 [music0.25] | 42.37 | 0 / 7 / 3 | 0.00 / 0.17 / 0.07 | [0.00, 0.07] / [0.04, 0.29] / [0.00, 0.15] | none / stop 4, up 3 / up 2, down 1 |
| music-vocals @ 0.5 | 14.07 | 9236 / 7608 / 9820 | 656.51 / 540.79 / 698.02 | [643.12, 669.90] / [528.64, 552.94] / [684.21, 711.83] | on 3286, down 2275, no 1329, go 629, stop 473, yes 409, off 339, right 318, up 131, left 47 / down 2242, on 1253, go 1172, no 814, right 587, stop 587, yes 458, left 297, up 117, off 81 / down 3336, on 2294, no 1416, go 1152, right 529, stop 295, yes 281, off 251, up 142, left 124 |
| music-vocals @ 0.5 [music0.25] | 14.07 | 511 / 563 / 463 | 36.32 / 40.02 / 32.91 | [33.17, 39.47] / [36.71, 43.32] / [29.91, 35.91] | down 141, on 101, right 59, no 48, left 39, yes 31, go 30, off 24, stop 22, up 16 / down 149, go 79, no 67, stop 55, right 54, on 48, left 31, off 27, up 27, yes 26 / right 74, on 68, yes 68, down 55, no 54, go 48, stop 35, up 25, left 24, off 12 |
| music-vocals @ 0.6 | 14.07 | 5424 / 4140 / 5637 | 385.55 / 294.28 / 400.69 | [375.29, 395.81] / [285.31, 303.24] / [390.23, 411.15] | on 1965, down 1301, no 776, go 400, stop 268, yes 230, right 202, off 186, up 70, left 26 / down 1176, go 707, on 677, no 400, right 362, stop 338, yes 248, left 153, up 52, off 27 / down 1909, on 1271, no 810, go 684, right 340, stop 174, off 152, yes 150, up 79, left 68 |
| music-vocals @ 0.6 [music0.25] | 14.07 | 274 / 278 / 253 | 19.48 / 19.76 / 17.98 | [17.17, 21.78] / [17.44, 22.08] / [15.77, 20.20] | down 73, on 52, right 37, no 26, left 21, yes 17, go 16, off 13, stop 10, up 9 / down 88, go 39, no 34, right 29, stop 24, on 17, left 15, up 12, off 10, yes 10 / right 43, on 37, yes 36, down 33, go 31, no 28, stop 20, up 12, left 10, off 3 |
| music-vocals @ 0.7 | 14.07 | 2858 / 2205 / 2964 | 203.15 / 156.73 / 210.69 | [195.70, 210.60] / [150.19, 163.28] / [203.10, 218.27] | on 1040, down 685, no 406, go 234, stop 151, yes 111, right 105, off 77, up 37, left 12 / down 613, go 431, on 326, right 212, no 187, stop 183, yes 132, left 81, up 32, off 8 / down 1047, on 602, no 407, go 392, right 197, stop 99, off 76, yes 72, up 39, left 33 |
| music-vocals @ 0.7 [music0.25] | 14.07 | 123 / 132 / 128 | 8.74 / 9.38 / 9.10 | [7.20, 10.29] / [7.78, 10.98] / [7.52, 10.67] | down 34, right 24, on 20, go 9, no 9, left 7, off 7, stop 7, up 3, yes 3 / down 39, go 26, no 18, right 17, stop 11, up 7, left 6, on 3, yes 3, off 2 / right 27, go 21, on 17, down 15, yes 15, no 13, stop 9, left 5, up 5, off 1 |
| music-vocals @ 0.8 | 14.07 | 1276 / 998 / 1283 | 90.70 / 70.94 / 91.20 | [85.72, 95.68] / [66.54, 75.34] / [86.21, 96.19] | on 458, down 308, no 168, go 125, stop 71, right 47, yes 40, off 38, up 16, left 5 / down 286, go 240, on 118, right 98, stop 78, no 73, yes 48, left 42, up 14, off 1 / down 464, on 220, go 183, no 173, right 99, stop 47, off 40, yes 30, up 14, left 13 |
| music-vocals @ 0.8 [music0.25] | 14.07 | 44 / 58 / 60 | 3.13 / 4.12 / 4.26 | [2.20, 4.05] / [3.06, 5.18] / [3.19, 5.34] | down 13, on 8, right 8, go 7, no 4, stop 2, off 1, up 1 / down 17, go 13, no 11, right 7, stop 5, left 3, up 2 / go 14, right 12, yes 9, down 7, no 6, left 3, on 3, stop 3, up 2, off 1 |
| music-vocals @ 0.85 | 14.07 | 754 / 624 / 736 | 53.60 / 44.35 / 52.32 | [49.77, 57.42] / [40.87, 47.83] / [48.54, 56.10] | on 278, down 180, no 99, go 87, stop 41, right 26, yes 19, off 17, up 5, left 2 / down 186, go 172, on 59, right 56, stop 51, no 35, yes 31, left 23, up 10, off 1 / down 275, on 121, go 106, no 83, right 62, off 31, stop 27, yes 20, up 6, left 5 |
| music-vocals @ 0.85 [music0.25] | 14.07 | 23 / 30 / 36 | 1.63 / 2.13 / 2.56 | [0.97, 2.30] / [1.37, 2.90] / [1.72, 3.39] | down 6, right 6, go 4, on 4, stop 2, no 1 / no 7, down 6, go 6, right 5, stop 3, left 2, up 1 / right 9, go 7, yes 6, no 5, down 3, on 2, left 1, off 1, stop 1, up 1 |
| music-vocals @ 0.9 | 14.07 | 386 / 336 / 336 | 27.44 / 23.88 / 23.88 | [24.70, 30.17] / [21.33, 26.44] / [21.33, 26.44] | on 154, down 84, go 49, no 40, stop 25, right 15, yes 9, off 7, up 3 / down 105, go 98, right 32, stop 30, on 29, no 14, yes 14, left 11, up 3 / down 115, go 60, on 48, right 35, no 31, off 18, stop 16, yes 8, up 4, left 1 |
| music-vocals @ 0.9 [music0.25] | 14.07 | 12 / 11 / 11 | 0.85 / 0.78 / 0.78 | [0.37, 1.34] / [0.32, 1.24] / [0.32, 1.24] | down 4, go 3, right 3, on 1, stop 1 / go 4, right 2, stop 2, down 1, left 1, no 1 / go 3, right 2, down 1, left 1, no 1, on 1, stop 1, yes 1 |
| music-vocals @ 0.95 | 14.07 | 112 / 127 / 96 | 7.96 / 9.03 / 6.82 | [6.49, 9.44] / [7.46, 10.60] / [5.46, 8.19] | on 37, down 28, go 27, no 7, stop 7, right 4, yes 2 / go 54, down 41, right 8, on 7, stop 7, yes 7, left 2, no 1 / down 36, go 22, right 11, stop 8, off 6, on 6, no 5, yes 2 |
| music-vocals @ 0.95 [music0.25] | 14.07 | 3 / 4 / 5 | 0.21 / 0.28 / 0.36 | [0.00, 0.45] / [0.01, 0.56] / [0.04, 0.67] | down 2, go 1 / go 2, stop 2 / down 1, go 1, left 1, no 1, stop 1 |
| music-vocals @ 0.99 | 14.07 | 5 / 13 / 5 | 0.36 / 0.92 / 0.36 | [0.04, 0.67] / [0.42, 1.43] / [0.04, 0.67] | go 4, stop 1 / go 5, yes 4, down 2, right 1, stop 1 / down 3, go 1, stop 1 |
| music-vocals @ 0.99 [music0.25] | 14.07 | 0 / 0 / 0 | 0.00 / 0.00 / 0.00 | [0.00, 0.21] / [0.00, 0.21] / [0.00, 0.21] | none / none / none |
| music-instrumental @ 0.5 | 27.40 | 21373 / 16105 / 25077 | 779.95 / 587.71 / 915.12 | [769.49, 790.40] / [578.63, 596.78] / [903.79, 926.44] | on 11473, down 3565, go 2520, no 2078, off 716, up 488, stop 404, yes 50, left 45, right 34 / go 4803, on 4034, down 3936, no 1760, up 479, stop 436, off 391, left 114, right 85, yes 67 / go 8205, down 6567, on 4215, no 4025, up 864, off 635, stop 324, right 103, yes 70, left 69 |
| music-instrumental @ 0.5 [music0.25] | 27.40 | 449 / 659 / 476 | 16.39 / 24.05 / 17.37 | [14.87, 17.90] / [22.21, 25.88] / [15.81, 18.93] | on 142, go 73, down 69, up 44, no 36, stop 24, right 21, off 19, yes 14, left 7 / on 190, up 97, no 82, go 79, down 74, stop 69, off 43, left 11, yes 10, right 4 / up 98, on 94, go 80, no 68, down 57, stop 28, off 24, right 14, yes 7, left 6 |
| music-instrumental @ 0.6 | 27.40 | 12412 / 8420 / 14757 | 452.94 / 307.26 / 538.52 | [444.97, 460.91] / [300.70, 313.83] / [529.83, 547.20] | on 6966, down 1958, go 1471, no 1103, off 348, up 289, stop 222, yes 22, right 18, left 15 / go 2916, on 2109, down 1706, no 842, up 278, stop 249, off 185, left 52, right 49, yes 34 / go 5570, down 3802, no 2149, on 2035, up 545, off 348, stop 188, right 64, left 34, yes 22 |
| music-instrumental @ 0.6 [music0.25] | 27.40 | 188 / 344 / 226 | 6.86 / 12.55 / 8.25 | [5.88, 7.84] / [11.23, 13.88] / [7.17, 9.32] | on 39, down 38, go 33, up 27, right 14, stop 14, no 13, off 5, yes 5 / on 89, up 71, stop 45, no 40, down 38, go 34, off 21, left 3, yes 2, right 1 / up 57, go 34, no 32, on 30, down 28, stop 20, off 14, right 4, yes 4, left 3 |
| music-instrumental @ 0.7 | 27.40 | 6446 / 4010 / 8143 | 235.23 / 146.33 / 297.16 | [229.49, 240.97] / [141.80, 150.86] / [290.70, 303.61] | on 3731, down 1011, go 760, no 504, up 163, off 152, stop 109, yes 8, right 6, left 2 / go 1583, on 965, down 649, no 368, up 171, stop 137, off 85, right 31, left 15, yes 6 / go 3604, down 1995, no 1035, on 845, up 314, off 185, stop 103, right 43, left 16, yes 3 |
| music-instrumental @ 0.7 [music0.25] | 27.40 | 92 / 174 / 121 | 3.36 / 6.35 / 4.42 | [2.67, 4.04] / [5.41, 7.29] / [3.63, 5.20] | down 23, up 19, go 14, right 10, stop 10, on 8, no 5, off 3 / up 52, stop 29, down 26, on 25, no 20, go 11, off 8, left 1, right 1, yes 1 / up 37, down 19, go 14, stop 14, no 13, on 13, off 7, right 3, yes 1 |
| music-instrumental @ 0.8 | 27.40 | 2754 / 1516 / 3822 | 100.50 / 55.32 / 139.47 | [96.75, 104.25] / [52.54, 58.11] / [135.05, 143.89] | on 1575, down 459, go 325, no 181, up 88, stop 66, off 52, right 4, yes 3, left 1 / go 658, on 300, down 224, no 121, up 91, stop 70, off 35, right 11, left 3, yes 3 / go 1985, down 869, no 402, on 256, up 163, off 66, stop 51, right 21, left 7, yes 2 |
| music-instrumental @ 0.8 [music0.25] | 27.40 | 43 / 90 / 59 | 1.57 / 3.28 / 2.15 | [1.10, 2.04] / [2.61, 3.96] / [1.60, 2.70] | down 14, up 13, stop 5, right 4, go 3, off 2, no 1, on 1 / up 33, stop 20, down 15, no 7, on 6, go 4, off 4, right 1 / up 20, down 11, stop 10, go 6, on 6, no 3, off 2, yes 1 |
| music-instrumental @ 0.85 | 27.40 | 1482 / 830 / 2356 | 54.08 / 30.29 / 85.98 | [51.33, 56.83] / [28.23, 32.35] / [82.50, 89.45] | on 831, down 261, go 169, no 83, up 61, stop 46, off 26, right 4, yes 1 / go 378, down 130, on 130, up 63, no 61, stop 44, off 16, right 6, yes 2 / go 1342, down 517, no 198, up 114, on 98, off 45, stop 26, right 12, left 3, yes 1 |
| music-instrumental @ 0.85 [music0.25] | 27.40 | 29 / 59 / 39 | 1.06 / 2.15 / 1.42 | [0.67, 1.44] / [1.60, 2.70] / [0.98, 1.87] | down 9, up 8, right 4, stop 4, off 2, go 1, on 1 / up 25, stop 17, down 8, on 5, off 2, no 1, right 1 / up 14, stop 9, down 8, go 5, on 2, no 1 |
| music-instrumental @ 0.9 | 27.40 | 686 / 386 / 1229 | 25.03 / 14.09 / 44.85 | [23.16, 26.91] / [12.68, 15.49] / [42.34, 47.36] | on 342, down 135, go 93, up 41, no 34, stop 27, off 10, right 4 / go 180, down 68, on 48, up 36, stop 26, no 16, off 8, right 4 / go 756, down 253, no 88, up 68, on 23, off 20, stop 12, right 8, left 1 |
| music-instrumental @ 0.9 [music0.25] | 27.40 | 16 / 36 / 22 | 0.58 / 1.31 / 0.80 | [0.30, 0.87] / [0.88, 1.74] / [0.47, 1.14] | down 6, up 6, right 3, go 1 / up 15, stop 14, down 6, off 1 / up 10, stop 7, down 3, go 2 |
| music-instrumental @ 0.95 | 27.40 | 192 / 116 / 440 | 7.01 / 4.23 / 16.06 | [6.02, 8.00] / [3.46, 5.00] / [14.56, 17.56] | on 64, down 51, go 29, up 20, stop 14, no 11, right 2, off 1 / go 46, down 23, up 23, stop 13, on 5, no 4, right 2 / go 284, down 79, up 44, no 15, off 7, right 5, on 4, stop 2 |
| music-instrumental @ 0.95 [music0.25] | 27.40 | 7 / 27 / 14 | 0.26 / 0.99 / 0.51 | [0.07, 0.44] / [0.61, 1.36] / [0.24, 0.78] | down 2, right 2, up 2, go 1 / up 13, stop 11, down 3 / up 8, stop 4, down 1, go 1 |
| music-instrumental @ 0.99 | 27.40 | 17 / 19 / 49 | 0.62 / 0.69 / 1.79 | [0.33, 0.92] / [0.38, 1.01] / [1.29, 2.29] | down 7, up 4, stop 3, go 2, on 1 / up 8, down 7, stop 3, go 1 / go 22, up 20, down 7 |
| music-instrumental @ 0.99 [music0.25] | 27.40 | 0 / 7 / 3 | 0.00 / 0.26 / 0.11 | [0.00, 0.11] / [0.07, 0.44] / [0.00, 0.23] | none / stop 4, up 3 / up 2, down 1 |
| music-unannotated @ 0.5 | 0.90 | 613 / 443 / 671 | 684.56 / 494.71 / 749.33 | [630.36, 738.75] / [448.64, 540.78] / [692.63, 806.02] | on 199, go 159, no 153, down 52, off 33, left 7, up 5, stop 3, right 1, yes 1 / go 171, down 85, no 81, on 52, left 21, stop 8, up 8, right 6, yes 6, off 5 / go 196, down 158, no 152, on 110, off 27, left 9, up 7, stop 5, right 4, yes 3 |
| music-unannotated @ 0.5 [music0.25] | 0.90 | 41 / 52 / 31 | 45.79 / 58.07 / 34.62 | [31.77, 59.80] / [42.29, 73.85] / [22.43, 46.81] | go 13, no 9, off 6, on 5, stop 4, left 2, down 1, right 1 / go 32, no 7, off 5, down 4, left 3, stop 1 / go 14, left 7, no 3, up 3, on 2, off 1, right 1 |
| music-unannotated @ 0.6 | 0.90 | 364 / 250 / 411 | 406.49 / 279.18 / 458.98 | [364.73, 448.25] / [244.58, 313.79] / [414.60, 503.35] | on 124, go 107, no 84, down 23, off 16, left 6, stop 2, up 2 / go 113, no 46, down 41, on 32, left 5, stop 5, right 3, up 3, yes 2 / go 143, down 93, no 87, on 61, off 14, left 6, right 2, stop 2, up 2, yes 1 |
| music-unannotated @ 0.6 [music0.25] | 0.90 | 22 / 25 / 10 | 24.57 / 27.92 / 11.17 | [14.30, 34.83] / [16.97, 38.86] / [4.25, 18.09] | go 8, no 5, off 4, left 2, stop 2, right 1 / go 19, no 2, down 1, left 1, off 1, stop 1 / go 5, left 3, off 1, up 1 |
| music-unannotated @ 0.7 | 0.90 | 205 / 129 / 213 | 228.93 / 144.06 / 237.86 | [197.59, 260.27] / [119.20, 168.92] / [205.92, 269.81] | on 78, go 65, no 41, down 10, off 7, left 3, stop 1 / go 65, no 24, down 17, on 14, right 3, stop 3, left 2, yes 1 / go 86, down 42, no 39, on 31, off 8, left 3, right 2, stop 1, up 1 |
| music-unannotated @ 0.7 [music0.25] | 0.90 | 11 / 15 / 4 | 12.28 / 16.75 / 4.47 | [5.02, 19.54] / [8.27, 25.23] / [0.09, 8.84] | go 3, left 2, off 2, stop 2, no 1, right 1 / go 11, no 2, left 1, off 1 / go 3, left 1 |
| music-unannotated @ 0.8 | 0.90 | 102 / 58 / 101 | 113.91 / 64.77 / 112.79 | [91.80, 136.01] / [48.10, 81.44] / [90.79, 134.79] | go 40, on 35, no 19, down 5, off 2, stop 1 / go 29, no 12, down 8, on 6, left 1, right 1, stop 1 / go 46, down 19, on 17, no 14, off 3, left 1, right 1 |
| music-unannotated @ 0.8 [music0.25] | 0.90 | 2 / 8 / 0 | 2.23 / 8.93 / 0.00 | [0.00, 5.33] / [2.74, 15.12] / [0.00, 3.35] | go 1, left 1 / go 7, off 1 / none |
| music-unannotated @ 0.85 | 0.90 | 63 / 33 / 64 | 70.35 / 36.85 / 71.47 | [52.98, 87.73] / [24.28, 49.43] / [53.96, 88.98] | go 24, on 23, no 13, down 3 / go 18, no 7, on 4, down 3, right 1 / go 30, on 12, down 10, no 10, left 1, right 1 |
| music-unannotated @ 0.85 [music0.25] | 0.90 | 1 / 5 / 0 | 1.12 / 5.58 / 0.00 | [0.00, 3.31] / [0.69, 10.48] / [0.00, 3.35] | go 1 / go 4, off 1 / none |
| music-unannotated @ 0.9 | 0.90 | 36 / 14 / 35 | 40.20 / 15.63 / 39.09 | [27.07, 53.33] / [7.44, 23.82] / [26.14, 52.03] | go 17, on 9, no 7, down 3 / go 8, no 4, down 1, right 1 / go 18, down 7, no 4, on 4, left 1, right 1 |
| music-unannotated @ 0.9 [music0.25] | 0.90 | 1 / 3 / 0 | 1.12 / 3.35 / 0.00 | [0.00, 3.31] / [0.00, 7.14] / [0.00, 3.35] | go 1 / go 2, off 1 / none |
| music-unannotated @ 0.95 | 0.90 | 15 / 4 / 12 | 16.75 / 4.47 / 13.40 | [8.27, 25.23] / [0.09, 8.84] / [5.82, 20.98] | go 9, on 3, down 2, no 1 / go 3, no 1 / go 9, down 3 |
| music-unannotated @ 0.95 [music0.25] | 0.90 | 0 / 2 / 0 | 0.00 / 2.23 / 0.00 | [0.00, 3.35] / [0.00, 5.33] / [0.00, 3.35] | none / go 1, off 1 / none |
| music-unannotated @ 0.99 | 0.90 | 1 / 0 / 1 | 1.12 / 0.00 / 1.12 | [0.00, 3.31] / [0.00, 3.35] / [0.00, 3.31] | down 1 / none / go 1 |
| music-unannotated @ 0.99 [music0.25] | 0.90 | 0 / 0 / 0 | 0.00 / 0.00 / 0.00 | [0.00, 3.35] / [0.00, 3.35] / [0.00, 3.35] | none / none / none |
| noise @ 0.5 | 5.89 | 1770 / 1372 / 2300 | 300.49 / 232.92 / 390.46 | [286.49, 314.49] / [220.60, 245.25] / [374.51, 406.42] | off 502, on 310, stop 302, up 226, go 110, no 104, yes 88, down 82, right 26, left 20 / yes 315, go 293, up 186, on 158, off 144, stop 129, down 57, no 33, left 31, right 26 / yes 513, off 360, on 330, no 299, go 271, up 270, stop 105, down 95, left 33, right 24 |
| noise @ 0.5 [music0.25] | 5.89 | 1143 / 961 / 1227 | 194.04 / 163.15 / 208.30 | [182.79, 205.29] / [152.83, 173.46] / [196.65, 219.96] | yes 436, stop 259, off 156, up 93, go 83, right 35, down 33, on 24, left 16, no 8 / yes 239, up 200, off 137, stop 135, go 99, on 61, left 38, right 37, down 9, no 6 / yes 478, stop 220, up 220, off 93, left 80, right 60, go 32, on 23, down 14, no 7 |
| noise @ 0.6 | 5.89 | 1089 / 823 / 1571 | 184.88 / 139.72 / 266.70 | [173.90, 195.86] / [130.17, 149.26] / [253.52, 279.89] | off 321, stop 192, on 181, up 161, go 75, no 50, yes 47, down 41, right 15, left 6 / go 189, yes 184, up 132, on 93, off 91, stop 59, down 27, left 18, no 15, right 15 / yes 380, off 249, on 249, no 209, go 179, up 174, down 49, stop 47, left 18, right 17 |
| noise @ 0.6 [music0.25] | 5.89 | 730 / 531 / 920 | 123.93 / 90.15 / 156.19 | [114.94, 132.92] / [82.48, 97.81] / [146.09, 166.28] | yes 281, stop 164, off 100, up 63, go 59, down 22, right 19, left 8, on 8, no 6 / up 142, yes 102, off 96, stop 70, go 56, right 28, left 23, on 10, down 2, no 2 / yes 423, up 156, stop 147, left 54, right 52, off 47, go 21, down 9, on 8, no 3 |
| noise @ 0.7 | 5.89 | 603 / 458 / 1053 | 102.37 / 77.75 / 178.76 | [94.20, 110.54] / [70.63, 84.87] / [167.97, 189.56] | off 146, stop 123, up 112, on 104, go 49, down 23, no 17, yes 17, right 10, left 2 / go 124, up 100, yes 79, off 58, on 33, stop 30, down 10, left 9, no 8, right 7 / yes 273, off 176, on 163, no 138, up 124, go 106, down 26, stop 24, left 15, right 8 |
| noise @ 0.7 [music0.25] | 5.89 | 436 / 293 / 705 | 74.02 / 49.74 / 119.69 | [67.07, 80.97] / [44.05, 55.44] / [110.85, 128.52] | yes 153, stop 102, off 62, up 45, go 43, down 12, right 12, no 5, left 1, on 1 / up 97, off 50, stop 41, go 37, yes 35, right 20, left 10, on 3 / yes 360, up 103, stop 97, left 49, right 42, off 26, go 15, down 7, on 5, no 1 |
| noise @ 0.8 | 5.89 | 268 / 247 / 556 | 45.50 / 41.93 / 94.39 | [40.05, 50.94] / [36.70, 47.16] / [86.54, 102.24] | stop 76, up 73, on 46, off 34, go 25, yes 6, down 5, left 1, no 1, right 1 / go 92, up 57, off 35, yes 18, on 17, stop 17, no 5, left 3, down 2, right 1 / yes 142, no 91, off 88, up 76, on 67, go 66, down 15, right 5, stop 5, left 1 |
| noise @ 0.8 [music0.25] | 5.89 | 242 / 159 / 545 | 41.08 / 26.99 / 92.52 | [35.91, 46.26] / [22.80, 31.19] / [84.76, 100.29] | stop 59, yes 58, off 38, go 36, up 33, down 8, right 6, no 3, on 1 / up 65, off 21, go 20, stop 18, right 16, yes 14, left 3, on 2 / yes 315, stop 72, up 58, left 45, right 31, off 14, down 5, go 3, on 2 |
| noise @ 0.85 | 5.89 | 188 / 172 / 396 | 31.92 / 29.20 / 67.23 | [27.35, 36.48] / [24.84, 33.56] / [60.61, 73.85] | up 62, stop 53, on 31, off 18, go 13, yes 5, down 4, left 1, right 1 / go 74, up 43, off 28, stop 12, on 8, no 4, yes 2, down 1 / yes 95, off 64, on 64, no 58, go 53, up 45, down 12, right 4, stop 1 |
| noise @ 0.85 [music0.25] | 5.89 | 172 / 106 / 444 | 29.20 / 18.00 / 75.38 | [24.84, 33.56] / [14.57, 21.42] / [68.37, 82.39] | stop 43, yes 39, go 27, off 26, up 25, down 6, no 3, right 3 / up 46, go 13, right 13, stop 13, off 10, yes 10, left 1 / yes 283, stop 50, left 43, up 35, right 23, down 4, off 4, go 1, on 1 |
| noise @ 0.9 | 5.89 | 115 / 115 / 261 | 19.52 / 19.52 / 44.31 | [15.96, 23.09] / [15.96, 23.09] / [38.93, 49.68] | up 43, stop 31, on 19, off 9, go 6, yes 3, down 2, left 1, right 1 / go 54, up 36, off 15, stop 7, on 2, no 1 / on 58, off 47, yes 44, go 38, up 34, no 31, down 8, right 1 |
| noise @ 0.9 [music0.25] | 5.89 | 92 / 72 / 349 | 15.62 / 12.22 / 59.25 | [12.43, 18.81] / [9.40, 15.05] / [53.03, 65.46] | go 21, up 18, off 17, yes 17, stop 13, down 4, no 2 / up 35, go 11, right 9, stop 6, yes 6, off 4, left 1 / yes 227, left 43, stop 31, up 29, right 17, down 2 |
| noise @ 0.95 | 5.89 | 60 / 72 / 90 | 10.19 / 12.22 / 15.28 | [7.61, 12.76] / [9.40, 15.05] / [12.12, 18.44] | up 31, stop 16, on 9, off 2, go 1, yes 1 / go 35, up 25, off 8, stop 3, on 1 / go 23, off 20, up 20, on 10, yes 8, no 6, down 3 |
| noise @ 0.95 [music0.25] | 5.89 | 35 / 46 / 209 | 5.94 / 7.81 / 35.48 | [3.97, 7.91] / [5.55, 10.07] / [30.67, 40.29] | go 12, up 11, off 5, yes 4, stop 3 / up 28, go 7, right 5, stop 3, off 2, yes 1 / yes 133, left 38, up 18, stop 11, right 9 |
| noise @ 0.99 | 5.89 | 19 / 14 / 14 | 3.23 / 2.38 / 2.38 | [1.78, 4.68] / [1.13, 3.62] / [1.13, 3.62] | up 13, stop 3, on 2, yes 1 / up 8, stop 3, off 2, go 1 / go 6, up 6, off 1, on 1 |
| noise @ 0.99 [music0.25] | 5.89 | 4 / 7 / 28 | 0.68 / 1.19 / 4.75 | [0.01, 1.34] / [0.31, 2.07] / [2.99, 6.51] | up 3, go 1 / up 7 / left 18, right 4, up 4, yes 2 |
<!-- sentinel:report false_activation end -->

The same counts, one column per command word. A word that never fired reads `0`:

<!-- sentinel:report false_activation_labels begin -->
| Subset @ threshold | Scored audio (h) | Count | yes | no | up | down | left | right | on | off | stop | go |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| speech @ 0.5 | 60.29 | 14054 / 19174 / 17804 | 1650 / 2423 / 1560 | 1198 / 826 / 1189 | 1248 / 994 / 1355 | 714 / 985 / 1129 | 1605 / 3943 / 1923 | 3328 / 5050 / 4175 | 1600 / 1631 / 1864 | 410 / 261 / 424 | 1469 / 2467 / 2995 | 832 / 594 / 1190 |
| speech @ 0.5 [music0.25] | 60.29 | 13644 / 15819 / 12476 | 655 / 1392 / 1460 | 1019 / 1116 / 1080 | 792 / 1118 / 935 | 484 / 813 / 602 | 2323 / 3522 / 2314 | 5281 / 2962 / 2719 | 990 / 1153 / 1133 | 238 / 320 / 368 | 770 / 2443 / 1197 | 1092 / 980 / 668 |
| speech @ 0.6 | 60.29 | 8610 / 12140 / 11082 | 1008 / 1533 / 1006 | 761 / 520 / 729 | 762 / 613 / 840 | 399 / 553 / 645 | 941 / 2474 / 1167 | 2131 / 3283 / 2696 | 996 / 1033 / 1108 | 250 / 146 / 245 | 893 / 1633 / 1948 | 469 / 352 / 698 |
| speech @ 0.6 [music0.25] | 60.29 | 8334 / 9733 / 7700 | 374 / 853 / 916 | 660 / 725 / 697 | 441 / 677 / 566 | 262 / 460 / 321 | 1422 / 2195 / 1405 | 3369 / 1806 / 1767 | 577 / 648 / 713 | 125 / 184 / 208 | 441 / 1605 / 716 | 663 / 580 / 391 |
| speech @ 0.7 | 60.29 | 4905 / 7224 / 6492 | 583 / 961 / 575 | 470 / 290 / 415 | 446 / 361 / 521 | 205 / 289 / 328 | 503 / 1457 / 630 | 1280 / 2031 / 1651 | 519 / 564 / 612 | 143 / 86 / 138 | 491 / 988 / 1247 | 265 / 197 / 375 |
| speech @ 0.7 [music0.25] | 60.29 | 4782 / 5685 / 4519 | 208 / 486 / 528 | 390 / 451 / 432 | 245 / 401 / 306 | 149 / 251 / 164 | 801 / 1288 / 835 | 1988 / 1036 / 1136 | 305 / 364 / 388 | 70 / 94 / 122 | 250 / 984 / 391 | 376 / 330 / 217 |
| speech @ 0.8 | 60.29 | 2497 / 3796 / 3294 | 298 / 518 / 272 | 248 / 169 / 210 | 241 / 187 / 271 | 91 / 116 / 148 | 237 / 745 / 303 | 694 / 1125 / 888 | 216 / 242 / 264 | 64 / 39 / 58 | 260 / 561 / 717 | 148 / 94 / 163 |
| speech @ 0.8 [music0.25] | 60.29 | 2477 / 2917 / 2258 | 93 / 253 / 271 | 215 / 249 / 222 | 131 / 204 / 157 | 63 / 108 / 60 | 442 / 618 / 415 | 1061 / 531 / 616 | 124 / 152 / 161 | 36 / 39 / 69 | 107 / 582 / 191 | 205 / 181 / 96 |
| speech @ 0.85 | 60.29 | 1607 / 2466 / 2158 | 201 / 341 / 175 | 162 / 97 / 141 | 164 / 124 / 180 | 45 / 66 / 95 | 141 / 476 / 196 | 477 / 770 / 581 | 117 / 128 / 147 | 44 / 26 / 39 | 173 / 387 / 499 | 83 / 51 / 105 |
| speech @ 0.85 [music0.25] | 60.29 | 1606 / 1888 / 1459 | 57 / 169 / 166 | 151 / 172 / 136 | 88 / 136 / 116 | 36 / 61 / 37 | 279 / 397 / 269 | 707 / 352 / 407 | 68 / 85 / 106 | 18 / 22 / 47 | 66 / 385 / 118 | 136 / 109 / 57 |
| speech @ 0.9 | 60.29 | 909 / 1388 / 1206 | 120 / 190 / 101 | 87 / 56 / 76 | 93 / 74 / 114 | 22 / 35 / 46 | 78 / 259 / 96 | 286 / 431 / 350 | 51 / 59 / 52 | 22 / 18 / 23 | 102 / 241 / 294 | 48 / 25 / 54 |
| speech @ 0.9 [music0.25] | 60.29 | 850 / 989 / 831 | 26 / 95 / 93 | 75 / 97 / 78 | 46 / 71 / 69 | 18 / 36 / 21 | 155 / 208 / 158 | 404 / 191 / 245 | 34 / 33 / 43 | 8 / 12 / 27 | 29 / 193 / 65 | 55 / 53 / 32 |
| speech @ 0.95 | 60.29 | 363 / 566 / 458 | 42 / 74 / 33 | 37 / 17 / 20 | 45 / 42 / 55 | 6 / 15 / 15 | 34 / 92 / 32 | 123 / 196 / 157 | 11 / 12 / 13 | 8 / 8 / 4 | 41 / 101 / 111 | 16 / 9 / 18 |
| speech @ 0.95 [music0.25] | 60.29 | 328 / 388 / 323 | 6 / 40 / 36 | 26 / 37 / 29 | 19 / 39 / 34 | 9 / 8 / 6 | 70 / 82 / 58 | 161 / 78 / 107 | 4 / 7 / 14 | 4 / 5 / 12 | 12 / 78 / 18 | 17 / 14 / 9 |
| speech @ 0.99 | 60.29 | 42 / 77 / 45 | 3 / 8 / 0 | 4 / 2 / 1 | 10 / 16 / 15 | 1 / 1 / 0 | 2 / 8 / 0 | 16 / 31 / 19 | 1 / 0 / 0 | 1 / 0 / 1 | 2 / 11 / 8 | 2 / 0 / 1 |
| speech @ 0.99 [music0.25] | 60.29 | 31 / 41 / 40 | 0 / 2 / 1 | 2 / 2 / 2 | 5 / 16 / 14 | 1 / 1 / 1 | 4 / 6 / 6 | 17 / 6 / 12 | 0 / 0 / 0 | 0 / 1 / 1 | 0 / 6 / 1 | 2 / 1 / 2 |
| music @ 0.5 | 42.37 | 31222 / 24156 / 35568 | 460 / 531 / 354 | 3560 / 2655 / 5593 | 624 / 604 / 1013 | 5892 / 6263 / 10061 | 99 / 432 / 202 | 353 / 678 / 636 | 14958 / 5339 / 6619 | 1088 / 477 / 913 | 880 / 1031 / 624 | 3308 / 6146 / 9553 |
| music @ 0.5 [music0.25] | 42.37 | 1001 / 1274 / 970 | 45 / 36 / 75 | 93 / 156 / 125 | 60 / 124 / 126 | 211 / 227 / 112 | 48 / 45 / 37 | 81 / 58 / 89 | 248 / 238 / 164 | 49 / 75 / 37 | 50 / 125 / 63 | 116 / 190 / 142 |
| music @ 0.6 | 42.37 | 18200 / 12810 / 20805 | 252 / 284 / 173 | 1963 / 1288 / 3046 | 361 / 333 / 626 | 3282 / 2923 / 5804 | 47 / 210 / 108 | 220 / 414 / 406 | 9055 / 2818 / 3367 | 550 / 212 / 514 | 492 / 592 / 364 | 1978 / 3736 / 6397 |
| music @ 0.6 [music0.25] | 42.37 | 484 / 647 / 489 | 22 / 12 / 40 | 44 / 76 / 60 | 36 / 83 / 70 | 111 / 127 / 61 | 23 / 19 / 16 | 52 / 30 / 47 | 91 / 106 / 67 | 22 / 32 / 18 | 26 / 70 / 40 | 57 / 92 / 70 |
| music @ 0.7 | 42.37 | 9509 / 6344 / 11320 | 119 / 139 / 75 | 951 / 579 / 1481 | 200 / 203 / 354 | 1706 / 1279 / 3084 | 17 / 98 / 52 | 111 / 246 / 242 | 4849 / 1305 / 1478 | 236 / 93 / 269 | 261 / 323 / 203 | 1059 / 2079 / 4082 |
| music @ 0.7 [music0.25] | 42.37 | 226 / 321 / 253 | 3 / 4 / 16 | 15 / 40 / 26 | 22 / 59 / 42 | 57 / 65 / 34 | 9 / 8 / 6 | 35 / 18 / 30 | 28 / 28 / 30 | 12 / 11 / 8 | 19 / 40 / 23 | 26 / 48 / 38 |
| music @ 0.8 | 42.37 | 4132 / 2572 / 5206 | 43 / 51 / 32 | 368 / 206 / 589 | 104 / 105 / 177 | 772 / 518 / 1352 | 6 / 46 / 21 | 51 / 110 / 121 | 2068 / 424 / 493 | 92 / 36 / 109 | 138 / 149 / 98 | 490 / 927 / 2214 |
| music @ 0.8 [music0.25] | 42.37 | 89 / 156 / 119 | 0 / 0 / 10 | 5 / 18 / 9 | 14 / 35 / 22 | 27 / 32 / 18 | 1 / 3 / 3 | 12 / 8 / 12 | 9 / 6 / 9 | 3 / 5 / 3 | 7 / 25 / 13 | 11 / 24 / 20 |
| music @ 0.85 | 42.37 | 2299 / 1487 / 3156 | 20 / 33 / 21 | 195 / 103 / 291 | 66 / 73 / 120 | 444 / 319 / 802 | 2 / 23 / 9 | 30 / 63 / 75 | 1132 / 193 / 231 | 43 / 17 / 76 | 87 / 95 / 53 | 280 / 568 / 1478 |
| music @ 0.85 [music0.25] | 42.37 | 53 / 94 / 75 | 0 / 0 / 6 | 1 / 8 / 6 | 8 / 26 / 15 | 15 / 14 / 11 | 0 / 2 / 1 | 10 / 6 / 9 | 5 / 5 / 4 | 2 / 3 / 1 | 6 / 20 / 10 | 6 / 10 / 12 |
| music @ 0.9 | 42.37 | 1108 / 736 / 1600 | 9 / 14 / 8 | 81 / 34 / 123 | 44 / 39 / 72 | 222 / 174 / 375 | 0 / 11 / 3 | 19 / 37 / 44 | 505 / 77 / 75 | 17 / 8 / 38 | 52 / 56 / 28 | 159 / 286 / 834 |
| music @ 0.9 [music0.25] | 42.37 | 29 / 50 / 33 | 0 / 0 / 1 | 0 / 1 / 1 | 6 / 15 / 10 | 10 / 7 / 4 | 0 / 1 / 1 | 6 / 2 / 2 | 1 / 0 / 1 | 0 / 2 / 0 | 1 / 16 / 8 | 5 / 6 / 5 |
| music @ 0.95 | 42.37 | 319 / 247 / 548 | 2 / 7 / 2 | 19 / 6 / 20 | 20 / 23 / 44 | 81 / 64 / 118 | 0 / 2 / 0 | 6 / 10 / 16 | 104 / 12 / 10 | 1 / 0 / 13 | 21 / 20 / 10 | 65 / 103 / 315 |
| music @ 0.95 [music0.25] | 42.37 | 10 / 33 / 19 | 0 / 0 / 0 | 0 / 0 / 1 | 2 / 13 / 8 | 4 / 3 / 2 | 0 / 0 / 1 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 13 / 5 | 2 / 3 / 2 |
| music @ 0.99 | 42.37 | 23 / 32 / 55 | 0 / 4 / 0 | 0 / 0 / 0 | 4 / 8 / 20 | 8 / 9 / 10 | 0 / 0 / 0 | 0 / 1 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 4 / 4 / 1 | 6 / 6 / 24 |
| music @ 0.99 [music0.25] | 42.37 | 0 / 7 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 3 / 2 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 4 / 0 | 0 / 0 / 0 |
| music-vocals @ 0.5 | 14.07 | 9236 / 7608 / 9820 | 409 / 458 / 281 | 1329 / 814 / 1416 | 131 / 117 / 142 | 2275 / 2242 / 3336 | 47 / 297 / 124 | 318 / 587 / 529 | 3286 / 1253 / 2294 | 339 / 81 / 251 | 473 / 587 / 295 | 629 / 1172 / 1152 |
| music-vocals @ 0.5 [music0.25] | 14.07 | 511 / 563 / 463 | 31 / 26 / 68 | 48 / 67 / 54 | 16 / 27 / 25 | 141 / 149 / 55 | 39 / 31 / 24 | 59 / 54 / 74 | 101 / 48 / 68 | 24 / 27 / 12 | 22 / 55 / 35 | 30 / 79 / 48 |
| music-vocals @ 0.6 | 14.07 | 5424 / 4140 / 5637 | 230 / 248 / 150 | 776 / 400 / 810 | 70 / 52 / 79 | 1301 / 1176 / 1909 | 26 / 153 / 68 | 202 / 362 / 340 | 1965 / 677 / 1271 | 186 / 27 / 152 | 268 / 338 / 174 | 400 / 707 / 684 |
| music-vocals @ 0.6 [music0.25] | 14.07 | 274 / 278 / 253 | 17 / 10 / 36 | 26 / 34 / 28 | 9 / 12 / 12 | 73 / 88 / 33 | 21 / 15 / 10 | 37 / 29 / 43 | 52 / 17 / 37 | 13 / 10 / 3 | 10 / 24 / 20 | 16 / 39 / 31 |
| music-vocals @ 0.7 | 14.07 | 2858 / 2205 / 2964 | 111 / 132 / 72 | 406 / 187 / 407 | 37 / 32 / 39 | 685 / 613 / 1047 | 12 / 81 / 33 | 105 / 212 / 197 | 1040 / 326 / 602 | 77 / 8 / 76 | 151 / 183 / 99 | 234 / 431 / 392 |
| music-vocals @ 0.7 [music0.25] | 14.07 | 123 / 132 / 128 | 3 / 3 / 15 | 9 / 18 / 13 | 3 / 7 / 5 | 34 / 39 / 15 | 7 / 6 / 5 | 24 / 17 / 27 | 20 / 3 / 17 | 7 / 2 / 1 | 7 / 11 / 9 | 9 / 26 / 21 |
| music-vocals @ 0.8 | 14.07 | 1276 / 998 / 1283 | 40 / 48 / 30 | 168 / 73 / 173 | 16 / 14 / 14 | 308 / 286 / 464 | 5 / 42 / 13 | 47 / 98 / 99 | 458 / 118 / 220 | 38 / 1 / 40 | 71 / 78 / 47 | 125 / 240 / 183 |
| music-vocals @ 0.8 [music0.25] | 14.07 | 44 / 58 / 60 | 0 / 0 / 9 | 4 / 11 / 6 | 1 / 2 / 2 | 13 / 17 / 7 | 0 / 3 / 3 | 8 / 7 / 12 | 8 / 0 / 3 | 1 / 0 / 1 | 2 / 5 / 3 | 7 / 13 / 14 |
| music-vocals @ 0.85 | 14.07 | 754 / 624 / 736 | 19 / 31 / 20 | 99 / 35 / 83 | 5 / 10 / 6 | 180 / 186 / 275 | 2 / 23 / 5 | 26 / 56 / 62 | 278 / 59 / 121 | 17 / 1 / 31 | 41 / 51 / 27 | 87 / 172 / 106 |
| music-vocals @ 0.85 [music0.25] | 14.07 | 23 / 30 / 36 | 0 / 0 / 6 | 1 / 7 / 5 | 0 / 1 / 1 | 6 / 6 / 3 | 0 / 2 / 1 | 6 / 5 / 9 | 4 / 0 / 2 | 0 / 0 / 1 | 2 / 3 / 1 | 4 / 6 / 7 |
| music-vocals @ 0.9 | 14.07 | 386 / 336 / 336 | 9 / 14 / 8 | 40 / 14 / 31 | 3 / 3 / 4 | 84 / 105 / 115 | 0 / 11 / 1 | 15 / 32 / 35 | 154 / 29 / 48 | 7 / 0 / 18 | 25 / 30 / 16 | 49 / 98 / 60 |
| music-vocals @ 0.9 [music0.25] | 14.07 | 12 / 11 / 11 | 0 / 0 / 1 | 0 / 1 / 1 | 0 / 0 / 0 | 4 / 1 / 1 | 0 / 1 / 1 | 3 / 2 / 2 | 1 / 0 / 1 | 0 / 0 / 0 | 1 / 2 / 1 | 3 / 4 / 3 |
| music-vocals @ 0.95 | 14.07 | 112 / 127 / 96 | 2 / 7 / 2 | 7 / 1 / 5 | 0 / 0 / 0 | 28 / 41 / 36 | 0 / 2 / 0 | 4 / 8 / 11 | 37 / 7 / 6 | 0 / 0 / 6 | 7 / 7 / 8 | 27 / 54 / 22 |
| music-vocals @ 0.95 [music0.25] | 14.07 | 3 / 4 / 5 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 1 | 1 / 2 / 1 |
| music-vocals @ 0.99 | 14.07 | 5 / 13 / 5 | 0 / 4 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 3 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 1 / 1 | 4 / 5 / 1 |
| music-vocals @ 0.99 [music0.25] | 14.07 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| music-instrumental @ 0.5 | 27.40 | 21373 / 16105 / 25077 | 50 / 67 / 70 | 2078 / 1760 / 4025 | 488 / 479 / 864 | 3565 / 3936 / 6567 | 45 / 114 / 69 | 34 / 85 / 103 | 11473 / 4034 / 4215 | 716 / 391 / 635 | 404 / 436 / 324 | 2520 / 4803 / 8205 |
| music-instrumental @ 0.5 [music0.25] | 27.40 | 449 / 659 / 476 | 14 / 10 / 7 | 36 / 82 / 68 | 44 / 97 / 98 | 69 / 74 / 57 | 7 / 11 / 6 | 21 / 4 / 14 | 142 / 190 / 94 | 19 / 43 / 24 | 24 / 69 / 28 | 73 / 79 / 80 |
| music-instrumental @ 0.6 | 27.40 | 12412 / 8420 / 14757 | 22 / 34 / 22 | 1103 / 842 / 2149 | 289 / 278 / 545 | 1958 / 1706 / 3802 | 15 / 52 / 34 | 18 / 49 / 64 | 6966 / 2109 / 2035 | 348 / 185 / 348 | 222 / 249 / 188 | 1471 / 2916 / 5570 |
| music-instrumental @ 0.6 [music0.25] | 27.40 | 188 / 344 / 226 | 5 / 2 / 4 | 13 / 40 / 32 | 27 / 71 / 57 | 38 / 38 / 28 | 0 / 3 / 3 | 14 / 1 / 4 | 39 / 89 / 30 | 5 / 21 / 14 | 14 / 45 / 20 | 33 / 34 / 34 |
| music-instrumental @ 0.7 | 27.40 | 6446 / 4010 / 8143 | 8 / 6 / 3 | 504 / 368 / 1035 | 163 / 171 / 314 | 1011 / 649 / 1995 | 2 / 15 / 16 | 6 / 31 / 43 | 3731 / 965 / 845 | 152 / 85 / 185 | 109 / 137 / 103 | 760 / 1583 / 3604 |
| music-instrumental @ 0.7 [music0.25] | 27.40 | 92 / 174 / 121 | 0 / 1 / 1 | 5 / 20 / 13 | 19 / 52 / 37 | 23 / 26 / 19 | 0 / 1 / 0 | 10 / 1 / 3 | 8 / 25 / 13 | 3 / 8 / 7 | 10 / 29 / 14 | 14 / 11 / 14 |
| music-instrumental @ 0.8 | 27.40 | 2754 / 1516 / 3822 | 3 / 3 / 2 | 181 / 121 / 402 | 88 / 91 / 163 | 459 / 224 / 869 | 1 / 3 / 7 | 4 / 11 / 21 | 1575 / 300 / 256 | 52 / 35 / 66 | 66 / 70 / 51 | 325 / 658 / 1985 |
| music-instrumental @ 0.8 [music0.25] | 27.40 | 43 / 90 / 59 | 0 / 0 / 1 | 1 / 7 / 3 | 13 / 33 / 20 | 14 / 15 / 11 | 0 / 0 / 0 | 4 / 1 / 0 | 1 / 6 / 6 | 2 / 4 / 2 | 5 / 20 / 10 | 3 / 4 / 6 |
| music-instrumental @ 0.85 | 27.40 | 1482 / 830 / 2356 | 1 / 2 / 1 | 83 / 61 / 198 | 61 / 63 / 114 | 261 / 130 / 517 | 0 / 0 / 3 | 4 / 6 / 12 | 831 / 130 / 98 | 26 / 16 / 45 | 46 / 44 / 26 | 169 / 378 / 1342 |
| music-instrumental @ 0.85 [music0.25] | 27.40 | 29 / 59 / 39 | 0 / 0 / 0 | 0 / 1 / 1 | 8 / 25 / 14 | 9 / 8 / 8 | 0 / 0 / 0 | 4 / 1 / 0 | 1 / 5 / 2 | 2 / 2 / 0 | 4 / 17 / 9 | 1 / 0 / 5 |
| music-instrumental @ 0.9 | 27.40 | 686 / 386 / 1229 | 0 / 0 / 0 | 34 / 16 / 88 | 41 / 36 / 68 | 135 / 68 / 253 | 0 / 0 / 1 | 4 / 4 / 8 | 342 / 48 / 23 | 10 / 8 / 20 | 27 / 26 / 12 | 93 / 180 / 756 |
| music-instrumental @ 0.9 [music0.25] | 27.40 | 16 / 36 / 22 | 0 / 0 / 0 | 0 / 0 / 0 | 6 / 15 / 10 | 6 / 6 / 3 | 0 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 14 / 7 | 1 / 0 / 2 |
| music-instrumental @ 0.95 | 27.40 | 192 / 116 / 440 | 0 / 0 / 0 | 11 / 4 / 15 | 20 / 23 / 44 | 51 / 23 / 79 | 0 / 0 / 0 | 2 / 2 / 5 | 64 / 5 / 4 | 1 / 0 / 7 | 14 / 13 / 2 | 29 / 46 / 284 |
| music-instrumental @ 0.95 [music0.25] | 27.40 | 7 / 27 / 14 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 13 / 8 | 2 / 3 / 1 | 0 / 0 / 0 | 2 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 11 / 4 | 1 / 0 / 1 |
| music-instrumental @ 0.99 | 27.40 | 17 / 19 / 49 | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 8 / 20 | 7 / 7 / 7 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 3 / 3 / 0 | 2 / 1 / 22 |
| music-instrumental @ 0.99 [music0.25] | 27.40 | 0 / 7 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 3 / 2 | 0 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 4 / 0 | 0 / 0 / 0 |
| music-unannotated @ 0.5 | 0.90 | 613 / 443 / 671 | 1 / 6 / 3 | 153 / 81 / 152 | 5 / 8 / 7 | 52 / 85 / 158 | 7 / 21 / 9 | 1 / 6 / 4 | 199 / 52 / 110 | 33 / 5 / 27 | 3 / 8 / 5 | 159 / 171 / 196 |
| music-unannotated @ 0.5 [music0.25] | 0.90 | 41 / 52 / 31 | 0 / 0 / 0 | 9 / 7 / 3 | 0 / 0 / 3 | 1 / 4 / 0 | 2 / 3 / 7 | 1 / 0 / 1 | 5 / 0 / 2 | 6 / 5 / 1 | 4 / 1 / 0 | 13 / 32 / 14 |
| music-unannotated @ 0.6 | 0.90 | 364 / 250 / 411 | 0 / 2 / 1 | 84 / 46 / 87 | 2 / 3 / 2 | 23 / 41 / 93 | 6 / 5 / 6 | 0 / 3 / 2 | 124 / 32 / 61 | 16 / 0 / 14 | 2 / 5 / 2 | 107 / 113 / 143 |
| music-unannotated @ 0.6 [music0.25] | 0.90 | 22 / 25 / 10 | 0 / 0 / 0 | 5 / 2 / 0 | 0 / 0 / 1 | 0 / 1 / 0 | 2 / 1 / 3 | 1 / 0 / 0 | 0 / 0 / 0 | 4 / 1 / 1 | 2 / 1 / 0 | 8 / 19 / 5 |
| music-unannotated @ 0.7 | 0.90 | 205 / 129 / 213 | 0 / 1 / 0 | 41 / 24 / 39 | 0 / 0 / 1 | 10 / 17 / 42 | 3 / 2 / 3 | 0 / 3 / 2 | 78 / 14 / 31 | 7 / 0 / 8 | 1 / 3 / 1 | 65 / 65 / 86 |
| music-unannotated @ 0.7 [music0.25] | 0.90 | 11 / 15 / 4 | 0 / 0 / 0 | 1 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 1 / 1 | 1 / 0 / 0 | 0 / 0 / 0 | 2 / 1 / 0 | 2 / 0 / 0 | 3 / 11 / 3 |
| music-unannotated @ 0.8 | 0.90 | 102 / 58 / 101 | 0 / 0 / 0 | 19 / 12 / 14 | 0 / 0 / 0 | 5 / 8 / 19 | 0 / 1 / 1 | 0 / 1 / 1 | 35 / 6 / 17 | 2 / 0 / 3 | 1 / 1 / 0 | 40 / 29 / 46 |
| music-unannotated @ 0.8 [music0.25] | 0.90 | 2 / 8 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 1 / 7 / 0 |
| music-unannotated @ 0.85 | 0.90 | 63 / 33 / 64 | 0 / 0 / 0 | 13 / 7 / 10 | 0 / 0 / 0 | 3 / 3 / 10 | 0 / 0 / 1 | 0 / 1 / 1 | 23 / 4 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 24 / 18 / 30 |
| music-unannotated @ 0.85 [music0.25] | 0.90 | 1 / 5 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 1 / 4 / 0 |
| music-unannotated @ 0.9 | 0.90 | 36 / 14 / 35 | 0 / 0 / 0 | 7 / 4 / 4 | 0 / 0 / 0 | 3 / 1 / 7 | 0 / 0 / 1 | 0 / 1 / 1 | 9 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 17 / 8 / 18 |
| music-unannotated @ 0.9 [music0.25] | 0.90 | 1 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 1 / 2 / 0 |
| music-unannotated @ 0.95 | 0.90 | 15 / 4 / 12 | 0 / 0 / 0 | 1 / 1 / 0 | 0 / 0 / 0 | 2 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 9 / 3 / 9 |
| music-unannotated @ 0.95 [music0.25] | 0.90 | 0 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| music-unannotated @ 0.99 | 0.90 | 1 / 0 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 |
| music-unannotated @ 0.99 [music0.25] | 0.90 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| noise @ 0.5 | 5.89 | 1770 / 1372 / 2300 | 88 / 315 / 513 | 104 / 33 / 299 | 226 / 186 / 270 | 82 / 57 / 95 | 20 / 31 / 33 | 26 / 26 / 24 | 310 / 158 / 330 | 502 / 144 / 360 | 302 / 129 / 105 | 110 / 293 / 271 |
| noise @ 0.5 [music0.25] | 5.89 | 1143 / 961 / 1227 | 436 / 239 / 478 | 8 / 6 / 7 | 93 / 200 / 220 | 33 / 9 / 14 | 16 / 38 / 80 | 35 / 37 / 60 | 24 / 61 / 23 | 156 / 137 / 93 | 259 / 135 / 220 | 83 / 99 / 32 |
| noise @ 0.6 | 5.89 | 1089 / 823 / 1571 | 47 / 184 / 380 | 50 / 15 / 209 | 161 / 132 / 174 | 41 / 27 / 49 | 6 / 18 / 18 | 15 / 15 / 17 | 181 / 93 / 249 | 321 / 91 / 249 | 192 / 59 / 47 | 75 / 189 / 179 |
| noise @ 0.6 [music0.25] | 5.89 | 730 / 531 / 920 | 281 / 102 / 423 | 6 / 2 / 3 | 63 / 142 / 156 | 22 / 2 / 9 | 8 / 23 / 54 | 19 / 28 / 52 | 8 / 10 / 8 | 100 / 96 / 47 | 164 / 70 / 147 | 59 / 56 / 21 |
| noise @ 0.7 | 5.89 | 603 / 458 / 1053 | 17 / 79 / 273 | 17 / 8 / 138 | 112 / 100 / 124 | 23 / 10 / 26 | 2 / 9 / 15 | 10 / 7 / 8 | 104 / 33 / 163 | 146 / 58 / 176 | 123 / 30 / 24 | 49 / 124 / 106 |
| noise @ 0.7 [music0.25] | 5.89 | 436 / 293 / 705 | 153 / 35 / 360 | 5 / 0 / 1 | 45 / 97 / 103 | 12 / 0 / 7 | 1 / 10 / 49 | 12 / 20 / 42 | 1 / 3 / 5 | 62 / 50 / 26 | 102 / 41 / 97 | 43 / 37 / 15 |
| noise @ 0.8 | 5.89 | 268 / 247 / 556 | 6 / 18 / 142 | 1 / 5 / 91 | 73 / 57 / 76 | 5 / 2 / 15 | 1 / 3 / 1 | 1 / 1 / 5 | 46 / 17 / 67 | 34 / 35 / 88 | 76 / 17 / 5 | 25 / 92 / 66 |
| noise @ 0.8 [music0.25] | 5.89 | 242 / 159 / 545 | 58 / 14 / 315 | 3 / 0 / 0 | 33 / 65 / 58 | 8 / 0 / 5 | 0 / 3 / 45 | 6 / 16 / 31 | 1 / 2 / 2 | 38 / 21 / 14 | 59 / 18 / 72 | 36 / 20 / 3 |
| noise @ 0.85 | 5.89 | 188 / 172 / 396 | 5 / 2 / 95 | 0 / 4 / 58 | 62 / 43 / 45 | 4 / 1 / 12 | 1 / 0 / 0 | 1 / 0 / 4 | 31 / 8 / 64 | 18 / 28 / 64 | 53 / 12 / 1 | 13 / 74 / 53 |
| noise @ 0.85 [music0.25] | 5.89 | 172 / 106 / 444 | 39 / 10 / 283 | 3 / 0 / 0 | 25 / 46 / 35 | 6 / 0 / 4 | 0 / 1 / 43 | 3 / 13 / 23 | 0 / 0 / 1 | 26 / 10 / 4 | 43 / 13 / 50 | 27 / 13 / 1 |
| noise @ 0.9 | 5.89 | 115 / 115 / 261 | 3 / 0 / 44 | 0 / 1 / 31 | 43 / 36 / 34 | 2 / 0 / 8 | 1 / 0 / 0 | 1 / 0 / 1 | 19 / 2 / 58 | 9 / 15 / 47 | 31 / 7 / 0 | 6 / 54 / 38 |
| noise @ 0.9 [music0.25] | 5.89 | 92 / 72 / 349 | 17 / 6 / 227 | 2 / 0 / 0 | 18 / 35 / 29 | 4 / 0 / 2 | 0 / 1 / 43 | 0 / 9 / 17 | 0 / 0 / 0 | 17 / 4 / 0 | 13 / 6 / 31 | 21 / 11 / 0 |
| noise @ 0.95 | 5.89 | 60 / 72 / 90 | 1 / 0 / 8 | 0 / 0 / 6 | 31 / 25 / 20 | 0 / 0 / 3 | 0 / 0 / 0 | 0 / 0 / 0 | 9 / 1 / 10 | 2 / 8 / 20 | 16 / 3 / 0 | 1 / 35 / 23 |
| noise @ 0.95 [music0.25] | 5.89 | 35 / 46 / 209 | 4 / 1 / 133 | 0 / 0 / 0 | 11 / 28 / 18 | 0 / 0 / 0 | 0 / 0 / 38 | 0 / 5 / 9 | 0 / 0 / 0 | 5 / 2 / 0 | 3 / 3 / 11 | 12 / 7 / 0 |
| noise @ 0.99 | 5.89 | 19 / 14 / 14 | 1 / 0 / 0 | 0 / 0 / 0 | 13 / 8 / 6 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 2 / 1 | 3 / 3 / 0 | 0 / 1 / 6 |
| noise @ 0.99 [music0.25] | 5.89 | 4 / 7 / 28 | 0 / 0 / 2 | 0 / 0 / 0 | 3 / 7 / 4 | 0 / 0 / 0 | 0 / 0 / 18 | 0 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 |
<!-- sentinel:report false_activation_labels end -->

Where each subset's rows came from:

<!-- sentinel:report false_activation_source begin -->
| Subset | Corpus | Version | Files | Audio (h) | Scored audio (h) | Configured threshold | Archive MD5 (publisher) | Archive SHA-256 (local) | Runtime | Runtime version | Threads | Commit | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| speech | MUSAN | openslr-17 | 426 | 60.45 | 60.29 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-speech_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-speech_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-speech_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| speech [music0.25] | MUSAN | openslr-17 | 426 | 60.45 | 60.29 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-speech-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-speech-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-speech-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music | MUSAN | openslr-17 | 660 | 42.61 | 42.37 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-music_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-music_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-music_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music [music0.25] | MUSAN | openslr-17 | 660 | 42.61 | 42.37 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-music-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-music-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-music-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-vocals | MUSAN | openslr-17 | 226 | 14.15 | 14.07 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-music-vocals_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-music-vocals_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-music-vocals_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-vocals [music0.25] | MUSAN | openslr-17 | 226 | 14.15 | 14.07 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-music-vocals-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-music-vocals-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-music-vocals-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-instrumental | MUSAN | openslr-17 | 419 | 27.56 | 27.40 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-music-instrumental_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-music-instrumental_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-music-instrumental_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-instrumental [music0.25] | MUSAN | openslr-17 | 419 | 27.56 | 27.40 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-music-instrumental-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-music-instrumental-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-music-instrumental-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-unannotated | MUSAN | openslr-17 | 15 | 0.90 | 0.90 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-music-unannotated_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-music-unannotated_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-music-unannotated_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| music-unannotated [music0.25] | MUSAN | openslr-17 | 15 | 0.90 | 0.90 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-music-unannotated-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-music-unannotated-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-music-unannotated-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| noise | MUSAN | openslr-17 | 930 | 6.23 | 5.89 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 679c0df / 81d9462 | false-activation-musan-noise_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261014.json / false-activation-musan-noise_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261024.json / false-activation-musan-noise_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
| noise [music0.25] | MUSAN | openslr-17 | 930 | 6.23 | 5.89 | 0.85 | 0c472d4fc0c5141eca47ad1ffeb2a7df | 86d1061c7e15b5c9e906777685c519701df51bfde3001e1070dcc9ffac955ee1 | onnxruntime-cpu | 1.30.0 | 16 | 2abc2dd | false-activation-musan-noise-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261025.json / false-activation-musan-noise-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed1_20261025.json / false-activation-musan-noise-music0-25_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed2_20261025.json |
<!-- sentinel:report false_activation_source end -->

### Music as `_unknown_`: pass/fail, fixed before retraining

<!-- sentinel:report intervention_intro begin -->
The intervention adds the training side of `manifests/musan-music-split.json` to `_unknown_`, at a fixed 0.25 of that class, and retrains seeds 0, 1 and 2. These criteria were committed before any training code for it existed. Each baseline figure is quoted from a table above. Unless stated otherwise, everything is at the configured threshold of 0.85.
<!-- sentinel:report intervention_intro end -->

The intervention passes only if all four hold:

<!-- sentinel:report criteria_intervention begin -->
1. **Primary.** Every intervention seed's held-out music false-activation rate is below the best baseline seed's, 36.14 per scored hour. It is measured on the same 172 held-out tracks, by `sentinel heldout` under the same manifest hash.
2. **Detection.** No intervention seed's hit rate falls below the worst baseline seed's, 0.6021.
3. **Accuracy.** The intervention's 3-seed test-accuracy interval overlaps or sits above the baseline's [0.9411, 0.9501]. It fails if its upper bound is below 0.9411.
4. **No collateral damage.** Every intervention seed's speech and noise false-activation rates are at or below the worst baseline seed's for that subset: 40.90 per scored hour on speech and 67.23 on noise.
<!-- sentinel:report criteria_intervention end -->

Failing any one fails the intervention.

<!-- sentinel:report verdict_intervention begin -->
#### Verdict: the intervention fails

At 0.85, on the `[music0.25]` rows above, it fails two of the four criteria.

- **2. Detection: fails.** Seeds 0 and 1 at 0.5812 and 0.5928, below the bar of 0.6021 (all seeds 0.5812 / 0.5928 / 0.6220).
- **4. No collateral damage: fails.** Speech passes, at 26.64 / 31.32 / 24.20 per scored hour, against a bar of 40.90. Noise fails: seed 2 at 75.38 per scored hour, above the bar of 67.23 (all seeds 29.20 / 18.00 / 75.38). `yes` makes up 283 of seed 2's 444 firings. Seed 2 was also the worst baseline seed on noise. Noise is the smallest of the three MUSAN subsets (5.89 scored hours).
- **1. Primary: passes.** 0.65 / 0.97 / 1.22 per scored hour, against a bar of 36.14.
- **3. Accuracy: passes.** The interval [0.9361, 0.9474] overlaps the baseline's [0.9411, 0.9501].
<!-- sentinel:report verdict_intervention end -->

Whether it passes or fails, this README shows the full trade-off for both models.
That is held-out false-activation rate against hit rate at all eight thresholds,
so the two can be compared at matched detection, not only at the configured threshold.

The table pairs each threshold's held-out rate (from `sentinel heldout`) with its
hit rate (from `sentinel detection`), per seed, baseline first. Rows tagged
`[music0.25]` are the intervention's, named by `config.variant_suffix` from
`configs/music-unknown.yaml`. The same tag marks its rows in every table above.

<!-- sentinel:report tradeoff begin -->
| Threshold | Held-out scored (h) | Held-out rate (per scored h) | Held-out seeds | Clips | Hit rate | Detection seeds |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 12.34 | 712.69 / 572.97 / 773.79 | 0 / 1 / 2 | 4074 | 0.8949 / 0.9013 / 0.9055 | 0 / 1 / 2 |
| 0.5 [music0.25] | 12.34 | 23.66 / 28.45 / 20.83 | 0 / 1 / 2 | 4074 | 0.8866 / 0.8952 / 0.9030 | 0 / 1 / 2 |
| 0.6 | 12.34 | 402.94 / 303.75 / 436.17 | 0 / 1 / 2 | 4074 | 0.8567 / 0.8613 / 0.8677 | 0 / 1 / 2 |
| 0.6 [music0.25] | 12.34 | 10.70 / 13.45 / 10.13 | 0 / 1 / 2 | 4074 | 0.8402 / 0.8586 / 0.8589 | 0 / 1 / 2 |
| 0.7 | 12.34 | 202.36 / 150.50 / 223.92 | 0 / 1 / 2 | 4074 | 0.7987 / 0.8063 / 0.7995 | 0 / 1 / 2 |
| 0.7 [music0.25] | 12.34 | 3.97 / 5.75 / 5.19 | 0 / 1 / 2 | 4074 | 0.7737 / 0.7906 / 0.7977 | 0 / 1 / 2 |
| 0.8 | 12.34 | 85.01 / 61.84 / 98.47 | 0 / 1 / 2 | 4074 | 0.6993 / 0.7062 / 0.6929 | 0 / 1 / 2 |
| 0.8 [music0.25] | 12.34 | 1.54 / 2.19 / 2.19 | 0 / 1 / 2 | 4074 | 0.6622 / 0.6794 / 0.6917 | 0 / 1 / 2 |
| 0.85 | 12.34 | 45.95 / 36.14 / 57.30 | 0 / 1 / 2 | 4074 | 0.6210 / 0.6289 / 0.6021 | 0 / 1 / 2 |
| 0.85 [music0.25] | 12.34 | 0.65 / 0.97 / 1.22 | 0 / 1 / 2 | 4074 | 0.5812 / 0.5928 / 0.6220 | 0 / 1 / 2 |
| 0.9 | 12.34 | 22.37 / 16.78 / 28.53 | 0 / 1 / 2 | 4074 | 0.5037 / 0.5012 / 0.4742 | 0 / 1 / 2 |
| 0.9 [music0.25] | 12.34 | 0.16 / 0.32 / 0.24 | 0 / 1 / 2 | 4074 | 0.4526 / 0.4737 / 0.4998 | 0 / 1 / 2 |
| 0.95 | 12.34 | 6.00 / 6.08 / 9.89 | 0 / 1 / 2 | 4074 | 0.3095 / 0.2938 / 0.2680 | 0 / 1 / 2 |
| 0.95 [music0.25] | 12.34 | 0.08 / 0.08 / 0.08 | 0 / 1 / 2 | 4074 | 0.2631 / 0.2590 / 0.3088 | 0 / 1 / 2 |
| 0.99 | 12.34 | 0.08 / 0.32 / 0.97 | 0 / 1 / 2 | 4074 | 0.0358 / 0.0209 / 0.0238 | 0 / 1 / 2 |
| 0.99 [music0.25] | 12.34 | 0.00 / 0.08 / 0.00 | 0 / 1 / 2 | 4074 | 0.0336 / 0.0216 / 0.0380 | 0 / 1 / 2 |
<!-- sentinel:report tradeoff end -->

The [figure at the top](#sentinelkws) draws these rows: one line per model per seed.

#### At matched detection: a reading, not a verdict

<!-- sentinel:report matched_detection begin -->
At 0.5 the intervention hits 0.8866–0.9030, with held-out music at 20.83–28.45 per scored hour. The baseline, at its shipped 0.85, hits 0.6021–0.6289 at 36.14–57.30 per scored hour.

Training on music shifted the posteriors, so one fixed threshold puts the two models at different operating points. But 0.5 was read off these rows: test-split detection and held-out music. Choosing it from them would be choosing an operating point on the evaluation set, so no operating point is claimed here, and the verdict above stands.
<!-- sentinel:report matched_detection end -->

### Follow-up: one threshold per model, chosen on validation

The rule and criteria below were committed before any validation run.

**This is not a blind test.** The test-split detection rows and the held-out music,
speech and noise rows were published at all eight thresholds before this rule was
written. What it adds is a rule fixed in advance and applied mechanically to data
none of those rows use: validation-split detection.

**The rule.**

<!-- sentinel:report selection_rule begin -->
- For each model, take the 3-seed mean validation hit rate at each of the eight thresholds in `eval.threshold_sweep`, from `sentinel detection --split val`. The grid is those eight and no others.
- The baseline's operating point stays 0.85.
- The variant's is the highest threshold whose 3-seed mean validation hit rate is at least the baseline's 3-seed mean validation hit rate at 0.85.
- One threshold per model, not per seed: a deployed model gets one threshold.
- If no threshold qualifies, the rule says so and the variant fails.
<!-- sentinel:report selection_rule end -->

`sentinel select-threshold` applies the rule and writes a record. The record names
the rule and the validation records it read.

<!-- sentinel:report criteria_follow_up begin -->
**The criteria,** applied at the variant's selected threshold. Each bar is a baseline figure at 0.85, from the tables above. The variant passes only if all three hold:

1. Every variant seed's held-out music rate is below the best baseline seed's, 36.14 per scored hour.
2. Every variant seed's test hit rate is at or above the worst baseline seed's, 0.6021.
3. Every variant seed's speech and noise rates are at or below the worst baseline seed's: 40.90 per scored hour on speech and 67.23 on noise.
<!-- sentinel:report criteria_follow_up end -->

Accuracy does not depend on the threshold and was already read above, so it is not
restated here.

<!-- sentinel:report verdict_follow_up begin -->
#### Verdict: the variant fails

The rule selected 0.8 for the variant. At 0.8, on the `[music0.25]` row below, it fails one of the three criteria.

- **3. No collateral damage: fails.** Speech fails: seeds 0 and 1 at 41.09 and 48.38 per scored hour, above the bar of 40.90 (all seeds 41.09 / 48.38 / 37.45). `right` makes up 1061 of seed 0's 2477 firings. `left` makes up 618 of seed 1's 2917 firings. Seed 1 was also the worst baseline seed on speech. Noise fails: seed 2 at 92.52 per scored hour, above the bar of 67.23 (all seeds 41.08 / 26.99 / 92.52). `yes` makes up 315 of seed 2's 545 firings. Seed 2 was also the worst baseline seed on noise. Noise is the smallest of the three MUSAN subsets (5.89 scored hours).
- **1. Held-out music: passes.** 1.54 / 2.19 / 2.19 per scored hour, against a bar of 36.14.
- **2. Test detection: passes.** 0.6622 / 0.6794 / 0.6917, against a bar of 0.6021.
<!-- sentinel:report verdict_follow_up end -->

Validation-split detection is the rule's only input. Each row gives the per-seed hits
and hit rates and the mean over seeds the rule compares:

<!-- sentinel:report detection_val begin -->
| Split @ threshold | Clips | Hits | Hit rate | Mean hit rate | 95% interval | Substitutions | Misses | Gap firings | Gap scored (h) | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val @ 0.5 | 3703 | 3319 / 3322 / 3322 | 0.8963 / 0.8971 / 0.8971 | 0.8968 | [0.8861, 0.9057] / [0.8869, 0.9065] / [0.8869, 0.9065] | 74 / 54 / 65 | 310 / 327 / 316 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.5 [music0.25] | 3703 | 3262 / 3333 / 3308 | 0.8809 / 0.9001 / 0.8933 | 0.8914 | [0.8701, 0.8909] / [0.8900, 0.9093] / [0.8830, 0.9029] | 60 / 64 / 67 | 381 / 306 / 328 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.6 | 3703 | 3161 / 3203 / 3169 | 0.8536 / 0.8650 / 0.8558 | 0.8581 | [0.8419, 0.8647] / [0.8536, 0.8756] / [0.8441, 0.8667] | 49 / 35 / 32 | 493 / 465 / 502 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.6 [music0.25] | 3703 | 3090 / 3190 / 3167 | 0.8345 / 0.8615 / 0.8553 | 0.8504 | [0.8221, 0.8461] / [0.8500, 0.8722] / [0.8436, 0.8662] | 35 / 35 / 39 | 578 / 478 / 497 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.7 | 3703 | 2959 / 2990 / 2931 | 0.7991 / 0.8075 / 0.7915 | 0.7994 | [0.7859, 0.8117] / [0.7944, 0.8198] / [0.7781, 0.8043] | 23 / 15 / 19 | 721 / 698 / 753 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.7 [music0.25] | 3703 | 2836 / 2953 / 2975 | 0.7659 / 0.7975 / 0.8034 | 0.7889 | [0.7520, 0.7792] / [0.7842, 0.8101] / [0.7903, 0.8159] | 19 / 18 / 16 | 848 / 732 / 712 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.8 | 3703 | 2613 / 2633 / 2542 | 0.7056 / 0.7110 / 0.6865 | 0.7011 | [0.6908, 0.7201] / [0.6962, 0.7254] / [0.6713, 0.7012] | 11 / 8 / 8 | 1079 / 1062 / 1153 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.8 [music0.25] | 3703 | 2476 / 2584 / 2622 | 0.6686 / 0.6978 / 0.7081 | 0.6915 | [0.6533, 0.6836] / [0.6828, 0.7124] / [0.6932, 0.7225] | 9 / 10 / 8 | 1218 / 1109 / 1073 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.85 | 3703 | 2337 / 2364 / 2267 | 0.6311 / 0.6384 / 0.6122 | 0.6272 | [0.6154, 0.6465] / [0.6228, 0.6537] / [0.5964, 0.6278] | 5 / 4 / 4 | 1361 / 1335 / 1432 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.85 [music0.25] | 3703 | 2180 / 2287 / 2361 | 0.5887 / 0.6176 / 0.6376 | 0.6146 | [0.5728, 0.6045] / [0.6018, 0.6331] / [0.6220, 0.6529] | 7 / 7 / 4 | 1516 / 1409 / 1338 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.9 | 3703 | 1942 / 1905 / 1826 | 0.5244 / 0.5144 / 0.4931 | 0.5107 | [0.5083, 0.5405] / [0.4983, 0.5305] / [0.4770, 0.5092] | 3 / 3 / 1 | 1758 / 1795 / 1876 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.9 [music0.25] | 3703 | 1762 / 1813 / 1934 | 0.4758 / 0.4896 / 0.5223 | 0.4959 | [0.4598, 0.4919] / [0.4735, 0.5057] / [0.5062, 0.5383] | 4 / 2 / 1 | 1937 / 1888 / 1768 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.95 | 3703 | 1184 / 1093 / 1015 | 0.3197 / 0.2952 / 0.2741 | 0.2963 | [0.3049, 0.3349] / [0.2807, 0.3101] / [0.2600, 0.2887] | 0 / 0 / 0 | 2519 / 2610 / 2688 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.95 [music0.25] | 3703 | 1008 / 1032 / 1171 | 0.2722 / 0.2787 / 0.3162 | 0.2890 | [0.2581, 0.2868] / [0.2645, 0.2934] / [0.3014, 0.3314] | 0 / 2 / 1 | 2695 / 2669 / 2531 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.99 | 3703 | 121 / 96 / 75 | 0.0327 / 0.0259 / 0.0203 | 0.0263 | [0.0274, 0.0389] / [0.0213, 0.0316] / [0.0162, 0.0253] | 0 / 0 / 0 | 3582 / 3607 / 3628 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
| val @ 0.99 [music0.25] | 3703 | 113 / 85 / 135 | 0.0305 / 0.0230 / 0.0365 | 0.0300 | [0.0254, 0.0366] / [0.0186, 0.0283] / [0.0309, 0.0430] | 0 / 0 / 0 | 3590 / 3618 / 3568 | 0 / 0 / 0 | 1.03 | 0 / 1 / 2 |
<!-- sentinel:report detection_val end -->

The rule's outcome, then each model's numbers at its threshold. The criteria are read
from the `[music0.25]` row; the baseline row is at its configured threshold, where the bars come from:

<!-- sentinel:report threshold_selection begin -->
Applied to 6 validation records (seeds 0 / 1 / 2, 3703 clips each): the baseline keeps 0.85; [music0.25] takes 0.8, the highest threshold whose 3-seed mean validation hit rate, 0.6915, is at least the baseline's 0.6272 at 0.85. Source: `threshold-selection-music0-25_python_amd64-family-26-model-68-stepping-0-authenticamd_20261025.json`.

| Model @ threshold | Held-out scored (h) | Held-out rate (per scored h) | Test hit rate | Speech scored (h) | Speech rate (per scored h) | Noise scored (h) | Noise rate (per scored h) | Seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline @ 0.85 | 12.34 | 45.95 / 36.14 / 57.30 | 0.6210 / 0.6289 / 0.6021 | 60.29 | 26.65 / 40.90 / 35.79 | 5.89 | 31.92 / 29.20 / 67.23 | 0 / 1 / 2 |
| [music0.25] @ 0.8 | 12.34 | 1.54 / 2.19 / 2.19 | 0.6622 / 0.6794 / 0.6917 | 60.29 | 41.09 / 48.38 / 37.45 | 5.89 | 41.08 / 26.99 / 92.52 | 0 / 1 / 2 |
<!-- sentinel:report threshold_selection end -->

<!-- sentinel:report outcome begin -->
### Outcome: music as `_unknown_` is not adopted

At a threshold chosen on validation to detect at least as well as the baseline, music training cuts held-out music false activations from 36.14–57.30 to 1.54–2.19 per scored hour, and holds accuracy and test detection. But it pushes speech false activations above the worst baseline seed's on two of three seeds, and noise on one. It trades music errors for speech errors, and is not adopted.
<!-- sentinel:report outcome end -->

No further threshold rule will be tried on these records. A rule chosen after two
failures would be fitted to the evaluation.

### Trigger policy: does any aggregator beat mean5's trade-off frontier?

<!-- sentinel:report policy_framing begin -->
**Does any aggregator beat mean5's trade-off frontier?** At 0.5, `mean5` already hits 0.8949–0.9055 of test commands, against 0.6021–0.6289 at the shipped 0.85, so lowering the threshold alone recovers most detections, at a false-activation cost. The question is whether max, a vote or shorter smoothing reaches a better (hit rate, false-activation rate) point than any threshold of `mean5`.
<!-- sentinel:report policy_framing end -->

The rule and the criteria below were committed in
`manifests/policy-criteria.json` before any run of the policy grid. Nothing is
retrained: every point is the baseline checkpoints under another trigger, replayed
through the same `streaming.py` state machine.

**What this phase can never treat as unseen.** The current policy's test detection,
at every threshold, word and seed. The test command-only accuracy and confusion.
Every current-policy MUSAN rate: whole-subset and per seed, and the first seed's
breakdown and genre tables. The held-out music rates for both models. So the
current policy's eval-half rates are known before this phase starts; the unseen
numbers are every other policy's.

**The criteria were changed before any grid run.** The first registration (commit
`1625e2a`) judged every seed against one bar taken across the baseline's seeds:
the best seed's test hit rate, and the worst seed's false-activation rate on each
eval half. Both were replaced by a comparison of each seed with its own `mean5` at
the configured threshold. Every policy is replayed on the same posteriors and audio
as that baseline, so the paired comparison is exact, and the spread between seeds
need not be allowed as slack: a worst-seed bar would have let the selected point
raise false activations on the quieter seeds and still pass. The change moves the
two criteria in opposite directions. The false-activation criterion is tighter or
equal on every seed. The detection criterion is easier or equal on every seed,
because its old bar was the best seed's. No run of the grid existed when this was
changed, so nothing here was chosen after seeing a result.

**The dev and eval halves.** Music dev is the artist split's train side and eval its
held-out side. The held-out side was already used to judge the music variant, so it
is reused as eval and is not fresh. Speech and noise are split by file
(`manifests/musan-halves-split.json`). Speech is file-disjoint, not
speaker-disjoint: the corpus has no speaker id, so the same reader, book or hearing
can sit on both sides.

<!-- sentinel:report policy_halves begin -->
The noise sides are small, 2.98 scored hours for dev and 2.91 for eval, so their intervals are wide. `mean5` at 0.85 on every half, summed by `sentinel half`:

| Half @ threshold | Tracks | Scored audio (h) | Count | Rate (per scored h) | 95% interval | Seed |
| --- | --- | --- | --- | --- | --- | --- |
| speech-dev @ 0.85 | 206 | 30.11 | 752 / 1235 / 1048 | 24.98 / 41.02 / 34.81 | [23.19, 26.76] / [38.73, 43.31] / [32.70, 36.92] | 0 / 1 / 2 |
| speech-eval @ 0.85 | 219 | 30.08 | 851 / 1228 / 1100 | 28.29 / 40.83 / 36.57 | [26.39, 30.19] / [38.54, 43.11] / [34.41, 38.73] | 0 / 1 / 2 |
| music-dev @ 0.85 | 473 | 29.13 | 1669 / 1008 / 2385 | 57.29 / 34.60 / 81.87 | [54.54, 60.04] / [32.46, 36.74] / [78.58, 85.15] | 0 / 1 / 2 |
| music-eval @ 0.85 | 172 | 12.34 | 567 / 446 / 707 | 45.95 / 36.14 / 57.30 | [42.17, 49.73] / [32.79, 39.50] / [53.07, 61.52] | 0 / 1 / 2 |
| noise-dev @ 0.85 | 372 | 2.98 | 92 / 80 / 184 | 30.90 / 26.87 / 61.79 | [24.58, 37.21] / [20.98, 32.75] / [52.86, 70.72] | 0 / 1 / 2 |
| noise-eval @ 0.85 | 555 | 2.91 | 96 / 92 / 212 | 32.98 / 31.60 / 72.83 | [26.38, 39.58] / [25.15, 38.06] / [63.02, 82.63] | 0 / 1 / 2 |
<!-- sentinel:report policy_halves end -->

Selection tests feasibility on point estimates. On that little noise audio it can
admit a lucky policy; the per-seed eval criteria are the guard against that.

<!-- sentinel:report policy_criteria begin -->
**The grid.** Mean over 1, 2, 3 or 5 windows; max over 3 or 5; a 2-of-3 or a 3-of-5 vote; each at every threshold of eval.threshold_sweep; cooldown 1.0 s (trigger-policy-grid-v1). mean5@0.85 is the current policy.

**The selection rule.** A policy point is feasible if, for each of speech, music and noise, its 3-seed pooled dev false-activation rate (summed counts over summed scored seconds, compared as exact fractions) is at most that of mean5@0.85 on the same dev half. Choose the feasible point with the highest 3-seed sum of validation hits. Ties go to the highest threshold, then the smallest n, then the family order mean, max, vote. One policy for all seeds. mean5@0.85 is always feasible.

**The criteria,** applied to the selected point, per seed:

1. **Detection.** On test, on every seed, the selected point's hit rate is strictly above that same seed's mean5@0.85 hit rate, with no margin.
2. **False activations.** On the eval half of each of speech, music and noise, on every seed, the selected point's false-activation rate per scored hour is at most that same seed's mean5@0.85 rate on that half, compared as exact fractions of count over scored seconds.
3. **Frontier.** The selected point is not a mean5 point. If the rule selects a mean5 point, the verdict is "no aggregator beats mean5; threshold alone is the lever", whatever criteria 1 and 2 say.

**Verdicts.**

- 1, 2 and 3 pass: an aggregator beats mean5's frontier, and the policy is adopted.
- 1 and 3 pass, 2 fails: detections are recovered at a false-activation cost; not adopted.
- 3 fails: no aggregator beats mean5; threshold alone is the lever.
- Anything else: not adopted.
<!-- sentinel:report policy_criteria end -->

Latency is reported, not a criterion: median and `p10`/`p90` over each point's hits, and
both the current and the selected point over the clips both hit. It is measured from
the clip end, not the word end, because Speech Commands does not say where the word
sits inside its clip. A firing before the clip end is negative. Differences between
policies are real; the absolute figure is not a delay from the end of the word.

<!-- sentinel:report policy_selection begin -->
The rule selected **`mean5@0.85`**: 6968 validation hits summed over the seeds, of 11109. 16 of the 64 points were feasible on the dev halves. Source: `policy-selection_python_amd64-family-26-model-68-stepping-0-authenticamd_20261204.json`.
<!-- sentinel:report policy_selection end -->

<!-- sentinel:report policy_verdict begin -->
#### Verdict: no aggregator beats mean5; threshold alone is the lever

- **1. Detection: not applicable: the selected point is the current policy.**
- **2. False activations: not applicable: the selected point is the current policy.**
- **3. Frontier: fails.** The rule selected `mean5@0.85`, a mean5 point.
<!-- sentinel:report policy_verdict end -->

The frontier is reported whatever the verdict:

![Eval-half false activations against test hit rate, per policy family](docs/frontier.svg)

<!-- sentinel:report policy_points begin -->
<details><summary>Every point, per seed (the figure's table view)</summary>

| Point | Test hit rate | Speech eval (per scored h) | Music eval (per scored h) | Noise eval (per scored h) |
| --- | --- | --- | --- | --- |
| `mean1@0.5` | 0.8829 / 0.8881 / 0.8967 | 628.71 / 754.14 / 695.14 | 1150.72 / 1018.10 / 1272.90 | 425.46 / 366.50 / 505.97 |
| `mean1@0.6` | 0.8645 / 0.8689 / 0.8716 | 451.71 / 556.12 / 500.18 | 752.20 / 633.66 / 838.70 | 275.22 / 237.82 / 352.36 |
| `mean1@0.7` | 0.8220 / 0.8230 / 0.8211 | 304.79 / 386.01 / 337.77 | 439.78 / 358.14 / 503.14 | 171.46 / 145.52 / 236.48 |
| `mean1@0.8` | 0.7317 / 0.7398 / 0.7263 | 182.94 / 239.44 / 201.84 | 216.37 / 171.14 / 248.66 | 84.22 / 81.18 / 138.45 |
| `mean1@0.85` | 0.6625 / 0.6674 / 0.6409 | 130.22 / 170.88 / 141.98 | 132.78 / 104.95 / 156.90 | 48.51 / 48.84 / 102.74 |
| `mean1@0.9` | 0.5488 / 0.5422 / 0.5155 | 82.68 / 108.86 / 88.56 | 69.83 / 53.41 / 83.02 | 30.32 / 32.68 / 71.08 |
| `mean1@0.95` | 0.3463 / 0.3279 / 0.2965 | 38.33 / 51.69 / 41.29 | 21.28 / 18.93 / 29.78 | 15.50 / 16.51 / 26.28 |
| `mean1@0.99` | 0.0459 / 0.0270 / 0.0299 | 5.71 / 9.47 / 6.08 | 1.46 / 2.02 / 3.64 | 4.38 / 2.36 / 4.04 |
| `mean2@0.5` | 0.8969 / 0.9018 / 0.9065 | 455.76 / 574.87 / 532.38 | 958.26 / 826.64 / 1059.53 | 376.45 / 317.54 / 456.00 |
| `mean2@0.6` | 0.8643 / 0.8667 / 0.8719 | 312.36 / 402.00 / 367.31 | 596.51 / 478.00 / 661.91 | 234.60 / 205.15 / 310.43 |
| `mean2@0.7` | 0.8103 / 0.8164 / 0.8137 | 200.02 / 268.60 / 236.63 | 328.41 / 254.91 / 367.34 | 136.09 / 123.56 / 211.58 |
| `mean2@0.8` | 0.7165 / 0.7239 / 0.7101 | 113.47 / 156.33 / 136.06 | 153.88 / 116.32 / 177.36 | 60.26 / 63.64 / 123.23 |
| `mean2@0.85` | 0.6436 / 0.6502 / 0.6220 | 78.18 / 109.38 / 93.46 | 89.37 / 69.37 / 109.77 | 41.98 / 42.32 / 88.02 |
| `mean2@0.9` | 0.5236 / 0.5233 / 0.5005 | 48.04 / 67.65 / 58.05 | 43.95 / 34.97 / 54.48 | 26.41 / 26.41 / 63.64 |
| `mean2@0.95` | 0.3274 / 0.3130 / 0.2818 | 20.73 / 31.23 / 24.85 | 13.19 / 12.06 / 19.43 | 11.85 / 13.20 / 24.04 |
| `mean2@0.99` | 0.0398 / 0.0241 / 0.0280 | 3.09 / 5.22 / 3.59 | 0.65 / 0.81 / 1.86 | 3.72 / 2.71 / 3.72 |
| `mean3@0.5` | 0.8996 / 0.9018 / 0.9080 | 360.71 / 463.89 / 430.06 | 853.69 / 718.29 / 931.91 | 344.61 / 299.03 / 426.94 |
| `mean3@0.6` | 0.8623 / 0.8638 / 0.8714 | 234.26 / 314.68 / 286.56 | 509.04 / 398.50 / 557.30 | 220.78 / 187.10 / 294.95 |
| `mean3@0.7` | 0.8063 / 0.8127 / 0.8083 | 145.69 / 201.06 / 180.12 | 272.82 / 205.53 / 301.73 | 122.81 / 112.26 / 193.91 |
| `mean3@0.8` | 0.7094 / 0.7177 / 0.7042 | 77.86 / 111.40 / 99.17 | 121.87 / 90.86 / 142.04 | 53.07 / 58.51 / 111.24 |
| `mean3@0.85` | 0.6343 / 0.6416 / 0.6136 | 52.41 / 76.04 / 66.40 | 68.59 / 53.61 / 85.84 | 37.08 / 39.12 / 80.29 |
| `mean3@0.9` | 0.5152 / 0.5135 / 0.4919 | 31.80 / 45.69 / 39.85 | 33.12 / 26.24 / 41.46 | 22.79 / 24.15 / 60.21 |
| `mean3@0.95` | 0.3198 / 0.3078 / 0.2769 | 12.79 / 20.14 / 15.95 | 9.80 / 8.99 / 14.58 | 10.21 / 12.25 / 20.75 |
| `mean3@0.99` | 0.0380 / 0.0236 / 0.0270 | 1.96 / 3.22 / 2.16 | 0.24 / 0.73 / 1.62 | 3.74 / 2.38 / 3.06 |
| `mean5@0.5` | 0.8949 / 0.9013 / 0.9055 | 240.24 / 324.18 / 299.68 | 712.69 / 572.97 / 773.79 | 311.92 / 272.07 / 396.08 |
| `mean5@0.6` | 0.8567 / 0.8613 / 0.8677 | 146.91 / 207.06 / 187.01 | 402.94 / 303.75 / 436.17 | 190.31 / 168.33 / 262.80 |
| `mean5@0.7` | 0.7987 / 0.8063 / 0.7995 | 83.75 / 121.55 / 110.51 | 202.36 / 150.50 / 223.92 | 102.37 / 96.87 / 178.29 |
| `mean5@0.8` | 0.6993 / 0.7062 / 0.6929 | 43.05 / 63.40 / 56.82 | 85.01 / 61.84 / 98.47 | 45.35 / 50.15 / 97.90 |
| `mean5@0.85` | 0.6210 / 0.6289 / 0.6021 | 28.29 / 40.83 / 36.57 | 45.95 / 36.14 / 57.30 | 32.98 / 31.60 / 72.83 |
| `mean5@0.9` | 0.5037 / 0.5012 / 0.4742 | 15.76 / 23.34 / 20.28 | 22.37 / 16.78 / 28.53 | 20.61 / 21.30 / 55.31 |
| `mean5@0.95` | 0.3095 / 0.2938 / 0.2680 | 6.28 / 9.77 / 7.41 | 6.00 / 6.08 / 9.89 | 9.28 / 11.34 / 16.83 |
| `mean5@0.99` | 0.0358 / 0.0209 / 0.0238 | 0.80 / 1.26 / 0.80 | 0.08 / 0.32 / 0.97 | 3.09 / 2.06 / 2.75 |
| `max3@0.5` | 0.9121 / 0.9136 / 0.9188 | 669.44 / 810.18 / 741.15 | 1251.38 / 1108.45 / 1385.64 | 460.96 / 391.56 / 540.56 |
| `max3@0.6` | 0.8738 / 0.8775 / 0.8817 | 475.19 / 590.81 / 526.70 | 811.25 / 686.14 / 905.76 | 296.65 / 255.14 / 376.25 |
| `max3@0.7` | 0.8252 / 0.8260 / 0.8238 | 317.20 / 405.17 / 352.36 | 470.90 / 382.79 / 537.78 | 182.34 / 154.79 / 250.38 |
| `max3@0.8` | 0.7320 / 0.7401 / 0.7263 | 189.53 / 249.14 / 209.03 | 229.90 / 179.94 / 262.45 | 88.45 / 84.71 / 153.09 |
| `max3@0.85` | 0.6625 / 0.6674 / 0.6409 | 134.23 / 176.07 / 146.02 | 140.82 / 109.16 / 164.39 | 52.39 / 52.05 / 114.30 |
| `max3@0.9` | 0.5488 / 0.5422 / 0.5155 | 84.98 / 111.06 / 90.16 | 74.34 / 55.88 / 86.16 | 32.66 / 34.02 / 74.84 |
| `max3@0.95` | 0.3463 / 0.3279 / 0.2965 | 38.95 / 52.37 / 41.91 | 22.43 / 19.68 / 30.29 | 16.33 / 18.37 / 27.56 |
| `max3@0.99` | 0.0459 / 0.0270 / 0.0299 | 5.75 / 9.47 / 6.15 | 1.54 / 2.02 / 3.64 | 4.42 / 2.72 / 4.42 |
| `max5@0.5` | 0.9146 / 0.9151 / 0.9207 | 723.80 / 883.38 / 809.64 | 1362.81 / 1214.09 / 1511.11 | 503.95 / 417.73 / 579.87 |
| `max5@0.6` | 0.8748 / 0.8778 / 0.8834 | 510.96 / 642.71 / 571.63 | 887.74 / 749.40 / 992.77 | 320.85 / 274.48 / 404.33 |
| `max5@0.7` | 0.8255 / 0.8262 / 0.8240 | 339.71 / 438.18 / 378.57 | 515.19 / 416.23 / 588.20 | 200.27 / 168.67 / 264.51 |
| `max5@0.8` | 0.7320 / 0.7401 / 0.7263 | 201.01 / 266.10 / 222.45 | 251.23 / 194.83 / 288.27 | 98.59 / 90.35 / 163.52 |
| `max5@0.85` | 0.6625 / 0.6674 / 0.6409 | 141.43 / 187.61 / 155.49 | 151.71 / 118.48 / 178.54 | 56.34 / 55.31 / 122.64 |
| `max5@0.9` | 0.5488 / 0.5422 / 0.5155 | 88.73 / 117.36 / 95.05 | 78.61 / 60.62 / 93.04 | 35.73 / 37.10 / 86.22 |
| `max5@0.95` | 0.3463 / 0.3279 / 0.2965 | 40.33 / 54.96 / 43.19 | 23.91 / 20.75 / 32.50 | 16.83 / 18.89 / 29.20 |
| `max5@0.99` | 0.0459 / 0.0270 / 0.0299 | 5.82 / 9.74 / 6.25 | 1.54 / 2.03 / 3.89 | 4.47 / 2.75 / 4.47 |
| `vote2of3@0.5` | 0.8957 / 0.8991 / 0.9055 | 372.70 / 480.14 / 446.01 | 859.84 / 721.20 / 945.19 | 349.04 / 300.39 / 431.02 |
| `vote2of3@0.6` | 0.8594 / 0.8623 / 0.8699 | 252.14 / 338.87 / 306.40 | 524.26 / 412.19 / 576.74 | 222.48 / 192.55 / 295.29 |
| `vote2of3@0.7` | 0.8041 / 0.8110 / 0.8056 | 160.15 / 225.38 / 198.17 | 285.70 / 220.67 / 318.90 | 129.27 / 113.28 / 200.37 |
| `vote2of3@0.8` | 0.7059 / 0.7126 / 0.7020 | 91.06 / 130.64 / 113.36 | 131.11 / 99.28 / 152.24 | 55.79 / 60.55 / 114.30 |
| `vote2of3@0.85` | 0.6294 / 0.6372 / 0.6129 | 64.04 / 91.66 / 78.83 | 76.61 / 61.06 / 93.94 | 38.44 / 39.80 / 84.03 |
| `vote2of3@0.9` | 0.5110 / 0.5123 / 0.4892 | 39.05 / 55.83 / 48.29 | 37.66 / 29.80 / 45.92 | 24.49 / 24.15 / 62.94 |
| `vote2of3@0.95` | 0.3164 / 0.3039 / 0.2759 | 16.45 / 26.02 / 20.50 | 11.01 / 10.69 / 16.36 | 10.55 / 13.27 / 22.11 |
| `vote2of3@0.99` | 0.0385 / 0.0231 / 0.0263 | 2.46 / 3.99 / 2.96 | 0.40 / 0.65 / 1.86 | 3.74 / 2.04 / 3.40 |
| `vote3of5@0.5` | 0.8937 / 0.8979 / 0.9045 | 251.94 / 339.51 / 313.54 | 722.65 / 584.23 / 790.49 | 315.70 / 278.60 / 397.46 |
| `vote3of5@0.6` | 0.8549 / 0.8584 / 0.8660 | 164.83 / 230.49 / 206.86 | 419.64 / 316.47 / 458.70 | 194.78 / 170.04 / 271.04 |
| `vote3of5@0.7` | 0.7975 / 0.8041 / 0.7982 | 102.07 / 145.92 / 131.62 | 222.06 / 163.22 / 244.02 | 113.71 / 102.03 / 184.13 |
| `vote3of5@0.8` | 0.6988 / 0.7045 / 0.6912 | 56.02 / 83.25 / 72.28 | 98.79 / 71.32 / 111.76 | 48.44 / 53.93 / 105.81 |
| `vote3of5@0.85` | 0.6186 / 0.6267 / 0.6021 | 38.53 / 55.52 / 49.67 | 55.19 / 42.55 / 68.40 | 33.32 / 36.76 / 76.26 |
| `vote3of5@0.9` | 0.5020 / 0.5012 / 0.4777 | 22.44 / 34.01 / 28.66 | 26.74 / 20.50 / 34.04 | 20.95 / 23.02 / 59.09 |
| `vote3of5@0.95` | 0.3095 / 0.2936 / 0.2671 | 9.41 / 14.30 / 11.44 | 7.29 / 7.46 / 12.16 | 9.28 / 11.68 / 17.52 |
| `vote3of5@0.99` | 0.0366 / 0.0214 / 0.0248 | 1.46 / 2.23 / 1.50 | 0.24 / 0.49 / 1.30 | 3.78 / 1.72 / 2.75 |

</details>
<!-- sentinel:report policy_points end -->

<!-- sentinel:report policy_latency begin -->
| Point | Hits | Median (s) | p10 (s) | p90 (s) | Seeds |
| --- | --- | --- | --- | --- | --- |
| `mean1@0.85` | 2699 / 2719 / 2611 | -0.40 / -0.30 / -0.30 | -0.60 / -0.60 / -0.60 | -0.10 / -0.10 / -0.10 | 0 / 1 / 2 |
| `mean2@0.85` | 2622 / 2649 / 2534 | -0.30 / -0.30 / -0.30 | -0.50 / -0.50 / -0.50 | 0.00 / 0.00 / 0.00 | 0 / 1 / 2 |
| `mean3@0.85` | 2584 / 2614 / 2500 | -0.20 / -0.20 / -0.20 | -0.40 / -0.40 / -0.40 | 0.10 / 0.00 / 0.10 | 0 / 1 / 2 |
| `mean5@0.85` | 2530 / 2562 / 2453 | 0.00 / 0.00 / 0.00 | -0.30 / -0.30 / -0.30 | 0.20 / 0.20 / 0.20 | 0 / 1 / 2 |
| `max3@0.85` | 2699 / 2719 / 2611 | -0.40 / -0.30 / -0.30 | -0.60 / -0.60 / -0.60 | -0.10 / -0.10 / -0.10 | 0 / 1 / 2 |
| `max5@0.85` | 2699 / 2719 / 2611 | -0.40 / -0.30 / -0.30 | -0.60 / -0.60 / -0.60 | -0.10 / -0.10 / -0.10 | 0 / 1 / 2 |
| `vote2of3@0.85` | 2564 / 2596 / 2497 | -0.30 / -0.30 / -0.20 | -0.50 / -0.50 / -0.50 | 0.00 / 0.00 / 0.00 | 0 / 1 / 2 |
| `vote3of5@0.85` | 2520 / 2553 / 2453 | -0.20 / -0.20 / -0.10 | -0.40 / -0.40 / -0.40 | 0.10 / 0.10 / 0.10 | 0 / 1 / 2 |

Latency is the first right-label firing minus the clip end, over hits; the dataset does not say where the word ends.

Shorter smoothing fires earlier and costs false activations: at 0.85 the median latency is -0.40 / -0.30 / -0.30 s for `mean1` against 0.00 / 0.00 / 0.00 s for `mean5`, and the speech eval rate is 130.22 / 170.88 / 141.98 against 28.29 / 40.83 / 36.57 per scored hour (per seed).

On test, `max3` and `max5` match `mean1` on hits at 0.85, 0.9, 0.95, 0.99 on every seed and differ at 0.5, 0.6, 0.7, 0.8 (by at most 129 clips): a max over the last n windows first crosses a threshold on the same window `mean1` does, so the first firing agrees, but when the cooldown ends it still holds windows from inside it and can fire where `mean1` does not. Their eval-half false-activation counts at 0.85 differ by 8 to 499 (max minus `mean1`, over both policies, the three subsets and the seeds).
<!-- sentinel:report policy_latency end -->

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

`sentinel listen` loads a checkpoint and its export, so it needs all of them at once:
`uv sync --extra dev --extra train --extra onnx --extra mic`.

`torch` and `torchaudio` are pinned to `https://download.pytorch.org/whl/cpu` in
`[tool.uv.sources]`, so `--extra train` does not pull several gigabytes of CUDA
wheels onto a CPU-first project.

## Commands

```bash
uv run pytest                      # tests
uv run ruff check src tests        # lint
uv run sentinel --help             # CLI entry point
uv run sentinel listen --checkpoint checkpoints/best_seed0.pt --onnx artifacts/dscnn_seed0.onnx --threads 1
                                    # live microphone: one line per command heard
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
uv run sentinel data music-bank     # decode the music split's train tracks into data/cache/music
uv run sentinel train --config configs/music-unknown.yaml --seed 0
                                    # the music variant; writes checkpoints/best_seed0-music0.25.pt
uv run sentinel detection --split val --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # validation-split detection, filed as detection-val
uv run sentinel select-threshold --config configs/music-unknown.yaml
                                    # apply the committed threshold rule to the six detection-val records
uv run sentinel detection --policies --split val --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # the trigger-policy grid on validation detection
uv run sentinel false-activation --half dev --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # the grid over MUSAN's dev halves, checked against the published run
uv run sentinel select-policy       # apply the committed rule to the validation and dev records
uv run sentinel false-activation --half eval --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # the grid over MUSAN's eval halves, once the selection is committed
uv run sentinel detection --policies --split test --checkpoint checkpoints/best_seed0.pt --runtime onnxruntime --onnx artifacts/dscnn_seed0.onnx --threads 16
                                    # the grid on test detection, once the selection is committed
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

`sentinel listen` is a demo: it writes no record and measures nothing. It runs the
windowing, front end, runtime and trigger of the replay, and tests feed it audio in
callback-sized chunks and require replay's posteriors and detections exactly. That
covers everything after the audio arrives, not the microphone, the room or the OS's
resampling, so no rate above is a claim about a live session. It asks the device for
16 kHz and does not resample. If a device refuses, it lists the inputs by host API with
a probe of each: MME and DirectSound usually resample in the OS, WASAPI shared mode
usually does not (`--input-device ID`).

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

**MUSAN speech and noise are split by file, with one recorder exception.** Sound Bible recorder attribution comes from the archive's LICENSE as written, which has one misaligned block, and files it can't attribute are excluded.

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
