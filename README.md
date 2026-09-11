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

## Status

| Phase | State |
| --- | --- |
| Core utilities (labels, audio, splits, streaming) | Implemented, tested |
| Dataset layer | Not started |
| Log-mel features | Not started |
| DS-CNN model | Not started |
| Training | Not started |
| Evaluation (SNR sweep, held-out noise) | Not started |
| ONNX export and parity check | Not started |
| Streaming daemon | Not started |
| False-activation measurement | Not started |

## Results

### Classification accuracy (12-class, speaker-disjoint test split)

Mean ± std over seeds `[0, 1, 2]`.

| Model | Params | Test accuracy | Source |
| --- | --- | --- | --- |
| DS-CNN | PENDING | PENDING | PENDING |

### Noise robustness (SNR sweep, held-out background recordings)

In-repo sweep over the six held-out `_background_noise_` files. This is a
regression check, not a robustness headline — see `DATASET.md`. A headline number
requires an external corpus (MUSAN / DEMAND / WHAM!) named in the results JSON.

| SNR (dB) | clean | 20 | 15 | 10 | 5 | 0 | -5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Accuracy | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

### End-to-end streaming latency

Measured from microphone callback to detection, feature extraction included —
never `model.forward` in isolation.

| Runtime | Device | Threads | Runtime version | p50 (ms) | p95 (ms) | Source |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| ONNX Runtime | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

GPU is not assumed faster. At batch 1 with a model this small, kernel launch
overhead and host-to-device copies routinely exceed the compute; ONNX Runtime on
CPU beating CUDA is a normal outcome here.

### False activations on continuous non-command audio

| Audio source | Duration (h) | Count | Rate (/h) | 95% interval | Threshold | Source |
| --- | --- | --- | --- | --- | --- | --- |
| PENDING | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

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
```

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
