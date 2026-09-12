# SentinelKWS — operating brief

A local streaming voice-command system built on Google Speech Commands v0.02:
twelve classes, speaker-disjoint splits, held-out noise evaluation, and continuous
microphone inference with an explicit trigger policy. The distinguishing output is
a **measured false-activation rate on continuous non-command audio**, reported with
its measurement duration and a confidence interval.

This is not a Speech Commands classifier with a demo attached.

## The evidence rule (outranks everything else in this file)

Build machinery. Do not produce evidence.

- Every accuracy, latency, throughput or false-activation number must come from a
  committed JSON file under `results/`, written by a script in this repo, on a run
  a human executed.
- Until that run happens, the README cell says `PENDING` and nothing else.
- Never write a plausible-looking number into a README, docstring, comment or test.
- Never report latency without naming the device, runtime version and thread count.
- Never report a false-activation rate without its measurement duration.
- Never claim accent, dialect or speaker robustness. Speech Commands carries no
  demographic labels, so no such claim is supportable — see `DATASET.md`.
- If asked for a number that does not exist, say it is unmeasured and name the
  command that would produce it.

## Phase sequencing

Each phase lands on its own branch, tested and green, before the next begins.

1. **Core (this phase)** — `labels.py`, `audio.py`, `splits.py`, `streaming.py`.
   Pure Python: numpy and the standard library only. No torch.
2. **Dataset layer** — manifest construction, clip loading, the `torch.utils.data`
   dataset, augmentation wiring.
3. **Features** — log-mel front end, shared by training and streaming so the
   deployed feature path is the trained feature path.
4. **Model** — DS-CNN.
5. **Training** — multi-seed runs, checkpointing, `results/*.json` emission.
6. **Evaluation** — SNR sweep, held-out-noise evaluation, confusion matrices.
7. **Export and streaming daemon** — ONNX export, parity check against PyTorch,
   microphone daemon, false-activation measurement on long non-command audio.

## Invariants

- **Speaker disjointness.** Splits come from the shipped `validation_list.txt` and
  `testing_list.txt`, which partition by a hash of the speaker id. No random split,
  seeded or not. A speaker never appears in more than one split.
- **Background-noise disjointness.** The six `_background_noise_` recordings are
  partitioned by file across splits, deterministically and independent of file
  order. Every split gets at least one.
- **The seed controls unknown subsampling only.** The set of target-word clips in a
  split is identical across seeds.
- **Parse, do not guess.** A filename with no recoverable speaker id raises. A
  silently wrong speaker id defeats the disjointness check, which is the whole
  point of the split policy.
- **One windowing path.** `streaming.py` owns no model, no microphone and no clock.
  Posteriors and timestamps go in, detections come out. An offline replay of a
  recorded file exercises the identical code path as the live daemon, so the
  false-activation rate measured offline is the rate the daemon has.
- **Posteriors, not logits.** The trigger rejects inputs that do not sum to 1.
- **`_unknown_` and `_silence_` never fire.**
- **Refractory period.** Without a cooldown, one spoken word fires on every
  overlapping window containing it — roughly nine detections per utterance at a
  1.0 s window and 0.1 s hop — inflating any activation count by an order of
  magnitude.
- **No bare `except`.** A silently wrong split is worse than a crash.
- **No module-level mutable state.**
- **Paths.** `pathlib` throughout; never a literal `\` or `/` in a constructed
  path. Development is on Windows, deployment on Linux; the repo this replaces was
  broken by exactly that.

## Measurement notes

GPU execution is **not** assumed faster. At batch 1 with a model this small, kernel
launch overhead and host-to-device copies routinely exceed the compute, so ONNX
Runtime on CPU beating CUDA is a normal outcome, not an anomaly to explain away.

Latency is measured **end to end**, from microphone callback to detection, feature
extraction included. Never `model.forward` in isolation. Every latency record names
the device, the runtime version and the thread count.

## Working agreements

- Type hints on public functions.
- Docstrings explain *why* a decision was made and name the failure it guards
  against, not what the line does.
- `uv run pytest` and `uv run ruff check src tests` clean before every commit.
- A commit is not done until `git status --short` is clean. Green tests on your
  own disk mean nothing if the code under test is untracked: `.gitignore`
  patterns without a leading slash match at every level, and `data/` once
  swallowed the whole `src/sentinel_kws/data/` package while its tests committed
  fine. Run `git status` and confirm every new source file is staged.
- A milestone is not done until a fresh clone passes: `git clone . ../verify &&
  cd ../verify && uv sync --extra dev && uv run pytest`. Report that this ran.
- Never add attribution trailers to commit messages or PR descriptions.
