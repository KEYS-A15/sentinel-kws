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
- A detail file under `results/detail/` is evidence that nothing renders, not a
  side file. It is bound to its records by digest and checked against their sums
  (`detail.problems`). A number taken from it reaches the README only through a
  script that derives it and writes a record. Never compute one by hand.

### Provenance: what is checked, and the two holes that are not

A record names the commit and dirty state of the checkout. Two checks hold that
to the code that actually ran:

- **At write time**, every command that writes a record snapshots `HEAD` and the
  dirty state before it starts, and refuses to write if the record's provenance
  differs (`results.check_checkout_unmoved`). A branch switched mid-run once
  produced MUSAN records naming a commit that lacked the command that wrote them,
  with `git_dirty: false`. A refused run's measurement is lost; repeat it from a
  checkout that stays put.
- **In CI**, `sentinel checksum --check` refuses any record whose `git_commit` is
  not an ancestor of `HEAD` (`results.unreachable_commits`).

Known holes, closed by neither check:

1. **Switching away and back within one run.** `HEAD` and the tree are identical
   at start and end, so the guard passes, while code imported in between may have
   come from the other branch.
2. **A run started from an older commit on the same line of history.** It is an
   ancestor of `HEAD`, so CI passes, and nothing moved, so the guard passes, even
   if that commit predates the code the record implies.

Both are prevented by practice, not code: **never move the checkout while a
measurement is running** — no switch, checkout, stash, rebase, or edit to a
tracked file. Do parallel branch work in a separate `git worktree`, and ask before
touching the checkout if a run might be in flight.

`sentinel report` modifies a tracked file (`README.md`), so it runs only after every
measurement in a batch: a report mid-batch marks every later record dirty.

### A branch that carries records has immutable history

This is a constraint the evidence rule imposes on git workflow, not a quirk of
it. A record names a commit; rewriting that commit breaks the link; so once a
branch carries evidence, its history is never rewritten.

- **Before a branch has records,** rebase it freely.
- **After it has records,** never rebase, amend, squash or force-push it. Bring
  `main` in with `git merge main`.
- **Merge its PR with `--merge`** (`gh pr merge --merge`). Squash and rebase merging
  both write new SHAs onto `main`, so the records' commits leave `main`'s history.

A rebase of a branch carrying records once left nine MUSAN records naming commits
in no history; `checksum --check` caught it. Never repair that by rewriting the
records to name new SHAs: that is editing committed evidence. Restore the old
history from the reflog and merge instead.

## Phase sequencing

Each phase lands on its own branch, tested and green, before the next begins.

1. **Core** *(done)* — `labels.py`, `audio.py`, `splits.py`, `streaming.py`.
   Pure Python: numpy and the standard library only. No torch.
2. **Dataset layer** *(done)* — `config.py`, `data/wavio.py`, `data/cache.py`,
   `data/sampling.py`, `data/dataset.py`. Waveform cache, sampling policy, and a
   thin `torch.utils.data` wrapper.
3. **Features** *(done)* — `features/mel_numpy.py` (canonical, on device) and
   `features/mel_torch.py` (batched, for training), held together by a parity
   test so the deployed feature path is the trained feature path.
4. **Model (next)** — DS-CNN.
5. **Training** — multi-seed runs, checkpointing, `results/*.json` emission.
6. **Evaluation** — SNR sweep, held-out-noise evaluation, confusion matrices.
7. **Export and streaming daemon** — ONNX export, parity check against PyTorch,
   microphone daemon, false-activation measurement on long non-command audio.

## Invariants

- **Speaker disjointness.** Splits come from the shipped `validation_list.txt` and
  `testing_list.txt`, which partition by a hash of the speaker id. No random split,
  seeded or not. A speaker never appears in more than one split.
- **Background-noise disjointness.** The six `_background_noise_` recordings are
  partitioned by file across splits, two per split, by the explicit table in
  `splits.BACKGROUND_ASSIGNMENT`. Six files is an enumeration, not a sample: a
  hashed partition gave 4/1/1 and left the SNR sweep measuring one exercise bike.
  An archive whose background set is not those six raises, naming the files.
- **The seed controls unknown subsampling only.** The set of target-word clips in a
  split is identical across seeds.
- **Train keeps the whole unknown pool; val and test are thinned once.** Train
  draws its tenth fresh each epoch, so a run sees a different slice of the 25
  non-target words every epoch instead of the same slice thirty times. Val and
  test are fixed sets — an evaluation set that moves between runs is not one.
- **Sampling produces a plan; rendering is a pure function of it.** Every random
  choice — the unknown draw, the shift, the noise recording, its offset, the SNR,
  the silence gain — is resolved into an `Example` up front. A val or test plan is
  a pure function of `(manifest, eval seed, split, snr)` and the builder has no
  `epoch` parameter, so an epoch cannot reach the evaluation set.
- **Noise is drawn per split.** A plan is built against one split's
  `BackgroundBank` and re-checked against that split's recordings before it is
  returned. Held-out noise leaking into training is invisible in the resulting
  numbers, which simply come out better than they should.
- **One front end, two implementations.** `mel_numpy` is canonical; `mel_torch`
  mirrors it and converts its filterbank rather than rebuilding one. Both compute
  in float64 and emit float32, and a parity test pins them together. The DS-CNN
  reference uses MFCCs and this project uses log-mel deliberately — a gap against
  that baseline is a different front end, not a bug.
- **Nothing hardcodes a config value.** `n_fft`, ratios and SNR ranges come from
  `configs/base.yaml` through `config.py`, which raises on both a missing and an
  unknown key.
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

Latency is never `model.forward` in isolation; feature extraction is always inside it.
The committed latency records are per window in offline replay, **not** microphone
callback to detection: no record measures that yet, and nothing may say one does.
Records from commit `5a64174` on time features, runtime and trigger, with the window
slice outside the timer; earlier ones had the slice, a view, inside it. Every latency
record names the device, the runtime version and the thread count.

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
  cd ../verify && uv sync --extra dev --extra train && uv run pytest`. Report
  that this ran.
- Never commit `.python-version`. It is a local pin; committed, it overrides the
  CI version matrix and every leg silently collapses to one version. The tell is
  `Removed virtual environment` in a uv log.
- Never add attribution trailers to commit messages or PR descriptions.