# Superseded records

Records kept as history. **Nothing here backs a current claim.** No README cell,
table or statement may cite a file in this directory.

`results.load_records` reads the top level of `results/` only, so nothing here is
rendered. A test pins that behaviour: it is deliberate, not an accident of the glob.

## Rules

- **Files here are never edited.** A record moves here unchanged, with `git mv`, so
  its history stays followable and its contents still say exactly what that run
  measured. A record that no longer validates is not repaired: repairing it would
  write numbers the run never produced.
- **A record moves here when current code no longer describes it.** Usually that
  means a schema change it cannot satisfy, or a measurement whose definition changed.
  Add an entry below saying why.
- **A record also moves here when a rerun covers everything it measured and more**,
  so the two cannot both sit in `results/` under one task.
- **Nothing moves back.** A superseded measurement is replaced by rerunning it
  under the current code.
- **One exception to "nothing here backs a claim":** a superseded record may be
  named as the *earlier run* in a statement that a current record reproduces it.
  It is never the source of a number. The number comes from the current record;
  the superseded one only shows that an earlier, independent run said the same.

## Index

### `snr-sweep_pytorch-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20260913.json`

Schema version 2, commit `7e58d92`. Superseded when the `snr-sweep` kind gained
`unknown_clips_by_snr`.

This record's `unknown_false_positive_by_snr` was measured on the **thinned**
test split's `_unknown_` clips. That set is too small for the rate to tell a trend
across SNR conditions from sampling error. The current kind measures the rate over
every `_unknown_` clip in the split, in a separate rejection pass, and stores the
denominator beside it. The record carries no count, so it cannot satisfy the
current kind.

Its `accuracy_by_snr` came from the same twelve-class composition the current code
evaluates. It is superseded with the rest of the record, because a record is one
run and is kept or replaced whole.

### `false-activation-musan-{speech,music,noise}_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261008.json`

Three records, commit `ec57ae3`, clean tree. Still valid under the current
`false-activation` kind; nothing in them is wrong. Superseded by the 2026-10-10
pass at commit `7bfc219`, which measured the same three subsets and added the music
subset split by its vocals annotation (`music-vocals`, `music-instrumental`,
`music-unannotated`), which these records cannot carry.

The 2026-10-10 records reproduce these exactly. For each subset,
`count_by_threshold` and the per-word counts (missing words read as zero) are equal
at every threshold, as are `audio_files`, `audio_seconds` and `scored_seconds`.
Both runs had the same archive MD5 and SHA-256, ONNX Runtime 1.30.0, 16 threads,
and the same CPU. The README states this and names these files as the earlier run.

### `false-activation-musan-{speech,music,noise,music-vocals,music-instrumental,music-unannotated}_onnxruntime-cpu_amd64-family-26-model-68-stepping-0-authenticamd_seed0_20261010.json`

Six records, commit `7bfc219`, clean tree, schema version 3. Still valid under the
current `false-activation` kind; nothing in them is wrong. Superseded by the
2026-10-14 pass at commit `679c0df`, which measured the same six subsets and wrote a
per-recording detail file (`results/detail/`) bound to its records by digest, which
these records cannot name.

The 2026-10-14 records reproduce these exactly. For each of the six subsets,
`count_by_threshold` and the per-word counts (missing words read as zero) are equal
at every threshold, as are `audio_files`, `audio_seconds` and `scored_seconds`.
Both runs had the same archive MD5 and SHA-256, input hash, config hash, ONNX
Runtime 1.30.0, 16 threads, and the same CPU. Speech, music and noise also equal the
2026-10-08 records above, so those three subsets have reproduced across three
passes; the three music groups, first measured on 2026-10-10, across two. The
README states this and names these files and the 2026-10-08 ones as the earlier runs.

### `false-activation-musan-music-heldout-music0-25_python_amd64-family-26-model-68-stepping-0-authenticamd_seed{0,1,2}_20261025.json`

Three records, commit `2abc2dd`, **dirty tree**. Still valid under the current
`false-activation-derived` kind: summed by `sentinel heldout` from a music run's
detail file, not measured by a false-activation run of their own. Superseded by
the 2026-10-26 reruns at commit `39f4cf7`,
clean tree, which measured the same thing.

The cause of the dirty flag: the run script called `sentinel report` before
`sentinel heldout`, and `report` rewrites the tracked `README.md`. Every record
written after it in that batch saw a modified tree.

The 2026-10-26 records reproduce these exactly. For each seed, `metrics` are equal
in full, as are the config hash, input hash, runtime versions and device. The only
differences are `git_commit`, `git_dirty`, `timestamp` and `duration_seconds`.
