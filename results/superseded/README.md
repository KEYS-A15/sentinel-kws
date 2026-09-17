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
- **Nothing moves back.** A superseded measurement is replaced by rerunning it
  under the current code.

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
