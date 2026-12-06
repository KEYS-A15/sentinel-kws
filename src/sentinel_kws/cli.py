"""Console entry point. The only place a results file is written.

`train` and `eval` do the measuring through :mod:`sentinel_kws.train`, which returns
numbers and writes nothing. This module attaches provenance and calls
:func:`~sentinel_kws.results.write_record`. One writer means the provenance
collection -- the git SHA, the dirty flag, the config body, the input hash, the
device -- cannot be forgotten in a second copy of it, and it is what makes the
evidence rule in `CLAUDE.md` a property of the code rather than of whoever ran it.

Torch is imported inside the subcommands that need it, not at module scope.
`sentinel data cache` decodes WAVs with numpy and must run on a machine with no
training stack, and `sentinel --help` should not pay a multi-second torch import to
print a paragraph.
"""

from __future__ import annotations

import argparse
import dataclasses
import difflib
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from sentinel_kws import __version__, reporting, results
from sentinel_kws.config import (
    Config,
    load_config,
    to_mapping,
    variant_suffix,
)
from sentinel_kws.data.half_split import DEFAULT_MANIFEST as DEFAULT_HALVES_SPLIT
from sentinel_kws.data.music_split import DEFAULT_MANIFEST as DEFAULT_MUSIC_SPLIT
from sentinel_kws.labels import LABELS
from sentinel_kws.splits import DatasetSplits, build_splits, manifest_hash, summarize

#: Where records land unless `--results-dir` says otherwise. The flag itself is
#: passed to `build_provenance`, so the directory written to is the directory the
#: dirty check leaves out; they cannot come to name different places.
DEFAULT_RESULTS_DIR = results.DEFAULT_RESULTS_DIR

#: Where checkpoints land. Gitignored: a `.pt` is regenerable from a seed and a
#: commit, and the record that cites it is what has to be committed.
DEFAULT_CHECKPOINT_DIR = Path("checkpoints")

#: The file `sentinel report` renders the results tables into.
DEFAULT_README = Path("README.md")

#: Config sections that must agree between a checkpoint and the config an
#: evaluation is run under. `eval` and `train` may legitimately differ -- a sweep
#: gains a condition, a rerun changes nothing about the model -- but these three
#: decide the graph and what it is fed, and a disagreement there means the numbers
#: describe a model that was never trained.
MODEL_SECTIONS = ("data", "features", "model")


def _splits_for(config: Config) -> DatasetSplits:
    return build_splits(
        config.data.root_path,
        seed=config.data.seed,
        unknown_ratio=config.data.unknown_ratio,
    )


def _variant(checkpoint: Any, config: Config) -> str | None:
    """The variant the checkpoint and `--config` both name, or None after saying why.

    Not covered by `--allow-config-drift`: the record takes its config, and so its
    task, from `--config` while its numbers come from the checkpoint, so a mismatch
    files one model's numbers under the other's name.
    """
    trained = variant_suffix(to_mapping(checkpoint.config))
    given = variant_suffix(to_mapping(config))
    if trained != given:
        print(
            f"error: the checkpoint is variant {trained or 'baseline'!r} and "
            f"{config.source} is {given or 'baseline'!r}; run it under the config "
            "that trained it",
            file=sys.stderr,
        )
        return None
    return trained


def _export_of(runtime: Any, args: argparse.Namespace) -> bool:
    """Whether `--onnx` was exported from `--checkpoint`, by the digest `export_onnx`
    stamped into it.

    The numbers come from the graph and the record's name and config from the
    checkpoint, so a baseline export run beside a variant checkpoint would publish
    the baseline's rates as the variant's.
    """
    import hashlib

    stamped = runtime.metadata.get("checkpoint_sha256")
    actual = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    if stamped != actual:
        print(
            f"error: {args.onnx} was exported from a checkpoint hashing "
            f"{str(stamped)[:12]}, not {args.checkpoint} ({actual[:12]}); export this "
            "checkpoint with `sentinel export`",
            file=sys.stderr,
        )
        return False
    return True


def _device_info(backend: str) -> Any:
    """Provenance for the hardware this process is actually on.

    The description comes from the machine, never from a flag or a placeholder:
    `CLAUDE.md` requires every timing to name its device, and a record that says
    "cpu" is a record nobody can compare against another machine. The thread count
    is read from torch rather than assumed, because it is what the measurement
    actually used.
    """
    import torch

    return results.DeviceInfo(
        description=results.describe_cpu(),
        backend=backend,
        threads=int(torch.get_num_threads()),
    )


def _write(
    record: results.ResultRecord, args: argparse.Namespace, measured: bool = True
) -> Path:
    """The one place a command writes a record, after checking the checkout held still.

    `measured=False` only for a record carrying an earlier run's provenance rather
    than this process's (`reproduce`): its commit is that run's, by design.
    """
    if measured:
        results.check_checkout_unmoved(args.git_at_start, record)
    path = results.write_record(record, Path(args.results_dir), overwrite=args.overwrite)
    print(f"wrote {path}")
    return path


# --- sentinel data cache ------------------------------------------------------


#: Units for the cache's long phases; the archive is read in bytes.
_CACHE_PHASE_UNITS = {
    "hashing archive": ("GB", 1e9),
    "reading archive members": ("GB", 1e9),
    "decoding clips": ("clips", 1.0),
    "hashing stored clips": ("clips", 1.0),
}


def _cmd_data_cache(args: argparse.Namespace) -> int:
    from sentinel_kws.data.cache import build_cache, verify_cache
    from sentinel_kws.progress import Phases

    config = load_config(args.config)
    splits = _splits_for(config)
    phases = Phases(_CACHE_PHASE_UNITS)

    if args.verify:
        # Deliberate and off the hot path: this reads every stored byte, which is
        # why no `train` or `eval` run pays for it.
        from sentinel_kws.data.cache import default_archive_path

        try:
            problems, warnings = verify_cache(
                args.cache_dir, archive=default_archive_path(splits), progress=phases
            )
        finally:
            phases.close()
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if problems:
            return 1
        if warnings:
            print(f"cache at {args.cache_dir}: no recorded digest disagrees")
        else:
            print(f"cache at {args.cache_dir} matches the digests written at build time")
        return 0
    for name, summary in summarize(splits).items():
        print(f"{name:>5}: {summary['clips']:>7} clips  {summary['speakers']:>5} speakers")

    try:
        index = build_cache(
            splits,
            args.cache_dir,
            sample_rate=config.data.sample_rate,
            clip_samples=config.data.clip_samples,
            force=args.force,
            progress=phases,
        )
    finally:
        phases.close()
    print(index)
    return 0


def _cmd_data_musan_split(args: argparse.Namespace) -> int:
    """Write the MUSAN music split manifest from the archive.

    One MD5-checked pass over the archive, decoding but running no model: the rule
    reads each track's artist, genres and length (`data.music_split`). Writes nothing
    the manifest's own checks refuse, and never replaces a manifest that differs
    without --replace: records name the manifest by digest, and a silently changed
    split would leave them describing an experiment nobody ran.
    """
    from pathlib import PurePosixPath

    from sentinel_kws.data import musan, music_split

    config = load_config(args.config)
    archive = musan.MusanArchive(args.archive)
    lengths = {
        r.name: r.samples.size
        for r in archive.recordings(config.data.sample_rate)
        if r.subset == "music"
    }
    # All three are set by the exhausted generator above, or it raised.
    assert archive.artists is not None and archive.genres is not None
    assert archive.sha256 is not None
    tracks = []
    for member, samples in lengths.items():
        stem = PurePosixPath(member).stem
        tracks.append(
            music_split.Track(
                id=stem,
                member=member,
                artist=archive.artists.get(stem),
                genres=archive.genres.get(stem),
                samples=samples,
            )
        )
    manifest = music_split.build(tracks, archive.sha256)
    if found := music_split.problems(manifest):
        for problem in found:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    payload = music_split.encode(manifest)
    output = Path(args.output)
    if output.exists() and output.read_bytes().replace(b"\r\n", b"\n") != payload:
        if not args.replace:
            print(
                f"error: {output} exists and is not the split this archive gives; pass "
                "--replace to replace it. Records name it by digest.",
                file=sys.stderr,
            )
            return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    for side in music_split.SPLITS:
        rows = [r for r in manifest["tracks"] if r["split"] == side]
        hours = sum(r["samples"] for r in rows) / config.data.sample_rate / 3600
        artists = len({r["canonical_artist"] for r in rows if r["canonical_artist"]})
        print(f"{side:>8}: {len(rows):>4} tracks  {artists:>3} artists  {hours:6.2f} h")
    print(f"wrote {output}")
    return 0


def _cmd_data_musan_halves(args: argparse.Namespace) -> int:
    """Write the MUSAN speech and noise dev/eval split manifest from the archive.

    One MD5-checked pass over the archive, running no model: the rule reads each
    recording's source, its LibriVox language or Sound Bible recorder, and its length
    (`data.half_split`). Never replaces a manifest that differs without --replace,
    for the reason `musan-split` does not: records name it by digest.
    """
    from sentinel_kws.data import half_split, musan

    config = load_config(args.config)
    archive = musan.MusanArchive(args.archive)
    lengths = {
        r.name: r.samples.size
        for r in archive.recordings(config.data.sample_rate)
        if r.subset in half_split.SUBSETS
    }
    assert archive.sidecars is not None and archive.sha256 is not None
    items = half_split.items_of(
        lengths,
        archive.sidecars[half_split.LIBRIVOX_ANNOTATIONS],
        archive.sidecars[half_split.SOUND_BIBLE_LICENSE],
    )
    for block, why in half_split.parse_sound_bible(
        archive.sidecars[half_split.SOUND_BIBLE_LICENSE]
    )[1].items():
        print(f"excluded: {block} is a misaligned LICENSE block ({why})")
    manifest = half_split.build(items, archive.sha256)
    if found := half_split.problems(manifest):
        for problem in found:
            print(f"error: {problem}", file=sys.stderr)
        return 1
    payload = half_split.encode(manifest)
    output = Path(args.output)
    if output.exists() and output.read_bytes().replace(b"\r\n", b"\n") != payload:
        if not args.replace:
            print(
                f"error: {output} exists and is not the split this archive gives; pass "
                "--replace to replace it. Records name it by digest.",
                file=sys.stderr,
            )
            return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(payload)
    for subset in half_split.SUBSETS:
        for half in half_split.HALVES:
            rows = [
                r
                for r in manifest["recordings"]
                if r["subset"] == subset and r["split"] == half
            ]
            hours = sum(r["samples"] for r in rows) / config.data.sample_rate / 3600
            units = len({r["unit"] for r in rows if r["unit"]})
            print(f"{subset:>6} {half:>8}: {len(rows):>4} files {units:>3} units {hours:.1f}h")
    print(f"wrote {output}")
    return 0


def _cmd_data_music_bank(args: argparse.Namespace) -> int:
    """Decode the music split's train tracks into the cache, for the music variant.

    One MD5-checked pass over the archive. Only train tracks are written; the index
    goes last and names the manifest by digest (`data.music_bank`).
    """
    from sentinel_kws.data import musan, music_bank
    from sentinel_kws.progress import Progress

    config = load_config(args.config)
    bar = Progress("music bank", total=0, unit="tracks")

    def progress(done: int, total: int) -> None:
        bar.total = total
        bar.update(done)

    try:
        index = music_bank.build(
            musan.MusanArchive(args.archive),
            args.split,
            Path(args.cache_dir) / music_bank.DIRNAME,
            config.data.sample_rate,
            config.data.clip_samples,
            progress=progress,
        )
    finally:
        bar.close()
    print(f"wrote {index}")
    return 0


# --- sentinel train -----------------------------------------------------------


def _cmd_train(args: argparse.Namespace) -> int:
    from sentinel_kws.data.cache import WaveformCache
    from sentinel_kws.progress import Progress
    from sentinel_kws.train.loop import train_one_seed

    config = load_config(args.config)
    splits = _splits_for(config)
    cache = WaveformCache.open(
        args.cache_dir, splits, config.data.sample_rate, config.data.clip_samples
    )
    seed = config.train.seeds[0] if args.seed is None else args.seed
    music = None
    if config.augment.music_unknown_share:
        from sentinel_kws.data.music_bank import DIRNAME, MusicBank

        music = MusicBank.open(
            Path(args.cache_dir) / DIRNAME, args.music_split, config.data.sample_rate
        )
    print(f"seed {seed}: {config.train.epochs} epochs over {len(splits.clips['train'])} clips")

    # One bar over the whole run's optimizer steps, pinned below the epoch lines:
    # the ETA that matters is the run's, and each epoch's metrics stay in the
    # scrollback as a line of their own, which the bar never overwrites.
    bar = Progress("train", total=0, unit="steps")

    def on_step(step: int, total: int) -> None:
        bar.total = total
        bar.update(step)

    def on_epoch(stats: Any) -> None:
        mark = " *" if stats.improved else ""
        bar.write(
            f"epoch {stats.epoch:>3}  lr {stats.learning_rate:.2e}  "
            f"train loss {stats.train_loss:.4f} acc {stats.train_accuracy:.4f}  "
            f"val loss {stats.val_loss:.4f} acc {stats.val_accuracy:.4f}  "
            f"{stats.seconds:.1f}s{mark}"
        )

    try:
        result = train_one_seed(
            config,
            splits,
            cache,
            seed=seed,
            checkpoint_dir=None if args.no_checkpoint else args.checkpoint_dir,
            device=args.device,
            workers=args.workers,
            deterministic=not args.no_deterministic,
            on_epoch=on_epoch,
            on_step=on_step,
            music=music,
        )
    finally:
        bar.close()
    print(f"best epoch {result.best_epoch}, checkpoint {result.checkpoint_path}")

    record = results.ResultRecord(
        kind=results.KIND_ACCURACY.name,
        task=reporting.TASK_ACCURACY + variant_suffix(to_mapping(config)),
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=result.input_hash,
            device=_device_info(f"pytorch-{args.device}"),
            seeds=(seed,),
            backend_package="torch",
            results_dir=args.results_dir,
        ),
        duration_seconds=result.duration_seconds,
        metrics=result.metrics(),
        notes=args.notes,
    )
    _write(record, args)
    return 0


# --- sentinel eval ------------------------------------------------------------


def _evaluation_setup(args: argparse.Namespace) -> tuple[Any, ...] | None:
    """What `eval` and `confusion` both evaluate with, or None after saying why not.

    One copy, so the two commands cannot come to load a checkpoint, refuse a
    drifted config or open the split's noise differently.
    """
    from sentinel_kws.data.cache import BackgroundBank, WaveformCache
    from sentinel_kws.features.mel_torch import LogMelSpectrogram
    from sentinel_kws.train.checkpoint import config_matches, load_checkpoint

    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint)
    drifted = [s for s in config_matches(checkpoint, config) if s in MODEL_SECTIONS]
    if drifted:
        print(
            f"error: {args.checkpoint} was trained under a different {drifted} "
            f"section than {config.source}. Evaluating it would report numbers for a "
            "model that was never trained. Re-run with the config that trained it, "
            "or pass --allow-config-drift if you know why they differ.",
            file=sys.stderr,
        )
        if not args.allow_config_drift:
            return None
    variant = _variant(checkpoint, config)
    if variant is None:
        return None

    splits = _splits_for(config)
    cache = WaveformCache.open(
        args.cache_dir, splits, config.data.sample_rate, config.data.clip_samples
    )
    backgrounds = BackgroundBank.open(cache.directory, splits, args.split)
    front_end = LogMelSpectrogram(config.features, config.data.sample_rate)
    return config, checkpoint, variant, splits, cache, backgrounds, front_end


def _cmd_eval(args: argparse.Namespace) -> int:
    from sentinel_kws.train.evaluate import format_confusion, snr_sweep, sweep_metrics

    setup = _evaluation_setup(args)
    if setup is None:
        return 2
    config, checkpoint, variant, splits, cache, backgrounds, front_end = setup

    clock = time.perf_counter()

    def progress(result: Any) -> None:
        print(f"{result.condition:>6} dB  top-1 {result.top1:.4f}", flush=True)

    def rejection_progress(result: Any) -> None:
        print(
            f"{result.condition:>6} dB  _unknown_ false positives "
            f"{result.unknown_false_positive_rate:.4f} of {result.unknown_examples}",
            flush=True,
        )

    sweeps = {}
    for rejection, report in ((False, progress), (True, rejection_progress)):
        sweeps[rejection] = snr_sweep(
            checkpoint.model,
            front_end,
            config,
            splits,
            cache,
            backgrounds,
            split=args.split,
            device=args.device,
            workers=args.workers,
            progress=report,
            rejection=rejection,
        )
    sweep = sweeps[False]
    duration = time.perf_counter() - clock

    clean = sweep.get("clean")
    if clean is not None:
        print("\nper-class accuracy (clean):")
        for label, accuracy in clean.per_class_accuracy.items():
            print(f"  {label:>10}  {accuracy}")
        print("\nconfusion matrix (clean), rows are the true class:")
        print(format_confusion(clean))

    record = results.ResultRecord(
        kind=results.KIND_SNR_SWEEP.name,
        task=reporting.TASK_SNR_SWEEP + variant,
        provenance=results.build_provenance(
            config=to_mapping(config),
            # The manifest alone does not identify an evaluation pass: the split and
            # the eval seed decide which clips and which noise offsets it saw, and the
            # rejection pass reads unknown clips the thinned manifest does not list.
            input_hash=results.hash_mapping(
                {
                    "manifest_hash": manifest_hash(splits),
                    "unknown_pool": [e.key for e in splits.unthinned_unknown(args.split)],
                    "split": args.split,
                    "eval_seed": config.data.seed,
                    "conditions": sorted(sweep),
                }
            ),
            device=_device_info(f"pytorch-{args.device}"),
            seeds=(checkpoint.seed,),
            backend_package="torch",
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=sweep_metrics(sweep, sweeps[True]),
        notes=args.notes or f"{args.split} split, checkpoint epoch {checkpoint.epoch}",
    )
    _write(record, args)
    return 0


# --- sentinel confusion ---------------------------------------------------------


def _cmd_confusion(args: argparse.Namespace) -> int:
    """One clean pass over the split's twelve-class plan, recorded as its matrix.

    The plan `sentinel train` evaluates test on: same builder, eval seed and
    condition, so the matrix's trace over its sum must reproduce that seed's
    `accuracy` record, and `reporting` refuses to render it if it does not. Not a
    flag on `eval`, which writes an `snr-sweep` record, and a second one at a seed
    that already has one is refused at render time.
    """
    from sentinel_kws.train.evaluate import evaluate_split, format_confusion

    setup = _evaluation_setup(args)
    if setup is None:
        return 2
    config, checkpoint, variant, splits, cache, backgrounds, front_end = setup

    clock = time.perf_counter()
    result = evaluate_split(
        checkpoint.model,
        front_end,
        config,
        splits,
        cache,
        backgrounds,
        split=args.split,
        snr_db=None,
        device=args.device,
        workers=args.workers,
    )
    duration = time.perf_counter() - clock
    print(f"top-1 {result.top1:.4f} over {result.examples} clips")
    print(format_confusion(result))

    record = results.ResultRecord(
        kind=results.KIND_CONFUSION.name,
        task=reporting.TASK_CONFUSION + variant,
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=results.hash_mapping(
                {
                    "manifest_hash": manifest_hash(splits),
                    "split": args.split,
                    "eval_seed": config.data.seed,
                    "condition": result.condition,
                }
            ),
            device=_device_info(f"pytorch-{args.device}"),
            seeds=(checkpoint.seed,),
            backend_package="torch",
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics={
            "split": args.split,
            "condition": result.condition,
            "labels": list(LABELS),
            "confusion": result.confusion.tolist(),
        },
        notes=args.notes or f"{args.split} split, checkpoint epoch {checkpoint.epoch}",
    )
    _write(record, args)
    return 0


# --- sentinel export -----------------------------------------------------------


def _cmd_export(args: argparse.Namespace) -> int:
    """Export a checkpoint to ONNX and check it against PyTorch.

    Writes one `export-parity` record on success. On a parity failure, writes
    nothing and returns 1: a failing export is a finding, not something to loosen
    the tolerance around.
    """
    from sentinel_kws.export import (
        DEFAULT_OPSET,
        DEFAULT_PARITY_SEED,
        DEFAULT_PARITY_TOLERANCE,
        check_parity,
        export_onnx,
        parity_inputs,
    )
    from sentinel_kws.features.mel_numpy import num_frames
    from sentinel_kws.replay import stream_config_from
    from sentinel_kws.train.checkpoint import load_checkpoint

    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint.config
    stream = stream_config_from(config)
    n_frames = num_frames(stream.window_samples, config.features)
    opset = DEFAULT_OPSET if args.opset is None else args.opset
    tolerance = DEFAULT_PARITY_TOLERANCE if args.tolerance is None else args.tolerance

    clock = time.perf_counter()
    output = export_onnx(
        checkpoint, args.checkpoint, n_frames=n_frames, output=args.output, opset=opset
    )
    inputs = parity_inputs(
        config.features,
        config.data.sample_rate,
        stream.window_samples,
        seed=DEFAULT_PARITY_SEED,
    )
    parity = check_parity(checkpoint.model, output, inputs, tolerance=tolerance)
    duration = time.perf_counter() - clock

    print(f"wrote {output}")
    print(
        f"parity over {parity.windows} input(s): max abs diff {parity.max_abs_diff:.3g} "
        f"(tolerance {parity.tolerance:.3g})"
    )
    if not parity.passed:
        print(
            f"error: {output} disagrees with {args.checkpoint} by "
            f"{parity.max_abs_diff:.3g}, over tolerance {parity.tolerance:.3g}. This "
            "is a finding, not something to loosen the tolerance around.",
            file=sys.stderr,
        )
        return 1

    record = results.ResultRecord(
        kind=results.KIND_EXPORT_PARITY.name,
        task=reporting.TASK_EXPORT_PARITY + variant_suffix(to_mapping(config)),
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=results.hash_mapping(
                {"n_frames": n_frames, "windows": parity.windows, "seed": DEFAULT_PARITY_SEED}
            ),
            device=_device_info("onnxruntime-cpu"),
            seeds=(checkpoint.seed,),
            backend_package="onnxruntime",
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics={"max_abs_diff": parity.max_abs_diff, "windows": parity.windows},
        notes=args.notes
        or f"opset {opset}, tolerance {tolerance:.3g}, checkpoint {args.checkpoint}",
    )
    _write(record, args)
    return 0


# --- sentinel latency ------------------------------------------------------------


def _cmd_latency(args: argparse.Namespace) -> int:
    """Replay synthetic noise through a runtime and record per-window latency.

    Feature extraction and the trigger's decision on it are both inside the timed
    region, via `replay.replay_waveform` -- never `model.forward` alone, which
    would miss the cost the live callback actually pays on every window.
    """
    import numpy as np

    from sentinel_kws import export
    from sentinel_kws.replay import percentile_ms, replay_waveform, stream_config_from
    from sentinel_kws.train.checkpoint import load_checkpoint

    if args.runtime == "onnxruntime" and args.onnx is None:
        print("error: --onnx is required with --runtime onnxruntime", file=sys.stderr)
        return 2

    checkpoint = load_checkpoint(args.checkpoint)
    config = checkpoint.config
    stream = stream_config_from(config)

    if args.runtime == "pytorch":
        import torch

        torch.set_num_threads(args.threads)
        runtime = export.PyTorchRuntime(checkpoint.model)
        backend, backend_package = "pytorch-cpu", "torch"
        task = reporting.TASK_LATENCY_PYTORCH
    else:
        runtime = export.OnnxRuntime(args.onnx, threads=args.threads)
        if not _export_of(runtime, args):
            return 2
        backend, backend_package = "onnxruntime-cpu", "onnxruntime"
        task = reporting.TASK_LATENCY_ONNX

    rng = np.random.default_rng(args.seed)
    samples = int(round(args.seconds * config.data.sample_rate))
    waveform = (0.1 * rng.standard_normal(samples)).astype(np.float32)

    clock = time.perf_counter()
    replayed = replay_waveform(
        waveform, config.data.sample_rate, config.features, stream, runtime
    )
    duration = time.perf_counter() - clock

    if not replayed.window_seconds:
        print(
            f"error: {args.seconds}s of synthetic audio is shorter than one "
            f"{stream.window_seconds}s window",
            file=sys.stderr,
        )
        return 2

    metrics = {
        "p50_ms": percentile_ms(replayed.window_seconds, 50),
        "p95_ms": percentile_ms(replayed.window_seconds, 95),
        "p99_ms": percentile_ms(replayed.window_seconds, 99),
        "windows": replayed.window_count,
    }
    device = results.DeviceInfo(
        description=results.describe_cpu(), backend=backend, threads=args.threads
    )
    record = results.ResultRecord(
        kind=results.KIND_LATENCY.name,
        task=task + variant_suffix(to_mapping(config)),
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=results.hash_mapping(
                {
                    "kind": "synthetic-noise",
                    "seconds": args.seconds,
                    "sample_rate": config.data.sample_rate,
                    "seed": args.seed,
                }
            ),
            device=device,
            seeds=(checkpoint.seed,),
            backend_package=backend_package,
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=metrics,
        notes=args.notes,
    )
    _write(record, args)
    print(
        f"p50 {metrics['p50_ms']:.2f} ms  p95 {metrics['p95_ms']:.2f} ms  "
        f"over {metrics['windows']} windows"
    )
    return 0


# --- sentinel false-activation ----------------------------------------------------


def _streaming_setup(args: argparse.Namespace) -> tuple[Any, ...] | None:
    """What the streaming measurements run with: config, checkpoint, variant, runtime
    and backend names, or None after saying why not.

    One copy, so `false-activation`, `detection` and their policy-grid forms cannot
    come to load a model differently.
    """
    from sentinel_kws import export
    from sentinel_kws.train.checkpoint import config_matches, load_checkpoint

    if args.runtime == "onnxruntime" and args.onnx is None:
        print("error: --onnx is required with --runtime onnxruntime", file=sys.stderr)
        return None
    config = load_config(args.config)
    checkpoint = load_checkpoint(args.checkpoint)
    drifted = [s for s in config_matches(checkpoint, config) if s in MODEL_SECTIONS]
    if drifted and not args.allow_config_drift:
        print(
            f"error: {args.checkpoint} was trained under a different {drifted} section "
            f"than {config.source}; pass --allow-config-drift if you know why",
            file=sys.stderr,
        )
        return None
    variant = _variant(checkpoint, config)
    if variant is None:
        return None

    if args.runtime == "pytorch":
        import torch

        torch.set_num_threads(args.threads)
        runtime: Any = export.PyTorchRuntime(checkpoint.model)
        backend, backend_package = "pytorch-cpu", "torch"
    else:
        runtime = export.OnnxRuntime(args.onnx, threads=args.threads)
        if not _export_of(runtime, args):
            return None
        backend, backend_package = "onnxruntime-cpu", "onnxruntime"
    return config, checkpoint, variant, runtime, backend, backend_package


def _cmd_false_activation(args: argparse.Namespace) -> int:
    """Replay MUSAN through a runtime at every configured threshold, per subset.

    Inference runs once per recording (`replay.window_posteriors`); the trigger is
    then replayed at each threshold of `eval.threshold_sweep`
    (`replay.activations_by_threshold`). One record per subset, all written only
    after the archive's MD5 has matched the publisher's -- which is known only once
    the last recording has been read.

    The music subset is also recorded split by its vocals annotation
    (`musan.MUSIC_GROUPS`), each group with its own duration and per-word counts.
    Whether a word fires as often on instrumental tracks as on sung ones is what
    separates a word being heard from a decision boundary music walks through, and
    a total cannot say which.

    The model comes from the checkpoint; the stream settings and the sweep come from
    `--config`, like `sentinel eval`. A checkpoint trained under different data,
    features or model sections is refused: its numbers would describe a model that
    was never trained.
    """
    import dataclasses
    from collections import Counter
    from pathlib import PurePosixPath

    from sentinel_kws import detail, streaming
    from sentinel_kws.data import musan
    from sentinel_kws.data.wavio import int16_to_float32
    from sentinel_kws.labels import TARGET_WORDS
    from sentinel_kws.replay import (
        activations_by_threshold,
        stream_config_from,
        window_posteriors,
    )

    if args.half is not None:
        return _cmd_policy_false_activation(args)
    setup = _streaming_setup(args)
    if setup is None:
        return 2
    config, checkpoint, variant, runtime, backend, backend_package = setup

    archive = musan.MusanArchive(args.archive)

    stream = stream_config_from(config)
    thresholds = [float(t) for t in config.eval.threshold_sweep]
    labels = [results.threshold_label(t) for t in thresholds]

    def blank() -> dict[str, Any]:
        return {
            "files": 0,
            "samples": 0,
            "scored": 0.0,
            "seconds": 0.0,
            "counts": dict.fromkeys(labels, 0),
            "fired": {label: Counter() for label in labels},
        }

    def add(entry: dict[str, Any], part: dict[str, Any]) -> None:
        for key in ("files", "samples", "scored", "seconds"):
            entry[key] += part[key]
        for label in labels:
            entry["counts"][label] += part["counts"][label]
            entry["fired"][label].update(part["fired"][label])

    tally = {subset: blank() for subset in musan.SUBSETS}
    # Per music track, grouped only after the pass: the ANNOTATIONS saying which
    # tracks have vocals are read from the same stream, in archive order.
    music_parts: list[tuple[str, dict[str, Any]]] = []
    # Every recording's detail row, finished after the pass for the same reason.
    rows: list[dict[str, Any]] = []
    windows = 0
    inference_seconds = trigger_seconds = 0.0

    for done, recording in enumerate(archive.recordings(config.data.sample_rate), 1):
        start = time.perf_counter()
        times, posteriors = window_posteriors(
            int16_to_float32(recording.samples),
            config.data.sample_rate,
            config.features,
            stream,
            runtime,
        )
        inferred = time.perf_counter()
        swept = activations_by_threshold(times, posteriors, stream, thresholds)
        finished = time.perf_counter()

        windows += len(times)
        inference_seconds += inferred - start
        trigger_seconds += finished - inferred
        part = blank()
        part["files"] = 1
        part["samples"] = recording.samples.size
        part["scored"] = streaming.scored_seconds(recording.samples.size, stream)
        part["seconds"] = finished - start
        for threshold, label in zip(thresholds, labels, strict=True):
            part["counts"][label] = len(swept[threshold])
            part["fired"][label].update(d.label for d in swept[threshold])
        add(tally[recording.subset], part)
        if recording.subset == "music":
            music_parts.append((recording.name, part))
        rows.append(
            detail.recording_row(
                name=recording.name,
                subset=recording.subset,
                group=None,
                genres=None,
                samples=recording.samples.size,
                scored_seconds=part["scored"],
                posteriors=posteriors,
                detections={
                    label: swept[threshold]
                    for threshold, label in zip(thresholds, labels, strict=True)
                },
            )
        )
        if done % 50 == 0:
            print(f"{done} recordings, {windows} windows", flush=True)

    # Reached only if the MD5 matched: the generator raises after its last
    # recording otherwise, and nothing below has run.
    for name, part in music_parts:
        group = f"music-{archive.music_group(name)}"
        add(tally.setdefault(group, blank()), part)
    assert archive.genres is not None  # set by the exhausted generator above
    for row in rows:
        if row["subset"] == "music":
            row["group"] = archive.music_group(row["name"])
            row["genres"] = archive.genres.get(PurePosixPath(row["name"]).stem)
    empty = [s for s in musan.RECORDED_SUBSETS if s not in tally or tally[s]["scored"] <= 0]
    if empty:
        print(
            f"error: no scored audio in subset(s) {empty}; this archive is not MUSAN "
            "as published, and a rate over no audio is not a rate",
            file=sys.stderr,
        )
        return 1

    device = results.DeviceInfo(
        description=results.describe_cpu(), backend=backend, threads=args.threads
    )
    records = []
    for subset in musan.RECORDED_SUBSETS:
        entry = tally[subset]
        records.append(
            results.ResultRecord(
                kind=results.KIND_FALSE_ACTIVATION.name,
                task=reporting.false_activation_task(subset) + variant,
                provenance=results.build_provenance(
                    config=to_mapping(config),
                    input_hash=results.hash_mapping(
                        {
                            "corpus": musan.CORPUS,
                            "version": musan.VERSION,
                            "archive_sha256": archive.sha256,
                            "subset": subset,
                        }
                    ),
                    device=device,
                    seeds=(checkpoint.seed,),
                    backend_package=backend_package,
                    results_dir=args.results_dir,
                ),
                duration_seconds=entry["seconds"],
                metrics={
                    "audio_corpus": musan.CORPUS,
                    "audio_subset": subset,
                    "audio_version": musan.VERSION,
                    "audio_archive_md5": archive.md5,
                    "audio_archive_sha256": archive.sha256,
                    "audio_files": entry["files"],
                    "audio_seconds": entry["samples"] / config.data.sample_rate,
                    "scored_seconds": entry["scored"],
                    "threshold": stream.threshold,
                    "count_by_threshold": entry["counts"],
                    # Every command word, zeros included: an absent word would leave
                    # "never fired" to be inferred from the validator's rules.
                    "labels_by_threshold": {
                        label: {word: fired[word] for word in TARGET_WORDS}
                        for label, fired in entry["fired"].items()
                    },
                },
                notes=args.notes or f"checkpoint {args.checkpoint}",
            )
        )

    # One detail file for the run, bound into every record by its digest. Named
    # for the run, not a subset: it covers all of them.
    payload = detail.encode(detail.header(labels), rows)
    detail_name = results.detail_filename(
        "false-activation-musan" + variant, records[0].provenance
    )
    reference = results.DetailFile(
        path=PurePosixPath(results.DETAIL_DIR, detail_name).as_posix(),
        sha256=results.normalised_digest_of(payload),
    )
    records = [dataclasses.replace(r, detail=reference) for r in records]
    detail_path = Path(args.results_dir, results.DETAIL_DIR, detail_name)

    # All or none: a subset missing from a run that measured the other two
    # reads as unmeasured, when it was measured and then lost to a filename clash.
    clashes = [
        r.filename for r in records if (Path(args.results_dir) / r.filename).exists()
    ] + ([str(detail_path)] if detail_path.exists() else [])
    if clashes and not args.overwrite:
        print(
            f"error: {clashes} already exist in {args.results_dir}; pass --overwrite "
            "to replace them. Nothing was written.",
            file=sys.stderr,
        )
        return 1
    for record in records:
        _write(record, args)
    # After the records, whose writes checked the checkout held still: the detail
    # carries no provenance of its own, only theirs. Checked again here so the
    # detail write is guarded by itself, not by its position in this function.
    results.check_checkout_unmoved(args.git_at_start, records[0])
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_bytes(payload)
    print(f"wrote {detail_path} ({len(payload)} bytes)")

    per_window_us = 1e6 * trigger_seconds / max(1, windows * len(thresholds))
    print(
        f"{windows} windows: inference {inference_seconds:.1f} s, trigger "
        f"{trigger_seconds:.1f} s over {len(thresholds)} thresholds "
        f"({per_window_us:.1f} us per window per threshold)"
    )
    return 0


# --- sentinel detection ---------------------------------------------------------


def _cmd_detection(args: argparse.Namespace) -> int:
    """Score every command clip of `--split` in one stream, at every threshold.

    One inference pass over the stream (`replay.window_posteriors`), the trigger
    replayed per threshold of `eval.threshold_sweep`, every firing attributed to the
    clip whose tolerance it falls in (`detection.score`). The runtime, the stream
    settings and the sweep are chosen as `false-activation` chooses them, so the two
    halves of a threshold's trade-off are measured by the same machinery.
    """
    from sentinel_kws import detection
    from sentinel_kws.data.cache import BackgroundBank, WaveformCache
    from sentinel_kws.replay import (
        activations_by_threshold,
        stream_config_from,
        window_posteriors,
    )

    if args.policies:
        return _cmd_policy_detection(args)
    setup = _streaming_setup(args)
    if setup is None:
        return 2
    config, checkpoint, variant, runtime, backend, backend_package = setup

    splits = _splits_for(config)
    cache = WaveformCache.open(
        args.cache_dir, splits, config.data.sample_rate, config.data.clip_samples
    )
    backgrounds = BackgroundBank.open(cache.directory, splits, args.split)
    stream = stream_config_from(config)
    thresholds = [float(t) for t in config.eval.threshold_sweep]

    clock = time.perf_counter()
    plan = detection.build_plan(
        splits,
        backgrounds,
        stream,
        config.data.clip_samples,
        split=args.split,
        eval_seed=config.data.seed,
    )
    waveform = detection.render(plan, cache, backgrounds)
    print(
        f"{len(plan.clip_keys)} clips, {waveform.size / config.data.sample_rate:.0f} s "
        "of stream",
        flush=True,
    )
    times, posteriors = window_posteriors(
        waveform, config.data.sample_rate, config.features, stream, runtime
    )
    swept = activations_by_threshold(times, posteriors, stream, thresholds)
    metrics = detection.score(plan, times, swept, stream)
    duration = time.perf_counter() - clock

    record = results.ResultRecord(
        kind=results.KIND_DETECTION.name,
        task=reporting.detection_task(args.split) + variant,
        provenance=results.build_provenance(
            config=to_mapping(config),
            # The plan names every clip, gap recording, offset and gain: the stream
            # is a pure function of it, so its hash is the input's identity.
            input_hash=results.hash_mapping(
                {"manifest_hash": manifest_hash(splits), "plan": plan.to_dict()}
            ),
            device=results.DeviceInfo(
                description=results.describe_cpu(), backend=backend, threads=args.threads
            ),
            seeds=(checkpoint.seed,),
            backend_package=backend_package,
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=metrics,
        notes=args.notes or f"checkpoint {args.checkpoint}",
    )
    _write(record, args)
    configured = results.threshold_label(stream.threshold)
    print(
        f"at {configured}: {metrics['hits_by_threshold'][configured]} of "
        f"{metrics['clips']} clips hit, {len(times)} windows in {duration:.1f} s"
    )
    return 0


# --- the policy grid ------------------------------------------------------------


def _policy_setup(args: argparse.Namespace) -> tuple[Any, ...] | None:
    """`_streaming_setup`, for the baseline only: the phase retrains nothing and the
    music variant was not adopted."""
    setup = _streaming_setup(args)
    if setup is not None and setup[2]:
        print(
            f"error: the policy grid runs on baseline checkpoints; {args.checkpoint} is "
            f"variant {setup[2][1:]}",
            file=sys.stderr,
        )
        return None
    return setup


def _selection_for_eval(args: argparse.Namespace) -> results.ResultRecord | None:
    """The committed selection record an eval-side run needs, or None after saying why.

    Both gates are about order: the criteria were registered before this run, and the
    point it is judged at was chosen, and committed, before it.
    """
    from sentinel_kws import policy_eval

    repo = Path(__file__).resolve().parents[2]
    found = list(
        policy_eval.preregistration_problems(
            repo, repo / "manifests" / reporting.POLICY_CRITERIA_NAME
        )
    )
    chosen = [
        r
        for r in results.load_records(args.results_dir)
        if r.task == reporting.TASK_POLICY_SELECTION
    ]
    if not found and (
        len(chosen) != 1
        or not policy_eval.is_committed(repo, Path(args.results_dir) / chosen[0].filename)
    ):
        found.append(
            f"an eval-side run needs exactly one committed policy-selection record in "
            f"{args.results_dir}; run `sentinel select-policy` on the dev runs and "
            "commit it first"
        )
    for problem in found:
        print(f"error: {problem}", file=sys.stderr)
    return None if found else chosen[0]


def _published(
    args: argparse.Namespace, kind: str, task: str, seed: int | None
) -> results.ResultRecord | None:
    """The one published record of `task` at `seed`, which parity is checked against."""
    found = [
        r
        for r in results.load_records(args.results_dir)
        if r.kind == kind and r.task == task and r.provenance.seed == seed
    ]
    if len(found) != 1:
        print(
            f"error: parity needs exactly one {task!r} record at seed {seed} in "
            f"{args.results_dir}, found {len(found)}",
            file=sys.stderr,
        )
        return None
    return found[0]


def _cmd_policy_false_activation(args: argparse.Namespace) -> int:
    """Replay one half of MUSAN under every policy of the grid, from one pass.

    Only the half's own recordings are scored. Each is checked, as it is scored,
    against the published run's detail: `mean5` must give the same firings, word by
    word at every threshold, or the run stops and writes nothing.
    """
    from sentinel_kws import detail, policy, policy_eval, replay, streaming
    from sentinel_kws.data import half_split, musan, music_split
    from sentinel_kws.data.wavio import int16_to_float32
    from sentinel_kws.policy_selection import SUBSETS

    if args.half == "eval" and _selection_for_eval(args) is None:
        return 2
    setup = _policy_setup(args)
    if setup is None:
        return 2
    config, checkpoint, _, runtime, backend, backend_package = setup

    for path in (args.halves, args.music_split):
        if not Path(path).is_file():
            print(f"error: no split manifest at {path}", file=sys.stderr)
            return 2
    halves, music = half_split.load(args.halves), music_split.load(args.music_split)
    manifests = {"speech": halves, "music": music, "noise": halves}
    split_paths = {"speech": args.halves, "music": args.music_split, "noise": args.halves}
    wanted = {
        "speech": half_split.members(halves, "speech", args.half),
        "music": half_split.music_members(music, args.half),
        "noise": half_split.members(halves, "noise", args.half),
    }
    found = [*half_split.problems(halves), *music_split.problems(music)]
    found += [f"the {args.half} half of {s} is empty" for s in SUBSETS if not wanted[s]]
    sources = {}
    for subset in SUBSETS:
        source = _published(
            args,
            results.KIND_FALSE_ACTIVATION.name,
            reporting.false_activation_task(subset),
            checkpoint.seed,
        )
        if source is None:
            return 2
        sources[subset] = source
    if len({r.detail for r in sources.values()}) != 1:
        found.append("the published subset records do not share one run's detail file")
    for problem in found:
        print(f"error: {problem}", file=sys.stderr)
    if found:
        return 1
    first = sources["speech"]
    payload = _detail_of(first, Path(args.results_dir) / first.filename)
    if isinstance(payload, int):
        return payload
    published_rows = {r["name"]: r for r in detail.decode(payload)[1]}

    archive = musan.MusanArchive(args.archive)
    stream = replay.stream_config_from(config)
    thresholds = [float(t) for t in config.eval.threshold_sweep]
    labels = [results.threshold_label(t) for t in thresholds]

    rows: list[dict[str, Any]] = []
    seconds = dict.fromkeys(SUBSETS, 0.0)
    windows = 0
    for recording in archive.recordings(config.data.sample_rate):
        subset = recording.subset
        if recording.name not in wanted.get(subset, ()):
            continue
        start = time.perf_counter()
        times, posteriors = replay.window_posteriors(
            int16_to_float32(recording.samples),
            config.data.sample_rate,
            config.features,
            stream,
            runtime,
        )
        swept = replay.activations_by_policy(
            times, posteriors, stream, policy.GRID, thresholds
        )
        seconds[subset] += time.perf_counter() - start
        try:
            if recording.name not in published_rows:
                raise policy_eval.ParityError(
                    f"mean5 does not reproduce the published run: {recording.name} "
                    "is not in it"
                )
            policy_eval.check_recording_parity(
                published_rows[recording.name],
                recording.samples.size,
                streaming.scored_seconds(recording.samples.size, stream),
                swept[policy.CURRENT.label],
            )
        except policy_eval.ParityError as error:
            print(f"error: {error}. Nothing was written.", file=sys.stderr)
            return 1
        windows += len(times)
        rows.append(
            detail.policy_row(
                name=recording.name,
                subset=subset,
                samples=recording.samples.size,
                scored_seconds_by_policy={
                    p.label: streaming.scored_seconds(recording.samples.size, p.apply(stream))
                    for p in policy.GRID
                },
                detections={
                    label: {results.threshold_label(t): d for t, d in by_t.items()}
                    for label, by_t in swept.items()
                },
            )
        )
        if len(rows) % 50 == 0:
            print(f"{len(rows)} recordings, {windows} windows", flush=True)

    # Reached only if the MD5 matched; see `_cmd_false_activation`.
    seen = {r["name"] for r in rows}
    for subset in SUBSETS:
        if manifests[subset]["archive_sha256"] != archive.sha256:
            found.append(f"{split_paths[subset]} was built from another archive")
        if missing := sorted(wanted[subset] - seen):
            found.append(f"{args.half} recordings absent from the archive: {missing[:5]}")
    for problem in found:
        print(f"error: {problem}", file=sys.stderr)
    if found:
        return 1

    device = results.DeviceInfo(
        description=results.describe_cpu(), backend=backend, threads=args.threads
    )
    records = []
    for subset in SUBSETS:
        mine = sorted((r for r in rows if r["subset"] == subset), key=lambda r: r["name"])
        split_sha256 = results.normalised_digest(split_paths[subset])
        records.append(
            results.ResultRecord(
                kind=results.KIND_FALSE_ACTIVATION_POLICY.name,
                task=reporting.policy_false_activation_task(subset, args.half),
                provenance=results.build_provenance(
                    config=to_mapping(config),
                    input_hash=results.hash_mapping(
                        {
                            "archive_sha256": archive.sha256,
                            "subset": subset,
                            "half": args.half,
                            "split_sha256": split_sha256,
                        }
                    ),
                    device=device,
                    seeds=(checkpoint.seed,),
                    backend_package=backend_package,
                    results_dir=args.results_dir,
                ),
                duration_seconds=seconds[subset],
                metrics={
                    "audio_corpus": musan.CORPUS,
                    "audio_subset": f"{subset}-{args.half}",
                    "audio_version": musan.VERSION,
                    "audio_archive_md5": archive.md5,
                    "audio_archive_sha256": archive.sha256,
                    "audio_files": len(mine),
                    "audio_seconds": sum(r["samples"] for r in mine)
                    / config.data.sample_rate,
                    "audio_tracks": [r["name"] for r in mine],
                    "split_sha256": split_sha256,
                    "threshold": stream.threshold,
                    "half": args.half,
                    "grid_version": policy.GRID_VERSION,
                    "parity_source": sources[subset].filename,
                    **_grid_counts(mine, labels),
                },
                notes=args.notes or f"checkpoint {args.checkpoint}",
            )
        )
    return _write_run(
        args,
        records,
        detail.encode(detail.policy_header(policy.GRID_VERSION, labels), rows),
        f"false-activation-policy-musan-{args.half}",
    )


def _grid_counts(
    rows: Sequence[Mapping[str, Any]], thresholds: Sequence[str]
) -> dict[str, Any]:
    """The `*_by_policy` metrics, summed from the run's own detail rows."""
    from collections import Counter

    from sentinel_kws import policy
    from sentinel_kws.labels import TARGET_WORDS

    seconds, counts, by_word = {}, {}, {}
    for p in (p.label for p in policy.GRID):
        seconds[p] = math.fsum(r["scored_seconds_by_policy"][p] for r in rows)
        counts[p], by_word[p] = {}, {}
        for t in thresholds:
            fired: Counter[str] = Counter()
            for r in rows:
                fired.update(r["counts"][p][t])
            counts[p][t] = sum(fired.values())
            by_word[p][t] = {w: fired[w] for w in TARGET_WORDS}
    return {
        "scored_seconds_by_policy": seconds,
        "count_by_policy": counts,
        "labels_by_policy": by_word,
    }


def _write_run(
    args: argparse.Namespace,
    records: list[results.ResultRecord],
    payload: bytes,
    detail_task: str,
) -> int:
    """One run's records and the detail file they bind, all or none."""
    detail_name = results.detail_filename(detail_task, records[0].provenance)
    reference = results.DetailFile(
        path=PurePosixPath(results.DETAIL_DIR, detail_name).as_posix(),
        sha256=results.normalised_digest_of(payload),
    )
    records = [dataclasses.replace(r, detail=reference) for r in records]
    detail_path = Path(args.results_dir, results.DETAIL_DIR, detail_name)
    clashes = [
        r.filename for r in records if (Path(args.results_dir) / r.filename).exists()
    ] + ([str(detail_path)] if detail_path.exists() else [])
    if clashes and not args.overwrite:
        print(
            f"error: {clashes} already exist in {args.results_dir}; pass --overwrite "
            "to replace them. Nothing was written.",
            file=sys.stderr,
        )
        return 1
    for record in records:
        _write(record, args)
    # Guarded by itself: the detail carries no provenance of its own, only theirs.
    results.check_checkout_unmoved(args.git_at_start, records[0])
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_bytes(payload)
    print(f"wrote {detail_path} ({len(payload)} bytes)")
    return 0


def _cmd_policy_detection(args: argparse.Namespace) -> int:
    """Score the split's detection stream under every policy of the grid, one pass.

    `mean5` is checked against the published detection record of this split and seed
    before anything is written. The test split is an eval-side run: it needs the
    registered criteria and the committed selection, whose point it also compares with
    `mean5` for latency over the clips both hit.
    """
    from sentinel_kws import detection, policy, policy_eval, policy_selection, replay
    from sentinel_kws.data.cache import BackgroundBank, WaveformCache

    selected = None
    if args.split == "test":
        selected = _selection_for_eval(args)
        if selected is None:
            return 2
    setup = _policy_setup(args)
    if setup is None:
        return 2
    config, checkpoint, _, runtime, backend, backend_package = setup
    source = _published(
        args,
        results.KIND_DETECTION.name,
        reporting.detection_task(args.split),
        checkpoint.seed,
    )
    if source is None:
        return 2

    splits = _splits_for(config)
    cache = WaveformCache.open(
        args.cache_dir, splits, config.data.sample_rate, config.data.clip_samples
    )
    backgrounds = BackgroundBank.open(cache.directory, splits, args.split)
    stream = replay.stream_config_from(config)
    thresholds = [float(t) for t in config.eval.threshold_sweep]

    clock = time.perf_counter()
    plan = detection.build_plan(
        splits,
        backgrounds,
        stream,
        config.data.clip_samples,
        split=args.split,
        eval_seed=config.data.seed,
    )
    waveform = detection.render(plan, cache, backgrounds)
    print(f"{len(plan.clip_keys)} clips", flush=True)
    times, posteriors = replay.window_posteriors(
        waveform, config.data.sample_rate, config.features, stream, runtime
    )
    swept = replay.activations_by_policy(times, posteriors, stream, policy.GRID, thresholds)
    current = detection.score(plan, times, swept[policy.CURRENT.label], stream)
    input_hash = results.hash_mapping(
        {"manifest_hash": manifest_hash(splits), "plan": plan.to_dict()}
    )
    try:
        if input_hash != source.provenance.input_hash:
            raise policy_eval.ParityError(
                f"mean5 does not reproduce {source.filename}: this stream is not the "
                "one it scored"
            )
        policy_eval.check_detection_parity(current, source)
    except policy_eval.ParityError as error:
        print(f"error: {error}. Nothing was written.", file=sys.stderr)
        return 1

    common = None
    if selected is not None:
        common = policy_eval.latency_common(
            plan,
            stream,
            swept,
            policy_selection.point(
                policy.CURRENT.label, results.threshold_label(stream.threshold)
            ),
            policy_selection.point(
                selected.metrics["selected_policy"], selected.metrics["selected_threshold"]
            ),
        )
    shared = (
        "split",
        "clips",
        "clips_by_word",
        "audio_seconds",
        "tolerance_seconds",
        "gap_seconds",
        "threshold",
    )
    record = results.ResultRecord(
        kind=results.KIND_DETECTION_POLICY.name,
        task=reporting.policy_detection_task(args.split),
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=input_hash,
            device=results.DeviceInfo(
                description=results.describe_cpu(), backend=backend, threads=args.threads
            ),
            seeds=(checkpoint.seed,),
            backend_package=backend_package,
            results_dir=args.results_dir,
        ),
        duration_seconds=time.perf_counter() - clock,
        metrics={
            **{key: current[key] for key in shared},
            "grid_version": policy.GRID_VERSION,
            "parity_source": source.filename,
            "latency_common": common,
            **policy_eval.score_detection(plan, times, swept, stream),
        },
        notes=args.notes or f"checkpoint {args.checkpoint}",
    )
    _write(record, args)
    return 0


def _cmd_select_policy(args: argparse.Namespace) -> int:
    """Apply `policy_selection.RULE` to the validation and dev-half grid records.

    Arithmetic on committed bytes, like `select-threshold`; the record keeps every
    count it compared, and its kind re-applies the rule to them on load.
    """
    from sentinel_kws import policy, policy_selection, replay

    config = load_config(args.config)
    clock = time.perf_counter()
    try:
        metrics = policy_selection.gather(
            results.load_records(args.results_dir),
            reporting.policy_detection_task("val"),
            {
                s: reporting.policy_false_activation_task(s, "dev")
                for s in policy_selection.SUBSETS
            },
            policy_selection.point(
                policy.CURRENT.label,
                results.threshold_label(replay.stream_config_from(config).threshold),
            ),
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    record = results.ResultRecord(
        kind=results.KIND_POLICY_SELECTION.name,
        task=reporting.TASK_POLICY_SELECTION,
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=results.hash_mapping(
                {
                    name: results.normalised_digest(Path(args.results_dir) / name)
                    for name in metrics["source_records"]
                }
            ),
            device=results.DeviceInfo(description=results.describe_cpu(), backend="python"),
            results_dir=args.results_dir,
        ),
        duration_seconds=time.perf_counter() - clock,
        metrics=metrics,
        notes=args.notes,
    )
    _write(record, args)
    print(
        f"selected {metrics['selected_policy']}@{metrics['selected_threshold']} of "
        f"{len(metrics['feasible_points'])} feasible points"
    )
    return 0


# --- sentinel select-threshold --------------------------------------------------


def _cmd_select_threshold(args: argparse.Namespace) -> int:
    """Apply `selection.RULE` to the committed validation detection records.

    Arithmetic on committed records, like `heldout`. Reads the baseline's and
    `--config`'s variant's `detection-val` records, seeds 0-2, and writes one record
    naming the rule, the six records it read, the counts it compared and the
    threshold it chose -- or that none qualifies.
    """
    from sentinel_kws import selection

    config = load_config(args.config)
    variant = variant_suffix(to_mapping(config))
    if not variant:
        print(
            f"error: {config.source} is the baseline; pass the variant's config, whose "
            "threshold the rule selects",
            file=sys.stderr,
        )
        return 2
    clock = time.perf_counter()
    records = results.load_records(args.results_dir)
    task = reporting.detection_task(selection.SPLIT)
    try:
        metrics = selection.gather(records, task, variant)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    expected = results.hash_mapping(to_mapping(config))
    if stray := [
        r.filename
        for r in records
        if r.filename in metrics["source_records"]
        and r.task.endswith(variant)
        and r.provenance.config_hash != expected
    ]:
        print(f"error: {stray} ran under another config than {config.source}", file=sys.stderr)
        return 1
    duration = time.perf_counter() - clock

    record = results.ResultRecord(
        kind=results.KIND_THRESHOLD_SELECTION.name,
        task=reporting.TASK_THRESHOLD_SELECTION + variant,
        provenance=results.build_provenance(
            config=to_mapping(config),
            input_hash=results.hash_mapping(
                {
                    name: results.normalised_digest(Path(args.results_dir) / name)
                    for name in metrics["source_records"]
                }
            ),
            device=results.DeviceInfo(description=results.describe_cpu(), backend="python"),
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=metrics,
        notes=args.notes,
    )
    _write(record, args)
    selected = metrics["selected_threshold"]
    print(
        f"baseline keeps {metrics['reference_threshold']}; {variant[1:]} "
        + (f"takes {selected}" if selected else "has no qualifying threshold and fails")
    )
    return 0


# --- sentinel reproduce ---------------------------------------------------------


def _cmd_reproduce(args: argparse.Namespace) -> int:
    """Compare two committed accuracy records for the same seed and record the delta.

    Needs no training stack: this reads two already-written JSON files and does
    arithmetic on them, so it runs on a machine with only the base install.

    The delta must be exactly zero, not merely small. A nonzero tolerance would let
    a drifting run pass as a reproduction and call the claim "approximately
    reproduces" -- weaker than what was actually observed. A nonzero delta is
    reported and nothing is written: that is a determinism finding to investigate,
    not a threshold to raise until it passes.
    """
    reference = results.load_record(args.reference)
    candidate = results.load_record(args.candidate)

    for record, label in ((reference, "--reference"), (candidate, "--candidate")):
        if record.kind != results.KIND_ACCURACY.name:
            print(
                f"error: {label} {record.filename} is a {record.kind!r} record; "
                f"reproduction compares two {results.KIND_ACCURACY.name!r} records",
                file=sys.stderr,
            )
            return 2

    reference_seed = reference.provenance.seed
    candidate_seed = candidate.provenance.seed
    if reference_seed is None or reference_seed != candidate_seed:
        print(
            f"error: --reference is seed {reference_seed} and --candidate is seed "
            f"{candidate_seed}; a reproduction check compares one seed against itself",
            file=sys.stderr,
        )
        return 2

    if reference.provenance.config_hash != candidate.provenance.config_hash:
        print(
            "error: --reference and --candidate were run under different configs "
            f"({reference.provenance.config_hash[:12]} vs "
            f"{candidate.provenance.config_hash[:12]}); a different config is a "
            "different experiment, not a reproduction of this one",
            file=sys.stderr,
        )
        return 2
    if reference.provenance.input_hash != candidate.provenance.input_hash:
        print(
            "error: --reference and --candidate measured different input data "
            f"({reference.provenance.input_hash[:12]} vs "
            f"{candidate.provenance.input_hash[:12]})",
            file=sys.stderr,
        )
        return 2

    clock = time.perf_counter()
    test_delta = float(candidate.metrics["test_accuracy"]) - float(
        reference.metrics["test_accuracy"]
    )
    val_delta = float(candidate.metrics["val_accuracy"]) - float(
        reference.metrics["val_accuracy"]
    )
    duration = time.perf_counter() - clock

    print(f"test_accuracy delta {test_delta:.3g}, val_accuracy delta {val_delta:.3g}")
    if test_delta != 0.0 or val_delta != 0.0:
        print(
            f"error: {candidate.filename} does not bit-for-bit reproduce "
            f"{reference.filename}. This is a determinism finding to investigate -- "
            "a changed dependency, a nondeterministic kernel, a different thread "
            "count -- not a tolerance to raise.",
            file=sys.stderr,
        )
        return 1

    record = results.ResultRecord(
        kind=results.KIND_REPRODUCTION.name,
        task=reporting.TASK_ACCURACY_REPRODUCTION
        + variant_suffix(candidate.provenance.config),
        # The candidate's own provenance, not a fresh one for "whenever this
        # comparison happened to run": every field here -- commit, config,
        # timestamp -- describes the run this record reports on, and a provenance
        # built from today's HEAD while naming the candidate's accuracy would
        # describe two different things under one label.
        provenance=candidate.provenance,
        duration_seconds=duration,
        metrics={
            "reference_source": reference.filename,
            # The candidate's own file is not committed -- named anyway, because a
            # record naming an artifact it does not also carry the content of
            # identifies nothing once that file is gone.
            "candidate_source": candidate.filename,
            "test_accuracy": candidate.metrics["test_accuracy"],
            "val_accuracy": candidate.metrics["val_accuracy"],
            "test_accuracy_delta": test_delta,
            "val_accuracy_delta": val_delta,
        },
        notes=args.notes,
    )
    _write(record, args, measured=False)
    return 0


def _detail_of(source: results.ResultRecord, record_path: Path) -> bytes | int:
    """A false-activation record's detail bytes, checked against the digest it names;
    an exit code instead when it has none or it is not the file that run wrote."""
    from pathlib import PurePosixPath

    if source.kind != results.KIND_FALSE_ACTIVATION.name or source.detail is None:
        print(
            f"error: {source.filename} is not a false-activation record with a detail file",
            file=sys.stderr,
        )
        return 2
    payload = record_path.parent.joinpath(
        *PurePosixPath(source.detail.path).parts
    ).read_bytes()
    if results.normalised_digest_of(payload) != source.detail.sha256:
        print(
            f"error: {source.detail.path} does not have the digest {source.filename} "
            "names; it is not the file that run wrote",
            file=sys.stderr,
        )
        return 1
    return payload


def _cmd_breakdown(args: argparse.Namespace) -> int:
    """Derive where one word's firings sit in a false-activation record's detail file.

    Arithmetic on committed bytes, like `reproduce`, so it needs no training stack.
    The detail file is checked against the digest the record names before anything
    is read from it, and the derived total against the record's own per-word count:
    a breakdown of some other run's detail would otherwise be written under this
    record's name.
    """
    import time

    from sentinel_kws import detail

    source = results.load_record(args.record)
    payload = _detail_of(source, args.record)
    if isinstance(payload, int):
        return payload

    clock = time.perf_counter()
    head, rows = detail.decode(payload)
    subset = source.metrics["audio_subset"]
    if args.word not in head["classes"]:
        print(f"error: {args.word!r} is not a class of this detail file", file=sys.stderr)
        return 2
    derived = detail.breakdown(detail.subset_rows(rows, subset), head, args.word)
    duration = time.perf_counter() - clock

    recorded = {
        t: by_word.get(args.word, 0)
        for t, by_word in source.metrics["labels_by_threshold"].items()
    }
    if derived["count_by_threshold"] != recorded:
        print(
            f"error: the detail gives {derived['count_by_threshold']} {args.word!r} "
            f"firings; {source.filename} records {recorded}",
            file=sys.stderr,
        )
        return 1

    record = results.ResultRecord(
        kind=results.KIND_FALSE_ACTIVATION_BREAKDOWN.name,
        task=reporting.breakdown_task(subset, args.word)
        + variant_suffix(source.provenance.config),
        provenance=results.build_provenance(
            config=source.provenance.config,
            input_hash=source.detail.sha256,
            device=results.DeviceInfo(description=results.describe_cpu(), backend="python"),
            seeds=source.provenance.seeds,
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics={"source_record": source.filename, "audio_subset": subset, **derived},
        notes=args.notes,
    )
    _write(record, args)
    return 0


def _cmd_heldout(args: argparse.Namespace) -> int:
    """Derive a music run's false activations over the held-out tracks alone.

    Arithmetic on committed bytes, like `breakdown`. Before anything is summed: the
    detail file is checked against its digest, the manifest against its own rule, and
    the manifest's archive and track lengths against the run's. It is how the
    baseline gets a held-out number without rerunning the old model, and how a
    retrained model gets one by identical code.
    """
    import math
    from collections import Counter

    from sentinel_kws import detail
    from sentinel_kws.data import music_split
    from sentinel_kws.labels import TARGET_WORDS

    source = results.load_record(args.record)
    payload = _detail_of(source, args.record)
    if isinstance(payload, int):
        return payload
    if source.metrics["audio_subset"] != "music":
        print(
            f"error: {source.filename} is the {source.metrics['audio_subset']!r} record; "
            "held-out tracks are summed from the music record",
            file=sys.stderr,
        )
        return 2
    if Path(args.results_dir).resolve() != args.record.parent.resolve():
        print(
            "error: --results-dir must be the source record's directory: the derived "
            "record names the same detail file, by a path relative to itself",
            file=sys.stderr,
        )
        return 2

    clock = time.perf_counter()
    manifest = music_split.load(args.split)
    found = list(music_split.problems(manifest))
    if manifest["archive_sha256"] != source.metrics["audio_archive_sha256"]:
        found.append(
            f"{args.split} was built from archive {manifest['archive_sha256'][:12]}; "
            f"{source.filename} measured {source.metrics['audio_archive_sha256'][:12]}"
        )
    head, rows = detail.decode(payload)
    by_name = {r["name"]: r for r in detail.subset_rows(rows, "music")}
    held = {r["member"]: r for r in manifest["tracks"] if r["split"] == music_split.HELDOUT}
    if missing := sorted(set(held) - set(by_name)):
        found.append(f"held-out tracks absent from the detail file: {missing[:5]}")
    if wrong := sorted(
        n for n in set(held) & set(by_name) if by_name[n]["samples"] != held[n]["samples"]
    ):
        found.append(f"held-out tracks whose length differs from the run's: {wrong[:5]}")
    if found:
        for problem in found:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    chosen = [by_name[name] for name in sorted(held)]
    labels = head["thresholds"]
    fired = {
        t: Counter(d[0] for r in chosen for d in r["detections"].get(t, ())) for t in labels
    }
    split_sha256 = results.normalised_digest(args.split)
    sample_rate = int(source.provenance.config["data"]["sample_rate"])
    metrics = {
        **{
            key: source.metrics[key]
            for key in (
                "audio_corpus",
                "audio_version",
                "audio_archive_md5",
                "audio_archive_sha256",
                "threshold",
            )
        },
        "audio_subset": reporting.HELDOUT_SUBSET,
        "audio_files": len(chosen),
        "audio_seconds": sum(r["samples"] for r in chosen) / sample_rate,
        "scored_seconds": math.fsum(r["scored_seconds"] for r in chosen),
        "count_by_threshold": {t: sum(fired[t].values()) for t in labels},
        "labels_by_threshold": {
            t: {word: fired[t][word] for word in TARGET_WORDS} for t in labels
        },
        "source_record": source.filename,
        "split_sha256": split_sha256,
        "audio_tracks": [r["name"] for r in chosen],
    }
    duration = time.perf_counter() - clock

    record = results.ResultRecord(
        kind=results.KIND_FALSE_ACTIVATION_DERIVED.name,
        task=reporting.heldout_task() + variant_suffix(source.provenance.config),
        provenance=results.build_provenance(
            config=source.provenance.config,
            # The split is an input like the audio: a changed manifest is a changed
            # experiment, and must not hash like the old one.
            input_hash=results.hash_mapping(
                {"detail_sha256": source.detail.sha256, "split_sha256": split_sha256}
            ),
            device=results.DeviceInfo(description=results.describe_cpu(), backend="python"),
            seeds=source.provenance.seeds,
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=metrics,
        notes=args.notes,
        detail=source.detail,
    )
    _write(record, args)
    return 0


def _cmd_half(args: argparse.Namespace) -> int:
    """Derive one subset's false activations over its dev or eval half, and record them.

    Arithmetic on committed bytes, like `heldout`, which it generalises to the three
    subsets and both halves. Before anything is summed: the detail file is checked
    against its digest, the manifests against their own rules, and the manifests'
    archive and recording lengths against the run's. Music's dev half is the train side
    of the artist split and its eval half is the held-out side, so `music` eval sums
    the same tracks `heldout` does.
    """
    import math
    from collections import Counter

    from sentinel_kws import detail
    from sentinel_kws.data import half_split, music_split
    from sentinel_kws.labels import TARGET_WORDS

    source = results.load_record(args.record)
    payload = _detail_of(source, args.record)
    if isinstance(payload, int):
        return payload
    subset = source.metrics["audio_subset"]
    if subset not in ("speech", "music", "noise"):
        print(
            f"error: {source.filename} is the {subset!r} record; halves are summed from "
            "the speech, music or noise record",
            file=sys.stderr,
        )
        return 2
    if Path(args.results_dir).resolve() != args.record.parent.resolve():
        print(
            "error: --results-dir must be the source record's directory: the derived "
            "record names the same detail file, by a path relative to itself",
            file=sys.stderr,
        )
        return 2

    wanted = args.music_split if subset == "music" else args.halves
    if not Path(wanted).is_file():
        print(f"error: no split manifest at {wanted}", file=sys.stderr)
        return 2

    clock = time.perf_counter()
    found: list[str] = []
    if subset == "music":
        manifest = music_split.load(args.music_split)
        found += music_split.problems(manifest)
        chosen_members = half_split.music_members(manifest, args.half)
        split_path = args.music_split
        lengths = {r["member"]: r["samples"] for r in manifest["tracks"]}
    else:
        manifest = half_split.load(args.halves)
        found += half_split.problems(manifest)
        chosen_members = half_split.members(manifest, subset, args.half)
        split_path = args.halves
        lengths = {r["member"]: r["samples"] for r in manifest["recordings"]}
    archive_sha = manifest["archive_sha256"]
    if archive_sha != source.metrics["audio_archive_sha256"]:
        found.append(
            f"{split_path} was built from archive {archive_sha[:12]}; "
            f"{source.filename} measured {source.metrics['audio_archive_sha256'][:12]}"
        )
    head, rows = detail.decode(payload)
    by_name = {r["name"]: r for r in detail.subset_rows(rows, subset)}
    if not chosen_members:
        found.append(f"the {args.half} half of {subset} is empty")
    if missing := sorted(chosen_members - set(by_name)):
        found.append(f"{args.half} recordings absent from the detail file: {missing[:5]}")
    if wrong := sorted(
        n for n in chosen_members & set(by_name) if by_name[n]["samples"] != lengths[n]
    ):
        found.append(f"{args.half} recordings whose length differs from the run: {wrong[:5]}")
    if found:
        for problem in found:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    chosen = [by_name[name] for name in sorted(chosen_members)]
    labels = head["thresholds"]
    fired = {
        t: Counter(d[0] for r in chosen for d in r["detections"].get(t, ())) for t in labels
    }
    split_sha256 = results.normalised_digest(split_path)
    sample_rate = int(source.provenance.config["data"]["sample_rate"])
    label = f"{subset}-{args.half}"
    metrics = {
        **{
            key: source.metrics[key]
            for key in (
                "audio_corpus",
                "audio_version",
                "audio_archive_md5",
                "audio_archive_sha256",
                "threshold",
            )
        },
        "audio_subset": label,
        "audio_files": len(chosen),
        "audio_seconds": sum(r["samples"] for r in chosen) / sample_rate,
        "scored_seconds": math.fsum(r["scored_seconds"] for r in chosen),
        "count_by_threshold": {t: sum(fired[t].values()) for t in labels},
        "labels_by_threshold": {
            t: {word: fired[t][word] for word in TARGET_WORDS} for t in labels
        },
        "source_record": source.filename,
        "split_sha256": split_sha256,
        "audio_tracks": [r["name"] for r in chosen],
    }
    duration = time.perf_counter() - clock

    record = results.ResultRecord(
        kind=results.KIND_FALSE_ACTIVATION_DERIVED.name,
        task=f"false-activation-musan-{label}" + variant_suffix(source.provenance.config),
        provenance=results.build_provenance(
            config=source.provenance.config,
            input_hash=results.hash_mapping(
                {"detail_sha256": source.detail.sha256, "split_sha256": split_sha256}
            ),
            device=results.DeviceInfo(description=results.describe_cpu(), backend="python"),
            seeds=source.provenance.seeds,
            results_dir=args.results_dir,
        ),
        duration_seconds=duration,
        metrics=metrics,
        notes=args.notes,
        detail=source.detail,
    )
    _write(record, args)
    return 0


# --- sentinel checksum --------------------------------------------------------


def _cmd_checksum(args: argparse.Namespace) -> int:
    """Regenerate the results checksum manifest, or verify it. Measures nothing.

    Generation is its own command rather than a side effect of `sentinel report`,
    so that re-rendering the README cannot quietly re-bless an edited record: a
    regenerated manifest is a deliberate act with its own line in the diff.
    """
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        print(f"error: no results directory at {results_dir}", file=sys.stderr)
        return 2
    if args.check:
        problems = results.verify_checksums(results_dir)
        if problems:
            _print_checksum_problems(problems)
            return 1
        unreachable = results.unreachable_commits(results_dir)
        for problem in unreachable:
            print(f"error: {problem}", file=sys.stderr)
        if unreachable:
            return 1
        from sentinel_kws import detail

        unbound = detail.problems(results_dir)
        for problem in unbound:
            print(f"error: {problem}", file=sys.stderr)
        if unbound:
            return 1
        listed = results.checksum_entries(results_dir)
        print(f"{results_dir / results.CHECKSUM_FILENAME} covers {len(listed)} file(s)")
        return 0
    path = results.write_checksums(results_dir)
    print(f"wrote {path} over {len(results.checksum_entries(results_dir))} file(s)")
    return 0


def _print_checksum_problems(problems: Sequence[str]) -> None:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    print(
        "error: the results checksum manifest does not describe results/. If a "
        "record was added or removed, run `uv run sentinel checksum` and commit it; "
        "if a committed record changed, that edit is the thing to explain.",
        file=sys.stderr,
    )


# --- sentinel report ----------------------------------------------------------


#: The figures, relative to the README that embeds them.
FIGURE_PATH = Path("docs") / "tradeoff.svg"
FRONTIER_PATH = Path("docs") / "frontier.svg"


def _read_text_keeping_newlines(path: Path) -> tuple[str, str]:
    """The file's text with LF line endings, and the line ending it had on disk.

    A Windows checkout can carry CRLF where the index holds LF. Comparing raw text
    would fail `--check` on such a checkout for a difference git does not see, and
    rewriting in LF would dirty the working tree for the same non-reason.
    """
    raw = path.read_bytes().decode("utf-8")
    return raw.replace("\r\n", "\n"), ("\r\n" if "\r\n" in raw else "\n")


def _cmd_report(args: argparse.Namespace) -> int:
    """Render the README tables from the committed records. Measures nothing.

    Writes no record: the only inputs are `results/`, the sweep in the config and
    the README itself, so a number reaching the README this way is one a committed
    record already states. `--check` is the same render compared instead of written,
    which is what lets CI fail on a table that drifted from its records in either
    direction -- a hand-typed cell, or a record committed without re-rendering.

    `--check` also verifies the checksum manifest, which is what covers the half the
    README cannot: a record edited in a field no table renders changes nothing the
    comparison can see.
    """
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        # `load_records` treats a missing directory as "no runs yet". Here that
        # would turn a mistyped path into a README with every measured cell
        # overwritten by PENDING.
        print(f"error: no results directory at {results_dir}", file=sys.stderr)
        return 2
    problems = results.verify_checksums(results_dir)
    if problems and args.check:
        # Checked before the README comparison, and fatal on its own: the README
        # agreeing with a record proves nothing about a record that has been edited
        # since it was committed, and the fields no table renders are invisible to
        # that comparison entirely.
        _print_checksum_problems(problems)
        return 1
    if problems:
        print(
            f"warning: {results_dir / results.CHECKSUM_FILENAME} does not describe "
            f"{results_dir}; run `uv run sentinel checksum`",
            file=sys.stderr,
        )

    from sentinel_kws import policy_report

    config = load_config(args.config)
    records = results.load_records(results_dir)
    try:
        reporting.check_criteria(records, reporting.load_criteria())
    except reporting.CriteriaDrift as drift:
        print(f"error: {drift}", file=sys.stderr)
        return 1
    tables = reporting.readme_tables(
        records, config.eval.snr_db_sweep, config.eval.threshold_sweep
    )

    readme = Path(args.readme)
    current, newline = _read_text_keeping_newlines(readme)
    rendered = reporting.splice_tables(current, tables)
    source = f"{len(records)} records in {results_dir}"
    # Beside the README, not the working directory, so a README rendered in a
    # scratch directory never overwrites the repository's figures.
    sweep = config.eval.threshold_sweep
    figures = {
        readme.parent / FIGURE_PATH: reporting.tradeoff_svg(records, sweep),
        readme.parent / FRONTIER_PATH: policy_report.frontier_svg(records, sweep),
    }
    stale = {
        path: drawn
        for path, drawn in figures.items()
        if not path.is_file() or _read_text_keeping_newlines(path)[0] != drawn
    }
    names = " and ".join(str(path) for path in figures)

    if args.check:
        if stale:
            print(
                f"error: {' and '.join(map(str, stale))} differ from what the {source} "
                "render. Run `uv run sentinel report` and commit the result.",
                file=sys.stderr,
            )
            return 1
        if rendered == current:
            print(f"{readme}, {names} match the {source}")
            return 0
        sys.stdout.writelines(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                rendered.splitlines(keepends=True),
                fromfile=f"{readme} (on disk)",
                tofile=f"{readme} (rendered from {results_dir})",
            )
        )
        print(
            f"error: {readme} differs from what the {source} render. "
            "Run `uv run sentinel report` and commit the result.",
            file=sys.stderr,
        )
        return 1

    for path, drawn in stale.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(drawn.encode("utf-8"))
        print(f"rewrote {path} from the {source}")
    if rendered == current:
        print(f"{readme} already matches the {source}")
        return 0
    readme.write_bytes(rendered.replace("\n", newline).encode("utf-8"))
    print(f"rewrote {readme} from the {source}")
    return 0


# --- parser -------------------------------------------------------------------


# --- sentinel listen -------------------------------------------------------------


def _cmd_listen(args: argparse.Namespace) -> int:
    """The live daemon. It writes no record; see `live`."""
    try:
        return _listen(args)
    except KeyboardInterrupt:
        print("stopped.")
        return 0


def _listen(args: argparse.Namespace) -> int:
    from sentinel_kws import live
    from sentinel_kws.replay import stream_config_from

    # Before the model loads, so a missing extra is reported at once.
    try:
        import sounddevice
    except (ImportError, OSError) as error:
        print(
            f"error: the microphone needs sounddevice ({error}); install with "
            "`uv sync --extra dev --extra train --extra onnx --extra mic`",
            file=sys.stderr,
        )
        return 2
    setup = _streaming_setup(args)
    if setup is None:
        return 2
    config, _, _, runtime, _, _ = setup
    stream = stream_config_from(config)
    records = results.load_records(DEFAULT_RESULTS_DIR) if DEFAULT_RESULTS_DIR.is_dir() else ()
    for line in live.policy_lines(stream, tuple(records)):
        print(line, flush=True)
    listener = live.Listener(config.features, stream, runtime)
    try:
        with live.microphone(
            args.input_device, stream.sample_rate, stream.hop_samples, sounddevice
        ) as (name, blocks):
            print(f'listening on "{name}" (Ctrl+C to stop)', flush=True)
            live.run(blocks, listener, sys.stdout)
    except live.MicrophoneError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _device_choice(text: str) -> int | str:
    """A device ID, or part of a device's name."""
    return int(text) if text.isdigit() else text


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data") / "cache", help="waveform cache"
    )


def _add_run(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu (default) or cuda. Not auto-detected: see CLAUDE.md on why a GPU "
        "is not assumed faster at this batch size.",
    )
    parser.add_argument(
        "--workers", type=int, default=0, help="dataloader worker processes (default: 0)"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace a same-day record for this task, seed and device",
    )
    parser.add_argument("--notes", default="", help="free text stored in the record")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sentinel",
        description="SentinelKWS: streaming keyword spotting on Speech Commands v0.02.",
    )
    parser.add_argument("--version", action="version", version=f"sentinel {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    data = subparsers.add_parser("data", help="dataset preparation")
    data.set_defaults(handler=lambda _args: (data.print_help(), 0)[1])
    data_sub = data.add_subparsers(dest="data_command")
    cache = data_sub.add_parser("cache", help="decode the corpus into the waveform cache")
    _add_common(cache)
    cache.add_argument("--force", action="store_true", help="rebuild an existing cache")
    cache.add_argument(
        "--verify",
        action="store_true",
        help="decode nothing; re-read the stored clips and check them against the "
        "digests in the index. Never run on open: it reads the whole cache.",
    )
    cache.set_defaults(handler=_cmd_data_cache)
    musan_split = data_sub.add_parser(
        "musan-split", help="write the MUSAN music train/held-out split manifest"
    )
    musan_split.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    musan_split.add_argument(
        "--archive",
        type=Path,
        default=Path("data") / "musan.tar.gz",
        help="the MUSAN tarball, read directly; never extracted",
    )
    musan_split.add_argument(
        "--output", type=Path, default=DEFAULT_MUSIC_SPLIT, help="where the manifest goes"
    )
    musan_split.add_argument(
        "--replace", action="store_true", help="replace an existing manifest that differs"
    )
    musan_split.set_defaults(handler=_cmd_data_musan_split)

    musan_halves = data_sub.add_parser(
        "musan-halves", help="write the MUSAN speech and noise dev/eval split manifest"
    )
    musan_halves.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    musan_halves.add_argument(
        "--archive",
        type=Path,
        default=Path("data") / "musan.tar.gz",
        help="the MUSAN tarball, read directly; never extracted",
    )
    musan_halves.add_argument(
        "--output", type=Path, default=DEFAULT_HALVES_SPLIT, help="where the manifest goes"
    )
    musan_halves.add_argument(
        "--replace", action="store_true", help="replace an existing manifest that differs"
    )
    musan_halves.set_defaults(handler=_cmd_data_musan_halves)

    music = data_sub.add_parser(
        "music-bank", help="decode the music split's train tracks for the music variant"
    )
    _add_common(music)
    music.add_argument(
        "--archive",
        type=Path,
        default=Path("data") / "musan.tar.gz",
        help="the MUSAN tarball, read directly; never extracted",
    )
    music.add_argument(
        "--split", type=Path, default=DEFAULT_MUSIC_SPLIT, help="the music split manifest"
    )
    music.set_defaults(handler=_cmd_data_music_bank)

    train = subparsers.add_parser("train", help="train one seed and record its accuracy")
    _add_common(train)
    _add_run(train)
    train.add_argument(
        "--seed",
        type=int,
        default=None,
        help="the one seed to train (default: the first of train.seeds). One seed "
        "per invocation; run the command once per seed of a sweep.",
    )
    train.add_argument(
        "--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR, help="checkpoint output"
    )
    train.add_argument(
        "--no-checkpoint", action="store_true", help="train without saving weights"
    )
    train.add_argument(
        "--music-split",
        type=Path,
        default=DEFAULT_MUSIC_SPLIT,
        help="the music split manifest; read only when the config sets "
        "augment.music_unknown_share",
    )
    train.add_argument(
        "--no-deterministic",
        action="store_true",
        help="allow nondeterministic kernels; faster, and two runs at one seed may "
        "then disagree",
    )
    train.set_defaults(handler=_cmd_train)

    evaluate = subparsers.add_parser(
        "eval", help="run the SNR sweep for a checkpoint and record it"
    )
    _add_common(evaluate)
    _add_run(evaluate)
    evaluate.add_argument("--checkpoint", type=Path, required=True, help="a .pt to evaluate")
    evaluate.add_argument(
        "--split", default="test", choices=("val", "test"), help="split to evaluate"
    )
    evaluate.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="evaluate even when the checkpoint's data, features or model section "
        "disagrees with the config",
    )
    evaluate.set_defaults(handler=_cmd_eval)

    confusion = subparsers.add_parser(
        "confusion",
        help="record the clean confusion matrix of a checkpoint on the twelve-class plan",
    )
    _add_common(confusion)
    _add_run(confusion)
    confusion.add_argument("--checkpoint", type=Path, required=True, help="a .pt to evaluate")
    confusion.add_argument(
        "--split", default="test", choices=("val", "test"), help="split to evaluate"
    )
    confusion.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="evaluate even when the checkpoint's data, features or model section "
        "disagrees with the config",
    )
    confusion.set_defaults(handler=_cmd_confusion)

    export_cmd = subparsers.add_parser(
        "export", help="export a checkpoint to ONNX and check it against PyTorch"
    )
    export_cmd.add_argument("--checkpoint", type=Path, required=True, help="a .pt to export")
    export_cmd.add_argument(
        "--output", type=Path, required=True, help="where to write the .onnx file"
    )
    export_cmd.add_argument(
        "--opset", type=int, default=None, help="ONNX opset (default: export.DEFAULT_OPSET)"
    )
    export_cmd.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="max abs diff on logits (default: export.DEFAULT_PARITY_TOLERANCE)",
    )
    export_cmd.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    export_cmd.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    export_cmd.add_argument("--notes", default="", help="free text stored in the record")
    export_cmd.set_defaults(handler=_cmd_export)

    latency = subparsers.add_parser(
        "latency",
        help="replay synthetic audio through a checkpoint or its ONNX export and "
        "record the per-window latency",
    )
    latency.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="a .pt naming the model, features and window to measure",
    )
    latency.add_argument(
        "--runtime", choices=("pytorch", "onnxruntime"), default="pytorch"
    )
    latency.add_argument(
        "--onnx", type=Path, default=None, help="the .onnx export; required with "
        "--runtime onnxruntime"
    )
    latency.add_argument(
        "--threads",
        type=int,
        required=True,
        help="thread count to run with; CLAUDE.md requires it named, not auto-detected",
    )
    latency.add_argument(
        "--seconds", type=float, default=60.0, help="synthetic audio duration"
    )
    latency.add_argument(
        "--seed", type=int, default=0, help="seed for the synthetic audio generator"
    )
    latency.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    latency.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    latency.add_argument("--notes", default="", help="free text stored in the record")
    latency.set_defaults(handler=_cmd_latency)

    false_activation = subparsers.add_parser(
        "false-activation",
        help="replay MUSAN through a checkpoint at every threshold in "
        "eval.threshold_sweep and record false activations, one record per subset",
    )
    false_activation.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    false_activation.add_argument(
        "--checkpoint", type=Path, required=True, help="the .pt whose model is measured"
    )
    false_activation.add_argument(
        "--archive",
        type=Path,
        default=Path("data") / "musan.tar.gz",
        help="the MUSAN tarball, read directly; never extracted (see DATASET.md)",
    )
    false_activation.add_argument(
        "--runtime", choices=("pytorch", "onnxruntime"), default="pytorch"
    )
    false_activation.add_argument(
        "--onnx", type=Path, default=None, help="the .onnx export; required with "
        "--runtime onnxruntime"
    )
    false_activation.add_argument(
        "--threads",
        type=int,
        required=True,
        help="thread count to run with; recorded, so named rather than auto-detected",
    )
    false_activation.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="run even when the checkpoint's data, features or model section "
        "disagrees with the config",
    )
    false_activation.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the records go"
    )
    false_activation.add_argument(
        "--overwrite", action="store_true", help="replace same-day records"
    )
    false_activation.add_argument(
        "--notes", default="", help="free text stored in every record"
    )
    false_activation.add_argument(
        "--half",
        choices=("dev", "eval"),
        default=None,
        help="replay only this half of MUSAN under the whole policy grid; eval needs "
        "the registered criteria and the committed selection record",
    )
    false_activation.add_argument(
        "--halves", type=Path, default=DEFAULT_HALVES_SPLIT, help="the speech/noise split"
    )
    false_activation.add_argument(
        "--music-split", type=Path, default=DEFAULT_MUSIC_SPLIT, help="the music split"
    )
    false_activation.set_defaults(handler=_cmd_false_activation)

    detection_cmd = subparsers.add_parser(
        "detection",
        help="score every command clip of a split (test, or val for threshold "
        "selection) in one continuous stream at every threshold in "
        "eval.threshold_sweep, and record the hits",
    )
    _add_common(detection_cmd)
    detection_cmd.add_argument(
        "--checkpoint", type=Path, required=True, help="the .pt whose model is measured"
    )
    detection_cmd.add_argument(
        "--split", default="test", choices=("val", "test"), help="split to score"
    )
    detection_cmd.add_argument(
        "--runtime", choices=("pytorch", "onnxruntime"), default="pytorch"
    )
    detection_cmd.add_argument(
        "--onnx", type=Path, default=None, help="the .onnx export; required with "
        "--runtime onnxruntime"
    )
    detection_cmd.add_argument(
        "--threads",
        type=int,
        required=True,
        help="thread count to run with; recorded, so named rather than auto-detected",
    )
    detection_cmd.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="run even when the checkpoint's data, features or model section "
        "disagrees with the config",
    )
    detection_cmd.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    detection_cmd.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    detection_cmd.add_argument("--notes", default="", help="free text stored in the record")
    detection_cmd.add_argument(
        "--policies",
        action="store_true",
        help="score the whole policy grid; --split test needs the registered criteria and "
        "the committed selection record",
    )
    detection_cmd.set_defaults(handler=_cmd_detection)

    listen = subparsers.add_parser(
        "listen",
        help="print commands heard on the microphone, through the same windowing, front "
        "end, runtime and trigger as the measurements; writes no record",
    )
    listen.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    listen.add_argument(
        "--checkpoint", type=Path, required=True, help="the .pt naming the model"
    )
    listen.add_argument(
        "--runtime", choices=("pytorch", "onnxruntime"), default="onnxruntime"
    )
    listen.add_argument(
        "--onnx", type=Path, default=None, help="the .onnx export; required with "
        "--runtime onnxruntime"
    )
    listen.add_argument("--threads", type=int, required=True, help="thread count to run with")
    listen.add_argument(
        "--input-device",
        type=_device_choice,
        default=None,
        help="device ID or part of its name (default: the system's default input)",
    )
    listen.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="run even when the checkpoint's data, features or model section "
        "disagrees with the config",
    )
    listen.set_defaults(handler=_cmd_listen)

    reproduce = subparsers.add_parser(
        "reproduce",
        help="compare two committed accuracy records for one seed and record the delta",
    )
    reproduce.add_argument(
        "--reference", type=Path, required=True, help="the earlier accuracy record"
    )
    reproduce.add_argument(
        "--candidate", type=Path, required=True, help="the rerun's accuracy record"
    )
    reproduce.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    reproduce.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    reproduce.add_argument("--notes", default="", help="free text stored in the record")
    reproduce.set_defaults(handler=_cmd_reproduce)

    breakdown = subparsers.add_parser(
        "breakdown",
        help="derive one word's per-track and per-genre firings from a "
        "false-activation record's detail file, and record them",
    )
    breakdown.add_argument(
        "--record", type=Path, required=True, help="the false-activation record"
    )
    breakdown.add_argument("--word", required=True, help="the command word to break down")
    breakdown.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    breakdown.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    breakdown.add_argument("--notes", default="", help="free text stored in the record")
    breakdown.set_defaults(handler=_cmd_breakdown)

    heldout = subparsers.add_parser(
        "heldout",
        help="derive a music false-activation record's counts over the held-out tracks "
        "of the split manifest, and record them",
    )
    heldout.add_argument(
        "--record", type=Path, required=True, help="the false-activation music record"
    )
    heldout.add_argument(
        "--split", type=Path, default=DEFAULT_MUSIC_SPLIT, help="the split manifest"
    )
    heldout.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    heldout.add_argument("--overwrite", action="store_true", help="replace a same-day record")
    heldout.add_argument("--notes", default="", help="free text stored in the record")
    heldout.set_defaults(handler=_cmd_heldout)

    half = subparsers.add_parser(
        "half",
        help="derive a false-activation record's counts over one subset's dev or eval "
        "half, and record them",
    )
    half.add_argument(
        "--record", type=Path, required=True, help="the speech, music or noise record"
    )
    half.add_argument("--half", choices=("dev", "eval"), required=True)
    half.add_argument(
        "--halves", type=Path, default=DEFAULT_HALVES_SPLIT, help="the speech/noise split"
    )
    half.add_argument(
        "--music-split", type=Path, default=DEFAULT_MUSIC_SPLIT, help="the music split"
    )
    half.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    half.add_argument("--overwrite", action="store_true", help="replace a same-day record")
    half.add_argument("--notes", default="", help="free text stored in the record")
    half.set_defaults(handler=_cmd_half)

    select = subparsers.add_parser(
        "select-threshold",
        help="choose the variant's one threshold from the committed validation "
        "detection records, by the rule committed before they ran, and record it",
    )
    select.add_argument(
        "--config", type=Path, required=True, help="the variant's config"
    )
    select.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    select.add_argument("--overwrite", action="store_true", help="replace a same-day record")
    select.add_argument("--notes", default="", help="free text stored in the record")
    select.set_defaults(handler=_cmd_select_threshold)

    select_policy = subparsers.add_parser(
        "select-policy",
        help="choose one trigger policy point from the validation and dev-half grid "
        "records, by the rule committed before they ran, and record it",
    )
    select_policy.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    select_policy.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="where the record goes"
    )
    select_policy.add_argument(
        "--overwrite", action="store_true", help="replace a same-day record"
    )
    select_policy.add_argument("--notes", default="", help="free text stored in the record")
    select_policy.set_defaults(handler=_cmd_select_policy)

    checksum = subparsers.add_parser(
        "checksum", help="regenerate or verify the results checksum manifest"
    )
    checksum.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="directory to cover"
    )
    checksum.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if the manifest does not describe the directory",
    )
    checksum.set_defaults(handler=_cmd_checksum)

    report = subparsers.add_parser(
        "report", help="render the README results tables from the committed records"
    )
    report.add_argument(
        "--config", type=Path, default=None, help="config file (default: configs/base.yaml)"
    )
    report.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="records to render"
    )
    report.add_argument(
        "--readme", type=Path, default=DEFAULT_README, help="file to render into"
    )
    report.add_argument(
        "--check",
        action="store_true",
        help="write nothing; print the diff and exit 1 if the README is stale",
    )
    report.set_defaults(handler=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    # Before the command loads anything: what `_write` compares the record against.
    # Every command that writes a record takes --overwrite; no other does.
    if "results_dir" in vars(args) and "overwrite" in vars(args):
        args.git_at_start = results.GitState.collect(results_dir=args.results_dir)
    try:
        return int(handler(args))
    except results.CheckoutMoved as moved:
        print(f"error: {moved}", file=sys.stderr)
        return 1
