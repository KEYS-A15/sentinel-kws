"""The training loop. One seed, one invocation, one result.

**The loop does not write a results file.** It returns a
:class:`TrainingResult`; the CLI attaches provenance and writes the record. Two
reasons. The loop stays testable without a filesystem or a git checkout, and every
record this project publishes is built in one place, where the provenance
collection cannot be forgotten in a second copy of it.

**One seed per invocation.** `train.seeds` lists the runs to make, not a loop to run
inside one process. Three seeds in one process share a torch RNG, an allocator and a
thread pool, so seed 2 is not the run seed 2 would have been on its own; separate
invocations make the three genuinely independent, and one that crashes does not take
the other two with it.

**Determinism is a property of the run, not a hope.** :func:`seed_everything` seeds
Python, numpy and torch from the one seed and turns on torch's deterministic
kernels. Two runs at the same seed on the same machine produce the same val
accuracy, and `tests/test_train_loop.py` asserts it. What makes that affordable is
that the data order is not torch's to decide:
:func:`~sentinel_kws.data.sampling.build_train_epoch` shuffles the plan itself, from
a generator seeded by `(seed, epoch)`, so the `DataLoader` runs with `shuffle=False`
and its own RNG never enters the picture -- including across worker processes.

**Val is the same set at every epoch and for every seed.** The plan is built once,
before the first epoch, from `build_eval_plan`, which has no `epoch` parameter to
pass one through. A validation curve measured against a moving set is a measurement
of two things at once.

**The reported test accuracy is the best-val checkpoint's, not the last epoch's.**
The weights that produced the best validation accuracy are kept and restored before
the single test pass, which happens once, at the end. Test is not touched during
training: a checkpoint selected on test accuracy makes the test set a validation
set, and the number stops being held out.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from sentinel_kws.config import Config, to_mapping, variant_suffix
from sentinel_kws.data.cache import BackgroundBank, WaveformCache
from sentinel_kws.data.dataset import PlanDataset
from sentinel_kws.data.music_bank import MusicBank
from sentinel_kws.data.sampling import Example, build_eval_plan, build_train_epoch
from sentinel_kws.features.mel_torch import LogMelSpectrogram
from sentinel_kws.labels import NUM_CLASSES
from sentinel_kws.models import model_from_config
from sentinel_kws.results import hash_mapping
from sentinel_kws.splits import DatasetSplits, manifest_hash
from sentinel_kws.train.checkpoint import checkpoint_name, save_checkpoint
from sentinel_kws.train.evaluate import EvaluationResult, evaluate_plan

#: cuBLAS needs this set before its first handle is created for a deterministic
#: reduction on CUDA. Harmless on CPU, and set unconditionally because setting it
#: after the fact does nothing and the failure mode is a silent loss of determinism.
_CUBLAS_WORKSPACE = "CUBLAS_WORKSPACE_CONFIG"


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, numpy and torch from one number, and pin the kernels.

    One seed rather than three, so a run is identified by a single value that can go
    in a filename, in a results record and in a checkpoint. Three separately
    configurable seeds is three chances for a sweep to differ in a way nobody
    recorded.

    `deterministic` turns on `torch.use_deterministic_algorithms`, and **it costs
    real time**. It forbids the nondeterministic-but-faster kernel for several ops
    and forces cuDNN out of its autotuner, which on this model on CPU is a modest
    slowdown and on CUDA can be a large one. It is on by default anyway: a training
    run whose val accuracy is not reproducible cannot be told apart from one whose
    code changed, and finding that out after a sweep costs more than the kernels do.

    It also raises, rather than degrading quietly, if an op with no deterministic
    implementation is reached -- which is the point. Pass `deterministic=False` to
    trade the guarantee for the speed, deliberately and in the record.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    os.environ.setdefault(_CUBLAS_WORKSPACE, ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(name: str | None = None) -> torch.device:
    """The device to run on, defaulting to CPU rather than to whatever is present.

    CPU by default and CUDA only when asked for. `CLAUDE.md`: at batch 1 on a model
    this small, kernel launch overhead and host-to-device copies routinely exceed
    the compute, so a GPU is not assumed faster and is not silently selected. A run
    that quietly moved to CUDA would also produce a latency record that names a
    device nobody chose.
    """
    if name is None:
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {name!r} requested but torch reports no CUDA device")
    return device


def lr_scale(step: int, total_steps: int, warmup_steps: int, schedule: str) -> float:
    """Learning-rate multiplier at one optimiser step. A pure function.

    Linear warmup from `1/warmup_steps` to 1 over `warmup_steps`, then the named
    schedule over what remains. Warmup starts above zero, not at it: a first step of
    exactly zero is a step that does nothing, and it makes the step count in a
    results record disagree with the number of updates that happened.

    The cosine decays to zero at the final step. Stepped per optimiser step rather
    than per epoch, because a per-epoch cosine over 30 epochs is a staircase, and the
    last epoch would then run at a rate an order of magnitude above where the
    schedule is supposed to end.
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1, got {total_steps}")
    if not 0 <= warmup_steps < total_steps:
        raise ValueError(
            f"warmup_steps must be in [0, total_steps), got {warmup_steps} against "
            f"{total_steps}"
        )
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"unknown schedule {schedule!r}")
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


@dataclass(frozen=True)
class EpochStats:
    """What one epoch produced. Printed live, and kept for the run's history."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    learning_rate: float
    seconds: float
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "learning_rate": self.learning_rate,
            "seconds": self.seconds,
        }


@dataclass(frozen=True)
class TrainingResult:
    """One seed's run, shaped for a record but not written as one.

    :meth:`metrics` returns exactly the keys `results.KIND_ACCURACY` declares, so the
    CLI cannot assemble a record with a key the schema will reject -- and a test can
    check that a run's record would validate without writing anything to disk.
    """

    seed: int
    epochs: tuple[EpochStats, ...]
    best_epoch: int
    val_accuracy: float
    test_accuracy: float
    parameters: int
    duration_seconds: float
    input_hash: str
    architecture: Mapping[str, Any]
    test_evaluation: EvaluationResult
    checkpoint_path: Path | None = None

    def metrics(self) -> dict[str, Any]:
        """The `accuracy` kind's metrics, and nothing else.

        `val_accuracy` is the best epoch's, `test_accuracy` is that same epoch's
        weights measured once on test. They are the same checkpoint, which is what
        makes the pair meaningful; a best val from one epoch beside a test from
        another describes no model that exists.
        """
        return {
            "test_accuracy": self.test_accuracy,
            "val_accuracy": self.val_accuracy,
            "parameters": self.parameters,
        }


def _accuracy_from(correct: int, total: int) -> float:
    if not total:
        raise ValueError("an accuracy over zero examples is not a measurement")
    return correct / total


def train_one_seed(
    config: Config,
    splits: DatasetSplits,
    cache: WaveformCache,
    seed: int,
    checkpoint_dir: Path | str | None = None,
    device: torch.device | str = "cpu",
    workers: int = 0,
    deterministic: bool = True,
    on_epoch: Callable[[EpochStats], None] | None = None,
    on_step: Callable[[int, int], None] | None = None,
    music: MusicBank | None = None,
) -> TrainingResult:
    """Train one seed to completion and return its result. Writes no results file.

    `checkpoint_dir` of None trains without saving, which is what the tests do. When
    it is given, the checkpoint is rewritten every time validation accuracy improves
    and carries the config and the seed inside it -- see
    :mod:`sentinel_kws.train.checkpoint` for why a `.pt` that names a config file
    instead of carrying one is a silent failure waiting to happen.

    `on_epoch` receives each :class:`EpochStats` as it lands. A thirty-epoch run that
    prints nothing until it finishes is a run people kill at epoch four.
    `on_step` receives `(steps done, total steps)` after every optimizer step, for a
    progress display; nothing it does can reach the model or the stats.

    `music` is the train side of the music split (`data.music_bank`), required when
    `augment.music_unknown_share` is set. The split's manifest digest then joins the
    input hash, so a run under a changed split cannot pass as the same experiment;
    a baseline run's input hash is the manifest hash it always was.
    """
    share = config.augment.music_unknown_share
    if share and music is None:
        raise ValueError("augment.music_unknown_share is set; pass the music bank")
    input_hash = manifest_hash(splits)
    if share:
        assert music is not None
        input_hash = hash_mapping(
            {
                "manifest_hash": input_hash,
                "music_split_sha256": music.index["manifest_sha256"],
                "music_archive_sha256": music.index["archive_sha256"],
            }
        )
    variant = variant_suffix(to_mapping(config))
    started = time.perf_counter()
    seed_everything(seed, deterministic=deterministic)
    target_device = resolve_device(device) if isinstance(device, str) else device

    train_backgrounds = BackgroundBank.open(cache.directory, splits, "train")
    val_backgrounds = BackgroundBank.open(cache.directory, splits, "val")
    test_backgrounds = BackgroundBank.open(cache.directory, splits, "test")

    front_end = LogMelSpectrogram(config.features, config.data.sample_rate)
    front_end.to(target_device)
    model = model_from_config(config, num_classes=NUM_CLASSES)
    model.to(target_device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)

    # The val plan is built once. It is a pure function of (manifest, eval seed,
    # split, snr), so rebuilding it per epoch would produce the same tuple at a cost;
    # building it once also makes it structurally impossible for an epoch index to
    # reach it. Clean, because checkpoint selection needs one fixed condition and the
    # noise conditions are the sweep's job, not the curve's.
    val_plan = build_eval_plan(
        splits,
        val_backgrounds,
        config.data,
        split="val",
        eval_seed=config.data.seed,
        snr_db=None,
    )

    def plan_for(epoch: int) -> tuple[Example, ...]:
        return build_train_epoch(
            splits, train_backgrounds, config.data, config.augment, epoch, seed, music
        )

    # Sized from epoch 0's plan, and only epoch 0's: the composition is fixed across
    # epochs -- the target count, the unknown draw and the silence count all follow
    # from the manifest and the ratios -- so the schedule's horizon is known before
    # the run rather than discovered at the end of it. Later plans are built one at a
    # time; materialising all thirty at once is a million-odd Example objects held
    # for the whole run to save a few milliseconds each.
    first_plan = plan_for(0)
    steps_per_epoch = math.ceil(len(first_plan) / config.train.batch_size)
    total_steps = steps_per_epoch * config.train.epochs
    warmup_steps = min(
        int(round(config.train.warmup_epochs * steps_per_epoch)), total_steps - 1
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_scale(
            step, total_steps, warmup_steps, config.train.scheduler
        ),
    )

    history: list[EpochStats] = []
    best_accuracy = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    checkpoint_path: Path | None = None

    for epoch in range(config.train.epochs):
        epoch_started = time.perf_counter()
        plan = first_plan if epoch == 0 else plan_for(epoch)
        model.train()
        loader = DataLoader(
            PlanDataset(plan, cache, train_backgrounds, music=music),
            batch_size=config.train.batch_size,
            # The plan is already shuffled, by a generator seeded from (seed, epoch).
            # Leaving the shuffle here would hand the data order to torch's global
            # RNG and, with workers, to their forked copies of it -- reproducible
            # only by accident.
            shuffle=False,
            num_workers=workers,
            drop_last=False,
        )
        running_loss = 0.0
        seen = 0
        correct = 0
        for waveforms, targets in loader:
            waveforms = waveforms.to(target_device)
            targets = targets.to(target_device)
            logits = model(front_end(waveforms))
            loss = criterion(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            batch = int(targets.numel())
            running_loss += float(loss.detach()) * batch
            correct += int((logits.detach().argmax(dim=1) == targets).sum())
            seen += batch
            if on_step is not None:
                # The scheduler steps once per batch, so its count is the global step.
                on_step(scheduler.last_epoch, total_steps)

        evaluation = evaluate_plan(
            model,
            front_end,
            val_plan,
            cache,
            val_backgrounds,
            split="val",
            snr_db=None,
            batch_size=config.train.batch_size,
            device=target_device,
            workers=workers,
            label_smoothing=config.train.label_smoothing,
        )
        improved = evaluation.top1 > best_accuracy
        if improved:
            best_accuracy = evaluation.top1
            best_epoch = epoch
            # A deep copy, not a reference: the live state_dict's tensors are the
            # ones the next epoch trains in place, so a reference would "restore"
            # the final weights and quietly turn best-val selection into last-epoch.
            best_state = deepcopy(model.state_dict())
            if checkpoint_dir is not None:
                checkpoint_path = save_checkpoint(
                    Path(checkpoint_dir) / checkpoint_name(seed, variant),
                    model,
                    config,
                    seed=seed,
                    epoch=epoch,
                    val_accuracy=evaluation.top1,
                )

        stats = EpochStats(
            epoch=epoch,
            train_loss=running_loss / seen,
            train_accuracy=_accuracy_from(correct, seen),
            val_loss=evaluation.loss,
            val_accuracy=evaluation.top1,
            learning_rate=float(optimizer.param_groups[0]["lr"]),
            seconds=time.perf_counter() - epoch_started,
            improved=improved,
        )
        history.append(stats)
        if on_epoch is not None:
            on_epoch(stats)

    if best_state is None:
        raise RuntimeError(
            "training produced no best epoch; train.epochs must be at least 1"
        )
    model.load_state_dict(best_state)

    # Test is touched exactly here, once, on the weights validation chose. Clean
    # condition: the noise conditions are the SNR sweep's measurement, and folding
    # one of them into the headline number would make it neither the clean accuracy
    # nor the sweep.
    test_evaluation = evaluate_plan(
        model,
        front_end,
        build_eval_plan(
            splits,
            test_backgrounds,
            config.data,
            split="test",
            eval_seed=config.data.seed,
            snr_db=None,
        ),
        cache,
        test_backgrounds,
        split="test",
        snr_db=None,
        batch_size=config.train.batch_size,
        device=target_device,
        workers=workers,
    )

    return TrainingResult(
        seed=seed,
        epochs=tuple(history),
        best_epoch=best_epoch,
        val_accuracy=best_accuracy,
        test_accuracy=test_evaluation.top1,
        parameters=model.parameter_count(),
        duration_seconds=time.perf_counter() - started,
        input_hash=input_hash,
        architecture=model.describe(),
        test_evaluation=test_evaluation,
        checkpoint_path=checkpoint_path,
    )
