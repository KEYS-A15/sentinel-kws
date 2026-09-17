"""Evaluation: top-1, per class, the confusion matrix, and the SNR sweep.

**Everything is derived from one confusion matrix.** Top-1, per-class accuracy and
the false-positive rates all come out of the same `(true, predicted)` counts rather
than being accumulated separately. Separate accumulators drift -- a per-class
figure computed over a slightly different set from the top-1 it is published beside
is the kind of disagreement nobody notices until the two are quoted together -- and
a single matrix makes each number checkable against the others.

**Top-1 is not the number that predicts deployment, and this module says so.** The
twelve-class evaluation set is about 90% command words, so a model that answers
"yes" to a tenth of the unknown speech it hears loses about one point of top-1 and
becomes unusable in a room where people are talking. What the deployed trigger does
on non-command speech is the `_unknown_` false-positive rate:
:attr:`EvaluationResult.unknown_false_positive_rate`, reported separately at every
condition of the sweep. It is not the same measurement as the false-activation rate
on continuous audio -- that one is Phase 7, on the streaming path, with a duration
attached -- but it is the clip-level number that predicts it.

**Two passes per condition, over two sets.** Top-1 is measured on the thinned
twelve-class plan, which is comparable to published Speech Commands numbers. The
`_unknown_` false-positive rate is measured by a separate rejection pass over every
unknown clip in the split (:func:`~sentinel_kws.data.sampling.build_rejection_plan`):
the thinned set's few hundred unknowns put an interval of about three points on the
rate, as wide as the differences between adjacent SNR conditions, so it could not
tell a trend from sampling error.

**Held-out noise only.** Every plan is built against the evaluated split's own
:class:`~sentinel_kws.data.cache.BackgroundBank`, and `build_eval_plan` re-checks
it. An SNR curve measured against noise the model trained on is a memorisation
score that looks like robustness.

**One pass per condition.** The sweep does not reuse a forward pass across SNRs;
each condition is its own plan and its own pass, because the clips are mixed
differently at each one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from sentinel_kws.config import Config
from sentinel_kws.data.cache import BackgroundBank, WaveformCache
from sentinel_kws.data.dataset import PlanDataset
from sentinel_kws.data.sampling import Example, build_eval_plan, build_rejection_plan
from sentinel_kws.features.mel_torch import LogMelSpectrogram
from sentinel_kws.labels import LABELS, NON_COMMAND_INDICES, NUM_CLASSES, UNKNOWN_LABEL
from sentinel_kws.models.dscnn import DSCNN

# Re-exported: defined beside the schema so `reporting` resolves labels through the
# same function without importing torch.
from sentinel_kws.results import condition_label
from sentinel_kws.splits import DatasetSplits

__all__ = [
    "EvaluationResult",
    "condition_label",
    "evaluate_plan",
    "evaluate_split",
    "format_confusion",
    "snr_sweep",
    "sweep_metrics",
]


@dataclass(frozen=True)
class EvaluationResult:
    """One evaluation pass over one split at one condition.

    `confusion[t, p]` counts examples of true class `t` predicted as `p`, in
    `labels.LABELS` order. Every other figure here is a property derived from it, so
    a reader can recompute any of them from the matrix and get the same answer.
    """

    split: str
    snr_db: float | None
    confusion: np.ndarray
    loss: float

    def __post_init__(self) -> None:
        if self.confusion.shape != (NUM_CLASSES, NUM_CLASSES):
            raise ValueError(
                f"confusion matrix must be {(NUM_CLASSES, NUM_CLASSES)}, got "
                f"{self.confusion.shape}"
            )
        if int(self.confusion.sum()) == 0:
            raise ValueError(
                f"evaluation of {self.split!r} counted no examples: an accuracy over "
                "an empty set is not a measurement"
            )

    @property
    def condition(self) -> str:
        return condition_label(self.snr_db)

    @property
    def examples(self) -> int:
        return int(self.confusion.sum())

    @property
    def correct(self) -> int:
        return int(np.trace(self.confusion))

    @property
    def top1(self) -> float:
        return self.correct / self.examples

    @property
    def support(self) -> dict[str, int]:
        """Examples per true class -- the row sums, which are the plan's composition."""
        totals = self.confusion.sum(axis=1)
        return {label: int(n) for label, n in zip(LABELS, totals, strict=True)}

    @property
    def per_class_accuracy(self) -> dict[str, float | None]:
        """Recall per class, or None for a class the plan contained none of.

        None rather than zero. A class with no examples was not got wrong; it was
        not measured, and a zero there is a number the run never produced.
        """
        totals = self.confusion.sum(axis=1)
        return {
            label: (float(self.confusion[i, i]) / int(totals[i]) if totals[i] else None)
            for i, label in enumerate(LABELS)
        }

    def false_positive_rate(self, label: str) -> float | None:
        """Share of one non-command class predicted as some command word.

        Not one minus recall: `_unknown_` misread as `_silence_` is not a false
        activation, because the trigger fires on neither. Only leakage into the ten
        command classes counts, which is what the deployed policy will act on.
        """
        index = LABELS.index(label)
        if index not in NON_COMMAND_INDICES:
            raise ValueError(
                f"{label!r} is a command word; a false-positive rate is defined for "
                "the non-command classes, whose leakage into a command is what the "
                "trigger acts on"
            )
        total = int(self.confusion[index].sum())
        if not total:
            return None
        commands = [i for i in range(NUM_CLASSES) if i not in NON_COMMAND_INDICES]
        return float(self.confusion[index, commands].sum()) / total

    @property
    def unknown_false_positive_rate(self) -> float | None:
        """`_unknown_` clips predicted as a command word.

        The number that predicts deployment behaviour. See the module docstring:
        top-1 over a set that is 90% commands barely moves when this doubles.
        """
        return self.false_positive_rate(UNKNOWN_LABEL)

    @property
    def unknown_examples(self) -> int:
        """The denominator of :attr:`unknown_false_positive_rate`."""
        return self.support[UNKNOWN_LABEL]

    @property
    def silence_false_positive_rate(self) -> float | None:
        """`_silence_` clips predicted as a command word."""
        from sentinel_kws.labels import SILENCE_LABEL

        return self.false_positive_rate(SILENCE_LABEL)


@torch.no_grad()
def evaluate_plan(
    model: DSCNN,
    front_end: LogMelSpectrogram,
    plan: Sequence[Example],
    cache: WaveformCache,
    backgrounds: BackgroundBank,
    split: str,
    snr_db: float | None = None,
    batch_size: int = 128,
    device: torch.device | str = "cpu",
    workers: int = 0,
    label_smoothing: float = 0.0,
) -> EvaluationResult:
    """Run one pass over an already-built plan.

    Takes the plan rather than building it, so the same code path evaluates a plan
    from `build_eval_plan` and a plan an offline replay reconstructed from a results
    record. The model is put in eval mode here: dropout left on at evaluation
    reports an accuracy no deployment reproduces, and it is the easiest mistake in
    this file to make silently.

    `label_smoothing` defaults to 0 -- the loss reported is then the plain
    likelihood, comparable across configs. The training loop passes its configured
    value instead, so the train and val curves it prints sit on one axis.
    """
    was_training = model.training
    model.eval()
    front_end.eval()
    model.to(device)
    front_end.to(device)

    loader = DataLoader(
        PlanDataset(plan, cache, backgrounds),
        batch_size=batch_size,
        # No shuffle: an evaluation pass has no reason to reorder, and a shuffled
        # pass is only reproducible if the shuffle is.
        shuffle=False,
        num_workers=workers,
        drop_last=False,
    )
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing, reduction="sum")

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_loss = 0.0
    try:
        for waveforms, targets in loader:
            waveforms = waveforms.to(device)
            targets = targets.to(device)
            logits = model(front_end(waveforms))
            total_loss += float(criterion(logits, targets))
            predicted = logits.argmax(dim=1)
            np.add.at(
                confusion,
                (targets.cpu().numpy(), predicted.cpu().numpy()),
                1,
            )
    finally:
        if was_training:
            model.train()

    return EvaluationResult(
        split=split,
        snr_db=snr_db,
        confusion=confusion,
        loss=total_loss / int(confusion.sum()),
    )


def evaluate_split(
    model: DSCNN,
    front_end: LogMelSpectrogram,
    config: Config,
    splits: DatasetSplits,
    cache: WaveformCache,
    backgrounds: BackgroundBank,
    split: str,
    snr_db: float | None = None,
    device: torch.device | str = "cpu",
    workers: int = 0,
    eval_seed: int | None = None,
    label_smoothing: float = 0.0,
    rejection: bool = False,
) -> EvaluationResult:
    """Build one split's plan at one condition and evaluate it.

    `eval_seed` defaults to `data.seed`, not to the training seed. The evaluation
    set must be the same set for every seed of a sweep; letting the training seed
    reach it would make three seeds three different measurements presented as a
    mean.

    `rejection` evaluates the whole `_unknown_` pool instead of the twelve-class
    plan. That result populates one confusion row, and only its false-positive rate
    and unknown count mean anything.
    """
    seed = config.data.seed if eval_seed is None else eval_seed
    if rejection:
        plan = build_rejection_plan(
            splits, backgrounds, split=split, eval_seed=seed, snr_db=snr_db
        )
    else:
        plan = build_eval_plan(
            splits, backgrounds, config.data, split=split, eval_seed=seed, snr_db=snr_db
        )
    return evaluate_plan(
        model,
        front_end,
        plan,
        cache,
        backgrounds,
        split=split,
        snr_db=snr_db,
        batch_size=config.train.batch_size,
        device=device,
        workers=workers,
        label_smoothing=label_smoothing,
    )


def snr_sweep(
    model: DSCNN,
    front_end: LogMelSpectrogram,
    config: Config,
    splits: DatasetSplits,
    cache: WaveformCache,
    backgrounds: BackgroundBank,
    split: str = "test",
    device: torch.device | str = "cpu",
    workers: int = 0,
    eval_seed: int | None = None,
    progress: object = None,
    rejection: bool = False,
) -> dict[str, EvaluationResult]:
    """One evaluation per condition in `eval.snr_db_sweep`, keyed by condition name.

    `rejection` sweeps the whole-pool rejection pass instead of the twelve-class
    plan; the record takes top-1 from one sweep and the false-positive rate from the
    other.

    The conditions come from the config, so adding one to the YAML adds a pass here
    and a column in `reporting`. Ordered as the config lists them, which is how the
    table reads.

    `progress`, when given, is called with each finished :class:`EvaluationResult`.
    A full sweep is seven passes over the test split and a run that prints nothing
    for that whole time is a run people kill.
    """
    if not config.eval.snr_db_sweep:
        raise ValueError(
            "eval.snr_db_sweep is empty: a sweep with no conditions measures nothing"
        )
    results: dict[str, EvaluationResult] = {}
    for snr_db in config.eval.snr_db_sweep:
        result = evaluate_split(
            model,
            front_end,
            config,
            splits,
            cache,
            backgrounds,
            split=split,
            snr_db=snr_db,
            device=device,
            workers=workers,
            eval_seed=eval_seed,
            rejection=rejection,
        )
        if result.condition in results:
            raise ValueError(
                f"eval.snr_db_sweep names condition {result.condition!r} twice; the "
                "second pass would overwrite the first with no sign that it had"
            )
        results[result.condition] = result
        if callable(progress):
            progress(result)
    return results


def sweep_metrics(
    accuracy: Mapping[str, EvaluationResult],
    rejection: Mapping[str, EvaluationResult],
) -> dict[str, dict[str, float | int]]:
    """The `snr-sweep` metric mappings, shaped for a results record.

    Top-1 from the twelve-class sweep; the false-positive rate and its denominator
    from the rejection sweep. All three are keyed by condition and share one key set:
    a condition is in every mapping or in none. A condition whose false-positive
    rate is undefined -- no `_unknown_` examples -- is dropped from all three rather
    than from the rate alone, which the schema refuses, and renders as PENDING.
    """
    if not accuracy:
        raise ValueError("no sweep results to report")
    if set(accuracy) != set(rejection):
        raise ValueError(
            f"the accuracy sweep ran {sorted(accuracy)} and the rejection sweep ran "
            f"{sorted(rejection)}; one record cannot pair conditions only one measured"
        )
    measured = [
        name for name in accuracy if rejection[name].unknown_false_positive_rate is not None
    ]
    return {
        "accuracy_by_snr": {name: accuracy[name].top1 for name in measured},
        "unknown_false_positive_by_snr": {
            name: rejection[name].unknown_false_positive_rate for name in measured
        },
        "unknown_clips_by_snr": {name: rejection[name].unknown_examples for name in measured},
    }


def format_confusion(result: EvaluationResult) -> str:
    """The confusion matrix as a fixed-width text table, for a terminal.

    Printed, never written to `results/`: a matrix belongs in a record as data, and
    this is for the human watching the run.
    """
    width = max(len(label) for label in LABELS)
    header = " " * (width + 2) + " ".join(f"{label[:5]:>5}" for label in LABELS)
    lines = [header]
    for i, label in enumerate(LABELS):
        counts = " ".join(f"{int(n):>5}" for n in result.confusion[i])
        lines.append(f"{label:<{width}}  {counts}")
    return "\n".join(lines)
