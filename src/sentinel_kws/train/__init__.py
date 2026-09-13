"""Training and evaluation. Torch lives here and in `models`, nowhere else.

`sampling` decides what an example is, `features.mel_numpy` decides what a feature
is, `streaming` decides what a detection is -- all of them numpy-only, so an
offline replay or an on-device run imports them without a training stack. This
package is what turns those decisions into a trained checkpoint and a set of
numbers, and it is the only other place torch is allowed.

Nothing here writes a results file. :func:`~sentinel_kws.train.loop.train_one_seed`
returns a record-shaped result and :mod:`sentinel_kws.train.evaluate` returns
metrics; the CLI builds the :class:`~sentinel_kws.results.ResultRecord` and writes
it. That split is what keeps both testable without a filesystem, and it keeps the
provenance collection -- the part that must not be skipped -- in one place.
"""

from __future__ import annotations

from sentinel_kws.train.checkpoint import (
    CHECKPOINT_VERSION,
    Checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from sentinel_kws.train.evaluate import (
    EvaluationResult,
    evaluate_plan,
    evaluate_split,
    snr_sweep,
)
from sentinel_kws.train.loop import (
    EpochStats,
    TrainingResult,
    resolve_device,
    seed_everything,
    train_one_seed,
)

__all__ = [
    "CHECKPOINT_VERSION",
    "Checkpoint",
    "EpochStats",
    "EvaluationResult",
    "TrainingResult",
    "evaluate_plan",
    "evaluate_split",
    "load_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "seed_everything",
    "snr_sweep",
    "train_one_seed",
]
