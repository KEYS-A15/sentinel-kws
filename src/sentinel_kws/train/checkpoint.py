"""Reading and writing a self-describing checkpoint.

**A `.pt` file carries the config and the seed that produced it.** Not the path of
a config file -- the config's own values, and the seed. A checkpoint that names
`configs/base.yaml` is unreadable the moment that file changes, and the failure is
silent: the weights load, the front end is rebuilt at a different `n_mels` or a
different `hop_length`, and the model is fed a spectrogram it was never trained on.
Nothing raises. The accuracy is just wrong, and it looks like a training problem.

So `sentinel eval` never takes a `--config` for the model: it reads the config out
of the checkpoint and rebuilds exactly the graph and exactly the front end that
were trained. The config on disk selects the *data* for a run; the config in the
checkpoint describes the *model* in it, and a mismatch between them is reported
rather than resolved.

Everything stored is a tensor or a JSON-native primitive, so
`torch.load(weights_only=True)` can read it. A checkpoint that requires arbitrary
unpickling is a checkpoint that cannot be loaded from an untrusted source, and this
project's are meant to be shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from sentinel_kws.config import Config, from_mapping, to_mapping
from sentinel_kws.labels import LABELS
from sentinel_kws.models import model_from_config
from sentinel_kws.models.dscnn import DSCNN

#: Bumped when the stored layout changes incompatibly, so a loader can tell a
#: checkpoint it understands from one it would half-read.
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class Checkpoint:
    """A loaded checkpoint: the graph, plus everything needed to describe it.

    `config` is the parsed config that trained the model, reconstructed from the
    values stored in the file rather than re-read from disk.
    """

    model: DSCNN
    config: Config
    seed: int
    epoch: int
    val_accuracy: float
    labels: tuple[str, ...]
    version: int = CHECKPOINT_VERSION


def save_checkpoint(
    path: Path | str,
    model: DSCNN,
    config: Config,
    seed: int,
    epoch: int,
    val_accuracy: float,
) -> Path:
    """Write a checkpoint, creating its directory. Returns the path written.

    The label order is stored alongside the weights. It is baked into the classifier
    and into every confusion matrix derived from it, and a checkpoint that does not
    carry it can be reinterpreted by a later reordering of `labels.LABELS` without
    anything failing.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": CHECKPOINT_VERSION,
            "state_dict": model.state_dict(),
            "config": to_mapping(config),
            "seed": int(seed),
            "epoch": int(epoch),
            "val_accuracy": float(val_accuracy),
            "labels": list(LABELS),
            "architecture": model.describe(),
        },
        target,
    )
    return target


def load_checkpoint(
    path: Path | str, map_location: torch.device | str = "cpu"
) -> Checkpoint:
    """Read a checkpoint and rebuild the model it describes, in eval mode.

    `eval()` here rather than at the call site: the difference between train and
    eval mode is dropout and the batch-norm statistics, and a model evaluated in
    train mode reports an accuracy that no deployment will reproduce. Forgetting the
    call is the single easiest way to publish a wrong number, so the loader does not
    hand back a model it is possible to forget it on.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"no checkpoint at {source}")
    payload = torch.load(source, map_location=map_location, weights_only=True)

    missing = sorted(
        {"version", "state_dict", "config", "seed", "epoch", "val_accuracy", "labels"}
        - set(payload)
    )
    if missing:
        raise ValueError(f"checkpoint {source} is missing field(s) {missing}")
    version = int(payload["version"])
    if version > CHECKPOINT_VERSION:
        raise ValueError(
            f"checkpoint {source} is version {version}, this build understands "
            f"{CHECKPOINT_VERSION}: loading it would silently drop fields"
        )
    labels = tuple(str(label) for label in payload["labels"])
    if labels != LABELS:
        raise ValueError(
            f"checkpoint {source} was trained on class order {labels}, this build "
            f"uses {LABELS}. Loading it would reinterpret every output index."
        )

    config = from_mapping(payload["config"])
    model = model_from_config(config, num_classes=len(labels))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return Checkpoint(
        model=model,
        config=config,
        seed=int(payload["seed"]),
        epoch=int(payload["epoch"]),
        val_accuracy=float(payload["val_accuracy"]),
        labels=labels,
        version=version,
    )


def checkpoint_name(seed: int, variant: str = "") -> str:
    """`best_seed<N><variant>.pt` -- the seed and variant in the filename, so neither
    a sweep nor a retrain under another config collides.

    One file per seed rather than one `best.pt` overwritten by each run: three seeds
    of a sweep sharing a filename means two of the three checkpoints do not exist by
    the time anyone looks, and the accuracy record for those seeds can never be
    re-derived. The variant (`config.variant_suffix`) is the same failure across
    configs: a music retrain named `best_seed0.pt` would replace the baseline every
    baseline record was measured on.
    """
    return f"best_seed{int(seed)}{variant}.pt"


def config_matches(checkpoint: Checkpoint, config: Config) -> list[str]:
    """Section names where a checkpoint's config disagrees with another one.

    Returned rather than raised: `sentinel eval` legitimately runs a checkpoint
    against a config whose `eval` section has been extended with a new SNR, and only
    the sections that shape the model and its input make the two incompatible. The
    caller decides which disagreements matter.
    """
    stored = to_mapping(checkpoint.config)
    given = to_mapping(config)
    return sorted(name for name in stored if stored[name] != given.get(name))
