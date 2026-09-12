"""Model definitions. The only package in this project that imports torch.

Everything else -- the sampling policy, the canonical front end, the trigger
policy, the results schema -- is numpy and standard library, so an offline replay
or an on-device run can import it without a training stack installed. Torch is
confined here.

Models are built through :func:`build_model`, which dispatches on `model.name`
from the config. A caller that constructs :class:`~.dscnn.DSCNN` directly bypasses
that dispatch, and the results record would then name an architecture chosen by
the config while the graph came from somewhere else.
"""

from __future__ import annotations

from sentinel_kws.config import Config, ModelConfig
from sentinel_kws.labels import NUM_CLASSES
from sentinel_kws.models.dscnn import ARCHITECTURE, DSCNN, SeparableBlock

#: Architecture name -> constructor. A name absent here raises rather than
#: falling back to a default: silently training a different architecture than the
#: config names produces a results file that misreports what ran.
ARCHITECTURES: dict[str, type[DSCNN]] = {ARCHITECTURE: DSCNN}


def build_model(
    model: ModelConfig,
    n_mels: int,
    num_classes: int = NUM_CLASSES,
) -> DSCNN:
    """Construct the architecture named by `model.name`."""
    try:
        constructor = ARCHITECTURES[model.name]
    except KeyError:
        raise ValueError(
            f"unknown model.name {model.name!r}; known architectures are "
            f"{sorted(ARCHITECTURES)}"
        ) from None
    return constructor(model, n_mels=n_mels, num_classes=num_classes)


def model_from_config(config: Config, num_classes: int = NUM_CLASSES) -> DSCNN:
    """Build the model a whole config describes.

    `n_mels` is taken from the `features` section rather than duplicated in the
    `model` section: the model's input width *is* the front end's output width, and
    two places to state it is one place to get it wrong.
    """
    return build_model(config.model, n_mels=config.features.n_mels, num_classes=num_classes)


__all__ = [
    "ARCHITECTURE",
    "ARCHITECTURES",
    "DSCNN",
    "SeparableBlock",
    "build_model",
    "model_from_config",
]
