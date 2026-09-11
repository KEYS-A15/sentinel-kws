"""The twelve-class label scheme.

The class order is fixed and public because it is baked into every checkpoint,
every ONNX export and every confusion matrix in results/. Reordering it would
silently reinterpret existing artefacts rather than break them, so it is defined
once here and imported everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

UNKNOWN_LABEL = "_unknown_"
SILENCE_LABEL = "_silence_"

#: The ten target words of the canonical Speech Commands 12-class task.
TARGET_WORDS: tuple[str, ...] = (
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
)

#: All twelve classes in model-output order.
LABELS: tuple[str, ...] = (*TARGET_WORDS, UNKNOWN_LABEL, SILENCE_LABEL)

NUM_CLASSES: int = len(LABELS)

#: Read-only so an accidental write in one caller cannot corrupt the mapping for
#: every other caller in the process.
LABEL_TO_INDEX: Mapping[str, int] = MappingProxyType(
    {label: index for index, label in enumerate(LABELS)}
)

UNKNOWN_INDEX: int = LABEL_TO_INDEX[UNKNOWN_LABEL]
SILENCE_INDEX: int = LABEL_TO_INDEX[SILENCE_LABEL]

#: Classes that describe the absence of a command rather than a command. The
#: streaming trigger refuses to fire on these; a "detection" of _unknown_ is a
#: rejection, not an activation.
NON_COMMAND_INDICES: frozenset[int] = frozenset({UNKNOWN_INDEX, SILENCE_INDEX})


def label_for_directory(directory_name: str) -> str:
    """Map a Speech Commands word directory to one of the twelve classes.

    Any directory outside the ten targets is _unknown_ rather than an error: the
    v0.02 archive added five words to v0.01, and a version bump of the dataset
    must not crash the manifest builder.
    """
    return directory_name if directory_name in TARGET_WORDS else UNKNOWN_LABEL


def index_for_directory(directory_name: str) -> int:
    """Class index for a Speech Commands word directory."""
    return LABEL_TO_INDEX[label_for_directory(directory_name)]


def is_command(index: int) -> bool:
    """Whether a class index names an actual command word.

    Guards the trigger: _unknown_ and _silence_ must never produce a detection,
    however confident the model is.
    """
    if not 0 <= index < NUM_CLASSES:
        raise ValueError(f"class index {index} out of range for {NUM_CLASSES} classes")
    return index not in NON_COMMAND_INDICES
