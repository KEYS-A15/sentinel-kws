"""Typed access to `configs/base.yaml`.

Every parameter that shapes a feature, a split or an augmentation lives in the
YAML and is read through here. Nothing downstream hardcodes an n_fft or an SNR
range, because a value duplicated between a config file and a source file
eventually disagrees with itself, and the results JSON then records a
configuration that was not the one that ran.

A missing or unknown key raises, naming the key. Silently defaulting a key would
let a typo (`n_mel:` for `n_mels:`) run a whole training sweep at the wrong
setting and report it under the right one.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

#: Repository-relative location of the shipped configuration.
DEFAULT_CONFIG_NAME = "base.yaml"

T = TypeVar("T")


def _build(cls: type[T], section: Any, path: str) -> T:
    """Construct a config dataclass from a YAML mapping, strictly.

    Both missing and unexpected keys raise. The second half matters as much as
    the first: an unread key in the config file looks like it is in effect and is
    not.
    """
    if not isinstance(section, dict):
        raise TypeError(
            f"config section {path!r} must be a mapping, "
            f"got {type(section).__name__}"
        )
    expected = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    given = set(section)
    missing = sorted(expected - given)
    unknown = sorted(given - expected)
    if missing:
        raise KeyError(f"config section {path!r} is missing key(s) {missing}")
    if unknown:
        raise KeyError(f"config section {path!r} has unknown key(s) {unknown}")
    return cls(**section)  # type: ignore[call-arg]


@dataclass(frozen=True)
class DataConfig:
    """Dataset location and class-balance policy."""

    root: str
    sample_rate: int
    clip_seconds: float
    seed: int
    unknown_ratio: float
    silence_ratio: float

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"data.sample_rate must be positive, got {self.sample_rate}")
        if self.clip_seconds <= 0:
            raise ValueError(f"data.clip_seconds must be positive, got {self.clip_seconds}")
        if not 0.0 <= self.unknown_ratio < 1.0:
            raise ValueError(f"data.unknown_ratio must be in [0, 1), got {self.unknown_ratio}")
        if not 0.0 <= self.silence_ratio < 1.0:
            raise ValueError(f"data.silence_ratio must be in [0, 1), got {self.silence_ratio}")

    @property
    def clip_samples(self) -> int:
        return int(round(self.clip_seconds * self.sample_rate))

    @property
    def root_path(self) -> Path:
        """The dataset root as a path, parsed from the POSIX-style config value."""
        return Path(*Path(self.root.replace("\\", "/")).parts)


@dataclass(frozen=True)
class FeatureConfig:
    """Log-mel front-end parameters, shared by training and the daemon.

    One object feeds both `features.mel_numpy` and `features.mel_torch`, so the
    deployed feature path cannot drift from the trained one by a stale constant.
    """

    n_fft: int
    hop_length: int
    win_length: int
    n_mels: int
    f_min: float
    f_max: float

    def __post_init__(self) -> None:
        if self.win_length > self.n_fft:
            raise ValueError(
                f"features.win_length ({self.win_length}) must not exceed n_fft "
                f"({self.n_fft}): the window has to fit in the transform"
            )
        for name in ("n_fft", "hop_length", "win_length", "n_mels"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f"features.{name} must be positive, got {getattr(self, name)}"
                )
        if self.f_min < 0:
            raise ValueError(f"features.f_min must be non-negative, got {self.f_min}")
        if self.f_max <= self.f_min:
            raise ValueError(
                f"features.f_max ({self.f_max}) must exceed f_min ({self.f_min})"
            )

    @property
    def n_freqs(self) -> int:
        """Number of rfft bins, the width of one spectrogram column."""
        return self.n_fft // 2 + 1


@dataclass(frozen=True)
class AugmentConfig:
    """Train-time augmentation. Never applied to val or test."""

    time_shift_ms: float
    noise_prob: float
    snr_db_range: list[float]

    def __post_init__(self) -> None:
        if self.time_shift_ms < 0:
            raise ValueError(
                f"augment.time_shift_ms must be non-negative, got {self.time_shift_ms}"
            )
        if not 0.0 <= self.noise_prob <= 1.0:
            raise ValueError(f"augment.noise_prob must be in [0, 1], got {self.noise_prob}")
        if len(self.snr_db_range) != 2 or self.snr_db_range[0] > self.snr_db_range[1]:
            raise ValueError(
                f"augment.snr_db_range must be [low, high] with low <= high, "
                f"got {self.snr_db_range}"
            )


@dataclass(frozen=True)
class ModelConfig:
    """Architecture shape. Width and depth are config, never constants.

    A model whose width lives in a source constant cannot be swept, and the
    results record would carry a `model` section that does not describe the graph
    that ran.

    `stem_kernel`, `stem_stride` and `block_kernel` are `(n_mels, n_frames)` --
    frequency first, time second, matching the tensor layout the model is fed.
    """

    name: str
    width: int
    blocks: int
    stem_kernel: list[int]
    stem_stride: list[int]
    block_kernel: list[int]
    dropout: float

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError(f"model.width must be positive, got {self.width}")
        if self.blocks < 1:
            raise ValueError(f"model.blocks must be at least 1, got {self.blocks}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"model.dropout must be in [0, 1), got {self.dropout}")
        for name in ("stem_kernel", "stem_stride", "block_kernel"):
            value = getattr(self, name)
            # A scalar kernel would broadcast to both axes silently, and a
            # frequency kernel applied along time is a different architecture
            # reported under the same name.
            if len(value) != 2 or any(int(v) <= 0 for v in value):
                raise ValueError(
                    f"model.{name} must be two positive ints as (n_mels, n_frames), "
                    f"got {value}"
                )

    @property
    def stem_kernel_size(self) -> tuple[int, int]:
        return (int(self.stem_kernel[0]), int(self.stem_kernel[1]))

    @property
    def stem_stride_size(self) -> tuple[int, int]:
        return (int(self.stem_stride[0]), int(self.stem_stride[1]))

    @property
    def block_kernel_size(self) -> tuple[int, int]:
        return (int(self.block_kernel[0]), int(self.block_kernel[1]))


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    scheduler: str
    label_smoothing: float
    seeds: list[int]


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation sweep. `None` in the sweep is the clean condition."""

    snr_db_sweep: list[float | None]


@dataclass(frozen=True)
class StreamConfigSection:
    window_seconds: float
    hop_seconds: float
    smoothing_windows: int
    threshold: float
    cooldown_seconds: float


@dataclass(frozen=True)
class Config:
    """The whole configuration file, parsed."""

    data: DataConfig
    features: FeatureConfig
    augment: AugmentConfig
    model: ModelConfig
    train: TrainConfig
    eval: EvalConfig
    stream: StreamConfigSection
    source: Path | None = None


_SECTIONS: dict[str, type] = {
    "data": DataConfig,
    "features": FeatureConfig,
    "augment": AugmentConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
    "stream": StreamConfigSection,
}


def default_config_path() -> Path:
    """Locate `configs/base.yaml` relative to the installed package.

    Walking up from `__file__` rather than from the working directory, so a job
    launched from any directory reads the same file.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / DEFAULT_CONFIG_NAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"could not locate configs/{DEFAULT_CONFIG_NAME} above {Path(__file__).resolve()}"
    )


def load_config(path: Path | str | None = None) -> Config:
    """Parse a configuration file into typed sections."""
    config_path = Path(path) if path is not None else default_config_path()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"config file {config_path} must contain a top-level mapping")

    missing = sorted(set(_SECTIONS) - set(raw))
    unknown = sorted(set(raw) - set(_SECTIONS))
    if missing:
        raise KeyError(f"config file {config_path} is missing section(s) {missing}")
    if unknown:
        raise KeyError(f"config file {config_path} has unknown section(s) {unknown}")

    sections = {name: _build(cls, raw[name], name) for name, cls in _SECTIONS.items()}
    return Config(source=config_path, **sections)  # type: ignore[arg-type]
