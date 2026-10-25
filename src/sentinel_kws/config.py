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

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

#: Repository-relative location of the shipped configuration.
DEFAULT_CONFIG_NAME = "base.yaml"

#: The music-as-`_unknown_` variant: `base.yaml` with one key changed. Its rows are
#: rendered beside the baseline's, PENDING until its records exist.
INTERVENTION_CONFIG_NAME = "music-unknown.yaml"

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
    #: Share of `_unknown_` drawn from the training side of the MUSAN music split.
    #: `None` is the baseline: no music. See :data:`_OMITTED_WHEN_UNSET`.
    music_unknown_share: float | None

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
        share = self.music_unknown_share
        if share is not None and not 0.0 <= share < 1.0:
            raise ValueError(f"augment.music_unknown_share must be in [0, 1), got {share}")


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


#: Learning-rate schedules `train.scheduler` may name. A name absent here raises
#: rather than falling back to a constant rate: a run that silently trained without
#: the schedule its config names produces a results record that misreports it.
SCHEDULERS: frozenset[str] = frozenset({"cosine", "constant"})


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation schedule. One seed is one run; `seeds` lists the runs to make.

    `warmup_epochs` is a config value rather than a constant because it interacts
    with `epochs`: the same warmup that is a gentle start over 30 epochs is most of
    the run over 2, and a smoke run that spends its whole budget warming up trains
    at a rate no full run ever uses.
    """

    epochs: int
    batch_size: int
    lr: float
    scheduler: str
    warmup_epochs: float
    label_smoothing: float
    seeds: list[int]

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"train.epochs must be at least 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"train.batch_size must be at least 1, got {self.batch_size}")
        if self.lr <= 0:
            raise ValueError(f"train.lr must be positive, got {self.lr}")
        if self.scheduler not in SCHEDULERS:
            raise ValueError(
                f"unknown train.scheduler {self.scheduler!r}; known schedules are "
                f"{sorted(SCHEDULERS)}"
            )
        if not 0.0 <= self.warmup_epochs < self.epochs:
            raise ValueError(
                f"train.warmup_epochs must be in [0, epochs), got "
                f"{self.warmup_epochs} against epochs={self.epochs}: a warmup that "
                "covers the whole run never reaches the configured rate"
            )
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(
                f"train.label_smoothing must be in [0, 1), got {self.label_smoothing}"
            )
        if not self.seeds:
            raise ValueError("train.seeds must list at least one seed")


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation sweeps. `None` in the SNR sweep is the clean condition.

    `threshold_sweep` is the set of trigger thresholds a false-activation run
    replays its posteriors at. Declared here rather than as a flag so adding a
    threshold is a config change that lands in the record's config body, the same
    way an SNR condition does.

    It is `None` only in a config rebuilt from a checkpoint trained before the key
    existed -- see :data:`_ADDED_AFTER_FIRST_CHECKPOINTS`. A config file must
    declare it.
    """

    snr_db_sweep: list[float | None]
    threshold_sweep: list[float] | None

    def __post_init__(self) -> None:
        if self.threshold_sweep is None:
            return
        if not self.threshold_sweep:
            raise ValueError(
                "eval.threshold_sweep is empty: a sweep of nothing measures nothing"
            )
        for value in self.threshold_sweep:
            # The same bound TriggerPolicy enforces. Caught here so a typo fails at
            # load time, not an hour into a pass over the audio.
            if not 0.0 < float(value) <= 1.0:
                raise ValueError(f"eval.threshold_sweep value {value} is not in (0, 1]")
        if len({float(v) for v in self.threshold_sweep}) != len(self.threshold_sweep):
            raise ValueError(
                f"eval.threshold_sweep {self.threshold_sweep} names a threshold twice"
            )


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

    def __post_init__(self) -> None:
        sweep = self.eval.threshold_sweep
        if sweep is not None and float(self.stream.threshold) not in {float(v) for v in sweep}:
            # The configured threshold is the one the daemon runs at. A sweep that
            # leaves it out measures every operating point except the deployed one.
            raise ValueError(
                f"eval.threshold_sweep {sweep} does not include stream.threshold "
                f"{self.stream.threshold}"
            )


#: Keys added to the config after the first checkpoints were trained, by section.
#:
#: A checkpoint stores its config's values, and `from_mapping` rebuilds them
#: strictly, so a new key would make every earlier checkpoint unloadable. These keys
#: may be absent from a *stored* mapping and come back as `None` -- "this run had no
#: such setting", which is true -- rather than as a default the run never used. None
#: of them shapes the model's graph or what it is fed at inference; a key that did
#: would belong in a checkpoint version bump, not here. `music_unknown_share` shapes
#: only what training drew, and every earlier checkpoint drew no music. `load_config`
#: never consults this: a config file must declare every key.
_ADDED_AFTER_FIRST_CHECKPOINTS: dict[str, frozenset[str]] = {
    "eval": frozenset({"threshold_sweep"}),
    "augment": frozenset({"music_unknown_share"}),
}


#: Keys a config file may leave out, and that serialization leaves out when unset
#: (absent, None or zero), by section.
#:
#: The exception to "a config file must declare every key", for one reason: a key
#: that every earlier run lacked, if `base.yaml` declared it or `to_mapping` emitted
#: its default, would change the baseline's config hash, and every committed
#: baseline record would stop matching a config that still means exactly what it
#: meant. Unset is the baseline, so it hashes as the baseline did; only a variant
#: config that sets the key hashes differently.
_OMITTED_WHEN_UNSET: dict[str, frozenset[str]] = {
    "augment": frozenset({"music_unknown_share"}),
}


def variant_suffix(config: Mapping[str, Any]) -> str:
    """The suffix a run's checkpoint and every record task carry, from its config.

    Derived, never passed as a flag: a retrain under a changed config that kept the
    baseline's names would overwrite `best_seed0.pt` and file its records as the
    baseline's, and nothing downstream could tell them apart. Takes the mapping form
    because that is what a record carries, so `sentinel report` re-derives it from
    the record and refuses a task that disagrees. The baseline's suffix is empty.
    """
    share = config.get("augment", {}).get("music_unknown_share")
    return f"-music{float(share):g}" if share else ""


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


def intervention_config_path() -> Path:
    return default_config_path().with_name(INTERVENTION_CONFIG_NAME)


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

    for name, keys in _OMITTED_WHEN_UNSET.items():
        if isinstance(raw[name], dict):
            for key in keys:
                raw[name].setdefault(key, None)
    sections = {name: _build(cls, raw[name], name) for name, cls in _SECTIONS.items()}
    if sections["eval"].threshold_sweep is None:
        raise KeyError(
            f"config file {config_path}: eval.threshold_sweep is null; a config file "
            "must declare the thresholds a false-activation run measures"
        )
    return Config(source=config_path, **sections)  # type: ignore[arg-type]


def from_mapping(payload: Any) -> Config:
    """Rebuild a :class:`Config` from the mapping :func:`to_mapping` produced.

    Routed through the same strict section builder `load_config` uses, so a
    checkpoint written by a build whose config carried a key this one does not know
    raises here, naming the key, rather than constructing a Config with a silently
    defaulted field -- which is how a model gets rebuilt at the wrong `n_mels` and
    fed a spectrogram it was never trained on.

    `source` comes back as None: the file the values came from is not part of them.
    """
    if not isinstance(payload, dict):
        raise TypeError(f"config mapping must be a mapping, got {type(payload).__name__}")
    missing = sorted(set(_SECTIONS) - set(payload))
    unknown = sorted(set(payload) - set(_SECTIONS))
    if missing:
        raise KeyError(f"config mapping is missing section(s) {missing}")
    if unknown:
        raise KeyError(f"config mapping has unknown section(s) {unknown}")
    sections = {}
    for name, cls in _SECTIONS.items():
        section = dict(payload[name])
        for key in _ADDED_AFTER_FIRST_CHECKPOINTS.get(name, frozenset()):
            section.setdefault(key, None)
        sections[name] = _build(cls, section, name)
    return Config(source=None, **sections)  # type: ignore[arg-type]


def to_mapping(config: Config) -> dict[str, Any]:
    """The config as plain JSON-able data, for a results record or a checkpoint.

    `source` is deliberately excluded. It is where the file happened to live, not
    what it said, and including it would make `results.hash_mapping` return a
    different config hash for the same settings read from a different checkout --
    so two runs that used identical settings would look like they did not.
    """
    return {
        name: {
            f.name: _plain(getattr(section, f.name))
            for f in fields(section)
            if getattr(section, f.name) or f.name not in _OMITTED_WHEN_UNSET.get(name, ())
        }
        for name, section in ((n, getattr(config, n)) for n in _SECTIONS)
    }


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
