"""The pre-registered grid of trigger policies, and how each one is named.

The question this grid serves: does any aggregator beat mean5's trade-off frontier?
At a threshold of 0.5 the shipped policy already hits most test commands, so
threshold alone recovers detections at a false-activation cost. A different
aggregator is worth adopting only if it reaches a better (hit rate, false-activation
rate) point than any threshold of mean5.

Decisions, and what each guards against:

- **The grid is a constant, not a config value.** It is pre-registered; a grid read
  from a file that can be edited after the dev results are seen is a grid chosen on
  them. Changing it is a new `GRID_VERSION`, which no record of the old one can claim.
- **Thresholds are not here.** They come from `eval.threshold_sweep`, as for every
  other sweep, so a policy point is `(policy, threshold)` and the sweep stays the
  one place the operating points are listed.
- **No policy may smooth over more windows than the instrument.** The detection
  stream is laid out for the shipped five-window smoothing (`detection.gap_samples`,
  `detection.tolerance_samples`). A shorter buffer can only fire earlier, so that
  layout bounds it; a longer one could fire outside every tolerance and be scored as
  a gap firing. :func:`within` refuses it.
- **The current policy is a grid point, named, not special-cased.** `mean5` goes
  through the identical code as the rest, which is what lets its counts be checked
  against the committed detail files.

Standard library only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from sentinel_kws import streaming

#: Bumped with any change to :data:`GRID`.
GRID_VERSION = "trigger-policy-grid-v1"


@dataclass(frozen=True)
class Policy:
    """One aggregator over one smoothing length. `votes` is 0 unless `vote`."""

    aggregator: str
    smoothing_windows: int
    votes: int = 0

    def __post_init__(self) -> None:
        # Validation lives in StreamConfig; building one here makes a Policy that
        # StreamConfig would refuse impossible to hold.
        dataclasses.replace(streaming.StreamConfig(), **self.overrides())

    def overrides(self) -> dict[str, object]:
        return {
            "aggregator": self.aggregator,
            "smoothing_windows": self.smoothing_windows,
            "votes": self.votes,
        }

    @property
    def label(self) -> str:
        if self.aggregator == "vote":
            return f"vote{self.votes}of{self.smoothing_windows}"
        return f"{self.aggregator}{self.smoothing_windows}"

    def apply(self, stream: streaming.StreamConfig) -> streaming.StreamConfig:
        """`stream` with this policy's aggregation; the threshold is left alone."""
        return dataclasses.replace(stream, **self.overrides())


#: Mean over 1, 2, 3 or 5 windows; max over 3 or 5; a 2-of-3 or a 3-of-5 vote.
GRID: tuple[Policy, ...] = (
    Policy("mean", 1),
    Policy("mean", 2),
    Policy("mean", 3),
    Policy("mean", 5),
    Policy("max", 3),
    Policy("max", 5),
    Policy("vote", 3, 2),
    Policy("vote", 5, 3),
)

#: The policy every published record was measured under.
CURRENT = Policy("mean", 5)


def within(policy: Policy, instrument: streaming.StreamConfig) -> None:
    """Raise unless `policy` can be scored on a stream laid out for `instrument`."""
    if policy.smoothing_windows > instrument.smoothing_windows:
        raise ValueError(
            f"policy {policy.label} smooths over {policy.smoothing_windows} windows, "
            f"more than the instrument's {instrument.smoothing_windows}: its firings "
            "could fall outside every clip's tolerance and be scored as gap firings"
        )


def by_label(label: str) -> Policy:
    for policy in GRID:
        if policy.label == label:
            return policy
    raise ValueError(f"no policy {label!r} in {GRID_VERSION}; have {[p.label for p in GRID]}")
