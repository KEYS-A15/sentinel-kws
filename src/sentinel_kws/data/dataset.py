"""The torch loader. The only module in `data/` that imports torch.

It is deliberately thin. Everything that decides *what* an item is lives in
`sampling`, which is numpy-only and therefore executable during an offline
replay; this class only renders a plan that has already been decided and hands
the result to torch.

The dataset yields **waveforms**, not features. Feature extraction is batched in
`features.mel_torch` on the training side, and a per-item front end here would
be a second feature path to keep in sync with the deployed one -- the exact
divergence the parity test exists to prevent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from sentinel_kws.data.cache import BackgroundBank, WaveformCache
from sentinel_kws.data.music_bank import MusicBank
from sentinel_kws.data.sampling import Example, render


class PlanDataset(Dataset):
    """A fixed plan of :class:`Example`, rendered on access.

    Constructed from a plan rather than from a split, so the caller is forced to
    say which policy produced it. A train epoch is `build_train_epoch(..., epoch)`
    and an evaluation pass is `build_eval_plan(...)`; there is no mode flag here
    that could be left at the wrong value.

    Rendering happens in `__getitem__` rather than up front: a train epoch is
    ~85k one-second clips, and materialising them all would cost gigabytes of RAM
    to save work the dataloader workers do in parallel anyway.
    """

    def __init__(
        self,
        plan: Sequence[Example],
        cache: WaveformCache,
        backgrounds: BackgroundBank,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        music: MusicBank | None = None,
    ) -> None:
        if not plan:
            raise ValueError("plan is empty: nothing to iterate")
        self.plan = tuple(plan)
        self.cache = cache
        self.backgrounds = backgrounds
        self.transform = transform
        self.music = music

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        example = self.plan[index]
        waveform = render(example, self.cache, self.backgrounds, self.music)
        if self.transform is not None:
            waveform = self.transform(waveform)
        # from_numpy on a fresh array: render() always returns one, so no tensor
        # ever aliases the memmap and no in-place augmentation can reach the cache.
        return torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32)), int(
            example.label_index
        )

    def labels(self) -> torch.Tensor:
        """Every label in plan order, for class weights or a stratified check."""
        return torch.tensor([e.label_index for e in self.plan], dtype=torch.long)
