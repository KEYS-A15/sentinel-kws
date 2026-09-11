"""Dataset layer: waveform cache, sampling policy, and the torch loader.

`wavio`, `cache` and `sampling` are numpy and standard library only -- the
sampling policy has to be executable without torch so an offline replay and an
on-device run can share it. `dataset` is the only module here that imports torch.
"""
