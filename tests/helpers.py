"""Fixture helpers: a miniature Speech Commands tree with real WAV files.

Small enough to build per test session, shaped like the real archive: speakers
partitioned by the official lists, 25-ish non-target words outnumbering the
targets, and background recordings longer than a clip.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from sentinel_kws import splits as splits_module
from sentinel_kws.labels import TARGET_WORDS

SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000

#: Deliberately many more unknown words than target words, as in the real
#: archive, so an unthinned split really is dominated by _unknown_.
UNKNOWN_WORDS = (
    "bed", "bird", "cat", "dog", "happy", "house", "marvin", "sheila", "tree", "wow",
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "backward", "follow", "forward", "learn", "visual",
)

BACKGROUND_FILES = (
    "doing_the_dishes.wav",
    "dude_miaowing.wav",
    "exercise_bike.wav",
    "pink_noise.wav",
    "running_tap.wav",
    "white_noise.wav",
)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def tone(seed: int, length: int) -> np.ndarray:
    """A distinguishable int16 waveform, unique per seed."""
    rng = np.random.default_rng(seed)
    t = np.arange(length) / SAMPLE_RATE
    wave_form = 0.4 * np.sin(2 * np.pi * rng.uniform(120, 3000) * t)
    wave_form += 0.05 * rng.standard_normal(length)
    return np.clip(wave_form * 32767, -32768, 32767).astype(np.int16)


def build_tree(
    root: Path,
    train_speakers: int = 8,
    val_speakers: int = 3,
    test_speakers: int = 3,
    utterances: int = 2,
    clip_samples: int = CLIP_SAMPLES,
) -> Path:
    speakers = [f"spk{i:03d}" for i in range(train_speakers + val_speakers + test_speakers)]
    val = set(speakers[train_speakers : train_speakers + val_speakers])
    test = set(speakers[train_speakers + val_speakers :])

    val_keys: list[str] = []
    test_keys: list[str] = []
    seed = 0
    for speaker in speakers:
        for word in (*TARGET_WORDS, *UNKNOWN_WORDS):
            for index in range(utterances):
                seed += 1
                filename = f"{speaker}_nohash_{index}.wav"
                # Vary the length: real clips are often shorter than one second,
                # which is what makes the centre-padding decision matter.
                length = clip_samples if seed % 3 else clip_samples // 2
                write_wav(root / word / filename, tone(seed, length))
                key = f"{word}/{filename}"
                if speaker in val:
                    val_keys.append(key)
                elif speaker in test:
                    test_keys.append(key)

    for offset, name in enumerate(BACKGROUND_FILES):
        write_wav(
            root / splits_module.BACKGROUND_DIRNAME / name,
            tone(9000 + offset, clip_samples * 3),
        )

    (root / splits_module.VALIDATION_LIST).write_text(
        "\n".join(val_keys) + "\n", encoding="utf-8"
    )
    (root / splits_module.TESTING_LIST).write_text(
        "\n".join(test_keys) + "\n", encoding="utf-8"
    )
    return root


#: A miniature MUSAN, laid out as the real archive is: one recording per subset, and
#: one music track per vocals group. Values are (subset, tone seed).
MUSAN_MEMBERS = {
    "musan/speech/librivox/speech-librivox-0000.wav": ("speech", 1),
    "musan/music/fma/music-fma-0000.wav": ("music", 2),
    "musan/music/fma/music-fma-0001.wav": ("music", 4),
    "musan/music/fma/music-fma-0002.wav": ("music", 5),
    "musan/noise/free-sound/noise-free-sound-0000.wav": ("noise", 3),
}

#: The real format, `<id> <genres> <Y|N> <artist>`; music-fma-0002 is left out, as
#: 15 real tracks are.
MUSAN_ANNOTATIONS = {
    "musan/music/fma/ANNOTATIONS": "music-fma-0000 pop Y Someone\n"
    "music-fma-0001 blues N Someone_Else\n",
}


def build_musan_tarball(
    directory: Path,
    members: dict[str, tuple[str, int]] = MUSAN_MEMBERS,
    rate: int = SAMPLE_RATE,
    seconds: float = 3.0,
    annotations: dict[str, str] = MUSAN_ANNOTATIONS,
) -> Path:
    """A gzipped tar shaped like musan.tar.gz, with non-audio members in it."""
    import io
    import tarfile

    source = directory / "tree"
    for name, (_, seed) in members.items():
        write_wav(source / name, tone(seed, int(seconds * SAMPLE_RATE)), sample_rate=rate)
    archive = directory / "musan.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / "musan", arcname="musan")
        readme = b"MUSAN README\n"
        info = tarfile.TarInfo("musan/README")
        info.size = len(readme)
        tar.addfile(info, io.BytesIO(readme))
        # After the tracks, so a reader that needs them up front fails here.
        for name, text in annotations.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    return archive
