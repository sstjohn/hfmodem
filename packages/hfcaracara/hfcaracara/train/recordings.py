# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recordings of speech, cut into overs of 12 seconds."""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
import zlib

import numpy as np
from scipy.signal import resample_poly

from hfmodem.caracara import speech

FRAMES = 300                            # 40 ms each
SAMPLES = FRAMES * 4 * speech.HOP
KINDS = {'.wav', '.flac', '.mp3', '.ogg', '.oga', '.opus', '.aif', '.aiff'}
_SKIP, _TAKE = 75, 300                  # seconds: a LibriVox recording begins with its announcement
_FADE = 400
_VOICING = (0, .05, .1, .15, .2, .25, .3, .4, .6), (-.36, -.24, -.08, .12, .26, .33, .38, .42, .47)


@dataclass(frozen=True)
class Recording:
    path: Path
    name: str                           # unlike any other in its folder, and the same on every computer
    radio: bool = False                 # radio talk, which the receiver practises more often than its share

    @property
    def key(self) -> int:
        return zlib.crc32(self.name.encode())

    @property
    def label(self) -> str:
        return f'{self.path.stem[:60]}-{self.key:08x}'


def recordings(folder: Path, radio: bool = False) -> tuple[list[Recording], list[Recording]]:
    """Those to learn from, and one in forty held out to check with."""
    every = [Recording(path, path.relative_to(folder).as_posix(), radio)
             for path in folder.rglob('*') if path.suffix.lower() in KINDS and not path.name.startswith('.')]
    if len(every) < 2:
        raise ValueError(f'{folder} needs at least two recordings of speech ({", ".join(sorted(KINDS))})')
    every.sort(key=lambda recording: (recording.key, recording.name))
    held = max(1, len(every) // 40)
    return every[held:], every[:held]


def read(path: Path) -> np.ndarray:
    """Up to five minutes, 16,000 samples a second."""
    import soundfile
    with soundfile.SoundFile(path) as file:
        rate = file.samplerate
        if file.frames > (_SKIP + _TAKE + 45) * rate:
            file.seek(_SKIP * rate)
        samples = file.read(_TAKE * rate, always_2d=True).mean(1)
    common = gcd(rate, speech.RATE)
    return resample_poly(samples, speech.RATE // common, rate // common) if rate != speech.RATE else samples


def overs(recording: Recording, seed: int) -> np.ndarray:
    """Whole overs, each at a loudness of its own, as 16 bits hold them."""
    if recording.path.suffix == '.pcm':
        sound = np.fromfile(recording.path, '<i2') / 32768
    else:
        sound = read(recording.path)
    sound = sound[:len(sound) // SAMPLES * SAMPLES].reshape(-1, SAMPLES)
    draw = np.random.default_rng([seed, recording.key])
    loudness = 10 ** (draw.uniform(-34, -14, (len(sound), 1)) / 20)
    sound = sound * loudness / (np.sqrt(np.mean(sound ** 2, 1, keepdims=True)) + 1e-4)
    return np.round(np.clip(sound, -1, 1) * 32767) / 32768


def paused(sound: np.ndarray, draw: np.random.Generator) -> np.ndarray:
    """The same overs beginning and pausing in true silence, as a synthesizer or a noise gate leaves it."""
    sound = sound.copy()
    rise = np.linspace(0, 1, _FADE)
    for over in sound:
        gaps = [(0, draw.integers(1600, 40000))]
        gaps += [(draw.integers(40000, 170000), draw.integers(1600, 24000)) for _ in range(draw.integers(0, 3))]
        for start, length in gaps:
            end = min(start + length, SAMPLES - _FADE)
            over[start:end] = 0
            over[end:end + _FADE] *= rise
            if start:
                over[start - _FADE:start] *= rise[::-1]
        if draw.random() < .3:          # the last bit of a converter
            over += draw.integers(-1, 2, SAMPLES) / 32768
    return sound


def heard(said: np.ndarray) -> np.ndarray:
    """The rows of one over from `speech.frames`, as RADE V2 has them: pitch counts up, and glides from
    each voiced moment to the next; voicing is centred on zero."""
    rows = said.reshape(-1, speech.SHAPE + 2).astype(np.float32)
    voicing = np.interp(rows[:, -1], *_VOICING)
    voiced = np.flatnonzero(voicing > 0)
    pitch = 1.5 - rows[voiced, -2]
    rows[:, -2] = np.interp(np.arange(len(rows)), voiced, pitch) if len(voiced) else 0
    rows[:, -1] = voicing
    return rows.reshape(said.shape)
