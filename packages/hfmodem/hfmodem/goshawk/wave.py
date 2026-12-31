# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Data2G burst framing at 8 kHz."""
from dataclasses import dataclass, field

import numpy as np

from .codec import encode
from .framing import FRONT_SAMPLES as FRONT_SAMPLES
from .framing import Header, address, gray, ofdm, pilots, rotate
from .modes import CONTROL, Mode, labels, points
from .tables import load

try:
    from ._opening import FRONT, N4
except ModuleNotFoundError:  # Unbuilt checkout
    from .opening import generate
    FRONT, N4 = generate()

SYNC = np.array([pow(3, i, 17)-1 for i in range(16)])
_PHASES = {200: N4, **{int(b): v for b, v in load()['phases'].items()}}
PILOT = {b: np.exp(2j*np.pi*np.asarray(s)/1024) for b, s in _PHASES.items()}


def tones(blocks):
    freq = np.concatenate([np.repeat(base+np.asarray(values)*space, length)
                           for values, base, space, length in blocks])
    audio = np.cos(2*np.pi*np.r_[0, np.cumsum(freq[:-1]) % 8000]/8000)
    ramp = np.sin(np.linspace(0, np.pi/2, 80))**2
    audio[:80] *= ramp
    audio[-80:] *= ramp[::-1]
    return audio


def grid(mode):
    return (500, 62.5, 128) if mode.band == 'T32' else (1300, 25 if mode.q == 4 else 50, mode.symbol)


def tone_wave(header, words):
    m = header.mode
    body = gray(labels(np.concatenate(words), m.q))
    h = header.symbols()
    if m.band == 'T32':
        return tones([(np.r_[h, body[:156], 2*SYNC, h, body[156:]], *grid(m))])
    blocks = [(np.r_[SYNC, h], 1300, 25, 320)]
    if header.double:
        split = 7040//m.symbol
        blocks.extend([(body[:split], *grid(m)), (np.r_[SYNC[::-1], h], 1300, 25, 320)])
        body = body[split:]
    return tones([*blocks, (body, *grid(m))])


def parallel_wave(header, words):
    m = header.mode
    pilot, reference = PILOT[m.band], PILOT[header.band]
    h = header.symbols()
    wide = m.band >= 1200
    head = np.vstack((h, reference)) if wide else np.vstack((h[:5], reference, h[5:], reference))
    mask = pilots(m.band, header.count*m.frames)
    frames = np.broadcast_to(pilot, mask.shape).copy()
    data = points(m.alphabet)[labels(np.concatenate(words), m.q)].reshape(header.count, -1)
    frames[~mask] = rotate(data.T.ravel(), header.count, len(pilot))
    if wide:
        frames = np.vstack((frames[:12], pilot.conj(), h, pilot.conj(), frames[12:]))
    scale = np.sqrt(len(reference)/len(pilot))
    return np.r_[np.zeros(160), ofdm(reference, True), ofdm(head), scale*ofdm(frames), scale*ofdm(pilot), np.zeros(160)]


@dataclass(frozen=True)
class Block:
    payload: bytes
    mask: int = 0
    version: int = 0
    source: bytes = field(default=b"", compare=False, repr=False)


@dataclass(frozen=True)
class Burst:
    mode: Mode
    blocks: tuple
    call: str = ''
    double: bool = False
    id_call: str = ''
    acceptance: bool = False
    front: bool = True

    @property
    def header(self):
        mode = self.mode
        width = 3 if not mode.frames else 5 if mode.width == 500 else 6
        return Header(mode, len(self.blocks)-int(not mode.frames), self.double and not mode.frames,
                      address(self.call, width) if self.call else None, self.front)

    @property
    def samples(self):
        return self.header.samples

    def render(self):
        h = self.header
        words = [encode(CONTROL if not self.mode.frames and i == 0 else self.mode,
                        b.payload, b.mask, h.wire_position(i), b.version) for i, b in enumerate(self.blocks)]
        if h.double:
            control = self.blocks[0]
            words.insert(1, encode(CONTROL, control.payload, control.mask, position=1, version=1))
        wave = parallel_wave(h, words) if self.mode.frames else tone_wave(h, words)
        if self.front and h.band in FRONT:
            level = np.sqrt(h.band//50) if self.mode.frames else 1.
            wave = np.r_[level*tones([(FRONT[h.band], 1300, 50, 160)]), wave]
        return wave
