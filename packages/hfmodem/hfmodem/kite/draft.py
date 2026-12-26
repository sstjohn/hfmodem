# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Aether HF's draft air interface, v0.1, as numbers.

Followed: `docs/spec/air-interface.md` at commit 74ede348c of 2026-12-22, link
protocol 13. Nothing else in this package holds a constant of the draft.

The published vectors identify the Zadoff-Chu pilots (root 7). NumPy's
default_rng gives the data and control preambles from seeds 4649 and 7919.
The chips use the draft's seed 20260913 and correlation limits. The tone
patterns are Costas rows selected from seed 20260924 by the shifted-hit
test in patterns.py, generated at wheel build time or cached locally.
"""
from functools import cache
from typing import NamedTuple

import numpy as np

REVISION = '74ede348c'
PROTOCOL = 13

RATE = 8000
AUDIO_CENTRE_HZ = 1500
CRC24A = 0x864CFB
#: Every SNR is for 3 kHz and an OFDM frame's average power; a tone frame goes
#: out this much above it.
SNR_BANDWIDTH_HZ = 3000
TONE_LEVEL_DB = 5.5


class Kind(NamedTuple):
    """A frame's name, payload and code; `tones` or a constellation carries it."""
    name: str
    payload: int
    graph: int
    lift: int
    coded: int
    bits: int
    #: Tone kinds: data slots, data symbols in a slot, first pattern, patterns.
    slots: int = 0
    split: int = 1
    pattern: int = 0
    versions: int = 4
    #: The air a middle or fast kind is on; None on both.
    air: int | None = None
    #: Where the sync blocks start, in slots.
    blocks: tuple = (0, 57, 126)

    @property
    def tones(self):
        return 1 << self.bits


TONE_KINDS = (
    Kind('tone-control', 7, 2, 14, 224, 4, slots=56, pattern=0, versions=1, blocks=(0, 33, 72)),
    Kind('tone-24', 24, 2, 28, 440, 4, slots=110, pattern=1),
    Kind('tone-36', 36, 2, 40, 440, 4, slots=110, pattern=5),
    Kind('tone50-51', 51, 2, 56, 880, 4, slots=110, split=2, pattern=9, air=2300),
    Kind('tone50-75', 75, 1, 30, 880, 4, slots=110, split=2, pattern=13, air=2300),
    Kind('tone100-105', 105, 2, 88, 1760, 4, slots=110, split=4, pattern=17, air=2300),
    Kind('tone100-153', 153, 1, 60, 1760, 4, slots=110, split=4, pattern=21, air=2300),
    Kind('tone4x100-51', 51, 2, 56, 880, 2, slots=110, split=4, pattern=25, air=500),
    Kind('tone4x100-75', 75, 1, 30, 880, 2, slots=110, split=4, pattern=29, air=500),
    Kind('tone4x100-93', 93, 1, 36, 880, 2, slots=110, split=4, pattern=33, air=500),
)
TONE_SYMBOL = 320
TONE_GLIDE = 32
TONE_FADE = 16
#: Mean ratio over the 24 sync tones, each clipped; and how many must be strongest.
TONE_THRESHOLD, TONE_CLIP = 3.0, 10.0
TONE_HITS, TONE_SECOND_BLOCK_HITS = 12, 4
TONE_OFFSET_HZ = 150
#: The middle block tells a count when it has this many hits and this lead.
COUNT_HITS, COUNT_LEAD = 5, 3


def __getattr__(name):
    if name == 'PATTERNS':
        from .patterns import load

        globals()['PATTERNS'] = load()
        return globals()['PATTERNS']
    raise AttributeError(name)


# -- OFDM

FFT, PREFIX, PERIOD = 200, 48, 248
PREAMBLE_SYMBOLS = 2
FULL_PILOT_EVERY = 8
PILOT_EVERY = 4


def _preambles(carriers):
    return tuple(np.random.default_rng(seed).choice([1., -1.], (carriers + 1) // 2)
                 for seed in (4649, 7919))


@cache
def _chips(size, modes, limit, first=0):
    rng = np.random.default_rng(20260913)
    book = np.empty((4 * modes, size))
    count = 0
    while count < len(book):
        rows = 1. - 2. * rng.integers(2, size=(256, size))
        rows = rows[(np.abs(rows @ book[:count].T) <= limit).all(axis=1)]
        while len(rows) and count < len(book):
            book[count] = rows[0]
            count += 1
            rows = rows[1:][np.abs(rows[1:] @ rows[0]) <= limit]

    # Unused narrow modes still constrain all subsequent draws.
    return {(mode, version): book[version * modes + mode]
            for mode in range(first, modes) for version in range(4)}


class Air(NamedTuple):
    width: int
    carriers: int
    pilots: np.ndarray
    #: Signs of the even carriers, which say whether data or control follows.
    data_preamble: np.ndarray
    control_preamble: np.ndarray
    threshold: float
    modes: tuple
    control: Kind

    @property
    def chips(self):
        if self.width == 500:
            return _chips(32, len(self.modes), 8, first=3)
        return _chips(168, len(self.modes), 32)


_m = np.arange(57)
WIDE = Air(
    2300, 57, np.exp(-7j * np.pi * _m * (_m + 1) / 57),
    *_preambles(57), .36,
    (Kind('BPSK-1/5', 26, 2, 30, 1176, 1), Kind('BPSK-1/3', 46, 2, 52, 1176, 1),
     Kind('BPSK-1/2', 70, 2, 72, 1176, 1), Kind('QPSK-1/3', 95, 2, 80, 2352, 2),
     Kind('QPSK-1/2', 144, 2, 120, 2352, 2), Kind('QPSK-2/3', 193, 2, 160, 2352, 2),
     Kind('PSK8-1/2', 217, 2, 176, 3528, 3), Kind('PSK8-2/3', 291, 2, 240, 3528, 3),
     Kind('QAM16-1/2', 291, 2, 240, 4704, 4), Kind('QAM16-2/3', 389, 2, 320, 4704, 4),
     Kind('QAM16-3/4', 438, 1, 176, 4704, 4), Kind('QAM64-2/3', 585, 1, 224, 7056, 6),
     Kind('QAM64-3/4', 658, 1, 256, 7056, 6), Kind('QAM64-5/6', 732, 1, 288, 7056, 6)),
    Kind('control', 7, 2, 14, 420, 1))
_m = np.arange(12)
NARROW = Air(
    500, 12, np.exp(-7j * np.pi * _m * _m / 12), *_preambles(12), .56,
    (Kind('QPSK-1/3', 0, 2, 0, 448, 2),) * 3 + (
        Kind('QPSK-1/2', 25, 2, 28, 448, 2), Kind('QPSK-2/3', 34, 2, 40, 448, 2),
        Kind('PSK8-1/2', 39, 2, 44, 672, 3), Kind('PSK8-2/3', 53, 2, 56, 672, 3),
        Kind('QAM16-1/2', 53, 2, 56, 896, 4), Kind('QAM16-2/3', 71, 2, 72, 896, 4),
        Kind('QAM16-3/4', 81, 1, 32, 896, 4), Kind('QAM64-2/3', 109, 2, 96, 1344, 6),
        Kind('QAM64-3/4', 123, 1, 48, 1344, 6), Kind('QAM64-5/6', 137, 1, 52, 1344, 6)),
    Kind('control', 7, 2, 14, 160, 2))
AIRS = {air.width: air for air in (WIDE, NARROW)}
#: Data symbols after the preamble.
LONG, SHORT = 32, 12


def _qam(bits):
    """TS 38.211 §5.1: alternate bits label the in-phase and quadrature levels."""
    half = bits // 2
    labels = (np.arange(1 << bits)[:, None] >> np.arange(bits)[::-1]) & 1

    def level(b):
        value = 1
        for i in range(half - 1, 0, -1):
            value = (1 << (half - i)) - (1 - 2 * b[:, i]) * value
        return (1 - 2 * b[:, 0]) * value
    points = level(labels[:, ::2]) + 1j * level(labels[:, 1::2])
    return points / np.sqrt(np.mean(np.abs(points) ** 2))


#: Points by label, most significant bit first, for each number of bits.
CONSTELLATIONS = {1: np.array([1, -1], complex), 2: _qam(2), 4: _qam(4), 6: _qam(6),
                  3: np.exp(.25j * np.pi * np.array([0, 1, 3, 2, 7, 6, 4, 5]))}

# -- the ladder (§4) and the link's clock (§9)

#: Each air's rungs as (kind, SNR in dB our receiver loses a tenth of its frames at), the
#: ones the draft leaves unused left out.
LADDERS = {
    2300: tuple(zip(TONE_KINDS[1:7], (-18.8, -17.1, -16., -14.2, -13.1, -11.2))) + tuple(
        (WIDE.modes[mode], snr) for mode, snr in ((1, -3.2), (2, -1.8), (3, -.4), (4, 1.4), (5, 2.9), (6, 4.7), (8, 6.),
                                                 (9, 8.9), (10, 9.9), (11, 13.9), (12, 15.6), (13, 16.9))),
    500: tuple(zip((*TONE_KINDS[1:3], *TONE_KINDS[7:10]), (-18.8, -17.1, -14.3, -13., -11.1))) + tuple(
        (NARROW.modes[mode], snr) for mode, snr in ((3, -5.2), (4, -3.6), (5, -2.1), (7, -.1), (8, 2.), (9, 3.5),
                                                    (10, 6.9), (11, 8.8), (12, 10.4))),
}
#: The ordinary control frame's, and the slowest ordinary data frame, which a call goes in.
CONTROL_SNR_DB = {2300: -5.1, 500: -4.5}
CALLING = {2300: WIDE.modes[0], 500: NARROW.modes[3]}

DECODE_S, KEY_S, GUARD_S, SLACK_S = .30, .35, .05, .35
LEVELS_S = (0., .5, 1., 2.)
WINDOW_S = {False: 4., True: 10.}
"""An open window's length after an ordinary header and after a floor one."""
FRAMES = 6
REPEAT_WINDOW = 16
SILENT_SLOTS = 8
LINK_TIMER_S = 45.
"""At least, and four exchanges of the size in use."""
