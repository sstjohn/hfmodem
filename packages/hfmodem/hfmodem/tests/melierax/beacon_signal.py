# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a receiver hears of the NCDXF beacons, on a simulated path."""
import numpy as np

from hfmodem.core.cwid import keying as morse
from hfmodem.melierax import beacon

RATE = beacon.RATE
NOISE = 0.01
#: A whole multiple of three minutes, when 4U1UN is on 20 m.
ROUND = 1_798_360_200


def tone(snr_db, hz, seconds, rng, spread_hz=0.0):
    """A carrier `snr_db` above `NOISE` in 2500 Hz; `spread_hz` makes it fade."""
    t = np.arange(round(seconds * RATE)) / RATE
    wave = np.exp(2j * np.pi * (hz * t + rng.random()))
    if spread_hz:
        paths = (rng.normal(size=64) + 1j * rng.normal(size=64)) / np.sqrt(128)
        wave = wave * (np.exp(2j * np.pi * np.outer(t, rng.normal(0, spread_hz / 2, 64))) @ paths)
    return NOISE * np.sqrt(2 * 10 ** (snr_db / 10) * 2500 / (RATE / 2)) * wave.real


def shaped(envelope):
    rise = np.hanning(31)
    return np.convolve(envelope, rise / rise.sum(), 'same')


def beacon_audio(call, snr_db, rng, *, hz=1500.0, spread_hz=0.0, steps=beacon.POWERS_W):
    """One turn of a beacon whose 100 W come in at `snr_db`."""
    envelope = np.zeros(beacon.SLOT_S * RATE)
    for start, end, group in beacon.keying(call):
        watts = 100.0 if group < len(call) else steps[(group - len(call)) // 2]
        envelope[round(start * RATE):round(end * RATE)] = np.sqrt(watts / 100)
    return shaped(envelope) * tone(snr_db, hz, beacon.SLOT_S, rng, spread_hz)


def band_audio(seconds, begins, heard, rng, *, band_m=20, late_s=0.1, **path):
    """`seconds` of a band from the Unix time `begins`, with `heard` naming the S/N of each beacon that comes in."""
    audio = rng.normal(0, NOISE, round(seconds * RATE))
    first = int(begins // beacon.SLOT_S) * beacon.SLOT_S
    for at in range(first, int(begins + seconds) + 1, beacon.SLOT_S):
        call = beacon.on_air(band_m, at).call
        if call in heard:
            add(audio, beacon_audio(call, heard[call], rng, **path), at + late_s - begins)
    return audio


def add(audio, part, at_s):
    start = round(at_s * RATE)
    part = part[max(0, -start):]
    start = max(0, start)
    part = part[:max(0, len(audio) - start)]
    audio[start:start + len(part)] += part


def morse_audio(seconds, wpm, snr_db, rng, *, hz):
    """Somebody else's Morse: words of random letters, already under way."""
    parts, skipped, count = [], rng.integers(5 * RATE), round(seconds * RATE)
    while sum(map(len, parts)) < skipped + count:
        word = ''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'), rng.integers(1, 7)))
        parts += [np.full(round(s * 20 / wpm * RATE), float(on)) for on, s in morse(word, 20.0)]
        parts.append(np.zeros(round(7 * 1.2 / wpm * RATE)))
    return shaped(np.concatenate(parts)[skipped:skipped + count]) * tone(snr_db, hz, seconds, rng)
