# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""WSPR: 162 symbols of four-tone FSK, a second into an even minute.

The generators, interleaver, sync vector and tone spacing are from Andy Talbot G4JNT,
"The WSPR Coding Process" (June 2009), and appendix B of the WSPR 2.0 User's Guide
(Joe Taylor K1JT, 2010).

The message has no check of its own. What tells a decode from noise is how much of the
received soft weight its codeword contradicts, and whether it reads as a message.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter

from hfmodem.harrier.calls import Calls
from hfmodem.harrier.message import Impossible, Message
from hfmodem.harrier.window import Window, pieces
from hfmodem.harrier.wspr_message import BITS, unpack

SLOT_S = 120.0
START_S = 1.0
SYMBOL_S = 8192 / 12000
SPACING_HZ = 1 / SYMBOL_S
SYMBOLS = 162
DURATION_S = SYMBOLS * SYMBOL_S
#: From the lowest tone to the middle of the four, which is what a WSPR frequency names.
CENTRE_HZ = 1.5 * SPACING_HZ

_GENERATORS = (0xF2D05351, 0xE4613C47)
_STEPS = SYMBOLS // 2

SYNC = np.array([int(c) for c in (
    "110000001000111000100101111000000010010100000010110011010001101000011010101010010010"
    "110001101010001000001001001110110011010001110000010100110000000110101100011000")])

#: Where each coded bit goes in the transmission.
INTERLEAVE = np.array([i for i in (int(f"{n:08b}"[::-1], 2) for n in range(256)) if i < SYMBOLS])


def _encode(message: int) -> np.ndarray:
    register, out = 0, []
    for step in range(_STEPS):
        bit = message >> BITS - 1 - step & 1 if step < BITS else 0
        register = register << 1 & 0xFFFFFFFF | bit
        out += [(register & g).bit_count() & 1 for g in _GENERATORS]
    return np.array(out, dtype=np.uint8)


def symbols(message: int) -> np.ndarray:
    """The 162 tones that carry a 50-bit message."""
    data = np.empty(SYMBOLS, dtype=np.int64)
    data[INTERLEAVE] = _encode(message)
    return SYNC + 2 * data


def _phase(tones: np.ndarray, rate: float) -> np.ndarray:
    per = round(SYMBOL_S * rate)
    held = np.repeat(tones, per)
    return (np.cumsum(held) - held / 2) / per


def waveform(tones: np.ndarray, hz: float, rate: int) -> np.ndarray:
    """The audio of a transmission at unit amplitude, the middle of its four tones at `hz`."""
    phase = _phase(tones, rate)
    return np.cos(2 * np.pi * (phase + (hz - CENTRE_HZ) * np.arange(len(phase)) / rate))


_WINDOW = Window(seconds=192 * SYMBOL_S, lead_s=4.0, base=32 / SYMBOL_S, per=32)
EARLIEST_S, LATEST_S = -4.0, 4.5
#: The change of frequency over a transmission that is looked for, in hertz.
DRIFTS_HZ = np.arange(-4, 5)

#: How far the 162 sync bits must lean the right way to make a candidate. Noise reaches
#: about four and a half standard deviations, or 13.
SYNC_MIN = 15.0
MAX_CANDIDATES = 60
PASSES = 4
BEAM = 2000
#: A codeword stands when the share of each symbol's power that lies in the tone it names,
#: less three times the share of the soft weight it contradicts, reaches this. The limit was
#: set on off-air recordings: signals that fade or spread contradict more than a simulated
#: one of the same strength, and phase tells little, since some transmitters hold none.
FIT = 0.24
#: Most decodes reach this, and almost none of the false ones do.
SURE = 0.35
WEAKEST_DB = -33.0
#: Below the strongest signal of a slot by this much there is only what is left of it.
RANGE_DB = 60.0
CLEAR_HZ = 10.0


@dataclass(frozen=True)
class Decode:
    message: Message
    bits: int
    snr_db: float
    hz: float
    dt_s: float
    drift_hz: float
    sure: bool


_HOPS = 4
_STEP_HZ = SPACING_HZ / 2
_BAND = 8


def _power(spectrum: np.ndarray, low_hz: float, high_hz: float) -> np.ndarray:
    """Power every quarter symbol and every half tone, from a margin below the band."""
    per = 256 * int(np.ceil((high_hz - low_hz + 2 * _BAND * _STEP_HZ) / (256 * SPACING_HZ)))
    low = round((low_hz - _BAND * _STEP_HZ) / _WINDOW.bin_hz)
    band = spectrum[low:low + 192 * per]
    frames = np.lib.stride_tricks.sliding_window_view(fft.ifft(band, 192 * per), per)[::per // _HOPS]
    out = fft.fft(frames, 2 * per, axis=1)[:, :round((high_hz - low_hz) / _STEP_HZ) + 2 * _BAND]
    return out.real ** 2 + out.imag ** 2


def _candidates(power: np.ndarray, low_hz: float) -> tuple[np.ndarray, ...]:
    """Start times, middle frequencies and drifts where the sync bits stand out, best first."""
    hop = SYMBOL_S / _HOPS
    first = round((_WINDOW.lead_s + START_S + EARLIEST_S) / hop)
    count = round((LATEST_S - EARLIEST_S) / hop) + 1
    tones = [power[:, 2 * k:power.shape[1] - 6 + 2 * k] for k in range(4)]
    odd = (tones[1] + tones[3]) / np.maximum(sum(tones), 1e-20) - 0.5
    odd[power.sum(axis=1) <= 1e-9 * max(float(power.sum(axis=1).max()), 1e-20)] = 0
    margin = _BAND - 3
    width = odd.shape[1] - 2 * margin
    score = np.zeros((len(DRIFTS_HZ), count, width), dtype=np.float32)
    for d, drift in enumerate(DRIFTS_HZ):
        moved = np.round(drift * (np.arange(SYMBOLS) / (SYMBOLS - 1) - 0.5) / _STEP_HZ).astype(int)
        for n, (bit, shift) in enumerate(zip(SYNC, moved)):
            rows = odd[first + _HOPS * n:first + _HOPS * n + count,
                       margin + shift:margin + shift + width]
            if bit:
                score[d] += rows
            else:
                score[d] -= rows
    best = score.max(axis=0)
    t, f = np.nonzero((best == maximum_filter(best, (9, 3))) & (best > SYNC_MIN))
    order = np.argsort(-best[t, f])[:MAX_CANDIDATES]
    t, f = t[order], f[order]
    # Column f has its lowest tone at f half-tones above three below the band's edge.
    return ((first + t) * hop, low_hz + (f - 3) * _STEP_HZ + CENTRE_HZ,
            DRIFTS_HZ[score[:, t, f].argmax(axis=0)].astype(float))


def _tones(base: np.ndarray, start: np.ndarray, offset: np.ndarray, drift: np.ndarray) -> np.ndarray:
    """The complex correlation of every symbol with each of the four tones."""
    whole = SYMBOLS * _WINDOW.per
    level = pieces(base, start[:, None], whole)[:, 0]
    t = (np.arange(whole) + 0.5) / whole - 0.5
    turns = (offset[:, None] - CENTRE_HZ) * t * DURATION_S + drift[:, None] * t ** 2 / 2 * DURATION_S
    level = level * np.exp(-2j * np.pi * turns).astype(np.complex64)
    return fft.fft(level.reshape(-1, SYMBOLS, _WINDOW.per), axis=2)[:, :, :4]


def _refine(base: np.ndarray, start: np.ndarray, offset: np.ndarray, drift: np.ndarray):
    """Climb to the time, frequency and drift where the sync bits are clearest.

    Each symbol counts alike and by the stronger of its two tones: summed as they come, the
    few strong symbols of a fading signal pull the frequency away from the rest.
    """
    def score(start, offset, drift):
        size = np.abs(_tones(base, start, offset, drift))
        odd, even = np.maximum(size[:, :, 1], size[:, :, 3]), np.maximum(size[:, :, 0], size[:, :, 2])
        return ((odd - even) / np.maximum(size.sum(axis=2), 1e-12)) @ (2.0 * SYNC - 1)

    def climb(moved, steps):
        tried = np.stack([score(*moved(step)) for step in steps])
        return moved(np.asarray(steps)[tried.argmax(axis=0)])

    for wide in (2, 1):
        start, offset, drift = climb(lambda s: (start + s, offset, drift),
                                     [wide * k for k in range(-3, 4)])
        start, offset, drift = climb(lambda s: (start, offset + s, drift),
                                     [wide * k * 0.06 for k in range(-4, 5)])
        start, offset, drift = climb(lambda s: (start, offset, drift + s),
                                     [wide * k * 0.15 for k in range(-3, 4)])
    return start, offset, drift, score(start, offset, drift)


def _soft(tones: np.ndarray, size: int) -> np.ndarray:
    """Soft data bits, in coded order, from noncoherent blocks of `size` symbols.

    The sync bit is known, so a symbol is one of two tones and a block one of 2**size.
    """
    at = np.arange(SYMBOLS)
    pair = np.stack([tones[:, at, SYNC], tones[:, at, SYNC + 2]], axis=2)
    bits = np.arange(2 ** size)[:, None] >> np.arange(size - 1, -1, -1) & 1
    blocks = pair.reshape(len(pair), SYMBOLS // size, size, 2)
    total = np.abs(sum(blocks[:, :, k][:, :, bits[:, k]] for k in range(size)))
    out = np.stack([total[:, :, bits[:, k] == 1].max(axis=2) - total[:, :, bits[:, k] == 0].max(axis=2)
                    for k in range(size)], axis=2).reshape(len(pair), SYMBOLS)
    return (out / np.maximum(out.std(axis=1, keepdims=True), 1e-12))[:, INTERLEAVE]


#: What one message bit adds to the coded bits of this step and the 31 after it, first on top.
_ECHO = [np.uint32(int(f"{g:032b}"[::-1], 2)) for g in _GENERATORS]


def _best_path(soft: np.ndarray) -> tuple[int, float]:
    """The likeliest message by a beam through the code tree, and its share of contradiction.

    The code remembers 32 bits, far too many for a full trellis. Every path at a step has
    seen the same soft bits, so the best `BEAM` of them need no other yardstick.
    """
    top, one = np.uint32(1 << 31), np.uint64(1)
    ahead = [np.zeros(1, dtype=np.uint32) for _ in _ECHO]
    metric, message = np.zeros(1), np.zeros(1, dtype=np.uint64)
    for step in range(_STEPS):
        if step < BITS:
            ahead = [np.concatenate([a, a ^ echo]) for a, echo in zip(ahead, _ECHO)]
            metric = np.concatenate([metric, metric])
            message = np.concatenate([message << one, message << one | one])
        for a, value in zip(ahead, soft[2 * step:2 * step + 2]):
            metric = metric + np.where(a & top, value, -value)
        if len(metric) > BEAM:
            keep = np.argpartition(metric, -BEAM)[-BEAM:]
            ahead, metric, message = [a[keep] for a in ahead], metric[keep], message[keep]
        ahead = [a << np.uint32(1) for a in ahead]
    best = int(metric.argmax())
    weight = float(np.abs(soft).sum())
    return int(message[best]), (1 - float(metric[best]) / max(weight, 1e-9)) / 2


def _named(tones: np.ndarray, bits: int) -> float:
    """The mean share of a symbol's power that lies in the tone `bits` gives it."""
    power = np.abs(tones) ** 2
    return float(np.mean(power[np.arange(SYMBOLS), symbols(bits)] / np.maximum(power.sum(axis=1), 1e-20)))


@dataclass(frozen=True)
class _Found:
    message: Message
    bits: int
    hz: float
    start: int
    drift: float
    fit: float


def _search(spectrum: np.ndarray, low_hz: float, high_hz: float, calls: Calls) -> list[_Found]:
    """One pass: every signal the spectrum gives up."""
    t, hz, drift = _candidates(_power(spectrum, low_hz, high_hz), low_hz)
    if not len(t):
        return []
    base, near = _WINDOW.baseband(spectrum, hz)
    start = np.round(t * _WINDOW.base).astype(np.int64)
    start, offset, drift, lean = _refine(base, start, hz - near, drift)
    hz = near + offset
    tones = _tones(base, start, offset, drift)
    soft = {size: _soft(tones, size) for size in (1, 2, 3, 6)}
    found: list[_Found] = []
    for k in np.argsort(-lean):
        # What lies this close to a signal is mostly its own edges until it is taken out.
        if any(abs(f.hz - hz[k]) < CLEAR_HZ for f in found):
            continue
        for size in soft:
            bits, distance = _best_path(soft[size][k])
            fit = _named(tones[k], bits) - 3 * distance
            if not bits or fit < FIT:
                continue
            try:
                message = unpack(bits, calls)
            except Impossible:
                continue
            found.append(_Found(message, bits, float(hz[k]), int(start[k]),
                                float(drift[k]), fit))
            break
    return found


def _ghost(found: _Found, of: _Found) -> bool:
    """Whether a finding is two tones of another signal, read as four.

    A symbol's sync shows in both its upper and its lower tones, so a strong signal looks
    like one two tones away. Either may be read first; the codeword fits the real one better.
    """
    return abs(abs(found.hz - of.hz) - 2 * SPACING_HZ) < 0.4 \
        and abs(found.start - of.start) < _WINDOW.per / 4 and found.fit < of.fit


def _take_out(spectrum: np.ndarray, found: _Found) -> float:
    phase = _phase(symbols(found.bits), _WINDOW.base)
    t = (np.arange(len(phase)) + 0.5) / len(phase) - 0.5
    phase = phase - CENTRE_HZ * t * DURATION_S + found.drift * t ** 2 / 2 * DURATION_S
    return _WINDOW.take_out(spectrum, np.exp(2j * np.pi * phase), found.hz, found.start)


def decode(audio: np.ndarray, rate: int, *, start: int = 0, calls: Calls | None = None,
           low_hz: float = 1385.0, high_hz: float = 1615.0, passes: int = PASSES) -> list[Decode]:
    """Every message heard in the slot that begins at sample `start` of `audio`.

    `hz` is the middle of the four tones halfway through, `dt_s` how late the transmission
    began against its one second mark, `drift_hz` its change of frequency from end to end,
    `snr_db` the signal over the noise in 2500 Hz, and `sure` whether it fits well enough to
    be taken alone; one that is not wants hearing twice.
    """
    calls = calls if calls is not None else Calls()
    spectrum = _WINDOW.spectrum(np.asarray(audio), rate, start)
    held_s = _WINDOW.held_s(len(audio), rate, start)
    heard: dict[int, tuple[_Found, float]] = {}
    for _ in range(passes):
        fresh = [f for f in _search(spectrum, low_hz, high_hz, calls) if f.bits not in heard]
        for f in fresh:
            power = _take_out(spectrum, f)
            snr = _WINDOW.snr_db(spectrum, power, f.hz, 150, held_s)
            strongest = max([p for _, p in heard.values()], default=power)
            if snr >= WEAKEST_DB and power > strongest / 10 ** (RANGE_DB / 10):
                heard[f.bits] = f, power
                if f.message.call:
                    calls.learn(f.message.call)
        if not fresh:
            break
    out = []
    for f, power in heard.values():
        if any(_ghost(f, of) for of, _ in heard.values()):
            continue
        snr = _WINDOW.snr_db(spectrum, power, f.hz, 150, held_s)
        dt = f.start / _WINDOW.base - _WINDOW.lead_s - START_S
        out.append(Decode(f.message, f.bits, snr, f.hz, dt, f.drift, f.fit >= SURE))
    return sorted(out, key=lambda d: d.hz)
