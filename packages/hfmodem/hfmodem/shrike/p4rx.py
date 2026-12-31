# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline P4 robust symbol observations; no header, bit labels or payload decoder.

SCS PACTOR-4 protocol §§6.2,10 supply the symbol geometry.
Input to recovery is complex baseband at 28,800 Hz. The caller supplies a
reference boundary hypothesis and a bounded CFO grid; header length and meaning
are deliberately outside this API. SF16 supports SL2/3, SF8 supports SL4, but
spreading factor alone cannot identify speed or distinguish data from controls.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from math import gcd

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import fftconvolve, firwin, hilbert, oaconvolve, resample_poly

from .p4sig import CENTRE_HZ, CHIP_RATE, SPREAD16
from . import p4prepare

SAMPLES_PER_CHIP = 16
SAMPLE_RATE = int(CHIP_RATE * SAMPLES_PER_CHIP)


def _chip_pulse() -> np.ndarray:
    """§10's 129 taps: a root raised cosine of roll-off 0.334, built as one period of
    128 samples, eight chips, from the seven harmonics its band holds. The taps are
    16-bit fractions, and the last is zero."""
    harmonic = np.arange(7)
    band = np.cos(np.pi / 2 * np.clip((harmonic / 8 - 0.5) / 0.334 + 0.5, 0, 1))
    band[0] /= 2
    n = np.arange(128) - 63.5
    pulse = np.cos(2 * np.pi / 128 * np.outer(n, harmonic)) @ band
    return np.append(np.rint(pulse / pulse.max() * 32767), 0) / 32767.0


RRC_TAPS = _chip_pulse()
_SPREAD8_IQ = np.array([32767,0,30273,12539,0,32767,-30273,-12539,
                        32767,0,-30273,-12539,0,32767,30273,12539])
SPREAD8 = (_SPREAD8_IQ[::2] + 1j * _SPREAD8_IQ[1::2]) / 32767.0
MATCHED_DELAY = len(RRC_TAPS) - 1


def _vector(values, *, real=False):
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError("expected a nonempty finite one-dimensional signal")
    if real and np.iscomplexobj(x):
        raise ValueError("audio must be real; pass complex baseband directly to recovery")
    return x.astype(float if real else complex)


@cache
def _resample_taps(up, down):
    # Designing the FIR per call costs ~5 ms at non-48k rates (47996 -> 239,981 taps).
    m = max(up, down)
    if m == 1:
        return None  # 1:1 returns before any filter is used
    return firwin(20 * m + 1, 1 / m, window=("kaiser", 5.0))


_MIXER_CACHED = 1 << 19
"""Longest cached carrier: about 11 s at 48 kHz, past any receiver window."""


@lru_cache(maxsize=4)
def _cached_mixer(fs, centre_hz, size):
    mix = _carrier(fs, centre_hz, size)
    mix.flags.writeable = False
    return mix


def _carrier(fs, centre_hz, size):
    return np.exp(-2j * np.pi * centre_hz * np.arange(size) / fs)


def _mixer(fs, centre_hz, size):
    # Every read mixes the same carrier, and a prefix of a longer table holds
    # the same floats. Power-of-two sizes let a growing capture reuse one
    # table; whole-capture calls compute theirs rather than keep it.
    fs, centre_hz, table = int(fs), float(centre_hz), 1 << (size - 1).bit_length()
    if table > _MIXER_CACHED:
        return _carrier(fs, centre_hz, size)
    return _cached_mixer(fs, centre_hz, table)[:size]


def audio_to_baseband(audio, fs: int, *, centre_hz: float = CENTRE_HZ):
    """Analytic real audio → complex baseband, resampled to SAMPLE_RATE.

    Integer input rate only. Hilbert/resampling edge transients require padding
    around the burst; reference coordinates are measured in the returned array.
    Positive-frequency audio is used, without conjugation or inversion search.
    """
    x = _vector(audio, real=True)
    if not np.isfinite(fs) or fs <= 0 or int(fs) != fs or not np.isfinite(centre_hz):
        raise ValueError("fs must be a positive integer and centre_hz finite")
    return _baseband(x, fs, centre_hz)


@p4prepare.memoize
def _baseband(x, fs, centre_hz):
    z = hilbert(x) * _mixer(fs, centre_hz, x.size)
    g = gcd(SAMPLE_RATE, int(fs))
    up, down = SAMPLE_RATE // g, int(fs) // g
    return resample_poly(z, up, down, window=_resample_taps(up, down))


def matched_filter(baseband):
    """Full convolution with reversed published taps / pulse energy.

    If TX inserts chip impulse at n and shapes with RRC_TAPS, its matched peak
    is at n+128 (the trailing zero is retained). Isolated chip gain is unity.
    This returns all convolution samples, without trimming or time relabelling.
    """
    z = _vector(baseband)
    return _matched(z, RRC_TAPS)


_FILTER_CACHED = 1 << 18


@lru_cache(maxsize=4)
def _filter_spectrum(taps, size):
    spectrum = fft(np.frombuffer(taps, dtype=np.float64)[::-1], size)
    spectrum.flags.writeable = False
    return spectrum


def convolver(size):
    """Filters a whole long in blocks, in half the time."""
    return oaconvolve if size > 2*SAMPLE_RATE else fftconvolve


def _convolve(z, taps):
    convolve = convolver(len(z))
    full = len(z) + len(taps) - 1
    size = next_fast_len(full)
    if convolve is oaconvolve or size > _FILTER_CACHED or min(len(z), len(taps)) == 1 or taps.dtype != np.float64:
        return convolve(z, taps[::-1])
    spectrum = _filter_spectrum(taps.tobytes(), size)
    return ifft(fft(z, size) * spectrum)[:full]


@p4prepare.memoize
def _matched(z, taps):
    return _convolve(z, taps) / np.dot(taps, taps)


def splice_baseband(head, audio, fs, offset):
    """`head` continued by a conversion of later `audio`, the first sample of
    which is `head[offset]`: the joined baseband and where the two meet, or None
    where they are not one recording. The overlap keeps both conversions' edges
    out of it and turns the second onto the first's carrier phase."""
    tail = audio_to_baseband(audio, fs)
    lo, hi = SAMPLE_RATE//20, SAMPLE_RATE//10
    a, b = head[offset+lo:offset+hi], tail[lo:hi]
    if len(a) != hi-lo or len(b) != len(a):
        return None
    phase = np.vdot(b, a)
    norm = np.linalg.norm(a)*np.linalg.norm(b)
    if abs(phase) < .999*max(norm, 1e-30):
        return None
    join = offset+hi
    return np.concatenate((head[:join], tail[hi:]*(phase/abs(phase)))), join


def continue_matched(z, cfo_hz, matched, join):
    """The matched filter of `z` at `cfo_hz`, given it for a z that ran the same
    up to `join`. The first outputs there depend on samples before it."""
    begin = join-(len(RRC_TAPS)-1)
    rotated = z[begin:]*np.exp(-2j*np.pi*cfo_hz*np.arange(begin, len(z))/SAMPLE_RATE)
    return np.concatenate((matched[:join], matched_filter(rotated)[join-begin:]))


_OFFSET_BLOCK = 32


@dataclass(frozen=True)
class RobustObservation:
    reference_start: int
    cfo_hz: float
    coherence: float
    candidates: np.ndarray  # rows: reference_start, CFO Hz, spread coherence
    matched: np.ndarray
    chip_indices: np.ndarray  # indices in matched array, including reference
    chips: np.ndarray
    symbols: np.ndarray  # reference first, then body; unknown complex channel gain
    symbol_coherence: np.ndarray
    differential: np.ndarray  # body * conj(previous); not decoded dibits
    phase_alphabet: np.ndarray
    phase_similarity: np.ndarray  # cos(angle(differential)-hypothesis), NOT LLRs
    phase_margin: np.ndarray  # best-minus-second similarity, zero for erasures


def _sf8_energy(matched, starts, count):
    energy = float(np.vdot(SPREAD8, SPREAD8).real)
    power = np.empty((2, len(starts)))
    for i in range(0, len(starts), _OFFSET_BLOCK):
        block = slice(i, i+_OFFSET_BLOCK)
        symbols, received = despread(matched, starts[block], count, SPREAD8)
        power[0, block] = (energy*np.abs(symbols)**2).sum(axis=1)
        power[1, block] = received.sum(axis=1)
    return power


def sf8_grid(z, cfo, starts, count):
    """Projection and received energy for the complete symbols in a long head."""
    matched = matched_filter(z*np.exp(-2j*np.pi*cfo*np.arange(len(z))/SAMPLE_RATE))
    return matched, starts, count, cfo, _sf8_energy(matched, starts, count)


def recover_robust(baseband, *, reference_start: int, spread_factor: int,
                   data_symbols: int, timing_offsets=range(-8, 9), cfo_hz=(0.0,),
                   phase_alphabet=(0.0, np.pi / 2, np.pi, 3 * np.pi / 2), sf8_prefix=None):
    """Recover soft phase observations around a supplied reference boundary.

    reference_start + timing_offset is the first reference chip's TX impulse
    index at SAMPLE_RATE, BEFORE TX pulse shaping. All offsets are integer
    samples. Need a complete reference plus body in the supplied recording.
    No automatic reference/header identification: caller owns that hypothesis.

    CFO correction is a constant complex rotation BEFORE matched filtering.
    Candidate rank is projection energy onto the published spreading sequence
    divided by chip energy across the whole supplied symbol block. This is an
    acquisition diagnostic, not a calibrated detector probability/acceptance.
    Multipath can bias the chosen timing/CFO grid point even at high coherence.
    Fixed chip clock, no time drift tracking or multipath equalizer. Deep fades
    and ISI can produce misleading phase confidence; noise alone can produce
    a high phase margin, which must never be used as packet confidence.
    The four default phase
    angles are an explicit unlabelled alphabet hypothesis, not published bits.
    """
    z = _vector(baseband)
    if not np.isscalar(spread_factor) or spread_factor not in (8, 16):
        raise ValueError("spread_factor must be 8 or 16")
    spread_factor = int(spread_factor)
    for value in (reference_start, data_symbols):
        if not np.isscalar(value) or not np.isfinite(value) or int(value) != value:
            raise ValueError("reference_start and data_symbols must be finite integers")
    if data_symbols < 1:
        raise ValueError("data_symbols must be a positive integer")
    offsets = np.asarray(tuple(timing_offsets), dtype=float)
    cfos = np.asarray(tuple(cfo_hz), dtype=float)
    phases = np.asarray(phase_alphabet, dtype=float)
    if (offsets.ndim != 1 or not offsets.size or not np.all(np.isfinite(offsets))
            or np.any(offsets != np.round(offsets))):
        raise ValueError("timing_offsets must contain finite integer sample offsets")
    if cfos.ndim != 1 or not cfos.size or not np.all(np.isfinite(cfos)):
        raise ValueError("cfo_hz must contain finite frequency hypotheses")
    if phases.ndim != 1 or phases.size < 2 or not np.all(np.isfinite(phases)):
        raise ValueError("phase_alphabet must contain at least two finite angles")
    spread = SPREAD8 if spread_factor == 8 else SPREAD16
    energy = float(np.vdot(spread, spread).real)
    n_chips = (int(data_symbols) + 1) * spread_factor
    chip_offsets = np.arange(n_chips) * SAMPLES_PER_CHIP
    starts = (reference_start + offsets).astype(int)
    # Require complete TX support rather than accept convolution padding.
    starts = starts[(starts >= 0) & (starts + chip_offsets[-1] + len(RRC_TAPS) <= z.size)]
    if not starts.size:
        raise ValueError("no candidate contains the complete reference and body")
    if sf8_prefix is not None:
        grid, join = sf8_prefix
        matched, early, count, cfo, power = grid
        width = 8*SAMPLES_PER_CHIP
        if (spread_factor == 8 and len(cfos) == 1 and cfos[0] == cfo
                and np.array_equal(starts, early) and count <= data_symbols
                and starts.max()+count*width+MATCHED_DELAY <= join):
            mf = continue_matched(z, cfo, matched, join)
            projected, received = power + _sf8_energy(
                mf, starts+count*width, data_symbols+1-count)
            scores = projected / np.maximum(received, 1e-30)
            candidates = np.column_stack((starts, np.full(len(starts), cfo), scores))
            start = int(starts[scores.argmax()])
            return _at_start(mf, start, cfo, candidates, spread,
                             start+MATCHED_DELAY+chip_offsets, phases)
    candidates, best = [], None
    for cfo in cfos:
        mf = matched_filter(z * np.exp(-2j * np.pi * cfo * np.arange(z.size) / SAMPLE_RATE))
        # Neighbouring offsets share chips: square each sample once.
        mf_energy = np.abs(mf) ** 2
        # Blocks of offsets bound the gathered chips; a strict > across blocks
        # keeps the first maximum.
        for block in range(0, starts.size, _OFFSET_BLOCK):
            at = starts[block:block + _OFFSET_BLOCK]
            indices = at[:, None] + MATCHED_DELAY + chip_offsets
            chips = mf[indices].reshape(len(at), -1, spread_factor)
            symbols = chips @ spread.conj() / energy
            received_energy = np.sum(mf_energy[indices].reshape(chips.shape), axis=2)
            projected = np.abs(symbols) ** 2 * energy
            coherence = projected.sum(axis=1) / np.maximum(received_energy.sum(axis=1), 1e-30)
            candidates += [(start, cfo, c) for start, c in zip(at.tolist(), coherence.tolist())]
            k = int(coherence.argmax())
            if best is None or coherence[k] > best[0]:
                # Copies: an observation is retained, and views would hold the block.
                best = (float(coherence[k]), int(at[k]), float(cfo), mf, indices[k].copy(),
                        chips[k].copy(), symbols[k].copy(),
                        projected[k] / np.maximum(received_energy[k], 1e-30))
    coherence, start, cfo, mf, indices, chips, symbols, symbol_coherence = best
    return _observation(start, cfo, coherence, np.asarray(candidates), mf, indices, chips,
                        symbols, symbol_coherence, phases)


def _observation(start, cfo, coherence, candidates, mf, indices, chips, symbols,
                 symbol_coherence, phases):
    differential = symbols[1:] * symbols[:-1].conj()
    magnitude = np.abs(differential)
    unit = differential / np.maximum(magnitude, 1e-30)
    similarity = (unit[:, None] * np.exp(-1j * phases)).real
    ordered = np.sort(similarity, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return RobustObservation(start, cfo, coherence, candidates, mf,
                             indices, chips, symbols, symbol_coherence,
                             differential, phases, similarity, margin)


def despread(matched, starts, count, spread):
    """`count` symbols from each start of a matched signal, and their chip power."""
    n = len(spread)
    indices = (np.asarray(starts)[:, None] + MATCHED_DELAY
               + np.arange(count * n) * SAMPLES_PER_CHIP)
    chips = matched[indices].reshape(len(starts), count, n)
    return chips @ spread.conj() / np.vdot(spread, spread).real, np.sum(np.abs(chips)**2, axis=2)


def restarted(observed, start):
    """The same recovery read from another chip start of its matched signal."""
    n = observed.chips.shape[1]
    spread = SPREAD8 if n == 8 else SPREAD16
    indices = start + (observed.chip_indices - observed.reference_start)
    return _at_start(observed.matched, start, observed.cfo_hz, observed.candidates,
                     spread, indices, observed.phase_alphabet)


def _at_start(matched, start, cfo, candidates, spread, indices, phases):
    chips = matched[indices].reshape(-1, len(spread))
    energy = float(np.vdot(spread, spread).real)
    symbols = chips @ spread.conj() / energy
    received = np.sum(np.abs(chips)**2, axis=1)
    projected = np.abs(symbols)**2 * energy
    return _observation(start, cfo,
                        float(projected.sum() / max(received.sum(), 1e-30)),
                        candidates, matched, indices, chips, symbols,
                        projected / np.maximum(received, 1e-30), phases)


PATH_OFFSETS = np.arange(-48, 49, 8)
"""Samples either side of the placed chip start whose paths are added: 1.7 ms."""


def path_weights(coherence, spread_factor):
    """Each path's share: how far its coherence stands above noise's."""
    return np.maximum(np.asarray(coherence) - 1 / spread_factor, 0.)


def combine_paths(symbols, weights):
    """One differential field from the symbols read on each path."""
    return np.tensordot(weights, symbols[:, 1:] * symbols[:, :-1].conj(), 1)
