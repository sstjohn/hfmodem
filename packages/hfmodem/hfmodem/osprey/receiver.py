# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Burst acquisition, clock recovery and soft cell metrics."""
from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, signal

from .frames import check
from .modem import ofdm, pulse
from .profile import RATE
from .sequences import (CLOSE, OPEN, bookend, gray, markers, permutation, phase_plan,
                        points, positions)


@dataclass(frozen=True)
class Reception:
    payload: bytes
    start: int
    end: int
    frequency: float
    snr: float
    seed: int


def metrics(scores, w):
    bits = np.unpackbits(np.arange(1 << w, dtype=np.uint8)[:, None], axis=1)[:, -w:]
    return np.stack([scores[:, bit == 0].max(axis=1)-scores[:, bit == 1].max(axis=1)
                     for bit in bits.T], axis=1).ravel()


def quality(ratio, bandwidth):
    return 10*np.log10(max(1e-6, float(ratio)*bandwidth/3000))


def mix(freq, n):
    return np.exp(-2j*np.pi/RATE*freq*np.arange(n))


def locate(samples, reference, frequencies, first, last):
    """Search delay and Doppler jointly, normalizing each delay for local power."""
    n = len(reference)
    first, last = max(0, first), min(len(samples)-n, last)
    if last < first:
        return 0., first, 0.
    x = samples[first:last+n]
    power = np.r_[0., np.cumsum(abs(x)**2, dtype=float)]
    norm = np.sqrt((power[n:]-power[:-n]).clip(1e-12)*np.vdot(reference, reference).real)
    size = fft.next_fast_len(len(x))
    spectrum = fft.fft(x, size)
    best = (-1., first, 0.)
    for hz in frequencies:
        template = fft.fft(reference*mix(-hz, n), size)
        corr = abs(fft.ifft(spectrum*template.conj())[:len(norm)])/norm
        j = int(corr.argmax())
        best = max(best, (corr[j], first+j, hz))
    return best


def pilot_estimates(m, pilot):
    if m.name in ("DATAC17", "DATAC17W"):
        # Remove the phase slope from FFT timing before averaging adjacent carriers.
        slope = np.angle(np.vdot(pilot[:, :-1], pilot[:, 1:]))
        ramp = np.exp(1j*slope*np.arange(m.carriers))
        yield ndimage.uniform_filter1d(pilot*ramp.conj(), 9, axis=1)*ramp
    # Selective fading can put a deep null inside the averaging window.
    yield pilot


def acquire(wave, samples):
    m = wave.mode
    span = m.rows*m.period
    x = signal.hilbert(np.asarray(samples, float))
    edges = [signal.hilbert(ofdm(m, bookend(m, end), wave.pilots)) for end in (False, True)]
    spacing = RATE/span*.55
    score, start, freq = locate(x, edges[0], np.arange(-60, 61, spacing), 0, len(x)-m.samples+120)
    if score < .13:
        return
    _, start, freq = locate(x, edges[0], freq+np.arange(-3, 3.1, .3), start-12, start+12)
    nominal = m.samples-span
    radius = int(m.samples*.00065)+8
    strength, stop, _ = locate(x, edges[1], [freq], start+nominal-radius, start+nominal+radius)
    drift = (stop-start-nominal)/nominal if strength > .16 else 0.
    if abs(drift) > .0007:
        drift = 0.
    # Read a few samples into the cyclic extension, away from either discontinuity.
    time = start+(1+drift)*(np.arange(m.samples).reshape(-1, m.period)[:, -128:]-7)
    index = (np.rint(time[:, :1]).astype(int)+np.arange(128)).clip(0, len(x)-1)
    grid = fft.fft(x[index]*np.exp(-2j*np.pi/RATE*freq*time), axis=1)
    bins = np.arange(m.carriers)+24-m.carriers//2
    received = grid[:, bins]*np.exp(2j*np.pi/128*(time-index)[:, :1]*bins)
    blocks = received.reshape(-1, m.rows, m.carriers)
    pilot = blocks[:, 0]*wave.pilots
    # Resolve the residual common phase increment before complex interpolation.
    step = np.angle(np.vdot(pilot[:-1], pilot[1:]))
    freq += step*RATE/(2*np.pi*span)
    blocks *= np.exp(-1j*step*np.arange(len(received))/m.rows).reshape(-1, m.rows, 1)
    pilot = blocks[:, 0]*wave.pilots
    residual = np.diff(pilot, axis=0)
    noise = max(1e-15, np.mean(abs(residual)**2)/2)
    snr = quality(np.mean(abs(pilot)**2)/noise-1, m.carriers*62.5)
    if len(pilot) > 4:
        smooth = np.pad(pilot, ((1, 1), (0, 0)), mode="edge")
        pilot = .25*smooth[:-2]+.5*smooth[1:-1]+.25*smooth[2:]
    t = np.arange(1, m.rows)[None, :, None]/m.rows
    y = blocks[1:-1, 1:].ravel()
    marked, slots, order = positions(m)
    idx = slots[order]
    for estimate in pilot_estimates(m, pilot):
        channel = ((1-t)*estimate[1:-1, None]+t*estimate[2:, None]).ravel()
        expected = channel[marked]*points(m.w)[markers(m, wave.tables)]
        if np.vdot(expected, y[marked]).real <= 0:
            continue
        distances = abs(y[idx, None]-channel[idx, None]*points(m.w))**2
        yield metrics(-distances/noise, m.w), start, start+round(m.samples*(1+drift)), freq, snr


def phase(wave, samples):
    m = wave.mode
    cover, data = phase_plan(m)
    undo = np.exp(1j*np.pi/8*np.diff(cover, axis=0))
    pilots = ~data[1:]
    bank = np.stack([signal.fftconvolve(samples*mix(f, len(samples)), pulse(), "same")
                     for f in (900, 1500, 2100)], axis=1)
    delays = np.array([0, 25, 55])
    c = np.arange(3)
    base = (np.arange(m.carriers)+8)*80+40
    best = []
    for drift in range(-round(m.samples*.0005), round(m.samples*.0005)+1, 4):
        clock = np.rint(base*(1+drift/m.samples)).astype(int)
        for offset in range(-12, len(samples)-m.samples+24, 256):
            starts = np.arange(offset, min(offset+256, len(samples)-m.samples+24), 5)
            times = starts[:, None, None]+clock[None, :, None]+delays
            z = bank[times.clip(0, len(bank)-1), c]
            d = z[:, 1:]*z[:, :-1].conj()*undo
            power = abs(d)
            d /= power+.55*power.mean(axis=(1, 2), keepdims=True)+1e-15
            marker = d[:, pilots].mean(axis=1)
            coherent = (d**4).mean(axis=(1, 2))
            score = abs(marker)+2*abs(coherent)
            j = score.argmax()
            best.append((score[j], int(starts[j]), drift, marker[j], coherent[j]))
    for score, start, drift, reference, fourth in sorted(best, key=lambda b: b[0], reverse=True)[:3]:
        if score < .11:
            return
        angle = np.angle(reference)
        trials = np.angle(fourth)/4+np.arange(4)*np.pi/2
        trial = trials[np.cos(trials-angle).argmax()]
        angle = np.angle(np.exp(1j*trial)) if abs(fourth) > .03 else angle
        freq = angle*100/(2*np.pi)
        clock = np.rint(base*(1+drift/m.samples)).astype(int)
        times = start+clock[:, None]+delays
        z = bank[times.clip(0, len(bank)-1), c]
        d = z[1:]*z[:-1].conj()*undo*np.exp(-1j*angle)
        noise = max(1e-12, np.mean(abs(z[1:][pilots]-z[:-1][pilots]*undo.conj()[pilots]*np.exp(1j*angle))**2)/2)
        snr = quality(np.mean(abs(z)**2)/noise-1, 3*RATE/np.sum(pulse())**2*np.sum(pulse()**2))
        scores = (d[data[1:], None]*points(2).conj()).real/noise
        yield metrics(scores, 2), start, start+m.samples+drift, freq, snr


def spectra(x, starts, length, offset, shifts=(0,)):
    """Tone powers with `offset` taken out, in rows of `starts` by `shifts` further whole bins."""
    at = starts[:, None]+np.arange(length)
    y = x[at.clip(0, len(x)-1)]*mix(offset, length)
    bins = round(1500*length/RATE)+16-np.arange(32)
    return abs(fft.fft(y, axis=1)[:, bins+np.asarray(shifts)[:, None]])**2


def frequency_shift(x, length):
    # All tones acquire the same phase over one useful interval.
    n = fft.next_fast_len(len(x)+length, real=True)
    power = abs(fft.rfft(x, n))**2
    cross = np.vdot(mix(RATE*length/n, len(power)), power)
    return np.angle(cross)*RATE/(2*np.pi*length)


def fsk(wave, samples):
    m = wave.mode
    length = m.carriers
    symbol = 5*length//4
    fractional = frequency_shift(samples, length)
    bins = RATE/length
    starts = np.arange(0, max(1, len(samples)-m.samples+symbol//2), length//16)
    known = np.r_[OPEN, CLOSE]
    rows = np.r_[0:4, 324:328]
    reach = int(60/bins+.5)
    shifts = np.arange(-reach, reach+1)
    times = starts[:, None]+rows*symbol+length//8
    power = spectra(samples, times.ravel(), length, fractional, shifts).reshape(-1, 8, len(shifts), 32)
    scores = power[:, np.arange(8), :, known].sum(axis=0)
    best = [(column.max(), starts[column.argmax()], fractional+shift*bins)
            for shift, column in zip(shifts, scores.T)]
    for _, start, offset in sorted(best, reverse=True)[:2]:
        at = start+np.arange(328)*symbol+length//8
        bank = spectra(samples, at, length, offset)[:, 0]
        noise = max(1e-12, np.median(bank)/np.log(2))
        snr = quality((bank.max(axis=1).mean()/noise-1), bins)
        index = (np.argsort(gray(32))+13*np.arange(320)[:, None]) % 32
        scores = np.sqrt(np.take_along_axis(bank[4:-4], index, axis=1)/noise)
        yield metrics(2*scores, 5), int(start), int(start)+m.samples, offset+bins/2, snr


def receive(wave, samples, seed=0):
    m = wave.mode
    if len(samples) < m.samples-120 or not np.any(samples):
        return
    demod = acquire if m.blocks else fsk if m.w == 5 else phase
    for soft, start, end, hz, db in demod(wave, np.asarray(samples)):
        if not m.blocks:
            soft = soft[np.argsort(permutation(m.n))]
        # Noise alone gives FSK words to decode, all day long.
        decoded = wave.graph.decode(soft, hopeless=.35 if m.w == 5 else 1.)
        payload = decoded[:-2]
        actual = check(payload) ^ int.from_bytes(decoded[-2:])
        if actual == seed or actual == 0:
            return Reception(payload, start, end, float(hz), float(db), actual)


def pattern_score(strength, matches, required):
    # Leakage can dwarf the median on an otherwise empty tone bank.
    scores = np.minimum(strength, 10).mean(axis=1)
    scores[matches.sum(axis=1) < required] = 0
    best = scores.max(axis=1)
    return best.max(), int(best.argmax())


def detect_pattern(samples, length, pair=None):
    """Score the repeated hop sequence in an already granted answer window."""
    stride = length//4
    symbol = 5*stride
    if len(samples) < 16*symbol or not np.any(samples):
        return
    # The guard carries the same tone. Search frequency in quarter-tone steps.
    windows = np.lib.stride_tricks.sliding_window_view(samples, symbol)[::stride]
    power = abs(fft.rfft(windows, 4*length))**2
    bins = round(1500*4*length/RATE)+4*(16-np.arange(32))-2
    radius = round(60*4*length/RATE)
    bank = power[:, bins+np.arange(-radius, radius+1)[:, None]]
    peak = bank.argmax(axis=-1)
    ratio = bank/(np.median(bank, axis=-1, keepdims=True)+1e-12)
    rows = np.arange(len(windows)-15*5)[:, None]+5*np.arange(16)
    if pair is None:
        a, b = rows[:, :8], rows[:, 8:]
        matches = (peak[b]-peak[a]) % 32 == 8
        hit = np.minimum(ratio[a], np.roll(ratio[b], -8, axis=-1)).max(axis=-1)
        score, start = pattern_score(hit, matches, 5)
        if score > 6.2:
            return start*stride+16*symbol, False
    else:
        # A clear tone elsewhere contradicts the pattern. Noise alone need not.
        clear = ratio.max(axis=-1)[rows] >= 10
        best = (0., 0, False)
        for stop, seq in enumerate(pair):
            matches = peak[rows] == seq[:, None]
            required = np.maximum(7, (clear & ~matches).sum(axis=1)+1)
            score, start = pattern_score(ratio[rows, :, seq], matches, required)
            best = max(best, (score, start, bool(stop)))
        score, start, stop = best
        if score > 4.5:
            return start*stride+16*symbol, stop
