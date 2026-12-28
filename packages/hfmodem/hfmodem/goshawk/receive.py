# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Acquisition, pilot tracking and soft demodulation of one burst."""
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from scipy.special import logsumexp

from .codec import code, decode, scramble
from .modes import CONTROL, bits, labels, points
from .framing import FRONT_SAMPLES, Header, bins, candidates, gray, ofdm, pilots, rotate
from .wave import FRONT, SYNC, PILOT, grid

RAD = 2j*np.pi/8000
SYNC_SAMPLES = len(SYNC)*320
# Lead-in, preamble, longest header and one period of timing ambiguity.
OFDM_LOOKAHEAD = 160+1344+12*192+160


@dataclass
class Reception:
    header: Header
    offset: float
    snr: float
    soft: list
    body: float | None = None   # what the pilots inside a wide burst give, on the scale of `snr`

    def read(self, position, version=0, previous=None, *, payload_bytes=None):
        m = self.header.mode
        if not m.frames and position == 0:
            m = CONTROL
        codec = code(m)
        soft = self.soft[position]
        position = self.header.wire_position(position)
        anchor, prior = previous if previous is not None else (position, None)
        if anchor != position:
            # Linearity lets every repeat use the first observation's scrambler.
            delta = codec.encode((scramble(anchor)^scramble(position))[:m.k], version)
            if m.code == 'tone':
                diff = labels(delta, m.q)
                soft = soft[np.arange(len(diff))[:, None], np.arange(1 << m.q)^diff[:, None]]
            else:
                soft = soft*(1.-2.*delta)
        observation = codec.observe(soft, version)
        if prior is not None:
            observation += prior
        if m.code == 'parity' and payload_bytes is not None and payload_bytes < m.size:
            # Known zero padding hardens only systematic bits, never the check.
            padding = slice(8*payload_bytes, 8*m.size)
            observation[padding] = 40.-80.*scramble(anchor)[padding]
        return (*decode(m, observation, anchor), (anchor, observation))


@dataclass
class Start:
    at: int
    band: int | str
    offset: float
    strength: float
    header: Header | None = None

    @property
    def preamble(self):
        return self.at+160+(FRONT_SAMPLES if not self.header or self.header.front else 0)

    @property
    def head_end(self):
        if self.band in ('tone', 'T32'):
            return self.at+(12800 if self.band == 'tone' else 4608)
        return self.preamble+1344+192*(12 if self.band == 500 else 5)

    @property
    def end(self):
        return self.at + self.header.samples


def _search(x, length, patterns):
    step = length//10
    if len(x) < length*16:
        return
    frames = np.lib.stride_tricks.sliding_window_view(x, length)[::step]
    energy = abs(np.fft.rfft(frames, 640, axis=1)[:, 92:148])**2
    stride = 640//length
    delay = np.arange(16)*10
    n = len(energy)-delay[-1]
    noise = np.maximum(1e-16, energy.mean(axis=1))
    energy /= noise[:, None]
    for band, seq in patterns.items():
        score = sum(energy[d:d+n, 2+v*stride:23+v*stride]
                    for d, v in zip(delay, seq)) / len(seq)
        i, j = np.unravel_index(score.argmax(), score.shape)
        expected = energy[i+delay, 2+np.asarray(seq)*stride+j]
        peaks = energy[i+delay].max(axis=1)
        if np.count_nonzero(expected > .55*peaks) < 7:
            continue
        if score[i, j] > (2.65 if length == 160 else 3.2):
            yield Start(int(i*step), band, (int(j)-10)*12.5, float(score[i, j]))


def acquire(x):
    """Locate a front or sync sequence within a short search window."""
    if len(x) < SYNC_SAMPLES or not np.any(x):
        return None
    hits = [*_search(x, 160, FRONT), *_search(x, 320, {'tone': SYNC})]
    if not hits:
        return None
    hit = max(hits, key=lambda h: h.strength)
    length = 320 if hit.band == 'tone' else 160
    seq = SYNC if length == 320 else np.array(FRONT[hit.band])
    n = np.arange(length)
    freq = 1300 + hit.offset + seq[:, None]*(8000/length)
    kernel = np.exp(-RAD*freq*n)
    times = np.arange(max(0, hit.at-96), min(len(x)-length*16, hit.at+96)+1, 4)
    frames = np.lib.stride_tricks.sliding_window_view(x, length*16)[times].reshape(-1, 16, length)
    metric = abs((frames*kernel).sum(axis=2))**2
    best = metric.sum(axis=1).argmax()
    hit.at = int(times[best])
    halves = (frames[best]*kernel).reshape(16, 2, -1).sum(axis=2)
    hit.offset += np.angle(np.vdot(*halves.T))*8000/(np.pi*length)
    return hit


@cache
def _preamble(band):
    # After mixing, a real reference would also match the negative-frequency
    # image, biasing the phase slope toward zero offset. Preserve the RMS.
    return hilbert(ofdm(PILOT[band], True)[64:])/np.sqrt(2)


def _align(x, start):
    band = start.band
    time = start.preamble
    ref = _preamble(band)
    left, right = max(0, time-115), min(time+116, len(x)-1344)
    carrier = np.exp(-RAD*start.offset*np.arange(right-left+1344))
    segment = x[left:left+len(carrier)]*carrier
    # Coarse tuning errors can cancel a coherent sum over all eight repeats.
    offsets = np.array([0, -4, 4])
    trials = segment*np.exp(-RAD*offsets[:, None]*np.arange(len(segment)))
    scores = np.array([abs(np.correlate(row[64:], ref, 'valid')) for row in trials])
    best = scores.max(axis=1).argmax()
    segment, power = trials[best], scores[best]
    peak = int(power.argmax())
    # The preamble repeats every 160 samples. Prefer the nearest equally good peak.
    for other in (peak-160, peak+160):
        if 0 <= other < len(power) and power[other] > .91*power[peak] and abs(left+other-time) < 70:
            peak = other
    preamble = segment[peak+64:peak+1344]
    if power[peak] <= .12*np.linalg.norm(ref)*np.linalg.norm(preamble):
        return False
    start.offset += offsets[best]+_residual(preamble, ref)
    start.at += left+peak-time
    return True


def _residual(preamble, ref):
    chunks = (preamble*ref.conj()).reshape(8, 160).sum(axis=1)
    slope = np.polyfit(np.arange(8), np.unwrap(np.angle(chunks)), 1)[0]
    return slope*50/(2*np.pi)


def _fft(x, starts, offset, band):
    idx = np.asarray(starts)[:, None] + np.arange(160)
    wave = x[idx]*np.exp(-RAD*offset*idx)
    return np.fft.fft(wave, axis=1)[:, bins(band)]/80


def _head(x, time, offset, band):
    repeats = _fft(x, time+64+np.arange(8)*160, offset, band)
    initial = repeats.mean(axis=0)
    count = 12 if band == 500 else 5
    head = _fft(x, time+1344+32+192*np.arange(count), offset, band)
    prev = initial/PILOT[band]
    noise = repeats.var(axis=0).mean()
    weak = noise > np.mean(abs(initial)**2)*.5
    matched = []
    for group in np.split(head, 2 if band == 500 else 1):
        current = group[-1]/PILOT[band]
        t = np.arange(1, len(group))[:, None]/len(group)
        gain = prev*(1-t)+current*t
        if weak:
            gain = gaussian_filter1d(.7*prev+.3*gain, 1.5, axis=1)
        matched.extend(group[:-1]*np.conj(gain))
        prev = current
    headers, templates = candidates(band)
    soft = np.ravel(matched)
    scores = (templates.conj() @ soft).real
    best = scores.argmax()
    scale = np.sqrt(len(soft))*np.linalg.norm(soft)
    return (scores[best]/scale if scale else 0.), headers[best]


def acquire_ofdm(x, advance):
    """Search all three pilot combs for a burst starting in the next advance."""
    # Eight periods, padded to twice their length: carriers are 16 bins
    # apart. Each shift of the comb tests another 3.125 Hz of tuning error.
    frames = np.lib.stride_tricks.sliding_window_view(x[192:], 1280)[:advance+321:160]
    spectrum = np.fft.rfft(frames, 2560)
    energy = np.cumsum(abs(spectrum)**2, axis=1)
    shifts = np.arange(-40, 41)
    best = 1.
    hit = None
    for band in (500, 1200, 2400):
        indices = 16*bins(band)+shifts[:, None]
        carriers = spectrum[:, indices]*PILOT[band].conj()
        # Search cyclic delay. Require the coherent sum to beat the total
        # band power, which no one steady carrier can do.
        power = energy[:, indices[:, -1]+8]-energy[:, indices[:, 0]-8]
        size = 2*len(PILOT[band])
        peak = abs(np.fft.ifft(carriers, size)).max(axis=2)*size
        score = peak**2/np.maximum(power, 1e-16+.01*energy[:, -1:])
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > best:
            best = score[i, j]
            delay = int(abs(np.fft.ifft(carriers[i, j], 160)).argmax())
            hit = band, 160*int(i)+delay-32, shifts[j]*3.125
    if not hit:
        return None
    band, phase, offset = hit
    # Only the header distinguishes placements a whole period apart.
    lock = None
    best = .36
    ref = _preamble(band)
    for at in range(phase-320, phase+321, 160):
        if at < -64 or at >= advance+160:
            continue
        signal = x[at+224:at+1504]*np.exp(-RAD*offset*np.arange(1280))
        fine = offset+_residual(signal, ref)
        score, header = _head(x, at+160, fine, band)
        if score > best and header.call is None:
            best = score
            lock = Start(at, band, fine, 0., replace(header, front=False))
    return lock


def _energies(x, at, count, params, offset, drift=0.):
    base, spacing, length = params
    t = np.arange(length)
    idx = at + np.rint(np.arange(count)*length*(1+drift)).astype(int)[:, None]+t
    wave = x[np.clip(idx, 0, len(x)-1)]*np.exp(-RAD*(base+offset)*t)
    size = {25: 16, 50: 8, 62.5: 32}[spacing]
    return abs(np.fft.fft(wave, axis=1)[:, :size*int(length*spacing/8000):int(length*spacing/8000)])**2


def identify(x, start):
    if len(x) < start.head_end:
        return None
    if start.band in ('tone', 'T32'):
        narrow = start.band == 'tone'
        params = (1300, 25, 320) if narrow else (500, 62.5, 128)
        power = _energies(x, start.at+(5120 if narrow else 2560), 24 if narrow else 16, params, start.offset)
        headers, templates = candidates(start.band)
        matched = power[np.arange(len(power)), templates]
        scores = matched.sum(axis=1)
        best = scores.argmax()
        peaks = power.max(axis=1)
        if scores[best] <= .48*peaks.sum():
            return None
        # Legal multiword heads can exceed 30 s. For long holds (including
        # the longest T32 at 28 s), a few loud coincidences are not enough.
        if headers[best].samples >= 27*8000:
            if np.count_nonzero(matched[best] > .8*peaks) < len(power)//2:
                return None
        start.header = headers[best]
    elif _align(x, start) and start.head_end <= len(x):
        score, header = _head(x, start.preamble, start.offset, start.band)
        if score > .36:
            start.header = header
    return start.header


def _llrs(logp, q):
    binary = bits(np.arange(1 << q), q).astype(bool)
    return np.column_stack([logsumexp(logp[:, ~b], axis=1)-logsumexp(logp[:, b], axis=1)
                            for b in binary.T])


def _tone(x, start):
    h = start.header
    mode = h.mode
    c = 360//mode.q
    n = c*(1+h.double) + h.count*960//mode.q
    if h.band == 'T32':
        at, cut, gap = start.at+4608, min(156, n), 4096
    else:
        at, cut, gap = start.at+12800, 7040//mode.symbol if h.double else n, 12800
    def energy(drift):
        return np.vstack((_energies(x, at, cut, grid(mode), start.offset, drift),
                          _energies(x, at+cut*mode.symbol+gap+round(cut*mode.symbol*drift),
                                    n-cut, grid(mode), start.offset, drift)))
    power = energy(0.)
    if n*mode.symbol > 75000:
        power = max([power]+[energy(ppm*1e-6) for ppm in (-160,-80,80,160)],
                    key=lambda p: p.max(axis=1).sum())
    noise = max(1e-20, np.median(power)/.8)
    signal = max(1e-20, power.max(axis=1).mean()-noise)
    logp = 2*np.sqrt(signal*power[:, gray(np.arange(1 << mode.q))])/noise
    logp = np.maximum(-24, logp-logp.max(axis=1, keepdims=True))
    control = logp[:c]
    if h.double:
        delta = code(CONTROL).encode((scramble(0)^scramble(1))[:CONTROL.k], 1)
        indices = labels(delta, mode.q)[:, None] ^ np.arange(1 << mode.q)
        control = control + np.take_along_axis(logp[c:2*c], indices, axis=1)
    soft = [_llrs(control, mode.q).ravel()]
    if h.count:
        soft.extend(np.split(logp[c*(1+h.double):], h.count))
    return Reception(h, start.offset, 10*np.log10(signal/noise*8000/mode.symbol/3000), soft)


def _ofdm_snr(x, start, raw, known):
    # Centre the eight windows in the preamble, clear of the filter transients.
    # Even a small image leaking into the FFT bins can dominate the noise
    # on a strong off-tune burst. Keep the Hilbert edges outside all windows.
    at = max(0, start.preamble+32-384)
    analytic = hilbert(x[at:at+2048])*.5
    times = start.preamble+32-at+160*np.arange(8)
    repeats = _fft(analytic, times, start.offset, start.band)
    # A small residual frequency error looks like a phase ramp across repeats.
    t = np.arange(len(repeats)) - (len(repeats)-1)/2
    slope = t @ repeats / (t @ t)
    residual = repeats-t[:, None]*slope
    noise = max(1e-16, residual.var(axis=0, ddof=2).mean())
    # Opening tones, preamble and body can have different powers. Sum
    # occupied bins (one per tone) and weight by duration, including silence.
    opening = 0.
    if start.header.front:
        front = _fft(x, max(0, start.at)+160*np.arange(16), start.offset, 500)
        tones = front[np.arange(16), FRONT[start.band]]
        opening = FRONT_SAMPLES*(np.mean(abs(tones)**2)-noise)
    pilot = np.sum(abs(repeats.mean(axis=0))**2-noise/len(repeats))
    # Below 0 dB per carrier, subtracting a full band of noise is
    # unstable. Average simultaneous pilot gains before removing noise.
    if start.band >= 1200 and pilot < noise*raw.shape[1]:
        count = np.count_nonzero(known, axis=1)
        used = count > 0
        means = (raw*known.conj()).sum(axis=1)[used]/count[used]
        body = raw.shape[1]*np.mean(abs(means)**2-noise/count[used])
    else:
        body = np.mean(np.sum(abs(raw)**2-noise, axis=1))
    length = start.header.samples
    signal = (opening+1344*pilot+(length-1664-FRONT_SAMPLES*start.header.front)*body)/length
    return 10*np.log10(max(1e-16, signal)/(60*noise))


def _wide_drift(x, time, offset, band, known, times, wind):
    # Track the peak of the pilot delay profile over the whole burst.
    # A single closing symbol can fade or select a different path.
    raw = _fft(x, time+192*times-16, offset, band)
    pilots = raw*np.conj(known[times])
    profile = abs(np.fft.ifft(pilots, 160, axis=1))**2
    trials = np.arange(-wind, wind+1)
    drift = np.rint(trials[:, None]*times/(len(known)-1)).astype(int)
    starts = np.arange(-4, 37)
    power = np.zeros((len(trials), len(starts)))
    for i, row in enumerate(profile):
        power += row[drift[:, i, None]+starts]
    return trials[power.max(axis=1).argmax()]


def _wide_channel(estimates, known, times):
    # Each pilot row samples the frequency response every third carrier.
    # Fit common path delays across rows, with independent complex gains.
    width = known.shape[1]
    samples = estimates[times][known[times] != 0].reshape(len(times), -1)
    delays = np.arange(-26, 26.5, .5)
    basis = np.exp(-2j*np.pi/160*delays[:, None]*np.arange(width))
    comb = basis[:, ::3]
    residual = samples
    paths = []
    for _ in range(min(5, width//6)):
        power = np.mean(abs(residual @ comb.conj().T)**2, axis=0)
        best = power.argmax()
        if paths and power[best] < 1.8*np.mean(np.sum(abs(residual)**2, axis=1)):
            break
        paths.append(best)
        design = comb[paths]
        weights = samples @ np.linalg.pinv(design)
        residual = samples-weights @ design

    offset = (known[times] != 0).argmax(axis=1)
    weights *= np.conj(basis[paths][:, offset].T)
    full = np.flatnonzero(np.all(known != 0, axis=1))
    # Remove common rotation before smoothing along the time axis.
    adjacent = np.diff(times) == 2
    rotation = np.angle(np.vdot(weights[:-1][adjacent], weights[1:][adjacent]))/2
    phase = np.exp(1j*rotation*np.arange(len(known)))
    noise = np.mean(abs(residual)**2)*samples.shape[1]/(samples.shape[1]-len(paths))
    level = max(1e-16, np.mean(np.sum(abs(weights)**2, axis=1)))
    sigma = np.clip(4*(noise/level)**.25, 1., 6.)
    # A stable single path permits longer averaging at low level.
    if len(paths) == 1 and len(times) >= 12:
        coherence = abs(np.vdot(weights[:-9], weights[9:]))/((len(times)-9)*level)
        if coherence > .85*(1-noise/(level*samples.shape[1])):
            sigma *= 3
    # Full pilot rows and the repeated header carry three times the evidence.
    gains = np.zeros((len(known), len(paths)), complex)
    gains[times] = weights
    gains[full] = 3*estimates[full] @ np.linalg.pinv(basis[paths])
    mass = np.zeros(len(known))
    mass[times], mass[full] = 1, 3
    smooth = gaussian_filter1d(gains/phase[:, None], sigma, axis=0, mode='constant')
    smooth /= gaussian_filter1d(mass, sigma, mode='constant')[:, None]
    channel = (smooth @ basis[paths])*phase[:, None]
    channel, noise = _carrier_gains(estimates, known != 0, channel, noise)
    return channel, max(level*.0001, noise)


def _carrier_gains(estimates, used, channel, noise):
    """Correct each carrier by the steady gain that a few paths leave unexplained."""
    sigma = 15.
    def smooth(x, width=sigma):
        return gaussian_filter1d(x, width, axis=0, mode='constant')
    miss = np.where(used, estimates-channel, 0)
    weight = np.where(used, abs(channel)**2, 0)
    mass = np.maximum(smooth(weight), 1e-16)
    gain = smooth(miss*channel.conj())/mass
    # The power `gain` would have if the misses were noise, independent at every pilot.
    chance = (np.mean(abs(miss[used])**2)*smooth(weight, sigma/np.sqrt(2))
              / (2*np.sqrt(np.pi)*sigma)/mass**2)
    excess = np.mean(abs(gain)**2)/max(np.mean(chance), 1e-16)
    if excess < 3:
        return channel, noise
    channel = channel*(1+(1-1/excess)*gain)
    return channel, 1.1*np.mean(abs(estimates-channel)[used]**2)


def _parallel(x, start):
    h = start.header
    mode = h.mode
    band = mode.band
    wide = band >= 1200
    mask = pilots(band, mode.frames*h.count)
    size = len(mask)+(6 if wide else 0)
    time = start.head_end+32
    # Move the FFT windows inside the prefix and undo their phase ramp.
    wind = min(96, 4+int(size*192*.00024))
    known = np.zeros((size+1, mode.carriers), complex)
    data = np.ones(size+1, bool)
    data[-1] = False
    known[-1] = PILOT[band]
    if wide:
        i = min(len(mask), 12)
        data[i:i+6] = False
        known[i:i+6] = np.vstack((PILOT[band].conj(), h.symbols(), PILOT[band].conj()))
    known[data] = mask*PILOT[band]
    if wide:
        times = np.flatnonzero(data & (known != 0).any(axis=1))
        delay = _wide_drift(x, time, start.offset, band, known, times, wind)
    else:
        trials = np.arange(-wind, wind+1)
        trial = _fft(x, time+192*size+trials, start.offset, band)
        delay = trials[abs(trial @ PILOT[band].conj()).argmax()]
    drift = np.linspace(0, delay, size+1)
    shift = np.rint(drift).astype(int)-16
    raw = _fft(x, time+192*np.arange(size+1)+shift, start.offset, band)
    raw *= np.exp((drift-shift)[:, None]*(2j*np.pi/160)*bins(band))
    estimates = raw*np.conj(known)
    if wide:
        channel, noise = _wide_channel(estimates, known, times)
        used = known != 0
        error = np.mean(abs(raw-channel*known)[used]**2)
        body = 10*np.log10(max(1e-16, mode.carriers/60*np.mean(abs(channel[used])**2))/max(1e-16, error))
    else:
        body = None
        head = _fft(x, [time-192], start.offset, h.band)[0]/PILOT[h.band]
        if band == 200:
            head = head[3:7]*np.sqrt(10/4)
        channel = np.empty_like(raw)
        for c in range(mode.carriers):
            times = np.flatnonzero(known[:, c])
            channel[:, c] = np.interp(np.arange(len(raw)), np.r_[-1, times], np.r_[head[c], estimates[times, c]])
        level = max(1e-16, np.mean(abs(channel)**2))
        if mode.carriers > 4:
            diff = np.mean(abs(np.diff(channel, axis=1))**2)
            sigma = np.clip(.25*np.sqrt(level/max(diff, 1e-16)), .65, 2.)
            channel = gaussian_filter1d(channel, sigma, axis=1)
            residual = abs(raw-channel*known)[known != 0]**2
            noise = np.median(residual)/.55
        else:
            # Without frequency smoothing the interpolant hits every pilot exactly.
            rows = estimates[:-1][mask].reshape(-1, mode.carriers)
            noise = np.mean(abs(np.diff(rows, axis=0))**2)/2
        noise = max(level*.0001, noise)
    y = raw[data][~mask]
    gain = channel[data][~mask]
    constellation = points(mode.alphabet)
    def demap(sl):
        logp = -abs(y[sl, None]-gain[sl, None]*constellation)**2/noise
        return _llrs(logp, mode.q)
    soft = np.vstack([demap(slice(i, i+2048)) for i in range(0, len(y), 2048)])
    soft = rotate(soft, h.count, mode.carriers, True).reshape(-1, h.count, mode.q)
    snr = _ofdm_snr(x, start, raw, known)
    return Reception(h, start.offset, snr, [s.ravel() for s in soft.transpose(1, 0, 2)], body)


def demodulate(x, start):
    if len(x) < start.end-64:
        return None
    if len(x) < start.end:
        x = np.pad(x, (0, start.end-len(x)))
    return _parallel(x, start) if start.header.mode.frames else _tone(x, start)


def receive(samples):
    start = acquire(samples[:16000])
    if start and identify(samples, start):
        return demodulate(samples, start)
