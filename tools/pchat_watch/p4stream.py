# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-4 packets read out of a stream that nothing is known about.

`Scan` finds packets by what repeats inside them: the SF16 or SF8 spreading
code over a robust long, and the CAZAC trainings at their own spacing in a
normal long, a normal short and a break-in body. Each is a sum over the whole
packet, so it stands clear of noise where a header alone does not, at any
carrier in the passband and any time. One transform per second of audio serves
every carrier.

`Reader` decodes what the scan finds with the placed readers in
`hfmodem.shrike`, and names a packet only on its CRC. A packet read tells the
carrier and the raster of the link, and the slots that follow are tried first;
a slot where the scan found nothing is tried too, for a while. Stations on
different carriers are followed apart. A link's packets come every 1.25 s, or 3.75 s for longs, and on longpath timing
every 1.4 s or 4.2 s.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import ceil

import numpy as np
from scipy.fft import fft, ifft
from scipy.ndimage import maximum_filter1d
from scipy.signal import istft, resample_poly, stft

from hfmodem.shrike import (compress, p4breakin, p4combine, p4frame, p4host, p4longdecode,
                            p4longrates, p4normal, p4oracle, p4robustrx, p4rx, p4sf8rx,
                            p4short, p4shorttx, p4sig, p4track, spec)

FS = 48000
#: Two samples a chip, and the 48 kHz step that keeps the resampler and the
#: 1500 Hz mixer in phase from one piece to the next.
RATE = 3600
STEP = 160
TRANSFORM = 4096
PULSE = p4rx.RRC_TAPS[::8]
GUARD = PULSE.size // 2
SPREAD16, SPREAD8 = p4sig.SPREAD16, p4rx.SPREAD8
TRAINING = tuple(p4normal.training_sequence(k) for k in (1, 2))

#: How far apart the carriers searched lie. A despread symbol keeps 90% of its
#: energy a quarter of its rate away, and a 32-chip training 14 Hz away.
ROBUST_STEP_HZ, NORMAL_STEP_HZ = 48., 28.
#: How far from the centre a link is looked for.
SPAN_HZ = 1300.
"""Through an ordinary 300 to 2800 Hz filter a long still reads this far out,
with half its band gone."""
#: The farthest from the centre a packet can still be heard by its skirts.
CARRIER_HZ = 2400.


@dataclass(frozen=True)
class Form:
    """One packet's repeating part: `count` pieces, `spacing` chips apart."""
    name: str
    codes: tuple
    spacing: int
    count: int
    lead: float
    """Seconds from the packet's start to the first piece."""
    duration: float
    knee: float
    """The least mean share of energy the pieces hold for a read to be tried."""
    named: float
    """The least at which one is named unread."""

    @property
    def reach(self):
        """Samples at `RATE` the pieces span."""
        return 2 * (self.spacing * (self.count - 1) + len(self.codes[0]))


FORMS = (
    Form('robust-long', (SPREAD16,), 16, 369, 0., 3.314, .115, .155),
    Form('robust-long/SL4', (SPREAD8,), 8, 697, 320/p4rx.CHIP_RATE, 3.28, .19, .30),
    Form('normal-long', TRAINING, 239, 25, p4short.GEOM/p4rx.SAMPLE_RATE, 3.30, .10, .15),
    Form('normal-short', TRAINING, 208, 7, p4shorttx.HEADER_CHIPS/p4rx.CHIP_RATE, .82, .19, .28),
    Form('break-in', TRAINING, 242, 5, 432/p4rx.CHIP_RATE, .80, .22, .30),
)


@dataclass(frozen=True)
class Found:
    """A place in the stream where a form's repeating part stands."""
    form: Form
    at: int
    """The packet's start, in 48 kHz samples of the stream."""
    cfo_hz: float
    strength: float
    """The mean share of energy its pieces hold."""
    least: float
    """The same over the weakest quarter of it."""
    others: tuple = ()
    """(start, carrier) of the next best carriers. Over an uneven band a spread
    packet can hold more on one several symbol rates away, where it starts some
    chips off and does not decode."""


def baseband(audio, begin):
    """`audio`, which starts at stream sample `begin`, at `RATE` around 1500 Hz."""
    mixed = audio * np.exp(-2j*np.pi*p4rx.CENTRE_HZ*(np.arange(len(audio)) + begin % 32)/FS)
    return resample_poly(mixed, 3, 40)


def limited(piece):
    """`piece` with whatever stands far above the passband's level held down to
    it. A carrier inside a packet is a few cells of the transform; the packet,
    spread over 1800 Hz, loses little with them."""
    f, _, cells = stft(piece, FS, nperseg=2048)
    level = np.median(abs(cells[(f > 700) & (f < 2300)]), axis=0)
    held = cells * np.minimum(1, 2*level / np.maximum(abs(cells), 1e-12))
    return istft(held, FS, nperseg=2048)[1][:len(piece)]


class Bank:
    """One kind of code at every carrier: each piece's share of its energy."""

    def __init__(self, codes, step_hz, span_hz, carriers=None):
        if carriers is None:
            bins = round(step_hz * TRANSFORM / RATE)
            self.shifts = bins * np.arange(-int(span_hz // step_hz), int(span_hz // step_hz) + 1)
        else:
            self.shifts = np.unique([round(hz * TRANSFORM / RATE) for hz in carriers])
        self.cfos = self.shifts * RATE / TRANSFORM
        self.length = 2 * len(codes[0])
        impulses = np.zeros((len(codes), TRANSFORM), complex)
        impulses[:, :self.length:2] = np.asarray(codes)
        self.codes = np.conj(fft(impulses, axis=1)).astype(np.complex64)
        pulse = np.zeros(TRANSFORM)
        pulse[np.arange(-GUARD, GUARD + 1)] = PULSE
        self.pulse = np.conj(fft(pulse)).astype(np.complex64)
        self.energy = np.vdot(codes[0], codes[0]).real

    def power(self, chips, size):
        """The energy under a code's chips, every second sample, from each of `size` samples on."""
        taps, out = self.length // 2, np.empty((len(chips), size))
        for odd in (0, 1):
            run = np.zeros((len(chips), ceil(size / 2) + taps + 1))
            np.cumsum(chips[:, GUARD + odd:GUARD + odd + 2*run.shape[1] - 2:2], axis=1, out=run[:, 1:])
            out[:, odd::2] = (run[:, taps:] - run[:, :-taps])[:, :(size - odd + 1) // 2]
        return out

    def shares(self, spectrum, size):
        """(codes, carriers, `size` samples) from a transform whose first
        `GUARD` samples lead the first of them."""
        rolled = np.stack([np.roll(spectrum, -shift) for shift in self.shifts]) * self.pulse
        chips = np.abs(ifft(rolled, axis=1))**2
        power = self.power(chips, size)
        floor = max(float(power.max()) * 1e-7, 1e-20)
        out = np.empty((len(self.codes), len(self.shifts), size), np.float32)
        for row, code in zip(out, self.codes):
            heard = ifft(rolled * code, axis=1)[:, GUARD:GUARD + size]
            row[:] = np.where(power > floor, np.abs(heard)**2 / (self.energy*np.maximum(power, floor)), 0)
        return out


class Scan:
    """Finds packets in a 48 kHz stream, each once its last piece is in."""

    #: A packet's sum is compared this far to either side of it.
    NEAR = round(.3 * RATE)
    #: How far from its place on one carrier a spread packet stands on another.
    BESIDE = round(.01 * RATE)
    #: The most and the least new samples a transform is spent on: the most
    #: leaves it its margins, the least is what a packet is found late by.
    BLOCK, LEAST = 3600, 900

    def __init__(self, span_hz=SPAN_HZ, *, carriers=None):
        self.banks = {SPREAD16.tobytes(): Bank((SPREAD16,), ROBUST_STEP_HZ, span_hz, carriers),
                      SPREAD8.tobytes(): Bank((SPREAD8,), ROBUST_STEP_HZ, span_hz, carriers),
                      TRAINING[0].tobytes(): Bank(TRAINING, NORMAL_STEP_HZ, span_hz, carriers)}
        self.kept = round(5.5 * RATE)
        self.shares = {key: np.zeros((len(bank.codes), len(bank.shifts), 0), np.float32)
                       for key, bank in self.banks.items()}
        self.begin = 0
        """The first sample still held in `shares`, at `RATE`."""
        self.tail = np.zeros(0)
        self.tail_begin = 0
        self.done = {form.name: 0 for form in FORMS}

    @property
    def end(self):
        return self.begin + next(iter(self.shares.values())).shape[2]

    def push(self, audio, *, last=False):
        """The packets that end in what is known after `audio`."""
        self.tail = np.concatenate((self.tail, audio, np.zeros(FS // 10 if last else 0)))
        need = 2*GUARD + max(bank.length for bank in self.banks.values())
        found = []
        while True:
            begin = self.end - GUARD
            ready = (self.tail_begin + len(self.tail)) * 3 // 40 - 24 - begin - need
            size = min(self.BLOCK, ready // 12 * 12)
            if size < (12 if last else self.LEAST):
                break
            self._extend(begin, size, need)
            found += self._peaks(last=last and size < self.BLOCK)
        return found

    def _extend(self, begin, size, need):
        margin = 24
        lo = (begin - margin) * 40 // 3 // STEP * STEP
        hi = ceil((begin + size + need + margin) * 40 / 3)
        pad = max(0, self.tail_begin - lo)
        piece = np.concatenate((np.zeros(pad), self.tail[max(0, lo - self.tail_begin):hi - self.tail_begin]))
        z = baseband(piece, lo)[begin - lo * 3 // 40:][:size + need]
        spectrum = fft(z, TRANSFORM).astype(np.complex64)
        drop = max(0, self.end + size - self.begin - self.kept)
        for key, bank in self.banks.items():
            self.shares[key] = np.concatenate(
                (self.shares[key][:, :, drop:], bank.shares(spectrum, size)), axis=2)
        self.begin += drop
        used = max(0, (self.end - GUARD - margin - 24) * 40 // 3 // STEP * STEP - self.tail_begin)
        self.tail = self.tail[used:]
        self.tail_begin += used

    def sums(self, form, lo, hi):
        """Each carrier's mean share for a first piece at every sample from lo to hi."""
        shares = self.shares[form.codes[0].tobytes()]
        stride, size = 2 * form.spacing, hi - lo
        at = lo - self.begin
        if len(form.codes) == 1:
            symbols = shares[0, :, at:at + ceil(size/stride)*stride + stride*form.count]
            symbols = symbols[:, :symbols.shape[1]//stride*stride]
            run = np.cumsum(symbols.reshape(len(symbols), -1, stride), axis=1, dtype=np.float64)
            run = np.concatenate((np.zeros((len(symbols), 1, stride)), run), axis=1)
            total = run[:, form.count:] - run[:, :-form.count]
            return total.reshape(len(symbols), -1)[:, :size] / form.count
        return sum(shares[k % 2, :, at + k*stride:at + k*stride + size]
                   for k in range(form.count)) / form.count

    def _peaks(self, last):
        found = []
        for form in FORMS:
            stride = 2 * form.spacing
            hi = self.end - stride * form.count
            begin = self.done[form.name]
            stop = hi if last else hi - self.NEAR
            lo = max(self.begin, begin - self.NEAR)
            if stop <= begin or hi - lo < 12:
                continue
            sums = self.sums(form, lo, hi)
            best = sums.max(axis=0)
            cfos = self.banks[form.codes[0].tobytes()].cfos
            for at in np.flatnonzero(best[:stop - lo] >= form.knee):
                if at + lo < begin or best[at] < best[max(0, at - self.NEAR):at + self.NEAR + 1].max():
                    continue
                carrier = int(sums[:, at].argmax())
                pieces = self.shares[form.codes[0].tobytes()][
                    np.arange(form.count) % len(form.codes), carrier,
                    at + lo - self.begin + stride*np.arange(form.count)]

                def place(sample):
                    centre = (sample + lo) / RATE - p4rx.MATCHED_DELAY / 2 / p4rx.SAMPLE_RATE
                    return round((centre - form.lead) * FS)
                others = []
                if len(form.codes) == 1:
                    first = max(0, at - self.BESIDE)
                    near = sums[:, first:at + self.BESIDE + 1]
                    held = near.max(axis=1)
                    peaks = np.flatnonzero(held == maximum_filter1d(held, 5))
                    others = [(place(first + int(near[k].argmax())), float(cfos[k]))
                              for k in peaks[np.argsort(-held[peaks])] if k != carrier][:2]
                found.append(Found(form, place(at), float(cfos[carrier]), float(best[at]),
                                   min(float(part.mean()) for part in np.array_split(pieces, 4)),
                                   tuple(others)))
            self.done[form.name] = stop
        return sorted(found, key=lambda row: row.at)


@dataclass
class Packet:
    """One CRC-valid packet."""
    at: int
    form: str
    level: str
    cfo_hz: float
    duration: float
    frame: p4frame.Frame
    repeat: bool = False
    text: bytes = b''
    """What the packet adds to its link's text."""


def _search(members, iterations=8):
    """The one frame a set of field hypotheses decodes to, and its level.

    The CRC is 16 bits, so the frame's whole codeword must also match the
    symbols it was read from."""
    if not members:
        return None
    search = p4longdecode.LongSearch(members, iterations=iterations)
    result = p4combine.checked(search.advance(), search.members, [m.fields for m in search.members])
    if result.frame is None:
        return None
    member = search.members[result.selected_provenance.member_index]
    return result.frame, member.geometry.speedlevel, member.label


def spread_share(piece, code, lead, hz, count):
    """(the mean share of energy, its place in `piece`) of `count` symbols under
    a spreading code at carrier `hz`, the best start within 35 ms of `lead`."""
    mixed = piece * np.exp(-2j*np.pi*(p4rx.CENTRE_HZ + hz)*np.arange(len(piece))/FS)
    chips = np.convolve(resample_poly(mixed, 3, 40), PULSE, 'same')
    taps = np.zeros(2*len(code) - 1, complex)
    taps[::2] = code
    heard = abs(np.correlate(chips, taps, 'valid'))**2
    power = np.convolve(abs(chips)**2, abs(taps) > 0, 'valid') * np.vdot(code, code).real
    share = heard / np.maximum(power, 1e-20)
    starts = np.arange(max(0, round((lead/FS - .035)*RATE)), round((lead/FS + .035)*RATE))
    at = starts[:, None] + 2*len(code)*np.arange(count)
    starts, at = starts[at[:, -1] < len(share)], at[at[:, -1] < len(share)]
    if not len(at):
        return 0., lead
    means = share[at].mean(axis=1)
    return float(means.max()), round(starts[means.argmax()] * FS / RATE)


def true_carrier(piece, code, lead, cfo, count, off=(0.,)):
    """The carrier a spread packet found at `cfo` is on, and where it starts.

    A code moved by a whole symbol rate is nearly the same code a chip or two
    later, so a strong packet decodes off its carrier too. Over the whole packet
    the carrier it was sent on holds the most energy. `off` is how far from a
    whole number of symbol rates `cfo` may be."""
    rate = p4rx.CHIP_RATE / len(code)
    piece = limited(piece)
    reach = int(2*CARRIER_HZ//rate) + 1
    hz = [near for k in range(-reach, reach + 1) for d in off
          if abs(near := cfo + k*rate + d) <= CARRIER_HZ]
    likely = sorted(hz, key=lambda hz: -spread_share(piece, code, lead, hz, count//4)[0])[:3]
    best = max({*likely, cfo}, key=lambda hz: spread_share(piece, code, lead, hz, count)[0])
    symbol = FS / rate
    late = spread_share(piece, code, lead, best, count)[1] - lead
    return best, lead if best == cfo else lead + round(late - symbol*round(late/symbol))


def read_robust(piece, lead, cfo):
    """An SL2 or SL3 long that starts `lead` samples into `piece`."""
    rows = []
    for near in (cfo, cfo - ROBUST_STEP_HZ/2, cfo + ROBUST_STEP_HZ/2):
        steps = p4oracle.long_head_steps(piece, FS, lead / FS, near)
        if not len(steps):
            return None
        power = np.sqrt(steps.shape[1] * np.sum(abs(steps)**2, axis=1))
        for header in p4robustrx._HEADERS.values():
            match = steps @ header.conj() / np.maximum(power, 1e-30)
            best = match[abs(match).argmax()]
            rows.append((abs(best), near + np.angle(best) / (2*np.pi) * p4rx.CHIP_RATE / 16))
    if max(rows)[0] >= p4robustrx.HEADER_KNEE:
        # The steps read the same a whole symbol rate off, where less is despread.
        cfo = max((max(rows)[1] + k * p4rx.CHIP_RATE / 16 for k in (-1, 0, 1)), key=lambda hz:
                  p4oracle.placed_despread(piece, FS, lead / FS, hz, count=60)[0])
    seen = {}
    coherence, symbols, first = p4oracle.placed_despread(
        piece, FS, lead / FS, cfo, count=373, diagnostics=seen)
    differential = seen.get('differential')
    if first is None or differential is None:
        return None
    header = p4robustrx.read_header(differential)
    read = None
    if header.clear and header.name != 4:
        levels = (2, 3) if header.name == 'RQ' else (header.name,)
        read = _search(p4robustrx.field_members(
            differential[header.start:header.start + p4robustrx.SYMBOLS], levels,
            label=str(header.start)))
    if read is None:
        read = _search(p4robustrx.build_members(symbols))
    if read is None:
        return None
    frame, level, label = read
    at = first + round((int(label) - 20) * 16 / p4rx.CHIP_RATE * FS)
    return Packet(at, 'robust-long', f'{level}', cfo, 3.28, frame)


def read_sf8(piece, lead, cfo):
    """An SL4 long that starts `lead` samples into `piece`."""
    z = p4rx.audio_to_baseband(piece, FS)
    due = round(lead * p4rx.SAMPLE_RATE / FS) + 320*16
    carriers = cfo + np.arange(-24., 25., 12.)
    try:
        coarse = p4rx.recover_robust(z, reference_start=due, spread_factor=8, data_symbols=120,
                                     timing_offsets=range(-128, 129, 4), cfo_hz=carriers)
        observed = p4rx.recover_robust(z, reference_start=coarse.reference_start, spread_factor=8,
                                       data_symbols=696, timing_offsets=range(-4, 5),
                                       cfo_hz=(coarse.cfo_hz,))
        observed = p4sf8rx.settle(observed, due)
        # What the symbols turn by, over the quarter turns they carry.
        turn = np.angle(np.sum(observed.differential**4)) / 4 / (2*np.pi) * p4rx.CHIP_RATE / 8
        observed = p4rx.recover_robust(z, reference_start=observed.reference_start, spread_factor=8,
                                       data_symbols=696, timing_offsets=range(-4, 5),
                                       cfo_hz=(observed.cfo_hz + turn,))
    except ValueError:
        return None
    read = _search(p4robustrx.field_members(p4sf8rx.field(observed), (4,), p4sf8rx.ORDER))
    if read is None:
        read = _search(p4sf8rx.build_members(observed.symbols))
    if read is None:
        return None
    return Packet(round((observed.reference_start - 320*16) * FS / p4rx.SAMPLE_RATE),
                  'robust-long', '4', observed.cfo_hz, 3.28, read[0])


def _trainings(z, start, cfo, form):
    """The carriers on which a packet's trainings line up, best first.

    The trainings fix the carrier only to a multiple of the rate they come at."""
    matched = p4rx.matched_filter(z * np.exp(-2j*np.pi*cfo*np.arange(len(z))/p4rx.SAMPLE_RATE))
    expected = np.array([TRAINING[k % 2] for k in range(form.count)])
    chips = np.arange(4, 28)
    at = (np.arange(form.count)[:, None]*form.spacing + chips) * 16 + p4rx.MATCHED_DELAY
    residual = np.arange(-20., 20.1, .5)
    turns = np.exp(-2j*np.pi*at.ravel()[:, None]*residual/p4rx.SAMPLE_RATE)
    best = []
    for begin in range(start - 24, start + 25, 4):
        if begin < 0 or begin + at[-1, -1] >= len(matched):
            continue
        heard = matched[begin + at] * expected[:, chips].conj()
        score = abs(heard.ravel() @ turns) / np.sqrt(
            max(np.vdot(heard, heard).real * heard.size, 1e-30))
        best.append((score, begin))
    if not best:
        return []
    score, begin = max(best, key=lambda row: row[0].max())
    alias = p4rx.CHIP_RATE / form.spacing
    top = residual[score.argmax()]
    teeth = [top + k*alias for k in range(-3, 4) if abs(top + k*alias) <= 20]
    ranked = sorted(teeth, key=lambda hz: -np.interp(hz, residual, score))
    return [(float(score.max()), begin, cfo + hz) for hz in ranked]


def read_normal_long(piece, lead, cfo):
    """An SL5 to SL10 long that starts `lead` samples into `piece`."""
    from hfmodem.shrike.p4receiver import P4Receiver
    form = next(f for f in FORMS if f.name == 'normal-long')
    z = p4rx.audio_to_baseband(piece, FS)
    placed = _trainings(z, round(lead * p4rx.SAMPLE_RATE / FS) + p4short.GEOM, cfo, form)
    if not placed or placed[0][0] < .2:
        return None
    # The header ahead of the trainings tells the carriers they allow apart.
    ranked = sorted(((P4Receiver._normal_header(z, start, hz), start, hz) for _, start, hz in placed),
                    key=lambda row: -row[0]['score'])
    for header, start, hz in ranked[:3]:
        matched = p4rx.matched_filter(z * np.exp(-2j*np.pi*hz*np.arange(len(z))/p4rx.SAMPLE_RATE))
        _, start, fine = p4short.place_long_matched(matched, start, hz, offsets=p4short.NARROW)
        if fine != hz:
            matched = p4rx.matched_filter(z * np.exp(-2j*np.pi*fine*np.arange(len(z))/p4rx.SAMPLE_RATE))
        body = p4track.body(matched, int(start))
        if body is None:
            continue
        symbols, noise = body
        levels = ((header['level'],) if header['opens'] and p4longrates.available(header['level'])
                  else p4longrates.likely_levels(symbols, noise))
        read = _search(p4longrates.level_members(symbols, noise, levels)) if levels else None
        if read is None:
            others = tuple(sl for sl in p4longrates.LEVELS
                           if sl not in levels and p4longrates.available(sl))
            read = _search(p4longrates.level_members(symbols, noise, others), iterations=2)
        if read is not None:
            return Packet(round((start - p4short.GEOM) * FS / p4rx.SAMPLE_RATE), 'normal-long',
                          str(read[1]), fine, 3.28, read[0])
    return None


def read_normal_short(piece, lead, cfo):
    """An SL5 to SL10 short that starts `lead` samples into `piece`."""
    form = next(f for f in FORMS if f.name == 'normal-short')
    z = p4rx.audio_to_baseband(piece, FS)
    placed = _trainings(z, round(lead * p4rx.SAMPLE_RATE / FS) + p4shorttx.HEADER_CHIPS*16, cfo, form)
    if not placed or placed[0][0] < .4:
        return None
    read = p4oracle.read_normal(piece, FS, placed[0][2])
    return read and Packet(read.first, 'normal-short', read.level, read.cfo_hz, .805, read.frame)


def read_breakin(piece, lead, cfo):
    """The body behind a changeover word that starts `lead` samples into `piece`."""
    form = next(f for f in FORMS if f.name == 'break-in')
    z = p4rx.audio_to_baseband(piece, FS)
    placed = _trainings(z, round(lead * p4rx.SAMPLE_RATE / FS) + p4breakin.BODY_OFFSET_CHIPS*16,
                        cfo, form)
    for coherence, start, hz in placed[:5]:
        if coherence < .45:
            break
        frame = p4breakin.decode_body(z, first_training_start=int(start), frequency_offset=hz)
        if frame is not None:
            return Packet(round((start - p4breakin.BODY_OFFSET_CHIPS*16) * FS / p4rx.SAMPLE_RATE),
                          'break-in', '', hz, .78, frame)
    return None


def read_weak_short(piece, lead, cfo):
    """An SL5 short in a slot and on a carrier already known, `lead` samples
    into `piece`."""
    form = next(f for f in FORMS if f.name == 'normal-short')
    z = p4rx.audio_to_baseband(piece, FS)
    placed = _trainings(z, round(lead * p4rx.SAMPLE_RATE / FS) + p4shorttx.HEADER_CHIPS*16, cfo, form)
    if not placed or placed[0][0] < .25:
        return None
    _, start, hz = min(placed, key=lambda row: abs(row[2] - cfo))
    frame = p4short.decode_body(z, first_training_start=int(start), frequency_offset=hz)
    return frame and Packet(round(start * FS / p4rx.SAMPLE_RATE) - round(form.lead*FS),
                            'normal-short', '5', hz, .805, frame)


READERS = {'robust-long': read_robust, 'robust-long/SL4': read_sf8,
           'normal-long': read_normal_long, 'normal-short': read_normal_short,
           'break-in': read_breakin}


class Text:
    """What a station's packets say, one after another.

    A run of one character and a supervisor block may both go on in the next
    packet, so the two readers stay with the station; they start afresh where a
    packet is missing. A station that slows down cuts the bytes not yet
    acknowledged again, and one that has broken in, or opens with an entry chirp,
    may send its first bytes again: what they said already is not said twice."""

    #: The least different bytes that tell a packet cut again from a new one with
    #: the same counter: a ruled line starts like the last one.
    VARIED = 6
    #: Across a gap only a long, varied match at the joint identifies a recut.
    OVERLAP = 12

    def __init__(self):
        self.key = self.body = None
        self.shown = self.ahead = b''
        """The bytes said from the last packet's start, and from its end."""
        self.runs = self.before = compress.Decoder()
        self.supervisor = compress.Supervisor()

    def feed(self, frame, *, opens=False, chirp=False, late=False, changed=False, short_to_long=False):
        """(whether this only says again what is said, the text it adds).

        `opens` is a break-in body and `chirp` an entry chirp. `late` is a packet
        far enough behind the last for the two-bit counter to have come round.
        A change of packet form or speed level permits a new cut of the data."""
        status = frame.status
        key = status.byte, frame.data
        if key == self.key:
            return True, b''
        step = None if self.key is None else (status.counter - self.key[0]) & 3
        self.key = key
        if status.extended and not p4host.observed_extension(frame):
            return False, b''
        fresh = compress.Decoder()
        known = []
        if step == 0:
            known.append((self.before, self.shown))
        if step == 1 and (self.ahead or not chirp):
            known.append((self.runs, self.ahead))
        if self.body:
            known.append((fresh, self.body))
        for before, said in known if not opens else ():
            runs, payload = self._payload(before, frame)
            same = min(payload, said, key=len)
            if same and payload.startswith(same) and said.startswith(same) and not (
                    late and len(set(same)) < self.VARIED):
                break
        else:
            goes_on = step == 1 and not (opens or chirp)
            before, said = self.runs if goes_on else fresh, b''
            if not goes_on:
                self.supervisor = compress.Supervisor()
            runs, payload = self._payload(before, frame)
            if changed and not (opens or chirp) and (step in (2, 3) or late and step == 1):
                said = self._overlap(payload, short_to_long)
        self.runs, self.before = runs, before
        self.shown, self.ahead = max(payload, said, key=len), said[len(payload):]
        self.body = payload if opens else None
        new = payload[len(said):]
        return bool(payload) and not new, self.supervisor.feed(new)

    def _overlap(self, payload, previous_short):
        # A long can carry the entire short under a different counter.
        # Otherwise a repeated line leaves the cut ambiguous.
        if payload == self.shown and not previous_short:
            return b''
        if payload[:self.OVERLAP] in payload[1:] or self.shown[-self.OVERLAP:] in self.shown[:-1]:
            return b''
        for size in range(min(len(payload), len(self.shown)), self.OVERLAP - 1, -1):
            joint = payload[:size]
            if self.shown.endswith(joint) and len(set(joint)) >= self.VARIED:
                return joint
        return b''

    @staticmethod
    def _payload(runs, frame):
        status, runs = frame.status, deepcopy(runs)
        if status.source_mode:
            return runs, runs.feed(frame.data, status.source_mode, spec.Protocol.PACTOR3)
        return runs, p4host.source_payload(status, frame.data)


@dataclass
class Link:
    """One station's packets: the last one, and what they have said."""
    last: Packet
    text: Text = field(default_factory=Text)
    checked: int = 0
    """How far the slots after the last packet have been tried."""


class Reader:
    """Every packet of a 48 kHz stream, as each one ends."""

    #: How long a station's raster and carrier are held to without a packet read.
    LINK_S = 60.
    #: How far a station's carrier reads from one packet to the next.
    LINK_HZ = 20.
    CYCLES_S = (1.25, 1.4)
    #: How far from its slot a station's long reads. A symbol rate off the
    #: carrier moves a long by a chip or two.
    RASTER_S = .012
    #: How much more of a long another carrier must hold for its station to be
    #: moved there. Over an even band the right one holds 1.4 to 3 times the next.
    CLEARLY = 1.35
    #: How long after a packet its slots are tried where the scan found nothing.
    QUIET_S = 15.
    #: How far a scan's place may be from the slot it belongs to: interference
    #: moves the start of a long's sum by most of a second.
    NEAR_S = {'short': .1, 'long': .8}
    #: The least share in the weakest quarter of a place named unread. Noise
    #: holds a sixteenth, and several short bursts in a row leave quarters bare.
    LEAST = .09
    SLOT_LEAST = .05
    #: How long after its end a place is held back for a better one beside it.
    SETTLE_S = .5

    def __init__(self, span_hz=SPAN_HZ, *, carriers=None):
        self.scan = Scan(span_hz, carriers=carriers)
        self.span_hz = span_hz
        self.links = []
        self.audio = np.zeros(0)
        self.begin = 0
        self.spans = []
        """(start, end) of each packet read lately."""
        self.named = []
        """The same of each place given out unread."""
        self.recent = []
        """(start, carrier, end, frame) of each packet read lately."""
        self._unread = []

    def push(self, audio, *, last=False, link_only=False):
        """(packets read, places found and unread) now that `audio` is in.

        `link_only` spends nothing away from the slots of a link already read.
        """
        self.audio = np.concatenate((self.audio, audio))
        known = self.begin + len(self.audio)
        packets = []
        for found in self.scan.push(audio, last=last):
            packets += self._quiet(found.at - round(.3*FS), known)
            packet = self._read(found, link_only)
            if packet is not None:
                packets.append(packet)
        packets += self._quiet(known, known if last else known - round(.4*FS))
        unread = self._settled(known, last)
        keep = max(0, len(self.audio) - 6*FS)
        self.audio = self.audio[keep:]
        self.begin += keep
        self.spans, self.named = ([span for span in spans if span[1] > known - 12*FS]
                                  for spans in (self.spans, self.named))
        self.recent = [row for row in self.recent if row[0] > known - 12*FS]
        return packets, unread

    def note(self, at, duration, cfo_hz, frame):
        """Take in an entry chirp, which another reader finds and which opens a
        link, and say what it adds."""
        return self._accept(Packet(at, 'chirp', '1', cfo_hz, duration, frame))

    def linked(self, at):
        """Whether a packet has been read lately enough for its slots to hold."""
        return any(at - link.last.at <= self.LINK_S*FS for link in self.links)

    def covers(self, start, end):
        """Whether most of this stretch lies in packets read or found."""
        inside = sum(max(0, min(end, b) - max(start, a)) for a, b in (*self.spans, *self.named))
        return inside > .5 * (end - start)

    def _slots(self, found):
        """Where the links' own packets would stand near this one."""
        long = found.form.duration > 2
        near = self.NEAR_S['long' if long else 'short'] * FS
        for link in reversed(self.links):
            if found.at - link.last.at > self.LINK_S*FS:
                continue
            for cycle in self.CYCLES_S:
                period = cycle * (3 if long else 1) * FS
                at = link.last.at + round(max(1, round((found.at - link.last.at)/period)) * period)
                if abs(at - found.at) <= near:
                    yield at, link.last.cfo_hz

    def _read(self, found, link_only):
        inside = [cfo for at, cfo, end, _ in self.recent if at - .1*FS <= found.at < end - .1*FS]
        if any(abs(found.cfo_hz - cfo) <= ROBUST_STEP_HZ for cfo in inside):
            return None
        places = list(self._slots(found))
        if not link_only:
            places += [(found.at, found.cfo_hz), *found.others]
        # An SF16 long still reads through what a carrier leaves of its band.
        passes = (np.asarray, limited) if found.form.name == 'robust-long' else (np.asarray,)
        for clean in passes:
            for at, cfo in places:
                read = self._place(READERS[found.form.name], at, cfo, found.form.duration, clean)
                if read is None:
                    continue
                if self._known(read) or abs(read.cfo_hz) > self.span_hz + ROBUST_STEP_HZ:
                    return None
                return self._accept(read)
        self._unread.append(found)
        return None

    def _place(self, reader, at, cfo, duration, clean=np.asarray):
        """What `reader` makes of the packet that starts at `at`."""
        lo, piece = self._piece(at, duration)
        read = reader(clean(piece), at - lo, cfo)
        if read is None:
            return None
        if read.form == 'robust-long' and self._link(read) is None:
            form = next(f for f in FORMS if f.name == ('robust-long/SL4' if read.level == '4'
                                                       else 'robust-long'))
            read.at, read.cfo_hz = self._sent_on(form, read.at + lo, read.cfo_hz)
        else:
            read.at += lo
        return read

    def _piece(self, at, duration):
        lo = max(self.begin, at - round(.1*FS))
        return lo, self.audio[lo - self.begin:at + round((duration + .1)*FS) - self.begin]

    def _sent_on(self, form, at, cfo, off=(0.,)):
        """Where a spread packet starts, and the carrier it was sent on."""
        slots = [link for link in self.links if self._in_slot(link, at)]
        nearest = min(slots, key=lambda link: abs(link.last.cfo_hz - cfo), default=None)
        if nearest and abs(nearest.last.cfo_hz - cfo) <= ROBUST_STEP_HZ:
            return at, nearest.last.cfo_hz
        lo, piece = self._piece(at, form.duration)
        lead = at + round(form.lead*FS) - lo
        hz, begin = true_carrier(piece, form.codes[0], lead, cfo, form.count - 1, off)
        link = next((link for link in reversed(slots)
                     if self._same_station(link, cfo, max(off))), None)
        if link is not None:
            held = link.last.cfo_hz
            here, there = (spread_share(limited(piece), form.codes[0], lead, at_hz, form.count - 1)[0]
                           for at_hz in (hz, held))
            if max(off) or here < self.CLEARLY * there:
                return at, held
            link.last = replace(link.last, cfo_hz=hz)
        return at + begin - lead, hz

    def _same_station(self, link, cfo, off):
        """A spread packet also reads a whole number of SF16 symbol rates away."""
        apart, rate = link.last.cfo_hz - cfo, p4rx.CHIP_RATE / 16
        return abs(apart - rate*round(apart/rate)) <= self.LINK_HZ/2 + off

    def _in_slot(self, link, at):
        since = at - link.last.at
        cycles = [cycle*(3 if link.last.duration > 2 else 1)*FS for cycle in self.CYCLES_S]
        return (0 < since <= self.LINK_S*FS
                and any(abs(since - max(1, round(since/cycle))*cycle) <= self.RASTER_S*FS
                        for cycle in cycles))

    def _quiet(self, until, known):
        """The packets in the links' slots before `until` that the scan did not
        find: shorts too weak for it, and longs under another station's."""
        packets = []
        for link in list(self.links):
            while (reader := self._next(link.last)) is not None:
                read, duration = reader
                cycles = [cycle*(3 if duration > 2 else 1)*FS for cycle in self.CYCLES_S]
                stop = min(until, link.last.at + self.QUIET_S*FS, known - (duration + .1)*FS)
                due = sorted(link.last.at + round(n*cycle) for cycle in cycles
                             for n in range(1, int(self.QUIET_S*FS/cycle) + 1))
                at = next((at for at in due if link.checked < at <= stop), None)
                if at is None:
                    break
                link.checked = at
                if (at - .1*FS < self.begin or duration > 2 and any(
                            abs(at - f.at) < .1*FS for f in self._unread)
                        or any(a < at + .8*duration*FS and at < b and abs(cfo - link.last.cfo_hz)
                               <= self.LINK_HZ for a, cfo, b, _ in self.recent)):
                    continue
                packet = self._place(read, at, link.last.cfo_hz, duration)
                if packet is not None and not self._known(packet):
                    packets.append(self._accept(packet))
        return packets

    @staticmethod
    def _next(packet):
        """What reads the packet after this one in its slot, and its length."""
        if packet.form == 'normal-short':
            return read_weak_short, .82
        if packet.form == 'break-in':
            return None
        return READERS['robust-long' if packet.form == 'chirp' else
                       'robust-long/SL4' if packet.level == '4' else packet.form], 3.3

    def _round(self, last, packet):
        """The least time in which four packets can follow each other."""
        first, rest = (min(self.CYCLES_S)*(3 if long else 1) for long in (
            last.duration > 2, min(last.duration, packet.duration) > 2))
        return (first + 3*rest - .2)*FS

    def _known(self, packet):
        """Whether this is a packet already read, met again at another place."""
        return any(abs(packet.at - at) < .2*FS and frame == packet.frame
                   for at, _, _, frame in self.recent)

    def _link(self, packet):
        """The station a packet's carrier belongs to."""
        near = [link for link in self.links
                if abs(link.last.cfo_hz - packet.cfo_hz) <= self.LINK_HZ
                and packet.at - link.last.at <= self.LINK_S*FS]
        return min(near, key=lambda link: abs(link.last.cfo_hz - packet.cfo_hz), default=None)

    def _accept(self, packet):
        link = self._link(packet)
        if link is None:
            self.links = [link for link in self.links
                          if packet.at - link.last.at <= self.LINK_S*FS]
            link = Link(packet)
            self.links.append(link)
        packet.repeat, packet.text = link.text.feed(
            packet.frame, opens=packet.form == 'break-in', chirp=packet.form == 'chirp',
            changed=packet.form != link.last.form or packet.level != link.last.level,
            short_to_long=link.last.form.endswith('-short') and packet.form.endswith('-long'),
            late=packet.at - link.last.at > self._round(link.last, packet))
        link.last, link.checked = packet, packet.at
        end = packet.at + round(packet.duration*FS)
        self.spans.append((packet.at, end))
        self.recent.append((packet.at, packet.cfo_hz, end, packet.frame))
        return packet

    def _settled(self, known, last):
        """The unread places that stand clear, once nothing better can overlap them."""
        def rank(found):
            return found.strength / found.form.knee

        def span(found):
            return found.at, found.at + round(found.form.duration*FS)

        waiting = [f for f in self._unread
                   if not last and span(f)[1] + self.SETTLE_S*FS > known]
        clear = []
        for f in sorted((f for f in self._unread if f not in waiting), key=rank, reverse=True):
            start, end = span(f)
            rivals = [*self.spans, *self.named, *(span(w) for w in waiting if rank(w) > rank(f))]
            steady = f.least >= self.LEAST or f.least >= self.SLOT_LEAST and any(
                abs(at - f.at) < .035*FS for at, _ in self._slots(f))
            if (steady and f.strength >= f.form.named
                    and not any(a < end and start < b for a, b in rivals)):
                self.named.append((start, end))
                if len(f.form.codes) == 1:
                    f = replace(f, cfo_hz=self._sent_on(f.form, f.at, f.cfo_hz, (-24., 0., 24.))[1])
                if abs(f.cfo_hz) <= self.span_hz + ROBUST_STEP_HZ:
                    clear.append(f)
        self._unread = waiting
        return sorted(clear, key=lambda f: f.at)
