# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The NCDXF/IARU beacons: who is on when, and how well a station was heard in its ten seconds.

Eighteen stations share five frequencies. Each sends its callsign and a one-second dash
at 100 W, then a dash each at 10 W, 1 W and 100 mW, and moves to the next band as the
next station takes its place. Stations, order, timing and powers are those published
at ncdxf.org/beacon.

A slot is searched for the expected station's keying, over audio frequency and lateness.
Each letter and half dash is summed in phase, and the sums are added as powers, so a
fade or a drifting oscillator costs little. What the same frequency holds between the
key-downs counts against it, which is how a carrier or another Morse signal is passed over.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np
from scipy import fft
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

from hfmodem.core.cwid import MORSE

RATE = 6000
SLOT_S = 10
CYCLE_S = 180
DOT_S = 0.054
DASH_S = 1.0
POWERS_W = (100.0, 10.0, 1.0, 0.1)
#: By band, in the order a station visits them.
BANDS = {20: 14_100_000, 17: 18_110_000, 15: 21_150_000, 12: 24_930_000, 10: 28_200_000}


@dataclass(frozen=True)
class Station:
    call: str
    place: str
    grid: str


#: In the order they take each frequency, 4U1UN first at every whole multiple of three minutes.
STATIONS = tuple(Station(*row) for row in (
    ('4U1UN', 'United Nations, New York', 'FN30as'),
    ('VE8AT', 'Inuvik, Canada', 'CP38gh'),
    ('W6WX', 'Mt. Umunhum, California', 'CM97bd'),
    ('KH6RS', 'Maui, Hawaii', 'BL10ts'),
    ('ZL6B', 'Masterton, New Zealand', 'RE78tw'),
    ('VK6RBP', 'Roleystone, Australia', 'OF87av'),
    ('JA2IGY', 'Mt. Asama, Japan', 'PM84jk'),
    ('RR9O', 'Novosibirsk, Russia', 'NO14kx'),
    ('VR2B', 'Hong Kong', 'OL72bg'),
    ('4S7B', 'Colombo, Sri Lanka', 'MJ96wv'),
    ('ZS6DN', 'Pretoria, South Africa', 'KG33xi'),
    ('5Z4B', 'Kimathi, Kenya', 'KI88kv'),
    ('4X6TU', 'Tel Aviv, Israel', 'KM72jb'),
    ('OH2B', 'Lohja, Finland', 'KP20eh'),
    ('CS3B', 'São Jorge, Madeira', 'IM12jt'),
    ('LU4AA', 'Buenos Aires, Argentina', 'GF05tj'),
    ('OA4B', 'Lima, Peru', 'FH17mw'),
    ('YV5B', 'Caracas, Venezuela', 'FK60nd'),
))


def on_air(band_m: int, at: float) -> Station:
    """The station on a band at a Unix time."""
    return STATIONS[(math.floor(at / SLOT_S) - list(BANDS).index(band_m)) % len(STATIONS)]


@lru_cache
def keying(call: str) -> tuple[tuple[float, float, int], ...]:
    """Each key-down as (start, end, group) in seconds. Groups are summed in phase: one for each
    letter, then two halves for each dash."""
    downs, at = [], 0.0
    for group, letter in enumerate(call):
        for element in MORSE[letter]:
            length = (3 if element == '-' else 1) * DOT_S
            downs.append((at, at + length, group))
            at += length + DOT_S
        at += 2 * DOT_S
    at += 4 * DOT_S
    for dash in range(len(POWERS_W)):
        for half in range(2):
            downs.append((at + half * DASH_S / 2, at + (half + 1) * DASH_S / 2, len(call) + 2 * dash + half))
        at += DASH_S + 3 * DOT_S
    return tuple(downs)


def lasts(call: str) -> float:
    return keying(call)[-1][1]


# -- the spectrum of a slot ----------------------------------------------------------

#: A quarter of a dot.
HOP = 81
STEP_S = HOP / RATE
#: How far to either side of a frequency its noise is judged from.
BESIDE_HZ = 300
#: Quiet before the keying, which says as much about the frequency as the gaps do.
QUIET_S = 0.5
#: How many times over a signal in the gaps counts against the key-downs.
GAPS = 8
#: How far to either side of a signal its keying still shows, and as what part of it.
SKIRTS = (25, 1 / 2), (110, 1 / 40)
#: Neighbouring frames overlap, and share this much of their noise.
SHARED = 1 / 6


class Spectrum:
    """The audio of a slot as running sums over time at each frequency, in units of the noise there."""

    def __init__(self, audio, low_hz, high_hz):
        count, low_hz, high_hz = len(audio) // HOP - 1, math.ceil(low_hz), math.floor(high_hz)
        cut = np.lib.stride_tricks.sliding_window_view(audio[:(count + 1) * HOP], 2 * HOP)[::HOP]
        whole = fft.rfft((cut * np.hanning(2 * HOP + 1)[:-1]).astype(np.float32), RATE, axis=1)
        wide = np.arange(max(200, low_hz - BESIDE_HZ), min(2800, high_hz + BESIDE_HZ) + 1, 10)
        power = np.abs(whole[:, wide]) ** 2
        # Static, fading noise and the receiver's gain move the whole band, and a signal only its own part of
        # it: each frame is weighed by the middle of the band around it, a crash by its own.
        floor = np.maximum(np.median(power, axis=0), 1e-20)
        loud = np.median(power / floor, axis=1)
        loud = np.maximum(np.maximum(uniform_filter1d(loud, 9), loud / 1.3), 1e-6)
        floor = np.median(power / loud[:, None], axis=0) / math.log(2)
        floor = median_filter(floor, 1 + 2 * BESIDE_HZ // 10, mode='nearest')
        self.hz = np.arange(low_hz, high_hz + 1)
        floor = np.maximum(np.interp(self.hz, wide, floor), 1e-20)
        turns = (np.arange(count)[:, None] * HOP * self.hz % RATE) / RATE
        whole = whole[:, self.hz] * np.exp(-2j * np.pi * turns) / np.sqrt(floor * loud[:, None])
        self.sums = np.concatenate((np.zeros((1, len(self.hz)), complex), np.cumsum(whole, axis=0)))

    def box(self, start_s, end_s, first, count, columns=slice(None)):
        """The sum over [start, end) for each of `count` shifts from step `first`: the second frame is centred
        on the audio's first `HOP` samples' end, so a time falls half a step before it."""
        def at(seconds):
            whole = seconds / STEP_S - 0.5 + first
            index = math.floor(whole)
            low = self.sums[index:index + count, columns]
            return low + (whole - index) * (self.sums[index + 1:index + 1 + count, columns] - low)
        return at(end_s) - at(start_s)


def variance(length_s):
    """What noise alone leaves of `Spectrum.box`, squared."""
    return length_s / STEP_S * (1 + 2 * SHARED) - 2 * SHARED


@lru_cache
def gaps(call: str) -> tuple[tuple[float, float, int], ...]:
    """The key-up spans up to the 10 W dash, clear of the echoes at their edges, each in the group of
    the key-down before it."""
    downs = [d for d in keying(call) if d[2] <= terms(call)]
    ups = [(-QUIET_S, -STEP_S, 0)]
    for (_, end, group), (start, _, _) in zip(downs, downs[1:]):
        if start - end > 3 * STEP_S:
            ups.append((end + STEP_S, start - STEP_S, group))
    return tuple(ups)


def grouped(spectrum, spans, first, count, columns=slice(None)):
    """|sum|^2 in units of its noise and the length, for each group of `spans`."""
    found = {}
    for start, end, group in spans:
        total, noise, length = found.get(group, (0, 0, 0))
        found[group] = (total + spectrum.box(start, end, first, count, columns),
                        noise + variance(end - start), length + end - start)
    return {group: (np.abs(total) ** 2 / noise, length) for group, (total, noise, length) in found.items()}


def evidence(spectrum, call, first, count, columns=slice(None)):
    """How well `call` and its 100 W dash fit at each shift and frequency, in two ways.

    The first says whether anything is there: the sum of `terms(call)` powers, each 1 on average in noise.
    The second tells one callsign from another: the power in its key-downs less the power in its gaps."""
    downs = grouped(spectrum, [d for d in keying(call) if d[2] < terms(call)], first, count, columns)
    ups = grouped(spectrum, gaps(call), first, count, columns)
    heard, idle = sum(p for p, _ in downs.values()), sum(p for p, _ in ups.values())
    fit = heard - idle
    # What goes on through the gaps is another signal, and is on during the key-downs too.
    other = np.maximum(0, idle - len(ups) - 1.5 * math.sqrt(len(ups))) / sum(s for _, s in ups.values())
    # Beside a strong signal there is always a frequency that its gaps miss.
    beside = np.maximum.reduce([maximum_filter1d(heard, 2 * hz + 1, axis=1) * part for hz, part in SKIRTS])
    heard = np.where(heard >= beside, heard, 0)
    return heard / (1 + GAPS * other * sum(s for _, s in downs.values()) / len(downs)), fit


def terms(call):
    return len(call) + 2


def score(total, count):
    """-log10 of the chance that noise alone sums to `total` over `count` terms, at one place."""
    if total <= count:
        return 0.0
    logs = [j * math.log(total) - math.lgamma(j + 1) for j in range(count)]
    top = max(logs)
    return (total - top - math.log(sum(math.exp(v - top) for v in logs))) / math.log(10)


# -- one station in its slot ---------------------------------------------------------

#: Where a beacon's tone is put in the audio, and how far beside it the radio's dial may leave it.
TONE_HZ = 1500
TUNING_HZ = 200
#: The clock errors searched.
LATE_S = 2.0
#: Lateness by a clock a time server has checked: the signal's travel and the radio's audio path.
CHECKED_S = (-0.1, 0.4)
#: Lateness beside what stations already heard have shown.
KNOWN_S = 0.25
#: How far a score is above what the places searched explain, as a power of ten. With the
#: callsign test below, none of 8000 slots of noise alone was heard and about one in 60 was possible. Of slots with
#: somebody else's Morse or carrier among the beacon's tones, one in 100 was heard.
HEARD, POSSIBLE = 3.0, 1.5
#: The chance of taking noise for one of the weaker dashes, as a power of ten.
STEP = 3.0
#: By how much power, in units of the noise, the callsign has to fit better than every other to count as read.
READ = 12.0
#: By how much it has to fit better than the others would at the same moment to be heard, and how much worse it may
#: and still be possible: noise and a fade each cost some.
BETTER, NOT_IT = 1.0, -12.0
#: The least that one round can show.
FAINTEST_DB = -27.0
#: Audio kept before a slot begins and after, for one that is looked at.
BEFORE_S, AFTER_S = 3.0, 12.0
#: Rounds added up for a station too weak in each, and the time they may span.
ROUNDS, SPAN_S = 5, 1200


@dataclass(frozen=True)
class Heard:
    """What one slot showed. `grade` is 'heard', 'possible' or nothing."""
    at: float
    band_m: int
    station: Station
    grade: str = ''
    #: In 2500 Hz, over the callsign and the 100 W dash.
    snr_db: float | None = None
    #: The same for the dash at each of `POWERS_W`, None where it was not heard.
    steps: tuple[float | None, ...] = (None,) * len(POWERS_W)
    hz: float | None = None
    late_s: float | None = None
    #: How many rounds it took, and whether the callsign was told from every other one.
    rounds: int = 1
    read: bool = False

    @property
    def lowest_w(self) -> float | None:
        heard = [w for w, db in zip(POWERS_W, self.steps) if db is not None]
        return heard[-1] if heard else POWERS_W[0] if self.grade == 'heard' else None


def decibels(power, seconds):
    return 10 * math.log10(max(power, 1e-3) / seconds / 2500)


def steps_of(late_s):
    """The number of shifts from `BEFORE_S` ahead of the slot to a lateness."""
    return round((BEFORE_S + late_s) / STEP_S)


class Slot:
    """The audio of one slot, `BEFORE_S` ahead of it to `AFTER_S` after it began."""

    def __init__(self, audio, low_hz, high_hz):
        self.spectrum = Spectrum(audio, low_hz, high_hz)
        self.first, self.count = steps_of(-LATE_S), steps_of(LATE_S) - steps_of(-LATE_S)

    def evidence(self, call, columns=slice(None)):
        return evidence(self.spectrum, call, self.first, self.count, columns)

    def lead(self, call, row, column, rows=slice(None)):
        """By how much a callsign fits better than every other one, sent at any of the times in `rows`."""
        near = slice(max(0, column - 3), column + 4)
        own = self.evidence(call, near)[1][max(0, row - 2):row + 3].max()
        return float(own - max(self.evidence(other.call, near)[1][rows].max()
                               for other in STATIONS if other.call != call))

    def measure(self, call, row, column):
        """Settle on the strongest place beside (row, column): the frequency, lateness and power of each part."""
        spectrum, last = self.spectrum, len(self.spectrum.hz)
        rows = range(max(0, row - 2), min(self.count, row + 3))
        columns = slice(max(0, column - 10), min(last, column + 11))
        strong = [d for d in keying(call) if d[2] < terms(call)]
        found = sum(p for p, _ in grouped(spectrum, strong, self.first + rows[0], len(rows), columns).values())
        down, across = np.unravel_index(found.argmax(), found.shape)
        row, column = rows[0] + int(down), columns.start + int(across)
        at = self.first + row, 1, [column]
        ups = grouped(spectrum, gaps(call), *at)
        idle = max(1.0, sum(p.item() for p, _ in ups.values()) / len(ups) - 1.5 / math.sqrt(len(ups)))
        parts = {group: (p.item() / idle, s) for group, (p, s) in grouped(spectrum, keying(call), *at).items()}
        strong = [parts[group] for group in range(terms(call))]
        snr = decibels(sum(p - 1 for p, _ in strong), sum(s for _, s in strong))
        steps = []
        for dash in range(len(POWERS_W)):
            power = sum(parts[len(call) + 2 * dash + half][0] for half in range(2))
            if dash and (score(power, 2) < STEP or steps[-1] is None):
                steps.append(None)
            else:
                steps.append(decibels(power - 2, DASH_S))
        return float(spectrum.hz[column]), row * STEP_S - LATE_S, snr, tuple(steps)


def surplus(found, count, rows=slice(None), fit=None):
    """How far the best place in a map of evidence is above what so many places explain, and that place.

    A strong signal has many good places, and `fit` says which is its own."""
    def above(place):
        return score(float(part[place]), count) - math.log10(part.size)
    part = found[rows]
    best = np.unravel_index(part.argmax(), part.shape)
    if fit is not None and above(closest := np.unravel_index(fit[rows].argmax(), part.shape)) >= HEARD:
        best = closest
    return above(best), (rows.start or 0) + int(best[0]), int(best[1])


class Listener:
    """Takes the audio of one band as it comes, and gives each station's slot as it ends.

    `centre_hz` is the audio frequency the beacons should be at, and `checked` whether the clock is
    known to be right. What is learned of the clock carries over from band to band."""

    def __init__(self, band_m, *, centre_hz=TONE_HZ, width_hz=TUNING_HZ, checked=False):
        self.centre_hz, self.width_hz, self.checked = centre_hz, width_hz, checked
        self.late = deque(maxlen=7)
        self.past: dict[tuple[int, str], deque] = {}
        self._wrong = deque(maxlen=2)
        #: How late the stations come by this clock when it is off by more than `LATE_S`.
        self.clock_off_s: float | None = None
        self.tune(band_m)

    def tune(self, band_m):
        """Go on with another band. The audio so far belongs to the old one."""
        self.band_m = band_m
        self.audio, self.next = np.zeros(0, np.float32), None

    def forget(self):
        """The dial was moved by hand: what was added up no longer lines up."""
        self.past.clear()
        self.tune(self.band_m)

    def push(self, samples, now) -> list[Heard]:
        """`samples` at `RATE`, the last of which arrived at the Unix time `now`."""
        self.audio = np.concatenate((self.audio, np.asarray(samples, np.float32)))
        begun = now - len(self.audio) / RATE
        if self.next is None:
            self.next = math.ceil((begun - STEP_S) / SLOT_S) * SLOT_S
        found = []
        while self.next + AFTER_S <= now:
            found.append(self.slot(self.next, begun))
            self.next += SLOT_S
        keep = round((now - self.next + LOOK_BACK_S) * RATE)
        self.audio = self.audio[max(0, len(self.audio) - max(keep, 0)):]
        return found

    def flush(self, now) -> list[Heard]:
        """The last slot of a recording, if every dash of it is there."""
        if self.next is None or now - self.next < lasts(on_air(self.band_m, self.next).call):
            return []
        return self.push(np.zeros(round((self.next + AFTER_S - now) * RATE) + 1), self.next + AFTER_S + 1 / RATE)

    def cut(self, at, begun, before_s):
        """From `before_s` ahead of a time to `AFTER_S` after it, silent where there is no audio."""
        start = round((at - before_s - begun) * RATE)
        count = round((before_s + AFTER_S) * RATE)
        part = self.audio[max(0, start):max(0, start + count)]
        return np.concatenate((np.zeros(min(count, max(0, -start)), np.float32), part,
                               np.zeros(count, np.float32)))[:count]

    def expected(self):
        """The shifts at which a station should come, if the clock is known, by a server or by two stations that agree."""
        middle = float(np.median(self.late)) if self.late else 0.0
        if self.checked:
            low, high = CHECKED_S
        elif sum(abs(late - middle) < KNOWN_S for late in self.late) > 1:
            low, high = middle - KNOWN_S, middle + KNOWN_S
        else:
            return None
        return slice(max(0, round((LATE_S + low) / STEP_S)), max(1, round((LATE_S + high) / STEP_S)))

    def slot(self, at, begun) -> Heard:
        station = on_air(self.band_m, at)
        call, count = station.call, terms(station.call)
        slot = Slot(self.cut(at, begun, BEFORE_S), self.centre_hz - self.width_hz, self.centre_hz + self.width_hz)
        fresh, fit = (part.astype(np.float32) for part in slot.evidence(call))
        past = self.past.setdefault((self.band_m, call), deque(maxlen=ROUNDS - 1))
        while past and at - past[0][0] > SPAN_S:
            past.popleft()
        expected = self.expected()
        windows = [slice(0, None)] if expected is None else [expected, slice(0, None)]
        tries = [(1, fresh, rows, fit) for rows in windows]
        if past:
            total = fresh + sum(found for _, found in past)
            tries += [(1 + len(past), total, rows, None) for rows in windows]
        # A round by itself is preferred: it also tells the powers.
        ranked = [(*surplus(found, count * rounds, rows, fit), rounds) for rounds, found, rows, fit in tries]
        over, row, column, rounds = next((r for r in ranked if r[0] >= HEARD), max(ranked))
        blank = Heard(at, self.band_m, station)
        # Only what is too weak by itself is added up: a round of somebody else's signal would count in every sum.
        if max(r[0] for r in ranked if r[-1] == 1) < HEARD:
            past.append((at, fresh))
        if over < POSSIBLE:
            self.look_wide(at, begun)
            return blank
        timely = expected is not None and expected.start <= row < expected.stop
        # One round of a sum is too weak to tell callsigns apart.
        lead = BETTER if rounds > 1 else slot.lead(call, row, column, expected if timely else slice(None))
        if lead < min(NOT_IT, -float(fresh[row, column]) / 10):
            self.look_wide(at, begun)
            return blank
        hz, late, snr, steps = slot.measure(call, row, column)
        # At another time than the clock says, or by a clock nobody vouches for, only a callsign that can be read counts.
        # Nor does a signal that its own gaps outdo.
        sure = over >= HEARD and lead >= (BETTER if timely else READ) and (rounds > 1 or snr >= FAINTEST_DB)
        grade = 'heard' if sure else 'possible'
        if grade == 'heard':
            past.clear()
            self._wrong.clear()
            if lead >= READ:
                self.late.append(late)
        if rounds > 1:
            snr = decibels(float(total[row, column]) - count * rounds,
                           rounds * sum(e - s for s, e, g in keying(call) if g < count))
        if rounds > 1 or grade != 'heard':
            steps = (None,) * len(POWERS_W)
        return replace(blank, grade=grade, snr_db=snr, steps=steps, hz=hz, late_s=late, rounds=rounds,
                       read=lead >= READ)

    def look_wide(self, at, begun):
        """After a slot without its station: whether another one is there, or this one at quite another time."""
        if self.checked:
            return
        found = strongest(self.cut(at, begun, LOOK_BACK_S), self.centre_hz - self.width_hz,
                          self.centre_hz + self.width_hz)
        if found is None:
            return
        call, shift = found
        slots = STATIONS.index(on_air(self.band_m, at)) - [s.call for s in STATIONS].index(call)
        late = (slots * SLOT_S + shift + CYCLE_S / 2) % CYCLE_S - CYCLE_S / 2
        if abs(late) <= LATE_S:
            return
        agreed = [other for other in self._wrong if abs(other - late) < KNOWN_S]
        self._wrong.append(late)
        if agreed:
            self.clock_off_s = late


#: How far back `strongest` looks: a whole slot's shifts, whichever slot the clock says it is.
LOOK_BACK_S = SLOT_S - LATE_S + 1.0
#: What a signal has to be above the places searched before it can say that the clock is wrong.
CERTAIN = 6.0


def strongest(audio, low_hz, high_hz):
    """A beacon strong enough to be certain of, whichever and whenever: its callsign and how late it began, or None."""
    spectrum = Spectrum(audio, low_hz, high_hz)
    half = round(DASH_S / 2 / STEP_S)
    power = np.abs(spectrum.sums[half:] - spectrum.sums[:-half]) ** 2 / variance(DASH_S / 2)
    if power.max() < 25:
        return None
    columns = np.unique(np.clip(np.argsort(power.max(axis=0))[-8:, None] + np.arange(-1, 2), 0, len(spectrum.hz) - 1))
    first, count = round(1.0 / STEP_S), round(SLOT_S / STEP_S)
    ranked = []
    for station in STATIONS:
        found, fit = evidence(spectrum, station.call, first, count, columns)
        place = np.unravel_index(fit.argmax(), fit.shape)
        ranked.append((float(fit[place]), score(float(found[place]), terms(station.call)), station.call,
                       place[0] * STEP_S + LATE_S - SLOT_S))
    ranked.sort(reverse=True)
    (best, over, call, late), (second, *_) = ranked[:2]
    if over - math.log10(count * len(spectrum.hz) * len(STATIONS)) < CERTAIN or best - second < 2 * READ:
        return None
    return call, late


def begins(audio, band_m, low_hz, high_hz):
    """How long after a whole multiple of three minutes a recording begins, told by its stations, or None."""
    listener = Listener(band_m, centre_hz=(low_hz + high_hz) / 2, width_hz=(high_hz - low_hz) / 2)
    listener.audio = np.asarray(audio, np.float32)
    seen = []
    for at in range(0, math.ceil(len(audio) / RATE), SLOT_S):
        found = strongest(listener.cut(at, 0, LOOK_BACK_S), low_hz, high_hz)
        if found is None:
            continue
        call, shift = found
        index = [s.call for s in STATIONS].index(call) + list(BANDS).index(band_m)
        seen.append((index * SLOT_S - at - shift) % CYCLE_S)
        near = [one for one in seen if abs((one - seen[-1] + 90) % CYCLE_S - 90) < KNOWN_S]
        if len(near) > 1:
            return seen[-1]
    return seen[0] if len(seen) == 1 else None
