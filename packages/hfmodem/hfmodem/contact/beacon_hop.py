# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Session-local beacon opportunities and evidence; no radio or network access."""
from collections import deque


LEAST_INTERVAL_MINUTES = 5
DEFAULT_DWELL_MINUTES = 15
HISTORY_S = 7 * 86400
USAGE = '/beacon hop [auto] BANDS [every MINUTES], bands named once'
#: A last number up to this, without `m`, is minutes: 15 is an interval, 15m a band.
LONGEST_BARE_MINUTES = 15
#: The HF amateur bands and 6 m, in metres.
BANDS = (160, 80, 60, 40, 30, 20, 17, 15, 12, 10, 6)


def band_number(word):
    """`80`, `80m` or `80M` as the band in metres; None for anything else."""
    digits = word[:-1] if word[-1:] in ('m', 'M') else word
    return int(digits) if digits.isdigit() else None


def split_words(words):
    """The words of a list spelled with commas, spaces or both."""
    return [w for word in words for w in word.replace(',', ' ').split()]


def band_list(words, bands, every=False):
    """`80 40`, `80,40` or `80m, 40 m` as numbers out of `bands`, and `all` where `every` allows it."""
    found, last = [], None
    for word in split_words(words):
        band = band_number(word)
        if band in bands:
            found.append(band)
        elif every and word.lower() == 'all':
            found.append('all')
        elif word.lower() != 'm' or last is None or not last.isdigit():
            raise ValueError(f"{word!r} is not {'`all` or ' if every else ''}one of {' '.join(map(str, bands))}")
        last = word
    if words and not found:
        raise ValueError('name at least one band')
    return found


def hop_words(words, usage, protocols=None):
    """`[auto] BANDS [PROTOCOL] [every N]` as (auto, bands, protocol, minutes).

    Bands are spelled `80`, `80m`, `80 m` or `80,40`, each named once. A last
    number of 15 or less, or one that is no band, is the minutes unless it has
    an `m`. A word that fits nowhere is named back to the operator."""
    words = split_words(words)
    auto, bands, protocol, minutes = False, [], None, None
    for at, word in enumerate(words):
        band, last = band_number(word), words[at - 1] if at else None
        if at == 0 and word.lower() == 'auto':
            auto = True
        elif word.lower() == 'every':
            interval = words[at + 1:]
            if len(interval) == 2 and interval[1].lower() in ('min', 'minutes'):
                interval = interval[:1]
            if len(interval) != 1 or band_number(interval[0]) is None:
                raise ValueError(f"didn't understand {word!r} in /beacon hop; use {usage}")
            minutes = band_number(interval[0])
            break
        elif protocols and protocol is None and word.lower() in protocols:
            protocol = protocols[word.lower()]
        elif band is not None and band not in bands:
            bands.append(band)
        elif word.lower() == 'm' and last is not None and band_number(last) is not None:
            pass
        else:
            raise ValueError(f"didn't understand {word!r} in /beacon hop; use {usage}")
    numbers = [w for w in words if w.lower() == 'm' or band_number(w) is not None]
    if (minutes is None and (auto or len(bands) > 1) and numbers and numbers[-1].isdigit()
            and (bands[-1] <= LONGEST_BARE_MINUTES or bands[-1] not in BANDS)):
        minutes = bands.pop()
    return auto, bands, protocol, minutes


class BeaconHop:
    def __init__(self, channels, clock, wall_clock):
        self.channels, self.clock, self.wall_clock = tuple(channels), clock, wall_clock
        self.last_tx = {}
        self.heard = deque(maxlen=8192)
        self.listening = {}
        self.last_observed = {}
        #: The least time between automatic beacons on a band, and the shortest dwell.
        self.min_minutes = DEFAULT_DWELL_MINUTES
        self._sample = None
        self.disable()

    @property
    def active(self):
        return bool(self.bands)

    def disable(self):
        # Readiness, evidence and actual transmissions survive mode changes.
        self.bands = ()
        self.auto = False
        self.pending = None
        self.paused = None
        self.due = None

    def configure(self, words):
        auto, bands, _, minutes = hop_words(words, USAGE)
        if minutes is None:
            minutes = max(DEFAULT_DWELL_MINUTES, self.min_minutes)
        bands = tuple(bands) or (self.channels if auto else ())
        if not bands:
            raise ValueError(f'name the bands: {USAGE}')
        if unknown := [b for b in bands if b not in self.channels]:
            raise ValueError(f'no calling channel on {unknown[0]} m')
        self.lower_minimum(minutes)
        self.bands, self.auto, self.minutes = bands, auto, minutes
        self.index = self.choices = 0
        self.pending = self.paused = None
        self.due = self.clock()

    def lower_minimum(self, minutes):
        """An interval the operator names is the session's minimum from then on, down to the floor."""
        if minutes < LEAST_INTERVAL_MINUTES:
            raise ValueError(f'beacons are at least {LEAST_INTERVAL_MINUTES} min apart')
        self.min_minutes = min(self.min_minutes, minutes)

    def cooldown(self, band):
        return max(0, self.last_tx.get(band, float('-inf')) + self.min_minutes * 60 - self.clock())

    def defer(self):
        self.pending = None
        self.due = self.clock() + self.minutes * 60

    def arrived(self, band):
        self.pending = band
        self.due = self.clock() + self.minutes * 60
        if band in self.bands:
            self.index = (self.bands.index(band) + 1) % len(self.bands)

    def observe(self, band, call, source):
        self.heard.append((self.wall_clock(), band, call, source))

    def sample(self, band, monitoring):
        now, utc = self.clock(), self.wall_clock()
        if monitoring:
            self.last_observed[band] = now
            if self._sample is not None:
                before, previous = self._sample
                if previous == band:
                    key = (int(utc // 3600), band)
                    # Do not credit suspended processes or gaps in polling as listening.
                    self.listening[key] = self.listening.get(key, 0) + min(1, max(0, now - before))
        self._sample = (now, band) if monitoring else None
        self.listening = {k: v for k, v in self.listening.items() if k[0] >= (utc - HISTORY_S) // 3600}

    def evidence(self, band):
        now = self.wall_clock()
        hour = int(now // 3600) % 24
        nearby = lambda h: (h - hour) % 24 in (0, 1, 23)
        calls = {call for at, b, call, _ in self.heard
                 if b == band and 0 <= now - at <= HISTORY_S and nearby(int(at // 3600) % 24)}
        seconds = sum(s for (h, b), s in self.listening.items() if b == band and nearby(h % 24))
        return len(calls), seconds

    def choose(self):
        """Consume at most one opportunity, never sweep bands on a busy refusal."""
        self.pending = None
        self.due = self.clock() + self.minutes * 60
        if not self.auto:
            band = self.bands[self.index]
            self.index = (self.index + 1) % len(self.bands)
            if self.cooldown(band):
                return None, f'{band} m skipped: last beacon less than {self.min_minutes} min ago'
            return band, 'next band in configured rotation'
        eligible = [b for b in self.bands if not self.cooldown(b)]
        excluded = ', '.join(f'{b} m ({self.min_minutes} min cooldown)' for b in self.bands if b not in eligible)
        if not eligible:
            return None, f'no eligible hop band; next opportunity in {self.minutes} min; excluded: {excluded}'
        self.choices += 1
        evidence = {b: self.evidence(b) for b in eligible}
        least = lambda b: (self.last_observed.get(b, float('-inf')), self.bands.index(b))
        if self.choices % 3 == 0 or not any(n for n, _ in evidence.values()):
            band = min(eligible, key=least)
            reason = 'exploration; least recently monitored eligible band'
        else:
            # Deduplicated activity per monitored minute, with a one-minute floor.
            band = max(eligible, key=lambda b: (evidence[b][0] / max(1, evidence[b][1] / 60),
                                               -self.last_observed.get(b, float('-inf'))))
            n, seconds = evidence[band]
            reason = (f'{n} unique stations heard near {int(self.wall_clock() // 3600) % 24:02d} UTC; '
                      f'{seconds / 60:.1f} monitored min in recent history')
        if excluded:
            reason += f'; excluded: {excluded}'
        return band, reason
