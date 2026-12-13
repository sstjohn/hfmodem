# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pure `hop auto` channel choice from per-channel evidence; no clock, I/O or threads."""
from bisect import bisect_right
from dataclasses import dataclass


WEIGHTS = {'answer': 8, 'inquiry': 4, 'spot': 2, 'heard': 1}
KINDS = frozenset({*WEIGHTS, 'beacon', 'listen', 'receivers'})
HALF_LIFE_S = 2 * 3600
DIURNAL_WEIGHT = 0.25
DIURNAL_DAYS = 7
DIURNAL_WINDOW_S = 3600
EXPLORE_S = 3600
RECEIVERS_S = 86400
LISTEN_UNIT_S = 300
#: Without spot receivers the other terms carry the whole 15 of weight.
NO_RECEIVERS_SCALE = sum(WEIGHTS.values()) / (sum(WEIGHTS.values()) - WEIGHTS['spot'])
DAY_S = 86400


@dataclass(frozen=True)
class Evidence:
    """One observation on a channel.

    `listen` spans start at `at` and last `seconds`; `receivers` means SpotWatch saw
    someone reporting this channel's mode on its band; `peer` names the station heard
    or the receiver that spotted us.
    """
    at: float
    channel: str
    kind: str
    peer: str = ''
    seconds: float = 0.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f'unknown hop evidence {self.kind!r}')


@dataclass(frozen=True)
class Rating:
    channel: str
    score: float | None
    reason: str


@dataclass(frozen=True)
class Choice:
    channel: str
    reason: str
    ratings: tuple[Rating, ...]


def spotted(sightings, channel):
    """SpotWatch sightings as evidence; `channel(mode, band)` names a channel, or None off the hop."""
    return [Evidence(s.at, name, s.kind, s.peer) for s in sightings
            if (name := channel(s.mode, s.band)) is not None]


def weight(age):
    if age < 0:
        return 0.0
    days = round(age / DAY_S)
    diurnal = 1 <= days <= DIURNAL_DAYS and abs(age - days * DAY_S) <= DIURNAL_WINDOW_S
    return 0.5 ** (age / HALF_LIFE_S) + DIURNAL_WEIGHT * diurnal


def choose(channels, evidence, now, visits, current=None):
    """Pick the next channel among `channels` (objects with `id` and `band`, in command order).

    `visits` maps channel id to when we last listened there; `current` is the channel we are on.
    """
    channels = tuple(channels)
    if not channels:
        raise ValueError('hop needs at least one channel')
    by_channel = {c.id: [] for c in channels}
    for event in sorted(evidence, key=lambda e: (e.at, e.channel, e.kind, e.peer, e.seconds)):
        if event.channel in by_channel and event.at <= now:
            by_channel[event.channel].append(event)
    band = {c.id: c.band for c in channels}.get(current)
    ratings, keys, explore = [], {}, []
    for index, channel in enumerate(channels):
        visit = visits.get(channel.id)
        score, terms = _score(by_channel[channel.id], now)
        ratings.append(Rating(channel.id, score, _describe(score, terms, visit, now)))
        keys[channel.id] = (float('-inf') if visit is None else visit, channel.band != band, index)
        if score is None or visit is None or now - visit >= EXPLORE_S:
            explore.append(channel.id)
    if explore:
        pick = min(explore, key=keys.get)
        first = visits.get(pick)
        why = ('never here' if first is None else f'here {_minutes(now - first)} ago'
               if now - first >= EXPLORE_S else 'unscored')
        tie = _tiebreak(pick, [c for c in explore if keys[c][0] == keys[pick][0]], keys, 1)
        return Choice(pick, f'explore: {why}{tie}', tuple(ratings))
    scores = {r.channel: r.score for r in ratings}
    pick = min(scores, key=lambda c: (-scores[c], *keys[c]))
    tie = _tiebreak(pick, [c for c in scores if scores[c] == scores[pick]], keys, 0)
    return Choice(pick, f'highest score{tie}', tuple(ratings))


def _score(events, now):
    spans = [e for e in events if e.kind == 'listen']
    if not spans:
        return None, {}
    starts = [e.at for e in spans]
    beacons = [e.at for e in events if e.kind == 'beacon']
    listened = sum(weight(now - min(now, e.at + e.seconds / 2)) * e.seconds for e in spans)
    sent = sum(weight(now - at) for at in beacons)
    counts = dict.fromkeys(WEIGHTS, 0.0)
    distinct = {}
    for e in events:
        if e.kind in ('answer', 'inquiry'):
            counts[e.kind] += weight(now - e.at)
        elif e.kind == 'heard':
            # One per station per listening span, one per receiver per beacon.
            key = e.kind, e.peer, bisect_right(starts, e.at)
            distinct[key] = max(distinct.get(key, 0.0), weight(now - e.at))
        elif e.kind == 'spot':
            key = e.kind, e.peer, bisect_right(beacons, e.at)
            distinct[key] = max(distinct.get(key, 0.0), weight(now - e.at))
    for (kind, *_), w in distinct.items():
        counts[kind] += w
    units = max(1.0, listened / LISTEN_UNIT_S)
    terms = {kind: counts[kind] / units for kind in ('answer', 'inquiry', 'heard')}
    receivers = any(e.kind == 'receivers' and now - e.at <= RECEIVERS_S for e in events)
    if receivers:
        terms['spot'] = counts['spot'] / max(1.0, sent)
    score = sum(WEIGHTS[kind] * rate for kind, rate in terms.items())
    return (score if receivers else score * NO_RECEIVERS_SCALE), terms


def _describe(score, terms, visit, now):
    where = 'never here' if visit is None else f'here {_minutes(now - visit)} ago'
    if score is None:
        return f'unscored; {where}'
    parts = [f'{kind} {rate:.2f}/{"beacon" if kind == "spot" else "5 min"}'
             for kind, rate in terms.items() if rate]
    if 'spot' not in terms:
        parts.append('no spot receivers')
    return f'{score:.2f}: {", ".join(parts) or "nothing heard"}; {where}'


def _tiebreak(pick, tied, keys, depth):
    names = ('least recently here', 'current band', 'first named')
    rest = [c for c in tied if c != pick]
    for position in range(depth, 3):
        if not rest:
            return ''
        if any(keys[c][position] != keys[pick][position] for c in rest):
            return f'; tie, {names[position]}'
        rest = [c for c in rest if keys[c][position] == keys[pick][position]]
    return ''


def _minutes(seconds):
    return f'{seconds / 60:.0f} min'
