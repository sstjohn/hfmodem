# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Contention for a free channel and the two stations' dial change."""
from dataclasses import dataclass
from math import inf

from . import frames as f


class Channel:
    def __init__(self, rng):
        self.rng = rng
        self.until = 0.
        self.clear = None
        self.window = 4

    def busy(self, end, seconds=0.):
        if self.clear is not None:
            self.window = min(16, 2 * self.window)
        self.clear = None
        self.until = max(self.until, end + seconds)

    def reserve(self, end, narrow, frame=None, *, short=False, request=False):
        kind = frame.kind if frame else None
        if short or kind == f.ACK:
            wait = 2.5 if narrow else 1.5
        elif kind == f.CONNECT:
            wait = 4. if narrow else 2.5
        elif kind in (f.DATA, f.PARTS) or kind == f.DATAGRAM and frame.flags & 4:
            wait = 3.5 if narrow else 2.
        elif kind in (None, f.QSY, f.ANSWER):
            wait = 3. if narrow else 2.
        else:
            wait = 1.5 if request else 0.
        self.busy(end, wait)

    def ready(self, now):
        if now < self.until:
            return False
        if self.clear is None:
            self.clear = now + .25 * (1 + self.rng.randrange(self.window))
        if now < self.clear:
            return False
        self.clear, self.window = None, 4
        return True


def valid(freq):
    return type(freq) is int and (1800000 <= freq <= 54000000 or 70000000 <= freq <= 71000000)


@dataclass
class Change:
    qid: int
    freq: int
    narrow: bool
    fallback: int
    old: tuple
    asking: bool
    reason: str = ''
    stage: str = 'request'
    due: float = 0.
    until: float = inf
    sends: int = 0
    tuned: bool = False

    def __post_init__(self):
        if (not valid(self.freq) or type(self.qid) is not int or self.qid < 1
                or type(self.fallback) is not int or not 6 <= self.fallback <= 60
                or type(self.narrow) is not bool):
            raise ValueError('bad frequency change')
        if not self.asking:
            self.stage = 'accept'

    def body(self, stage):
        data = dict(qid=self.qid, freq_hz=self.freq)
        if stage == 'request':
            data.update(fallback_sec=self.fallback, narrow=self.narrow)
        else:
            data.update(ok=stage != 'reject', stage=stage)
        if self.reason and stage in ('request', 'reject'):
            data['reason'] = self.reason
        return data

    def tune(self, now):
        self.tuned = True
        self.until = now + self.fallback
        self.stage = 'confirm' if self.asking else 'listen'
        self.sends = 0
        self.due = now + .4 if self.asking else inf

    def sent(self, gear, end):
        self.sends += 1
        if self.stage == 'request':
            delay, limit = (14, 42) if gear == 'G0' else (9, 30) if gear == 'N1' else (4, 12)
            self.until = min(self.until, end + limit)
            self.due = end + delay if self.sends < 3 else inf
        elif self.stage == 'confirm':
            interval = .45 if self.asking else .3
            self.due = end + interval * self.fallback if self.sends < (2 if self.asking else 3) else inf
