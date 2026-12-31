# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Direct ALE observations and separately attributed, one-hop reports."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
import math
import re
import sqlite3
import time

WEEK = 7 * 86400
LIMIT = 4096
CALL = re.compile(r'[A-Z0-9]{1,9}')


@dataclass(frozen=True)
class Candidate:
    via: str
    quality: int
    age_s: int
    dial: int | None = None
    worked: bool | None = None


class History:
    def __init__(self, path, clock=time.time):
        self.path, self.clock = path, clock
        with self.open() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS heard(
                    peer TEXT, dial INTEGER, hour INTEGER, quality INTEGER, stamp INTEGER,
                    worked INTEGER, tried INTEGER, PRIMARY KEY(peer, dial, hour));
                CREATE TABLE IF NOT EXISTS hint(
                    via TEXT, peer TEXT, quality INTEGER, stamp INTEGER, PRIMARY KEY(via, peer));
            """)

    @contextmanager
    def open(self):
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            yield db

    def _trim(self, db, table, now):
        expiry = 'max(coalesce(stamp,0),coalesce(tried,0))' if table == 'heard' else 'stamp'
        db.execute(f'DELETE FROM {table} WHERE {expiry} < ?', (now - WEEK,))
        db.execute(f'DELETE FROM {table} WHERE rowid IN (SELECT rowid FROM {table} '
                   f'ORDER BY {expiry} DESC, rowid DESC LIMIT -1 OFFSET ?)', (LIMIT,))

    def note(self, peer, dial, lqa=None, *, worked=None):
        if not CALL.fullmatch(peer):
            return
        now = int(self.clock())
        quality = None
        if lqa:
            score = lqa['sinad'] - lqa['ber']
            if math.isfinite(score):
                quality = max(0, min(99, round(50 + score)))
        if quality is None and worked is None:
            return
        with self.open() as db:
            db.execute("""INSERT INTO heard VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(peer,dial,hour) DO UPDATE SET
                quality=coalesce(excluded.quality,quality), stamp=coalesce(excluded.stamp,stamp),
                worked=coalesce(excluded.worked,worked), tried=coalesce(excluded.tried,tried)""",
                       (peer, dial, now // 3600 % 24, quality, now if quality is not None else None,
                        worked, now if worked is not None else None))
            self._trim(db, 'heard', now)

    def recent(self):
        now = int(self.clock())
        with self.open() as db:
            return [Candidate(peer, quality, now - stamp, dial,
                              bool(worked) if tried and now - WEEK <= tried <= now else None)
                    for peer, dial, quality, stamp, worked, tried in db.execute(
                        'SELECT peer,dial,quality,stamp,worked,tried FROM heard '
                        'WHERE stamp BETWEEN ? AND ? ORDER BY stamp DESC,peer,dial', (now - WEEK, now))]

    def rank(self, peer, channels):
        now = int(self.clock())
        scores = {}
        with self.open() as db:
            for dial, hour, quality, stamp, worked, tried in db.execute(
                    'SELECT dial,hour,quality,stamp,worked,tried FROM heard WHERE peer=?', (peer,)):
                delta = abs(hour - now // 3600 % 24)
                score = 0
                if stamp is not None and 0 <= now - stamp <= WEEK:
                    score = (quality - 2 * min(delta, 24 - delta)) * 2 ** ((stamp - now) / 86400)
                if tried is not None and 0 <= now - tried <= WEEK:
                    score += (15 if worked else -10) * 2 ** ((tried - now) / 3600)
                if score:
                    scores[dial] = max(score, scores.get(dial, -math.inf))
        return sorted(channels, key=lambda dial: -scores.get(dial, 0))

    def report(self, omit, room):
        rows = []
        seen = set(omit)
        for item in self.recent():
            if item.via in seen:
                continue
            seen.add(item.via)
            row = f'{item.via}/{item.quality}/{item.age_s // 60}'
            if len(' '.join([*rows, row])) <= room:
                rows.append(row)
            if len(rows) == 3:
                break
        return ' '.join(rows) or '-'

    def hints(self, via, text):
        if not CALL.fullmatch(via) or len(text) > 90 or text == '-':
            return
        rows = {}
        now = int(self.clock())
        for token in text.split(' '):
            match = re.fullmatch(r'([A-Z0-9]{1,9})/([0-9]{1,2})/([0-9]{1,5})', token)
            if not match:
                return
            peer, q, age = match.groups()
            if peer in rows or peer == via or int(age) * 60 >= WEEK or len(rows) == 3:
                return
            rows[peer] = via, peer, int(q), now - int(age) * 60
        with self.open() as db:
            db.executemany('INSERT OR REPLACE INTO hint VALUES (?,?,?,?)', rows.values())
            self._trim(db, 'hint', now)

    def who_can_reach(self, peer):
        now = int(self.clock())
        with self.open() as db:
            return [Candidate(via, q, now - stamp) for via, q, stamp in db.execute(
                'SELECT via,quality,stamp FROM hint WHERE peer=? AND stamp BETWEEN ? AND ? '
                'ORDER BY quality DESC, stamp DESC, via', (peer, now - WEEK, now))]
