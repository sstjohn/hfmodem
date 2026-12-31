# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Directed observations for the globe. Times are UTC seconds."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time

from consolelib.operator import report_mode
from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.locator import GRID

DAY = 86400
LIMIT = 8000
CALL = re.compile(r'[A-Z0-9][A-Z0-9/-]{1,19}')
REPORT = re.compile(r'(?:\[\d+\]\s*)?([A-Z0-9/-]+)> (\d\d:\d\d:\d\d) / (BEACON|CQ) / (\d+)m / ([+-]?\d+)dB')
LINK = re.compile(r'(connect request|link up): ([A-Z0-9/-]+) calling ([A-Z0-9/-]+)(?:, .*)?')
MODES = {'VARAC': 'VARA', 'SAFECOM': 'PACTOR'}
VOICE = {'radev2': 'RADE V2', 'norav2': 'NORA V2', 'pacev1': 'PACE V1'}
BAD = (KeyError, TypeError, ValueError, AttributeError, OverflowError)


def stamp(value):
    return int(datetime.fromisoformat(value).timestamp()) if isinstance(value, str) else int(value)


def locator(value):
    value = str(value).strip().upper()
    return value if GRID.fullmatch(value) else ''


def event(at, sender, receiver, mode, band, kind, source, *, grid='', db=None, hz=None, chat=False, located=None):
    sender, receiver = sender.upper(), receiver.upper()
    if not CALL.fullmatch(sender) or receiver and not CALL.fullmatch(receiver) or sender == receiver:
        raise ValueError('missing or ambiguous station')
    mode = (mode or 'Unknown').upper()[:24]
    if hz and not band:
        band = next((m for lo, hi, m in AMATEUR_HF_BANDS if lo <= hz / 1e6 <= hi), None)
    return dict(at=stamp(at), sender=sender, receiver=receiver, mode=MODES.get(mode, mode),
                band=int(band) if band else None, kind=kind, source=source[:48], chat=chat,
                grid=locator(grid), located=(located or sender).upper(), hz=int(hz) if hz else None,
                db=db if isinstance(db, (float, int)) and math.isfinite(db) else None)


def keep(root, rows, now):
    root.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(root / 'globe.sqlite3')) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS evidence (at INTEGER, body TEXT UNIQUE)')
        db.execute('CREATE INDEX IF NOT EXISTS recent ON evidence(at)')
        db.executemany('INSERT OR IGNORE INTO evidence VALUES (?,?)',
                       ((r['at'], json.dumps(r, separators=(',', ':'))) for r in rows if now - DAY < r['at'] <= now))
        db.execute('DELETE FROM evidence WHERE at <= ? OR at > ?', (now - DAY, now))
        db.execute('DELETE FROM evidence WHERE rowid IN '
                   '(SELECT rowid FROM evidence ORDER BY at DESC, rowid DESC LIMIT -1 OFFSET ?)', (LIMIT,))


def spots(root, me, sightings):
    rows = []
    for s in sightings:
        if s.kind == 'spot':
            try:
                rows.append(event(s.at, me, s.peer, s.mode, s.band, 'report', 'PSKReporter',
                                  located=s.peer, grid=s.grid, db=s.snr_db, chat=True))
            except BAD:
                continue
    if rows:
        try:
            keep(root, rows, time.time())
        except sqlite3.Error:
            pass  # A full disk need not stop the next poll.


def read(path):
    try:
        with path.open(encoding='utf-8') as stream:
            data = json.load(stream)
            return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


class Journal:
    def __init__(self, path, me):
        self.me, self.offset = me, 0
        meta = read(path.with_name('provenance.json'))
        self.mode = meta.get('protocol') or 'VARA'
        self.band = meta.get('band_m')
        self.live = (meta.get('source') or {}).get('kind') == 'rig'
        self.voice = path.parts[-4:-2] == ('voice', 'sessions') and not (meta.get('test') or meta.get('simulation'))
        self.hz = meta.get('dial_hz')
        self.peer, self.until = '', 0
        self.links = {}

    def observe(self, r):
        if 'sender' in r and 'info' in r and 'to' in r:
            grid = re.match(r'\[([A-Za-z0-9]+)\]', r['info'])
            yield event(r['at'], r['sender'], self.me, r['mode'], None, 'packet', 'APRS',
                        grid=grid[1] if grid else '')
            return
        if 'kind' not in r and r.get('protocol') == 'ale':
            if m := re.match(r'(HEARD|CALLED|LINKED) ([A-Z0-9/-]+) CHANNEL (\d+(?:\.\d+)?)\b', r['text']):
                yield event(r['utc'], m[2], self.me, 'ALE', None, 'contact' if m[1] == 'LINKED' else 'heard',
                            'ALE receiver', hz=round(float(m[3])*1000))
            return
        kind = r['kind']
        if self.voice:
            if kind == 'retuned':
                self.hz = r['dial_hz']
            elif kind == 'heard' and (signal := (r.get('recognition') or {}).get('signal')) and not signal.get('tentative'):
                yield event(r['utc'], signal['text'], self.me, VOICE[signal['waveform']], None, 'voice', 'Our receiver',
                            hz=self.hz, grid=signal.get('grid'), db=signal.get('snr_db'))
            return
        if 'grade' in r:
            if self.live and r['grade'] == 'confirmed' and r['modem'] not in ('ours', 'tracker') and r.get('station'):
                target = r.get('role') == 'called' or not r.get('role') and kind == 'CONNECT'
                meta = r.get('monitor') or {}
                if kind == 'MESSAGE' and 'slot' in meta:
                    if (r.get('text') or '').startswith('CQ '):
                        kind = 'CQ'
                    elif r['protocol'] == 'WSPR':
                        kind = 'beacon'
                yield event(r['wall'], r['station'], '' if target else self.me, r['protocol'], None,
                            'called' if target else kind[:24], 'Monitor', hz=r.get('rf_hz'),
                            grid=meta.get('grid'), db=meta.get('snr_db'))
            return
        at = stamp(r.get('received_unix') or r.get('utc') or r.get('started_utc'))
        hz = r.get('dial_hz')
        if kind == 'band':
            self.band = r['band_m']
            self.links.clear()
        band = r.get('band_m') or (None if hz else self.band)
        mode = r.get('mode') or self.mode

        def chat(sender, receiver, what, source='CHAT', **fields):
            return event(at, sender, receiver, mode, band, what, source, hz=hz, chat=True, **fields)

        if kind == 'heard':
            label = r.get('frame_kind') or r.get('rf_source') or ('beacon' if r.get('beacon') else 'cq')
            yield chat(r['call'], self.me, 'CQ' if label == 'cq' else label[:24], grid=r.get('grid'), db=r.get('sn'))
        elif kind == 'broadcast_rx':
            yield chat(r['source'], self.me, 'broadcast')
        elif kind == 'link':
            self.peer = r['peer'] if r['event'] == 'connected' else ''
            self.until = 0
            if self.peer:
                self.mode = mode
        elif kind == 'contact' and not r.get('ended_utc'):
            self.peer = r['peer']
            a, b = (self.peer, self.me) if r.get('how') == 'incoming' else (self.me, self.peer)
            yield chat(a, b, 'contact', 'Our CHAT link')
        elif kind == 'inquiry' and r.get('kind_requested') == 'heard' and r['peer'] == self.peer:
            self.until = at + 180
        elif kind == 'tag' and self.peer:
            if r['text'] in ('<LHE>', '<LHJ>'):
                self.until = 0
            if match := re.fullmatch(r'<LOC:([A-Za-z0-9]+)>', r['text']):
                yield chat(self.peer, self.me, 'contact', 'CHAT locator', grid=match[1])
        elif kind == 'rx' and self.peer and at <= self.until:
            for line in r['text'].splitlines():
                if match := REPORT.fullmatch(line.strip()):
                    call, clock, what, metres, sn = match.groups()
                    seconds = time.strptime(clock, '%H:%M:%S')
                    when = at - (at - seconds.tm_hour * 3600 - seconds.tm_min * 60 - seconds.tm_sec) % DAY
                    yield event(when, call, self.peer, mode, metres, 'CQ' if what == 'CQ' else 'beacon',
                                'Peer heard list', db=int(sn), chat=True)
        elif kind == 'slot':
            slot = r.get('slot')
            text = r.get('text', '')
            if r.get('state') == 'quiet' or text.startswith(('closing', 'quiet;', 'connect request')):
                self.links.pop(slot, None)
            if r.get('qso') == 'stage' and (match := LINK.fullmatch(text)):
                stage, a, b = match.groups()
                self.links[slot] = a, b, at
                yield chat(a, b, 'call' if stage == 'connect request' else 'contact', 'Decoded ' + stage)
            elif slot in self.links:
                a, b, began = self.links[slot]
                if at - began <= 120:
                    if r.get('qso') == 'stage' and text == f'connect response to {a}':
                        yield chat(b, a, 'reply', 'Decoded response')
                    elif r.get('qso') == 'text' and r.get('station') in (a, b):
                        sender = r['station']
                        yield chat(sender, b if sender == a else a, 'contact', 'Decoded sender')

    def tail(self, path):
        with path.open('rb') as stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                self.offset += len(line)
                try:
                    yield from self.observe(json.loads(line))
                except BAD:
                    continue


def soundings(plan, me):
    for step in plan.get('steps', []):
        if step.get('do') != 'sound':
            continue
        for result in step.get('results', []):
            for direction in ('heard_us', 'we_heard'):
                for row in result.get(direction, []):
                    call = row['call']
                    sent = direction == 'heard_us'
                    source = row.get('source') or ('PSKReporter' if sent else 'Our receiver')
                    yield event(row['at'], me if sent else call, call if sent else me,
                                row.get('mode') or step['signal'], step['band_m'], 'report', source,
                                grid=row.get('grid'), located=call, db=row.get('snr_db'),
                                chat=step['signal'].endswith('-chat'))


def merge_display(rows):
    # The display often has a signal reading that the journal lacks.
    heard = {(r['sender'], r['mode'], r['at']): r for r in rows if r['source'] == 'CHAT'}
    kept = []
    for r in rows:
        if r['source'] == 'CHAT display':
            original = next((heard[key] for delta in (0, -1, 1)
                             if (key := (r['sender'], r['mode'], r['at'] + delta)) in heard), None)
            if original:
                if original['db'] is None:
                    original['db'] = r['db']
                original['grid'] = original['grid'] or r['grid']
                continue
        if r['kind'] == 'report':
            r['mode'] = report_mode(r['mode'])
        kept.append(r)
    return kept


class Globe:
    def __init__(self, book, captures):
        self.book, self.captures = book, Path(captures)
        self.root, self.me = book.root, book.station['call'].upper()
        self.lock = threading.Lock()
        self.journals, self.plans = {}, {}
        self.listed, self.refresh = {}, 0
        self.web = None

    def updates(self, since):
        state = self.web.state if self.web and self.web.chat else None
        if state:
            for row in state.get('heard', []):
                try:
                    yield event(row['at'], row['call'], self.me, row['mode'], row.get('band'),
                                'beacon' if row.get('beacon') else 'heard', 'CHAT display',
                                grid=row.get('grid'), db=row.get('snr'), hz=row.get('dial_hz'), chat=True)
                except BAD:
                    continue
        paths = (self.root / 'working').glob('*/sessions/*/events.jsonl')
        active = {}
        for path in (*paths, *self.captures.glob('monitor-*/events.jsonl'),
                     *self.captures.glob('hflink-*/events.jsonl'), *(self.root / 'logs').glob('aprs-heard*.jsonl')):
            try:
                stat = path.stat()
                if stat.st_mtime <= since:
                    continue
                key = path, stat.st_ino
                journal = self.journals.get(key)
                if journal is None or stat.st_size < journal.offset:
                    journal = Journal(path, self.me)
                if stat.st_size > journal.offset:
                    yield from journal.tail(path)
                active[key] = journal
            except (OSError, *BAD):
                continue
        self.journals = active
        versions = {}
        for path in (self.root / 'plans').glob('*-*.json'):
            try:
                stat = path.stat()
                if stat.st_mtime > since:
                    if stat.st_mtime_ns != self.plans.get(path):
                        yield from soundings(read(path), self.me)
                    versions[path] = stat.st_mtime_ns
            except (OSError, *BAD):
                continue
        self.plans = versions

    def places(self):
        found = {call: locator(grid) for call, (grid, _) in self.book.gateways({}).items()}
        for path in (self.root / 'working').glob('*/peers.json'):
            for peer in read(path).get('peers') or []:
                if isinstance(peer, dict) and (grid := locator(peer.get('grid'))):
                    found[str(peer.get('call')).upper()] = grid
        for call, peer in read(self.root / 'working' / 'vara-chat' / 'stations.json').items():
            if isinstance(peer, dict) and (grid := locator(peer.get('grid'))):
                found[call.upper()] = grid
        return found

    def snapshot(self, now=None):
        now = int(time.time() if now is None else now)
        with self.lock:
            try:
                keep(self.root, self.updates(now - DAY), now)
            except sqlite3.Error:
                self.journals.clear()
                self.plans.clear()
                raise
            with closing(sqlite3.connect(self.root / 'globe.sqlite3')) as db:
                rows = [json.loads(body) for body, in db.execute('SELECT body FROM evidence ORDER BY at DESC')]
            rows = merge_display(rows)
            if self.refresh <= now:
                self.listed, self.refresh = self.places(), now + 60
            calls = {row[key] for row in rows for key in ('sender', 'receiver')}
            places = {call: grid for call in calls if call and
                      (grid := self.listed.get(call) or self.listed.get(call.split('-')[0]))}
            return dict(station=self.book.station, events=rows, places=places)
