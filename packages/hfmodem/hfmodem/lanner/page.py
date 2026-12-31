# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A `qso.Session` for browsers: the station console asks here, and this answers.

One connection to a loopback port carries one request, with the token that `live.json`
in the state directory names, and gets one answer. Text goes out only while the page
that started the over keeps saying so: each time it repeats the clock it read here last,
so a request that was held up on its way counts from when it was written.

The page numbers every character it holds and every version of its text. An over keeps the
newest version, and what was handed to the transmitter is past changing. Each answer names
that version and how much of it has gone out, which is what the page takes out of its text.
"""
from __future__ import annotations

from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
import hmac
import json
import math
import os
import re
import secrets
import socket
import threading
import time

from hfmodem.core import claim, morse
from hfmodem.lanner import cw, ita2
from hfmodem.lanner.qso import AUDIO_HZ, CALLSIGN, FS, MACROS, RST

#: How long an over goes on without its page.
HOLD_S = 5.0
#: How long an over goes on with nothing left to send and nothing typed.
IDLE_S = 60.0
KEPT = 20000
MAX_TEXT = 4000
MAX_REQUEST = 1 << 16
TICK_S = .05
WAIT_S = 2.0
#: Connections waiting to be answered. The oldest makes way for a new one.
WAITING = 32

SENSES = {'auto': None, 'normal': False, 'reverse': True}

#: All a page is told about the mode: what it can send, its settings and its usual exchanges.
RTTY = dict(
    mode='rtty', name='RTTY', words=['rtty', 'qso', '--page'],
    letters=''.join(sorted(ch for ch in map(chr, range(32, 127)) if not ita2.Encoder().feed(ch)[1])) + '\n',
    callsign=CALLSIGN.pattern, report=RST, buttons=[list(macro) for macro in MACROS],
    settings=[
        dict(name='baud', label='Speed', options=[[b, f'{b:g} baud'] for b in (45.45, 50, 75, 100)]),
        dict(name='shift', label='Shift', options=[[s, f'{s:g} Hz'] for s in (170, 200, 425, 450, 850)]),
        dict(name='sense', label='Read', options=[
            ['auto', 'normal or reverse, found by itself'], ['normal', 'normal'], ['reverse', 'reverse']]),
        dict(name='net', label='Transmit', options=[
            ['auto', 'follows receive, but not after our CQ'], ['on', 'follows receive'],
            ['off', 'stays on its tones']])])


CW = dict(
    mode='cw', name='CW', words=['cw', 'qso', '--page'], letters=morse.LETTERS,
    callsign=CALLSIGN.pattern, report=RST, buttons=[list(macro) for macro in cw.MACROS],
    settings=[
        dict(name='wpm', label='Speed', options=[[n, f'{n} WPM'] for n in range(10, 41)]),
        dict(name='tone', label='Tone, Hz', minimum=morse.TONES[0], maximum=morse.TONES[1]),
        RTTY['settings'][-1]])


class Refused(ValueError):
    pass


def callsign(text):
    call = text.strip().upper()
    if not re.fullmatch(r'(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,15}', call):
        raise Refused(f'{call or "that"} is not a call sign')
    return call


def after(ids, gone):
    """Where a text goes on: past the last of its characters that is among `gone`."""
    return max((at for at, i in enumerate(ids, 1) if i in gone), default=0)


def announcement():
    return claim.state_dir() / 'live.json'


class Page:
    def __init__(self, session):
        self.session = session
        self.log = secrets.token_hex(6)
        self.records, self.n = deque(maxlen=KEPT), 0
        self.over = None
        #: Every press of Start seen: a copy of its request that comes later starts nothing.
        self._pressed = set()
        self.stops = 0
        self.left = False
        self._heard = self._typed = 0
        #: The newest version of the over's text, as numbers, and all of the over in the order it goes out.
        self._version, self._ids, self._order = 0, [], []
        #: What was typed in front of letters that had gone out, which a page was told is not sent.
        self._passed = set()
        self._idle_since = None
        self._idled = False
        self._turn = threading.RLock()
        self._keeping = threading.Lock()
        session.lapse = self._lapsed

    # -- what the session says ---------------------------------------------------

    def _keep(self, **record):
        with self._keeping:
            self.n += 1
            self.records.append(dict(record, n=self.n, utc=datetime.now(timezone.utc).isoformat(timespec='seconds')))

    def tick(self):
        session = self.session
        with self._turn:
            ended = self.over is not None and session.state == 'rx'
            while session.pieces:
                kind, text, dim = session.pieces.popleft()
                self._keep(kind=kind, text=text, dim=bool(dim))
            if ended:
                why = f'nothing was typed for {IDLE_S:g} s' if self._idled and session.ended == 'turned over' else session.ended
                self._keep(kind='ended', over=self.over, why=why, **self._gone(),
                           unsent=''.join(ch for _, ch in self._order[session.sent:]))
                session.clear()
                self.over = None
            self._idle()

    def _gone(self):
        sent = {i for i, _ in self._order[:self.session.sent]}
        at = after(self._ids, sent | self._passed)
        self._passed.update(set(self._ids[:at]) - sent)
        return dict(version=self._version, sent=at, passed=[i for i in self._ids[:at] if i in self._passed])

    def _idle(self):
        """End an over that has had nothing to send for `IDLE_S`."""
        session = self.session
        if session.state != 'tx' or session.typeahead:
            self._idle_since = None
        elif self._idle_since is None:
            self._idle_since = time.monotonic()
        elif time.monotonic() - self._idle_since >= IDLE_S:
            self._idled = session.end_over()
            self._idle_since = None

    def _lapsed(self):
        if self.over is not None and time.monotonic() - self._heard > HOLD_S:
            return f'the page that started this over was not heard from for {HOLD_S:g} s'

    def state(self):
        s = self.session
        with s._lock:
            qso = s.log.current
            if s.mode == 'cw':
                details = dict(paused=s.paused, read_wpm=s.stream.wpm, drive=s.drive, squelch=s.squelch,
                               settings=dict(wpm=s.wpm, tone=s.tx_centre, net=s.net))
            else:
                details = dict(shift=s.rate.shift, reverse=s.stream.reverse, settings=dict(
                    baud=s.rate.baud, shift=s.rate.shift, net=s.net,
                    sense='auto' if s.stream.automatic else 'reverse' if s.stream.reverse else 'normal'))
            return dict(
                mode=s.mode, **details, state=s.state, unconfirmed=s.ptt_unconfirmed, alarm=s.alarm_text, warnings=list(s.warnings),
                recording=s.recording_trouble, stops=self.stops,
                over=None if self.over is None else dict(
                    id=self.over, **self._gone(), left=len(s.typeahead),
                    seconds=round(time.monotonic() - s._over_since),
                    idle_left=None if (since := self._idle_since) is None else math.ceil(
                        max(0, IDLE_S - (time.monotonic() - since)))),
                dial_hz=s.dial_hz, mark_hz=s.mark_rf_hz, centre_hz=round(s.rx_centre, 1),
                next_hz=round(s.next_centre if s.state == 'rx' else s.tx_centre, 1), follows=s.net_follows,
                mycall=s.mycall, contest=s.log.contest, serial=s.log.serial, log=str(s.log.path),
                identified=None if s.id_at is None else round((s.audio.samples - s.id_at) / FS),
                qso=qso and dict(id=s.contact, call=qso.call, started=qso.started.isoformat(timespec='seconds')))

    # -- what a page asks ----------------------------------------------------------

    def answer(self, said):
        """What a request comes to. One that cannot be done raises `ValueError` with the reason."""
        do = {'look': self._look, 'start': self._start, 'say': self._say, 'stop': self.stop, 'tune': self._tune,
              'set': self._set, 'call': self._call, 'fill': self._fill, 'log': self._log, 'leave': self._leave,
              }.get(said.pop('do', None))
        if do is None:
            raise Refused('unknown request')
        try:
            return do(**said) or {}
        except (TypeError, KeyError, OverflowError) as error:
            raise Refused(f'not understood: {error}') from None

    def _look(self, log=None, after=0):
        with self._keeping:
            fresh = self._since(int(after) if log == self.log else 0)
        said = []
        for r in fresh:
            last = said[-1] if said else None
            # Text comes a few characters at a time. What arrives together is given as one.
            if last and r['kind'] == last['kind'] in ('rx', 'tx') and r['dim'] == last['dim'] and (
                    r['utc'][:18] == last['utc'][:18]):
                last.update(text=last['text'] + r['text'], n=r['n'])
            else:
                said.append(dict(r))
        return dict(log=self.log, clock=time.monotonic(), records=said, state=self.state())

    def _since(self, n):
        fresh = []
        for record in reversed(self.records):
            if record['n'] <= n:
                break
            fresh.append(record)
        return reversed(fresh)

    def _text(self, text):
        if not isinstance(text, str) or len(text) > MAX_TEXT:
            raise Refused(f'expected at most {MAX_TEXT} characters')
        if bad := self.session.unsupported(text.upper()):
            raise Refused(f'{self.session.mode.upper()} has no {" ".join(dict.fromkeys(bad))}')
        return text.upper()

    @staticmethod
    def _fresh(clock):
        now = time.monotonic()
        if type(clock) not in (int, float) or not now - HOLD_S <= clock <= now:
            raise Refused('it arrived too late')
        return clock

    def _start(self, over, text, stops, clock):
        """Key an over that holds `text`, for the page that made up the name `over`."""
        with self._turn:
            text = self._text(text)
            heard = self._fresh(clock)
            if not isinstance(over, str) or not re.fullmatch(r'\w{8,64}', over, re.ASCII):
                raise Refused('expected a name for the over')
            if over == self.over:
                return
            if over in self._pressed:
                raise Refused('that press of Start was already answered')
            self._pressed.add(over)
            if self.over is not None:
                raise Refused('an over is already running')
            if stops != self.stops:
                raise Refused('it was asked before the last Stop')
            session = self.session
            # Nobody sees the new text with the last over's count of what has gone out.
            with session._lock:
                session.clear()
                session.typeahead[:] = text
                self._heard, self.over = heard, over
                self._version, self._ids, self._order = 0, list(range(len(text))), list(enumerate(text))
                self._passed = set()
                self._typed, self._idle_since, self._idled = 0, None, False
                why = session.key()
                if self.stops != stops:
                    # The Stop came while the key was going down, and may have found nothing to stop.
                    session.abort()
                    why = why or 'Stop was pressed'
                if why is not None:
                    session.clear()
                    self.over = None
                    raise Refused(why)

    def _say(self, over, version, text, ids, clock, typed=0, end=False):
        """All the text the page holds, from the page that has the over, which this keeps up."""
        with self._turn:
            if over != self.over:
                raise Refused('that over has ended')
            self._heard = max(self._heard, self._fresh(clock))
            text = self._text(text)
            if not len(text) == len(ids) == len(set(ids)):
                raise Refused('expected a number for each character')
            # A Stop is before or after all of it, never between.
            with self.session._lock:
                if version > self._version:
                    handed = self._order[:self.session.pulled]
                    at = after(ids, self._passed.union(i for i, _ in handed))
                    if not self.session.retype(text[at:]):
                        return
                    self._version, self._ids = version, ids
                    self._order = handed + list(zip(ids[at:], text[at:]))
                if typed > self._typed:
                    self._typed, self._idle_since = typed, None
                if end and version == self._version:
                    self.session.end_over()

    def stop(self):
        """Off the air at once, waiting for nothing; then whether that is certain."""
        self.stops += 1
        self.session.abort()
        settled = self._turn.acquire(timeout=1)
        if settled:
            self._turn.release()
        off = settled and self.session.state == 'rx' and not self.session.ptt_unconfirmed
        return dict(done=off, stops=self.stops,
                    detail='the transmitter is off' if off else
                    self.session.alarm_text or 'the transmitter is not confirmed off')

    def _tune(self, hz, snap=False):
        if self.session.mode == 'cw':
            if not morse.TONES[0] <= float(hz) <= morse.TONES[1]:
                raise Refused('Choose a receive tone between 301 and 2499 Hz')
            return self.session.tune(float(hz), snap=bool(snap))
        low, high = AUDIO_HZ
        hz, half = float(hz), self.session.rate.shift / 2
        if not low + half <= hz <= high - half:
            raise Refused(f'both tones have to be between {low} and {high} Hz')
        self.session.tune(hz, snap=bool(snap))

    def _set(self, name, value):
        session = self.session
        mode = CW if session.mode == 'cw' else RTTY
        if mode is CW:
            if name == 'tone' and type(value) is int:
                return session.set_tone(value)
            if name == 'wpm' and type(value) is int:
                return session.set_speed(value)
            if name == 'drive' and value in (-1, 1):
                return session.adjust_drive(value)
            if name == 'squelch' and value in (-1, 1):
                return session.adjust_squelch(value * .05)
        setting = next((s for s in mode['settings'] if s['name'] == name), None)
        if setting is None or value not in [option for option, _ in setting.get('options', ())]:
            raise Refused('there is no such setting')
        if name == 'net':
            session.set_net(value)
        elif name == 'sense':
            session.set_polarity(SENSES[value])
        else:
            session.set_rate(session.rate._replace(**{name: float(value)}))

    def _call(self, call):
        if not call.strip():
            return self.session.drop_call()
        self.session.set_call(callsign(call))

    def _fill(self, text):
        for name, have, why in (('{CALL}', self.session.log.current, "fill in the other station's call first"),
                                ('{MYCALL}', self.session.mycall, 'the station file has no call sign'),
                                ('{GRID}', self.session.grid, 'the station file has no grid')):
            if name in text and not have:
                raise Refused(why)
        return dict(text=self._text(self.session.fill(text)))

    def _log(self, qso, call, started, freq_hz, sent, received, srx=''):
        """Log the contact `qso`, which is still the one in progress."""
        session = self.session
        call, began = callsign(call), datetime.fromisoformat(started)
        began = began.replace(tzinfo=timezone.utc) if began.tzinfo is None else began.astimezone(timezone.utc)
        if not all(isinstance(v, str) and re.fullmatch(r'[A-Za-z0-9+ -]{0,20}', v) for v in (sent, received, srx)):
            raise Refused('a report is a few letters or figures')
        if not math.isfinite(freq_hz) or not 0 < freq_hz < 1e9:
            raise Refused('there is no frequency to log')
        with session._lock:
            if session.contact is None or qso != session.contact:
                raise Refused('the contact in progress has changed')
            session.commit(call=call, started=began, freq_hz=round(freq_hz), rst_sent=sent, rst_rcvd=received, srx=srx)

    def _leave(self):
        self.left = True


class Port:
    """The loopback side: a request that brings the token is answered on a thread of its own,
    so nothing one connection does or fails to do holds up a Stop on the next."""

    def __init__(self, answer):
        self.answer, self.token = answer, secrets.token_urlsafe(24)
        self._open, self._lock = deque(), threading.Lock()
        self._listener = socket.create_server(('127.0.0.1', 0))
        threading.Thread(target=self._accept, name='live-port', daemon=True).start()
        path = announcement()
        path.parent.mkdir(parents=True, exist_ok=True)
        draft = path.with_name(f'{path.name}.{os.getpid()}')
        with open(os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', encoding='utf-8') as stream:
            json.dump(dict(port=self._listener.getsockname()[1], token=self.token, pid=os.getpid()), stream)
        os.replace(draft, path)

    def _accept(self):
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return
            with self._lock:
                self._open.append(connection)
                oldest = self._open.popleft() if len(self._open) > WAITING else None
            if oldest is not None:
                with suppress(OSError):
                    oldest.shutdown(socket.SHUT_RDWR)
            threading.Thread(target=self._serve, args=(connection,), name='live-request', daemon=True).start()

    def _serve(self, connection):
        try:
            with connection:
                connection.settimeout(WAIT_S)
                with connection.makefile('rb') as stream:
                    said = json.loads(stream.readline(MAX_REQUEST))
                if not hmac.compare_digest(str(said.pop('token', '')).encode(), self.token.encode()):
                    return
                try:
                    answer = self.answer(said)
                except ValueError as error:
                    answer = dict(refused=str(error))
                connection.sendall(json.dumps(answer).encode() + b'\n')
        except (OSError, ValueError, AttributeError):
            pass
        finally:
            with self._lock:
                if connection in self._open:
                    self._open.remove(connection)

    def close(self):
        self._listener.close()
        with suppress(OSError, ValueError):
            if json.loads(announcement().read_text(encoding='utf-8'))['token'] == self.token:
                announcement().unlink()


def run(session):
    """Serve the session until a page closes it or the console that owns it goes."""
    page = Page(session)
    session.start()
    session.on_screen = True
    port = None
    try:
        port = Port(page.answer)
        session.say(f'{session.mode}: open on the Chat page of the station console, under Live text')
        while not page.left:
            if session._owner is not None and session._owner.gone():
                session.abort()
                session.note('the console that owns this session is gone')
                return 1
            page.tick()
            time.sleep(TICK_S)
        session.abort()
        return 0
    except BaseException as exc:
        session.halt(f'the page failed ({type(exc).__name__}: {exc})')
        raise
    finally:
        session.on_screen = False
        if port is not None:
            port.close()
