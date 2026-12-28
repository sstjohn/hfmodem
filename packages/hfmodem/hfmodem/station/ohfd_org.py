# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ohfd.org, the directory of OHFD listeners: that we listen, and each message heard.

The site takes one JSON object in each POST: a station's bands and equipment at
/api/v1/heartbeat, and one message at /api/v1/spot (read 2026-12-27). It shows a station
as online for 15 minutes after a heartbeat and has no way to sign off, so a station that
stops is left to age. A heartbeat replaces the one before it.
"""
from __future__ import annotations

from argparse import BooleanOptionalAction
from collections import deque
from dataclasses import dataclass, field
from http.client import HTTPException
import json
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hfhost.waits import join
from hfmodem.core.rig import RigError

from .pskreporter import _GRID, SOFTWARE, _band

URL = 'https://ohfd.org/api/v1/'
#: The audio frequency OHFD's usual dials are given for.
CENTRE_HZ = 2600
#: How far from a usual frequency the site's own stations still count as listening on it.
NEAR_HZ = 200
INTERVAL_S = 600
#: The site ignores a second heartbeat within 240 s, whatever is new in it.
CHANGE_S = 245
#: Listening counts once it has gone on this long with no gap longer than `GAP_S`.
STEADY_S, GAP_S = 30, 25
#: How often the dial is looked at.
LOOK_S = 30
#: A heartbeat held up longer than this may find us sending or on another dial.
STALE_S = 5
RETRY_FIRST_S, RETRY_MOST_S = 60, 600
WAITING = 256
#: The site refuses a message more than an hour old.
OLDEST_S = 3500
ONLINE_S = 900
TIMEOUT_S = 15
REPLY_LIMIT = 64 << 10
#: The callsigns the site takes, without an SSID.
_CALL = re.compile(r'(?=.{3,16}\Z)[A-Z0-9]{1,4}[0-9][A-Z0-9]{1,4}(?:/[A-Z0-9]{1,4})?\Z')


@dataclass(frozen=True)
class Spot:
    """One OHFD message heard. `at` is the Unix time it ended."""
    call: str
    ssid: int
    mode: str
    hz: int
    snr_db: float
    at: int
    grid: str = ''
    power_dbm: int | None = None
    schema: int = 0
    telemetry: dict = field(default_factory=dict)

    def __post_init__(self):
        if not _CALL.fullmatch(self.call):
            raise ValueError('not a callsign ohfd.org takes')
        if _band(self.hz) is None:
            raise ValueError('not in an amateur band')

    def body(self, call, grid):
        body = dict(tx_call=self.call, tx_ssid=self.ssid, tx_grid=self.grid or None, tx_pwr_dbm=self.power_dbm,
                    tier=self.mode, schema_id=self.schema, telemetry=self.telemetry or None, rx_call=call,
                    rx_grid=grid, freq_hz=self.hz, snr_db=round(self.snr_db, 1), ts_utc=self.at)
        return {name: value for name, value in body.items() if value is not None}


class Refused(Exception):
    """The site read what was sent and will not have it."""


def post(name, body):
    """The site's answer. Refused is final; OSError or ValueError is worth another try later."""
    request = Request(URL + name, json.dumps(body).encode(),
                      {'Content-Type': 'application/json', 'User-Agent': SOFTWARE})
    try:
        with urlopen(request, timeout=TIMEOUT_S) as reply:
            answer = json.loads(reply.read(REPLY_LIMIT))
    except HTTPError as error:
        if 400 <= error.code < 500 and error.code not in (408, 429):
            raise Refused(_reason(error)) from error
        raise
    except HTTPException as error:
        raise OSError(f'the answer was cut short ({type(error).__name__})') from error
    if not isinstance(answer, dict) or not answer.get('ok'):
        raise ValueError('its answer was not understood')
    return answer


def _reason(error):
    try:
        said = str(json.loads(error.read(REPLY_LIMIT))['error'])
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return str(error)
    return ''.join(filter(str.isprintable, said))[:120]


@dataclass(frozen=True)
class Station:
    call: str
    grid: str
    software: str = SOFTWARE
    rig: str = ''
    antenna: str = ''
    url: str = ''


class Reporter:
    """Posts from a thread of its own; `offer` and `listening` never wait for the network."""

    def __init__(self, station, dials, *, say=print, send=post, steady=time.monotonic, wall=time.time, start=True):
        self.station, self.dials, self.say = station, dials, say
        self._send, self._steady, self._wall = send, steady, wall
        self._condition = threading.Condition()
        self._waiting, self._presence = deque(), None
        self._since = self._last = None
        self._look = self._due = self._soonest = 0
        self._band, self._shown, self._sending = None, None, False
        self._hold, self._retry_s = 0, 0
        self._listed, self._closing, self._stop = True, False, False
        self._told = set()
        self.sent = self.lost = 0
        self._worker = threading.Thread(target=self._run, name='ohfd-org', daemon=True)
        if start:
            self._worker.start()

    def offer(self, spot):
        """Queue a message, unless it is our own."""
        with self._condition:
            if self._closing or self.station.call in (spot.call, *spot.call.split('/')):
                return False
            if len(self._waiting) == WAITING:
                self._waiting.popleft()
                self.lost += 1
            self._waiting.append(spot)
            self._condition.notify_all()
            return True

    def listening(self, dial, centre_hz=CENTRE_HZ):
        """Received audio is being read for OHFD around `centre_hz`. `dial` gives the dial, or
        None, and is asked only when a heartbeat may be due."""
        now = self._steady()
        with self._condition:
            if self._last is None or now - self._last > GAP_S:
                self._since = now
            self._last = now
            if now - self._since < STEADY_S or now < max(self._look, self._soonest) or not self._listed or self._closing:
                return
            self._look = now + LOOK_S
        try:
            hz = dial()
        except (RigError, OSError):
            return
        usual = None if hz is None else round(hz + centre_hz - CENTRE_HZ)
        if usual is None or not _band(usual) or not any(abs(usual - one) <= NEAR_HZ for one in self.dials):
            return
        with self._condition:
            if now >= self._due or _band(usual) != self._band:
                self._presence = usual, now
                self._condition.notify_all()

    def turn(self):
        """Send one thing that waits, if anything may be sent now. True if there may be more."""
        with self._condition:
            now, oldest = self._steady(), self._wall() - OLDEST_S
            while self._waiting and self._waiting[0].at < oldest:
                self._waiting.popleft()
                self.lost += 1
            (presence, at), self._presence = self._presence or (None, now), None
            if self._closing or now - at > STALE_S:
                presence = None
            if now < self._hold or self._stop or not (presence or self._waiting):
                return False
            spot = None if presence else self._waiting.popleft()
            self._sending = spot is not None
        try:
            if spot:
                self._send('spot', spot.body(self.station.call, self.station.grid))
            else:
                self._shown_as(presence, self._send('heartbeat', self._about(presence)))
        except Refused as error:
            what = 'a report' if spot else 'to list this station'
            self._say(what, f'ohfd.org refused {what}: {error}')
            with self._condition:
                self._sending = False
                if spot:
                    self.lost += 1
                else:
                    self._listed = False
            return True
        except (OSError, ValueError) as error:
            with self._condition:
                self._retry_s = min(max(2 * self._retry_s, RETRY_FIRST_S), RETRY_MOST_S)
                self._hold = self._steady() + self._retry_s
                if spot:
                    self._waiting.appendleft(spot)
                self._sending = False
            self._say('away', f'ohfd.org did not answer ({error}); reports are kept for up to an hour and tried again')
            return False
        with self._condition:
            self._retry_s, self._sending = 0, False
            self.sent += spot is not None
        return True

    def _about(self, dial_hz):
        return dict(callsign=self.station.call, grid=self.station.grid, bands=[f'{_band(dial_hz)}m'], dials_hz=[dial_hz],
                    software=self.station.software, rig=self.station.rig, antenna=self.station.antenna,
                    web_url=self.station.url)

    def _shown_as(self, dial_hz, answer):
        now = self._steady()
        with self._condition:
            if answer.get('throttled'):
                wait = answer.get('next_allowed_sec')
                self._due = self._soonest = now + 5 + (wait if type(wait) in (int, float) and 0 <= wait <= INTERVAL_S
                                                       else CHANGE_S)
                return
            self._due, self._soonest, self._band = now + INTERVAL_S, now + CHANGE_S, _band(dial_hz)
            self._shown = now

    def _say(self, kind, line):
        if kind not in self._told:
            self._told.add(kind)
            self.say(line)

    def _run(self):
        while True:
            if self.turn():
                continue
            with self._condition:
                # After a failure there is no time to wait for the site to come back.
                if self._closing and (not self._waiting or self._retry_s) or self._stop:
                    return
                if not self._presence and not self._waiting:
                    self._condition.wait()
                elif (left := self._hold - self._steady()) > 0:
                    self._condition.wait(left)

    def close(self, *, timeout=5):
        """Send the messages that wait, for at most `timeout` seconds, and say how it went."""
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if self._worker.ident is not None:
            join(self._worker, time.monotonic() + timeout)
        with self._condition:
            self._stop = True
            unsent = self.lost + len(self._waiting) + self._sending
            left = 0 if self._shown is None else self._shown + ONLINE_S - self._steady()
            return (f'ohfd.org: {self.sent} reports sent' + (f', {unsent} not sent' if unsent else '')
                    + (f'; this station is shown as online for {left / 60:.0f} min more' if left >= 60 else ''))


def reporter(cfg, dials, choice=None, *, say=print, make=None):
    """The reporter of this run, or None; why a wanted one is missing is said. `dials` are OHFD's usual ones."""
    if not ((cfg is not None and cfg.ohfd_org.report) if choice is None else choice):
        return None
    call, grid = (cfg.station.mycall.upper(), cfg.station.grid) if cfg is not None else ('', '')
    if missing := ' and '.join(name for name, value in (('mycall', call), ('grid', grid)) if not value):
        say(f'ohfd.org off: it needs [station] {missing} in the station file')
        return None
    if cfg.audio.input.startswith('replay'):
        say('ohfd.org off: this station hears a recording')
        return None
    if not _CALL.fullmatch(call) or not _GRID.fullmatch(grid):
        say('ohfd.org off: it needs a plain callsign and a Maidenhead locator')
        return None
    told = cfg.pskreporter
    station = Station(call, grid[:6], told.software.strip() or SOFTWARE, antenna=told.antenna.strip(), url=cfg.ohfd_org.url,
                      rig=cfg.rig.model.upper() if cfg.rig_source == '[rig] model' and cfg.rig.model != 'generic' else '')
    say(f'ohfd.org on: publishing that this station listens, and each OHFD message heard, as {call} in {station.grid} ('
        + ', '.join(filter(None, (station.software, station.rig, station.antenna, station.url))) + ')')
    return (make or Reporter)(station, dials, say=say)


def add_choice(parser):
    parser.add_argument('--ohfd-org', action=BooleanOptionalAction, default=None,
                        help='list this station as a listener on ohfd.org and publish the OHFD messages it hears, '
                             'under your callsign and locator, or not, for this run (default: [ohfd_org] report in '
                             'the station file)')
