# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WSPRnet: who reports hearing our WSPR transmissions, and the stations we hear, told to it.

One question covers every band. It names our callsign and nothing else about us. The
site's spot page (https://www.wsprnet.org/olddb) can limit how many rows it sends but
not their times, so the newest are asked for and the rest are dropped here.

What we hear goes by the site's own way to upload a log of spots, a form with a file
of one line each (https://www.wsprnet.org/automate.txt, 2026-12-27). The site leaves out
a spot it already has, so one whose upload went unanswered may be offered again.
"""
from __future__ import annotations

from argparse import BooleanOptionalAction
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.client import HTTPException
import re
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from hfhost.waits import join
from hfmodem.core import software, timecheck

from .pskreporter import _CALL, _GRID, Reception, _band, strength

URL = 'https://www.wsprnet.org/olddb'
ROWS = 500
REPLY_LIMIT = 2 << 20
RETRY_S = 60
#: The longest one answer may take, however slowly it arrives.
ANSWER_S = 60
COLUMNS = ('Date', 'Call', 'Frequency', 'SNR', 'Drift', 'Grid', 'dBm', 'W', 'by', 'loc', 'km', 'mi', 'Mode',
           'Version')
_REPORTER = re.compile(r'[A-Z0-9][A-Z0-9/-]{1,15}\Z')


def _fetch(url, *, data=None, headers=(), answer_s=ANSWER_S, timeout=30):
    until, reply = time.monotonic() + answer_s, b''
    with urlopen(Request(url, data, {'User-Agent': 'hfmodem', **dict(headers)}), timeout=timeout) as answer:
        while piece := answer.read1(65536):
            reply += piece
            if len(reply) > REPLY_LIMIT:
                raise ValueError('its reply is too large')
            if time.monotonic() > until:
                raise TimeoutError('its reply took too long')
    return reply


class _Rows(HTMLParser):
    """The text of each table row's cells, headings and data alike."""

    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], False

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.rows.append([])
        self.cell = tag in ('td', 'th') or self.cell and tag != 'tr'
        if tag in ('td', 'th') and self.rows:
            self.rows[-1].append('')

    def handle_endtag(self, tag):
        self.cell = self.cell and tag not in ('td', 'th', 'tr')

    def handle_data(self, data):
        if self.cell and self.rows and self.rows[-1]:
            self.rows[-1][-1] += data


def read(page, call):
    """Each report of `call` on a WSPRnet spot page; ValueError if it is not one."""
    text = page.decode('utf-8', 'replace')
    parser = _Rows()
    parser.feed(text)
    rows = [tuple(cell.replace('\xa0', ' ').strip() for cell in row) for row in parser.rows]
    if COLUMNS not in rows:
        raise ValueError('its page is not in the form expected')
    spots = [row for row in rows[rows.index(COLUMNS) + 1:] if len(row) == len(COLUMNS)]
    if not spots and 'No posts found' not in text:
        raise ValueError('its page is not in the form expected')
    found = []
    for row in spots:
        spot = dict(zip(COLUMNS, row))
        try:
            at = datetime.strptime(spot['Date'], '%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc)
            band, snr = _band(round(float(spot['Frequency']) * 1e6)), strength(spot['SNR'])
        except (ValueError, OverflowError):
            raise ValueError('a report on its page could not be read') from None
        reporter = spot['by'].upper()
        if (spot['Call'].upper() == call and reporter != call and band is not None
                and spot['Mode'] == 'WSPR-2' and _REPORTER.match(reporter)):
            found.append(Reception(reporter, at, band, 'WSPR', spot['loc'], snr))
    return found


def heard_us(call, first, last, *, fetch=_fetch, sleep=time.sleep):
    """Who heard `call` in the slots that began from `first` to `last`, earliest first.

    A site that could not be reached is tried once more, after a minute. OSError or
    ValueError says why there is no answer.
    """
    url = f'{URL}?{urlencode(dict(mode="html", band="all", limit=ROWS, findcall=call, findreporter="", sort="date"))}'
    try:
        page = _asked(fetch, url)
    except HTTPError as refusal:
        if refusal.code < 500:
            raise
        page = None
    except OSError:
        page = None
    if page is None:
        sleep(RETRY_S)
        page = _asked(fetch, url)
    # Reports carry the minute their slot began.
    return sorted((r for r in read(page, call) if first - 60 < r.at.timestamp() < last + 60), key=lambda r: r.at)


def _asked(fetch, url, **how):
    try:
        return fetch(url, **how)
    except HTTPException as error:
        raise OSError(f'the answer was cut short ({type(error).__name__})') from error


UPLOAD_URL = 'https://wsprnet.org/meptspots.php'
#: The site keeps no more than this of a program's name and version.
VERSION_CHARS = 10
#: An upload ends at 1000 spots, or at 100 the site already has.
BATCH = 99
#: A busy site takes a second or two for each spot.
UPLOAD_S = 300
#: All that a slot gave is in hand this long after its first message.
GATHER_S = 5
RETRY_FIRST_S, RETRY_MOST_S = 300, 3600
WAITING = 2000
#: The site names no age it stops at. A day covers an outage.
OLDEST_S = 86400
#: A clock this far off is taken as wrong.
CLOCK_S = 2
_ADDED = re.compile(r'(\d+)\s+out\s+of\s+(\d+)\s+spot', re.I)
_BOUNDARY = 'hfmodem-wspr-spots'


@dataclass(frozen=True)
class Spot:
    """One WSPR message heard. `slot` is the Unix time its two minutes began."""
    call: str
    slot: int
    hz: float
    snr_db: float
    dt_s: float
    drift_hz: float
    power_dbm: int
    grid: str = ''

    @property
    def key(self):
        return self.slot, self.call, _band(self.hz)

    def line(self):
        """Date, time, sync, SNR, DT, MHz, callsign, locator, dBm, drift and 2 for WSPR-2. The
        sync figure is of another program's making and not kept by the site."""
        return (f'{datetime.fromtimestamp(self.slot, timezone.utc):%y%m%d %H%M}  0.00 {round(self.snr_db):3d} '
                f'{self.dt_s:5.2f} {self.hz / 1e6:12.7f} {self.call:<14} {self.grid:<6} {self.power_dbm:2d} '
                f'{round(self.drift_hz):2d}    2')


def spot(h):
    """What WSPRnet is told of a message heard, or None.

    It must be sure, in a slot timed by a clock that looks right, and from a callsign
    known in full: a hash counts once its callsign has been heard."""
    if (h.mode.upper() != 'WSPR' or h.dial_hz is None or not h.sure or not h.timed or h.power_dbm is None
            or not _CALL.fullmatch(h.call)):
        return None
    return Spot(h.call, round(h.slot), h.dial_hz + h.offset_hz, h.snr_db, h.dt_s, h.drift_hz or 0, h.power_dbm, h.grid)


class Refused(Exception):
    """The site read an upload and will not have it."""


def _form(call, grid, spots):
    fields = dict(version=f'hfm_{software.VERSION}'[:VERSION_CHARS], call=call, grid=grid[:6])
    parts = [f'--{_BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
             for name, value in fields.items()]
    lines = ''.join(f'{one.line()}\n' for one in sorted(spots, key=lambda s: (s.slot, s.hz)))
    parts.append(f'--{_BOUNDARY}\r\nContent-Disposition: form-data; name="allmept"; filename="spots.txt"\r\n'
                 f'Content-Type: text/plain\r\n\r\n{lines}\r\n--{_BOUNDARY}--\r\n')
    return ''.join(parts).encode('ascii')


def upload(call, grid, spots, *, fetch=_fetch):
    """How many of these spots the site added. OSError or ValueError is worth another try later."""
    try:
        reply = _asked(fetch, UPLOAD_URL, data=_form(call, grid, spots), answer_s=UPLOAD_S, timeout=UPLOAD_S,
                       headers={'Content-Type': f'multipart/form-data; boundary={_BOUNDARY}'})
    except HTTPError as error:
        if 400 <= error.code < 500 and error.code not in (408, 429):
            raise Refused(str(error)) from error
        raise
    text = reply.decode('utf-8', 'replace')
    if not (counts := _ADDED.findall(text)):
        said = ' '.join(re.sub(r'<[^>]*>', ' ', text).split())
        raise ValueError(f'it answered "{"".join(filter(str.isprintable, said))[:80]}"')
    return sum(int(added) for added, _ in counts)


class Reporter:
    """Sends what a slot gave in one upload, from a thread of its own.

    `clock` is the one the slots were timed by. It is checked with a time server before
    the first upload, and nothing timed by a wrong one is sent."""

    def __init__(self, call, grid, *, clock=time.time, say=print, send=upload, ask=timecheck.offset,
                 steady=time.monotonic, start=True):
        self.call, self.grid, self.clock, self.say = call, grid, clock, say
        self._send, self._ask, self._steady = send, ask, steady
        self._condition = threading.Condition()
        self._waiting, self._seen = OrderedDict(), {}
        self._next, self._retry_s, self._checked = None, 0, False
        self._closing = self._stop = False
        self._asked, self._told = 0, set()
        self.sent = self.added = self.lost = 0
        self._worker = threading.Thread(target=self._run, name='wsprnet', daemon=True)
        if start:
            self._worker.start()

    def offer(self, one):
        """Queue a spot, unless it is our own or was offered before."""
        with self._condition:
            if self._closing or one.call == self.call or one.key in self._seen:
                return False
            self._seen[one.key] = self._waiting[one.key] = one
            if len(self._waiting) > WAITING:
                self._waiting.popitem(last=False)
                self.lost += 1
            if self._next is None:
                self._next = self._steady() + GATHER_S
                self._condition.notify_all()
            return True

    def turn(self):
        """Send what waits, oldest first, until it is gone or an upload fails."""
        if not self._timed():
            return
        while True:
            with self._condition:
                self._forget_old()
                batch = dict(list(self._waiting.items())[:BATCH])
                if not batch or self._stop:
                    self._next = None
                    return
                self._asked = len(batch)
            added = None
            try:
                added = self._send(self.call, self.grid, list(batch.values()))
            except Refused as error:
                self._say('refused', f'WSPRnet refused {len(batch)} reports: {error}')
            except (OSError, ValueError) as error:
                with self._condition:
                    self._retry_s = min(max(2 * self._retry_s, RETRY_FIRST_S), RETRY_MOST_S)
                    self._next, self._asked = self._steady() + self._retry_s, 0
                self._say('away', f'WSPRnet did not take the reports ({error}); they are kept and tried again')
                return
            with self._condition:
                self._retry_s = self._asked = 0
                for key in batch:
                    self._waiting.pop(key, None)
                if added is None:
                    self.lost += len(batch)
                else:
                    self.sent += len(batch)
                    self.added += added

    def _forget_old(self):
        oldest = self.clock() - OLDEST_S
        for key in [key for key in self._waiting if key[0] < oldest]:
            del self._waiting[key]
            self.lost += 1
        self._seen = {key: one for key, one in self._seen.items() if key[0] >= oldest}

    def _timed(self):
        """Whether the clock may be believed; with no answer from the time server it is."""
        if self._checked:
            return True
        found = self._ask()
        off = time.time() + found[0] - self.clock() if found else 0
        self._checked = found is not None and abs(off) <= CLOCK_S
        if abs(off) <= CLOCK_S:
            return True
        with self._condition:
            self.lost += len(self._waiting)
            self._waiting.clear()
            self._next = None
        self._say('clock', f"WSPRnet: this computer's clock is {abs(off):.0f} s {'slow' if off > 0 else 'fast'}, "
                           'so nothing is reported until it is set')
        return False

    def _say(self, kind, line):
        if kind not in self._told:
            self._told.add(kind)
            self.say(line)

    def _run(self):
        while True:
            with self._condition:
                while not self._closing and (self._next is None or self._next > self._steady()):
                    self._condition.wait(None if self._next is None else self._next - self._steady())
                # After a failure the site may still be at work on the last upload.
                if self._closing and (not self._waiting or self._retry_s):
                    return
            self.turn()

    def close(self, *, timeout=10):
        """Send what waits, for at most `timeout` seconds, and say how it went."""
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        if self._worker.ident is not None:
            join(self._worker, time.monotonic() + timeout)
        with self._condition:
            self._stop = True
            unsent = self.lost + len(self._waiting) - self._asked
            return (f'WSPRnet: {self.sent} reports sent'
                    + (f', {self.added} added there' if self.added != self.sent else '')
                    + (f', {self._asked} not answered yet' if self._asked else '')
                    + (f', {unsent} not sent' if unsent else ''))


def wanted(cfg, choice=None):
    """Whether to report: the launch's own yes or no, else the station file's."""
    return (cfg is not None and cfg.wsprnet.report) if choice is None else choice


def reporter(cfg, choice=None, *, clock=time.time, say=print, make=None):
    """The reporter of this run, or None; why a wanted one is missing is said."""
    if not wanted(cfg, choice):
        return None
    call, grid = (cfg.station.mycall.upper(), cfg.station.grid) if cfg is not None else ('', '')
    if missing := ' and '.join(name for name, value in (('mycall', call), ('grid', grid)) if not value):
        say(f'WSPRnet off: it needs [station] {missing} in the station file')
        return None
    if cfg.audio.input.startswith('replay'):
        say('WSPRnet off: this station hears a recording')
        return None
    if not _CALL.fullmatch(call) or not _GRID.fullmatch(grid):
        say('WSPRnet off: it needs a plain callsign and a Maidenhead locator')
        return None
    say(f'WSPRnet on: publishing the WSPR stations heard, as {call} in {grid[:6]}')
    return (make or Reporter)(call, grid, clock=clock, say=say)


def add_choice(parser):
    parser.add_argument('--wsprnet', action=BooleanOptionalAction, default=None,
                        help='publish the WSPR stations heard on WSPRnet, under your callsign and locator, or not, '
                             'for this run (default: [wsprnet] report in the station file)')
