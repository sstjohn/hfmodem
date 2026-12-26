# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who reports hearing our WSPR transmissions to WSPRnet.

One question covers every band. It names our callsign and nothing else about us. The
site's spot page (https://www.wsprnet.org/olddb) can limit how many rows it sends but
not their times, so the newest are asked for and the rest are dropped here.
"""
from __future__ import annotations

from datetime import datetime, timezone
from html.parser import HTMLParser
from http.client import HTTPException
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .pskreporter import Reception, _band, strength

URL = 'https://www.wsprnet.org/olddb'
ROWS = 500
REPLY_LIMIT = 2 << 20
RETRY_S = 60
#: The longest one answer may take, however slowly it arrives.
ANSWER_S = 60
COLUMNS = ('Date', 'Call', 'Frequency', 'SNR', 'Drift', 'Grid', 'dBm', 'W', 'by', 'loc', 'km', 'mi', 'Mode',
           'Version')
_REPORTER = re.compile(r'[A-Z0-9][A-Z0-9/-]{1,15}\Z')


def _fetch(url):
    until, reply = time.monotonic() + ANSWER_S, b''
    with urlopen(Request(url, headers={'User-Agent': 'hfmodem'}), timeout=30) as answer:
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


def _asked(fetch, url):
    try:
        return fetch(url)
    except HTTPException as error:
        raise OSError(f'the answer was cut short ({type(error).__name__})') from error
