# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who heard us, from the Reverse Beacon Network's spot feed.

Skimmers around the world decode CW and RTTY and pass each spot on within
seconds, as one line of cluster text. The CW skimmers spot a call heard with CQ
or TEST beside it and sent more than once; a bare beacon is usually not spotted.

The network serves its feed to DX cluster nodes and asks end users to connect to
one of those. `connect` logs in to an AR-Cluster 6 node and asks it for skimmer
spots: https://arcluster.org/user-guide/. The node keeps that choice for the next
login, separately for each suffix, so the login has one of its own and what
the station's callsign keeps there stays as it is. The other two common
kinds of node pass on one report of each call and drop the rest, so they cannot
say who else heard it. `Feed` reads the lines, at most `LINES_AT_MOST` of them.
A connection waits until `RECONNECT_S` after the last one.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
import socket
import time

from .pskreporter import Reception, _band

RECONNECT_S = 60.0
LINES_AT_MOST = 200_000
#: How long the node has to answer, to ask for a callsign, and to confirm the filter.
ANSWER_S = 15.0

PROMPT = re.compile(rb'(?:call(?:sign)?|login)\b[^\n]*[:>?]\s*$', re.I)
#: Telnet option requests, which need no answer.
OPTIONS = re.compile(rb'\xff[\xfb-\xfe].', re.S)
#: The node reports its filter as this command. Ours is in a case of its own, to tell an echo of it from the report.
FILTER = 'Set DX Filter Skimmer'
REPORT = re.compile(rf'(?:Filter:\s*)?{FILTER}', re.I)
#: The longest line taken, far above any spot.
LINE_AT_MOST = 4096

_last = None
# DX de K1ABC-#:   14025.0  N0CALL         CW    24 dB  22 WPM  CQ      0512Z
SPOT = re.compile(r'DX de (?P<skimmer>[A-Z0-9/]+(?:-[A-Z0-9]+)?)(?:-#)?:\s*(?P<khz>\d+(?:\.\d+)?)\s+'
                  r'(?P<call>[A-Z0-9/]+)\s+(?P<mode>[A-Z][A-Z0-9]*)\s+(?P<snr>-?\d+) dB\s+'
                  r'(?:\d+ (?:WPM|BPS)\s+)?.*?(?P<hhmm>\d{4})Z\s*$')


def spot(line, now):
    """(the station heard, its `Reception`) from one feed line, or None for any other line.

    A line carries hours and minutes only; the date is the latest that is not in the future.
    """
    said = SPOT.match(line.strip())
    band = said and _band(float(said['khz']) * 1000)
    if not band:
        return None
    try:
        at = now.replace(hour=int(said['hhmm'][:2]), minute=int(said['hhmm'][2:]), second=0, microsecond=0)
    except ValueError:
        return None
    if at > now + timedelta(minutes=5):     # their clock may run a little ahead of ours
        at -= timedelta(days=1)
    return said['call'], Reception(said['skimmer'], at, band, said['mode'], snr_db=float(said['snr']))


def connect(call, stopped=lambda: False, *, node, suffix, dial=socket.create_connection, clock=time.monotonic,
            sleep=time.sleep):
    """The skimmer spots of `node`, a (host, port), until `stopped()`; an empty line passes each second without any."""
    global _last
    login = f'{call}-{suffix}'
    while _last is not None and clock() - _last < RECONNECT_S:
        if stopped():
            return
        sleep(min(1.0, RECONNECT_S))
    _last = clock()
    with dial(node, timeout=ANSWER_S) as link:
        link.settimeout(1.0)
        pending, began, said = b'', clock(), ''

        def read():
            nonlocal pending
            try:
                if not (data := link.recv(65536)):
                    raise ConnectionError(f'the node closed the connection{said and ": " + said}')
            except TimeoutError:
                data = b''
            pending = OPTIONS.sub(b'', pending + data)
            if len(pending) - pending.rfind(b'\n') > LINE_AT_MOST:
                raise ConnectionError('the node sent a line without an end')

        def lines():
            nonlocal pending
            *whole, pending = pending.split(b'\n')
            return [line.decode('ascii', 'ignore').strip() for line in whole]

        def send(text):
            link.sendall(f'{text}\r\n'.encode('ascii'))

        while not PROMPT.search(pending):
            if stopped():
                return
            if clock() - began > ANSWER_S:
                raise TimeoutError('the node did not ask for a callsign')
            read()
        pending = b''
        for text in (login, FILTER, 'SHOW DX FILTER'):
            send(text)
        taken, began = False, clock()
        while not taken:
            if stopped():
                return
            if clock() - began > ANSWER_S:
                raise TimeoutError(f'the node did not confirm the filter for {login}{said and ": " + said}')
            read()
            for line in lines():
                said = line or said
                taken = taken or line != FILTER and REPORT.fullmatch(' '.join(line.split())) is not None
        try:
            while not stopped():
                read()
                yield from lines() or ['']
        finally:
            try:
                send('BYE')
            except OSError:
                pass


class Feed:
    """Spots of one callsign. `connect(call)` logs in and returns the feed's lines."""

    def __init__(self, call, connect, *, clock=time.monotonic, wall=lambda: datetime.now(timezone.utc)):
        self.call, self._connect = call.upper(), connect
        self.clock, self.wall = clock, wall
        #: Bands some skimmer spotted anybody on, which is what makes our silence there mean something.
        self.listening = set()

    def receptions(self, until):
        """Everyone who spots us before `until`, a monotonic time."""
        found = []
        lines = self._connect(self.call)
        try:
            for count, line in enumerate(lines, 1):
                if (heard := spot(line, self.wall())) is not None:
                    call, reception = heard
                    self.listening.add((reception.mode, reception.band_m))
                    if call == self.call:
                        found.append(reception)
                if self.clock() >= until or count >= LINES_AT_MOST:
                    break
        finally:
            if hasattr(lines, 'close'):
                lines.close()
        return found
