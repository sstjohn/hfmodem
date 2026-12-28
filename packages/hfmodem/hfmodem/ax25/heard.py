# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A frame off the air for a person to read: who sent it, what it says, and its path."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

from . import aprs, aprs_log
from .frame import Frame, callsign, parse

_UNNUMBERED = {0x2F: 'asks to connect', 0x6F: 'asks to connect (extended)', 0x43: 'ends the connection',
               0x0F: 'is not connected', 0x63: 'agrees', 0x87: 'rejects a frame', 0xAF: 'exchanges settings',
               0xE3: 'sends a test'}
_SUPERVISORY = ('has everything up to', 'is busy, and has everything up to', 'asks for a repeat from',
                'asks for a repeat of')
_PROTOCOLS = {0xCC: 'IP', 0xCD: 'ARP', 0xCF: 'NET/ROM', 0xCA: 'Internet', 0x08: 'part of a longer frame'}


@dataclass(frozen=True)
class Heard:
    sender: str
    to: str
    #: The stations it was sent by way of, with a star after the last that repeated it.
    path: str
    frame: Frame
    report: aprs.Report | None

    def words(self, home=None) -> str:
        """Everything but the sender."""
        if self.report:
            said = aprs.words(self.report, home)
        else:
            said = f'to {self.to}: {contents(self.frame)}'
        return said + (f'  via {self.path}' if self.path else '')

    def keep(self, mode: str) -> bool:
        """Put an APRS report with the others this station has heard."""
        return self.report is not None and aprs_log.note(mode, self.sender, self.to, self.frame.info, self.path)

    def facts(self) -> dict:
        """The same, for an event record."""
        return dict(to=self.to, path=self.path, **({'aprs': self.report.facts()} if self.report else {}))


def path(frame: Frame) -> str:
    last = max((i for i, a in enumerate(frame.addresses[2:]) if a[6] >> 7), default=-1)
    return ', '.join(callsign(a) + ('*' if i == last else '') for i, a in enumerate(frame.addresses[2:]))


def contents(frame: Frame) -> str:
    """What the frame does, and any text it carries."""
    control, text = frame.control, aprs.readable(frame.info.decode('latin-1'))
    if control & 1 == 0:
        said = f'data {control >> 1 & 7}'
    elif control & 3 == 1:
        return f'{_SUPERVISORY[control >> 2 & 3]} {control >> 5}'
    elif control & 0xEF != 3:
        return _UNNUMBERED.get(control & 0xEF, f'control byte {control:#04x}')
    else:
        said = ''
    if frame.pid not in (0xF0, None):
        said = ' '.join(filter(None, (said, _PROTOCOLS.get(frame.pid, f'protocol {frame.pid:#04x}'))))
    return ': '.join(filter(None, (said, text)))


def read(raw: bytes) -> Heard:
    frame = parse(raw)
    return Heard(callsign(frame.addresses[1]), callsign(frame.addresses[0]), path(frame), frame,
                 aprs.of_frame(raw))


class Repeats:
    """Whether a frame is another copy of one just heard, sent on by a digipeater."""
    #: APRS 1.0.1 has a digipeater drop a copy within 30 seconds of the first.
    SECONDS = 30.0
    MOST = 256

    def __init__(self):
        self._seen = OrderedDict()

    def __call__(self, raw: bytes, at: float) -> bool:
        frame = parse(raw)
        if frame.control & 0xEF != 3:
            return False
        key = callsign(frame.addresses[0]), callsign(frame.addresses[1]), frame.pid, frame.info
        since = self._seen.get(key)
        again = since is not None and 0 <= at - since < self.SECONDS and len(frame.addresses) > 2
        if not again:
            self._seen[key] = at
            self._seen.move_to_end(key)
        while len(self._seen) > self.MOST:
            self._seen.popitem(last=False)
        return again
