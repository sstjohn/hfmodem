# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Saved channel plans; selection is independent of modem activation."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile


@dataclass(frozen=True)
class Channel:
    id: str
    protocol: str
    band: int
    dial_hz: int
    calling_hz: int | None
    profile: str
    slots: tuple[tuple[int, int], ...] = ()
    options: tuple[tuple[str, str], ...] = ()
    revision: int = 1

    def __post_init__(self):
        from ..core.band import AMATEUR_HF_BANDS
        if not self.id or self.protocol not in ('vara', 'pactor', 'ardop') or self.revision < 1:
            raise ValueError('invalid channel identity, protocol or revision')
        if self.profile not in {'vara': ('varac',), 'pactor': ('safecomlink',),
                                'ardop': ('hfmodem-chat/1',)}[self.protocol]:
            raise ValueError('profile does not belong to channel protocol')
        if len(dict(self.slots)) != len(self.slots) or len(dict(self.options)) != len(self.options):
            raise ValueError('duplicate slot or link option')
        for dial in (self.dial_hz, self.calling_hz, *(hz for _, hz in self.slots)):
            if dial is not None and (type(dial) is not int or not any(
                    b == self.band and low * 1e6 <= dial and dial + 3000 <= high * 1e6
                    for low, high, b in (*AMATEUR_HF_BANDS, (50.0, 54.0, 6)))):
                raise ValueError('channel must fit a 3 kHz USB passband inside its band')
        if self.protocol == 'vara':
            from .varac import DEFAULT_CODEC, CALLING_HZ
            expected = tuple((n, CALLING_HZ[self.band] + DEFAULT_CODEC.offset_hz(n))
                             for n in DEFAULT_CODEC.slots)
            if self.slots and (self.calling_hz != CALLING_HZ[self.band] or self.slots != expected):
                raise ValueError('VARA slots must retain the VarAC calling plan')

    def slot_for(self, dial):
        if dial == self.calling_hz or not self.slots and dial == self.dial_hz:
            return None
        for slot, hz in self.slots:
            if hz == dial:
                return slot
        raise ValueError('destination is not in the active saved channel plan')

    def is_calling(self, dial):
        return self.calling_hz is not None and dial == self.calling_hz


def vara_channel(band=20):
    from .varac import CALLING_HZ, DEFAULT_CODEC
    dial = CALLING_HZ[band]
    return Channel(f'vara:{band}:{dial}', 'vara', band, dial, dial, 'varac',
                   tuple((n, dial + DEFAULT_CODEC.offset_hz(n)) for n in DEFAULT_CODEC.slots))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name, delete=False) as out:
            temporary = Path(out.name)
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.write('\n')
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Channels:
    def __init__(self, path):
        self.path = Path(path)
        self.entries = {}
        self.selected = None
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data['version'] != 1:
                raise ValueError('unsupported channel store')
            for row in data['channels']:
                channel = Channel(**{**row, 'slots': tuple(map(tuple, row['slots'])),
                                     'options': tuple(map(tuple, row['options']))})
                if channel.id in self.entries:
                    raise ValueError('duplicate saved channel')
                self.entries[channel.id] = channel

    def save(self, channel):
        old = self.entries.get(channel.id)
        if old is not None and channel != old and channel.revision <= old.revision:
            raise ValueError('edited channel requires a newer revision')
        entries = {**self.entries, channel.id: channel}
        atomic_json(self.path, dict(version=1, channels=[asdict(c) for c in entries.values()]))
        self.entries = entries

    def select(self, ident):
        self.selected = self.entries[ident]
        return self.selected


class ChannelSwitch:
    def __init__(self, link, factory):
        self.link, self.factory = link, factory
        self.pending = None
        self.error = None

    def activate(self, channel):
        if self.pending is not None:
            raise ValueError('channel switch already pending')
        if channel.protocol != 'vara':
            raise ValueError('only VARA has a transmitting attachment; PACTOR is monitor-only')
        operation = self.link.retire(self.link.scope)
        self.pending = operation, channel
        return operation

    def poll(self):
        if self.pending is None:
            return
        operation, channel = self.pending
        self.link.poll(0)
        result = self.link.operation(operation)
        if result is None:
            return
        self.pending = None
        if result.outcome != 'complete':
            self.error = result.detail or result.outcome
            return
        try:
            self.link = self.factory(channel)
        except Exception as error:
            self.error = str(error)
            raise
