# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Saved channel plans; selection is independent of modem activation."""
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

from .chat_names import current

PROFILES = {'vara': 'vchat', 'pactor': 'pchat', 'ardop': 'achat'}


@dataclass(frozen=True)
class Channel:
    id: str
    protocol: str  # Default mode.
    band: int
    dial_hz: int
    calling_hz: int | None
    profile: str
    slots: tuple[tuple[int, int], ...] = ()
    options: tuple[tuple[str, str], ...] = ()
    revision: int = 1
    slot_width_hz: int | None = None
    spacing_hz: int | None = None
    cf_widest: str | None = None

    def __post_init__(self):
        if not self.id or self.protocol not in ('vara', 'pactor', 'ardop') or self.revision < 1:
            raise ValueError('invalid channel identity, protocol or revision')
        if self.profile != self.profile_for(self.protocol):
            raise ValueError('profile does not belong to channel protocol')
        defaults = (2500, 2500, 'p4-wide') if self.protocol == 'pactor' else (
            500, 750, 'vara-500-cq' if self.protocol == 'vara' else 'ardop-500')
        for field, default in zip(('slot_width_hz', 'spacing_hz', 'cf_widest'), defaults):
            if getattr(self, field) is None:
                object.__setattr__(self, field, default)
        if any(type(value) is not int or value <= 0 for value in (self.slot_width_hz, self.spacing_hz)):
            raise ValueError('slot width and spacing must be positive integer Hz')
        from .chat_geometry import FORMS
        if self.cf_widest not in FORMS:
            raise ValueError('unknown calling frequency form')
        if len(dict(self.slots)) != len(self.slots) or len(dict(self.options)) != len(self.options):
            raise ValueError('duplicate slot or link option')
        for dial in (self.dial_hz, self.calling_hz, *(hz for _, hz in self.slots)):
            if dial is not None and (type(dial) is not int or not self.contains_span(dial, dial + 3000)):
                raise ValueError('channel must fit a 3 kHz USB passband inside its band')

    def contains_span(self, low_hz, high_hz):
        from ..core.band import AMATEUR_HF_BANDS
        return any(b == self.band and low * 1e6 <= low_hz <= high_hz <= high * 1e6
                   for low, high, b in (*AMATEUR_HF_BANDS, (50.0, 54.0, 6)))

    def profile_for(self, protocol):
        return PROFILES[protocol]

    @property
    def slot_numbers(self):
        return tuple(n for n, _ in self.slot_dials)

    @property
    def slot_dials(self):
        """The saved slot plan, else the geometry's slots around the calling frequency.

        PACTOR chat keeps `slots` empty so its CQ and QSY behaviour is unchanged;
        placement still sees the channel's slots."""
        if self.slots or self.calling_hz is None:
            return self.slots
        return _slots(self.calling_hz, self.spacing_hz)

    def slot_for(self, dial):
        if dial == self.calling_hz or not self.slots and dial == self.dial_hz:
            return None
        for slot, hz in self.slots:
            if hz == dial:
                return slot
        raise ValueError('destination is not in the active saved channel plan')

    def is_calling(self, dial):
        return self.calling_hz is not None and dial == self.calling_hz


def _slots(dial, spacing):
    from .vchat import DEFAULT_CODEC
    return tuple((n, dial + DEFAULT_CODEC.offset_hz(n, spacing)) for n in DEFAULT_CODEC.slots)


def vara_channel(band=20):
    from .vchat import CALLING_HZ
    dial = CALLING_HZ[band]
    return Channel(f'vara:{band}:{dial}', 'vara', band, dial, dial, 'vchat', _slots(dial, 750))


def pchat_channel(band=20):
    from .pchat import CALLING_HZ
    from .wire_profile import PchatWireProfile
    dial = CALLING_HZ[band]
    return Channel(f'pchat{band}', 'pactor', band, dial, dial, 'pchat',
                   spacing_hz=PchatWireProfile.slot_hz)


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
                values = {**row, 'profile': current(row['profile']),
                          'slots': tuple(map(tuple, row.get('slots', ()))),
                          'options': tuple(map(tuple, row.get('options', ())))}
                if 'spacing_hz' not in row and not values['slots'] and row['protocol'] == 'vara':
                    try:
                        builtin = vara_channel(row['band'])
                    except KeyError:
                        builtin = None
                    if builtin is not None and row['calling_hz'] == builtin.calling_hz:
                        values['slots'] = builtin.slots
                channel = Channel(**values)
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
