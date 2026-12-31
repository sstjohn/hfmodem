# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Saved channel plans; selection is independent of modem activation."""
from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import tempfile

from ..core.occupied import SABIR_FORMS
from .chat_names import current
from .chat_carrier import Mode, Vara, Ptc, Ardop, Transfer, Data2g, Granted, Ion, Ohf2800, Modem73, Js8, Packet, Sitor
from . import mail_carriers as reports, wire_profile as wire


#: CHAT calling frequencies in USB dial Hz, with 750 and 2500 Hz slot spacing.
CALLING_HZ = {80: 3_595_000, 40: 7_105_000, 30: 10_133_000,
              20: 14_105_000, 17: 18_107_000, 15: 21_105_000,
              12: 24_927_000, 10: 28_105_000, 6: 50_330_000}
PCHAT_HZ = {160: 1_980_000, 80: 3_610_000, 60: 5_360_000, 40: 7_120_000, 20: 14_120_000,
              17: 18_115_000, 15: 21_115_000, 12: 24_935_000, 10: 28_305_000, 6: 50_350_000}


def _widths(mode, widths, command='BW{}'):
    return tuple((f'{mode}-{bw}', command.format(bw)) for bw in widths)


def _sabir(*args):
    from .sabir_chat import SabirChat
    return SabirChat(*args)


CARRIERS = {
    'vara': Vara('VARA', wire.VaraWireProfile, 500, 750, 'vara-500-cq',
                 (('vara-500-cq', 'BW500'), ('vara-2300', 'BW2300'), ('vara-2750', 'BW2750')),
                 announcements=(reports.VARA,), beacon_form='vara-500-beacon', mail_notices=True, callback=True, hold_s=80),
    'pactor': Ptc('PACTOR', wire.PchatWireProfile, 2500, 2500, 'p4-wide',
                   (('p1-unproto-200', 1), ('p3-wide', 3), ('p4-wide', 4)),
                   slot_modes=('pactor', 'vara', 'ardop'), levels=True, modem_id=True, drop_silent=False,
                   announcements=(reports.PACTOR, reports.NARROW)),
    'ardop': Ardop('ARDOP', wire.ArdopWireProfile, 500, 750, 'ardop-500',
                  _widths('ardop', (200, 500, 1000, 2000, 2400), '{}MAX'), announcements=(reports.ARDOP,),
                  calling_form='4FSK.500.100', callback=True, heard=True, shared_beacon=True, close_confirmed=True),
    'mercury': Transfer('Mercury', wire.MercuryWireProfile, 500, 750, 'mercury-500',
                    _widths('mercury', (500, 2300, 2750)),
                   announcements=(reports.MERCURY, reports.MERCURY_WIDE, reports.MERCURY_SHORT),
                   rendered_beacon=True, broadcasts=False),
    'data2g': Data2g('Data2G', wire.Data2gWireProfile, 500, 750, 'data2g-500',
                   _widths('data2g', (500, 1200, 2300)),
                   announcements=(reports.DATA2G_WIDE, reports.DATA2G),
                   rendered_beacon=True, broadcasts=False, connect_s=180),
    'aether': Granted('Aether HF', lambda: wire.VaraWireProfile(protocol='aether'), 500, 750, 'aether-500', _widths('aether', (500, 2300)),
                   broadcasts=False, announcements=(reports.AETHER_WIDE, reports.AETHER), calling_form='aether-500'),
    'ion': Ion('Ion HF', lambda: wire.VaraWireProfile(protocol='ion', auto_qsy=False, follow_qsy=False, slot_hz=2450), 2450, 3000, 'ion-2450', _widths('ion', (2450,)),
                announcements=(reports.ION, reports.ION_SLICE), rendered_beacon=True, broadcasts=False),
    'ohf2800': Ohf2800('OHF 2800', lambda: wire.VaraWireProfile(protocol='ohf2800', close_s=45),
                   500, 750, 'ohf2800-500', _widths('ohf2800', (500, 2800)),
                   announcements=(reports.OHF_WIDE, reports.OHF), connect_s=180),
    'modem73': Modem73('MODEM73', lambda: wire.VaraWireProfile(protocol='modem73', auto_qsy=False,
                      follow_qsy=False, slot_hz=2400, close_s=90),
                      2400, 3000, 'modem73-2400', _widths('modem73', (2400,)),
                      announcements=(reports.MODEM73,), rendered_beacon=True, broadcasts=False, connect_s=180),
    'js8': Js8('JS8', wire.Js8WireProfile, 3000, 3000, 'js8', (('js8', 50),), rendered_beacon=True, broadcasts=False,
                announcements=(reports.JS8, reports.JS8_NORMAL), up_only=True, typed=True, cq=False, connect_s=600),
    'rpr': Packet('Robust Packet', wire.PacketWireProfile, 500, 750, 'rpr-500', _widths('rpr', (500,)),
                rendered_beacon=True, broadcasts=False, announcements=(reports.RPR,), route='via'),
    'packet': Packet('HF packet', wire.HfPacketWireProfile, 500, 750, 'packet-500', _widths('packet', (500,)),
                   rendered_beacon=True, broadcasts=False, announcements=(reports.PACKET,), route='via'),
    'sitor': Sitor('SITOR-A', wire.SitorWireProfile, 500, 750, 'sitor', (('sitor', 500),), announcements=(reports.SITOR,),
                  rendered_beacon=True, broadcasts=False, typed=True, cq=False, route='as'),
    'sabir': Mode('Sabir', lambda: wire.VaraWireProfile(name='sabir', protocol='sabir', octets=True,
                  width_spacing=True, cq_width=500, accept_before_move=True,
                  close_s=90, pace=4, qsy_recovery_s=180), 500, 750, 'sabir-500', _widths('sabir', SABIR_FORMS),
                  mount=_sabir, slots=True, heard=True, calling_form='sabir-500',
                  shared_beacon=True, drop_silent=False, connect_s=180,
                  speed=lambda cap: SABIR_FORMS[int(cap[2:])][0] if cap else 'no form fits',
                  announcements=(reports.SABIR,)),
}
MODES = CARRIERS
REPORTS = {mode: one.announcements[0] for mode, one in CARRIERS.items() if one.announcements}
PROFILES = {mode: one.profile for mode, one in MODES.items()}


def widths(mode):
    """The bandwidths an operator can name for a mode that is called at one, narrowest first."""
    return tuple(int(cap.removeprefix('BW').removesuffix('MAX'))
                 for _, cap in MODES[mode].ceilings if isinstance(cap, str))


def mode_list(text):
    """The modes a list such as `vara,ardop` names, in this table's order; `all` is every one."""
    names = [name for name in text.lower().replace(',', ' ').split() if name]
    if unknown := [name for name in names if name not in MODES and name != 'all']:
        raise ValueError(f'{unknown[0]} is not a mode; choose from {", ".join(MODES)}')
    if not names:
        raise ValueError(f'name the modes, from {", ".join(MODES)}')
    return tuple(mode for mode in MODES if mode in names or 'all' in names)


def spoken_modes(modes=MODES):
    """Every mode's name, or those of the ones given, as a list in a sentence."""
    *names, last = (MODES[mode].name for mode in modes)
    return f"{', '.join(names)} and {last}" if names else last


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
    #: The modes its slots carry, which the slot watch reads in each: 'vara', 'ardop', 'pactor'.
    slot_modes: tuple[str, ...] | None = None
    #: The plan's own slots, held for a mode that keeps `slots` empty.
    saved_slots: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if not self.id or self.protocol not in MODES or self.revision < 1:
            raise ValueError('invalid channel identity, protocol or revision')
        if self.profile != self.profile_for(self.protocol):
            raise ValueError('profile does not belong to channel protocol')
        for field in ('slot_width_hz', 'spacing_hz', 'cf_widest', 'slot_modes'):
            if getattr(self, field) is None:
                object.__setattr__(self, field, getattr(MODES[self.protocol], field))
        if any(type(value) is not int or value <= 0 for value in (self.slot_width_hz, self.spacing_hz)):
            raise ValueError('slot width and spacing must be positive integer Hz')
        if not self.slot_modes or not set(self.slot_modes) <= set(MODES):
            raise ValueError('unknown slot mode')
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
        return MODES[protocol].profile

    @property
    def slot_numbers(self):
        return tuple(n for n, _ in self.slot_dials)

    @property
    def slot_dials(self):
        """The saved slot plan, else the geometry's slots around the calling frequency.

        CHAT over PACTOR keeps `slots` empty so its CQ and QSY behaviour is unchanged;
        placement still sees the channel's slots."""
        if self.slots or self.saved_slots or self.calling_hz is None:
            return self.slots or self.saved_slots
        return _slots(self.calling_hz, self.spacing_hz)

    def listens(self, slot, dial):
        """The slot and dial a station heard on `dial` waits on: the `slot` its CQ names, with
        no dial if the plan lacks it, else where it was heard. A dial that is neither the
        calling frequency nor a slot is named `hz:DIAL`, as the slot watch names it."""
        dials = dict(self.slot_dials)
        if slot is not None:
            return slot, dials.get(slot)
        if dial in (None, self.calling_hz or self.dial_hz):
            return None, dial
        return next((n for n, hz in dials.items() if hz == dial), f'hz:{dial}'), dial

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


def fixed_channel(channel, mode):
    return replace(channel, protocol=mode, profile=PROFILES[mode], slots=(), slot_width_hz=None,
                   spacing_hz=None, cf_widest=None, slot_modes=(mode,))


def vara_channel(band=20):
    dial = CALLING_HZ[band]
    return Channel(f'vara:{band}:{dial}', 'vara', band, dial, dial, 'vchat', _slots(dial, 750))


def pchat_channel(band=20):
    from .wire_profile import PchatWireProfile
    dial = PCHAT_HZ[band]
    return Channel(f'pchat{band}', 'pactor', band, dial, dial, 'pchat',
                   spacing_hz=PchatWireProfile.slot_hz)


#: The dials JS8 stations meet on, by band. These are the ones the JS8Call user guide suggests.
JS8_HZ = {160: 1_843_500, 80: 3_578_000, 40: 7_078_000, 30: 10_130_000, 20: 14_078_000,
          17: 18_104_000, 15: 21_078_000, 12: 24_922_000, 10: 28_078_000}


def js8_channel(band=20):
    from .wire_profile import Js8WireProfile
    dial = JS8_HZ[band]
    return Channel(f'js8{band}', 'js8', band, dial, dial, 'js8', _slots(dial, Js8WireProfile.slot_hz),
                   spacing_hz=Js8WireProfile.slot_hz, cf_widest='js8')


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
                          'options': tuple(map(tuple, row.get('options', ()))),
                          'saved_slots': tuple(map(tuple, row.get('saved_slots', ())))}
                if row.get('slot_modes'):
                    values['slot_modes'] = tuple(row['slot_modes'])
                if ('spacing_hz' not in row and not values['slots'] and row['protocol'] in MODES
                        and MODES[row['protocol']].legacy_slots):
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
