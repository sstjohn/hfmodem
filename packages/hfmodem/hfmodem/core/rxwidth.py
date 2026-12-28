# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Choose a nominal DATA filter and follow one contact under its CAT owner."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os

from .ftdx10 import ROOF_SET
from .rig import RigError

# Allowances per side in Hz, in addition to the signal's own skirts.
TOLERANCE = dict(vara=75, ardop=100, pactor=100, rpr=50, packet=50, mercury=100,
                 data2g=100, aether=100, sitor=10, sabir=100)
AUDIO_CENTRE_HZ = 1500
MARGIN = 50
CHANGE_S = .6
ENV = 'HFMODEM_RX_WIDTH'


def add_choice(parser):
    parser.add_argument('--rx-width', choices=('fixed', 'follow'),
                        help='keep the listening filter or follow the contact bandwidth')


def enabled(cfg, choice=None):
    rig = getattr(cfg, 'rig', None)
    return (choice or os.environ.get(ENV) or getattr(rig, 'rx_width', 'fixed')) == 'follow'


@dataclass(frozen=True)
class Filter:
    width: int
    shift: int
    roof: int | None

    def registers(self, profile):
        """Query prefix, setter value, readback value. Roofing resets WIDTH."""
        if self.roof:
            code = next(k for k, v in profile['roofing_codes'].items() if v == self.roof)
            yield 'RF0', ROOF_SET[self.roof], code
        index = profile['data_widths'].index(self.width) + 1
        width = f"{profile['width_prefix']}{index:02d}"
        shift = profile['shift_prefix'] + f'{self.shift:+05d}'
        yield 'NA0', '0', '0'
        yield 'SH0', width, width
        yield 'IS0', shift, shift


def listening(profile):
    width = profile.get('rx_width_hz', profile['data_widths'][-1])
    return Filter(width, profile.get('if_shift_hz', 0), profile.get('roofing_hz'))


def select(profile, mode, bandwidth, *, centre=AUDIO_CENTRE_HZ):
    from .occupied import OCCUPIED_HZ
    if not profile.get('rx_filters'):
        return None
    key = str(bandwidth or '')
    if mode == 'pactor':
        key = '1' if key in ('1', '2', '500') else ''
    elif mode in ('sitor', 'sabir'):
        key = ''
    span = OCCUPIED_HZ.get((mode, key))
    if not span or mode not in TOLERANCE:
        return None
    half = int(key) / 2 if key else 0
    pad = TOLERANCE[mode] + MARGIN
    low = min(span[0] - AUDIO_CENTRE_HZ, -half) + centre - pad
    high = max(span[1] - AUDIO_CENTRE_HZ, half) + centre + pad
    shift = round((centre - AUDIO_CENTRE_HZ) / 10) * 10
    for width, left, right, roof in profile['rx_filters']:
        if left + shift <= low and high <= right + shift:
            return Filter(width, shift, roof)
    return listening(profile)


def apply(cat, profile, setting, seconds, ready=lambda: True):
    with cat.receiver_window(seconds) as held:
        if not held or not ready():
            return False
        registers = list(setting.registers(profile))
        for prefix, value, _ in registers:
            cat.write(f'{prefix}{value};')
        for prefix, _, expected in registers:
            actual = cat.read(prefix + ';', prefix)
            if actual != expected:
                raise RigError(f'{prefix} reads {actual}, expected {expected}')
        return True


class Follow:
    def __init__(self, profile, change, say=print, *, centre=AUDIO_CENTRE_HZ, multimode=False):
        self.profile, self.change, self.say = profile, change, say
        self.centre, self.multimode = centre, multimode
        self.current = self.mode = None
        self.dirty = self.pending = False
        if not profile.get('rx_filters'):
            say('RX width unchanged. No filter table for this radio.')

    def _set(self, setting, seconds=4.):
        if setting is None or setting == self.current or seconds < CHANGE_S:
            return
        previous = self.dirty
        self.dirty = True
        try:
            if not self.change(setting, seconds):
                self.dirty = previous
                return False
        except (RigError, OSError, RuntimeError, ValueError) as error:
            self.current = None
            self.say(f'RX width {setting.width} Hz unverified ({error})')
            return
        self.current = setting
        self.dirty = setting != listening(self.profile)
        self.say(f'RX width {setting.width} Hz verified, IF shift {setting.shift:+d} Hz')

    def call(self, mode, bandwidth):
        if self.multimode:
            return
        self.mode, self.pending = mode, False
        self._set(select(self.profile, mode, bandwidth, centre=self.centre))

    def connected(self, mode, bandwidth, gap_s=CHANGE_S):
        if mode != 'pactor' and self.mode in (None, mode):
            self.mode, self.pending = mode, False
            self._set(select(self.profile, mode, bandwidth, centre=self.centre), min(gap_s, CHANGE_S))

    def restore(self, mode=None):
        if mode is not None and mode != self.mode:
            return
        if self.dirty:
            was_pending, self.pending = self.pending, False
            self.pending = self._set(listening(self.profile)) is False
            if self.dirty and not was_pending:
                self.say('RX listening filter not restored')
        self.current = self.mode = None


def vara_gap(handshake):
    delays = (handshake.idle_poll_due_in(), handshake.final_request_due_in(),
              handshake.data_retry_due_in(), handshake.intermediate_query_due_in())
    return min((delay for delay in delays if delay is not None), default=math.inf)
