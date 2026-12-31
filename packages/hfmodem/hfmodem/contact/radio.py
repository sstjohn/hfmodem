# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Readback of the radio path used by a supervised voice/CW over."""
from contextlib import nullcontext
import math
import time
import re

from hfmodem.core.band import QSY_TOLERANCE_HZ
from hfmodem.core import dialcheck, rxwidth
from hfmodem.core.rig import Cat, RigError
from hfmodem.core.rigs import RIGS
from .waveforms import VoiceWaveform

# Hamlib AGC enum -> Yaesu GT value. SUPERFAST/USER are not FTDX10 settings.
FTDX10_AGC = {0: '0', 2: '1', 3: '3', 5: '2'}
FTDX10_ROUTE = {'010415': '1', '010416': '1', '010418': '1'}


def edges(wave, dial, offset=0):
    return tuple(sorted(abs(hz) + offset for hz in wave.emission_edges(dial)))


def listening_edges(session):
    wave = getattr(session, 'waveform', None) or VoiceWaveform()
    modes = getattr(wave, 'modes', None)
    spans = [edges(mode, session.dial_hz) for mode in (modes.values() if modes else [wave])]
    return min(lo for lo, _ in spans), max(hi for _, hi in spans)


def receive_filter(session, exchange, profile):
    current, known = rxwidth.read_filter(exchange, profile)
    wave = getattr(session, 'waveform', None) or VoiceWaveform()
    if wave.digital:
        if current and current.passes(*listening_edges(session)):
            return current
        wanted = rxwidth.listening(profile)
    else:
        wanted = rxwidth.Filter(3000, 0, 3000 if profile.get('roofing_codes') else None)
    rxwidth.apply_filter(exchange, profile, wanted, known=known)
    return wanted


class Receiver:
    def __init__(self, session, monitor=None):
        self.session, self.monitor = session, monitor
        self.profile = RIGS[session.cfg.selected_rig]
        self.next_read = 0.
        self.warned = False
        self.saved = self.pending = self.focus = None

    def toggle(self):
        self.pending = self.signal() if not self.saved else 'restore'
        if not self.pending:
            return 'No signal heard on this frequency yet.'
        return self.update() or 'Filter change after this over.'

    def restore(self, hz=None):
        from hfmodem.core.band import AMATEUR_HF_BANDS
        self.pending, self.warned = None, False
        if not self.saved:
            return
        s = self.session
        if (hz and s.dial_hz and s.rx_filter and s.rx_filter.passes(*listening_edges(s))
                and any(lo <= s.dial_hz / 1e6 <= hi and lo <= hz / 1e6 <= hi for lo, hi, _ in AMATEUR_HF_BANDS)):
            return
        notice = self.toggle()
        if self.saved:
            raise ValueError('Could not restore the receive filter. ' + notice)

    def change(self, exchange):
        s = self.session
        current, known = rxwidth.read_filter(exchange, self.profile)
        action, self.pending = self.pending, None
        if action == 'restore':
            target = self.saved
        else:
            if not current:
                return 'Cannot read the filter to save it.'
            wave, offset = action
            if wave.digital:
                low, high = edges(wave, s.dial_hz, offset)
                target = rxwidth.covering(self.profile, low - rxwidth.MARGIN, high + rxwidth.MARGIN, (low + high) / 2)
            else:
                width = max((w for w in self.profile['data_widths'] if w < current.effective), default=None)
                if not width:
                    return 'Already on the narrowest filter.'
                target = rxwidth.Filter(width, current.shift - (current.effective - width) // 2, current.roof)
            self.saved, self.focus = current, wave.name
        rxwidth.apply_filter(exchange, self.profile, target, known=known)
        s.rx_filter = target
        if action == 'restore':
            self.saved = self.focus = None
            return 'Receive filter restored.'
        return f'Receive filter set to {target.effective} Hz.'

    def signal(self):
        s = self.session
        last = s.latest or {}
        signal = s.signal or last.get('recognition', {}).get('signal')
        if signal:
            return s.mode(signal.get('waveform')), signal.get('offset_hz', 0)
        if not s.waveform.digital and (s.receiving or last.get('kind') == 'heard'):
            return s.waveform, 0

    def update(self, *, tune=False):
        s = self.session
        if s.playing or s.live or not s.dial_hz or s.rig and not s.rig.filter_free:
            return
        if tune or self.pending or time.monotonic() >= self.next_read:
            self.next_read = time.monotonic() + 2
            try:
                with self.monitor() if self.monitor else nullcontext(s.rig.cat) as cat:
                    with cat.receiver_window(2.) as held:
                        if not held or s.rig and not s.rig.filter_free:
                            return
                        exchange = dialcheck.raw_exchange(cat)
                        if self.pending:
                            return self.change(exchange)
                        s.rx_filter = (receive_filter(s, exchange, self.profile) if tune else
                                       rxwidth.read_filter(exchange, self.profile)[0])
            except (RigError, OSError, RuntimeError) as error:
                s.rx_filter = None
                if self.pending or self.saved:
                    self.pending = None
                    return f'Check the receive filter on the radio ({error}).'
                if tune:
                    print(f'Check the receive filter on the radio ({error}).', flush=True)
        heard = self.signal()
        if heard and s.rx_filter:
            wave, offset = heard
            if self.focus and (not wave.digital or wave.name != self.focus):
                return
            clipped = not s.rx_filter.passes(*edges(wave, s.dial_hz, offset))
            if clipped and not self.warned:
                self.warned = True
                return 'The receive filter cuts into this signal.'
            self.warned = clipped


def raw(cat, command, prefix):
    # Read exactly one semicolon-terminated answer rather than waiting for the
    # generic send_cmd reader to time out looking for further output.
    reply = cat.command('\\send_raw ; ' + command)
    # Ignore the echoed command header. Only an actual, unambiguous reply
    # containing a payload may establish the radio's state.
    body = '\n'.join(line for line in reply.replace('\0', '\n').splitlines()
                     if not line.startswith(('send_cmd:', 'send_raw:')))
    matches = re.findall(r'\b' + re.escape(prefix) + r'([^\s;]+);', body)
    if len(matches) != 1:
        raise ValueError(f'Radio did not give an unambiguous {command} readback')
    return matches[0]


def voice_agc(session):
    """Off for digital voice: a strong burst elsewhere in the passband would pull the signal down with it."""
    waveform = getattr(session, 'waveform', None)
    return 0 if waveform and waveform.digital else session.cfg.voice.voice_agc


def sideband(session, dial):
    """The waveform's own sideband, or the one of the band for speech."""
    waveform = getattr(session, 'waveform', None) or VoiceWaveform()
    return waveform.sideband(dial)


def voice_mode(cfg, dial, side=None):
    """The mode a voice over uses: the radio's data input, on the sideband of the band unless given."""
    data = cfg.selected_rig != 'generic' or cfg.resolved_profile['mode'].startswith('PKT')
    return ('PKT' if data else '') + (side or VoiceWaveform().sideband(dial))


def verify(session, *, ready=None):
    rig, cfg = session.rig, session.cfg
    if rig.keyed:
        raise RigError('Cannot check the radio during transmission')
    dial = rig.dial() if ready is None else ready['dial']
    if abs(dial - session.dial_hz) > QSY_TOLERANCE_HZ:
        raise ValueError(f'Dial changed: expected {session.dial_hz} Hz, read {dial}. Restore it before sending.')
    cat = rig.cat
    generic = cfg.selected_rig == 'generic'

    def read(command, field):
        try:
            return Cat._field(cat.command(command), field)
        except RigError:
            # Hamlib cannot read this from every radio.
            if not generic:
                raise
    vfo, split = (read('v', 'VFO') if ready is None else ready['vfo']), read('s', 'Split')
    if generic and split == '1' or not generic and (vfo not in ('VFOA', 'Main') or split != '0'):
        raise ValueError(f'Voice needs VFO A with split off; read VFO={vfo!r}, split={split!r}')
    side = sideband(session, session.dial_hz)
    expected = '8' if side == 'LSB' else 'C'
    result = dict(dial_hz=dial, vfo=vfo, split=None if split is None else False)
    if cfg.selected_rig == 'ftdx10':
        def value(key):
            if ready is not None and key in ready:
                return ready[key]
            return raw(cat, key + ';', key)
        if value('VS') != '0' or value('MD0') != expected:
            raise ValueError('FTDX10 VFO/mode changed; restore VFO A and the selected DATA sideband before sending')
        if value('RT') != '0' or value('XT') != '0':
            raise ValueError('FTDX10 RIT/XIT must be off for the planned voice dial')
        route = {item: value('EX' + item) for item in FTDX10_ROUTE}
        if route != FTDX10_ROUTE:
            raise ValueError(f'FTDX10 data audio route changed: {route}; expected REAR, USB and RTS')
        agc = value('GT0')
        power = value('PC')
        if not power.isdecimal() or not 5 <= int(power) <= 100:
            raise ValueError(f'Invalid FTDX10 RF power readback: {power!r}')
        power = int(power)
        configured = cfg.declared_power_w
        if configured is not None and abs(power - configured) > 1:
            raise ValueError(f'RF power changed: read {power} W, configured {configured:g} W')
        session.tx_power_w = power
        result.update(mode='DATA-L' if expected == '8' else 'DATA-U', route=route,
                      agc_raw=agc, power_w=power)
    else:
        wanted = voice_mode(cfg, dial, side)
        try:
            reply = cat.command('m') if ready is None else ready['mode']
            mode = Cat._field(reply, 'Mode')
            try:
                width = Cat._field(reply, 'Passband')
            except RigError:
                width = ''
        except RigError:
            if not generic:
                raise
            mode, width = None, ''
        if mode != wanted:
            wrong = f'Voice mode changed: read {mode!r}; expected {wanted}'
            if not generic:
                raise ValueError(wrong)
            print(f'warning: {wrong}. Set it on the radio.', flush=True)
        result.update(mode=mode, width_hz=int(width) if width.isdecimal() else None)
    profile = RIGS[cfg.selected_rig]
    if profile.get('rx_filters'):
        try:
            setting = ready['filter'] if ready is not None else rxwidth.read_filter(
                dialcheck.raw_exchange(cat), profile)[0]
        except (RigError, ValueError):
            setting = None
        session.rx_filter = setting
        if setting:
            result.update(width_hz=setting.effective, roofing_hz=setting.roof, shift_hz=setting.shift)
    if not math.isfinite(dial):
        raise ValueError('Invalid radio frequency')
    return result
