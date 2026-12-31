# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Connectionless carriers for mail reports. All sends go through Listener.send."""
from base64 import b32decode, b32encode
from binascii import crc_hqx
from dataclasses import dataclass, replace
import re
import secrets
from typing import Callable

import numpy as np

from .chat_geometry import FORMS, TransmitForm, fits as channel_fits
from .mailgate import MAX_TEXT, WIDTHS, Notice, pack_call, parse, unpack_call
from ..core.regulatory import Control, Emission, NotPermitted


def identified_form(form, identity, call):
    if not identity or identity.mode == 'none' or identity.mode == 'mode' and identity.mycall == call:
        return form
    from ..core import cwid
    centre = identity.tone_hz - 1500
    low, high = form.extent_hz
    return replace(form, extent_hz=(min(low, centre - cwid.BANDWIDTH_HZ / 2),
                                    max(high, centre + cwid.BANDWIDTH_HZ / 2)))


@dataclass(frozen=True)
class Transmission:
    form: TransmitForm
    payload: bytes
    rate: int
    frames: tuple[np.ndarray, ...]
    slot_s: float = 0
    start_s: float = 0

    @property
    def seconds(self):
        return sum(map(len, self.frames)) / self.rate

    @property
    def duration(self):
        return (len(self.frames) - 1) * self.slot_s + len(self.frames[-1]) / self.rate

    def identified(self, identity, call):
        form = identified_form(self.form, identity, call)
        if form is self.form:
            return self
        last = np.concatenate((self.frames[-1], np.zeros(self.rate // 5), identity.burst(self.rate)))
        return replace(self, form=form, frames=(*self.frames[:-1], last))


@dataclass(frozen=True)
class Announcement:
    form: TransmitForm
    room: int
    encode: Callable[[Notice], bytes]
    render: Callable[[TransmitForm, str, bytes], Transmission]

    def prepare(self, notice, *, identity=None, longest=float('inf')):
        for item in notice.variants():
            if len(item.text()) > MAX_TEXT:
                continue
            try:
                data = self.encode(item)
                if len(data) > self.room:
                    continue
                tx = self.render(self.form, item.call, data).identified(identity, item.call)
            except ValueError:
                continue
            if max(map(len, tx.frames)) <= longest * tx.rate:
                return tx


def envelope(notice):
    from ..shrike import pchat_unproto
    return pchat_unproto.envelope(5, notice.call, 'ALL', notice.plain())


def vara(form, call, data):
    from ..kestrel.broadcast import Broadcast
    from ..kestrel.tx.broadcast import synth_broadcast
    from ..kestrel.tx.ui import packetize
    message = Broadcast(1, call, 'ALL', data)
    level, _ = packetize(message)
    if level != 2:
        raise ValueError('outside the level 2 range')
    return Transmission(form, data, 48000, (synth_broadcast(message),))


def robust(form, call, data):
    from ..shrike import pchat_lead
    return Transmission(form, data, 48000, (pchat_lead.waveform(pchat_lead.frame(data)),))


def p1(form, call, data):
    from ..shrike import unproto
    return Transmission(form, data, 48000, (unproto.signal(data, 100, 2),))


def ardop(form, call, data):
    from ..besra.frame.callsign import pack_callsign, packed6_encode
    from ..besra.phy.modulator import render_frame
    identity = pack_callsign(call) + packed6_encode('NO-GS')
    samples = np.concatenate((render_frame(0x4a, data), render_frame(0x30, identity)))
    return Transmission(form, data, 12000, (samples.astype(float) / 32768,))


def sabir(form, call, data):
    from ..sabir.sounding import render_block
    return Transmission(form, data, 48000, (render_block(data),))


def aether(form, call, data):
    from ..kite import draft, link, transmit
    kind = draft.TONE_KINDS[3 if form.nominal_hz == 2300 else 2]
    body = link.packed(call) + b'\0' + data
    payload = link.data_frame('DATAGRAM', kind.payload, body)
    samples = transmit.audio([transmit.Frame(kind, payload)], 48000)
    return Transmission(form, data, 48000, (samples,))


def rpr(form, call, data):
    from ..ax25.frame import ui_frame
    from ..brubru import fsk, tx
    burst, = tx.transmit([ui_frame(call, 'ALL', data)], level=0)
    return Transmission(form, data, fsk.RATE, (burst.audio,))


def packet(form, call, data):
    from ..ax25.frame import ui_frame
    from ..brubru import fsk
    samples = fsk.modulate(fsk.line(ui_frame(call, 'ALL', data), 'fx25'))
    return Transmission(form, data, fsk.RATE, (samples,))


def js8(form, call, data):
    from ..harrier import js8, js8_message
    speed = js8.NORMAL if form == JS8_NORMAL.form else js8.SLOW
    text = '@ALLCALL ' + data.decode()
    frames = js8_message.pack(text, call, dense=speed.dense)
    waves = tuple(js8.waveform(speed, p, f, 1500, 12000) for p, f in frames)
    return Transmission(form, data, 12000, waves, speed.signal.slot_s, speed.signal.start_s)


BEACON = re.compile(rb'CHAT (2[01][A-O])([A-R]{2}[0-9]{2}[A-X]{2}|-)([A-Z0-9]{3,9})')


def mercury(form, call, data):
    from ..osprey import link
    if form == MERCURY_SHORT.form and not data.startswith(b'CHAT '):
        # Two control frames share the CRC of the fixed-size notice.
        pieces = tuple(bytes((tag,)) + data[-2:] + piece for tag, piece in
                       ((0xe2, data[:11]), (0xe3, data[11:])))
        return Transmission(form, data, link.RATE, (link.Burst(link.CONTROL, pieces).render(),))
    if form == MERCURY_SHORT.form:
        status, grid, _ = BEACON.fullmatch(data).groups()
        name = link.CONTROL
        raw = b'\xe1' + status[2:] + grid.ljust(6) + pack_call(call)
    else:
        name = link.WIDE if form.nominal_hz > 500 else link.NARROW
        raw = bytes((0xe0, len(data))) + pack_call(call) + data
    payload = raw.ljust(link.MODES[name].payload, b'\0')
    return Transmission(form, data, link.RATE, (link.Burst(name, (payload,)).render(),))


def mercury_body(raw):
    if len(raw) == 14 and raw[0] == 0xe1:
        call = unpack_call(raw[8:])
        return call, b'CHAT 20' + raw[1:8].rstrip() + call.encode()
    if len(raw) == 98 and raw[0] == 0xe0 and raw[1] <= 90 and not any(raw[8+raw[1]:]):
        return unpack_call(raw[2:8]), raw[8:8+raw[1]]
    raise ValueError('unknown Mercury frame')


def data2g(form, call, data):
    from ..goshawk.messages import message
    from ..goshawk.modes import MODES
    from ..goshawk.station_runtime import modulate
    burst = message(MODES[9 if form.nominal_hz == 1200 else 41], 126, pack_call(call) + data)
    return Transmission(form, data, 8000, (modulate(burst),))


def ion(form, call, data):
    from ..kahu import draft, link, transmit
    level = 0 if form.nominal_hz == 2450 else 5
    raw = link.pack(link.Frame(0xfe, payload=data), draft.LEVELS[level].frame_bytes)
    wave = transmit.wave(transmit.Burst(level, link.user_word(level, 0), None, (raw,)))
    return Transmission(form, data, draft.RATE, (wave,))


def modem73(form, call, data):
    from ..ax25.frame import ui_frame
    from ..modem73.session import Burst, RATE
    burst = Burst((('R8', ui_frame(call, 'ALL', data)),), secrets.randbelow(65534) + 1)
    return Transmission(form, data, RATE, (burst.samples(),))


def ohf2800(form, call, data):
    from ..aplomado import frames, gears, messages, wave
    gear = 'G1' if form.nominal_hz == 2800 else 'G0'
    seq = secrets.randbelow(65536)
    frame = frames.Frame(frames.DATAGRAM, call, 'ALL', seq, 0, frames.IDENT, messages.CHAT, data)
    if len(frame.encode()) > gears.capacity(wave, gear):
        raise ValueError('OHF 2800 datagram too long')
    samples = wave.burst(call, gear, 0, seq, frame.encode())
    return Transmission(form, data, 48000, (samples,))


def sitor(form, call, data):
    from ..lanner import sitor as fec
    if data.startswith(b'CHAT '):
        line = f'{data.decode()} {crc_hqx(data, 65535):04X}'
    else:
        line = f'GW {call} {b32encode(data).rstrip(b"=").decode()}'
    return Transmission(form, data, fec.FS, (fec.modulate(line + '\r\n'),))


def telex(line):
    if line.startswith('CHAT '):
        body, _, check = line.rpartition(' ')
        if check == f'{crc_hqx(body.encode(), 65535):04X}':
            return '', body.encode()
    if line.startswith('GW '):
        _, call, code = line.split()
        return call, b32decode(code + '=' * (-len(code) % 8))
    raise ValueError('unknown SITOR message')


MERCURY = Announcement(TransmitForm('Mercury N32', 'mercury', 500, (-350, 350)), 90, Notice.binary, mercury)
MERCURY_WIDE = Announcement(TransmitForm('Mercury MFSK', 'mercury', 2300, (-660, 660)), 90, Notice.binary, mercury)
MERCURY_SHORT = Announcement(FORMS['mercury-500'], 22, lambda item: item.binary(size=22), mercury)
DATA2G = Announcement(TransmitForm('Data2G 41', 'data2g', 500, (-300, 310)), 26, Notice.binary, data2g)
DATA2G_WIDE = Announcement(TransmitForm('Data2G 9', 'data2g', 1200, (-670, 700)), 34, Notice.binary, data2g)
ION = Announcement(FORMS['ion-2450'], 22, lambda item: item.binary(size=22), ion)
ION_SLICE = replace(ION, form=TransmitForm('Ion HF Slice', 'ion', 800, (-420, 420)))
MODEM73 = Announcement(TransmitForm('MODEM73 R8', 'modem73', 600, (-480, 480)), 90, Notice.binary, modem73)
OHF = Announcement(FORMS['ohf2800-500'], 90, lambda item: item.text().encode(), ohf2800)
OHF_WIDE = replace(OHF, form=FORMS['ohf2800-2800'])
SITOR = Announcement(TransmitForm('SITOR-B', 'sitor', 500, (-65, 465)), 90, Notice.binary, sitor)
VARA = Announcement(FORMS['vara-500-ui-2'], 34, Notice.binary, vara)
PACTOR = Announcement(FORMS['robust-unproto'], 82, envelope, robust)
ARDOP = Announcement(FORMS['4FSK.500.100'], 64, envelope, ardop)
SABIR = Announcement(FORMS['sabir-500'], 22,
                     lambda item: item.binary(size=22), sabir)
AETHER = Announcement(FORMS['aether-500'], 25, Notice.binary, aether)
AETHER_WIDE = Announcement(TransmitForm('Aether HF tone50-51', 'aether', 2300, (-560, 560)),
                           40, Notice.binary, aether)
RPR = Announcement(replace(FORMS['rpr-500'], extent_hz=(-270, 270)), 90, Notice.binary, rpr)
PACKET = Announcement(FORMS['packet-500'], 90, Notice.binary, packet)
JS8 = Announcement(TransmitForm('JS8 Slow', 'js8', 50, (-15, 45)), 90,
                   lambda item: item.text().encode(), js8)
JS8_NORMAL = replace(JS8, form=TransmitForm('JS8 Normal', 'js8', 50, (-30, 85)))
NARROW = Announcement(FORMS['p1-unproto-100'], 82, envelope, p1)


def allowed(cfg, channel, form):
    dial = channel.calling_hz or channel.dial_hz
    if not channel_fits(channel, form, dial_hz=dial):
        return False
    low, high = (1500 + edge for edge in form.extent_hz)
    limits = getattr(cfg, 'resolved_profile', {}).get('tx_passband_hz', (0, 3000))
    if limits and (low < limits[0] or high > limits[1]):
        return False
    emission = Emission(dial, low, high, technique=form.protocol, power_w=cfg.declared_power_w)
    try:
        cfg.profile.check(emission, control=Control(cfg.station.control), responding=False)
    except NotPermitted:
        return False
    return True


def prepare(listener, channel, choices, notice=None, *, beacon=None, call=None):
    from ..core.keying import longest_burst_s
    station = listener.station
    rig = getattr(station.cfg, 'rig', None)
    longest = longest_burst_s(rig.max_key_s, rig.ptt.settle_s) if rig else float('inf')
    if beacon and JS8 in choices:
        choices = (JS8_NORMAL,)
    for carrier in choices:
        if allowed(station.cfg, channel, carrier.form) and in_filter(listener, carrier.form):
            identity = station.arbiter.identity
            if beacon:
                try:
                    tx = carrier.render(carrier.form, call, beacon).identified(identity, call)
                except ValueError:
                    continue
                if max(map(len, tx.frames)) > longest * tx.rate:
                    continue
            else:
                tx = carrier.prepare(notice, identity=identity, longest=longest)
            if tx and allowed(station.cfg, channel, tx.form) and in_filter(listener, tx.form):
                return tx


def datagram(container):
    if (container.kind == 'DATAGRAM' and container.fields.get('piece') == 0
            and container.fields['last_piece'] == 0 and container.fields['type'] == 0):
        return parse(container.fields['source'], container.body[8:])


def group(message):
    if message.whole and message.call and message.to == '@ALLCALL' and message.text.startswith('<GW:'):
        return parse(message.call, message.text.encode())


def fits(cfg, channel, mode, *, identity=None, call=None):
    from .chat_channels import CARRIERS
    return any(allowed(cfg, channel, identified_form(item.form, identity, call))
               for item in CARRIERS[mode].announcements)


def in_filter(listener, form):
    width = listener.passband_hz
    if not listener.verified or width is None:
        return False
    offset = getattr(listener.station.cfg, 'resolved_profile', {}).get('if_shift_hz', 0)
    low, high = form.extent_hz
    return offset - width / 2 <= low and high <= offset + width / 2


def send(listener, channel, tx, index, due, admit, clock, *, beacon=False, force=False):
    from ..core.rates import CARD_RATE_HZ
    from ..station.listener import Burst
    at = None if due is None else round(listener.station.audio.sample_now() + (due - clock()) * CARD_RATE_HZ)
    burst = Burst(tx.frames[index], tx.rate, 'beacon' if beacon else 'mail announcement', at=at,
                  identifies=index + 1 == len(tx.frames), settle_s=listener.station.arbiter.settle_s)
    result = listener.send(tx.form, channel, 0, burst, admit=admit, override=force)
    if beacon:
        from .vchat import Occupied, Unsupported
        if result.busy:
            raise Occupied(result.busy, holder=result.busy)
        if result.end is None:
            raise Unsupported('the station declined the beacon')
        return True
    return not result.warnings and result.end is not None


def ui(frame, sender, destination):
    if destination == 'ALL' and frame.control & 0xef == 3 and frame.pid == 0xf0:
        return parse(sender, frame.info)


def answer_allowed(cfg, dial, mode, width):
    from .chat_channels import MODES
    from ..core.occupied import BURST_OFDM_HZ, keyed_hz
    if mode == 'burst':
        mode, width = 'ardop', BURST_OFDM_HZ[width]
        if limits := cfg.resolved_profile.get('tx_passband_hz'):
            if 1500 - width / 2 < limits[0] or 1500 + width / 2 > limits[1]:
                return False
    edges = keyed_hz(mode, ('1' if width == 500 else '') if mode in MODES and MODES[mode].levels else str(width))
    emission = Emission(dial, *edges, technique=mode, power_w=cfg.declared_power_w)
    try:
        cfg.profile.check(emission, control=Control(cfg.station.control), responding=True)
    except NotPermitted:
        return False
    return True


def answers(listener, dial, mode):
    from .chat_channels import MODES
    cap = listener.caps.get(mode)
    if not cap or mode.upper() not in WIDTHS:
        return
    cfg = listener.station.cfg
    if MODES[mode].levels:
        width = 500 if cap <= 2 else 2500
    else:
        width = int(str(cap).removeprefix('BW').removesuffix('MAX').removesuffix('FORCED'))
        if MODES[mode].split_width:
            width = min(width, listener.vara_answer_max or width)
    if MODES[mode].burst and width in WIDTHS['BURST']:
        protocol = getattr(cfg, 'protocols', {}).get(mode)
        if (protocol and protocol.options.get('burst', True) and not protocol.arqbw.endswith('FORCED')
                and answer_allowed(cfg, dial, 'burst', width)):
            yield f'BURST/{width}'
        width = min(2000, width)
    if width in WIDTHS[mode.upper()] and answer_allowed(cfg, dial, mode, width):
        yield f'{mode.upper()}/{width}'


def monitored(detection):
    from .chat_channels import REPORTS
    meta = detection.monitor or {}
    if meta.get('unproto') and meta.get('event') == 'envelope':
        from ..shrike.pchat_unproto import parse as parse_envelope, safe_text
        envelope = parse_envelope(bytes.fromhex(meta['raw']), 0, 0)
        if not envelope or envelope.check_status != 'valid' or envelope.fields[2] != b'ALL':
            return
        if envelope.type == b'5':
            from .chat_heard import envelope_heard
            if not (message := envelope_heard(envelope, 0)):
                return
            body = message.info
        elif envelope.type in (b'3', b'4') and envelope.body:
            body = envelope.body
        else:
            return
        mode, sender = 'pactor', safe_text(envelope.sender)
    elif meta.get('mailgate') in REPORTS:
        mode, sender, body = meta['mailgate'], detection.station, bytes.fromhex(meta['body'])
    else:
        return
    return mode, sender, body
