# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One passive receiver: s16le mono 48 kHz in, monitor records out.

Only receive primitives are constructed. No station, host server, ARQ
controller, rig interface or transmit callback is involved.
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import sys
import time
from collections import deque
from contextlib import suppress

import numpy as np

FS = 48000


def record(t, protocol, kind, *, text=None, detail='', grade='tentative', **kw):
    """One line for the monitor. ``sent`` marks a whole transmission, and holds what is
    known of it by the names of ``hfmodem.monitor.transmissions``."""
    return dict(t=float(t), modem=protocol.lower(), protocol=protocol,
                kind=kind, grade=grade, detail=detail,
                **({'text': text} if text is not None else {}), **kw)


def gateway(mode, notice, sn=None):
    if notice:
        return dict(mailgate=mode, body=notice.text().encode().hex(), sn=sn)
    return {}


def readable(data):
    """Keep arbitrary bytes recoverable without terminal control sequences."""
    return ''.join(chr(b) if 32 <= b < 127 else f'\\x{b:02x}' for b in data)


class Serial:
    def __init__(self, args):
        from hfmodem.bateleur import stream, charframe
        self.stream, self.charframe = stream, charframe
        self.standard, self.order = args.standard, args.bit_order
        self.protocol = {'110': 'MIL110', '4285': 'STANAG4285', '4529': 'STANAG4529',
                         '4539': 'STANAG4539', '39': '39TONE', '16': '16TONE'}.get(
                             self.standard, self.standard)
        self.fe = stream.FrontEnd(FS)
        choices = {
            '110': lambda: stream.Receiver110(bit_order=self.order),
            '4285': lambda: stream.Receiver4285(args.mode, bit_order=self.order),
            '4529': lambda: stream.Receiver4529(args.mode, bit_order=self.order),
            '4539': lambda: stream.Receiver4539(bit_order=self.order),
            'WBHF': lambda: stream.ReceiverWbhf(bit_order=self.order),
            '39': lambda: stream.Receiver39(args.mode, bit_order=self.order),
            '16': lambda: stream.Receiver16(args.mode, bit_order=self.order),
            'FSK': lambda: stream.ReceiverFsk(args.mode, bit_order=self.order),
        }
        self.receiver = choices[self.standard]()
        self.fmt = charframe.CharFormat.parse(args.framing) if args.framing != 'SYNC' else None
        self.deframer = None
        self.samples = 0
        self.name = args.mode or 'auto'

    def events(self, events):
        s = self.stream
        for e in events:
            if isinstance(e, s.Started):
                self.name = e.mode
                self.deframer = self.charframe.Deframer(self.fmt) if self.fmt else None
                yield record(e.at / 9600, self.protocol, 'START', detail=e.mode,
                             offset_hz=e.freq_hz)
            elif isinstance(e, s.Data):
                data = e.data
                if self.deframer:
                    data = bytes(self.deframer.push(self.charframe.unpack(data, self.order)))
                if data:
                    yield record(self.samples / FS, self.protocol, 'DATA', text=readable(data),
                                 detail=f'{self.name}: {len(data)} B; hex {data.hex()}')
            elif isinstance(e, s.Faded):
                yield record(self.samples / FS, self.protocol, 'FADE',
                             detail=f'{self.name}: signal faded, waiting for it to return')
            elif isinstance(e, s.Returned):
                yield record(self.samples / FS, self.protocol, 'RETURN',
                             detail=f'{self.name}: signal heard again')
            elif isinstance(e, s.Ended):
                yield record(self.samples / FS, self.protocol, 'END',
                             detail=f'{self.name}: {e.why}, S/N {e.snr_db:.1f} dB')

    def push(self, x, *, draining=False):
        if not draining:
            self.samples += len(x)
        bb = self.fe.push(x)
        real = self.standard in ('39', '16', 'FSK', '4529')
        return list(self.events(self.receiver.push(self.fe.audio if real else bb)))

    def flush(self):
        # Let the live receiver finish a burst crossing the last input block.
        out = self.push(np.zeros(4 * FS), draining=True)
        if hasattr(self.receiver, 'flush'):
            out += list(self.events(self.receiver.flush()))
        return out


class Modem73:
    def __init__(self):
        from hfmodem.ax25.kiss import AirChecksums
        from hfmodem.modem73 import Modem
        self.rx = Modem('NOCALL')
        self._checksums = AirChecksums()
        self.mail = None
        with suppress(ModuleNotFoundError):  # cryptography comes with hfmodem[operator]
            from hfmodem.lxmf import Monitor
            from hfmodem.lxmf.interface import unframe
            self.mail, self.unframe = Monitor(), unframe

    def push(self, x):
        rows = []
        for packet in self.rx.feed(x):
            rows.append(row := self.record(packet))
            if self.mail and row['kind'] in ('PACKET', 'AX.25'):
                self.mail.feed(self.unframe(self._checksums.strip(packet.payload))[0])
                rows += self.letters(row)
        return rows

    def letters(self, row):
        """Reticulum mail that this packet made readable, after the packet itself."""
        heard, self.mail.received = self.mail.received, []
        for msg in heard:
            letter = dict(contact=msg.mode, source=msg.source.hex(), target=msg.dest.hex(), signed=msg.verified,
                          title=msg.title.decode('utf-8', 'replace'), text=msg.content.decode('utf-8', 'replace'))
            row['sent']['detail'].setdefault('mail', []).append(letter)
            title = ''.join(c for c in letter['title'] if c.isprintable())
            text = ''.join(c for c in letter['text'] if c.isprintable() or c == '\n')
            yield record(row['t'], 'MODEM73', 'MAIL', grade='confirmed' if msg.verified else 'tentative',
                         detail=f"{msg.mode.capitalize()}  lx:{letter['source']} to lx:{letter['target']}",
                         text=f'{title}\n{text}' if title else text)

    def flush(self):
        return []

    def record(self, packet):
        from hfmodem.ax25 import heard
        from hfmodem.modem73 import MODES
        raw = self._checksums.strip(packet.payload)
        key = packet.format
        sender = packet.call
        end = round(packet.time * FS)
        detail = dict(format=key)
        sent = dict(check=True, start_is='first_symbol', end_sample=end, detail=detail, snr_db=packet.snr)
        try:
            one = heard.read(raw)
        except ValueError:
            kind = 'PROBE' if packet.probe else 'TEXT' if raw.startswith(b'M73:') else 'PACKET'
            text = readable(raw)
            sent['payload_hex'] = raw.hex()
            if packet.probe:
                detail.update(probe=packet.probe, report_db=packet.report)
        else:
            sender, kind, text = one.sender, 'AX.25', one.words()
            detail.update(frame_hex=raw.hex(), path=one.path, pid=one.frame.pid)
            sent.update(target=one.to, frame_type=one.frame.control, payload_hex=one.frame.info.hex())
        start = max(0, end - MODES[key].samples)
        return record(start / FS, 'MODEM73', kind, grade='confirmed', centre_hz=1500,
                      station=sender or '', role='sender' if sender else '', text=text,
                      detail=f'{key}  {packet.snr:+.1f} dB SNR', sent=sent,
                      monitor=dict(format=key, snr_db=packet.snr, duration=(end-start)/FS))


class Packet:
    def __init__(self, protocol, centre=None):
        from hfmodem.core.resample import FirDecimator
        self.protocol = protocol
        if protocol == 'rpr':
            from hfmodem.brubru.rx import Receiver
            self.rate = 9600
        elif protocol == 'packet':
            from functools import partial
            from hfmodem.brubru import fsk
            Receiver, self.rate = partial(fsk.Receiver, centre or fsk.CENTRE), fsk.RATE
        elif protocol == 'ale':
            from hfmodem.bateleur.ale.fsk import DualReceiver as Receiver
            self.rate = 8000
        elif protocol == 'dsc':
            from functools import partial
            from hfmodem.bateleur.dsc import fsk
            Receiver, self.rate = partial(fsk.Receiver, centre or fsk.CENTRE_HZ), fsk.FS
        elif protocol == 'flsu':
            from hfmodem.bateleur.flsu.bw5 import FS as rate, Receiver
            self.rate = rate
        elif protocol == 'hfdl':
            from functools import partial
            from hfmodem.peregrine import pdu, phy
            Receiver, self.rate = partial(phy.Receiver, pdu.whole), phy.FS
        elif protocol in ('air-selcal', 'selcal'):
            from hfmodem.peregrine.selcal import FS as rate, Receiver
            self.rate = rate
        else:
            from hfmodem.bateleur.selcall.fsk import Receiver
            self.rate = 8000
        self.rx, self.decimator = Receiver(), FirDecimator(FS, self.rate)
        if protocol in ('rpr', 'packet'):
            from hfmodem.ax25.heard import Repeats
            self.repeats = Repeats()

    def frame(self, at, raw, **more):
        """An AX.25 frame as an event: the frame itself, and any APRS report in it."""
        from hfmodem.ax25 import heard
        from hfmodem.contact.mail_carriers import ui
        one = heard.read(raw)
        more.update(gateway(self.protocol, ui(one.frame, one.sender, one.to)))
        return one, dict(raw=raw.hex(), repeat=self.repeats(raw, at), **one.facts(), **more)

    def at(self, sample):
        return round(sample * FS / self.rate)

    @staticmethod
    def sent(one, raw, **more):
        return dict(target=one.to, check=True, payload_hex=one.frame.info.hex(),
                    detail=dict(frame_hex=raw.hex()), **more)

    def records(self, rows):
        for r in rows:
            if self.protocol == 'rpr':
                for raw in r.frames:
                    one, more = self.frame(r.ref / self.rate, raw)
                    yield record(r.ref / self.rate, 'RPR', 'FRAME', text=readable(one.frame.info),
                                 detail=f'for {one.to}; {len(raw)} B; hex {raw.hex()}', grade='confirmed',
                                 station=one.sender, role='sender', centre_hz=r.centre, monitor=more,
                                 sent=self.sent(one, raw))
            elif self.protocol == 'packet':
                for raw in r.frames:
                    one, more = self.frame(r.ref / self.rate, raw, form=r.form, repaired=r.repaired)
                    yield record(r.ref / self.rate, 'PACKET', 'FRAME', text=one.words(), grade='confirmed',
                                 station=one.sender, role='sender', centre_hz=r.centre, monitor=more,
                                 sent=self.sent(one, raw, start_is='first_symbol'))
            elif self.protocol == 'selcall':
                c = r.call
                if c:
                    yield record(r.start / self.rate, 'SELCALL', c.kind.upper(),
                                 station=c.frm, role='sender',
                                 detail=f'for {c.to}; {c.text or c.number}',
                                 grade='tentative' if c.erasures or not c.parity_ok else 'confirmed',
                                 offset_hz=r.freq_hz, sent=dict(
                                     end_sample=self.at(r.end), start_is='first_symbol', target=c.to or None,
                                     check=bool(c.parity_ok and not c.erasures)))
            elif self.protocol == 'dsc':
                from hfmodem.bateleur.dsc.host import describe
                c = r.call
                yield record(r.start / self.rate, 'DSC', c.kind.upper(), station=c.frm,
                             role='sender', detail=describe(c),
                             grade='confirmed' if c.check_ok else 'tentative', offset_hz=r.freq_hz,
                             sent=dict(end_sample=self.at(r.end), start_is='first_symbol', check=bool(c.check_ok),
                                        target=c.to if isinstance(c.to, str) and c.to else None))
            elif self.protocol == 'flsu':
                from hfmodem.bateleur.flsu.host import describe
                p = r.pdu
                yield record(r.start / self.rate, 'FLSU', 'CALL' if p else 'BURST',
                             station=str(p.frm) if p else None, role='sender', detail=describe(p, r.bits),
                             grade='confirmed' if p else 'tentative', offset_hz=r.freq_hz,
                             sent=dict(end_sample=self.at(r.end), start_is='leader', check=p is not None,
                                        target=str(p.to) if p else None, detail=dict(bits=r.bits)))
            elif self.protocol == 'hfdl':
                from hfmodem.peregrine import host, pdu
                try:
                    burst = pdu.parse(r.data)
                except pdu.Bad:
                    continue
                for n, line in enumerate(host.describe(burst)):
                    yield record(r.start / self.rate, 'HFDL', type(burst).__name__.upper(), detail=line,
                                 grade='confirmed', offset_hz=r.freq_hz, **({} if n else dict(sent=dict(
                                     start_is='leader', check=bool(r.good), payload_hex=r.data.hex(),
                                     snr_db=r.snr_db))))
            elif self.protocol in ('air-selcal', 'selcal'):
                yield record(r.start / self.rate, self.protocol.upper(), 'CALL', detail=' or '.join((r.code, *r.others)),
                             grade='tentative' if r.others else 'confirmed', offset_hz=r.offset_hz,
                             sent=dict(start_is='first_symbol', text=r.code,
                                        detail=dict(or_code=list(r.others)) if r.others else None))
            else:
                from hfmodem.bateleur.ale.fsk import Received
                if isinstance(r, Received):
                    f = r.frame
                    yield record(r.start / self.rate, 'ALE', 'FRAME', station=f.caller,
                                 role='sender', detail=f'for {",".join(f.to)}; ' +
                                 '; '.join(f.amd) + f'; {f.words} words, SINAD {r.sinad_db:.1f} dB',
                                 grade='confirmed' if f.complete else 'tentative', offset_hz=r.freq_hz,
                                 sent=dict(end_sample=self.at(r.end), start_is='first_symbol',
                                            check=f.crc_ok, target=','.join(f.to) or None,
                                            text='\n'.join(f.amd) or None, snr_db=r.sinad_db))
                else:
                    yield record(r.end / self.rate, 'ALE', 'WORD', detail=str(r))

    def push(self, x):
        x = self.decimator.push(x)
        rows = self.rx.feed(x) if self.protocol in ('rpr', 'packet') else self.rx.push(x)
        return list(self.records(rows))

    def flush(self):
        out = self.push(np.zeros(3 * FS))
        finish = getattr(self.rx, 'finish', None) or getattr(self.rx, 'flush', None)
        return out + (list(self.records(finish())) if finish else [])


def called(kind, station, detail):
    """The two stations of a call whose detail starts with whom it is for."""
    if kind != 'CONNECT':
        return {}
    word, _, to = detail.partition(' ')
    return dict(caller=station, target=to.split(',')[0] if word == 'for' and not to.startswith('address ') else None)


class Data2G:
    RATE = 8000

    def __init__(self):
        from hfmodem.core.resample import FirDecimator
        from hfmodem.goshawk.station_runtime import Receiver
        self.rx = Receiver()
        self.decimator = FirDecimator(FS, self.RATE)
        self.samples = 0

    @staticmethod
    def public(r):
        from hfmodem.goshawk import messages, modes
        from hfmodem.goshawk.framing import address
        h = r.header
        if h.call is not None:
            data, check, _ = r.read(0, payload_bytes=20)
            width = h.mode.check if h.mode.frames else 24
            if check != messages.CALL_MASK % (1 << width):
                return
            call = messages.Call.parse(data)
            bits = 3 if not h.mode.frames else 5 if h.mode.band == 500 else 6
            if h.call == address(call.called, bits):
                return 'CONNECT', call.caller, f'for {call.called}'
            return
        got = messages.read_control(r, 0, 0)
        if not got or got[0].kind != 1:
            return
        ext = got[0].ext
        if 13 in ext or 16 in ext:
            data = ext.get(13, ext.get(16))
            station = messages.unpack(int.from_bytes(data[:8], 'big'), 64)
            if 16 in ext:
                return 'ID', station, ''
            if data[8] < len(modes.WIDTHS):
                return 'CQ', station, f'{modes.WIDTHS[data[8]]} Hz'
        reply = ext.get(10, b'')
        if len(reply) == 8 and reply[0] == 2 and reply[3] < len(modes.WIDTHS):
            return 'ACCEPT', '', f'{modes.WIDTHS[reply[3]]} Hz'
        if len(reply) == 5 and reply[0] == 3:
            return 'REFUSE', '', f'reason {reply[3]}'

    def push(self, x):
        y = self.decimator.push(x)
        self.samples += len(y)
        out = []
        for r in self.rx.feed(y):
            try:
                said = self.public(r)
            except ValueError:
                continue
            if said:
                kind, station, detail = said
                start = self.samples - self.rx.length + self.rx.start.at
                out.append(record(start / self.RATE, 'DATA2G', kind, station=station,
                                  role='sender' if station else '', offset_hz=r.offset,
                                  grade='confirmed', detail=f'{detail} {r.snr:+.1f} dB'.strip(),
                                  sent=dict(check=True, snr_db=r.snr, **called(kind, station, detail))))
        return out

    def flush(self):
        return self.push(np.zeros(FS // 5))


class Mercury:
    """Search the three public calling waveforms over the last burst length."""
    def __init__(self):
        from hfmodem.core.resample import FirDecimator
        from hfmodem.osprey.modem import WAVEFORMS
        from hfmodem.osprey.profile import CONTROL, NARROW, RATE, WIDE
        self.rate = RATE
        self.decimator = FirDecimator(FS, RATE)
        self.waves = [WAVEFORMS[name] for name in (CONTROL, WIDE, NARROW)]
        self.step = round(.3 * RATE)
        self.keep = max(w.mode.samples for w in self.waves) + self.step
        self.buf = np.empty(0)
        self.samples = self.due = 0

    @staticmethod
    def public(raw):
        from hfmodem.osprey import frames
        flag, session = raw[:2]
        if raw[:3] == bytes([0, 4, 0]) and not any(raw[7:]):
            return 'DISCONNECT', '', f'session {raw[3]}'
        width = frames.WIDTHS[flag & 3]
        if not width or flag & 12:
            return
        if flag >> 5 == 5:
            return 'CQ', frames.decode_call(raw[1:14]), f'{width} Hz'
        if flag >> 5 == 6 and session & 127:
            if session & 128:
                return 'ACCEPT', '', f'session {session & 127}, {width} Hz'
            return 'CONNECT', frames.decode_call(raw[4:14]), (
                f'for address {raw[2:4].hex()}, session {session}, {width} Hz')

    def scan(self):
        self.due = self.samples + self.step
        for wave in self.waves:
            window = self.buf[-(wave.mode.samples + self.step):]
            r = wave.receive(window)
            if r is None:
                continue
            try:
                said = self.public(r.payload)
            except ValueError:
                continue
            if said:
                kind, station, detail = said
                start = self.samples - len(window) + r.start
                self.buf = window[r.end:]
                return [record(start / self.rate, 'MERCURY', kind, station=station,
                               role='sender' if station else '', offset_hz=r.frequency,
                               grade='confirmed', detail=f'{detail}, {wave.mode.name} {r.snr:+.1f} dB',
                               sent=dict(check=True, snr_db=r.snr, end_sample=round(
                                   (self.samples - len(window) + r.end) * FS / self.rate),
                                   **called(kind, station, detail)))]
        return []

    def push(self, x):
        y = self.decimator.push(x)
        self.samples += len(y)
        self.buf = np.concatenate((self.buf, y))[-self.keep:]
        return self.scan() if self.samples >= self.due else []

    def flush(self):
        return self.scan()


class Aether:
    def __init__(self):
        from hfmodem.kite.receiver import Receiver
        self.rx = Receiver(FS)

    def records(self, frames):
        from hfmodem.contact.mail_carriers import datagram
        from hfmodem.kite import draft, link
        for f in frames:
            station, sent, report = '', {}, None
            try:
                c = link.read(f)
                report = datagram(c)
                sent = dict(caller=c.fields.get('caller'), target=c.fields.get('called'),
                            session=c.session or None)
                if c.kind in ('DATA', 'DATAGRAM'):
                    sent['payload_hex'] = c.body.hex()
                for field in ('call', 'caller', 'source'):
                    if field in c.fields:
                        station = c.fields.pop(field)
                        break
                kind, detail = c.kind, str(c).removeprefix(c.kind).strip()
                if kind in ('DATA', 'DATAGRAM'):
                    detail += ' ' + readable(c.body)
            except ValueError:
                kind, detail = 'FRAME', f'{len(f.payload)} bytes, hex {f.payload.hex()}'
            yield record(max(0, f.start) / draft.RATE, 'AETHER', kind, station=station,
                         **(dict(monitor=gateway('aether', report, f.snr_db)) if report else {}),
                         role='sender' if station else '', grade='confirmed', offset_hz=f.offset_hz,
                         detail=f'{f.kind} {f.snr_db:+.1f} dB {detail}'.rstrip(),
                         sent=dict(end_sample=round(f.end * FS / draft.RATE), start_is='leader',
                                    check=True, snr_db=f.snr_db, **sent))

    def push(self, x):
        return list(self.records(self.rx.feed(x)))

    def flush(self):
        return list(self.records(self.rx.flush()))


class Ion:
    def __init__(self):
        from hfmodem.kahu.receiver import Receiver
        self.rx = Receiver()

    @staticmethod
    def describe(burst):
        from hfmodem.kahu import link
        tiny = link.read_user(burst.user).tiny
        if tiny is not None:
            if tiny == 2:
                answer = link.read_answer(burst.extra)
                return 'ACCEPT', '', f'reports {answer.snr_db:+d} dB'
            if tiny in link.ACK_REPORTS:
                return 'ACK', '', ''
            kind = {link.POLL: 'POLL', link.TURN: 'TURN', link.IDLE: 'IDLE',
                    link.DISCONNECT: 'DISCONNECT', link.DISCONNECT_ACK: 'DISCONNECT_ACK'}
            return kind[tiny], '', ''
        frames = [link.read(raw) for raw in burst.frames if raw is not None]
        if not frames:
            return
        first = frames[0]
        if first.kind == link.REQUEST:
            caller, called, _ = link.read_call(first)
            return 'CONNECT', caller, f'for {called}'
        if first.kind == link.FULL_ACK:
            return 'ACK', '', 'full'
        size = sum(len(frame.payload) for frame in frames)
        count = len(burst.frames)
        return 'DATA', '', f'{len(frames)} of {count} frame{"s" if count != 1 else ""}, {size} bytes'

    @staticmethod
    def sent(burst, kind, station, detail):
        from hfmodem.kahu import link
        known = dict(end_sample=round(burst.end_s * FS), snr_db=burst.snr_db, **called(kind, station, detail))
        if burst.frames:
            known['check'] = None not in burst.frames
        if kind == 'DATA' and known['check']:
            known['payload_hex'] = b''.join(link.read(raw).payload for raw in burst.frames).hex()
        return known

    def push(self, x):
        from hfmodem.kahu import draft
        rows = []
        for burst in self.rx.feed(x):
            if burst.partial:
                continue
            try:
                said = self.describe(burst)
            except ValueError:
                continue
            if said:
                kind, station, detail = said
                signal = f'level {burst.level}, {burst.snr_db:+.1f} dB SNR'
                rows.append(record(max(0, burst.start_s), 'ION', kind, station=station,
                                   role='sender' if station else '', grade='confirmed',
                                   offset_hz=burst.freq_hz - draft.CENTRE_HZ,
                                   detail=f'{detail}, {signal}' if detail else signal,
                                   sent=self.sent(burst, kind, station, detail)))
        return rows

    def flush(self):
        return self.push(np.zeros(FS // 2))


class Sabir:
    def __init__(self):
        from hfmodem.sabir import monitor
        from hfmodem.sabir.arq.fsm import ArqConfig
        from hfmodem.sabir.arq.modem import LinkModem
        self.monitor = monitor
        self.segmenter, self.decoder = monitor.Segmenter(), LinkModem(ArqConfig())

    def records(self, bursts):
        from hfmodem.contact.mailgate import parse
        from hfmodem.sabir.sounding import hear_block
        for start, burst in bursts:
            found = hear_block(burst)
            if found and isinstance(found[0], bytes) and (report := parse('', found[0])):
                yield record(start / FS, 'SABIR', 'GATEWAY', station=report.call, text=report.text(),
                             grade='confirmed', monitor=gateway('sabir', report, found[1].snr_db))
                continue
            for e in self.monitor.decode_burst(self.decoder, start, burst):
                yield record(e.t, 'SABIR', e.kind, detail=e.text,
                             grade='tentative' if e.kind == 'DETECT' else 'confirmed')

    def push(self, x):
        return list(self.records(self.segmenter.push(x)))

    def flush(self):
        return list(self.records(self.segmenter.flush()))


class Mod110:
    """Bounded rolling recordings for the channel-bit-only MOD receiver."""
    def __init__(self):
        from hfmodem.bateleur import mod110
        from hfmodem.core.resample import FirDecimator
        self.mod = mod110
        self.decimator = FirDecimator(FS, 9600)
        self.buf = np.empty(0)
        self.base = self.samples = self.due = 0
        self.limit = int((20 + 2 * mod110.MAX_BLOCKS * mod110.BLOCK_BITS *
                          mod110.FRAME / mod110.UNKNOWN / 2400) * 9600)

    def decode(self, final=False):
        r = self.mod.receive(self.buf)
        if r is None or not final and (not (r.end_marker or r.blocks) or r.end_sample > len(self.buf) - 9600):
            return []
        out = [record((self.base + r.start_sample) / 9600, 'MOD110', 'CHANNEL-BITS',
                      detail=f'{len(r.bits)} bits, repeat {r.repeat}; '
                             'payload coding unknown; packed bits hex ' + np.packbits(r.bits).tobytes().hex())]
        cut = min(len(self.buf), r.end_sample)
        self.buf, self.base = self.buf[cut:], self.base + cut
        return out

    def push(self, x):
        y = self.decimator.push(x)
        self.buf = np.concatenate((self.buf, y))
        self.samples += len(y)
        if len(self.buf) > self.limit:
            cut = len(self.buf) - self.limit
            self.buf, self.base = self.buf[cut:], self.base + cut
        if self.samples < self.due:
            return []
        self.due = self.samples + 5 * 9600
        return self.decode()

    def flush(self):
        return self.decode(final=True)


class TimeSignal:
    """Each reading of the signal, then every second since the last confirmed one."""
    HOLD_S = 600
    DST = {'standard': 'US standard time', 'daylight': 'US daylight saving time',
           'starts today': 'US daylight saving starts today',
           'ends today': 'US daylight saving ends today'}

    def __init__(self):
        from hfmodem.melierax.reader import Reader
        self.reader = Reader(FS)
        self.heard = 0
        self.fix = None
        self.ticks = 0

    def push(self, x):
        self.heard += len(x)
        for f in self.reader.push(x):
            utc, sample = f.latest
            said = [f'{utc:%Y-%m-%d %H:%M:%S} UTC']
            said += [f'UT1 {f.dut1:+.1f} s'] if f.dut1 is not None else []
            said += [self.DST[f.dst]] if f.dst else []
            said += ['leap day this year' if calendar.isleap(utc.year) else 'no leap day this year']
            said += ['leap second this month'] if f.leap_warning else []
            yield record(sample / FS, 'WWV', 'TIME', station=f.station or '', role='sender',
                         detail='; '.join(said), grade='confirmed' if f.confirmed else 'tentative')
            if f.confirmed:
                self.fix, self.ticks = f, 0
        yield from self.tick()

    def tick(self):
        if self.fix is None:
            return
        utc, sample = self.fix.latest
        while self.ticks < self.HOLD_S:
            at = sample + (self.ticks + 1) * self.fix.period
            if at > self.heard:
                return
            self.ticks += 1
            now = utc + dt.timedelta(seconds=self.ticks)
            yield record(at / FS, 'WWV', 'CLOCK', station=self.fix.station or '', role='sender',
                         detail=f'{now:%Y-%m-%d %H:%M:%S} UTC; {self.ticks} s since the last reading',
                         grade='confirmed')

    def flush(self):
        return []


class SlotClock:
    """Place slotted signals by the clock.

    `origin` is the Unix time of the first sample. Without it the audio is live, and the time
    of a sample is the earliest its count and any recent arrival allow: a block is often
    late and never early.
    """
    RATE = 12000
    RECENT = 150

    def __init__(self, origin):
        from hfmodem.core.resample import FirDecimator
        self.decimator = FirDecimator(FS, self.RATE, cutoff=4500)
        self.origin, self.arrivals = origin, deque(maxlen=self.RECENT)
        self.samples = 0

    def begun(self):
        if self.origin is not None:
            return self.origin
        self.arrivals.append(time.time() - self.samples / FS)
        return min(self.arrivals)

    def push(self, x):
        self.samples += len(x)
        begun = self.begun()
        return self.listen(self.decimator.push(x), begun, begun + self.samples / FS)

    def origin_at_end(self):
        return self.origin if self.origin is not None else min(self.arrivals, default=0)


class Slots(SlotClock):
    """FT8 and WSPR, whose slots are told by the clock, and OHFD, which has none."""

    def __init__(self, mode, origin=None, centre=None):
        from hfmodem.harrier.slot import MODES, Anytime, Listener
        super().__init__(origin)
        self.listener = (Listener(MODES[mode], self.RATE) if mode in MODES else
                         Anytime(self.RATE, **({'centre_hz': centre} if centre else {})))
        self.told = None

    @staticmethod
    def sent(h, start):
        from hfmodem.harrier.slot import MODES
        mode = MODES[h.mode]
        known = dict(target=h.to or None, snr_db=h.snr_db, check=None if h.mode == 'wspr' else True)
        if mode.clocked:
            return dict(start_is='slot', detail=dict(late_s=h.dt_s), **known)
        from hfmodem.harrier.ohfd_message import kind, ssid
        schema, sub = kind(h.bits)
        detail = dict(schema_id=schema, ssid=ssid(h.bits), frame_hex=f'{h.bits:030X}')
        if sub is not None:
            detail['sub_id'] = sub
        return dict(kind=h.mode.upper(), start_is='first_symbol', detail=detail,
                    end_sample=round((start + mode.duration_s) * FS), **known)

    def records(self, heard, begun):
        for h in heard:
            late = '' if h.dt_s is None else f', {h.dt_s:+.1f} s'
            drift = f', drift {h.drift_hz:+.1f} Hz' if h.drift_hz else ''
            start = max(h.slot - begun, 0)
            yield record(start, h.mode.upper(), 'MESSAGE', text=h.message,
                         station=h.call, role='sender' if h.call else '',
                         detail=f'{h.snr_db:+.0f} dB{late}{drift}',
                         grade='confirmed' if h.sure else 'tentative', centre_hz=h.offset_hz,
                         monitor=dict(slot=h.slot, grid=h.grid, snr_db=h.snr_db, dt_s=h.dt_s, drift_hz=h.drift_hz,
                                      power_dbm=h.power_dbm, timed=h.timed,
                                      **(dict(bits=h.bits) if h.mode.startswith('ohfd') else {})),
                         sent=self.sent(h, start))

    def listen(self, audio, begun, now):
        heard = self.listener.push(audio, now)
        return [*self.records(heard, begun), *self.remarks()]

    def remarks(self):
        from hfmodem.harrier.slot import clock_remark
        off, told = self.listener.clock_off_s, self.told
        self.told = off
        if off is not None and (told is None or abs(off - told) > 1):
            advice = '`hfmodem clock` checks it' if self.origin is None else 'the recording may begin at another time'
            yield record(self.samples / FS, self.listener.mode.name.upper(), 'CLOCK',
                         detail=f'{clock_remark(off)}; {advice}')

    def flush(self):
        return list(self.records(self.listener.flush(), self.origin_at_end()))


class Js8(SlotClock):
    def __init__(self, origin):
        from hfmodem.harrier import js8
        super().__init__(origin)
        self.speeds = tuple(js8.SPEEDS.values())
        self.parts = {s.name: js8.Assembler(s.signal.slot_s, s.signal.spacing_hz) for s in self.speeds}
        self.done = {}
        self.keep = round((max(s.signal.slot_s for s in self.speeds) + 2) * self.RATE)
        self.audio = np.empty(0)

    def listen(self, audio, begun, now, final=False):
        from hfmodem.harrier import js8
        self.audio = np.concatenate((self.audio, audio))[-self.keep:]
        out = []
        for speed in self.speeds:
            signal = speed.signal
            step = signal.slot_s
            slot = int((now + .001) // step) - (0 if final else 1)
            parts = self.parts[speed.name]
            messages = []
            if slot > self.done.get(speed.name, slot - 1):
                self.done[speed.name] = slot
                at = slot * step
                start = len(self.audio) - round((now - at) * self.RATE)
                if len(self.audio) - max(0, start) >= .6 * signal.duration_s * self.RATE:
                    for d in js8.decode(speed, self.audio, self.RATE, start=start):
                        messages += parts.hear(at + d.dt_s, d.hz, d.snr_db, d.payload, d.flags, d.frame)
                messages += parts.expire(at)
            if final:
                messages += parts.expire(float('inf'))
            from hfmodem.contact.mail_carriers import group
            for m in messages:
                report = group(m)
                out.append(record(max(0, m.begun - begun), 'JS8', 'MESSAGE',
                                  station=m.call, role='sender' if m.call else '',
                                  **(dict(monitor=gateway('js8', report, m.snr_db)) if report else {}),
                                  text=str(m).removeprefix(f'{m.call}: '), centre_hz=m.hz,
                                  detail=f'{speed.name} {m.snr_db:+.0f} dB',
                                  grade='confirmed' if m.whole else 'tentative'))
        return out

    def flush(self):
        begun = self.origin_at_end()
        return self.listen([], begun, begun + self.samples / FS, final=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', required=True)
    p.add_argument('--standard')
    p.add_argument('--mode')
    p.add_argument('--framing', default='SYNC')
    p.add_argument('--bit-order', default='lsb')
    p.add_argument('--audio-centre', type=float)
    p.add_argument('--origin', type=float, help='Unix time of the first sample; omit for live audio')
    return p


def receiver(args):
    if args.standard:
        return Serial(args)
    if args.protocol in ('rpr', 'ale', 'selcall', 'flsu', 'hfdl', 'air-selcal', 'selcal'):
        return Packet(args.protocol)
    if args.protocol in ('dsc', 'packet'):
        return Packet(args.protocol, args.audio_centre)
    if args.protocol == 'data2g':
        return Data2G()
    if args.protocol == 'mercury':
        return Mercury()
    if args.protocol == 'aether':
        return Aether()
    if args.protocol == 'ion':
        return Ion()
    if args.protocol == 'modem73':
        return Modem73()
    if args.protocol == 'ohf2800':
        from hfmodem.contact.ohf2800_monitor import Monitor
        return Monitor()
    if args.protocol == 'js8':
        return Js8(args.origin)
    if args.protocol == 'sabir':
        return Sabir()
    if args.protocol == 'mod110':
        return Mod110()
    if args.protocol == 'cw':
        from hfmodem.monitor.cw import CwReader
        return CwReader(FS, args.audio_centre or 700)
    if args.protocol == 'rsid':
        from hfmodem.core.rsid_reader import RsidReader
        return RsidReader(FS)
    if args.protocol == 'wwv':
        return TimeSignal()
    if args.protocol in ('ft8', 'wspr', 'ohfd'):
        return Slots(args.protocol, args.origin, args.audio_centre)
    raise ValueError(f'No passive receiver for {args.protocol}')


def main(argv=None):
    args = parser().parse_args(argv)
    if args.protocol == 'ion':
        from hfmodem.kahu import tables
        try:
            tables.load()
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(str(error)) from error
    rx = receiver(args)
    def emit(rows):
        for row in rows:
            print(json.dumps(row), flush=True)
    carry = b''
    while raw := sys.stdin.buffer.read(9600):
        raw = carry + raw
        size = len(raw) // 2 * 2
        carry = raw[size:]
        emit(rx.push(np.frombuffer(raw[:size], '<i2').astype(float) / 32768))
    if carry:
        raise ValueError('Incomplete s16le sample')
    emit(rx.flush())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
