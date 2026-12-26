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

import numpy as np

FS = 48000


def record(t, protocol, kind, *, text=None, detail='', grade='tentative', **kw):
    return dict(t=float(t), modem=protocol.lower(), protocol=protocol,
                kind=kind, grade=grade, detail=detail,
                **({'text': text} if text is not None else {}), **kw)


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


class Packet:
    def __init__(self, protocol, centre=None):
        from hfmodem.core.resample import FirDecimator
        self.protocol = protocol
        if protocol == 'rpr':
            from hfmodem.brubru.rx import Receiver
            self.rate = 9600
        elif protocol == 'ale':
            from hfmodem.bateleur.ale.fsk import DualReceiver as Receiver
            self.rate = 8000
        elif protocol == 'dsc':
            from functools import partial
            from hfmodem.bateleur.dsc import fsk
            Receiver, self.rate = partial(fsk.Receiver, centre or fsk.CENTRE_HZ), fsk.FS
        elif protocol == 'hfdl':
            from functools import partial
            from hfmodem.peregrine import pdu, phy
            Receiver, self.rate = partial(phy.Receiver, pdu.whole), phy.FS
        elif protocol == 'air-selcal':
            from hfmodem.peregrine.selcal import FS as rate, Receiver
            self.rate = rate
        else:
            from hfmodem.bateleur.selcall.fsk import Receiver
            self.rate = 8000
        self.rx, self.decimator = Receiver(), FirDecimator(FS, self.rate)

    def records(self, rows):
        for r in rows:
            if self.protocol == 'rpr':
                from hfmodem.ax25.frame import parse
                for frame in r.frames:
                    decoded = parse(frame)
                    def callsign(address):
                        call = ''.join(chr(b >> 1) for b in address[:6]).strip()
                        ssid = (address[6] >> 1) & 15
                        return call + (f'-{ssid}' if ssid else '')
                    yield record(r.ref / self.rate, 'RPR', 'FRAME', text=readable(decoded.info),
                                 detail=f'for {callsign(decoded.addresses[0])}; '
                                        f'{len(frame)} B; hex {frame.hex()}', grade='confirmed',
                                 station=callsign(decoded.addresses[1]), role='sender', centre_hz=r.centre)
            elif self.protocol == 'selcall':
                c = r.call
                if c:
                    yield record(r.start / self.rate, 'SELCALL', c.kind.upper(),
                                 station=c.frm, role='sender',
                                 detail=f'for {c.to}; {c.text or c.number}',
                                 grade='tentative' if c.erasures or not c.parity_ok else 'confirmed',
                                 offset_hz=r.freq_hz)
            elif self.protocol == 'dsc':
                from hfmodem.bateleur.dsc.host import describe
                c = r.call
                yield record(r.start / self.rate, 'DSC', c.kind.upper(), station=c.frm,
                             role='sender', detail=describe(c),
                             grade='confirmed' if c.check_ok else 'tentative', offset_hz=r.freq_hz)
            elif self.protocol == 'hfdl':
                from hfmodem.peregrine import host, pdu
                try:
                    burst = pdu.parse(r.data)
                except pdu.Bad:
                    continue
                for line in host.describe(burst):
                    yield record(r.start / self.rate, 'HFDL', type(burst).__name__.upper(), detail=line,
                                 grade='confirmed', offset_hz=r.freq_hz)
            elif self.protocol == 'air-selcal':
                yield record(r.start / self.rate, 'AIR-SELCAL', 'CALL', detail=' or '.join((r.code, *r.others)),
                             grade='tentative' if r.others else 'confirmed', offset_hz=r.offset_hz)
            else:
                from hfmodem.bateleur.ale.fsk import Received
                if isinstance(r, Received):
                    f = r.frame
                    yield record(r.start / self.rate, 'ALE', 'FRAME', station=f.caller,
                                 role='sender', detail=f'for {",".join(f.to)}; ' +
                                 '; '.join(f.amd) + f'; {f.words} words, SINAD {r.sinad_db:.1f} dB',
                                 grade='confirmed' if f.complete else 'tentative', offset_hz=r.freq_hz)
                else:
                    yield record(r.end / self.rate, 'ALE', 'WORD', detail=str(r))

    def push(self, x):
        x = self.decimator.push(x)
        rows = self.rx.feed(x) if self.protocol == 'rpr' else self.rx.push(x)
        return list(self.records(rows))

    def flush(self):
        out = self.push(np.zeros(3 * FS))
        finish = getattr(self.rx, 'finish', None) or getattr(self.rx, 'flush', None)
        return out + (list(self.records(finish())) if finish else [])


class Sabir:
    def __init__(self):
        from hfmodem.sabir import monitor
        from hfmodem.sabir.arq.fsm import ArqConfig
        from hfmodem.sabir.arq.modem import LinkModem
        self.monitor = monitor
        self.segmenter, self.decoder = monitor.Segmenter(), LinkModem(ArqConfig())

    def records(self, bursts):
        for start, burst in bursts:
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


class Slots:
    """FT8 and WSPR, whose slots are told by the clock and not by the signal.

    `origin` is the Unix time of the first sample. Without it the audio is live, and the time
    of a sample is the earliest its count and any recent arrival allow: a block is often
    late and never early.
    """
    RATE = 12000
    RECENT = 150

    def __init__(self, mode, origin=None):
        from hfmodem.core.resample import FirDecimator
        from hfmodem.harrier.slot import MODES, Listener
        self.listener = Listener(MODES[mode], self.RATE)
        self.decimator = FirDecimator(FS, self.RATE, cutoff=4500)
        self.origin, self.arrivals = origin, deque(maxlen=self.RECENT)
        self.samples = 0
        self.told = None

    def begun(self):
        if self.origin is not None:
            return self.origin
        self.arrivals.append(time.time() - self.samples / FS)
        return min(self.arrivals)

    def records(self, heard, begun):
        for h in heard:
            drift = f', drift {h.drift_hz:+.1f} Hz' if h.drift_hz else ''
            yield record(max(h.slot - begun, 0), h.mode.upper(), 'MESSAGE', text=h.message,
                         station=h.call, role='sender' if h.call else '',
                         detail=f'{h.snr_db:+.0f} dB, {h.dt_s:+.1f} s{drift}',
                         grade='confirmed' if h.sure else 'tentative', centre_hz=h.offset_hz,
                         monitor=dict(slot=h.slot, grid=h.grid, snr_db=h.snr_db))

    def push(self, x):
        self.samples += len(x)
        begun = self.begun()
        heard = self.listener.push(self.decimator.push(x), begun + self.samples / FS)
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
        begun = self.origin if self.origin is not None else min(self.arrivals, default=0)
        return list(self.records(self.listener.flush(), begun))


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
    if args.protocol in ('rpr', 'ale', 'selcall', 'hfdl', 'air-selcal'):
        return Packet(args.protocol)
    if args.protocol == 'dsc':
        return Packet('dsc', args.audio_centre)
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
    if args.protocol in ('ft8', 'wspr'):
        return Slots(args.protocol, args.origin)
    raise ValueError(f'No passive receiver for {args.protocol}')


def main(argv=None):
    rx = receiver(parser().parse_args(argv))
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
