# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which modes this computer is probably fast enough for."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from io import StringIO
from math import inf
import os
import re
import sys
from textwrap import fill
from threading import Thread
import time
from types import SimpleNamespace
from typing import Callable

import numpy as np

from hfmodem.contact.slots import SHED_LOAD
from hfmodem.core.audio import BLOCKSIZE, arm_notice
from hfmodem.core.rates import CARD_RATE_HZ as RATE
from hfmodem.core.resample import for_card

BLOCK = RATE // 10
#: Each mode has this many runs, or fewer once they have taken LONG_S.
RUNS, LONG_S = 5, 4
#: Listening is timed over this much noise, or as much as is heard in LONG_S.
NOISE_S, LEAD_S = 8, 6
#: Room for the other work of a contact, and for a computer that is busier later.
SPARE = 2
#: A transmitter's noise floor, and a receiver's band noise.
FLOOR, BAND = .0005, .05

CALLS = 'N0CALL', 'N1CALL'


class Stopwatch:
    """What one run costs: scenes that each start with nothing left to do, their work as
    (when its audio was in, seconds taken), and the slowdown that every answer allows."""

    def __init__(self, clock):
        self.clock, self.work, self.allowed = clock, [], []

    def scene(self):
        self.work = []

    def do(self, arrived, work, *args, **options):
        start = self.clock()
        result = work(*args, **options)
        self.work.append((arrived, self.clock() - start))
        return result

    def answer(self, due):
        """How many times slower the computer could be and still have all the work so far
        done by `due`."""
        slower, behind = inf, 0.
        for arrived, cost in reversed(self.work):
            behind += cost
            if behind:
                slower = min(slower, max(0., due - arrived) / behind)
        self.allowed.append(slower)

    def play(self, audio, rate, hear, seconds=.1):
        """Audio as it arrives, and the time that its last sample does."""
        step = round(rate * seconds)
        for at in range(0, len(audio), step):
            end = min(at + step, len(audio))
            self.do(end / rate, hear, audio[at:end])
        return len(audio) / rate


def noise(count, level=FLOOR):
    return np.random.default_rng(0).normal(0, level, count).astype(np.float32)


def heard(audio, rate, before=.4, after=0.):
    """A transmission at a tenth of full scale, between two stretches of quiet."""
    audio = np.pad(np.asarray(audio, float), (round(before * rate), round(after * rate)))
    return (.1 * audio / np.abs(audio).max() + noise(len(audio))).astype(np.float32)


class _PacketStream:
    """One generated packet. Charge work to the samples available when it began."""

    # A 24 ms duplex delay, plus the card's scheduling notice.
    _blk = BLOCKSIZE
    key_notice = round(.024 * RATE) + arm_notice(_blk)
    settle = .040
    holdback = 0
    armed_at = keyed_at = None

    def __init__(self, audio, watch):
        from hfmodem.shrike import onair
        self.clamp_late = partial(onair._LiveInput.clamp_late, self)
        self.audio, self.watch = audio, watch
        self.pos = self.samples = 0
        watch.scene()
        self.started = watch.clock()

    def sample_now(self):
        return self.samples

    def wait_until(self, at):
        self.samples = max(self.samples, at)
        return 0.

    def read(self, count):
        return self.take_until(self.pos + count)

    def read_ready(self):
        return self.take_until(self.samples)

    def _charge(self):
        now = self.watch.clock()
        self.watch.work.append((self.pos / RATE, now - self.started))
        self.started = now

    def take_until(self, at):
        self.wait_until(at)
        start = self.pos
        if self.samples > start and self.keyed_at is None:
            self._charge()
        self.pos = self.samples
        return self.audio[start:self.pos]

    def arm(self, audio, *, at, **options):
        self.armed_at = at

    def transmit(self, audio, *, at, settle, **options):
        self._charge()
        first = at if self.armed_at is None else min(at, self.armed_at)
        self.watch.answer((first - self.key_notice) / RATE)
        self.armed_at = None
        self.keyed_at = at - round(settle * RATE)
        self.keyed_s = settle + len(audio) / RATE
        return at, at + len(audio)

    def flush_to(self, at):
        self.pos = self.samples = at


def _pactor(watch, protocol, packet, *, level=1, long=False):
    from hfmodem.shrike import onair, p3frame, pactor2, placement, rxfront
    from hfmodem.shrike.arq import IRS
    from hfmodem.shrike.ptc import PtcHost
    from hfmodem.shrike.spec import Protocol

    # RadioTx hands every burst to the in-memory stream, including the armed reply.
    tx = onair.RadioTx(SimpleNamespace(ptt=None, key_failure=lambda: None), transmit=True,
                       record_audio=False, outdir=None, settle=_PacketStream.settle)
    host = PtcHost(peer=tx, mycall=CALLS[0])
    host.arq.on_host_listen(True)
    host.arq.role, host.arq.dxcall = IRS, CALLS[1]
    host.arq._enter_connected()
    host.protocol = protocol
    host.arq.cycle_long = long
    host.arq.speed_level = level
    rx = tx.sessrx = onair._SessionRx(host)
    start = RATE // 10
    audio = heard(packet, RATE, start / RATE, .2)
    call = SimpleNamespace(variant='Normal', inverted=False)
    grid = onair._called_grid(start, call, tx.settle, offset_n=round(onair.TX_OFFSET_S * RATE))
    grid.follow(protocol)
    grid.regear(long)
    slot = grid.ticks - 1
    tx.aim(grid, slot)
    # The preceding packet fixed the phase one cycle before this one.
    previous = start - grid.cycle_n
    if protocol == Protocol.PACTOR3:
        tx.defer_p3_cs = True
        tx.p3_control_waveform = 'current'
        phase = previous + (placement.protocol_config().pulse().size - 1) // 2
        tx.reply_clock = onair.ReplyClock(entry_phase=phase)
        rx.sync.packet_level = level
        frame = rxfront.Event(phase / RATE, 'packet', '', protocol=protocol,
                              packet=(level, 0x20, b'', True), cycle_long=long)
        rx._note_p3_frame(frame, phase + p3frame.DATA_OFFSET * rxfront.SPS)
    elif protocol == Protocol.PACTOR2:
        grid.note_p2_packet(previous + pactor2.pulse_lead())

    host.arq.begin_receive_opportunity()
    rx.new_cycle()
    slot = onair._p3_place_reply(grid, tx, slot)
    boundary = tx.aim(grid, slot)
    settle = round(tx.settle * RATE)
    tx.live = live = _PacketStream(audio, watch)
    with onair._receive_gc():
        tx.arm_p3_reply()
        read = onair._read_hold(
            live, grid, tx, host, rx, slot, boundary, tx.key_instant(grid, slot), audio[:0], 0,
            settle, prefix=audio[:0], prefix_at=0, flowing=True, quiet=False, listen=False,
            args=SimpleNamespace(replay=True), h=1, final_listen=False)
        if protocol == Protocol.PACTOR3:
            window = onair._regrid(live, grid, tx, host, rx, read.slot, read.whole, read.seg_start,
                                   settle, long_crc=read.long_crc)
            onair._p3_qualify_presence(rx, grid, tx, window.audio, window.origin, long_crc=window.crc_reply)
            host.arq.settle_peer_presence(elapsed_ticks=grid.ticks)
            host.tick(elapsed_ticks=grid.ticks, cycle_ticks=grid.ticks)
            tx.emit_pending_cs()
    if not rx.frame_seen or live.keyed_at is None:
        raise RuntimeError(f'{protocol} did not read and answer its packet')


def pactor1(watch):
    from hfmodem.shrike import pactor1
    from hfmodem.shrike.spec import Protocol
    for baud in (100, 200):
        _pactor(watch, Protocol.PACTOR1, pactor1.packet_signal(b'the quick', baud, lead_s=0))


def pactor2(watch):
    from hfmodem.shrike import pactor2
    from hfmodem.shrike.spec import Protocol
    for path in (pactor2.PATHS[0], pactor2.PATHS_LONG[-1]):
        field = pactor2.packet_field(bytes(path.crc_bytes - 3), 0, path)
        _pactor(watch, Protocol.PACTOR2, pactor2.data_burst(field, path),
                level=path.level + 1, long=path in pactor2.PATHS_LONG)


def pactor3(watch):
    from hfmodem.shrike import onair, placement
    from hfmodem.shrike.spec import SPEED_LEVELS, Protocol
    for long, level in ((False, max(SPEED_LEVELS)), (True, max(onair._SessionRx.P3_LONG_RESERVE_S))):
        speed = SPEED_LEVELS[level]
        data = bytes(speed.payload_long if long else speed.payload_short)
        packet = placement.link_packet(level, data, 0x21, long_cycle=long)
        _pactor(watch, Protocol.PACTOR3, packet, level=level, long=long)


def pactor4(watch):
    from hfmodem.shrike import onair, p4longrates, p4longtx, p4oracle, p4turn
    from hfmodem.shrike.p4budget import LongDeadline
    from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver

    top = max(p4longrates.LEVELS)
    packet = p4longtx.long_packet(bytes(p4longrates.geometry(top).data_bytes), 0, speedlevel=top)
    audio = heard(packet, RATE, .1, .1)
    onset = RATE // 10
    rx = P4Receiver(RATE, admitted=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, onset, .33, p4turn.CYCLE[p4turn.Kind.LONG], 0.)
    lead = onair._prekey_lead(_PacketStream, round(_PacketStream.settle * RATE))
    deadline = LongDeadline(RATE, onset, lambda: 0, lead_s=lead / RATE, answer_s=p4turn.LONG_ANSWER_S,
                            notice_s=_PacketStream.key_notice / RATE)
    watch.scene()
    early = onset + round(.845 * RATE)
    watch.do(early / RATE, rx.read_partial, audio[:early], 0, deadline=early)
    watch.do(early / RATE, rx.read_window, audio[:early], 0, whole=True)
    for seconds, read in ((p4oracle.LONG_HEAD_S, rx.prepare_long_head), (3.230, rx.prepare_sf8)):
        end = onset + round(seconds * RATE)
        watch.do(end / RATE, read, audio[:end], 0)
    end = onset + round(3.300 * RATE)
    records = watch.do(end / RATE, rx.read_window, audio[:end], 0, whole=True)
    if not any(r.observation.frame is not None for r in records):
        raise RuntimeError('PACTOR-4 did not read its packet')
    watch.answer(deadline.work.sample_deadline / RATE)


def vara(width, watch):
    from hfmodem.kestrel.arq import phy
    from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd
    from hfmodem.kestrel.vara import vara_arq
    asks_again = (vara_arq._BW500_QUERY_FIRST_S if width == 500
                  else vara_arq._WIDE_FINAL_QUERY_S['initiator'])
    top = phy.TOP[str(width)]
    for level in (5, top):
        body = bytes(phy.FRAME_BYTES[str(width)][level] - 2)
        audio = heard(phy.render_level((body,), width, level, VB6Rnd(1)), RATE, after=.05)
        # The end can come just after the last look that was too early.
        watch.scene()
        watch.do(0, phy.decode_level, audio[:-RATE // 5], width, level)
        watch.do(0, phy.decode_level, audio, width, level)
        watch.answer(asks_again)


def ardop(frames, watch):
    from hfmodem.besra.arq.session import ArqSession
    from hfmodem.besra.frame import frame as F
    from hfmodem.besra.phy.demodulator import Demodulator
    from hfmodem.besra.phy.modulator import render_frame
    from hfmodem.besra.radio import RollingDecoder
    ack = len(render_frame(0xFF)) / 12000
    for name in frames:
        kind, frame = next((k, f) for k, f in F.FRAMES.items() if f.name == name + '.E')
        payload = bytes(frame.carriers * frame.k)
        rx = RollingDecoder(Demodulator(), lambda *_: None)
        audio = heard(for_card(render_frame(kind, payload), 12000), RATE)

        def hear(block):
            rx.push(block)
            rx.pump()
        watch.scene()
        end = watch.play(np.concatenate((audio, noise(RATE // 2))), RATE, hear) - .5
        watch.answer(end + ArqSession(CALLS[0], None, None)._data_interval - ack)


def burst(width, watch):
    from hfmodem.besra.burst import formats, stream, waveform, wire
    from hfmodem.besra.burst.receiver import BurstReceiver
    session, rate = 0x1234, formats.SAMPLE_RATE
    densest = max(stream._CARRIER_IDS[width], key=lambda f: formats.format_at(f, width).payload)
    for fid in (densest, 37):
        fmt = formats.format_at(fid, width)
        count = next(n for n in range(4, 0, -1) if n == 1 or fmt.seconds(n) <= stream.KEYING_S)
        words = [wire.word_bits(wire.pack_data(fmt, wire.DataWord(
            n * fmt.payload, bytes(fmt.payload), index=n, count=count), session)) for n in range(count)]
        value = 0 if fmt.long_word else fid & 31 | count - 1 << 5
        rx, at = BurstReceiver(width, session), 0

        def hear(block):
            nonlocal at
            rx.push(block, at)
            at += len(block)
        audio = 32768 * heard(waveform.render(fmt, session, value, words, shape=True), rate, after=.5)
        watch.scene()
        end = watch.play(audio, rate, hear) - .5
        watch.answer(end + stream._LATE_S)


def contact(module, width, form, late, watch):
    """A call and a message between two of the modem's own sessions, its data in one form.
    The called one is timed, and `late` is how long after its time an answer is still good."""
    Pipe = import_module(f'hfmodem.{module}.staged_pipe').PipeOwner
    ends = [Pipe(str(width), mine, theirs, True, 'OFF', hold_mode=form)
            for mine, theirs in (CALLS, CALLS[::-1])]
    message, received = noise(150).tobytes(), b''
    at, audio, linked, answered = 0, [np.zeros(0)] * 2, set(), False

    def turn(end, now, samples):
        events = []
        for stage in ('COMPLETE', 'TX-COMPLETE', 'RX'):
            events += end.stage(now, stage, samples if stage == 'RX' else None)
        if end is ends[0] and now == 0:
            events += end.host(now, 0, 'connect', CALLS[1])
        elif end is ends[0] and len(linked) == 2 and end.sequence == 1:
            events += end.host(now, 1, 'send', message)
        return events + end.stage(now, 'TIMERS', None)

    while not answered:
        if at > 60 * RATE:
            raise RuntimeError(f'{module} did not finish its message')
        told = turn(ends[0], at, audio[0]), watch.do(at / RATE, turn, ends[1], at, audio[1])
        linked |= {i for i in (0, 1) if any(line.startswith('CONNECTED') for line in told[i])}
        if len(linked) == 2 and 'PTT ON' in told[1]:
            watch.answer(at / RATE + late(ends[0].session))
            answered = received == message
        received += b''.join(bytes.fromhex(line[5:]) for line in told[1] if line.startswith('DATA:'))
        events = [e.next_event_sample() for e in ends]
        stop = max(at + 1, min([at + BLOCK, *(e for e in events if e is not None)]))
        sent = []
        for end in ends:
            out = noise(stop - at)
            for tx in end.transmissions:
                piece = tx.pcm[max(0, at - tx.start_sample):stop - tx.start_sample]
                out[:len(piece)] += piece
            end.consumed = stop
            sent.append(out)
        audio, at = sent[::-1], stop


def mercury_late(session):
    from hfmodem.osprey.profile import CONTROL, MODES
    return MODES[CONTROL].delay


def data2g_late(session):
    from hfmodem.goshawk.receive import SYNC_SAMPLES
    return session._reply_wait() - SYNC_SAMPLES / 8000


def aether_late(session):
    from hfmodem.kite.draft import SLACK_S
    return SLACK_S


def ion_late(session):
    from hfmodem.kahu import session as ion
    return ion._window(session.level) - ion.TURNAROUND_S - max(ion._ONE_FRAME_S[session.level], 1.8)


def hear_modem73():
    from hfmodem.modem73 import Modem
    return Modem(CALLS[1]).feed


def modem73(watch):
    from hfmodem.modem73.session import Session
    now = 0.
    caller, answer = [Session(lambda: now, randrange=lambda n: 0) for _ in CALLS]
    caller.call(*CALLS)
    caller.due()
    now = 1.
    audio = heard(caller.due().samples(), RATE)
    answer.calls, answer.listen = CALLS[1:], True
    feed = hear_modem73()
    def receive(x):
        for packet in feed(x):
            answer.heard(packet)
    end = watch.play(audio, RATE, receive)
    now = end + 1
    answer.due()
    now += .55
    reply = watch.do(end + 1, answer.due)
    if not reply:
        raise RuntimeError('MODEM73 did not answer')
    watch.do(end + 1, reply.samples)
    watch.answer(end + 1.3)


def hear_ohf2800():
    from hfmodem.aplomado.receiver import Receiver
    return Receiver().feed


def ohf2800(width, watch):
    from hfmodem.aplomado import wave
    from hfmodem.aplomado.receiver import Receiver
    from hfmodem.aplomado.session import Driver, Session

    caller = Session(narrow=width == 500)
    caller.call(*CALLS)
    caller.due(0.)
    turn = caller.due(1.)
    audio = heard(turn.burst.samples(wave), RATE, after=.2)
    answer = Session(calls=CALLS[1:], listening=True)
    driver = Driver(answer, Receiver(), lambda: end + .68)
    end = watch.play(audio, RATE, driver.feed) - .2
    reply = watch.do(end + .68, driver.due)
    if not reply:
        raise RuntimeError('OHF 2800 did not answer')
    watch.do(end + .68, reply.burst.samples, wave)
    watch.answer(end + 1.)


def packet(kind, watch):
    from hfmodem.ax25.connected import Connection
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.brubru import fsk, rx, tx, waveform
    station = Connection(CALLS[0], lambda *_: None)
    frame = ui_frame(*CALLS, bytes(range(32, 127)) * 2 + bytes(station.max_info - 190))
    if kind == 'robust':
        sounds, receiver = [tx.transmit([frame], level)[0].audio for level in (0, 1)], rx.Receiver
    else:
        sounds, receiver = [fsk.modulate(fsk.line(frame))], fsk.Receiver
    for audio in sounds:
        watch.scene()
        end = watch.play(heard(audio, waveform.RATE, after=.5), waveform.RATE, receiver().feed) - .5
        watch.answer(end + station.t2)


def js8(watch):
    from hfmodem.harrier import js8_modem
    from hfmodem.harrier.js8 import SPEEDS, decode, waveform
    from hfmodem.harrier.js8_message import pack
    for speed in SPEEDS.values():
        signal = speed.signal
        audio = noise(round(signal.slot_s * RATE), BAND)
        at = round(signal.start_s * RATE)
        for hz in range(600, 2600, 200):
            sound = .1 * waveform(speed, *pack(f'TEST {hz}', CALLS[1], dense=speed.dense)[0], hz, RATE)[:len(audio) - at]
            audio[at:at + len(sound)] += sound
        watch.scene()
        watch.do(0, decode, speed, audio, RATE)
        watch.answer(signal.slot_s - signal.duration_s - js8_modem._LATE_S - js8_modem._LEAST_S)


def sitor(watch):
    from hfmodem.lanner import arq, arqmodem
    link = arq.Link()
    modem = arqmodem.Modem(link, lambda *_: None, lead=0, turn=0)
    audio = arqmodem.burst(arq.OVER)
    for cycle in range(5):
        at, ear = cycle * arqmodem.CYCLE, arqmodem.Ear()

        def answer():
            ear.push(at, heard(audio, RATE, 0, .01))
            ear.read(at + arqmodem.RAMP, 3, 0.)
            arqmodem.burst((arq.CS1,))
        watch.do(at / RATE, answer)
        watch.answer((at + modem.room) / RATE)


def hear_pactor():
    from hfmodem.shrike.live import RollingRx
    return RollingRx(lambda event: None).push


def hear_pipe(module, width):
    end = import_module(f'hfmodem.{module}.staged_pipe').PipeOwner(str(width), *CALLS, True, 'OFF')
    at = 0

    def hear(audio):
        nonlocal at
        at += len(audio)
        end.consumed = at
        for stage in ('COMPLETE', 'TX-COMPLETE', 'RX', 'TIMERS'):
            end.stage(at, stage, audio if stage == 'RX' else None)
    return hear


def hear_ardop():
    from hfmodem.besra.phy.demodulator import Demodulator
    from hfmodem.besra.radio import RollingDecoder
    rx = RollingDecoder(Demodulator(), lambda *_: None)

    def hear(audio):
        rx.push(audio)
        rx.pump()
    return hear


def hear_at(rate, feed, scale=1):
    from hfmodem.core.resample import FirDecimator
    down = FirDecimator(RATE, rate)
    return lambda audio: feed(scale * down.push(audio))


def hear_burst(*widths):
    from hfmodem.besra.burst.monitor import BurstMonitor
    return hear_at(12000, BurstMonitor(widths).feed, 32768)


def hear_packet(kind):
    from hfmodem.brubru import fsk, rx, waveform
    return hear_at(waveform.RATE, (rx if kind == 'robust' else fsk).Receiver().feed)


def hear_js8():
    from hfmodem.harrier.js8 import SPEEDS, decode
    slots = {s: round(s.signal.slot_s * RATE) for s in SPEEDS.values()}
    kept, at = noise(max(slots.values()), BAND), 0

    def hear(audio):
        nonlocal kept, at
        kept, at = np.concatenate((kept[len(audio):], audio)), at + len(audio)
        for speed, slot in slots.items():
            if (at + slot // 2) % slot < len(audio):
                decode(speed, kept[-slot:], RATE)
    return hear


def hear_sabir():
    from hfmodem.sabir.arq import ArqConfig, LinkModem
    from hfmodem.sabir.monitor import Segmenter
    from hfmodem.sabir.offair import to_analytic
    receiver = LinkModem(ArqConfig(callsign=CALLS[1], bandwidth_hz=500))
    receiver.fsm.on_host_listen(True)
    segmenter = Segmenter()

    def hear(audio):
        for _, burst in segmenter.push(audio):
            receiver.on_air(to_analytic(burst))
        return receiver
    return hear


def sabir(watch):
    from hfmodem.sabir.arq import ArqConfig, LinkModem
    from hfmodem.sabir.offair import to_real
    caller = LinkModem(ArqConfig(callsign=CALLS[0], bandwidth_hz=500))
    caller.fsm.on_host_connect(CALLS[1])
    audio = heard(to_real(caller.outbox[0]), RATE, after=.5)
    watch.scene()
    end = watch.play(audio, RATE, hear_sabir())
    watch.answer(end + caller.fsm.cfg.turnaround_s)


def hear_sitor():
    from hfmodem.lanner import arq, arqmodem
    link = arq.Link(('12345',))
    modem = arqmodem.Modem(link, lambda *_: None, lead=0, turn=0)
    at = 0

    def hear(audio):
        nonlocal at
        modem.feed(at, audio)
        modem.advance()
        at += len(audio)
    return hear


@dataclass(frozen=True)
class Row:
    mode: str
    form: str
    exchange: Callable
    listen: Callable

    @property
    def name(self):
        return f'{self.mode} {self.form}'.strip()


ROWS = (
    Row('PACTOR-1', '', pactor1, hear_pactor),
    Row('PACTOR-2', '', pactor2, hear_pactor),
    Row('PACTOR-3', '', pactor3, hear_pactor),
    Row('PACTOR-4', '', pactor4, hear_pactor),
    Row('VARA', '500 Hz', partial(vara, 500), partial(hear_pipe, 'kestrel.host', 500)),
    Row('VARA', '2300 Hz', partial(vara, 2300), partial(hear_pipe, 'kestrel.host', 2300)),
    Row('VARA', '2750 Hz', partial(vara, 2750), partial(hear_pipe, 'kestrel.host', 2750)),
    Row('ARDOP', '500 Hz', partial(ardop, ('4FSK.500.100', '16QAM.500.100')), hear_ardop),
    Row('ARDOP', '2000 Hz', partial(ardop, ('4FSK.2000.600', '16QAM.2000.100')), hear_ardop),
    Row('ARDOP Burst', '500 Hz', partial(burst, 500), partial(hear_burst, 500)),
    Row('ARDOP Burst', '2000 Hz', partial(burst, 2000), partial(hear_burst, 500, 2000)),
    *(Row(mode, f'{width} Hz', partial(contact, module, width, form, late), partial(hear_pipe, module, width))
      for mode, module, forms, late in (
          ('Mercury', 'osprey', {500: 'QAM16N2', 2300: 'QAM64C2', 2750: 'QAM64C2W'}, mercury_late),
          ('Data2G', 'goshawk', {500: 'rec-39', 2300: 'rec-29'}, data2g_late),
          ('Aether HF', 'kite', {500: 'QAM64-5/6', 2300: 'QAM64-5/6'}, aether_late),
          ('Ion HF', 'kahu', {2450: 'Normal-64QAM-5/6'}, ion_late))
      for width, form in forms.items()),
    *(Row('OHF 2800', f'{width} Hz', partial(ohf2800, width), hear_ohf2800) for width in (500, 2800)),
    Row('MODEM73', '2400 Hz', modem73, hear_modem73),
    Row('JS8', '', js8, hear_js8),
    Row('Robust Packet', '', partial(packet, 'robust'), partial(hear_packet, 'robust')),
    Row('HF packet', '', partial(packet, 'plain'), partial(hear_packet, 'plain')),
    Row('SITOR-A', '', sitor, hear_sitor),
    Row('Sabir', '500 Hz', sabir, hear_sabir),
)

VERDICTS = 'yes', 'probably', 'maybe', 'no'


def verdict(headrooms, memory=0.):
    """`memory` is the share of the computer's that the mode takes."""
    if max(headrooms) < 1 or memory > 1:
        return 'no'
    if min(headrooms) < 1 or memory > .5:
        return 'maybe'
    return 'yes' if min(headrooms) >= SPARE else 'probably'


def load(listeners, clock):
    """The share of the time there is that these take, all listening to the same noise."""
    band = noise((LEAD_S + NOISE_S) * RATE, BAND)
    blocks = [band[at:at + BLOCK] for at in range(0, len(band), BLOCK)]
    hears = [listen() for listen in listeners]
    warm = LEAD_S * RATE // BLOCK
    for hear in hears:
        for block in blocks[:warm]:
            hear(block)
    began, count = clock(), 0
    for count, block in enumerate(blocks[warm:], 1):
        threads = [Thread(target=hear, args=(block,)) for hear in hears[1:]]
        for thread in threads:
            thread.start()
        hears[0](block)
        for thread in threads:
            thread.join()
        if clock() - began > LONG_S and count >= 10:
            break
    return (clock() - began) / (count * BLOCK / RATE)


def measure(row, idle, clock):
    """How many times faster than it needs to be the computer is, in each of several runs,
    or in one that is far too slow."""
    row.exchange(Stopwatch(clock))
    began, found = clock(), []
    while len(found) < 2 or len(found) < RUNS and clock() - began < LONG_S:
        watch = Stopwatch(clock)
        row.exchange(watch)
        found.append(min([1 / idle if idle else inf, *watch.allowed]))
        if found[-1] < .5:
            break
    return found


def leave_out(together, loads):
    """The heaviest modes, until what is left of the load fits."""
    each = together / sum(loads.values())
    out = []
    for name in sorted(loads, key=loads.get, reverse=True):
        if together <= SHED_LOAD:
            break
        together -= each * loads[name]
        out.append(name)
    return out


def memory():
    """(The most this program has used, what the computer has), in bytes."""
    if sys.platform == 'win32':
        import ctypes as C
        from ctypes import wintypes as W
        kernel = C.WinDLL('kernel32')
        kernel.GetCurrentProcess.restype = W.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = W.HANDLE, C.c_void_p, W.DWORD
        # PROCESS_MEMORY_COUNTERS: two DWORDs, then the peak working set; MEMORYSTATUSEX:
        # two DWORDs, then the physical memory.
        used, whole = (C.c_size_t * 9)(), (C.c_ulonglong * 8)()
        kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), used, C.sizeof(used))
        C.cast(whole, C.POINTER(W.DWORD))[0] = C.sizeof(whole)
        kernel.GlobalMemoryStatusEx(whole)
        return used[1], whole[1]
    import resource
    used = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (used if sys.platform == 'darwin' else 1024 * used,
            os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))


def busy():
    """The share of the processors that other programs keep, where the system tells."""
    return os.getloadavg()[0] / os.cpu_count() if hasattr(os, 'getloadavg') else 0.


def speed(headrooms):
    low, high = (f'{int(10 * k) / 10:g}' if k < 10 else f'{min(100, k):.0f}'
                 for k in (min(headrooms), max(headrooms)))
    return f'{low} times' if low == high else f'{low} to {high} times'


def listed(names):
    return ' and '.join(filter(None, (', '.join(names[:-1]), names[-1])))


def by_mode(rows):
    """Row names with the widths of one mode together."""
    widths = {}
    for row in rows:
        widths.setdefault(row.mode, []).append(row.form.removesuffix(' Hz'))
    return [f'{mode} {"/".join(each)} Hz' if any(each) else mode for mode, each in widths.items()]


def say(text):
    print(fill(text, 78))


def report(clock=time.perf_counter, rows=ROWS, memory=memory, busy=busy):
    others = busy()
    print('Each mode reads signals made here, against the time that it has to answer in.\n'
          'Nothing is sent. This takes a minute or two.\n')
    if others > .5:
        print('Other programs are keeping this computer busy, which makes these results\n'
              'worse. Run it again when they are done.\n')
    base, whole = memory()
    found, idle, listening = {}, {}, {}
    for row in rows:
        print(f'{row.name:21}', end='', flush=True)
        before = memory()[0]
        with redirect_stdout(StringIO()):
            if row.listen not in idle:
                idle[row.listen] = load([row.listen], clock)
            headrooms = measure(row, idle[row.listen], clock)
        share = (base + memory()[0] - before) / whole
        found[row.name] = verdict(headrooms, share)
        if found[row.name] != 'no':
            listening[re.sub(r'-\d', '', row.mode)] = row.listen
        print(f'{found[row.name]:11}{speed(headrooms)} the speed it needs' + ('; short of memory' if share > .5 else ''))
    print()
    for word, line in zip(VERDICTS, ('This computer can do', 'It can probably do', 'It may manage',
                                     'It is too slow for')):
        given = [row for row in rows if found[row.name] == word]
        if given:
            say(f'{line} {listed(by_mode(given))}.')
    if len(listening) > 1:
        with redirect_stdout(StringIO()):
            together = load(listening.values(), clock)
        alone = Counter()
        for mode, listen in listening.items():
            alone[mode.removesuffix(' Burst')] += idle[listen]
        out = leave_out(together, alone)
        say(f'To listen in the others all at once, leave out {listed(out)}.' if out else
            'It can listen in every mode that it can do, all at once.')
    used = memory()[0]
    say(f'All of this took {used / 2**30:.1f} GB of memory; the computer has {whole / 2**30:.0f} GB.')
    return found


def parser():
    return argparse.ArgumentParser(
        prog='console computer',
        description='Say which modes this computer is probably fast enough for. '
                    'Needs no radio or sound card, and sends nothing.')


def main(argv):
    parser().parse_args(argv)
    report()
    return 0
