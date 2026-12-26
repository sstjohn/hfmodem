# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR-4 over a long path, from the call through the acknowledged close."""
from contextlib import ExitStack
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, spec
from hfmodem.shrike.arq import State
from hfmodem.shrike.staged_runtime import Transmission
from hfmodem.tests.shrike.test_longpath_course import FS, GATEWAY, MYCALL, _Air, _Gateway
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import declared, station
from hfmodem.tests.shrike.test_staged_runtime import Pair

SHORT = b'Hello over the long path.\r'
LONG = b'Calling over the long path.\r' * 48
REPLY = b'Your signal is clear here.\r'
CYCLE = round(1.4 * FS)


def check_course(caller, called, target, delay, cs4=False):
    def padded(tx):
        return np.pad(tx.pcm, (2400, 2400))

    assert [found.variant for _, found in p1rx.search_calls(padded(caller[0]), target)] == ['Longpath']
    i = next(n for n, tx in enumerate(caller) if tx.pcm.size < .8 * FS)
    call, request, short, following = caller[i-2:i+2]
    assert np.diff([tx.start_sample for tx in (call, request, short, following)]).tolist() == [CYCLE]*3
    packet, = p1rx.decode_p1_packets(padded(request))
    assert packet.status & 0x30 == 0x20
    assert packet.baud == (100 if cs4 else 200)
    answer, grant = [p1rx.cs_anchored(padded(tx), .05) for tx in called[i-2:i]]
    assert answer.index == (pactor1.CS_SPEED if cs4 else pactor1.CS_ACK_A)
    assert grant == p1rx.CS(pactor1.CS_ACK_A, 0, answer.sense)
    assert abs(called[i].start_sample - short.start_sample - delay - round(.925*FS)) <= round(.002*FS)

    periods = {b.start_sample - a.start_sample for a, b in pairwise(caller)
               if min(a.pcm.size, b.pcm.size) > 3 * FS}
    assert periods == {3 * CYCLE}
    long_at = next(tx.start_sample for tx in caller if tx.pcm.size > 3 * FS)
    first = next(tx for tx in called if tx.start_sample > long_at)
    assert abs(first.start_sample - long_at - delay - round(3.425*FS)) <= round(.002*FS)
    check_no_overlap(caller, called, delay)


def check_no_overlap(caller, called, delay):
    for ours, theirs in ((caller, called), (called, caller)):
        for own in ours:
            for peer in theirs:
                assert (own.unkey_sample <= peer.start_sample + delay
                        or peer.end_sample + delay <= own.key_sample), (own.start_sample, peer.start_sample)


@pytest.mark.parametrize('caller', [0, 1])
@pytest.mark.parametrize('ms', [0, 70])
def test_staged(caller, ms):
    pair = Pair(level=4, delay=ms*FS//1000)
    peer = 1 - caller
    a, b = pair.stations[caller], pair.stations[peer]
    pair.command(caller, 'connect', '!' + b.ptc.mycall)
    pair.until(lambda: all(s.ptc.protocol == spec.Protocol.PACTOR4 for s in pair.stations))
    assert all(s.ptc.arq.connect_variant == 'longpath' for s in pair.stations)
    for side, text, expected in ((caller, SHORT, SHORT), (caller, LONG, SHORT + LONG),
                                 (peer, REPLY, REPLY)):
        pair.command(side, 'data', text)
        pair.until(lambda: pair.received[1-side] == expected
                   and pair.stations[side].flow().confirmed_original == len(expected), seconds=120)
    pair.command(caller, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), seconds=90)
    assert a.ptc.arq.goodbye_acked and b.p4.reason == 'peer closed'
    assert pair.received[peer] == SHORT + LONG and pair.received[caller] == REPLY
    check_course(pair.transmissions[caller], pair.transmissions[peer], b.ptc.mycall, pair.delay)


@pytest.mark.parametrize('ms', [15, 70])
def test_lost_announcement_answer(ms):
    pair = Pair(level=4, delay=ms*FS//1000)
    caller, called = pair.stations
    pair.command(0, 'connect', '!' + called.ptc.mycall)
    pair.until(lambda: all(s.p4 for s in pair.stations))
    pair.command(0, 'data', LONG)
    pair.until(lambda: (p := called.p4.last) is not None and p.word == 'U27'
               and p.peer_control is not None and p.peer_control >= 48)
    lost, announcement = called.p4.last, caller.p4.last
    pair.muted.add(1)
    end = pair.transmissions[1][-1].end_sample + pair.delay
    pair.until(lambda: pair.sample >= end)
    pair.muted.remove(1)

    pair.until(lambda: called.p4.last is not lost)
    answer, repeat = called.p4.last, caller.p4.last
    assert answer.word == 'U27' and repeat.value == announcement.value == lost.peer_control
    assert repeat.stream_sample - announcement.stream_sample == 3 * CYCLE
    assert abs(answer.stream_sample - repeat.stream_sample - pair.delay - round(.925*FS)) <= round(.002*FS)
    pair.until(lambda: caller.flow().confirmed_original == len(LONG), seconds=120)
    pair.command(0, 'close')
    pair.until(lambda: all(s.ptc.arq.state == State.DISCONNECTED for s in pair.stations), seconds=90)
    assert caller.ptc.arq.goodbye_acked and called.p4.reason == 'peer closed'
    assert pair.received[1] == LONG
    check_no_overlap(*pair.transmissions, pair.delay)


class _Peer(_Gateway):
    def __init__(self, delay, caller):
        self.caller = caller
        super().__init__(delay, level=4)
        self.received = bytearray()

    def _note(self, ack, air):
        self.pending.extend(ack.transmissions)
        self.received.extend(ack.delivery)

    def _serve(self, s, air):
        if s.ptc.protocol != spec.Protocol.PACTOR4:
            return
        if not self.greeted and (self.caller or self.received == SHORT + LONG):
            self.greeted = True
            for text in ((SHORT, LONG) if self.caller else (REPLY,)):
                self._note(self._host('data', text), air)
        if self.caller and self.received == REPLY and not s._closing:
            self._note(self._host('close'), air)


@pytest.mark.parametrize('answer,cs4', [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize('ms', [0, 15, 40, 70])
def test_onair(monkeypatch, tmp_path, ms, answer, cs4):
    air = _Air(seconds=240.)
    air.audio += np.random.default_rng(5).normal(0, .001, air.audio.size).astype(np.float32)
    air.ours, air.gateway = [], _Peer(ms*FS//1000, answer)
    peer = air.gateway
    if cs4:
        # A CS4 call answer selects 100 Bd for the announcement.
        arq, send = peer.station.ptc.arq, peer.station.tx.send_p1_cs
        monkeypatch.setattr(peer.station.tx, 'send_p1_cs',
                            lambda index: send(pactor1.CS_SPEED if arq.caller_unread else index))
    tx, host = station(tmp_path, air, MYCALL)
    options = ['--answer', '5'] if answer else [
        '--dxcall', GATEWAY, '--connect', 'longpath', '--p4-link', '--p4-data', 'long']
    args = onair.build_parser().parse_args(['--mycall', MYCALL, '--transmit', *options])
    if answer:
        args.hold = onair.MAIL_HOLD_CYCLES
        peer._note(peer._host('connect', '!' + MYCALL), air.audio)
    else:
        args.p4_hosted = True
        onair.resolve_p4_call(args)
        onair.arm_p4_call(args, tx, host, MYCALL)
        tx.p1_status_bits45 = args.p1_status_bits45
        host.arq.p4_admitted = tx.sessrx.p4.admitted = True

    received = bytearray()
    deliver, read = host.deliver, air.read
    sent = False

    def collect(data):
        if host.protocol == spec.Protocol.PACTOR4:
            received.extend(data)
        deliver(data)

    def attend(count):
        nonlocal sent
        if host.protocol == spec.Protocol.PACTOR4:
            if not sent and (not answer or received == SHORT + LONG):
                for text in ((REPLY,) if answer else (SHORT, LONG)):
                    assert host.arq.on_host_data(text)
                sent = True
            if not answer and received == REPLY:
                host.arq.on_host_disconnect()
                air.read = read
        return read(count)

    host.deliver, air.read = collect, attend
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(onair, '_resolve_p4_queries', lambda probe: None)
    with ExitStack() as stack:
        declared(stack, air)
        onair._drive_session(args, tx=tx, host=host, sessrx=tx.sessrx, live=air, rig=None,
            dx='' if answer else GATEWAY, reply=None, outdir=tmp_path,
            identity=SimpleNamespace(cw_call=MYCALL, closing_required=lambda *a, **kw: False))
    peer.run(air.now + 6 * FS, air.audio)
    assert len(peer.sent) == len(peer.pending)
    message, reply = (received, peer.received) if answer else (peer.received, received)
    assert message == SHORT + LONG and reply == REPLY
    assert peer.station.ptc.protocol == spec.Protocol.PACTOR4
    assert tx.p4_machine.reason == ('peer closed' if answer else 'close acknowledged')
    assert peer.station.p4.reason == ('close acknowledged' if answer else 'peer closed')
    assert (peer.station.ptc if answer else host).arq.goodbye_acked
    ours = [Transmission(None, pcm, start - round(lead*FS), start, end, end)
            for (start, pcm), (_, end), lead in zip(air.ours, air.emissions, air.leads, strict=True)]
    if answer:
        check_course(peer.pending, ours, MYCALL, peer.delay)
    else:
        check_course(ours, peer.pending, GATEWAY, peer.delay, cs4)
