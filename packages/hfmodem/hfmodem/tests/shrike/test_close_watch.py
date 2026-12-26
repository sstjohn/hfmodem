# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Peer closing slots on the retired link."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, pactor1, pactor2, placement, rxfront, spec
from hfmodem.shrike.station_runtime import _apply_level
from hfmodem.tests.shrike.test_long_sl1 import linked
from hfmodem.tests.shrike.test_p2_peer_opened_1223 import attended, drive, end
from hfmodem.tests.shrike.test_p3_clean_shutdown_1002 import link
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared
from hfmodem.tests.shrike.test_p4_robust_callee_1222 import Duplex, lost

P1, P2, P3 = spec.Protocol.PACTOR1, spec.Protocol.PACTOR2, spec.Protocol.PACTOR3
STEP = 60000


def watch(protocol, bursts, *, abort=False, long=False, changeover=False, sl=1):
    host, tx = linked(role=arq.IRS)
    host.protocol = protocol
    phase = 6000
    reply = phase + (50400 if protocol == P1 else 44400)
    tx.settle = .075
    tx.sessrx = onair._SessionRx(host)
    words = []
    tx.send_cs = lambda word, **kw: words.append(word)
    tx.send_p1_cs = tx.send_p2_cs = tx._render_p3_control = words.append
    tx.slots_used.append(0)
    tx.tx_audio_start = reply
    tx.raster = SimpleNamespace(protocol=protocol, slot_n=STEP,
                                _p1_peer=(phase, 0), _p2_peer=(phase, 0),
                                _p3_peer=(phase, 0, STEP, 0))
    tx.aim = lambda grid, slot: setattr(tx, 'boundary', reply + slot * STEP)
    noise = np.random.default_rng(19).normal(0, .003, STEP * 10)
    for i, burst in enumerate(bursts, 1):
        if burst is not None:
            start = phase + STEP * i - (0 if protocol == P1 else 960)
            noise[start:start+len(burst)] += burst

    def read(end):
        start, live.pos = live.pos, end
        if abort:
            host.arq.on_host_abort()
        return noise[start:end]

    tx.live = live = SimpleNamespace(pos=reply + 6500, take_until=read)
    payload = pactor1.qrt_field("W9SSJ", 200) if protocol == P1 else b''
    packet = (0 if protocol == P1 else sl, 0x81, payload, True)
    if changeover:
        packet = (1, 0x80, b'bye', True)
    host.on_rx_event(rxfront.Event(
        phase / onair.FS, 'packet', '', protocol=protocol, packet=packet,
        cycle_long=long, baud=200 if protocol == P1 else None, breakin=changeover))
    assert host.arq.state == arq.State.DISCONNECTED and len(words) == 1
    received = bytes(host.channel(host.ptchn).rx)
    tx.watch_close()
    assert host.arq.close_watch is None and host.arq.state == arq.State.DISCONNECTED
    assert bytes(host.channel(host.ptchn).rx) == received
    if changeover:
        assert received == b'bye'
    return words, round((live.pos - reply) / STEP)


@pytest.mark.parametrize('protocol', [P2, P3])
def test_caller_answers_every_qrt_after_two_lost_answers(tmp_path, protocol):
    turn, owned = threading.Condition(), threading.local()
    near, far = Duplex(turn, seconds=60), Duplex(turn, seconds=60)
    near.far, far.far = far, near
    tx, host = end(tmp_path, near, 'W9SSJ')
    caller_tx, caller = end(tmp_path, far, 'K7ABC')
    host.grant_pactor2 = True
    if protocol == P3:
        for modem, station in ((tx, host), (caller_tx, caller)):
            station._store('MYLEVEL', '3')
            _apply_level(station, modem)

    request = b'K7ABC here, any mail?\r'

    def offer():
        caller.arq.on_host_data(request)
        caller.arq.on_host_over()

    # Keep the turn long enough for the break-in to age out of the guard.
    attended(near, [(lambda: request in b''.join(host.heard),
                     lambda: host.arq.on_host_data(b'73 from W9SSJ, goodbye.\r')),
                    (lambda: host.arq.role == arq.ISS, host.arq.on_host_disconnect)])
    attended(far, [(lambda: caller.arq.state == arq.State.CONNECTED, offer)])
    answers = []

    def channel(burst):
        watch = caller.arq.close_watch
        qrt = watch.qrt if watch else caller._rx_qrt
        if qrt is not None:
            answers.append((qrt.protocol, far.bursts[-1]))
            if len(answers) <= 2:
                return lost(burst)
        return burst

    far.damage = dict.fromkeys(range(1, far.limit // STEP + 1), channel)

    def run(bench, sender, station):
        owned.bench = bench
        try:
            station.enable_owner()
            station.set_listen(True)
            if bench is near:
                call = onair._await_call(near, host.mycall, 8)
                return drive(tmp_path, sender, station, bench, called=call)
            far._advance(onair.FS)
            far.flush()
            caller.arq.on_host_connect(caller.mycall, host.mycall)
            return drive(tmp_path, sender, station, bench, started=True)
        finally:
            bench.finish()

    with ExitStack() as stack, ThreadPoolExecutor(max_workers=2) as pool:
        declared(stack, SimpleNamespace(sample_now=lambda: owned.bench.now))
        called = pool.submit(run, near, tx, host)
        calling = pool.submit(run, far, caller_tx, caller)
        assert called.result() == calling.result() == 0

    assert host.arq.goodbye_acked
    assert [mode for mode, _ in answers] == [protocol] * 3
    for start, (_, reply) in zip(near.bursts[-3:], answers):
        assert start < reply < start + STEP
    assert caller_tx.raster.protocol == P1


@pytest.mark.parametrize('protocol', [P2, P3])
def test_marker_and_its_repeat_get_the_other_word(protocol):
    words, cycles = watch(protocol, [placement.terminal_packet(header_bit=0, swapped=s)
                                     for s in (False, True)])
    assert words == [1, 0, 0] and cycles == 3


@pytest.mark.parametrize('protocol', [P1, P2, P3])
def test_repeated_qrt_gets_the_original_word(protocol):
    if protocol == P1:
        burst = pactor1.packet_signal(pactor1.qrt_field("W9SSJ", 200), 200,
                                      qrt=True, lead_s=0)
    elif protocol == P2:
        path = pactor2.PATHS[0]
        burst = pactor2.data_burst(pactor2.packet_field(b'', 0x81, path), path)
    else:
        burst = placement.link_packet(1, b'', 0x81)
    words, cycles = watch(protocol, [burst])
    assert words == [words[0]] * 2 and cycles == 3


@pytest.mark.parametrize('protocol', [P1, P2, P3])
def test_noise_and_missing_marker(protocol):
    words, cycles = watch(protocol, [])
    assert len(words) == 1 and cycles == 2


def test_single_lost_marker():
    assert watch(P3, [None, placement.terminal_packet(header_bit=0)]) == ([1, 0], 3)


def test_changeover_qrt_repeats_without_redelivery():
    bursts = [placement.changeover_packet(b'bye', 0x80), placement.terminal_packet(header_bit=1)]
    assert watch(P3, bursts, changeover=True) == ([0, 0, 1], 3)


def test_wrong_bit_wrong_slot_echo_and_ordinary_field():
    wrong = placement.terminal_packet(header_bit=1)
    late = np.pad(placement.terminal_packet(header_bit=0), (3000, 0))
    assert watch(P3, [wrong, late]) == ([1], 2)
    echo = placement.control_burst(1, tail=False, swapped=None)
    assert watch(P3, [echo, placement.link_packet(1, b'', 2)]) == ([1], 2)


def test_watch_bound_and_abort():
    bursts = [placement.terminal_packet(header_bit=0)] * 9
    assert watch(P3, bursts) == ([1] + [0] * 8, 8)
    assert watch(P3, bursts, abort=True) == ([1], 0)


@pytest.mark.parametrize('protocol', [P1, P2])
@pytest.mark.parametrize('late', [False, True])
def test_both_closing_let_the_new_sender_send_qrt(protocol, late):
    sender, _ = link(arq.IRS)
    receiver, peer = link()
    receiver.protocol = sender.protocol = protocol
    speed = 0 if protocol == P1 else 1
    sender.arq.on_host_disconnect()
    if not late:
        receiver.arq.on_host_disconnect()
    sender.tick()
    change = sender.arq._inflight
    assert change.breakin and not change.status & spec.STATUS_QRT
    receiver.arq.on_rx_packet(speed, b'', change.status, True, breakin=True, protocol=protocol)
    if late:
        receiver.arq.on_host_disconnect()
    receiver.tick()
    assert receiver.arq.role == arq.IRS and not peer.keyed_bursts
    sender.arq.on_rx_cs(arq.CS_ACK)
    sender.tick()
    qrt = sender.arq._inflight
    assert not qrt.breakin and qrt.status & spec.STATUS_QRT
    receiver.arq.on_rx_packet(speed, b'', qrt.status, True, protocol=protocol)
    assert receiver.arq.state == arq.State.DISCONNECTED
    sender.arq.on_rx_cs(arq.CS_ACK)
    assert sender.arq.goodbye_acked


def test_qrt_crossing_unconfirmed_p2_changeover_is_answered():
    host, peer = link(arq.IRS)
    host.protocol = P2
    a = host.arq
    a.on_host_disconnect()
    host.tick()
    assert a.unconfirmed_breakin
    a.on_rx_packet(1, b'', spec.STATUS_QRT | a._expected_seq, True, protocol=P2)
    assert a.state == arq.State.DISCONNECTED and not a.goodbye_acked
    assert peer.controls == [arq.CS_ACK]


@pytest.mark.parametrize('protocol', [P2, P3])
@pytest.mark.parametrize('sl', [1, 2, 3, 4])
def test_long_qrt_can_repeat_before_short_marker(protocol, sl):
    if protocol == P2:
        path = pactor2.PATHS_LONG[sl - 1]
        repeat = pactor2.data_burst(pactor2.packet_field(b'', 0x81, path), path)
    else:
        repeat = placement.link_packet(sl, b'', 0x81, long_cycle=True)
    bursts = [repeat, None, None, placement.terminal_packet(header_bit=0)]
    assert watch(protocol, bursts, long=True, sl=sl) == ([1, 1, 0], 5)


@pytest.mark.parametrize('protocol', [P1, P2])
def test_close_reclaims_a_turn_that_never_ends(protocol):
    host, _ = link()
    host.protocol = protocol
    speed = 0 if protocol == P1 else 1
    a = host.arq
    a.on_rx_packet(speed, b'', 0, True, breakin=True, protocol=protocol)
    a.on_host_disconnect()
    for seq in range(1, 8):
        a.on_rx_packet(speed, b'x', seq % 4, True, protocol=protocol)
        host.tick()
        if a.role == arq.ISS:
            break
    assert seq > 1 and a.role == arq.ISS and a._inflight.breakin
    a.on_rx_cs(arq.CS_ACK)
    host.tick()
    assert a._inflight.status & spec.STATUS_QRT


CLOSE_RASTERS = [(P1, 1), (P2, 1), (P2, arq.LONG_TICKS)]


def _closing_station(protocol, ticks):
    host, peer = link()
    host.protocol = protocol
    host.arq.cycle_long = ticks == arq.LONG_TICKS
    host.arq.on_host_disconnect()
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
    assert host.arq.said_goodbye and peer.last[2] & spec.STATUS_QRT
    return host, peer


@pytest.mark.parametrize('protocol,ticks', CLOSE_RASTERS)
@pytest.mark.parametrize('kind', ['heads', 'counter', 'body'])
def test_only_the_first_of_successive_breakins_gets_a_free_turn(protocol, ticks, kind):
    host, peer = _closing_station(protocol, ticks)
    a = host.arq
    for cycle in range(arq.GOODBYE_CYCLES + 1):
        if kind != 'counter':
            a.on_rx_cs(arq.CS_BREAKIN)
        if kind != 'heads':
            # A changeover can restart at zero even when its field changes.
            payload = bytes([65 + cycle]) if kind == 'body' else b''
            status = cycle % 4 if kind == 'counter' else 0
            a.on_rx_packet(0 if protocol == P1 else 1, payload, status, True,
                           breakin=True, protocol=protocol)
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
        assert peer.controls == [arq.CS_REQUEST if kind == 'heads' else arq.CS_ACK]
        if cycle == arq.GOODBYE_CYCLES:
            assert a.state == arq.State.DISCONNECTED and not a.goodbye_acked
            assert len(peer.keyed_bursts) == arq.GOODBYE_CYCLES
        else:
            assert a.state == arq.State.DISCONNECTING
            assert a.role == (arq.IRS if cycle == 0 else arq.ISS)
            assert len(peer.keyed_bursts) == cycle + 1
            if cycle:
                assert peer.last[3] and not peer.last[2] & spec.STATUS_QRT


@pytest.mark.parametrize('protocol', [P1, P2])
@pytest.mark.parametrize('late', [False, True])
def test_lost_changeover_ack_leaves_room_for_qrt(protocol, late):
    host, peer = link() if late else _closing_station(protocol, 1)
    host.protocol = protocol
    a = host.arq
    speed = 0 if protocol == P1 else 1
    for copy in range(2):
        a.on_rx_cs(arq.CS_BREAKIN)
        a.on_rx_packet(speed, b'RMS', 0, True, breakin=True, protocol=protocol)
        if late and not copy:
            a.on_host_disconnect()
        host.tick()
        assert a.role == arq.IRS
        assert peer.controls == [arq.CS_ACK] * (copy + 1)
    assert bytes(host.channel(host.ptchn).rx) == b'RMS'
    a.on_rx_packet(speed, b'', 0x81, True, protocol=protocol)
    assert a.state == arq.State.DISCONNECTED
    assert peer.controls == [arq.CS_ACK] * 3
    assert not any(breakin for _, _, _, breakin in peer.keyed_bursts)


@pytest.mark.parametrize('protocol', [P1, P2])
@pytest.mark.parametrize('refusal', [arq.REFUSED, arq.UNKEYED])
@pytest.mark.parametrize('pending', [False, True])
def test_unkeyed_changeover_ack_does_not_release_the_wait(protocol, refusal, pending):
    host, peer = _closing_station(protocol, 1)
    send = peer.send_cs
    result = arq.Completion() if pending else refusal
    peer.send_cs = lambda word: result
    for seq in range(3):
        host.arq.on_rx_packet(0 if protocol == P1 else 1, b'', seq, True,
                              breakin=True, protocol=protocol)
        if pending and not seq:
            result.resolve(refusal)
        host.tick()
        peer.send_cs = send
        assert host.arq.role == (arq.IRS if seq < 2 else arq.ISS)
    assert peer.controls == [arq.CS_ACK]


@pytest.mark.parametrize('protocol,ticks', CLOSE_RASTERS)
def test_same_cs3_spends_the_wait_without_renewing_it(protocol, ticks):
    host, peer = _closing_station(protocol, ticks)
    a = host.arq
    for elapsed in range(0, 4, ticks):
        a.on_rx_packet(0 if protocol == P1 else 1, b'', 0, True, breakin=True, protocol=protocol)
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
        assert a.role == arq.IRS
        assert peer.controls == [arq.CS_ACK] * (elapsed // ticks + 1)
    a.on_rx_packet(0 if protocol == P1 else 1, b'', 0, True, breakin=True, protocol=protocol)
    host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
    assert a.unconfirmed_breakin and len(peer.keyed_bursts) == 2


@pytest.mark.parametrize('protocol', [P1, P2])
def test_second_head_with_first_readable_body_gets_its_ack(protocol):
    host, peer = _closing_station(protocol, 1)
    a = host.arq
    a.on_rx_cs(arq.CS_BREAKIN)
    host.tick()
    a.on_rx_cs(arq.CS_BREAKIN)
    a.on_rx_packet(0 if protocol == P1 else 1, b'', 0, True, breakin=True, protocol=protocol)
    host.tick()
    assert a.role == arq.IRS and peer.controls == [arq.CS_REQUEST, arq.CS_ACK]
    assert len(peer.keyed_bursts) == 1


def _peer_cycle(a, protocol, ticks, traffic, cycle):
    speed = 0 if protocol == P1 else 1
    if traffic in ('fresh', 'repeat'):
        body = bytes([65 + cycle]) if traffic == 'fresh' else b''
        a.on_rx_packet(speed, body, 0, True, breakin=True, protocol=protocol)
    elif traffic != 'quiet':
        status = cycle % 4
        if traffic == 'offer':
            status |= spec.STATUS_CHANGEOVER
        if ticks == arq.LONG_TICKS:
            status |= spec.STATUS_LONG_CYCLE
        a.on_rx_packet(speed, b'', status, True, protocol=protocol)


@pytest.mark.parametrize('protocol,ticks', CLOSE_RASTERS)
@pytest.mark.parametrize('yielded', [False, True])
@pytest.mark.parametrize('traffic,as_sender,after_yield', [
    ('fresh', 6, (6, 7, 7)),
    ('repeat', 8, (11, 16, 4)),
    ('idle', 6, (9, 12, 4)),
    ('offer', 6, (8, 12, 4)),
    ('quiet', 6, (11, 12, 4)),
])
def test_close_deadline_from_host_disconnect(protocol, ticks, yielded, traffic, as_sender, after_yield):
    host, peer = link()
    host.protocol = protocol
    a = host.arq
    a.cycle_long = ticks == arq.LONG_TICKS
    if yielded:
        _peer_cycle(a, protocol, ticks, 'repeat', 0)
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
    a.on_host_disconnect()
    # Count the placement tick and the tick that retires the link.
    deadline = after_yield[CLOSE_RASTERS.index((protocol, ticks))] if yielded else as_sender
    for cycle in range(1, deadline + 1):
        if yielded or cycle > 1:
            _peer_cycle(a, protocol, ticks, traffic, cycle)
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
        assert (a.state == arq.State.DISCONNECTED) == (cycle == deadline)
    assert peer.keyed_bursts and not a.goodbye_acked


@pytest.mark.parametrize('protocol,ticks', CLOSE_RASTERS)
@pytest.mark.parametrize('traffic', ['fresh', 'repeat', 'idle', 'offer', 'quiet'])
def test_last_placement_cannot_extend_the_answer_deadline(protocol, ticks, traffic):
    host, peer = link()
    host.protocol = protocol
    a = host.arq
    a.cycle_long = ticks == arq.LONG_TICKS
    a.on_host_disconnect()
    last = arq.GOODBYE_PLACE_TICKS // ticks - 1
    deadline = last + arq.GOODBYE_CYCLES + 1
    if traffic != 'fresh':
        deadline += arq.BREAKIN_GOODBYE_CYCLES
    for cycle in range(1, deadline + 1):
        peer.refuse = cycle < last
        _peer_cycle(a, protocol, ticks, 'repeat' if cycle == 1 else traffic, cycle)
        host.tick(elapsed_ticks=ticks, cycle_ticks=ticks)
        assert bool(peer.keyed_bursts) == (cycle >= last)
        assert (a.state == arq.State.DISCONNECTED) == (cycle == deadline)


@pytest.mark.parametrize('protocol', [P1, P2])
def test_repeated_cs3_uses_one_answer_cycle_before_a_new_breakin(protocol):
    host, peer = _closing_station(protocol, 1)
    a = host.arq
    for cycle, body in enumerate((b'A', b'A', b'B', b'C', b'D'), 1):
        a.on_rx_packet(0 if protocol == P1 else 1, body, 0, True, breakin=True, protocol=protocol)
        host.tick()
        assert (a.state == arq.State.DISCONNECTED) == (cycle == 5)
    assert peer.controls == [arq.CS_ACK, arq.CS_ACK]
    assert [b for _, _, _, b in peer.keyed_bursts] == [False, True, True]
