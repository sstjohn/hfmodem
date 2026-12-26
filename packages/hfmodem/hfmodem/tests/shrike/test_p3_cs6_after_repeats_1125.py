# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A CS6 over a packet the peer asked for again settles it only provisionally.

VE3KPG 40 m 2026-11-25 13:43Z (arm 6a1fc445). Our last data field, SL3 long
seq=3 162 B status 0x03 (log:977), drew three repeat requests (log:989, :1006,
:1022), then CS6 (log:1037-1038). We took the CS6 as its acknowledgement,
settled all 623 bytes (log:1053) and went short with an idle seq=0 (log:1046).
VE3KPG answered CS6 to every copy, 35 retained (log:1070-1663), at 0 bit
errors and never a CS5, then fell silent; our retries ended in QRT.

Two CS6s in a row over our short copies of the same counter release it: the
next counter goes out idle, the field stays unconfirmed, and later CS6s are
held over the idle (`arq.P3_CS6_TAIL_ECHOES`). Only ordinary silence/refusal
exhaustion starts automatic teardown. The byte and credit invariants below
apply both while waiting and after that teardown.

W6IDS 80 m 2026-11-17 06:25Z (log:518-602) and WS8EOC 80 m 2026-11-25 01:45Z
(log:505-596) sent the same kind of CS6 and did take the counter: a distinct
CS1 came after two and three held CS6s. Those settle late and restore nothing.
"""
import pytest

from hfmodem.shrike import arq, onair, placement, spec
from hfmodem.tests.shrike.p3_arq_support import control
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle, keyed, recorded, scene

VE3KPG = '20261125T134316Z'
W6IDS = '20261117T062500Z'
WS8EOC = '20261125T014521Z'


def finite_scene(*args, **kwargs):
    host, seam = scene(*args, **kwargs)
    emit = seam.send_packet
    # A short SL3 packet cannot carry the whole 162-byte long tail. This
    # replay must report actual emission, rather than an unlimited fake seam.
    seam.send_packet = lambda sl, payload, status, **kw: emit(
        sl, payload[:placement.SPEED_PATHS[sl].crc_bytes - 3], status, **kw)
    seam.send_long_packet = lambda sl, payload, status: emit(
        sl, payload[:placement.LONG_PATHS[sl].crc_bytes - 3], status)
    return host, seam


def ve3kpg(**cfg):
    words, fields = recorded(VE3KPG, 977, 1150)
    assert [cs for _, cs in words] == [1, 1, 1] + [6] * 7
    assert [f[1:] for f in fields] == [(3, 3, 0, 162)] * 4 + [(3, 0, 6, 0)] * 7
    host, seam = finite_scene('VE3KPG', sl=3, seq=3, sent=162, queued=0, **cfg)
    return host, seam, words


def test_ve3kpg_1343_cs6_echoes_release_the_tail_unconfirmed():
    host, seam, words = ve3kpg()
    a = host.arq
    original = seam.frames[0][2]
    for _, cs in words:
        cycle(host, cs)
        assert not a.terminal_pending
        assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    # Two short copies draw the same CS6, then the next counter goes out idle
    # and the rest of the recorded CS6s are held over it.
    assert keyed(seam) == ([(3, 3, 162)] * 4 + [(3, 3, 59)] * arq.P3_CS6_TAIL_ECHOES
                           + [(3, 0, 0)] * 5)
    assert a._inflight.seq == 0 and a._inflight.payload == b''
    assert a._qrt_keyed is None
    assert a.transfer_unconfirmed['field'] == original
    assert a.payload_ledger.unconfirmed == original
    assert any('2 CS6s over our retries -> next counter' in line for line in host.log_lines)
    assert not any('the CS6 did not take' in line for line in host.log_lines)
    control(host, 3)
    assert a.state == arq.State.CONNECTED and a.role == arq.IRS
    assert not a.terminal_pending
    assert a.transfer_unconfirmed['field'] == original
    assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0


def six_cs6_close():
    host, seam, words = ve3kpg()
    original = seam.frames[0]
    for _, cs in words:
        cycle(host, cs)
    # CS6 no longer closes a live peer. Preserve the QRT-ACK/CS3 credit tests
    # by exhausting the ordinary silence budget, at its exact existing bound.
    for _ in range(host.arq.cfg.max_retries):
        host.tick()
        assert not host.arq.terminal_pending
        assert host.arq.transfer_unconfirmed['field'] == original[2]
        assert host.arq.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    host.tick()
    assert host.arq.terminal_pending
    assert host.arq.transfer_unconfirmed['field'] == original[2]
    assert host.arq._inflight is host.arq._qrt_keyed
    assert host.arq._inflight.status & spec.STATUS_QRT
    return host, original


def assert_unconfirmed_close(host, original):
    a = host.arq
    sl, status, payload = original
    assert a.state == arq.State.DISCONNECTED
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    retained = a.transfer_unconfirmed
    assert (retained['sl'], retained['status'], retained['counter']) == (sl, status, status & 3)
    assert retained['field'] == retained['host_unconfirmed'] == payload
    assert retained['suffix'] == b''
    assert retained['host_accepted'] == len(payload)
    assert retained['host_confirmed'] == a.payload_ledger.confirmed == 0


def test_six_held_cs6s_qrt_ack_keeps_provisional_bytes_unconfirmed():
    host, original = six_cs6_close()
    assert host.arq._inflight.status == 0x98
    cycle(host, 1)
    assert host.arq._inflight.status == 0x99 and not host.arq.goodbye_acked
    cycle(host, 2)
    assert host.arq.goodbye_acked
    assert_unconfirmed_close(host, original)


def test_six_held_cs6s_cs3_keeps_provisional_bytes_unconfirmed():
    host, original = six_cs6_close()
    control(host, 3)
    assert host.arq.role == arq.IRS
    assert host.arq.tx_acked_bytes == host.sent_total == 0
    assert host.arq._p3_unsettled is None
    host.tick(elapsed_ticks=arq.GOODBYE_CYCLES + 1)
    assert_unconfirmed_close(host, original)


def test_ack_after_nine_held_cs6s_settles_both_packets_once():
    host, seam = scene('W6IDS', sl=2, seq=3, sent=23, queued=51, long_cycle=False)
    a = host.arq
    a.cfg.long_cycle = True
    cycle(host, 1)
    cycle(host, 6)
    packet = a._inflight
    frame = seam.frames[-1]
    assert packet.seq == 0 and len(packet.payload) == 51
    for _ in range(9):
        cycle(host, 6)
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
        assert a._inflight is packet
        assert (packet.sl, packet.status, packet.payload) == seam.frames[-1] == frame
        assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    cycle(host, 1)
    assert a.state == arq.State.CONNECTED and a._p3_unsettled is None
    assert a._inflight.seq == 1 and a._inflight.payload == b''
    assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 23 + 51
    assert a.payload_ledger.confirmed == 23 + 51 and not a.payload_ledger.unconfirmed


def test_held_cs6s_retain_provisional_field_before_inflight_and_queue():
    host, seam = scene('VE3KPG', sl=3, seq=3, sent=276, queued=300)
    a = host.arq
    original = seam.frames[0][2]
    cycle(host, 1)
    cycle(host, 6)
    packet, queued = a._inflight.payload, bytes(a._outbuf)
    assert packet and queued
    for _ in range(arq.P3_CS6_CLOSE_REPEATS - 1):
        cycle(host, 6)
        assert not a.terminal_pending
    cycle(host, 6)
    assert a._inflight is a._qrt_keyed and a._inflight.status & spec.STATUS_QRT
    assert a._inflight.status == 0x98
    cycle(host, 1)
    assert a._inflight.status == 0x99 and not a.goodbye_acked
    cycle(host, 2)
    assert a.state == arq.State.DISCONNECTED and a.goodbye_acked
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    retained = a.transfer_unconfirmed
    assert retained['field'] == original
    assert retained['suffix'] == packet + queued
    assert retained['host_unconfirmed'] == original + packet + queued
    assert retained['host_confirmed'] == a.payload_ledger.confirmed == 0


def test_repeated_trial_cs6_with_restore_off_never_uses_cs4_recovery(monkeypatch):
    host, seam = scene('VE3KPG', sl=2, seq=3, sent=116, queued=400,
                       p3_cs4_parity=False)
    a = host.arq
    assert not a.cfg.p3_cs6_restore
    cycle(host, 4)
    trial = a._inflight
    assert trial.seq == 0 and trial.trial_from == 2
    cycle(host, 2)
    assert a._inflight is trial and trial.copies == 1 and trial.trial_from == 2
    with monkeypatch.context() as refused:
        refused.setattr(seam, 'send_packet', lambda *args, **kwargs: arq.REFUSED)
        refused.setattr(seam, 'send_long_packet', lambda *args, **kwargs: arq.REFUSED)
        cycle(host, 6)
    packet = a._inflight
    assert packet.seq == 1 and packet.offered and packet.sent_sl is None
    assert a._p3_unsettled is trial and not a.cycle_long
    frames, queued, next_seq = list(seam.frames), bytes(a._outbuf), a._next_seq
    control(host, 2)
    assert a._inflight is packet and a._p3_unsettled is trial
    assert a.speed_level == 3 and not a.cycle_long
    assert a._next_seq == next_seq and bytes(a._outbuf) == queued
    assert seam.frames == frames and a.tx_acked_bytes == 116


def test_repeat_then_cs5_then_cs6_still_leaves_the_field_provisional():
    host, seam = finite_scene('VE3KPG', sl=3, seq=3, sent=162, queued=0)
    a = host.arq
    packet = a._inflight
    cycle(host, 1)
    assert packet.copies == 1
    cycle(host, 5)
    assert a._inflight is packet and packet.sl == 2 and packet.copies == 0
    payload = packet.payload
    cycle(host, 6)
    assert a._p3_unsettled is packet
    assert a.tx_acked_bytes == host.sent_total == 0
    assert a._inflight.seq == 0 and not a.cycle_long
    following = a._inflight.payload
    # Class B P3-DESC-1217: after the c3 CS5 reset, c0 has request 1.
    cycle(host, 2)
    assert a._p3_unsettled is None
    assert a.tx_acked_bytes == host.sent_total == len(payload) + len(following)


def test_cs6_restore_config_and_flag_default_off():
    assert arq.ArqConfig().p3_cs6_restore is False
    assert arq.ArqConfig(p3_cs6_restore=True).p3_cs6_restore is True
    parser = onair.build_parser()
    assert parser.parse_args([]).p3_cs6_restore is False
    assert parser.parse_args(['--p3-cs6-restore']).p3_cs6_restore is True


def test_ve3kpg_1343_restore_option_does_not_rewind_tail_or_revert_cycle():
    host, seam, words = ve3kpg(p3_cs6_restore=True)
    for _, cs in words[:-1]:
        cycle(host, cs)
    assert keyed(seam) == [(3, 3, 162)] * 4 + [(3, 3, 59)] * 2 + [(3, 0, 0)] * 4
    assert not host.arq.cycle_long
    assert host.arq.tx_acked_bytes == 0
    assert not any('the CS6 did not take' in line for line in host.log_lines)


def test_ve3kpg_1343_short_retries_retain_original_field_byte_for_byte():
    host, seam, words = ve3kpg(p3_cs6_restore=True)
    a = host.arq
    sl, status, payload = seam.frames[0]
    for n, (_, cs) in enumerate(words):
        cycle(host, cs)
        if n < 3 + arq.P3_CS6_TAIL_ECHOES:  # three requests, the first CS6, its echoes
            packet = a._inflight
            assert (packet.sl, packet.status, packet.payload) == (sl, status, payload)
            assert a.transfer_unconfirmed is None
        else:
            retained = a.transfer_unconfirmed
            assert (retained['sl'], retained['status'], retained['field']) == (sl, status, payload)
        assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
        assert a.payload_ledger.unconfirmed == payload
        assert bytes(a._outbuf) == b''
        assert not a.terminal_pending
    assert len(payload) == 162
    assert [frame[2] for frame in seam.frames[4:]] == (
        [payload[:59]] * arq.P3_CS6_TAIL_ECHOES + [b''] * 5)
    control(host, 3)
    assert a.state == arq.State.CONNECTED and a.role == arq.IRS
    assert not a.terminal_pending
    a.on_host_abort()
    assert_unconfirmed_close(host, (sl, status, payload))


@pytest.mark.parametrize('restore', [False, True])
@pytest.mark.parametrize('exhaustion', ['silence', 'maxerror', 'refusal'])
def test_ve3kpg_1343_restore_option_cannot_buy_a_second_recovery_budget(
        restore, exhaustion, monkeypatch):
    host, seam, words = ve3kpg(p3_cs6_restore=restore)
    a = host.arq
    original = seam.frames[0]
    for _, cs in words:
        cycle(host, cs)
        assert a.payload_ledger.unconfirmed == original[2] and not a._outbuf
        assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
        assert not a.terminal_pending
    idle = a._inflight
    assert idle.seq == 0 and idle.payload == b''
    assert sum('P3 CS6 tail seq=3: short retry' in line for line in host.log_lines) == 2

    if exhaustion == 'maxerror':
        a.cfg.host_error_limit = 30
    elif exhaustion == 'refusal':
        # MAXError=255 disables air timeout, never the independent refusal bound.
        a.cfg.host_error_limit = 255
        monkeypatch.setattr(seam, 'send_packet', lambda *args, **kwargs: arq.REFUSED)
    charged = 30 if exhaustion == 'maxerror' else a.cfg.max_retries + 1
    # Refusal begins after the last actual emission: the first slot attempts
    # (and refuses) a repeat; the following slots charge those refusals.
    slots = charged + (exhaustion == 'refusal')
    for slot in range(1, slots):
        host.tick()
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
        assert a._inflight is idle and not a._outbuf
        assert a.payload_ledger.unconfirmed == original[2]
        assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
        if exhaustion == 'refusal':
            assert a._refused_cycles == slot - 1
        else:
            assert idle.retries == slot
    host.tick()
    assert a.terminal_pending
    # Refusal exhaustion schedules QRT; the next slot builds its first packet.
    assert a.state == (arq.State.CONNECTED if exhaustion == 'refusal'
                       else arq.State.DISCONNECTING)
    assert a.transfer_unconfirmed['field'] == original[2]
    assert a.payload_ledger.unconfirmed == original[2]
    assert a.tx_acked_bytes == host.wire_sent_total == host.sent_total == 0
    if exhaustion == 'refusal':
        assert a._refused_cycles == charged and a._host_air_errors == 0
    else:
        assert idle.retries == charged
        if exhaustion == 'maxerror':
            assert a._host_air_errors == charged
    assert sum('P3 CS6 tail seq=3: short retry' in line for line in host.log_lines) == 2
    assert not any('the CS6 did not take' in line for line in host.log_lines)
    # Exhaustion must also finish, rather than acquire another recovery budget.
    closed_at = {'silence': 14, 'maxerror': 31, 'refusal': 22}[exhaustion]
    for _ in range(closed_at - slots - 1):
        host.tick()
        assert a.state == arq.State.DISCONNECTING
    host.tick()
    assert_unconfirmed_close(host, original)


def test_restore_with_data_in_flight_settles_once_and_requeues_in_fifo_order():
    host, seam = scene('VE3KPG', sl=3, seq=3, sent=276, queued=300,
                       p3_cs6_restore=True)
    original = seam.frames[0]
    cycle(host, 1)
    cycle(host, 6)
    q = host.arq._inflight
    assert q.seq == 0 and q.payload
    pending = q.payload + bytes(host.arq._outbuf)
    for _ in range(arq.P3_CS6_UNSETTLED_REPEATS):
        cycle(host, 6)
    assert seam.frames[-1] == original
    assert host.arq.tx_acked_bytes == 0
    assert bytes(host.arq._outbuf) == pending
    cycle(host, 2)
    assert host.arq.tx_acked_bytes == len(original[2])
    assert host.arq._p3_unsettled is None
    next_packet = host.arq._inflight
    assert next_packet.seq == 0
    assert next_packet.payload.startswith(q.payload)
    assert next_packet.payload + bytes(host.arq._outbuf) == pending
    cycle(host, 1)
    assert host.arq.tx_acked_bytes == len(original[2]) + len(next_packet.payload)
    assert seam.frames[-1][1] & spec.STATUS_SEQ == 1
    assert next_packet.payload + seam.frames[-1][2] + bytes(host.arq._outbuf) == pending


def test_w6ids_0625_cs6_after_repeats_settles_on_the_next_ack_and_restores_nothing():
    words, fields = recorded(W6IDS, 508, 610)
    assert [cs for _, cs in words] == [1, 1, 6, 6, 6, 1]
    assert [f[1:] for f in fields] == ([(2, 3, 0, 23)] * 3 + [(2, 0, 0, 51)] * 3
                                       + [(2, 1, 6, 0)])
    host, seam = scene('W6IDS', sl=2, seq=3, sent=23, queued=51, long_cycle=False)
    host.arq.cfg.long_cycle = True
    for _, cs in words[:-1]:
        cycle(host, cs)
    assert host.arq.tx_acked_bytes == 0
    cycle(host, words[-1][1])
    assert keyed(seam) == [(2, 3, 23)] * 3 + [(2, 0, 51)] * 3 + [(2, 1, 0)]
    assert host.arq.tx_acked_bytes == 23 + 51
    assert not any('did not take' in line for line in host.log_lines)


def test_ws8eoc_0145_cs6_after_a_repeat_settles_on_the_next_ack_and_restores_nothing():
    words, fields = recorded(WS8EOC, 491, 603)
    assert [cs for _, cs in words] == [1, 6, 6, 6, 6, 1]
    assert [f[1:] for f in fields] == ([(1, 1, 0, 5)] * 2 + [(1, 2, 0, 36)] * 4
                                       + [(1, 3, 0, 36)])
    host, seam = scene('WS8EOC', sl=1, seq=1, sent=5, queued=200, long_cycle=False)
    host.arq.cfg.long_cycle = True
    for _, cs in words[:-1]:
        cycle(host, cs)
    assert host.arq.tx_acked_bytes == 0
    cycle(host, words[-1][1])
    assert keyed(seam) == [(1, 1, 5)] * 2 + [(1, 2, 36)] * 4 + [(1, 3, 36)]
    assert host.arq.tx_acked_bytes == 5 + 36
    assert seam.frames[-1][1] & spec.STATUS_SEQ == 3
    assert not any('did not take' in line for line in host.log_lines)
