# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Robust and ordinary P3 entry feed the same connected ARQ decisions."""
import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.p3_arq_support import calling_station, grant, cs_event
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _robust_host


def entries():
    normal, _ = calling_station()
    normal.on_rx_event(grant())
    robust = _robust_host()
    assert robust.enter_robust_bridge()
    assert robust.take_bridge_grant()
    for host in (normal, robust):
        host.tick()
    return normal, robust


def control(host, cs):
    host.on_rx_event(cs_event(cs, protocol=spec.Protocol.PACTOR3))


def state(host):
    a = host.arq
    return (host.protocol, a.ladder, a.speed_level, a._established_sl, a._peer_sl,
            a.entry_pending, a._p3_entry_confirmed, a._p3_next_trial_from,
            a._p3_open_fallback, a._p3_tx_gear_command, a._cs6_held, a._clean_run,
            a.cycle_long, a._cycle_request, a._unanswered_upgrade,
            a._upgrade_requests, a._silent_cycles, a._unrepaired, a.role,
            a._breakin_pending, a._over_pending, a._over_offered,
            a._expected_seq, a._rx_seen, a._rx_accepted, a._repeat_answer,
            a._repeat_run, a._inflight, bytes(a._outbuf), a._buffer_raw)


@pytest.mark.parametrize('command', [arq.CS_ACK, arq.CS_SPEED_UP, arq.CS_BREAKIN])
def test_entry_answer_has_same_connected_state(command):
    normal, robust = entries()
    for host in (normal, robust):
        control(host, command)
    assert state(normal) == state(robust)


def test_established_speed_repeat_requests_do_not_depend_on_entry_route():
    normal, robust = entries()
    for host in (normal, robust):
        control(host, arq.CS_ACK)  # Entry counter 2.
        host.arq.on_host_data(bytes(range(256)) * 4)
        host.tick()
        control(host, host.arq.tx_seq & 1)  # Put the trials on counters 1/3.
        control(host, arq.CS_SPEED_UP)
        control(host, host.arq.tx_seq & 1)  # The SL2 trial's own word.
        control(host, arq.CS_SPEED_UP)
        # A plain matching ACK establishes SL3 before the repeat train.
        control(host, host.arq.tx_seq & 1)
        assert host.arq.speed_level == host.arq._established_sl == 3
    assert state(normal) == state(robust)
    for _ in range(15):
        for host in (normal, robust):
            control(host, 1 - (host.arq.tx_seq & 1))
            host.tick()
        # Compare decisions, without prescribing the general P3 stall policy.
        assert state(normal) == state(robust)


def flight_audio(stamp, lane, start, stop):
    from hfmodem.core import wav
    from hfmodem.tests.evidence import OPERATOR_DATA
    if not OPERATOR_DATA.is_dir():
        pytest.skip('December 5 operator recordings unavailable')
    captures = list((OPERATOR_DATA / 'captures').glob(f'onair-20261205T{stamp}Z-*'))
    assert len(captures) == 1
    paths = list(captures[0].glob(f'{lane}-*.flac'))
    assert len(paths) == 1
    return wav.read(paths[0], 48000, start=start, stop=stop)


def test_k4msu_keeps_requesting_p3_through_the_p4_opening():
    """The flown hybrid never reached connected P4: exact P2 entry 6 persists."""
    from hfmodem.shrike import robust
    origin = 280000
    audio = flight_audio('054141239673', 'stream', origin, 1030000)
    for slot in range(4, 17):
        hint = 2736 + slot * 60000 + round(.986 * 48000) - origin
        got = robust.read_p2(audio, hint)
        assert got and got[0].bits == 20, slot
        assert got[0].entry == (0 if slot == 4 else 6)
        assert abs((got[0].at + origin - 2736 - slot * 60000) / 48000 - .967) < .003


def test_ws8eoc_establishes_sl3_before_the_final_repeat_train():
    from hfmodem.shrike import p3acquire, rxfront
    # Submitted TX uses the enqueue clock; stream control phase is measured
    # independently, not obtained by treating those two clocks as identical.
    audio = flight_audio('052308450870', 'submitted-tx', 4074000, 4244000)
    packet = rxfront.decode_expected_packet(audio)
    assert packet is not None and packet.packet[:2] == (3, 0x22)
    assert len(packet.packet[2]) == 116 and packet.packet[3]
    reply = flight_audio('052308450870', 'stream', 4240000, 4259500)
    got = p3acquire.control_signal(reply, preferred_hz=-13.)
    assert got is not None and got.event.cs == 0  # CS1 ACKs counter 2.
    assert got.offset_hz == pytest.approx(-13., abs=2.)
    fields = []
    for start, stop in ((4414000, 4604000), (4594000, 4784000)):
        audio = flight_audio('052308450870', 'submitted-tx', start, stop)
        packet = rxfront.decode_expected_packet(audio)
        assert packet is not None and packet.packet[:2] == (3, 0x03)
        assert len(packet.packet[2]) == 176 and packet.packet[3]
        fields.append(packet.packet[2])
    assert fields[0] == fields[1]
