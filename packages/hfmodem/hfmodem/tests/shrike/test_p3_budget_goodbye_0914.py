# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A spent P3 retry budget must not buy a second train of repeat requests."""
import pytest

from hfmodem.shrike import arq, spec
from hfmodem.tests.shrike.test_refused_breakin_ack import RefusingTurn


def receiving(protocol=spec.Protocol.PACTOR3):
    io = RefusingTurn()
    io.protocol = protocol
    a = arq.PactorArq(io)
    a.role = arq.IRS
    a._enter_connected()
    return a, io


@pytest.mark.parametrize('refuse_controls', [False, True])
def test_exhausted_budget_does_not_key_fallback_after_refused_qrt(refuse_controls):
    a, io = receiving()
    io.refuse_ack = refuse_controls
    # This close requires a current supported peer that remains CRC-less for
    # the approved 96-short-tick budget; unqualified ticks reach the same goodbye.
    ticks = a.cfg.max_retries + 1 if refuse_controls else arq.P3_CRC_WAIT_TICKS
    for _ in range(ticks):
        token = a.begin_receive_opportunity()
        assert a.qualify_peer(token, a._link_generation, "unit-short-header")
        a.on_cycle()
        a.finish_receive_opportunity(token)
    assert a._qrt_pending and a._budget_goodbye
    io.events.clear()
    a.on_cycle()
    assert len(io.events) == 1 and io.events[0][0] == 'packet'
    assert io.events[0][3]  # A QRT break-in was offered to the placement guard.
    assert a.state == arq.State.DISCONNECTED
    assert a.goodbye_unplaceable and not a.said_goodbye
    assert not a._budget_goodbye
    for _ in range(arq.GOODBYE_PLACE_TICKS + 1):
        a.on_cycle()
    assert len(io.events) == 1


def test_operator_close_still_has_its_normal_repeat_fallback():
    a, io = receiving()
    a.on_host_disconnect()
    a.on_cycle()
    assert not a._budget_goodbye
    assert [e[0] for e in io.events] == ['packet', 'cs']
    assert io.events[-1] == ('cs', arq.CS_REQUEST)
    assert a.state == arq.State.CONNECTED and a._qrt_pending


def test_a_placeable_budget_goodbye_still_reaches_the_peer():
    a, io = receiving()
    a._give_up('offline exhausted retry budget')
    io.refuse_packet = False
    a.on_cycle()
    assert a.said_goodbye and not a.goodbye_unplaceable
    assert len(io.events) == 1 and io.events[0][0] == 'packet'
    assert io.events[0][3]


def test_skipped_slots_still_expire_goodbye_without_a_late_attempt():
    a, io = receiving()
    a._give_up('offline exhausted retry budget')
    a.on_cycle(elapsed_ticks=arq.GOODBYE_PLACE_TICKS)
    assert a.state == arq.State.DISCONNECTED
    assert a.goodbye_unplaceable and io.events == []


def test_p1_budget_goodbye_waits_for_the_link_loss_limit():
    """A local budget is not MAXErr: P1 closes on its own only after the stock
    70 undecoded cycles, and then by the same goodbye as before."""
    a, io = receiving(spec.Protocol.PACTOR1)
    a._give_up('offline exhausted retry budget')
    assert not a._qrt_pending
    for _ in range(69):
        a.on_cycle()
    assert not a._qrt_pending
    a.on_cycle()
    assert a.p1_link_lost
    assert io.events[-1] == ('cs', arq.CS_REQUEST)
    assert a._qrt_pending and not a._budget_goodbye


def test_crc_repeats_do_not_spend_the_silence_budget():
    a, io = receiving()
    for _ in range(3 * a.cfg.max_retries):
        a.on_rx_packet(4, b'', 0, True, protocol=spec.Protocol.PACTOR3)
        a.on_cycle()
    assert a.state == arq.State.CONNECTED
    assert not a._qrt_pending and not a._budget_goodbye


def test_unqualified_silence_keys_every_slot_and_ends_on_a_goodbye():
    a, io = receiving()
    io.refuse_packet = False
    queued = bytes(range(8))
    a.on_host_data(queued)
    acked = a.tx_acked_bytes
    for k in range(arq.P3_CRC_WAIT_TICKS):
        before = len(io.events)
        token = a.begin_receive_opportunity()
        a.on_cycle()
        assert len(io.events) == before + 1, f'slot {k} keyed nothing'
        a.finish_receive_opportunity(token)
    assert a._qrt_pending and a.state == arq.State.CONNECTED
    assert a.tx_acked_bytes == acked
    assert a.transfer_unconfirmed["suffix"] == queued
    a.on_cycle()
    assert io.events[-1][0] == 'packet' and io.events[-1][3] and a.said_goodbye
