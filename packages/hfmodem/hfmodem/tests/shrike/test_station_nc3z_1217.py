# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NC3Z's two text-only sessions: synthetic indexed station/ARQ pins, no RF claims."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import audio
from hfmodem.core.audio import StreamFault
from hfmodem.shrike import arq, onair, pactor1, spec
from hfmodem.tests.shrike.test_station_io import port, chunk
from hfmodem.tests.shrike.p3_arq_support import granted, repeat, cs_event
from hfmodem.tests.shrike.test_robust_connected_on_ack_1212 import _setup, _link


@pytest.mark.parametrize('at', [1299712, 9740672])
def test_logged_resyncs_use_shared_loss_recovery_without_ending_contact(at, tmp_path):
    # 1451 arm.log:243/1257: the only evidence of missing air is a resync flag.
    live, station = port()
    station.audio.samples = at - 128
    live.pos = live._next = live._skip_before = at - 128
    station.audio.lost_at, station.audio.air_at = [], []
    grid = onair._MasterGrid(2710, 60000, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    tx = SimpleNamespace(host=None, unread_before_key=[at], heard_to_key=at)
    evidence = onair._CycleEvidence(live, tx, grid, tmp_path)
    anchor = grid.anchor
    # Explicit model: one established Core Audio host cycle/block was lost.
    # The logs carry no stamps proving its exact missing-sample count.
    station.audio.air_at.append((at, 128))
    live.feed(chunk(at - 128, np.ones(128)))
    live.feed(chunk(at, np.ones(128), StreamFault(at, 'resync', 1)))
    assert live.read(256).size == 256
    assert evidence.input_loss('NC3Z resync')
    assert grid.anchor == anchor - 128
    assert live.air_lost == 128 and live.xruns == 1
    assert not live.closed and not live.capture_broken
    assert tx.unread_before_key == [] and tx.heard_to_key is None
    assert not evidence.input_loss('same event')


def test_station_callback_and_standalone_share_flag_and_stamp_loss_rule():
    card = audio.StationAudio(input_device=None, output_device=None, blocksize=128)
    card.host_api = 'Core Audio'
    for block in range(12):
        t = SimpleNamespace(currentTime=block * 128 / 48000,
                            inputBufferAdcTime=block * 128 / 48000,
                            outputBufferDacTime=block * 128 / 48000)
        flag = block == 10
        status = SimpleNamespace(input_overflow=flag, output_underflow=False)
        card._input_callback(np.zeros((128, 1), np.float32), 128, t, status)
    assert card.air_at == [(1280, 128)] and card.air_lost == 128
    assert card.lost == 0  # A flag need not have a timestamp step.


def test_queue_overflow_preserves_card_clock_and_continues():
    live, _ = port(depth=1)
    live.feed(chunk(0, np.ones(4801)))
    assert live.read(4800).size == 4800
    live.feed(chunk(4801, [7, 8]))
    assert live.read(3).tolist() == [0, 7, 8]
    assert live.pos == 4803 and live.rx_skipped == 1
    assert live.xruns and not live.closed and live.air_lost == 0


def test_nc3z_seven_repeat_grants_cannot_key_eight_identical_entries():
    # 1451 arm.log:108-280: initial 0x59A then seven repeat grants, no P3 CS.
    host, tx = granted()
    queued, credit = bytes(host.arq._outbuf), host.sent_total
    for _ in range(7):
        repeat(host)
    assert len(tx.p3) == 3
    assert host.protocol == spec.Protocol.PACTOR1
    assert host.arq.state == arq.State.CONNECTED and not host.arq.terminal_pending
    assert host.arq._inflight.payload + bytes(host.arq._outbuf) == queued
    assert host.sent_total == credit
    assert any('FAILDOWN' in line for line in host.log_lines)


def test_refused_entry_is_not_a_keyed_copy():
    host, tx = granted()
    packet = host.arq._inflight
    tx.send_packet = lambda *a, **kw: arq.REFUSED
    for _ in range(8):
        repeat(host)
    assert packet.sent_at_level == 1
    assert host.protocol == spec.Protocol.PACTOR3 and not host.arq.terminal_pending


def test_attempt2_clearance_uses_entry_end_not_held_p1_reference():
    # 1451 arm.log:324/345: actual entry [4204148,4244626), answer 4249796.
    grid = onair._MasterGrid(4203914, 60000, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.d_ref_n = 46080
    grid.keyed_slot = 0
    grid.keying(spec.Protocol.PACTOR3, entry_pending=True, entry_variant='template',
                extent_n=4244626 - 4203914)
    grid._last_tx_end = 4244626  # completed emission, independent of held RX reference
    assert grid._signed_gap(4249796) == -198
    assert grid._air_gap(4249796) == 5170
    host, _ = granted()
    host.arq.note_burst(grid._air_gap(4249796) / 48)
    assert 'TRANSMITTING OVER' not in host.arq._upgrade_window_ended()


def test_attempt2_bridge_grant_waits_for_entry_confirmation():
    host = _setup()
    assert host.take_bridge_grant()
    assert not _link(host) and host.arq.entry_pending
    assert host._robust_link_owed and not host.arq.answering_grant
    assert host._status_bytes()[1] == 0
    assert host._link_status().split()[-1] == '1'
    host.on_rx_event(cs_event(arq.CS_BREAKIN, spec.Protocol.PACTOR3))
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']
    assert not host.arq.entry_pending


def test_teardown_is_not_advertised_as_another_incoming_call():
    host = _setup()
    host._owner = SimpleNamespace(contact_active=True)
    host.arq.on_host_abort()
    status = host._status_bytes()
    assert (status[0] >> 4) & 7 != 0b010


def test_the_next_contact_answering_a_call_is_advertised_as_setup():
    # KA3ZAI 12-11 2047Z: a contact held for a call being answered reads
    # PACTOR-ARQ SYNCH, so a client holds its beacon off.
    host = _setup()
    host._owner = SimpleNamespace(contact_active=True, contacts=1)
    host.arq.on_host_abort()
    assert (host._status_bytes()[0] >> 4) & 7 != 0b010
    host._owner.contacts = 2
    status = host._status_bytes()
    assert ((status[0] >> 4) & 7, status[0] & 7) == (0b010, 0b110)


def test_breakin_ack_is_guarded_on_reversed_grid(tmp_path):
    # 1555 arm.log:751-777: CS3 yielded inside an ARQ operation; ACK followed
    # on an aim retained from before GRID REVERSED. No audio exists for replay.
    tx = onair.RadioTx(None, transmit=False, settle=.04, outdir=tmp_path)
    grid = onair._MasterGrid(2710, 60000, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    tx.aim(grid, 41)
    tx.host = SimpleNamespace(protocol=spec.Protocol.PACTOR1,
                             arq=SimpleNamespace(role=arq.IRS, state=arq.State.CONNECTED,
                                                 answering=False, entry_pending=False,
                                                 entry_variant='template'))
    old = tx.boundary
    grid.peer_onset = old - 10000
    grid.note_peer_codeword(old - 10000, 5760, 'CS3/break-in', 'NC3Z',
                            protocol=spec.Protocol.PACTOR1)
    assert grid.key_refusal(old - 1920, 5760) is not None
    tx.send_p1_cs(pactor1.CS_ACK_B)
    assert not grid.sending and grid.anchor == 2710 + 40320
    assert tx.boundary == old + 40320
    assert not tx.refused


def test_attempt4_confirmed_bridge_grant_is_taken_despite_local_p2_ceiling():
    # 1451 arm.log:1320-1321: confirmed entry 6 was locally refused.
    host = _setup()
    host.settings['MYLEVEL'] = '2'  # configured before the modeled call
    assert host.take_bridge_grant()
    assert host.protocol == spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.settings['MYLEVEL'] == '2' and not _link(host)
    host.arq.on_host_abort()
    assert not host.allows_protocol(spec.Protocol.PACTOR3)


def test_a_pending_operator_disconnect_still_prevents_a_new_bridge_entry():
    host = _setup()
    host.arq.on_host_disconnect()
    assert not host.take_bridge_grant()
    assert not host.arq.entry_pending
    assert not host._bridge_grant_p3


def test_withheld_owned_p1_ack_counts_as_missed_and_does_not_end_the_contact():
    from hfmodem.tests.shrike.p3_arq_support import calling_station
    from hfmodem.shrike import rxfront
    host, tx = calling_station()
    host.arq.role = arq.IRS
    attempts = []
    def refused(index):
        attempts.append(index)
        return arq.REFUSED
    tx.send_p1_cs = refused
    before = host.arq.missed_slots
    for cycle in range(9):
        # Nine owned, decoded P1 receive slots, as in NC3Z's break-in run.
        # The normal packet callback and its cycle must share ONE ACK attempt.
        host.on_rx_event(rxfront.Event(.1 + cycle * 1.25, 'packet', 'P1 data',
            protocol=spec.Protocol.PACTOR1, baud=200,
            packet=(1, cycle % 4, b'data', True)))
        host.tick()
    assert len(attempts) == 9 and host.arq.missed_slots == before + 9
    assert host.arq.state == arq.State.CONNECTED and not host.arq.terminal_pending


def test_refused_changeover_cannot_leave_its_placement_on_the_fallback_ack(tmp_path):
    tx = onair.RadioTx(None, transmit=False, settle=.04, outdir=tmp_path)
    grid = onair._MasterGrid(2710, 60000, 8880, packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.reverse(to_iss=False)
    tx.aim(grid, 43)
    current = tx.boundary
    tx.boundary -= 40320  # placement left by the unkeyed changeover
    tx.host = SimpleNamespace(protocol=spec.Protocol.PACTOR1,
        arq=SimpleNamespace(role=arq.IRS, state=arq.State.CONNECTED, answering=False,
                            entry_pending=False, entry_variant='template'))
    tx.send_p1_cs(pactor1.CS_ACK_B)
    assert tx.boundary == current and not tx.refused


def test_capture_stall_terminal_record_and_console_name_the_local_fault():
    from hfmodem.tests.contact.test_vchat import Desk
    host, _ = granted()
    live, _ = port(stall_timeout=.001)
    live.host = host
    with pytest.raises(ConnectionAbortedError, match='capture stopped'):
        live.read(1)
    host.arq.on_host_abort()
    assert ': capture fault: station capture stopped' in str(host.channel(host.ptchn).link[-1])
    desk = Desk()
    desk.hear('CONNECTED NC3Z W9SSJ 500')
    desk.host.client.disconnect_reason = lambda: 'station capture stopped'
    desk.hear('DISCONNECTED')
    assert any('Local link with NC3Z ended on a capture fault: station capture stopped' in line
               for line in desk.said)
    assert not any('NC3Z disconnected' in line for line in desk.said)


def test_a_refused_capture_flush_is_named_as_our_fault_not_the_peers_disconnect():
    """12-19 2217Z: our capture refused its flush 2.5 s into NC3Z's link and the
    console said 'NC3Z disconnected'."""
    from hfmodem.tests.contact.test_vchat import Desk
    host, _ = granted()
    live, _ = port()
    live.host = host
    why = 'PACTOR capture flush requires its completed transmission'
    with pytest.raises(ConnectionAbortedError, match=why):
        live.flush_to(1)
    host.arq.on_host_abort()
    assert f': capture fault: {why}' in str(host.channel(host.ptchn).link[-1])
    desk = Desk()
    desk.hear('CONNECTED NC3Z W9SSJ 500')
    desk.host.client.disconnect_reason = lambda: why
    desk.hear('DISCONNECTED')
    assert any(f'Local link with NC3Z ended on a capture fault: {why}' in line for line in desk.said)
    assert not any('NC3Z disconnected' in line for line in desk.said)


def test_chat_does_not_turn_retained_arq_status_into_teardown_busy_notices():
    from hfmodem.contact.pchat import PtcLink, PtcVaraHost
    from hfhost.ptc import OK, MSG, LINK
    link = PtcLink(None, 'W9SSJ')
    link.peer, link.connected, link.level, link.arq = 'NC3Z', True, 3, True
    terminal = [SimpleNamespace(code=LINK, text='(31) DISCONNECTED fm NC3Z'),
                SimpleNamespace(code=OK)]
    def ask(text, channel=31):
        return SimpleNamespace(code=MSG, data=b'\x20') if channel == 255 else terminal.pop(0)
    link._ask = ask
    link._state = lambda: SimpleNamespace(state=0, link_events=0, unsent=0, unacked=0)
    assert link.poll()[-1][0] == 'down'
    assert link.arq and not link.answering
    host, said = PtcVaraHost(link, sleep=lambda seconds: None), []
    host.notice = said.append
    link.poll = lambda: []
    host.pump()
    assert not said and b'BUSY ON' not in host.command.incoming


def test_robust_entry_faildown_continues_p2_and_still_owes_real_confirmation():
    host = _setup()
    assert host.take_bridge_grant()
    for _ in range(4):
        host.tick()
    assert host.protocol == spec.Protocol.PACTOR2
    assert host.arq.state == arq.State.CONNECTED and not host.arq.terminal_pending
    assert host._robust_link_owed and not _link(host)
    host.on_rx_event(cs_event(arq.CS_BREAKIN, spec.Protocol.PACTOR2))
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']
    assert not host._robust_link_owed


@pytest.mark.parametrize('current_raster', [True, False])
def test_1555_rebreak_confirms_only_the_raster_that_answered_our_changeover(tmp_path, current_raster):
    from hfmodem.tests.shrike.p3_arq_support import calling_station
    from hfmodem.shrike import rxfront
    host, _ = calling_station()
    host.p1_baud = 200
    host.arq._inflight.breakin = True
    assert host.arq.unconfirmed_breakin
    # 1555 TX42: slot41, audio5583275. Its answer is the CS3 at5633912
    # (117.37s); the old peer raster projects5533592 to5593592 instead.
    grid = onair._MasterGrid(3123275, 60000, 8880,
                             packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.d_n, grid.d_ref_n, grid.turn_accepted = 4557, 46080, False
    tx = onair.RadioTx(None, transmit=False, settle=.04, outdir=tmp_path)
    tx.attach(host)
    host.peer = tx
    tx.aim(grid, 42)
    tx.sessrx = onair._SessionRx(host)
    head = 5633912 if current_raster else 5593592
    event = rxfront.Event(head / 48000, 'cs', 'CS3/break-in head (0 bit errors)',
                          protocol=spec.Protocol.PACTOR1, cs=pactor1.CS_CHANGEOVER, sense=1)
    tx.sessrx._on(event, anchored=True)
    assert host.arq.role == arq.IRS
    assert grid.turn_accepted is current_raster
    original = grid.anchor
    tx.send_p1_cs(pactor1.CS_ACK_B)
    assert grid.anchor == original + (40320 if current_raster else 0)
    if current_raster:
        carrier = grid.boundary(42) - 1920
        assert carrier - (head + 46080) == 1683
        assert grid.key_refusal(carrier, 5760) is None and not tx.refused
