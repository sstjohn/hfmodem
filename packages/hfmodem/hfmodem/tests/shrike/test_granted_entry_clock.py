# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The answering station's grant fixes the mode and the answer phase."""
from types import SimpleNamespace

import pytest

from hfmodem.shrike import arq, onair, p1rx, pactor1, pactor2, placement
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.p3_arq_support import cs_event
from hfmodem.tests.shrike.test_p2_granted_retry import granted
from hfmodem.tests.shrike.test_p3_reply_placement import CYCLE, FS, driver


@pytest.mark.parametrize('status', [0x1a, 0x1b])
@pytest.mark.parametrize('waveform,residual', [('historical', 0), ('current', .010)])
def test_robust_entry_and_data_answers_keep_the_grant_pulse(tmp_path, status, waveform, residual):
    grid = onair._called_grid(0, p1rx.Connect('Robust', 'N0CALL', True), .04, offset_n=0,
                              tx_residual_n=round(residual * FS))
    tx = driver(grid, tmp_path)
    tx.p3_control_waveform = waveform
    grid.follow(Protocol.PACTOR2)
    grid.note_p2_packet(CYCLE + round(.020 * FS))
    tx.aim(grid, 1)
    tx.send_p2_cs(6)
    assert not tx.refused
    word = pactor2.control_signal(6, swapped=grid.shift(1))
    grant = tx.tx_audio_start + pactor2.pulse_lead() - placement.leading_trim(word)
    # The entry's header stands later than the ordinary SL1 headers.
    for slot in range(2, 9):
        phase = slot * CYCLE + round(.013 * FS)
        if slot == 2:
            phase += tx.entry_delay_n
        grid.note_p3_packet(phase, onair.P3_PACKET_N, CYCLE,
                            identity=(False, 1, status, b''))
        if slot == 2:
            tx.host = SimpleNamespace(protocol=Protocol.PACTOR3, arq=SimpleNamespace(
                role=arq.IRS, state=arq.State.CONNECTED))
            tx.reconcile_p3_cycle(phase, False)
            tx.host = None
        assert grid.protocol == Protocol.PACTOR3
        tx.aim(grid, slot)
        tx.live.now = tx.live.pos = tx.key_instant(grid, slot) - round(tx.settle * FS)
        tx._send_p3_control(status & 1)
        assert not tx.refused
        pulse = tx.tx_audio_start + min(tx.tx_pulse_offsets)
        assert abs(pulse - grant - (slot - 1) * CYCLE) <= round(.002 * FS)
        grid.cycles += 1
        status = (status + 1) % 4


@pytest.mark.parametrize('ppm', [100, -100, 0])
def test_grant_pulse_follows_ten_minutes_of_caller_drift(tmp_path, ppm):
    grid = onair._called_grid(0, p1rx.Connect('Robust', 'N0CALL', True), .04, offset_n=0)
    tx = driver(grid, tmp_path)
    tx.p3_control_placement = 'pulse-center'
    grid.follow(Protocol.PACTOR2)
    grid.note_p2_packet(CYCLE)
    tx.p3_reply_shift(1)
    gap = grid.boundary(1) + onair.P2_PHASE_DELAY_N - CYCLE
    entry = 2 * CYCLE
    grid.note_p3_packet(entry, onair.P3_PACKET_N, CYCLE)
    grid.follow(Protocol.PACTOR3)
    tx.p3_reply_shift(2)
    assert grid.boundary(2) == entry + gap
    slot, elapsed = 2, 0
    for i in range(320):
        elapsed += grid.cycle_n
        grid.regear(120 <= i < 200)
        if i == 160:
            grid.note_capture_loss(1024)
            entry -= 1024
        drift = round(elapsed * ppm / 1_000_000)
        packet = entry + elapsed + drift
        grid.cycles += 1
        grid.note_p3_packet(packet + (240 if i % 2 else -240), grid.data_n, grid.cycle_n)
        slot += grid.ticks
        delay = gap + (grid.ticks - 1) * CYCLE
        before = grid.boundary(slot)
        tx.p3_reply_shift(slot)
        pulse = grid.boundary(slot)
        assert abs(pulse - packet - delay) <= (round(.006 * FS) if ppm else 0)
        assert abs(pulse - before) == max(0, abs(grid.p3_reply_phase() + delay - before) - 240)
    assert elapsed == 600 * FS


def test_late_p2_entry_ack_releases_text_before_qrt():
    host, seam = granted()
    host.arq.on_host_data(b'73')
    host.arq.on_host_disconnect()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        host.tick()

    def acknowledge():
        host.on_rx_event(cs_event(host.arq.tx_seq & 1, Protocol.PACTOR2))
        host.tick()

    assert host.protocol == Protocol.PACTOR2
    acknowledge()
    assert seam.packets[-1] == (Protocol.PACTOR2, b'73')
    assert not host.arq.said_goodbye
    acknowledge()
    assert seam.packets[-1] == (Protocol.PACTOR2, b'')
    assert host.arq.said_goodbye
    acknowledge()
    assert host.arq.goodbye_acked and host.arq.state == arq.State.DISCONNECTED


def test_close_holds_the_granted_p2_entry_until_the_placement_deadline():
    host, seam = granted()
    host.arq.on_host_data(b'73')
    host.arq.on_host_disconnect()
    entry = seam.packets[-1]
    for _ in range(arq.GOODBYE_PLACE_TICKS - 1):
        before = len(seam.packets)
        host.arq.note_entry_window_observed()
        host.tick()
        assert host.protocol == Protocol.PACTOR2
        assert seam.packets[before:] == [entry]
        assert bytes(host.arq._outbuf) == b'73'
    host.tick()
    assert host.arq.state == arq.State.DISCONNECTED
    assert host.arq.goodbye_unplaceable


def test_close_follows_a_peer_still_answering_in_p1_after_silence():
    host, _ = granted()
    host.arq.on_host_data(b'73')
    host.arq.on_host_disconnect()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        host.tick()
    for _ in range(arq.UPGRADE_SILENCE_CYCLES):
        assert host.protocol == Protocol.PACTOR2
        host.on_rx_event(cs_event(pactor1.CS_ACK_A, Protocol.PACTOR1))
        host.tick()
    assert host.protocol == Protocol.PACTOR1
