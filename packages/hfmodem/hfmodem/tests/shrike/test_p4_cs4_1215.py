# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, p2rx, pactor1, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.shrike.p1arq import SpeedExchange
from hfmodem.tests.shrike.test_p4_p1_grant_1215 import station as opening_station
from hfmodem.tests.shrike.test_p4_p1_opening_1215 import RECORDS, recording

FS = onair.FS
W6IM = 'onair-20261217T050119957851Z-5f90f0b4-ced9-4ef7-9c1e-9cc6ae76bf94'


def station(tmp_path, monkeypatch, name):
    monkeypatch.setitem(RECORDS, 'w6im', ('flights-1217a', W6IM))
    return opening_station(tmp_path, name)


def packet(pcm, baud):
    got, = [p for p in p1rx.observe_p1(pcm) if p.baud == baud]
    return got


def capture_keys(tx, monkeypatch):
    keys = []
    transmit = tx._tx

    def key(pcm, label, *args, **kwargs):
        before = len(tx.slots_used)
        result = transmit(pcm, label, *args, **kwargs)
        if len(tx.slots_used) > before:
            keys.append((tx.slot, tx.tx_audio_start, label, np.array(pcm)))
        return result

    monkeypatch.setattr(tx, '_tx', key)
    return keys


@pytest.mark.parametrize('name,slot,baud', [
    ('k4msu', 22, 100), ('kb5lzk', 18, 100), ('n5tw', 14, 200),
    ('ky4ry', 7, 100), ('n5uxt', 9, 100), ('w6im', 17, 100),
])
def test_first_recorded_cs4_repeats_the_setup_at_100_on_the_p1_grid(
        tmp_path, monkeypatch, name, slot, baud):
    # stock reference facts (12-12) §2 Call/Speed changes: CS4 requests the first
    # 100 Bd block; these six flights retain c1 and its setup information.
    # N5TW 21:20Z rejects 200 Bd; the other five already keyed 100 Bd.
    host, tx, rx, grid, audio, submitted, rows = station(tmp_path, monkeypatch, name)
    row = next(r for r in rows if r['slot'] == slot)
    start = row['audio_start_sample']
    original = packet(submitted[start-4800:start+52000], baud)
    assert (original.header, original.status, original.field, original.crc) == (
        0xAA, 0x21, b'1w9ssj\r' + b'\x1e'*(1 if baud == 100 else 13),
        bytes.fromhex('cf33' if baud == 100 else 'b4c0'))
    anchor = grid.anchor
    keys = capture_keys(tx, monkeypatch)
    # N5TW's complete CS1 immediately before the CS4 still requests c1
    # at 200 Bd (§2 Call); it cannot acknowledge or lower the first block.
    if name == 'n5tw':
        at = grid.boundary(slot-1) + round(1.065*FS)
        host.on_rx_event(onair._SessionRx._p1_cs(audio, at))
        tx.live.pos = grid.boundary(slot)-3000
        tx.aim(grid, slot)
        host.tick()
        assert host.p1_baud == 200 and host.arq.tx_acked_bytes == 0
        assert packet(keys[-1][3], 200).field == original.field
        keys.clear()
    for answered_slot in (slot, slot+1):
        at = grid.boundary(answered_slot) + round((1.055 if name == 'kb5lzk' else 1.065)*FS)
        origin, end = at-4800, at+round(.14*FS)
        tx.live.pos = end
        tx.aim(grid, answered_slot+1)
        rx.new_cycle()
        before = len(tx.slots_used)
        assert rx.control_signal(audio[origin:end], origin, at,
                                 p3_allowed=False, p2_allowed=False) == pactor1.CS_SPEED
        if len(tx.slots_used) == before:
            host.tick()
        assert len(keys) == answered_slot-slot+1
        keyed_slot, keyed_at, _, pcm = keys[-1]
        decoded = packet(pcm, 100)
        # N5TW keeps the existing REJECT header reset to 55; no stock
        # speed-down header tape is supplied (unlike these five 100 Bd repeats).
        assert (decoded.header, decoded.status, decoded.field, decoded.crc) == (
            0x55 if baud == 200 else 0xAA, 0x21,
            b'1w9ssj\r\x1e', bytes.fromhex('cf33'))
        assert (keyed_slot, keyed_at) == (answered_slot+1, grid.boundary(answered_slot+1))
        assert host.protocol is spec.Protocol.PACTOR1 and host.p1_baud == 100
        assert host.arq._inflight.seq == 1 and host.arq._inflight.payload == b'1w9ssj\r'
        assert host.arq.tx_acked_bytes == 0 and host.arq.role == ISS
        assert host._p1_tx.speed is SpeedExchange.FIRST_100
        assert not tx.p4_probe.requested and not host.arq.terminal_pending
        assert host.arq.state is State.CONNECTED
    assert grid.anchor == anchor and keys[1][1]-keys[0][1] == 60000


def test_w6im_recorded_6a9_after_cs4_takes_p2_and_credits_setup_once(
        tmp_path, monkeypatch):
    # stock reference facts (12-12) §3 / W6IM 05:01Z: 0x6A9 accepts P2
    # after the held CS4s. The submitted lane keys SL1 in slot 24.
    host, tx, rx, grid, audio, submitted, _ = station(tmp_path, monkeypatch, 'w6im')
    _, _, events = recording('w6im')
    keys = capture_keys(tx, monkeypatch)
    for slot in range(17, 23):
        at = grid.boundary(slot) + round(1.065*FS)
        origin, end = at-4800, at+round(.14*FS)
        tx.live.pos = end
        tx.aim(grid, slot+1)
        rx.new_cycle()
        before = len(tx.slots_used)
        rx.control_signal(audio[origin:end], origin, at,
                          p3_allowed=False, p2_allowed=False)
        if slot < 22:
            assert rx.cs_log[-1].cs == pactor1.CS_SPEED
            if len(tx.slots_used) == before:
                host.tick()
            assert host.protocol is spec.Protocol.PACTOR1 and host.p1_baud == 100
            assert host.arq.tx_acked_bytes == 0 and not host._grant_taken
    assert rx.cs_log[-1].spare == pactor1.CS_6A9
    assert onair._cs_errors(rx.cs_log[-1]) == 0
    assert host.protocol is spec.Protocol.PACTOR2 and host._grant_taken
    assert host.pactor2_only and host._p2_ceiling_from_grant
    assert host.arq.p2_entry_pending and host.arq.tx_acked_bytes == 7
    assert not tx.p4_probe.requested and not host.p4_after_first_ack
    assert keys[-1][0] == 23
    assert grid._p2_keyed_reply.phase == grid.boundary(23)+onair.P2_PHASE_DELAY_N
    decoded = p2rx.decode_expected_burst(np.pad(keys[-1][3], (9600, 9600)), FS)
    assert decoded is not None
    _, path, field, _ = decoded
    assert (path.level, path.n_symbols, bytes(field)) == (
        0, 72, bytes.fromhex('1e1e1e1e1e029b8d'))
    flown = next(e for e in events if e['label'].startswith('P2 '))
    assert flown['slot'] == 24
    start = flown['audio_start_sample']
    recorded = p2rx.decode_expected_burst(submitted[start-9600:start+52000], FS)
    assert recorded is not None and bytes(recorded[2]) == bytes(field)
    prior = list(tx.slots_used)
    host.on_rx_event(rx.cs_log[-1])
    assert tx.slots_used == prior and host.arq.tx_acked_bytes == 7
    assert host.arq.state is State.CONNECTED and not host.arq.terminal_pending


@pytest.mark.parametrize('retained', ['whole', 'lost'])
def test_w6im_recorded_prekey_cut_needs_its_contiguous_tail_for_the_grant(
        tmp_path, monkeypatch, retained):
    # stock reference facts (12-12) §3 / W6IM 05:01Z: the first 0x6A9 is
    # unread at the flown cut 1380096, readable by PTT 1380799, then
    # takes P2 in slot 24. A changed loss epoch cannot supply its tail.
    host, tx, rx, grid, audio, _, rows = station(tmp_path, monkeypatch, 'w6im')
    row = next(r for r in rows if r['slot'] == 22)
    following = next(r for r in rows if r['slot'] == 23)
    origin, cut, end = row['audio_end_sample'], 1380096, following['ptt_start_sample']
    assert (origin, end, grid.anchor) == (1369379, 1380799, 2819)
    tx.live.pos = grid.boundary(22)-3000
    tx.aim(grid, 22)
    host.tick()
    grid.keyed_slot = 22
    tx.live.pos = cut
    tx.aim(grid, 23)
    rx.new_cycle()
    before = audio[origin:cut]
    heard, at, _, _ = onair._read_held_window(tx.live, grid, tx, rx, 23, before, origin)
    assert heard is None and at == grid.rx_due(22)
    assert not rx.cs_log and host.protocol is spec.Protocol.PACTOR1
    keys = capture_keys(tx, monkeypatch)
    host.tick()
    assert [key[0] for key in keys] == [23]
    assert packet(keys[0][3], 100).status == 0x21
    epoch = onair._loss_epoch(tx.live) if retained == 'whole' else ('different loss epoch',)
    tx.heard_to_key = (cut, audio[cut:end], epoch)
    onair._read_p1_opening_tail(rx, tx, before, origin, at)
    if retained == 'lost':
        assert not rx.cs_log and not host._grant_taken
        assert host.protocol is spec.Protocol.PACTOR1 and host.arq.tx_acked_bytes == 0
        assert [key[0] for key in keys] == [23]
    else:
        assert rx.cs_log[-1].spare == pactor1.CS_6A9
        assert onair._cs_errors(rx.cs_log[-1]) == 0
        assert host.protocol is spec.Protocol.PACTOR2 and host._grant_taken
        assert [key[0] for key in keys] == [23, 24]
        assert grid._p2_keyed_reply.phase == grid.boundary(24)+onair.P2_PHASE_DELAY_N
        assert host.arq.tx_acked_bytes == 7
    assert not tx.p4_probe.requested and not host.arq.terminal_pending
