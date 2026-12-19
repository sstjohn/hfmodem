# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 80 m 2026-11-21 044429Z: the first long packet after a CS6 keyed late.

`data/evidence/e7c75c335aeb3ba5b21a5fd14fd4723bdab3606609f98a7e89640b7a957c8665`, log:794-798:
TX[43] repeated SL1 5 B counter 1 (status 0x21) on the short cycle, and K4MSU's
CS6 decoded at sample 3498054. Nothing had rendered the long field that word
starts, so SL1 LONG 36 B counter 2 was rendered after the word, missed slot 58
(boundary 3511833) by 6.2 ms, and keyed at slot 61, a whole long cycle later.
"""
import time

import numpy as np
import pytest

from hfmodem.shrike import arq, ledger, onair, placement, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.test_p3_missed_slots_0922 import station

FS = 48000


def test_the_first_long_packet_after_a_cs6_is_a_selection(tmp_path, monkeypatch, capsys):
    s, tx, g = station(tmp_path, long=False)
    tx.reply_clock = g.reply_clock = None
    tx.slots_used.clear()
    a = s.host.arq
    s.rx.p3_receive_offset_hz = -3.8                 # TX -3.8 Hz, as flown
    live = tx.live
    slot = 57
    tx.aim(g, slot)
    live.now = live.pos = tx.key_instant(g, slot) - onair._prekey_lead(live, 1920)
    a.on_rx_cs(arq.CS_REQUEST)                       # TX[43]: counter 1 again
    assert tx.slots_used == [slot] and not tx.refused
    assert (a._inflight.seq, a._inflight.payload) == (1, b': W9S')

    render, keyed, renders, idents = placement.link_packet, [], [], []
    monkeypatch.setattr(placement, 'link_packet',
                        lambda *args, **kw: renders.append(bool(keyed))
                        or render(*args, **kw))
    link = tx._p3_link_packet
    monkeypatch.setattr(tx, '_p3_link_packet',
                        lambda ident, **kw: idents.append(ident) or link(ident, **kw))
    nxt = g.next_slot(slot)
    tx.aim(g, nxt)
    live.now = live.pos = tx.key_instant(g, nxt) - onair._prekey_lead(live, 1920)
    started, emit = time.perf_counter(), tx._tx

    def charged_tx(audio, what, *args, **kw):
        live.spend(round((time.perf_counter() - started) * FS))
        keyed.append((what, audio))
        return emit(audio, what, *args, **kw)
    monkeypatch.setattr(tx, '_tx', charged_tx)
    a.on_rx_cs(arq.CS_CYCLE_TOG)
    for _ in range(4):
        if keyed:
            break
        s.host.tick()
    assert a.cycle_long and tx.slots_used == [slot, nxt] and not tx.refused
    assert [what.split(' pkt')[0] for what, _ in keyed] == ['SL1 LONG']
    assert all(renders), renders

    # What keyed is the ARQ's own cut, rendered afresh.
    packet = a._inflight
    assert (packet.seq, packet.payload) == (2, b'X' * 36)
    kind, sl, payload, status, swapped = idents[0]
    assert (kind, sl, payload, status) == ('long', 1, packet.payload, packet.status)
    fresh = tx._p3_offset(render(1, packet.payload, packet.status, swapped=swapped,
                                 long_cycle=True), control=False)
    assert np.array_equal(keyed[0][1], fresh)
    assert onair.LATE_KEY not in capsys.readouterr().out


def test_the_long_preview_is_coded_to_the_long_field():
    """Under compression the field a CS6 starts is cut and coded at the long
    capacity, so the preview is the packet that keys and not a short one."""
    class Peer:
        def attach(self, host): self.host = host
        def send_packet(self, sl, payload, status, breakin=False):
            raise AssertionError('a short packet after the CS6')
        def send_long_packet(self, sl, payload, status):
            self.keyed = sl, payload, status
            return placement.LONG_PATHS[sl].crc_bytes - 3
    peer = Peer()
    host = PtcHost(peer=peer)
    host._store('MODE', '2')
    host.protocol = spec.Protocol.PACTOR3
    a = host.arq
    a.state, a.role = arq.State.CONNECTED, arq.ISS
    assert a.on_host_data(b' an English message ' * 20)
    preview = a.next_packet(long=True)
    coded = host.coded_packet(*preview, long=True)[:2]
    a._cycle_long = True
    a._start_next_packet()
    assert peer.keyed == (preview[0], *coded)


@pytest.mark.parametrize('word,queued,label', [
    (arq.CS_CYCLE_TOG, 20, 'SL1 LONG'),    # fits the long field, not the short
    (arq.CS_ACK, 3, 'SL1'),                # the next short cut drains
    (arq.CS_SPEED_UP, 20, 'SL2'),          # the SL2 cut drains, the SL1 cut does not
])
def test_a_preview_leaves_the_handover_to_the_packet_that_drains_the_over(
        tmp_path, monkeypatch, capsys, word, queued, label):
    """A preview whose cut drains the buffer while the over stands raised the
    once-only bit 6 offer for itself, so the packet that keyed lost it and
    missed the render it was meant to select."""
    s, tx, g = station(tmp_path, long=False)
    tx.reply_clock = g.reply_clock = None
    tx.slots_used.clear()
    a = s.host.arq
    a.cfg.p3_cs4_parity = False
    asks_long = word == arq.CS_CYCLE_TOG
    a._inflight = arq._Packet(status=0x21 if asks_long else 0x01, payload=b': W9S', sl=1)
    a._outbuf[:] = b'X' * queued
    a._buffer_raw = 5 + queued
    a.payload_ledger = ledger.PayloadLedger()
    a.payload_ledger.queue(a._inflight.payload + bytes(a._outbuf))
    a._over_pending = True
    live = tx.live
    slot = 57
    tx.aim(g, slot)
    live.now = live.pos = tx.key_instant(g, slot) - onair._prekey_lead(live, 1920)
    a.on_rx_cs(arq.CS_REQUEST)
    assert tx.slots_used == [slot] and not tx.refused
    assert not a._over_offered

    render, keyed, renders = placement.link_packet, [], []
    keyed_before_reply = len(keyed)
    monkeypatch.setattr(placement, 'link_packet',
                        lambda *args, **kw: renders.append(len(keyed) > keyed_before_reply)
                        or render(*args, **kw))
    nxt = g.next_slot(slot)
    tx.aim(g, nxt)
    live.now = live.pos = tx.key_instant(g, nxt) - onair._prekey_lead(live, 1920)
    started, emit = time.perf_counter(), tx._tx

    def charged_tx(audio, what, *args, **kw):
        live.spend(round((time.perf_counter() - started) * FS))
        keyed.append(what)
        return emit(audio, what, *args, **kw)
    monkeypatch.setattr(tx, '_tx', charged_tx)
    a.on_rx_cs(word)
    for _ in range(4):
        if keyed:
            break
        s.host.tick()
    assert tx.slots_used == [slot, nxt] and not tx.refused
    assert [what.split(' pkt')[0] for what in keyed] == [label]
    if word == arq.CS_SPEED_UP:
        assert (a._inflight.sl, a._inflight.seq, a._inflight.trial_from) == (2, 2, 1)
        assert a._inflight.payload == b'X' * 5
        assert bytes(a._outbuf) == b'X' * 15 and a._buffer_raw == queued
        assert a.tx_acked_bytes == 5
        assert not a._over_offered
        assert not a._inflight.status & spec.STATUS_CHANGEOVER
        # The guarded trial leaves bytes queued, so its ACK must precede the offer.
        nxt = g.next_slot(nxt)
        tx.aim(g, nxt)
        live.now = live.pos = tx.key_instant(g, nxt) - onair._prekey_lead(live, 1920)
        started = time.perf_counter()
        # Rendering must follow this transmission, not the earlier trial.
        keyed_before_reply = len(keyed)
        a.on_rx_cs(arq.CS_ACK)
        for _ in range(4):
            if len(keyed) == 2:
                break
            s.host.tick()
        assert tx.slots_used == [slot, nxt - 1, nxt] and not tx.refused
        assert (a._inflight.sl, a._inflight.seq, a._inflight.payload) == (2, 3, b'X' * 15)
        assert not a._outbuf and a._buffer_raw == 15 and a.tx_acked_bytes == 10
    else:
        assert a._inflight.payload == b'X' * queued
    assert a._inflight.status & spec.STATUS_CHANGEOVER
    assert all(renders), renders
    assert onair.LATE_KEY not in capsys.readouterr().out
