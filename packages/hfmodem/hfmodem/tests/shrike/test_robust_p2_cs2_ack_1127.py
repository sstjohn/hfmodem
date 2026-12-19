# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG's CS2 accepts counter 1 and continues through native P2 ARQ."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core import levels
from hfmodem.shrike import onair, p2rx, pactor2, robust, rxfront, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.tests.shrike.test_robust_cs1_prefix_1126 import (
    BLOCK_N, FS, INPUT_LATENCY_N, READ_CUT, SLOT, _bridge,
)
from hfmodem.tests.shrike.test_robust_cs2_1127 import ve3kpg_tape  # noqa: F401 -- a fixture
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _robust_host


@pytest.mark.parametrize('missing', [0, BLOCK_N, 4 * BLOCK_N, INPUT_LATENCY_N],
                         ids=['wait-deadline', 'one-block-earlier',
                              'four-blocks-earlier', 'input-latency-earlier'])
@pytest.mark.parametrize('payload', [b'', b'HELLO'], ids=['idle', 'queued'])
def test_ve3kpg_cs2_keys_counter2_in_p2(ve3kpg_tape, tmp_path, monkeypatch,  # noqa: F811
                                      missing, payload):
    meta, audio = ve3kpg_tape
    bridge = _bridge(meta)
    bridge.max_cycles = 5
    # VE3KPG answered entry 0: the bridge and its native P2 stay at level 2.
    host = _robust_host(entry=meta['fsk_entry'])
    assert host.enter_robust_bridge()
    host._admit_terminal(payload)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.040)
    host.peer = tx
    tx.attach(host)
    raster = onair._MasterGrid(0, SLOT, 0, packet_n=round(.96 * FS),
                               cs_n=round(.12 * FS), d_max_n=round(.07 * FS))
    raster.protocol = spec.Protocol.PACTOR2
    keyed = []

    def key(wave, what, **kwargs):
        assert not tx.transmit and tx.rig is None
        keyed.append(SimpleNamespace(slot=tx.slot, boundary=tx.boundary,
            wave=wave.copy(), what=what, lead=kwargs.get('lead_n'),
            protocol=host.protocol))
        tx.refused = False

    monkeypatch.setattr(tx, '_tx', key)
    tx.aim(raster, 1)
    onair._key_robust_bridge(tx, bridge, opening=True)
    live = SimpleNamespace(holdback=BLOCK_N + INPUT_LATENCY_N, pos=0)

    def wait_until(until):
        assert until == tx.slot * SLOT + READ_CUT
        live.pos = until - missing

    def read_ready():
        return audio[live.pos - SLOT:live.pos]

    live.wait_until, live.read_ready = wait_until, read_ready
    args = SimpleNamespace()
    slot, continued = onair._run_robust_bridge(
        args, bridge, live, raster, tx, host, SimpleNamespace(), tmp_path)
    next_key = next(k for k in keyed if k.slot == 3)
    decoded = p2rx.decode_expected_burst(np.pad(next_key.wave, (2400, 4800)), FS)
    assert decoded is not None
    _, path, field, _ = decoded
    assert field[-3] & spec.STATUS_SEQ == 2
    assert path == pactor2.PATHS[1]
    assert slot == 3 and continued
    assert host.protocol is next_key.protocol is spec.Protocol.PACTOR2
    assert host.arq.state is State.CONNECTED and host.arq.role == ISS
    assert host.arq.tx_seq == 2 and not host.arq.entry_pending
    assert not host.arq.p2_entry_pending and not host.arq.upgrade_unanswered
    assert not host.robust_bridge_active
    assert bytes(host.arq._inflight.payload) == payload
    assert host.arq.payload_ledger.confirmed == host.sent_total == 0
    assert [(r['slot'], r['entry']) for r in bridge.heard] == [(1, 0), (2, 1)]
    assert [k.slot for k in keyed] == [1, 2, 3]
    assert all(k.protocol is spec.Protocol.PACTOR2 and 'ENTRY' not in k.what for k in keyed)
    assert next_key.boundary == 3 * SLOT
    assert 'swap=0' in next_key.what
    assert f'phase-delay={onair.P2_PHASE_DELAY_N / FS * 1000:.2f}ms' in next_key.what
    for burst in keyed[1:]:
        leveled = levels.at_drive(burst.wave, tx._psk_drive)
        trim = int(np.flatnonzero(abs(leveled) > .02 * max(abs(leveled)))[0])
        reference = burst.boundary - burst.lead + pactor2.pulse_lead() - trim
        assert reference == burst.boundary + onair.P2_PHASE_DELAY_N
    assert args._robust_result['p2_acked'] and not args._robust_result['granted']


def test_bridge_ack_alternates_then_native_p2_repeats():
    host = _robust_host()
    assert host.enter_robust_bridge()
    host._admit_terminal(b'HELLO')
    assert not host.take_bridge_ack(0)
    assert host.robust_bridge_active and host.arq.tx_seq is None
    assert host.take_bridge_ack(1)
    assert host.arq.tx_seq == 2
    assert not host.arq.p2_entry_pending and not host.arq.upgrade_unanswered
    assert bytes(host.arq._inflight.payload) == b'HELLO'
    assert host.arq.payload_ledger.confirmed == 0
    assert not host.take_bridge_ack(1)
    packet = host.arq._inflight

    def hear(cs):
        host.on_rx_event(rxfront.Event(0, 'cs', f'CS{cs + 1}',
                                       protocol=spec.Protocol.PACTOR2, cs=cs))

    sent = len(host.peer.packets)
    hear(1)
    assert host.arq._inflight is packet and host.arq.tx_seq == 2
    assert len(host.peer.packets) == sent + 1
    assert host.arq.payload_ledger.confirmed == 0
    hear(0)
    assert host.arq.tx_seq is None and host.arq._inflight is None
    assert host.arq.payload_ledger.confirmed == host.sent_total == 5
    assert len(host.peer.packets) == sent + 1
    host.tick()  # Native ISS fills the next cycle with an idle counter-3 packet.
    assert host.arq.tx_seq == 3
    assert host.arq._inflight.payload == b''
    assert len(host.peer.packets) == sent + 2
    packet = host.arq._inflight
    sent = len(host.peer.packets)
    hear(0)
    assert host.arq._inflight is packet and host.arq.tx_seq == 3
    assert len(host.peer.packets) == sent + 1
    hear(1)
    assert host.arq.tx_seq is None and host.arq._inflight is None
    assert len(host.peer.packets) == sent + 1
    host.tick()
    assert host.arq.tx_seq == 0
    assert host.arq._inflight.payload == b''
    assert len(host.peer.packets) == sent + 2
    assert host.protocol is spec.Protocol.PACTOR2 and host.arq.role == ISS
    assert not host.peer.p3


@pytest.mark.parametrize('entry', [0, 4, 6], ids=['cs1', 'cs5', 'entry6'])
def test_other_bridge_words_do_not_take_p2_ack(entry):
    host = _robust_host()
    assert host.enter_robust_bridge()
    assert not host.take_bridge_ack(entry)
    assert host.robust_bridge_active and host.arq.tx_seq is None
    assert not host.peer.packets


def test_terminal_intent_blocks_p2_ack():
    host = _robust_host()
    assert host.enter_robust_bridge()
    host.arq._qrt_pending = True
    assert not host.take_bridge_ack(1)
    assert host.arq.terminal_pending and host.robust_bridge_active
    assert not host.peer.packets


def test_disconnect_during_setup_is_a_link_failure():
    host = _robust_host()
    assert host.enter_robust_bridge()
    host.arq.on_host_disconnect()
    assert not host.take_bridge_ack(1) and not host.robust_bridge_active
    assert host.channel(host.ptchn).link[-1] == f'({host.ptchn}) LINK FAILURE with WS8EOC'
    assert not host.peer.packets


def test_resumed_bridge_ack_does_not_settle_displaced_payload():
    host = _robust_host()
    host.arq.on_robust_callsign_taken()     # a P1 link, as the bridgeless arms take it
    host.arq.on_host_data(b'HELLO')
    host.tick()
    assert host.arq._inflight.payload == b'HELLO'
    assert host.enter_robust_bridge(resume=True)
    assert host.arq.tx_seq is None
    assert host.take_bridge_ack(1)
    assert host.arq.tx_seq == 2 and host.arq._inflight.payload == b'HELLO'
    assert host.arq.payload_ledger.confirmed == host.sent_total == 0
    assert not host.peer.p3


def test_opening_cs2_does_not_ack_an_unsent_callsign(tmp_path, monkeypatch):
    host = _robust_host()
    assert host.enter_robust_bridge()
    bridge = robust.Bridge('W9SSJ', round(.991 * FS), max_cycles=1)
    tx = SimpleNamespace(slot=1, refused=False, settle=.040, robust_observer=None)
    tx.aim = lambda raster, slot: setattr(tx, 'slot', slot)
    live = SimpleNamespace(holdback=0, pos=0, wait_until=lambda until: None)

    def read_ready():
        wave = pactor2.control_signal(1 if tx.slot == 1 else 4,
                                      swapped=bool((tx.slot - 1) & 1))
        audio = np.zeros(SLOT, np.float32)
        at = round(.971 * FS) - pactor2.pulse_lead()
        audio[at:at + len(wave)] = .15 * wave
        live.pos = (tx.slot + 1) * SLOT
        return audio

    live.read_ready = read_ready
    keyed = []
    monkeypatch.setattr(onair, '_key_robust_bridge',
                        lambda tx, bridge, *, opening: keyed.append((tx.slot, opening)))
    args = SimpleNamespace(robust_p2_opening_cycles=1)
    _, continued = onair._run_robust_bridge(
        args, bridge, live, SimpleNamespace(boundary=lambda slot: slot * SLOT),
        tx, host, SimpleNamespace(), tmp_path)
    assert [r['entry'] for r in bridge.heard] == [1, 4]
    assert keyed == [(2, False)]
    assert not continued and host.robust_bridge_active
    assert host.arq.tx_seq is None and not host.peer.packets
