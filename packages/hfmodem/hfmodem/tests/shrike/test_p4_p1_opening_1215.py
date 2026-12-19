# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import cache
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.shrike import onair, p1rx, pactor1, ptc, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_n9vc_links import _load
from hfmodem.tests.shrike.test_p1_speed_down import Peer
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape

FS = onair.FS


class RecordedInput(onair._ReplayInput):
    def __init__(self, audio):
        self.audio, self.path = audio, 'recorded P1 opening'
        self.pos, self.fs, self.realtime = 0, FS, False
        self.xruns = self.lost = self.holdback = 0
        self.xrun_at = None
        self._bridged = np.zeros(0, np.float32)


SCRATCH = FLIGHT_RECORDS
RECORDS = {
    'k4msu': ('flights-1216f', 'onair-20261216T205416818507Z-b7414eb0-098b-454e-b3ef-fa16122be43d'),
    'kb5lzk': ('flights-1216f', 'onair-20261216T205611497925Z-1fcb8696-9131-45dd-9654-af237be498ec'),
    'n5tw': ('flights-1216g', 'onair-20261216T212039401229Z-33b7741d-4f0a-4361-8024-62f78993ef6d'),
    'ky4ry': ('flights-1216h', 'onair-20261216T214612035993Z-f3819996-f8d4-4159-9cf5-4eb223fa899a'),
    'n5uxt': ('flights-1216h', 'onair-20261216T215335435939Z-8908b38c-21ad-4dab-b2bf-6d098077018c'),
    'kl7edk': ('flights-1216i', 'onair-20261216T230923083830Z-8b281f7a-8259-43d0-9e8f-7c3a6570802c'),
    'kl7aa': ('flights-1216i', 'onair-20261216T231448061000Z-87f89b2e-9a03-447a-aa2d-c4092c868247'),
}


@cache
def recording(name):
    folder, capture = RECORDS[name]
    root = OPERATOR_DATA / 'captures' / capture
    if not root.exists():
        root = SCRATCH / folder / capture
    log = require_one_input(SCRATCH / folder, '*' + capture[-36:] + '/arm.log')
    events = [json.loads(line[9:]) for line in log.read_text().splitlines()
              if line.startswith('tx_event ')]
    return tape(root), tape(root, 'submitted-tx.json'), events


def control(audio, at):
    event = onair._SessionRx._p1_cs(audio, round(at * FS))
    assert event is not None and event.kind == 'cs'
    return event


class OpeningPeer(Peer):
    def __init__(self):
        super().__init__()
        self.entries = []
        self.live = None
        self.heard_to_key = None
        self.p4_probe = None
        self.p4_link_options = None
        self.p1_announcement_sent = 2

    def send_p4_entry_packet(self, payload, status):
        self.entries.append((payload, status))


def caller():
    peer = OpeningPeer()
    host = ptc.PtcHost(peer=peer, mycall='W9SSJ')
    peer.host = host
    host.p4_after_first_ack = True
    host.p1_robust_stall = 12
    host.p1_stall_shorts = True
    host.arq.on_host_connect('W9SSJ', 'K4MSU')
    return host, peer


@pytest.mark.parametrize('name,first,copies', [
    ('k4msu', 27.373063, 11), ('kb5lzk', 22.356042, 11), ('kl7aa', 33.643333, 12)])
def test_recorded_cs4_train_stays_on_the_p1_grid_past_twelve(name, first, copies):
    # Class B / k0003 CS4 -> announcement -> CS1 -> v7/A, and these
    # 12-16 flights: a repeat count has no stock P1 or turn-table entry rule.
    audio, submitted, events = recording(name)
    rows = [e for e in events if e['label'].startswith('P1 pkt#1')]
    assert len(rows) == copies
    assert np.diff([e['audio_start_sample'] for e in rows]).tolist() == [60000] * (copies-1)
    host, peer = caller()
    host.on_rx_event(control(audio, first))
    host.arq.on_cycle()
    for k in range(1, 15):
        event = control(audio, first + k * 1.25)
        assert event.cs == pactor1.CS_SPEED
        host.on_rx_event(event)
        host.arq.on_cycle()
        assert host.arq.state is State.CONNECTED and host.arq.role == ISS
        assert host.protocol is spec.Protocol.PACTOR1 and host.p1_baud == 100
        assert peer.frames[-1] == (1, 100, b'1w9ssj\r')
        assert peer.headers[-1] == 0xAA
        assert host.arq.tx_acked_bytes == 0 and not peer.entries
    assert host._first_packet_requests == 14 and not host.p1_stalled
    clocks = []
    senses = []
    for e in rows:
        at = e['audio_start_sample']
        packets = p1rx.observe_p1(submitted[at-4800:at+52000], first_sample=at-4800)
        packet, = [p for p in packets if p.baud == 100]
        assert (packet.header, packet.status, packet.field, packet.crc) == (
            0xAA, 0x21, b'1w9ssj\r\x1e', b'\xcf\x33')
        clocks.append(p1rx.packet_clock_start(submitted, packet.first_sample, 100))
        senses.append(packet.inverted)
    assert np.diff(clocks) == pytest.approx([60000] * (copies-1), abs=.5)
    assert senses == [bool((rows[0]['slot']+k) % 2) for k in range(copies)]


def test_stock_cs1_still_accepts_the_first_100_bd_block():
    # k0003: CS4 / announcement / CS1 precede v7/A and v38/A;
    # the P4 turn table's rules 2/3 apply only after that P1 acceptance.
    meta, audio, fs = _load('n9vc-0925-kiwi-connect')
    audio = np.real(hilbert(audio) * np.exp(-2j*np.pi*910*np.arange(len(audio))/fs))
    host, peer = caller()
    for row in meta['controls'][:2]:
        host.on_rx_event(control(audio, row['at_s']))
        host.arq.on_cycle()
        assert not peer.entries and peer.frames[-1][:2] == (1, 100)
    host.on_rx_event(control(audio, meta['controls'][2]['at_s']))
    assert peer.entries == [(b'', 0)]
    assert host.arq.tx_acked_bytes == len(b'1w9ssj\r')


@pytest.mark.parametrize('retained', ['whole', 'lost', 'discontinuous', 'truncated'])
def test_n5tw_cs4_in_the_retained_tail_requests_100_bd(retained):
    # stock reference facts §2 speed-down and N5TW 21:20Z: the CS4 at 18.645 s
    # rejects c1 at 200 Bd. Its last bits lie beyond hold 4's 18.750 s cut,
    # before the flown next PTT at sample 900795. No P4 entry is implied.
    audio, submitted, events = recording('n5tw')
    host, peer = caller()
    host.on_rx_event(control(audio, 13.644))
    host.arq.on_cycle()
    assert peer.frames[-1][:2] == (1, 200)
    rx = onair._SessionRx(host, tag='P1-OPENING')
    origin, cut, end, at = 889346, 900000, 900795, round(18.64504 * FS)
    before = audio[origin:cut]
    assert onair._SessionRx._p1_cs(before, at-origin) is None
    epoch = onair._loss_epoch(peer.live)
    peer.heard_to_key = (cut, audio[cut:end], epoch)
    if retained == 'lost':
        peer.heard_to_key = (cut, audio[cut:end], ('different loss epoch',))
    elif retained == 'discontinuous':
        peer.heard_to_key = (cut+1, audio[cut:end], epoch)
    elif retained == 'truncated':
        peer.heard_to_key = (cut, audio[cut:at+100], epoch)
    onair._read_p1_opening_tail(rx, peer, before, origin, at)
    host.arq.on_cycle()
    expected = 100 if retained == 'whole' else 200
    assert peer.frames[-1] == (1, expected, b'1w9ssj\r')
    assert not peer.entries and host.arq.tx_acked_bytes == 0
    if retained == 'whole':
        assert rx.cs_log[-1].cs == pactor1.CS_SPEED
        assert host.arq.state is State.CONNECTED
        assert peer.headers[-1] == pactor1.SYNC_HEADER
        for when in (19.89483, 21.14498, 22.39458, 23.64473, 24.89458, 26.14427, 27.39413):
            host.on_rx_event(control(audio, when))
            host.arq.on_cycle()
            assert peer.frames[-1] == (1, 100, b'1w9ssj\r') and not peer.entries
        row = next(e for e in events if e['slot'] == 14)
        start = row['audio_start_sample']
        packet, = [p for p in p1rx.observe_p1(submitted[start-4800:start+52000],
                    first_sample=start-4800) if p.baud == 200]
        assert packet.header == 0xAA and packet.status == 0x21


def test_n5tw_complete_neighbouring_cs1_remains_a_repeat():
    # N5TW's 17.395 s CS1 repeats its 200 Bd connect answer; §2 call
    # and speed-down rules require CS4 before any 100 Bd retransmission.
    audio, _, _ = recording('n5tw')
    host, peer = caller()
    host.on_rx_event(control(audio, 13.644))
    host.arq.on_cycle()
    rx = onair._SessionRx(host, tag='P1-OPENING')
    at = round(17.39456 * FS)
    origin, cut, end = at-4800, at+5800, at+6500
    peer.heard_to_key = (cut, audio[cut:end], onair._loss_epoch(peer.live))
    rx.control_signal(audio[origin:cut], origin, at)
    count = len(rx.cs_log)
    onair._read_p1_opening_tail(rx, peer, audio[origin:cut], origin, at)
    assert len(rx.cs_log) == count == 1
    host.arq.on_cycle()
    assert peer.frames[-1] == (1, 200, b'1w9ssj\r') and not peer.entries


def test_n5tw_driver_reads_the_complete_cs4_before_retry_teardown(tmp_path, monkeypatch, capsys):
    # N5TW 21:20Z / stock reference facts §2: a complete CS4 in the owned P1
    # reply window calls for c1 at 100 Bd on the fixed caller grid.
    audio, _, events = recording('n5tw')
    rows = {e['slot']: e for e in events if e['label'].startswith('P1 pkt#1')}
    anchor = rows[14]['audio_start_sample'] - 14 * 60000
    grid = onair._MasterGrid(anchor, 60000, 0, packet_n=46080,
                             cs_n=5760, d_max_n=6240)
    grid.d_n = 6091
    grid.sending = True
    live = RecordedInput(audio)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.040)
    tx.live = live
    tx.p1_status_bits45 = 2
    host = ptc.PtcHost(peer=tx, mycall='W9SSJ')
    tx.host = host
    host.p4_after_first_ack = True
    host.arq.on_host_connect('W9SSJ', 'N5TW')
    host.on_rx_event(control(audio, 13.644))
    rx = tx.sessrx = onair._SessionRx(host, tag='P1-OPENING')
    keyed = []
    transmit = tx._tx

    def key(signal, label, *args, **kwargs):
        before = len(tx.slots_used)
        result = transmit(signal, label, *args, **kwargs)
        if len(tx.slots_used) > before:
            keyed.append((tx.slot, label, np.asarray(signal)))
        return result

    monkeypatch.setattr(tx, '_tx', key)
    live.pos = grid.boundary(14) - 3000
    tx.aim(grid, 14)
    host.arq.on_cycle()
    grid.keyed_slot = 14
    origin, cut = rows[14]['audio_end_sample'], 900000
    live.pos = cut
    tx.aim(grid, 15)
    before = audio[origin:cut]
    due = grid.rx_due(14)
    heard, _, _, _ = onair._read_held_window(live, grid, tx, rx, 15, before, origin)
    assert heard is None and host.p1_baud == 200
    host.arq.on_cycle()
    tx.tx_key_up = rows[15]['ptt_start_sample']
    tx.tx_audio_start = rows[15]['audio_start_sample']
    tx.tx_end = rows[15]['audio_end_sample']
    tx.heard_to_key = (cut, audio[cut:tx.tx_key_up], onair._loss_epoch(live))
    onair._read_p1_opening_tail(rx, tx, before, origin, due)
    assert rx.cs_log[-1].cs == pactor1.CS_SPEED and host.p1_baud == 100
    assert len(keyed) == 2
    live.pos = grid.boundary(16) - 3000
    tx.aim(grid, 16)
    host.arq.on_cycle()
    assert [(slot, label) for slot, label, _ in keyed] == [
        (14, 'P1 pkt#1 200Bd 7B'), (15, 'P1 pkt#1 200Bd 7B'),
        (16, 'P1 pkt#1 100Bd 7B')]
    packet, = [p for p in p1rx.observe_p1(keyed[-1][2]) if p.baud == 100]
    assert (packet.header, packet.status, packet.field, packet.crc) == (
        0x55, 0x21, b'1w9ssj\r\x1e', b'\xcf\x33')
    assert grid.anchor == anchor and grid.boundary(16) == grid.boundary(15) + 60000
    assert host.arq.state is State.CONNECTED and host.arq.tx_acked_bytes == 0
    assert not host.arq.said_goodbye and not any(label.startswith('P4 ') for _, label, _ in keyed)
