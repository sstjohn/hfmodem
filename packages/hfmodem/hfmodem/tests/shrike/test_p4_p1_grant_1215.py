# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, pactor1, ptc, spec
from hfmodem.shrike.arq import ISS, State
from hfmodem.shrike.p4probe import EntryProbe
from hfmodem.tests.shrike.test_p4_p1_opening_1215 import RecordedInput, caller, control, recording

FS = onair.FS
FLIGHTS = ('k4msu', 'kb5lzk', 'n5tw', 'ky4ry', 'n5uxt', 'kl7edk', 'kl7aa')


def station(tmp_path, name):
    audio, submitted, events = recording(name)
    rows = [e for e in events if e['label'].startswith('P1 pkt#1')]
    first = rows[0]
    anchor = first['audio_start_sample']-first['slot']*60000
    grid = onair._MasterGrid(anchor, 60000, 0, packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.sending = True
    live = RecordedInput(audio)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.040)
    tx.live = live
    tx.p1_status_bits45 = 2
    tx.p4_probe = EntryProbe(timeout=20., values=(7, 38), trigger_word='P1 ACK')
    host = ptc.PtcHost(peer=tx, mycall='W9SSJ')
    tx.attach(host)
    host.p4_after_first_ack = host.p1_grant_only = True
    host.p1_robust_stall = 12
    host.p1_stall_shorts = True
    args = onair.build_parser().parse_args(['--p4-link', '--after-connect', 'p1-robust'])
    onair._p4_entry_defaults(args)
    host.arq.cfg.entry_ladder = args.p3_entry
    rx = tx.sessrx = onair._SessionRx(host, tag='P1-OPENING')
    host.arq.on_host_connect('W9SSJ', name.upper())
    at = first['audio_start_sample']
    packet, = p1rx.observe_p1(submitted[at-4800:at+52000], first_sample=at-4800)
    # The submitted first block fixes the flown P1 rate before its reply.
    host._answer_link_setup(pactor1.CS_ACK_A if packet.baud == 200 else pactor1.CS_SPEED)
    live.pos = grid.boundary(first['slot'])-3000
    tx.aim(grid, first['slot'])
    host.tick()
    grid.keyed_slot = first['slot']
    return host, tx, rx, grid, audio, submitted, rows


@pytest.mark.parametrize('name,baud', [(name, 200 if name in ('n5tw', 'kl7edk') else 100)
                                      for name in FLIGHTS])
def test_recorded_opening_lanes_preserve_the_exact_announcement(tmp_path, name, baud):
    # stock reference facts §2 / all seven 12-16 openings: CS4 requests the
    # first 100 Bd block; repeats keep its header, counter and information.
    host, tx, rx, grid, audio, submitted, rows = station(tmp_path, name)
    assert host.protocol is spec.Protocol.PACTOR1 and host.p1_baud == baud
    assert not tx.p4_probe.requested and host.arq.tx_acked_bytes == 0
    assert np.diff([r['audio_start_sample'] for r in rows]).tolist() == [60000]*(len(rows)-1)
    senses = []
    for r in rows:
        at = r['audio_start_sample']
        packets = p1rx.observe_p1(submitted[at-4800:at+52000], first_sample=at-4800)
        packet, = [p for p in packets if p.baud == baud]
        assert (packet.header, packet.status, packet.field, packet.crc) == (
            0xAA, 0x21, b'1w9ssj\r'+b'\x1e'*(1 if baud == 100 else 13),
            b'\xcf\x33' if baud == 100 else b'\xb4\xc0')
        senses.append(packet.inverted)
    assert all(a != b for a, b in zip(senses, senses[1:]))
    assert grid.anchor == rows[0]['audio_start_sample']-rows[0]['slot']*60000


@pytest.mark.parametrize('name,grant_slot', [('ky4ry', 13), ('n5uxt', 12)])
def test_recorded_59a_to_bit5_setup_keys_p3_a1_on_the_next_owned_slot(tmp_path, name, grant_slot):
    # stock reference facts §3 / PIII_Complete_1 A1, KY4RY 21:46Z and N5UXT
    # 21:53Z: 0x59A grants P3 even to our bit-5-only 0x21 announcement.
    host, tx, rx, grid, audio, _, rows = station(tmp_path, name)
    slot = rows[0]['slot']
    while slot <= grant_slot:
        at = grid.boundary(slot)+round(1.055*FS)
        origin = at-4800
        end = at+round(.14*FS)
        tx.live.pos = end
        tx.aim(grid, slot+1)
        rx.new_cycle()
        before = len(tx.slots_used)
        rx.control_signal(audio[origin:end], origin, at,
                          p3_allowed=False, p2_allowed=False)
        if slot < grant_slot:
            assert host.protocol is spec.Protocol.PACTOR1 and not tx.p4_probe.requested
            if len(tx.slots_used) == before:
                host.tick()
            grid.keyed_slot = slot+1
        slot += 1
    assert rx.cs_log[-1].spare == pactor1.CS_59A
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.arq.entry_variant == 'template' and host.arq.speed_level == 1
    assert tx.slot == grant_slot+1 and tx.slots_used[-1] == grant_slot+1
    assert tx.tx_audio_start == grid.boundary(grant_slot+1)+tx.entry_delay_n
    assert tx.tx_end-tx.tx_audio_start == 40478
    assert tx._entry_render[0][:4] == (1, b'', 0x1a, False)
    assert tx._entry_render[2] == bytes.fromhex('0f8f87c7c31a6689')
    assert host.arq._inflight.payload == b'' and host.arq._inflight.entry
    assert host.arq.tx_acked_bytes == 7 and host.arq.role == ISS
    assert not tx.p4_probe.requested and not host.p4_after_first_ack
    host.acknowledged(1)
    assert not tx.p4_probe.requested
    assert grid.anchor == rows[0]['audio_start_sample']-rows[0]['slot']*60000


def test_recorded_cs4_tail_repeats_200_bd_information_at_100(tmp_path):
    # stock reference facts §2 speed-down / N5TW 21:20Z:
    # the complete CS4 before our PTT rejects the 200 Bd block, not entry.
    host, tx, rx, grid, audio, _, rows = station(tmp_path, 'n5tw')
    slot = 14
    row = next(r for r in rows if r['slot'] == slot)
    following = next(r for r in rows if r['slot'] == slot+1)
    origin = row['audio_end_sample']
    cut = ((following['ptt_start_sample']//128)-5)*128
    end = following['ptt_start_sample']
    at = grid.boundary(slot)+round(1.065*FS)
    tx.heard_to_key = (cut, audio[cut:end], onair._loss_epoch(tx.live))
    rx.new_cycle()
    onair._read_p1_opening_tail(rx, tx, audio[origin:cut], origin, at)
    assert rx.cs_log[-1].cs == pactor1.CS_SPEED
    assert host.p1_baud == 100 and host.arq.tx_acked_bytes == 0
    tx.live.pos = grid.boundary(slot+2)-3000
    tx.aim(grid, slot+2)
    host.tick()
    assert host.protocol is spec.Protocol.PACTOR1 and not tx.p4_probe.requested
    assert tx.p1_seq[-1] == 1 and host.arq._inflight.payload == b'1w9ssj\r'
    assert not host.arq.said_goodbye and host.arq.state is State.CONNECTED


def test_kl7edk_complete_cs4_requests_100_but_its_pre_ptt_prefix_cannot(tmp_path):
    # stock reference facts §2 / KL7EDK 23:09Z: slot 27 CS4 ends at 1681318,
    # after PTT 1680827. Its prefix cannot stand for a complete request.
    host, tx, rx, grid, audio, _, rows = station(tmp_path, 'kl7edk')
    row, following = rows[:2]
    origin, cut, end = row['audio_end_sample'], 1680128, following['ptt_start_sample']
    at = 1675558
    tx.heard_to_key = (cut, audio[cut:end], onair._loss_epoch(tx.live))
    onair._read_p1_opening_tail(rx, tx, audio[origin:cut], origin, at)
    assert not rx.cs_log and host.p1_baud == 200 and not tx.p4_probe.requested
    rx.control_signal(audio[origin:at+7680], origin, at,
                      p3_allowed=False, p2_allowed=False)
    assert rx.cs_log[-1].cs == pactor1.CS_SPEED and host.p1_baud == 100
    tx.live.pos = grid.boundary(29)-3000
    tx.aim(grid, 29)
    host.tick()
    assert host.protocol is spec.Protocol.PACTOR1 and not tx.p4_probe.requested
    assert host.arq._inflight.payload == b'1w9ssj\r' and host.arq.tx_acked_bytes == 0
    assert grid.anchor == 2811 and grid.boundary(29)-grid.boundary(28) == 60000


def test_n5tw_first_ack_during_teardown_cannot_start_a_p4_opening():
    # stock reference facts §2 QRT / N5TW 21:20Z: CS4 recuts to 100 Bd,
    # its CS1/CS2 closing answers cannot grant k0003's new P4 opening.
    audio, submitted, events = recording('n5tw')
    row = next(r for r in events if r['label'] == 'P1 pkt#2 100Bd 8B QRT')
    at = row['audio_start_sample']
    packet, = [p for p in p1rx.observe_p1(submitted[at-4800:at+52000], first_sample=at-4800)
               if p.baud == 100]
    assert (packet.header, packet.status, packet.field, packet.crc) == (
        0x55, 0x82, bytes.fromhex('0f0f0f5754354e55'), bytes.fromhex('d6b5'))
    host, peer = caller()
    host.arq.dxcall = 'N5TW'
    host.on_rx_event(control(audio, 13.644))
    host.tick()
    host.on_rx_event(control(audio, 18.64504))
    host.tick()
    host.arq.on_host_disconnect()
    host.tick()
    assert host.arq.terminal_pending
    assert host.p1_baud == 100 and not peer.entries
    host.on_rx_event(control(audio, 1494912/FS))
    assert host.arq.said_goodbye and host.arq.state is State.DISCONNECTING
    assert not peer.entries
    host.on_rx_event(control(audio, 1554918/FS))
    assert host.arq.goodbye_acked and host.protocol is spec.Protocol.PACTOR1
    assert not peer.entries
