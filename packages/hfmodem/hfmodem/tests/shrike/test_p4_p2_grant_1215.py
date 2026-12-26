# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
import json

import numpy as np
import pytest

from hfmodem.shrike import onair, p1rx, p2rx, pactor1, ptc, spec
from hfmodem.shrike.arq import ISS, IRS, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_p1_opening_1215 import RecordedInput

FS = onair.FS
CAPTURE = 'onair-20261217T041845210692Z-f24cdf7b-9c66-448d-af9c-d78e0def4bcb'


@cache
def recording():
    root = OPERATOR_DATA / 'captures' / CAPTURE
    log = require_one_input(OPERATOR_DATA / 'arms', f'pactor-*{CAPTURE}*/arm.log')
    rows = [json.loads(line[9:]) for line in log.read_text().splitlines()
            if line.startswith('tx_event ')]
    return tape(root), tape(root, 'submitted-tx.json'), [
        row for row in rows if row['label'].startswith('P1 pkt#1')]


def station(tmp_path):
    audio, _, rows = recording()
    args = onair.build_parser().parse_args([
        '--p4-link', '--after-connect', 'p1-robust', '--p1-grant-only',
        '--p1-status-bits45', '2', '--long-cycle', '--no-p3-fallback',
        '--mail-fetch', '--mail-wait-greeting'])
    onair._p4_entry_defaults(args)
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.040)
    tx.live = RecordedInput(audio)
    tx.p1_status_bits45 = args.p1_status_bits45
    tx.p4_probe = onair.EntryProbe(timeout=args.p4_entry_timeout, values=args.p4_opening)
    host = ptc.PtcHost(peer=tx, mycall='W9SSJ')
    tx.attach(host)
    host.p4_after_first_ack = args.after_connect == 'p1-robust'
    host.p1_grant_only = args.p1_grant_only
    host.p2_grant_6a9 = args.p2_grant_6a9
    host.no_p3_fallback = args.no_p3_fallback
    host.arq.cfg.entry_ladder = args.p3_entry
    host.arq.cfg.long_cycle = args.long_cycle
    first = rows[0]
    grid = onair._MasterGrid(first['audio_start_sample']-first['slot']*60000,
                             60000, 0, packet_n=46080, cs_n=5760, d_max_n=6240)
    grid.sending = True
    host.arq.on_host_connect('W9SSJ', 'N5TW')
    host._answer_link_setup(pactor1.CS_SPEED)
    tx.live.pos = grid.boundary(first['slot'])-3000
    tx.aim(grid, first['slot'])
    host.tick()
    grid.keyed_slot = first['slot']
    rx = tx.sessrx = onair._SessionRx(host, tag='N5TW-P2-GRANT')
    return host, tx, rx, grid


def grant_window():
    audio, _, rows = recording()
    row, following = rows[1:3]
    assert (row['slot'], following['slot']) == (27, 28)
    origin, end = row['audio_end_sample'], following['ptt_start_sample']
    return audio[origin:end], origin, end


def test_n5tw_0418_announcement_crc_and_first_6a9_bits():
    # stock reference facts §2/§3, N5TW-40 12-17 04:18Z: the bit-5 setup
    # is CRC-valid and its first grant is 0x6A9, air order 100101010110.
    _, submitted, rows = recording()
    for row in rows[:2]:
        at = row['audio_start_sample']
        packet, = p1rx.observe_p1(submitted[at-4800:at+52000], first_sample=at-4800)
        assert (packet.baud, packet.header, packet.status, packet.field, packet.crc) == (
            100, 0xAA, 0x21, b'1w9ssj\r\x1e', bytes.fromhex('cf33'))
    window, _, _ = grant_window()
    word, at, _ = onair._anchored_answer(window, 0)
    assert (word.index, word.errors, word.sense) == (pactor1.CS_6A9, 0, 1)
    bits = p1rx.cs_bits(window, at, spec.P1_CS_S)
    assert [bit ^ word.sense for bit in bits] == [1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]


def test_n5tw_0418_p4_mail_takes_6a9_on_the_next_caller_slot(tmp_path, monkeypatch):
    # stock reference facts §3 P2 accept / §4.2, N5TW-40 04:18Z: take P2
    # on the next caller slot with an SL1 short, ASCII idle, counter 2.
    # The P4 turn table starts after P1 entry; no P4 row declines this grant.
    host, tx, rx, grid = station(tmp_path)
    assert not host.p2_grant_6a9 and not host.pactor2_only
    tx.live.pos = grid.boundary(27)-3000
    tx.aim(grid, 27)
    host.tick()
    grid.keyed_slot = 27
    window, origin, end = grant_window()
    keyed = []
    transmit = tx._tx

    def key(pcm, label, *args, **kwargs):
        keyed.append((tx.slot, label, np.array(pcm)))
        return transmit(pcm, label, *args, **kwargs)

    monkeypatch.setattr(tx, '_tx', key)
    tx.live.pos = end
    tx.aim(grid, 28)
    rx.new_cycle()
    assert onair._grid_answer(rx, window, origin, 0) is not None
    assert host.protocol is spec.Protocol.PACTOR2
    assert host.pactor2_only and host._p2_ceiling_from_grant
    assert host.arq.p2_entry_pending and not host.arq.entry_pending
    assert host.arq.speed_level == 1 and host.arq.role == ISS
    assert tx.slots_used == [26, 27, 28]
    assert len(keyed) == 1 and keyed[0][0] == 28
    pcm = keyed[0][2]
    decoded = p2rx.decode_expected_burst(np.pad(pcm, (9600, 9600)), FS)
    assert decoded is not None
    _, path, field, _ = decoded
    assert (path.level, path.n_symbols, bytes(field)) == (
        0, 72, bytes.fromhex('1e1e1e1e1e029b8d'))
    assert grid._p2_keyed_reply.phase == grid.boundary(28)+onair.P2_PHASE_DELAY_N
    assert grid.anchor == 2821 and grid.boundary(28)-grid.boundary(27) == 60000
    assert host.arq.tx_acked_bytes == 7 and host.arq._inflight.payload == b''
    assert not tx.p4_probe.requested and not host.p4_after_first_ack
    assert not host.arq.terminal_pending and host.arq.state is State.CONNECTED
    before = list(tx.slots_used)
    host.acknowledged(1)
    onair._grid_answer(rx, window, origin, 0)
    assert tx.slots_used == before and host.arq.tx_acked_bytes == 7
    assert not tx.p4_probe.requested


@pytest.mark.parametrize('guard', ['decline', 'p1_only', 'ceiling', 'answering',
                                  'irs', 'baud', 'unoffered', 'terminal'])
def test_n5tw_0418_grant_retains_the_existing_admission_checks(tmp_path, guard):
    # stock reference facts §3 grants the keyed setup to its caller; §2 QRT
    # cannot start a new setup. N5TW's word must not bypass those guards.
    host, tx, rx, grid = station(tmp_path)
    if guard == 'decline':
        host.p1_act_on_grant = False
    elif guard == 'p1_only':
        host.stay_in_pactor1 = True
    elif guard == 'ceiling':
        host.settings['MYLEVEL'] = '1'
    elif guard == 'answering':
        host.arq.answering = True
    elif guard == 'irs':
        host.arq.role = IRS
    elif guard == 'baud':
        host.p1_baud = 200
    elif guard == 'unoffered':
        host.arq._inflight.p1_keyed = replace(host.arq._inflight.p1_keyed, announcement=0)
    else:
        host.arq.on_host_disconnect()
    window, origin, end = grant_window()
    tx.live.pos = end
    tx.aim(grid, 28)
    before = list(tx.slots_used)
    assert onair._grid_answer(rx, window, origin, 0) is not None
    assert host.protocol is spec.Protocol.PACTOR1 and not host._grant_taken
    assert not tx.p4_probe.requested
    if guard == 'terminal':
        # The grant acknowledges the opening packet, so the goodbye is next.
        assert tx.slots_used == before + [28]
        assert host.arq.terminal_pending and host.arq._inflight.status & spec.STATUS_QRT
    else:
        assert tx.slots_used == before
