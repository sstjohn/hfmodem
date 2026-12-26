# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A granted PACTOR-3 entry is answered until the peer is observed quiet, or
until seventy whole reply windows in a row carried nothing readable.

Flight 6d18acb2 (WS8EOC, 2026-12-02) saved no audio. The fixture keeps its
numbered transcript lines; their TX timestamps measure scheduling, not RF.
"""
import contextlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from hfmodem.shrike import arq, compress, onair, pactor1, rxfront, spec
from hfmodem.tests.shrike.test_no_p3_fallback import Recorder, cs, entered
from hfmodem.tests.shrike.test_no_p3_fallback import grant as repeat


TAPE = Path(__file__).with_name('fixtures') / 'entry-after-grant-1202.log'
QUIET = arq.ENTRY_PEER_QUIET_CYCLES
FS = rxfront.FS
SLOT_N = round(spec.CYCLE_SHORT_S * FS)
GRANT_FROM, GRANTS = 6, 36
MESSAGE = 'TEST DE W9SSJ ' * 20


def lines():
    return [line.partition(': ')[2] for line in TAPE.read_text().splitlines()
            if not line.startswith('#')]


def holds():
    pending = None
    for line in lines():
        if match := re.search(r'HOLD RX\s+([\d.]+)\s+unassigned 0x59A', line):
            pending = float(match[1])
        elif match := re.search(r'\[grid\] hold (\d+) slot (\d+)', line):
            hold, slot = map(int, match.groups())
            if 5 <= hold <= 20:
                yield hold, slot, pending
            pending = None
        if 'entry retry budget exhausted' in line:
            return


def quiet(host, cycles=1):
    """Reply windows the reader captured whole and found empty."""
    for _ in range(cycles):
        host.arq.note_entry_window_observed()
        host.tick()


def link_events(host):
    return [str(event) for event in host.channel(host.ptchn).link]


def test_flight_schedule_is_on_the_existing_raster():
    tx = [json.loads(line.removeprefix('tx_event ')) for line in lines()
          if line.startswith('tx_event ')]
    entries = [r for r in tx if 'ENTRY' in r['label']]
    assert len(entries) == 15
    assert [r['slot'] for r in entries] == list(range(17, 32))
    anchor = tx[0]['audio_start_sample']
    assert anchor == 2710
    assert {r['audio_start_sample'] - r['slot'] * 60000 - anchor
            for r in entries} == {234}
    assert {r['waveform_samples'] for r in entries} == {40478}
    assert all(r['audio_end_sample'] - r['audio_start_sample'] == 40478
               for r in entries)
    assert all(r['recording'] is None and 'not measured RF' in r['timing_basis']
               for r in entries)
    rows = list(holds())
    assert [h for h, _, _ in rows] == list(range(5, 21))
    assert [h for h, _, t in rows if t is None] == [16]
    assert rows[0] == (5, 17, 21.12) and rows[-1] == (20, 32, 39.87)


def test_flight_is_answered_through_its_last_recorded_grant():
    """Slots 17-52: the flight stopped keying at 32 while grants ran to 64.87 s."""
    tx = Recorder()
    from hfmodem.shrike.ptc import PtcHost
    host = PtcHost(peer=tx, mycall='W9SSJ')
    host.p1_grant_only, host.no_p3_fallback = True, True
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host.on_rx_event(cs(pactor1.CS_SPEED, spec.Protocol.PACTOR1))
    host.tick()
    host.arq.on_host_data(b'pending application bytes')
    credit = host.sent_total
    times = [float(m[1]) for line in lines()
             if (m := re.search(r'(?:HOLD|OBSERVE) RX\s+([\d.]+)\s+unassigned 0x59A', line))]
    assert len(times) == 33 and times[0] == 21.12 and times[-1] == 64.87
    by_slot = {17 + round((t - times[0]) / 1.25): t for t in times}
    for slot in range(17, 53):
        before = len(tx.emissions)
        if slot in by_slot:
            host.on_rx_event(rxfront.Event(
                by_slot[slot], 'unassigned', '0x59A', protocol=spec.Protocol.PACTOR1,
                spare=pactor1.CS_59A, sense=0))
        else:
            host.arq.note_entry_window_observed()
        host.tick()
        assert host.arq.state is arq.State.CONNECTED
        assert host.arq.entry_pending and not host.arq.terminal_pending
        assert host.protocol is spec.Protocol.PACTOR3
        assert [row[1] for row in tx.emissions[before:]] == ['entry']
    assert host.sent_total == credit
    assert bytes(host.arq._outbuf) == b'pending application bytes'
    assert tx.emissions.count((spec.Protocol.PACTOR1, 'connect', b'', 0)) == 1


@pytest.mark.parametrize('evidence, no_fallback', [
    (evidence, True) for evidence in ('complete', 'partial', 'skipped', 'missing', 'truncated',
                                      'unobserved', 'refused', 'other-control')
] + [('refused', False)])
def test_no_local_budget_ends_a_granted_entry(evidence, no_fallback):
    host, tx, _ = entered(enabled=no_fallback, payload=b'keep me')
    for n in range(2 * QUIET + 3 * arq.ENTRY_GRANT_CYCLES):
        before = len(tx.emissions)
        if evidence == 'partial':
            host.arq.note_entry_grant_repeat(('partial', n))
        elif evidence == 'truncated':
            host.arq.note_entry_window_truncated()
            host.arq.note_entry_window_observed()
        elif evidence == 'other-control':
            host.on_rx_event(cs(pactor1.CS_ACK_A, spec.Protocol.PACTOR1))
        elif evidence == 'skipped':
            host.arq.note_entry_window_observed()
        elif evidence == 'refused':
            tx.send_entry_packet = lambda *a, **kw: arq.REFUSED
            host.arq.note_entry_window_observed()
        elif evidence == 'complete' or evidence == 'missing' and n % 3 == 0:
            repeat(host)
        host.tick(elapsed_ticks=3 if evidence == 'skipped' else 1)
        assert host.arq.state is arq.State.CONNECTED
        assert host.arq.entry_pending and not host.arq.terminal_pending
        assert bytes(host.arq._outbuf) == b'keep me'
        if evidence != 'refused':
            assert [row[1] for row in tx.emissions[before:]] == ['entry']


def test_only_whole_empty_windows_in_a_row_end_the_link():
    host, tx, _ = entered(payload=b'not delivered')
    for reset in ('grant', 'partial', 'skipped', 'truncated', 'unobserved'):
        quiet(host, QUIET - 1)
        assert host.arq.state is arq.State.CONNECTED
        if reset == 'grant':
            repeat(host)
        elif reset == 'partial':
            host.arq.note_entry_grant_repeat(reset)
        if reset in ('skipped', 'truncated'):
            host.arq.note_entry_window_observed()
        if reset == 'truncated':
            host.arq.note_entry_window_truncated()
        host.tick(elapsed_ticks=100 if reset == 'skipped' else 1)
        host.arq.note_entry_window_truncated(False)
        assert host.arq.state is arq.State.CONNECTED
    quiet(host, QUIET - 1)
    assert host.arq.state is arq.State.CONNECTED and tx.emissions[-1][1] == 'entry'
    before = len(tx.emissions)
    quiet(host)
    assert host.arq.state is arq.State.DISCONNECTED
    assert len(tx.emissions) == before and not host.arq.said_goodbye
    assert host.arq.transfer_unconfirmed['suffix'] == b'not delivered'
    failure = link_events(host)[-1]
    assert 'LINK FAILURE' in failure and 'not queued for retry' in failure


def test_unreadable_windows_end_the_entry_at_the_pactor1_link_limit():
    host, tx, _ = entered(payload=b'not delivered')
    for n in range(arq.P1_LINK_TIMEOUT_CYCLES):
        assert host.arq.state is arq.State.CONNECTED and tx.emissions[-1][1] == 'entry'
        host.arq.note_burst(90, at_anchor=True)
        quiet(host)
    assert host.arq.state is arq.State.DISCONNECTED and not host.arq.said_goodbye
    assert host.arq.transfer_unconfirmed['suffix'] == b'not delivered'


def test_a_peer_answering_in_pactor1_is_followed_there():
    """Our own answerer stops granting and acknowledges in PACTOR-1 instead."""
    host, tx, _ = entered(enabled=False, payload=b'carried in P1')
    for n in range(1 + arq.UPGRADE_SILENCE_CYCLES):
        assert host.protocol is spec.Protocol.PACTOR3 and tx.emissions[-1][1] == 'entry'
        if n == 1:
            # One grant among them is a peer still asking.
            repeat(host)
            host.tick()
        host.on_rx_event(cs(pactor1.CS_ACK_A, spec.Protocol.PACTOR1))
        host.tick()
    assert host.protocol is spec.Protocol.PACTOR1 and not host.arq.entry_pending
    assert host.arq.state is arq.State.CONNECTED
    assert tx.emissions[-1][:2] == (spec.Protocol.PACTOR1, 'packet')
    assert tx.emissions[-1][2] + bytes(host.arq._outbuf) == b'carried in P1'


def test_only_the_ceiling_closes_a_hold_through_a_granted_entry():
    budget = onair._HoldBudget(4, ceiling=20)
    assert not budget.expired(4, entry=False) and budget.expired(5, entry=False)
    assert not any(budget.expired(h, entry=True) for h in range(5, 20))
    assert budget.expired(20, entry=True) and 'ceiling' in budget.ran_out


def test_an_entry_the_peer_confirms_starts_a_fresh_idle_hold():
    """hold=4, twenty granting cycles, then the P3 answer: the link is not idle yet."""
    budget = onair._HoldBudget(4)
    assert not any(budget.expired(h, entry=True) for h in range(1, 21))
    assert not any(budget.expired(h, entry=False) for h in range(21, 26))
    assert budget.expired(26, entry=False) and 'idle cycles' in budget.ran_out


def test_a_refused_fallback_leaves_the_entry_unconfirmed():
    """Held in PACTOR-3, P1 words can neither end the entry nor credit its bytes."""
    host, tx, _ = entered(enabled=False, payload=b'never confirmed')
    host.stay_in_pactor3 = True
    credit = host.sent_total
    for _ in range(3 * arq.UPGRADE_SILENCE_CYCLES):
        host.on_rx_event(cs(pactor1.CS_ACK_A, spec.Protocol.PACTOR1))
        host.tick()
        host.on_rx_event(cs(pactor1.CS_ACK_B, spec.Protocol.PACTOR1))
        host.tick()
        assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
        assert host.arq.upgrade_unanswered and tx.emissions[-1][1] == 'entry'
    assert host.sent_total == credit
    assert bytes(host.arq._outbuf) == b'never confirmed'


def ended_quiet(payload=b'', supervisor=None):
    """A link whose first P1 packet was credited by the grant, then went quiet."""
    tx = Recorder()
    from hfmodem.shrike.ptc import PtcHost
    host = PtcHost(peer=tx, mycall='W9SSJ')
    host.p1_grant_only = host.no_p3_fallback = True
    host.arq.on_host_connect('W9SSJ', 'WS8EOC')
    host.on_rx_event(cs(pactor1.CS_SPEED, spec.Protocol.PACTOR1))
    if supervisor:
        host.arq.on_host_supervisor(supervisor)
    if payload:
        host.arq.on_host_data(payload)
    host.tick()
    first = tx.emissions[-1][2]
    repeat(host)
    host.tick()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    quiet(host, QUIET)
    assert host.arq.state is arq.State.DISCONNECTED
    return host, tx, first


def call_again(host):
    host.arq.on_host_connect('W9SSJ', '')
    host.on_rx_event(cs(pactor1.CS_SPEED, spec.Protocol.PACTOR1))
    assert host.protocol is spec.Protocol.PACTOR1 and not host.arq.entry_pending
    return bytes(host.arq._outbuf)


def test_nothing_calls_again_and_the_next_link_starts_clean():
    host, tx, _ = ended_quiet(payload=b'PAYLOAD')
    connects = tx.emissions.count((spec.Protocol.PACTOR1, 'connect', b'', 0))
    for _ in range(3 * QUIET):
        host.tick()
    assert host.arq.state is arq.State.DISCONNECTED
    assert tx.emissions.count((spec.Protocol.PACTOR1, 'connect', b'', 0)) == connects == 1
    setup = host.p1_setup_payload()
    # The host's own calls, failing before the announcement is acknowledged.
    for _ in range(3):
        assert call_again(host) == setup
        host.arq.on_host_abort()
    assert call_again(host) == setup
    host.arq.on_host_data(b'fresh')
    assert bytes(host.arq._outbuf) == setup + b'fresh'


def test_a_partly_acknowledged_supervisor_block_is_never_replayed():
    block = compress.supervisor_block('Bopaque')
    host, tx, first = ended_quiet(supervisor=block)
    setup = host.p1_setup_payload()
    # The grant credited the packet that carried the block's 0x1c prefix.
    assert first.startswith(setup) and first[len(setup):] == block[:len(first) - len(setup)]
    assert 0 < len(first) - len(setup) < len(block)
    assert 'queued for retry' not in link_events(host)[-1]
    assert call_again(host) == setup
    host.tick()
    assert tx.emissions[-1][2] == setup and not host.arq._outbuf


@pytest.mark.parametrize('guard', [True, False])
@pytest.mark.parametrize('sending', [True, False])
@pytest.mark.parametrize('entry_grid', [False, True])
def test_terminal_p1_qrt_never_keys_over_an_observed_burst(tmp_path, guard, sending,
                                                          entry_grid):
    from hfmodem.tests.shrike.test_p3_breakin_timing import duplex
    from hfmodem.tests.shrike.test_p1_entry_goodbye_1003 import current
    host, _, _ = current()
    g = onair._MasterGrid(5 * onair.FS, 60000, 0, packet_n=46080,
                          cs_n=5760, d_max_n=6240)
    tx = duplex(g, tmp_path, seconds=8)
    tx.attach(host)
    host.peer = tx
    host.arq.on_host_disconnect()
    tx.qrm_guard = guard
    if entry_grid:
        g.protocol = spec.Protocol.PACTOR3
    g.peer_onset = g.anchor
    g.peer_onset_cycle = g.cycles
    g.sending = sending
    if sending:
        g.note_peer_codeword(g.anchor, 5760, '0x59A', 'peer',
                             protocol=spec.Protocol.PACTOR1)
    assert g.key_refusal(g.anchor + 1, 46080).kind == 'observed'
    assert all(tx._refused(g.anchor + 1, 46080, 'terminal P1 QRT')
               for _ in range(2 * onair.GUARD_MAX_DROPS + 2))
    assert not tx.live.emissions


def gateway_wav(path, slots):
    """On the caller's grid: CS4 to the call, acknowledgements, 0x59A for
    `GRANTS` cycles as WS8EOC keys them, then nothing."""
    out = np.zeros((slots + 2) * SLOT_N, np.float32)
    for k in range(GRANT_FROM + GRANTS):
        word = (pactor1.CS_SPEED if k == 0 else pactor1.CS_59A if k >= GRANT_FROM
                else pactor1.CS_ACK_B if k % 2 else pactor1.CS_ACK_A)
        rf = onair._trim_silence(np.asarray(pactor1.control_signal(word, invert=k % 2),
                                            np.float32))
        at = k * SLOT_N + round((spec.P1_PACKET_S + .090) * FS)
        out[at:at + rf.size] += rf
    onair.session.write_wav(str(path), out)


def test_driver_answers_every_grant_and_ends_once_on_observed_quiet(tmp_path, monkeypatch):
    wav = tmp_path / 'gateway.wav'
    gateway_wav(wav, GRANT_FROM + GRANTS + 3 * QUIET)
    air, accepted = [], []
    tx, write = onair.RadioTx._tx, arq.PactorArq.on_host_data

    def keyed(self, audio, what, *a, **kw):
        air.append((what, self.boundary))
        return tx(self, audio, what, *a, **kw)

    def written(link, blob, **kw):
        accepted.append(blob)
        return write(link, blob, **kw)

    monkeypatch.setattr(onair.RadioTx, '_tx', keyed)
    monkeypatch.setattr(arq.PactorArq, 'on_host_data', written)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    monkeypatch.setattr(sys, 'argv', [
        'shrike.onair', '--replay', str(wav), '--hold', '24', '--max-cycles', '8',
        '--mycall', 'W9SSJ', '--dxcall', 'K7ABC', '--dial', '7100000',
        '--outdir', str(tmp_path / 'out'), '--message', MESSAGE, '--p1-grant-only',
        '--no-p3-fallback'])
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.suppress(SystemExit):
        onair.main()
    log = log.getvalue()
    entries = [at for what, at in air if 'ENTRY' in what]
    assert all('SL1 ENTRY' in what for what, _ in air if 'ENTRY' in what)
    # One entry per slot from the first grant, through the whole request train
    # and the quiet that follows it, and nothing keyed after the last of them.
    first, last = (GRANT_FROM + 1) * SLOT_N, (GRANT_FROM + GRANTS + QUIET) * SLOT_N
    assert entries[0] == first and entries[-1] >= last, log[-3000:]
    assert entries == list(range(first, entries[-1] + 1, SLOT_N))
    assert entries[-1] <= last + 2 * SLOT_N
    assert air[-1][0].find('ENTRY') >= 0
    assert not any('QRT' in what for what, _ in air)
    assert sum(what.startswith('connect->') for what, _ in air[1:]
               if _ > first) == 0
    assert accepted == [MESSAGE.encode()]
    assert 'observed whole and empty -> link failure' in log
    retained = (tmp_path / 'out' / 'p3-transfer-unconfirmed.bin').read_bytes()
    assert len(retained) == 247 and MESSAGE.encode().endswith(retained[-100:])

