# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""P2 claims and admitted bridge setup, payload accounting and cleanup."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p3acquire, pactor2, placement, robust, rxfront, spec
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.shrike.arq import PactorArq, State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike import test_robust_p2_invite_1123 as invites
from hfmodem.tests.shrike.test_robust_bridge_0927 import _bridge_keys, _k4mck, FS, SLOT
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _robust_host


@pytest.mark.parametrize('slot,offered', [(6, 7), (8, 9), (10, 11)])
@pytest.mark.parametrize('swapped', [False, True])
def test_prepared_claim_selects_alias_without_render(monkeypatch, slot, offered, swapped):
    bridge = robust.Bridge('W9SSJ', 0, opening='none')
    bridge.prepare()
    invite = robust.P2Invite(slot, offered, .9691, 0., 1, 3,
                             ((slot * SLOT, swapped, int(swapped) ^ (slot & 1)),), 18)
    monkeypatch.setattr(pactor2, 'data_burst', lambda *a, **kw: pytest.fail('late render'))
    claim = robust.p2_take(invite, bridge)
    assert claim is not None and claim.swapped == (not swapped)
    assert claim.audio is bridge.packets[claim.swapped][0]
    assert 'P2 ROBUST BRIDGE counter=1' in claim.what


def test_bridge_reads_k4mck_through_shared_prefix_reader(monkeypatch):
    calls = []
    read = robust.acquire

    def shared(*a, **kw):
        calls.append(kw)
        return read(*a, **kw)

    monkeypatch.setattr(robust, 'acquire', shared)
    tape = _k4mck()
    bridge = robust.Bridge('K4MCK', round(.991 * FS))
    for slot, entry, granted in [(1, 0, False), (2, 6, True)]:
        got, _ = bridge.read(tape[slot*SLOT:(slot+1)*SLOT], slot*SLOT, slot*SLOT, slot)
        assert bridge.heard[-1]['entry'] == entry and got == granted
    assert len(calls) == 2
    assert all(c['bits'] == robust.P2_PREFIX_BITS for c in calls)


def test_p2_bridge_preserves_ceiling():
    host = _robust_host(pactor2_only=True)
    host.settings['MYLEVEL'] = '2'
    assert host.enter_robust_bridge()
    assert host.settings['MYLEVEL'] == '2'
    assert not host.allows_protocol(spec.Protocol.PACTOR3)
    assert not host.allows_protocol('PACTOR-4')
    assert host.p1_announcement_bits(3) in (0, 1)
    # Class B, NC3Z 12-17 (39ece9ca7): a confirmed bridge entry 6 is the
    # peer's continuation of the bridge we placed. It is followed for this
    # contact only; the configured ceiling stands and returns at link end.
    assert host.take_bridge_grant()
    assert host.protocol is spec.Protocol.PACTOR3 and host.peer.p3
    assert host.settings['MYLEVEL'] == '2' and not host.allows_protocol('PACTOR-4')
    host.disconnected()
    assert not host.allows_protocol(spec.Protocol.PACTOR3)


def test_p2_limited_trial_refuses_robust_p3():
    args = onair.build_parser().parse_args([
        '--connect', 'robust', '--after-robust', 'p3', '--pactor2-only'])
    onair._p1_response_defaults(args)
    assert args.pactor2_only
    assert args.p1_status_bits45 == 1
    with pytest.raises(SystemExit, match='rules out'):
        onair._connect_defaults(args)


def test_p2_capped_bridge_refuses_forced_p3():
    host = _robust_host(pactor2_only=True)
    host.settings['MYLEVEL'] = '2'
    assert host.enter_robust_bridge()
    assert not host.take_bridge_grant(forced=True)
    assert host.protocol is spec.Protocol.PACTOR2
    assert not host.peer.p3


def test_late_claim_retires_a_granted_p3_entry():
    host = _robust_host()
    host.take_robust_answer()
    assert host.take_bridge_grant()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    assert host.enter_robust_bridge(resume=True)
    assert host.protocol is spec.Protocol.PACTOR2 and not host.arq.entry_pending
    count = len(host.peer.p3)
    host.take_robust_answer()
    host.tick()
    assert len(host.peer.p3) == count
    assert host.take_bridge_grant()
    assert len(host.peer.p3) == count + 1 and host.arq._inflight.status == 0x1a


@pytest.mark.parametrize('reason', ['ceiling', 'terminal'])
def test_claim_resume_refusal_does_not_key(reason):
    host = _robust_host()
    bridge = robust.Bridge('W9SSJ', 0, opening='none')
    bridge.prepare()
    invite = robust.P2Invite(6, 7, .9691, 0., 1, 3, ((6 * SLOT, False, 0),), 18)
    tx = SimpleNamespace(p2_claim=robust.p2_take(invite, bridge))
    if reason == 'ceiling':
        host.settings['MYLEVEL'] = '1'
    else:
        host.arq.on_host_disconnect()
    assert onair._start_p2_claim(tx, host, object()) is None
    assert not host.peer.p3 and not host.robust_bridge_active


def test_resumed_bridge_grant_preserves_displaced_p1_payload():
    host = _robust_host()
    host.arq.on_robust_callsign_taken()     # a P1 link, as the bridgeless arms take it
    host.arq.on_host_data(b'HELLO')
    host.tick()
    assert host.arq._inflight.payload == b'HELLO'
    assert host.enter_robust_bridge(resume=True)
    pending = _payload_account(host)
    assert pending == (5, 0, b'HELLO', 0, 0)
    assert host.take_bridge_grant()
    assert _payload_account(host) == pending


@pytest.mark.parametrize('max_cycles', [1, 10])
def test_bridge_uses_every_callsign_attempt(tmp_path, monkeypatch, max_cycles):
    run = invites._run(tmp_path, monkeypatch, 'F',
                       flags=('--robust-p2-max', str(max_cycles)))
    calls = [k for k in run.sent if k[2].startswith('P2 ROBUST BRIDGE')]
    assert [k[0] for k in calls] == list(range(7, 7 + max_cycles))
    assert not any('SL1 ENTRY' in k[2] for k in run.sent)
    result = json.loads((tmp_path / 'out/robust-bridge.json').read_text())
    assert result['cycles'] == max_cycles + 1
    assert not result['granted'] and not result['forced']


def _claim_tape(first_cs1=6):
    """Fade F's early P2 replies, retaining its robust answer and later CS1."""
    tape = invites._tape('F').copy()
    tape[6 * SLOT:first_cs1 * SLOT] = 0
    return np.pad(tape, (0, max(0, 40 * SLOT - len(tape))))


def _claim_contact_peer(monkeypatch, *, acknowledge_payload, grant=True,
                        acknowledge_entry=True, acknowledge_qrt=True):
    """Reply in audio: entry 6 to the callsign, then counter-matched P3 ACKs."""
    peer = SimpleNamespace(keys=[], host=None, phase=None)
    acks = {}
    for cs in (0, 1):
        for swapped in (False, True):
            wave = np.pad(placement.control_signal(cs, swapped=swapped), (4800, 4800))
            got = p3acquire.control_signal(wave)
            assert got is not None and got.event.cs == cs
            acks[cs, swapped] = (wave * .15, got.event.start)
    key = onair.RadioTx._tx

    def respond(tx, audio, what, *a, **kw):
        assert not tx.transmit and tx.rig is None
        host = tx.host
        packet = host.arq._inflight
        row = dict(slot=tx.slot, what=what, protocol=host.protocol,
                   payload=None if packet is None else bytes(packet.payload),
                   entry=packet is not None and packet.entry,
                   status=None if packet is None else packet.status,
                   confirmed=host.arq.payload_ledger.confirmed)
        before = tx.n
        result = key(tx, audio, what, *a, **kw)
        if tx.refused or tx.n == before:
            return result
        peer.keys.append(row)
        peer.host = host
        if what.startswith('P2 ROBUST BRIDGE'):
            if peer.phase is None:
                peer.phase = .9691
                tx.live.audio[tx.slot * SLOT:] = 0
            if not grant:
                return result
            wave = pactor2.control_signal(6, swapped=bool(tx.slot & 1)) * .15
            at = tx.slot * SLOT + round(peer.phase * FS) - pactor2.pulse_lead()
        elif (peer.phase is not None and host.protocol is spec.Protocol.PACTOR3
              and what.startswith('SL') and packet is not None
              and (acknowledge_entry if packet.entry else acknowledge_payload)
              and (acknowledge_qrt or not packet.status & spec.STATUS_QRT)):
            wave, lead = acks[packet.seq & 1, bool(tx.slot & 1)]
            at = tx.slot * SLOT + round((peer.phase + .005) * FS) - lead
        else:
            return result
        assert 0 <= at and at + len(wave) <= len(tx.live.audio)
        tx.live.audio[at:at + len(wave)] = wave
        return result

    monkeypatch.setattr(onair.RadioTx, '_tx', respond)
    return peer


def _payload_account(host):
    ledger = host.arq.payload_ledger
    return (ledger.accepted, ledger.confirmed, ledger.unconfirmed,
            host.arq.tx_acked_bytes, host.sent_total)


def _offline_closing_id(tx, call, *, listen=False):
    """Use native ID guard ageing and late-slot retries with replay accounting."""
    assert not tx.transmit and tx.rig is None
    audio = onair.cwid.audio(call, wpm=tx._host_cw_lpm / 5,
                            tone_hz=sum(onair.occupied_hz('pactor')) / 2)
    if listen:
        tx._listen_before_id()
    tx._advance_aim(check_late=True)
    settle_n = round(tx.settle * FS)
    for _ in range(onair.ISS_GUARD_CYCLES + 2):
        for _ in range(onair.ISS_GUARD_CYCLES + 2):
            refusal, slot = onair._id_guard_step(
                tx.live, tx.raster, tx.slot, tx.boundary,
                settle_n, settle_n + len(audio), settle_n, all_peer=listen)
            if refusal is None:
                break
            tx.aim(tx.raster, slot)
        else:
            pytest.fail(f'closing ID guard never cleared: {refusal}')
        before = tx.n
        tx._tx(audio, f'ID {call.upper()}', strict_guard=True, identification=True)
        if not tx.refused and tx.n == before + 1:
            assert tx.slot in tx.slots_used
            return
        assert tx.refusal_cause == 'late', (tx.slot, tx.refusal_cause)
        tx.aim(tx.raster, onair._keyable_slot(
            tx.live, tx.raster, tx.raster.next_slot(tx.slot), settle_n, listen=False))
    pytest.fail('closing ID exhausted its late-slot retries')


def test_bridge_grant_does_not_acknowledge_queued_message(tmp_path, monkeypatch):
    peer = _claim_contact_peer(monkeypatch, acknowledge_payload=False)
    answer = PactorArq.on_rx_robust_answer

    def accepted(arq, entry):
        answer(arq, entry)
        arq.io._admit_terminal(b'HELLO')

    monkeypatch.setattr(PactorArq, 'on_rx_robust_answer', accepted)
    grants = []
    grant = PtcHost.take_bridge_grant

    def granted(host, **kw):
        before = _payload_account(host)
        result = grant(host, **kw)
        grants.append((result, before, _payload_account(host)))
        return result

    monkeypatch.setattr(PtcHost, 'take_bridge_grant', granted)
    run = invites._run(tmp_path, monkeypatch, 'F', tape=_claim_tape())
    # Entry 6 grants our first packet and answers none, so text typed during
    # setup waits for the entry's answer (NC3Z 12-12) and leaves behind the
    # rest of our callsign.
    assert grants == [(True, (0, 0, b'', 0, 0), (0, 0, b'', 0, 0))], grants
    resent = [r for r in peer.keys if r['protocol'] is spec.Protocol.PACTOR3
              and r['what'].startswith('SL') and not r['entry'] and r['payload']]
    assert resent and all(r['payload'] == b'j\rHEL' and r['confirmed'] == 0
                          for r in resent), run.log
    assert _payload_account(peer.host)[1] == 0 and peer.host.sent_total == 0


def test_completed_bridge_contact_keys_closing_id(tmp_path, monkeypatch):
    """Normal QRT completion closes bridge ownership before closing CW ID."""
    peer = _claim_contact_peer(monkeypatch, acknowledge_payload=True)
    ends, ids = [], []
    end = PtcHost._end_link

    def ended(host):
        bridge = host.robust_entry_from_bridge
        result = end(host)
        if bridge:
            ends.append((host.arq.goodbye_acked, host.robust_entry_from_bridge,
                         getattr(host.peer, 'p2_claim', None)))
        return result

    def identify(tx, call, **kw):
        assert tx.host.arq.goodbye_acked
        _offline_closing_id(tx, call)
        ids.append((call, tx.slot, not tx.refused))

    monkeypatch.setattr(PtcHost, '_end_link', ended)
    monkeypatch.setattr(onair.RadioTx, 'identify', identify)
    run = invites._run(tmp_path, monkeypatch, 'F', tape=_claim_tape())
    assert "the bridge's entry 6: PACTOR-2 -> PACTOR-3" in run.log
    assert peer.host.arq.goodbye_acked
    assert peer.host.arq.state in (State.DISCONNECTED, State.LISTENING)
    assert len(ends) == 1 and ends[0][:2] == (True, False)
    assert len(ids) == 1 and ids[0][1] > 7 and ids[0][2], (ids, run.log)
    assert len([k for k in run.sent if k[2].startswith('ID ')]) == 1
    assert run.sent[-1][2] == f'ID {ids[0][0].upper()}'
    assert ends[0][2] is None
    assert [k[2].split(' counter=')[0] for k in run.sent if k[0] == 7] == ['P2 ROBUST BRIDGE']


BRIDGE_EXIT_REASONS = (
    'normal-disconnect', 'gateway-disconnect', 'gateway-qrt',
    'link-timeout', 'link-loss-before-read', 'link-loss-after-read',
    'callsign-budget-exhausted', 'tx-refused-first', 'tx-refused-repeat',
    'operator-disconnect-before-read', 'operator-disconnect-after-read',
    'operator-abort', 'hold-budget-ended', 'hold-ceiling', 'p3-entry-unanswered',
    'qrt-unanswered', 'grant-rejected',
    'forced-entry-disconnect',
)


@pytest.mark.parametrize('reason', BRIDGE_EXIT_REASONS)
def test_every_admitted_bridge_exit_keys_closing_id(tmp_path, monkeypatch, reason):
    """Ordinary exits owe one final ID after the bridge keys.

    Like P4's link_down-reasons pin, lifecycle faults enter at the real state
    boundaries. Callsign grants and P3 ACKs use audio; refusal uses TX admission.
    Interrupts, exceptions and hardware failures retain P4's immediate-unkey
    policy. Replay's ID adapter reaches real TX admission without hardware.
    """
    p3_exits = {'normal-disconnect', 'gateway-disconnect', 'gateway-qrt',
               'hold-budget-ended', 'hold-ceiling', 'p3-entry-unanswered', 'qrt-unanswered',
               'forced-entry-disconnect'}
    peer = _claim_contact_peer(
        monkeypatch, acknowledge_payload=True,
        grant=reason in p3_exits - {'forced-entry-disconnect'} or reason == 'grant-rejected',
        acknowledge_entry=reason != 'p3-entry-unanswered',
        acknowledge_qrt=reason != 'qrt-unanswered')
    seen = SimpleNamespace(host=None, tx=None, outcomes=[], triggered=[],
                           calls=0, keys=[], ids=[], closing=[], aborts=[])
    run_bridge, read = onair._run_robust_bridge, robust.Bridge.read
    tick, grant = PtcHost.tick, PtcHost.take_bridge_grant
    disconnect, abort = PactorArq.on_host_disconnect, PactorArq.on_host_abort
    key = onair.RadioTx._tx
    hold_init = onair._HoldBudget.__init__

    def holding(budget, cycles, *a, **kw):
        if reason == 'hold-ceiling':
            kw['ceiling'] = 3
        hold_init(budget, cycles, *a, **kw)

    def trigger(host, when):
        if seen.triggered:
            return
        if reason == 'link-timeout' and when == 'after-read':
            host.arq._give_up('link timeout')
        elif reason == f'link-loss-{when}':
            host.arq._finish_disconnected()
        elif reason == f'operator-disconnect-{when}':
            host.arq.on_host_disconnect()
        elif reason == 'operator-abort' and when == 'before-read':
            host.arq.on_host_abort()
        else:
            return
        seen.triggered.append(reason)
        assert host.arq.terminal_pending or host.arq.state not in onair.LINKED

    def running(args, bridge, live, raster, tx, host, sessrx, outdir):
        assert live is not None
        seen.host, seen.tx, seen.bridge = host, tx, bridge
        trigger(host, 'before-read')
        result = run_bridge(args, bridge, live, raster, tx, host, sessrx, outdir)
        seen.outcomes.append(result[1])
        return result

    def reading(bridge, *a, **kw):
        result = read(bridge, *a, **kw)
        trigger(seen.host, 'after-read')
        return result

    def granted(host, **kw):
        if reason == 'grant-rejected':
            # Entry 6 outranks our own ceiling (NC3Z 12-17); only a bridge
            # that has ended, or a disconnect, turns it down.
            host.robust_bridge_active = False
        result = grant(host, **kw)
        if reason == 'grant-rejected':
            assert not result
            seen.triggered.append(reason)
        return result

    def ticking(host, *a, **kw):
        if (seen.outcomes == [True] and not seen.triggered
                and host.protocol is spec.Protocol.PACTOR3 and not host.arq.entry_pending):
            if reason in ('normal-disconnect', 'forced-entry-disconnect'):
                host.arq.on_host_disconnect()
            elif reason == 'gateway-disconnect':
                host.arq._finish_disconnected()
            elif reason == 'gateway-qrt':
                host.on_rx_event(rxfront.Event(
                    t=seen.tx.boundary / FS, kind='packet', text='gateway QRT',
                    protocol=spec.Protocol.PACTOR3,
                    packet=(1, spec.STATUS_QRT, b'', True), breakin=True))
                assert host.arq._rx_close_pending or host.arq.state not in onair.LINKED
            else:
                return tick(host, *a, **kw)
            seen.triggered.append(reason)
        return tick(host, *a, **kw)

    def disconnecting(arq, *a, **kw):
        if seen.host is not None and arq is seen.host.arq:
            seen.closing.append(arq.said_goodbye)
        return disconnect(arq, *a, **kw)

    def aborting(arq, *a, **kw):
        if seen.host is not None and arq is seen.host.arq:
            seen.aborts.append((seen.host.robust_entry_exhausted, arq.said_goodbye))
        return abort(arq, *a, **kw)

    def transmitting(tx, audio, what, *a, **kw):
        assert not tx.transmit and tx.rig is None
        refuse = False
        if what.startswith('P2 ROBUST BRIDGE'):
            seen.calls += 1
            refuse = ((reason == 'tx-refused-first' and seen.calls == 1)
                      or (reason == 'tx-refused-repeat' and seen.calls == 2))
        listening, before = tx.listening, tx.n
        if refuse:
            tx.listening = True
        try:
            result = key(tx, audio, what, *a, **kw)
        finally:
            tx.listening = listening
        if refuse:
            assert tx.refused and tx.n == before
            seen.triggered.append(reason)
        if not tx.refused and tx.n == before + 1:
            key_up, end = tx.tx_key_up, tx.tx_end
            if end is None:
                assert key_up is None and tx.raster is None and tx.boundary is None
                assert not seen.keys and tx.slot == 0 and what.startswith('connect')
                anchor = tx.live.samples
                key_up = anchor - round(tx.settle * FS)
                end = anchor + round(tx.last_dur * FS)
            assert key_up is not None and end > key_up
            seen.keys.append((what, tx.slot, key_up, end))
        return result

    def identify(tx, call, **kw):
        seen.ids.append(call)
        _offline_closing_id(tx, call)

    monkeypatch.setattr(onair._HoldBudget, '__init__', holding)
    monkeypatch.setattr(onair, '_run_robust_bridge', running)
    monkeypatch.setattr(robust.Bridge, 'read', reading)
    monkeypatch.setattr(PtcHost, 'take_bridge_grant', granted)
    monkeypatch.setattr(PtcHost, 'tick', ticking)
    monkeypatch.setattr(PactorArq, 'on_host_disconnect', disconnecting)
    monkeypatch.setattr(PactorArq, 'on_host_abort', aborting)
    monkeypatch.setattr(onair.RadioTx, '_tx', transmitting)
    monkeypatch.setattr(onair.RadioTx, 'identify', identify)
    flags = ('--robust-p2-max', '1') if reason == 'callsign-budget-exhausted' else ()
    if reason == 'forced-entry-disconnect':
        flags = ('--after-robust', 'p2', '--robust-p3-without-grant', '1')
    tape = _claim_tape()
    if reason == 'p3-entry-unanswered':
        tape = np.pad(tape, (0, 90 * SLOT))
    run = invites._run(tmp_path, monkeypatch, 'F', tape=tape, flags=flags)
    if reason == 'callsign-budget-exhausted':
        assert seen.calls == 1 and seen.bridge.cycles == 2
        assert seen.bridge.heard[-1]['entry'] is None
    elif reason == 'hold-budget-ended':
        assert "the hold's 12 idle cycles ran out" in run.log and seen.closing
        assert peer.host.arq.goodbye_acked
    elif reason == 'hold-ceiling':
        assert "the 3-slot ceiling on one station's hold" in run.log and seen.closing
        assert peer.host.arq.goodbye_acked
    elif reason == 'p3-entry-unanswered':
        # NC3Z 12-17: three unanswered copies, then PACTOR-2, then PACTOR-1
        # until 70 cycles with nothing decoded end the link with a goodbye.
        assert sum(k[0].startswith('SL1 ENTRY') for k in seen.keys) == 3
        assert 'P3 entry FAILDOWN: three unconfirmed keyed copies -> PACTOR-2' in run.log
        assert seen.closing and seen.aborts and all(said for _, said in seen.aborts)
        assert any('QRT' in k[0] for k in seen.keys) and not peer.host.arq.goodbye_acked
    elif reason == 'qrt-unanswered':
        assert seen.closing
        assert any(r['what'].startswith('SL') and r['status'] & spec.STATUS_QRT
                   for r in peer.keys)
        assert peer.host.arq.state in (State.DISCONNECTED, State.LISTENING)
        assert not peer.host.arq.goodbye_acked
    else:
        assert seen.triggered == [reason], run.log
    assert seen.outcomes == [reason in p3_exits]
    if reason.endswith('before-read') or reason == 'operator-abort':
        assert seen.bridge.cycles == 0
    if reason.endswith('after-read') or reason in ('link-timeout', 'tx-refused-first'):
        assert seen.bridge.cycles == 1
    if reason == 'tx-refused-repeat':
        assert seen.bridge.cycles == 2
    if reason == 'grant-rejected':
        assert seen.bridge.heard[-1]['entry'] == 6
    if reason == 'forced-entry-disconnect':
        result = json.loads((tmp_path / 'out' / 'robust-bridge.json').read_text())
        assert result['forced'] and result['granted']
    if reason in ('normal-disconnect', 'forced-entry-disconnect'):
        assert peer.host.arq.goodbye_acked
    if reason == 'gateway-qrt':
        assert seen.host.arq.state in (State.DISCONNECTED, State.LISTENING)
    ids = [k for k in seen.keys if k[0].startswith('ID ')]
    assert len(seen.ids) == len(ids) == 1, (seen.ids, seen.keys, run.log)
    assert seen.keys[-1] == ids[0] and ids[0][1] > 7
    assert seen.keys[0][3] <= seen.keys[1][2]
    assert ids[0][2] is not None and all(k[3] <= ids[0][2] for k in seen.keys[:-1])
    assert getattr(seen.tx, 'p2_claim', None) is None
    offered = [k for k in run.sent if k[0] == 7]
    assert all(k[2].startswith('P2 ROBUST BRIDGE') for k in offered), offered


def test_take_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    wave = _bridge_keys(robust.Bridge('W9SSJ', 0, opening='none'), 1)[0][0].copy()
    reference = fingerprint(wave)
    at = int(np.argmax(np.abs(wave)))
    wave[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(wave, reference)
