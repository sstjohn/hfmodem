# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The P2 lane owns the offered slot, including setup and ARQ cleanup."""
from dataclasses import replace
import inspect
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import onair, p3acquire, pactor2, placement, robust, rxfront, spec
from hfmodem.tests.float_reference import fingerprint, assert_fingerprint
from hfmodem.shrike.arq import PactorArq, State
from hfmodem.shrike.onair import TX_ADMIT_RESERVE_S
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike import test_robust_p2_invite_1123 as invites
from hfmodem.tests.shrike.test_robust_bridge_0927 import _bridge_keys, _k4mck, FS, SLOT
from hfmodem.tests.shrike.test_robust_p3_after_answer_1122 import _robust_host


@pytest.mark.parametrize('path,offered', [('peek', 7), ('drain', 9), ('arq', 11)])
def test_claim_leaves_no_cleanup_key(tmp_path, monkeypatch, path, offered):
    """Expose closing ID at the offline TX seam, with the claimed slot aimed.

    Replay's real identify method returns before its TX seam. The claiming
    lane owns the offered boundary here; cleanup must not use that boundary
    for ID or request a QRT, regardless of which loop handed it over.
    """
    claims, ids, qrts = [], [], []
    offer, key = onair._offer_p2, onair.RadioTx._tx
    disconnect = PactorArq.on_host_disconnect

    def own(args, tx, audio, origin, slot):
        claimed = offer(args, tx, audio, origin, slot)
        if claimed:
            tx.aim(tx.raster, slot)
            claims.append(slot)
        return claimed

    def offline_key(tx, audio, what, *a, **kw):
        assert not tx.transmit and tx.rig is None
        if what.startswith('ID '):
            ids.append((tx.slot, tx.boundary, what))
            tx.refused = False
            return
        return key(tx, audio, what, *a, **kw)

    def identify(tx, call, **kw):
        tx._tx(onair.cwid.audio(call, wpm=20), f'ID {call}', identification=True)

    def qrt(arq):
        if claims:
            qrts.append(claims[-1])
        return disconnect(arq)

    monkeypatch.setattr(onair, '_offer_p2', own)
    monkeypatch.setattr(onair.RadioTx, '_tx', offline_key)
    monkeypatch.setattr(onair.RadioTx, 'identify', identify)
    monkeypatch.setattr(PactorArq, 'on_host_disconnect', qrt)
    tape = None if path == 'peek' else invites._spliced(slot7=path == 'drain')
    run = invites._run(tmp_path, monkeypatch, 'F', claims=True, tape=tape)
    assert run.invites[0].offered == offered
    assert claims == [offered]
    assert ids == [], f'closing ID used the claimed slot: {ids}'
    assert qrts == [], f'cleanup requested QRT after claiming: {qrts}'
    claimed = run.events.index(('read', offered))
    assert [e for e in run.events[claimed + 1:] if e[0] == 'key'] == [], run.keyed


class Taking:
    def __init__(self, monkeypatch):
        self.invites, self.ms, self.claims, self.renders = [], [], [], []
        self.selections = []
        self.take = robust.p2_take
        render = pactor2.data_burst

        def rendered(*a, **kw):
            self.renders.append(bool(kw.get('swapped', False)))
            return render(*a, **kw)

        monkeypatch.setattr(pactor2, 'data_burst', rendered)

    def __call__(self, invite, *ready):
        self.invites.append(invite)
        before = list(self.renders)
        start = time.perf_counter()
        claim = self.take(invite, *ready)
        self.ms.append(time.perf_counter() - start)
        self.claims.append(claim)
        assert claim is not None, 'the production P2 lane declined tape F'
        assert set(before) == {False, True}, 'both alias arrangements must be ready'
        for alias in invite.aliases:
            variant = replace(invite, aliases=(alias,))
            start = time.perf_counter()
            selected = self.take(variant, *ready)
            self.ms.append(time.perf_counter() - start)
            assert selected is not None
            self.selections.append((alias, selected))
        assert self.renders == before, 'p2_take rendered inside the admission reserve'
        return claim


@pytest.mark.realtime
@pytest.mark.parametrize('path,offered', [('peek', 7), ('drain', 9), ('arq', 11)])
def test_f_resumes_callsign_in_offered_slot(tmp_path, monkeypatch, path, offered):
    take = Taking(monkeypatch)
    resumed = []
    bridge = onair._run_robust_bridge

    def resume(*args):
        resumed.append((args[1].candidate, args[4].slot))
        return bridge(*args)

    monkeypatch.setattr(onair, '_run_robust_bridge', resume)
    tape = None if path == 'peek' else invites._spliced(slot7=path == 'drain')
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=tape)
    assert take.invites[0].offered == offered
    assert resumed and resumed[0][1] == offered
    ours = [k for k in run.sent if k[0] >= offered]
    assert ours and ours[0][0] == offered
    assert all('P2 ROBUST BRIDGE counter=1' in k[2] for k in ours)
    assert not [k for k in run.keyed if k[0] >= offered and 'SL1 ENTRY' in k[2]]
    assert 'marker=2' in ours[0][2]
    expected = _bridge_keys(robust.Bridge('W9SSJ', 0, opening='none'), 2)
    invite = take.invites[0]
    swapped = int(invite.aliases[0][1]) ^ ((offered - invite.slot) & 1)
    assert ours[0][3] == fingerprint(expected[swapped][0])
    for alias, selected in take.selections:
        swapped = int(alias[1]) ^ ((offered - invite.slot) & 1)
        assert selected.swapped == bool(swapped)
        assert_fingerprint(selected.audio, fingerprint(expected[swapped][0]))
    assert run.events.count(('take',)) == (0 if path == 'peek' else 1)
    assert max(take.ms) < TX_ADMIT_RESERVE_S / 2, take.ms
    print(f'{path}: {len(take.ms)} alias selections, max {max(take.ms)*1e6:.3f} us')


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
    assert not host.take_bridge_grant()
    assert not host.peer.p3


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


def test_late_claim_retires_the_robust_p3_entry():
    host = _robust_host()
    host.take_robust_answer()
    assert host.protocol is spec.Protocol.PACTOR3 and host.arq.entry_pending
    resume = ({'resume': True} if 'resume' in inspect.signature(host.enter_robust_bridge).parameters
              else {})
    assert host.enter_robust_bridge(**resume), 'the underway robust P3 entry cannot resume P2'
    assert host.protocol is spec.Protocol.PACTOR2 and not host.arq.entry_pending
    count = len(host.peer.p3)
    host.take_robust_answer()
    host.tick()
    assert len(host.peer.p3) == count
    assert host.take_bridge_grant()
    assert len(host.peer.p3) == count + 1 and host.arq._inflight.status == 0x1a


@pytest.mark.parametrize('max_cycles', [None, 1], ids=['default', 'one-cycle'])
def test_f_bridge_grant_hands_to_existing_p3_entry(tmp_path, monkeypatch, max_cycles):
    take = Taking(monkeypatch)
    key = onair.RadioTx._tx

    def respond(tx, audio, what, *a, **kw):
        if what.startswith('P2 ROBUST BRIDGE'):
            reply = pactor2.control_signal(6, swapped=bool(tx.slot & 1)) * .15
            at = tx.slot * SLOT + round(.9691 * FS) - pactor2.pulse_lead()
            tx.live.audio[at:at+len(reply)] = reply
        return key(tx, audio, what, *a, **kw)

    monkeypatch.setattr(onair.RadioTx, '_tx', respond)
    flags = () if max_cycles is None else ('--robust-p2-max', str(max_cycles))
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, flags=flags)
    assert take.invites[0].offered == 7
    assert [k[0] for k in run.sent if k[2].startswith('P2 ROBUST BRIDGE')] == [7]
    p3 = [k for k in run.sent if 'SL1 ENTRY' in k[2]]
    assert p3 and p3[0][0] == 8
    assert 'status=0x1a' in p3[0][2]
    assert "the bridge's entry 6: PACTOR-2 -> PACTOR-3" in run.log
    assert ('take',) not in run.events
    result = json.loads((tmp_path / 'out' / 'robust-bridge.json').read_text())
    assert result['granted'] and not result['forced']
    assert result['cycles'] == 1
    assert [(r['slot'], r['entry'], r['confirmed']) for r in result['reads']] == [(7, 6, True)]


def test_claim_after_scheduled_listen_keys_callsign(tmp_path, monkeypatch):
    """The hold's listening veto expires before the invited slot is keyed."""
    take = Taking(monkeypatch)
    schedules, starts = [], []
    due, start = onair._listen_due, onair._start_p2_claim

    def scheduled(every, keyed, last):
        result = due(every, keyed, last)
        schedules.append((every, keyed, last, result))
        return result

    def starting(tx, host, raster):
        assert not tx.transmit and tx.rig is None
        starts.append((tx.slot, tx.p2_claim.invite.offered, tx.n, tx.listening))
        return start(tx, host, raster)

    monkeypatch.setattr(onair, '_listen_due', scheduled)
    monkeypatch.setattr(onair, '_start_p2_claim', starting)
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=invites._spliced(),
                       flags=('--listen-every', '8'))
    assert [(i.slot, i.offered) for i in take.invites] == [(9, 11)]
    assert starts == [(10, 11, 8, True)]
    assert (8, 8, 0, True) in schedules
    assert any('slot 10,' in line and 'LISTENING CYCLE' in line
               for line in run.log.splitlines())
    assert not [k for k in run.sent if k[0] == 10]
    calls = [k for k in run.sent if k[2].startswith('P2 ROBUST BRIDGE')]
    assert calls and calls[0][0] == 11, run.log
    assert calls[0][3] == fingerprint(take.claims[0].audio)
    assert not [k for k in run.keyed if k[0] >= 11 and 'SL1 ENTRY' in k[2]]


@pytest.mark.parametrize('path,offered', [('peek', 7), ('drain', 9), ('arq', 11)])
def test_claim_uses_all_default_callsign_attempts(tmp_path, monkeypatch, path, offered):
    """Each configured callsign attempt gets a key and its own response read."""
    take = Taking(monkeypatch)
    tape = None if path == 'peek' else invites._spliced(slot7=path == 'drain')
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=tape)
    assert take.invites[0].offered == offered
    assert take.claims[0].bridge.max_cycles == 10
    slots = list(range(offered, offered + 10))
    calls = [k for k in run.sent if k[2].startswith('P2 ROBUST BRIDGE')]
    assert [k[0] for k in calls] == slots, run.log
    expected = _bridge_keys(robust.Bridge('W9SSJ', 0, opening='none'), 2)
    for n, key in enumerate(calls):
        swapped = take.claims[0].swapped ^ bool(n % 2)
        assert key[3] == fingerprint(expected[swapped][0])
    result = json.loads((tmp_path / 'out' / 'robust-bridge.json').read_text())
    assert not result['granted'] and not result['forced']
    assert result['cycles'] == 10
    assert [r['slot'] for r in result['reads']] == slots
    assert not [k for k in run.keyed if k[0] >= offered and 'SL1 ENTRY' in k[2]]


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
                peer.phase = tx.p2_claim.invite.phase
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


def _offline_closing_id(tx, call):
    """Use native ID guard ageing and late-slot retries with replay accounting."""
    assert not tx.transmit and tx.rig is None
    audio = onair.cwid.audio(call, wpm=tx._host_cw_lpm / 5,
                            tone_hz=sum(onair.occupied_hz('pactor')) / 2)
    tx._advance_aim(check_late=True)
    settle_n = round(tx.settle * FS)
    for _ in range(onair.ISS_GUARD_CYCLES + 2):
        for _ in range(onair.ISS_GUARD_CYCLES + 2):
            refusal, slot = onair._id_guard_step(
                tx.live, tx.raster, tx.slot, tx.boundary,
                settle_n, settle_n + len(audio), settle_n)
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


def test_late_claim_requeues_unacknowledged_p1_message(tmp_path, monkeypatch):
    """A callsign grant cannot acknowledge the P1 payload displaced by P2."""
    take = Taking(monkeypatch)
    peer = _claim_contact_peer(monkeypatch, acknowledge_payload=False)
    starts, grants = [], []
    start, grant = onair._start_p2_claim, PtcHost.take_bridge_grant

    def starting(tx, host, raster):
        starts.append((tx.p2_claim.invite.slot, tx.p2_claim.invite.offered,
                       host.protocol, bytes(host.arq._inflight.payload),
                       _payload_account(host)))
        return start(tx, host, raster)

    def granted(host, **kw):
        before = _payload_account(host)
        result = grant(host, **kw)
        grants.append((result, before, _payload_account(host)))
        return result

    monkeypatch.setattr(onair, '_start_p2_claim', starting)
    monkeypatch.setattr(PtcHost, 'take_bridge_grant', granted)
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=_claim_tape(11),
                       flags=('--message', 'HELLO'))
    pending = (5, 0, b'HELLO', 0, 0)
    assert starts == [(11, 13, spec.Protocol.PACTOR1, b'HELLO', pending)]
    p1 = [r for r in peer.keys if r['what'].startswith('P1 pkt') and r['payload'] == b'HELLO']
    assert p1 and p1[0]['slot'] == 12 and p1[0]['confirmed'] == 0, run.log
    assert grants == [(True, pending, pending)], grants
    resent = [r for r in peer.keys if r['protocol'] is spec.Protocol.PACTOR3
              and r['what'].startswith('SL') and not r['entry'] and r['payload'] == b'HELLO']
    assert resent and resent[0]['slot'] > 13, run.log
    assert all(r['confirmed'] == 0 for r in resent)
    assert peer.host.sent_total == 0
    assert [k[2].split(' counter=')[0] for k in run.sent if k[0] == 13] == ['P2 ROBUST BRIDGE']


def test_completed_claimed_contact_keys_closing_id(tmp_path, monkeypatch):
    """Normal QRT completion releases claim ownership before closing CW ID."""
    take = Taking(monkeypatch)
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
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=_claim_tape())
    assert take.invites[0].offered == 7
    assert "the bridge's entry 6: PACTOR-2 -> PACTOR-3" in run.log
    assert peer.host.arq.goodbye_acked
    assert peer.host.arq.state in (State.DISCONNECTED, State.LISTENING)
    assert len(ends) == 1 and ends[0][:2] == (True, False)
    assert len(ids) == 1 and ids[0][1] > 7 and ids[0][2], (ids, run.log)
    assert len([k for k in run.sent if k[2].startswith('ID ')]) == 1
    assert run.sent[-1][2] == f'ID {ids[0][0].upper()}'
    assert ends[0][2] is None
    assert [k[2].split(' counter=')[0] for k in run.sent if k[0] == 7] == ['P2 ROBUST BRIDGE']


CLAIM_EXIT_REASONS = (
    'normal-disconnect', 'gateway-disconnect', 'gateway-qrt',
    'link-timeout', 'link-loss-before-read', 'link-loss-after-read',
    'callsign-budget-exhausted', 'tx-refused-first', 'tx-refused-repeat',
    'operator-disconnect-before-read', 'operator-disconnect-after-read',
    'operator-abort', 'hold-budget-ended', 'hold-ceiling', 'p3-entry-unanswered',
    'qrt-unanswered', 'grant-rejected', 'resume-rejected', 'resume-terminal',
    'forced-entry-disconnect',
)


@pytest.mark.parametrize('reason', CLAIM_EXIT_REASONS)
def test_every_claimed_bridge_exit_keys_closing_id(tmp_path, monkeypatch, reason):
    """Ordinary exits owe one final ID outside the offered slot.

    Like P4's link_down-reasons pin, lifecycle faults enter at the real state
    boundaries. Callsign grants and P3 ACKs use audio; refusal uses TX admission.
    Interrupts, exceptions and hardware failures retain P4's immediate-unkey
    policy. Replay's ID adapter reaches real TX admission without hardware.
    """
    take = Taking(monkeypatch)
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
    start, run_bridge, read = onair._start_p2_claim, onair._run_robust_bridge, robust.Bridge.read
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

    def starting(tx, host, raster):
        seen.host, seen.tx = host, tx
        assert isinstance(tx.p2_claim, robust.P2Claim)
        if reason == 'resume-rejected':
            host.settings['MYLEVEL'] = '1'
        elif reason == 'resume-terminal':
            host.arq.on_host_disconnect()
        result = start(tx, host, raster)
        if reason in ('resume-rejected', 'resume-terminal'):
            assert result is None
            seen.triggered.append(reason)
        else:
            assert result is take.claims[0].bridge
        return result

    def running(args, bridge, live, raster, tx, host, sessrx, outdir):
        assert live is not None and bridge is take.claims[0].bridge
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
            host.settings['MYLEVEL'] = '2'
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
    monkeypatch.setattr(onair, '_start_p2_claim', starting)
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
        flags = ('--robust-p3-without-grant', '1')
    run = invites._run(tmp_path, monkeypatch, 'F', take=take, tape=_claim_tape(), flags=flags)
    assert len(take.invites) == 1 and take.invites[0].offered == 7
    if reason == 'callsign-budget-exhausted':
        assert seen.calls == 1 and take.claims[0].bridge.cycles == 1
        assert take.claims[0].bridge.heard[0]['entry'] is None
    elif reason == 'hold-budget-ended':
        assert "the hold's 12 idle cycles ran out" in run.log and seen.closing
        assert peer.host.arq.goodbye_acked
    elif reason == 'hold-ceiling':
        assert "the 3-slot ceiling on one station's hold" in run.log and seen.closing
        assert peer.host.arq.goodbye_acked
    elif reason == 'p3-entry-unanswered':
        assert 'robust P3 entry unanswered; observe window complete' in run.log
        assert any(exhausted for exhausted, _ in seen.aborts)
    elif reason == 'qrt-unanswered':
        assert seen.closing
        assert any(r['what'].startswith('SL') and r['status'] & spec.STATUS_QRT
                   for r in peer.keys)
        assert peer.host.arq.state in (State.DISCONNECTED, State.LISTENING)
        assert not peer.host.arq.goodbye_acked
    else:
        assert seen.triggered == [reason], run.log
    if reason in ('resume-rejected', 'resume-terminal'):
        assert seen.outcomes == [] and seen.calls == 0
    else:
        assert seen.outcomes == [reason in p3_exits]
    if reason.endswith('before-read') or reason in ('operator-abort', 'tx-refused-first'):
        assert take.claims[0].bridge.cycles == 0
    if reason.endswith('after-read') or reason in ('link-timeout', 'tx-refused-repeat'):
        assert take.claims[0].bridge.cycles == 1
    if reason == 'grant-rejected':
        assert take.claims[0].bridge.heard[-1]['entry'] == 6
    if reason == 'forced-entry-disconnect':
        result = json.loads((tmp_path / 'out' / 'robust-bridge.json').read_text())
        assert result['forced'] and result['granted']
    if reason in ('normal-disconnect', 'forced-entry-disconnect'):
        assert peer.host.arq.goodbye_acked
    if reason == 'gateway-qrt':
        assert seen.host.arq.state in (State.DISCONNECTED, State.LISTENING)
    ids = [k for k in seen.keys if k[0].startswith('ID ')]
    assert len(seen.ids) == len(ids) == 1, (seen.ids, seen.keys, run.log)
    assert seen.keys[-1] == ids[0] and ids[0][1] > take.invites[0].offered
    assert seen.keys[0][3] <= seen.keys[1][2]
    assert ids[0][2] is not None and all(k[3] <= ids[0][2] for k in seen.keys[:-1])
    assert seen.tx.p2_claim is None
    offered = [k for k in run.sent if k[0] == take.invites[0].offered]
    assert all(k[2].startswith('P2 ROBUST BRIDGE') for k in offered), offered


def test_take_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    wave = _bridge_keys(robust.Bridge('W9SSJ', 0, opening='none'), 1)[0][0].copy()
    reference = fingerprint(wave)
    at = int(np.argmax(np.abs(wave)))
    wave[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_fingerprint(wave, reference)
