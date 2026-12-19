# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict, replace
from functools import cache

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.shrike.test_p4_late_answer_1215 import (
    n, normal, read_word, receiver_turn, shorts)
from hfmodem.tests.shrike.test_p4turn import machine


def ledger(turn, queue):
    return (turn.state, turn.counter, turn.repeats, turn.data_repeats,
            turn.outbox.inflight, bytes(queue._outbuf), queue._p4_lent,
            queue._buffer_raw, queue.tx_acked_bytes, turn.adapter.result,
            dict(turn.adapter._receipts), turn._receive_epoch,
            turn.keyed_ack, turn._register, dict(turn._emissions),
            dict(turn._emission_epoch), set(turn._decided), set(turn._dropped),
            turn._peer_generation, turn._receipt, turn._opening_prefix)


@pytest.mark.parametrize('name,grant,start,end', [
    ('ve3kpg-1545', 118.041417, 118., 125.),
    ('ve3kpg-1532', 100.589229, 100.8, 108.),
])
def test_recorded_idle_proposals_words_and_ledgers_match_without_replacement(name, grant, start, end):
    # Rows 33/35/38, A2/A6: arm alone retains every ordinary taking word.
    old, oq, delivered = receiver_turn(name, grant)
    new, nq, staged_delivery = receiver_turn(name, grant)
    for reg, _ in shorts(name, start, end):
        due = reg.observation.stream_sample + n(.925)
        now = due-old.lead
        for turn in (old, new):
            turn.observe(reg, now=now-1)
        expected = old.decide(now)
        before = ledger(new, nq)
        actual = new.arm(due)
        assert actual == expected
        assert new.arm(due) is actual and new.decide(now) is actual
        assert ledger(new, nq) == before
        assert new.can_key(actual)
        assert new.keyed() == old.keyed()
        assert ledger(new, nq) == ledger(old, oq)
    assert delivered == staged_delivery == []


@cache
def body_input():
    # Row 13, A1 15:29Z: recorded login BODY and its taking X27.
    from hfmodem.tests.evidence import OPERATOR_DATA, require_input
    from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
    import json
    capture = OPERATOR_DATA / 'captures' / 'onair-20261215T152958042248Z-ac782725-2e54-4b6c-9ce3-efc8e7642693'
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    audio, submitted = tape(capture), tape(capture, 'submitted-tx.json')
    entry = next(e for e in probe['emissions'] if e.get('kind') == Kind.BODY and e.get('payload'))
    from hfmodem.shrike import p4oracle
    from hfmodem.shrike.p4host import source_payload
    submitted_at = entry.get('output_enqueue_sample', entry['audio_start']-2532)
    head = read_word(submitted, submitted_at, 0.)
    origin = submitted_at-n(.1)
    frame = p4oracle.body_after(submitted[origin:submitted_at+n(.86)], 48000, origin, head)
    payload = bytes.fromhex(entry['payload'])
    assert head.word == 'Y27' and frame is not None and frame.status.byte == entry['status']
    assert source_payload(frame.status, frame.data) == payload
    ack = next(h for h in probe['heard'] if h.get('word') == 'X27'
               and not h['provisional'] and h['onset_sample'] > entry['audio_start'])
    obs = read_word(audio, ack['onset_sample'], ack['cfo_hz'])
    # The probe's 60000 slot translates this exact recorded packet/answer pair.
    offset = entry['audio_start']
    obs = replace(obs, stream_sample=obs.stream_sample-offset,
                  origin=obs.origin-offset, after=None if obs.after is None else obs.after-offset)
    return payload, obs


def body_sender():
    payload, obs = body_input()
    turn, queue = machine(data='body', breakin='stock', answer_offset=.925,
                           prekey_lead=.074, managed_application=True)
    queue.on_host_data(payload)
    turn._data(0, kind=Kind.BODY)
    assert turn.keyed().payload == payload and len(payload) == 31
    return turn, queue, RegisteredObservation(obs, Registered.NEW, responds_to=0)


def test_late_recorded_x27_replaces_body_without_rolling_or_early_credit():
    legacy, legacy_queue, registered = body_sender()
    legacy.observe(registered, now=56928)
    assert legacy_queue.tx_acked_bytes == 31
    assert legacy.decide(56928).stream_sample == 120000
    turn, queue, reg = body_sender()
    fallback = turn.arm(60000)
    assert fallback.kind == Kind.BODY and fallback.repeat
    before = ledger(turn, queue)
    published = turn.replace(60000, [(reg, 56928)], now=56928, publishable=lambda: True)
    assert published.kind == Kind.NORMAL and published.stream_sample == 60000
    assert published.payload == b'' and turn.can_key(published)
    assert not turn.can_key(fallback) and ledger(turn, queue) == before
    sent = turn.keyed()
    assert sent == published and queue.tx_acked_bytes == 31
    assert turn.outbox.inflight == b'' and turn.counter == 1
    with pytest.raises(RuntimeError, match='no proposal'):
        turn.keyed()
    with pytest.raises(ValueError, match='not armed'):
        turn.replace(60000, [(reg, 56928)], now=56928, publishable=lambda: True)


@pytest.mark.parametrize('expire', ['entry', 'prepare', 'publication'])
def test_expiry_retains_fallback_and_processes_recorded_ack_after_its_key(expire):
    # Rule 1 / row 2: no publication after admission; A1's checked X27
    # still takes the keyed bytes once when processed behind the fallback.
    turn, queue, reg = body_sender()
    fallback = turn.arm(60000)
    before = ledger(turn, queue)
    checks = iter([False] if expire == 'entry' else [True, False])
    published = turn.replace(60000, [(reg, 56928)], now=56928,
        publishable=lambda: next(checks),
        prepare=(lambda proposal: False) if expire == 'prepare' else None)
    assert published is fallback and turn.can_key(fallback)
    assert ledger(turn, queue) == before
    assert turn.keyed() == fallback
    assert queue.tx_acked_bytes == 31 and turn.last.stream_sample == 60000


def test_late_recorded_control_uses_real_completion_clock_and_same_slot():
    # Rows 33/38, A6: a fully read v13 still owns its admissible answer.
    turn, queue, delivered = receiver_turn('ve3kpg-1545', 118.041417)
    reg, completed = shorts('ve3kpg-1545', 118., 119.)[0]
    slot = reg.observation.stream_sample+n(.925)
    fallback = turn.arm(slot)
    before = ledger(turn, queue)
    published = turn.replace(slot, [(reg, completed)], now=completed, publishable=lambda: True)
    assert fallback.word == 'V27' and published.word == 'X27'
    assert published.current_slot == reg.observation.stream_sample
    assert published.stream_sample == slot and published.current_slot_accepted
    assert ledger(turn, queue) == before and delivered == []
    turn.keyed()
    assert delivered == [] and queue.tx_acked_bytes == 0


def test_unused_slot_api_leaves_observe_decide_unchanged():
    old, oq, reg = body_sender()
    new, nq, _ = body_sender()
    old.observe(reg, now=56928)
    new.observe(reg, now=56928)
    assert asdict(old.decide(56928)) == asdict(new.decide(56928))
    assert old.keyed() == new.keyed() and ledger(old, oq) == ledger(new, nq)


def test_admission_summary_counts_publication_and_the_actual_proposals_deadline():
    # Rule 1, A1/A12 rolled-deadline defect: 46.784 keys cannot borrow
    # 48.034's budget. Planning lateness alone is not an admission miss.
    from hfmodem.shrike.p4budget import decision_summary
    from hfmodem.tests.evidence import OPERATOR_DATA, require_input
    import json
    path = OPERATOR_DATA / 'captures' / 'onair-20261215T152958042248Z-ac782725-2e54-4b6c-9ce3-efc8e7642693' / 'p4-probe.json'
    rows = json.loads(require_input(path).read_text())['link_events']
    rolled = next(dict(e) for e in rows if e['event'] == 'Decision'
                  and e.get('proposed_at') == 2245637)
    rolled['admission_at'] = rolled['proposed_at']-1476-1440
    rolled['published_at_sample'] = rolled['now_sample']
    assert rolled['now_sample'] < rolled['decision_at']
    assert decision_summary([rolled], [], 48000)['overdue_decisions'] == 1
    timely = dict(rolled, published_at_sample=rolled['admission_at'],
                  now_sample=rolled['admission_at']+1)
    assert decision_summary([timely], [], 48000)['overdue_decisions'] == 0


def test_recorded_normal_defers_source_delivery_until_key_and_retains_registry_identity():
    # Rows 33/35, A2 44.765: source and response authority survive staging.
    from types import SimpleNamespace
    packet = normal()
    at = packet.observation.stream_sample
    due = at+n(.925)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn._open_receive_epoch(at-n(1.25))
    from hfmodem.shrike.p4turn import Proposal, State
    turn._next = Proposal(Kind.WORD, at-n(.325), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    fallback = turn.arm(due)
    before = ledger(turn, queue)
    published = turn.replace(due, [(packet, due-turn.lead+n(.010))],
        now=due-turn.lead+n(.010), publishable=lambda: True)
    assert published.word == 'V27' and fallback.word == 'X27'
    assert ledger(turn, queue) == before and delivered == []
    assert turn.decision_view.events[-1] is packet
    turn.keyed()
    assert len(delivered) == 1 and delivered[0].startswith(b'120 daily minutes remaining')
    assert turn.events[-1] is packet and queue.tx_acked_bytes == 0


def test_expired_recorded_packet_still_protects_its_measured_span():
    # Rule 1, A2's actual normal span remains protection when publication expires.
    packet = normal()
    at = packet.observation.stream_sample
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925)
    from hfmodem.shrike.p4turn import Proposal, State
    turn._next = Proposal(Kind.WORD, at-n(1.25), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    turn.arm(at+n(.925))
    before = ledger(turn, queue)
    turn.replace(turn.armed_slot, [(packet, at+n(.85))], now=at+n(.85), publishable=lambda: False)
    assert not turn.peer_packet_fits(Proposal(Kind.BODY, at+n(.5)), n(.8))
    assert ledger(turn, queue) == before
    turn.cancel_slot(replay=False)
    assert not turn.peer_packet_fits(Proposal(Kind.BODY, at+n(.5)), n(.8))
    assert ledger(turn, queue) == before


@pytest.mark.parametrize('name,first,heard,start,end', [
    ('onair-20261215T153530205361Z-e41cf062-9793-4ff7-b582-d962160e6863', 141.294458, 'V27', 144, 164),
    ('onair-20261215T154953449020Z-ee526c05-1c02-4a68-846f-9a63255b16db', 70.689625, 'T27', 74, 90),
])
def test_recorded_sender_proposals_and_byte_ledgers_match_with_arm_only(name, first, heard, start, end):
    # Rows 6/7, A3/A7: arm alone preserves repeats, taking words and fill.
    from hfmodem.tests.shrike.test_p4_budget_1215 import sender, words
    old, oq = sender(name, first, heard)
    new, nq = sender(name, first, heard)
    for obs in words(name, start, end):
        completed = obs.stream_sample+n(.250)
        reg = RegisteredObservation(obs, Registered.NEW, responds_to=old.last.stream_sample)
        for turn in (old, new):
            turn.observe(reg, now=completed)
        old.silence(completed)
        expected = old.decide(completed)
        before = ledger(new, nq)
        published = new.arm(expected.stream_sample, now=completed)
        assert published == expected and ledger(new, nq) == before
        assert new.keyed() == old.keyed()
        assert ledger(new, nq) == ledger(old, oq)


@pytest.mark.parametrize('expire_at_key', [False, True])
def test_staged_parse_resumes_the_original_delivery_journal_without_repeating_callback(expire_at_key):
    # Rule 3 / source rule: A2's actual field under an interrupted
    # callback retains its journal. No stock tape covers local callback retry.
    from types import SimpleNamespace
    from hfmodem.shrike.p4host import P4LateFrame, source_payload
    from hfmodem.shrike.p4turn import Proposal, State
    packet = normal()
    obs = packet.observation
    at, due = obs.stream_sample, obs.stream_sample+n(.925)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925)
    turn._open_receive_epoch(at-n(1.25))
    turn._next = Proposal(Kind.WORD, at-n(.325), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    delivered = []
    target = turn.adapter
    target.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    payload = source_payload(obs.frame.status, obs.frame.data)
    admitted = [True]
    def interrupted():
        target._callback('deliver', payload)
        raise P4LateFrame
    with pytest.raises(P4LateFrame):
        target._guarded(('accept', obs.frame.status.byte, obs.frame.data), interrupted,
                        admit=lambda: admitted[0])
    journal = target._delivery_journal
    assert delivered == [payload] and len(journal['done']) == 1
    turn.arm(due)
    now = due-turn.lead+n(.010)
    published = turn.replace(due, [(packet, now)], now=now, publishable=lambda: True)
    assert published.word == 'V27' and target._delivery_journal is journal
    assert delivered == [payload]
    admitted[0] = not expire_at_key
    turn.keyed()
    assert target._delivery_journal is None and delivered == [payload]


def test_ordinary_observe_after_arm_retains_the_legacy_commit_and_proposal():
    # Row 13, A1: opting out of replacement retains observe/decide accounting.
    old, oq, reg = body_sender()
    new, nq, _ = body_sender()
    new.arm(60000)
    for turn in (old, new):
        turn.observe(reg, now=56928)
    assert new.armed_slot is None
    assert new.decide(56928) == old.decide(56928)
    assert new.keyed() == old.keyed() and ledger(new, nq) == ledger(old, oq)


@pytest.mark.parametrize('cut', [0, 10])
def test_host_write_after_publication_cannot_enlarge_the_keyed_loan(cut):
    # Rule 3 / source rule: A1's recorded bytes stand for two new
    # host writes here; no stock tape covers local publication races.
    turn, queue, reg = body_sender()
    source = turn.outbox.inflight
    if cut:
        queue.on_host_data(source[:cut])
    turn.arm(60000)
    published = turn.replace(60000, [(reg, 56928)], now=56928, publishable=lambda: True)
    assert published.payload == source[:cut]
    queue.on_host_data(source[cut:])
    assert turn.keyed() == published
    assert turn.outbox.inflight == queue._p4_lent == source[:cut]
    assert bytes(queue._outbuf) == source[cut:] and queue.tx_acked_bytes == 31


def test_refused_slot_retains_recorded_ack_without_settling_before_the_next_key():
    # Rule 3 / A1's X27: local refusal cannot commit a staged ACK;
    # no stock tape covers the local refusal/retry transaction.
    turn, queue, reg = body_sender()
    turn.arm(60000)
    turn.replace(60000, [(reg, 56928)], now=56928, publishable=lambda: True)
    before = ledger(turn, queue)
    turn.cancel_slot(replay=False)
    assert ledger(turn, queue) == before and queue.tx_acked_bytes == 0
    turn.arm(120000)
    published = turn.replace(120000, now=116448, publishable=lambda: True)
    assert published.kind == Kind.NORMAL and published.stream_sample == 120000
    assert ledger(turn, queue) == before
    turn.keyed()
    assert queue.tx_acked_bytes == 31 and turn.last.stream_sample == 120000


def test_recorded_mail_long_refines_the_prefix_slot_and_delivers_only_on_key(monkeypatch):
    # Rule 1 / rows 33/43: WS8EOC 00:21Z's FS Y long refines its prefix
    # inside the same answer opportunity; the earlier greeting stays whole.
    from hfmodem.shrike.p4host import P4Host, source_payload
    from hfmodem.shrike.p4turn import P4Turn
    from hfmodem.tests.shrike import test_p4_chirp_flight_1213 as mail
    callback, replace_slot = P4Host._callback, P4Turn.replace
    delivered, replacements = [], []

    def callback_at_key(host, name, *args):
        journal = host._delivery_journal if host._transaction else None
        replay = journal is not None and host._effect_cursor < len(journal['done'])
        result = callback(host, name, *args)
        if name == 'deliver' and not replay:
            delivered.append(args[0])
        return result

    def published(turn, slot, observations=(), **kwargs):
        observations = tuple(observations)
        before = ledger(turn, turn.outbox.arq)
        proposal = replace_slot(turn, slot, observations, **kwargs)
        for reg, _ in observations:
            obs = reg.observation
            if (obs.kind == Kind.LONG and obs.frame is not None
                    and source_payload(obs.frame.status, obs.frame.data) == b'FS Y\r'):
                assert proposal.stream_sample == obs.stream_sample+n(3.425)
                assert 0 < abs(proposal.stream_sample-slot) <= n(.035)
                assert turn.can_key(proposal) and ledger(turn, turn.outbox.arq) == before
                assert b'FS Y\r' not in b''.join(delivered)
                replacements.append(proposal)
        return proposal

    monkeypatch.setattr(P4Host, '_callback', callback_at_key)
    monkeypatch.setattr(P4Turn, 'replace', published)
    mail.flown.cache_clear()
    mail.flown()
    assert len(replacements) == 1
    assert b''.join(delivered).count(b'FS Y\r') == 1
    assert b''.join(delivered).startswith(b'RMS Trimode')
