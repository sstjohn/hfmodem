# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG 40 m 2026-11-25 14:00Z, turn ladder. The gateway answered the first
body of our V27-granted turn with V27 at +0.951, a word that ends 62 ms before
our next slot: its read was still provisional at the decision, the armed repeat
keyed, the word confirmed after that key, and nothing took the ack. The same
body went out 8 times. After our close it took the turn we granted, and the
close resumed over its normals."""

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Observation, Registered
from hfmodem.shrike.p4turn import Kind, PeerPhase, Proposal, State
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_turn_and_probe_r2 import _key_close_grant

REPLY = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
CYCLE = round(1.25 * FS)
ANSWER = round(.951 * FS)


def first_body():
    m, a = machine(role='irs', data='long', managed_application=True, turn_entry='ladder')
    a.on_host_data(REPLY + b'B' * 200)
    m._begin_data_turn(10 * FS, word_yield=True, grant_word='V27')
    m.decide(10 * FS - m.lead)
    body = m.keyed()
    assert (body.kind, body.state, body.payload) == (Kind.BODY, State.ISS_DATA, REPLY[:31])
    return m, a, body


def provisional_v27(m, body):
    at = body.stream_sample + ANSWER
    reg = word('V27', at, partial=True, responds_to=body.stream_sample)
    m.observe(reg, now=at + round(.10 * FS))
    return reg


def armed_repeat(m, body, copies=1):
    """The driver's armed-repeat path: the ack word is not yet heard when the
    decision falls, so the slot keys the repeat that armed_repeat holds."""
    keyed = body
    for _ in range(copies):
        slot = keyed.stream_sample + CYCLE
        assert m.decide(slot - m.lead) is None
        assert m.armed_repeat() == slot
        m._repeat()
        keyed = m.keyed()
        assert (keyed.kind, keyed.payload) == (Kind.BODY, body.payload)
    return keyed


def test_ack_confirmed_after_the_armed_repeat_commits_and_opens_the_ladder():
    m, a, body = first_body()
    repeat = armed_repeat(m, body)
    at = body.stream_sample + ANSWER
    early = word('V27', at, partial=True, responds_to=body.stream_sample)
    m.observe(early, now=repeat.stream_sample + round(.02 * FS))
    counter = m.counter
    m.observe(word('V27', at, outcome=Registered.CONFIRMED, replaced=early.observation,
                   answered=body.stream_sample + CYCLE, responds_to=body.stream_sample),
              now=repeat.stream_sample + round(.10 * FS))
    assert m._next is not None
    assert (m._next.kind, m._next.state, m._next.value) == (Kind.SHORT, State.ISS_LADDER, 13)
    assert m._next.stream_sample == repeat.stream_sample + CYCLE
    # k0003 1473.710, 1477.460: the body goes again after the ladder, unspent.
    assert m.counter == (counter + 1) % 4 and a.tx_acked_bytes == 0


def test_ack_confirmed_after_two_armed_repeats_moves_on_from_the_last():
    m, a = machine(role='irs', data='body', managed_application=True)
    a.on_host_data(REPLY + b'B' * 200)
    m._begin_data_turn(10 * FS, word_yield=True, grant_word='V27')
    m.decide(10 * FS - m.lead)
    body = m.keyed()
    repeat = armed_repeat(m, body, copies=2)
    at = body.stream_sample + ANSWER
    early = word('X27', at, partial=True, responds_to=body.stream_sample)
    m.observe(early, now=repeat.stream_sample + round(.02 * FS))
    m.observe(word('X27', at, outcome=Registered.CONFIRMED, replaced=early.observation,
                   answered=body.stream_sample + CYCLE, responds_to=body.stream_sample),
              now=repeat.stream_sample + round(.10 * FS))
    assert a.tx_acked_bytes == len(body.payload)
    assert m._next.kind == Kind.NORMAL and m._next.payload != body.payload
    assert m._next.stream_sample == repeat.stream_sample + CYCLE


@pytest.mark.parametrize('answered', [False, True])
def test_provisional_ack_keys_the_ladder_short_and_its_confirmation_stands(answered):
    m, a, body = first_body()
    early = provisional_v27(m, body)
    assert (m._next.kind, m._next.value) == (Kind.SHORT, 13)
    assert m._next.stream_sample == body.stream_sample + CYCLE
    short = m.keyed() if answered else None
    m.observe(word('V27', early.observation.stream_sample, outcome=Registered.CONFIRMED,
                   replaced=early.observation,
                   answered=short.stream_sample if short else None,
                   responds_to=body.stream_sample),
              now=early.observation.stream_sample + round(.25 * FS))
    # k0003 1473.710, 1477.460: the body goes again after the ladder, unspent.
    assert a.tx_acked_bytes == 0 and m._data_packet is None
    if not answered:
        assert (m._next.kind, m._next.value) == (Kind.SHORT, 13)


@pytest.mark.parametrize('late', ['contradicted', 'expired', 'weak', 'y27'])
@pytest.mark.parametrize('keys', [0, 1, 2])
def test_unconfirmed_provisional_ack_rolls_back_to_the_body(late, keys):
    m, a, body = first_body()
    m.index, m.repeats = 1, 2
    word_, outcome, weak = {'contradicted': ('U27', Registered.CONTRADICTED, False),
                            'expired': ('V27', Registered.EXPIRED, False),
                            'weak': ('V27', Registered.CONFIRMED, True),
                            'y27': ('Y27', Registered.CONTRADICTED, False)}[late]
    at = body.stream_sample + ANSWER
    early = word('V27', at, partial=True,
                 responds_to=body.stream_sample)
    m.observe(early, now=at + round(.10 * FS))
    assert (m._next.kind, m._next.value) == (Kind.SHORT, 13) and m._speculative
    keyed = [m.keyed()] if keys else []
    if keys == 2:
        # The ladder runs on before the read resolves.
        m._next = replace(keyed[0], stream_sample=keyed[0].stream_sample + CYCLE)
        keyed.append(m.keyed())
    reg = word(word_, at, outcome=outcome, replaced=early.observation,
               answered=keyed[0].stream_sample if keyed else None,
               responds_to=body.stream_sample)
    reg = replace(reg, observation=replace(reg.observation, weak=weak))
    m.observe(reg, now=keyed[-1].stream_sample + round(.05 * FS) if keyed else at + round(.25 * FS))
    assert a.tx_acked_bytes == 0
    assert (m.state, m.index, m.repeats) == (State.ISS_DATA, 1, 2)
    assert not m._speculative
    last = keyed[-1].stream_sample if keyed else body.stream_sample
    if late == 'y27' and not keys:
        # The head owns its answer slot, as any Y27 to our body does; with
        # no body read behind it, the body repeats on grid.
        assert body.stream_sample + round(.951 * FS) in m.pending
        proposals = []
        for slot in (1, 2):
            due = body.stream_sample + slot * CYCLE
            proposal = m.decide(due - m.lead)
            if proposal is None:
                m.silence(due - m.lead)
                proposal = m.decide(due - m.lead)
            if proposal is not None:
                proposals.append(m.keyed())
        assert proposals and proposals[0].stream_sample <= body.stream_sample + 2 * CYCLE
        return
    assert (m._next.kind, m._next.payload, m._next.repeat) == (Kind.BODY, body.payload, True)
    assert m._next.stream_sample == last + CYCLE


def test_close_waits_out_the_peer_turn_it_granted():
    # VE3KPG 14:00Z: our V27 at 101.282 granted the gateway's Y27 + 0x40 and it
    # keyed normals as ISS from 101.6 to 107.9 s, unread. The close resumed 5 s
    # after the grant and keyed 0x20 and v37s over them, and its plan dropped
    # the answer proposed for 107.533.
    turn, _, rx, wall, grant = _key_close_grant()
    first = grant.stream_sample + round(.330 * FS)
    for n in range(6):
        at = first + n * CYCLE
        normal = Observation(Kind.NORMAL, FS, 0, at, at, .96, 0., .12)
        turn.observe(rx.register(normal), now=at + round(.85 * FS))
        due = at + round(.912 * FS)
        proposal = turn.decide(due - turn.lead)
        assert proposal is not None and proposal.state == State.IRS_ANSWER, (n, proposal)
        turn.keyed()
    assert not turn.close_context.resumed
    quiet = first + 5 * CYCLE + 5 * FS
    turn.decide(quiet)
    assert turn.close_context.resumed


# The 14:00Z turn as keyed and heard: our Y27 at 85.662, the gateway's V27s at
# 86.613 (the grant), 87.863 (its empty-slot repeat) and 89.113, 90.362, ...
# at our body + 0.951, with their recorded match and coherence.
TAPE_BODY = round(88.162 * FS)
TAPE_V27 = [(86.613, .982, .219), (87.863, .99, .2), (89.113, .993, .456),
            (90.362, .986, .41), (91.613, .985, .45)]


def tape_word(at, provisional, outcome=Registered.NEW, replaced=None, answered=None,
              responds_to=None, extent=None):
    _, score, coherence = next(row for row in TAPE_V27 if row[0] == at)
    reg = word('V27', round(at * FS), partial=provisional, outcome=outcome, replaced=replaced,
               answered=answered, responds_to=responds_to, extent=extent)
    return replace(reg, observation=replace(reg.observation, score=score, coherence=coherence))


def tape_turn():
    m, a = machine(role='irs', data='long', managed_application=True, turn_entry='ladder')
    a.on_host_data(REPLY + b'B' * 200)
    # Our bare Y27 at 85.662 asked for the turn; the gateway granted at 86.613,
    # and the grant's read and its span proof landed at 87.46, past 86.912.
    m._next = Proposal(Kind.WORD, round(85.662 * FS), word='Y27', state=State.IRS_BREAKIN)
    request = m.keyed()
    m.observe(tape_word(86.613, False, responds_to=request.stream_sample, extent=.244),
              now=round(87.46 * FS))
    assert any(e['event'] == 'turn' for e in m.link_events)
    m.decide(TAPE_BODY - m.lead)
    body = m.keyed()
    assert body.stream_sample == TAPE_BODY
    # The gateway's repeat grant before our body answers our Y27, not the body.
    m.observe(tape_word(87.863, False, responds_to=request.stream_sample, extent=.244),
              now=round(88.13 * FS))
    return m, a, body


@pytest.mark.parametrize('read', ['armed', 'speculative'])
def test_ve3kpg_tape_turn_takes_the_first_ack_once(read):
    m, a, body = tape_turn()
    early = tape_word(89.113, True, responds_to=body.stream_sample)
    if read == 'armed':
        # Live, the provisional read came 2.6 ms after the decision.
        keyed = armed_repeat(m, body)
        m.observe(early, now=keyed.stream_sample + round(.02 * FS))
    else:
        m.observe(early, now=round(89.36 * FS))
        m.decide(body.stream_sample + CYCLE - m.lead)
        keyed = m.keyed()
        assert (keyed.kind, keyed.value) == (Kind.SHORT, 13)
    m.observe(tape_word(89.113, False, Registered.CONFIRMED, early.observation,
                        keyed.stream_sample, body.stream_sample),
              now=round(89.55 * FS))
    # k0003 1473.710, 1477.460: the body goes again after the ladder, unspent.
    assert a.tx_acked_bytes == 0 and m._data_packet is None
    if read == 'armed':
        assert (keyed.kind, keyed.payload) == (Kind.BODY, body.payload)
        assert (m._next.kind, m._next.value) == (Kind.SHORT, 13)
        assert m._next.stream_sample == keyed.stream_sample + CYCLE
        short = m.keyed()
    else:
        short = keyed
    # The gateway's word to our repeat, if any, does not move a keyed ladder.
    m.observe(tape_word(90.362, False, responds_to=keyed.stream_sample),
              now=round(90.62 * FS))
    assert short.state == State.ISS_LADDER and m.state == State.ISS_LADDER
    bodies = [e for e in m._emissions.values() if e.kind == Kind.BODY and e.payload == body.payload]
    assert len(bodies) <= 2


@pytest.mark.parametrize('noise', [dict(provisional=True), dict(provisional=False, expired=True)])
def test_noise_after_the_grant_does_not_hold_off_the_close(noise):
    turn, _, rx, _, grant = _key_close_grant()
    for n in range(4):
        at = grant.stream_sample + round(.330 * FS) + n * 4 * FS
        normal = Observation(Kind.NORMAL, FS, 0, at, at, .96, 0., .12,
                             provisional=noise['provisional'])
        reg = rx.register(normal)
        if noise.get('expired'):
            reg = replace(reg, outcome=Registered.EXPIRED)
        turn.observe(reg, now=at + round(.85 * FS))
    assert turn.close_context.peer_at is None
    turn.decide(grant.stream_sample + 5 * FS + CYCLE)
    assert turn.close_context.resumed


def test_close_resumes_before_the_wall_clock_deadline():
    turn, _, _, wall, grant = _key_close_grant()
    turn.close_context.peer_at = grant.stream_sample + 4 * FS
    turn.decide(grant.stream_sample + 2 * FS)
    assert not turn.close_context.resumed
    wall[0] = turn.close_context.wall_started + 28
    turn.decide(grant.stream_sample + 3 * FS)
    assert turn.close_context.resumed


def test_close_resumes_two_long_cycles_before_its_deadline_under_a_long_peer():
    turn, _, _, _, grant = _key_close_grant()
    ctx = turn.close_context
    ctx.peer_at = ctx.end - 6 * FS
    long_cycle = round(3.75 * FS)
    turn.peer_phase = PeerPhase(ctx.end - 6 * FS, Kind.LONG, long_cycle,
                                turn._peer_generation, ())
    turn.decide(ctx.end - 2 * long_cycle - FS // 10)
    assert not ctx.resumed
    turn.decide(ctx.end - 2 * long_cycle)
    assert ctx.resumed and turn._next is not None and turn._next.stream_sample < ctx.end


@pytest.mark.parametrize('clock', ['sample', 'wall'])
def test_close_deadline_clamp_preserves_a_selected_nak_until_keyed(clock):
    turn, _, rx, wall, grant = _key_close_grant()
    ctx = turn.close_context
    at = ctx.end - 2 * FS if clock == 'sample' else grant.stream_sample + round(.330 * FS)
    if clock == 'wall':
        wall[0] = ctx.wall_started + 28
    normal = Observation(Kind.NORMAL, FS, 0, at, at, .96, 0., .12)
    turn.observe(rx.register(normal), now=at + round(.85 * FS))
    due = at + round(.912 * FS)
    now = due - turn.lead
    nak = turn.decide(now)
    assert nak is not None and nak.kind == Kind.WORD and nak.state == State.IRS_ANSWER
    assert nak.current_slot == at and not nak.current_slot_accepted
    assert nak.stream_sample == due and not ctx.resumed
    assert at in turn._decided and turn._deferred is None
    assert turn.decide(now) is nak
    keyed = turn.keyed()
    assert (keyed.word, keyed.stream_sample, keyed.current_slot) == (nak.word, due, at)
    assert keyed.state == State.IRS_ANSWER and not keyed.current_slot_accepted
    assert not ctx.resumed


def test_close_under_a_peer_that_keeps_sending_answers_every_packet_to_its_deadline():
    # Every slot owes the granted peer an answer, so the close never displaces
    # one: the link ends on the close deadline, and its closing ID goes out as
    # for every link-down reason (test_p4_closing_id_reasons_1125).
    turn, _, rx, _, grant = _key_close_grant()
    end = turn.close_context.end
    at = grant.stream_sample + round(.330 * FS)
    owed = keyed = 0
    while turn.state != State.DOWN and at < end + 2 * CYCLE:
        normal = Observation(Kind.NORMAL, FS, 0, at, at, .96, 0., .12)
        turn.observe(rx.register(normal), now=at + round(.85 * FS))
        due = at + round(.912 * FS)
        proposal = turn.decide(due - turn.lead)
        if due < end:
            owed += 1
            assert proposal is not None and proposal.state == State.IRS_ANSWER, at / FS
            assert proposal.stream_sample == due
        if proposal is not None and turn.state != State.DOWN:
            turn.keyed()
            keyed += 1
        at += CYCLE
    assert owed and keyed >= owed
    assert turn.state == State.DOWN and turn.reason == 'close deadline'



def test_y27_over_a_data_ack_speculation_still_keys_on_grid():
    m, a = machine(role='irs', data='chirp', managed_application=True)
    a.on_host_data(REPLY + b'B' * 200)
    m._begin_data_turn(10 * FS, State.ISS_DATA_ACK)
    m.decide(10 * FS - m.lead)
    data = m.keyed()
    assert m.state == State.ISS_DATA_ACK and data.kind == Kind.BODY
    cycle = CYCLE
    at = data.stream_sample + ANSWER
    early = word('V27', at, partial=True, responds_to=data.stream_sample)
    m.observe(early, now=at + round(.10 * FS))
    assert m._next is not None and m._next.kind == Kind.SHORT and m._speculative
    head = word('Y27', at, outcome=Registered.CONTRADICTED, replaced=early.observation,
                responds_to=data.stream_sample)
    m.observe(head, now=at + round(.25 * FS))
    assert not m._speculative and m.state == State.ISS_DATA_ACK
    keyed = []
    for slot in (1, 2, 3):
        due = data.stream_sample + slot * cycle
        proposal = m.decide(due - m.lead)
        if proposal is None:
            m.silence(due - m.lead)
            proposal = m.decide(due - m.lead)
        if proposal is not None:
            keyed.append(m.keyed())
    assert keyed, 'stalled'
