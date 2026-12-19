# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Caller LONG ownership, fixed-level retries, and stock/Trimode admission."""
from dataclasses import replace

import pytest

from hfmodem.shrike import p4frame
from hfmodem.shrike.p4turn import Kind, State, LONG_LADDERS, announcing, rung_below
from hfmodem.tests.shrike.test_p4turn import machine, word, body, propose_ack, FS


# The first long of a turn carries the counter its ladder's last short names:
# c2 behind v60 (k0003 1476.211, 1477.460), c3 behind v59 (S1 94.600, 95.849),
# c1 behind v61 (k0003 1490.237, 1491.487) and, by the same rule, behind v49.
FIRST = {2: 1, 3: 2, 4: 3}


def reply(m, name, *, partial=False, **kwargs):
    at = m.last.stream_sample + round((3.4 if m.last.kind == Kind.LONG else .92) * FS)
    m.observe(word(name, at, partial, responds_to=m.last.stream_sample, **kwargs), now=at + round(.25*FS))
    return m._next


def caller(payload, **kwargs):
    """Our turn as B took it at S2 104.635-108.380: an idle 0x40 body, V27,
    then the ladder and a long that carries the turn from its first byte."""
    m, a = machine(data='long', **kwargs)
    a.on_host_data(payload)
    m._body(0, 0x40, State.IRS_BREAKIN)
    request = m.keyed()
    m._begin_data_turn(request.stream_sample + round(1.25*FS), grant_word='V27',
                       offered_body=request)
    assert m.state == State.ISS_LADDER and a._buffer_raw == len(payload)
    return m, a


def taking(m):
    """A word other than the one last heard, which takes the packet."""
    return 'V27' if m._heard == 'X27' else 'X27'


def ladder(m, admission='U27'):
    for i, value in enumerate(m.ladder):
        assert m._next.value == value and m._next.header == 'A'
        m.keyed()
        reply(m, admission if i == len(m.ladder)-1 else 'X27')
    assert m._next.kind == Kind.LONG
    return m.keyed()


@pytest.mark.parametrize('level', (2, 3, 4))
@pytest.mark.parametrize('last_word', ('U27', 'X27'))
def test_complete_ladders(level, last_word):
    # The word last heard, keyed again, asks for the rung again; another takes
    # it (S2 10.282 X27, 11.532 U27 to v60). A plain word takes the announcer
    # itself (row 1), and the long waits for U27 to the next one.
    m, a = caller(b'payload', long_level=level)
    assert m.ladder == LONG_LADDERS[level]
    for i, value in enumerate(m.ladder):
        assert m._next.value == value
        m.keyed()
        if i < len(m.ladder)-1:
            reply(m, 'V27')
            assert m._next.value == value and m._next.header == 'B'
            m.keyed()
            reply(m, 'X27')
        else:
            heard = m._heard
            reply(m, last_word)
    counter = FIRST[level]
    if last_word == heard:
        assert m._next.value == m.ladder[-1] and m._next.header == 'B'
        m.keyed()
        reply(m, 'U27')
    elif last_word != 'U27':
        counter = (counter + 1) % 4
        assert (m._next.value, m._next.header) == (announcing(level, counter), 'A')
        m.keyed()
        reply(m, 'U27')
    packet = m.keyed()
    assert (packet.level, packet.status, packet.final) == (level, 0x40 | counter, True)
    reply(m, taking(m))
    assert a._buffer_raw == 0 and not m.outbox.inflight
    assert m.state == State.IRS_ANSWER and m._next is None


def test_long_override_does_not_inherit_chirp_automatic_rung_advance():
    m, _ = caller(b'payload', ladder_values=(13, 49, 53))
    m.keyed()
    reply(m, 'V27')
    assert m._next.value == 13 and m._next.header == 'B'
    event = m.link_events[-1]
    assert (event['word'], event['heard'], event['verdict']) == ('V27', 'V27', 'repeat')
    m.keyed()
    reply(m, 'X27')
    assert m._next.value == 49


def test_weak_ladder_answer_does_not_reset_retry_budget():
    m, _ = caller(b'payload')
    m.keyed()
    reply(m, 'X27')
    m.keyed()
    # S2 10.282-11.532: v60 answered with the word last heard is keyed again on B.
    reply(m, 'X27')
    assert (m.keyed().value, m.last.header) == (60, 'B')
    assert m.repeats == 1
    at = m.last.stream_sample+round(.92*FS)
    reg = word('U27', at, responds_to=m.last.stream_sample)
    m.observe(replace(reg, observation=replace(reg.observation, weak=True)), now=at+round(.25*FS))
    assert m.repeats == 1
    event = m.link_events[-1]
    assert (event['heard'], event['verdict']) == ('X27', 'ambiguous')


@pytest.mark.parametrize('size,statuses', [(69, [0x42]), (70, [0x62, 0x43]), (138, [0x62, 0x43])])
def test_boundaries_and_post_handover_output(size, statuses):
    m, a = caller(b'B'*size)
    packet = ladder(m)
    for status in statuses:
        assert packet.status == status
        reply(m, taking(m))
        if m._next:
            packet = m.keyed()
    assert not m.outbox.inflight and a._buffer_raw == 0
    assert m.state == State.IRS_ANSWER
    a.on_host_data(b'next turn')
    assert m.decide(m.last.stream_sample + 4*FS) is None
    assert bytes(a._outbuf) == b'next turn'
    m._begin_data_turn(m.last.stream_sample+5*FS)
    assert m._next.kind == Kind.BODY and m._next.status == 0


@pytest.mark.parametrize('spug,expected', [('queued', [0x62, 0x63, 0x40]), ('off', [2, 3, 0x40])])
def test_spug(spug, expected):
    m, a = caller(b'B'*139, spug=spug)
    p = ladder(m)
    for status in expected:
        assert p.status == status
        reply(m, taking(m))
        if m._next:
            p = m.keyed()
    assert a._buffer_raw == 0


@pytest.mark.parametrize('policy', ['repeat', 'ack'])
def test_u27_and_accepting_word_chain(policy):
    m, a = caller(b'B'*70, iss_u27=policy)
    first = ladder(m)
    reply(m, 'U27')
    event = [e for e in m.link_events if e['event'] == 'IssAck'][-1]
    assert event['heard'] == 'U27' and event['verdict'] == policy
    if policy == 'repeat':
        assert m._next.repeat and m._next.payload == first.payload
        assert a._buffer_raw == 70
        m.keyed()
        reply(m, 'X27')
    else:
        assert a._buffer_raw == 1
    m.keyed()
    assert m._heard == ('U27' if policy == 'ack' else 'X27')


def test_an_unanswered_long_steps_down_to_chirps_and_retains_its_source_at_the_floor():
    m, a = caller(b'final')
    sl3 = ladder(m)
    a.on_host_data(b'later')
    counter = sl3.status & 3

    def silent():
        m.silence(m.last.stream_sample + round(3.7*FS))
        return m._next

    p = silent()
    assert (p.level, p.payload, p.status, p.final, p.repeat) == (3, b'final', sl3.status, True, True)
    m.keyed()
    # Class B, FAILDOWN, rows 7/11,
    # k0029: three per form is policy; later source cannot join this cut.
    p = silent()
    assert (p.level, p.payload, p.status, p.final, p.repeat) == (3, b'final', sl3.status, True, True)
    m.keyed()
    # Class B / CUTCOUNT: camp k0029's unchanged long cut keeps 0x42.
    # This full five-byte cut also fits the chirp (row 23's 0x4x final
    # chirps); later queued source cannot reclassify an already keyed offer.
    for repeat in (False, True, True):
        p = silent()
        assert (p.kind, p.level, p.payload, p.status, p.repeat) == (
            Kind.LONG, 2, b'final', 0x40 | counter, repeat)
        m.keyed()
    # Rows 7/34: thirty is the floor bound; neither
    # D's twelve nor k0029 establishes an exhaustion count.
    for count in range(30):
        p = silent()
        assert (p.kind, p.status, p.payload, p.repeat) == (
            Kind.CHIRP, 0x40 | counter, b'final', count > 0)
        assert m.close_context is None
        m.keyed()
    # Class B, QUIET / rows 7/34: the former
    # budget-only close had no stock tape. Link loss needs the driver's
    # no-decode limit; this cut and later source remain separately owned.
    assert (silent().state, m._next.kind, m._next.status, m._next.payload) == (
        State.ISS_DATA, Kind.CHIRP, 0x40 | counter, b'final')
    assert m.exhausted_hold is not None and m.close_context is None
    assert m.outbox.inflight == b'final' and bytes(a._outbuf) == b'later'
    assert a._buffer_raw == 10
    assert not [e for e in m._emissions.values() if e.kind == Kind.SHORT and e.value >= 48
                and e.stream_sample > sl3.stream_sample]


def test_refusals_take_the_bytes_down_a_form_at_a_time_without_a_close():
    """S2 78.712-82.470: a refused long goes again at its own counter in the
    form below, with no short between. Below SL2 lies the chirp, which a
    short announces (S4 88.790)."""
    m, a = caller(b'final')
    sl3 = ladder(m)
    reply(m, 'Z27')
    assert m.keyed().repeat
    reply(m, 'Z27')
    sl2 = m.keyed()
    assert (sl2.kind, sl2.level, sl2.status, sl2.payload, sl2.repeat) == (
        Kind.LONG, 2, sl3.status, b'final', False)
    reply(m, 'Z27')
    sl2 = m.keyed()
    assert sl2.repeat
    reply(m, 'Z27')
    # Class B, row 11/rule 4, WS8EOC 00:48Z: the untaped announcer
    # below SL2 abandoned the long raster; the chirp keeps this cut.
    assert m.outbox.inflight == b'final' and not a._outbuf
    chirp = m.keyed()
    assert (chirp.kind, chirp.status, chirp.payload) == (Kind.CHIRP, 0x40 | sl3.status & 3, b'final')
    assert chirp.stream_sample == sl2.stream_sample + round(3.75 * FS)
    assert m.close_context is None
    assert [e['verdict'] for e in m.link_events
            if e['event'] == 'IssAck' and e['word'] == 'Z27'] == ['repeat', 'refused']*2


def peer_answers(peer):
    def answer(packet, *, unread=False):
        reg = body(packet.stream_sample)
        if packet.kind == Kind.SHORT:
            obs = replace(reg.observation, kind=Kind.SHORT, frame=None, value=packet.value)
        else:
            frame = None if unread else p4frame.decode_field(p4frame.encode_field(
                packet.payload, p4frame.Status.from_byte(packet.status)),
                data_bytes=len(packet.payload))
            obs = replace(reg.observation, kind=Kind.LONG, frame=frame,
                          speedlevel=str(packet.level))
        word = propose_ack(peer, replace(reg, observation=obs)).word
        peer.keyed()
        return word
    return answer


@pytest.mark.parametrize('policy', ['repeat', 'ack'])
@pytest.mark.parametrize('reception', ['ack', 'unread', 'lost-ack'])
def test_c3_stepped_down_unanswered_keeps_its_ack_phase(policy, reception):
    """A long nobody answers goes again in the form below at its own counter
    (camp seg-0029 929.369). The tape has no answer to it; our own receiver
    answers it with the word it did not key last. One whose ack was lost is
    cut again over bytes the receiver holds, and each byte is still delivered
    once."""
    m, a = caller(b'B'*69 + b'C'*69, iss_u27=policy)
    peer = machine(role='irs')[0]
    peer_answer = peer_answers(peer)
    received = lambda: (peer.adapter.result.new_source_bytes,
                        peer.adapter.result.replayed_source_bytes)
    first = ladder(m)
    assert peer_answer(first) == 'X27'
    reply(m, 'X27')
    packet = m.keyed()
    assert packet.status & 3 == 3
    if reception == 'lost-ack':
        # Class B, row 39 (af297043e): the second distinct clean SL3 long
        # in this form asks up with T27.
        assert peer_answer(packet) == 'T27' and received() == (69, 0)
    # Class B, FAILDOWN, row 11/k0029:
    # the old two-copy timer had no stock count; retain two repeat copies.
    for _ in range(2):
        previous = m.last
        # Rule 1: 3.700 + the 74-ms lead is past this slot's deadline.
        m.silence(m._own_slot() - m.lead)
        assert m.keyed() == replace(packet, stream_sample=previous.stream_sample + round(3.75*FS),
                                   repeat=True, retry_of=previous.stream_sample)
    m.silence(m._own_slot() - m.lead)
    recut = m.keyed()
    assert (recut.kind, recut.level, recut.status & 3, recut.payload, recut.repeat) == (
        Kind.LONG, 2, 3, packet.payload[:40], False)
    assert bytes(a._outbuf) == packet.payload[40:]
    assert m._heard == 'X27'
    if reception != 'ack':
        # The receiver keys the word we heard last, so the recut goes again.
        assert peer_answer(recut, unread=reception == 'unread') == 'X27'
        reply(m, 'X27')
        assert m.outbox.inflight == recut.payload and m._next.repeat
        recut = m.keyed()
    if reception == 'lost-ack':
        # Class B, row 35b / WS8EOC-80 12-17 14:14:47Z (5924ce251) and
        # FAILDOWN (41930659e): copies of the re-cut we already took keep
        # X27, the word this sender last heard, so after three copies it
        # cuts the bytes down to chirps; each byte is still delivered once.
        sent = []
        while True:
            word = peer_answer(recut)
            sent.append((recut.kind, recut.status, len(recut.payload), word, received()[0]))
            reply(m, word)
            if not (m.outbox.inflight or a._outbuf or a._buffer_raw):
                break
            recut = m.keyed()
        assert sent == [
            (Kind.LONG, 3, 40, 'X27', 0), (Kind.LONG, 3, 40, 'X27', 0),
            (Kind.CHIRP, 0x03, 22, 'V27', 0), (Kind.CHIRP, 0x60, 22, 'X27', 0),
            (Kind.CHIRP, 0x61, 22, 'V27', 0), (Kind.CHIRP, 0x42, 3, 'X27', 0)]
        assert a.tx_acked_bytes == 138
        return
    assert peer_answer(recut) == 'V27'
    assert received() == (40, 0)
    reply(m, 'V27')
    assert m._heard == 'V27' and a._buffer_raw == 29
    last = m.keyed()
    assert (last.level, last.status, last.payload) == (2, 0x40, packet.payload[40:])
    # Class B, row 39 (af297043e): the re-cut and this packet are two
    # distinct clean SL2 longs in one form, so the second asks up.
    assert peer_answer(last) == 'T27'
    assert received() == (29, 0)


@pytest.mark.parametrize('answer', ['X27', 'T27'])
def test_a_long_behind_an_announcing_short_is_acknowledged_by_x27_or_its_own_word(answer):
    """k0003 1463.437-1468.111 and S1 94.600-99.279: v60 and v59 drew U27 and
    the long behind each X27, whatever the receiving station keyed for data
    before. Any word but the one last heard takes a long."""
    m, a = caller(b'B'*69 + b'C'*69 + b'D'*69 + b'E')
    announced = ladder(m)
    assert announced.status & 3 == 2
    reply(m, answer)
    c3 = m.keyed()
    if answer == 'T27':
        # T27 takes the long and asks the next bytes one form up (S2 22.460).
        assert (c3.status & 3, c3.level, c3.payload) == (3, 4, b'C'*69 + b'D'*69 + b'E')
        return
    assert (c3.status & 3, c3.payload, a._buffer_raw) == (3, b'C'*69, 139)
    reply(m, taking(m))
    c0 = m.keyed()
    assert (c0.status & 3, c0.payload) == (0, b'D'*69)
    reply(m, m._heard)
    assert (m._next.payload, m._next.repeat, a._buffer_raw) == (c0.payload, True, 70)


@pytest.mark.parametrize('policy', ['repeat', 'ack'])
def test_a_refused_c3_goes_again_in_the_form_below_and_draws_x27(policy):
    """S2 78.712-89.635: the SF8 long c1 drew Z27, the SF-16 long c1 keyed in
    its place X27, and c2 behind it T27."""
    m, a = caller(b'B'*69 + b'C'*69, iss_u27=policy)
    ladder(m)
    reply(m, 'X27')
    packet = m.keyed()
    assert packet.status & 3 == 3
    reply(m, 'Z27')
    assert m.keyed().repeat
    reply(m, 'Z27')
    recut = m.keyed()
    assert (recut.level, recut.status & 3, recut.payload, recut.repeat) == (
        2, 3, packet.payload[:40], False)
    reply(m, 'X27')
    assert a._buffer_raw == 29
    assert m.keyed().status & 3 == 0


def test_unanswered_c0_gives_way_to_v13_with_its_loan_requeued():
    # A first body with nothing heard is followed by v13/A in the next slot,
    # its bytes going again in the packet the ladder announces (o0802
    # 1716.160-1717.410, k0003 1524.911-1526.161).
    m, a = machine(data='long')
    payload = b'A'*31 + b'later'
    a.on_host_data(payload)
    m._begin_data_turn(0, State.ISS_DATA_ACK)
    first = m.keyed()
    m.silence(first.stream_sample + FS)
    p = m.keyed()
    assert (p.kind, p.value, p.header, p.stream_sample) == (Kind.SHORT, 13, 'A', first.stream_sample + round(1.25*FS))
    assert m.state == State.ISS_LADDER
    assert not m.outbox.inflight and bytes(a._outbuf) == payload


def test_final_repeat_keeps_status_when_more_output_arrives():
    m, a = caller(b'final')
    p = ladder(m)
    a.on_host_data(b'future')
    reply(m, 'U27')
    assert m._next.status == p.status and m._next.final
    m.keyed()
    reply(m, 'X27')
    assert m.state == State.IRS_ANSWER and bytes(a._outbuf) == b'future'


def test_final_checked_peer_body_accepts_long_and_starts_receive_chain():
    m, a = caller(b'final')
    p = ladder(m)
    at = p.stream_sample + round(3.4*FS)
    m.observe(word('Y27', at, extent=.8, responds_to=p.stream_sample))
    m.observe(replace(body(at, b'FS YY\r', 0x40), responds_to=p.stream_sample), now=at+round(.8*FS))
    assert a._buffer_raw == 0 and m.state == State.IRS_ANSWER
    answer = m.decide(at+round(.846*FS))
    assert answer.word == 'X27'


def test_data_forms():
    for form, values in [('none', ()), ('body', ()), ('chirp', (13,49,53))]:
        m, _ = machine(data=form)
        assert m.ladder == values
    m, _ = machine(data='long', ladder_values=(61,))
    assert m.ladder == (61,)


def fixture(name):
    import json
    from pathlib import Path
    from hfmodem.tests.evidence import require_input
    return json.loads(require_input(Path(__file__).parent/'fixtures'/name).read_text())


def test_k0003_stock_caller_order():
    """k0003 1460.937-1471.861: KY2D's body drew V27, v13 X27, v60 U27; its
    unread long X27; and the long behind that decodes c3, so the first was c2
    and carried the body's bytes again (as N9VC's did, 1473.710, 1477.460)."""
    trace = fixture('p4-iss-k0003.json')
    rows = trace['timeline']
    final_payload = rows[4]['payload'].encode('ascii')
    m, a = machine(data='long')
    a.on_host_data(b'A'*69+final_payload)
    m._begin_data_turn(round(rows[0]['at_s']*FS), State.ISS_DATA_ACK)
    first = m.keyed()
    assert (first.kind, first.status, first.payload) == (Kind.BODY, rows[0]['status'], b'A'*31)
    reply(m, rows[0]['answer'])
    for row in rows[1:3]:
        p = m.keyed()
        assert p.kind == Kind.SHORT and p.value == row['value']
        reply(m, row['answer'])
    p = m.keyed()
    assert (p.kind, p.level, p.status, p.payload) == (Kind.LONG, 3, 0x62, b'A'*69)
    reply(m, rows[3]['answer'])
    p = m.keyed()
    assert (p.level, p.status, p.payload) == (rows[4]['level'], rows[4]['status'], final_payload)
    at = p.stream_sample + round(3.4*FS)
    m.observe(word('Y27', at, extent=.8, responds_to=p.stream_sample))
    m.observe(replace(body(at, b'', 0x40), responds_to=p.stream_sample), now=at+round(.8*FS))
    assert a._buffer_raw == 0 and m.state == State.IRS_ANSWER
    m.decide(at+round(.846*FS))
    m.keyed()
    peer = round(rows[5]['at_s']*FS)
    m.observe(word('Y27', peer, extent=.8))
    m.observe(body(peer, rows[5]['payload'].encode(), rows[5]['status']))
    assert m.decide(peer+round(.846*FS)).word is not None


def test_ws8eoc_recorded_x27_to_our_body_takes_it():
    # WS8EOC keyed X27 to our body, which takes it: the next bytes go at c1
    # in a normal short 1.250 s behind the body (k0003 1456.911 -> 1458.161).
    # That day we keyed v13 instead and it answered X27 again.
    trace = fixture('p4-iss-ws8eoc-0929-2327.json')
    m, a = machine(data='long', prekey_lead=2276/FS)
    payload = bytes.fromhex(trace['emissions'][0]['payload'])
    a.on_host_data(payload+b'next long')
    m._begin_data_turn(trace['emissions'][0]['audio_start'], State.ISS_DATA_ACK)
    row = trace['words'][0]
    p = m.keyed()
    assert p.stream_sample == row['responds_to']
    m.observe(word(row['word'], row['onset_sample'], responds_to=p.stream_sample),
              now=row['onset_sample']+round(.24*FS))
    assert (m._next.kind, m._next.status & 3, m._next.payload) == (Kind.NORMAL, 1, b'next long')
    assert m._next.stream_sample == p.stream_sample + round(1.25*FS)
    assert a.tx_acked_bytes == len(payload)


def test_long_turn_grant_by_word_still_starts_with_body_c0():
    m, a = machine(data='long')
    a.on_host_data(b'A'*100)
    m._begin_data_turn(0, word_yield=True)
    p = m.keyed()
    assert p.kind == Kind.BODY and p.status == 0
    reply(m, 'V27')
    assert m._next.value == 13


def test_none_does_not_lend_queued_data_or_run_a_ladder():
    m, a = machine(data='none')
    a.on_host_data(b'not sent')
    m.start(0)
    assert m._next.kind == Kind.NORMAL and not m._next.payload
    assert bytes(a._outbuf) == b'not sent' and not m.outbox.inflight
    for name in ('X27', 'V27'):
        m.keyed()
        reply(m, name)
        assert m._next.kind == Kind.NORMAL and not m._next.payload
        assert bytes(a._outbuf) == b'not sent' and not m.outbox.inflight


@pytest.mark.parametrize('field', ['weak', 'unexpected', 'provisional', 'expired', 'unassociated'])
def test_uncertain_or_unassociated_long_word_cannot_commit(field):
    from hfmodem.shrike.p4observation import Registered
    m, a = caller(b'final')
    p = ladder(m)
    at = p.stream_sample+round(3.4*FS)
    reg = word('X27', at, responds_to=p.stream_sample)
    if field in ('weak','unexpected','provisional'):
        reg = replace(reg, observation=replace(reg.observation, **{field:True}))
    elif field == 'expired':
        reg = replace(reg, outcome=Registered.EXPIRED)
    else:
        reg = replace(reg, responds_to=None)
    m.observe(reg, now=at+round(.25*FS))
    assert a._buffer_raw == 5 and m.outbox.inflight == b'final'
    assert m.state != State.IRS_ANSWER


def test_counter_wraps_under_alternating_words():
    m, a = caller(b'B'*(69*6))
    p = ladder(m)
    for counter, expected in [(2,'X27'),(3,'V27'),(0,'X27'),(1,'V27'),(2,'X27'),(3,'V27')]:
        assert p.status & 3 == counter
        reply(m, expected)
        if m._next:
            p = m.keyed()
    assert a._buffer_raw == 0 and m.state == State.IRS_ANSWER


@pytest.mark.parametrize('level', [2,3,4])
def test_last_rung_silence_and_the_same_word_repeat_it_then_step_down(level):
    m, a = caller(b'final', long_level=level)
    while m._next.index < len(m.ladder)-1:
        m.keyed()
        reply(m, 'X27')
    rung = m.keyed().value
    # S2 10.282: the word last heard, keyed again, draws the rung on B.
    reply(m, m._heard)
    p = m.keyed()
    assert p.value == rung and p.header == 'B'
    # S3 1.850-4.350, S4 86.290-88.790, mon 4000.717-4004.449: unanswered
    # on A and B, the rung gives way to the one below.
    m.silence(m.last.stream_sample+FS)
    assert (m._next.kind, m._next.value, m._next.header) == (
        Kind.SHORT, rung_below(rung)[1], 'A')
    assert m.state == State.ISS_LADDER and m.close_context is None
    assert a._buffer_raw == 5 and bytes(a._outbuf) == b'final'


def test_final_ack_then_gateway_idle_and_fs_keeps_new_output_for_next_turn():
    delivered = []
    from types import SimpleNamespace
    m, a = caller(b'final')
    p = ladder(m)
    reply(m, 'X27')
    a.on_host_data(b'future')
    m.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    for i, payload in enumerate((b'', b'FS YY\r')):
        at = p.stream_sample+round((4.5+1.25*i)*FS)
        response = p.stream_sample if i == 0 else m.last.stream_sample
        m.observe(word('Y27', at, extent=.8, responds_to=response))
        m.observe(replace(body(at,payload,0x40),responds_to=response), now=at+round(.81*FS))
        q = m.decide(at+round(.846*FS))
        # Our turn sent, the register is V27: X27, then V27 (S1 110.800).
        assert q.kind == Kind.WORD and q.word == ('X27', 'V27')[i]
        m.keyed()
        assert m.state == State.IRS_ANSWER and bytes(a._outbuf) == b'future'
    assert delivered == [b'FS YY\r']


@pytest.mark.parametrize('kind', ['body', 'chirp'])
def test_the_peers_closing_short_ends_our_data_turn(kind):
    # v37 in our packet's answer slot draws V27 at +0.925 and the link ends
    # (k0003 1540.461, w0913 524.336, S1 115.480, S2 121.480, S5b 36.920).
    from hfmodem.tests.shrike.test_p4turn import short
    m, a = machine(data='chirp' if kind == 'chirp' else 'long')
    a.on_host_data(b'A'*31 + b'B'*40)
    m._begin_data_turn(0, State.ISS_DATA_ACK)
    packet = m.keyed()
    if kind == 'chirp':
        m._data(packet.stream_sample + round(1.25*FS), State.ISS_DATA, Kind.CHIRP)
        packet = m.keyed()
    at = packet.stream_sample + round((3.425 if packet.kind == Kind.CHIRP else .925)*FS)
    m.observe(short(at, 37), now=at + round(.8*FS))
    p = m.keyed()
    assert (p.kind, p.word, p.state) == (Kind.WORD, 'V27', State.IRS_CLOSE)
    assert (p.stream_sample - at) / FS == pytest.approx(.925, abs=.008)
