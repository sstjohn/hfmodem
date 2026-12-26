# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A peer request holds the packet it answers until the peer continues or closes.

VE3KPG-80 12-24 01:08Z: 90.967 answers a long that offers the turn, 325.318 a
long that does not. The rebuilt message checks only when the bytes of the
second go out once.
"""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hfmodem.shrike import arq, compress, onair
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import CYCLE, Proposal, State
from hfmodem.shrike.staged_p4 import StagedP4Runtime
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as slots
from hfmodem.tests.shrike.test_p4_ack_toggle_1110 import short
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import tape
from hfmodem.tests.shrike.test_p4_body_credit_turns_1222 import packet
from hfmodem.tests.shrike.test_p4_text_types_1223 import TYPES, coded
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.winlink.test_session import KC9GHZ
from hfmodem.winlink import B2FSession, MailClient, compose, summarize

MAIL = bytes(range(0x41, 0x5b)) * 8
ANSWER = {Kind.BODY: .925, Kind.NORMAL: .925, Kind.CHIRP: 3.425, Kind.LONG: 3.425}


class Link:
    def __init__(self, kind=None, status=0, size=0, final=False, state=State.ISS_DATA, purpose=None):
        self.turn, self.queue = machine(data='long', breakin='stock')
        turn = self.turn
        turn._opening = turn._opening_source = False
        turn._first_data = False
        turn._heard = 'W27'
        if kind is None:
            return
        self.queue.on_host_data(MAIL[:size] if final else MAIL)
        self.sent = turn.outbox.transfer(size)
        turn.state = state
        turn.counter = status & 3
        turn._next = Proposal(kind, 10*FS, payload=self.sent, status=status, final=final,
                              state=state, purpose=purpose,
                              level=3 if kind == Kind.LONG else None)
        turn.keyed()
        turn._data_packet = turn.last

    @property
    def owed(self):
        outbox = self.turn.outbox
        owed = outbox.held + outbox.inflight + bytes(self.queue._outbuf)
        assert self.queue._buffer_raw == len(owed)
        assert self.queue.payload_ledger.unconfirmed == owed
        return owed

    def answer_at(self):
        return self.turn.last.stream_sample + round(ANSWER[self.turn.last.kind]*FS)

    def word(self, name, *, weak=False, extent=None):
        at, key = self.answer_at(), self.turn.last.stream_sample
        new = Observation(Kind.WORD, FS, 0, at, at, .24, 0., .51, word=name, score=.98,
                          provisional=True)
        full = replace(new, provisional=False, weak=weak, coherence=.56, extent_s=extent)
        self.turn.observe(RegisteredObservation(new, Registered.NEW, responds_to=key),
                          now=at + round(.25*FS))
        self.turn.observe(RegisteredObservation(full, Registered.CONFIRMED, new, responds_to=key),
                          now=at + round(.31*FS))
        return at

    def request(self, status, *, weak=False, read=True, data=b''):
        key = self.turn.last.stream_sample
        at = self.word('Y27', weak=weak, extent=.8)
        if read:
            reg = packet(Kind.BODY, at, data, status)
            self.turn.observe(replace(reg, responds_to=key), now=at + round(.81*FS))
        return self.turn.decide(at + round(.925*FS) - self.turn.lead)

    def next_key(self, name, at):
        key = self.turn.keyed()
        assert (key.kind, key.word, key.stream_sample) == (
            Kind.WORD if name else Kind.BODY, name, at + round(self.turn.t[Kind.BODY]*FS))
        assert not key.payload
        return key

    def later(self, kind, status=0):
        at = self.at + round(8.75*FS)
        reg = (RegisteredObservation(Observation(Kind.SHORT, FS, 0, at, at, .796, 0., .8,
                    header='A', value=53, placed=True), Registered.NEW)
               if kind == Kind.SHORT else packet(kind, at, b'', status))
        self.turn.observe(reg, now=at + round(.81*FS))
        self.turn.decide(at + round(self.turn.t[kind]*FS) - self.turn.lead)
        return at


@pytest.fixture(params=[(Kind.LONG, 0x60, 40), (Kind.CHIRP, 0x61, 22),
                        (Kind.NORMAL, 0x02, 40), (Kind.BODY, 0x00, 31),
                        (Kind.LONG, 0x43, 38), (Kind.CHIRP, 0x42, 21),
                        (Kind.NORMAL, 0x41, 39)], ids=lambda p: f'{p[0]}-{p[1]:02x}')
def link(request):
    kind, status, size = request.param
    result = Link(kind, status, size, final=status & 0x60 == 0x40)
    result.at = result.answer_at()
    result.tail = MAIL[len(result.sent):] if not result.turn.last.final else b''
    return result


@pytest.mark.parametrize('request_status', [0x00, 0x40])
def test_a_checked_request_takes_the_packet(link, request_status):
    offered_normal = link.turn.last.kind == Kind.NORMAL and link.turn.last.final
    link.request(request_status)
    assert link.owed == link.tail and not link.turn.outbox.inflight
    assert link.queue.tx_acked_bytes == len(link.sent)
    assert [e['event'] for e in link.turn.link_events
            if e['event'] in ('IssAck', 'data-reply-ack')] == [
                'IssAck' if link.turn.last.final else 'data-reply-ack']
    if offered_normal:
        key = link.next_key(None if request_status else 'X27', link.at)
        assert key.status == request_status
    else:
        link.next_key('V27', link.at)


@pytest.mark.parametrize('role', ['iss', 'irs'])
@pytest.mark.parametrize('lost', [1, 2, 5])
@pytest.mark.parametrize('tail', [False, True])
def test_lost_grant_body(role, lost, tail):
    turn, queue = machine(role=role, data='body', breakin='stock', answer_offset=.925)
    received = []
    turn.adapter.host = SimpleNamespace(deliver=received.append, supervisor=lambda *a: None)
    queue.on_host_data(MAIL[:60])
    if role == 'irs':
        turn.seed_callee_opening()
        turn.observe(short(FS, 38), now=FS + round(.8*FS))
    else:
        turn._begin_data_turn(FS)
    first = turn.keyed()
    gap = round(.925*FS)
    turn.observe(word('X27', first.stream_sample + gap, responds_to=first.stream_sample))
    offer = turn.keyed()
    assert (offer.kind, offer.status, first.payload + offer.payload) == (Kind.NORMAL, 0x41, MAIL[:60])
    at = offer.stream_sample + gap
    for n in range(lost + 1):
        if n and tail:
            # Only the tail of the request is audible under the grant.
            obs = Observation(Kind.NORMAL, FS, 0, at, at, .805, 0., 0., placed=True,
                              peer_raster_tail=True)
            turn.observe(RegisteredObservation(obs, Registered.NEW), now=at + round(.81*FS))
            assert turn.state == State.IRS_YIELD
            at += round(1.25*FS)
        target = None if n else offer.stream_sample
        turn.observe(word('Y27', at, extent=.8, responds_to=target))
        turn.observe(replace(packet(Kind.BODY, at, b'', 0x40), responds_to=target))
        answer = turn.decide(at + gap - turn.lead)
        assert (answer.kind, answer.status, answer.payload, answer.stream_sample) == (
            Kind.BODY, 0x40, b'', at + gap)
        grant = turn.keyed()
        assert queue.tx_acked_bytes == 60 and not queue.payload_ledger.unconfirmed
        assert turn.counter == 2 and not received
        at += round(1.25*FS)
    at = grant.stream_sample + gap
    turn.observe(replace(packet(Kind.BODY, at, b'reply', 0), responds_to=grant.stream_sample))
    assert turn.decide(at + gap - turn.lead).word == 'V27'
    assert received == [b'reply']
    assert sum(e['event'] == 'data-turn-ended' for e in turn.link_events) == 1


def test_repeated_coded_request_keeps_the_word_grant():
    link = Link(Kind.LONG, 0x43, 39, final=True)
    at = link.answer_at()
    link.request(0x40)
    link.next_key('V27', at)
    for mode in (4, 4, 1, 2, 0):
        at += round(1.25*FS)
        link.turn.observe(word('Y27', at, extent=.8, responds_to=None))
        link.turn.observe(packet(Kind.BODY, at, coded(b'', mode, 31), 0x40 | mode << 2))
        link.turn.decide(at + round(.92*FS) - link.turn.lead)
        link.next_key('V27', at)
        assert link.queue.tx_acked_bytes == len(link.sent) and not link.owed


@pytest.mark.parametrize('kind,status', [(Kind.NORMAL, 0x41), (Kind.LONG, 0x43), (Kind.LONG, 0x60)])
@pytest.mark.parametrize('mode', [0, *TYPES])
@pytest.mark.parametrize('prefix', [b'', b'\x01\x01\x01'])
def test_empty_request_coding(kind, status, mode, prefix):
    def run(request_status, data):
        link = Link(kind, status, 39, final=status != 0x60)
        answer = link.request(request_status, data=data)
        assert link.queue.tx_acked_bytes == len(link.sent)
        return (answer.kind, answer.word, answer.status, answer.payload, answer.state,
                answer.stream_sample, link.queue.tx_acked_bytes, link.owed)

    plain = run(0x40, b'')
    field = prefix + coded(b'', mode, 31-len(prefix))
    for counter in range(4):
        assert run((0xc0 if prefix else 0x40) | mode << 2 | counter, field) == plain


@pytest.mark.parametrize('mode', range(8))
def test_gateway_grants_only_readable_empty_requests(mode):
    runtime = StagedP4Runtime(mycall='N0CALL')
    runtime.ptc.arq.state = arq.State.CONNECTED
    runtime._enter_p4(False)
    turn = runtime.p4
    turn.last = Proposal(Kind.NORMAL, FS, status=0x41, state=State.ISS_HOLD)
    field = coded(b'', mode, 31) if mode != 3 else b''
    obs = packet(Kind.BODY, 2*FS, field, 0x43 | mode << 2).observation
    pending = dict(responds_to=FS, receive_epoch=turn._receive_epoch, source_root=None)
    answer = turn._accepted_answer(obs, pending)
    assert (answer.word if answer else None) == (None if mode == 3 else 'V27')


@pytest.mark.parametrize('status', [0x00, 0x20, 0x40])
def test_checked_body_decides_whether_the_y27_was_a_request(status):
    link = Link(Kind.NORMAL, 0x41, 39, final=True)
    link.request(status)
    assert link.turn._request_heard() == (None if status == 0x20 else link.answer_at())


def test_a_request_that_closes_takes_nothing(link):
    link.request(0x20)
    link.next_key('X27', link.at)
    assert link.owed == link.queue._outbuf == link.sent + link.tail
    assert not link.queue.tx_acked_bytes


def test_a_y27_alone_leaves_the_packet_open(link):
    final = link.turn.last.final
    link.request(None, read=False)
    assert link.owed == link.sent + link.tail
    assert not link.queue.tx_acked_bytes
    assert link.turn.outbox.held == link.sent and not link.turn.outbox.inflight
    assert link.queue._outbuf == link.tail
    assert link.turn._bytes_waiting() == bool(link.tail)
    assert any(e['event'] == 'data-turn-ended' for e in link.turn.link_events) == final
    link.next_key('V27', link.at)
    link.turn.link_down('capture ended')
    assert link.owed == link.queue._outbuf == link.sent + link.tail


@pytest.mark.parametrize('close', [False, True])
def test_the_first_packet_read_after_the_request_settles_it(link, close):
    link.request(None, read=False)
    link.next_key('V27', link.at)
    at = link.later(Kind.BODY if close else Kind.SHORT, 0x20)
    link.next_key('X27' if close else 'U27', at)
    assert link.owed == link.queue._outbuf == (link.sent + link.tail if close else link.tail)
    assert link.queue.tx_acked_bytes == (0 if close else len(link.sent))


@pytest.mark.parametrize('kind', [Kind.BODY, Kind.NORMAL, Kind.LONG, Kind.CHIRP])
def test_later_data_can_confirm_the_packet(kind):
    link = Link(Kind.LONG, 0x43, 38, final=True)
    link.at = link.answer_at()
    link.request(None, read=False)
    link.next_key('V27', link.at)
    link.later(kind)
    assert not link.owed and link.queue.tx_acked_bytes == len(link.sent)


@pytest.mark.parametrize('bad', ['weak', 'unexpected', 'provisional', 'expired', 'duplicate', 'old', 'old-root'])
def test_only_checked_peer_packets_count(bad):
    link = Link(Kind.LONG, 0x60, 40)
    at = link.answer_at()
    link.request(None, read=False)
    link.next_key('V27', at)
    onset = at + (-1 if bad == 'old' else 1)*round(1.25*FS)
    reg = packet(Kind.NORMAL, onset, b'', 0)
    if bad in ('expired', 'duplicate'):
        reg = replace(reg, outcome=Registered(bad))
    elif bad == 'old-root':
        reg = replace(reg, outcome=Registered.ENRICHED, replaced=packet(
            Kind.NORMAL, at - round(1.25*FS), b'', 0).observation)
    elif bad != 'old':
        reg = replace(reg, observation=replace(reg.observation, **{bad: True}))
    link.turn.observe(reg)
    assert link.owed == MAIL and link.turn.outbox.held == link.sent
    assert not link.queue.tx_acked_bytes


def test_a_request_takes_the_long_that_offered_the_turn():
    # 87.543 0x43, 90.967 Y27 + 0x00, 91.892 V27.
    link = Link(Kind.LONG, 0x43, 38, final=True)
    answer = link.request(0x00)
    assert not link.owed and not link.turn.outbox.inflight
    assert (answer.kind, answer.word) == (Kind.WORD, 'V27')


def test_a_checked_body_names_the_y27_of_a_weak_word():
    link = Link(Kind.LONG, 0x60, 40)
    link.request(0x40, weak=True)
    assert link.owed == MAIL[40:]


def test_a_weak_y27_without_its_body_leaves_the_packet_under_its_number():
    link = Link(Kind.LONG, 0x60, 40)
    link.request(0x40, weak=True, read=False)
    turn = link.turn
    assert link.owed == MAIL
    # The slot under the peer's body stays ours to hear; the next one is keyed.
    for cycle in (1, 2):
        turn.silence(turn.last.stream_sample + cycle*round(CYCLE[Kind.LONG]*FS) - turn.lead)
    again = turn.keyed()
    assert (again.payload, again.status & 3) == (link.sent, 0)


def test_a_second_request_behind_our_ungranted_body_takes_nothing():
    # k0003 1534.261 request, 1535.188 data body, 1536.111 request.
    link = Link(Kind.BODY, 0x00, 31, state=State.IRS_BREAKIN, purpose='counter-body')
    link.request(0x40)
    assert link.owed == MAIL and not link.turn.outbox.held


@pytest.mark.parametrize('ahead', [False, True])
@pytest.mark.parametrize('close', [False, True])
def test_the_packet_before_the_requested_one(ahead, close):
    link = Link(Kind.LONG, 0x60, 69)
    turn = link.turn
    at = link.answer_at()
    turn.observe(word('X27', at, partial=ahead, responds_to=turn.last.stream_sample),
                 now=at + round(.24*FS))
    second = turn.keyed()
    assert (second.payload, second.status & 3) == (MAIL[69:138], 1)
    assert link.queue.tx_acked_bytes == (0 if ahead else 69)
    at = link.answer_at()
    link.request(None, read=False)
    link.next_key('V27', at)
    start = 0 if ahead else 69
    assert turn.outbox.held == MAIL[start:138] and link.queue._outbuf == MAIL[138:]
    turn.observe(packet(Kind.BODY, at + round(3.75*FS), b'', 0x20 if close else 0x40))
    end = start if close else 138
    assert link.owed == MAIL[end:] and link.queue.tx_acked_bytes == end


def test_a_grant_without_a_read_packet_confirms_the_previous_turn():
    link = Link(Kind.LONG, 0x60, 40)
    turn = link.turn
    at = link.answer_at()
    link.request(None, read=False)
    grant = link.next_key('V27', at)
    turn._break_in(grant.stream_sample + round(1.25*FS))
    request = turn.keyed()
    reply = request.stream_sample + round(.925*FS)
    turn.observe(word('V27', reply, extent=.245, responds_to=request.stream_sample),
                 now=reply + round(.25*FS))
    assert link.queue.tx_acked_bytes == 40 and link.owed == MAIL[40:]
    assert turn.keyed().value == 13


@pytest.mark.parametrize('grant_word', [None, 'V27', 'X27'])
def test_a_counter_uses_only_the_next_bytes(grant_word):
    link = Link(Kind.LONG, 0x43, 38, final=True)
    link.queue.on_host_data(b'next')
    link.request(None, read=False)
    grant = link.next_key('V27', link.answer_at())
    link.turn._counter_body(grant.stream_sample + round(1.25*FS), read=False)
    counter = link.turn.keyed()
    assert (counter.payload, counter.status) == (b'next', 0)
    assert link.owed == link.sent + b'next'
    if grant_word:
        reply = link.answer_at()
        link.turn.observe(word(grant_word, reply, extent=.245, responds_to=counter.stream_sample),
                          now=reply + round(.25*FS))
    link.turn.link_down('capture ended')
    expected = {None: link.sent + b'next', 'V27': b'next', 'X27': b''}
    assert link.owed == link.queue._outbuf == expected[grant_word]


@pytest.mark.parametrize('close', [False, True])
def test_held_and_inflight_bytes_are_pending_in_flow_and_mail(close):
    runtime = StagedP4Runtime(mycall='N0CALL')
    queue = runtime.ptc.arq
    queue.state = arq.State.CONNECTED
    runtime._enter_p4(False)
    turn = runtime.p4
    turn._opening = False
    first, second = b'first\x1e', b'next\x1d'
    queue.on_host_data(first)
    turn._data(10*FS, kind=Kind.LONG)
    sent = turn.keyed()
    at = sent.stream_sample + round(3.425*FS)
    turn.observe(word('Y27', at, extent=.80, responds_to=sent.stream_sample))
    queue.on_host_data(second)
    assert turn.outbox.transfer() == compress.transparent(second)
    flow = runtime.flow()
    assert flow.native_pending_original == len(first + second)
    assert flow.inflight_wire == len(compress.transparent(first + second))
    assert not flow.confirmed_original and not flow.queued_wire
    mail = MailClient(B2FSession('N0CALL', target='KC9GHZ'), queue.on_host_data)
    onair._p4_mail_end(mail, turn)
    assert mail.session.unconfirmed == first + second and not mail.session.unkeyed
    turn.observe(packet(Kind.BODY, at, b'', 0x20 if close else 0))
    flow = runtime.flow()
    if close:
        assert not flow.confirmed_original and not flow.inflight_wire
        assert queue._outbuf == compress.transparent(first + second)
    else:
        assert flow.confirmed_original == len(first)
        assert turn.outbox.inflight == compress.transparent(second)


def test_a_close_after_fs_y_reports_the_body_not_taken(capsys):
    link = Link()
    turn, queue = link.turn, link.queue
    # The SOH length is 0x1c and takes two bytes on the link.
    msg = compose('W9SSJ', 'KC9GHZ', 'a' * 25, 'wx bulletin', mid='P4CLOSE')
    session = B2FSession('W9SSJ', target='KC9GHZ', outbox=[msg])
    mail = MailClient(session, queue.on_host_data)
    turn.adapter.host = SimpleNamespace(deliver=mail.on_link_data)
    mail.link_up()
    mail.on_link_data(KC9GHZ)
    turn.long_level = 5
    turn._data(10*FS)
    proposal = turn.keyed()
    assert b'FC EM P4CLOSE ' in proposal.payload and proposal.final
    at = link.answer_at()
    link.request(0, data=b'FS Y\r')
    grant = link.next_key('V27', at)
    assert queue.tx_acked_bytes == len(proposal.payload)
    body = queue.payload_ledger.unconfirmed
    assert body.startswith(b'\x01\x1c')
    turn._data(grant.stream_sample + round(1.25*FS))
    last = turn.keyed()
    assert last.final and last.payload == compress.transparent(body) != body
    link.request(0x20)
    link.next_key('X27', link.answer_at())
    turn.link_down('peer closed')
    onair._p4_mail_end(mail, turn)
    assert session.unconfirmed == body
    print(summarize(session))
    report = capsys.readouterr().out
    assert f'mail: not taken P4CLOSE — accepted (FS Y), {len(body)} B of the body not acknowledged' in report
    assert 'prepared P4CLOSE' not in report


def host_stream(recorded, mail):
    """The bytes the flight's host handed over, each once: the message, first
    keyed at `mail` seconds, comes whole, before the turn that sends it."""
    stream, rows, end = b'', [], 0
    for key in recorded['emissions']:
        data = bytes.fromhex(key.get('payload') or '')
        if not data:
            continue
        start = end
        if end == len(stream):
            # A repeat, or bytes cut again from an earlier packet on.
            start = next((at for at in range(max(0, end-250), end-7)
                          if stream[at:at+len(data)] == data[:end-at]), end)
        end = start + len(data)
        fresh = data[max(0, len(stream)-start):]
        if fresh:
            stream += fresh
            rows.append((key['audio_start']/FS - 6, fresh))
    whole = [row for row in rows if row[0] > mail - 7]
    return (*(row for row in rows if row not in whole), (whole[0][0], b''.join(d for _, d in whole)))


def test_ve3kpg_0108_the_requested_long_goes_out_once():
    capture = slots.OPERATOR_DATA / 'captures' / slots.CAPTURES['ve3kpg-80-1224']
    recorded = json.loads(slots.require_input(capture / 'p4-probe.json').read_text())
    flown = {k: v for k, v in slots.preset().items()
             if k in ('p4_breakin', 'p4_answer_offset', 'p4_long_answer_offset')}
    assert flown['p4_breakin'] == 'stock'
    with patch.object(slots, 'tape', lambda path: tape(path)[:round(330*FS)].copy()):
        probe = slots.replay('ve3kpg-80-1224', queue=host_stream(recorded, 100.64), **flown)
    before = [e for e in slots.keyed(probe, 87., 95.) if e.get('payload') or e['kind'] == 'word']
    assert [(e['kind'], e.get('status'), e['word']) for e in before[:2]] == [
        ('long', 0x43, None), ('word', None, 'V27')]
    # Y27 at 325.318 and its checked 0x40 body take the packet keyed before it.
    asked = next(e for e in slots.keyed(probe, 321., 323.) if e.get('payload'))
    assert any(e['event'] == 'data-reply-ack' and abs(e['at']/FS - 325.318) < .02
               for e in probe.link_events)
    assert asked['payload'] and not any(
        (e.get('payload') or '').startswith(asked['payload'][:16]) for e in slots.keyed(probe, 325., 330.))
