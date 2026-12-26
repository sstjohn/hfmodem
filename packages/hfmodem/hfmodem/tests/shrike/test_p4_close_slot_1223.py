# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rule 8 / rows 47-48: each 0x20 of a closer answers the peer's Y27 + body at
+0.925, and goes again there until X27 takes it.

VE3KPG-40 12-23 20:05Z: X27 took our fill at 118.366 but was read behind the
next one, and VE3KPG answered that with Y27 + an empty body at 119.616. The
close keyed 121.191 for 120.541 and went again on our own raster, where each
other slot lay under a body: 122.441 and 126.191 refused, 123.691, 127.441 and
129.941 unkeyed, and the link ended in 'close silence'."""
import json
from unittest.mock import patch

import pytest

from hfmodem.shrike import onair, p4frame
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_owed_slots_1210 as owed
from hfmodem.tests.shrike.test_p4_close_take_1219 import FS, heard, mail_done, n
from hfmodem.tests.shrike.test_p4_grant_flights_1212 import Spans
from hfmodem.tests.shrike.test_p4turn import machine

FLIGHT = 'onair-20261223T200548538440Z-d6ccd2e7-f3a8-4ae3-9abf-8457753ddef9'
REQUEST, FILL, ASK = 5188366, 5337163, 5741557
WORDS = ((5321570, 5321565), (5381568, 5381565), (5441562, 5441563), (5501560, 5501560),
         (5561560, 5561560), (5621557, 5621558), (5681560, 5681560))


def closing():
    """The flight to 118.691, its last key before VE3KPG's 119.616 request."""
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    turn._body(REQUEST, 0x40, State.IRS_BREAKIN)
    turn.keyed()
    early = heard(turn, FLIGHT, 5232765, 'word', 'new')
    heard(turn, FLIGHT, 5232763, 'word', replaced=early.observation)
    heard(turn, FLIGHT, 5232763, 'body', 'enriched')
    queue.on_host_data(b'FQ\r')
    fq = turn.arm(FILL-n(1.25), now=FILL-n(1.25)-turn.lead)
    assert (fq.kind, fq.payload) == (Kind.BODY, b'FQ\r')
    turn.keyed()
    for i, (head, whole) in enumerate(WORDS):
        slot = FILL+i*n(1.25)
        early = heard(turn, FLIGHT, head, 'word', 'new')
        if i == 1:
            mail_done(turn, slot-turn.lead)
        fill = turn.arm(slot, now=slot-turn.lead)
        assert (fill.status, fill.payload, fill.state) == (0x41, b'', State.ISS_HOLD)
        turn.keyed()
        heard(turn, FLIGHT, whole, 'word', replaced=early.observation)
    assert turn.close_held
    return turn


# A decision between the peer's word and its body starts the close on our own
# raster, where 119.941 lies under the body.
@pytest.mark.parametrize('started', [None, 5753400, 5782003])
@pytest.mark.parametrize('late', [-400, 0])
def test_close_released_by_the_request_answers_it(started, late):
    turn = closing()
    early = heard(turn, FLIGHT, ASK-2, 'word', 'new')
    if started is not None:
        assert turn.decide(started).state == State.ISS_CLOSE
    heard(turn, FLIGHT, ASK, 'word', replaced=early.observation)
    heard(turn, FLIGHT, ASK, 'body', 'enriched')
    due = ASK+n(.925)
    close = turn.decide(due-turn.lead+late)
    assert (close.kind, close.status & 0x60, close.state, close.stream_sample) == (
        Kind.BODY, 0x20, State.ISS_CLOSE, due)


def test_a_numbered_close_goes_again_in_each_answer_slot():
    # The fill before it is 0x41. A close decided ahead of the request's body
    # is packet 2, and stays 2 while VE3KPG asks again.
    turn = closing()
    early = heard(turn, FLIGHT, ASK-2, 'word', 'new')
    assert turn.decide(5753400).status == 0x22
    heard(turn, FLIGHT, ASK, 'word', replaced=early.observation)
    heard(turn, FLIGHT, ASK, 'body', 'enriched')
    close = turn.arm(ASK+n(.925), now=ASK+n(.925)-turn.lead)
    assert (close.kind, close.status, close.stream_sample) == (Kind.BODY, 0x22, ASK+n(.925))
    first = turn.keyed()
    again = first.stream_sample+n(.925)
    asked(turn, again, first)
    repeat = turn.decide(again+n(.925)-turn.lead)
    assert (repeat.kind, repeat.status, repeat.state, repeat.stream_sample) == (
        Kind.BODY, 0x22, State.ISS_CLOSE, again+n(.925))


def asked(turn, onset, target):
    """The peer's Y27 + empty 0x00 body from `onset`, answering `target`."""
    field = p4frame.encode_field(b'\x1e'*31, p4frame.Status.from_byte(0x00))
    word = Observation(Kind.WORD, onset, 0, onset, onset, .799, 0., .99, word='Y27')
    body = Observation(Kind.BODY, onset, 0, onset, onset, .799, 0., .99,
                       frame=p4frame.decode_field(field, data_bytes=31))
    for obs, outcome in ((word, Registered.NEW), (body, Registered.ENRICHED)):
        turn.observe(RegisteredObservation(obs, outcome, responds_to=target.stream_sample),
                     now=onset+n(.82))


def test_v29_opens_the_close_in_the_answer_slot_of_a_request():
    # Row 50's v29 starts the close of a granted turn. A peer that asks instead
    # of granting it is answered in its own slot like any other close.
    turn, _ = machine(role='irs', breakin='stock', answer_offset=.925,
                      long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    turn._body(n(10), 0x40, State.IRS_BREAKIN)
    ask = turn.keyed()
    turn.app_done = True
    granted = ask.stream_sample+n(.925)
    turn._take_breakin_turn(RegisteredObservation(
        Observation(Kind.WORD, granted, 0, granted, granted, .28, 0., .99, word='V27'),
        Registered.NEW, responds_to=ask.stream_sample), granted+n(.29))
    opening = turn._next
    assert (opening.kind, opening.value, opening.state) == (Kind.SHORT, 29, State.ISS_CLOSE)
    v29 = turn.keyed()
    again = v29.stream_sample+n(.925)
    asked(turn, again, v29)
    close = turn.decide(again+n(.925)-turn.lead)
    assert (close.kind, close.status, close.state, close.stream_sample) == (
        Kind.BODY, 0x21, State.ISS_CLOSE, again+n(.925))


def host_bytes():
    """What the mail client wrote, without the over the replay does not reach."""
    rows, last = {}, b''
    recorded = json.loads(require_input(
        OPERATOR_DATA/'captures'/FLIGHT/'p4-probe.json').read_text())
    for emission in recorded['emissions']:
        data = bytes.fromhex(emission.get('payload') or '')
        if data:
            at = max(t for t in (0., 78.74, 109.94) if t <= emission['audio_start']/FS)
            rows[at] = rows.get(at, b'')+(data[len(last):] if data.startswith(last) else data)
            last = data
    return tuple((at-1.3, rows[at]) for at in (78.74, 109.94))


def flown(word_ms, read_ms):
    """The flight with its key notice and lead, its mail ending behind the
    first fill, and the word at 118.366 and later reads at the given costs."""
    run, decide = onair._run_p4_link, P4Turn.decide

    def as_flown(tx, live, *args, **kwargs):
        live.key_notice, live.p4_answer_residual_n, tx.settle = 1476, 1440, .074
        return run(tx, live, *args, **kwargs)

    def finishing(turn, now, **kwargs):
        if now >= n(111.5) and not turn.app_done:
            turn.finish_application(now)
        return decide(turn, now, **kwargs)

    with patch.dict(flights.CAPTURES, {'ve3kpg-40-1223-2005': FLIGHT}), \
            patch.dict(owed.FLIGHTS, {'ve3kpg-40-1223-2005': 132}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(onair, '_run_p4_link', as_flown), \
            patch.object(P4Turn, 'decide', finishing):
        return owed.replay('ve3kpg-40-1223-2005',
                           Spans((118.3, 118.75, word_ms), (119.5, 131., read_ms)),
                           queue=host_bytes())


def closes(probe):
    return [round(e['at']/FS, 3) for e in probe.link_events
            if e['event'] == 'Keyed' and e['state'] == State.ISS_CLOSE]


# The flight's first body was decided 43 samples late; 40 ms and 52 ms reads
# end 192 and 768 samples past that decision, inside its key notice.
@pytest.mark.parametrize('read_ms', [4, 40, 52])
def test_the_flight_closes_in_the_answer_slots(read_ms):
    probe = flown(28, read_ms)
    decision = next(e for e in probe.link_events if e['event'] == 'Decision'
                    and e['at'] > n(119))
    assert decision['scheduled_at'] == ASK+n(.925)
    assert (decision['completed_at_sample'] > decision['decision_at']) == (read_ms > 4)
    assert closes(probe) == [120.541, 121.791, 123.041]
    assert not [e for e in probe.link_events if e['event'] == 'Refused' and e['at'] > n(118)]
    assert not any(e['missed_slots'] for e in probe.link_events if e['event'] == 'Decision')
    owed.assert_no_overlap(probe)


# With X27 read in time the 0x20 replaces the fill at 118.691, and with it read
# later still that slot goes unkeyed: the request is met on our own raster.
@pytest.mark.parametrize('word_ms, keyed', [
    (20, [118.691, 120.541, 121.791, 123.041]),
    (40, [122.441, 124.291, 125.541, 126.791]),
])
def test_a_close_refused_under_the_request_goes_again_in_its_answer_slot(word_ms, keyed):
    probe = flown(word_ms, 4)
    assert closes(probe) == keyed
    assert not any(e['missed_slots'] for e in probe.link_events if e['event'] == 'Decision')
    owed.assert_no_overlap(probe)
