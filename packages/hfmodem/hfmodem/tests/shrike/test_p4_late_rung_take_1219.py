# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_walkdown_1219 import gateway_word
from hfmodem.tests.shrike.test_p4turn import FS, machine

# K4MSU-40 12-19 22:30Z, as keyed after its V27 grant at 90.359.
LOGIN = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 40773720\r; K4MSU DE W9SSJ (EN63BC)\r'


def granted():
    turn, queue = machine(data='long', long_level=3, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(LOGIN)
    turn._opening = False
    turn._body(round(89.434 * FS), 0x40, State.IRS_BREAKIN)
    counter = turn.keyed()
    turn._hear('V27')
    turn._begin_data_turn(round(90.684 * FS), grant_word='V27', offered_body=counter)
    first = turn.keyed()
    second = heard(turn, gateway_word('V27', 91.609), False)
    assert [(k.value, k.header) for k in (first, second)] == [(13, 'A'), (13, 'B')]
    return turn, queue, second


def test_k4msu_2230_silent_v13_b_stays_at_its_counter_on_b():
    # K4MSU-80 12-19 22:43Z holds the silent short, 12-11 05:57Z keeps B.
    turn, queue, _ = granted()
    for at in (93.184, 94.434):
        turn.silence(turn._own_slot() - turn.lead)
        copy = turn.keyed()
        assert (copy.kind, copy.value, copy.header, copy.stream_sample) == (
            Kind.SHORT, 13, 'B', round(at * FS))
        assert queue.tx_acked_bytes == 0 and bytes(queue._outbuf) == LOGIN


def provisional_walk(turn, second):
    # Rows 3/46, mon 4000.717-4008.223: the placed V27 repeats the grant.
    early = replace(gateway_word('V27', 92.859), provisional=True, placed=True, symbols_read=20)
    turn.observe(RegisteredObservation(early, Registered.NEW, responds_to=second.stream_sample),
                 now=early.stream_sample + round(.215 * FS))
    walked = turn.keyed()
    assert (walked.value, walked.header, walked.stream_sample) == (49, 'A', round(93.184 * FS))
    return walked, early


@pytest.mark.parametrize('stale', ['X27', None])
def test_k4msu_2230_late_x27_to_v13_b_takes_it_and_v60_goes_at_c2(stale):
    # The whole X27 to v13/B (92.859) was read after v49/A at c1 was decided.
    # It takes v13 (rule 3), so the next rung is v60 at c2 (k0003 1461.861
    # -> 1462.187), and U27 to it draws the SL3 long at c2. The flight kept
    # c1 through v49, v53 and the chirp, and K4MSU refused every c1 chirp
    # with Z27.
    turn, queue, second = granted()
    walked, early = provisional_walk(turn, second)
    take = gateway_word('X27', 92.859)
    turn.observe(RegisteredObservation(take, Registered.CONTRADICTED, replaced=early,
                 answered=walked.stream_sample, responds_to=second.stream_sample),
                 now=walked.stream_sample + round(.040 * FS))
    if stale:
        # K4MSU's held X27 to the walked v49/A answers a copy we withdrew.
        held = gateway_word(stale, 94.108)
        turn.observe(RegisteredObservation(held, Registered.NEW, responds_to=walked.stream_sample),
                     now=held.stream_sample + round(.250 * FS))
    rung = turn.keyed()
    assert (rung.value, rung.header, rung.stream_sample) == (60, 'A', round(94.434 * FS))
    assert any(e['event'] == 'late-rung-take' for e in turn.link_events)
    long = heard(turn, gateway_word('U27', 95.359), False)
    assert (long.kind, long.level, long.status & 3) == (Kind.LONG, 3, 2)
    assert long.payload == LOGIN[:69] and queue.tx_acked_bytes == 0


def test_a_late_repeat_word_leaves_the_walk_in_place():
    # Rule 3: the same word again takes nothing; the walked v49 stands.
    turn, _, second = granted()
    walked, early = provisional_walk(turn, second)
    late = gateway_word('V27', 92.859)
    turn.observe(RegisteredObservation(late, Registered.CONFIRMED, replaced=early,
                 answered=walked.stream_sample, responds_to=second.stream_sample),
                 now=walked.stream_sample + round(.040 * FS))
    copy = heard(turn, gateway_word('V27', 94.108), False)
    assert (copy.value, copy.header, copy.stream_sample) == (49, 'B', round(94.434 * FS))
    assert not any(e['event'] == 'late-rung-take' for e in turn.link_events)
