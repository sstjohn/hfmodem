# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-19 06:19Z: our request at 30.691 drew the gateway's counter
at 31.616, its head read and its body not. We answered it with the data body
at 32.541 (row 28) and the gateway took it with V27 at 33.466 (k0003 1460.937
-> 1461.861). That body was keyed as an unaccepted-slot emission, so the
receiver attributed the V27 to nothing and the grant was never taken. The
unread counter's raster kept guarding our key: every body from 33.791 was
refused against it, nothing else keyed, and the gateway repeated V27 every
1.25 s (row 34) to a silent link.

Row 14: V27 to our first data body draws v13 0.325 s later. Row 46: a V27 run
is the peer answering; it guards nothing on the counter's raster.

WS8EOC-80 12-19 06:26Z read its counter's body late, after our data body
had answered the head, and that raster still guarded our key: it refused
147.483 and nothing keyed there."""
from dataclasses import replace

from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Observation, P4Receiver, Role
from hfmodem.shrike.p4turn import T, State
from hfmodem.tests.shrike.test_p4_empty_loop_1219 import B, PROPOSAL, S, W, Flight, n
from hfmodem.tests.shrike.test_p4turn import FS, ack_frame, body, word

GREETING = b'RMS Trimode 1.4.4.10\r\nW9SSJ has'
MINUTES = b' 103 daily minutes remaining with VE3KPG'
SID = bytes.fromhex('0101012028464e30345645290d5b574c324b2d352e302d42324657'
                    '49484a4d245d0d3b50513a2038')
PROMPT = b'1185470\rCMS via VE3KPG >\r'


def to_counter_body():
    """24.766-32.541 as flown: the greeting, the SID, our request, and the
    data body answering the counter whose body was unread."""
    flight = Flight()
    t = flight.turn
    t._open_receive_epoch(n(20))
    flight.rx(ack_frame(n(24.766), GREETING, 0x00, kind=B), 25.6)
    for at, data, status, header, flown in (
            (26.016, MINUTES, 0x01, 'A', 'V27'), (27.266, MINUTES, 0x01, 'B', 'V27'),
            (28.516, SID, 0x82, 'A', 'X27')):
        flight.key(at-.325, W, 'X27' if at == 26.016 else flight.choose(at-.325).word)
        flight.rx(ack_frame(n(at), data, status, header=header), at+.84)
    flight.key(29.441, W, 'X27')
    flight.queue.on_host_data(PROPOSAL)
    flight.rx(ack_frame(n(29.766), PROMPT, 0x03), 30.6)
    flight.key(30.691, B)
    flight.counter(31.616, 0x40, read=False)
    sent = flight.choose(32.541)
    assert (sent.kind, sent.status, sent.payload, sent.purpose) == (
        B, 0x00, PROPOSAL[:31], 'counter-body')
    t._next = replace(sent, stream_sample=n(32.541))
    t.keyed()
    return flight, sent


def test_the_counter_body_owns_its_taking_word():
    # The receiver reads only accepted-slot emissions' answers: V27 at
    # 33.466 answers the 32.541 body, not the 30.691 request.
    _, sent = to_counter_body()
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.note_emission(Emission(B, Role.ISS, n(30.691), .798, packet_reply=True))
    rx.note_emission(Emission(B, Role.ISS, n(32.541), .798, packet_reply=True,
                              current_slot=sent.current_slot,
                              current_slot_accepted=sent.current_slot_accepted))
    v27 = Observation(W, FS, n(33.466), 0, n(33.466), .245, 0., 1., word='V27')
    assert rx._response_target(v27) == n(32.541)


def test_v27_to_the_counter_body_draws_v13():
    # Row 14 (k0003 1461.861 -> 1462.187): the turn is ours at V27 +0.325.
    flight, _ = to_counter_body()
    flight.rx(word('V27', n(33.466), partial=True, responds_to=n(32.541)), 33.7)
    sent = flight.choose(33.791)
    assert (sent.kind, sent.value, sent.state) == (S, 13, State.ISS_LADDER)


def test_a_v27_run_releases_the_counter_raster():
    # The counter's raster, held while its body was unread, refused every
    # body from 33.791 as flown. A word in our answer slot ends it, even
    # one the receiver attributed to nothing, and the next slot keys.
    flight, _ = to_counter_body()
    t = flight.turn
    assert t.peer_watch is not None
    t.heard = lambda: (n(31.616), round(1.25*FS), True) if t.peer_watch is not None else None
    flight.rx(word('V27', n(33.466), partial=True, responds_to=None), 33.7)
    repeat = replace(t.last, stream_sample=n(33.791))
    body = round(T[B]*FS)
    assert t.peer_watch is None and t.peer_phase is None
    assert t.peer_span_fits(repeat, body, round(.1*FS))
    sent = flight.choose(33.791)
    assert sent is not None and t.peer_span_fits(sent, round(T.get(sent.kind, .245)*FS), round(.1*FS))


def test_a_late_counter_read_releases_the_counter_raster():
    # WS8EOC-80 12-19 06:26Z, here on the crossing above: the counter at
    # 144.058 read whole only after our data body at 144.983 answered its
    # head. The raster held for it took the unheard onset under our body
    # (145.308) for a long, and its answer grid refused 147.483 unkeyed.
    # The read counter is the reply row 28 took it for; the request it
    # still owes (rows 28/30, K4MSU-80 12-12 78.784 -> 80.034) keys.
    flight, sent = to_counter_body()
    t = flight.turn
    t.answer_candidates = lambda: ((n(32.866), round(3.75*FS)),) if t.peer_watch is not None else ()
    frame = body(n(31.616), data=b'', status=0x00).observation
    flight.rx(RegisteredObservation(frame, Registered.ENRICHED, responds_to=n(30.691)), 32.7)
    assert t.peer_watch is None
    again = flight.choose(33.791)
    assert (again.kind, again.state) == (B, State.IRS_BREAKIN)
    flight.turn._next = again
    flight.turn.keyed()
    answer = flight.choose(35.041)
    assert (answer.kind, answer.state) == (B, State.IRS_BREAKIN)
    assert t.can_key(answer)
    assert flight.queue.tx_acked_bytes == 0


def test_the_counter_repeated_after_our_body_is_answered_by_its_offer_bit():
    # WS8EOC-40 12-12 19:01Z, 2.498 s after each counter whose answer the
    # gateway never heard: the empty 0x00 body at 34.112 is row 22's request
    # and draws a word at +0.925. The empty 0x40 at 40.962 is the counter
    # again, and draws our body again (row 28): on air the one keyed at 43.137
    # for the next copy drew X27 at 44.062.
    for status, kind, answer, state in ((0x00, W, 'V27', State.IRS_ANSWER),
                                        (0x40, B, None, State.IRS_BREAKIN)):
        flight, first = to_counter_body()
        flight.rx(ack_frame(n(34.112), b'', status, kind=B), 34.95)
        sent = flight.choose(35.037)
        assert (sent.kind, sent.word, sent.state) == (kind, answer, state)
        assert sent.stream_sample == n(34.112)+n(.925)
        if kind == B:
            assert (sent.status, sent.payload) == (first.status, first.payload)
        assert flight.queue.tx_acked_bytes == 0
