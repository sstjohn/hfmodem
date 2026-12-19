# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_k4msu_0528_1216 as flight
from hfmodem.tests.shrike import test_p4_reference_twins_1208 as twins
from hfmodem.tests.shrike.test_p4turn import machine


@pytest.mark.parametrize('arm', ['preset', 'flight', 'late'])
def test_row43_payload_offer_after_grant_keeps_the_request_and_short_answer_slots(arm):
    # Row 43 / rule 6: k0003 1477.460 and S2 115.560 carry data in
    # their 0x42 offers. Rows 33/38 keep the caller's following short slots.
    caller = twins.play('caller', arm)
    for scenario, onset in (('caller', 1477.46), ('s2-b', 115.56)):
        keys = twins.play(scenario, arm)
        offer = twins.on_tape(scenario, onset, peer=True)
        assert offer.status == 0x42 and offer.text
        answer = twins.reply(keys, onset, long=True)
        assert answer is not None
        assert (answer.kind, answer.status, answer.text) == ('body', 0x40, b'')
        assert answer.t-onset == pytest.approx(3.425, abs=.005)
        assert not keys.refused
    for onset, value, word in ((1483.06, 13, 'X27'), (1484.31, 12, 'T27'),
                                (1485.56, 11, 'X27'), (1486.81, 10, 'T27')):
        assert twins.on_tape('caller', onset, peer=True).value == value
        answer = twins.reply(caller, onset)
        assert answer is not None and answer.word == word
        assert answer.t-onset == pytest.approx(.925, abs=.005)
    # Rows 22/39: S2's empty requests still draw V27 and its second
    # clean SF16 still draws T27, beside the offering-long decision.
    for scenario, onset in (('s2-a', 118.9825), ('s2-b', 111.812)):
        answer = twins.reply(twins.play(scenario, arm), onset)
        assert answer is not None and answer.word == 'V27'
    assert twins.reply(twins.play('s2-b-longs', arm), 86.21, long=True).word == 'T27'


@pytest.mark.parametrize('held', [False, True])
@pytest.mark.parametrize('weak', [False, True])
def test_row26_recorded_counter_grant_starts_a_short_without_crediting_bytes(held, weak):
    # Rows 18/26: k0003 1481.811 -> 1482.737 -> v13/A 1483.060.
    # K4MSU 05:28Z supplies the counter and V27 audio; a weak read grants
    # nothing. No stock tape covers the late-read idle-fallback suffix.
    probe, audio, submitted = flight.recording()
    row = flight.emission(110.031 if held else 105.031)
    body = flight.decode(submitted, row['output_enqueue_sample'], Kind.BODY)
    assert body.frame.status.byte == 0x40 and body.frame.data == b'\x1e'*31
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925)
    turn._body(row['audio_start'], 0x40, State.ISS_GRANT)
    counter = turn.keyed()
    if held:
        idle = flight.emission(112.531)
        turn.counter = idle['status'] & 3
        turn._idle(idle['audio_start'])
        turn.keyed()
    answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('word') == 'V27' and not h['provisional']
                  and h.get('responds_to') == counter.stream_sample)
    obs = flight.read_word(audio, answer['onset_sample'], answer['cfo_hz'])
    assert obs.word == 'V27'
    turn.observe(RegisteredObservation(replace(obs, weak=weak), Registered.NEW,
                 responds_to=counter.stream_sample),
                 now=idle['audio_end'] if held else obs.stream_sample+flight.n(.245))
    due = turn.last.stream_sample+flight.n(1.25)
    proposal = turn.decide(due-turn.lead)
    if weak:
        assert turn.state != State.ISS_LADDER
        assert turn._turn_body is None
    else:
        assert (proposal.stream_sample, proposal.kind, proposal.value,
                proposal.header, proposal.state) == (due, Kind.SHORT, 13, 'A', State.ISS_LADDER)
        if not held:
            assert (due-obs.stream_sample)/flight.FS == pytest.approx(.325, abs=.005)
        turn.keyed()
        assert not turn.outbox.inflight and not turn._bytes_waiting()
    assert queue.tx_acked_bytes == 0 and turn.close_context is None
