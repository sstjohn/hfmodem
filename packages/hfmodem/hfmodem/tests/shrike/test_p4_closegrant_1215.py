# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace

import pytest

from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_fq_close_1215 as fq
from hfmodem.tests.shrike import test_p4_k4msu_0528_1216 as flight
from hfmodem.tests.shrike.test_p4turn import machine, word


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('timing', ['complete', 'provisional', 'late-complete', 'fallback-complete'])
@pytest.mark.parametrize('closing', [False, True])
def test_recorded_empty_counter_grant_keeps_the_closing_decision(closing, timing, managed):
    # Rule 8 / rows 26/50: S2 118.9825 -> 119.910 -> 120.230 and
    # w0913 521.836 -> 522.755 -> 523.086 distinguish a granted closer
    # from k0003 1481.811 -> 1482.737 -> 1483.060's row-18 idle turn.
    # K4MSU-80 12-16 05:28Z: empty counter 105.031, V27 105.956;
    # no stock tape covers its closing or late-read fallback suffix.
    partial, held = timing == 'provisional', timing == 'fallback-complete'
    probe, audio, submitted = flight.recording()
    row = flight.emission(110.031 if held else 105.031)
    body = flight.decode(submitted, row['output_enqueue_sample'], Kind.BODY)
    assert (body.frame.status.byte, body.frame.data) == (0x40, b'\x1e' * 31)
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925,
                          app_done=closing, managed_application=managed)
    turn._body(row['audio_start'], 0x40, State.ISS_GRANT)
    counter = turn.keyed()
    if held:
        idle = flight.emission(112.531)
        assert (idle['kind'], idle['status']) == (Kind.NORMAL, 1)
        turn.counter = idle['status'] & 3
        turn._idle(idle['audio_start'])
        turn.keyed()
    due = turn.last.stream_sample + flight.n(1.25)
    if timing == 'late-complete':
        # Rule 1 / row 26: the whole word reaches the machine behind
        # 106.281's decision; its grant retains the next counter-raster slot.
        due += flight.n(1.25)
    answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('word') == 'V27' and h['provisional'] == partial
                  and h.get('responds_to') == counter.stream_sample)
    obs = flight.read_word(audio, answer['onset_sample'], answer['cfo_hz'])
    assert obs.word == 'V27'
    head = replace(obs, stream_sample=answer['onset_sample'], provisional=partial)
    now = (idle['audio_end'] if held else obs.stream_sample + flight.n(.245)
           if timing == 'complete' else answer['received_at_sample'])
    turn.observe(RegisteredObservation(head, Registered.NEW,
                 responds_to=counter.stream_sample), now=now)
    proposal = turn.decide(due - turn.lead)
    assert proposal.stream_sample == due
    assert due == (5461487 if held else 5161487 if timing == 'late-complete' else 5101487)
    assert queue.tx_acked_bytes == queue._buffer_raw == 0
    assert not turn.outbox.inflight and not turn._bytes_waiting()
    if closing:
        # Row 50 / rule 8: v29 behind the grant, then v37 (S2 120.230).
        assert (proposal.kind, proposal.value, proposal.header, proposal.state) == (
            Kind.SHORT, 29, 'A', State.ISS_CLOSE)
    else:
        assert (proposal.kind, proposal.value, proposal.header, proposal.state) == (
            Kind.SHORT, 13, 'A', State.ISS_LADDER)
        assert turn._turn_body is counter and turn.close_context is None
    keyed = turn.keyed()
    if partial:
        whole = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                     and h.get('word') == 'V27' and not h['provisional']
                     and h.get('responds_to') == counter.stream_sample)
        confirmed = flight.read_word(audio, whole['onset_sample'], whole['cfo_hz'])
        turn.observe(RegisteredObservation(confirmed, Registered.CONFIRMED,
                     replaced=head, answered=keyed.stream_sample,
                     responds_to=counter.stream_sample), now=keyed.stream_sample + flight.n(.02))
    assert queue.tx_acked_bytes == queue._buffer_raw == 0
    if not closing:
        assert turn.state == State.ISS_LADDER and turn.close_context is None
        return
    # Rows 49/51: k0003 1540.140/1541.387 answers 0x20/v37;
    # K4MSU's later words answer the flown idle continuation.
    taking, final = fq.stock_close_words()
    turn.observe(RegisteredObservation(replace(taking, stream_sample=due + flight.n(.925)),
                 Registered.CONFIRMED, responds_to=keyed.stream_sample), now=due + flight.n(1.17))
    turn.silence(due + flight.n(1.25) - turn.lead)
    terminal = turn.keyed()
    assert (terminal.kind, terminal.value, terminal.stream_sample, terminal.state) == (
        Kind.SHORT, 37, due + flight.n(1.25), State.ISS_CLOSE)
    turn.observe(RegisteredObservation(replace(final,
                 stream_sample=terminal.stream_sample + flight.n(.925)), Registered.CONFIRMED,
                 responds_to=terminal.stream_sample), now=terminal.stream_sample + flight.n(1.17))
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
    assert turn.decide(terminal.stream_sample + flight.n(20)) is None
    assert queue.tx_acked_bytes == queue._buffer_raw == 0


@pytest.mark.parametrize('pending', ['queued', 'inflight', 'gated'])
def test_closing_counter_grant_preserves_outstanding_source(pending):
    # Rule 3 / row 26: K4MSU-80 05:28Z's grant takes no source bytes;
    # no stock tape covers terminal application state with source pending.
    probe, audio, submitted = flight.recording()
    row = flight.emission(105.031)
    body = flight.decode(submitted, row['output_enqueue_sample'], Kind.BODY)
    assert (body.frame.status.byte, body.frame.data) == (0x40, b'\x1e' * 31)
    turn, queue = machine(data='long', breakin='stock', answer_offset=.925, app_done=True)
    turn._body(row['audio_start'], 0x40, State.ISS_GRANT)
    counter = turn.keyed()
    source = b'FS Y\r'
    queue.on_host_data(source)
    if pending == 'inflight':
        assert turn.outbox.transfer() == source
    elif pending == 'gated':
        turn.allow_breakin = False
    answer = next(h for h in probe['heard'] if h['kind'] == Kind.WORD
                  and h.get('word') == 'V27' and not h['provisional']
                  and h.get('responds_to') == counter.stream_sample)
    obs = flight.read_word(audio, answer['onset_sample'], answer['cfo_hz'])
    assert obs.word == 'V27'
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=counter.stream_sample),
                 now=obs.stream_sample + flight.n(.245))
    due = counter.stream_sample + flight.n(1.25)
    proposal = turn.decide(due - turn.lead)
    assert (proposal.kind, proposal.value, proposal.header, proposal.state,
            proposal.stream_sample) == (Kind.SHORT, 13, 'A', State.ISS_LADDER, 5101487)
    turn.keyed()
    assert turn.close_context is None and queue.tx_acked_bytes == 0
    assert queue._buffer_raw == len(source)
    assert bytes(queue._outbuf) + (turn.outbox.inflight or b'') == source


def test_a_held_grant_repeats_v29_until_x27_takes_it():
    """VE3KPG-80 12-20 05:33Z held V27 from its grant through 243.0-258.9."""
    turn, _ = machine(data='long', breakin='stock', answer_offset=.925, app_done=True)
    turn._body(0, 0x40, State.IRS_BREAKIN)
    turn.keyed()
    fs = turn.fs

    def answered(name):
        onset = turn.last.stream_sample + round(.925 * fs)
        turn.observe(word(name, onset, extent=.245, responds_to=turn.last.stream_sample),
                     now=onset + round(.25 * fs))
        due = turn.last.stream_sample + round(1.25 * fs)
        if turn.decide(due - turn.lead) is None:
            turn.silence(due - turn.lead)
        return turn.keyed()

    keys = [answered(name) for name in ('V27', 'V27', 'V27', 'X27')]
    assert [(p.kind, p.value) for p in keys] == [(Kind.SHORT, v) for v in (29, 29, 29, 37)]
    assert [p.header for p in keys[:3]] == ['A', 'B', 'B']
    onset = turn.last.stream_sample + round(.925 * fs)
    turn.observe(word('V27', onset, extent=.245, responds_to=turn.last.stream_sample),
                 now=onset + round(.25 * fs))
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'


def test_an_operator_close_opened_by_v29_starts_its_silence_count():
    turn, _ = machine(data='long', breakin='stock', answer_offset=.925, app_done=True)
    turn._body(0, 0x40, State.IRS_BREAKIN)
    turn.keyed()
    turn.operator_close_requested = 0
    onset = round(.925 * turn.fs)
    turn.observe(word('V27', onset, extent=.245, responds_to=0), now=onset + round(.25 * turn.fs))
    turn.decide(round(1.25 * turn.fs) - turn.lead)
    opened = turn.keyed()
    assert (opened.kind, opened.value) == (Kind.SHORT, 29)
    assert turn.operator_close_keyed == opened.stream_sample
