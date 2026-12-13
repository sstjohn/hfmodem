# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.shrike import p1rx, pactor1, pchat_unproto, unproto

FS = p1rx.FS


def observation(payload=b'hello', counter=0, second=0, *, mode=0, qrt=False,
                source='test', epoch=0, header=None, inverted=False, baud=100):
    wire = pactor1.data_packet(payload, baud, packet_count=counter, data_type=mode,
                               qrt=qrt, header=header)
    return p1rx.Observation(source, epoch, round(second*FS), round((second+.96)*FS),
                           baud, inverted, wire[0], wire[1:-3], wire[-3], wire[-2:],
                           pactor1.field_bytes(wire[1:-3], mode))


def text(events):
    return b''.join(e.data for e in events if e.kind == 'text')


@pytest.mark.parametrize('copies', range(1, 6))
def test_only_adjacent_rf_copies_are_suppressed(copies):
    c = unproto.Collector(source='test')
    events = []
    for i in range(copies):
        events += c.accept_observation(observation(second=i, header=0xaa if i%2 else 0x55,
                                                   inverted=bool(i%2)))
    assert text(events) == b'hello'
    assert [e.copies for e in events if e.kind == 'observation'] == list(range(1, copies+1))
    assert c.stats.repeats == copies-1
    assert c.stats.observations == copies


def test_counter_wrap_and_later_identical_beacon_are_new_data():
    c = unproto.Collector(source='test')
    events = []
    for i in range(5):
        events += c.accept_observation(observation(b'A', i%4, i))
    assert text(events) == b'A'*5
    events = c.accept_observation(observation(b'A', 0, 300))
    assert text(events) == b'A'
    assert [e.reason for e in events if e.kind == 'gap'] == ['idle']


@pytest.mark.parametrize('counter,reason', [(0, 'same-counter conflict'), (2, 'counter jump')])
def test_loss_or_collision_terminates_continuity(counter, reason):
    c = unproto.Collector(source='test')
    c.accept_observation(observation(b'A\x1c', 0))
    events = c.accept_observation(observation(b'B', counter, 1))
    assert [e.reason for e in events if e.kind == 'gap'] == [reason]
    assert text(events) == b'B'


@pytest.mark.parametrize('kwargs', [dict(source='other'), dict(epoch=1)])
def test_source_change_clears_incomplete_text(kwargs):
    c = unproto.Collector(source='test')
    c.accept_observation(observation(b'A\x1c', 0))
    events = c.accept_observation(observation(b'B', 1, 1, **kwargs))
    assert events[0].reason == 'source/epoch'
    assert text(events) == b'B'


@pytest.mark.parametrize('skip', [dict(mode=3), dict(qrt=True)])
def test_raw_only_fields_clear_supervisor_without_text(skip):
    c = unproto.Collector(source='test')
    c.accept_observation(observation(b'\x1cAparams', 0))
    events = c.accept_observation(observation(b'secret', 1, 1, **skip))
    assert len([e for e in events if e.kind == 'observation']) == 1
    assert text(events) == b''
    assert any(e.kind == 'gap' for e in events)
    assert text(c.accept_observation(observation(b'fresh', 2, 2))) == b'fresh'


def test_supervisor_seams_and_metadata_are_passive():
    c = unproto.Collector(source='test')
    assert text(c.accept_observation(observation(b'Hi\x1c', 0))) == b'Hi'
    assert text(c.accept_observation(observation(b'~\x1cAabc', 1, 1))) == b'\x1e'
    events = c.accept_observation(observation(b'xyz end', 2, 2))
    assert text(events) == b'end'
    assert [e.blocks for e in events if e.kind == 'text'] == [(('A', b'abcxyz'),)]
    assert not c._supervisor.blocks


def test_supervisor_overflow_discards_rest_of_field_and_recovers():
    c = unproto.Collector(source='test', supervisor_bytes=3)
    events = c.accept_observation(observation(b'X\x1cAabcd', 0))
    assert text(events) == b'X'
    assert events[-1].reason == 'supervisor overflow'
    assert text(c.accept_observation(observation(b'new', 1, 1))) == b'new'


@pytest.mark.parametrize('copies', [2, 5])
def test_supervisor_overflow_suppresses_copies_of_discarded_beacon(copies):
    c = unproto.Collector(source='test')
    # The cap includes the supervisor type byte; leave the block unfinished.
    opening = b'\x1cA' + b'x' * 255
    for i, at in enumerate(range(0, len(opening), 20)):
        assert text(c.accept_observation(observation(
            opening[at:at+20], i % 4, i, baud=200))) == b''

    events = []
    for copy in range(copies):
        events += c.accept_observation(observation(b'<1|X|||?>', 1, 13+copy, baud=200))
    assert [e.reason for e in events if e.kind == 'gap'] == ['supervisor overflow']
    assert text(events) == b''
    assert c.stats.repeats == copies-1
    assert [e.copies for e in events if e.kind == 'observation'] == list(range(1, copies+1))
    assert pchat_unproto.Parser().feed(text(events), 13+copies) == []

    recovered = c.accept_observation(observation(b'<1|Y|||?>', 2, 13+copies, baud=200))
    message, = pchat_unproto.Parser().feed(text(recovered), 13+copies)
    assert message.raw == b'<1|Y|||?>'


@pytest.mark.parametrize('opening', [b'\x1c', b'\x1cAabc'])
@pytest.mark.parametrize('repeats', [False, True])
def test_supervisor_deadline_does_not_renew_with_packets_or_copies(opening, repeats):
    c = unproto.Collector(source='test', idle_seconds=60)
    c.accept_observation(observation(opening))
    events = []
    for i in range(1, 32):
        events += c.accept_observation(observation(opening if repeats else (b'' if opening == b'\x1c' else b'zz'),
                                                   0 if repeats else i%4, i))
    assert [e.reason for e in events if e.kind == 'gap'] == ['supervisor expiry']
    assert text(c.accept_observation(observation(b'new', 2, 32))) == b'new'


def test_supervisor_expiry_while_no_text_or_packets_arrive():
    c = unproto.Collector(source='test', idle_seconds=60)
    c.accept_observation(observation(b'\x1c'))
    assert c.advance(30*FS)[0].reason == 'supervisor expiry'


def test_sample_ranges_epochs_flush_and_explicit_gaps():
    c = unproto.Collector()
    assert c.push(np.zeros(200), 500, 1) == []
    gap, = c.push(np.zeros(200), 900, 1)
    assert (gap.reason, gap.lost_samples, gap.sample) == ('range', 200, 900)
    gap, = c.push(np.zeros(200), 1100, 2)
    assert gap.reason == 'epoch'
    assert c.gap('retune')[0].reason == 'retune'
    assert c.flush() == []
    assert c.stats.lost_samples == 200


@pytest.mark.parametrize('same_bytes', [False, True])
def test_chunk_seams_and_multiple_windows_do_not_duplicate_occurrences(same_bytes):
    x = np.concatenate([pactor1.packet_signal(b'A' if same_bytes else bytes((65+i,)), packet_count=i%4,
                         lead_s=0, tail_s=0) for i in range(9)])
    c = unproto.Collector(source='synthetic')
    events = []
    for at in range(0, len(x), 4567):
        events += c.push(x[at:at+4567], at, 9)
        assert len(c._buf) < 4*FS
    events += c.flush()
    assert text(events) == (b'A'*9 if same_bytes else b'ABCDEFGHI')
    assert len([e for e in events if e.kind == 'observation']) == 9
    assert not [e for e in events if e.kind == 'gap']
    assert c.flush() == []


def test_expiring_field_is_raw_only_and_next_field_recovers():
    c = unproto.Collector(source='test', idle_seconds=60)
    c.accept_observation(observation(b'\x1cA', 0))
    expired = c.accept_observation(observation(b'old end', 1, 30))
    assert text(expired) == b''
    assert [e.reason for e in expired if e.kind == 'gap'] == ['supervisor expiry']
    assert expired[-1].kind == 'observation'
    assert text(c.accept_observation(observation(b'fresh', 2, 31))) == b'fresh'


def test_gap_flushes_complete_packets_before_retiring_input():
    c = unproto.Collector()
    x = pactor1.packet_signal(b'complete')
    assert c.push(x, 0) == []
    events = c.gap('transport')
    assert text(events) == b'complete'
    assert events[-1].reason == 'transport'


@pytest.mark.parametrize('copies', range(1, 6))
def test_audio_copies_and_corruption_only_feed_decompression_once(copies):
    good = pactor1.packet_signal(b'<1|X|||?', lead_s=0, tail_s=0)
    bad = bytearray(pactor1.data_packet(b'corrupt'))
    bad[5] ^= 1
    corrupt = pactor1._fsk_burst(bytes(bad), 100, 1.22, .11, False)
    x = np.concatenate([good, corrupt] + [good]*(copies-1))
    c = unproto.Collector()
    events = c.push(x, 0) + c.flush()
    assert text(events) == b'<1|X|||?'
    assert c.stats.observations == copies
    assert c.stats.repeats == copies-1


def test_completed_supervisor_metadata_survives_a_later_overflow():
    c = unproto.Collector(source='test', supervisor_bytes=1)
    events = c.accept_observation(observation(b'\x1cA \x1cBab'))
    meta, = [e.blocks for e in events if e.kind == 'text']
    assert meta == (('A', b''),)
    assert events[-1].reason == 'supervisor overflow'


def test_overlap_header_hypotheses_do_not_become_extra_rf_copies(monkeypatch):
    from dataclasses import replace
    c = unproto.Collector(source='test')
    o = observation()
    reads = iter([[o], [replace(o, header=0xaa, inverted=True)]])
    monkeypatch.setattr(p1rx, 'observe_p1', lambda *a, **kw: next(reads))
    c._buf = np.zeros(FS)
    first = c._scan()
    second = c._scan()
    assert len([e for e in first+second if e.kind == 'observation']) == 1
    assert c.stats.observations == 1 and c.stats.repeats == 0


def test_p1_run_prefix_is_literal_text():
    c = unproto.Collector(source='test')
    assert text(c.accept_observation(observation(b'\x1d-j'))) == b'\x1d-j'
