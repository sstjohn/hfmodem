# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Delivery and confirmation across lost DATA, answers and queries."""
import random

import pytest

from hfmodem.kestrel.arq.rxwindow import Emit, Frame, Key, Prepared, ReceiveWindow, Report


def exchange(rx, *chunks, last=False, partial=False, level=1, **query):
    if chunks:
        for i, data in enumerate(chunks):
            rx.event('F', frame=Frame(data, last=last and i == len(chunks) - 1),
                     limited_pair=partial, level=level, verdict='CERTAIN' if partial or len(chunks) == 2 else 'NONE')
        rx.event('E', single=True)
        actions = rx.commit([Prepared(data) for data in chunks])
    else:
        actions = rx.event('Q', **query)
    for action in actions:
        if isinstance(action, Key):
            rx.sent(action, True)
    return actions


@pytest.mark.parametrize('last', [False, True])
@pytest.mark.parametrize('data', [b'a', b'aaa', b'a' * 9, b'a' * 18, b'different'])
def test_new_phase_counts_equal_text_after_a_nak(data, last):
    rx = ReceiveWindow()
    rx.event('G')
    exchange(rx, phase=0)
    exchange(rx, b'a' * 9)
    assert rx.A.phase == 1 and rx.trusted
    for _ in range(3):
        answer, = exchange(rx, phase=1)
        assert answer.kind == 'continue' and answer.reanswer and rx.alt == 0
    for _ in range(2):
        answer, = exchange(rx, phase=0)
        assert answer.kind == 'nak' and rx.T is None
    actions = exchange(rx, data, last=last)
    assert Emit(data) in actions and rx.R == b'a' * 9 + data


def test_erased_retry_and_lost_nak_have_distinct_queries():
    rx = ReceiveWindow()
    rx.event('G')
    for phase in (0, 0, 1, 1):
        key, = exchange(rx, phase=phase)
        assert key.kind == 'nak'
    exchange(rx, b'a' * 9)
    assert rx.trusted and rx.A.phase == 0
    for _ in range(2):
        key, = exchange(rx, phase=0)
        assert key.kind == 'continue' and key.reanswer
    assert rx.R == b'a' * 9


def test_wide_erased_short_retry_keeps_counting_when_repacked():
    rx = ReceiveWindow()
    exchange(rx, b'A')
    exchange(rx, b'B')
    exchange(rx, phase=0)
    assert rx.A.kind == 'nak'
    exchange(rx, b'C')
    assert rx.A.phase == 1 and rx.trusted
    answer, = exchange(rx, phase=1)
    assert answer.kind == 'continue' and rx.R == b'ABC'


def test_one_phase_per_pair_partial_answer_and_repacked_retry():
    rx = ReceiveWindow()
    exchange(rx, b'0', b'1')
    assert rx.A.phase == 0
    exchange(rx, b'2', partial=True)
    assert rx.A.phase == 1 and rx.A.kind == 'frame10'
    for _ in range(2):
        answer, = exchange(rx, phase=1, inside=True)
        assert answer.kind == 'frame10' and rx.alt == 0
    exchange(rx, b'3')
    assert rx.A.phase == 0 and rx.trusted
    exchange(rx, phase=1)
    assert rx.A.kind == 'nak' and rx.T is None
    for n, chunk in enumerate((b'44', b'44', b'44')):
        exchange(rx, chunk)
        assert rx.A.phase == n % 2 and rx.trusted
        answer, = exchange(rx, phase=n % 2)
        assert answer.kind == 'continue' and answer.reanswer
    exchange(rx, b'4', last=True)
    assert rx.R == b'01234444444' and rx.alt == 0


def test_late_matching_phase_requests_the_whole_possible_pair_once():
    rx = ReceiveWindow()
    exchange(rx, b'A')
    answer, = exchange(rx, phase=0, check_pair=True)
    assert answer.kind == 'nak' and rx.alt == 1 and not rx.T.uncertain
    actions = exchange(rx, b'A', b'B')
    assert Emit(b'B') in actions and rx.R == b'AB'
    assert rx.A.phase == 1 and rx.trusted


def test_nak_ends_a_run_of_proven_single_frames():
    rx = ReceiveWindow()
    rx.event('F', frame=Frame(b'a'), verdict='CERTAIN')
    nak, = rx.event('E')
    rx.sent(nak, True)
    rx.event('F', frame=Frame(b'a'), verdict='CERTAIN', envelope='single')
    rx.event('E', single=True)
    for action in rx.commit([Prepared(b'a')]):
        if isinstance(action, Key):
            rx.sent(action, True)
    assert rx.no_doubles
    exchange(rx, phase=rx.alt)
    assert rx.A.kind == 'nak' and not rx.no_doubles
    rx.event('F', frame=Frame(b'tail', last=True, full=False), verdict='CERTAIN')
    nak, = rx.event('E', single=True)
    assert nak.kind == 'nak' and rx.R == b'a'


def test_unread_tail_after_frame_ten_draws_a_nak():
    rx = ReceiveWindow()
    exchange(rx, b'head', partial=True)
    answer, = exchange(rx, phase=1, inside=True)
    assert answer.kind == 'nak' and rx.T is None
    exchange(rx, b'head')
    assert rx.A.phase == 0 and rx.trusted and rx.R == b'headhead'


@pytest.mark.parametrize('size', range(1, 10))
@pytest.mark.parametrize('last', [True, False])
def test_only_a_shorter_final_proves_new_equal_text_without_a_phase(size, last):
    rx = ReceiveWindow()
    exchange(rx, b'other')
    exchange(rx, b'a' * 9)
    exchange(rx, phaseless=True)
    actions = exchange(rx, b'a' * size, last=last)
    if last and size < 9:
        assert rx.R == b'other' + b'a' * (9 + size)
        assert rx.A.kind == 'final' and rx.A.sent
    else:
        assert rx.A.kind == ('final' if last else 'continue') and not rx.closed
        assert not any(isinstance(a, Emit) for a in actions)
        assert rx.R == b'other' + b'a' * 9


def test_repeated_text_across_losses_in_both_directions():
    rng = random.Random(0x500)
    for size in range(1, 301):
        for sender in ('caller', 'answerer'):
            motif = rng.choice((b'a', b'line one\r', bytes(9), rng.randbytes(rng.randint(1, 30))))
            text = (motif * size)[:size]
            rx = ReceiveWindow()
            rx.event('G')
            host = b''
            confirmed = delivered = attempt = 0
            capacity = rng.choice((9, 22, 43))
            while True:
                assert attempt < 200, (size, sender, confirmed)
                phase = attempt % 2
                attempt += 1
                block = text[confirmed:confirmed + capacity]
                last = len(block) < capacity
                lost = rng.randrange(4) == 0
                if not lost:
                    actions = exchange(rx, block, last=last)
                    host += b''.join(a.data for a in actions if isinstance(a, Emit))
                    delivered = max(delivered, confirmed + len(block))
                    assert host == text[:delivered]
                misses = rng.randrange(4)
                for _ in range(lost + misses):
                    actions = exchange(rx, phase=phase,
                                       check_pair=sender == 'caller',
                                       inside=not lost and rng.choice((True, False)))
                answer, = [a for a in actions if isinstance(a, Key)]
                if answer.kind == 'nak':
                    assert lost or (not last and rx.T and not rx.T.uncertain)
                    capacity = 9 if capacity == 22 else min(22, capacity)
                else:
                    assert not lost and answer.kind == ('final' if last else 'continue')
                    confirmed += len(block)
                assert confirmed <= len(host)
                if answer.kind == 'final':
                    break
            assert confirmed == size and host == text


def test_empty_grant_keeps_the_first_query_in_phase():
    rx = ReceiveWindow()
    for _ in range(2):
        rx.event('G')
        rx.event('T')
    rx.event('G')
    exchange(rx, b'abc')
    answer, = exchange(rx, phase=0)
    assert answer.kind == 'continue' and answer.reanswer and rx.R == b'abc'


@pytest.mark.parametrize('event', ['Q', 'X', 'F', 'debt'])
def test_used_or_unread_turn_does_not_restore_phase(event):
    rx = ReceiveWindow()
    rx.event('G', greeting=event != 'debt')
    if event == 'Q':
        exchange(rx, phase=0)
    elif event != 'debt':
        rx.event(event, frame=Frame(b'abc'))
    rx.event('T')
    rx.event('G')
    rx.event('T')
    assert not rx.trusted


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('ending', ['early', 'different', 'repeat', 'exact', 'abort', 'budget'])
def test_phaseless_query_keeps_both_placements_across_retry_overs(partial, ending):
    rx = ReceiveWindow()
    exchange(rx, b'line\r', b'line\r')
    answer, = exchange(rx, phase=0)
    assert answer.kind == 'continue' and rx.T is None
    exchange(rx, phaseless=True)
    for piece in (b'lin', b'e\r'):
        actions = exchange(rx, piece, partial=partial)
        assert rx.A.kind == ('frame10' if partial else 'continue')
        assert rx.R == b'line\rline\r' and not any(isinstance(a, Emit) for a in actions)
    if ending in ('abort', 'budget'):
        report = rx.event('T')[0] if ending == 'abort' else rx.event('Q', budget=False)[0].report
        assert report.undecided == b'line\r' and not report.rejected
    elif ending == 'repeat':
        exchange(rx, b'line\r')
        assert rx.T is None
        exchange(rx, b'end', last=True)
        assert rx.R == b'line\rline\rend'
    elif ending == 'exact':
        actions = exchange(rx, b'line\r', last=True)
        report, = [a for a in actions if isinstance(a, Report)]
        assert report.undecided == b'line\rline\r' and rx.R == report.undecided
        assert not any(isinstance(a, Emit) for a in actions)
    else:
        tail = b'lin' if ending == 'early' else b'else\r'
        actions = exchange(rx, tail, last=True)
        assert Emit(b'line\r' + tail) in actions
        assert rx.R == b'line\r' * 3 + tail and rx.T is None


def lost_words(bw, caller, text, target, answers, queries):
    rx = ReceiveWindow()
    if caller:
        rx.event('G')
        rx.event('T')
    rx.event('G')
    capacity = 43 if bw == '500' else 89
    confirmed = 0
    host = b''
    for n in range(1, 100):
        block = text[confirmed:confirmed + capacity]
        last = len(block) < capacity
        actions = exchange(rx, block, last=last)
        host += b''.join(a.data for a in actions if isinstance(a, Emit))
        assert host == text[:len(host)]
        if n == target:
            phase = (n - 1) % 2
            # A lost query draws no answer and consumes no phase.
            while answers:
                if queries:
                    queries -= 1
                    continue
                actions = exchange(rx, phase=phase, check_pair=bw == '500')
                answers -= 1
        key, = [a for a in actions if isinstance(a, Key)]
        if key.kind == 'nak':
            capacity = 9
            continue
        confirmed += len(block)
        assert confirmed <= len(host)
        if last:
            assert key.kind == 'final' and host == text
            return
    pytest.fail('delivery did not finish')


@pytest.mark.parametrize('bw', ['500', '2300', '2750'])
@pytest.mark.parametrize('caller', [False, True])
@pytest.mark.parametrize('repeated', [False, True])
def test_lost_answers_and_queries_at_each_over(bw, caller, repeated):
    rng = random.Random(1)
    text = b'line\r' * 90 if repeated else bytes(rng.randrange(32, 127) for _ in range(450))
    for target in range(1, 2 + len(text) // (43 if bw == '500' else 89)):
        for answers in range(4):
            for queries in range(4):
                if answers:
                    lost_words(bw, caller, text, target, answers, queries)


@pytest.mark.parametrize('split', range(1, 7))
@pytest.mark.parametrize('restart', [False, True])
@pytest.mark.parametrize('suffix', [b'', b'next'])
@pytest.mark.parametrize('trusted', [False, True])
def test_first_matching_retry_continues(split, restart, suffix, trusted):
    rx = ReceiveWindow()
    block = b'abcdef'
    exchange(rx, block, level=4)
    rx.trusted = trusted
    exchange(rx, phase=None if trusted else 0)
    chunks = [block[:split], block[split:] + suffix] if split < 6 else [block + suffix]
    reports = []
    for i, part in enumerate(chunks):
        if restart and i == 1:
            exchange(rx, phase=None)
            exchange(rx, chunks[0], level=3)
            assert rx.A.kind == 'continue' and rx.R == block
        actions = exchange(rx, part, level=4 if len(chunks) == 1 else 3)
        reports.extend(a for a in actions if isinstance(a, Report))
        assert rx.A.kind == 'continue' and not rx.closed
    assert rx.R == block + suffix and rx.T is None
    report, = reports
    assert report.undecided == block and (report.start, report.frontier) == (0, 6)


def test_restart_after_two_matching_pieces_reports_the_whole_interval_once():
    rx = ReceiveWindow()
    reports = []
    for part in (b'abcdef', None, b'ab', b'cd', None, b'cd', b'ef!'):
        actions = exchange(rx, part) if part else exchange(rx, phase=None)
        reports.extend(a for a in actions if isinstance(a, Report))
    assert rx.R == b'abcdef!' and rx.T is None and rx.A.kind == 'continue'
    report, = reports
    assert (report.start, report.frontier, report.undecided) == (0, 6, b'abcdef')
