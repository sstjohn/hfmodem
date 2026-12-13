# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.shrike.pchat_connected import Parser

SEEN = [b'8 <QSYD>', b'6 <TL>', b'7 <LHR>', b'16 de NC3Z <R+00>',
        b'24 de N1ZZZ <S:VB>\r\n<AWQ>']


@pytest.mark.parametrize('raw', SEEN)
def test_seen_counts_at_every_packet_seam(raw):
    for split in range(len(raw) + 1):
        p = Parser('caller')
        rows = p.feed(raw[:split], 1) + p.feed(raw[split:], 2)
        rows += p.boundary('end of observation', interrupted=False)
        assert len(rows) == 1
        r = rows[0]
        assert r.raw == raw and r.count_check == 'match'
        assert r.declared_count == len(r.body) + 2
        assert r.direction == 'caller'
        assert (r.first_heard, r.last_heard) == (1 if split else 2, 2 if split < len(raw) else 1)
        assert r.unknown_controls == ()


def test_adjacent_records_and_fragmented_decimal_prefix_are_packet_independent():
    raw = b''.join(SEEN)
    for size in range(1, len(raw) + 1):
        p = Parser('responder', timeout=1000)
        rows = []
        for i in range(0, len(raw), size):
            rows += p.feed(raw[i:i+size], i)
        rows += p.boundary('observation end')
        assert [r.raw for r in rows] == SEEN
    p = Parser('responder', timeout=1000)
    rows = []
    for i, byte in enumerate(raw):
        rows += p.feed(bytes([byte]), i)
    rows += p.boundary('observation end')
    assert [r.raw for r in rows] == SEEN


def test_count_never_truncates_or_consumes_an_adjacent_tag_or_repairs_mismatch():
    p = Parser('a')
    assert p.feed(b'6 <TL><AWQ>', 1) == []
    rows = p.feed(b'8 <QSYD>', 2) + p.boundary('clip end')
    assert [r.raw for r in rows] == [b'6 <TL><AWQ>', b'8 <QSYD>']
    assert [r.count_check for r in rows] == ['mismatch', 'match']
    assert rows[0].tags == (b'<TL>', b'<AWQ>')


def test_cluster_greeting_and_possible_modem_fill_remain_exact():
    raw = b'<R-06>\r\nThis is a SafecomLink Cluster de NC3Z <S:VEBC>~#'
    p = Parser('unknown')
    p.feed(raw, 1)
    r, = p.boundary('clip end')
    assert r.raw == r.body == raw and r.count_check == 'unframed'
    assert r.callsigns == ('NC3Z',)
    assert r.tags == (b'<R-06>', b'<S:VEBC>')
    assert b'This is a SafecomLink Cluster' in r.readable_text
    assert r.body.endswith(b'~#') and r.interrupted


def test_unknown_tags_nonascii_and_ordinary_numbers_stay_visible():
    p = Parser('a')
    raw = b'2 Running 4 watts <Q:-250><NEW>\xff'
    p.feed(raw, 1)
    r, = p.boundary('observation end')
    assert r.raw == raw and r.count_check == 'mismatch'
    assert r.unknown_controls == (b'<Q:-250>', b'<NEW>')
    assert r.declared_count == 2


@pytest.mark.parametrize('reason', ['loss', 'retransmission', 'changeover', 'source change'])
def test_boundaries_do_not_join_fragmented_controls(reason):
    p = Parser('a')
    p.feed(b'24 de N1ZZZ <S:VB>\r\n<AW', 1)
    rows = p.boundary(reason) + p.feed(b'Q>', 2) + p.boundary('clip end')
    assert len(rows) == 2
    assert all(b'<AWQ>' not in r.tags for r in rows)
    assert rows[0].boundary == reason and rows[0].interrupted


def test_directions_limits_expiry_and_clock_reset():
    a, b = Parser('a', max_bytes=32, timeout=3), Parser('b')
    a.feed(b'<AW', 1)
    b.feed(b'Q>', 1)
    assert a.advance(4)[0].boundary == 'expiry'
    assert b.boundary('end')[0].raw == b'Q>'
    rows = a.feed(b'x' * 200, 5) + a.boundary('end')
    assert b''.join(r.raw for r in rows) == b'x' * 200
    assert max(len(r.raw) for r in rows) <= 32
    assert len(a._buf) == len(a._times) == 0
    a.feed(b'999999999 <UNKNOWN', 10)
    assert a.feed(b'>', 2)[0].boundary == 'clock reset'
    for kw in [dict(max_bytes=0), dict(timeout=0)]:
        with pytest.raises(ValueError):
            Parser('a', **kw)


@pytest.mark.parametrize('raw', [b'28 Hello Gary, are you there?~#', b'19 DING! DING! DING!~#'])
def test_lodi_nc3z_window_keeps_possible_fill_and_reports_full_byte_mismatch(raw):
    """Fresh survey replay: do not silently turn a plausible suffix into framing."""
    for split in range(len(raw) + 1):
        p = Parser('unknown')
        rows = p.feed(raw[:split], 1) + p.feed(raw[split:], 2)
        rows += p.boundary('retransmission')
        r, = rows
        assert r.raw == raw and r.body.endswith(b'~#')
        assert r.count_check == 'mismatch' and r.interrupted
        assert r.declared_count == len(r.body)
        assert r.declared_count == len(r.body[:-2]) + 2


def test_a_record_ends_once_its_declared_count_closes_on_the_terminator():
    p = Parser('unknown')
    assert p.feed(b'7 <AWQ>', 1) + p.complete() == []
    r, = p.feed(b'~#', 2) + p.complete()
    assert (r.raw, r.boundary, r.interrupted) == (b'7 <AWQ>~#', 'declared count', False)
    assert p.boundary('end') == []
    assert p.feed(b'9 <AWQ>~#', 3) + p.complete() == []
