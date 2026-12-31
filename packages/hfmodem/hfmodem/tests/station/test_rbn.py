# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Reverse Beacon Network reader, against lines in the shape the feed sends."""
from datetime import datetime, timezone
from functools import partial

import pytest

from hfmodem.station import rbn
from hfmodem.station.pskreporter import Reception
from hfmodem.station.rbn import ANSWER_S, LINES_AT_MOST, RECONNECT_S, Feed, connect, spot

NOW = datetime(2026, 12, 22, 0, 10, 30, tzinfo=timezone.utc)
FEED = '''Please enter your call: \r
Hello N0CALL. Welcome to the feed.\r
DX de K1ABC-#:    7025.0  N0CALL          CW    24 dB  22 WPM  CQ      0009Z\r
DX de K2ABC-#:   14082.5  N0CALL          RTTY  11 dB  45 BPS  CQ      0010Z\r
DX de K3ABC-1-#:  3525.0  K9XYZ          CW     6 dB  18 WPM  CQ      2359Z\r
DX de K4ABC-#:   50090.0  N0CALL          CW     6 dB  18 WPM  CQ      0010Z\r
DX de K5ABC-#:    7025.0  N0CALL\r
'''.splitlines()


def test_a_spot_line_reads_whole():
    call, heard = spot(FEED[2], NOW)
    assert call == 'N0CALL'
    assert heard == Reception('K1ABC', datetime(2026, 12, 22, 0, 9, tzinfo=timezone.utc), 40, 'CW', snr_db=24.0)


def test_a_spot_from_before_midnight_belongs_to_yesterday():
    _, heard = spot(FEED[4], NOW)
    assert heard.at == datetime(2026, 12, 21, 23, 59, tzinfo=timezone.utc) and heard.call == 'K3ABC-1'


@pytest.mark.parametrize('line', [FEED[0], FEED[1], FEED[5], FEED[6], '',
                                  FEED[2].replace('0009Z', '9999Z')])
def test_other_lines_are_not_spots(line):
    assert spot(line, NOW) is None


def test_the_feed_keeps_our_spots_and_notes_who_is_listening():
    logins = []
    feed = Feed('n0call', lambda call: logins.append(call) or iter(FEED), clock=lambda: 0.0, wall=lambda: NOW)
    assert [(r.call, r.band_m) for r in feed.receptions(until=60)] == [('K1ABC', 40), ('K2ABC', 20)]
    assert logins == ['N0CALL'] and feed.listening == {('CW', 40), ('RTTY', 20), ('CW', 80)}


def test_the_feed_is_not_read_for_ever():
    now = [0.0]

    def endless(call):
        while True:
            now[0] += 1
            yield 'noise'

    feed = Feed('N0CALL', endless, clock=lambda: now[0], wall=lambda: NOW)
    assert feed.receptions(until=10) == [] and now[0] < 12
    assert feed.receptions(until=now[0] + 2 * LINES_AT_MOST) == [] and now[0] < LINES_AT_MOST + 20


NODE = 'node.example', 7373


class Link:
    """A node that sends `said` piece by piece, then nothing, or closes on an empty piece."""

    def __init__(self, *said):
        self.said, self.got, self.closed = list(said), b'', False

    def __call__(self, address, timeout):
        assert address == NODE
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True

    def settimeout(self, seconds):
        pass

    def recv(self, size):
        if not self.said:
            raise TimeoutError
        return self.said.pop(0)

    def sendall(self, data):
        self.got += data


@pytest.fixture
def lines(monkeypatch):
    monkeypatch.setattr(rbn, '_last', None)
    return partial(connect, 'N0CALL', node=NODE, suffix=9)


KEPT = b'  set dx filter SKIMMER\r\n'


def test_a_login_asks_for_skimmer_spots_under_a_suffix_of_its_own(lines):
    link = Link(b'\xff\xfb\x01Call sign lookups are down.\r\nPlease enter ', b'your call: ', b'Hello\r\n' + KEPT,
                b'DX de K1', b'ABC-#: 7025.0\r\n')
    said = lines(dial=link)
    assert [next(said) for _ in range(3)] == ['', 'DX de K1ABC-#: 7025.0', '']
    asked = b'N0CALL-9\r\nSet DX Filter Skimmer\r\nSHOW DX FILTER\r\n'
    assert link.got == asked
    said.close()
    assert link.got == asked + b'BYE\r\n' and link.closed


def test_the_filter_is_taken_from_the_settings_the_node_lists(lines):
    listed = (b'N0CALL-9 de NODE 30-Dec 2305Z arc6>\r\nDX filter set to: Skimmer\r\nDX configuration options:\r\n'
              b'Count: 20\r\nFilter: set dx filter Skimmer\r\nMode: FILTER\r\nOutput: ON\r\n')
    said = lines(dial=Link(b'login: ', listed, FEED[2].encode() + b'\r\n'))
    assert next(said) == FEED[2]


def test_a_node_that_hangs_up_or_does_not_answer_is_an_error(lines, monkeypatch):
    def told(link, **kw):
        monkeypatch.setattr(rbn, '_last', None)
        return list(lines(dial=link, **kw))
    with pytest.raises(ConnectionError, match='N0CALL-9 is in use'):
        told(Link(b'call: ', b'N0CALL-9 is in use\r\n', b''))
    times = iter([0, 0, ANSWER_S + 1])
    with pytest.raises(TimeoutError, match='did not ask'):
        told(Link(), clock=lambda: next(times))
    times = iter([0, 0, 0, 0, 0, ANSWER_S + 1])
    with pytest.raises(TimeoutError, match='the filter for N0CALL-9: Enter your password'):
        told(Link(b'login: ', b'Enter your password:\r\n'), clock=lambda: next(times))
    assert told(Link(), stopped=lambda: True) == []


@pytest.mark.parametrize('said', [
    b'Unknown command: SET DX FILTER SKIMMER\r\n',
    b'Set DX Filter Skimmer\r\nInvalid callsign\r\n',
    b'  set dx filter SKIMMER AND BAND=20\r\n',
    b'Filter: set dx filter SKIMMER AND BAND=20\r\n',
    b'No DX filter is set.\r\n'])
def test_only_the_filter_the_node_reports_counts_as_an_answer(lines, said):
    now = iter(range(100))
    with pytest.raises(TimeoutError, match='did not confirm the filter'):
        list(lines(dial=Link(b'call: ', said), clock=lambda: next(now)))


def test_a_line_that_never_ends_is_an_error(lines):
    with pytest.raises(ConnectionError, match='without an end'):
        list(lines(dial=Link(b'call: ', KEPT, *[b'x' * 1000] * 9)))


def test_the_suffix_is_the_one_asked_for(lines):
    link = Link(b'call: ', KEPT)
    next(lines(dial=link, suffix=12))
    assert link.got.startswith(b'N0CALL-12\r\n')


def test_a_second_login_waits_a_minute_after_the_first(lines):
    now, slept = [100.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds
    first = Link(b'call: ', KEPT)
    said = lines(dial=first, clock=lambda: now[0], sleep=sleep)
    next(said)
    said.close()
    assert not slept
    next(lines(dial=Link(b'call: ', KEPT), clock=lambda: now[0], sleep=sleep))
    assert sum(slept) == RECONNECT_S
