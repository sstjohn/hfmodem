# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who heard a station's WSPR, from an answer in wspr.live's form with made-up callsigns."""
from http.client import IncompleteRead
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from hfmodem.station import wsprlive

ROWS = [[1798390080, 7, 7040150, -21, 37, 'G4AAA', 'IO91wm', 5230],
        [1798390080, 7, 7040152, -4, 37, 'W9XYZ', 'EN61bw', 1352],
        [1798389600, 14, 14097110, -27, 22, 'VK2AAA', 'QF56od', 15980]]


def answering(rows, asked=None):
    def fetch(url):
        if asked is not None:
            asked.append(url)
        return json.dumps(dict(data=rows)).encode()
    return fetch


def test_the_question_is_bounded_and_names_only_the_callsign_asked_about():
    asked = []
    wsprlive.heard('K1ABC', 24, 40, fetch=answering([], asked))
    [url] = asked
    assert url.startswith('https://db1.wspr.live/?')
    query = parse_qs(urlsplit(url).query)
    assert list(query) == ['query']
    [sql] = query['query']
    assert "tx_sign = 'K1ABC'" in sql and 'INTERVAL 24 HOUR' in sql and 'band IN (7)' in sql and 'LIMIT 5000' in sql


@pytest.mark.parametrize('call', ["K1ABC' OR 1=1", 'HELLO', ''])
def test_only_a_callsign_is_asked_about(call):
    with pytest.raises(ValueError, match='not a callsign'):
        wsprlive.heard(call, 24, fetch=lambda url: pytest.fail('asked'))


def test_the_table_lists_the_newest_and_sums_up_every_band():
    assert wsprlive.table(wsprlive.heard('K1ABC', 24, fetch=answering(ROWS)), 2) == [
        '               UTC  band       MHz  SNR  power  listener  locator  miles',
        '  2026-12-27 16:48  40 m  7.040150  -21    5 W  G4AAA     IO91wm   3,250',
        '  2026-12-27 16:48  40 m  7.040152   -4    5 W  W9XYZ     EN61bw     840',
        '',
        '  band  reports  listeners  farthest             best SNR',
        '  40 m        2          2  G4AAA, 3,250 miles   -4 dB, W9XYZ',
        '  20 m        1          1  VK2AAA, 9,930 miles  -27 dB, VK2AAA']


@pytest.mark.parametrize('answer', [b'<html>', b'[]', b'{"data": [[1]]}', b'{"data": [[1798390080, 99, 1, 1, 1, "", "", 1]]}'])
def test_an_answer_of_another_form_is_refused(answer):
    with pytest.raises(ValueError, match='not understood'):
        wsprlive.heard('K1ABC', 24, fetch=lambda url: answer)


def test_an_answer_cut_short_is_no_answer():
    def fetch(url):
        raise IncompleteRead(b'')
    with pytest.raises(OSError, match='cut short'):
        wsprlive.heard('K1ABC', 24, fetch=fetch)
