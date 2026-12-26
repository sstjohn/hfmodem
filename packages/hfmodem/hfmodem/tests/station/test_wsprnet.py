# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WSPRnet's spot page, from a stand-in server."""
from datetime import datetime, timezone
from email.message import Message
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlsplit

import pytest

from hfmodem.station import wsprnet

BEGAN = datetime(2026, 12, 23, 1, 0, tzinfo=timezone.utc).timestamp()


def row(date='2026-12-23 01:00', call='K1ABC', mhz='7.040198', snr='-23', by='W7X', loc='DM43ab', mode='WSPR-2'):
    cells = date, call, mhz, snr, '0', 'FN42', '+23', '0.200', by, loc, '1761', '1094', mode, ''
    return '<tr id="oddrow">' + ''.join(f'<td align=left>&nbsp;{cell}&nbsp;</td>' for cell in cells) + '</tr>'


def page(*rows):
    heads = ''.join(f'<th align=center><b><a href="olddb?sort={c}">{c}</a></b></th>' for c in wsprnet.COLUMNS)
    return (f'<html><table><tr><td>Band: <select><option>All</option></select></td></tr></table><table>'
            f'<tr>{heads}</tr>{"".join(rows) or "</table>No posts found!"}</html>').encode()


def ask(*answers):
    """The reports, or the error, and what was asked and slept."""
    urls, slept, answers = [], [], list(answers)

    def fetch(url):
        urls.append(url)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    try:
        found = wsprnet.heard_us('K1ABC', BEGAN, BEGAN + 360, fetch=fetch, sleep=slept.append)
    except (OSError, ValueError) as error:
        found = error
    return found, urls, slept


def refused(code):
    return HTTPError(wsprnet.URL, code, 'no', Message(), None)


def test_one_question_names_only_the_callsign_and_covers_every_band():
    found, urls, slept = ask(page(row(date='2026-12-23 01:06', mhz='14.097100', by='DL1ECN-3', loc='JO32uo', snr='+1'),
                                  row()))
    assert [(r.call, r.band_m, r.grid, r.snr_db, r.mode) for r in found] == [
        ('W7X', 40, 'DM43ab', -23.0, 'WSPR'), ('DL1ECN-3', 20, 'JO32uo', 1.0, 'WSPR')]
    assert dict(parse_qsl(urlsplit(urls[0]).query)) == dict(
        mode='html', band='all', limit='500', findcall='K1ABC', sort='date')
    assert len(urls) == 1 and not slept


def test_only_this_soundings_reports_of_us_are_kept():
    found, *_ = ask(page(row(date='2026-12-23 00:58'), row(date='2026-12-23 01:08'), row(call='K1ABD'),
                         row(by='K1ABC'), row(mode='FST4W-300'), row(by='\x1b[2J'), row(by='G4AAA')))
    assert [r.call for r in found] == ['G4AAA']


def test_nobody_is_an_answer_and_a_strange_page_is_not():
    assert ask(page())[0] == []
    for strange in (b'<html>Down for maintenance</html>', page('<tr><td>x</td></tr>'), page(row(mhz='forty'))):
        found, urls, _ = ask(strange)
        assert isinstance(found, ValueError) and len(urls) == 1


@pytest.mark.parametrize('fault', [URLError('no route'), TimeoutError('slow'), refused(503), IncompleteRead(b'')])
def test_an_unreachable_site_is_tried_once_more_after_a_minute(fault):
    found, urls, slept = ask(fault, page(row()))
    assert len(found) == 1 and slept == [60]
    found, urls, slept = ask(fault, fault, page(row()))
    assert isinstance(found, OSError) and len(urls) == 2 and slept == [60]


@pytest.mark.parametrize('code', [403, 429])
def test_a_refusal_is_not_repeated(code):
    found, urls, slept = ask(refused(code))
    assert isinstance(found, HTTPError) and len(urls) == 1 and not slept


@pytest.mark.parametrize('snr', ['nan', 'inf', '-inf'])
def test_a_strength_that_is_no_number_is_left_out_of_its_report(snr):
    [report], *_ = ask(page(row(snr=snr)))
    assert report.call == 'W7X' and report.snr_db is None
