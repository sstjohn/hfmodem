# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Who reported a run, from an answer in ohfd.org's form with made-up callsigns."""
from http.client import IncompleteRead
from io import BytesIO
import json
from pathlib import Path

import pytest

from hfmodem.station import ohfd_tally
from hfmodem.station.ohfd_tally import Sent, lines

ANSWER = (Path(__file__).parents[1] / 'harrier/fixtures/ohfd_org_spots.json').read_bytes()
RUN = [Sent(1798390000 + 137 * n, 14087560, 'ohfd30', 'K1ABC', dbm) for n, dbm in enumerate((20, 30, 40) * 2)]


@pytest.fixture
def asked(monkeypatch):
    urls = []

    def urlopen(request, timeout):
        urls.append(request.full_url)
        return BytesIO(ANSWER)
    monkeypatch.setattr(ohfd_tally, 'urlopen', urlopen)
    return urls


def test_the_table_has_a_row_for_each_receiver_and_a_column_for_each_power(asked):
    assert lines(RUN) == [
        'ohfd.org: who reported 6 transmissions. At each power, the average SNR in dB and how many were reported',
        '  receiver          miles   100 mW      1 W     10 W  best mi/W',
        '  G4AAA     IO91wm  3,250      0/2  -26 1/2  -20 2/2      3,250',
        '  W9XYZ     EN61bw    840  -24 1/2  -19 2/2   -9 2/2      8,401',
        '  W1AW/4    FM18lv         -12 1/2      0/2      0/2']
    assert asked == ['https://ohfd.org/api/v1/spots?band=20m&limit=500']


def test_a_run_nobody_reported_says_so(asked):
    assert lines([Sent(1798300000, 14087560, 'ohfd30', 'K1ABC', 20)]) == ['ohfd.org: nobody reported 1 transmission']
    assert lines([]) == []


def test_transmissions_from_before_the_oldest_report_given_are_not_counted(monkeypatch):
    spots = [spot for spot in json.loads(ANSWER)['spots'] if spot['ts'] >= RUN[3].ended]
    monkeypatch.setattr(ohfd_tally, 'MOST', len(spots))
    said = lines(RUN, get=lambda band: spots)
    assert 'reported 2 transmissions' in said[0] and said[-1].startswith('  4 earlier ones are left out')


@pytest.mark.parametrize('error', [OSError('no route'), IncompleteRead(b''), ValueError('not JSON'), KeyboardInterrupt()])
def test_no_answer_is_one_line(error):
    def get(band):
        raise error
    [said] = lines(RUN, get=get)
    assert 'ohfd.org' in said


@pytest.mark.parametrize('answer', [b'<html>', b'[]', b'{"ok":false}'])
def test_an_answer_of_another_form_is_one_line(monkeypatch, answer):
    monkeypatch.setattr(ohfd_tally, 'urlopen', lambda request, timeout: BytesIO(answer))
    [said] = lines(RUN)
    assert 'did not say who heard' in said


def test_a_report_with_parts_missing_is_passed_over():
    spots = [{}, dict(ts='x'), *({**spot, 'snr_db': None} for spot in json.loads(ANSWER)['spots'])]
    assert lines(RUN, get=lambda band: [spot for spot in spots if type(spot.get('ts')) is int])[0].startswith(
        'ohfd.org: nobody')
