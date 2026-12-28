# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import time

import pytest

from hfmodem.ax25 import aprs_log


@pytest.fixture(autouse=True)
def kept(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))


def note(sender, info, mode='packet', ago=0, **more):
    return aprs_log.note(mode, sender, 'APRS', info, at=time.time() - ago, **more)


def test_reports_from_every_mode_make_one_list_the_newest_first():
    assert note('N1CALL', b'!4300.00N/08900.00W_090/006g010t020', path='N2DIG*', ago=60)
    assert note('N2CALL', b'!4400.00N/08900.00W-at home', mode='rpr', ago=30)
    assert note('N3CALL', b'!4500.00N/08900.00W-', mode='vara')
    three, two, one = aprs_log.stations(time.time() - 3600, (43.0, -90.0))
    assert [s['mode'] for s in (three, two, one)] == ['vara', 'rpr', 'packet']
    assert (one['call'], one['path'], one['miles'], one['bearing']) == ('N1CALL', 'N2DIG*', 51, 90)
    assert '20' in one['weather'] and 'at home' in two['text']


def test_a_station_that_moves_leaves_a_trail_and_one_that_stays_does_not():
    for minute in range(3):
        note('N1CAR', b'!43%02d.00N/08900.00W>' % minute, ago=60 - minute)
        note('N1HOME', b'!4300.00N/08900.00W-', ago=60 - minute)
    trails = {s['call']: len(s['trail']) for s in aprs_log.stations(0)}
    assert trails == {'N1CAR': 3, 'N1HOME': 1}


def test_an_imprecise_position_keeps_its_area_and_no_station_is_placed_without_one():
    note('N1CALL', b'!430 .  N/0890 .  W-')
    note('N2CALL', b'>on the air')
    [only] = aprs_log.stations(0)
    assert only['call'] == 'N1CALL' and min(only['box']) > 0.1


def test_what_the_air_sends_is_bounded_and_a_damaged_line_is_passed_over(monkeypatch):
    note('N1CALL', b'!4300.00N/08900.00W-' + b'<script>' * 200)
    with aprs_log.file().open('a') as out:
        out.write('{"at": 1\n[]\n{"at": "x"}\n')
    [one] = aprs_log.stations(0)
    assert len(one['text']) <= aprs_log.TEXT
    monkeypatch.setattr(aprs_log, 'STATIONS', 3)
    for n in range(6):
        note(f'N{n}ABC', b'!4300.00N/08900.00W-')
    assert len(aprs_log.stations(0)) == 3


def test_the_file_is_put_aside_when_full_and_other_packets_are_not_kept(monkeypatch):
    monkeypatch.setattr(aprs_log, 'MOST_BYTES', 300)
    for n in range(12):
        note(f'N{n}ABC', b'!4300.00N/08900.00W-')
    kept = sorted(p.name for p in aprs_log.file().parent.iterdir())
    assert kept == ['aprs-heard.1.jsonl', 'aprs-heard.jsonl']
    assert not aprs_log.note('packet', 'N1CALL', 'CQ', b'hello all')
