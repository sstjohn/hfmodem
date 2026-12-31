# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from hfmodem.mailroom.address import parse
from hfmodem.mailroom.room import Room
from hfmodem.mailroom.signin import Authority, add, hotp, homes


def test_hotp_matches_rfc4226():
    assert [hotp(b'12345678901234567890', n) for n in range(10)] == [
        '755224', '287082', '359152', '969429', '338314', '254676', '287922', '162583', '399871', '520489']


def test_replay_between_two_entrances_and_daily_budget(tmp_path):
    path = tmp_path / 'room.db'
    now = [100000]
    with closing(Room.open(path)) as room:
        key = base64.b32decode(add(room, parse('bbs:K1ABC')))

    def login(code):
        with closing(Room.open(path, clock=lambda: now[0])) as room:
            return Authority('K1ABC').login(room, code)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(login, [hotp(key, 0)] * 2)) == ['Signed in.', 'Wrong code.']
    for _ in range(9):
        assert login('invalid') == 'Wrong code.'
    assert login(hotp(key, 1)) == 'Try again in 60 min.'
    now[0] += 3600
    assert login(hotp(key, 1)) == 'Signed in.'


def test_a_code_after_lost_ones_works_and_spends_them(tmp_path):
    with closing(Room.open(tmp_path / 'room.db')) as room:
        key = base64.b32decode(add(room, parse('bbs:K1ABC')))
        def login(n):
            return Authority('K1ABC').login(room, hotp(key, n))
        assert login(9) == 'Signed in.'
        for spent in (0, 8, 9):
            assert login(spent) == 'Wrong code.'
        assert login(20) == 'Wrong code.'
        assert login(19) == 'Signed in.'


def test_manage_codes(tmp_path, monkeypatch, capsys):
    from consolelib.mail import common
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('HFMODEM_STATION', str(tmp_path / 'station.toml'))
    monkeypatch.setenv('HOME', str(tmp_path))
    for address in ('bbs:K1ABC', 'rp:club.example/K1ABC'):
        assert common(['box', 'add', address]) == 0
        key = capsys.readouterr().out.splitlines()[-1]
        assert len(base64.b32decode(key)) == 20
        with pytest.raises(ValueError, match='already exists'):
            common(['box', 'add', address])
        assert common(['box', 'list']) == 0
        assert capsys.readouterr().out.strip() == address
        assert common(['box', 'remove', address]) == 0
        with closing(Room.open()) as room:
            assert not homes(room)
    with pytest.raises(ValueError):
        common(['box', 'add', 'K1ABC'])
