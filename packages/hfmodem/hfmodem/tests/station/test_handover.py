# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A session in another process gets the radio whatever the station console is doing."""
import os
import socket
import subprocess
import sys
import threading

import pytest

from hfmodem.core import claim
from hfmodem.station import client, handover
from hfmodem.station.service import BindConflict, Service
from hfmodem.station.qsolog import SessionRecords
from hfmodem.station.sessions import Registry
from hfhost.waits import sleep_until
from .test_process import fake_claim as fake_claim, station as station
from .test_service import running

import time

process_started = claim.process_started


def station_file(tmp_path, port, name='session.toml'):
    path = tmp_path / name
    path.write_text(f'[station]\nport = {port}\n')
    return path


@pytest.fixture
def taker():
    """A session's process: it lives until the test ends it."""
    child = subprocess.Popen([sys.executable, '-c', 'input()'], stdin=subprocess.PIPE)
    yield child
    child.kill()
    child.wait()


def loan(child):
    return {'pid': child.pid, 'started': 'fake-start'}


def takes_the_radio():
    held = claim.acquire('console', 'chat')
    claim.release(held)


def test_an_observing_console_is_no_obstacle_under_the_same_or_another_station_file(station, tmp_path):
    with running(station) as service:
        station.service = service
        for path in (station_file(tmp_path, service.port, 'station.toml'), station_file(tmp_path, service.port)):
            handover.hand_over(path)
            takes_the_radio()
        assert station.state == 'observing' and not station.calls


def test_a_port_that_never_answers_is_no_obstacle(fake_claim, tmp_path):
    with socket.create_server(('127.0.0.1', 0)) as silent:
        path = station_file(tmp_path, silent.getsockname()[1])
        started = time.monotonic()
        assert handover.hand_over(path) is None
        assert time.monotonic() - started < 20
        takes_the_radio()


@pytest.mark.parametrize('receive', [False, True])
@pytest.mark.parametrize('name', ['station.toml', 'session.toml'])
def test_a_console_with_the_radio_lends_it_and_takes_it_back(station, tmp_path, monkeypatch, taker, receive, name):
    with running(station) as service:
        path = station_file(tmp_path, service.port, name)
        monkeypatch.setattr(handover, '_process', lambda pid: loan(taker))
        station.own(receive=receive)
        assert handover.hand_over(path).state()['service']['lent']
        assert station.state == 'observing'
        station.take_back()
        assert station.state == 'observing', 'took the radio from a session still running'
        held = claim.acquire('console', 'chat')
        taker.kill()
        taker.wait()
        station.take_back()
        assert station.state == 'observing', 'took the radio from the session after that one'
        claim.release(held)
        station.calls.clear()
        station.take_back()
        assert station.state == ('owning-receive' if receive else 'owning')
        assert ('rig', False) in station.calls and 'measure' not in station.calls
        assert not station.snapshot()['service']['lent']


def test_a_release_for_good_and_a_stop_end_the_loan(station, tmp_path, monkeypatch, taker):
    with running(station) as service:
        path = station_file(tmp_path, service.port, 'station.toml')
        monkeypatch.setattr(handover, '_process', lambda pid: loan(taker))
        for ends in (lambda: handover.hand_over(path, resume=False),
                     lambda: client.Client(path).command('stop', wait=True)):
            station.own(receive=True)
            handover.hand_over(path)
            assert station.snapshot()['service']['lent']
            ends()
            assert not station.snapshot()['service']['lent']


def then(monkeypatch, thing, name, act):
    """`act` runs once, inside the call and after it has done its work."""
    real, acted = getattr(thing, name), []

    def call(*args, **kwargs):
        answer = real(*args, **kwargs)
        if not acted:
            acted.append(True)
            act()
        return answer
    monkeypatch.setattr(thing, name, call)


@pytest.mark.parametrize('step', ['lending', 'looking', 'opening', 'building'])
def test_a_stop_during_a_handover_keeps_the_console_off_the_radio(station, tmp_path, monkeypatch, taker, step):
    with running(station) as service:
        path = station_file(tmp_path, service.port, 'station.toml')
        monkeypatch.setattr(handover, '_process', lambda pid: loan(taker))
        station.own()
        thing, name = {'lending': (station, '_teardown'), 'looking': (claim, 'current_holder'),
                       'opening': (station, 'open_audio'), 'building': (station, 'build_lanes')}[step]

        def stop_then():
            then(monkeypatch, thing, name, lambda: client.Client(path).command('stop', wait=True))
        if step == 'lending':
            stop_then()
            with pytest.raises(client.CommandFailed) as refused:
                handover.hand_over(path)
            assert 'STOP came while the radio was being handed over' in refused.value.result['detail']
        else:
            handover.hand_over(path)
        assert station.snapshot()['service']['lent'] == (step != 'lending')
        taker.kill()
        taker.wait()
        service._radio_at = float('inf')  # its own look at the holder is not the one under test
        time.sleep(.3)
        if step != 'lending':
            stop_then()
        station.take_back()
        station.take_back()
        assert station.state == 'observing' and claim.current_holder() is None
        assert not station.snapshot()['service']['lent'] and not station.sessions.warnings
        station.own()
        assert station.state != 'observing', 'the operator could not turn it on again'


@pytest.mark.parametrize('kind', ['own', 'release'])
def test_a_stop_reaches_a_command_still_waiting_its_turn(station, tmp_path, monkeypatch, taker, kind):
    with running(station) as service:
        if kind == 'release':
            station.own()
        busy, go = threading.Event(), threading.Event()
        monkeypatch.setattr(service, '_watch_radio', lambda: (busy.set(), go.wait(20)))
        assert busy.wait(20)
        service.submit({'id': 'a', 'client': 'test', 'kind': kind,
                        'args': {'resume_after': loan(taker)} if kind == 'release' else {}})
        service.submit({'id': 'b', 'client': 'test', 'kind': 'stop'})
        go.set()
        assert sleep_until(lambda: any(e['type'] == 'command' and e['data']['id'] == 'a'
                                       and e['data']['state'] in ('done', 'failed')
                                       for e in service.events.after(0)), time.monotonic() + 20)
        assert station.state == ('observing' if kind == 'own' else 'owning')
        assert not station.snapshot()['service']['lent']


def test_a_session_of_the_consoles_own_is_ended_only_with_consent(station, tmp_path):
    with running(station) as service:
        path = station_file(tmp_path, service.port, 'station.toml')
        station.own(receive=True)
        station.sessions.start(kind='chat', lane='vara', attended=True, directory='x', client='browser')
        with pytest.raises(RuntimeError, match='declined'):
            handover.hand_over(path, confirm=lambda snapshot: False)
        assert station.state == 'owning-receive'
        handover.hand_over(path, confirm=lambda snapshot: True)
        assert station.state == 'observing'


def test_a_console_part_way_through_taking_the_radio_is_waited_for(station, tmp_path, monkeypatch):
    opening, go = threading.Event(), threading.Event()
    open_audio = station.open_audio

    def slow():
        opening.set()
        go.wait(20)
        open_audio()

    monkeypatch.setattr(station, 'open_audio', slow)
    with running(station) as service:
        path = station_file(tmp_path, service.port, 'station.toml')
        own = threading.Thread(target=station.own, kwargs={'receive': True})
        own.start()
        assert opening.wait(20)
        assert station.state == 'observing'
        threading.Timer(.3, go.set).start()
        handover.hand_over(path)
        own.join(20)
        takes_the_radio()


def test_the_page_is_told_who_has_the_radio_and_when_a_session_ends(station, tmp_path):
    with running(station) as service:
        held = claim.acquire('console', 'chat')
        assert sleep_until(lambda: station.snapshot()['radio'], time.monotonic() + 20)
        radio = station.snapshot()['radio']
        assert radio == {'pid': os.getpid(), 'kind': 'console', 'operation': 'chat', 'here': True}
        claim.release(held)
        assert sleep_until(lambda: any(e['type'] == 'logbook' for e in service.events.after(0)),
                           time.monotonic() + 20)
        assert station.snapshot()['radio'] is None


def test_a_dead_sessions_claim_line_names_nobody(fake_claim, monkeypatch):
    held = claim.acquire('console', 'chat')
    assert claim.current_holder().operation == 'chat'
    monkeypatch.setattr(claim, '_exited', lambda pid: True)
    assert claim.current_holder() is None
    claim.release(held)


def test_a_starting_console_leaves_a_running_sessions_record_alone(fake_claim, tmp_path, monkeypatch):
    records = SessionRecords(tmp_path / 'sessions')
    elsewhere = Registry(records=records)
    elsewhere.provenance = dict(holder_pid=4242, station_url='http://fake', incarnation='other')
    elsewhere.admit()
    session = elsewhere.start(kind='mail', lane='pactor', attended=True, directory='x', client='pat')
    monkeypatch.setattr(claim, 'current_holder',
                        lambda known=None: claim.Holder(4242, 'fake-start', 1, 'station', 'own'))
    Registry(records=records).recover()
    assert [r['state'] for r in records.read()] == ['starting']
    monkeypatch.setattr(claim, 'current_holder', lambda known=None: None)
    Registry(records=records).recover()
    assert [(r['id'], r['outcome']) for r in records.read()] == [(session.id, 'interrupted')]


def test_a_second_console_is_told_what_is_running(station):
    with running(station) as service:
        with pytest.raises(BindConflict, match='already running.*observing.*console own'):
            Service(station.station_file, port=service.port).bind()


def test_a_launcher_borrows_the_radio_until_it_ends(station, tmp_path, monkeypatch):
    monkeypatch.setattr(claim, 'process_started', process_started)
    with running(station) as service:
        path = tmp_path / 'station.toml'
        path.write_text(f'''schema = 1
[station]
port = {service.port}
mycall = "N0TST"
transmit = false
control = "local"
regulatory = "unregulated"
because = "fake devices"
[rig]
cat = "none"
''')
        station.own(receive=True)
        command = """import os, sys
from hfmodem.core import claim
from hfmodem.station import handover
assert handover.main([str(os.getpid()), sys.argv[1]]) == 0
held = claim.acquire('shell', 'launch', devices=claim.Devices(cat='none', capture='hw:99,0', playback='hw:99,0'))
print('HELD', os.getpid(), flush=True)
input()
claim.release(held)
"""
        arm = subprocess.Popen([sys.executable, '-c', command, str(path)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            seen = []
            for line in arm.stdout:
                seen.append(line)
                if line.startswith('HELD'):
                    break
            assert seen and seen[-1] == f'HELD {arm.pid}\n', ''.join(seen)
            assert station.state == 'observing' and station.snapshot()['service']['lent']
            assert claim.current_holder().kind == 'shell'
            station.take_back()
            assert station.state == 'observing'
        finally:
            output, _ = arm.communicate('\n', timeout=60)
        assert arm.returncode == 0, output
        station.take_back()
        assert station.state == 'owning-receive'


def test_a_launcher_with_no_terminal_never_ends_the_consoles_own_session(station, tmp_path, monkeypatch, capsys):
    with running(station) as service:
        path = station_file(tmp_path, service.port, 'station.toml')
        station.own(receive=True)
        station.sessions.start(kind='chat', lane='vara', attended=True, directory='x', client='browser')
        monkeypatch.setattr(sys, 'stdin', open(os.devnull))
        assert handover.main([str(os.getpid()), str(path)]) == 1
        assert 'CLAIM REFUSED the station console has the radio' in capsys.readouterr().err
        assert station.state == 'owning-receive'


def test_a_launcher_asks_no_console_when_none_has_the_radio(fake_claim, tmp_path, monkeypatch):
    monkeypatch.setattr(client.Client, 'state', lambda *a, **kw: pytest.fail('asked'))
    handover.borrow(tmp_path / 'missing.toml')
    held = claim.acquire('shell', 'launch')
    handover.borrow(tmp_path / 'missing.toml')
    claim.release(held)
