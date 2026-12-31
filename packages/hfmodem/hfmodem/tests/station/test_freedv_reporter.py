# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time

import pytest

from hfmodem.core import software
from hfmodem.station import freedv_reporter as fd


def station(sid, call, hz, mode='RADEV2', tx=False):
    return [['new_connection', dict(sid=sid, callsign=call, grid_square='FN31', version='radio 2', rx_only=False)],
            ['freq_change', dict(sid=sid, freq=hz, sideband='USB')],
            ['tx_report', dict(sid=sid, mode=mode, transmitting=tx, last_tx=None)],
            ['message_update', dict(sid=sid, message='hello')]]


def test_roster_and_reports_are_separate():
    client = fd.Reporter()
    roster = client.roster
    now = datetime.now(timezone.utc)
    client._events(['bulk_update', [
        [], None, ['new_connection'], ['freq_change', {'sid': []}],
        *station('a', 'K0QXZ', 7177000), *station('b', 'K0QXY', 14236000),
        *station('c', 'K0QXW', 14236000, tx=True), *station('d', 'K0QXV', 0, None),
        ['rx_report', dict(sid='a', callsign='K0QXY', receiver_callsign='K0QXZ', snr=0,
                           last_update=now.isoformat(), mode='RADEV2')],
        ['rx_report', dict(sid='a', callsign='K0QXY', receiver_callsign='K0QXZ', snr=None)],
    ]], None)
    rows, others = roster.peers()
    assert [p.callsign for p in rows] == ['K0QXW', 'K0QXY', 'K0QXZ']
    assert others == 1 and roster.peers(show_all=True)[0][-1].freq == 0
    assert roster.peers(20)[0] == rows[:2]
    assert roster.recent(now) == [fd.Reception('K0QXZ', 'K0QXY', 0, 'RADEV2', now)]
    assert not roster.recent(now + timedelta(minutes=16))
    roster.update('remove_connection', dict(sid='b'))
    roster.update('tx_report', dict(sid='a', mode='RADEV2', last_tx=(now - timedelta(minutes=8)).isoformat()))
    roster.update('message_update', dict(sid='a', message='\033[31mCQ\033[0m\x9b2J\r\n\u202e\033]52;c;t\a界' * 80))
    peer = roster.peers(40)[0][0]
    assert peer.message.startswith('CQ界CQ界') and peer.message.isprintable()
    assert fd.clipped('a界b', 2) == 'a'
    assert len(peer.line('DM45', now, 60)) <= 60
    assert '8m ago' in peer.line('DM45', now, 60)
    assert peer.details('DM45', now)['miles'] > 0
    assert len(roster.peers()[0]) == 2


@pytest.fixture
def server(monkeypatch):
    incoming, received = queue.Queue(), queue.Queue()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def handle(self):
            try:
                super().handle()
            except ConnectionError:
                pass

        def log_message(self, *args):
            pass

        def reply(self, text):
            body = text.encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == fd.PATH:
                self.reply('0{"sid":"fake","pingInterval":25000,"pingTimeout":20000}')
            else:
                assert self.path == fd.PATH + '&sid=fake'
                self.reply(incoming.get(timeout=8))

        def do_POST(self):
            assert self.path == fd.PATH + '&sid=fake'
            for packet in self.rfile.read(int(self.headers['Content-Length'])).decode().split('\x1e'):
                received.put(packet)
                if packet == '1':
                    incoming.put('1')
            self.reply('ok')

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as http:
        thread = threading.Thread(target=http.serve_forever, args=(.02,), daemon=True)
        thread.start()
        monkeypatch.setattr(fd, 'HTTPSConnection', lambda host, timeout: HTTPConnection(*http.server_address, timeout=timeout))
        yield incoming.put, lambda: received.get(timeout=4)
        incoming.put('1')
        http.shutdown()
        thread.join()


def test_viewer_and_quick_close(server):
    send, take = server
    client = fd.Reporter().start()
    try:
        assert json.loads(take()[2:]) == dict(role='view', protocol_version=2)
        send('40\x1e42bad\x1e42["bulk_update",[]]\x1e42["connection_successful"]\x1e2')
        assert client.ready.wait(2)
        client.tuned(7177000)
        client.transmit(True)
        client.heard('K0QXY', 1)
        assert take() == '3'
    finally:
        began = time.monotonic()
        client.close()
        assert time.monotonic() - began < .5
    assert take() == '41'


def test_publish_and_reconnect(server):
    send, take = server
    client = fd.Reporter(call='K0QXZ', grid='DM45', dial=7177000, message='listening').start()
    try:
        for dial, tx in [(7177000, False), (14236000, True)]:
            auth = take()
            assert auth.startswith('40')
            assert json.loads(auth[2:]) == dict(role='report', protocol_version=2, callsign='K0QXZ',
                grid_square='DM45', version=f'hfmodem {software.VERSION}', rx_only=False, os=fd.platform.system())
            send('40\x1e2')
            assert take() == '3'
            send('42["connection_successful"]')
            assert [json.loads(take()[2:]) for _ in range(3)] == [
                ['freq_change', dict(freq=dial, sideband='USB')],
                ['tx_report', dict(mode='RADEV2', transmitting=tx)],
                ['message_update', dict(message='listening')]]
            if not tx:
                client.tuned(14236000)
                client.transmit(True)
                assert json.loads(take()[2:])[1]['freq'] == 14236000
                assert json.loads(take()[2:])[1]['transmitting']
                send('1')
        client.transmit(False)
        client.heard('K0QXZ', 4)
        client.heard('', -1)
        client.heard('K0QXY', -1.8)
        assert json.loads(take()[2:]) == ['tx_report', dict(mode='RADEV2', transmitting=False)]
        assert json.loads(take()[2:]) == ['rx_report', dict(mode='RADEV2', callsign='K0QXY', snr=-2)]
    finally:
        client.close()


def test_offline_backoff_is_bounded_and_no_receipts_are_queued(monkeypatch):
    client = fd.Reporter(call='K0QXZ', grid='DM45', dial=7177000)
    delays = []

    def offline():
        client.heard('K0QXY', -1)
        raise ConnectionError

    def pause(delay):
        delays.append(delay)
        if len(delays) == 8:
            client._stop.set()

    monkeypatch.setattr(client, '_poll', offline)
    monkeypatch.setattr(client._stop, 'wait', pause)
    client._run()
    assert delays == [1, 2, 4, 8, 16, 32, 60, 60]
    assert set(client._state) == {'freq_change', 'tx_report', 'message_update'}


def test_reporting_defaults_and_missing_station_fields():
    from hfmodem.core.config import ConfigError, FreeDVReporter
    assert FreeDVReporter() == FreeDVReporter(report=False, message='')
    with pytest.raises(ConfigError):
        FreeDVReporter(report='false')
    with pytest.raises(ConfigError):
        FreeDVReporter(message='hello\nworld')
    for missing in ('call', 'grid', 'dial'):
        args = dict(call='K0QXZ', grid='DM45', dial=7177000, message='hello')
        del args[missing]
        assert fd.Reporter(**args).auth == dict(role='view', protocol_version=2)


def test_hamdv_sign_on_ping_roster_and_reports(monkeypatch):
    from types import SimpleNamespace
    client = fd.HamDV(call='K1ABC', grid='FN31ab12', dial=14236000, message='listening', rx_only=True)
    sent = []
    now = 10.
    monkeypatch.setattr(fd, 'time', SimpleNamespace(monotonic=lambda: now))

    def messages():
        nonlocal now
        yield b'0{"sid":"test","pingInterval":25000}'
        yield b'40{"sid":"test"}'
        yield b'42["connection_successful"]'
        yield b'2'
        for name, data in station('1', 'K0QXZ', 14236000, 'NORAV2') + station('2', 'K0QXY', 7177000):
            yield fd._event(name, **data).encode()
        client.heard('', -1.5)
        client.heard('', -1.)
        client.heard('W9SSJ', -.5)
        client.heard('W9SSJ', 0.)
        now += 1
        client.heard('W9SSJ', 2.)
        client.transmit(True)
        client.heard('K0QXY', 2.)
        client.transmit(False)
        now += 1.9
        client.heard('K0QXY', 3.)
        now += .2
        client.heard('K0QXY', 4.)
        yield b'40'

    client._exchange(SimpleNamespace(messages=messages, send=sent.append, _buf=b'ready'))
    assert sent[0].startswith('40') and json.loads(sent[0][2:]) == dict(
        role='report_wo', callsign='K1ABC', grid_square='FN31ab', protocol_version=2,
        version=f'hfmodem {software.VERSION}', os=fd.platform.system(), rx_only=True)
    assert sent[4] == '3'
    assert [json.loads(packet[2:]) for packet in sent[1:] if packet != '3'] == [
        ['freq_change', dict(freq=14236000, sideband='USB')],
        ['tx_report', dict(mode='NORAV2', transmitting=False)],
        ['message_update', dict(message='listening')],
        ['rx_report', dict(callsign='', mode='NORAV2', snr=-1.5)],
        ['rx_report', dict(callsign='W9SSJ', mode='NORAV2', snr=-.5)],
        ['rx_report', dict(callsign='W9SSJ', mode='NORAV2', snr=2.)],
        ['tx_report', dict(mode='NORAV2', transmitting=True)],
        ['tx_report', dict(mode='NORAV2', transmitting=False)],
        ['rx_report', dict(callsign='K0QXY', mode='NORAV2', snr=4.)]]
    rows, others = client.roster.peers()
    assert [p.callsign for p in rows] == ['K0QXZ'] and others == 1


def test_hamdv_is_independent_and_public_messages_are_bounded():
    from hfmodem.core.config import ConfigError, HamDV
    assert not HamDV().report
    for settings in [dict(report=1), dict(message='a\nb'), dict(message='x' * 101)]:
        with pytest.raises(ConfigError, match='hamdv'):
            HamDV(**settings)
    assert HamDV(message='x' * 100).message == 'x' * 100


def test_hamdv_list_names_stations_and_who_heard_us():
    now = datetime.now(timezone.utc)
    ms = int(now.timestamp() * 1000)
    one = dict(id=7, call='K0QXZ', grid='EN34', ver='tester', rxo=False, freq=7177000, sb='USB', mode='NORAV2',
               tx=True, msg='hello\x1b[2J', lastTx=ms - 120_000)
    over = dict(call='K1ABC', mode='NORAV2', start=ms - 60_000, end=ms - 30_000, heard=dict(K0QXZ=dict(grid='EN34', snr=5)))
    roster = fd.HamDV()._listed(dict(
        stations=[one, one | dict(id=8, call='K0QXY', mode='RADEV2', tx=False, lastTx=None)],
        overs=[over, over | dict(mode='RADEV2', end=None, heard=dict(K0QXY=dict(grid='', snr=1)))]))
    [peer], others = roster.peers()
    assert (peer.sid, peer.callsign, peer.freq, peer.transmitting, peer.message) == ('7', 'K0QXZ', 7177000, True, 'hello')
    assert others == 1 and peer.details('FN31', now)['minutes_ago'] == 2
    assert [(r.receiver, r.callsign, r.snr, r.freq) for r in roster.recent(now)] == [('K0QXZ', 'K1ABC', 5, 7177000)]
