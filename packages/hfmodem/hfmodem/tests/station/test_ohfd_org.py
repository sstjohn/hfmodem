# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ohfd.org's two addresses, from a stand-in server."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from hfmodem import __version__
from hfmodem.core import config
from hfmodem.core.rig import RigError
from hfmodem.harrier.ohfd_message import pack, unpack
from hfmodem.harrier.slot import OHFD, Heard
from hfmodem.harrier.station_runtime import ohfd_spot
from hfmodem.station import ohfd_org

DIALS = OHFD[0].dials
OURS = ohfd_org.Station('W9SSJ', 'EN61')


@pytest.fixture
def site(monkeypatch):
    """`answers` are the site's replies in turn, the last one for good: an object, or a status and one."""
    posted, answers = [], [dict(ok=True)]

    class Page(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            posted.append((self.path, body, dict(self.headers)))
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
            status, answer = answer if type(answer) is tuple else (200, answer)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Page)
    threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True).start()
    monkeypatch.setattr(ohfd_org, 'URL', f'http://127.0.0.1:{server.server_port}/api/v1/')
    yield SimpleNamespace(posted=posted, answers=answers,
                          beats=lambda: [body for path, body, _ in posted if path == '/api/v1/heartbeat'],
                          spots=lambda: [body for path, body, _ in posted if path == '/api/v1/spot'])
    server.shutdown()
    server.server_close()


class Bench:
    """A reporter whose clock and turns are the test's."""

    def __init__(self, station=OURS):
        self.now, self.said = 1000.0, []
        self.reporter = ohfd_org.Reporter(station, DIALS, say=self.said.append, start=False,
                                          steady=lambda: self.now, wall=lambda: 1.8e9 + self.now)

    def listen(self, seconds, dial=14085000, every=10, **how):
        for _ in range(0, seconds, every):
            self.now += every
            self.reporter.listening(lambda: dial, **how)
            self.turn()

    def turn(self):
        while self.reporter.turn():
            pass

    def hears(self, text='K1ABC FN42AB 23dBm', **changes):
        return self.reporter.offer(ohfd_spot(replace(heard(text, slot=1.8e9 + self.now - 28), **changes)))


def heard(text, *, slot=1.8e9, **changes):
    bits = pack(text) if isinstance(text, str) else text
    message = unpack(bits, display=True)
    return replace(Heard('ohfd30', slot, message.text, bits, message.call, message.to, message.grid, -21.34, 2581.2, None,
                         power_dbm=message.power_dbm, dial_hz=14085000), **changes)


def test_a_listener_is_listed_with_its_band_dial_and_our_name_and_version(site):
    bench = Bench(ohfd_org.Station('W9SSJ', 'EN61ab', antenna='EFHW', rig='FTDX10', url='https://example.org/'))
    bench.listen(20)
    assert not site.posted
    bench.listen(30)
    [(path, body, headers)] = site.posted
    assert path == '/api/v1/heartbeat' and headers['Content-Type'] == 'application/json'
    assert body == dict(callsign='W9SSJ', grid='EN61ab', bands=['20m'], dials_hz=[14085000],
                        software=f'hfmodem {__version__}', rig='FTDX10', antenna='EFHW', web_url='https://example.org/')
    assert headers['User-Agent'] == f'hfmodem {__version__}'


def test_a_listing_is_renewed_every_ten_minutes_and_sooner_on_another_band(site):
    bench = Bench()
    bench.listen(60)
    bench.listen(200, dial=7044000)
    assert [beat['bands'] for beat in site.beats()] == [['20m']]
    bench.listen(60, dial=7044000)
    assert [beat['bands'] for beat in site.beats()] == [['20m'], ['40m']]
    bench.listen(560, dial=7044000)
    assert len(site.beats()) == 2
    bench.listen(60, dial=7044000)
    assert len(site.beats()) == 3


@pytest.mark.parametrize('dial', [None, 14074000, 7038600, 14085300, 27085000])
def test_a_radio_that_is_elsewhere_is_not_listed(site, dial):
    Bench().listen(900, dial=dial)
    assert not site.posted


def test_a_dial_that_cannot_be_read_is_not_listed(site):
    def dial():
        raise RigError('no answer')
    bench = Bench()
    for _ in range(20):
        bench.now += 10
        bench.reporter.listening(dial)
        bench.turn()
    assert not site.posted


def test_another_audio_centre_counts_where_it_really_listens(site):
    bench = Bench()
    bench.listen(300, centre_hz=1500)
    assert not site.posted
    bench.listen(60, dial=14086100, centre_hz=1500)
    assert site.beats()[0]['dials_hz'] == [14085000]


def test_scraps_of_listening_between_transmissions_are_not_listed(site):
    bench = Bench()
    for _ in range(10):
        bench.listen(20, every=1)
        bench.now += 56
    assert not site.posted


def test_a_heartbeat_held_up_is_not_sent_late(site):
    bench = Bench()
    bench.now += 1
    bench.reporter.listening(lambda: 14085000)
    for _ in range(3):
        bench.now += 10
        bench.reporter.listening(lambda: 14085000)
    bench.now += 60
    bench.turn()
    assert not site.posted


def test_a_heartbeat_the_site_put_off_is_sent_when_it_allows(site):
    bench = Bench()
    site.answers[:] = [dict(ok=True, throttled=True, next_allowed_sec=100), dict(ok=True)]
    bench.listen(100)
    assert len(site.beats()) == 1
    bench.listen(60)
    assert len(site.beats()) == 2


@pytest.mark.parametrize('text, sent', [
    ('K1ABC-7 FN42AB 23dBm caps=QRP,SOTA tag=HELLO',
     dict(tx_ssid=7, schema_id=0, tx_pwr_dbm=23, telemetry=dict(caps=5, tag='HELLO'))),
    ('K1ABC-11 FN42AB 10dBm balloon alt=12360 temp=-52 volts=4.2 gps=0 sub=0',
     dict(tx_ssid=11, schema_id=1, telemetry=dict(altitude_m=12360, temp_c=-52, voltage_v=4.2,
                                               gps_even_sec=0, grid8_suffix=0, gps_live=True, gps_stale=False))),
    ('K1ABC balloon gps=stale', dict(schema_id=1, telemetry=dict(gps_live=False, gps_stale=True))),
    ('K1ABC balloon', dict(schema_id=1, telemetry=dict(gps_live=False, gps_stale=False))),
    ('K1ABC weather volts=12.6 temp=19 hpa=1016 humidity=44 wind=6 alarm=3',
     dict(schema_id=2, telemetry=dict(voltage_v=12.6, temp_c=19, pressure_hpa=1016, humidity_pct=44, wind_kt=6,
                                      alarm_flags=3))),
    ('K1ABC telemetry a=1 c=255 bits=9', dict(schema_id=3, telemetry=dict(channels=[1, 0, 255, 0], digital_bits=9))),
    ('K1ABC FN42AB category=1 text=US3186', dict(schema_id=4, telemetry=dict(category=1, text='US3186'))),
    ('K1ABC position lat=0 lon=127 speed=0 course=0 status=8',
     dict(schema_id=6, telemetry=dict(lat_sub7=0, lon_sub7=127, speed_kt=0, course_deg=0, check_in_status=8))),
    ('VP2E/W1AB-7 FN42AB caps=QRP aux=2047', dict(tx_call='VP2E/W1AB', tx_ssid=7, schema_id=7,
                                                telemetry=dict(sub_id=2, call_suffix='B', caps=1, aux11=2047))),
    ('K1ABC raw bits=123456789', dict(schema_id=7, telemetry=dict(sub_id=7, bits35='123456789')))])
def test_each_kind_of_message_goes_in_the_sites_own_fields(site, text, sent):
    bench = Bench()
    assert bench.hears(text)
    bench.turn()
    [body] = site.spots()
    assert body | sent == body
    assert body | dict(rx_call='W9SSJ', rx_grid='EN61', tier='OHFD30', freq_hz=14087581, snr_db=-21.3) == body
    assert abs(body['ts_utc'] - (1.8e9 + bench.now)) <= 1
    assert ('tx_grid' in body) == ('FN42' in text) and None not in body.values()


@pytest.mark.parametrize('info, schema, fields', [
    ('a5229263ac0057a2654358dc000c72', 5, dict(freq_idx=12728, freq_hz=14062300, mode=0, activity_ref=3186)),
    ('8d4fc4232a0057a26343c3a8d4f9a4', 7, dict(sub_id=0, target_call='NT7S', reason=4)),
    ('dd3fe209640457a26525c92a63ef48', 7, dict(sub_id=1, severity=2, needs_mask=5, headcount_bucket=4,
                                             battery_v=12, net_freq_idx=32233, net_freq_hz=146520000, net_mode=0))])
def test_reports_use_the_received_bits_and_the_frequency_heard(info, schema, fields):
    bits = int(info, 16)
    h = heard(bits)
    spot = ohfd_spot(h)
    assert (spot.call, spot.schema, spot.telemetry, spot.hz) == (unpack(bits).call, schema, fields, 14087581)


def test_invalid_readings_are_left_out_of_reports():
    bits = pack('K1ABC') | 5 << 38 | 32322 << 23 | 13 << 19 | 0x7F007
    assert ohfd_spot(heard(bits)).telemetry == {}
    bits = pack('K1ABC position course=0') | 30 << 19 | 15
    assert ohfd_spot(heard(bits)).telemetry == dict(lat_sub7=0, lon_sub7=0)
    assert ohfd_spot(heard('K1ABC text=?')).telemetry == dict(text='?', category=0)


def test_our_own_transmissions_are_never_reported(site):
    bench = Bench()
    assert [bench.hears(text) for text in ('W9SSJ EN61AB', 'W9SSJ-7 EN61AB', 'W9SSJ/P EN61AB')] == [False] * 3
    bench.turn()
    assert not site.posted


@pytest.mark.parametrize('changes', [dict(sure=False), dict(dial_hz=None), dict(mode='wspr'), dict(dial_hz=27085000)])
def test_what_is_not_certain_or_not_ohfd_or_out_of_band_is_no_spot(changes):
    assert ohfd_spot(replace(heard('K1ABC FN42AB'), **changes)) is None


def test_a_callsign_the_site_does_not_take_is_not_offered():
    assert ohfd_spot(heard('VP2E/W1AB/P FN42AB')) is None


def test_a_site_that_is_away_is_said_once_and_tried_again(site):
    bench = Bench()
    site.answers[:] = [(503, {}), (429, dict(ok=False, error='retry in 60s')), dict(ok=True)]
    bench.hears()
    bench.turn()
    bench.turn()
    assert len(site.posted) == 1
    for wait in 60, 120:
        bench.now += wait
        bench.turn()
    assert len(site.posted) == 3 and len(bench.said) == 1 and '503' in bench.said[0]
    assert bench.reporter.close() == 'ohfd.org: 1 reports sent'


def test_a_site_that_cannot_be_reached_keeps_the_reports_for_an_hour(monkeypatch):
    with socket.socket() as gone:
        gone.bind(('127.0.0.1', 0))
        port = gone.getsockname()[1]
    monkeypatch.setattr(ohfd_org, 'URL', f'http://127.0.0.1:{port}/')
    bench = Bench()
    bench.hears()
    bench.turn()
    assert len(bench.reporter._waiting) == 1
    bench.now += 3600
    bench.turn()
    assert len(bench.said) == 1 and bench.reporter.close() == 'ohfd.org: 0 reports sent, 1 not sent'


def test_what_waits_is_bounded(site, monkeypatch):
    monkeypatch.setattr(ohfd_org, 'WAITING', 3)
    bench = Bench()
    for _ in range(5):
        bench.hears()
    bench.turn()
    assert len(site.spots()) == 3 and bench.reporter.close() == 'ohfd.org: 3 reports sent, 2 not sent'


def test_a_refused_listing_is_not_tried_again_and_reports_still_go(site):
    bench = Bench()
    site.answers[:] = [(403, dict(ok=False, error='callsign is claimed')), dict(ok=True)]
    bench.listen(2000)
    bench.hears()
    bench.turn()
    assert len(site.beats()) == len(site.spots()) == len(bench.said) == 1 and 'callsign is claimed' in bench.said[0]


def test_nothing_waits_for_the_network_and_a_close_sends_what_is_left(site):
    reporter = ohfd_org.Reporter(OURS, DIALS)
    for text in 'K1ABC FN42AB', 'G4AAA IO91AB':
        reporter.offer(ohfd_spot(heard(text, slot=time.time() - 28)))
    assert reporter.close() == 'ohfd.org: 2 reports sent' and len(site.spots()) == 2


def test_a_close_says_how_long_the_site_goes_on_showing_us(site):
    bench = Bench()
    bench.listen(60)
    bench.now += 120
    assert 'shown as online for 13 min more' in bench.reporter.close()


def station(**tables):
    return config.parse(dict(schema=1, station=dict(mycall='W9SSJ', grid='EN61ab12', control='local',
                                                    regulatory='unregulated', because='test'),
                             audio=dict(input='USB Audio', output='USB Audio')) | tables, environ={})


def made(cfg, choice=None):
    said = []
    return ohfd_org.reporter(cfg, DIALS, choice, make=lambda station, dials, say: station, say=said.append), said


def test_it_is_off_unless_asked_for_and_apart_from_pskreporter():
    assert made(station()) == made(station(pskreporter=dict(report=True))) == made(station(ohfd_org=dict(report=True)), False) \
        == (None, [])
    assert made(station(), True)[0] == made(station(ohfd_org=dict(report=True)))[0] == ohfd_org.Station('W9SSJ', 'EN61ab')
    with pytest.raises(config.ConfigError, match='ohfd_org'):
        station(ohfd_org=dict(report='yes'))


def test_the_start_says_what_is_published_and_only_what_the_station_file_says():
    ours, [said] = made(station(ohfd_org=dict(report=True), rig=dict(model='ftdx10'),
                                pskreporter=dict(antenna='EFHW', software='My shack')))
    assert (ours.software, ours.rig, ours.antenna) == ('My shack', 'FTDX10', 'EFHW')
    assert 'ohfd.org' in said and 'as W9SSJ in EN61ab (My shack, FTDX10, EFHW)' in said
    ours, [said] = made(station(ohfd_org=dict(report=True)))
    assert (ours.software, ours.rig, ours.antenna) == (f'hfmodem {__version__}', '', '')


def test_the_listing_links_to_the_page_the_station_file_names():
    ours, [said] = made(station(ohfd_org=dict(report=True, url='https://example.org/shack')))
    assert ours.url == 'https://example.org/shack' and ours.url in said
    for url in ('http://example.org/', 'example.org', 'https://localhost', 'https://example.org/a b', 7):
        with pytest.raises(config.ConfigError, match='ohfd_org'):
            station(ohfd_org=dict(url=url))


def test_a_station_that_hears_a_recording_is_never_listed():
    cfg = station(ohfd_org=dict(report=True))
    ours, [said] = made(replace(cfg, audio=replace(cfg.audio, input='replay:x.wav')))
    assert ours is None and 'recording' in said
