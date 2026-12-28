# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""WSPRnet's spot page and its upload page, from stand-in servers."""
from dataclasses import replace
from datetime import datetime, timezone
from email import message_from_bytes
from email.message import Message
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlsplit

import pytest

from hfmodem.core import config
from hfmodem.harrier import wspr_message
from hfmodem.harrier.calls import Calls
from hfmodem.harrier.slot import Heard
from hfmodem.station import pskreporter, wsprnet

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


MIDNIGHT = datetime(2026, 12, 28, tzinfo=timezone.utc).timestamp()


def heard(text, *, slot=BEGAN, dial_hz=7038600, **changes):
    message = wspr_message.unpack(wspr_message.pack(text), Calls('PJ4/K1ABC'))
    return replace(Heard('wspr', slot, message.text, 0, message.call, '', message.grid, -23.4, 1498.2, -.32,
                         drift_hz=-1.2, power_dbm=message.power_dbm, dial_hz=dial_hz), **changes)


@pytest.fixture
def site(monkeypatch):
    """A stand-in for the upload page: `answers` are its replies in turn, the last one for good."""
    posted, answers = [], ['1 out of 1 spot(s) added<br>']

    class Page(BaseHTTPRequestHandler):
        def do_POST(self):
            head = f'Content-Type: {self.headers["Content-Type"]}\r\n\r\n'.encode()
            form = message_from_bytes(head + self.rfile.read(int(self.headers['Content-Length'])))
            posted.append({part.get_param('name', header='content-disposition'): part.get_payload(decode=True).decode()
                           for part in form.get_payload()})
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
            self.send_response(answer if type(answer) is int else 200)
            self.end_headers()
            self.wfile.write(b'' if type(answer) is int else answer.encode())

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Page)
    threading.Thread(target=server.serve_forever, kwargs=dict(poll_interval=.01), daemon=True).start()
    monkeypatch.setattr(wsprnet, 'UPLOAD_URL', f'http://127.0.0.1:{server.server_port}/meptspots.php')
    yield SimpleNamespace(posted=posted, answers=answers,
                          lines=lambda: [line.split() for form in posted for line in form['allmept'].splitlines() if line])
    server.shutdown()
    server.server_close()


class Bench:
    """A reporter whose turns, clock and time server are the test's."""

    def __init__(self, *, off=0.0, now=BEGAN + 118):
        self.now, self.off, self.said = now, off, []
        self.reporter = wsprnet.Reporter('W9SSJ', 'EN61', clock=lambda: self.now, say=self.said.append, start=False,
                                         steady=lambda: self.now, ask=lambda: (self.now + self.off - time.time(), .01))

    def hears(self, *all_heard):
        return [self.reporter.offer(told) for h in all_heard if (told := wsprnet.spot(h))]


@pytest.mark.parametrize('text, call, grid, dbm', [
    ('K1ABC FN42 37', 'K1ABC', 'FN42', '37'),
    ('PJ4/K1ABC 37', 'PJ4/K1ABC', '', '37'),
    ('<PJ4/K1ABC> FK52UD 0', 'PJ4/K1ABC', 'FK52UD', '0')])
def test_each_kind_of_message_goes_in_the_sites_own_fields(site, monkeypatch, text, call, grid, dbm):
    monkeypatch.setattr(wsprnet.software, 'VERSION', '0.10.2')
    bench = Bench()
    assert bench.hears(heard(text)) == [True]
    bench.reporter.turn()
    [form] = site.posted
    assert (form['version'], form['call'], form['grid']) == ('hfm_0.10.2', 'W9SSJ', 'EN61')
    [line] = form['allmept'].splitlines()[:1]
    assert line.split() == [word for word in ('261223', '0100', '0.00', '-23', '-0.32', '7.0400982', call, grid, dbm,
                                              '-1', '2') if word]
    assert line[56:62].strip() == grid
    assert (bench.reporter.sent, bench.reporter.added) == (1, 1)


def test_a_slot_goes_in_one_upload_dated_by_its_beginning(site):
    bench = Bench(now=MIDNIGHT + 118)
    site.answers[:] = ['3 out of 3 spot(s) added']
    bench.hears(heard('K1ABC FN42 37', slot=MIDNIGHT - 120), heard('K1ABC FN42 37', slot=MIDNIGHT),
                heard('G4AAA IO91 23', slot=MIDNIGHT, dial_hz=10138700))
    bench.reporter.turn()
    assert len(site.posted) == 1
    assert [(day, time, mhz) for day, time, _, _, _, mhz, *_ in site.lines()] == [
        ('261227', '2358', '7.0400982'), ('261228', '0000', '7.0400982'), ('261228', '0000', '10.1401982')]


def test_the_same_spot_is_offered_once_and_our_own_never(site):
    bench = Bench()
    assert bench.hears(heard('K1ABC FN42 37'), heard('K1ABC FN42 37', offset_hz=1550), heard('W9SSJ EN61 37'),
                       heard('K1ABC FN42 37', dial_hz=14095600)) == [True, False, False, True]
    bench.reporter.turn()
    assert bench.hears(heard('K1ABC FN42 37')) == [False]
    bench.reporter.turn()
    assert len(site.posted) == 1 and len(site.lines()) == 2


@pytest.mark.parametrize('changes', [dict(sure=False), dict(timed=False), dict(dial_hz=None), dict(call=''),
                                     dict(mode='ft8'), dict(mode='ohfd'), dict(power_dbm=None)])
def test_what_is_not_certain_or_not_wspr_is_no_spot(changes):
    assert wsprnet.spot(replace(heard('K1ABC FN42 37'), **changes)) is None


def test_a_failed_upload_is_tried_again_later_and_said_once(site):
    bench = Bench()
    site.answers[:] = [503, 'Database is busy', '2 out of 2 spot(s) added']
    bench.hears(heard('K1ABC FN42 37'))
    waits = []
    for _ in range(2):
        bench.reporter.turn()
        waits.append(bench.reporter._next - bench.now)
    bench.hears(heard('G4AAA IO91 23', slot=BEGAN + 120))
    bench.reporter.turn()
    assert waits == [300, 600] and [len(form['allmept'].split('\n')) for form in site.posted] == [2, 2, 3]
    assert len(bench.said) == 1 and '503' in bench.said[0] and 'tried again' in bench.said[0]
    assert bench.reporter.close() == 'WSPRnet: 2 reports sent'


def test_a_site_that_cannot_be_reached_keeps_the_reports(monkeypatch):
    with socket.socket() as gone:
        gone.bind(('127.0.0.1', 0))
        port = gone.getsockname()[1]
    monkeypatch.setattr(wsprnet, 'UPLOAD_URL', f'http://127.0.0.1:{port}/')
    bench = Bench()
    bench.hears(heard('K1ABC FN42 37'))
    bench.reporter.turn()
    bench.reporter.turn()
    assert len(bench.said) == 1 and bench.reporter.close() == 'WSPRnet: 0 reports sent, 1 not sent'


def test_a_refused_upload_is_not_tried_again(site):
    bench = Bench()
    site.answers[:] = [403]
    bench.hears(heard('K1ABC FN42 37'))
    bench.reporter.turn()
    bench.reporter.turn()
    assert len(site.posted) == 1 and '403' in bench.said[0]
    assert bench.reporter.close() == 'WSPRnet: 0 reports sent, 1 not sent'


def test_what_waits_is_bounded_in_number_and_age(site, monkeypatch):
    monkeypatch.setattr(wsprnet, 'WAITING', 3)
    bench = Bench()
    bench.hears(*(heard('K1ABC FN42 37', slot=BEGAN + 120 * n) for n in range(4)))
    bench.now = BEGAN + 120 + wsprnet.OLDEST_S + 1
    site.answers[:] = ['1 out of 2 spot(s) added']
    bench.reporter.turn()
    assert [words[1] for words in site.lines()] == ['0104', '0106']
    assert bench.reporter.close() == 'WSPRnet: 2 reports sent, 1 added there, 2 not sent'


@pytest.mark.parametrize('off, side', [(3600, 'slow'), (-120, 'fast')])
def test_nothing_timed_by_a_wrong_clock_is_sent(site, off, side):
    bench = Bench(off=off)
    bench.hears(heard('K1ABC FN42 37'))
    bench.reporter.turn()
    assert not site.posted and len(bench.said) == 1 and f'{abs(off)} s {side}' in bench.said[0]
    bench.off = 0
    bench.hears(heard('K1ABC FN42 37', slot=BEGAN + 120))
    bench.reporter.turn()
    assert [words[1] for words in site.lines()] == ['0102']


def test_the_thread_gathers_a_slot_and_a_close_sends_what_waits(site):
    now = time.time()
    reporter = wsprnet.Reporter('W9SSJ', 'EN61', ask=lambda: None)
    site.answers[:] = ['2 out of 2 spot(s) added']
    for text in ('K1ABC FN42 37', 'G4AAA IO91 23'):
        reporter.offer(wsprnet.spot(heard(text, slot=now // 120 * 120)))
    assert reporter.close() == 'WSPRnet: 2 reports sent' and len(site.posted) == 1


def test_each_network_has_its_own_switch():
    def station(**tables):
        return config.parse(dict(
            schema=1, station=dict(mycall='W9SSJ', grid='EN61ab12', control='local', regulatory='unregulated',
                                   because='test'),
            rig=dict(model='ft891'), audio=dict(input='USB Audio', output='USB Audio'), **tables), environ={})

    def on(cfg, choice=None):
        said = []
        made = wsprnet.reporter(cfg, choice, make=lambda *args, **kw: args, say=said.append)
        return made, said
    for cfg, choice in ((None, None), (station(), None), (station(pskreporter=dict(report=True)), None),
                        (station(wsprnet=dict(report=True)), False)):
        assert on(cfg, choice) == (None, [])
    for cfg, choice in ((station(wsprnet=dict(report=True)), None), (station(), True)):
        made, [line] = on(cfg, choice)
        assert made == ('W9SSJ', 'EN61ab12') and line.endswith('as W9SSJ in EN61ab')
        assert not pskreporter.wanted(cfg)
    with pytest.raises(config.ConfigError, match='wsprnet'):
        station(wsprnet=dict(report='yes'))
