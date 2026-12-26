# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Live text through the station console: a real RTTY session with real audio on a simulated channel."""
import json
import socket
import sys
import time

import pytest

from hfmodem.core import claim
from hfmodem.lanner import page
from hfmodem.station import web_live, web_run
from hfmodem.station.qsolog import read_adif
from hfmodem.tests.lanner.live_on_air import OnAir
from hfmodem.tests.station.test_web_chat import ask, console as console, until


@pytest.fixture
def live(console, tmp_path):
    console.run = web_run.WebRun(console, [sys.executable, '-c', 'import time; time.sleep(60)'])
    console.live = web_live.WebLive(console, tmp_path / 'buttons.json')
    console.mount(web_live.PREFIX, console.live.handle)
    yield console
    if console.run.running():
        console.run._process.kill()


@pytest.fixture
def air(live, tmp_path):
    air = OnAir(tmp_path)
    assert air.port
    yield air
    air.close()


def get(service, path):
    status, response = ask(service, 'GET', path)
    return status, json.loads(response.read())


def look(service, log='', after=0):
    return get(service, f'/live/look?log={log}&after={after}')[1]


def do(service, what, **said):
    status, response = ask(service, 'POST', '/live/do', dict(said, do=what))
    answer = json.loads(response.read())
    return answer if status == 200 else answer['error']


def start(service, over, text, **said):
    seen = look(service)
    return do(service, 'start', **dict(dict(over=over, text=text, stops=seen['state']['stops'], clock=seen['clock']), **said))


def say(service, over, version, text, **said):
    return do(service, 'say', **dict(dict(over=over, version=version, text=text, ids=list(range(len(text))),
                                          clock=look(service)['clock']), **said))


def said(service, kind):
    return ''.join(r['text'] for r in look(service)['records'] if r['kind'] == kind)


def ended(service, over, hold=False):
    def over_record():
        if hold:
            say(service, over, 0, '')
        return next((r for r in look(service)['records'] if r['kind'] == 'ended' and r['over'] == over), None)
    return until(over_record, 30)


def test_a_contact_with_another_station_from_calling_it_to_the_log(live, air):
    air.send('CQ CQ DE N1AAA N1AAA K')
    until(lambda: 'DE N1AAA N1AAA K' in said(live, 'rx'))
    assert do(live, 'fill', text='{CALL} DE {MYCALL}') == "fill in the other station's call first"
    assert do(live, 'call', call='n1aaa') == {}
    text = do(live, 'fill', text='{CALL} DE {MYCALL} UR {RST} {GRID}')['text']
    assert text == 'N1AAA DE N0TST UR 599 EN52'
    assert start(live, 'overnumber1', text[:12]) == {}
    assert look(live)['state']['over']['id'] == 'overnumber1'
    # Written as if nothing had gone yet, whatever has: nothing is sent twice.
    assert say(live, 'overnumber1', 1, text) == {}
    assert say(live, 'overnumber1', 2, text + ' K', end=True) == {}
    assert ended(live, 'overnumber1', hold=True)['why'] == 'turned over'
    assert said(live, 'tx') == text + ' K\n'
    until(lambda: 'N1AAA DE N0TST UR 599 EN52 K' in ''.join(t for kind, t, _ in air.theirs.pieces if kind == 'rx'))
    state = look(live)['state']
    assert state['identified'] is not None and abs(state['mark_hz'] - 14_082_295) < 10
    details = dict(qso=state['qso']['id'], call='N1AAA', started='2026-12-22T01:02:03+00:00', freq_hz=14_082_295.0,
                   sent='599', received='579')
    assert do(live, 'log', **dict(details, qso='another')) == 'the contact in progress has changed'
    assert do(live, 'log', **details) == {}
    assert do(live, 'log', **details) == 'the contact in progress has changed'
    log = air.ours.log.path
    record, = until(lambda: log.exists() and read_adif(log.read_text()))
    assert (record['CALL'], record['QSO_DATE'], record['TIME_ON'], record['FREQ'], record['MODE'],
            record['RST_SENT'], record['RST_RCVD']) == ('N1AAA', '20261222', '010203', '14.082295', 'RTTY', '599', '579')
    assert until(lambda: 'logged N1AAA, serial 001' in said(live, 'note')) and state['log'] == str(log)


def test_an_over_stops_when_its_page_goes(live, air, monkeypatch):
    monkeypatch.setattr(page, 'HOLD_S', 1.)
    first = look(live)['clock']
    assert start(live, 'overnumber1', 'CQ CQ CQ CQ CQ CQ CQ CQ CQ CQ') == {}
    for n in range(1, 4):
        time.sleep(.5)
        assert say(live, 'overnumber1', n, 'CQ CQ CQ CQ CQ CQ CQ CQ CQ CQ') == {}
    assert air.ours.keyer.up
    # A request that waited on its way does not count as the page being there.
    assert do(live, 'say', over='overnumber1', version=9, ids=[], text='', clock=first) == 'it arrived too late'
    stale = look(live)['clock']
    until(lambda: not air.ours.keyer.up, 8)
    over = ended(live, 'overnumber1')
    assert 'not heard from for 1 s' in over['why'] and over['unsent'].endswith('CQ')
    assert do(live, 'say', over='overnumber1', version=9, ids=[], text='', clock=stale) == 'that over has ended'
    assert start(live, 'overnumber2', 'CQ', clock=stale) == 'it arrived too late'
    assert air.ours.state == 'rx' and not air.ours.typeahead


def test_stop_and_what_was_asked_before_it(live, air):
    before = look(live)
    assert start(live, 'overnumber1', 'TEST TEST TEST TEST') == {}
    status, response = ask(live, 'POST', '/live/stop', {})
    assert json.loads(response.read()) == dict(done=True, stops=1, detail='the transmitter is off')
    assert not air.ours.keyer.up
    over = ended(live, 'overnumber1')
    assert over['why'] == 'stopped by the operator' and over['unsent'] and 'TEST TEST TEST TEST'.endswith(over['unsent'])
    assert start(live, 'overnumber2', 'CQ', stops=before['state']['stops']) == 'it was asked before the last Stop'
    assert not air.ours.keyer.up
    # The Stop comes while the over is being keyed, and before there is anything for it to stop.
    key = air.ours.key

    def overtaken():
        answer['stop'] = None
        import threading
        threading.Thread(target=lambda: answer.update(stop=live.live.stop())).start()
        until(lambda: look_stops() == 2)
        return key()
    answer, serving = {}, air.ours.lapse.__self__
    look_stops = lambda: serving.stops
    air.ours.key = overtaken
    assert start(live, 'overnumber3', 'CQ') == 'Stop was pressed'
    assert until(lambda: answer['stop'])['done'] and not air.ours.keyer.up


def test_only_the_page_that_started_an_over_can_add_to_it_and_any_can_stop_it(live, air):
    assert start(live, 'overnumber1', 'ONE TWO THREE FOUR') == {}
    assert start(live, 'overnumber2', 'MINE') == 'an over is already running'
    assert say(live, 'overnumber2', 1, 'MINE') == 'that over has ended'
    assert say(live, 'overnumber1', 2, 'ONE SIX') == {}
    assert say(live, 'overnumber1', 1, 'OLDER', end=True) == {}
    assert do(live, 'set', name='baud', value=75) == 'the speed and shift cannot change during an over'
    assert say(live, 'overnumber1', 3, 'ONE SIX', end=True) == {}
    ended(live, 'overnumber1', hold=True)
    assert said(live, 'tx') == 'ONE SIX\n'


def test_the_longest_text_fits_in_a_request(live, air):
    assert start(live, 'overnumber1', 'E') == {}
    assert say(live, 'overnumber1', 1, '\n' * page.MAX_TEXT, ids=[10 ** 6 + n for n in range(page.MAX_TEXT)]) == {}
    assert look(live)['state']['over']['version'] == 1
    assert ask(live, 'POST', '/live/stop', {})[0] == 200


def test_a_session_that_does_not_answer_a_stop_is_ended(live, monkeypatch):
    monkeypatch.setattr(web_live, 'STOP_S', .2)
    monkeypatch.setattr(web_live, 'ANSWER_S', .2)
    deaf = socket.create_server(('127.0.0.1', 0))
    page.announcement().write_text(json.dumps(dict(port=deaf.getsockname()[1], token='x', pid=1)))
    assert ask(live, 'GET', '/live/look')[0] == 504
    assert 'does not answer' in live.live.stop()['detail'] and not live.live.stop()['done']
    stopped = []
    monkeypatch.setattr(live.run, 'running', lambda: True)
    monkeypatch.setattr(live.run, 'stop', lambda: stopped.append(1) or web_run.Stopped(True, 'RTTY was stopped', None))
    live.run.run = dict(live=None)
    assert not live.live.stop()['done'] and not stopped, 'another command is not ours to stop'
    live.run.run = dict(live='rtty')
    assert live.live.stop() == dict(done=True, detail='RTTY was stopped') and stopped
    monkeypatch.undo()
    deaf.close()


def test_what_is_asked_of_the_receiver(live, air):
    air.send('RYRYRYRYRYRYRYRYRYRYRYRYRYRYRYRY')
    assert do(live, 'tune', hz=2330, snap=True) == {}
    assert abs(look(live)['state']['centre_hz'] - 2210) < 10, 'a click near a tone takes the pair'
    assert do(live, 'tune', hz=1000) == {}
    state = look(live)['state']
    assert state['centre_hz'] == state['next_hz'] == 1000 and state['follows']
    assert do(live, 'set', name='net', value='off') == {}
    assert look(live)['state']['next_hz'] == 2210
    assert 'both tones' in do(live, 'tune', hz=250) and 'both tones' in do(live, 'tune', hz='nan')
    assert do(live, 'set', name='sense', value='reverse') == {} and do(live, 'set', name='baud', value=75) == {}
    assert look(live)['state']['settings'] == dict(baud=75, shift=170, sense='reverse', net='off')
    assert do(live, 'set', name='baud', value=1e9) == do(live, 'set', name='drive', value=1) == 'there is no such setting'
    assert do(live, 'start', over='overnumber1', text='é', stops=0, clock=0) == 'RTTY has no É'
    assert do(live, 'nothing') == 'unknown request' and do(live, 'tune').startswith('not understood')


def test_who_may_ask(live, air):
    body = dict(do='call', call='N1AAA')
    assert ask(live, 'POST', '/live/do', body, cookie=False)[0] == 403
    assert ask(live, 'GET', '/live/look', cookie=False)[0] == ask(live, 'GET', '/live', cookie=False)[0] == 403
    for path in ('/live/do', '/live/stop', '/live/start', '/live/buttons'):
        assert ask(live, 'POST', path, body, Origin='http://elsewhere.test')[0] == 403
        assert ask(live, 'POST', path, body, **{'Content-Type': 'text/plain'})[0] == 415
    assert look(live)['state']['qso'] is None
    with socket.create_connection(('127.0.0.1', air.port['port']), timeout=5) as stranger:
        stranger.sendall(b'{"do": "leave", "token": "guess"}\n')
        assert stranger.recv(100) == b''
    assert air.code is None
    if sys.platform != 'win32':
        assert page.announcement().stat().st_mode & 0o777 == 0o600


def test_starting_and_the_buttons_kept_on_the_station(live):
    assert look(live) == dict(log=None, starting=False)
    setup = get(live, '/live')[1]
    assert setup['hold_s'] == 5 and [b[0] for b in setup['modes'][0]['buttons']][:3] == ['CQ', 'Answer', 'Exchange']
    status, response = ask(live, 'POST', '/live/buttons', dict(mode='rtty', buttons=[['CQ', 'CQ DE {MYCALL}']]))
    assert status == 200 and get(live, '/live')[1]['modes'][0]['buttons'] == [['CQ', 'CQ DE {MYCALL}']]
    assert ask(live, 'POST', '/live/buttons', dict(mode='rtty', buttons=[['', 'x']]))[0] == 400
    assert live.live.keep('rtty', []) == setup['modes'][0]['buttons']
    assert ask(live, 'POST', '/live/start', dict(mode='rtty', khz=14080, contest='--log'))[0] == 400
    assert ask(live, 'POST', '/live/start', dict(mode='rtty', khz=14080, contest='BARTG-RTTY'))[0] == 202
    assert live.run.run['words'] == ['rtty', 'qso', '--page', '--freq', '14080.000', '--contest', 'BARTG-RTTY']
    assert look(live) == dict(log=None, starting=True) and claim.find_holder() is None
    status, response = ask(live, 'POST', '/live/start', dict(mode='rtty', khz=None))
    assert (status, json.loads(response.read())) == (409, {'error': 'RTTY on 14080 kHz is still running'})


def test_the_description_names_only_what_the_mode_can_send():
    assert '\n' in page.RTTY['letters'] and 'A' in page.RTTY['letters'] and '@' not in page.RTTY['letters']
    json.dumps(page.RTTY)
