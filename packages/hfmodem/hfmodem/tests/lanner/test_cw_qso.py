# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Morse contacts on the terminal's callback clock."""
import curses
import io
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost.testing.clock_steps import waits_keep_time
from hfmodem.core import audio, config, morse
from hfmodem.core.recording_policy import ResolvedRecording
from hfmodem.lanner import cw, page, terminal
from hfmodem.station.qsolog import QsoLog, read_adif
from .test_qso import FS, Keyer, Loopback, run, text


@pytest.fixture
def station(tmp_path, monkeypatch):
    opened = []

    def make(call='W9SSJ', seconds=20, recording='off', **options):
        loop = Loopback(seconds)
        monkeypatch.setattr(audio.time, 'monotonic', lambda: loop.t)
        waits_keep_time(monkeypatch)
        loop.block()
        directory = tmp_path / call
        directory.mkdir()
        log = QsoLog(directory / 'log.adi', call, contest='TEST')
        s = cw.CwSession(loop.sa, Keyer(loop.sa), log, dial_hz=7054300, mycall=call,
                         grid='EN63', directory=directory, out=io.StringIO(),
                         recording_selection=ResolvedRecording(recording, 'explicit'), **options)
        opened.append(s)
        return loop, s

    yield make
    for s in opened:
        s.close()
        s.finish()


def type_in(s, keys):
    for key in keys:
        assert terminal.handle(s, key) is None


def decode(x, tone=700, rate=FS):
    reader = morse.Reader(rate, tone)
    return ''.join(reader.feed(x[i:i+863]) for i in range(0, len(x), 863)).strip()


def test_typeahead_break_in_and_the_first_dit(station):
    loop, s = station(recording='contacts')
    contact = s.set_call('K1ABC')
    type_in(s, 'EA')
    assert s.unsent == 'EA' and not s.keyer.up
    type_in(s, '\t')
    first = s.keyer.events[0][1]
    run(loop, s, .14)
    assert text(s, 'tx') == 'E' and s.unsent == 'A'
    type_in(s, '\bT')
    assert 'SENDING' in terminal.status(s)
    assert run(loop, s, 1.5, until=lambda: s.paused)
    assert 'LISTENING' in terminal.status(s) and not s.keyer.up
    assert s.log.current.call == contact and s.sent == 2
    off = s.keyer.events[-1][1]
    assert (off - first) / FS == pytest.approx(.04 + (1+3+3+8)*.06, abs=.004)
    pressed = loop.sa.samples
    type_in(s, 'E')
    run(loop, s, .25)
    assert s.keyer.up and s.sent == 3
    second = s.keyer.events[-1][1]
    for begin in (first, second):
        dit = loop.echo[begin:begin + round(.11 * FS)]
        signal = np.flatnonzero(abs(dit) > .001)
        assert signal[0] / FS == pytest.approx(.04, abs=.001)
        assert (signal[-1] - signal[0]) / FS == pytest.approx(.06, abs=.002)
    assert (second - pressed) / FS < .01
    type_in(s, '\x1b')
    run(loop, s, 1)
    assert decode(loop.echo[:loop.sa.samples]) == 'ET E'
    assert [v for v, _ in s.keyer.events] == [True, False, True, False]
    assert s.state == 'rx' and s.contact
    type_in(s, '\x05')
    assert s.flush()
    record, = read_adif(s.log.path.read_text())
    assert (record['CALL'], record['MODE'], record['FREQ']) == ('K1ABC', 'CW', '7.055000')
    events = [json.loads(line[9:]) for line in s._out.getvalue().splitlines() if line.startswith('tx_event ')]
    assert [e['signal_hz'] for e in events] == [7055000, 7055000]
    assert all(e['protocol'] == 'cw' for e in events)
    s.close()
    s.finish()
    index = json.loads(next(s.log.path.parent.rglob('recording.json')).read_text())
    kept, = index['contacts'].values()
    assert kept['protocol'] == 'cw' and kept['peer'] == 'K1ABC'


def test_typed_while_keyed_and_stop(station):
    loop, s = station(hang=math.inf)
    type_in(s, '\t')
    run(loop, s, 1)
    assert s.keyer.up
    start = loop.sa.samples
    type_in(s, 'E ABC')
    run(loop, s, .3)
    delay = np.flatnonzero(abs(loop.echo[start:]) > .001)[0] / FS
    assert .03 < delay < .065
    assert s.unsent.endswith('ABC') and text(s, 'tx').startswith('E')
    assert terminal.handle(s, '\x03') == 'leave'
    assert not s.keyer.up and s.state == 'rx'
    run(loop, s, .5)
    assert not s.keyer.up


@pytest.mark.parametrize('hang', [None, math.inf])
def test_idle_limit(station, monkeypatch, hang):
    monkeypatch.setattr(cw, 'IDLE_S', 1.)
    loop, s = station(hang=hang)
    type_in(s, '\t')
    run(loop, s, 1.5)
    assert s.state == 'rx' and not s.keyer.up


def test_stopped_during_rekey(station, monkeypatch):
    loop, s = station(hang=.1)
    type_in(s, 'E\t')
    run(loop, s, .3)
    assert s.paused
    key = s.keyer.key

    def stopped(on, note=''):
        result = key(on, note)
        if on:
            s.halt('stop')
        return result

    monkeypatch.setattr(s.keyer, 'key', stopped)
    type_in(s, 'A')
    run(loop, s, .3)
    assert not s.keyer.up and s.state == 'rx' and s.unsent == 'A'


def test_watchdog_and_dial_during_break_in(station):
    loop, s = station(dial_reader=lambda admit: 7055300 if admit() else None)
    type_in(s, 'E\t')
    run(loop, s, 1)
    assert s.paused
    s.refresh_dial()
    assert s.mark_rf_hz == 7056000
    type_in(s, 'TEST')
    run(loop, s, .1)
    assert s.keyer.up
    s.max_over_s = .05
    s.watchdog()
    assert not s.keyer.up
    s.step()
    assert s.state == 'rx'


def test_two_stations_and_an_answer_inside_the_over(station):
    a, caller = station(seconds=40, wpm=30)
    b, answer = station('K1ABC', seconds=40, wpm=30)

    def converse(seconds):
        for _ in range(round(seconds * FS / a.sa.blocksize)):
            for card, other, session in ((a, b, caller), (b, a, answer)):
                at = card.sa.samples
                span = slice(at, at + card.sa.blocksize)
                card.far[span] = other.echo[span]
                card.block()
                session.step()

    type_in(caller, [curses.KEY_F1])
    converse(13)
    assert caller.paused and 'CQ CQ CQ DE W9SSJ W9SSJ K' in text(answer, 'rx')
    type_in(answer, ['\x0b', curses.KEY_F2, '\x1b'])
    converse(10)
    assert answer.log.current.call == 'W9SSJ'
    assert 'W9SSJ DE K1ABC K1ABC <KN>' in text(caller, 'rx')
    type_in(caller, ['\x0b', curses.KEY_F5, '\x1b'])
    converse(10)
    assert caller.state == answer.state == 'rx'
    assert 'K1ABC DE W9SSJ TU 73 <SK>' in text(answer, 'rx')
    assert caller.commit().call == 'K1ABC'
    assert answer.commit().call == 'W9SSJ'


def test_page_and_terminal_controls(station):
    loop, s = station()
    ui = page.Page(s)
    type_in(s, ']}')
    assert s.wpm == 21 and s.tx_centre == 710
    assert '7055.010' in terminal.status(s) and '7054.300' in terminal.status(s)
    assert terminal.handle(s, '\x12') == terminal.handle(s, '\x15') == 'flash'
    ui.answer(dict(do='set', name='wpm', value=22))
    ui.answer(dict(do='set', name='tone', value=720))
    assert ui.state()['settings'] == dict(wpm=22, tone=720, net='auto')
    assert 'reverse' not in ui.state() and 'shift' not in ui.state()
    with pytest.raises(ValueError):
        ui.answer(dict(do='set', name='sense', value='auto'))
    ui.answer(dict(do='start', over='over0001', stops=0, clock=loop.t, text='E'))
    run(loop, s, 1)
    assert ui.state()['paused'] and ui.state()['over']['sent'] == 1
    ui.answer(dict(do='say', over='over0001', clock=loop.t, version=1, text='ET', ids=[0,1], end=True))
    run(loop, s, 1)
    assert text(s, 'tx').strip() == 'ET'
    assert s.state == 'rx'


@pytest.mark.parametrize('wpm', [10, 15, 20, 25, 30, 35, 40])
@pytest.mark.parametrize('db', [20, 0])
def test_read_at_an_unknown_speed(wpm, db):
    rate = 8000
    message = 'CQ CQ DE W9SSJ K W1ABC DE K9XYZ UR RST 599'
    keys = iter(message)
    tx = morse.Transmitter(wpm, 700, rate, .5, lambda: next(keys, ''))
    tx.finish()
    audio = tx.render(70*rate)
    audio = np.r_[np.zeros(rate), audio[:tx.end+rate]]
    audio += np.random.default_rng(13).normal(scale=np.sqrt(.125*rate/5000*10**(-db/10)), size=len(audio))
    assert decode(audio, rate=rate) == message


def test_type_over_a_signal_in_the_pause(station):
    loop, s = station()
    type_in(s, 'E\t')
    run(loop, s, 1)
    assert s.paused
    at = loop.sa.samples
    t = np.arange(FS) / FS
    loop.far[at:at + FS] = .25 * np.sin(2 * np.pi * 700 * t)
    run(loop, s, .2)
    assert s.stream._down
    type_in(s, 'T')
    run(loop, s, .02)
    assert s.keyer.up
    run(loop, s, 1)
    assert s.paused and s.sent == 2


def test_net_tune_speed_and_levels(station):
    loop, s = station()
    type_in(s, [curses.KEY_RIGHT, curses.KEY_UP, '+'])
    assert s.next_centre == 710 and s.squelch > .8 and s.drive > .5
    type_in(s, 'E\t')
    run(loop, s, .12)
    assert s.tx_centre == 710
    s.set_speed(40)
    type_in(s, 'E')
    run(loop, s, .65)
    assert s.paused
    at = np.flatnonzero(abs(loop.echo) > .001)
    second = np.split(at, np.where(np.diff(at) > 500)[0] + 1)[1]
    assert (second[-1] - second[0]) / FS == pytest.approx(.030, abs=.002)


def test_cw_page_starts_a_cw_activity(tmp_path):
    from hfmodem.station.web_live import WebLive
    calls = []

    def start(words, label, live):
        calls.append((words, label, live))

    live = WebLive(SimpleNamespace(run=SimpleNamespace(start=start)), tmp_path / 'buttons')
    live.start('cw', 7055)
    assert calls == [(['cw', 'qso', '--page', '--freq', '7055.000'], 'CW on 7055 kHz', 'cw')]
    assert live.kept('cw')[0][1] == cw.MACROS[0][1]


def test_dial_moved_out_of_band_during_a_pause(station, tmp_path):
    file = tmp_path / 'station.toml'
    file.write_text('schema=1\n[station]\nmycall="W9SSJ"\ncontrol="local"\n'
                    'regulatory="part97"\nlicence="general"\n[rig]\nmodel="ft891"\n')
    loop, s = station(cfg=config.load(file), dial_reader=lambda admit: 6999300 if admit() else None)
    type_in(s, 'E\t')
    run(loop, s, 1)
    assert s.paused
    s.refresh_dial()
    type_in(s, 'T')
    run(loop, s, .2)
    assert s.state == 'rx' and not s.keyer.up and s.unsent == 'T'
    assert [on for on, _ in s.keyer.events] == [True, False]


def test_reading_follows_speed_across_pauses():
    rate = 8000
    reader = morse.Reader(rate, 700, 40)
    for speed in (10, 15, 20, 25, 30, 35, 40, 30, 20, 10):
        message = 'CQ CQ DE W9SSJ K'
        keys = iter(message)
        tx = morse.Transmitter(speed, 700, rate, .5, lambda: next(keys, ''))
        tx.finish()
        x = tx.render(35 * rate)
        assert reader.feed(x[:tx.end + rate]).strip() == message
        assert abs(reader.wpm - speed) <= 1
