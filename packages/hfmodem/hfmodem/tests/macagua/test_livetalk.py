# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Talk through the simulated contact station and its output callback."""
import curses
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.contact.terminal import Terminal
from hfmodem.tests.caracara.test_digital_voice import pace_nets as pace_nets
from hfmodem.tests.macagua.test_radio_ready import live as live


def wait_for(check, ui=None):
    end = time.monotonic() + 3
    while not check():
        assert time.monotonic() < end
        if ui:
            ui.step()
        time.sleep(.005)


def tone():
    return .1 * np.sin(2 * np.pi * 700 * np.arange(320) / 16000).astype(np.float32)


def drain(ui, audio):
    def pump():
        if not ui.session.playing:
            return True
        audio.streams[-1].frame()
        return False
    wait_for(pump, ui)


@pytest.mark.parametrize('lost', [False, True])
def test_mic_waits_for_audio_and_flushes_before_unkey(live, lost):
    session, _, ptt, audio = live
    ui = Terminal(session)
    ready, finish, closed = threading.Event(), threading.Event(), threading.Event()
    def headset(stop):
        assert ready.wait(2)
        for _ in range(12):
            yield tone()
        if lost:
            assert finish.wait(2)
            closed.set()
            raise OSError('headset gone')
        assert stop.wait(2)
        yield tone()
        closed.set()
    def request(op, **data):
        assert op == 'transcribe' and not ptt.high
        assert len(data['audio']) == (12 if lost else 13) * 320
        return dict(text='Good morning.', probability=.95)
    session.speech = SimpleNamespace(request=request, close=lambda: None)
    session.microphone = headset
    session.receiving = True
    ui.key(' ')
    ui.step()
    assert session.live.opened is None
    session.receiving = False
    ui.step()
    assert not ptt.high and not audio.streams
    ready.set()
    wait_for(lambda: ptt.high, ui)
    talk = session.live
    assert 'talk now' in talk.status()
    if lost:
        finish.set()
    else:
        ui.key(' ')
    assert ptt.high and closed.wait(1)
    wait_for(lambda: talk.done)
    drain(ui, audio)
    assert not ptt.high and talk.consumed == len(talk.recorded) * 320 * 3
    wait_for(lambda: session.conversation[-1].text == 'Good morning.')
    session._reader.submit(lambda: None).result(timeout=1)
    assert session.history[-1]['role'] == 'station'
    assert 'Good morning.' in (session.directory / 'transcript.txt').read_text()
    if lost:
        assert 'headset gone' in ui.notice


@pytest.mark.parametrize('stage', ['busy', 'opening', 'on air', 'draining', 'limit'])
def test_stop_at_every_stage(live, stage):
    session, _, ptt, audio = live
    def headset(stop):
        if stage != 'opening':
            yield tone()
        stop.wait(2)
    session.microphone = headset
    ui = Terminal(session)
    session.receiving = stage == 'busy'
    ui.key(' ')
    ui.step()
    if stage not in ('busy', 'opening'):
        wait_for(lambda: ptt.high, ui)
    if stage == 'draining':
        ui.key(' ')
    if stage == 'limit':
        session.live.deadline = time.monotonic()
        assert 'KEY LIMIT' in session.live.status()
        ui.step()
    else:
        ui.key('\x1b')
    assert not session.live and not ptt.high and all(s.closed for s in audio.streams)


def test_slow_encoder_never_repeats_a_block_or_holds_the_key(live, monkeypatch):
    session, _, ptt, audio = live
    blocked = threading.Event()
    def source(stop):
        yield tone()
        yield tone()
        stop.wait(2)
    def encode(x):
        if not blocked.is_set():
            blocked.set()
            return np.full(4800, .2, np.float32)
        release.wait(2)
        return np.empty(0)
    release = threading.Event()
    monkeypatch.setattr(session.waveform, 'transmitter', lambda *a, **kw: SimpleNamespace(push=encode))
    session.microphone = source
    ui = Terminal(session)
    ui.key(' ')
    wait_for(lambda: ptt.high, ui)
    wait_for(lambda: session.live.produced > 0)
    out = np.ones((4800, 1), np.float32)
    fill = audio.streams[-1].settings['callback']
    fill(out, len(out), None, None)
    np.testing.assert_allclose(out, .2, atol=1e-6)
    fill(out, len(out), None, None)
    assert not out.any() and ptt.high
    ui.key('\x1b')
    assert not ptt.high
    release.set()


def typing(live):
    session, _, _, _ = live
    requests = []
    def speak(op, text):
        assert op == 'synthesize'
        requests.append(text)
        return dict(audio=np.tile(tone(), 10), rate=16000)
    session.speech = SimpleNamespace(request=speak, close=lambda: None)
    ui = Terminal(session)
    ui.key('k')
    return ui, requests


@pytest.mark.parametrize('turn', ['\t', '\x1b'])
@pytest.mark.parametrize('name', ['voice', 'pacev1'])
def test_typeahead_and_edit_while_speaking(live, turn, name, pace_nets, monkeypatch):
    from hfmodem.contact.waveforms import select_waveform
    session, _, ptt, audio = live
    if name == 'pacev1':
        monkeypatch.setattr('hfmodem.caracara.weights.pace_path', lambda: pace_nets)
        session.waveform = select_waveform(name)
        session.send_mode = name
        session.waveform.open_nets(session.cfg.voice)
    ui, requests = typing(live)
    for ch in 'Hello K1ABC':
        ui.key(ch)
    assert not requests and not ptt.high
    ui.key('\t')
    wait_for(lambda: bool(ui.keyboard.sent), ui)
    assert ptt.high and 'Kilo one Alpha Bravo Charlie' in requests[0]
    for ch in ' Good day.':
        ui.key(ch)
    wait_for(lambda: len(requests) == 2, ui)
    assert ui.keyboard.waiting.strip() == 'Good day.'
    for ch in '\b\b\b\bnight\n':
        ui.key(ch)
    ui.key(turn)
    drain(ui, audio)
    assert not ptt.high and not ui.keyboard
    assert session.conversation[-1].mode == name
    assert 'Good day' not in session.conversation[-1].text
    assert 'Good night' in session.history[-1]['text']
    assert 'Whiskey nine Sierra Sierra Juliett' in requests[-1]
    assert 'Good night' in (session.directory / 'transcript.txt').read_text()
    event = json.loads((session.directory / 'events.jsonl').read_text().splitlines()[-1])
    assert event['source'] == 'keyboard' and not event['cancelled']


def test_typed_over_survives_a_late_buffer(live):
    session, _, ptt, audio = live
    ui, spoken = typing(live)
    for ch in 'Hello K1ABC':
        ui.key(ch)
    ui.key('\t')
    wait_for(lambda: bool(ui.keyboard.sent), ui)
    audio.streams[-1].frame('output underflow')
    ui.step()
    assert ptt.high and ui.keyboard
    ui.key('\t')
    drain(ui, audio)
    event = json.loads((session.directory / 'events.jsonl').read_text().splitlines()[-1])
    assert not event['cancelled'] and event['underruns'] == 1
    assert 'Whiskey nine' in ' '.join(spoken) and not ptt.high


def hearing(session):
    heard, dropped = [], []
    session.speakers = SimpleNamespace(decoded=heard.append, discard=lambda **kw: dropped.append(len(heard)),
                                       capture=lambda *a: None, close=lambda: None)
    return heard, dropped


def test_the_operator_hears_the_typed_voice_but_not_their_own(live):
    session, _, ptt, audio = live
    heard, _ = hearing(session)
    ui, _ = typing(live)
    for ch in 'Hello':
        ui.key(ch)
    ui.key('\t')
    wait_for(lambda: bool(ui.keyboard.sent), ui)
    ui.key('\t')
    drain(ui, audio)
    assert heard[-1] is None and any(np.any(block) for block in heard[:-1])

    heard.clear()
    session._quiet_since = time.monotonic() - 10
    def headset(stop):
        for _ in range(12):
            yield tone()
        stop.wait(2)
    session.microphone = headset
    ui.key(' ')
    wait_for(lambda: ptt.high, ui)
    ui.key(' ')
    drain(ui, audio)
    assert not heard


def test_an_over_cut_off_says_so(live):
    session, _, ptt, audio = live
    ui, _ = typing(live)
    for ch in 'Hello':
        ui.key(ch)
    ui.key('\t')
    wait_for(lambda: bool(ui.keyboard.sent), ui)
    session.live.abort.set()
    audio.streams[-1].frame()
    ui.step()
    assert not ptt.high and ui.notice == 'Over cut off: unkeyed. The rest was not sent.'


def test_typing_pause_silence_and_idle_turn(live):
    session, _, ptt, audio = live
    ui, requests = typing(live)
    ui.key('\t')
    ui.step()
    assert 'Silence' in session.live.status()
    for ch in 'hello there':
        ui.key(ch)
        ui.step()
    assert not requests
    ui.keyboard.changed -= 1
    wait_for(lambda: ui.keyboard.sent, ui)
    wait_for(lambda: ui.keyboard.idle is not None, ui)
    ui.keyboard.idle -= 9
    drain(ui, audio)
    assert not ptt.high and requests[0] == 'hello there'


def test_cq_and_immediate_abort(live):
    session, _, ptt, audio = live
    ui, requests = typing(live)
    ui.key(curses.KEY_F1)
    wait_for(lambda: requests, ui)
    assert ptt.high and requests[0].startswith('CQ')
    assert not ui.key('\x03')
    assert not ptt.high and audio.streams[-1].closed


def test_no_microphone_lists_inputs_without_losing_a_draft(live):
    session, _, ptt, _ = live
    def listing(stop):
        raise OSError('Use --mic or --mic NAME. Inputs: Headset')
    session.list_inputs = listing
    ui = Terminal(session)
    session.receiving = True
    ui.key(' ')
    wait_for(lambda: 'Headset' in ui.notice, ui)
    assert not session.live and not ptt.high and session.draft['kind'] == 'cq'


def test_no_recognizer_keeps_the_over_and_submitted_audio(live, monkeypatch):
    from hfmodem.macagua import speech
    session, _, ptt, audio = live
    def host(settings, directory, role):
        assert role == 'voice'
        return SimpleNamespace(ready=dict(rss_gb=.5), close=lambda: None)
    monkeypatch.setattr(speech, '_Host', host)
    session.speech = speech.Speech(SimpleNamespace(mic='', recognition_model=''), session.directory)
    submitted = []
    monkeypatch.setattr(session._record_tx, 'push', lambda at, block: submitted.append(block.copy()))
    def source(stop):
        for _ in range(15):
            yield tone()
        stop.wait(2)
    session.microphone = source
    ui = Terminal(session)
    ui.key(' ')
    wait_for(lambda: ptt.high, ui)
    ui.key(' ')
    wait_for(lambda: session.live.done)
    drain(ui, audio)
    assert not ptt.high and np.concatenate(submitted).any()
    assert session.conversation[-1].sent and session.tx_scripts == ['(microphone)']
    assert '(microphone)' in (session.directory / 'transcript.txt').read_text()


@pytest.mark.parametrize('name', ['radev2', 'norav2', 'pacev1'])
def test_live_digital_uses_the_selected_sender_and_reports_ptt(live, name, pace_nets, monkeypatch):
    monkeypatch.setattr("hfmodem.caracara.weights.pace_path", lambda: pace_nets)
    from hfmodem.contact.waveforms import select_waveform
    session, _, ptt, audio = live
    session.waveform = select_waveform(name)
    session.send_mode = name
    session.waveform.open_nets(session.cfg.voice)
    session._quiet_since = time.monotonic()
    reports = []
    session.reporter = SimpleNamespace(transmit=reports.append, close=lambda: None,
                                       roster=SimpleNamespace(notices=[]))
    def headset(stop):
        for _ in range(30):
            yield tone()
        stop.wait(2)
    session.microphone = headset
    ui = Terminal(session)
    ui.key(' ')
    ui.step()
    assert not reports and not ptt.high
    session._quiet_since -= 2
    wait_for(lambda: ptt.high, ui)
    assert reports == [True]
    ui.key(' ')
    wait_for(lambda: session.live.done)
    drain(ui, audio)
    assert reports == [True, False] and not ptt.high
    assert session.conversation[-1].mode == name


def test_nothing_is_sent_until_the_microphone_is_on(live, monkeypatch):
    from hfmodem.contact.livetalk import LiveOver
    session, _, ptt, audio = live
    on = threading.Event()
    def headset(stop):
        while not on.is_set():
            yield np.zeros(320, np.float32)
            time.sleep(.005)
        for _ in range(8):
            yield tone()
        stop.wait(2)
    session.microphone = headset
    session.speech = None
    ui = Terminal(session)
    ui.key(' ')
    for _ in range(20):
        ui.step()
        time.sleep(.005)
    assert session.live and not ptt.high
    on.set()
    wait_for(lambda: ptt.high, ui)
    ui.key(' ')
    drain(ui, audio)
    event = [json.loads(line) for line in (session.directory / 'events.jsonl').read_text().splitlines()][-1]
    assert event['kind'] == 'sent' and event['mic_peak_db'] == -20.

    monkeypatch.setattr(LiveOver, 'wake_s', .05)
    on.clear()
    ptt.calls.clear()
    session._quiet_since = time.monotonic() - 10
    ui.key(' ')
    with pytest.raises(RuntimeError, match='only silence'):
        wait_for(lambda: session.live is None, ui)
    assert True not in ptt.calls


def test_no_late_key_after_open_failure_or_expiry(live):
    session, _, ptt, _ = live
    def fail(stop):
        raise OSError('no headset')
    session.microphone = fail
    ui = Terminal(session)
    ui.key(' ')
    with pytest.raises(RuntimeError, match='no headset'):
        wait_for(lambda: session.live is None, ui)
    ui.key('k')
    ui.key('\t')
    session.receiving = True
    session.live.approved -= session.APPROVAL_S + 1
    with pytest.raises(RuntimeError, match='waiting'):
        ui.step()
    assert not session.live and True not in ptt.calls


def test_escape_before_tab_and_during_wait_never_keys(live):
    session, _, ptt, _ = live
    ui, requests = typing(live)
    ui.key('a')
    ui.key('\x1b')
    assert not ui.keyboard and session.draft
    session.receiving = True
    ui.key('k')
    ui.key('b')
    ui.key('\t')
    ui.step()
    ui.key('\x1b')
    session.receiving = False
    ui.step()
    assert not requests and not session.live and True not in ptt.calls


def test_keyboard_abort_while_synthesizer_is_busy(live):
    session, _, ptt, _ = live
    ui, _ = typing(live)
    started, release = threading.Event(), threading.Event()
    def blocked(*args, **kwargs):
        started.set()
        release.wait(2)
        return dict(audio=tone(), rate=16000)
    session.speech.request = blocked
    ui.key('a')
    ui.key('\t')
    ui.step()
    assert started.wait(1) and ptt.high
    ui.key('\x03')
    assert not ptt.high
    release.set()
    ui.step()
    assert not session.playing
