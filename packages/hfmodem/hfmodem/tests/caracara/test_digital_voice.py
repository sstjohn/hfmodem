# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""All digital voice decoders on the same stream, with the packaged speech nets."""
from dataclasses import replace
from concurrent.futures import Future
import json
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.caracara import checks, speech, weights
from hfmodem.contact.audio import BLOCK, RATE, resample
from hfmodem.contact.digital_voice import DigitalEar, Ear, MODES, ReceiveChain, Speech, net_paths
from hfmodem.contact.runtime import Session, Turn, write_wav
from hfmodem.contact.terminal import Terminal
from hfmodem.contact.waveforms import VoiceWaveform
from hfmodem.core import config
from hfmodem.core.recordings import flac
from hfmodem.station.qsolog import read_adif

from .nora_channels import over
from .simulated import Literal


@pytest.fixture(scope='module')
def pace_nets(tmp_path_factory):
    """Exercise the 14-value interface even with an older hfcaracara."""
    try:
        path = weights.pace_path()
    except FileNotFoundError:
        path = tmp_path_factory.mktemp('nets') / 'pace.npz'
        nets = weights.load(weights.nora_path())
        nets['rx.inp.weight'] = nets['rx.inp.weight'][:, :42]
        for key in ('tx.out.weight', 'tx.out.bias'):
            nets[key] = nets[key][:28]
        np.savez(path, **nets)
    return path


@pytest.fixture(scope='module')
def modes(pace_nets):
    modes = {name: cls() for name, cls in MODES.items()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weights, 'pace_path', lambda: pace_nets)
        for mode in modes.values():
            mode.open_nets(config.Voice())
            mode.modes = modes
    return modes


def said(seconds=6):
    t = np.arange(seconds * speech.RATE) / speech.RATE
    return sum(np.sin(2 * np.pi * k * 120 * t) / k for k in range(1, 20)) * (1 + .85 * np.sin(23 * t))


@pytest.fixture(scope='module')
def audio(modes):
    return {name: mode.condition(said(), speech.RATE, .3, callsign='W9SSJ', grid='EN63bb')
            for name, mode in modes.items()}


def listen(ear, samples, expected):
    found, labels = [], set()
    for i in range(0, len(samples), BLOCK):
        block = samples[i:i + BLOCK]
        found.extend(ear.feed(block, False, (i + len(block)) / RATE))
        signal = ear.signal
        if signal and 'waveform' in signal:
            labels.add(signal['waveform'])
    assert labels == expected
    return found + ear.finish()


@pytest.mark.parametrize('name', MODES)
@pytest.mark.parametrize('late,cut', [(False, False), (True, True)])
def test_one_over_in_either_order(modes, audio, name, late, cut):
    x = audio[name][2 * RATE if late else 0:-RATE if cut else None]
    samples = np.pad(x, (0, 5 * RATE))
    for order in (modes, dict(reversed(modes.items()))):
        [heard] = listen(DigitalEar(order, 240), samples, {name})
        assert heard.signal['waveform'] == name and heard.signal['ended'] != cut
        assert len(heard.spectrum) > 200
        if not cut:
            assert heard.signal['text'] == 'W9SSJ'
            if name in ('norav2', 'pacev1'):
                assert heard.signal['grid'] == 'EN63'
    if name == 'radev2':
        [solo] = listen(Ear(modes[name].receiver, 240), samples, set())
        np.testing.assert_allclose(heard.spectrum, solo.spectrum, atol=1e-6)
    player = Speech(16000)
    rows = player.window(modes[name].receiver, ReceiveChain().block(x[:3 * RATE]))
    assert player.render(rows).std() > .001


def test_a_false_norav2_start_does_not_take_a_radev2_over(modes, audio):
    """K8KA, 7177 kHz, 2026-12-30: 13 dB of RADE V2 played through the NORA V2 net."""
    ear = DigitalEar(modes, 240)
    ear._listeners['norav2'] = SimpleNamespace(
        sounding=True, has_start=True, duration=10., call=None, snr_db=12., feed=lambda x: [])
    x = audio['radev2']
    for i in range(0, 5 * RATE, BLOCK):
        ear.feed(x[i:i + BLOCK], False, i / RATE)
        if i > 3 * RATE:
            assert ear.signal['waveform'] == 'radev2'


def test_second_listener_does_not_cut_a_rade_over_at_a_false_end(modes):
    rate, signal = flac((checks.RECORDINGS / 'pelican.flac').read_bytes())
    x = resample(signal / 128., rate, RATE)
    [found] = listen(DigitalEar(modes, 240), x, {'radev2'})
    assert found.signal['text'] == 'PSE/QSL/VIA/PELICAN/BURO/ZONE/09'


@pytest.mark.parametrize('db,delay,spread,tune', [
    (-8, 0, 0, 150), (-4, 0, 0, -150), (0, 2, 1, -67.8), (-3, 4, 2, 93.1)])
def test_norav2_over_the_held_paths(modes, db, delay, spread, tune):
    x, _ = over(modes['norav2'].receiver.tables, 51, db, delay, spread, tune=tune)
    [found] = listen(DigitalEar(modes, 240), resample(x, 8000, RATE), {'norav2'})
    assert found.signal['ended'] and found.signal['text'] == 'W9SSJ'


def test_change_mode_between_overs(modes, audio):
    x = np.r_[audio['norav2'], np.zeros(RATE), audio['radev2'], np.zeros(RATE), audio['norav2']]
    x = np.r_[x, np.zeros(RATE), audio['pacev1']]
    parts = listen(DigitalEar(modes, 240), x, set(modes))
    assert [part.signal['waveform'] for part in parts] == ['norav2', 'radev2', 'norav2', 'pacev1']
    assert all(a.ended < b.started for a, b in zip(parts, parts[1:]))


@pytest.fixture
def session(tmp_path, modes, monkeypatch):
    monkeypatch.setenv('HFMODEM_RECORDING', 'off')
    cfg = config.parse(dict(schema=1, station=dict(mycall='K1ABC', grid='FN31', control='local',
                       regulatory='unregulated', because='computer only')), environ={})
    live = Session(cfg, tmp_path, waveform='radev2', dial_hz=14236000)
    live.waveform = modes['radev2']
    live.language = Literal()
    def request(operation, **kwargs):
        if operation == 'transcribe':
            return dict(text='This is Whiskey Nine Sierra Sierra Juliett. Over.', probability=.99)
        return dict(audio=said(2), rate=speech.RATE)
    live.speech = SimpleNamespace(request=request, close=lambda: None)
    yield live
    live.close()


def ready(session):
    session.pending.result(timeout=5)
    return session.poll_draft()


@pytest.mark.parametrize('name', ['norav2', 'pacev1'])
def test_reply_override_cq_and_log(session, tmp_path, audio, name):
    label = MODES[name].label
    ui = Terminal(session)
    [heard] = listen(session._ear(), audio[name], {name})
    session._decode(heard)
    ui.step()
    assert session.latest['waveform'] == name
    session.select_partner('W9SSJ')
    ui.key('b')
    draft = ready(session)
    assert draft['waveform'] == name
    session._approved_at = 1.
    ui.key('x')
    assert not session.waiting
    if name == 'norav2':
        assert ready(session)['waveform'] == 'pacev1'
        ui.key('x')
    changed = ready(session)
    assert changed['waveform'] == 'radev2' and changed['text'] == draft['text']
    ui.key('x')
    if name == 'pacev1':
        assert ready(session)['waveform'] == 'norav2'
        ui.key('x')
    assert ready(session)['waveform'] == name
    session.log_contact()
    [row] = read_adif((tmp_path / 'contacts.adi').read_text())
    assert row['MODE'] == 'DIGITALVOICE' and row['COMMENT'] == label and 'SUBMODE' not in row
    assert json.loads((tmp_path / 'contacts.jsonl').read_text())['comment'] == label
    assert f'{label} W9SSJ EN63' in (tmp_path / 'transcript.txt').read_text()
    ui.key('c')
    assert ready(session)['waveform'] == 'radev2'
    session.select_partner('K5TMH')
    ui.key('b')
    assert ready(session)['waveform'] == 'radev2'


def test_mode_key_without_a_draft(session):
    ui = Terminal(session)
    session.last_heard_mode = 'radev2'
    ui.key('x')
    assert session.pending is None and session.reply_mode() == 'norav2' and 'NORA V2' in ui.notice
    ui.key('c')
    assert ready(session)['waveform'] == 'norav2'
    session.heard_modes['K5TMH'] = 'radev2'
    session.select_partner('K5TMH')
    assert session.reply_mode() == 'radev2'


@pytest.mark.parametrize('typed,hz', [('14.236', 14236000), ('7177', 7177000), ('7177.5', 7177500), ('14,240', 14240000)])
def test_frequency_key_leaves_an_over_and_keeps_its_words(session, modes, typed, hz):
    tuned = []
    ui = Terminal(session)
    with pytest.raises(ValueError, match='no radio'):
        ui.key('g')
    session.tune_radio = tuned.append
    session.receiving = True
    session.running = SimpleNamespace(turn=Turn('2026-12-30T16:00:00+00:00', 'radev2', 'W6GOK', text='Calling CQ'))
    with pytest.raises(ValueError, match='Wait'):
        session.retune(hz)
    # The words of the over before are still being read.
    session._final = Future()
    for key in ['g', *typed, '\n']:
        ui.key(key)
    ui.step()
    assert not tuned and 'Going to' in ui.notice
    session._final.set_result(None)
    ui.step()
    assert tuned == [hz] and session.dial_hz == hz and not session.receiving and ui.dial is None
    assert session.conversation[-1].text == 'Calling CQ' and 'Tuned to' in ui.notice


def test_a_mistyped_frequency_stays_in_the_editor(session):
    ui = Terminal(session)
    session.tune_radio = lambda hz: pytest.fail('tuned')
    for key in 'g142x':
        ui.key(key)
    with pytest.raises(ValueError, match='14.236'):
        ui.key('\n')
    assert ui.editor['value'] == '142x' and ui.dial is None


def test_replay_late_without_the_id_or_end(session, tmp_path, audio):
    session.speech.request = lambda *a, **k: dict(text='', probability=0.)
    session.replay = tmp_path / 'over.wav'
    session.monitor = True
    write_wav(session.replay, audio['norav2'][2 * RATE:-RATE])
    session._replay()
    event = session.events.get_nowait()
    assert event['kind'] == 'heard' and event['waveform'] == 'norav2'
    assert not event['recognition']['signal']['ended']
    assert session.events.get_nowait()['kind'] == 'replay_done'
    Terminal(session).heard_event(event)
    assert not event['over'] and session.reply_mode() == 'norav2'
    session.select_partner('W9SSJ')
    assert session.reply_mode() == 'norav2'
    played = []
    session.speakers = SimpleNamespace(replay=played.append, close=lambda: None)
    session.replay_heard()
    assert played[0] is event['spectrum']


def test_pause_identifies_a_live_station_before_a_lost_end(session, modes):
    calls = []
    session.reporters['norav2'] = SimpleNamespace(heard=lambda call, snr: calls.append(call), close=lambda: None)
    voice = np.r_[said(2), np.zeros(speech.RATE), said(3)]
    tx = modes['norav2'].condition(voice, speech.RATE, .3, callsign='W9SSJ', grid='EN63bb')
    samples = np.pad(tx[:-RATE], (0, 3 * RATE))
    def blocks():
        for i in range(0, len(samples), BLOCK):
            if i + BLOCK >= len(samples):
                session.stop.set()
            yield samples[i:i + BLOCK], False, (i + BLOCK) / RATE, None
    stream = blocks()
    session.blocks = SimpleNamespace(get=lambda timeout: next(stream))
    session._receive()
    assert not session.receive_failure and calls[0] == '' and calls[-1] == 'W9SSJ'
    event = session.events.get_nowait()
    assert event['waveform'] == 'norav2' and not event['recognition']['signal']['ended']
    assert event['recognition']['signal']['grid'] == 'EN63'


def test_radev2_runs_without_the_nora_nets(tmp_path, monkeypatch):
    def absent():
        raise FileNotFoundError('NORA V2 needs its trained nets.')
    monkeypatch.setattr(weights, 'nora_path', absent)
    monkeypatch.setattr(weights, 'pace_path', absent)
    monkeypatch.setattr(VoiceWaveform, 'open_modem', lambda *a: None)
    wave = MODES['radev2']()
    wave.open_modem(config.Voice(), tmp_path)
    assert list(wave.modes) == ['radev2'] and 'Listening without NORA V2' in wave.notice
    assert list(net_paths(config.Voice(), 'radev2')) == ['radev2']
    [heard] = listen(wave.ear(240), wave.condition(said(), speech.RATE, .3, callsign='W9SSJ'), {'radev2'})
    assert heard.signal['text'] == 'W9SSJ'
    with pytest.raises(FileNotFoundError):
        MODES['norav2']().open_modem(config.Voice(), tmp_path)


def test_mid_over_call_and_current_reports(session, modes):
    reports = []
    for name in modes:
        session.reporters[name] = SimpleNamespace(
            heard=lambda call, snr, mode=name: reports.append((mode, call, snr, at)), close=lambda: None)
    spots = []
    session.spots = spots.append
    wave = modes['radev2']
    tx = wave.condition(said(16), speech.RATE, .3, callsign='W9SSJ')
    samples = tx[round(1.73 * RATE):].copy()
    tail = samples[8 * RATE:]
    tail += np.random.default_rng(31).normal(0, tail.std(), len(tail))
    samples = np.pad(samples, (0, 4 * RATE))
    ear = session._ear()
    for i in range(0, len(samples), BLOCK):
        at = (i + BLOCK) / RATE
        for segment in ear.feed(samples[i:i + BLOCK], False, at):
            session._decode(segment)
        if ear.signal:
            session._report(ear.signal, at)
        if 6 < at < 7:
            assert ear.signal['text'] == 'W9SSJ' and len(reports) == 1
            assert not session.latest and session.events.empty()
    assert session.events.get_nowait()['recognition']['signal']['text'] == 'W9SSJ'
    assert 2 <= len(reports) <= 3
    assert {(s.call, s.mode, s.frequency_hz) for s in spots} == {('W9SSJ', 'FREEDV', session.dial_hz)}
    assert modes['norav2'].spot(dict(text='K1ABC', grid='FN31', snr_db=-3.), 14236000, 1.).grid == 'FN31'
    assert all((mode, call) == ('radev2', 'W9SSJ') for mode, call, _, _ in reports)
    assert reports[1][2] < reports[0][2] and reports[1][3] - reports[0][3] >= 5


def test_nora_start_alone_cannot_claim_rade(modes, audio):
    ear = DigitalEar(modes, 240)
    nora = ear._listeners['norav2']
    for i in range(0, 3 * RATE, BLOCK):
        ear.feed(audio['radev2'][i:i + BLOCK], False, i / RATE)
        if nora.sounding:
            nora._lock = replace(nora._lock, start=True)
        assert not ear.signal or ear.signal['waveform'] == 'radev2'
    assert nora.has_start and ear.signal['waveform'] == 'radev2'


@pytest.mark.parametrize('name', MODES)
def test_only_the_whole_over_reaches_the_contact(session, modes, name, tmp_path):
    requests = []
    def recognize(action, spectrum, **kwargs):
        requests.append(len(spectrum))
        return dict(text='This is K5TMH. Say again.' if len(spectrum) < 1100 else 'Finished.', probability=.99)

    session.speech.request = recognize
    voice = np.r_[said(3), np.zeros(speech.RATE), said(9)]
    tx = modes[name].condition(voice, speech.RATE, .3, callsign='W9SSJ', grid='EN63bb')
    ear = session._ear()
    for i in range(0, 11 * RATE, BLOCK):
        assert not ear.feed(tx[i:i + BLOCK], False, (i + BLOCK) / RATE)
        session.signal = ear.signal
        if session.signal:
            session._progress(ear)
        if session._reading:
            session._reading.result(timeout=3)
        if requests:
            assert session.running.turn.text == 'This is K5TMH. Say again.'
            assert not session.contact.partner and not session.pending and not session.history
            assert session.events.empty() and not session.conversation
            assert not (tmp_path / 'events.jsonl').exists()
            break
    assert requests and i < 7 * RATE
    for j in range(i + BLOCK, len(tx), BLOCK):
        for segment in ear.feed(tx[j:j + BLOCK], False, (j + BLOCK) / RATE):
            session._decode(segment)
    for segment in ear.finish():
        session._decode(segment)
    assert session.running is None and len(requests) == 2
    [turn] = session.conversation
    assert (turn.mode, turn.call, turn.text) == (name, 'W9SSJ', 'Finished.')
    assert session.events.get_nowait()['content_text'] == 'Finished.'
    for path in ('events.jsonl', 'transcript.txt', 'over-001.json'):
        log = (tmp_path / path).read_text()
        assert 'Finished.' in log and 'Say again' not in log


def test_noise_has_no_words_or_spoken_caller(session, tmp_path):
    from hfmodem.contact.audio import Segment
    session.speech.request = lambda *a, **k: dict(text='K5TMH. Thank you.', probability=.0003,
                                                 words=[dict(word='K5TMH')])
    session._decode(Segment(np.zeros(0), False, 1, 2, 1., spectrum=np.zeros((100, 80)),
                            signal=dict(text='', snr_db=-9.)))
    event = session.events.get_nowait()
    assert not event['calls'] and not event['over'] and not event['content_text']
    assert event['recognition']['words'] == [] and event['recognition']['signal']['snr_db'] == -9
    assert 'K5TMH' not in (tmp_path / 'events.jsonl').read_text()


@pytest.mark.parametrize('name', MODES)
@pytest.mark.parametrize('db', [-3, -6])
def test_weak_late_entry_uses_only_the_transmitted_mode(modes, audio, name, db):
    samples = audio[name][round(1.827 * RATE):-RATE]
    noise = np.random.default_rng(1).normal(size=len(samples))
    level = samples.std() * np.sqrt(RATE / 6000) * 10 ** (-db / 20)
    ear = DigitalEar(modes, 240)
    labels = set()
    for i in range(0, len(samples) - BLOCK, BLOCK):
        ear.feed(samples[i:i + BLOCK] + level * noise[i:i + BLOCK], False, (i + BLOCK) / RATE)
        if ear.signal:
            labels.add(ear.signal['waveform'])
    assert labels == {name}


def test_nora_id_expires_before_the_next_over(modes, audio):
    ear = DigitalEar(modes, 240)
    [heard] = ear.feed(np.r_[audio['norav2'], np.zeros(RATE)], False, 12.)
    assert heard.signal['text'] == 'W9SSJ'
    ear.feed(audio['radev2'][:round(.7 * RATE)], False, 12.7)
    assert ear.signal and ear.signal['waveform'] == 'radev2'


def test_final_read_replaces_the_running_turn_without_blocking_rx(session, audio):
    import threading
    from hfmodem.contact.runtime import Running
    entered, release = threading.Event(), threading.Event()

    def recognize(action, **values):
        entered.set()
        assert release.wait(5)
        return dict(text='All done.', probability=.98)

    session.speech.request = recognize
    session.thread = SimpleNamespace(join=lambda timeout: None)
    session.running = Running('radev2')
    session.running.turn.text = 'In progress'
    session.running.turn.sections = 1
    [segment] = listen(session._ear(), audio['radev2'], {'radev2'})
    try:
        session._decode(segment)
        assert entered.wait(2)
        assert session.running is None and session.events.empty()
        assert session.conversation[0].text == 'In progress'
        ear = session._ear()
        assert not ear.feed(audio['norav2'][:2 * RATE], False, 2.)
        assert ear.signal['waveform'] == 'norav2'
        session.signal = ear.signal
        session._progress(ear)
        assert session.running.turn.mode == 'norav2'
    finally:
        release.set()
    session._final.result(timeout=3)
    [turn] = session.conversation
    assert turn.text == 'All done.' and not session.running.turn.text
    assert session.events.get_nowait()['running_sections'] == 1


def test_third_listener_cannot_take_an_identified_over(modes, audio):
    from hfmodem.contact.digital_voice import DigitalWaveform

    class Other(DigitalWaveform):
        name = 'other'

        def listener(self, longest_s):
            return SimpleNamespace(sounding=False, call=None, feed=lambda samples: [], finish=lambda: [])

    for name in ('radev2', 'norav2'):
        ear = DigitalEar(dict(modes, other=Other()), 240)
        parts = []
        for i in range(0, len(audio[name]), BLOCK):
            parts += ear.feed(audio[name][i:i + BLOCK], False, (i + BLOCK) / RATE)
            if ear.signal and ear.signal['text']:
                ear._listeners['other'].sounding = True
                assert ear.signal['waveform'] == name
        [part] = parts + ear.finish()
        assert part.signal['waveform'] == name and part.signal['text'] == 'W9SSJ'


def test_only_readable_words_keep_an_unconfirmed_speech_lock(session, tmp_path):
    from hfmodem.contact.audio import Segment
    samples = said(2).astype(np.float32)
    segment = Segment(samples, False, 1., 3., 1., signal=dict(
        waveform='norav2', text='', snr_db=-4., tentative=True))

    def recognize(action, audio, rate, **kwargs):
        assert action == 'transcribe' and rate == 16000
        np.testing.assert_allclose(audio, samples, atol=1e-7)
        return dict(text='Hello.', probability=probability)

    session.speech.request = recognize
    probability = .01
    session._decode(segment)
    assert not session.conversation and session.events.empty() and not (tmp_path / 'events.jsonl').exists()
    probability = .99
    session._decode(segment)
    [turn] = session.conversation
    assert turn.text == 'Hello.'
    event = session.events.get_nowait()
    assert event['rate'] == 16000 and event['audio'] is samples


def test_older_package_keeps_both_listeners(tmp_path, monkeypatch):
    for path in (weights.place(), weights.nora_path()):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(weights, '_installed', lambda: tmp_path / 'caracara.npz')
    monkeypatch.setattr(VoiceWaveform, 'open_modem', lambda *a: None)
    wave = MODES['norav2']()
    wave.open_modem(config.Voice(), tmp_path)
    assert set(wave.modes) == set(net_paths(config.Voice(), 'norav2')) == {'radev2', 'norav2'}
    assert wave.notice == 'PACE V1 needs its trained nets. Run pip install --upgrade hfcaracara'
    with pytest.raises(FileNotFoundError, match='pip install --upgrade hfcaracara'):
        MODES['pacev1']().open_modem(config.Voice(), tmp_path)
