# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""First-flight failure paths through real Rig control, with no hardware."""
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

from hfmodem.contact import runtime
from hfmodem.contact.runtime import Session
from hfmodem.contact.radio import raw, verify
from hfmodem.contact.terminal import Terminal
from hfmodem.core.rig import Cat as RealCat, Rig
from hfmodem.core import config
from hfmodem.tests.core.fakerig import FakeRigctld


class FakeCat(RealCat):
    def __init__(self, host=None, port=None):
        super().__init__()
        self.operations_log = []
        self.hz = 14285000
        self.fields = dict(VFO='VFOA', Split='0')
        self.values = dict(VS='0', MD0='C', RT='0', XT='0', GT0='1', SH0='018',
                           RF0='7', IS0='0+0500', NA0='0', PC='020', EX010415='1', EX010416='1', EX010418='1')

    def open(self):
        self.operations_log.append('cat-open')
        self.poisoned = False

    def close(self):
        self.operations_log.append('cat-close')
        super().close()

    def identify(self): return 'FTDX10'
    def emergency_unkey(self): return False
    def freq(self): return self.hz
    def set_freq(self, hz): self.hz = hz
    def ptt_state(self, **kwargs): return False
    def get_conf(self, name, **kwargs): return self.command('\\get_conf ' + name, **kwargs)

    def command(self, command, **kwargs):
        self.operations_log.append(command)
        if command == '\\get_conf ptt_type':
            return 'ptt_type=None\nRPRT 0'
        if command in ('v', 's'):
            key = 'VFO' if command == 'v' else 'Split'
            return f'{key}: {self.fields[key]}\nRPRT 0'
        if command == '\\set_vfo VFOA':
            self.fields['VFO'] = 'VFOA'
            self.values['VS'] = '0'
        elif command.startswith('L AGC '):
            self.values['GT0'] = {0: '0', 2: '1', 3: '3', 5: '2'}[int(command.split()[-1])]
        elif command.startswith('L RFPOWER '):
            self.values['PC'] = f'{round(float(command.split()[-1])*100):03d}'
        elif command.startswith('\\send_raw '):
            mode = command.split()[1]
            assert mode in ('0', ';')
            payload = command.split()[-1].rstrip(';')
            if payload in self.values:
                assert mode == ';', 'readbacks must request a terminated reply'
                return f'send_raw: ; {payload};\nSend raw answer: {payload}{self.values[payload]};\nRPRT 0'
            assert mode == '0', 'setters must not wait for a reply'
            prefix = next((p for p in sorted(self.values, key=len, reverse=True) if payload.startswith(p)), None)
            if prefix:
                if prefix == 'RF0':
                    self.values['SH0'] = '018'
                value = payload[len(prefix):]
                self.values[prefix] = {'1': '6', '2': '7', '4': '9', '5': 'A'}[value] if prefix == 'RF0' else value
            else:
                raise AssertionError(command)
        else:
            raise AssertionError(command)
        return 'RPRT 0'


class FakePtt:
    def __init__(self, port='fake'):
        self.port = port
        self.calls = []
        self.high = None
    def open(self): self.calls.append('open'); self.high = False
    def assert_(self, on): self.calls.append(on); self.high = on
    def sense(self): return self.high
    def release(self): self.assert_(False)


class Audio:
    class CallbackStop(Exception): pass
    class CallbackAbort(Exception): pass
    default = SimpleNamespace(device=(0, 1))
    def __init__(self): self.streams = []; self.checks = []
    def query_devices(self):
        return [dict(name='Rig codec', max_input_channels=1, max_output_channels=1),
                dict(name='Local speakers', max_input_channels=0, max_output_channels=2)]
    def check_input_settings(self, **settings): self.checks.append(('input', settings))
    def check_output_settings(self, **settings): self.checks.append(('output', settings))
    def OutputStream(self, **settings):
        audio = self
        class Stream:
            def __init__(self): self.closed = self.finished = False; self.settings = settings
            def start(self): pass
            def stop(self): pass
            def abort(self): pass
            def close(self): self.closed = True
            def frame(self, status=None):
                try:
                    settings['callback'](np.zeros((1536, 1), np.float32), 1536, None, status)
                except (audio.CallbackStop, audio.CallbackAbort):
                    settings['finished_callback']()
                    self.finished = True
            def play_out(self):
                while not self.finished: self.frame()
        stream = Stream()
        self.streams.append(stream)
        return stream


@pytest.fixture
def live(tmp_path, monkeypatch):
    cfg = config.parse(dict(schema=1, station=dict(mycall='W9SSJ', grid='EN63bb',
        transmit=True, control='local', regulatory='unregulated', because='hardware-free test'),
        rig=dict(model='ftdx10', power_w=20, ptt=dict(port='fake', settle_s=0))), environ={})
    audio = Audio()
    monkeypatch.setitem(sys.modules, 'sounddevice', audio)
    if sys.platform == 'win32':  # real selectors there name a WASAPI endpoint
        names = [device['name'] for device in audio.query_devices()]
        monkeypatch.setattr(runtime, 'pcm_device', lambda name, kind: names.index(name) if name in names else name)
    session = Session(cfg, tmp_path, dial_hz=14285000, input_device='Rig codec', output_device='Rig codec')
    ptt, cat = FakePtt(), FakeCat()
    ptt.open()
    session.rig = Rig(model='ftdx10', cat=cat, ptt=ptt, profile=cfg.profile,
                      control=cfg.station.control, transmit=True, max_key_s=30)
    session.rig.arm(prove_ptt=False)
    session.prepare_audio()
    session.radio_check = lambda: verify(session)
    session.draft = dict(kind='cq', text='CQ', audio=np.ones(1536, np.float32)*.1,
                         duration_s=.032, wav='fake.wav')
    yield session, cat, ptt, audio
    session.close()


@pytest.mark.parametrize('prefix,reply', [
    ('MD0', 'send_cmd: MD0;\nReply: ?;'), ('MD0', 'MD0C; MD08;'),
    ('MD0', 'send_cmd: MD0C;\nRPRT 0'), ('EX010415', 'EX0104161;'),
    ('MD0', 'send_raw: ; MD0C;\nSend raw answer: No answer\nRPRT 0'),
])
def test_echo_missing_and_ambiguous_readback_is_not_verification(prefix, reply):
    with pytest.raises(ValueError, match='readback'):
        raw(SimpleNamespace(command=lambda _: reply), prefix+';', prefix)


@pytest.mark.parametrize('field,value', [('VS', '1'), ('MD0', '2'), ('RT', '1'), ('XT', '1'),
    ('EX010415', '0'), ('EX010416', '0'), ('EX010418', '0'),
    ('PC', '100')])
def test_radio_state_change_prevents_keying(live, field, value):
    session, cat, ptt, audio = live
    cat.values[field] = value
    with pytest.raises(ValueError):
        session.play()
    assert True not in ptt.calls and not audio.streams


@pytest.mark.parametrize('field,value', [('SH0', '011'), ('RF0', '9'), ('NA0', '1'), ('IS0', '0-0300'), ('GT0', '0')])
def test_the_operator_may_change_receive_settings_and_still_send(live, field, value):
    session, cat, ptt, audio = live
    cat.values[field] = value
    session.play()
    assert ptt.high and cat.values[field] == value
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not ptt.high


@pytest.mark.parametrize('waveform,agc', [('norav2', '0'), ('voice', '1')])
def test_agc_is_off_for_digital_voice_and_on_for_speech(live, waveform, agc):
    from consolelib.voice import tune_flight
    from hfmodem.contact.waveforms import select_waveform
    session, cat, ptt, audio = live
    session.waveform = select_waveform(waveform)
    cat.values['GT0'] = '2'
    assert tune_flight(session, cat.hz)['agc_raw'] == cat.values['GT0'] == agc


@pytest.mark.parametrize('cancelled', [False, True])
def test_the_operator_hears_a_draft_as_it_is_sent(live, cancelled):
    session, cat, ptt, audio = live
    heard, events = [], []
    session.speakers = SimpleNamespace(decoded=heard.append, discard=lambda **kw: events.append(len(heard)),
                                       capture=lambda *a: None, close=lambda: None)
    session.draft['speech'] = np.ones(512, np.float32) * .1
    session.play()
    assert len(heard) == 2 and heard[1] is None and events == [0]
    if cancelled:
        session.finish_playback(cancelled=True)
    else:
        audio.streams[-1].play_out()
        Terminal(session).step()
    assert not ptt.high and events == ([0, 2] if cancelled else [0])


@pytest.mark.parametrize('change', ['dial', 'vfo', 'split'])
def test_dial_vfo_or_split_change_prevents_keying(live, change):
    session, cat, ptt, audio = live
    if change == 'dial': cat.hz += 1000
    elif change == 'vfo': cat.fields['VFO'] = 'VFOB'
    else: cat.fields['Split'] = '1'
    with pytest.raises(ValueError): session.play()
    assert True not in ptt.calls and not audio.streams


def test_complete_over_keys_only_on_enter_then_unkeys_and_advances(live):
    session, cat, ptt, audio = live
    terminal = Terminal(session)
    assert True not in ptt.calls
    terminal.key('\n')
    assert audio.streams[-1].settings['device'] == 0
    assert ptt.high and session.contact.state == 'CQ'
    audio.streams[-1].play_out()
    terminal.step()
    assert not ptt.high and session.contact.state == 'LISTEN' and session.draft['kind'] == 'cq'


def test_enter_repeats_exact_cq_and_an_incoming_caller_invalidates_it(live):
    from hfmodem.contact.frame import Over
    session, cat, ptt, audio = live
    terminal = Terminal(session)
    draft = session.draft
    for _ in range(2):
        terminal.key('\n')
        assert session.playing['draft'] is draft and ptt.high
        audio.streams[-1].play_out()
        terminal.step()
        assert session.draft is draft and not ptt.high
    assert len(audio.streams) == 2 and session.pending is None
    terminal.heard_event(dict(kind='heard', recognition=dict(text='KE4QJW'),
        over=Over(de='KE4QJW').record()))
    assert session.draft is None and session.contact.state == 'CONFIRM'
    terminal.key('\n')
    assert len(audio.streams) == 2 and not ptt.high


def test_a_late_buffer_leaves_a_gap_and_the_over_goes_on(live):
    session, cat, ptt, audio = live
    session.play()
    audio.streams[-1].frame('output underflow')
    assert ptt.high and not session.output_done.is_set()
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not ptt.high and session.contact.state == 'LISTEN'
    sent = [json.loads(line) for line in (session.directory / 'events.jsonl').read_text().splitlines()][-1]
    assert (sent['kind'], sent['cancelled'], sent['underruns']) == ('sent', False, 1)


def test_the_card_plays_out_before_it_stops(live):
    session, cat, ptt, audio = live
    session.play()
    stream = audio.streams[-1]
    held = stream.settings['latency']
    played = 0
    while not stream.finished:
        stream.frame(); played += 1536
    assert held == .2 and played >= 1536 + held * 48000


def test_cancelled_stream_callback_cannot_finish_or_modify_new_over(live):
    session, cat, ptt, audio = live
    session.play()
    old = audio.streams[-1]
    session.finish_playback(cancelled=True)
    session.play()
    new_playing = session.playing
    old.frame('stale underflow')
    assert not session.output_done.is_set() and 'audio_status' not in new_playing
    assert ptt.high
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not ptt.high


@pytest.mark.parametrize('preview', [None, 'Rig codec', 0])
def test_preview_cannot_follow_default_or_alias_to_rig(live, preview):
    session, cat, ptt, audio = live
    audio.default = SimpleNamespace(device=(0, 0))
    session.preview_device = preview
    with pytest.raises(ValueError, match='local speakers'): session.play(preview=True)
    assert True not in ptt.calls and not audio.streams


def test_local_preview_never_keys(live):
    session, cat, ptt, audio = live
    session.preview_device = 'Local speakers'
    session.play(preview=True)
    assert audio.streams[-1].settings['device'] == 1 and True not in ptt.calls
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert session.draft and session.contact.state == 'CQ'


def test_receive_failure_blocks_send_even_before_terminal_drains_event(live):
    session, cat, ptt, audio = live
    session._receive_failed(RuntimeError('worker lost'))
    with pytest.raises(ValueError, match='Receive failed'): session.play()
    assert True not in ptt.calls and not audio.streams


def test_capture_device_stops_during_over_and_unkeys_at_next_step(live):
    session, cat, ptt, audio = live
    session.capture = SimpleNamespace(active=True, abort=lambda: None, close=lambda: None)
    session.play()
    session.capture.active = False
    terminal = Terminal(session)
    terminal.step()
    assert not ptt.high and not terminal.receive_ok
    assert session.playing is None and session.pending is None


def test_audio_close_failure_cannot_log_a_completed_contact(live):
    session, cat, ptt, audio = live
    session.play()
    audio.streams[-1].play_out()
    def broken(): raise OSError('codec disconnected')
    audio.streams[-1].stop = broken
    with pytest.raises(OSError): session.finish_playback()
    assert not ptt.high and audio.streams[-1].closed
    assert session.contact.state == 'CQ' and session.draft


def test_shutdown_cleans_models_even_when_capture_abort_fails(live):
    session, cat, ptt, audio = live
    cleaned = []
    def broken(): raise OSError('capture disconnected')
    session.capture = SimpleNamespace(abort=broken, close=lambda: cleaned.append('capture'))
    session.speech = SimpleNamespace(close=lambda: cleaned.append('speech'))
    session.language = SimpleNamespace(close=lambda: cleaned.append('language'))
    with pytest.raises(OSError): session.close()
    assert cleaned == ['capture', 'speech', 'language'] and session.rig is None
    assert not ptt.high


def test_radio_startup_prepares_and_reads_back_without_keying(live, monkeypatch, tools):
    # Run the actual console setup against an actual Rig and fake transports.
    from consolelib import voice
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig = None
    line.high = None
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    voice.radio(session, 14285000)
    assert True not in line.calls and session.rig.dial() == 14285000
    assert line.calls[-1] == 'open' and line.sense() is False
    ready = verify(session)
    assert ready['power_w'] == 20
    assert (ready['width_hz'], ready['roofing_hz'], ready['shift_hz']) == (3000, 3000, 0)


def test_lower_sideband_startup_keeps_exact_requested_phone_dial(live, monkeypatch, tools):
    from consolelib import voice
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig = None
    line.high = None
    session.dial_hz = 7208000
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    voice.radio(session, 7208000)
    assert True not in line.calls
    assert verify(session)['mode'] == 'DATA-L' and cat.hz == 7208000


@pytest.fixture
def radev2(live, monkeypatch, tools):
    """A RADE V2 session on 40 m, its radio set up by the console, with an over ready to send."""
    from consolelib import voice
    from hfmodem.contact.digital_voice import RadeV2Waveform
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig, line.high, session.dial_hz = None, None, 7177000
    session.waveform = RadeV2Waveform()
    session.draft_mode = session.send_mode = session.waveform.name
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    voice.radio(session, 7177000)
    return live


@pytest.mark.parametrize('fixture', ['live', 'radev2'])
def test_phone_privileges_are_checked_before_a_voice_over(fixture, request):
    from hfmodem.core.regulatory.part97 import Part97
    from hfmodem.core.rig import RigError
    session, cat, line, audio = request.getfixturevalue(fixture)
    session.rig.profile = Part97('technician')
    with pytest.raises(RigError, match='phone segments'):
        session.play()
    assert True not in line.calls
    session.rig.profile = Part97('general')
    session.play()
    assert line.high
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not line.high


def test_radev2_is_sent_on_the_upper_sideband_below_10_mhz(radev2):
    session, cat, line, audio = radev2
    ready = verify(session)
    assert ready['mode'] == 'DATA-U' and cat.hz == 7177000 and True not in line.calls
    assert (ready['width_hz'], ready['roofing_hz'], ready['shift_hz']) == (3000, 3000, 500)
    session.send()
    assert line.high and not session.waiting
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not line.high and session.contact.state == 'LISTEN'


@pytest.mark.parametrize('field,value', [('SH0', '010'), ('RF0', '9'), ('IS0', '0+1600'), ('NA0', '1')])
def test_receive_controls_never_block_an_over(radev2, field, value):
    session, cat, line, audio = radev2
    cat.values[field] = value
    session.signal = dict(waveform='radev2', offset_hz=0)
    session.filters.next_read = 0
    assert session.filters.update() == 'The receive filter cuts into this signal.'
    assert not session.filters.update()
    session.send()
    assert line.high and cat.values[field] == value
    audio.streams[-1].play_out()
    Terminal(session).step()
    assert not line.high


def test_filter_waits_for_receive_and_restores_the_panel_on_exit(radev2):
    session, cat, line, audio = radev2
    terminal = Terminal(session)
    cat.values.update(SH0='021', RF0='6')
    before = cat.values.copy()
    cat.operations_log.clear()
    assert terminal.key('u') and 'No signal' in terminal.notice and not cat.operations_log
    session.latest = dict(recognition=dict(signal=dict(waveform='radev2', offset_hz=120)))
    session.send()
    assert line.high
    cat.operations_log.clear()
    assert terminal.key('u') and not cat.operations_log
    audio.streams[-1].play_out()
    terminal.step()
    assert not line.high and cat.values['SH0'] == '013' and cat.values['RF0'] == '7'
    assert session.rx_filter.shift == 100
    session.close()
    assert cat.values == before


def test_listener_filter_and_manual_width_on_screen(radev2):
    from hfmodem.contact.digital_voice import NoraV2Waveform
    session, cat, _, _ = radev2
    session.waveform.modes = {'radev2': session.waveform, 'norav2': NoraV2Waveform()}
    session.signal = dict(waveform='norav2', offset_hz=-100)
    terminal = Terminal(session)
    assert terminal.key('u') and session.rx_filter.shift == -100
    session.signal = dict(waveform='radev2', offset_hz=200)
    assert not session.filters.update()
    assert terminal.key('u') and session.rx_filter.shift == 500
    cat.values.update(SH0='016', IS0='0+0000')
    session.filters.next_read = 0
    terminal.step()
    rows = []
    terminal.draw(SimpleNamespace(erase=lambda: None, refresh=lambda: None, getmaxyx=lambda: (32, 110),
                                  addnstr=lambda y, x, text, *args: rows.append(text)))
    assert any('7.177000 MHz | 2000 Hz' in row for row in rows)


@pytest.mark.parametrize('offset, width', [(0, 1200), (250, 3000)])
def test_retune_checks_the_closed_filter_against_all_listeners(radev2, offset, width):
    from consolelib import voice
    session, cat, _, _ = radev2
    voice.let_tune(session, SimpleNamespace(automatic_drive=False), 9, None)
    session.signal = dict(waveform='radev2', offset_hz=offset)
    session.filters.toggle()
    session.retune(7178000, leave=True)
    assert session.rx_filter.width == width and session.filters.signal() is None


@pytest.mark.parametrize('model', ['ft891', 'ftdx10'])
def test_monitor_speech_filter_keeps_its_low_edge(live, tools, monkeypatch, model):
    from dataclasses import replace
    from hfmodem.core.rigs import RIGS
    from contextlib import nullcontext
    from consolelib import station, voice
    session, cat, _, _ = live
    monkeypatch.setattr(station, 'driver_session', lambda *a, **kw: nullcontext(cat))
    session.cfg = replace(session.cfg, selected_rig=model, resolved_profile=RIGS[model])
    if model == 'ft891':
        cat.values.update(SH0='117', IS0='+0500')
        del cat.values['RF0']
    voice.monitor_filters(session, SimpleNamespace(RIG_PROFILE=RIGS[model]), 9, None)
    session.receiving = True
    session.filters.toggle()
    assert (session.rx_filter.width, session.rx_filter.shift) == (2400, -300)
    session.filters.toggle()
    assert (session.rx_filter.width, session.rx_filter.shift) == (3000, 0)


def test_digital_start_keeps_a_clear_filter_and_opens_a_cut_one(radev2, tools):
    from consolelib.voice import tune_flight
    session, cat, line, _ = radev2
    cat.values.update(SH0='013', IS0='0+0000')
    cat.operations_log.clear()
    assert tune_flight(session, cat.hz)['width_hz'] == 1200
    assert not any('send_raw 0' in cmd for cmd in cat.operations_log)
    cat.values['IS0'] = '0+0500'
    result = tune_flight(session, cat.hz)
    assert (result['width_hz'], result['shift_hz'], result['roofing_hz']) == (4000, 500, 12000)
    assert not line.high


def test_a_waiting_radev2_over_keys_nothing_once_cancelled_or_the_radio_changed(radev2):
    session, cat, line, audio = radev2
    terminal = Terminal(session)
    session.receiving = True
    terminal.key('\n')
    assert session.waiting and True not in line.calls
    terminal.key('\x1b')
    session.receiving = False
    terminal.step()
    assert not session.waiting and session.draft is None and True not in line.calls
    session.draft = dict(kind='cq', text='CQ', audio=np.ones(1536, np.float32)*.1, duration_s=.032, wav='fake.wav')
    cat.values['MD0'] = '8'
    with pytest.raises(ValueError, match='mode changed'):
        session.send()
    assert not session.waiting and True not in line.calls


@pytest.mark.parametrize('stop', ['escape', 'audio'])
def test_a_radev2_over_stopped_midway_lets_the_key_go(radev2, stop):
    session, cat, line, audio = radev2
    session.draft['audio'] = np.ones(48000, np.float32) * .1
    session.send()
    audio.streams[-1].frame()
    assert line.high
    terminal = Terminal(session)
    if stop == 'escape':
        terminal.key('\x1b')
    else:
        audio.streams[-1].settings['finished_callback']()
        terminal.step()
    assert not line.high and session.playing is None and session.contact.state == 'CQ'


def test_missing_daemon_ptt_type_refuses_startup_before_line_open(live, monkeypatch, tools):
    from consolelib import voice
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig = None
    line.high = None
    line.calls.clear()
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    monkeypatch.setattr(cat, 'get_conf', lambda *args, **kwargs: 'RPRT 0')
    with pytest.raises(ValueError, match='does not report its PTT type'):
        voice.radio(session, 7208000)
    assert not line.calls


def test_distro_rigctld_refusing_ptt_type_names_the_pinned_hamlib(live, monkeypatch, tools):
    from consolelib import voice
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig = None
    line.high = None
    line.calls.clear()
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    daemon = FakeRigctld(no_ptt_type=True)
    wire = RealCat(port=daemon.port)
    try:
        wire.open()
        monkeypatch.setattr(cat, 'get_conf', wire.get_conf)
        with pytest.raises(ValueError) as refused:
            voice.radio(session, 7208000)
    finally:
        wire.close()
        daemon.close()
    message = str(refused.value)
    assert message.startswith('hfmodem will not key')
    assert 'does not report its PTT type' in message and 'RPRT -11' in message
    assert 'a475dad9d7c98eec52e7f818104af7b76c7cf41e' in message
    assert 'publish/README.md' in message
    assert not line.calls and not line.high
    assert '+\\get_conf ptt_type' in daemon.log
    assert not any(command.lstrip('+').startswith('T') for command in daemon.log)


def test_band_recall_happens_before_voice_settings_are_applied(live, monkeypatch, tools):
    from consolelib import voice
    from hfmodem.core import rig as core_rig, ptt as core_ptt
    session, cat, line, audio = live
    session.rig.close()
    session.rig = None
    line.high = None
    session.dial_hz = 7208000
    def recall(hz):
        cat.hz = hz
        cat.values.update(MD0='2', GT0='0', SH0='011', RF0='9', NA0='1')
    monkeypatch.setattr(cat, 'set_freq', recall)
    monkeypatch.setattr(core_rig, 'Cat', lambda *args: cat)
    monkeypatch.setattr(core_ptt, 'RtsPtt', lambda *args, **kw: line)
    voice.radio(session, 7208000)
    assert verify(session)['mode'] == 'DATA-L' and True not in line.calls


def test_unsupported_sample_format_fails_before_radio(live, monkeypatch):
    session, cat, line, audio = live
    def unsupported(**kwargs): raise ValueError('48 kHz unsupported')
    monkeypatch.setattr(audio, 'check_output_settings', unsupported)
    with pytest.raises(ValueError, match='48 kHz'): session.prepare_audio()
    assert True not in line.calls


def test_radev2_reports_follow_the_key_and_text_not_the_transcript(radev2, monkeypatch):
    from hfmodem.contact.audio import Segment
    from hfmodem.station.freedv_reporter import Reporter
    import queue
    import json

    session, cat, ptt, audio = radev2
    client = session.reporter = Reporter(call=session.contact.own_call, grid='FN31', dial=session.dial_hz)
    client._out = queue.Queue()
    monkeypatch.setattr(client, 'close', lambda: None)
    session.preview_device = 'Local speakers'
    session.play(preview=True)
    session.finish_playback(cancelled=True)
    assert client._out.empty()
    session.play()
    assert ptt.high and json.loads(client._out.get_nowait()[2:]) == [
        'tx_report', dict(mode='RADEV2', transmitting=True)]
    session.finish_playback(cancelled=True)
    assert not ptt.high and json.loads(client._out.get_nowait()[2:]) == [
        'tx_report', dict(mode='RADEV2', transmitting=False)]
    session.speech = SimpleNamespace(request=lambda *a, **k: dict(text='', probability=1.), close=lambda: None)
    session.language = SimpleNamespace(extract=lambda *a: {}, close=lambda: None)
    for own, text in [(True, 'K0QXZ'), (False, ''), (False, session.contact.own_call), (False, 'K0QXY')]:
        session._decode(Segment(np.zeros(0), own, 0, 1, 1., spectrum=np.zeros(1),
                                signal=dict(text=text, snr_db=3.7)))
    assert json.loads(client._out.get_nowait()[2:]) == [
        'rx_report', dict(callsign='K0QXY', mode='RADEV2', snr=4)]
    assert client._out.empty()


def test_radev2_flight_retunes_with_readback_and_drops_old_draft(radev2, monkeypatch):
    from consolelib import voice
    from hfmodem.station.freedv_reporter import Reporter
    session, cat, line, _ = radev2
    monkeypatch.setattr(Reporter, 'start', lambda self: self)
    monkeypatch.setattr(Reporter, 'close', lambda self: None)
    args = SimpleNamespace(freedv_reporter=True, automatic_drive=False)
    voice.join_reporter(session, args)
    voice.let_tune(session, args, 9, None)
    assert session.reporter.auth['rx_only'] is False
    cat.values['MD0'] = '8'
    session.retune(14236000)
    assert session.dial_hz == cat.hz == 14236000 and verify(session)['mode'] == 'DATA-U'
    assert session.draft is None and True not in line.calls
    cat.fields['Split'] = '1'
    with pytest.raises(ValueError, match='split'):
        session.retune(7177000)
    assert session.dial_hz is None and True not in line.calls
    session.draft = dict(kind='cq', text='CQ')
    with pytest.raises(ValueError, match='verified dial'):
        session.play()
    assert True not in line.calls


def test_draft_mode_controls_keying_and_each_map_sees_only_its_mode(radev2, monkeypatch):
    import json
    import queue
    import time
    from hfmodem.contact.audio import Segment
    from hfmodem.contact.digital_voice import NoraV2Waveform
    from hfmodem.station.freedv_reporter import HamDV, Reporter

    session, cat, ptt, audio = radev2
    session.waveform.modes = dict(radev2=session.waveform, norav2=NoraV2Waveform())
    station = dict(call=session.contact.own_call, grid='FN31', dial=session.dial_hz)
    fd, ham = Reporter(**station), HamDV(**station)
    session.reporters = dict(radev2=fd, norav2=ham)
    for client in session.reporters.values():
        client._out = queue.Queue()
        monkeypatch.setattr(client, 'close', lambda: None)
    session.speech = SimpleNamespace(request=lambda *a, **k: dict(text='', probability=1.), close=lambda: None)
    session.language = SimpleNamespace(extract=lambda *a: {}, close=lambda: None)
    for mode, client, label in [('norav2', ham, 'NORAV2'), ('radev2', fd, 'RADEV2')]:
        session._decode(Segment(np.zeros(0), False, 0, 1, 1., spectrum=np.zeros(1),
                                signal=dict(waveform=mode, text='K0QXY', ended=True, snr_db=2.)))
        assert json.loads(client._out.get_nowait()[2:]) == [
            'rx_report', dict(mode=label, callsign='K0QXY', snr=2)]
        assert fd._out.empty() and ham._out.empty()

    emissions = []
    key = session.rig.key
    def capture(emission, **options):
        emissions.append(emission)
        return key(emission, **options)
    monkeypatch.setattr(session.rig, 'key', capture)
    session.draft['waveform'] = 'norav2'
    session.preview_device = 'Local speakers'
    session.play(preview=True)
    session.finish_playback(cancelled=True)
    assert not emissions and fd._out.empty() and ham._out.empty()
    session.play()
    [emission] = emissions
    assert (emission.technique, emission.designator) == ('norav2', '800HJ2E')
    assert (emission.audio_lo_hz, emission.audio_hi_hz) == (1100, 1900)
    before = time.monotonic()
    session.finish_playback(cancelled=True)
    assert ham.quiet_until >= before + 2
    assert [json.loads(ham._out.get_nowait()[2:]) for _ in range(2)] == [
        ['tx_report', dict(mode='NORAV2', transmitting=state)] for state in (True, False)]
    assert fd._out.empty() and ham._out.empty()
