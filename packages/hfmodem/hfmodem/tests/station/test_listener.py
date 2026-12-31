# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from hfmodem.contact.chat_geometry import FORMS, TransmitForm, modem_caps
from hfmodem.contact.chat_channels import Channel
from hfmodem.contact.chat_roam import builtin
from hfmodem.contact.vchat import Heard
from hfmodem.core.audio import Block
from hfmodem.core.config import Listener as ListenerConfig, Station
from hfmodem.core.regulatory import Control, profile
from hfmodem.station.arbiter import Refused, TxArbiter
from hfmodem.station.listener import Burst, Host, Listener, MODES


class Audio:
    def __init__(self):
        self.samples = 0
        self.lanes = []

    def subscribe(self, lane, **kwargs):
        self.lanes.append(lane)
        return lane

    def unsubscribe(self, lane):
        self.lanes.remove(lane)

    def feed(self, samples):
        for lane in self.lanes:
            lane.push(Block(0., self.samples, samples))
        self.samples += len(samples)


class Arbiter(TxArbiter):
    def __init__(self, audio, rig):
        super().__init__(audio, rig)
        self.requests = []
        self.keys = self.max_keys = 0
        self.entered, self.finish = threading.Event(), threading.Event()
        self.finish.set()

    def _ensure_supervisor(self):
        pass

    def _send(self, request, flight):
        self._policy(request)
        request.admit()
        self.requests.append(request)
        self.keys += 1
        self.max_keys = max(self.max_keys, self.keys)
        self.entered.set()
        try:
            assert self.finish.wait(2)
            return len(self.requests)
        finally:
            self.keys -= 1


@pytest.fixture
def listener(monkeypatch, request):
    audio = Audio()
    rig = SimpleNamespace(hz=0)
    rig.dial = lambda: rig.hz
    station = SimpleNamespace(audio=audio, rig=rig,
                              cfg=SimpleNamespace(declared_power_w=None, station=Station(),
                                                  listener=ListenerConfig(3., answer_bw=getattr(request, 'param', None))),
                              lanes={mode: SimpleNamespace(active=False) for mode in MODES})
    station.arbiter = Arbiter(audio, rig)
    commands = {mode: [] for mode in MODES}
    events = {mode: [] for mode in MODES}
    resets = []
    def drain(mode):
        items, events[mode] = events[mode], []
        return items
    hosts = {mode: Host(commands[mode].append, lambda mode=mode: drain(mode),
                        retuned=lambda mode=mode: resets.append(mode)) for mode in MODES}
    def tune(station, hz, *, retuned, **kwargs):
        station.rig.hz = hz
        retuned()
        if report := kwargs.get('report_filter'):
            report(3000)
        return {'verified': True}
    monkeypatch.setattr('hfmodem.station.listener.tune', tune)
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (False, [], -1.))
    warnings = []
    item = Listener(station, hosts, mycall='W9SSJ', warn=warnings.append, clock=lambda: 10.)
    item.channel = builtin('vchat20')
    item.caps = modem_caps(item.channel)
    item.commands, item.events, item.resets, item.warnings = commands, events, resets, warnings
    yield item
    item.close()
    assert audio.lanes == []


BURST = Burst(np.ones(120, np.float32), 12000)


def test_js8_announcement_records_keying_and_reports_a_card_miss(listener, monkeypatch):
    from hfmodem.station.arbiter import MissedIndex
    keys = []
    station = listener.station
    station.audio.sample_now = lambda: 48000
    station.slot_key = lambda at, due: keys.append((at, due))
    burst = replace(BURST, at=72000)
    channel = builtin('varac40')
    listener.send('js8', channel, 11, burst)
    request, = station.arbiter.requests
    request.on_ptt(True)
    request.on_ptt(False)
    assert len(keys) == 1 and keys[0][0] == 72000

    def miss(request):
        raise MissedIndex("missed", 1200)

    monkeypatch.setattr(station.arbiter, 'submit', miss)
    with pytest.raises(MissedIndex, match='too late by 25 ms'):
        listener.send('js8', channel, 11, burst)


def test_enter_caps_every_modem_and_keeps_all_lanes_live(listener):
    channel = builtin('varac40')
    assert listener.enter(channel) == ()
    assert listener.station.rig.dial() == channel.calling_hz
    assert listener.commands == {'vara': ['LISTEN OFF', 'BW500MAX2750'],
                                 'aether': ['LISTEN OFF', 'BW500'],
                                 'pactor': ['CONTYPE 0', 'MYLEVEL 1'],
                                 'ardop': ['LISTEN FALSE', 'ARQBW 500MAX'],
                                 'mercury': ['LISTEN OFF', 'BW500'], 'data2g': ['LISTEN OFF', 'BW500'],
                                 'ion': ['LISTEN OFF'], 'modem73': ['LISTEN OFF'], 'ohf2800': ['LISTEN OFF', 'BW500'],
                                 'js8': ['LISTEN FALSE'], 'rpr': ['LISTEN OFF', 'BW500'],
                                 'packet': ['LISTEN OFF', 'BW500'],
                                 'sitor': ['LISTEN FALSE'], 'sabir': ['LISTEN FALSE', 'BW500']}
    assert set(listener.resets) == set(MODES)
    assert not listener.station.arbiter.parked
    assert set(listener.station.lanes) == set(MODES)


@pytest.mark.parametrize('listener', [500, 2300], indirect=True)
def test_every_answer_on_a_wide_channel(listener):
    from hfmodem.station.listener import Service
    listener.register(Service('chat', lambda link: None))
    limit = listener.config.answer_bw
    wide = replace(builtin('pchat20'), slot_width_hz=3000, spacing_hz=3000)
    listener.enter(wide)
    assert listener.caps == {
        'vara': 'BW2750', 'pactor': 2, 'ion': None, 'modem73': None, 'ohf2800': 'BW500', 'js8': 50,
        'rpr': 'BW500', 'packet': 'BW500', 'sitor': 500,
        'ardop': '500MAX' if limit == 500 else '2000MAX',
        'mercury': f'BW{limit}', 'data2g': f'BW{limit}', 'aether': f'BW{limit}',
        'sabir': 'BW500' if limit == 500 else 'BW1500'}
    assert f'BW2750MAX{limit}' in listener.commands['vara']
    assert 'MYLEVEL 2' in listener.commands['pactor']
    assert 'ARQBW ' + listener.caps['ardop'] in listener.commands['ardop']
    assert listener.caps['sabir'] in listener.commands['sabir']
    restarted = []
    listener.add('sabir', Host(restarted.append, lambda: ()))
    assert restarted[0] == listener.caps['sabir']
    listener.answer(False)
    listener.answer(True)
    listener.enter(builtin('vchat40'))
    assert listener.caps['pactor'] == 2
    assert listener.caps['ardop'] == '500MAX'
    assert listener._armed == {mode: mode not in ('ion', 'modem73') for mode in listener.hosts}
    assert 'LISTEN ON' not in listener.commands['ion']
    assert 'LISTEN ON' not in listener.commands['modem73']
    assert len([line for line in listener.warnings if 'MODEM73' in line]) == 1
    assert len([line for line in listener.warnings if 'Ion HF' in line]) == 1


@pytest.mark.parametrize('listener', [2300], indirect=True)
def test_narrower_settings_and_band_rules_still_apply(listener):
    from hfmodem.core.config import ProtocolConfig
    cfg = listener.station.cfg
    cfg.protocols = {'ardop': ProtocolConfig(bandwidth='500MAX'), 'mercury': ProtocolConfig(bandwidth='500'),
                     'pactor': ProtocolConfig(options={'mylevel': 1})}
    cfg.profile, cfg.control = profile('part97', licence='extra'), Control.AUTOMATIC
    listener.vara_bandwidth = 2750
    listener.enter(builtin('pchat40'))
    assert listener.caps['ardop'] == '500MAX' and listener.caps['mercury'] == 'BW500'
    assert listener.caps['pactor'] == 1
    listener._tune(7_103_000, 500)
    listener._tune(7_102_000, 500)
    assert listener.commands['vara'][-2:] == ['BW2750MAX500', 'BW2750MAX2300']


def test_ardop_2400_is_explicit_and_the_agreed_width_is_shown(listener):
    from hfmodem.contact.chat_channels import widths
    assert widths('ardop') == (200, 500, 1000, 2000, 2400)
    from hfmodem.core.config import ProtocolConfig
    listener.station.cfg.protocols = {'ardop': ProtocolConfig(bandwidth='2400MAX')}
    listener.enter(builtin('pchat40'))
    assert listener.commands['ardop'][-1] == 'ARQBW 2400MAX'
    listener._line('ardop', 'BW 2000')
    assert listener.warnings[-1] == 'ARDOP Burst at 2000 Hz'
    listener.enter(builtin('vchat40'))
    assert listener.commands['ardop'][-1] == 'ARQBW 500MAX'


def test_a_wide_channel_lifts_the_level_a_narrow_one_set(listener):
    listener.enter(builtin('vchat40'))
    assert listener.commands['pactor'][-1] == 'MYLEVEL 1'
    assert listener.enter(builtin('pchat40')) == ()
    assert listener.commands['pactor'][-1] == 'MYLEVEL 4'
    assert listener.caps == {'vara': 'BW2300', 'pactor': 4, 'ardop': '2000MAX', 'mercury': 'BW2300',
                             'data2g': 'BW1200', 'aether': 'BW500', 'ion': None, 'modem73': None, 'ohf2800': 'BW500', 'js8': 50, 'rpr': 'BW500',
                             'packet': 'BW500', 'sitor': 500, 'sabir': 'BW1500'}


@pytest.mark.parametrize('dial, control, power, limit', [
    (7_103_000, 'automatic', None, 500), (7_103_000, 'local', None, 2750),
    (7_102_000, 'automatic', None, 2750), (7_103_000, 'automatic', 9000., 2750)])
def test_vara_answers_no_wider_than_the_band_rules_allow(listener, dial, control, power, limit):
    """The automatic-control segment ends at 7105 kHz, where only the 500 Hz answer still fits;
    a power refusal is no matter of width and leaves the setting."""
    vars(listener.station.cfg).update(profile=profile('part97', licence='extra'), control=Control(control),
                                      declared_power_w=power)
    warnings = listener.enter(replace(builtin('pchat40'), dial_hz=dial, calling_hz=dial))
    assert listener.commands['vara'][-1] == f'BW2300MAX{limit}' and listener.caps['vara'] == 'BW2300'
    assert warnings == (() if limit == 2750 else (
        'VARA answers up to 500 Hz here under the band rules. Calls stay at 2300 Hz.',))


def test_vara_host_without_separate_answer_width_gets_the_call_width(listener):
    def command(line):
        listener.commands['vara'].append(line)
        return 'WRONG' if 'MAX' in line else 'OK'
    listener.hosts['vara'] = replace(listener.hosts['vara'], command=command)
    listener.enter(builtin('pchat40'))
    assert listener.commands['vara'][-2:] == ['BW2300MAX2750', 'BW2300']
    vars(listener.station.cfg).update(profile=profile('part97', licence='extra'), control=Control('automatic'))
    warnings = listener.enter(replace(builtin('pchat40'), dial_hz=7_103_000, calling_hz=7_103_000))
    assert listener.commands['vara'][-2:] == ['BW2300MAX500', 'BW500']
    assert listener.caps['vara'] == 'BW500'
    assert warnings == ('VARA calls and answers at 500 Hz here under the band rules.',)
    listener._tune(7_102_000, 500)
    assert listener.commands['vara'][-2:] == ['BW2300MAX2750', 'BW2300']
    assert listener.vara_call_width == 2300


def test_a_slot_retune_changes_only_the_vara_answer_limit(listener):
    vars(listener.station.cfg).update(profile=profile('part97', licence='extra'), control=Control('automatic'))
    listener.vara_bandwidth = 2750
    listener.enter(replace(builtin('vchat40'), dial_hz=7_102_000, calling_hz=7_102_000))
    listener._tune(7_103_000, 500)
    assert listener.vara_answer_max == 500
    assert 'Calls stay at 2750 Hz' in listener.warnings[-1]
    listener._tune(7_102_000, 500)
    assert listener.commands['vara'][-3:] == ['BW2750MAX2750', 'BW2750MAX500', 'BW2750MAX2750']
    assert listener.vara_answer_max == 2750


@pytest.mark.parametrize('form', ['p1-unproto-200', 'vara-500-cq', '4FSK.500.100'])
def test_busy_test_uses_requested_extent_and_slot(listener, monkeypatch, form):
    channel = builtin('varac40')
    checked = []
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy',
                        lambda samples, rate, *, band: (checked.append((rate, band)) or (False, [], -1.)))
    result = listener.send(form, channel, 11, BURST)
    expected = tuple(1500 + edge for edge in FORMS[form].extent_hz)
    assert checked == [(48000, expected)]
    assert result.end == 1 and result.warnings == ()
    request, = listener.station.arbiter.requests
    assert request.protocol == FORMS[form].protocol
    assert request.emission.dial_hz == dict(channel.slot_dials)[11]
    assert (request.emission.audio_lo_hz, request.emission.audio_hi_hz) == expected


def test_an_id_for_a_dial_already_left_neither_tunes_nor_keys(listener):
    channel = builtin('pchat20')
    listener.enter(channel)
    form = TransmitForm('Morse ID', 'ident', 150, (-875, -725))
    with pytest.raises(Refused, match='moved'):
        listener.send(form, channel, 'hz:14117500', BURST, override=True)
    assert listener.station.rig.dial() == 14_120_000
    assert not listener.station.arbiter.requests


def test_override_warns_before_keying_on_busy_extent(listener, monkeypatch):
    channel = builtin('varac40')
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (True, [], 4.))
    assert listener.send('p1-unproto-100', channel, 0, BURST).end is None
    assert not listener.station.arbiter.requests
    def warning(text):
        assert not listener.station.arbiter.keys
        listener.warnings.append(text)
    listener.warn = warning
    result = listener.send('p1-unproto-100', channel, 0, BURST, override=True)
    assert result.end == 1 and len(result.warnings) == 1
    assert result.warnings[0] == 'heard something on 1305-1695 Hz, 4 dB over the busy level; sending anyway'


@pytest.mark.parametrize('seconds, said', [
    (1, "haven't listened on 1305-1695 Hz long enough yet; not sent"),
    (4, 'the receiver is silent, so 1305-1695 Hz was not measured; not sent')])
def test_a_channel_with_nothing_measured_says_why(listener, monkeypatch, seconds, said):
    channel = builtin('varac40')
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (True, [], 0.))
    listener.enter(channel)
    listener.station.audio.feed(np.zeros(48000 * seconds, np.float32))
    assert listener.send('p1-unproto-100', channel, 0, BURST).warnings == (said,)


def test_ceiling_warning_can_be_overridden(listener):
    result = listener.send('p4-wide', builtin('varac40'), 0, BURST, override=True)
    assert result.end == 1
    assert any('Hz wide' in warning and warning.endswith('; sending anyway') for warning in result.warnings)


def test_operator_can_tune_and_send_on_an_out_of_band_generated_slot_after_warning(listener, monkeypatch):
    channel = Channel('edge20', 'vara', 20, 14_347_000, 14_347_000, 'vchat')
    tune = listener._tune

    def warned_tune(dial, width, **kwargs):
        if dial == 14_350_750:
            assert any('band edge:' in w and '14350750' in w for w in listener.warnings)
        return tune(dial, width, **kwargs)
    monkeypatch.setattr(listener, '_tune', warned_tune)
    result = listener.send('4FSK.500.100', channel, 15, BURST, override=True)
    assert listener.station.rig.dial() == 14_350_750
    assert result.end == 1
    assert result.warnings == tuple(listener.warnings)
    assert len(result.warnings) == 1


def test_simultaneous_sends_use_one_existing_arbiter(listener):
    channel = builtin('varac40')
    listener.enter(channel)
    arbiter = listener.station.arbiter
    arbiter.finish.clear()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(listener.send, 'p1-unproto-100', channel, 0, BURST)
        assert arbiter.entered.wait(1)
        second = pool.submit(listener.send, '4FSK.500.100', channel, 0, BURST)
        arbiter.finish.set()
        assert first.result().end == 1
        assert second.result().end == 2
    assert arbiter.max_keys == 1


def test_another_lane_cannot_key_while_listener_sends(listener):
    listener.enter(builtin('varac40'))
    arbiter = listener.station.arbiter
    with arbiter.try_hold() as held:
        assert held
        with pytest.raises(Refused, match='transmitter busy'):
            listener.send('p1-unproto-100', listener.channel, 0, BURST, override=True)
    assert arbiter.max_keys == 0


def test_all_hosts_feed_one_heard_book_with_mode_channel_slot_and_time(listener):
    listener.enter(builtin('varac40'))
    for mode in MODES:
        listener.events[mode].append(('heard', Heard(42, 'K1ABC', 11, 500, None, 0)))
    listener.poll()
    assert [entry.n for entry in listener.heard] == list(range(1, len(MODES) + 1))
    assert [entry.observation.protocol for entry in listener.heard] == list(MODES)
    assert all(entry.observation.channel == listener.channel.id and entry.slot == 11
               and entry.at == 10 for entry in listener.heard)


def test_a_packet_beacon_is_listed_once_with_its_text_and_path(listener):
    listener.enter(builtin('varac40'))
    listener.events['rpr'] += [('ui', ('K1ABC-9', 'N0DIG', 'Hello')), ('ui', ('K1ABC-9', 'N0DIG*', 'Hello')),
                               ('ui', ('N1ABC', '', 'QRV'))]
    listener.poll()
    assert [(e.call, e.via, e.beacon, e.observation.form, e.observation.frame_kind) for e in listener.heard] == [
        ('K1ABC-9', 'N0DIG', True, 'via N0DIG: Hello', 'beacon'), ('N1ABC', '', True, 'QRV', 'beacon')]


def test_capture_discards_gaps_retunes_and_stale_samples(listener):
    listener.enter(builtin('varac40'))
    listener.station.audio.feed(np.ones(48000 * 4, np.float32))
    assert len(listener._capture_audio()) == 48000 * 3
    listener.station.audio.samples += 48
    assert len(listener._capture_audio()) == 0
    listener.station.audio.feed(np.ones(100, np.float32))
    assert len(listener._capture_audio()) == 100
    listener.enter(builtin('scl20'))
    assert len(listener._capture_audio()) == 0


def test_others_a_modem_hears_make_the_channel_busy_for_every_mode(listener, monkeypatch):
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (False, [], -1.))
    form = FORMS['vara-2300']
    assert listener.occupied(form) is None
    listener.hosts['data2g'] = replace(listener.hosts['data2g'], others_on=lambda: True)
    assert listener.occupied(form) == 0.


@pytest.mark.parametrize('service,call', [('chat', 'W9SSJ-1'), ('bbs', 'W9SSJ-2'), ('mail', 'W9SSJ-3'),
                                         ('radiopost', 'W9SSJ-5'), ('office', 'W9SSJ')])
def test_call_during_scan_boundary(listener, service, call):
    from hfmodem.station.listener import Service
    for lane in listener.station.lanes.values():
        lane.hearing = False
    seen = []
    name = 'radiopost' if service == 'office' else service
    listener.table[call] = name
    listener.register(Service(name, seen.append))
    def command(line):
        if line == 'LISTEN OFF' and not seen:
            listener.events['vara'].append(('line', f'CONNECTED N0ABC {call} 500'))
    listener.hosts['vara'] = replace(listener.hosts['vara'], command=command)
    assert not listener.suspend(lambda: False)
    assert seen and seen[0].service == name and seen[0].called == call
    assert not listener.suspend(lambda: False)
    listener.events['vara'].append(('line', 'DISCONNECTED'))
    assert listener.suspend(lambda: False)
    assert not any(listener._armed.values())
    listener.resume()
    assert all(listener._armed.values())


def test_pending_frame_and_unsettled_mail_hold_the_dial(listener):
    from hfmodem.station.listener import Service
    for lane in listener.station.lanes.values():
        lane.hearing = False
    saving = False
    listener.register(Service('mail', lambda link: None, busy=lambda: saving))
    listener.events['ardop'].append(('line', 'PENDING'))
    assert not listener.suspend(lambda: False)
    listener.events['ardop'].append(('line', 'CANCELPENDING'))
    saving = True
    assert not listener.suspend(lambda: False)
    saving = False
    assert listener.suspend(lambda: False)
    listener.resume()
