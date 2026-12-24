# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from hfmodem.contact.chat_geometry import FORMS
from hfmodem.contact.chat_channels import Channel
from hfmodem.contact.chat_roam import builtin
from hfmodem.contact.vchat import Heard
from hfmodem.core.audio import Block
from hfmodem.core.config import Listener as ListenerConfig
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
def listener(monkeypatch):
    audio = Audio()
    rig = SimpleNamespace(hz=0)
    rig.dial = lambda: rig.hz
    station = SimpleNamespace(audio=audio, rig=rig,
                              cfg=SimpleNamespace(declared_power_w=None, listener=ListenerConfig(3.)),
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
        return {'verified': True}
    monkeypatch.setattr('hfmodem.station.listener.tune', tune)
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (False, [], -1.))
    warnings = []
    item = Listener(station, hosts, warn=warnings.append, clock=lambda: 10.)
    item.commands, item.events, item.resets, item.warnings = commands, events, resets, warnings
    yield item
    item.close()
    assert audio.lanes == []


BURST = Burst(np.ones(120, np.float32), 12000)


def test_enter_caps_every_modem_and_keeps_all_lanes_live(listener):
    channel = builtin('varac40')
    assert listener.enter(channel) == ()
    assert listener.station.rig.dial() == channel.calling_hz
    assert listener.commands == {'vara': ['LISTEN OFF', 'BW500'],
                                 'pactor': ['CONTYPE 0', 'MYLEVEL 1'],
                                 'ardop': ['LISTEN FALSE', 'ARQBW 500MAX']}
    assert set(listener.resets) == set(MODES)
    assert not listener.station.arbiter.parked
    assert set(listener.station.lanes) == set(MODES)


def test_a_wide_channel_lifts_the_level_a_narrow_one_set(listener):
    listener.enter(builtin('vchat40'))
    assert listener.commands['pactor'][-1] == 'MYLEVEL 1'
    assert listener.enter(builtin('pchat40')) == ()
    assert listener.commands['pactor'][-1] == 'MYLEVEL 3'
    assert listener.caps == {'vara': 'BW2300', 'pactor': 3, 'ardop': '2000MAX'}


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
    assert 'clear:' in result.warnings[0]


def test_ceiling_warning_can_be_overridden(listener):
    result = listener.send('p4-wide', builtin('varac40'), 0, BURST, override=True)
    assert result.end == 1
    assert any('ceiling:' in warning for warning in result.warnings)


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
    assert [entry.n for entry in listener.heard] == [1, 2, 3]
    assert [entry.observation.protocol for entry in listener.heard] == list(MODES)
    assert all(entry.observation.channel == listener.channel.id and entry.slot == 11
               and entry.at == 10 for entry in listener.heard)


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
