# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import pytest

from hfhost.ptc import PtcClient
from hfmodem.contact.pchat import PtcLink, PtcVaraHost
from hfmodem.shrike import onair, p1rx, pactor1, rxfront, station_runtime
from hfmodem.shrike.arq import State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.bbs.test_ptc_entrance import Memory

CALLS = ('W9SSJ', 'W9SSJ-10', 'N0MAIL')


@pytest.mark.parametrize('variant', ['normal', 'longpath', 'robust'])
@pytest.mark.parametrize('target', CALLS)
def test_search_finds_each_alias_using_one_tone_analysis(monkeypatch, variant, target):
    signal = pactor1.connect_signal(target, variant=variant, invert=True)
    expected = p1rx.search_calls(signal, target)
    original = p1rx._tone_pairs
    analyses = []
    def tones(*args):
        analyses.append(None)
        return original(*args)
    monkeypatch.setattr(p1rx, '_tone_pairs', tones)
    found = p1rx.search_calls(signal, CALLS)
    assert analyses == [None]
    assert len(found) == len(expected) == 1
    assert found[0][0] == pytest.approx(expected[0][0], abs=1 / p1rx.FS)
    assert found[0][1].callsign == target
    assert found[0][1].variant == variant.title()
    assert found[0][1].inverted == expected[0][1].inverted
    assert found[0][1].errors == expected[0][1].errors
    assert found[0][1].offset_hz == pytest.approx(expected[0][1].offset_hz, abs=.1)


@pytest.mark.parametrize('variant', ['normal', 'longpath', 'robust'])
@pytest.mark.parametrize('target', ['K6SDR', 'W9SSJ-11'])
def test_unregistered_call_is_not_found(variant, target):
    signal = pactor1.connect_signal(target, variant=variant)
    assert p1rx.search_calls(signal, CALLS) == []


@pytest.mark.parametrize('target', CALLS)
def test_host_answers_and_client_reports_called_call(target):
    peer = SimPeer()
    host = PtcHost(peer, mycall=CALLS[0])
    peer.attach(host)
    link = PtcLink(PtcClient(Memory(host), channel=31), CALLS[0])
    link.open(idle=True)
    link._ask('#MYAUX w9ssj-10, n0mail')
    assert host.answer_calls == CALLS
    host.feed_audio(pactor1.connect_signal(target))
    assert host.arq.state == State.CONNECTED and host.arq.answering
    assert host.arq.mycall == target
    assert not host.channel(host.ptchn).link
    host.deliver(b'1K7ABC\r')
    assert list(host.channel(host.ptchn).link) == [f'(31) CONNECTED to K7ABC via {target}']
    adapter = PtcVaraHost(link, sleep=lambda seconds: None)
    adapter.pump()
    assert link.called == target and link.peer == 'K7ABC'
    assert f'CONNECTED K7ABC {target} 500\r'.encode() in adapter.command.incoming


def test_unregistered_decoded_call_is_not_answered():
    host = PtcHost(mycall=CALLS[0])
    assert host._command('MYAUX W9SSJ-10 N0MAIL') == b''
    host.arq.on_host_listen(True)
    call = p1rx.Connect('Normal', 'W9SSJ-11', False, 0.0, 0)
    host.on_rx_event(rxfront.Event(0.0, 'connect', '', connect=call))
    assert host.arq.state == State.LISTENING
    assert host.called_by is None
    assert not host.channel(host.ptchn).link


def test_single_call_keeps_the_same_host_bytes():
    host = PtcHost(mycall=CALLS[0])
    host.arq.on_host_listen(True)
    host.feed_audio(pactor1.connect_signal(CALLS[0]))
    host.deliver(b'1K7ABC\r')
    assert list(host.channel(host.ptchn).link) == ['(4) CONNECTED to K7ABC']
    assert host.mycall == CALLS[0]


def test_myaux_replaces_and_clears_without_changing_mycall():
    host = PtcHost(mycall=CALLS[0])
    assert host._command('MYAUX W9SSJ-10,N0MAIL') == b''
    assert host.answer_calls == CALLS
    assert host._command('MYAUX TOOLONG-10').startswith(b'*** ERROR:')
    assert host.answer_calls == CALLS
    assert host._command('MYAUX N0MAIL') == b''
    assert host.answer_calls == (CALLS[0], 'N0MAIL')
    assert host._command('MYAUX ,') == b''
    assert host.answer_calls == (CALLS[0],)


def test_idle_acquisition_uses_aliases_and_retires_when_the_list_changes(monkeypatch):
    host = PtcHost(mycall=CALLS[0])
    host._command('MYAUX W9SSJ-10,N0MAIL')
    host.arq.on_host_listen(True)
    host._owner = SimpleNamespace(connect_pending=False)
    arbiter = SimpleNamespace(identity=SimpleNamespace(due=False), id_first=False, receive_boundary=(0,),
                              transmit_history=lambda: SimpleNamespace(sequence=0))
    contacts = []
    runtime = SimpleNamespace(host=host, _stop=Event(), _service=lambda: None,
        contact=SimpleNamespace(release_if=lambda predicate: None),
        _other_active=lambda: False, _answer_timing_ready=lambda: True,
        link=SimpleNamespace(station=SimpleNamespace(arbiter=arbiter)),
        _port=SimpleNamespace(closed=False, capture_retired=False, channel_epoch=0))
    called = (0, p1rx.Connect('Normal', 'W9SSJ-10', False, 0.0, 0))
    def acquire(port, calls, seconds, *, strict, eligible, hear):
        assert calls == CALLS and seconds is None and eligible()
        host.settings['MYAUX'] = 'N0MAIL'
        assert not eligible()
        host.settings['MYAUX'] = 'W9SSJ-10,N0MAIL'
        return called
    monkeypatch.setattr(onair, '_await_call', acquire)
    runtime._contact = lambda call: (contacts.append(call), runtime._stop.set())
    station_runtime.StationPtcRuntime._idle(runtime)
    assert contacts == [called]


def test_station_contact_uses_the_acquired_alias(monkeypatch, tmp_path):
    host = PtcHost(mycall=CALLS[0])
    host._owner = SimpleNamespace(contact=nullcontext)
    called = (0, p1rx.Connect('Normal', 'W9SSJ-10', False, 0.0, 0))
    identity = SimpleNamespace(mycall=CALLS[0], mode='mode', begin=lambda: None)
    runtime = SimpleNamespace(host=host, _answer_timing_ready=lambda: True,
        contact=SimpleNamespace(admit=lambda **kw: True, release_if=lambda predicate: None),
        _port=SimpleNamespace(channel_epoch=0, pin_dial=lambda: None),
        _retained=0, recovery_root=tmp_path,
        link=SimpleNamespace(station=SimpleNamespace(arbiter=SimpleNamespace(identity=identity, drive=1.))),
        tx=SimpleNamespace(p1_status_bits45=0, sessrx=None),
        _timing_plan=lambda: None, _identified=lambda port: None, _retire_port=lambda: None)
    observed = []
    monkeypatch.setattr(station_runtime, '_apply_level', lambda *args: None)
    def drive(args, **kwargs):
        observed.append((args.mycall, args.id_mode))
        assert kwargs['called'] is called
    monkeypatch.setattr(onair, '_drive_session', drive)
    station_runtime.StationPtcRuntime._contact(runtime, called)
    assert observed == [('W9SSJ-10', 'mode')]
