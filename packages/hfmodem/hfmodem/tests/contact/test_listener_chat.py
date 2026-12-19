# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.phy.demodulator import decode
from hfhost.ptc import PtcError
from hfmodem.contact.chat_roam import Roam, Stack, builtin
from hfmodem.contact.pchat import PtcVaraHost, beacon_payload, cq_payload
from hfmodem.contact.vchat import Heard, HostError, Session, Unsupported
from hfmodem.station.listener import Answer, Host, MODES
from hfmodem.station.listener_chat import Bridge, chat_record, plan
from hfmodem.tests.besra.test_fec import drain, modem_host
from hfmodem.tests.station.test_listener import listener  # noqa: F401


@pytest.mark.parametrize('record', [b'3 <Q>', b'5 <Q>~#', b'8 <AWAY>~#', b'8 de K1A~#'])
def test_chat_claims_a_complete_first_record(record):
    assert chat_record(record)
    for n in range(len(record)):
        assert not chat_record(record[:n])


@pytest.mark.parametrize('record', [b'[PAT-1.0-B2F$]\r', b'10 hello world', b'4 <Q>', b'9999999999 <Q>'])
def test_chat_does_not_claim_mail_plain_text_or_incomplete_records(record):
    assert not chat_record(record)


def beacon_session(bridge, channel, *, explicit=True):
    client = bridge.factory()
    client.initialize('N0CALL')
    session = SimpleNamespace(client=client, operator_send=explicit,
        flow=SimpleNamespace(dial=channel.calling_hz, profile={'LOC': 'EN51AA'}, services=None),
        bbs_host=SimpleNamespace(advertise=lambda: None), service_ready=lambda *a, **kw: False)
    bridge.session = session
    return session


@pytest.mark.parametrize('kind', ['beacon', 'cq'])
def test_ardop_chat_fec_and_id_decode_into_the_shared_heard_book(listener, kind):
    channel = builtin('vchat40')
    sender, host, _, _, audio = modem_host()
    receiver, receiver_host, _, _, _ = modem_host()
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener = listener
    bridge.native = host
    bridge.host = Host(host._dispatch, bridge.receive, write=sender.transmit)
    listener.hosts['ardop'] = bridge.host
    listener.enter(channel)
    session = beacon_session(bridge, channel)
    if kind == 'beacon':
        text = Session.beacon_text(session)
        expected = beacon_payload(text)
        bridge.beacon(text)
    else:
        expected = cq_payload('N0CALL')
        bridge.commands(b'CQFRAMEFORCE N0CALL 500\r')
    drain(sender)
    frames = [decode(np.pad(samples, (2400, 4800)))[0] for samples in audio]
    assert all(frame.ok and frame.session_id == 0xFF for frame in frames)
    assert frames[-1].name == 'IDFrame'
    assert frames[-1].caller == 'N0CALL'
    assert b''.join(frame.payload for frame in frames[:-1]) == expected
    receiver_host._send_data = lambda tag, payload: listener.receive('ardop', 'fec', payload) if tag == 'FEC' else None
    receiver.receive_frames(frames)
    entry, = listener.heard
    assert entry.call == 'N0CALL' and entry.beacon == (kind == 'beacon')
    assert entry.observation.protocol == 'ardop' and entry.observation.channel == channel.id
    assert entry.observation.actionable
    if kind == 'beacon':
        assert entry.grid == 'EN51AA'
    sender.stop()
    receiver.stop()


@pytest.mark.parametrize('mode', MODES)
def test_listener_warning_precedes_operator_submission_and_automatic_beacons_skip(listener, monkeypatch, mode):
    channel = builtin('vchat20')
    listener.enter(channel)
    bridge = Bridge(mode, 'N0CALL')
    bridge.listener = listener
    session = beacon_session(bridge, channel, explicit=False)
    submitted = []
    monkeypatch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (True, [], 5.))
    listener.warn = lambda message: submitted.append(('warning', message))
    with pytest.raises(Unsupported, match='skipped'):
        bridge.admit('beacon', lambda: submitted.append(('key', mode)))
    assert [kind for kind, _ in submitted] == ['warning']
    submitted.clear()
    session.operator_send = True
    bridge.admit('beacon', lambda: submitted.append(('key', mode)))
    assert [kind for kind, _ in submitted] == ['warning', 'key']


def test_ardop_reads_both_existing_text_grammars_and_ignores_invalid_fec(listener):
    listener.enter(builtin('pchat20'))
    for text in (b'20AEN51aaN0CALL', b'CQFRAME K1ABC 500', beacon_payload('20AEN51AAN2ABC'), cq_payload('N3ABC')):
        listener.receive('ardop', 'fec', text)
    assert [entry.call for entry in listener.heard] == ['N0CALL', 'K1ABC', 'N2ABC', 'N3ABC']
    assert all(entry.observation.protocol == 'ardop' for entry in listener.heard)
    for payload in (b'\xff\xfe', b'CQ hello', b'<1|K1ABC||EN51|x>', b'CQFRAME @@ 500'):
        listener.receive('ardop', 'fec', payload)
    assert len(listener.heard) == 4


def test_chat_client_initialization_and_listening_do_not_configure_the_modem():
    bridge = Bridge('vara', 'N0CALL')
    client = bridge.factory()
    client.initialize('N0CALL')
    client.listen()
    client.send_command('LISTEN OFF')
    assert client.mycall == 'N0CALL'
    assert bridge.events.empty() and bytes(bridge.command.incoming) == b'OK\r'


def test_listener_vara_all_cf_submits_through_its_private_session(listener, tmp_path):
    from hfmodem.contact.vchat import Flow, Mailbox
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.host.kiss_tx import KissTxQueue
    from hfmodem.station.chat import PrivateSession
    from hfmodem.station.listener_chat import _Sink
    from hfmodem.tests.contact.test_chat_runtime import Fence, Modem

    channel = builtin('vchat20')
    listener.enter(channel)
    bridge = Bridge('vara', 'W9SSJ')
    bridge.listener = listener
    modem, fence = Modem(), Fence()
    modem.kiss_tx_queue = KissTxQueue(clock=lambda: 0)
    native = bridge.native = PrivateSession(
        _Sink(lambda data: bridge.emit('line', data.decode('ascii').rstrip('\r'))),
        _Sink(lambda data: bridge.emit('data', data)), modem, fence=fence)
    modem.start(native)
    bridge.host = listener.hosts['vara'] = Host(native._dispatch, bridge.receive)
    client = bridge.factory()
    client.initialize('W9SSJ')
    flow = Flow(client, lambda hz: None, band=20, channel=plan(channel, 'vara'))
    flow.dial = channel.calling_hz
    said = []
    session = bridge.session = Session(client, flow, say=said.append,
        mailbox=Mailbox(tmp_path), line_state=lambda: False)
    client.event = session.handle
    try:
        session.monitor()
        session.command('/all cf')
        while session.steps is not None:
            session.tick()
        session.command('/all hello')
        session.tick()
        assert client.kiss_socket is None and client._kiss_connect is None
        assert len(modem.kiss_tx_queue) == 1
        modem.kiss_tx_queue.clock = lambda: 2
        head = modem.kiss_tx_queue.claim()
        assert head.value.ax25() == encode_ui('W9SSJ', 'ALL', b'hello')
        assert session.broadcast.phase == 'written; no matching transmission observed yet'
        assert not any('no KISS port' in line for line in said)
        session.command('/stop')
        while session.steps is not None:
            session.tick()
        assert session.broadcast.possibly_outstanding == 1
    finally:
        session.parking.store.close()
        native.close()


def test_retune_retires_old_unconnected_reports_and_keeps_connected_bytes():
    bridge = Bridge('vara', 'N0CALL')
    bridge.emit('line', 'CQFRAME K1ABC 500')
    bridge.line('CQFRAME N2ABC 500')
    bridge.retuned()
    assert bridge.events.empty() and not bridge.command.incoming
    bridge.outgoing = True
    bridge.emit('data', b'3 <Q>')
    bridge.retuned()
    assert bridge.events.get_nowait() == ('data', b'3 <Q>')


def test_received_retune_uses_the_current_owner_without_queuing_another_owner_call(listener):
    def forbidden(work):
        pytest.fail('queued another owner call while already at the owner boundary')
    listener.hosts['vara'] = replace(listener.hosts['vara'], retune=forbidden)
    held = []
    @contextmanager
    def hold():
        held.append('enter')
        yield True
        held.append('leave')
    listener._tune(14_105_750, 500, hold=hold, at_owner=True)
    assert held == ['enter', 'leave'] and listener.dial_hz == 14_105_750
    assert set(listener.resets) == set(MODES)


def test_pactor_connect_waits_for_the_channels_level_ceiling():
    called = []
    link = SimpleNamespace(mycall='N0CALL', mylevel=1,
                           call=lambda peer, **options: called.append((peer, options)))
    host = PtcVaraHost(link)
    assert host._command(['CONNECT', 'N0CALL', 'K1ABC']) == ['OK']
    assert host._cap == 1 and called[0][0] == 'K1ABC'


def test_listener_dispatch_holds_connected_and_data_until_chat_claims(listener):
    bridge = Bridge('vara', 'N0CALL')
    bridge.listener = listener
    bridge.factory().initialize('N0CALL')
    listener.hosts['vara'] = Host(lambda text: None, bridge.receive, write=lambda data: None)
    answer = Answer(frozenset({'N0CALL'}), frozenset(MODES), False, chat_record)
    listener.register(answer, bridge.connected)
    mail = Answer(answer.calls, answer.modes, True, lambda data: False)
    listener.register(mail, lambda link: pytest.fail('chat first record went to mail'))
    bridge.emit('line', 'CONNECTED K1ABC N0CALL 500')
    bridge.emit('data', b'3 <')
    listener.poll()
    assert bridge.link is None and not bridge.command.incoming
    bridge.emit('data', b'Q>')
    bridge.ready([], 0)
    assert bytes(bridge.command.incoming) == b'CONNECTED K1ABC N0CALL 500\r'
    assert bytes(bridge.data.incoming) == b'3 <Q>'
    bridge.ready([], 0)
    assert bytes(bridge.data.incoming) == b'3 <Q>'


class Store:
    available, path, closed = True, 'one', False

    def close(self):
        self.closed = True


class FakeSession:
    operator_send = False
    intent = None
    beacon = None
    beacon_pending = False

    def __init__(self):
        self.operator = SimpleNamespace()
        self.parking = SimpleNamespace(store=Store())
        self.link = SimpleNamespace(profile=SimpleNamespace(verified_services=()))
        self.client = SimpleNamespace(connected=False, bandwidth=500)
        self.flow = SimpleNamespace(dial=None)
        self.steps = self.contact = None
        self.owed = False
        self.idle = True
        self.calls = []

    def _arrive(self, band, dial, channel):
        self.flow.band, self.flow.dial, self.flow.channel_plan = band, dial, channel

    def command(self, line):
        self.calls.append(line)
        return True

    def call(self, call, **kwargs):
        self.calls.append(('/call', call, kwargs))

    def end_broadcast_hold(self, purpose):
        pass

    def line_state(self):
        return False

    failure = None
    _beacon_last = None

    def tick(self, timeout):
        if self.failure is not None:
            raise self.failure

    def set_beacon(self, minutes):
        self.beacon = minutes
        self.calls.append(('beacon', minutes, self._beacon_last))

    def quit(self):
        self.calls.append('quit')


@pytest.fixture
def roam(listener):
    stacks = [Stack(mode, FakeSession()) for mode in MODES]
    item = Roam(listener, stacks, builtin('vchat20'), say=listener.warnings.append)
    return item


def test_roam_moves_every_session_without_parking_or_disabling_any_receiver(roam, listener):
    for commands in listener.commands.values():
        commands.clear()
    roam.move(builtin('pchat40'))
    assert not listener.station.arbiter.parked
    assert all(stack.session.flow.dial == 7_120_000 for stack in roam.stacks.values())
    assert all(stack.session.flow.channel_plan.id == 'pchat40' for stack in roam.stacks.values())
    assert [stack.session.flow.channel_plan.profile for stack in roam.stacks.values()] == ['vchat', 'pchat', 'achat']
    assert all(stack.session.heard is listener.heard for stack in roam.stacks.values())
    assert all(not any(command.startswith('LISTEN') for command in listener.commands[mode]) for mode in MODES)


@pytest.mark.parametrize('command, mode, expected', [
    ('/cq', 'vara', '/cq'), ('/cq ardop', 'ardop', '/cq'), ('/cq pactor', 'pactor', '/cq'),
    ('/beacon now ardop', 'ardop', '/beacon now'), ('/beacon force pactor', 'pactor', '/beacon force'),
    ('/beacon ardop', 'ardop', '/beacon'), ('/beacon now', 'vara', '/beacon now')])
def test_send_mode_is_selected_per_command_without_a_move(roam, listener, command, mode, expected):
    resets = len(listener.resets)
    roam.command(command)
    assert roam.stacks[mode].session.calls == [expected]
    assert len(listener.resets) == resets and roam.channel.id == 'vchat20'
    assert not listener.station.arbiter.parked


def test_call_defaults_to_last_heard_mode_else_the_channels_mode(roam, listener):
    listener.hear('ardop', Heard(1, 'K1ABC', None, 500, None, 0))
    roam.command('/call K1ABC')
    assert roam.stacks['ardop'].session.calls[-1][1] == 'K1ABC'
    roam.command('/call N2ABC')
    assert roam.stacks['vara'].session.calls[-1][1] == 'N2ABC'
    roam.command('/call K1ABC pactor')
    assert roam.stacks['pactor'].session.calls[-1][1] == 'K1ABC'
    assert roam.channel.id == 'vchat20'


def test_a_cross_mode_plan_preserves_the_places_geometry():
    channel = builtin('vchat40')
    for mode in MODES:
        changed = plan(channel, mode)
        assert (changed.slot_width_hz, changed.spacing_hz, changed.cf_widest) == (
            channel.slot_width_hz, channel.spacing_hz, channel.cf_widest)
        assert changed.profile == channel.profile_for(mode)


def test_a_mail_link_holds_channel_hopping_until_disconnect(roam, listener):
    listener.register(Answer(frozenset({'N0CALL-10'}), frozenset(MODES), True,
                             lambda data: False), lambda link: None)
    listener.receive('vara', 'line', 'CONNECTED K1ABC N0CALL-10 500')
    assert roam._busy()
    with pytest.raises(HostError, match='contact is active'):
        roam.move(builtin('pchat40'))
    listener.receive('vara', 'line', 'DISCONNECTED')
    assert not roam._busy()
    roam.move(builtin('pchat40'))
    assert listener.channel.id == 'pchat40'


def test_sessions_on_one_mailbox_share_one_parking_store(roam):
    stores = {id(stack.session.parking.store) for stack in roam.stacks.values()}
    assert len(stores) == 1 and not next(iter(roam.stacks.values())).session.parking.store.closed


def test_beacon_off_reaches_every_beaconing_session(roam):
    turned_off = []
    for stack in roam.stacks.values():
        stack.session.set_beacon = lambda minutes, mode=stack.protocol: turned_off.append((mode, minutes))
    roam.stacks['ardop'].session.beacon = 15
    roam.stacks['pactor'].session.beacon_pending = True
    roam.command('/beacon off')
    assert sorted(turned_off) == [('ardop', None), ('pactor', None)]


def test_a_lost_protocol_leaves_the_others_carrying_the_session(roam, listener):
    from hfmodem.contact.chat_roam import Stopped
    roam.lost('vara', ConnectionError('VARA owner stopped'))
    assert set(roam.stacks) == {'pactor', 'ardop'} and set(listener.hosts) == {'pactor', 'ardop'}
    assert listener.warnings[-1] == 'vara stopped: VARA owner stopped; the session continues on pactor, ardop'
    roam.command('/cq')
    assert 'vara is not running' in listener.warnings[-1]
    roam.command('/cq ardop')
    assert roam.stacks['ardop'].session.calls == ['/cq']
    roam.move(builtin('pchat40'))
    assert listener.dial_hz == 7_120_000 and roam.active.protocol == 'pactor'
    roam.lost('pactor', 'gone')
    with pytest.raises(Stopped, match='no other protocol is running'):
        roam.lost('ardop', 'gone')


def test_a_listener_runs_with_the_hosts_it_has_and_warns_about_the_rest(listener):
    from hfmodem.station.listener import Listener
    hosts = {mode: listener.hosts[mode] for mode in ('vara', 'ardop')}
    warned = []
    partial = Listener(listener.station, hosts, warn=warned.append, clock=lambda: 10.)
    assert warned == ['pactor: not running; receiving vara, ardop only']
    for commands in listener.commands.values():
        commands.clear()
    partial.enter(builtin('pchat40'))
    assert partial.dial_hz == 7_120_000 and not listener.commands['pactor']
    assert listener.commands['vara'] and listener.commands['ardop']
    partial.close()


@pytest.mark.parametrize('width, command', [(None, 'BW500'), (2300, 'BW2300'), (500, 'BW500')])
def test_listener_applies_the_selected_bandwidth_to_the_host_and_session_on_every_move(listener, monkeypatch,
                                                                                     width, command):
    from hfmodem.station import listener as module
    tune, filters = module.tune, []

    def tuned(*args, **kwargs):
        filters.append(kwargs['bandwidth'])
        return tune(*args, **kwargs)
    monkeypatch.setattr(module, 'tune', tuned)
    listener.vara_bandwidth = width
    stacks = [Stack(mode, FakeSession()) for mode in MODES]
    roam = Roam(listener, stacks, builtin('vchat40'), say=listener.warnings.append)
    assert listener.commands['vara'][-1] == command
    roam.move(builtin('pchat20'))
    assert listener.commands['vara'][-1] == (f'BW{width}' if width else 'BW2300')
    roam.move(builtin('vchat40'))
    assert listener.commands['vara'][-1] == command
    assert roam.stacks['vara'].session.client.bandwidth == (width or 500)
    assert filters == [max(500, width or 0), 2500, max(500, width or 0)]
    notices = [line for line in listener.warnings if 'vchat40' in line and
               ('bandwidth cap' in line or 'slot width' in line)]
    assert len(notices) == (0 if width == 500 else 1)


@pytest.fixture
def hopping(roam, listener):
    now, sent = [10.], []
    roam.clock = lambda: now[0]
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener = listener
    bridge.session = roam.stacks['ardop'].session

    def command(text):
        if text.startswith('FEC'):
            sent.append(('ardop', listener.channel.id, text))
    bridge.host = Host(command, lambda: (), write=lambda data: None)
    listener.hosts['ardop'] = bridge.host
    for mode, stack in roam.stacks.items():
        session = stack.session
        def beacon(mode=mode, session=session):
            if mode == 'ardop':
                bridge.beacon('20AEN51AAN0CALL')
            else:
                sent.append((mode, listener.channel.id, 'beacon'))
            session.beacon_pending = True
        session.beacon_now = beacon
    return roam, listener, now, sent


def complete_arrival(roam):
    for _ in range(4):
        for stack in roam.stacks.values():
            stack.session.beacon_pending = False
        roam._hop_tick()


@pytest.mark.parametrize('protocol', ['', ' ardop'])
def test_hop_sends_ardop_fec_on_vara_and_pactor_channels_through_listener(hopping, protocol):
    roam, listener, now, sent = hopping
    roam.command('/beacon hop 40' + protocol)
    assert [c.id for c in roam.hop.channels] == ['vchat40', 'pchat40']
    roam._hop_tick()
    if not protocol:
        assert sent == [('vara', 'vchat40', 'beacon')]
        roam._hop_tick()
        assert sent == [('vara', 'vchat40', 'beacon')], 'the next mode waits for the transmitter'
    complete_arrival(roam)
    now[0] += 900
    roam._hop_tick()
    complete_arrival(roam)
    assert [(channel, text) for mode, channel, text in sent if mode == 'ardop' and text.startswith('FECMODE')] == [
        ('vchat40', 'FECMODE 4FSK.500.100'), ('pchat40', 'FECMODE 4FSK.500.100')]
    assert [channel for mode, channel, text in sent if mode == 'ardop' and text == 'FECSEND TRUE'] == [
        'vchat40', 'pchat40']
    assert all(not stack.session.operator_send for stack in roam.stacks.values())
    if protocol:
        assert all(mode == 'ardop' for mode, _, _ in sent)
    else:
        assert [(mode, channel) for mode, channel, text in sent if text == 'beacon'] == [
            ('vara', 'vchat40'), ('pactor', 'pchat40')]


def test_hop_skips_ardop_when_its_fec_beacon_fails_placement(hopping):
    roam, listener, now, sent = hopping
    narrow = replace(builtin('vchat40'), id='narrow40', slot_width_hz=200)
    roam.command('/beacon hop 40 ardop')
    roam.hop.channels = (narrow,)
    roam._hop_tick()
    complete_arrival(roam)
    assert not any(mode == 'ardop' and text.startswith('FEC') for mode, _, text in sent)
    assert sum('ardop scheduled beacon skipped on narrow40:' in line for line in listener.warnings) == 1


@pytest.mark.parametrize('protocol', ['', ' ardop'])
def test_hop_reports_missing_ardop_once_and_keeps_other_beacons(hopping, protocol):
    roam, listener, now, sent = hopping
    roam.lost('ardop', 'not available')
    for _ in range(2):
        roam.command('/beacon hop 40' + protocol)
        roam._hop_tick()
        complete_arrival(roam)
        now[0] += 900
    assert sum('ardop is not running; hopping continues' in line for line in listener.warnings) == 1
    assert any(mode == 'vara' and text == 'beacon' for mode, _, text in sent)


def test_losing_ardop_during_its_hop_keeps_the_other_beacons(hopping):
    roam, listener, now, sent = hopping
    roam.command('/beacon hop 40 ardop')
    roam.lost('ardop', 'not available')
    roam._hop_tick()
    complete_arrival(roam)
    assert ('vara', 'vchat40', 'beacon') in sent


def test_hop_ardop_uses_channels_even_when_their_default_modes_are_not_running(hopping):
    roam, listener, now, sent = hopping
    roam.lost('vara', 'not available')
    roam.lost('pactor', 'not available')
    roam.command('/beacon hop 40 ardop')
    roam._hop_tick()
    complete_arrival(roam)
    now[0] += 900
    roam._hop_tick()
    complete_arrival(roam)
    assert [channel for mode, channel, text in sent if text == 'FECSEND TRUE'] == ['vchat40', 'pchat40']


def test_listener_client_close_waits_for_its_writer_and_reports_pending_retirement():
    import threading
    import time
    from hfmodem.station.listener_chat import retire_client
    done = threading.Event()
    worker = threading.Thread(target=done.wait)
    worker.start()
    client = SimpleNamespace(data_writer=SimpleNamespace(_thread=worker), close=lambda **kw: None)
    try:
        with pytest.raises(RuntimeError, match='data writer did not retire'):
            retire_client(client, deadline=time.monotonic())
        client.close = lambda **kw: done.set()
        retire_client(client, deadline=time.monotonic() + 2)
        assert not worker.is_alive()
    finally:
        done.set()
        worker.join(2)


@pytest.mark.parametrize('mode', ['pactor', 'ardop'])
def test_connected_hold_keeps_the_link_and_excludes_other_lanes(listener, mode):
    from hfmodem.station.listener_chat import linked_hold
    arb = listener.station.arbiter
    listener.station.rig.line_state = 'low'
    arb.active_protocols = lambda: (mode,)
    authority, fence = ('chat-test', 0), lambda: True
    token = arb.claim_contact(mode, authority=authority, fence=fence)
    with linked_hold(arb, mode, token, authority=authority, fence=fence, unkeyed=lambda: True) as held:
        assert held and arb.contact_protocol == mode and not arb.idle
    assert arb.contact_protocol == mode and arb.idle
    arb.active_protocols = lambda: ('pactor', 'ardop')
    with linked_hold(arb, mode, token, authority=authority, fence=fence, unkeyed=lambda: True) as held:
        assert not held


def test_connected_retune_waits_for_unkey_and_checks_link_generation():
    from hfmodem.station.listener_chat import linked_retune_adapter
    client = SimpleNamespace(clock=lambda: 0, ptt=True, pending=False, connected=True, link_generation=2)
    session = SimpleNamespace(client=client, line_state=lambda: False)
    tuned = []
    adapter = linked_retune_adapter(session, lambda hz, generation: tuned.append(hz))
    steps = adapter(14_102_500, 2)
    next(steps)
    assert not tuned
    client.ptt = False
    assert list(steps) == [] and tuned == [14_102_500]
    client.link_generation = 3
    with pytest.raises(HostError, match='Link changed'):
        list(adapter(14_105_000, 2))


def test_connected_retune_waits_out_a_refused_hold_between_keyings():
    from hfmodem.station.arbiter import Refused
    from hfmodem.station.listener_chat import linked_retune_adapter
    now = [0]
    client = SimpleNamespace(clock=lambda: now[0], ptt=False, pending=False, connected=True, link_generation=2)
    session = SimpleNamespace(client=client, line_state=lambda: False)
    tuned = []
    def tuner(hz, generation):
        if len(tuned) < 2:
            tuned.append(None)
            raise Refused('station is busy; retune deferred')
        tuned.append(hz)
    assert list(linked_retune_adapter(session, tuner)(14_117_500, 2)) == [.1, .1]
    assert tuned == [None, None, 14_117_500]
    tuned.clear()
    now[0] = 0
    steps = linked_retune_adapter(session, lambda hz, generation: (_ for _ in ()).throw(Refused('busy')))(14_117_500, 2)
    next(steps)
    now[0] = 11
    with pytest.raises(Refused):
        next(steps)


def test_locator_free_ardop_beacon_carries_bbs_services():
    bridge = Bridge('ardop', 'N0CALL')
    bridge.session = SimpleNamespace(flow=SimpleNamespace(services='B'))
    payloads = []
    bridge._fec = payloads.append
    bridge._command('CQFRAME N0CALL-9 500')
    assert payloads[0].startswith(b'<1|N0CALL|0H|')


@pytest.mark.parametrize('mode', ['pactor', 'ardop'])
@pytest.mark.parametrize('blocked', [None, 'token', 'fence', 'authority', 'paused', 'line', 'lane'])
def test_connected_hold_reuses_the_modems_live_contact(listener, mode, blocked):
    from hfmodem.station.contact import ContactOwner
    from hfmodem.station.listener_chat import linked_hold
    arb = listener.station.arbiter
    listener.station.rig.line_state = 'low'
    arb.active_protocols = lambda: (mode,)
    authority, fence = ('chat-test', 0), lambda: True
    owner = ContactOwner(arb, mode)
    binding = dict(authority=authority, fence=fence) if mode == 'ardop' else {}
    assert owner.admit(**binding)
    token = owner.token
    if blocked == 'fence':
        fence = lambda: False
    if blocked == 'authority':
        authority = ('chat-test', 1)
    if blocked == 'line':
        listener.station.rig.line_state = 'high'
    if blocked == 'lane':
        arb.active_protocols = lambda: ('pactor', 'ardop')
    try:
        with linked_hold(arb, mode, object() if blocked == 'token' else token,
                         authority=authority, fence=fence, unkeyed=lambda: blocked != 'paused') as held:
            assert held is (blocked is None)
            assert arb.idle is (not held)
        assert owner.token is token and arb.contact_protocol == mode
        assert arb.claim_contact(mode, token, **binding) is token
    finally:
        owner.close()


class Runtimes:
    """What open_chat hands Roam: each protocol's stack started and retired, and the station's readiness."""

    def __init__(self, listener):
        self.listener, self.started, self.retired = listener, [], []
        self.unready_because = None
        self.broken = False

    def start(self, mode):
        self.started.append(mode)
        if self.broken:
            raise HostError(f'{mode} host would not open')
        self.listener.add(mode, Host(self.listener.commands[mode].append, lambda: ()))
        return Stack(mode, FakeSession())

    def retire(self, mode, *, quit=False):
        self.retired.append((mode, quit))

    def unready(self):
        return self.unready_because


@pytest.fixture
def supervised(listener):
    now = [100.]
    runtimes = Runtimes(listener)
    roam = Roam(listener, [Stack(mode, FakeSession()) for mode in MODES], builtin('vchat20'),
                say=listener.warnings.append, clock=lambda: now[0], runtimes=runtimes)
    return roam, runtimes, now


def fail(roam, mode, error=PtcError('PTC write failed')):
    roam.stacks[mode].session.failure = error
    roam.tick()


def test_a_failed_runtime_restarts_on_its_channel_with_its_beacon_and_hop_place(supervised, listener):
    """12-19 1607Z: the PTC owner failed mid-session; PACTOR left the hop and the session went on with VARA alone."""
    roam, runtimes, now = supervised
    listener.register(Answer(frozenset({'N0CALL'}), frozenset(MODES), False, lambda data: False), lambda link: None)
    roam.move(builtin('pchat40'))
    caps = dict(listener.caps)
    roam.command('/beacon hop 40')
    roam.hop.due = float('inf')
    old = roam.stacks['pactor'].session
    old.beacon, old._beacon_last = 15, 40.
    fail(roam, 'pactor')
    assert 'pactor' not in roam.stacks and 'pactor' not in listener.hosts
    assert runtimes.retired == [('pactor', False)]
    assert listener.warnings[-1] == ('pactor stopped: PTC write failed; it restarts in 2 s; '
                                     'the session continues on vara, ardop')
    now[0] += 1
    roam.tick()
    assert runtimes.started == []
    now[0] += 1
    listener.commands['pactor'].clear()
    roam.tick()
    assert runtimes.started == ['pactor'] and list(roam.stacks) == ['vara', 'pactor', 'ardop']
    session = roam.stacks['pactor'].session
    assert session is not old and listener.hosts['pactor'] is not None
    assert listener.commands['pactor'] == ['MYCALL N0CALL', 'MYAUX ,', 'LISTEN 1'] and listener.caps == caps
    assert session.flow.channel_plan.id == 'pchat40' and session.flow.dial == listener.dial_hz == 7_120_000
    assert session.heard is listener.heard and session.operator is roam.operator
    assert session.parking.store is old.parking.store
    assert ('beacon', 15, 40.) in session.calls
    assert [c.id for c in roam._candidates()] == ['vchat40', 'pchat40']
    assert 'pactor restarted on pchat40; receiving vara, pactor, ardop' in listener.warnings


def test_a_lost_host_is_its_own_protocols_failure_whichever_session_polled(supervised, listener):
    roam, runtimes, now = supervised
    def broken():
        raise PtcError('PTC write failed')
        yield
    listener.hosts['pactor'] = Host(listener.commands['pactor'].append, broken)
    roam.tick()
    assert set(roam.stacks) == {'vara', 'ardop'} and roam.restarts.keys() == {'pactor'}
    assert not listener.failed and runtimes.retired == [('pactor', False)]


def test_an_unverified_line_holds_the_restart_and_keys_nothing(supervised, listener):
    roam, runtimes, now = supervised
    runtimes.unready_because = 'the keying line is not verified low'
    fail(roam, 'pactor')
    for _ in range(5):
        now[0] += 3
        roam.tick()
    assert runtimes.started == [] and not listener.station.arbiter.requests
    held = [line for line in listener.warnings if 'not restarted yet' in line]
    assert held == ['pactor is not restarted yet: the station is not ready (the keying line is not verified low); '
                    'nothing keys until it is, and the restart follows on its own']
    runtimes.unready_because = None
    now[0] += 1
    roam.tick()
    assert runtimes.started == ['pactor'] and 'pactor' in roam.stacks


def test_the_failure_bound_ends_automatic_restarts_and_names_the_manual_command(supervised, listener):
    from hfmodem.contact.chat_roam import RESTART_LIMIT
    roam, runtimes, now = supervised
    runtimes.broken = True
    start = now[0]
    fail(roam, 'pactor')
    attempts = []
    while roam.restarts:
        now[0] += 1
        roam.tick()
        if len(runtimes.started) > len(attempts):
            attempts.append(now[0] - start)
    assert attempts == [2, 7, 22, 37]
    assert listener.warnings[-1] == (
        f'pactor stopped: its restart failed (pactor host would not open); {RESTART_LIMIT} failures in 10 min, '
        'so it is not restarted again; /restart pactor tries once more; the session continues on vara, ardop')
    assert len(runtimes.started) == RESTART_LIMIT - 1
    now[0] += 3600
    roam.tick()
    assert len(runtimes.started) == RESTART_LIMIT - 1 and not roam.restarts
    runtimes.broken = False
    roam.command('/restart pactor')
    assert runtimes.started[-1] == 'pactor' and 'pactor' in roam.stacks


def test_an_operator_stop_is_never_restarted(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/stop pactor')
    assert runtimes.retired == [('pactor', True)] and 'pactor' not in roam.stacks
    assert listener.warnings[-1] == ('pactor stopped by the operator; /restart pactor starts it again; '
                                     'the session continues on vara, ardop')
    fail(roam, 'ardop')
    roam.command('/stop ardop')
    assert listener.warnings[-1] == 'ardop stays stopped; /restart ardop starts it'
    now[0] += 3600
    roam.tick()
    assert runtimes.started == [] and set(roam.stacks) == {'vara'}
    roam.command('/stop vara')
    assert not roam.stacks and roam.command('/cq') is True
    assert listener.warnings[-1] == 'error: no protocol is running; /restart pactor starts one'
    assert roam.command('/quit') is False


def test_a_failure_while_quitting_is_not_restarted(supervised):
    roam, runtimes, now = supervised
    roam.quit()
    fail(roam, 'vara', ConnectionError('VARA owner stopped'))
    now[0] += 60
    roam.tick()
    assert runtimes.started == [] and runtimes.retired == [] and not roam.restarts
