# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.phy.demodulator import decode
from hfhost.ptc import PtcError
from hfmodem.contact.chat_channels import PROFILES
from hfmodem.contact.chat_roam import PACKETS, Roam, Stack, builtin
from hfmodem.contact.pchat import PtcCarrier, beacon_payload, cq_payload
from hfmodem.contact.vchat import Heard, HostError, Session, Unsupported
from hfmodem.station.listener import Host, MODES, Service, chat_record
from hfmodem.station.diagnostics import LostAudio
from hfmodem.station.listener_chat import Bridge, plan
from hfmodem.tests.besra.test_fec import drain, modem_host
from hfmodem.tests.station.test_listener import listener as listener


@pytest.mark.parametrize('record', [b'3 <Q>', b'5 <Q>~#', b'8 <AWAY>~#', b'8 de K1A~#', b'15 de K1ABC <R+25>', b'15 de K1ABC <R-05>'])
def test_chat_claims_a_complete_first_record(record):
    assert chat_record(record)
    for n in range(len(record)):
        assert not chat_record(record[:n])


@pytest.mark.parametrize('record', [b'[PAT-1.0-B2F$]\r', b'10 hello world', b'4 <Q>', b'9999999999 <Q>'])
def test_chat_does_not_claim_mail_plain_text_or_incomplete_records(record):
    assert not chat_record(record)


def without(lost):
    return ', '.join(mode for mode in MODES if mode != lost)


def beacon_session(bridge, channel, *, explicit=True):
    client = bridge.factory()
    client.initialize('N0CALL')
    session = SimpleNamespace(client=client, operator_send=explicit,
        flow=SimpleNamespace(dial=channel.calling_hz, profile={'LOC': 'EN51AA'}, services=None),
        bbs_host=SimpleNamespace(advertise=lambda: None), service_ready=lambda *a, **kw: False)
    bridge.session = session
    return session


def test_multimode_width_waits_for_connected_and_restores(listener):
    from hfmodem.core import rigs, rxwidth
    seen = []
    listener.station.rx_width = rxwidth.Follow(rigs.RIGS['ft891'],
        lambda setting, seconds: seen.append(setting.width) or True, multimode=True)
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener, bridge.outgoing = listener, True
    bridge.factory()
    for line in ('CONNECTED K7ABC 500', 'DISCONNECTED'):
        bridge.emit('line', line)
        for kind, payload in bridge.receive():
            listener.receive('ardop', kind, payload)
    assert seen == [1200, 3000]


@pytest.mark.parametrize('listener', [500], indirect=True)
def test_ardop_negotiates_a_wider_call_and_refuses_a_forced_width(listener):
    from hfmodem.besra.arq import session
    modem, host, _, _, _ = modem_host()
    host._dispatch('PROTOCOLMODE ARQ')
    host._dispatch('ARQBW 2400MAX')
    listener.hosts['ardop'] = Host(host._dispatch, lambda: ())
    listener.enter(builtin('pchat20'))
    assert modem._session._negotiate(session.CONREQ_MAX[2000]) == session.CONACK[500]
    assert modem._session._negotiate(session.CONREQ_FORCED[2000]) is None
    assert not modem._session.burst_wide
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener, bridge.host = listener, listener.hosts['ardop']
    client = bridge.factory()
    client.initialize('N0CALL')
    with pytest.raises(Unsupported, match='ceiling'):
        client.set_bandwidth(2400)
    assert modem.bandwidth == 500


def test_ardop_chat_carries_on_through_the_lines_of_a_burst_contact(listener):
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener, bridge.outgoing = listener, True
    client = bridge.factory()
    told = ['STATUS BURST-SELECTION PROBING 00000000-0000-0000-0000-000000000000',
            'CONNECTED K7ABC 2000', 'BW 2400']
    for line in told:
        bridge.emit('line', line)
    for kind, line in bridge.receive():
        listener.receive('ardop', kind, line)
    for line in bytes(bridge.command.incoming).decode().split('\r')[:-1]:
        client._line(line)
    assert client.connected
    said = []
    bridge.session = SimpleNamespace(say=said.append)
    bridge.command.incoming.clear()
    bridge.emit('fault', 'BURST DIGEST MISMATCH')
    bridge.emit('line', 'DISCONNECTED')
    assert list(bridge.receive()) == [('line', 'DISCONNECTED')]
    assert len(said) == 1 and 'BURST DIGEST MISMATCH' in said[0]
    assert bytes(bridge.command.incoming) == b'DISCONNECTED\r' and not bridge.outgoing


@pytest.mark.parametrize('lines, said', [
    (['REJECTEDBUSY K7ABC'], 'ARDOP: K7ABC refused the call: its channel is busy'),
    (['REJECTEDBW K7ABC'], 'ARDOP: K7ABC refused the call: no common bandwidth'),
    (['STATUS CONNECT TO K7ABC FAILED!'], None)])
def test_an_ardop_call_that_fails_ends_in_the_chat_at_once(listener, lines, said):
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener, bridge.host = listener, SimpleNamespace(command=lambda line: None)
    heard = []
    bridge.session = SimpleNamespace(say=heard.append)
    bridge.factory()
    bridge.emit('line', 'NEWSTATE DISC ')           # from what was sent before the call
    bridge._command('CONNECT N0CALL K7ABC')
    list(bridge.receive())
    assert bridge.outgoing and b'DISCONNECTED' not in bridge.command.incoming
    for line in ['NEWSTATE ISS ', *lines, 'NEWSTATE DISC ']:
        bridge.emit('line', line)
    list(bridge.receive())
    assert not bridge.outgoing and bytes(bridge.command.incoming).endswith(b'DISCONNECTED\r')
    assert heard == ([said] if said else [])


def test_lost_audio_is_said_once_by_whichever_protocols_chat_polls_first():
    lane = SimpleNamespace(lost_audio=0)
    lost = LostAudio(SimpleNamespace(lanes={'pactor': lane}))
    said = []
    bridges = [Bridge(mode, 'N0CALL') for mode in ('vara', 'pactor')]
    for bridge in bridges:
        bridge.listener = SimpleNamespace(poll=lambda: None, heard=[])
        bridge.session, bridge.lost_audio = SimpleNamespace(say=said.append), lost
    lane.lost_audio = 96000
    for bridge in bridges:
        bridge.ready([], 0)
    assert said == ['This computer fell behind and lost received audio: PACTOR 2.0 s']


@pytest.mark.parametrize('kind', ['beacon', 'cq'])
def test_one_ardop_chat_frame_names_the_station_in_the_shared_heard_book(listener, kind):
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
    frame, = frames
    assert frame.payload == expected and b'N0CALL' in expected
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
    with pytest.raises(Unsupported) as refused:
        bridge.admit('beacon', lambda: submitted.append(('key', mode)))
    warnings = [kind for kind, _ in submitted]
    if mode in ('ion', 'modem73'):       # too wide for this channel at any time
        assert not submitted and 'fits vchat20' in str(refused.value)
        session.operator_send = True
        with pytest.raises(Unsupported, match='fits vchat20'):
            bridge.admit('beacon', lambda: submitted.append(('key', mode)))
        assert not submitted
        return
    else:
        assert not submitted and refused.value.holder.startswith('a signal at '), 'the session says that it waits'
    submitted.clear()
    session.operator_send = True
    bridge.admit('beacon', lambda: submitted.append(('key', mode)))
    assert [kind for kind, _ in submitted] == [*(warnings or ['warning']), 'key']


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


@pytest.mark.parametrize('listener', [None, 500, 2300], indirect=True)
@pytest.mark.parametrize('service', ['chat', 'bbs'])
def test_listener_answers_each_vara_width_on_the_same_dial(listener, service):
    from hfmodem.kestrel.host.vara_modem import VaraHostModem
    from hfmodem.station.chat import PrivateSession
    from hfmodem.station.listener_chat import _Sink
    from hfmodem.tests.contact.test_chat_runtime import Fence
    from hfmodem.tests.kestrel.test_any_width import VF, WIDTHS, WidthIO, request, stream

    bridge = Bridge('vara', 'W9SSJ')
    bridge.listener = listener
    modem = VaraHostModem(WidthIO())
    native = bridge.native = PrivateSession(
        _Sink(lambda data: bridge.emit('line', data.decode().rstrip('\r'))),
        _Sink(lambda data: bridge.emit('data', data)), modem, fence=Fence())
    modem.start(native)
    bridge.host = listener.hosts['vara'] = Host(native._dispatch, bridge.receive)
    native._dispatch('CHAT ON')
    listener.table['W9SSJ-2'] = 'bbs'
    listener.enter(builtin('vchat20'))
    client = bridge.factory()
    client.initialize('W9SSJ')
    listener.register(Service('chat', bridge.connected))
    listener.register(Service('bbs', lambda link: bridge.connected(link, 'settled')))
    logs = []
    listener.log = logs.append
    modem.poll()
    for bw in WIDTHS:
        call = 'W9SSJ-2' if service == 'bbs' else 'W9SSJ'
        if int(bw) > (listener.config.answer_bw or 2750):
            assert stream(modem.station, request(bw, call=call)) is None
            assert not listener.incoming and not client.connected
            continue
        assert stream(modem.station, request(bw, call=call)) is not None
        assert modem.station._take_link_setup(VF.link_setup_frame(
            'K7ABC', bw=bw, high_speed=False, compression='OFF'))
        client.poll(0)
        assert client.bandwidth == 500 and client.width == int(bw)
        assert bridge.link.service == service and bridge.link.bandwidth == int(bw)
        assert logs[-1]['service'] == service and logs[-1]['bandwidth_hz'] == int(bw)
        modem.station._disconnected()
        modem.poll()
        client.poll(0)
        assert not client.connected and client.width == 500
        assert logs[-1]['ended_utc'] and logs[-1]['bandwidth_hz'] == int(bw)
    native.close()


def test_listener_vara_all_cf_submits_through_its_private_session(listener, tmp_path):
    from hfmodem.contact.vchat import Flow
    from hfmodem.mailroom.chat import ChatRows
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
        mailbox=ChatRows(tmp_path), line_state=lambda: False)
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


def test_a_linked_retune_moves_the_linked_lanes_dial_pin(listener, monkeypatch):
    moved = []
    def tune(station, hz, *, lane, retuned, **kwargs):
        moved.append(lane)
        retuned()
    monkeypatch.setattr('hfmodem.station.listener.tune', tune)
    @contextmanager
    def hold():
        yield True
    listener._tune(14_122_000, 500, hold=hold, at_owner=True, lane='pactor')
    listener._tune(14_120_000, 500, hold=hold, at_owner=True)
    assert moved == [listener.station.lanes['pactor'], listener.station.lanes['vara']]


def test_pactor_redial_waits_for_clear_on_the_original_dial(listener, monkeypatch):
    channel = builtin('pchat20')
    listener.enter(channel)
    bridge = Bridge('pactor', 'N0CALL')
    bridge.listener = listener
    session = beacon_session(bridge, channel)
    session.call_options, session.transmit_refusal, session._band_fault = (None,), None, False
    calls = []
    bridge.admit('call', lambda: calls.append(3))
    with monkeypatch.context() as patch:
        patch.setattr('hfmodem.station.listener.busy.is_busy', lambda *a, **kw: (True, [], 5.))
        bridge.redial(lambda: calls.append(2))
        assert calls == [3]
    bridge.redial(lambda: calls.append(2))
    assert calls == [3, 2]
    listener.enter(builtin('pchat40'))
    session.flow.dial = listener.dial_hz
    with pytest.raises(PtcError, match='original dial'):
        bridge.redial(lambda: pytest.fail('called on a different dial'))


def test_pactor_connect_waits_for_the_channels_level_ceiling():
    called = []
    link = SimpleNamespace(mycall='N0CALL', mylevel=1, placed_level=lambda asked, *call: asked or 1,
                           takes_no_p3=lambda peer: False,
                           call=lambda peer, **options: called.append((peer, options)))
    host = PtcCarrier(link)
    host.call('K1ABC')
    assert host._outgoing
    assert host._cap == 1 and called[0][0] == 'K1ABC'


def test_listener_dispatch_holds_connected_and_data_until_chat_claims(listener):
    bridge = Bridge('vara', 'N0CALL')
    bridge.listener = listener
    bridge.factory().initialize('N0CALL')
    listener.hosts['vara'] = Host(lambda text: None, bridge.receive, write=lambda data: None)
    listener.table = {'N0CALL': 'sense'}
    listener.register(Service('chat', bridge.connected, bridge.released))
    listener.register(Service('mail', lambda link: pytest.fail('chat first record went to mail')))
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
    can_change_modem = True
    drafting = False
    _dropped = False
    operator_send = False
    intent = None
    beacon = None
    beacon_pending = False
    outgoing = False
    unsent = None
    slots = None
    stoppable = False

    def __init__(self):
        self.operator = SimpleNamespace(auto=True)
        self.parking = SimpleNamespace(store=Store())
        self.link = SimpleNamespace(profile=SimpleNamespace(takes_mail=False))
        self.client = SimpleNamespace(connected=False, bandwidth=500, width=500, mycall='W9SSJ', snr=None,
                                      lines_heard=0, waiting=False, close_answered=False)
        self.flow = SimpleNamespace(dial=None)
        self.steps = self.contact = self._closing_dial = None
        self.owed = False
        self.idle = True
        self.calls = []
        self.broadcast = SimpleNamespace(active=False, waiting=None)

    def _arrive(self, band, dial, channel):
        self.flow.band, self.flow.dial, self.flow.channel_plan = band, dial, channel

    def bye(self, text):
        self.calls.append(('bye', text))

    def command(self, line):
        self.calls.append(line)
        return True

    def call(self, call, **kwargs):
        self.calls.append(('/call', call, kwargs))

    def cancel_beacon(self):
        return False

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


@pytest.mark.parametrize('line, via', [('/call k1abc-1 rpr', ()), ('/call K1ABC-1 rpr via n0dig,N1DIG-2', ('N0DIG', 'N1DIG-2')),
                                       ('/call K1ABC-1 packet via N0DIG N1DIG-2', ('N0DIG', 'N1DIG-2'))])
def test_a_packet_station_is_called_by_ssid_and_through_digipeaters(roam, monkeypatch, line, via):
    calls = []
    monkeypatch.setattr(roam.stacks[line.split()[2]].session, 'call', lambda call, slot=None, **options: calls.append(
        (call, options.get('via', ()))), raising=False)
    roam.command(line)
    assert calls == [('K1ABC-1', via)]


def test_a_call_names_its_width_after_the_mode(roam, listener, monkeypatch):
    calls = []
    for mode in ('mercury', 'data2g', 'vara', 'pactor'):
        monkeypatch.setattr(roam.stacks[mode].session, 'call',
                            lambda call, slot=None, **options: calls.append(options.get('bandwidth')), raising=False)
    for line in ('mercury 2300', 'data2g 1200', 'vara 500', 'mercury'):
        roam.command(f'/call K1ABC {line}')
    assert calls == [2300, 1200, 500, None]
    for line, why in (('mercury 1200', 'mercury is not called at 1200 Hz; name 500 or 2300 or 2750'),
                      ('pactor 2300', 'pactor is not called at 2300 Hz')):
        roam.command(f'/call K1ABC {line}')
        assert listener.warnings[-1] == f'error: {why}'
    assert len(calls) == 4


def test_roam_moves_every_session_without_parking_or_disabling_any_receiver(roam, listener):
    for commands in listener.commands.values():
        commands.clear()
    roam.move(builtin('pchat40'))
    assert not listener.station.arbiter.parked
    assert all(stack.session.flow.dial == 7_120_000 for stack in roam.stacks.values())
    assert all(stack.session.flow.channel_plan.id == 'pchat40' for stack in roam.stacks.values())
    assert [stack.session.flow.channel_plan.profile for stack in roam.stacks.values()] == [PROFILES[m] for m in MODES]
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


def test_a_released_link_ends_for_chat_and_can_come_back():
    bridge = Bridge('vara', 'W9SSJ')
    link = SimpleNamespace(caller='K1ABC', called='W9SSJ', bandwidth=500)
    bridge.connected(link, 'line')
    assert bridge.board == 'line'
    bridge.data.incoming.extend(b'[PAT-')
    bridge.released(link)
    assert bridge.link is None and not bridge.data.incoming
    bridge.connected(link)
    assert bytes(bridge.command.incoming) == (b'CONNECTED K1ABC W9SSJ 500\rDISCONNECTED\r'
                                              b'CONNECTED K1ABC W9SSJ 500\r')
    assert bridge.link is link and bridge.board is None


def test_a_mail_link_holds_channel_hopping_until_disconnect(roam, listener):
    listener.table = {'N0CALL-10': 'mail'}
    listener.register(Service('mail', lambda link: None))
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
    assert set(roam.stacks) == set(listener.hosts) == {*MODES} - {'vara'}
    assert listener.warnings[-1] == f'vara stopped: VARA owner stopped; the session continues on {without("vara")}'
    roam.command('/cq')
    assert 'vara is not running' in listener.warnings[-1]
    roam.command('/cq ardop')
    assert roam.stacks['ardop'].session.calls == ['/cq']
    roam.move(builtin('pchat40'))
    assert listener.dial_hz == 7_120_000 and roam.active.protocol == 'pactor'
    roam.lost('pactor', 'gone')
    for mode in tuple(MODES)[3:]:
        roam.lost(mode, 'gone')
    with pytest.raises(Stopped, match='no other protocol is running'):
        roam.lost('ardop', 'gone')


def test_a_listener_runs_with_the_hosts_it_has_and_warns_about_the_rest(listener):
    from hfmodem.station.listener import Listener
    hosts = {mode: listener.hosts[mode] for mode in ('vara', 'ardop')}
    warned = []
    partial = Listener(listener.station, hosts, mycall='W9SSJ', warn=warned.append, clock=lambda: 10.)
    assert warned == [f'{mode}: not running; receiving vara, ardop only' for mode in MODES if mode not in hosts]
    for commands in listener.commands.values():
        commands.clear()
    partial.enter(builtin('pchat40'))
    assert partial.dial_hz == 7_120_000 and not listener.commands['pactor']
    assert listener.commands['vara'] and listener.commands['ardop']
    partial.close()


@pytest.mark.parametrize('width, command', [(None, 'BW500MAX2750'), (2300, 'BW2300MAX2750'), (500, 'BW500MAX2750')])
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
    assert listener.commands['vara'][-1] == (f'BW{width}MAX2750' if width else 'BW2300MAX2750')
    roam.move(builtin('vchat40'))
    assert listener.commands['vara'][-1] == command
    assert roam.stacks['vara'].session.client.bandwidth == (width or 500)
    assert filters == [max(500, width or 0), 2500, max(500, width or 0)]
    notices = [line for line in listener.warnings if 'vchat40' in line and
               ('call width' in line or 'slot width' in line)]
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
    for _ in range(len(MODES) + 1):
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
            (mode, channel) for first, channel in (('vara', 'vchat40'), ('pactor', 'pchat40'))
            for mode in (first, 'vara' if first == 'pactor' else 'pactor', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73',
                         'js8', 'rpr', 'packet', 'sitor', 'sabir')
            if channel == 'pchat40' or mode not in ('ion', 'modem73')]


@pytest.mark.parametrize('listener', [500], indirect=True)
def test_hopping_keeps_the_answer_limit(hopping, listener):
    roam, _, now, sent = hopping
    roam.command('/beacon hop 40')
    for channel in ('vchat40', 'pchat40'):
        roam._hop_tick()
        complete_arrival(roam)
        assert listener.channel.id == channel
        assert listener.vara_answer_max == 500 and listener.caps['pactor'] == 2
        assert listener.caps['ardop'] == '500MAX'
        now[0] += 900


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
    bridge.listener = SimpleNamespace(placing=lambda *args: None)
    bridge.host = Host(lambda command: None, bridge.receive, write=payloads.append)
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
        self.broken, self.starting = False, []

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


@pytest.mark.parametrize('listener', [500], indirect=True)
def test_restarting_and_changing_monitored_modes_keep_the_limit(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/channel pchat40')
    fail(roam, 'vara')
    listener.commands['vara'].clear()
    now[0] += 2
    roam.tick()
    assert listener.commands['vara'] == ['BW2300MAX500', 'LISTEN OFF']
    roam.command('/monitor ardop off')
    roam.command('/monitor ardop on')
    assert runtimes.started == ['vara', 'ardop']
    assert listener.caps['ardop'] == '500MAX'
    roam.command('/band 20 pactor')
    assert listener.vara_answer_max == 500 and listener.caps['pactor'] == 2


def test_a_failed_runtime_restarts_on_its_channel_with_its_beacon_and_hop_place(supervised, listener):
    """12-19 1607Z: the PTC owner failed mid-session; PACTOR left the hop and the session went on with VARA alone."""
    roam, runtimes, now = supervised
    listener.register(Service('chat', lambda link: None))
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
                                     f'the session continues on {without("pactor")}')
    now[0] += 1
    roam.tick()
    assert runtimes.started == []
    now[0] += 1
    listener.commands['pactor'].clear()
    roam.tick()
    assert runtimes.started == ['pactor'] and list(roam.stacks) == list(MODES)
    session = roam.stacks['pactor'].session
    assert session is not old and listener.hosts['pactor'] is not None
    assert listener.commands['pactor'] == ['MYLEVEL 4', 'MYCALL W9SSJ', 'MYAUX ,', 'CONTYPE 3']
    assert listener.caps == caps
    assert session.flow.channel_plan.id == 'pchat40' and session.flow.dial == listener.dial_hz == 7_120_000
    assert session.heard is listener.heard and session.operator is roam.operator
    assert session.parking.store is old.parking.store
    assert ('beacon', 15, 40.) in session.calls
    assert [c.id for c in roam._candidates()] == ['vchat40', 'pchat40']
    assert f'pactor restarted on pchat40; receiving {", ".join(MODES)}' in listener.warnings


def test_a_lost_host_is_its_own_protocols_failure_whichever_session_polled(supervised, listener):
    roam, runtimes, now = supervised
    def broken():
        raise PtcError('PTC write failed')
        yield
    listener.hosts['pactor'] = Host(listener.commands['pactor'].append, broken)
    roam.tick()
    assert set(roam.stacks) == {*MODES} - {'pactor'} and roam.restarts.keys() == {'pactor'}
    assert not listener.failed and runtimes.retired == [('pactor', False)]


def test_a_restart_waits_for_the_contact_in_another_mode_and_moves_no_dial(supervised, listener):
    roam, runtimes, now = supervised
    vara = roam.stacks['vara'].session
    vara.contact, vara.peer, vara.client.connected = object(), 'K9TST', True
    listener.dial_hz = 14_104_250
    fail(roam, 'ardop')
    for _ in range(5):
        now[0] += 3
        roam.tick()
    assert runtimes.started == [] and listener.dial_hz == 14_104_250
    assert [line for line in listener.warnings if line.startswith('ardop starts')] == [
        'ardop starts once the contact or call in progress is over']
    vara.contact, vara.client.connected = None, False
    now[0] += 1
    roam.tick()
    assert runtimes.started == ['ardop'] and 'ardop' in roam.stacks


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


def test_a_modem_that_has_not_run_yet_waits_for_the_station_in_words_of_its_own(listener):
    runtimes = Runtimes(listener)
    runtimes.starting, runtimes.unready_because = ['mercury'], 'the keying line is not verified low'
    listener.drop('mercury')
    roam = Roam(listener, [Stack(mode, FakeSession()) for mode in MODES if mode != 'mercury'], builtin('vchat20'),
                say=listener.warnings.append, clock=lambda: 100., runtimes=runtimes)
    roam.tick()
    assert listener.warnings[-1] == 'mercury joins once the station is ready (the keying line is not verified low)'


def test_a_modem_still_starting_with_the_console_joins_it_later(listener):
    now, runtimes = [100.], Runtimes(listener)
    runtimes.starting = ['mercury']
    listener.drop('mercury')
    roam = Roam(listener, [Stack(mode, FakeSession()) for mode in MODES if mode != 'mercury'], builtin('vchat20'),
                say=listener.warnings.append, clock=lambda: now[0], runtimes=runtimes)
    roam.tick()
    assert 'mercury' in roam.stacks and not roam.failures
    assert f'mercury started on vchat20; receiving {", ".join(MODES)}' in listener.warnings


def test_a_modem_that_is_still_starting_is_asked_again_and_is_no_failure(supervised, listener):
    from hfmodem.contact.chat_roam import NotYet
    roam, runtimes, now = supervised
    fail(roam, 'mercury')
    start, asked = runtimes.start, []

    def starting(mode):
        asked.append(now[0])
        if len(asked) < 9:
            raise NotYet('it is starting')
        return start(mode)
    runtimes.start = starting
    now[0] += 2
    for _ in range(9):
        assert 'mercury' not in roam.stacks
        roam.tick()
        now[0] += 1
    assert 'mercury' in roam.stacks and len(asked) == 9 and len(roam.failures['mercury']) == 1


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
        'so it is not restarted again; /mode pactor on tries once more; '
        f'the session continues on {without("pactor")}')
    assert len(runtimes.started) == RESTART_LIMIT - 1
    now[0] += 3600
    roam.tick()
    assert len(runtimes.started) == RESTART_LIMIT - 1 and not roam.restarts
    runtimes.broken = False
    roam.command('/monitor pactor on')
    assert runtimes.started[-1] == 'pactor' and 'pactor' in roam.stacks


def test_an_operator_stop_is_never_restarted(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/stop pactor')
    assert runtimes.retired == [('pactor', True)] and 'pactor' not in roam.stacks
    assert listener.warnings[-1] == f'Listening and answering in {without("pactor")}; off: pactor'
    fail(roam, 'ardop')
    roam.command('/monitor ardop off')
    assert listener.warnings[-1] == (
        f'Listening and answering in {", ".join(m for m in MODES if m not in ("pactor", "ardop"))}; off: pactor, ardop')
    now[0] += 3600
    roam.tick()
    assert runtimes.started == [] and set(roam.stacks) == {*MODES} - {'pactor', 'ardop'}
    roam.command('/stop vara')
    for mode in tuple(MODES)[3:]:
        roam.command(f'/stop {mode}')
    assert not roam.stacks and roam.command('/cq') is True
    assert listener.warnings[-1] == 'error: no protocol is running; /mode pactor on starts one'
    assert roam.command('/quit') is False


def test_monitor_shows_turns_on_and_off_and_leaves_only_the_modes_named(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/monitor vara,ardop only')
    assert list(roam.stacks) == ['vara', 'ardop']
    assert sorted(runtimes.retired) == sorted((mode, True) for mode in MODES if mode not in ('vara', 'ardop'))
    roam.command('/monitor')
    assert listener.warnings[-1] == ('Listening and answering in vara, ardop; off: '
                                     + ', '.join(mode for mode in MODES if mode not in ('vara', 'ardop')))
    roam.command('/monitor pactor on')
    assert runtimes.started == ['pactor'] and list(roam.stacks) == ['vara', 'pactor', 'ardop']
    roam.command('/monitor all')
    assert set(roam.stacks) == set(MODES)


def test_mode_turns_modes_on_and_off_and_leaves_only_those_named(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/mode VARA,ardop only')
    assert list(roam.stacks) == ['vara', 'ardop']
    roam.command('/mode ardop')
    assert roam.default_mode == 'ardop' and list(roam.stacks) == ['vara', 'ardop']
    roam.command('/mode vara off')
    assert list(roam.stacks) == ['ardop']
    roam.command('/mode pactor on')
    assert list(roam.stacks) == ['pactor', 'ardop'] and roam.default_mode == 'ardop'
    roam.command('/mode morse off')
    assert '/mode MODES on|off|only' in listener.warnings[-1] and list(roam.stacks) == ['pactor', 'ardop']


def test_a_mode_that_is_off_is_not_sent_in(supervised, listener):
    roam, runtimes, now = supervised
    roam.command('/monitor vara off')
    assert listener.warnings[-1] == f'vara is off; you now send in {roam.default_mode}' and roam.default_mode != 'vara'
    for line in ('/mode vara', '/cq vara', '/call K1ABC vara'):
        roam.command(line)
        assert listener.warnings[-1].startswith('error: vara is off; /mode vara on turns it on. On now: pactor, ')
    roam.command('/help cq')
    assert listener.warnings[-1].startswith('  On now: pactor, ')
    roam.command('/monitor vara on')
    assert roam.default_mode == 'vara'


@pytest.mark.parametrize('mode', ['ardop', 'pactor'], ids=['linked', 'beside'])
def test_a_mode_turned_off_during_a_contact_goes_once_it_ends(supervised, listener, mode):
    roam, runtimes, now = supervised
    linked = roam.stacks['ardop'].session
    linked.contact, linked.client.connected, linked.peer = {'peer': 'K1ABC'}, True, 'K1ABC'
    roam.command(f'/monitor {mode} off')
    assert f'{mode} turns off when the contact with K1ABC ends' in listener.warnings
    assert f'off after this contact: {mode}' in listener.warnings[-1]
    roam.tick()
    assert mode in roam.stacks and not runtimes.retired and mode in listener.off
    roam.command('/monitor')
    linked.contact, linked.client.connected = None, False
    roam.tick()
    assert mode not in roam.stacks and runtimes.retired == [(mode, True)]
    assert f'{mode} is off' in listener.warnings and mode not in listener.off
    now[0] += 3600
    roam.tick()
    assert not runtimes.started


def test_a_mode_turned_on_again_during_the_contact_stays(supervised, listener):
    roam, runtimes, now = supervised
    linked = roam.stacks['ardop'].session
    linked.contact, linked.client.connected, linked.peer = {'peer': 'K1ABC'}, True, 'K1ABC'
    roam.command('/monitor ardop off')
    roam.command('/monitor ardop on')
    linked.contact, linked.client.connected = None, False
    roam.tick()
    assert 'ardop' in roam.stacks and not runtimes.retired and not listener.off


def test_lost_audio_is_said_with_the_modes_to_turn_off(supervised, listener):
    roam, runtimes, now = supervised
    audio = listener.station.audio
    audio.overflows, audio.lost, audio.air_lost = 0, 0, 0
    said = lambda: [line for line in listener.warnings if "can't keep up" in line]
    roam.tick()
    for n in range(20):
        audio.overflows += 1
        now[0] += 60
        roam.tick()
        assert len(said()) == (0 if n < 2 else 1 if n < 17 else 2)
    others = [mode for mode in MODES if mode != 'vara']
    assert said()[0] == (f"This computer can't keep up with {len(MODES)} modes: received audio is being lost. "
                         f'Not heard so far: {", ".join(others)}; /mode {",".join(others)} off turns them off')
    assert set(roam.stacks) == set(MODES), 'nothing is turned off by itself'


def test_a_linked_mode_quits_before_one_that_may_owe_an_id(roam):
    order = []
    for name, stack in roam.stacks.items():
        stack.session.quit = lambda name=name: order.append(name)
    roam.stacks['pactor'].session.client.connected = True
    roam.active = roam.stacks['pactor']
    roam.quit()
    assert order == ['pactor', *(mode for mode in MODES if mode != 'pactor')]


def test_a_failure_while_quitting_is_not_restarted(supervised):
    roam, runtimes, now = supervised
    roam.quit()
    fail(roam, 'vara', ConnectionError('VARA owner stopped'))
    now[0] += 60
    roam.tick()
    assert runtimes.started == [] and runtimes.retired == [] and not roam.restarts


@pytest.mark.parametrize('line, named, rest', [
    ('/all pactor hello  there', 'pactor', 'hello  there'), ('/all cf pactor', 'pactor', 'cf'),
    ('/all slot 3 ARDOP', 'ardop', 'slot 3'), ('/all force vchat', 'vara', 'force'),
    ('/all vara', 'vara', ''), ('/all hello vara', None, 'hello vara'), ('/all cf', None, 'cf'),
    ('/all', None, '')])
def test_all_names_its_mode_first_or_after_a_keyword(line, named, rest):
    from hfmodem.contact.chat_roam import broadcast_args
    assert broadcast_args(line) == (named, rest)


def test_all_with_several_modes_running_and_none_named_sends_nothing_and_says_how(roam, listener):
    roam.command('/all cf')
    roam.command('/all hello hello hello')
    assert all(stack.session.calls == [] for stack in roam.stacks.values())
    assert listener.warnings[-1] == (f'error: {", ".join(MODES)} are running; '
                                     'name the mode, e.g. /all pactor TEXT; nothing sent')


def test_the_mode_named_holds_for_every_later_all_line_and_stop(roam):
    roam.command('/all cf pactor')
    for line in ('/all hello hello hello', '/all status', '/all force', '/all off'):
        roam.command(line)
    assert roam.stacks['pactor'].session.calls == ['/all cf', '/all hello hello hello', '/all status',
                                                   '/all force', '/all off']
    roam.command('/all vara QRV 40 m')
    roam.command('/all status')
    assert roam.stacks['vara'].session.calls == ['/all QRV 40 m', '/all status']
    roam.command('/all ardop')
    roam.command('/all hello')
    assert roam.stacks['ardop'].session.calls == ['/all hello']
    roam.stacks['ardop'].session.broadcast.waiting = 'hello'
    roam.command('/cq vara')
    roam.command('/stop')
    assert roam.stacks['ardop'].session.calls[-1] == '/stop'


def test_all_with_one_mode_running_needs_none_named(listener):
    roam = Roam(listener, [Stack('pactor', FakeSession())], builtin('pchat40'), say=listener.warnings.append)
    roam.command('/all cf')
    roam.command('/all hello')
    assert roam.stacks['pactor'].session.calls == ['/all cf', '/all hello']


def ptc_session(tmp_path, bridge, channel):
    """A PACTOR chat session on the PTC emulator, built as the listener builds it."""
    from hfhost.ptc import PtcClient
    from hfmodem.contact.pchat import PtcLink, chat
    from hfmodem.mailroom.chat import ChatRows
    from hfmodem.shrike.ptc import PtcHost, SimPeer
    from hfmodem.tests.bbs.test_ptc_entrance import Memory
    peer = SimPeer()
    host = PtcHost(peer, mycall='OLD')
    peer.attach(host)
    link = PtcLink(PtcClient(Memory(host), channel=31), 'N0CALL')
    link.heard_baud = lambda: host.heard_baud
    link.open(idle=True)
    said = []
    session = chat(link, plan(channel, 'pactor'), say=said.append, mailbox=ChatRows(tmp_path),
                   profile={'LOC': 'EN52WX'}, sleep=lambda s: host.tick(), client_factory=bridge.factory)
    bridge.session, bridge.native = session, session.host_bridge
    return session, host, peer, said


def test_all_pactor_on_a_listener_keys_the_robust_lead_and_p1_copy(listener, tmp_path):
    import base64
    from hfmodem.shrike import pchat_unproto, unproto
    channel = builtin('pchat40')
    bridge = Bridge('pactor', 'N0CALL')
    bridge.listener = listener
    bridge.host = listener.hosts['pactor'] = Host(lambda command: None, bridge.receive)
    session, host, peer, said = ptc_session(tmp_path, bridge, channel)
    roam = Roam(listener, [Stack('pactor', session), Stack('vara', FakeSession()), Stack('ardop', FakeSession())],
                channel, say=said.append)
    try:
        roam.command('/all cf pactor')
        roam.command('/all hello hello hello')
        for _ in range(800):
            host.tick()
            session.tick(0)
            if any(line.startswith('Broadcast: a host transmission') for line in said):
                break
        copy = pchat_unproto.envelope(3, 'N0CALL', 'ALL', base64.b64encode(b'hello hello hello').decode())
        assert peer.unproto == [(copy, 100, 1)]
        assert [line for line in said if line.startswith('TX ')] == [
            f'TX broadcast (robust lead + P1 unproto 100 Bd, {unproto.keyed_seconds(copy, 100, 1):.1f} s)']
        assert not [line for line in said + listener.warnings if 'no KISS port' in line]
        assert all(stack.session.calls == [] for mode, stack in roam.stacks.items() if mode != 'pactor')
    finally:
        session.parking.store.close()


@pytest.mark.parametrize('name, form', [('pchat40', 'RUP + P1 unproto 100 Bd'), ('vchat40', 'P1 unproto 100 Bd')])
def test_a_pactor_beacon_keys_its_wide_lead_only_where_the_channel_has_room(listener, tmp_path, monkeypatch, name, form):
    from hfmodem.contact.chat_geometry import FORMS, fits
    from hfmodem.shrike import onair
    channel = builtin(name)
    listener.enter(channel)
    bridge = Bridge('pactor', 'N0CALL')
    bridge.listener = listener
    bridge.host = listener.hosts['pactor'] = Host(lambda command: None, bridge.receive)
    session, host, peer, said = ptc_session(tmp_path, bridge, channel)
    bridge.native.lead_fits = lambda: fits(listener.channel, FORMS['robust-unproto'])
    bridge.native.link.narrow_unproto = lambda: setattr(host, 'unproto_robust', False)
    keyed, send = [], peer.send_unproto
    peer.send_unproto = lambda *job, robust=True: (keyed.append((job, robust)), send(*job, robust=robust))
    try:
        session.flow.dial = channel.calling_hz
        bridge.beacon('20AEN52WXN0CALL')
        for _ in range(800):
            host.tick()
            if keyed:
                break
        (job, robust), = keyed
        assert bridge.native.keyed[0] == form and host.unproto_robust
        audio = []
        monkeypatch.setattr(onair.session, 'write_wav', lambda path, samples: audio.append(np.asarray(samples)))
        onair.RadioTx(None, transmit=False, outdir=tmp_path).send_unproto(*job, robust=robust)
        power = np.abs(np.fft.rfft(audio[0])) ** 2
        hz = np.fft.rfftfreq(len(audio[0]), 1 / onair.FS)
        outside = power[abs(hz - 1500) > 250].sum() / power.sum()
        assert (outside > .2) == (name == 'pchat40') and (name == 'pchat40' or outside < .02)
    finally:
        session.parking.store.close()


def ardop_session(tmp_path, listener, channel):
    from hfmodem.contact.vchat import Flow
    from hfmodem.mailroom.chat import ChatRows
    from hfmodem.contact.wire_profile import ArdopWireProfile
    sender, host, _, _, audio = modem_host()
    bridge = Bridge('ardop', 'N0CALL')
    bridge.listener, bridge.native = listener, host
    host._send_cmd = lambda text: bridge.emit('line', text)
    bridge.host = listener.hosts['ardop'] = Host(host._dispatch, bridge.receive, write=sender.transmit)
    client = bridge.factory()
    client.initialize('N0CALL')
    flow = Flow(client, lambda hz: None, band=channel.band, channel=plan(channel, 'ardop'),
                wire_profile=ArdopWireProfile())
    flow.dial = channel.calling_hz
    said = []
    session = bridge.session = Session(client, flow, say=said.append, mailbox=ChatRows(tmp_path),
                                       line_state=lambda: False)
    client.event = session.handle
    return session, sender, audio, said


def test_all_ardop_keys_one_fec_frame_carrying_the_text_as_its_beacon_does(listener, tmp_path):
    from hfmodem.contact.pchat import broadcast_payload
    from hfmodem.kestrel.broadcast import encode_ui
    from hfmodem.kestrel.ui import UIFrame
    channel = builtin('pchat40')
    listener.enter(channel)
    session, sender, audio, said = ardop_session(tmp_path, listener, channel)
    roam = Roam(listener, [Stack('ardop', session), Stack('vara', FakeSession()), Stack('pactor', FakeSession())],
                channel, say=said.append)
    try:
        roam.command('/all ardop cf')
        while session.steps is not None:
            session.tick(0)
        roam.command('/all ardop QRV 40 m')
        session.tick(0)
        drain(sender)
        for _ in range(50):
            session.tick(0)
            if session.broadcast.outcome is not None:
                break
        assert session.broadcast.outcome == 'complete' and not session.client.pending
        frames = [decode(np.pad(samples, (2400, 4800)))[0] for samples in audio]
        assert all(frame.ok for frame in frames) and frames[-1].name == 'IDFrame'
        frame, = frames[:-1]
        assert frame.name.startswith('4FSK.500.100.')
        assert frame.payload == broadcast_payload(UIFrame.from_ax25(encode_ui('N0CALL', 'ALL', b'QRV 40 m'), command=1))
        assert frame.payload == b'<3|N0CALL|ALL|UVJWIDQwIG0=|' + frame.payload[-2:]
        roam.command('/all ' + 'x' * 34)
        assert said[-1] == 'error: an ARDOP broadcast is one FEC frame: at most 33 bytes of text'
        assert all(stack.session.calls == [] for mode, stack in roam.stacks.items() if mode != 'ardop')
    finally:
        session.parking.store.close()
        sender.stop()


@pytest.mark.parametrize('line', ['/follow all', '/slots'])
def test_the_slot_commands_reach_vara_whatever_mode_sent_last(listener, line):
    channel = builtin('vchat40')
    listener.enter(channel)
    said, watching = [], FakeSession()
    watching.slots = object()
    roam = Roam(listener, [Stack('ardop', FakeSession()), Stack('vara', watching), Stack('pactor', FakeSession())],
                channel, say=said.append)
    roam.command('/beacon now ardop')
    assert roam.active.protocol == 'ardop'
    roam.command(line)
    assert watching.calls[-1] == line
    roam.command('/beacon help')
    assert said[-1].startswith('error: use /beacon')


@pytest.mark.parametrize('recognize, upgrade', [(False, False), (True, False), (False, True), (True, True)])
def test_setting_a_mode_ends_with_the_choice_and_status_always_gives_both_settings(roam, recognize, upgrade):
    said = []
    roam.say = said.append
    roam.recognize, roam.upgrade = recognize, upgrade
    roam.command('/mode ardop')
    assert said[-1].startswith('Default mode: ardop')
    assert any(line.startswith('Recognizing hfmodem stations:') for line in said) == (recognize or upgrade)
    for query in ('/mode', '/status'):
        said.clear()
        roam.command(query)
        assert sum(line.startswith('Recognizing hfmodem stations:') for line in said) == 1


def test_the_default_mode_is_the_operators_until_a_channel_is_named(listener):
    channel = builtin('vchat40')
    listener.enter(channel)
    said = []
    roam = Roam(listener, [Stack(mode, FakeSession()) for mode in ('vara', 'pactor', 'ardop')], channel, say=said.append)
    calls = {mode: stack.session.calls for mode, stack in roam.stacks.items()}
    roam.command('/status')
    assert 'Default mode: vara, from vchat40; also receiving pactor, ardop; /mode changes it' in said
    roam.command('/mode ardop')
    assert said[-1].startswith('Default mode: ardop; also receiving vara, pactor')
    roam.command('/cq')
    roam.command('/beacon now pactor')
    assert calls['ardop'][-1] == '/cq' and calls['pactor'][-1] == '/beacon now'
    roam.command('/beacon now')
    assert calls['ardop'][-1] == '/beacon now'
    roam.command('/mode morse')
    assert said[-1].startswith('error: use /mode') and roam.default_mode == 'ardop'
    roam.command('/channel vchat20')
    assert roam.default_mode == 'vara'


@pytest.mark.parametrize('line', ('/call N1ABC packet', '/call N1ABC hf-packet', '/mode robust', '/mode rpr'))
def test_a_packet_mode_named_wrongly_is_told_which_is_which(listener, line):
    said = []
    roam = Roam(listener, [Stack('vara', FakeSession())], builtin('vchat20'), say=said.append)
    roam.command(line)
    assert said[-1].startswith('error: ') and said[-1].endswith(PACKETS)


def test_choosing_either_packet_mode_says_which_it_is(roam):
    said = []
    roam.say = said.append
    roam.command('/mode packet')
    assert roam.default_mode == 'packet' and said[-1] == PACKETS


def test_following_a_slot_leaves_another_modes_contact_on_its_dial():
    session = SimpleNamespace(contact_elsewhere=lambda: 'ARDOP')
    with pytest.raises(HostError, match='ARDOP has the contact'):
        Session._check_follow_retune(session)


def test_an_ardop_beacon_the_station_declines_is_said_and_the_stack_stays(listener, tmp_path):
    """2026-12-20 02:53Z on pchat80: the refusal arrived as a FAULT line and ended ARDOP."""
    channel = builtin('pchat40')
    listener.enter(channel)
    session, sender, audio, said = ardop_session(tmp_path, listener, channel)
    try:
        session.monitor()
        session.command('/beacon force')
        session.tick(0)
        assert session.steps is not None
        sender.abort()
        session.client.bridge.native.modem_refused('not sent: refused by part97')
        for _ in range(5):
            session.tick(0)
        assert 'ARDOP: not sent: refused by part97' in said
        assert any(line.startswith('error: ') or 'not sent' in line for line in said)
        assert session.steps is None and 'ardop' in listener.hosts
    finally:
        session.parking.store.close()
        sender.stop()


def test_chat_says_whether_an_ardop_link_is_encrypted(listener):
    bridge, said = Bridge('ardop', 'N0CALL'), []
    bridge.session = SimpleNamespace(say=said.append)
    bridge.emit('line', 'STATUS ENCRYPTION: link with K7ABC is in the clear')
    assert list(bridge.receive()) == [] and not bridge.command.incoming
    assert said == ['ARDOP: link with K7ABC is in the clear']


def test_an_incoming_burst_call_does_not_end_our_own_fec_frame(listener):
    bridge = Bridge('ardop', 'N0CALL')
    bridge.fec = 0
    bridge.emit('line', 'PENDING')
    bridge.emit('line', 'CANCELPENDING')
    assert list(bridge.receive()) == [] and not bridge.command.incoming
    bridge.emit('line', 'NEWSTATE DISC')
    list(bridge.receive())
    assert bytes(bridge.command.incoming) == b'CANCELPENDING\r' and bridge.fec is None
    bridge.emit('line', 'PENDING')
    assert list(bridge.receive()) == [('line', 'PENDING')]


def test_an_ardop_call_the_station_declines_ends_as_a_failed_call(listener):
    bridge = Bridge('ardop', 'N0CALL')
    said = []
    bridge.session = SimpleNamespace(say=said.append)
    bridge.outgoing = True
    bridge.emit('line', 'FAULT ARQCALL STATION CHANNEL OWNER BUSY')
    assert list(bridge.receive()) == []
    assert said == ['ARDOP: ARQCALL STATION CHANNEL OWNER BUSY']
    assert bytes(bridge.command.incoming) == b'WRONG\rDISCONNECTED\r' and not bridge.outgoing
    bridge.emit('fault', 'ARDOP receive failed: decoder')
    with pytest.raises(HostError, match='receive failed'):
        list(bridge.receive())


def test_an_ardop_session_stops_through_its_abort_fence(listener, tmp_path):
    """2026-12-20 22:03Z: closing raised `unsupported ARDOP chat command VERSION`."""
    channel = builtin('pchat40')
    listener.enter(channel)
    session, sender, audio, said = ardop_session(tmp_path, listener, channel)
    try:
        session.client.finish(session.flow.close_steps(abort_only=True))
        assert not session.client.connected and session.client.sequence
    finally:
        session.parking.store.close()
        sender.stop()


@pytest.mark.parametrize('command', (0, 1))
def test_an_aprs_report_heard_over_vara_goes_with_the_others(tmp_path, monkeypatch, command):
    from hfmodem.ax25 import aprs_log
    from hfmodem.kestrel.ui import UIAddress, UIFrame
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    client = Bridge('vara', 'N0CALL').factory()
    addresses = UIAddress('APRS', 0, 0xE0), UIAddress('N1CALL', 9), UIAddress('N2DIG', 0, 0xE1)
    frame = UIFrame(command, addresses, 3, 0xF0, b'!4300.00N/08900.00W>mobile')
    client.receive_frame(0, command, frame.ax25())
    [one] = aprs_log.stations(0)
    assert (one['call'], one['mode'], one['path'], one['what']) == ('N1CALL-9', 'vara', 'N2DIG*', 'car')
