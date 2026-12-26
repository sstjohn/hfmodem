# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PING, CALLBW and the settings that shape a call do what the host interface says."""
import socket
import threading

import numpy as np
import pytest
from scipy.signal import hilbert

from hfmodem.besra.arq import session as S
from hfmodem.besra.arq.modem import BesraModem, TransmissionRetired
from hfmodem.besra.frame import callsign, frame as F
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.phy import modulator
from hfmodem.besra.phy.demodulator import Demodulator, decode
from hfmodem.besra.sim.air import StepAir

PING, PINGACK = 0x3E, 0x3D


class Station:
    def __init__(self, call, air=None):
        self.modem = BesraModem()
        self.host = HostServer(self.modem, control_port=0, data_port=0, quiet=True)
        self.events, self.data, self.sent = [], [], []
        self.host._send_cmd = self.events.append
        self.host._send_data = lambda tag, blob: self.data.append((tag, blob))
        self.modem.audio_out = self.sent.append
        if air is not None:
            air.join(self.modem)
            relay = self.modem.audio_out
            self.modem.audio_out = lambda samples: (self.sent.append(samples), relay(samples))
        self.modem.start(self.host, threaded=False)
        self('MYCALL ' + call)

    def __call__(self, line):
        self.host._dispatch(line)
        return self.events[-1]

    def heard(self, word):
        return [line for line in self.events if line.split()[0] == word]

    def types(self):
        return [f.type for samples in self.sent for f in decode(np.pad(samples, (2400, 4800)))]


def noise(level):
    rng = np.random.default_rng(3)
    return lambda x: np.clip(x + rng.normal(0, level, len(x)), -32768, 32767).astype('<i2')


def pair(channel=None):
    air = StepAir(channel)
    caller, listener = Station('W9SSJ', air), Station('K7ABC', air)
    listener('LISTEN TRUE')
    return air, caller, listener


def test_ping_is_answered_and_both_hosts_hear_of_it():
    air, caller, listener = pair(noise(300))
    caller('ping K7abc 3')
    assert 'ping K7abc 3' in caller.events            # the original line, case kept
    air.run(max_time=30, quiet_ticks=200)
    assert caller.types() == [PING] and listener.types() == [PINGACK]
    (heard,) = listener.heard('PING')
    word, calls, snr, quality = heard.split()
    assert calls == 'W9SSJ>K7ABC' and 0 < int(snr) <= 21 and 30 <= int(quality) <= 100
    assert listener.heard('PINGREPLY') == ['PINGREPLY']
    (answer,) = caller.heard('PINGACK')
    assert abs(int(answer.split()[1]) - int(snr)) <= 1
    assert caller.modem.state == listener.modem.state == ArdopState.DISC


PAYLOAD = callsign.pack_callsign('W9SSJ') + callsign.pack_callsign('K7ABC')


@pytest.mark.parametrize('offset_hz', (0., 3.3))
@pytest.mark.parametrize('snr_db', (-5, 0, 5, 10, 15, 20, 30, None))
def test_ping_reports_its_signal_to_noise_in_3_khz(snr_db, offset_hz):
    clean = modulator.render_frame(PING, PAYLOAD).astype(float) * .1
    clean = np.real(hilbert(clean) * np.exp(2j * np.pi * offset_hz / 12000 * np.arange(len(clean))))
    power = np.mean(clean[2000:-2000] ** 2)
    audio = np.pad(clean, (2400, 4800))
    if snr_db is not None:
        # Samples at 12 kHz carry 6 kHz of noise, twice what 3 kHz holds.
        audio += np.random.default_rng(5).normal(0, np.sqrt(2 * power / 10 ** (snr_db / 10)), len(audio))
    (frame,) = decode(np.rint(audio).astype('<i2'))
    assert frame.type == PING and frame.ok
    assert abs(frame.sn_db - min(21, 99 if snr_db is None else snr_db)) <= 1
    assert frame.quality >= (98 if snr_db is None or snr_db >= 10 else 60)


def test_a_ping_answer_carries_the_unconnected_session():
    air, caller, listener = pair()
    caller('PING K7ABC 1')
    air.run(max_time=20, quiet_ticks=100)
    (answer,) = decode(np.pad(listener.sent[0], (2400, 4800)))
    assert (answer.type, answer.session_id) == (PINGACK, 0xFF)


def test_a_ping_answer_naming_a_session_is_not_taken():
    caller = Station('W9SSJ')
    caller('PING K7ABC 1')
    for session in (0x51, 0xFF):
        caller.modem.receive_audio(modulator.render_frame(PINGACK, sn=3, quality=80, session_id=session))
        assert caller.heard('PINGACK') == (['PINGACK 3 80'] if session == 0xFF else [])


def heard(samples, offset_hz, snr_db, seed, expected=None):
    x = samples.astype(float) * .3
    power = np.mean(x[2000:-2000] ** 2)
    x = np.real(hilbert(x) * np.exp(2j * np.pi * offset_hz / 12000 * np.arange(len(x))))
    x = np.pad(x, (2400 + 97 * seed, 4800))
    if snr_db is not None:
        x += np.random.default_rng(seed).normal(0, np.sqrt(2 * power / 10 ** (snr_db / 10)), len(x))
    return Demodulator(expect_session=lambda: expected).decode(np.rint(x).astype('<i2'))


@pytest.mark.parametrize('leader_ms', (120, 240, 320, 480, 960))
@pytest.mark.parametrize('offset_hz', (0, 50, -50))
@pytest.mark.parametrize('snr_db', (None, 20, 5))
def test_a_ping_is_read_whatever_its_leader(leader_ms, offset_hz, snr_db):
    for seed, target in enumerate(('K7ABC', 'W1AW', 'VE3XYZ-3', 'DL1XYZ')):
        payload = callsign.pack_callsign('W9SSJ') + callsign.pack_callsign(target)
        frames = heard(modulator.render_frame(PING, payload, leader_ms=leader_ms), offset_hz, snr_db, seed)
        assert [(f.type, f.ok) for f in frames] == [(PING, True)]


@pytest.mark.parametrize('leader_ms', (240, 280, 400, 600))
def test_a_ping_answer_is_read_whatever_its_leader(leader_ms):
    answer = modulator.render_frame(PINGACK, sn=3, quality=80, leader_ms=leader_ms)
    for seed in range(5):
        frames = heard(answer, 0, 10, seed, expected=0xFF)
        assert [(f.type, f.session_id, f.pingack_sn_db) for f in frames] == [(PINGACK, 0xFF, 3)]


def test_ping_has_twice_the_leader_of_its_answer():
    air, caller, listener = pair()
    for station in (caller, listener):
        station('LEADER 200')
    caller('PING K7ABC 1')
    air.run(max_time=20, quiet_ticks=100)
    assert len(caller.sent[0]) == len(modulator.render_frame(PING, PAYLOAD, leader_ms=400))
    assert len(listener.sent[0]) == len(modulator.render_frame(PINGACK, sn=0, quality=30, leader_ms=200))
    assert caller.heard('PINGACK')


@pytest.mark.parametrize('line', ('PING K7ABC 2', 'SENDID', 'TWOTONETEST', 'FECSEND TRUE'))
def test_receive_only_sends_nothing(line):
    station = Station('W9SSJ')
    station('PROTOCOLMODE RXO')
    assert station(line).startswith('FAULT ') and 'Not from mode RXO' in station.events[-1]
    assert not station.sent


@pytest.mark.parametrize('start', ('PING K7ABC 9', 'ARQCALL K7ABC 9'))
@pytest.mark.parametrize('stop,resume', (('PROTOCOLMODE RXO', 'PROTOCOLMODE ARQ'), ('CODEC FALSE', 'CODEC TRUE')))
def test_going_receive_only_or_offline_ends_what_was_repeating(start, stop, resume):
    air = StepAir()
    caller = Station('W9SSJ', air)
    caller(start)
    assert not caller(stop).startswith('FAULT')
    air.run(max_time=20, quiet_ticks=100)
    caller(resume)
    air.run(max_time=40, quiet_ticks=100)
    assert len(caller.sent) == 1 and not caller.modem.pinging


QUIET = ('PROTOCOLMODE RXO', 'CODEC FALSE')


def connected():
    air, caller, listener = pair()
    for station in (caller, listener):
        station('BESRABURST FALSE')
    caller('ARQCALL K7ABC 3')
    air.run(max_time=15)
    assert caller.modem.connected and listener.modem.connected
    return air, caller, listener


@pytest.mark.parametrize('quiet', QUIET)
@pytest.mark.parametrize('ends', (False, True))
def test_an_identification_due_waits_for_a_quiet_station_to_resume(quiet, ends):
    air, caller, listener = connected()
    session = listener.modem._session._session
    for _ in range(2):
        listener.modem.receive_audio(modulator.render_frame(S.DISC, session_id=session))
    assert listener.modem.identification_pending
    listener.sent.clear()
    listener.data.clear()
    now = listener.modem._clock
    assert not listener(quiet).startswith('FAULT')
    listener('ABORT')
    assert listener('MYCALL K7XYZ') == 'MYCALL now K7XYZ'
    for later in (4, 6, 700):
        listener.modem.tick(now + later)
    assert not listener.sent and not listener.data
    if ends:
        listener.modem.stop()
        assert not listener.sent
        return
    listener('PROTOCOLMODE ARQ' if quiet.endswith('RXO') else 'CODEC TRUE')
    for later in (701, 702, 800):
        listener.modem.tick(now + later)
    assert listener.types() == [0x30] and b'K7ABC' in listener.data[0][1]
    assert not listener.modem.identification_pending


@pytest.mark.parametrize('quiet', QUIET)
def test_an_identification_abort_started_and_a_pause_cut_is_sent_on_resume(quiet):
    station = Station('W9SSJ')
    modem, play = station.modem, station.modem.audio_out
    modem._closing_id = (5, ('W9SSJ', '', 'FALSE'))

    def cut(samples):
        modem.hold_transmit(True)
        raise InterruptedError
    modem.audio_out = cut
    station('ABORT')
    assert not station.heard('FAULT')
    station(quiet)
    modem.hold_transmit(False)
    modem.audio_out = play
    modem.tick(1)
    assert not station.sent
    station('PROTOCOLMODE ARQ' if quiet.endswith('RXO') else 'CODEC TRUE')
    for now in (2, 3, 60):
        modem.tick(now)
    assert station.types() == [0x30]


def test_abort_leaves_an_identification_due_while_another_mode_has_the_channel():
    station = Station('W9SSJ')
    station.modem._closing_id = (5, ('W9SSJ', '', 'FALSE'))
    station.modem.may_identify = lambda: False
    station('ABORT')
    station.modem.tick(10)
    assert not station.sent and station.modem.identification_pending
    station.modem.may_identify = lambda: True
    for now in (11, 12):
        station.modem.tick(now)
    assert station.types() == [0x30]


@pytest.mark.parametrize('quiet', QUIET)
def test_an_identification_cut_short_is_sent_on_resume(quiet):
    air, caller, listener = connected()
    session = listener.modem._session._session
    listener.sent.clear()
    play = listener.modem.audio_out

    def cut(samples):
        listener.modem.hold_transmit(True)
        raise InterruptedError
    listener.modem.audio_out = cut
    with pytest.raises(TransmissionRetired):
        listener.modem.receive_audio(modulator.render_frame(S.END, session_id=session))
    listener(quiet)
    listener.modem.hold_transmit(False)
    listener.modem.audio_out = play
    listener('PROTOCOLMODE ARQ' if quiet.endswith('RXO') else 'CODEC TRUE')
    listener.modem.tick(listener.modem._clock + 1)
    assert listener.types() == [0x30]


@pytest.mark.parametrize('quiet', QUIET)
def test_a_quiet_station_does_not_answer_a_peers_disconnect(quiet):
    air, caller, listener = connected()
    session = listener.modem._session._session
    assert not listener(quiet).startswith('FAULT')
    assert listener.heard('DISCONNECTED')
    listener.sent.clear()
    for _ in range(2):
        listener.modem.receive_audio(modulator.render_frame(S.DISC, session_id=session))
    listener.modem.tick(60)
    assert not listener.sent


@pytest.mark.parametrize('quiet', QUIET)
@pytest.mark.parametrize('start', ('PING K7ABC 9', 'ARQCALL K7ABC 9', 'FECSEND TRUE'))
def test_a_frame_on_the_air_is_cut_short(start, quiet):
    modem = BesraModem(threaded=True)
    host = HostServer(modem, control_port=0, data_port=0, quiet=True)
    keyed, stopped, played = threading.Event(), threading.Event(), []

    def play(samples):
        played.append(samples)
        keyed.set()
        for _ in range(2000):
            if modem.transmit_held:
                stopped.set()
                raise InterruptedError('cut')
            threading.Event().wait(.01)

    modem.audio_out = play
    host.start()
    try:
        with (socket.create_connection(('127.0.0.1', host.control_port)) as command,
              socket.create_connection(('127.0.0.1', host.data_port)) as data):
            command.sendall(b'MYCALL W9SSJ\r')
            if start.startswith('FECSEND'):
                data.sendall(b'\x00\x05hello')
                command.sendall(b'PROTOCOLMODE FEC\r')
                while not modem.queued:
                    threading.Event().wait(.01)
            command.sendall(start.encode() + b'\r')
            assert keyed.wait(20)
            command.sendall(quiet.encode() + b'\r')
            assert stopped.wait(10)
            reply = b''
            command.settimeout(10)
            while quiet.replace(' ', ' now ').encode() not in reply:
                reply += command.recv(4096)
            assert modem.state == (ArdopState.DISC if quiet.endswith('RXO') else ArdopState.OFFLINE)
            threading.Event().wait(.5)
            assert len(played) == 1 and not modem.transmit_held
    finally:
        host.stop()


def test_a_stopped_codec_can_start_and_call_again():
    air, caller, listener = connected()
    caller('CODEC FALSE')
    assert caller.modem.state == ArdopState.OFFLINE and caller('CODEC') == 'CODEC FALSE'
    listener('ABORT')
    caller('CODEC TRUE')
    caller.events.clear()
    caller('ARQCALL K7ABC 3')
    air.run(max_time=30)
    assert caller.heard('CONNECTED')


def test_busy_detector_off_is_accepted():
    station = Station('W9SSJ')
    assert station('BUSYDET 0') == 'BUSYDET now 0' and station('BUSYDET') == 'BUSYDET 0'


def test_unanswered_ping_is_sent_the_stated_number_of_times():
    air, caller, listener = pair()
    listener('ENABLEPINGACK FALSE')
    caller('PING K7ABC 3')
    air.run(max_time=40, quiet_ticks=200)
    assert caller.types() == [PING] * 3
    assert len(listener.heard('PING')) == 3 and not listener.sent


@pytest.mark.parametrize('setting', ('LISTEN FALSE', 'MYCALL K7XYZ', 'PROTOCOLMODE RXO'))
def test_ping_is_not_answered_when_not_listening_or_not_addressed(setting):
    air, caller, listener = pair()
    listener(setting)
    caller('PING K7ABC 1')
    air.run(max_time=20, quiet_ticks=100)
    assert caller.sent and not listener.sent


def test_an_auxiliary_call_answers_a_ping():
    air, caller, listener = pair()
    listener('MYCALL K7XYZ')
    listener('MYAUX K7ABC')
    caller('PING K7ABC 1')
    air.run(max_time=20, quiet_ticks=100)
    assert listener.types() == [PINGACK] and caller.heard('PINGACK')


@pytest.mark.parametrize('line', ('PING', 'PING K7ABC', 'PING K7ABC 0', 'PING K7ABC x', 'PING ! 2'))
def test_bad_ping_sends_nothing(line):
    station = Station('W9SSJ')
    assert station(line) == 'FAULT Syntax Err: ' + line and not station.sent


def test_abort_ends_a_ping():
    air = StepAir()
    caller = Station('W9SSJ', air)
    caller('PING K7ABC 9')
    caller('ABORT')
    air.run(max_time=20, quiet_ticks=100)
    assert caller.types() == [PING]


def test_a_call_takes_over_from_a_ping():
    air = StepAir()
    caller = Station('W9SSJ', air)
    caller('PING K7ABC 9')
    assert caller('ARQCALL K7ABC 1') == 'ARQCALL K7ABC 1'
    air.run(max_time=12, quiet_ticks=100)
    assert caller.types().count(PING) == 1


def test_monitor_off_hides_other_stations_ping_and_id():
    air, caller, listener = pair()
    bystander = Station('N0CALL', air)
    bystander('MONITOR FALSE')
    caller('PING K7ABC 1')
    air.run(max_time=20, quiet_ticks=100)
    caller('SENDID')
    air.run(max_time=40, quiet_ticks=100)
    assert listener.heard('PING') and listener.data
    assert not bystander.heard('PING') and not bystander.data


@pytest.mark.parametrize('arqbw,callbw,request_type,ack,passband', (
    ('500MAX', '2000MAX', S.CONREQ_MAX[2000], 'CONNECTED K7ABC 2000', 2000),
    ('2000MAX', '500FORCED', S.CONREQ_FORCED[500], 'CONNECTED K7ABC 500', 500),
    ('1000MAX', 'UNDEFINED', S.CONREQ_MAX[1000], 'CONNECTED K7ABC 1000', 1000)))
def test_callbw_sets_the_width_of_a_call_and_of_nothing_else(arqbw, callbw, request_type, ack, passband):
    air, caller, listener = pair()
    listener('ARQBW 2000MAX')
    for station in (caller, listener):
        station('BESRABURST FALSE')
    caller('ARQBW ' + arqbw)
    assert caller('CALLBW ' + callbw) == 'CALLBW now ' + callbw
    caller('ARQCALL K7ABC 2')
    assert caller.types() == [request_type]
    assert caller.modem.emission_bandwidth == passband
    caller('CALLBW UNDEFINED')
    air.run(max_time=15)
    assert ack in caller.events
    caller('ABORT')
    assert caller('ARQBW') == 'ARQBW ' + arqbw
    assert caller.modem.bandwidth == int(arqbw.removesuffix('MAX'))
    assert not caller.modem._session.bandwidth_forced


def test_fskonly_keeps_the_climb_and_burst_off_the_air():
    station = Station('W9SSJ')
    assert station('FSKONLY TRUE') == 'FSKONLY now TRUE'
    assert station.modem._session.burst is None
    session = station.modem._session
    session._session_bw = 500
    session.queue_data(bytes(4000))
    for _ in range(40):
        session._acks_at_rung, session._avg_quality = 9, 100
        session._shift_up()
    assert F.FRAMES[session._data_type()].mod is F.Mod.FSK4
    assert station('FSKONLY FALSE') == 'FSKONLY now FALSE'
    assert session.burst is not None
    session._acks_at_rung, session._avg_quality = 9, 100
    session._shift_up()
    assert F.FRAMES[session._data_type()].mod is not F.Mod.FSK4


@pytest.mark.parametrize('line,kept', (
    ('BUSYBLOCK TRUE', 'FALSE'), ('EXTRADELAY 40', '0'), ('FASTSTART TRUE', 'FALSE'),
    ('SQUELCH 6', '5'), ('BUSYDET 6', '5'), ('TUNINGRANGE 150', '100'), ('INPUTNOISE 5', '0')))
def test_settings_besra_has_no_use_for_say_so(line, kept):
    station = Station('W9SSJ')
    name = line.split()[0]
    assert station(line).startswith(f'FAULT {line} unsupported: ')
    assert station(name) == f'{name} {kept}'
    assert station(f'{name} {kept}') == f'{name} now {kept}'


@pytest.mark.parametrize('line, reply', (
    ('HIGHLATITUDE TRUE', 'HIGHLATITUDE FALSE'), ('HIGHLATITUDE', 'HIGHLATITUDE FALSE'),
    ('HIGHLATITUDE 1', 'FAULT HIGHLATITUDE expected TRUE or FALSE'),
    ('SLOWCPU TRUE', 'SLOWCPU now FALSE'), ('MONITORFEED TRUE', 'MONITORFEED FALSE'),
    ('TUNERANGE 50', 'TUNERANGE now 100'), ('TUNERANGE', 'TUNERANGE 100'),
    ('TUNERANGE 60', 'FAULT Syntax Err: TUNERANGE 60'), ('ARQTIMEOUT 600', 'ARQTIMEOUT now 600'),
    ('ARQTIMEOUT 601', 'FAULT Syntax Err: ARQTIMEOUT 601'), ('BREAK', 'BREAK'),
    ('RADIOFREQ 7102000', 'FAULT RADIOFREQ 7102000'), ('PATHCHECK K7ABC', 'FAULT PATHCHECK not recognized'),
    ('ARQCALL K7ABC 31', 'FAULT Syntax Err: ARQCALL K7ABC 31'),
    ('BURSTCALL K7ABC VIA K7XYZ 3', 'FAULT BURSTCALL VIA is for FM only'),
    ('BURSTCALL K7ABC 31', 'FAULT BURSTCALL fast attempt count must be 1 to 30')))
def test_replies_of_the_2026_document(line, reply):
    station = Station('W9SSJ')
    assert station(line) == reply and not station.sent


def test_a_hosts_own_fault_is_not_answered():
    station = Station('W9SSJ')
    station.events.clear()
    station.host._dispatch('FAULT CONNECTED K7ABC')
    assert not station.events


def test_version_names_what_this_modem_offers():
    station = Station('W9SSJ')
    name, _, features = station('VERSION').removeprefix('VERSION ').partition(' ')
    assert name.startswith('hfmodem-')
    assert features.split() == ['ARQCALLMAX=30', 'CALLREADY=1', 'BURSTCALL=1', 'BURSTCALLMAX=30']
    station('BESRABURST FALSE')
    assert station('VERSION').split()[2:] == ['ARQCALLMAX=30', 'CALLREADY=1']
    station.host.wmhi_port = 8517
    assert station('VERSION').split()[2:] == ['ARQCALLMAX=30', 'CALLREADY=1', 'WMHI=8517']


def test_the_wide_setting_cannot_change_in_a_contact():
    station, listener = connected()[1:]
    assert station('ARQBW 2400MAX') == 'FAULT bandwidth extension cannot change while connected'
    assert station('ARQBW 500MAX').startswith('FAULT Not from state')


def test_restorebuffer_queues_what_a_purge_or_the_end_of_a_link_dropped():
    station = Station('W9SSJ')
    assert station('RESTOREBUFFER') == 'RESTOREBUFFER' and station('BUFFER') == 'BUFFER 0'
    station.modem.transmit(b'first')
    station('PURGEBUFFER')
    station('PURGEBUFFER')
    assert station('BUFFER') == 'BUFFER 0'
    for depth in (5, 10):
        assert station('RESTOREBUFFER') == 'RESTOREBUFFER'
        assert station('BUFFER') == f'BUFFER {depth}'
    station.modem.forget_purged()
    station('PURGEBUFFER')
    station.modem.forget_purged()
    station('RESTOREBUFFER')
    assert station('BUFFER') == 'BUFFER 0'

    station = connected()[1]
    station.modem.transmit(b'left over')
    station('ABORT')
    assert station('BUFFER') == 'BUFFER 0'
    station('RESTOREBUFFER')
    assert station('BUFFER') == 'BUFFER 9'


TOKEN = '0123456789ABCDEF' * 2


@pytest.mark.parametrize('token', ('', TOKEN[1:], TOKEN + '0', 'G' + TOKEN[1:], TOKEN + ' 1'))
def test_callready_takes_32_hexadecimal_digits(token):
    line = f'CALLREADY {token}'.rstrip()
    assert Station('W9SSJ')(line) == f'FAULT Syntax Err: {line}'


def test_callready_is_echoed_and_then_told_once():
    station = Station('W9SSJ')
    assert station('CALLREADY ' + TOKEN.lower()) == f'CALLREADY {TOKEN}'
    for at in (1., 2.):
        station.modem.tick(at)
        assert station.events[-1] == f'STATUS CALLREADY {TOKEN}'
    assert station.events.count(f'STATUS CALLREADY {TOKEN}') == 1


def test_callready_waits_for_the_closing_identification():
    air, caller, listener = connected()
    caller('DISCONNECT')
    until = air.clock + 30
    while not listener.modem.identification_pending and air.clock < until:
        air.run(max_time=air.clock + .1)
    assert listener.modem.identification_pending
    listener('CALLREADY ' + TOKEN)
    before = len(listener.sent)
    air.run(max_time=air.clock + 15, quiet_ticks=100)
    assert len(listener.sent) == before + 1 and not listener.modem.identification_pending
    ready, last_ptt = (max(i for i, line in enumerate(listener.events) if line == said)
                       for said in (f'STATUS CALLREADY {TOKEN}', 'PTT FALSE'))
    assert ready > last_ptt


@pytest.mark.parametrize('end', ('ARQCALL K7ABC 1', 'FECSEND TRUE', 'CALLREADY ' + 'F' * 32))
def test_a_new_contact_or_request_ends_the_wait(end):
    station = Station('W9SSJ')
    station('CALLREADY ' + TOKEN)
    if end.startswith('FEC'):
        station.modem.transmit(b'to all')
    station(end)
    station('ABORT')
    for at in (1., 2.):
        station.modem.tick(at)
    assert f'STATUS CALLREADY {TOKEN}' not in station.events


def test_callready_waits_for_a_ping_to_end():
    station = Station('W9SSJ')
    station('PING K7ABC 2')
    station('CALLREADY ' + TOKEN)
    station.modem.tick(.5)
    assert f'STATUS CALLREADY {TOKEN}' not in station.events
    station('ABORT')
    station.modem.tick(1.)
    assert station.events[-1] == f'STATUS CALLREADY {TOKEN}'


@pytest.mark.parametrize('name', ('SPEEDREPORT', 'SNREPORT'))
def test_a_report_is_asked_for_and_ends_with_the_host(name):
    station = Station('W9SSJ')
    assert station(name) == f'FAULT Syntax Err: {name}'
    assert station(f'{name} TRUE') == f'{name} now TRUE'
    station.host._host_link_lost(station.host._cmd_sock)
    assert station.host._cfg[name] == 'FALSE'


def test_speed_is_told_once_for_each_data_mode_of_a_legacy_link():
    air, caller, listener = connected()
    for station in (caller, listener):
        station('SPEEDREPORT TRUE')
    caller.modem.transmit(bytes(range(100)))
    air.run(max_time=air.clock + 60, quiet_ticks=100)
    said = [station.heard('SPEED') for station in (caller, listener)]
    assert said[0][0] == 'SPEED 1/S/200 TX 4FSK.200.50S'
    assert said[1] == [line.replace(' TX ', ' RX ') for line in said[0]]
    assert all(one != after for one, after in zip(said[0], said[0][1:]))


def test_sn_is_told_no_more_than_once_a_second(monkeypatch):
    station, clock = Station('W9SSJ'), [100.]
    monkeypatch.setattr('hfmodem.besra.host.server.time.monotonic', lambda: clock[0])
    station.host.modem_sn(3.)
    station('SNREPORT TRUE')
    for db in (4.26, 5., float('nan')):
        station.host.modem_sn(db)
        clock[0] += .6
    assert station.heard('SN') == ['SN 4.3', 'SN UNAVAILABLE']


@pytest.mark.parametrize('line, said', (
    ('ENCRYPTION', ['ENCRYPTION OFF']),
    ('ENCRYPTION FALSE', ['ENCRYPTION now OFF', 'ENCRYPTION DISABLED']),
    ('ENCRYPTION RANDOM', ['FAULT ENCRYPTION needs a payload cipher, and none is installed']),
    ('ENCRYPTIONKEY', ['ENCRYPTIONKEY NONE']),
    ('ENCRYPTIONKEY hunter2', ['FAULT ENCRYPTIONKEY needs a payload cipher, and none is installed']),
    ('ENCRYPTIONREQUIRED FALSE', ['ENCRYPTIONREQUIRED now FALSE'])))
def test_encryption_without_and_with_a_payload_cipher(monkeypatch, line, said):
    monkeypatch.setattr('hfmodem.besra.burst.cipher.provider', lambda: None)
    station = Station('W9SSJ')
    station.events.clear()
    station(line)
    assert station.events == said
    monkeypatch.setattr('hfmodem.besra.burst.cipher.provider', object)
    assert station(line) == f'FAULT {line.split()[0]} is set by the installed payload cipher'
