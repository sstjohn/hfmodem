# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Production ARDOP owner and station audio seam, with no devices opened."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.arq import session as S
from hfmodem.besra.frame import callsign
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.phy import modulator
from hfmodem.besra.phy.demodulator import DecodedFrame, decode
from hfmodem.besra.decoder_process import Decoded
from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.host.modem_core import ModemCore, TransmitRefused
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.station_runtime import StationArdopModem
from hfmodem.core.audio import Block
from hfmodem.core.resample import to_card
from hfmodem.station.link import BesraLink
from hfmodem.core.rig import RigError
from hfmodem.station.arbiter import Identity, Refused, TxArbiter
from hfmodem.station.chat import OwnFence
from hfmodem.station.sessions import Registry


class Observer:
    def __init__(self):
        self.events = []

    def __getattr__(self, name):
        return lambda *args: self.events.append((name, args, threading.current_thread().name))


def wait_for(predicate):
    until = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < until
        time.sleep(.01)


def station():
    sent = []
    st = SimpleNamespace(audio=SimpleNamespace(samples=0),
                         rig=SimpleNamespace(dial=lambda: 7100000),
                         cfg=SimpleNamespace(declared_power_w=10, rig=SimpleNamespace(
                             power_w=10, max_key_s=30., ptt=SimpleNamespace(settle_s=0))),
                         arbiter=None)
    st.arbiter = TxArbiter(st.audio, st.rig)
    st.arbiter.submit = lambda req: sent.append(req) or 48000
    return st, sent


def test_station_decoded_break_wins_over_idle_without_a_link_poll(monkeypatch):
    from hfmodem.besra import decoder_process

    results = []
    decoder = SimpleNamespace(poll=lambda: [results.pop(0)] if results else [],
                              failure=None, close=lambda: None)
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: decoder)
    st, _ = station()
    modem = StationArdopModem(lambda samples: None, clock=lambda: 2.)
    link = BesraLink(st, modem=modem)
    modem._t0 = 0.
    modem.core.start(Observer())
    sent = []
    modem.core.send = lambda ft, payload, sid: sent.append(ft) or .47
    modem.set_mycall('W9SSJ')
    modem.connect('W6IDS')
    session = modem.core._session
    sid = session._session
    session.on_receive(0x3a, b'\x18' * 3, sid, True)
    session.on_receive(0xff, b'', sid, True)
    sent.clear()
    results.append(Decoded(link._decoder_serial, modem.generation, modem.channel_epoch,
                           96000, [(12000, DecodedFrame(type=S.BREAK, session_id=sid,
                                                        ok=True, offset=12000))]))
    try:
        assert session.idle_due(4.)
        modem.core.tick(4.)
        assert sent == [S._dataack_for(100)]
        assert modem.state == ArdopState.IRS
        assert not results
    finally:
        link.stop()


def test_owner_applies_controls_and_a_codec_stop_keeps_the_queue():
    modem = StationArdopModem(lambda samples: None)
    observer = Observer()
    modem.start(observer)
    try:
        modem.set_mycall('W9SSJ')
        modem.set_listen(True)
        modem.transmit(b'pending')
        modem.set_codec(False)
        assert modem.state == ArdopState.OFFLINE and not modem.core.transmit_held
        modem.set_codec(True)
        assert modem.queued == 7
        assert modem.state == ArdopState.DISC
        assert modem.core._session.discarded_total == 0
        assert modem.core._session.mycall == 'W9SSJ'
        assert modem.core._session.listen
        assert {thread for _, _, thread in observer.events} == {'station-ardop-owner'}
    finally:
        modem.stop()
    assert not modem._thread.is_alive()
    assert modem.core._session is None


def test_every_command_of_the_modem_reaches_its_owner():
    missing = {name for name in vars(BesraModem) if name in vars(ModemCore) and not name.startswith('_')
               and name not in vars(StationArdopModem)}
    assert not missing


def identification_contact(admit):
    pending = []

    def close(*, ardop_pending=False):
        pending.append(ardop_pending)

    def release_if(idle, **closing):
        if idle():
            close(**closing)

    return SimpleNamespace(arbiter=object(), other=None, token=None, receive_boundary=(0, 0),
                           close=close, admit=admit, release_if=release_if, pending=pending)


def test_the_host_has_its_call_back_while_the_last_contact_owes_its_identification(monkeypatch):
    contact = identification_contact(lambda **_: False)
    modem = StationArdopModem(lambda samples: None, contact=contact)
    server = HostServer(modem, control_port=0, quiet=True)
    monkeypatch.setattr(server, '_pairs', SimpleNamespace(take_back=lambda: None))
    modem.start(server)
    try:
        server._dispatch('MYCALL W1AW')
        modem.set_mycall('N0CALL')
        modem.core._closing_id = (0, ('N0CALL', '', 'FALSE'))
        with pytest.raises(ValueError, match='identification is pending'):
            modem.set_mycall('W1AW')
        server.take_back()
        assert modem.core._mycall == modem.core._session.mycall == 'W1AW'
        assert modem.core._closing_id[1][0] == 'N0CALL'
        assert contact.pending[-1] is True
    finally:
        modem.stop()


def test_an_identification_waiting_out_a_pause_gives_up_the_channel_and_then_asks_for_it():
    sent, free = [], []
    contact = identification_contact(lambda **_: bool(free))
    modem = StationArdopModem(sent.append, contact=contact)
    modem.core._closing_id = (0, ('W9SSJ', '', 'FALSE'))
    modem.start(Observer())
    try:
        modem.set_protocolmode('RXO')
        assert not modem.active
        modem.set_protocolmode('ARQ')
        time.sleep(.1)
        assert not sent and not modem.active        # not in the way of whoever has the station
        assert contact.pending[-1] is True
        free.append(True)
        wait_for(lambda: sent and not modem.active and contact.pending[-1] is False)
        assert [frame.type for frame in decode(np.pad(sent[0], (2400, 4800)))] == [0x30]
    finally:
        modem.stop()
    assert len(sent) == 1


@pytest.mark.parametrize('moves', [True, False], ids=['retuned', 'stayed'])
def test_an_owed_identification_never_follows_the_station_to_another_channel(moves):
    st, sent = station()
    link = BesraLink(st)
    modem, polled = link.modem, []

    def poll(force=False):
        # The modem has looked at the channel, and not yet at the ID that is due.
        if modem.core._owed_id is not None:
            polled.append(modem.core._owed_id)
            if moves:
                with st.arbiter.try_hold() as held:
                    assert held
        return False

    modem.receive_poll = poll
    modem.start(Observer())
    try:
        modem.set_mycall('W9SSJ')
        with modem.core._lock:
            core = modem.core
            core._unidentified_since, core._unidentified_as = core._clock, core._identity
            core._owed_id = core._clock, core._identity
        wait_for(lambda: polled and core._owed_id is None and core._closing_id is None)
        assert len(sent) == (not moves)
    finally:
        link.stop()


def test_old_contact_frames_never_reach_replacement_owner():
    modem = StationArdopModem(lambda samples: None)
    modem.start(Observer())
    received = []
    modem.core.receive_frames = lambda frames: received.extend(frames)
    try:
        old = modem.generation
        modem.abort()
        modem.deliver_frames(['old'], generation=old)
        modem.deliver_frames(['current'])
        wait_for(lambda: received)
        assert received == ['current']
    finally:
        modem.stop()


def test_failed_submission_unkeys_and_preserves_original_bytes(monkeypatch):
    monkeypatch.setattr(modulator, 'render_frame',
                        lambda *a, **kw: np.array([-1000, 0, 1000], dtype='<i2'))
    def refuse(samples):
        raise OSError('station arbiter refused')
    modem = StationArdopModem(refuse)
    observer = Observer()
    modem.start(observer)
    try:
        modem.set_mycall('W9SSJ')
        modem.transmit(b'original')
        with pytest.raises(OSError, match='arbiter refused'):
            modem.connect('K7ABC')
        assert modem.state == ArdopState.DISC
        assert modem.core._session.last_unconfirmed == b'original'
        assert modem.core._session.confirmed_total == 0
        ptt = [args[0] for name, args, _ in observer.events if name == 'modem_ptt']
        assert ptt == [True, False]
    finally:
        modem.stop()


def test_station_transmit_uses_arbiter_native_rate_and_effective_drive(monkeypatch):
    st, sent = station()
    link = BesraLink(st)
    monkeypatch.setattr(modulator, 'render_frame',
                        lambda *a, **kw: np.array([-10000, 0, 10000], dtype='<i2'))
    link.modem.start(Observer())
    try:
        link.modem.set_mycall('W9SSJ')
        link.modem.set_drivelevel(25)
        link.modem.connect('K7ABC')
        assert len(sent) == 1
        assert sent[0].rate == 12000
        assert sent[0].protocol == 'ardop'
        assert sent[0].audio.dtype == np.dtype('<i2')
        assert sent[0].audio.tolist() == [-2500, 0, 2500]
        assert link.active
        link.modem.abort()
        assert not link.active
    finally:
        link.stop()


def test_attended_ardop_call_keeps_session_authority_when_identification_is_due(monkeypatch):
    st, sent = station()
    sessions = Registry(authority=st.arbiter.authority)
    sessions.admit()
    record = sessions.start(kind='chat', lane='vara', attended=True, holds_rig=True,
                            directory='unused', client='listener')
    st.arbiter._attended = sessions.attended_chat
    st.arbiter.identity = Identity('W9SSJ', interval_s=0)
    st.arbiter.identity.note_transmitted()
    fence = OwnFence('listener')
    link = BesraLink(st)
    monkeypatch.setattr(modulator, 'render_frame', lambda *a, **kw: np.zeros(120, '<i2'))

    def submit(request):
        st.arbiter._validate(request)
        st.arbiter._policy(request)
        sent.append(request)
        return 48000
    st.arbiter.submit = submit
    link.modem.start(Observer(), authority=record.authority, fence=fence)
    try:
        assert st.arbiter.identity.due
        link.modem.set_mycall('W9SSJ')
        link.modem.connect('K7ABC')
        assert link.modem.contact.token is not None
        request, = sent
        assert request.authority == record.authority
        assert request.control_fence is fence
        assert st.arbiter.identity.due
    finally:
        link.stop()


def test_revoked_listener_fence_stops_an_ardop_frame_waiting_for_the_arbiter(monkeypatch):
    st, sent = station()
    link = BesraLink(st)
    fence = OwnFence('listener')
    authority = st.arbiter.authority('chat')
    monkeypatch.setattr(modulator, 'render_frame', lambda *a, **kw: np.zeros(120, '<i2'))
    link.modem.start(Observer(), authority=authority, fence=fence)
    flight = None
    try:
        link.modem.set_mycall('W9SSJ')
        link.modem.connect('K7ABC')
        holder, = sent
        monkeypatch.setattr(st.arbiter, '_ensure_supervisor', lambda: None)
        flight = st.arbiter._acquire(holder, wait=False)
        monkeypatch.setattr(st.arbiter, 'submit', TxArbiter.submit.__get__(st.arbiter))
        monkeypatch.setattr(st.arbiter, '_send', lambda *a: pytest.fail('revoked frame reached output'))
        queued = threading.Event()
        validate = st.arbiter._validate

        def checked(request, **kwargs):
            validate(request, **kwargs)
            queued.set()
        monkeypatch.setattr(st.arbiter, '_validate', checked)
        monkeypatch.setattr(type(link.modem), 'connected', property(lambda modem: True))
        with ThreadPoolExecutor(1) as pool:
            frame = pool.submit(link._output, np.zeros(120, '<i2'))
            assert queued.wait(2)
            fence.revoke()
            with pytest.raises(OSError, match='control fence revoked'):
                frame.result(timeout=2)
        assert len(sent) == 1
    finally:
        if flight is not None:
            st.arbiter._release(flight)
        link.stop()


def conreq_audio():
    payload = callsign.pack_callsign('K7ABC') + callsign.pack_callsign('W9SSJ')
    native = modulator.render_frame(S.CONREQ_MAX[500], payload=payload, session_id=255)
    return np.concatenate([np.zeros(4800, np.float32), to_card(native, 12000),
                           np.zeros(48000, np.float32)])


def feed(link, samples):
    for at in range(0, len(samples), 4800):
        block = samples[at:at+4800]
        link.station.audio.samples = at + len(block)
        link.lane.push(Block(0, at, block))
        link.poll()


def test_rolling_card_receiver_decodes_once_and_posts_to_owner():
    st, _ = station()
    link = BesraLink(st)
    received = []
    link.modem.start(Observer())
    link.modem.core.receive_frames = lambda frames: received.extend(
        (frame, threading.current_thread().name) for frame in frames)
    def collected():
        link.poll()
        return received and link._decoder._pending == 0
    try:
        feed(link, conreq_audio())
        wait_for(collected)
        assert len(received) == 1
        frame, thread = received[0]
        assert frame.ok and frame.caller == 'K7ABC' and frame.target == 'W9SSJ'
        assert thread == 'station-ardop-owner'
        assert link._decoder._pending == 0
    finally:
        link.stop()


def test_contact_birth_discards_audio_already_captured_before_new_identity():
    st, _ = station()
    link = BesraLink(st)
    received = []
    link.modem.start(Observer())
    link.modem.core.receive_frames = lambda frames: received.extend(frames)
    try:
        audio = conreq_audio()
        st.audio.samples = len(audio)
        link.lane.push(Block(0, 0, audio))
        link.modem.set_mycall('W9SSJ')
        link.poll()
        assert link._decoder._pending == 0
        assert link._next == len(audio)
        assert not received
    finally:
        link.stop()


def test_station_host_uses_the_same_modem_and_reports_effective_listen():
    from hfmodem.station.hosts import _build_one
    st, _ = station()
    link = BesraLink(st)
    st.lanes = {'ardop': link}
    served = _build_one('ardop', SimpleNamespace(host='ardop', cmd_port=0, data_port=0), st)
    assert served.server.modem is link.modem
    assert served.server._cfg['LISTEN'] == 'FALSE'
    assert served.keys
    link.stop()


def test_birth_floor_survives_successive_polls_of_capture_backlog():
    st, _ = station()
    link = BesraLink(st)
    link.modem.start(Observer())
    try:
        st.audio.samples = 14400
        link.modem.set_mycall('W9SSJ')
        generation = link.modem.generation
        for at in (0, 4800, 9600):
            link.lane.push(Block(0, at, np.ones(4800, np.float32)*.1))
            link.poll()
            assert link._decoder._pending == 0
            assert link._next == 14400
        assert link.modem.generation == generation
    finally:
        link.stop()


def test_own_transmit_flush_and_missed_air_keep_the_live_contact(monkeypatch):
    st, _ = station()
    link = BesraLink(st)
    monkeypatch.setattr(modulator, 'render_frame',
                        lambda *a, **kw: np.array([-1000, 0, 1000], dtype='<i2'))
    observer = Observer()
    link.modem.start(observer)
    try:
        link.modem.set_mycall('W9SSJ')
        link.modem.transmit(b'original')
        link.modem.connect('K7ABC')
        generation = link.modem.generation
        st.audio.samples = 10000
        link.lane.flush_to(10000)
        link.lane.push(Block(0, 10000, np.zeros(4800, np.float32)))
        link.poll()
        assert not link.modem._fault.is_set()
        assert link.modem.generation == generation
        assert link.active
        st.audio.samples = 20000
        serial = link._decoder_serial
        link.lane.fault(14800, 'timestamp loss')
        link.lane.resync(16000)
        link.lane.push(Block(0, 16000, np.zeros(4000, np.float32)))
        link.poll()
        # The owner applies a pending fault before its next command.
        link.modem.set_leader(240)
        assert not [event for event in observer.events if event[0] == 'modem_fault']
        assert link.modem.generation == generation
        assert link.active
        assert link._decoder_serial == serial and link._next == 20000
    finally:
        link.stop()


def test_station_refusal_does_not_publish_logical_ptt(monkeypatch):
    st, _ = station()
    st.arbiter = None
    link = BesraLink(st)
    observer = Observer()
    monkeypatch.setattr(modulator, 'render_frame',
                        lambda *a, **kw: np.array([-1000, 0, 1000], dtype='<i2'))
    link.modem.start(observer)
    try:
        link.modem.set_mycall('W9SSJ')
        with pytest.raises(OSError, match='cannot transmit'):
            link.modem.connect('K7ABC')
        assert not [event for event in observer.events if event[0] == 'modem_ptt']
        assert not link.active
    finally:
        link.stop()


@pytest.mark.parametrize('error, event', [(TransmitRefused, 'modem_refused'), (OSError, 'modem_fault')])
def test_an_answer_that_fails_as_a_frame_is_read_is_told_apart_from_one_declined(monkeypatch, error, event):
    from hfmodem.besra import decoder_process
    results = []
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: SimpleNamespace(
        poll=lambda: [results.pop(0)] if results else [], failure=None, close=lambda: None))
    st, _ = station()
    link = BesraLink(st)
    observer = Observer()
    link.modem.start(observer)
    try:
        def answer(frames):
            raise error('refused by part97')
        link.modem.core.receive_frames = answer
        results.append(Decoded(link._decoder_serial, link.modem.generation, link.modem.channel_epoch, 96000,
                               [(12000, DecodedFrame(type=S.BREAK, session_id=1, ok=True, offset=12000))]))
        wait_for(lambda: any(name in ('modem_refused', 'modem_fault') for name, _, _ in observer.events))
        assert [name for name, _, _ in observer.events if name in ('modem_refused', 'modem_fault')] == [event]
    finally:
        link.stop()


def test_a_burst_the_station_declines_is_not_sent_and_the_modem_carries_on():
    """2026-12-20 02:53Z: an FEC beacon outside the licence's data segments stopped ARDOP."""
    st, _ = station()
    def decline(req):
        raise Refused('refused by part97')
    st.arbiter.submit = decline
    link = BesraLink(st)
    observer = Observer()
    link.modem.start(observer)
    try:
        link.modem.set_mycall('W9SSJ')
        link.modem.transmit(b'beacon')
        link.modem.fec_send(True, '4FSK.500.100', 0, False)
        wait_for(lambda: any(name == 'modem_refused' for name, _, _ in observer.events))
        assert [args for name, args, _ in observer.events if name == 'modem_refused'] == [
            ('not sent: refused by part97',)]
        assert not [event for event in observer.events if event[0] == 'modem_fault']
        assert link.modem.state == ArdopState.DISC and link.modem.queued == 0
        def fail(req):
            raise RigError('keying line did not read back')
        st.arbiter.submit = fail
        link.modem.transmit(b'beacon')
        link.modem.fec_send(True, '4FSK.500.100', 0, False)
        wait_for(lambda: any(name == 'modem_fault' for name, _, _ in observer.events))
    finally:
        link.stop()


def test_a_reply_written_as_a_link_drops_never_reaches_the_next_caller():
    modem = StationArdopModem(lambda samples: None)
    modem.set_mycall('W9SSJ')
    modem.core.start(Observer())
    session = modem.core._session
    session._state = ArdopState.IRS
    session._sub = S._Sub.IRS_DATA
    modem.reply(b'on the link')
    assert modem.core.queued == len(b'on the link')
    session._teardown(notify=True)
    assert modem.core.queued == 0
    modem.reply(b'after the drop')
    assert modem.core.queued == 0
    modem.transmit(b'ahead of a link')
    assert modem.core.queued == len(b'ahead of a link')
    modem.stop()


def test_audio_captured_before_the_owner_starts_is_no_receive_fault():
    modem, observer = StationArdopModem(lambda samples: None), Observer()
    for _ in range(300):
        modem.deliver_audio(np.zeros(2400, np.float32), at=0, generation=modem.generation,
                            channel_epoch=modem.channel_epoch)
    modem.start(observer)
    try:
        modem.set_mycall('W9SSJ')
        assert not [event for event in observer.events if event[0] == 'modem_fault']
    finally:
        modem.stop()


def test_burst_audio_an_owner_cannot_keep_up_with_is_lost_as_a_gap(monkeypatch):
    modem = StationArdopModem(lambda samples: None)
    modem._observer, modem._t0 = Observer(), modem.clock()
    heard = []
    monkeypatch.setattr(modem._decimate, 'push', lambda samples: heard.append(samples) or samples)
    monkeypatch.setattr(modem.core, 'receive_stream', lambda samples: None)
    for n in range(300):
        unread = modem.deliver_audio(np.full(2400, n, np.float32), at=2400 * n,
                                     generation=modem.generation,
                                     channel_epoch=modem.channel_epoch)
        assert unread == (0 if n == 256 else None)
    modem._hear_burst()
    assert not modem._fault.is_set()
    audio, = heard
    assert not audio[:4800].any()
    assert list(audio[4800::2400]) == list(range(256, 300))
