# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import os
import signal
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4robusttx
from hfmodem.shrike.operator_qrt import OperatorQrt, QrtExpired, QrtStop, flight_interrupt
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.core.rigs import TxTimingPlan
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike import test_p4_longgrid2_1215 as tape
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n, read_word
from hfmodem.tests.shrike.test_p4turn import machine

SOURCE = b'queued during operator close'


def replay_boundary(role):
    probe, audio, _ = tape.recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 13558124)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079)
    rx = tape.P4Receiver(tape.FS, admitted=True, breakin=True, chirp=True, cfo_hz=tape.CFO)
    if role == 'iss':
        entry = next(e for e in probe['emissions'] if e.get('kind') == 'short' and e.get('value') == 49)
        sending(turn, rx, entry)
    else:
        tape.seeded(turn, rx, entry)
    live = SimpleNamespace(pos=entry['audio_end'], sample_now=lambda: live.pos)
    tx = SimpleNamespace(live=live, settle=.037)
    turn.next_offer_at = live.pos+n(60.)
    queue.on_host_data(SOURCE)
    return tx, turn, rx, queue


def sending(turn, rx, entry):
    turn._next = Proposal(Kind.SHORT, entry['audio_start'], value=entry['value'],
                          state=State.ISS_LADDER, index=0)
    turn.keyed()
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, entry['audio_start'], .758))
    rx.clock = tape.Clock(tape.Expect.WORD, entry['audio_start']+n(.925), .33, 1.25, 0.)


def peer_word(turn, name, target):
    at = target.stream_sample + n(.925)
    wave = p4robusttx.robust_word(name, word_render='stock')
    audio = np.zeros(at + n(1.))
    audio[at:at+len(wave)] = wave
    obs = read_word(audio, at, 0.)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=target.stream_sample),
                 now=at+n(.25))
    return at


@pytest.mark.posix_only('terminal modes and process signals')
@pytest.mark.parametrize('role', ['irs', 'iss'])
@pytest.mark.parametrize('trigger', ['signal', 'key'])
def test_recorded_flight_operator_close_keys_body_x_v37_v_and_ends(role, trigger):
    import pty
    import time
    tx, turn, rx, queue = replay_boundary(role)
    master, slave = pty.openpty()
    try:
        with os.fdopen(os.dup(slave)) as stdin, flight_interrupt(tx, 'W9SSJ', stdin=stdin):
            if trigger == 'signal':
                os.kill(os.getpid(), signal.SIGUSR2)
            else:
                os.write(master, b'\x07')
                end = time.monotonic() + 2
                while not tx._operator_qrt.requested and time.monotonic() < end:
                    time.sleep(.005)
            qrt = tx._operator_qrt
            assert qrt.requested
            qrt.service(turn=turn)
            close = turn.decide(turn._next.stream_sample-turn.lead)
            assert (close.kind, close.status, close.payload, close.state) == (
                Kind.BODY, 0x20 | (role == 'iss'), b'', State.ISS_CLOSE)
            assert queue.tx_acked_bytes == 0
            assert turn.close_context.queued == SOURCE
            turn.keyed()
            at = peer_word(turn, 'X27', close)
            turn.silence(at+n(.25))
            final = turn.decide(close.stream_sample+n(1.25)-turn.lead)
            assert (final.kind, final.value, final.stream_sample) == (
                Kind.SHORT, 37, close.stream_sample+n(1.25))
            turn.keyed()
            at = peer_word(turn, 'V27', final)
            assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
            assert bytes(queue._outbuf) == SOURCE and queue.tx_acked_bytes == 0
            assert at - qrt.sample < n(30.)
            assert turn.decide(at+n(1.25)) is None
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize('role', ['irs', 'iss'])
def test_recorded_boundary_no_x_cannot_skip_to_v37_and_deadline_is_finite(role, capsys):
    tx, turn, rx, queue = replay_boundary(role)
    qrt = OperatorQrt(tx, 'W9SSJ')
    qrt.request(watchdog=False)
    qrt.service(turn=turn)
    close = turn.decide(turn._next.stream_sample-turn.lead)
    turn.keyed()
    turn.silence(close.stream_sample+n(1.1))
    repeat = turn.decide(close.stream_sample+n(1.25)-turn.lead)
    assert repeat.kind == Kind.BODY and repeat.status == 0x20 | (role == 'iss')
    tx.live.pos = qrt.sample+n(qrt.protocol_s)+1
    with pytest.raises(QrtStop):
        qrt.check()
    qrt.report()
    assert capsys.readouterr().out.count('QRT not confirmed in 30 s; stopped locally') == 1
    assert tx.live.pos-qrt.sample < n(30.)


@pytest.mark.parametrize('role', ['irs', 'iss'])
@pytest.mark.parametrize('confirmed', [False, True])
def test_driver_replays_recorded_flight_then_stock_close_peer(role, confirmed, tmp_path, capsys):
    probe, audio, _ = tape.recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == 13558124)
    if role == 'iss':
        entry = next(e for e in probe['emissions'] if e.get('kind') == 'short' and e.get('value') == 49)
    run, initialize, keyed = onair._run_p4_link, P4Turn.__init__, P4Turn.keyed
    result = {}
    plan = TxTimingPlan('fixture-rig', 'replay', 7., 'rig-profile', 'replay', 'generic', 336, 0,
        False, 30., n(.030), 'replay lead', '', '', 7.)

    def suffix(tx, stream, raster):
        stream.audio = np.pad(audio[:entry['audio_end']], (0, n(35.)))
        stream.pos = stream.wall = entry['audio_end']
        stream.key_notice = 1476
        tx.live = stream
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = 0.
        qrt = tx._operator_qrt = OperatorQrt(tx, 'W9SSJ', clock=lambda: stream.sample_now()/tape.FS)
        take = stream.take_until
        def interrupt_read(end):
            part = take(end)
            if not qrt.requested:
                qrt.request(watchdog=False)
            return part
        stream.take_until = interrupt_read
        result['qrt'] = qrt
        result['stream'] = stream

        def init(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'prekey_lead': .079})
            if role == 'iss':
                sending(turn, rx, entry)
            else:
                tape.seeded(turn, rx, entry)

        def key(turn, *args, **kwargs):
            sent = keyed(turn, *args, **kwargs)
            if confirmed and sent.state == State.ISS_CLOSE:
                name = 'X27' if sent.kind == Kind.BODY else 'V27'
                at = sent.stream_sample+n(.925)
                wave = p4robusttx.robust_word(name, word_render='stock')
                stream.audio[at:at+len(wave)] = wave
            return sent

        with patch.object(P4Turn, '__init__', init), patch.object(P4Turn, 'keyed', key):
            try:
                return run(tx, stream, raster)
            except QrtStop:
                assert not confirmed
                return 'operator limit'

    with patch.dict(flights.CAPTURES, {'qrt30': str(tape.capture_dir())}), \
            patch.dict(flights._cache, clear=True), \
            patch.object(flights, 'tape', lambda *args: audio.copy()), \
            patch.object(flights, 'own_transmissions', lambda *args:
                [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]), \
            patch.object(onair, '_run_p4_link', suffix):
        replay = flights.replay('qrt30', queue=(), p4_breakin='stock',
            p4_answer_offset=.925, p4_long_answer_offset=3.425, tx_timing_plan=plan)
    keys = [e for e in replay.link_events if e['event'] == 'Keyed']
    assert keys and keys[0]['kind'] == Kind.BODY and keys[0]['status'] == 0x20 | (role == 'iss')
    assert keys[0]['at'] == (tape.LONG+n(7.175) if role == 'irs'
                            else entry['audio_start']+n(1.25))
    if confirmed:
        assert result['qrt'].confirmed
        final = next(e for e in keys if e['kind'] == Kind.SHORT and e['value'] == 37)
        assert final['at'] == keys[0]['at']+n(1.25)
        assert replay.reason == 'close acknowledged'
    else:
        assert not result['qrt'].confirmed
        assert not any(e['kind'] == Kind.SHORT and e['value'] == 37 for e in keys)
    assert result['stream'].pos-result['qrt'].sample < n(30.)
    from hfmodem.tests.shrike.test_identify import transmitter
    from hfmodem.tests.kestrel.test_station_id import _decode
    real, _, _ = transmitter(tmp_path)
    real.live.audio = np.zeros(n(400.), np.float32)
    real.live.limit = len(real.live.audio)
    real.live.pos = real.live.now = real.live.floor = result['stream'].pos
    real.aim(onair._MasterGrid(real.live.pos+n(.25), n(1.25), 0,
        packet_n=n(.758), cs_n=n(.244), d_max_n=n(.1)), 0)
    qrt = real._operator_qrt = result['qrt']
    qrt.tx, qrt.clock, qrt.phase = real, lambda: real.live.sample_now()/tape.FS, 'identification'
    before = len(real.keyed)
    real.identify('W9SSJ')
    assert _decode(real.live.sent[-1], onair.cwid.WPM) == 'W9SSJ'
    assert real.tx_end-qrt.sample < n(30.)
    assert len(real.keyed) == before+1
    qrt.report()
    qrt.report()
    assert capsys.readouterr().out.count(
        'closed cleanly' if confirmed else 'QRT not confirmed in 30 s; stopped locally') == 1
    qrt.phase = 'cleanup'
    with pytest.raises(QrtExpired):
        real._tx(np.zeros(10), 'late data')
    assert len(real.keyed) == before+1
