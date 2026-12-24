# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfhost import ptc
from hfmodem.core.audio import StationAudio
from hfmodem.shrike import onair, p1rx, pactor1
from hfmodem.shrike.arq import State
from hfmodem.tests.shrike import test_station_runtime as station_tests
from hfmodem.tests.shrike.test_station_runtime import running as running
from hfmodem.tests.shrike.test_station_io import chunk, port
from hfmodem.tests.shrike.test_p1_irs_breakin_0929 import run_irs
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx


@pytest.fixture
def station_audio(monkeypatch):
    virtual_card = station_tests.Card

    class Card(virtual_card, StationAudio):
        loop_lat = 1152
        dac_frame_at = None

        def __init__(self):
            StationAudio.__init__(self, input_device=None, output_device=None)
            virtual_card.__init__(self)

    monkeypatch.setattr(station_tests, 'Card', Card)


@pytest.mark.posix_only('the virtual station endpoint uses a pty')
@pytest.mark.realtime
def test_station_p1_connect_survives_a_hold_cycle(station_audio, running, monkeypatch):
    runtime, station, server = running
    card = station.audio
    answers = []
    finish = card.finish_burst

    def emitted():
        end = finish()
        at, samples = card.sent[-1]
        call = p1rx.decode_connect(np.pad(samples, (4800, 4800)))
        if call is not None:
            answer = np.trim_zeros(pactor1.control_signal(
                pactor1.CS_ACK_A, invert=call.inverted))
            last = np.flatnonzero(samples)[-1] + 1
            answers.append((at + last + 5040, answer))
        return end

    def source(first, count):
        block = np.zeros(count, np.float32)
        for at, samples in tuple(answers):
            lo, hi = max(first, at), min(first + count, at + len(samples))
            if hi > lo:
                block[lo-first:hi-first] += samples[lo-at:hi-at]
        return block

    monkeypatch.setattr(card, 'finish_burst', emitted)
    card.source = source
    client = station_tests.Client(server.endpoint)
    try:
        assert client.command('#MYL 1').code == ptc.OK
        assert client.command('#MODE 0').code == ptc.OK
        assert client.command('C N0DX').code == ptc.OK
        def connected():
            assert runtime.failure is None
            return runtime.host.arq.state == State.CONNECTED

        station_tests.eventually(connected)
        live = runtime._port
        assert isinstance(live.audio, StationAudio)
        held_at = live.pos

        def held():
            assert runtime.failure is None
            assert runtime.host.arq.state == State.CONNECTED
            return live.pos >= held_at + 2 * 60000

        station_tests.eventually(held)
        assert runtime.tx.sessrx.tag == 'HOLD RX'
        assert client.command('DD').code == ptc.OK
    finally:
        client.close()


def test_numpy_p1_replay_still_ends_at_eof(tmp_path, monkeypatch):
    _, _, log = run_irs(tmp_path, monkeypatch)
    assert 'the replay ran out of audio' in log


@pytest.mark.parametrize('station', [False, True], ids=['numpy-replay', 'station-audio'])
def test_p4_live_deadline_and_replay_eof(station, monkeypatch):
    audio = np.zeros(3 * FS, np.float32)
    if station:
        live, _ = port(capture_factory=lambda: StationAudio(
            input_device=None, output_device='virtual-output'))
        live.audio.lat = 1152
        live.feed(chunk(0, audio))
        take_until = live.take_until
        monkeypatch.setattr(live, 'take_until', lambda end: take_until(min(end, len(audio))))
        monkeypatch.setattr(live.audio, 'sample_now', lambda: live.pos)
        assert isinstance(live.audio, StationAudio)
    else:
        live = Stream(audio)
    tx = Tx(live)
    tx.p4_probe.emissions = []
    tx.p4_link_options.p4_link_timeout = 2. if station else 10.
    reason = onair._run_p4_link(tx, live, onair._MasterGrid(
        0, 60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    if station:
        # A typed live deadline is fixed, even while samples keep arriving.
        assert live.pos == round(tx.p4_link_options.p4_link_timeout * FS)
        assert reason == tx.p4_probe.reason == 'session ceiling'
    else:
        assert live.pos == len(audio)
        assert reason == tx.p4_probe.reason == 'capture ended'
