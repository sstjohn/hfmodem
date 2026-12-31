# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two Ion HF station lanes over a perfect burst-level path."""
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.kahu import draft, link, tables, transmit
from hfmodem.kahu.receiver import Heard
from hfmodem.station.ion import Runtime

from . import test_aether as aether


class Arbiter:
    def __init__(self):
        self.held, self.closings = None, []
        self.identity = SimpleNamespace(mode='none')

    def claim_contact(self, protocol, token, **_):
        self.held = self.held or object()
        return self.held

    def release_contact(self, protocol, token, *, peer_closed=None):
        assert token is self.held
        self.held = None
        self.closings.append(peer_closed)


class Program:
    def __init__(self, runtime):
        self.modem = runtime.modem_factory()
        self.said, self.data = [], bytearray()
        self.modem.start(self)

    def modem_data_received(self, data):
        self.data += data

    def __getattr__(self, name):
        if not name.startswith('modem_'):
            raise AttributeError(name)
        return lambda *args, **_: self.said.append((name.removeprefix('modem_'), *args))

    def told(self, name):
        return [event[1:] for event in self.said if event[0] == name]


class Lane:
    def __init__(self, band):
        self.band, self.refusals = band, []
        ptt = SimpleNamespace(settle_s=.05)
        arbiter = Arbiter()
        self.station = SimpleNamespace(audio=band, arbiter=arbiter,
                                       cfg=SimpleNamespace(rig=SimpleNamespace(ptt=ptt, max_key_s=60)))
        self.runtime = Runtime(self)

    def emit(self, audio, bandwidth, *, at, on_ptt, **_):
        assert bandwidth == '2450'
        begin = self.band.now if at is None else max(self.band.now, at)
        on_ptt(True)
        end = begin + len(audio)
        self.band.pending.append((self, self.runtime.airing, begin / CARD_RATE_HZ))
        self.band.now = end
        on_ptt(False)
        return end


class TestRuntime(Runtime):
    __test__ = False

    def _make_audio(self, turn):
        self.airing, = turn
        return np.zeros(round(transmit.seconds(self.airing) * CARD_RATE_HZ), np.float32)


class Band:
    def __init__(self):
        self.now, self.pending = 0, []
        self.lanes = [Lane(self), Lane(self)]
        for lane in self.lanes:
            lane.runtime = TestRuntime(lane)

    def sample_now(self):
        return self.now

    def run(self, done, limit_s=300):
        stop = self.now + limit_s * CARD_RATE_HZ
        while not done():
            assert self.now < stop
            pending, self.pending = self.pending, []
            for sender, burst, start in pending:
                target = next(lane for lane in self.lanes if lane is not sender).runtime
                report = Heard(start, start + transmit.seconds(burst), burst.level, burst.user,
                               burst.extra, burst.frames, 20., False, 0., 0., 0.)
                before = target.session.size
                target.session.heard(report)
                target._heard.append((report, target.session.size - before))
            before = self.now
            for lane in self.lanes:
                lane.runtime.step()
            if self.now == before:
                self.now += round(.05 * CARD_RATE_HZ)


def test_chat_goes_both_ways_and_the_closer_is_reported():
    band = Band()
    caller, called = (Program(lane.runtime) for lane in band.lanes)
    for program, call in ((caller, 'K1ABC'), (called, 'N0CALL-5')):
        program.modem.set_mycall([call])
        program.modem.set_bandwidth('2450')
    called.modem.set_listen(True)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    caller.modem.transmit(b'hello\r')
    called.modem.transmit(b'good evening\r')
    band.run(lambda: caller.data == b'good evening\r' and called.data == b'hello\r')
    called.modem.disconnect()
    band.run(lambda: not any(lane.station.arbiter.held for lane in band.lanes))
    assert [lane.station.arbiter.closings for lane in band.lanes] == [[True], [False]]
    assert caller.told('connected') == called.told('connected') == [('K1ABC', 'N0CALL-5', '2450')]


def test_a_lost_close_confirmation_is_sent_again_before_the_contact_is_let_go():
    band = Band()
    caller, called = attach(band)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    confirmed = []

    def losing_the_first(lane, emit=Lane.emit):
        def keyed(*args, **options):
            end = emit(lane, *args, **options)
            _, burst, _ = band.pending[-1]
            if link.read_user(burst.user).tiny == link.DISCONNECT_ACK:
                confirmed.append((lane, lane.station.arbiter.held is not None))
                if len(confirmed) == 1:
                    band.pending.pop()
            return end
        return keyed

    for lane in band.lanes:
        lane.emit = losing_the_first(lane)
    called.modem.disconnect()
    band.run(lambda: not any(lane.station.arbiter.held for lane in band.lanes))
    near, far = band.lanes
    assert confirmed == [(near, True), (near, True)]
    assert called.told('over') == [(True, 0)]
    assert [near.station.arbiter.closings, far.station.arbiter.closings] == [[True], [False]]


def test_only_2450_hz_and_no_compression_are_offered():
    modem = Program(Band().lanes[0].runtime).modem
    with pytest.raises(ValueError, match='only 2450 Hz'):
        modem.set_bandwidth('2300')
    with pytest.raises(ValueError, match='no compression'):
        modem.set_compression('TEXT')


def test_chat_progress_counts_acknowledgements_and_excludes_purged_bytes():
    band = Band()
    caller, called = attach(band)
    modem = caller.modem
    modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    modem.transmit(b'discard')
    modem.clean_tx_buffer()
    assert modem.runtime.transfer.written == modem.confirmed == 0
    modem.transmit(bytes(400))
    band.run(lambda: len(called.data) == 400)
    assert modem.confirmed == 0 and modem.unacknowledged == 400
    band.run(lambda: modem.runtime.transfer.confirmed == 400)
    assert modem.confirmed == called.modem.runtime.transfer.received == 400
    assert modem.ahead == modem.unacknowledged == 0
    for program, way in ((caller, 'rx'), (called, 'tx')):
        assert any(w == way and line.endswith(' ack=400+0') for w, line in program.told('told')), program.told('told')
    assert any('400 of 400 bytes confirmed, 100%' in line for _, line in caller.told('told'))
    assert any('400 bytes received' in line for _, line in called.told('told'))


class HeardLane(aether.Lane):
    def __init__(self, band):
        super().__init__(band)
        self.runtime = Runtime(self)

    def emit(self, audio, bandwidth, *, at, **options):
        assert at >= self.band.now      # the station refuses a start already past
        self.band.keyed.append((self, at, at + len(audio)))
        return super().emit(audio, bandwidth, at=at, **options)


class HeardBand(aether.Band):
    """Two lanes at their sound cards, which hand over 50 ms at a time."""

    def __init__(self):
        super().__init__()
        self.noise, self.keyed = .01, []
        self.other = np.zeros(0)
        self.lanes = [HeardLane(self), HeardLane(self)]

    def _pass(self, wave, sender=None):
        for at in range(0, len(wave), 2400):
            here = wave[at:at + 2400].copy()
            other = self.other[self.now:self.now + 2400]
            here[:len(other)] += other
            super()._pass(here, sender)


def attach(band):
    caller, called = (Program(lane.runtime) for lane in band.lanes)
    for program, call in ((caller, 'K1ABC'), (called, 'N0CALL-5')):
        program.modem.set_mycall([call])
        program.modem.set_bandwidth('2450')
    called.modem.set_listen(True)
    return caller, called


def test_a_contact_in_streamed_audio_moves_data_both_ways_and_closes():
    band = HeardBand()
    caller, called = attach(band)
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: caller.told('connected') and called.told('connected'))
    data = np.random.default_rng(3).bytes(2000)
    called.modem.transmit(data)
    caller.modem.transmit(b'BBS\r')
    band.run(lambda: caller.data == data and called.data == b'BBS\r')
    caller.modem.disconnect()
    band.run(lambda: not any(lane.arbiter.held for lane in band.lanes))
    assert sorted(lane.arbiter.closings for lane in band.lanes) == [[False], [True]]
    for (_, _, end), (_, begin, _) in zip(band.keyed, band.keyed[1:]):
        assert begin > end


def test_a_call_is_not_repeated_over_a_burst_that_has_begun():
    band = HeardBand()
    caller, _ = attach(band)
    band.lanes[1].runtime.session.listening = False
    caller.modem.connect('K1ABC', 'N0CALL-5')
    band.run(lambda: len(band.keyed) == 2, 120)
    (_, _, first), (_, second, end) = band.keyed
    burst = transmit.wave(transmit.Burst(0, link.user_word(0, 77, burst=0), None,
                                         (link.data_frame(0, bytes(22), size=32),)))
    burst = np.repeat(burst, CARD_RATE_HZ // draft.RATE)
    began = end + second - first - round(1.5 * CARD_RATE_HZ)
    band.other = np.zeros(began + len(burst))
    band.other[began:] = .05 * burst
    band.run(lambda: len(band.keyed) == 3, 120)
    assert band.keyed[2][1] >= began + len(burst)


@pytest.mark.parametrize('compiler', [True, False])
def test_cold_start_keeps_calls_off_the_station_until_ready(monkeypatch, compiler):
    runtime = Lane(Band()).runtime
    caller = Program(runtime)
    entered, release = Event(), Event()

    def prepare():
        entered.set()
        assert release.wait(5)
        if not compiler:
            raise tables.NoCompiler()

    monkeypatch.setattr(tables, 'load', prepare)
    runtime.start()
    try:
        assert entered.wait(2)
        runtime.feed(SimpleNamespace(faults=[]))
        assert not runtime._audio
        with pytest.raises(ValueError, match='preparing'):
            caller.modem.connect('K1ABC', 'N0CALL')
        assert runtime.station.arbiter.held is None
        release.set()
        runtime._worker.join(2)
        assert not runtime._worker.is_alive()
        if compiler:
            assert runtime._preparing is None
        else:
            with pytest.raises(ValueError, match='release wheel or a C11 compiler'):
                caller.modem.connect('K1ABC', 'N0CALL')
    finally:
        release.set()
        runtime.stop()
