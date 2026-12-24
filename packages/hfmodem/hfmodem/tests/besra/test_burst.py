# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
import pathlib
import uuid
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.besra.arq import modem as arq_modem
from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.arq.session import BREAK, IDLE
from hfmodem.besra.burst import stream as stream_module, wire
from hfmodem.besra.burst.acquire import SyncFinder
from hfmodem.besra.burst.code import stream_code
from hfmodem.besra.burst.demod import analytic
from hfmodem.besra.burst.formats import (CALL, CALL_SLOW, CONTROL_STEPS, SYMBOL, format_at,
                                         format_ids)
from hfmodem.besra.burst.link import _Channel
from hfmodem.besra.burst.receiver import BurstReceiver, Frame, Word, decode_word
from hfmodem.besra.burst.stream import KEYING_S, Stream, reads_at
from hfmodem.besra.host.modem_core import TransmitRefused
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.host.run_server import main, parser
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.sim.air import StepAir
from hfmodem.core.audio import Block
from hfmodem.core.wav import read_pcm
from hfmodem.tests.evidence import require_input

from .test_integration import Recorder
from .test_station_runtime import station


NO_ID = '00000000-0000-0000-0000-000000000000'
PROBING = f'BURST-SELECTION PROBING {NO_ID}'
ARMED = f'BURST-SELECTION ARMED {NO_ID}'


def fast_fading(samples, spread_hz, rng):
    """Two equal Rayleigh paths 2 ms apart, each spread by a Gaussian Doppler."""
    z, out = analytic(np.asarray(samples, dtype=float)), 0.
    hz = np.fft.fftfreq(len(z), 1 / 12000)
    shape = np.exp(-(hz / spread_hz) ** 2)
    for delay in (0, 24):
        tap = np.fft.ifft((rng.normal(size=len(z)) + 1j * rng.normal(size=len(z))) * shape)
        out = out + np.roll(z, delay) * tap * np.sqrt(.5 / np.mean(np.abs(tap) ** 2))
    return out.real


class Path:
    def __init__(self, noise=0., lose=(), share=0., seed=1):
        self.noise, self.lose, self.share = noise, set(lose), share
        self.rng, self.count, self.lost = np.random.default_rng(seed), 0, 0

    def __call__(self, samples):
        lost = self.count in self.lose or self.rng.random() < self.share
        self.count += 1
        self.lost += lost
        x = np.concatenate((np.zeros(3000), samples * (not lost), np.zeros(3000)))
        x += self.rng.normal(0, self.noise, len(x))
        return np.clip(np.rint(x), -32768, 32767).astype('<i2')


class TimedAir:
    """An air on which a transmission takes its own time and deafens its sender."""
    STEP = 1200
    fade = 0.

    def __init__(self, noise=300., seed=1):
        self.noise, self.rng = noise, np.random.default_rng(seed)
        self.at, self.modems, self.keyed = 0, [], []

    @property
    def clock(self):
        return self.at / 12000

    def join(self, modem):
        def key(samples):
            if self.fade:
                samples = fast_fading(samples, self.fade, self.rng)
            start = max([self.at, *(end for m, _, end, _ in self.keyed if m is modem)])
            self.keyed.append((modem, start, start + len(samples), samples.astype(np.float32)))
        modem.audio_out = key
        self.modems.append(modem)

    def _busy(self, modem, start, end):
        return any(m is modem and s < end and e > start for m, s, e, _ in self.keyed)

    def step(self):
        start = self.at
        end = self.at = start + self.STEP
        for modem in self.modems:
            heard = self.rng.normal(0, self.noise, self.STEP).astype(np.float32)
            ended = []
            for m, s, e, audio in self.keyed:
                if m is modem or s >= end or e <= start:
                    continue
                lo, hi = max(s, start), min(e, end)
                heard[lo - start:hi - start] += audio[lo - s:hi - s]
                if e <= end and not self._busy(modem, s, e):
                    ended.append(audio)
            if self._busy(modem, start, end):
                heard[:] = 0
            if modem.receive_stream(heard):
                continue
            for audio in ended:
                quiet = self.rng.normal(0, self.noise, len(audio) + 7200)
                quiet[2400:-4800] += audio
                modem.receive_frames(modem._demod.decode(np.rint(quiet).astype('<i2')))
        for modem in self.modems:
            if not self._busy(modem, end - 1, end + 1):
                modem.tick(self.clock)
        self.keyed = [k for k in self.keyed if k[2] > self.at - 40 * 12000]

    def run(self, max_time, quiet_ticks=0):
        while self.clock < max_time:
            self.step()


@pytest.fixture(autouse=True)
def same_challenges(monkeypatch):
    monkeypatch.setattr(wire.secrets, 'token_bytes', np.random.default_rng(5).bytes)


def pair(bandwidth=1000, path=None, burst=(True, True), answers=None, air=None):
    air = air or StepAir(path)
    a, b = (BesraModem(bandwidth=w, burst=on)
            for w, on in zip((bandwidth, answers or bandwidth), burst))
    a.set_mycall('W9SSJ')
    b.set_mycall('K7ABC')
    b.set_listen(True)
    ao, bo = Recorder('a'), Recorder('b')
    a.start(ao)
    b.start(bo)
    air.join(a)
    air.join(b)
    return air, a, b, ao, bo


def run_until(air, done, limit):
    end = air.clock + limit
    while air.clock < end and not done():
        air.run(max_time=min(end, air.clock + 1), quiet_ticks=1000)
    return done()


def payload(size, seed=0):
    return np.random.default_rng(seed).bytes(size)


def exchange(air, a, b, ao, bo, there, back, limit=200):
    a.transmit(there)
    b.transmit(back)
    want = len(ao.rx) + len(back), len(bo.rx) + len(there)
    run_until(air, lambda: (len(ao.rx), len(bo.rx)) >= want and not a.queued and not b.queued,
              limit)
    assert bytes(bo.rx).endswith(there) and bytes(ao.rx).endswith(back)
    assert (len(ao.rx), len(bo.rx)) == want


def on_burst(rec):
    return any(s.startswith('BURST-STREAM CONNECTED') for s in rec.status)


def close(air, first, *both):
    first.disconnect()
    assert run_until(air, lambda: all(m.state == ArdopState.DISC for m in both), 60)


@pytest.mark.parametrize('bandwidth,verb', [
    (500, 'connect'), (1000, 'connect'), (2000, 'connect'), (500, 'burst_connect'),
    (2000, 'burst_connect')])
def test_contact_both_ways_and_close(bandwidth, verb):
    air, a, b, ao, bo = pair(bandwidth, Path(noise=600))
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(900, 1), payload(400, 2))
    exchange(air, a, b, ao, bo, payload(90, 3), payload(300, 4))
    assert on_burst(ao) and on_burst(bo)
    streams = {next(s for s in r.status if 'STREAM CONNECTED' in s) for r in (ao, bo)}
    assert len(streams) == 1
    close(air, a if bandwidth == 1000 else b, a, b)
    assert ao.disconnected and bo.disconnected
    assert 'BURST-STREAM CLOSED ACK=990 RX=700' in ao.status
    assert 'BURST-STREAM CLOSED ACK=700 RX=990' in bo.status


def test_every_kind_of_transmission_may_be_lost():
    path = Path(noise=300, lose=(0, 3, 6, 8, 11, 15, 18))
    air, a, b, ao, bo = pair(1000, path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 60)
    exchange(air, a, b, ao, bo, payload(1500, 5), payload(700, 6))
    close(air, a, a, b)
    assert path.lost >= 5
    assert not any('MISMATCH' in s for r in (ao, bo) for s in r.status)


def test_heavy_random_loss_at_2000_hz():
    path = Path(noise=1500, seed=8)
    air, a, b, ao, bo = pair(2000, path)
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    path.share = .25
    exchange(air, a, b, ao, bo, payload(4000, 7), payload(2000, 8), limit=400)
    assert path.lost
    close(air, b, a, b)


@pytest.mark.parametrize('bandwidth', [500, 2000])
@pytest.mark.parametrize('lost', [4, 5])
def test_an_offer_or_its_answer_may_be_lost(bandwidth, lost):
    path = Path(noise=300, lose=(lost,))
    air, a, b, ao, bo = pair(bandwidth, path)
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    assert path.lost == 1


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('caller,answerer,used', [
    (2400, 2400, 2400), (2400, 2000, 2000), (2000, 2400, 2000), (1000, 1000, 1000)])
def test_the_narrower_of_the_two_widths_is_used_from_the_first_call(verb, caller, answerer, used):
    path = Path(noise=300)
    air, a, b, ao, bo = pair(caller, path, answers=answerer)
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    assert path.count == (4 if verb == 'burst_connect' else 8)
    assert a._burst.width == b._burst.width == used
    exchange(air, a, b, ao, bo, payload(3000), payload(500))
    close(air, b, a, b)


@pytest.mark.parametrize('caller,answerer', [(2400, 2400), (2400, 2000), (2000, 2400)])
def test_the_second_offer_crosses_widths_too(caller, answerer):
    air, a, b, ao, bo = pair(caller, Path(noise=300, lose=(4,)), answers=answerer)
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))


def test_2400_leaves_legacy_ardop_at_2000():
    air, a, b, ao, bo = pair(2400, burst=(False, False))
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    assert a.bandwidth == 2000 and not on_burst(ao)
    exchange(air, a, b, ao, bo, b'there', b'back')


def test_a_forced_bandwidth_keeps_burst_out():
    air, a, b, ao, bo = pair(500)
    b.set_bandwidth(500, True)
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, b'there', b'back')
    assert not on_burst(ao)
    _, a, _, _, _ = pair(500)
    a.set_bandwidth(500, True)
    with pytest.raises(ValueError, match='MAX bandwidth'):
        a.burst_connect('K7ABC')
    assert a.state == ArdopState.DISC


def test_an_answerer_never_names_a_stream_zero(monkeypatch):
    names, name = [], wire.stream_name

    def stream_name(agreed, *rest):
        if agreed not in names:
            names.append(agreed)
        real = name(agreed, *rest)
        return bytes(2) + real[2:] if names.index(agreed) < 3 else real
    monkeypatch.setattr(wire, 'stream_name', stream_name)
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    assert len(names) == 4
    exchange(air, a, b, ao, bo, b'there', b'back')


def test_a_caller_reaches_a_listener_that_waits_for_key_zero():
    air, a, b, _, _ = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected, 40)
    link = a._burst
    link.name = bytes(16)
    link.stream.session, link.stream.started = wire.session_value(link.name), False
    assert [link._sending_key() for _ in range(4)] == [0, 1, 0, 1]
    link.stream.started = True
    assert link._sending_key() == 1


@pytest.mark.parametrize('burst', [(False, False), (True, False), (False, True)])
def test_a_station_without_burst_keeps_its_legacy_link(burst):
    air, a, b, ao, bo = pair(500, burst=burst)
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, b'legacy from the caller', b'legacy from the answerer')
    assert not on_burst(ao) and not on_burst(bo)
    if burst[0]:
        assert 'BURST-SELECTION NOT ANSWERED' in ao.status
    close(air, a, a, b)


@pytest.mark.parametrize('bandwidth,limit', [(500, 22), (1000, 22), (2000, 17)])
def test_unanswered_offers_end_on_time(bandwidth, limit):
    air, a, _, ao, _ = pair(bandwidth, burst=(True, False))
    a.connect('K7ABC')
    run_until(air, lambda: PROBING in ao.status, 40)
    began = air.clock
    assert run_until(air, lambda: 'BURST-SELECTION NOT ANSWERED' in ao.status, limit + 2)
    assert air.clock - began >= limit - 2


def formats_keyed(monkeypatch, modem):
    keyed, render = [], modem._burst._render

    def spy(parts, session):
        keyed.append(['spread' if isinstance(p, np.ndarray) else p[0].id for p in parts
                      if not isinstance(p, float)])
        return render(parts, session)
    monkeypatch.setattr(modem._burst, '_render', spy)
    return keyed


def test_a_burst_call_starts_short_and_then_alternates_two_hardy_forms(monkeypatch):
    air, a, _, _, _ = pair(1000, burst=(True, False))
    keyed = formats_keyed(monkeypatch, a)
    a.burst_connect('K7ABC', 5)
    run_until(air, lambda: a.state == ArdopState.DISC, 90)
    assert keyed == [[20], [21], [38], [21], [38]]


@pytest.mark.parametrize('bandwidth,first', [(500, 21), (1000, 21), (2000, 'spread')])
def test_only_the_first_offer_at_2000_hz_is_short(monkeypatch, bandwidth, first):
    air, a, _, ao, _ = pair(bandwidth, burst=(True, False))
    keyed = formats_keyed(monkeypatch, a)
    a.connect('K7ABC')
    run_until(air, lambda: 'BURST-SELECTION NOT ANSWERED' in ao.status, 60)
    assert len(keyed) > 1 and keyed == [[first]] + [[21]] * (len(keyed) - 1)


def test_every_burst_frame_is_keyed_at_one_peak():
    peaks = []
    path = Path()
    air, a, b, ao, bo = pair(2000, lambda x: peaks.append(np.abs(x).max()) or path(x))
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(3000), payload(200))
    assert len(set(peaks[4:])) == 1


def test_the_same_offer_gets_the_same_answer():
    air, a, b, _, _ = pair(1000, Path(lose=range(1, 9)))
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: b._burst.phase == 'agreed', 10)
    link = b._burst
    answer, name = link._answer, link.name
    link._accept(link._offer, 21, 0., 30.)
    assert (link._answer, link.name) == (answer, name)
    link._accept(replace(link._offer, caller=wire.fresh_mark()), 21, 0., 30.)
    assert link._answer != answer and link.name != name


def test_a_station_that_only_receives_identifies(monkeypatch):
    monkeypatch.setattr(arq_modem, 'ID_INTERVAL_S', 60.)
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    sent = []
    send = b._send_identification
    monkeypatch.setattr(b, '_send_identification',
                        lambda *who: sent.append(air.clock) or send(*who))
    a.transmit(payload(45000))
    assert run_until(air, lambda: not a.queued, 700)
    assert len(sent) >= 2 and max(np.diff([0., *sent])) < 60 + KEYING_S + 5
    moving = len(sent)
    run_until(air, lambda: False, 80)
    assert a.connected and len(sent) > moving
    last = len(sent)
    close(air, a, a, b)
    run_until(air, lambda: False, 10)
    assert len(sent) == last + 1
    assert 'BURST-STREAM CLOSED ACK=0 RX=45000' in bo.status


def test_a_lost_goodbye_is_said_again():
    path = Path()
    air, a, b, ao, bo = pair(1000, path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    said = []

    def losing_the_first_goodbye(control):
        def wrapped(kind, *args, **kw):
            if kind == wire.CLOSED and not said:
                said.append(path.count)
                path.lose = {path.count}
            return control(kind, *args, **kw)
        return wrapped
    for end in (a, b):
        end._burst.stream._control = losing_the_first_goodbye(end._burst.stream._control)
    a.disconnect()
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC, 40)
    assert path.lost == 1 and 'BURST-STREAM CLOSED ACK=300 RX=200' in ao.status


def fading_contact(monkeypatch, bandwidth, old=False, longest=34.):
    """A contact whose path turns too fast for carriers as soon as it is up."""
    air, a, b, ao, bo = pair(bandwidth, air=TimedAir())
    for modem in (a, b):
        modem.longest_key_s = longest
        modem.set_arqtimeout(240)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(200), payload(100))
    if old:
        ear = b._burst._ears[-1].receiver
        at, ear._sync = ear._sync.at, SyncFinder(ear.width, (38, 39, 40, 41))
        ear._sync.at = at
    air.fade, air.noise = 8., 2500
    return air, a, b, ao, bo, formats_keyed(monkeypatch, a)


@pytest.mark.parametrize('bandwidth', [2000, 2400])
def test_data_moves_in_format_42_where_fast_fading_stops_carriers(monkeypatch, bandwidth):
    air, a, b, ao, bo, keyed = fading_contact(monkeypatch, bandwidth)
    a.transmit(payload(1300, 3))
    assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(1300, 3) and not a.queued, 400)
    data = [f[-1] for f in keyed if f[-1] not in CONTROL_STEPS]
    assert data.index(42) in (2, 3) and data.count(42) == 2
    air.fade = 0.
    close(air, a, a, b)
    assert 'BURST-STREAM CLOSED ACK=1500 RX=100' in ao.status


@pytest.mark.parametrize('bandwidth,fid', [(2000, 42), (2400, 42), (2400, 4), (1000, 1)])
def test_a_peer_whose_data_heading_is_lost_is_answered_and_not_keyed_over(
        monkeypatch, bandwidth, fid):
    air, a, b, ao, bo = pair(bandwidth, air=TimedAir())
    for modem in (a, b):
        modem.longest_key_s = 34.
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(200), payload(100))
    there, back = a._burst.stream, b._burst.stream
    slow = format_at(1 if bandwidth == 1000 else 0, bandwidth)
    monkeypatch.setattr(there, '_choose', lambda size, room: format_at(fid, bandwidth))
    monkeypatch.setattr(back, '_choose', lambda size, room: slow)
    size = 900 if bandwidth == 1000 else 1800
    keyed, garbled = formats_keyed(monkeypatch, b), []
    send, reply = a.audio_out, b.audio_out

    def answer(samples):
        if len(keyed[-1]) == 2 and not garbled:
            start = int(format_at(keyed[-1][0], bandwidth).seconds(1) * 12000)
            head = slice(start, start + slow.head_symbols * SYMBOL)
            samples = np.array(samples, dtype=float)
            samples[head] = air.rng.normal(0, samples.std(), len(samples[head]))
            garbled.append(len(samples) / 12000)
        reply(samples)

    def check(samples):
        assert not air._busy(b, air.at, air.at + 1)
        send(samples)

    a.audio_out, b.audio_out = check, answer
    a.transmit(payload(600, 3))
    b.transmit(payload(size, 4))
    assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(600, 3)
                     and bytes(ao.rx[100:]) == payload(size, 4) and not a.queued and not b.queued,
                     200)
    assert garbled[0] > 12
    assert bandwidth == 1000 or there._tones is not None


@pytest.mark.parametrize('bandwidth', [2000, 2400])
def test_a_station_that_cannot_hear_format_42_is_soon_spared_it(monkeypatch, bandwidth):
    air, a, b, ao, bo, keyed = fading_contact(monkeypatch, bandwidth, old=True)
    a.transmit(payload(1300, 3))
    assert run_until(air, lambda: 42 in [f[-1] for f in keyed], 240)
    air.fade = 0.
    assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(1300, 3) and not a.queued, 240)
    assert [f[-1] for f in keyed].count(42) <= 2
    close(air, a, a, b)


@pytest.mark.parametrize('bandwidth', [1000, 2000])
def test_the_closing_identification_follows_a_repeated_goodbye(bandwidth):
    air, a, b, ao, bo = pair(bandwidth, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    keyed = {a: [], b: []}
    for modem in (a, b):
        def emit(samples, *, label, modem=modem, send=modem._emit_samples):
            keyed[modem].append(label)
            stream = modem._burst.stream
            if stream is not None and stream.outcome == 'closed' and label.startswith('Burst.'):
                return len(samples) / 12000
            return send(samples, label=label)
        modem._emit_samples = emit
    a.disconnect()
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC, 90)
    run_until(air, lambda: False, 30)
    assert any('BurstEnd' in said for said in keyed.values())
    assert all(said[-1].startswith('IDFrame') for said in keyed.values())


class DuplexAir(TimedAir):
    """A timed air on which stations also hear while they transmit."""

    def _busy(self, modem, start, end):
        return False


@pytest.mark.parametrize('air', [TimedAir, DuplexAir])
@pytest.mark.parametrize('burst', [False, True])
@pytest.mark.parametrize('after', [0., .6])
def test_classic_data_written_while_idle_is_out_is_sent_once(monkeypatch, air, burst, after):
    air, a, b, ao, bo = pair(2000, air=air(), burst=(burst, False))
    b._session._corroborated = lambda ft: True
    a.connect('K7ABC')
    assert run_until(air, lambda: a.state == ArdopState.IDLE, 60)
    until = air.clock + after
    while air.clock < until:
        air.step()
    sent, send = [], a._session._tx.send

    def sending(kind, body, session):
        sent.append(kind)
        return send(kind, body, session)
    monkeypatch.setattr(a._session._tx, 'send', sending)
    a.transmit(payload(300))
    while air.clock < until + 60 and len(bo.rx) < 300:
        air.step()
        assert a._session.confirmed_total <= len(bo.rx)
    assert bytes(bo.rx) == payload(300)
    assert len(sent) > 1 and all(one != other for one, other in zip(sent, sent[1:]))


def test_format_42_at_500_hz_is_carriers_and_a_loss_does_not_end_it(monkeypatch):
    path = Path(noise=300)
    air, a, b, ao, bo = pair(500, path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(200), payload(100))
    s, keyed = a._burst.stream, formats_keyed(monkeypatch, a)
    path.lose = {path.count}
    for size in (400, 800):
        s.path = reads_at(format_at(42, 500)) + s.margin + .5
        a.transmit(payload(800, 3)[size - 400:size])
        assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(800, 3)[:size]
                         and not a.queued, 300)
    assert path.lost == 1 and [f[-1] for f in keyed].count(42) == 2
    close(air, a, a, b)


@pytest.mark.parametrize('bandwidth', [2000, 2400])
def test_a_contact_at_the_default_key_limit_goes_on_without_format_42(monkeypatch, bandwidth):
    air, a, b, ao, bo, keyed = fading_contact(monkeypatch, bandwidth, longest=24.)
    a.transmit(payload(1300, 3))
    run_until(air, lambda: False, 90)
    assert a.connected and [f for f in keyed if f[-1] not in CONTROL_STEPS]
    air.fade = 0.
    assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(1300, 3) and not a.queued, 240)
    assert 42 not in [i for f in keyed for i in f]
    close(air, a, a, b)


def test_burst_call_that_nobody_answers_fails():
    air, a, b, ao, bo = pair(500, burst=(True, False))
    a.burst_connect('K7ABC', 2)
    assert a.state == ArdopState.ISS and not a.connected
    assert run_until(air, lambda: a.state == ArdopState.DISC, 60)
    assert 'CONNECT TO K7ABC FAILED!' in ao.status
    assert b.state == ArdopState.DISC


@pytest.mark.parametrize('bandwidth', [500, 1000, 2000, 2400])
@pytest.mark.parametrize('target,told', [('K7ABC', [False]), ('W1AW', [False, True])])
def test_a_burst_call_is_pending_before_it_has_been_read(monkeypatch, bandwidth, target, told):
    air, a, b, _, bo = pair(bandwidth, air=TimedAir())
    said = []
    monkeypatch.setattr(bo, 'modem_pending', lambda cancel=False: said.append((air.clock, cancel)))
    a.burst_connect(target, 1)
    run_until(air, lambda: b.connected, 6)
    _, _, ended, _ = air.keyed[0]
    assert [cancel for _, cancel in said] == told
    assert said[0][0] < ended / 12000 - .3


def test_a_host_hears_of_a_burst_call_before_it_is_answered():
    air, a, b, _, _ = pair(2000, air=TimedAir())
    host, said = HostServer(b, quiet=True), []
    host._send_cmd = lambda line: said.append((line.strip(), len(air.keyed)))
    b._session._obs._obs = b._observer = host
    a.burst_connect('K7ABC', 1)
    assert run_until(air, lambda: b.connected, 20)
    answering = said.index(('NEWSTATE IRS', 1))
    assert said[:answering] == [('PENDING', 1), ('TARGET K7ABC', 1)]


def test_a_call_no_longer_listened_for_is_withdrawn(monkeypatch):
    air, a, b, _, bo = pair(1000, air=TimedAir())
    said = []
    monkeypatch.setattr(bo, 'modem_pending', lambda cancel=False: said.append(cancel))
    a.burst_connect('K7ABC', 1)
    while not said:
        air.step()
    b.set_listen(False)
    run_until(air, lambda: False, 5)
    assert said == [False, True] and b.state == ArdopState.DISC


def test_burst_call_reaches_only_its_target():
    air, a, b, _, bo = pair(1000)
    a.burst_connect('K7ABC-3', 1)
    run_until(air, lambda: a.state == ArdopState.DISC, 30)
    assert b.state == ArdopState.DISC and bo.connected_to is None
    b.set_myaux(('K7ABC-3',))
    a.burst_connect('K7ABC-3', 2)
    assert run_until(air, lambda: a.connected and b.connected, 30)
    assert bo.connected_to == 'W9SSJ'


def test_a_station_whose_channel_is_taken_does_not_answer():
    air, a, b, _, _ = pair(1000)
    b.may_answer = lambda: False
    a.burst_connect('K7ABC', 1)
    run_until(air, lambda: a.state == ArdopState.DISC, 30)
    assert b.state == ArdopState.DISC


def test_disconnect_before_burst_is_agreed():
    for verb in ('connect', 'burst_connect'):
        air, a, b, _, _ = pair(500, burst=(True, False))
        getattr(a, verb)('K7ABC', 5)
        run_until(air, lambda: a.connected, 6)
        close(air, a, a, b)


def test_abort_leaves_both_ready_for_another_contact():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    a.abort()
    b.abort()
    assert a.state == b.state == ArdopState.DISC
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))


def test_purged_bytes_are_not_sent():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    first = payload(40000, 9)

    def purge(*got):
        del bo.modem_data_received
        bo.modem_data_received(*got)
        a.purge_buffer()
        a.transmit(b'afterwards')
    bo.modem_data_received = purge
    a.transmit(first)
    run_until(air, lambda: len(bo.rx) and not a.queued, 60)
    assert bytes(bo.rx).endswith(b'afterwards')
    assert first.startswith(bytes(bo.rx)[:-10]) and len(bo.rx) < 40000


def stream(caller=True, width=1000, snr=10., outbound=b'', **kw):
    got = bytearray()
    out = bytearray(outbound)
    s = Stream(width, 0x1234, out, caller=caller, snr=snr, deliver=got.extend,
               confirm=lambda n: out.__delitem__(slice(n)), **kw)
    s.got, s.out = got, out
    return s


def key(sender, now):
    parts = sender.next(now)
    if parts is None:
        return None
    frames, seconds = [], 0.
    for part in parts:
        if isinstance(part, float):
            seconds += part
            continue
        fmt, value, raw = part
        seconds += fmt.seconds(len(raw))
        frame = Frame(fmt, value, 0., 0., len(raw), snr=15.)
        frames.append((frame, [Word(i, r, np.zeros(fmt.n)) for i, r in enumerate(raw)]))
    sender.keyed(now + seconds)
    return frames, seconds


def hear(receiver, frames, now, lose=lambda frame, word: False):
    for frame, words in frames:
        receiver.begins(frame)
        frame.words = [replace(w, body=None) if lose(frame, w) else w for w in words]
        receiver.words(frame, frame.words)
    receiver.over(frames[-1][0], now)


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('snr', [-12., -4., 3., 12., 30.])
def test_no_keying_outlasts_the_watchdog(width, snr):
    a = stream(True, width, snr, payload(1500))
    b = stream(False, width, snr, payload(30000))
    now = 0.
    for turn in range(40):
        for one, other in ((a, b), (b, a)):
            one.path = one.level = snr
            keyed = key(one, now)
            if keyed is None:
                continue
            frames, seconds = keyed
            assert seconds <= KEYING_S
            now += seconds + .3
            hear(other, frames, now, lambda f, w: turn % 4 == 1 and not f.fmt.control)
    assert a.got and b.got


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
@pytest.mark.parametrize('longest', [18., 21., 28.])
def test_a_keying_stays_inside_the_stations_own_limit(width, longest):
    for snr in (-12., -4., 3., 12., 30.):
        a, b, now = stream(True, width, snr, payload(3000)), stream(False, width, snr), 0.
        a._longest = min(longest, KEYING_S)
        for _ in range(6):
            a.path = a.level = snr
            for one, other in ((a, b), (b, a)):
                if keyed := key(one, now):
                    assert keyed[1] <= min(longest, KEYING_S)
                    now += keyed[1] + .3
                    hear(other, keyed[0], now)
        assert b.got


@pytest.mark.parametrize('width', [2000, 2400])
def test_only_format_42_uses_a_limit_above_23_seconds(width):
    longest = 42.
    a, b = stream(True, width, 12., payload(30000), longest=longest), stream(False, width, 12.)
    b.out += payload(30000)
    now, longer, tone = 0., 0, 0
    for turn in range(16):
        for one, other in ((a, b), (b, a)):
            one._tones_left = int(turn % 4 == 3)
            if keyed := key(one, now):
                frames, seconds = keyed
                tone += (toned := frames[-1][0].fmt.id == 42)
                longer += not toned and seconds > 15
                assert seconds <= (longest if toned else KEYING_S)
                now += seconds + .3
                hear(other, frames, now)
    assert tone and longer


def test_the_station_daemon_tells_burst_its_limit(daemon):
    from hfmodem.station.arbiter import longest_burst_s
    ours = daemon.ours
    rig = SimpleNamespace(max_key_s=20., ptt=SimpleNamespace(settle_s=.1))
    st = SimpleNamespace(cfg=SimpleNamespace(protocols={}, rig=rig), arbiter=ours.contact.arbiter,
                         audio=SimpleNamespace(samples=0))
    from hfmodem.station.link import BesraLink
    core = BesraLink._modem(SimpleNamespace(validate_options=BesraLink.validate_options,
                                            _output=None), st).core
    assert core.longest_key_s == longest_burst_s(20., .1) < 20
    ours.core.longest_key_s = 18.
    daemon.start(1000)
    ours.set_listen(True)
    daemon.peer.burst_connect('W9SSJ', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so), 40)
    assert ours.core._burst.stream._longest == 18.


def on_tones(width=2400, **kw):
    """A sender whose two carrier transmissions and their polls went unanswered."""
    a = stream(width=width, snr=12., outbound=payload(2000), **{'longest': 30., **kw})
    a.started = True
    now, sent = 0., []
    while len(sent) < 3:
        parts = a.next(now)
        if parts is not None:
            frames = [p for p in parts if not isinstance(p, float)]
            now += sum(f.seconds(len(words)) for f, _, words in frames)
            a.keyed(now)
            sent += [f for f, _, _ in frames if not f.control]
        now += .25
    return a, sent, now


def test_a_poll_across_format_42_excuses_it_once():
    a, _, now = on_tones()
    fmt = format_at(16, 2400)
    poll = wire.pack_control(wire.Control(wire.POLL, snr=9.).pack(), 0x1234)
    for crossed in (1, 2):
        hear(a, [(Frame(fmt, 16, 0., 0., 1, snr=9., path_snr=9.),
                  [Word(0, poll, np.zeros(fmt.n))])], now)
        assert (a._tones is None) == (crossed == 2)
        if crossed == 1:
            a._tones_left = 1
            assert a.next(now)[-1][0].id == 42
            a.keyed(now)


def joined_answer(a):
    """The peer's answer to the last transmission, all of it read, with data to follow."""
    said = wire.Control(wire.ANSWERING, a.counter, 1, a.sent, 500, 6, snr=8., joined=True).pack()
    fmt = format_at(38, a.width)
    return (Frame(fmt, 38, 0., 0., 1, snr=8., path_snr=8.),
            [Word(0, wire.pack_control(said, 0x1234), np.zeros(fmt.n))])


@pytest.mark.parametrize('width,longest,snr', [(2400, 34., 12.), (2400, KEYING_S, 12.),
                                               (1000, KEYING_S, 12.), (500, KEYING_S, -12.)])
def test_an_answer_counts_although_the_data_joined_to_it_was_not_found(width, longest, snr):
    a = stream(width=width, snr=snr, outbound=payload(3000), longest=longest)
    a.started = True
    if longest > 30:
        a._tones_left = 1
    parts = a.next(0.)
    assert parts[-1][0].tone == (longest > 30)
    now = 40.
    a.keyed(now)
    sent = a.sent
    frame, words = joined_answer(a)
    a.begins(frame)
    a.words(frame, words)
    assert a.next(now + 5) is None
    assert a.base == sent and len(a.out) == 3000 - sent and not a._misses
    assert longest < 30 or a._tones is not None


def noise_frame(width=2400, fid=38):
    fmt = format_at(fid, width)
    return Frame(fmt, fid, 0., 0., 1, snr=-3.), [Word(0, None, np.zeros(fmt.n))]


@pytest.mark.parametrize('width', [2000, 2400])
def test_format_42_is_dropped_at_its_first_unanswered_transmission(width):
    a, sent, now = on_tones(width)
    assert [f.tone for f in sent] == [False, False, True]
    assert a._asked() == 6 and a.next(now) is None and a._tones is not None
    parts = a.next(now + 60)
    assert a._tones is None and [p[0].control for p in parts] == [True]
    assert a._asked() < 5
    for lost in range(40):
        now += 100.
        for fmt, _, words in a.next(now) or []:
            assert fmt.id != 42
        a.keyed(now)


@pytest.mark.parametrize('answer', ['arrived', 'none arrived', 'unreadable'])
def test_an_answered_transmission_keeps_format_42(answer):
    a, _, now = on_tones()
    if answer == 'unreadable':
        hear(a, [noise_frame()], now)
    else:
        said = wire.Control(wire.ANSWERING, a.counter, int(answer == 'arrived'),
                            a.base + 697 * (answer == 'arrived'), snr=8.).pack()
        fmt = format_at(38, 2400)
        hear(a, [(Frame(fmt, 38, 0., 0., 1, snr=8., path_snr=8.),
                  [Word(0, wire.pack_control(said, 0x1234), np.zeros(fmt.n))])], now)
    if answer == 'arrived':
        assert len(a.out) == 1303
        a._tones_left = 1
        assert a.next(now)[0][0].id == 42
        a.keyed(now)
    a.next(now + 60)
    assert a._tones is not None


@pytest.mark.parametrize('width,longest,snr', [(2400, KEYING_S, 12.), (1000, 60., 12.),
                                               (500, 60., 12.), (2400, 60., 1.)])
def test_format_42_waits_for_a_transmitter_and_a_path_that_carry_it(width, longest, snr):
    a = stream(width=width, snr=snr, outbound=payload(2000), longest=longest)
    a._flight_fmt = format_at(4, width)
    for _ in range(6):
        a._flight = [None]
        a._learn(0.)
        assert not a._choose(2000, longest).tone and a._asked() < 5


def test_a_loss_after_a_whole_transmission_is_taken_for_a_fade():
    for whole in (True, False):
        a = stream(width=2000, snr=20., outbound=payload(30000), longest=33.)
        sent = []
        a._flight_fmt = format_at(4, 2000)
        a._learn(float(whole))
        for _ in range(3 + whole):
            fmt, _, words = a._data(33.)
            sent.append((fmt, fmt.seconds(len(words)) <= 10))
            a._learn(0.)
        first, probe, _ = sent[-3:]
        assert [f.tone for f, _ in sent] == [False] * (2 + whole) + [True]
        assert [short for _, short in sent] == [False] * (1 + whole) + [True, False]
        assert reads_at(probe[0]) < reads_at(first[0])


def test_a_lost_word_does_not_rule_out_tones_that_have_worked():
    for proven, tries in ((True, 4), (False, 1)):
        a = stream(width=2400, snr=22., outbound=payload(30000), longest=33.)
        a._told, a._tones_proven = -4., proven
        sent = []
        for _ in range(20):
            sent.append(a._data(33.)[0].tone)
            a._learn(0.)
        assert sum(sent) == tries


def test_what_is_reported_of_a_transmission_that_brought_no_data():
    fmt = format_at(4, 1000)
    empty = wire.pack_data(fmt, wire.DataWord(0, b'x'), 0x1234)[:7] + bytes(fmt.k // 8 - 7)
    for body, snr, level in ((None, 30., 5.7), (None, 2., 2.), (empty, 30., .7), (empty, -3., -3.)):
        b = stream(False, snr=20.)
        frame = Frame(fmt, fmt.id | 1 << 11, 0., 0., 1, snr=snr, path_snr=snr)
        hear(b, [(frame, [Word(0, body, np.zeros(fmt.n))])], 1.)
        assert b.level == pytest.approx(level) and not b._measured
        said = wire.Control.unpack(b._control(wire.ANSWERING)[2][0][:18])
        assert not said.measured and said.snr == round(level)


@pytest.mark.parametrize('fid', [24, 41, 42])
def test_an_unread_robust_word_replaces_the_level_reported_before_it(fid):
    b = stream(False, width=2400, snr=20.)
    fmt = format_at(fid, 2400)
    hear(b, [(Frame(fmt, 0, 0., 0., None, snr=-15., path_snr=-15.),
              [Word(0, None, np.zeros(fmt.n))])], 1.)
    said = wire.Control.unpack(b._control(wire.ANSWERING)[2][0][:18])
    assert said.snr == -15 and not said.measured


def test_a_robust_word_sent_again_does_not_wait_for_the_others():
    b, fmt = stream(False, width=2400), format_at(42, 2400)
    raw = [wire.pack_data(fmt, wire.DataWord(i * 697, payload(697, i), 7, i, 3), 0x1234)
           for i in range(3)]

    def sent(*which, lost=()):
        frame = Frame(fmt, 0, 0., 0., 3, snr=5., path_snr=5.)
        hear(b, [(frame, [Word(n, raw[i], np.zeros(fmt.n)) for n, i in enumerate(which)])], 1.,
             lambda f, w: w.index in lost)
        return frame.count

    assert sent(0, 1, 2, lost=(0, 2)) == 3
    assert sent(0) is None and sent(2) is None
    assert bytes(b.got) == b''.join(payload(697, i) for i in range(3))


def test_audio_that_arrives_late_is_read_before_any_timer_runs():
    air, a, b, ao, bo = pair(1000, Path(noise=300))
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: a._burst.phase == 'open', 40)
    held, now = [], air.clock
    b.audio_out = lambda samples: held.append(samples)
    waiting, b.receive_poll = [], lambda force: bool(
        waiting and b.receive_stream(waiting.pop()) and False)
    a.audio_out = lambda samples: waiting.append(np.r_[np.zeros(1200), samples, np.zeros(7200)])
    a.transmit(payload(1200, 4))
    while not waiting:
        now += 1
        a.tick(now)
    b.tick(now + 60)
    assert len(bo.rx) > 600 and payload(1200, 4).startswith(bytes(bo.rx))
    b.tick(now + 61)
    said = wire.Control.unpack(b._burst.stream._control(wire.ANSWERING)[2][0][:18])
    assert len(held) == 1 and said.in_order == len(bo.rx) and not said.gap


def carry(width, snr, reports, ours, fading=0., size=6000, seed=1, trust=False):
    """Bytes a second a sender gets through, the keyings of it that failed.
    The peer hears it at `snr` and reports `reports` of that; it hears the peer at `ours`.
    One told to `trust` the reports makes no trial."""
    rng = np.random.default_rng(seed)
    a, b = stream(True, width, snr, payload(size)), stream(False, width, snr)
    a._understates = False if trust else None
    now, failed = 0., 0
    while len(b.got) < size and now < 4000:
        level = snr + (rng.normal(0, fading) if fading else 0.)
        keyed = key(a, now)
        if keyed is None:
            now += .5
            continue
        frames, seconds = keyed
        now += seconds + .3
        for frame, _ in frames:
            frame.path_snr = reports(level)
        hear(b, frames, now, lambda f, w: reads_at(f.fmt) > level)
        data = [f for f, _ in frames if not f.fmt.control]
        failed += any(reads_at(f.fmt) > level for f in data)
        if (answer := key(b, now)) is not None:
            now += answer[1] + .3
            for frame, _ in answer[0]:
                frame.path_snr = ours
            hear(a, answer[0], now)
    assert bytes(b.got) == payload(size)
    return size / now, failed


def low(snr):
    return snr - 3.5 if snr < 0 else snr - 3.5 * max(0, 1 - snr / 7)


@pytest.mark.parametrize('fading', [0., 2.])
@pytest.mark.parametrize('width', [500, 1000, 2400])
def test_a_peer_that_reports_low_is_sent_what_it_can_read(width, fading):
    for snr in (-1., 1.5):
        true = np.mean([carry(width, snr, float, snr, fading, seed=s)[0] for s in range(6)])
        under = np.mean([carry(width, snr, low, snr, fading, seed=s)[0] for s in range(6)])
        assert under > .65 * true


@pytest.mark.parametrize('fading', [0., 2.])
@pytest.mark.parametrize('better', [0., 8.])
@pytest.mark.parametrize('width', [500, 1000, 2400])
def test_a_peer_that_reports_correctly_costs_one_trial_at_most(width, better, fading):
    """Also where we hear it much better than it hears us."""
    for snr in (-4., -1., 1.5, 5.):
        trying, plain = (
            np.array([carry(width, snr, float, snr + better, fading, seed=s, trust=trust)
                      for s in range(8)]) for trust in (False, True))
        assert trying[:, 0].mean() > .85 * plain[:, 0].mean()
        if not fading:
            assert trying[:, 1].max() <= (better > 0)


def test_a_weak_words_copies_add_up():
    rng = np.random.default_rng(1)
    b, fmt = stream(False), format_at(4, 1000)
    raw = wire.pack_data(fmt, wire.DataWord(0, b'twice'), 0x1234)
    sent = 1 - 2. * stream_code(fmt.k, fmt.n).encode(wire.word_bits(raw))
    for copy in range(2):
        soft = 2 * (.75 * sent + rng.normal(0, 1, fmt.n))
        assert decode_word(fmt, soft, 0x1234) is None
        value = fmt.id | 1 << 11 | copy << 17
        hear(b, [(Frame(fmt, value, 0., 0., 1, snr=5.), [Word(0, None, soft)])], copy * 10.)
    assert bytes(b.got) == b'twice'


def test_a_frame_that_was_given_up_leaves_nothing_to_the_next():
    b = stream(False, width=2000)

    def unread(fid, number):
        fmt = format_at(fid, 2000)
        frame = Frame(fmt, 0 if fmt.long_word else fid | number << 11, 0., 0., 1, snr=-14.)
        b.begins(frame)
        b.words(frame, [Word(0, None, np.zeros(fmt.n))])
        return frame

    unread(24, 0)
    b.over(unread(4, 1), 1.)
    assert [len(llr) for llr in b._kept[1]] == [format_at(4, 2000).n]
    b.over(unread(4, 2), 5.)
    b._owe = False
    unread(24, 0)
    fmt, answer = format_at(16, 2000), wire.Control(wire.ANSWERING, 0xffff).pack()
    hear(b, [(Frame(fmt, 16, 0., 0., 1, snr=9.),
              [Word(0, wire.pack_control(answer, 0x1234), np.zeros(fmt.n))])], 9.)
    assert not b._owe


def test_a_robust_word_is_repeated_bit_for_bit():
    a, b = stream(snr=-12., outbound=payload(60)), stream(False, snr=-12.)
    frames, _ = key(a, 0.)
    fmt, first = frames[-1][0].fmt, frames[-1][1][0].body
    assert fmt.long_word
    hear(b, frames, 20., lambda f, w: not f.fmt.control)
    hear(a, key(b, 20.)[0], 30.)
    assert key(a, 30.)[0][-1][1][0].body == first


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('lost', range(5))
def test_robust_words_after_a_fast_format_failed_all_arrive(width, lost):
    a, b = stream(width=width, snr=10., outbound=payload(900)), stream(False, width, snr=10.)
    now, robust = 0., []
    while a.out and now < 3000:
        frames, seconds = key(a, now) or ([], 1.)
        now += seconds + .5
        if not frames:
            continue
        a.path = -14.
        frame, words = frames[-1]
        if frame.fmt.long_word and words[0].body not in robust:
            robust.append(words[0].body)
            fails = len(robust) - 1 == lost
        else:
            fails = not (frame.fmt.control or frame.fmt.long_word)
        hear(b, frames, now, lambda f, w: fails and not f.fmt.control)
        b.level = -14.
        frames, seconds = key(b, now) or ([], 0.)
        now += seconds + .5
        if frames:
            hear(a, frames, now)
        a.path = -14.
    assert len(robust) > lost
    assert not a.out and bytes(b.got) == payload(900)


def soft(raw, strength, rng=None):
    fmt = format_at(4, 1000)
    sent = 1 - 2. * stream_code(fmt.k, fmt.n).encode(wire.word_bits(raw))
    return strength * sent + (rng.normal(0, 2, fmt.n) if rng else 0.)


def test_a_kept_copy_counts_only_for_its_own_word():
    rng, fmt = np.random.default_rng(3), format_at(4, 1000)
    one, two = (wire.pack_data(fmt, wire.DataWord(i * fmt.payload, bytes([65 + i]) * fmt.payload),
                               0x1234) for i in range(2))
    value = fmt.id | 1 << 5 | 1 << 11 | 1 << 17
    b = stream(False)
    b._kept = fmt.id, [soft(one, 1.5, rng), soft(two, 1.5, rng)]
    hear(b, [(Frame(fmt, value, 0., 0., 2, snr=5.),
              [Word(0, one, soft(one, 6.)), Word(1, None, soft(two, 1.5, rng))])], 1.)
    assert b.in_order == 2 * fmt.payload and b._map == 0b11

    b = stream(False)
    b._kept = fmt.id, [soft(two, 6.)]
    hear(b, [(Frame(fmt, value, 0., 0., 2, snr=5.),
              [Word(0, None, soft(one, 0., rng)), Word(1, two, soft(two, 6.))])], 1.)
    assert b.in_order == 0 and b._map == 0b10


def test_control_words_go_to_the_sturdiest_step_while_answers_are_missed():
    a = stream(width=2400)
    steps = []
    for a._misses in range(12):
        steps.append(a.controls.index(a._control(wire.POLL)[0]))
    assert steps == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_the_control_step_a_peer_asks_for():
    a = stream()
    for asked, fid in enumerate((16, 17, 18, 22, 23, 23, 38, 23)):
        a._ask(asked)
        assert a._control(wire.POLL)[1] == fid


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_a_silence_is_broken_only_after_the_peers_poll_and_never_by_both(width):
    peer = stream(width=width, snr=-12., longest=47.)
    peer.started = True
    peer.keyed(1.5 + 47)
    peer._expecting = True
    peer._step = 4
    peer.keyed(1.5 + 47)
    polled = peer._deadline + format_at(23, width).seconds(1)
    wake = []
    for caller in (True, False):
        s = stream(caller, width, snr=-12.)
        s.holder = False
        wake.append(next(t for t in range(120) if s.next(float(t)) is not None))
    assert polled <= wake[0] < polled + 5
    assert wake[1] - wake[0] > 2 * format_at(23, width).seconds(1)


def test_a_recorded_control_word_that_cannot_be_read_is_answered():
    clip = pathlib.Path(__file__).parent / 'fixtures' / 'offair_burst_1223_unread_control.flac'
    audio = np.frombuffer(read_pcm(require_input(clip))[1], '<i2').astype(np.float32)
    about = json.loads(clip.with_suffix('.json').read_text())
    session = wire.session_value(uuid.UUID(about['stream']).bytes_le)
    width = about['bandwidth']
    receiver = BurstReceiver(width, session, formats=set(format_ids(width)) - {CALL, CALL_SLOW})
    s, channel = stream(width=width, snr=3.), _Channel(width)
    assert s.next(0.)[0][1] == 18
    s.keyed(0.)
    heard, answered = [], None
    for at in range(0, len(audio), 1200):
        block, now = audio[at:at + 1200], (at + 1200) / 12000
        channel.feed(block, at)
        for what, frame, words in receiver.push(block, at):
            if what == 'begin':
                s.begins(frame)
            elif what == 'words':
                s.words(frame, words)
                if not frame.good:
                    channel.mark(frame)
                heard.append((frame.fmt.id, words[0].body))
            elif what == 'over':
                s.over(frame, now)
        if not receiver.busy and (parts := s.next(now, channel.quiet)) is not None:
            answered = now, wire.Control.unpack(parts[0][2][0][:18])
            break
    assert [(fid, raw is not None) for fid, raw in heard] == [(23, True), (18, False)]
    first = wire.Control.unpack(heard[0][1][:18])
    assert (first.kind, first.joined, first.waiting) == (wire.ANSWERING, True, 192)
    now, said = answered
    assert said.kind == wire.ANSWERING and not said.joined and said.in_order == 0
    assert 21.5 + 1 <= now < 21.5 + 3


def garble_the_next_joined_answer(air, modem, fmt, words):
    """Its next such keying has a control word and a data heading that cannot be read."""
    link, send, keyed, done = modem._burst, modem.audio_out, [], []
    render = link._render
    link.stream._choose = lambda size, room: fmt
    link.stream._most = lambda f, room: words

    def rendered(parts, session):
        if len(parts) == 2 and not keyed:
            control, value, (raw,) = parts[0]
            parts = [(control, value, [bytes([raw[0] ^ 1]) + raw[1:]]), parts[1]]
            keyed.append(int(control.seconds(1) * 12000))
        return render(parts, session)

    def out(samples):
        if keyed and not done:
            samples = np.array(samples, dtype=float)
            heading = slice(keyed[0], keyed[0] + fmt.head_symbols * SYMBOL)
            samples[heading] = air.rng.normal(0, samples.std() * np.sqrt(6000 / link.width),
                                              heading.stop - heading.start)
            samples = np.clip(samples, -32768, 32767)
            done.append(air.clock + len(samples) / 12000)
        send(samples)

    link._render, modem.audio_out = rendered, out
    return done


@pytest.mark.parametrize('width,fid,words', [(500, 50, 1), (500, 0, 4), (2000, 50, 2),
                                             (2000, 0, 21)])
def test_a_station_does_not_key_over_data_behind_an_unread_control_word(width, fid, words):
    air, a, b, ao, bo = pair(width, air=TimedAir(noise=1500.))
    for modem in (a, b):
        modem.longest_key_s = 60.
    run_until(air, lambda: False, 10)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    fmt = format_at(fid, width)
    done = garble_the_next_joined_answer(air, b, fmt, words)
    b.transmit(payload(fmt.payload * words))
    assert run_until(air, lambda: bool(done), 60)
    keyed, send = [], a.audio_out
    a.audio_out = lambda samples: (keyed.append(air.clock), send(samples))
    assert run_until(air, lambda: bool(keyed), 90)
    assert done[0] + 1 <= keyed[0] < done[0] + 5


@pytest.mark.parametrize('width', [500, 2000])
@pytest.mark.parametrize('level,longest', [(5., 23), (0., 23), (-.1, 28), (-5., 28), (-9., 60)])
def test_an_unheard_peer_is_polled_after_the_longest_keying_at_its_level(width, level, longest):
    def wakes(caller):
        s = stream(caller, width)
        s.holder, s.level = False, level
        return next(t for t in range(120) if s.next(float(t)) is not None)

    assert longest + 1 < wakes(True) <= longest + 5
    assert wakes(False) > wakes(True) + 2 * format_at(23, width).seconds(1)


@pytest.mark.parametrize('width', [500, 2000])
@pytest.mark.parametrize('caller', [True, False])
@pytest.mark.parametrize('holder', [True, False])
def test_an_unread_control_word_puts_a_keying_off_by_no_more_than_joined_data(
        width, caller, holder):
    def keys(quiet):
        s = stream(caller, width, snr=3.)
        s.next(0.)
        s.keyed(2.)
        s.holder = holder
        frame = Frame(format_at(18, width), 0, 0., 0., 1)
        s.begins(frame)
        s.words(frame, [Word(0, None, np.zeros(frame.fmt.n))])
        s.over(frame, 8.)
        return next(t for t in np.arange(8., 120., .5) if s.next(t, quiet(t)) is not None) - 8

    assert keys(lambda t: t - 8) <= 2
    assert 10 < keys(lambda t: max(0., t - 18)) <= 12
    never = keys(lambda t: 0.)
    assert KEYING_S < never < KEYING_S + 5 + (0 if caller else 14)


@pytest.mark.parametrize('width', [500, 2000])
def test_the_channel_is_quiet_when_it_falls_from_its_level_during_the_word(width):
    rng, channel = np.random.default_rng(3), _Channel(width)
    fmt = format_at(18, width)
    noise = 300. * np.sqrt(6000 / width)

    def feed(start, seconds, signal):
        for at in range(start, start + int(seconds * 12000), 1200):
            t = np.arange(at, at + 1200) / 12000
            tone = signal * np.sqrt(2) * np.sin(2 * np.pi * 1480 * t)
            channel.feed((tone + rng.normal(0, noise, 1200)).astype(np.float32), at)
        return at + 1200

    # The noise before the word is far lower than the noise behind it.
    at = feed(0, 5, 0.)
    noise *= 3
    start, level = at, 900.
    at = feed(at, 2.6, level)
    channel.mark(Frame(fmt, 0, start, 0., 1, snr=0., end=at))
    at = feed(at, 6, level)
    assert channel.quiet < 1
    feed(at, 4, 0.)
    assert 3 <= channel.quiet <= 4.5
    channel.mark(Frame(fmt, 0, start, 0., 1, snr=-9., end=at))
    assert channel.quiet is None


@pytest.mark.parametrize('waiting,ends', [(0, 90), (50, 150)])
def test_a_link_with_data_waiting_outlives_the_timeout_by_a_bounded_time(waiting, ends):
    """The last keyings are answered, so that nothing is missed."""
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    link = a._burst
    link.stream.next = lambda now, quiet=None: None
    run_until(air, lambda: False, 5)
    link.stream._deadline, link.stream._misses = None, 0
    link.stream.peer_waiting = bool(waiting)
    link.stream._take = lambda control, data: None
    start = a._session._last_progress
    a._session._progress = lambda: None
    assert run_until(air, lambda: not a.connected, 200)
    assert ends - 1 < air.clock - start < ends + 8


@pytest.mark.parametrize('caller', [True, False])
def test_a_link_whose_peer_has_gone_ends_after_the_timeout(caller):
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(200), payload(100))
    left, gone = (a, b) if caller else (b, a)
    air.modems.remove(gone)
    left.transmit(payload(300, 2))
    start, keyed, send = air.clock, [], left._emit_samples

    def emit(samples, *, label, **about):
        keyed.append(label)
        return send(samples, label=label, **about)

    left._emit_samples = emit
    assert run_until(air, lambda: not left.connected, 200)
    assert 85 < air.clock - start < 150
    assert 4 <= sum(label.startswith('Burst.') for label in keyed) <= 9


def test_only_the_missing_word_is_sent_again():
    a, b = stream(outbound=payload(1500)), stream(False)
    frames, _ = key(a, 0.)
    data = frames[-1]
    assert len(data[1]) > 2
    hear(b, frames, 10., lambda f, w: not f.fmt.control and w.index == 1)
    assert 0 < len(b.got) < 1500
    hear(a, key(b, 10.)[0], 11.)
    (again, words), = key(a, 11.)[0]
    assert len(words) == 1 and again.value >> 17 & 1
    assert words[0].body == data[1][1].body
    hear(b, [(again, words)], 20.)
    assert bytes(b.got) == payload(1500)


def misread(frames, by):
    frame = frames[-1][0]
    frame.value ^= (frame.value >> 11 ^ (frame.value >> 11) + by & 3) << 11


@pytest.mark.parametrize('by', [1, 2, 3])
@pytest.mark.parametrize('polled', [False, True])
def test_words_heard_under_a_misread_number_never_vouch_for_later_ones(by, polled):
    a, b = stream(outbound=payload(6000)), stream(False)
    now, sent, lost_whole = 0., 0, by
    while a.out and now < 3000:
        frames, seconds = key(a, now) or ([], .5)
        now += seconds
        if not frames:
            continue
        data = not frames[-1][0].fmt.control
        sent += data
        if data and sent == 1:
            misread(frames, by)
            hear(b, frames, now, lambda f, w: not f.fmt.control and w.index == 0)
            key(b, now)
            continue
        if data and sent <= 1 + lost_whole or not data and sent <= lost_whole and not polled:
            continue
        hear(b, frames, now)
        frames, seconds = key(b, now) or ([], 0.)
        now += seconds
        if frames:
            hear(a, frames, now)
        assert 6000 - len(a.out) <= len(b.got)
    assert bytes(b.got) == payload(6000)


def test_a_poll_recovers_the_map_of_a_lost_answer():
    a, b = stream(outbound=payload(1500)), stream(False)
    frames, seconds = key(a, 0.)
    count = len(frames[-1][1])
    hear(b, frames, seconds, lambda f, w: not f.fmt.control and w.index == 0)
    key(b, seconds)
    frames, _ = next(filter(None, (key(a, seconds + t) for t in range(30))))
    assert frames[-1][0].fmt.control
    hear(b, frames, 60.)
    hear(a, key(b, 60.)[0], 62.)
    assert count > 1 and sum(not s.arrived for s in a._segments) == 1


def test_a_replayed_word_is_delivered_once():
    a, b = stream(outbound=payload(400)), stream(False)
    frames, _ = key(a, 0.)
    hear(b, frames, 5.)
    hear(b, frames, 10.)
    assert bytes(b.got) == payload(400)


def test_bytes_stay_queued_until_they_are_answered():
    a, b = stream(outbound=payload(400)), stream(False)
    frames, seconds = key(a, 0.)
    assert len(a.out) == 400 and a.in_flight == 400
    hear(b, frames, seconds)
    hear(a, key(b, seconds)[0], seconds + 1)
    assert not a.out and not a.in_flight


@pytest.fixture
def announce(monkeypatch):
    """Has one end announce a mode in every control word; returns what each end has heard."""
    def put(caller, mode):
        control, take = Stream._control, Stream._take
        heard = {True: set(), False: set()}

        def announcing(self, *args, **kw):
            with monkeypatch.context() as patch:
                if self.caller == caller:
                    patch.setattr(stream_module, 'Control', partial(wire.Control, encryption=mode))
                return control(self, *args, **kw)

        def taking(self, c, with_data):
            heard[self.caller].add(c.encryption)
            take(self, c, with_data)
        monkeypatch.setattr(Stream, '_control', announcing)
        monkeypatch.setattr(Stream, '_take', taking)
        return heard
    return put


@pytest.mark.parametrize('caller', [True, False])
@pytest.mark.parametrize('mode', [1, 2, 3])
def test_a_peer_that_offers_encryption_is_worked_in_the_clear(announce, caller, mode):
    heard = announce(caller, mode)
    air, a, b, ao, bo = pair(path=Path(noise=300))
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(900, 1), payload(400, 2))
    exchange(air, a, b, ao, bo, payload(90, 3), payload(300, 4))
    close(air, a, a, b)
    assert heard == {caller: {0}, not caller: {mode}}
    assert not any('MISMATCH' in s for rec in (ao, bo) for s in rec.status)


@pytest.mark.parametrize('caller', [True, False])
def test_a_peer_that_requires_encryption_may_end_the_link(announce, caller):
    heard = announce(caller, 2)
    air, a, b, ao, bo = pair(path=Path(noise=300))
    peer, ours, rec = (a, b, bo) if caller else (b, a, ao)
    a.connect('K7ABC')
    assert run_until(air, lambda: 0 in heard[caller], 60)
    peer._burst._abandon('encryption')
    assert run_until(air, lambda: ours.state == ArdopState.DISC, 30)
    assert any(s.startswith('BURST-STREAM CLOSED') for s in rec.status)
    assert ours._burst.phase == 'legacy' and not ours._burst.caller


def test_burst_is_on_unless_turned_off(monkeypatch, capsys):
    from hfmodem.station.link import BesraLink
    assert BesraModem().burst and parser().parse_args([]).burst
    assert not parser().parse_args(['--no-burst']).burst
    st, _ = station()
    for protocols, on in (({}, True), ({'ardop': {}}, True), ({'ardop': {'burst': False}}, False)):
        st.cfg.protocols = {k: SimpleNamespace(options=v) for k, v in protocols.items()}
        link = BesraLink(st)
        assert link.modem.burst is on
        link.stop()
    for modem in (['--modem', 'besra', '--no-burst'], []):
        monkeypatch.setattr('sys.argv', ['besra-modem', *modem, '--bandwidth', '2400'])
        with pytest.raises(SystemExit):
            main()
        assert 'a besra modem with Burst on' in capsys.readouterr().err


def ardop1_contact(bandwidth, burst):
    """When each step of a short contact ended, and what each host was told."""
    air, a, b, ao, bo = pair(bandwidth, burst=burst, air=TimedAir())
    a.connect('K7ABC')
    assert run_until(air, lambda: a.connected and b.connected, 30)
    times = [air.clock]
    for sender, there, data in ((a, bo, payload(150, 1)), (b, ao, payload(150, 2))):
        sender.transmit(data)
        assert run_until(air, lambda: bytes(there.rx) == data, 120)
        times.append(air.clock)
    close(air, b, a, b)
    return times, ao, bo


@pytest.mark.parametrize('bandwidth', [200, 500, 1000, 2000])
def test_an_ardop_1_station_is_worked_as_before(bandwidth):
    plain, ao, bo = ardop1_contact(bandwidth, (False, False))
    assert not any('BURST' in s for r in (ao, bo) for s in r.status)
    answered, *_ = ardop1_contact(bandwidth, (False, True))
    assert np.allclose(answered, plain, atol=1.1)
    called, *_ = ardop1_contact(bandwidth, (True, False))
    offers = {200: 0, 500: 22, 1000: 22, 2000: 17}[bandwidth]
    assert called[0] == plain[0]
    assert np.allclose(np.diff(called), np.diff(plain) + [offers, 0], atol=2.1)


def test_a_peers_legacy_turn_ends_the_offer():
    air, a, b, ao, bo = pair(1000, burst=(True, False))
    a.connect('K7ABC')
    assert run_until(air, lambda: PROBING in ao.status, 20)
    a._session.on_receive(BREAK, b'', a._session._session, True)
    assert a.state == ArdopState.IRS and a._burst.phase == 'left'
    assert 'BURST-SELECTION NOT ANSWERED' in ao.status


@pytest.mark.parametrize('queued', [b'', b'waiting'])
@pytest.mark.parametrize('taken', [False, True])
def test_our_first_turn_after_an_offer_yields_to_the_peers(queued, taken):
    air, a, b, ao, bo = pair(1000, burst=(True, False))
    a.connect('K7ABC')
    assert run_until(air, lambda: PROBING in ao.status, 20)
    a.transmit(queued)
    keyed, looked, end = [], [], a._burst._deadline
    a.send = lambda ft, *rest: keyed.append(ft) or .5

    def poll(force):
        looked.append(force)
        if taken and len(looked) == 2:
            a._session.on_receive(BREAK, b'', a._session._session, True)
        return False
    a.receive_poll = poll
    a.tick(end)
    assert not keyed and 'BURST-SELECTION NOT ANSWERED' in ao.status
    a.tick(end + .05)
    assert looked[1] is True and len(keyed) == 1
    if taken:
        assert a.state == ArdopState.IRS and a.queued == len(queued)
    else:
        assert (keyed[0] == IDLE) == (not queued)


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('caller,answerer,width', [
    (2400, 2400, 2400), (2400, 2000, 2000), (2000, 2400, 2000), (1000, 1000, 1000),
    (500, 500, 500)])
def test_what_a_host_is_told_of_a_burst_contact(verb, caller, answerer, width):
    air, a, b, _, _ = pair(caller, answers=answerer)
    said = {}
    for modem in (a, b):
        host = HostServer(modem, quiet=True)
        host._send_cmd = said.setdefault(modem, []).append
        modem._session._obs._obs = modem._observer = host
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: all('BURST-STREAM CONNECTED' in ' '.join(said[m])
                                      for m in (a, b)), 40)
    a.transmit(payload(300))
    assert run_until(air, lambda: not a.queued, 40)
    close(air, a, a, b)
    name = next(line for line in said[a] if 'STREAM CONNECTED' in line).split()[-1]
    bw = min(width, 2000)
    chosen = f'STATUS BURST-SELECTION BURST {name}'
    opening = [f'BW {width}', f'STATUS BURST-STREAM CONNECTED {name}']
    if verb == 'connect':
        started = {a: [f'STATUS {PROBING}', f'CONNECTED K7ABC {bw}',
                       f'STATUS ARQ CONNECTION ESTABLISHED WITH K7ABC, SESSION BW = {bw} HZ',
                       chosen],
                   b: [f'CONNECTED W9SSJ {bw}',
                       f'STATUS ARQ CONNECTION FROM W9SSJ: SESSION BW = {bw} HZ',
                       f'STATUS {ARMED}', chosen]}
    else:
        started = {a: [chosen, f'CONNECTED K7ABC {bw}'],
                   b: [f'STATUS {ARMED}', f'CONNECTED W9SSJ {bw}', chosen]}
    for modem, counts in ((a, 'ACK=300 RX=0'), (b, 'ACK=0 RX=300')):
        told = [line for line in said[modem]
                if line.split()[0] in ('CONNECTED', 'STATUS', 'BW', 'FAULT', 'DISCONNECTED')]
        assert told == [*started[modem], *opening, f'STATUS BURST-STREAM CLOSED {counts}',
                        'DISCONNECTED']


def test_a_mismatched_digest_is_a_fault_before_the_disconnect(monkeypatch):
    air, a, b, ao, bo = pair(1000)
    said = []
    bo.modem_fault = lambda text: said.append(text)
    bo.modem_disconnected = lambda: said.append('DISCONNECTED')
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(200), payload(100))
    b._burst.stream._rx_hash.update(b'x')
    close(air, a, a, b)
    assert said == ['BURST DIGEST MISMATCH', 'DISCONNECTED']


def test_host_commands():
    modem = BesraModem(bandwidth=1000, burst=False)
    host = HostServer(modem, quiet=True)
    said = []
    host._send_cmd = said.append

    def ask(line):
        said.clear()
        host._dispatch(line)
        return said[-1]
    modem.start(Recorder('host'))
    keyed = []
    modem.audio_out = keyed.append
    assert ask('BESRABURST') == 'BESRABURST FALSE'
    ask('MYCALL W9SSJ')
    assert ask('BURSTCALL K7ABC 5').startswith('FAULT')
    assert ask('ARQBW 2400MAX') == 'FAULT Syntax Err: ARQBW 2400MAX'
    assert ask('BESRABURST TRUE') == 'BESRABURST now TRUE'
    for bad in ('BURSTCALL', 'BURSTCALL K7ABC 0', 'BURSTCALL K7ABC 31', 'BURSTCALL K7ABC x'):
        assert ask(bad).startswith('FAULT')
    assert ask('ARQBW 2400FORCED').startswith('FAULT')
    assert ask('ARQBW 2400MAX') == 'ARQBW now 2400MAX'
    assert ask('ARQBW') == 'ARQBW 2400MAX'
    for good in ('BURSTCALL K7ABC', 'BURSTCALL K7ABC 30', 'ARQCALL K7ABC', 'ARQCALL K7ABC 3'):
        assert ask(good) == good
        modem.tick(1.)
        assert keyed.pop() is not None and modem.state == ArdopState.ISS
        modem.abort()
    ask('BURSTCALL K7ABC 5')
    assert ask('BESRABURST FALSE').startswith('FAULT')
    modem.abort()
    ask('BESRABURST FALSE')
    assert not modem.burst


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
@pytest.mark.parametrize('bandwidth', [500, 2000])
@pytest.mark.parametrize('caller,answerer', [
    ('K1ABC/P', 'K7ABC'), ('W9SSJ', 'K7ABC/P'), ('K1ABC/P', 'K7ABC/P')])
def test_a_callsign_burst_cannot_carry_is_worked_the_legacy_way(caller, answerer, bandwidth, verb):
    air, a, b, ao, bo = pair(bandwidth)
    a.set_mycall(caller)
    b.set_mycall(answerer)
    getattr(a, verb)(answerer, 5)
    assert run_until(air, lambda: a.connected and b.connected, 30)
    exchange(air, a, b, ao, bo, payload(100, 1), payload(60, 2))
    close(air, a, a, b)
    assert not any('BURST' in s for r in (ao, bo) for s in r.status)


@pytest.fixture
def daemon(monkeypatch):
    """A station daemon's ARDOP lane and a peer, W9SSJ and K7ABC, joined by audio."""
    from hfmodem.besra import decoder_process
    from hfmodem.station.link import BesraLink
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: SimpleNamespace(
        poll=lambda: [], submit=lambda *a: True, failure=None, close=lambda: None))
    st, _ = station()
    st.cfg.protocols = {'ardop': SimpleNamespace(options={'burst': True})}
    link = BesraLink(st)
    ours, clock = link.modem, lambda: st.audio.samples / 48000
    ours.clock, ours._t0 = clock, 0.
    d = SimpleNamespace(ours=ours, peer=BesraModem(), so=Recorder('station'),
                        po=Recorder('peer'), faults=[], gap=None, lost=(0, 0))
    heard, theirs = [], []
    rng = np.random.default_rng(2)

    def capture(audio):
        for at in range(0, len(audio), 4800):
            block = audio[at:at + 4800].astype(np.float32)
            if not d.lost[0] <= clock() < d.lost[1]:
                link.lane.push(Block(0, st.audio.samples, block))
            st.audio.samples += len(block)
            link.poll()

    def submit(request):
        heard.append(np.asarray(request.audio))
        capture(rng.normal(0, .3, 4 * len(request.audio)))
        return st.audio.samples

    def run_until(done, limit):
        end = clock() + limit
        while clock() < end and not done():
            if theirs:
                samples = theirs.pop(0)
                if d.gap and len(samples) > 24000 and on_burst(d.po):
                    d.lost, d.gap = clock() + np.array(d.gap), None
                capture(resample_poly(samples / 32768, 4, 1))
            capture(rng.normal(0, .0003, 4800))
            ours.core.tick(clock())
            ours._refresh()
            while heard:
                d.peer._clock = d.peer._session._now = clock()
                d.peer.receive_audio(heard.pop(0))
            d.peer.tick(clock())
        return done()

    def start(bandwidth):
        d.peer.set_bandwidth(bandwidth, False)
        ours.core.start(d.so)
        ours._observer = d.so
        ours._refresh()
        d.peer.start(d.po)
        ours.set_mycall('W9SSJ')
        d.peer.set_mycall('K7ABC')
        ours.set_bandwidth(bandwidth, False)
    st.arbiter.submit = submit
    d.peer.audio_out = theirs.append
    d.so.modem_fault = d.faults.append
    d.run_until, d.start = run_until, start
    yield d
    link.stop()


@pytest.mark.parametrize('calls', [True, False])
def test_the_station_daemon_carries_burst(daemon, calls):
    ours, peer, so, po = daemon.ours, daemon.peer, daemon.so, daemon.po
    daemon.start(1000)
    if calls:
        peer.set_listen(True)
        assert ours.contact.admit()
        ours.core.burst_connect('K7ABC', 5)
    else:
        ours.set_listen(True)
        peer.burst_connect('W9SSJ', 5)
    ours.transmit(payload(900, 1))
    peer.transmit(payload(500, 2))
    assert daemon.run_until(lambda: len(po.rx) >= 900 and len(so.rx) >= 500, 60)
    assert bytes(po.rx) == payload(900, 1) and bytes(so.rx) == payload(500, 2)
    assert ours.contact.token is not None
    ours.core.disconnect()
    assert daemon.run_until(
        lambda: ours.contact.token is None and peer.state == ArdopState.DISC, 40)
    assert ours.state == ArdopState.DISC


def test_a_repeated_goodbye_keeps_the_station_until_its_identification(daemon):
    ours, peer = daemon.ours, daemon.peer
    daemon.start(1000)
    assert ours.contact.admit()
    ours.set_listen(True)
    peer.burst_connect('W9SSJ', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    link = ours.core._burst
    closing = link.stream._control(wire.CLOSING)
    peer.disconnect()
    assert daemon.run_until(lambda: ours.contact.token is None, 60)
    assert link._linger is not None
    keyed, send = [], ours.core._emit_samples

    def emit(samples, *, label):
        keyed.append((label, ours.contact.token is not None))
        return send(samples, label=label)
    ours.core._emit_samples = emit
    fmt, _, bodies = closing
    link._hear_close(('words', None, [Word(0, bodies[0], np.zeros(fmt.n))]))
    ours._refresh()
    assert ours.contact.token is not None
    assert daemon.run_until(lambda: ours.contact.token is None, 20)
    assert [label.split()[0] for label, _ in keyed] == ['BurstEnd', 'IDFrame']
    assert all(held for _, held in keyed)


@pytest.mark.parametrize('error, name, text', [
    (TransmitRefused, 'modem_refused', 'not sent: refused by part97'),
    (OSError, 'modem_fault', 'ARDOP Burst receive failed: refused by part97')])
def test_a_reply_that_fails_as_burst_is_heard_is_told_apart_from_one_declined(
        daemon, error, name, text):
    ours, said = daemon.ours, []
    daemon.start(1000)
    for event in ('modem_refused', 'modem_fault'):
        setattr(daemon.so, event, lambda *args, event=event: said.append((event, *args)))

    def answer(_):
        raise error('refused by part97')
    ours.core.receive_stream = answer
    ours.deliver_audio(np.zeros(4800, np.float32), generation=ours.generation,
                       channel_epoch=ours.channel_epoch)
    ours._hear_burst()
    assert said == [(name, text)] and ours.state == ArdopState.DISC


def test_a_retune_withdraws_a_call_it_cut_short(daemon):
    ours, so = daemon.ours, daemon.so
    said = []

    def pending(cancel=False):
        said.append(cancel)
        if not cancel:
            ours.contact.arbiter._retire_receive()
            ours._sync_channel()
            daemon.lost = ours.clock(), ours.clock() + 10
    so.modem_pending = pending
    deliver = ours.deliver_audio

    def as_it_arrives(*args, **kwargs):
        deliver(*args, **kwargs)
        ours._hear_burst()
    ours.deliver_audio = as_it_arrives
    daemon.start(1000)
    ours.set_listen(True)
    daemon.peer.burst_connect('W9SSJ', 1)
    assert daemon.run_until(lambda: len(said) > 1, 30)
    assert said == [False, True] and ours.state == ArdopState.DISC


def test_a_call_that_arrives_during_our_fec_frame_is_withdrawn(monkeypatch):
    air, a, b, _, bo = pair(1000, air=TimedAir())
    said = []
    monkeypatch.setattr(bo, 'modem_pending', lambda cancel=False: said.append(cancel))
    a.burst_connect('K7ABC', 1)
    while not said:
        air.step()
    b.transmit(b'CQ')
    b.fec_send(True, '4FSK.500.100', 0, False)
    run_until(air, lambda: False, 8)
    assert said == [False, True] and b.state == ArdopState.DISC


def test_a_contact_outlives_lost_capture(daemon):
    ours, peer = daemon.ours, daemon.peer
    daemon.start(2000)
    ours.set_listen(True)
    peer.burst_connect('W9SSJ', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    daemon.gap = 1.2, 21.2
    peer.transmit(payload(12000, 1))
    assert daemon.run_until(lambda: len(daemon.so.rx) >= 12000 or daemon.faults, 200)
    assert daemon.gap is None and not daemon.faults
    assert bytes(daemon.so.rx) == payload(12000, 1) and ours.core.connected


@pytest.mark.parametrize('max_key_s,alone,behind_an_answer', [
    (None, False, False), (20., False, False), (30., False, False), (42., True, True)])
def test_the_rigs_key_limit_decides_whether_format_42_is_sent(
        monkeypatch, max_key_s, alone, behind_an_answer):
    from hfmodem.besra import decoder_process
    from hfmodem.station.arbiter import longest_burst_s
    from hfmodem.station.link import BesraLink
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: SimpleNamespace(
        close=lambda: None))
    st, _ = station()
    if max_key_s is not None:
        st.cfg.rig.max_key_s = max_key_s
    link = BesraLink(st)
    longest, tones = link.modem.core.longest_key_s, format_at(42, 2400).seconds(1)
    assert longest == longest_burst_s(max_key_s or 30., st.cfg.rig.ptt.settle_s)
    assert (longest >= tones) == alone
    assert (longest >= tones + format_at(23, 2400).seconds(1)) == behind_an_answer
    link.stop()


def test_station_option():
    from hfhost.config import ConfigError
    from hfmodem.station.link import BesraLink
    BesraLink.validate_options({})
    BesraLink.validate_options({'burst': True})
    for bad in ({'burst': 'yes'}, {'bust': True}):
        with pytest.raises(ConfigError):
            BesraLink.validate_options(bad)
