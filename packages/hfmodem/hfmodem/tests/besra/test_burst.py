# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib
import json
import pathlib
import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.besra.arq import modem as arq_modem
from hfmodem.besra.arq.modem import PINGACK, BesraModem
from hfmodem.besra.arq.session import BREAK, IDLE
from hfmodem.besra.burst import wire
from hfmodem.besra.burst.acquire import SyncFinder
from hfmodem.besra.burst.code import stream_code
from hfmodem.besra.burst.demod import analytic
from hfmodem.besra.burst.formats import CONTROL_STEPS, SAMPLE_RATE, SYMBOL, format_at
from hfmodem.besra.burst.known import Known
from hfmodem.besra.burst.link import _Channel
from hfmodem.besra.burst.receiver import BurstReceiver, Frame, Word
from hfmodem.besra.burst.stream import KEYING_S, Stream, reads_at
from hfmodem.besra.burst.waveform import render
from hfmodem.besra.burst.wire import Control
from hfmodem.besra.host.modem_core import TransmitRefused
from hfmodem.besra.host.protocol import ArdopState
from hfmodem.besra.host.run_server import main, parser
from hfmodem.besra.host.server import HostServer
from hfmodem.besra.sim.air import StepAir
from hfmodem.core.audio import Block
from hfmodem.core.wav import read_pcm
from hfmodem.station.ardop_link import ArdopLink

from .test_burst_frames import read as read_frames, recorded_burst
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


def vox_tone(samples, seconds):
    t = np.arange(round(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    tone = sum(np.sin(2 * np.pi * hz * t) for hz in (900, 1500, 2100))
    ramp = np.linspace(0., 1., SAMPLE_RATE // 200)
    tone[:len(ramp)] *= ramp
    tone[-len(ramp):] *= ramp[::-1]
    return tone * (np.max(np.abs(samples)) / np.max(np.abs(tone)))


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


def test_a_direct_callers_first_control_reports_a_weak_answer(monkeypatch):
    air, a, b, ao, bo = pair(2000, air=TimedAir())
    pack = Control.pack

    def first(control):
        monkeypatch.setattr(Control, 'pack', pack)
        body = pack(control)
        return body[:1] + b'\x38' + body[2:]

    monkeypatch.setattr(Control, 'pack', first)
    a.burst_connect('K7ABC', 1)
    assert run_until(air, lambda: b._burst.stream and b._burst.stream.started, 20)
    assert b._burst.stream._told == -8
    assert b._burst.stream.path == -2
    exchange(air, a, b, ao, bo, b'out', b'back')
    close(air, a, a, b)


@pytest.mark.parametrize('verb,seconds', [('burst_connect', .5), ('connect', .24)])
def test_a_contact_with_vox_before_each_burst_transmission(verb, seconds, monkeypatch):
    air, a, b, ao, bo = pair(2000, air=TimedAir())
    for modem in (a, b):
        def send(samples, *, label, emit=modem._emit_samples, **about):
            if label.startswith('Burst'):
                samples = np.r_[vox_tone(samples, seconds), samples]
            return emit(samples, label=label, **about)
        monkeypatch.setattr(modem, '_emit_samples', send)
    getattr(a, verb)('K7ABC', 1)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 30)
    assert a._burst._vox and b._burst._vox
    exchange(air, a, b, ao, bo, payload(900), payload(400))
    close(air, b, a, b)
    assert 'BURST-STREAM CLOSED ACK=900 RX=400' in ao.status
    assert 'BURST-STREAM CLOSED ACK=400 RX=900' in bo.status


@pytest.mark.parametrize('offset', [-65., -36., 36., 65.])
@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
def test_a_contact_between_stations_off_each_others_frequency(verb, offset):
    air, a, b, ao, bo = pair(1000, Path(noise=600))
    for modem, hz in ((a, offset), (b, -offset)):
        def shifted(samples, key=modem.audio_out, hz=hz):
            turn = np.exp(2j * np.pi * hz * np.arange(len(samples)) / 12000)
            key((analytic(np.asarray(samples, dtype=float)) * turn).real)
        modem.audio_out = shifted
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(900, 1), payload(400, 2))
    close(air, a, a, b)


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


def test_mail_shows_the_width_of_the_stream(capsys):
    from hfmodem.besra.host.run_server import _mail_observer
    from hfmodem.contact.overs import Overs
    _mail_observer()(None).modem_width(2400)
    line = capsys.readouterr().out
    assert 'ARDOP Burst at 2400 Hz' in line
    console = Overs()
    console.feed('  CONNECTED K7ABC @ 2000 Hz')
    assert 'ARDOP Burst at 2400 Hz' in ''.join(console.feed(line))
    assert console.burst_width == '2400'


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


@pytest.mark.parametrize('bandwidth,limit', [(500, 33), (1000, 33), (2000, 25)])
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
def test_offers_at_2000_hz_start_short_and_alternate(monkeypatch, bandwidth, first):
    air, a, _, ao, _ = pair(bandwidth, burst=(True, False))
    keyed = formats_keyed(monkeypatch, a)
    a.connect('K7ABC')
    run_until(air, lambda: 'BURST-SELECTION NOT ANSWERED' in ao.status, 60)
    assert keyed == [[first], [21], [first]]


def test_every_burst_frame_is_keyed_at_one_peak():
    peaks = []
    path = Path()
    air, a, b, ao, bo = pair(2000, lambda x: peaks.append(
        (np.abs(x).max(), np.abs(analytic(x)).max())) or path(x))
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(3000), payload(200))
    carriers = [envelope for sample, envelope in peaks[4:] if sample != 30000]
    assert carriers and len(carriers) < len(peaks[4:])
    assert max(carriers) < 32768 and min(carriers) > 32600


@pytest.mark.parametrize('challenges', ['0e628792e1aedd33', 'c3c3b7090aac44c6', '5af3c44906abb2fc'])
def test_a_clean_path_loses_nothing_whatever_the_streams_name(monkeypatch, challenges):
    fresh = iter([bytes.fromhex(challenges[:8]), bytes.fromhex(challenges[8:])])
    monkeypatch.setattr(wire.secrets, 'token_bytes', lambda _: next(fresh))
    air, a, b, ao, bo = pair(500)
    keyed = []
    monkeypatch.setattr(a, '_emit_samples', lambda samples, *, label, _emit=a._emit_samples, **about: (
        keyed.append((label, about.get('attempt'))), _emit(samples, label=label, **about))[1])
    a.burst_connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 3)
    for line in (b'Good morning\r', b'Fine here\r'):
        exchange(air, a, b, ao, bo, line, b'', 3)
    assert [k for k in keyed if k[1]] == [('Burst.11x1', 1)] * 2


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


@pytest.mark.parametrize('joined', [False, True])
def test_an_overdue_id_does_not_delay_a_burst_answer(joined):
    def start(overdue):
        air, _, b, _, _ = pair(air=TimedAir())
        link = b._burst
        reply = b'reply' if joined else b''
        link.stream = stream(False, outbound=reply)
        link.width = link.stream.width
        link._channel = _Channel(link.width)
        frames, seconds = key(stream(outbound=b'upload'), 0.)
        air.at = round(seconds * 12000)
        b._clock = air.clock
        b._unidentified_since = air.clock - arq_modem.ID_INTERVAL_S - 1 if overdue else air.clock
        hear(link.stream, frames, air.clock)
        assert link.stream.got == b'upload'
        sent = labels(b)[b]
        link._drive(air.clock)
        assert ' answer' in sent[-1] and link.stream.in_flight == len(reply)
        assert b._id_due() == overdue
        return air.keyed[-1][1] - air.at

    assert start(True) == start(False) == 0


@pytest.mark.parametrize('attended', [False, True])
def test_a_station_that_only_receives_identifies(monkeypatch, attended):
    monkeypatch.setattr(arq_modem, 'ID_INTERVAL_S', 60.)
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.connect('K7ABC')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    b.attended = attended
    b.set_cwid(True)
    replies = labels(b)[b]
    a.set_cwid(True)
    sent, traffic = [], []
    emit = a._emit_samples

    def record(samples, *, label, **about):
        traffic.append((label, about.get('payload_bytes')))
        if label.startswith('IDFrame'):
            sent.append(air.clock)
        return emit(samples, label=label, **about)
    a._emit_samples = record
    a.transmit(payload(45000))
    assert run_until(air, lambda: not a.queued, 700)
    assert not any(label.startswith('IDFrame') for label in replies)
    assert len(sent) >= 2 and max(np.diff([0., *sent])) < 60 + KEYING_S + 5
    assert min(np.diff(sent)) >= 60
    moving = len(sent)
    run_until(air, lambda: False, 80)
    assert a.connected and len(sent) == moving
    assert not any(label.startswith('IDFrame') for label in replies)
    for i, (label, _) in enumerate(traffic):
        if label.startswith('IDFrame'):
            assert label == 'IDFrame' and traffic[i+1][1] > 0
    close(air, a, a, b)
    run_until(air, lambda: False, 10)
    assert len(sent) == moving + 1 and traffic[-1][0] == 'IDFrame + CWID'
    assert [label for label in replies if label.startswith('IDFrame')] == ['IDFrame + CWID']
    assert replies[-1] == 'IDFrame + CWID'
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
    air.fade, air.noise, air.rng = 8., 2500, np.random.default_rng(2)
    return air, a, b, ao, bo, formats_keyed(monkeypatch, a)


@pytest.mark.parametrize('bandwidth', [2000, 2400])
def test_data_moves_in_format_42_where_fast_fading_stops_carriers(monkeypatch, bandwidth):
    air, a, b, ao, bo, keyed = fading_contact(monkeypatch, bandwidth)
    a.transmit(payload(1300, 3))
    assert run_until(air, lambda: bytes(bo.rx[200:]) == payload(1300, 3) and not a.queued, 400)
    data = [f[-1] for f in keyed if f[-1] not in CONTROL_STEPS]
    assert data.index(39) < data.index(42)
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
    back._proven.add(slow.id)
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
    assert bandwidth == 1000 or format_at(42, bandwidth) in there._tones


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
        def emit(samples, *, label, modem=modem, send=modem._emit_samples, **about):
            keyed[modem].append(label)
            stream = modem._burst.stream
            if stream is not None and stream.outcome == 'closed' and label.startswith('Burst.'):
                return len(samples) / 12000
            return send(samples, label=label, **about)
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
        s.path, s._share = reads_at(format_at(42, 500)) + s.margin + .5, 0.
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


@pytest.mark.parametrize('noise', [3000., 6000.])
def test_both_ends_of_a_burst_link_report_its_modes_and_the_reader_its_noise(monkeypatch, noise):
    air, a, b, _, bo = pair(2000, air=TimedAir(noise=noise))
    speeds, sn = {a: [], b: []}, []
    for modem in (a, b):
        monkeypatch.setattr(modem._observer, 'modem_speed', speeds[modem].append)
    monkeypatch.setattr(bo, 'modem_sn', sn.append)
    a.burst_connect('K7ABC', 2)
    assert run_until(air, lambda: a.connected and b.connected, 30)
    blob = np.random.default_rng(1).bytes(6000)
    a.transmit(blob)
    assert run_until(air, lambda: bytes(bo.rx) == blob, 120)
    sent, read = ([re.fullmatch(r'(\d)/([SN])/(\d+) (TX|RX) BURST (.+) \| (\d+) B PAYLOAD \| '
                                r'LDPC \d+/\d+( X\d)?', line).groups() for line in speeds[m]]
                  for m in (a, b))
    assert sum(int(size) for *_, size, _ in sent) >= len(blob)
    assert {line[:3] + line[4:] for line in read} <= {line[:3] + line[4:] for line in sent}
    assert {way for *_, way, _, _, _ in sent} == {'TX'} and {line[3] for line in read} == {'RX'}
    widest = [audio for m, _, _, audio in air.keyed if m is a][-1]
    power = np.mean(widest[2400:-2400] ** 2)
    assert abs(np.median(sn) - 10 * np.log10(power / (noise ** 2 * 3000 / 6000))) < 2.5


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


def labels(*modems):
    """What each modem sends from now on, and when."""
    keyed = {modem: [] for modem in modems}
    for modem in modems:
        def emit(samples, *, label, modem=modem, send=modem._emit_samples, **about):
            keyed[modem].append(label)
            return send(samples, label=label, **about)
        modem._emit_samples = emit
    return keyed


@pytest.mark.parametrize('lost', [0, 1, 2])
def test_a_peer_is_told_of_a_hosts_abort_until_it_hears_it(lost):
    path = Path(noise=300)
    air, a, b, ao, bo = pair(1000, path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    keyed = labels(a)
    path.lose = {path.count} if lost else set()
    if lost > 1:
        path.lose.add(path.count + 2)
    a.abort()
    assert a.state == ArdopState.DISC and ao.disconnected
    assert run_until(air, lambda: b.state == ArdopState.DISC, 60)
    run_until(air, lambda: False, 30)
    assert keyed[a] == ['BurstAbort'] * (1 + lost) + ['IDFrame']


@pytest.mark.parametrize('after', [.3, 3., 8.])
def test_an_abort_during_the_peers_transmission_follows_it(after):
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    b.transmit(payload(18000))
    assert run_until(air, lambda: air._busy(b, air.at, air.at + 1)
                     and air.keyed[-1][2] - air.at > 10 * 12000, 60)
    until = air.clock + after
    while air.clock < until:
        air.step()
    assert air._busy(b, air.at, air.at + 1)
    ends = air.keyed[-1][2]
    a.abort()
    assert not air._busy(a, air.at, air.at + 1)
    assert run_until(air, lambda: b.state == ArdopState.DISC, 60)
    assert min(start for m, start, _, _ in air.keyed if m is a and start > ends - 1) >= ends


@pytest.mark.parametrize('how', ['held', 'silent'])
def test_an_abort_that_ends_all_sending_keys_nothing(how):
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    keyed = labels(a)
    if how == 'held':
        a.hold_transmit(True)
    a.abort(silent=how == 'silent')
    assert a.state == ArdopState.DISC and not keyed[a]


def test_an_abort_asked_for_while_a_transmission_ends_is_sent():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    keyed, play = labels(a), a.audio_out

    def aborting(samples):
        a.audio_out = play
        play(samples)
        a.abort()
    a.audio_out = aborting
    a.transmit(payload(300))
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC, 60)
    assert keyed[a][-1] == 'BurstAbort'


def test_recorded_closing_retries_get_the_same_checked_reply(monkeypatch):
    session = 0x67e4
    monkeypatch.setattr(wire, 'session_value', lambda name: session)
    air, a, b, ao, bo = pair(500, air=TimedAir(noise=0))
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(2048), b'')
    a.disconnect()
    while not bo.disconnected:
        assert air.clock < 120
        air.step()
    air.modems.remove(a)
    start, sent = air.clock, []
    b.audio_out = lambda samples: sent.append((b.emitting['packet_kind'], samples))
    params, pcm = read_pcm(pathlib.Path(__file__).parent / 'fixtures/closing_retries.wav')
    assert (params.framerate, params.sampwidth, params.nframes) == (12000, 1, 112800)
    clips = np.split((np.frombuffer(pcm, 'u1').astype(float) - 128) * 128, [20400, 48000, 75600])
    # Seconds since CLOSED, with the original quiet gaps between attempts.
    for at, clip, replies in zip((4.97, 12.55, 26.44, 41.95), clips, (0, 1, 2, 3)):
        air.run(start + at)
        a.audio_out(clip)
        air.run(air.clock + len(clip) / 12000 + .5)
        assert [label for label, _ in sent] == ['BurstEnd'] * replies
    assert all(np.array_equal(x, b._burst._linger.samples.audio) for _, x in sent)
    air.run(start + 70)
    assert [label for label, _ in sent] == ['BurstEnd'] * 3 + ['IDFrame']
    assert bo.status.count('BURST-STREAM CLOSED ACK=0 RX=2048') == 1


@pytest.mark.parametrize('lost', range(7))
def test_a_500_hz_close_with_successive_lost_replies(lost):
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), b'')
    if lost == 6:
        a.set_cwid(True)
    replies, ids, disconnected = [], [], []
    bo.modem_disconnected = lambda: disconnected.append(len(replies))
    for modem, peer in ((a, b), (b, a)):
        def send(samples, modem=modem, peer=peer, play=modem.audio_out):
            label = modem.emitting['packet_kind']
            assert not air._busy(peer, air.at, air.at + len(samples)), label
            if label.endswith(' closed') or label == 'BurstEnd':
                assert modem is b
                replies.append(samples)
                if len(replies) <= lost:
                    samples = np.zeros_like(samples)
            if label.startswith('IDFrame'):
                ids.append(modem)
            play(samples)
        modem.audio_out = send
    a.disconnect()
    air.run(air.clock + 90)
    assert len(replies) == min(lost + 1, 6) and disconnected == [1]
    assert all(np.array_equal(reply, replies[0]) for reply in replies)
    assert bo.status.count('BURST-STREAM CLOSED ACK=0 RX=300') == 1
    if lost == 6:
        assert a.ended == 'disc_timeout'
    else:
        assert ao.status.count('BURST-STREAM CLOSED ACK=300 RX=0') == 1
    assert ids == [a, b]
    assert not b.owes_identification and b._burst._linger is None


def test_only_a_checked_closing_for_the_last_session_gets_a_repeat():
    air, a, b, ao, bo = pair(500)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), b'')
    session = a._burst.stream.session
    close(air, a, a, b)
    keyed = labels(b)[b]
    assert run_until(air, lambda: keyed, 20)
    assert keyed == ['IDFrame']

    def repeat(heading, check, kind=wire.CLOSING):
        body = Control(kind, sent_digest=bytes(4)).pack()
        part = a._burst._word(16, body, check)
        b.receive_audio(a._burst._render([part], heading).audio)
        air.run(air.clock + .5, quiet_ticks=20)

    repeat(session ^ 1, session ^ 1)
    repeat(session, session ^ 1)
    repeat(session, session, wire.POLL)
    assert keyed == ['IDFrame']
    repeat(session, session)
    assert keyed == ['IDFrame', 'BurstEnd'] and not b.owes_identification
    air.run(air.clock + 65, quiet_ticks=2000)
    repeat(session, session)
    assert keyed == ['IDFrame', 'BurstEnd']


@pytest.mark.parametrize('outbound', [True, False])
@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
def test_a_new_call_takes_precedence_over_a_burst_close(outbound, verb):
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.set_listen(True)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), b'')
    close(air, a, a, b)
    while air._busy(a, air.at, air.at + 1):
        air.step()
    assert b._burst.answering_close and b.owes_identification
    keyed = labels(b)[b]
    if outbound:
        getattr(b, verb)('W9SSJ', 1)
    else:
        getattr(a, verb)('K7ABC', 1)
    assert run_until(air, lambda: a.connected and b.connected, 20)
    assert not b._burst.answering_close
    assert 'BurstEnd' not in keyed and 'IDFrame' not in keyed


def test_a_goodbye_that_is_lost_twice_is_repeated():
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    lost = []
    for modem in (a, b):
        def emit(samples, *, label, send=modem._emit_samples, **about):
            if (label.endswith(' closed') or label == 'BurstEnd') and len(lost) < 2:
                lost.append(label)
                return len(samples) / 12000
            return send(samples, label=label, **about)
        modem._emit_samples = emit
    a.disconnect()
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC, 90)
    assert len(lost) == 2
    assert not any('END NOT RECEIVED' in s for r in (ao, bo) for s in r.status)


def test_an_identification_that_falls_due_at_the_end_follows_the_goodbye():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    keyed = labels(a, b)
    send = b._emit_samples

    def closing(samples, *, label, **about):
        if label.endswith(' closing'):
            a._unidentified_since = air.clock - 541
        return send(samples, label=label, **about)
    b._emit_samples = closing
    a.disconnect()
    assert run_until(air, lambda: a.state == b.state == ArdopState.DISC, 60)
    run_until(air, lambda: False, 20)
    end = next(i for i, label in enumerate(keyed[a]) if label.endswith(' closed'))
    assert [label.startswith('IDFrame') for label in keyed[a][:end + 2]] == [False] * (end + 1) + [True]


def test_repeated_goodbyes_do_not_put_off_an_identification_past_ten_minutes():
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    sent, send = [], a._emit_samples

    def unheard(samples, *, label, **about):
        sent.append((label, air.clock))
        if label.endswith(' closed'):
            a._unidentified_since = air.clock - 555
        if label.endswith(' closed') or label == 'BurstEnd':
            return len(samples) / 12000
        return send(samples, label=label, **about)
    a._emit_samples = unheard
    a.disconnect()
    run_until(air, lambda: False, 100)
    last = next(at for label, at in sent if label.endswith(' closed')) - 555
    at = next(at for label, at in sent if label.startswith('IDFrame'))
    assert sum(label == 'BurstEnd' for label, _ in sent) >= 2
    assert 575 < at - last < 598


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('after', [0., .6])
def test_an_abort_after_our_data_waits_for_the_answer(width, after):
    air, a, b, ao, bo = pair(width, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    run_until(air, lambda: False, 2)
    a.transmit(payload(2500))
    until = air.clock + 60
    while air.clock < until and not (ours := [k for k in air.keyed if k[0] is a and k[2] > air.at
                                              and k[2] - k[1] > 18000]):
        air.step()
    end = ours[-1][2]
    while air.at < end + after * 12000:
        air.step()
    spans = {}

    def told():
        spans.update({id(k): k for k in air.keyed})
        return b.state == ArdopState.DISC
    a.abort()
    until = air.clock + 60
    while air.clock < until and not told():
        air.step()
    assert told()
    mine = [k for k in spans.values() if k[0] is a and k[1] >= end]
    theirs = [k for k in spans.values() if k[0] is b]
    assert mine and not any(x[1] < y[2] and y[1] < x[2] for x in mine for y in theirs)


def abort_with_data_out(heard, level=None, times=1):
    """The caller's host aborts as its data ends, heard by the peer or by nobody."""
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    run_until(air, lambda: False, 2)
    play, ends = a.audio_out, []

    def key(samples):
        if heard:
            play(samples)
        ends.append(air.at + len(samples))
    a.audio_out = key
    a.transmit(payload(600))
    assert run_until(air, lambda: ends, 60)
    while air.at < ends[-1]:
        air.step()
    a.audio_out = play
    if level is not None:
        b._burst.stream.level = level
    keyed = labels(a)
    for _ in range(times):
        a.abort()
    assert 'BurstAbort' not in keyed[a]
    start = air.clock
    assert run_until(air, lambda: b.state == ArdopState.DISC, 90)
    took = air.clock - start
    run_until(air, lambda: False, 60)
    return keyed[a].count('BurstAbort'), took


def test_a_second_abort_leaves_one_that_has_not_gone_out():
    assert abort_with_data_out(True, times=2)[0] == 1


@pytest.mark.parametrize('level', [None, -6., -12.])
@pytest.mark.parametrize('times', [1, 2])
def test_an_abort_goes_out_once_no_answer_has_come(level, times):
    count, took = abort_with_data_out(False, level, times)
    assert count == 1 and took < 30


def test_an_abort_still_waiting_is_dropped_for_a_new_call():
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    run_until(air, lambda: False, 2)
    a.audio_out = lambda samples: None
    a.transmit(payload(600))
    assert run_until(air, lambda: a._burst.stream.awaiting(air.clock), 60)
    keyed = labels(a)
    a.abort()
    a._burst._linger.ear.receiver = SimpleNamespace(busy=False, push=lambda audio, at: [])
    a.connect('N0XYZ', 5)
    run_until(air, lambda: False, 60)
    assert any(label.startswith('ConReq') for label in keyed[a]) and 'BurstAbort' not in keyed[a]


@pytest.mark.parametrize('unread,sent', [(1, 1), (3, 0)])
def test_an_abort_outwaits_a_peer_that_cannot_be_read_for_two_minutes(unread, sent):
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    run_until(air, lambda: False, 2)
    a.audio_out = b.audio_out = lambda samples: None
    a.transmit(payload(600))
    link = a._burst
    assert run_until(air, lambda: link.stream.awaiting(air.clock), 60)
    link.stream.level = -12.
    keyed, start = labels(a), air.clock
    a.abort()
    link._linger.ear.receiver = SimpleNamespace(busy=False, push=lambda audio, at: [])
    word = Frame(format_at(18, 1000), 0, 0., 0., 1)
    for n in range(unread):
        run_until(air, lambda: False, 4 if n == 0 else 45)
        link._hear_aborted(('over', word, []))
    assert 'BurstAbort' not in keyed[a]
    run_until(air, lambda: link._linger is None or 'BurstAbort' in keyed[a], 150)
    assert keyed[a].count('BurstAbort') == sent and air.clock - start < 135


def test_a_new_link_at_another_width_forgets_the_one_before():
    air, a, b, ao, bo = pair(2000)
    b._session.burst_wide = a._session.burst_wide = False
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    b.abort()
    assert b._burst._linger is not None
    assert run_until(air, lambda: a.state == ArdopState.DISC and not a.identification_pending, 30)
    bo.status.clear()
    a.set_bandwidth(500, False)
    b.set_bandwidth(500, False)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(bo), 60)
    run_until(air, lambda: False, 1)
    assert b._burst._linger is None and b._burst._channel.width == b._burst.width == 500


@pytest.mark.parametrize('how', ['abort', 'silent', 'hold', 'codec', 'rxo'])
def test_nothing_repeats_an_abort_once_sending_has_been_ended(how):
    path = Path(noise=300)
    air, a, b, ao, bo = pair(1000, path)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    b.transmit(payload(1500))
    path.lose = {path.count}
    a.abort()
    if how == 'abort':
        a.abort()
    elif how == 'silent':
        a.abort(silent=True)
    elif how == 'hold':
        with a.transmit_hold():
            pass
    elif how == 'codec':
        a.set_codec(False)
        a.set_codec(True)
    else:
        a.set_protocolmode('RXO')
        a.set_protocolmode('ARQ')
    keyed = labels(a)
    run_until(air, lambda: False, 60)
    assert 'BurstAbort' not in keyed[a]


def test_a_failed_transmitter_is_not_keyed_to_tell_of_the_abort():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    run_until(air, lambda: False, 2)
    tried, faults = [], []
    ao.modem_fault = faults.append

    def broken(samples):
        tried.append(len(samples))
        raise OSError('no transmitter')
    a.audio_out = broken
    a.transmit(payload(300))
    a._t0 = time.monotonic() - air.clock - 60
    a._running = True
    pump = threading.Thread(target=a._run)
    pump.start()
    until = time.monotonic() + 10
    while time.monotonic() < until and not faults:
        time.sleep(.01)
    time.sleep(.5)
    a._running = False
    pump.join()
    assert len(tried) == 1 and faults and a.state == ArdopState.DISC


def test_an_abort_that_cannot_be_sent_is_not_tried_again():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    b.transmit(payload(1500))
    faults, play = [], a.audio_out
    ao.modem_fault = faults.append

    def broken(samples):
        raise OSError('no transmitter')
    a.audio_out = broken
    a._burst.stream._deadline = None
    a._burst._channel.audible = None
    a.abort()
    a.audio_out = play
    keyed = labels(a)
    run_until(air, lambda: False, 60)
    assert faults and 'BurstAbort' not in keyed[a]


def test_a_lost_host_tells_the_peer_nothing_and_identifies():
    air, a, b, ao, bo = pair(1000)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    run_until(air, lambda: False, 2)
    server, sock = HostServer(a, quiet=True), SimpleNamespace(
        shutdown=lambda how: None, close=lambda: None, setsockopt=lambda *a: None)
    server._cmd_sock = sock
    keyed = labels(a)
    server._host_link_lost(sock)
    run_until(air, lambda: False, 40)
    assert a.state == ArdopState.DISC and keyed[a] == ['IDFrame']


def test_a_wmhi_host_that_leaves_lets_the_goodbye_finish():
    path = Path(noise=300)
    air, a, b, ao, bo = pair(1000, path)
    server = HostServer(a, quiet=True)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    server._mycall, server._pairs = 'W9SSJ', SimpleNamespace(take_back=lambda: None)
    link = ArdopLink(server)
    link.start(SimpleNamespace(modem_disconnected=lambda: None))
    b.transmit(payload(1500))
    path.lose = {path.count}
    keyed = labels(a)
    link.abort()
    link.stop()
    server.take_back()
    began = air.clock
    assert run_until(air, lambda: b.state == ArdopState.DISC, 90)
    assert air.clock - began < 60
    run_until(air, lambda: False, 90)
    assert 'BurstAbort' in keyed[a] and keyed[a].count('IDFrame') == 1 and keyed[a][-1] == 'IDFrame'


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
def test_only_tones_use_a_limit_above_23_seconds(width):
    longest = 42.
    a, b = (stream(caller, width, 12., payload(30000), longest=longest) for caller in (True, False))
    now, longer, tone = 0., 0, 0
    for turn in range(16):
        for one, other in ((a, b), (b, a)):
            one._tones_left = int(turn % 4 == 3)
            if keyed := key(one, now):
                frames, seconds = keyed
                tone += (toned := frames[-1][0].fmt.tone)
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


@pytest.mark.parametrize('waiting', [False, True])
def test_a_peer_that_polled_with_nothing_to_send_is_not_waited_for_as_if_it_were_sending(waiting):
    a, b, now = stream(True, 1000, 10., payload(200)), stream(False, 1000, 10.), 0.
    for one, other in ((a, b), (b, a), (b, a)):
        while (keyed := key(one, now)) is None:
            now += .5
        now += keyed[1] + .3
        hear(other, keyed[0], now)
    assert a._peer_idle
    a.finished = True
    if waiting:
        a.peer_waiting, a._peer_idle = True, False
    answered = now + key(a, now)[1]
    quiet = next(t for t in np.arange(0., 60., .5) if a.next(answered + t) is not None)
    # A poll of its own, up to 3.2 s away and in the slowest format, must fit in the silence.
    slowest = max(f.seconds(1) for f in a.controls)
    assert quiet > 20 if waiting else 3.2 + slowest < quiet < 18


def closing(width=1000):
    """A caller that has sent its goodbye, and its peer."""
    a, b = stream(True, width, 10., payload(200)), stream(False, width, 10.)
    now = 0.
    for one, other in ((a, b), (b, a)):
        frames, seconds = key(one, now)
        now += seconds + .3
        hear(other, frames, now)
    a.finished = True
    frames, seconds = key(a, now)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.CLOSING
    return a, b, now + seconds


def test_a_heading_without_a_word_does_not_divert_a_goodbye():
    a, b, now = closing()
    ghost = Frame(format_at(4, 1000), 1 << 5, 0., 0., 2, snr=-10.)
    for _ in range(2):
        hear(a, [(ghost, [Word(i, None, np.zeros(ghost.fmt.n)) for i in range(2)])], now + 3)
        assert not a._owe and a.holder and a._closing
        while (keyed := key(a, now)) is None:
            now += .1
        frames, seconds = keyed
        assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.CLOSING
        now += seconds
    hear(b, frames, now + .3)
    answer, seconds = key(b, now + .4)
    hear(a, answer, now + seconds + .5)
    assert a.outcome == b.outcome == 'closed' and a.matched and b.matched


def test_an_unread_answer_on_a_busy_channel_does_not_hold_back_a_goodbye():
    a, _, now = closing()
    fmt = format_at(16, 1000)
    frame = Frame(fmt, 16, 0., 0., 1, snr=-5.)
    hear(a, [(frame, [Word(0, None, np.zeros(fmt.n))])], now + 1)
    end = now + 20
    while now < end and a.next(now, quiet=0.) is None:
        now += .1
    assert now < end and a._closing == 2


def test_data_heard_after_our_goodbye_is_answered():
    a, b, now = closing()
    b.out += payload(400, 3)
    b.holder = True
    frames, seconds = key(b, now)
    hear(a, frames, now + seconds)
    answer, _ = key(a, now + seconds + .1)
    assert Control.unpack(answer[0][1][0].body[:18]).kind == wire.ANSWERING and a.got


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
@pytest.mark.parametrize('told', [-20., -9., -3., 4., 15.])
def test_data_is_always_offered_again_after_unanswered_transmissions(width, told):
    s, now = stream(True, width, told, payload(9000)), 0.
    s._tones.clear()
    last = None
    for _ in range(40):
        while (keyed := key(s, now)) is None:
            now += .5
        frames, seconds = keyed
        now += seconds
        if not frames[-1][0].fmt.control:
            last = frames[-1]
    assert s.outcome is None
    frame, words = last
    assert not frame.fmt.tone and frame.fmt.id < 25 or frame.fmt.id == 42 and width == 500
    assert reads_at(frame.fmt) <= 0 and (len(words) == 1 or reads_at(frame.fmt) + 3 <= told)


@pytest.mark.parametrize('lost', [False, True])
def test_the_station_daemon_tells_the_peer_of_an_abort(daemon, lost):
    ours, peer = daemon.ours, daemon.peer
    daemon.start(1000)
    ours.set_listen(True)
    peer.burst_connect('W9SSJ', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    daemon.run_until(lambda: False, 1)
    keyed = labels(ours.core)
    if lost:
        hear = peer.receive_audio

        def deaf(samples):
            if keyed[ours.core] != ['BurstAbort']:
                hear(samples)
        peer.receive_audio = deaf
    ours.abort()
    assert ours.state == ArdopState.DISC
    assert daemon.run_until(lambda: peer.state == ArdopState.DISC, 60)
    assert len(keyed[ours.core]) == 1 + lost and not daemon.faults


@pytest.mark.parametrize('since', [None, 'retune', 'contact'])
def test_an_abort_still_waiting_is_dropped_once_the_station_moves_on(daemon, since):
    ours, peer = daemon.ours, daemon.peer
    daemon.start(1000)
    assert ours.contact.admit()
    peer.set_listen(True)
    ours.core.burst_connect('K7ABC', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    daemon.run_until(lambda: False, 2)
    peer.receive_audio = lambda samples: None
    ours.transmit(payload(600))
    link = ours.core._burst
    assert daemon.run_until(lambda: link.stream.awaiting(ours.clock()), 20)
    keyed = labels(ours.core)[ours.core]
    ours.abort()
    assert daemon.run_until(lambda: ours.contact.token is None, 1) and 'BurstAbort' not in keyed
    arbiter = ours.contact.arbiter
    if since == 'retune':
        with arbiter.try_hold() as held:
            assert held
        ours._sync_channel()
    elif since == 'contact':
        token = arbiter.claim_contact('vara')
        assert token is not None
        ours._sync_channel()
        daemon.run_until(lambda: False, 1)
        arbiter.release_contact('vara', token)
    daemon.run_until(ours._sync_channel, 40)
    assert ('BurstAbort' in keyed) is (since is None)
    assert ('IDFrame' in keyed) is (since != 'retune')


def test_an_owed_id_does_not_keep_another_protocol_from_sending(daemon):
    ours, arbiter = daemon.ours, daemon.ours.contact.arbiter
    arbiter.active_protocols = lambda: ('ardop',) if ours.active else ()
    daemon.start(1000)
    assert ours.contact.admit()
    daemon.peer.set_listen(True)
    ours.core.burst_connect('K7ABC', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    daemon.run_until(lambda: False, 2)
    daemon.peer.receive_audio = lambda samples: None
    ours.transmit(payload(600))
    assert daemon.run_until(lambda: ours.core._burst.stream.awaiting(ours.clock()), 20)
    keyed = labels(ours.core)[ours.core]
    ours.abort()
    assert daemon.run_until(lambda: ours.contact.token is None, 1)
    token = arbiter.claim_contact('vara')

    def vara_may_send():
        ours._sync_channel()
        arbiter._check_active_protocols(SimpleNamespace(protocol='vara'))
    daemon.run_until(vara_may_send, 40)
    assert not keyed
    arbiter.release_contact('vara', token)
    daemon.run_until(ours._sync_channel, 30)
    assert keyed == ['IDFrame'] and ours.contact.token is None


@pytest.mark.parametrize('sent', ['ping answer', 'refused ID'])
def test_what_went_out_before_a_retune_is_not_identified_after_it(daemon, sent):
    ours, arbiter = daemon.ours, daemon.ours.contact.arbiter
    daemon.start(1000)
    assert ours.contact.admit()
    if sent == 'ping answer':
        ours.core._send_probe(PINGACK, bytes(3))
    else:
        ours.core.send(0xff, b'', 1)
        ours.abort()
        play = ours.core.audio_out

        def refuse(samples):
            raise TransmitRefused('busy')
        ours.core.audio_out = refuse
        daemon.run_until(lambda: False, 7)
        assert ours.core.identification_pending
        ours.core.audio_out = play
    ours._refresh()
    assert ours.contact.token is None
    with arbiter.try_hold() as held:
        assert held
    ours._sync_channel()
    keyed = labels(ours.core)[ours.core]
    ours.abort()
    daemon.run_until(ours._sync_channel, 20)
    assert not keyed


@pytest.mark.parametrize('wait', [3., 4.])
def test_an_owed_id_does_not_go_over_a_new_burst_caller(wait):
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    run_until(air, lambda: False, 3)
    a.set_listen(True)
    a.abort(silent=True)
    b.abort(silent=True)
    ao.status.clear()
    bo.status.clear()
    run_until(air, lambda: False, wait)
    keyed = labels(a)[a]
    b.burst_connect('W9SSJ', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    assert keyed[0] == 'BurstAck' and 'IDFrame' not in keyed


def test_a_host_that_leaves_while_a_caller_is_answered_leaves_no_link():
    air, a, b, ao, bo = pair(1000, air=TimedAir())
    server = HostServer(b, quiet=True)
    server._mycall, server._pairs = 'K7ABC', SimpleNamespace(take_back=lambda: None)
    link = ArdopLink(server)
    link.start(SimpleNamespace(modem_target=lambda call: None, modem_disconnected=lambda: None,
                               modem_pending=lambda cancel: None))
    link.set_mycall(['K7ABC'])
    link.set_listen(True)
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: b._burst.phase == 'agreed', 60)
    link.stop()
    server.take_back()
    keyed = labels(b)[b]
    run_until(air, lambda: False, 30)
    assert b.state == ArdopState.DISC and b._burst.phase == 'legacy'
    assert set(keyed) <= {'IDFrame'}


def test_a_boundary_that_moves_leaves_a_live_link_and_its_abort_alone(daemon):
    ours, peer = daemon.ours, daemon.peer
    daemon.start(1000)
    assert ours.contact.admit()
    peer.set_listen(True)
    ours.core.burst_connect('K7ABC', 5)
    assert daemon.run_until(lambda: on_burst(daemon.so) and on_burst(daemon.po), 40)
    daemon.run_until(lambda: False, 2)
    for text in (payload(300, 1), payload(300, 2)):
        ours.contact.arbiter._retire_receive()
        ours._sync_channel()
        got = len(daemon.po.rx)
        ours.transmit(text)
        assert daemon.run_until(lambda: len(daemon.po.rx) == got + 300, 60)
    keyed = labels(ours.core)[ours.core]
    ours.contact.arbiter._retire_receive()
    ours._sync_channel()
    ours.abort()
    assert daemon.run_until(lambda: peer.state == ArdopState.DISC, 40)
    assert 'BurstAbort' in keyed


def on_tones(width=2400, **kw):
    """A sender whose two carrier transmissions and their polls went unanswered."""
    a = stream(width=width, snr=12., outbound=payload(2000), **{'longest': 30., **kw})
    a.started = True
    a._tones_proven.add(39)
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
        assert (format_at(42, a.width) not in a._tones) == (crossed == 2)
        if crossed == 1:
            a._tones_left = 1
            a._unanswered = True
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
    assert longest < 30 or format_at(42, width) in a._tones


def noise_frame(width=2400, fid=38):
    fmt = format_at(fid, width)
    return Frame(fmt, fid, 0., 0., 1, snr=-3.), [Word(0, None, np.zeros(fmt.n))]


@pytest.mark.parametrize('width', [2000, 2400])
def test_format_42_is_dropped_at_its_first_unanswered_transmission(width):
    a, sent, now = on_tones(width)
    assert [f.tone for f in sent] == [False, False, True]
    assert a._asked() == 6 and a.next(now) is None and sent[-1].id == 42
    parts = a.next(now + 60)
    assert sent[-1] not in a._tones and [p[0].control for p in parts] == [True]
    assert a._tone_for(24.).tone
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
        a._unanswered = True
        # One word of 42 earns the faster tones behind a carrier heading a trial.
        assert a.next(now)[0][0].id == 35
        a.keyed(now)
    a.next(now + 60)
    assert format_at(42, a.width) in a._tones


@pytest.mark.parametrize('width,longest,snr', [(2400, KEYING_S, 12.), (1000, 60., 12.),
                                               (500, 60., 12.), (2400, 60., 1.)])
def test_format_42_waits_for_a_transmitter_and_a_path_that_carry_it(width, longest, snr):
    a = stream(width=width, snr=snr, outbound=payload(2000), longest=longest)
    a._flight_fmt = format_at(4, width)
    for _ in range(6):
        a._flight = [None]
        a._learn(0.)
        chosen = a._choose(2000, longest)
        assert not chosen.tone or chosen.id != 42
        assert chosen.tone == (a._asked() == 6)


@pytest.mark.parametrize('width,room,snr,proven,fid', [
    (500, 25., 5., (), 37), (500, 24., 8., (), 33), (500, 24., 12., (), 34),
    (1000, 24., 11., (), 35), (1000, 24., 18., (), 36), (2000, 24., 12., (39,), 35),
    (2000, 30., -2., (), 39), (2400, 30., 20., (), 39),
    (2000, 30., 1., (39,), 40), (1000, 30., 8., (39,), 41), (2000, 30., 5., (39,), 42),
    (2400, 30., 20., (39,), 42), (2000, 30., 12., (39, 35), 35), (2400, 30., 20., (39, 35), 36)])
def test_tone_word_fits_the_report_and_the_time_left(width, room, snr, proven, fid):
    a = stream(width=width, snr=snr, longest=30., outbound=payload(3000))
    a._tones_left = 1
    a._tones_proven.update(proven)
    fmt, value, words = a._data(room)
    assert fmt.id == fid and fmt.tone and fmt.seconds(len(words)) <= room
    raw, = words
    word = wire.unpack_data(fmt, raw)
    assert word.payload == a.out[:fmt.payload]
    if fmt.long_word:
        assert word.count == 1 and word.step == 6
    else:
        assert value & 31 == fid & 31 and (value >> 5 & 63) == 0 and (value >> 13 & 7) == 6


def test_tones_fit_the_transmit_passband_at_each_attempt():
    limit = 2560
    a = stream(width=2000, snr=20., longest=30., outbound=payload(3000),
               permits=lambda hz: hz <= limit)
    a._tones_proven.add(39)
    for limit, fid in [(2560, 42), (2480, 41), (2420, 36)]:
        assert a._tone_for(30.).id == fid
    limit = 2400
    assert a._tone_for(30.) is None


@pytest.mark.parametrize('report, expected', [(12., 35), (5., 33), (-14., 24)])
def test_the_report_of_a_lost_carrier_sets_the_tone_rate(report, expected):
    a = stream(width=2000, snr=25., outbound=payload(3000))
    a._spread = True
    assert not a._data(24.)[0].tone
    told(a, 0, report, measured=False)
    assert sending(a)[0] == expected


def test_a_reply_ends_the_silence_that_leads_to_tones():
    a = stream(width=2000, snr=12., longest=30., outbound=payload(30000))
    a.started = True
    now = 0.
    for silent in (True, False, True, True):
        frames, seconds = key(a, now)
        assert not frames[-1][0].fmt.tone
        now += seconds
        if silent:
            for _ in range(2):
                now += 30.
                polls, seconds = key(a, now)
                assert polls[-1][0].fmt.control
                now += seconds
            now += 30.
        else:
            told(a, 0, 12.)
    assert key(a, now)[0][-1][0].fmt.id == 39
    told(a, 1, 12.)
    assert not a._data(30.)[0].tone


def test_replies_to_polls_alone_cannot_refresh_the_opening_level():
    a = stream(width=2000, snr=20., outbound=payload(3000))
    b = stream(False, width=2000, snr=20.)
    a.started = b.started = True
    for now in (0., 60., 120.):
        frames, _ = key(a, now)
        assert not frames[-1][0].fmt.tone
        polls, _ = key(a, now + 40.)
        assert polls[-1][0].fmt.control
        hear(b, polls, now + 42.)
        hear(a, key(b, now + 43.)[0], now + 45.)


def test_tone_runs_grow_only_after_a_failed_carrier_probe():
    a = stream(width=2000, snr=12., outbound=payload(50000), fading=True)
    for length in (6, 12, 24, 24):
        assert not a._data(24.)[0].tone
        told(a, 0, 12.)
        for _ in range(length):
            assert a._data(24.)[0].tone
            a._take(Control(wire.ANSWERING, a.counter, 1, a.position + a.carried,
                            snr=12., measured=True), False)
    assert not a._data(24.)[0].tone


def test_a_silent_carrier_probe_returns_to_the_longer_tone_run():
    a = stream(width=2000, snr=12., outbound=payload(3000))
    a.started = a._spread = True
    a._tones_left = 1
    assert sending(a) == (35, 1)
    told(a, 1, 12.)
    assert not key(a, 0.)[0][-1][0].fmt.tone
    for now in (40., 80.):
        assert key(a, now)[0][-1][0].fmt.control
    assert key(a, 120.)[0][-1][0].fmt.tone and a._tones_left == 12


def test_no_report_or_opening_estimate_keeps_the_sender_on_carriers():
    a = stream(width=2000, snr=None, outbound=payload(3000))
    for _ in range(3):
        assert not a._data(24.)[0].tone
        told(a, 0, None, measured=False)


def test_a_weak_tone_report_ends_the_run():
    a = stream(width=500, snr=12., outbound=payload(3000))
    a._spread = True
    sending(a)
    told(a, 0, 12.)
    assert sending(a) == (34, 1)
    told(a, 1, 1.)
    assert sending(a) == (34, 1)
    told(a, 1, -14.)
    assert not a._data(24.)[0].tone


@pytest.mark.parametrize('spread, db, fast', [
    (0., -14., False), (.1, 12., False), (.5, 12., False), (1., 12., False),
    (4., 12., True), (6., 12., True), (6., -10., False)])
def test_fading_needs_rapid_changes_above_the_noise(spread, db, fast):
    from hfmodem.besra.burst.acquire import Heading
    from hfmodem.besra.burst.receiver import _Reader
    from .test_burst_frames import a_frame

    rng = np.random.default_rng(2)
    fmt = format_at(6, 500)
    _, samples = a_frame(6, 500, 2, 0x1234, rng)
    noise = np.std(samples) * np.sqrt(3 * 10 ** (-db / 10))
    if spread:
        samples = fast_fading(samples, spread, rng)
    reader = _Reader(Heading(0., 0., fmt, 6 | 1 << 5, 10.), 0x1234, False)
    reader.step(samples + rng.normal(0, noise, len(samples)), 0)
    assert reader.frame.fading == fast


def test_fading_in_the_opening_counts_towards_the_first_retry():
    a = stream(width=2000, snr=12., outbound=payload(3000), fading=True)
    assert not a._data(24.)[0].tone
    told(a, 0, 12.)
    assert a._data(24.)[0].tone


def test_a_fast_fade_heard_here_allows_tones_after_one_loss():
    a = stream(width=2000, snr=12., outbound=payload(3000))
    sending(a)
    fmt = format_at(23, 2000)
    answer = wire.Control(wire.ANSWERING, a.counter, snr=-14.).pack()
    frame = Frame(fmt, 0, 0., 0., 1, path_snr=-15., fading=True)
    hear(a, [(frame, [Word(0, wire.pack_control(answer, a.session), np.zeros(fmt.n))])], 1.)
    assert a.level is None and a._data(24.)[0].tone


@pytest.mark.parametrize('level', [-10., -14.])
@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_weak_reports_keep_data_on_carriers_even_after_a_strong_opening(width, level):
    a = stream(width=width, snr=20., longest=30., outbound=payload(3000))
    for _ in range(5):
        assert not a._data(30.)[0].tone
        told(a, 0, level, measured=False)


def test_a_small_transfer_prefers_a_shorter_tone_word_even_when_42_fits():
    a = stream(width=2000, snr=5., longest=30., outbound=payload(300))
    a._tones_left = 1
    a._tones_proven.update((39, 33))
    assert a._data(30.)[0].id == 33


@pytest.mark.parametrize('room,snr', [(16., 20.), (24., -8.)])
def test_no_tone_word_fits(room, snr):
    a = stream(width=500, snr=snr, longest=room, outbound=payload(3000))
    for _ in range(4):
        fmt, _, words = a._data(room)
        assert not fmt.tone and a._asked() < 5
        a._learn(0.)


@pytest.mark.parametrize('width,longest', [(500, 24.), (1000, 30.), (2000, 24.)])
def test_silence_does_not_disqualify_the_older_tones(width, longest):
    a, sent, now = on_tones(width, longest=longest)
    tone = sent[-1]
    assert tone.tone and tone.id < 42
    a.next(now + 60.)
    assert tone in a._tones and a._tone_for(longest) == tone


def test_only_a_confirmed_42_proves_the_peer_can_read_it():
    a = stream(width=2000, snr=12., longest=30., outbound=payload(3000))
    a.started = True
    a._tones_left = 1
    a._tones_proven.add(39)
    assert a.next(0.)[-1][0].id == 42
    a.keyed(30.)
    a.next(100.)
    assert format_at(42, 2000) not in a._tones
    assert a._tone_for(30.).id == 41 and a._tone_for(24.).id == 35


@pytest.mark.parametrize('width,level', [(500, 2.), (1000, 3.), (2000, 4.5), (2400, 4.5)])
def test_a_missed_tone_word_limits_the_report_to_its_own_bandwidth(width, level):
    b = stream(False, width)
    fmt = format_at(36, width)
    frame = Frame(fmt, 4 | 1 << 11, 0., 0., 1, path_snr=12.)
    hear(b, [(frame, [Word(0, None, np.zeros(fmt.n))])], 1.)
    assert b.level == pytest.approx(level) and not b._measured


def test_narrow_carrier_and_tone_reports_use_different_noise_bandwidths():
    a = stream(width=500, snr=8., outbound=payload(3000), fading=True)
    a._tones_left = 2
    assert sending(a) == (33, 1)
    told(a, 1, 5.)
    assert sending(a) == (34, 1)


def fading_transfer(width, spread, tones):
    """Time a data transfer with clean polls and answers on the return path."""
    data = payload(900)
    a = stream(width=width, snr=12., outbound=data, longest=24., fading=spread > 1)
    b = stream(False, width, 12., longest=24.)
    a.started = b.started = True
    if not tones:
        a._tones.clear()
    rng = np.random.default_rng(2)
    now, sent = 0., []
    while a.out and now < 500.:
        frames, seconds = key(a, now) or ([], .5)
        now += seconds + .5
        if not frames:
            continue
        assert seconds <= 24.
        frame, words = frames[-1]
        fmt = frame.fmt
        if not fmt.control:
            samples = render(fmt, a.session, frame.value, [wire.word_bits(w.body) for w in words],
                             shape=True)
            if spread:
                samples = fast_fading(samples, spread, rng)
            sound = np.pad(samples, (3000, 7200))
            sound += rng.normal(0, .35, len(sound))
            events = read_frames(BurstReceiver(width, a.session), sound, 24000)
            frames = [(f, f.words) for what, f, _ in events if what == 'end']
            sent.append((fmt, any(f.good for f, _ in frames)))
            if not frames:
                continue
        hear(b, frames, now)
        if answer := key(b, now):
            now += answer[1] + .5
            hear(a, answer[0], now)
    assert not a.out and bytes(b.got) == data
    return now, sent


@pytest.mark.parametrize('width', [500, 2000])
def test_short_tones_finish_sooner_in_fast_fading(width):
    before, carriers = fading_transfer(width, 5., False)
    after, sent = fading_transfer(width, 5., True)
    assert not any(f.tone for f, _ in carriers)
    assert any(33 <= f.id <= 36 and read for f, read in sent)
    assert after < before


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('spread', [0., .1])
def test_steady_and_slowly_fading_transfers_stay_on_carriers(width, spread):
    _, sent = fading_transfer(width, spread, True)
    assert all(not f.tone for f, _ in sent)


@pytest.mark.parametrize('whole', [True, False])
def test_two_silent_carrier_turns_reach_tones_even_after_a_whole_transmission(whole):
    a = stream(width=2000, snr=20., outbound=payload(30000), longest=33.)
    if whole:
        _, count = sending(a)
        told(a, (1 << count) - 1, 20.)
    sent = []
    for _ in range(3):
        fmt, _, words = a._data(33.)
        sent.append((fmt, fmt.seconds(len(words))))
        a._unanswered = True
        a._learn(0.)
    first, probe, tone = sent
    assert [f.tone for f, _ in sent] == [False, False, True]
    assert (first[1] > 6.) == whole
    assert probe[1] <= 6. < tone[1]
    assert reads_at(probe[0]) < reads_at(first[0])


def formats_sent(snr, *reports):
    """The format of each whole transmission at 1000 Hz, given what the peer then reports."""
    a = stream(width=1000, snr=snr, outbound=payload(9000))
    sent = []
    for report in reports:
        fmt, _, words = a._data(KEYING_S)
        sent.append(fmt.id)
        a._take(wire.Control(wire.ANSWERING, a.counter, (1 << len(words)) - 1, a.sent,
                             snr=report, measured=True), True)
    return sent


def test_one_whole_transmission_on_a_weak_steady_path_buys_a_faster_format():
    assert formats_sent(1., 1., 1., 1.) == [14, 1, 1]


def test_one_lower_report_on_a_weak_path_keeps_a_format_that_works():
    assert formats_sent(1., -1., 1.) == [14, 14]


def test_a_lost_word_does_not_rule_out_tones_that_have_worked():
    for proven, tries in ((True, 5), (False, 1)):
        a = stream(width=2400, snr=23., outbound=payload(30000), longest=33.)
        a._tones = {f: need for f, need in a._tones.items() if f.id == 39}
        a._told, a._unanswered = -4., True
        if proven:
            a._tones_proven.add(39)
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


def told(sender, arrived, snr, measured=True):
    """The answer to the last transmission: which of its parts arrived, and at what level."""
    sender._deadline = None
    sender._take(wire.Control(wire.ANSWERING, sender.counter & 0xffff, arrived,
                              sender.sent if arrived == (1 << len(sender._flight)) - 1 else sender.base,
                              snr=snr, measured=measured), False)


def sending(sender):
    fmt, _, raw = sender._data(KEYING_S)
    return fmt.id, len(raw)


@pytest.mark.parametrize('snr, first, arrived', [(-2., (14, 5), 0b11), (3., (1, 11), 0b111111)])
def test_a_partial_loss_does_not_slow_the_sender_below_what_it_got_through(snr, first, arrived):
    a = stream(True, 2000, snr, payload(30000))
    fid, count = sending(a)
    assert fid == first[0] and count < first[1]
    told(a, (1 << count) - 1, snr)
    assert sending(a) == first
    fmt = format_at(first[0], 2000)
    got = arrived.bit_count() * fmt.payload / fmt.seconds(first[1])
    for _ in range(4):
        told(a, arrived, snr - 6)
        fid, count = sending(a)
        assert count * format_at(fid, 2000).payload / format_at(fid, 2000).seconds(count) >= got
        first = fid, count
        arrived = 1
        got = format_at(fid, 2000).payload / format_at(fid, 2000).seconds(count)


def test_a_path_that_is_gone_still_ends_in_the_most_robust_format():
    a = stream(True, 2000, 3., payload(30000))
    sending(a)
    for _ in range(3):
        told(a, 0, -14., measured=False)
        last = sending(a)
    assert last == (24, 1)


@pytest.mark.parametrize('report', [9., None])
def test_a_format_that_never_got_through_is_not_sent_twice(report):
    a = stream(True, 2000, 9.5, payload(30000))
    fid, count = sending(a)
    told(a, 0, report, measured=False)
    slower, count = sending(a)
    fmt = format_at(slower, 2000)
    assert reads_at(fmt) < reads_at(format_at(fid, 2000))
    assert fmt.seconds(count) <= 6.

    b = stream(True, 2000, 9.5, payload(30000))
    fid, count = sending(b)
    told(b, (1 << count) - 1, 9.5)
    b.margin = 3.
    assert sending(b)[0] == fid
    told(b, 0, report, measured=False)
    slower, count = sending(b)
    fmt = format_at(slower, 2000)
    assert reads_at(fmt) < reads_at(format_at(fid, 2000))
    assert fmt.seconds(count) <= 6.


def test_new_formats_carry_data_before_the_first_long_transmission():
    a = stream(width=2400, snr=30., outbound=payload(60000))
    fid, n = sending(a)
    assert fid == 13 and 4. <= format_at(fid, 2400).seconds(n) <= 6.
    assert a.carried == n * format_at(fid, 2400).payload
    told(a, (1 << n) - 1, 30.)
    assert sending(a) == (13, 53)
    told(a, 0, 30.)
    lower, count = sending(a)
    assert lower == 12 and format_at(lower, 2400).seconds(count) <= 6.


@pytest.mark.parametrize('size,first', [(1000, (11, 2)), (9000, (13, 14))])
def test_a_short_message_finishes_in_the_first_turn(size, first):
    a = stream(width=2400, snr=30., outbound=payload(size))
    assert sending(a) == first
    assert a.carried == size


@pytest.mark.parametrize('rise,waits', [(0., (2, 4)), (3., (2, 4)), (4., (1, 1))])
def test_empty_turns_hold_back_faster_formats_until_the_path_recovers(rise, waits):
    a = stream(width=2400, snr=19., outbound=payload(200000))
    assert sending(a) == (8, 9)
    for wait in waits:
        told(a, 0, 19., measured=False)
        for turn in range(wait):
            fid, count = sending(a)
            assert fid == 7
            assert (format_at(fid, 2400).seconds(count) <= 6.) == (turn == 0)
            told(a, (1 << count) - 1, 19. + rise)
        assert sending(a) == (8, 9)


def test_recovery_climbs_in_order_despite_a_strong_report():
    a = stream(width=2400, snr=21., outbound=payload(100000))
    assert sending(a)[0] == 9
    told(a, 0, 21.)
    assert sending(a)[0] == 8
    told(a, 0, 21.)
    for expected in (7, 8, 9):
        fid, count = sending(a)
        assert fid == expected
        assert format_at(fid, 2400).seconds(count) <= 6.
        told(a, (1 << count) - 1, 30.)


def test_the_robust_fallback_observes_a_loss_at_500_hz():
    a = stream(width=500, snr=-15., outbound=payload(1000))
    assert sending(a) == (42, 1)
    told(a, 0, -15.)
    assert sending(a) == (24, 1)


def test_a_short_tail_keeps_the_signal_allowance_for_a_new_format():
    a = stream(width=2400, snr=20., outbound=payload(9000))
    assert sending(a) == (8, 9)
    told(a, (1 << 9) - 1, 20.)
    assert sending(a) == (8, 12)


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_a_deep_fade_ends_with_two_measured_deliveries(width):
    a = stream(width=width, snr=26., outbound=payload(30000))
    for _ in range(4):
        sending(a)
        told(a, 0, -17., measured=False)
    assert sending(a) == (24, 1)
    told(a, 1, 24.)
    fid, count = sending(a)
    assert reads_at(format_at(fid, width)) > 0
    told(a, (1 << count) - 1, 27.)
    assert a.path == pytest.approx(27.)
    assert sending(a)[0] == stream(width=width, snr=27.)._choose(20000, KEYING_S).id


@pytest.mark.parametrize('measured,level', [(False, 25.), (True, -13.), (False, None)])
def test_a_slow_delivery_needs_a_good_measurement_to_end_the_fade(measured, level):
    a = stream(width=2000, snr=26., outbound=payload(30000))
    for _ in range(4):
        sending(a)
        told(a, 0, -17., measured=False)
    assert sending(a) == (24, 1)
    told(a, 1, level, measured)
    assert sending(a)[0] == 24


@pytest.mark.parametrize('poll_heard', [False, True])
def test_an_unheard_500_hz_word_is_recut_after_the_first_attempt(poll_heard):
    text = payload(192, 628)
    a, b = stream(True, 500, -6., text), stream(False, 500, -6.)
    a.started = b.started = True
    frames, now = key(a, 0.)
    long = frames[0][0].fmt
    assert long.id == 42
    for _ in range(2):
        now = a.answer_by(now)
        frames, seconds = key(a, now)
        assert frames[0][0].fmt.control
        now += seconds
        if poll_heard:
            frames[0][0].path_snr = -6.
            hear(b, frames, now)
            reply, seconds = key(b, now)
            now += seconds
            hear(a, reply, now)
            break
    for _ in range(3):
        now = a.answer_by(now)
        frames, seconds = key(a, now)
        frame, _ = frames[0]
        assert frame.fmt.id == 24 and seconds < long.seconds(1)
        assert reads_at(frame.fmt) < reads_at(long)
        now += seconds
        frame.path_snr = -6.
        hear(b, frames, now)
        reply, seconds = key(b, now)
        now += seconds
        hear(a, reply, now)
    assert not a.out and bytes(b.got) == text


def test_the_sender_climbs_back_after_one_clean_transmission():
    a = stream(True, 2000, 3., payload(30000))
    for _ in range(3):
        sending(a)
        told(a, 0, -14., measured=False)
    assert a.margin > 10 and sending(a) == (24, 1)
    told(a, 1, 5.)
    assert a.margin == 3.
    assert sending(a)[0] != 24


def test_only_the_same_bytes_sent_again_count_as_another_try():
    a = stream(True, 2000, -12., payload(30000))
    assert sending(a) == (24, 1)
    told(a, 0, -12.)
    assert sending(a) == (24, 1) and a.attempt == 2

    b = stream(True, 2000, 3., payload(30000))
    _, count = sending(b)
    told(b, 1, 3.)
    b._outbound = b._outbound[:b.sent - b.base]     # nothing new to send with the rest
    assert sending(b)[1] < count
    assert b.repeated and b.attempt == 1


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
    first = recorded_burst('offair_burst_1223_weak_word.flac')
    again = recorded_burst('offair_burst_1223_weak_repeat.flac')
    got = []
    s = Stream(first[0].width, first[0].session, bytearray(), caller=False, snr=10.,
               deliver=got.append, confirm=None)
    for copy, (receiver, audio) in enumerate((first, again)):
        events = read_frames(receiver, audio, step=1200)
        assert [what for what, _, _ in events] == ['begin', 'words', 'end', 'over']
        _, frame, words = events[1]
        assert frame.fmt.id == 4 and [w.body for w in words] == [None]
        hear(s, [(frame, words)], copy * 12.)
        assert len(got) == copy
    assert s.in_order == len(got[0]) == 192
    assert hashlib.sha256(got[0]).hexdigest() == (
        'ac1714f8f13fcf7dc677d95ea9965cf4e722a22aa6097dab24b9b9ccebdb2c27')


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


def test_the_first_control_step_follows_the_level_heard():
    levels = (-6., 5., 20., None)
    assert [stream(width=2000, snr=s).next(0.)[0][1] for s in levels] == [23, 18, 16, 16]


@pytest.mark.parametrize('level,answer,delay', [(20., 16, 4.), (-12., 23, 6.4)])
@pytest.mark.parametrize('already_heard', [False, True])
def test_a_missing_answer_leaves_time_for_vox(level, answer, delay, already_heard):
    caller = stream(width=2000, snr=level)
    if already_heard:
        caller.allow_vox()
    _, end = key(caller, 0.)
    caller.allow_vox()
    check_first_poll(caller, end, delay + .5 + format_at(answer, 2000).seconds(1))


def test_control_words_go_to_the_sturdiest_step_while_answers_are_missed():
    a = stream(width=2400)
    steps = []
    for a._misses in range(12):
        steps.append(a.controls.index(a._control(wire.POLL)[0]))
    assert steps == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]


def test_the_control_step_a_peer_asks_for():
    a = stream()
    for asked, fid in enumerate((16, 17, 18, 22, 23, 23, 38, 23)):
        a._ask(asked)
        assert a._control(wire.ANSWERING)[1] == fid
        assert a._control(wire.POLL)[1] == (fid if fid != 38 else 16)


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
    receiver, audio = recorded_burst('offair_burst_1223_unread_control.flac')
    s, channel = stream(width=receiver.width, snr=3.), _Channel(receiver.width)
    assert s.next(0.)[0][1] == 23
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


def test_an_empty_map_leaves_time_for_the_peers_retry_and_poll():
    a = stream(width=2000, snr=5., outbound=bytes(40))
    b = stream(False, width=2000, snr=5.)
    frames, end = key(a, 0.)
    for frame, _ in frames:
        frame.path_snr = 5.
    hear(b, frames, end, lambda f, w: not f.fmt.control)
    reply, duration = key(b, end)
    now = end + duration
    hear(a, reply, now)
    assert not b.holder and b.in_order == 0
    # The unread words cap the report at −1.5 dB, allowing a 28 s retry.
    wait = b._wakes_s - (47 - 28)
    assert b.next(now + wait - .1) is None

    now += wait
    retry, duration = key(a, now)
    retry[-1][0].path_snr = 5.
    now += duration
    hear(b, retry, now)
    assert b.in_order == 40
    _, answer = key(b, now)
    assert b.next(now + answer + 40.) is not None


def answered_poll(caller, level, *, width=2000, wide=False, empty=True, delay=0., fading=False):
    us = stream(caller, width, snr=15., wide=True)
    peer = stream(not caller, width, snr=15., outbound=payload(80), wide=wide)
    peer.holder = True
    frames, now = key(peer, 0.)
    frames[-1][0].path_snr = 15.
    hear(us, frames, now, lambda f, w: empty and not f.fmt.control)
    key(us, now)  # The answer is lost.
    now = peer._deadline
    poll, seconds = key(peer, now)
    frame, words = poll[0]
    assert Control.unpack(words[0].body[:18]).kind == wire.POLL
    frame.path_snr, frame.fading = level, fading
    now += seconds
    hear(us, poll, now)
    reply, seconds = key(us, now + delay)
    answer = Control.unpack(reply[0][1][0].body[:18])
    assert answer.kind == wire.ANSWERING
    assert (answer.arrived == 0) == empty
    if np.isfinite(level) and not fading:
        assert answer.snr == round(level)
    return us, now + delay + seconds


def check_first_poll(s, end, wait):
    assert s.next(end + wait - .01) is None
    frames, _ = key(s, end + wait + .01)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.POLL


@pytest.mark.parametrize('width,wide', [
    (500, False), (1000, False), (2000, False), (2000, True), (2400, False), (2400, True)])
@pytest.mark.parametrize('level,keying', [
    (7., 23), (3., 23), (2., 28), (-3., 28), (-4., 28), (-4.1, 47), (-6., 47), (np.nan, 47)])
def test_an_empty_map_allows_one_unheard_keying_and_a_poll(level, keying, width, wide):
    control = format_at(23, width).seconds(1)
    wait = 1.5 + keying + control + 4. + 2.4 + control
    for caller in (True, False):
        s, end = answered_poll(caller, level, width=width, wide=wide)
        check_first_poll(s, end, wait if caller else wait + 2 * (1.5 + control))


@pytest.mark.parametrize('options', [dict(fading=True), dict(delay=3.)])
def test_an_empty_map_with_a_stale_level_keeps_the_full_wait(options):
    s, end = answered_poll(True, 7., **options)
    check_first_poll(s, end, s._wakes_s)


def test_an_unheard_retry_leaves_the_peer_time_to_poll():
    s, end = answered_poll(True, 7.)
    peer = stream(False, 2000, snr=7.)
    peer.holder = True
    poll, duration = key(peer, end + 27.)
    assert Control.unpack(poll[0][1][0].body[:18]).kind == wire.POLL
    for t in (1.5, 1.5 + 21.6, 27., 27. + duration):
        assert s.next(end + t) is None
    now = end + 27. + duration
    hear(s, poll, now)
    reply, _ = key(s, now)
    assert Control.unpack(reply[0][1][0].body[:18]).kind == wire.ANSWERING


@pytest.mark.parametrize('wide', [False, True])
@pytest.mark.parametrize('level,wait', [(7., 25.5), (2., 25.5), (-3., 30.5), (-6., 30.5)])
def test_a_poll_after_decoded_words_keeps_the_ordinary_wait(wide, level, wait):
    for caller in (True, False):
        s, end = answered_poll(caller, level, wide=wide, empty=False)
        check_first_poll(s, end, wait + s._later_s)


def test_activity_holds_an_ordinary_poll_only_while_the_channel_is_in_use():
    s, end = answered_poll(True, 7., empty=False)
    assert s.next(end + 20., in_use=True) is None
    assert s.next(end + 25.5, in_use=True) is None
    frames, _ = key(s, end + 25.6)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.POLL


def test_a_signal_without_a_heading_keeps_the_link_from_polling():
    air, a, _, _, _ = pair(2000, air=TimedAir())
    link = a._burst
    link.stream, end = answered_poll(True, 12.)
    link.width = 2000
    link._channel = channel = _Channel(2000)
    for at in range(0, 6 * 12000, 1200):
        samples = air.rng.normal(0, 300., 1200)
        if at >= 4 * 12000:
            samples += 2000 * np.sin(2 * np.pi * 1500 * np.arange(1200) / 12000)
        channel.feed(samples, at)
    assert channel.in_use()
    link._drive(end + 40.)
    assert not air.keyed and not link.stream.holder


def test_a_short_answer_does_not_count_its_poll_as_new_activity():
    air, _, b, _, _ = pair(2000, air=TimedAir())
    link = b._burst
    link.width = 2000
    link._channel = channel = _Channel(2000)
    link.stream = stream(False, 2000, wide=True)
    poll, now = key(stream(width=2000, wide=True), 0.)
    poll[0][0].path_snr = 12.
    hear(link.stream, poll, now)
    channel.audible = channel._at
    sent = labels(b)[b]
    link._drive(now)
    end = now + air.keyed[-1][2] / 12000
    assert end - now < .5
    link._drive(end)
    link._drive(end + 37.5)
    assert [label.split()[-1] for label in sent] == ['answer', 'poll']


def test_energy_restarts_the_silence_before_the_first_poll_only():
    s, end = answered_poll(True, 12.)
    for t in range(30, 85):
        assert s.next(end + t, in_use=True) is None
    assert s.next(end + 85) is None
    now = end + 84 + s._wakes_s
    assert s.next(now - .01) is None
    frames, duration = key(s, now + .01)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.POLL
    assert s.next(s._deadline - .01) is None
    assert s._deadline < now + duration + 6
    parts = s.next(s._deadline, in_use=True)
    assert Control.unpack(parts[0][2][0][:18]).kind == wire.POLL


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


@pytest.mark.parametrize('width', [500, 2000])
def test_a_dip_in_data_after_a_strong_word_is_not_quiet(width):
    fmt, noise = format_at(18, width), 300. * np.sqrt(6000 / width)

    def after(gain_db):
        """The longest and the last quiet in 8 s behind a word at 10 dB."""
        rng, channel = np.random.default_rng(3), _Channel(width)
        start, end, quiet = 12000, 12000 + 31200, []
        for at in range(0, end + 96000, 1200):
            t = np.arange(at, at + 1200) / 12000
            level = 300. * np.sqrt(10) if start <= at else 0.
            if at >= end:
                level *= 10 ** (gain_db((at - end) / 12000) / 20)
            tone = level * np.sqrt(2) * np.sin(2 * np.pi * 1480 * t)
            channel.feed((tone + rng.normal(0, noise, 1200)).astype(np.float32), at)
            if at + 1200 == end:
                channel.mark(Frame(fmt, 0, start, 0., 1, snr=10., end=end))
            elif at >= end:
                quiet.append(channel.quiet)
        return max(quiet), quiet[-1]

    def dip(t):
        return -8 - 3 * np.cos(2 * np.pi * t / 2.5)

    assert after(dip)[0] < 2
    assert after(lambda t: -60.)[1] > 7


@pytest.mark.parametrize('width', [500, 2000])
@pytest.mark.parametrize('fid', [38, 41])
@pytest.mark.parametrize('kind', ['carrier', 'keyed'])
def test_opening_tones_in_interference_do_not_hide_the_control_word_behind_them(width, fid, kind):
    rng, session = np.random.default_rng(4), 0x1234
    fmt = format_at(fid, width)
    word = bytes(wire.pack_control(wire.Control(wire.POLL, 3, in_order=98).pack(), session))
    false = render(fmt, session, 0, [np.zeros(fmt.k, dtype=np.uint8)])
    false = false[:16 * (fmt.tone_body + fmt.tone_guard)]
    level = false.std()
    audio = np.zeros(12000 * 14)
    t = np.arange(len(audio)) / 12000
    audio += .7 * level * np.sin(2 * np.pi * 1540 * t) * (kind == 'carrier' or t % .3 < .18)
    audio[6000:6000 + len(false)] = false
    control = format_at(18, width)
    real = render(control, session, 18, [wire.word_bits(word)])
    audio[36000:36000 + len(real)] = real
    audio += rng.normal(0, .3 * level * np.sqrt(6000 / width), len(audio))
    receiver, begun, read = BurstReceiver(width, session), [], []
    for at in range(0, len(audio), 1200):
        for what, frame, words in receiver.push(audio[at:at + 1200].astype(np.float32), at):
            if what == 'begin':
                begun.append(frame.fmt.id)
            elif what == 'words':
                read.append((frame.fmt.id, words[0].body is not None, at / 12000))
    assert begun[0] == fid
    assert [r[:2] for r in read] == [(18, True)] and read[0][2] < 7


def _long_frame(fid, width, over, seed, words=1):
    """A frame of data words half a second in, and noise that leaves it `over` dB above need."""
    rng, session, fmt = np.random.default_rng(seed), 0x1234, format_at(fid, width)
    sent = [rng.integers(0, 256, fmt.payload, dtype=np.uint8).tobytes() for _ in range(words)]
    frame = render(fmt, session, fid, [wire.word_bits(wire.pack_data(
        fmt, wire.DataWord(i * fmt.payload, w, index=i, count=words), session))
        for i, w in enumerate(sent)])
    frame = frame / frame.std()
    snr = {39: -6.2, 40: -4.8, 41: -3.2}[fid] + over - 10 * np.log10(2000 / width)
    noise = rng.normal(0, np.sqrt(3 * 10 ** (-snr / 10)), 6000 + len(frame) + 24000)
    return frame, noise


def _hear(receiver, audio, until):
    """The words read, and whether the receiver was busy from the first frame to `until`."""
    read, begun, busy = [], False, True
    for at in range(0, len(audio) - 1199, 1200):
        for what, frame, words in receiver.push(audio[at:at + 1200].astype(np.float32), at):
            begun |= what == 'begin'
            if what == 'words':
                read += [frame.fmt.id for w in words if w.body is not None]
        busy &= receiver.busy or not begun or at >= until
    assert begun
    return read, busy


@pytest.mark.parametrize('width,seconds,carrier', [(2000, 4, 0), (2000, 6, 0), (500, 0, 200)])
def test_a_long_word_is_read_through_a_fade_or_beside_a_carrier(width, seconds, carrier):
    for seed in range(3):
        frame, audio = _long_frame(39, width, 12 if carrier else 6, seed)
        until = 6000 + len(frame)
        if carrier:
            t = np.arange(len(audio)) / 12000
            audio += np.sqrt(2) * np.sin(2 * np.pi * (1500 + carrier) * t)
        frame[4800:4800 + 12000 * seconds] *= .03
        audio[6000:until] += frame
        assert _hear(BurstReceiver(width, 0x1234), audio, until) == ([39], True)


@pytest.mark.parametrize('fid,width,over,level,seed', [
    (41, 500, 6, .7, 5), (39, 2000, 13, .6, 1), (40, 2400, 13, .6, 1),
    (40, 1000, 13, .6, 1), (41, 500, 13, .6, 1)])
def test_a_carrier_or_noise_behind_a_false_long_opening_is_let_go_by_40_s(fid, width, over, level, seed):
    fmt = format_at(fid, width)
    frame, audio = _long_frame(fid, width, over, seed)
    opening = 16 * (fmt.tone_body + fmt.tone_guard)
    audio[6000:6000 + opening] += frame[:opening]
    audio = np.concatenate((audio, audio[-240000:]))[:45 * 12000]
    t = np.arange(len(audio)) / 12000
    audio += level * np.sin(2 * np.pi * 1540 * t)
    receiver, held = BurstReceiver(width, 0x1234), []
    for at in range(0, len(audio) - 1199, 1200):
        receiver.push(audio[at:at + 1200].astype(np.float32), at)
        if receiver.busy:
            held.append(at / 12000)
    assert held and 27 < held[-1] < fmt.seconds(1) + 11


def test_a_quiet_channel_is_released_after_one_unread_long_word():
    fmt = format_at(39, 2000)
    frame, audio = _long_frame(39, 2000, 8, 2)
    audio = np.resize(audio, int(31.7 * 12000))
    frame[16 * (fmt.tone_body + fmt.tone_guard):] *= .28
    until = 6000 + len(frame)
    audio[6000:until] += frame
    receiver = BurstReceiver(2000, 0x1234, formats=set(), synced=(39,))
    assert _hear(receiver, audio, until) == ([], True)
    assert not receiver.busy


@pytest.mark.parametrize('over,first,second', [(8, .28, 1.), (11, .2, .3)])
def test_the_second_long_word_is_read_after_the_first_fades(over, first, second):
    fmt = format_at(39, 2000)
    frame, audio = _long_frame(39, 2000, over, 2, words=2)
    opening = 16 * (fmt.tone_body + fmt.tone_guard)
    frame[opening:len(frame) // 2] *= first
    start = len(frame) // 2 + opening
    frame[start:start + 3 * 12000] *= second
    until = 6000 + len(frame)
    audio[6000:until] += frame
    receiver = BurstReceiver(2000, 0x1234, formats=set(), synced=(39,))
    read, begun = [], False
    for at in range(0, len(audio) - 1199, 1200):
        for what, _, words in receiver.push(audio[at:at + 1200], at):
            begun |= what == 'begin'
            if what == 'words':
                read += [(w.index, w.body is not None) for w in words]
        if begun and at + 1200 < until:
            assert receiver.busy
    assert read == [(0, False), (1, True)]
    assert not receiver.busy


@pytest.mark.parametrize('fid', [24, 41])
def test_data_of_which_nothing_was_read_does_not_take_the_turn(fid):
    s = stream(outbound=payload(300), width=500)
    s.next(0.)
    s.keyed(10.)
    fmt = format_at(fid, 500)
    frame = Frame(fmt, 0, 0., 0., None, path_snr=-7.)
    word = Word(0, None, np.zeros(fmt.n))
    frame.words.append(word)
    s.begins(frame)
    s.words(frame, [word])
    s.over(frame, 13.)
    assert s.holder and s.next(13.4) is None
    assert wire.Control.unpack(s.next(13.6)[0][2][0][:18]).kind == wire.POLL


def recorded_control(filename):
    events = read_frames(*recorded_burst(filename), step=1200)
    read = [(f.fmt.id, w.body) for what, f, ws in events if what == 'words' for w in ws]
    assert [fid for fid, _ in read] == [23]
    return wire.Control.unpack(read[0][1][:18])


def test_a_recorded_control_word_is_read_behind_a_faint_heading():
    control = recorded_control('offair_burst_1223_faint_control.flac')
    assert (control.kind, control.transmission, control.in_order) == (wire.ANSWERING, 2, 101)
    assert control.finished


def test_a_weak_answer_is_read_behind_a_faint_heading():
    control = recorded_control('offair_burst_1224_weak_answer.flac')
    assert (control.kind, control.transmission, control.in_order) == (wire.ANSWERING, 8, 471)


def test_a_faint_heading_does_not_replace_the_control_word_before_it():
    s = stream(width=500)
    good = Frame(format_at(18, 500), 0, 0., 0., 1)
    s.begins(good)
    body = bytes(wire.pack_control(wire.Control(wire.ANSWERING, 1).pack(), s.session))
    s.words(good, [Word(0, body, np.zeros(1))])
    behind = Frame(format_at(23, 500), 0, 0., 0., 1)
    behind.faint = True
    s.begins(behind)
    assert s._now_hearing.frame is good


@pytest.mark.parametrize('waiting,ends', [(0, 90), (50, 150)])
def test_a_link_with_data_waiting_outlives_the_timeout_by_a_bounded_time(waiting, ends):
    """The last keyings are answered, so that nothing is missed."""
    air, a, b, ao, bo = pair(500, air=TimedAir())
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    link = a._burst
    link.stream.next = lambda now, quiet=None, *, in_use=False: None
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


@pytest.mark.parametrize('width', [1000, 2000])
def test_only_the_missing_word_is_sent_again(width):
    a, b = stream(width=width, outbound=payload(1500)), stream(False, width=width)
    if width == 1000:
        a._proven.add(5)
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


@pytest.mark.parametrize('width', [500, 1000, 2000])
def test_cancel_waits_for_data_joined_to_the_answer_to_closing(width, monkeypatch):
    a, b = stream(width=width), stream(False, width, outbound=payload(500))
    # A 0.9.2 peer drains its queue even when CLOSING omits FINISHED.
    monkeypatch.setattr(b, 'cancel', lambda: None)
    a.cancel()
    frames, now = key(a, 0.)
    hear(b, frames, now)
    answer, seconds = key(b, now)
    assert len(answer) == 2 and Control.unpack(answer[0][1][0].body[:18]).joined
    hear(a, answer[:1], now + answer[0][0].fmt.seconds(1))
    assert a.next(now + seconds - .1) is None
    now += seconds
    hear(a, answer[1:], now)
    frames, seconds = key(a, now)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.CLOSING
    now += seconds
    hear(b, frames, now)
    reply, seconds = key(b, now)
    hear(a, reply, now + seconds)
    assert a.outcome == b.outcome == 'closed' and a.matched and b.matched


@pytest.mark.parametrize('width', [500, 1000, 2000])
@pytest.mark.parametrize('lost', [1, 2])
def test_cancel_polls_for_a_lost_answer_before_sending_the_digest(width, lost):
    a, b = stream(width=width, outbound=payload(500)), stream(False, width)
    frames, now = key(a, 0.)
    a.cancel()
    hear(b, frames, now)
    for _ in range(lost):
        key(b, now)
        now += 20
        frames, seconds = key(a, now)
        assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.POLL
        now += seconds
        hear(b, frames, now)
    reply, seconds = key(b, now)
    now += seconds
    hear(a, reply, now)
    assert a.base == len(b.got) > 0 and a.out == payload(500)
    frames, seconds = key(a, now)
    assert Control.unpack(frames[0][1][0].body[:18]).kind == wire.CLOSING
    now += seconds
    hear(b, frames, now)
    reply, seconds = key(b, now)
    hear(a, reply, now + seconds)
    assert a.outcome == b.outcome == 'closed' and a.matched and b.matched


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
                    patch.setattr(self, '_mode', mode)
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


def test_a_peer_that_announces_encryption_is_worked_in_the_clear():
    a = stream()
    fmt = format_at(16, 1000)
    body = wire.Control(wire.POLL, encryption=1).pack()
    hear(a, [(Frame(fmt, 16, 0., 0., 1, snr=9.),
              [Word(0, wire.pack_control(body, 0x1234), np.zeros(fmt.n))])], 1.)
    fmt, _, words = a.next(9.)[0]
    assert a.outcome is None and fmt.control and wire.Control.unpack(words[0][:18]).encryption == 0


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
    # The plain caller sends IDLE before the host queues data.
    extra = {200: 0, 500: 22, 1000: 22, 2000: 17}[bandwidth]
    assert called[0] == plain[0]
    assert np.allclose(np.diff(called), np.diff(plain) + [extra, 0], atol=2.1)


def test_unanswered_offers_end_before_a_shortened_reply_window(known, monkeypatch):
    air, a, _, ao, _ = pair(1000, burst=(True, False))
    a.burst_known = known
    known.keep('K7ABC')
    keyed = formats_keyed(monkeypatch, a)
    a.connect('K7ABC')
    assert run_until(air, lambda: len(keyed) == 2, 20)
    a.tick(a._burst._deadline - 8)
    assert keyed == [[21], [21]]
    assert 'BURST-SELECTION NOT ANSWERED' in ao.status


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
    if not queued:
        a.tick(end)
        end = a._burst._deadline
        assert looked == [True] and a._burst.phase == 'offering'
        looked.clear()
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
    for modem, peer, counts in ((a, 'K7ABC', 'ACK=300 RX=0'), (b, 'W9SSJ', 'ACK=0 RX=300')):
        told = [line for line in said[modem]
                if line.split()[0] in ('CONNECTED', 'STATUS', 'BW', 'FAULT', 'DISCONNECTED')]
        assert told == [*started[modem], *opening,
                        f'STATUS ENCRYPTION: link with {peer} is in the clear',
                        f'STATUS BURST-STREAM CLOSED {counts}',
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

    def emit(samples, *, label, **about):
        keyed.append((label, ours.contact.token is not None))
        return send(samples, label=label, **about)
    ours.core._emit_samples = emit
    fmt, _, bodies = closing
    retry = 'words', None, [Word(0, bodies[0], np.zeros(fmt.n))]
    link._hear_close(retry)
    ours._refresh()
    assert ours.contact.token is not None
    assert daemon.run_until(lambda: ours.contact.token is None, 20)
    assert [label.split()[0] for label, _ in keyed] == ['BurstEnd', 'IDFrame']
    assert all(held for _, held in keyed)
    link._hear_close(retry)
    ours._refresh()
    assert ours.contact.token is not None
    assert daemon.run_until(lambda: ours.contact.token is None, 2)
    daemon.run_until(lambda: False, 50)
    assert keyed[2:] == [('BurstEnd', True)]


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
    ours.deliver_audio(np.zeros(4800, np.float32), at=0, generation=ours.generation,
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


@pytest.fixture
def known(tmp_path):
    return Known(tmp_path / 'ardop' / 'burst.json')


def met(known, burst, bandwidth=1000):
    """One contact from W9SSJ to K7ABC: each offer's time and length, and whether Burst came."""
    air, a, b, ao, bo = pair(bandwidth, burst=(True, burst))
    a.burst_known = known
    offers, emit = [], a._emit_samples

    def noted(samples, *, label, **about):
        if label == 'BurstProbe':
            offers.append((air.clock, len(samples)))
        return emit(samples, label=label, **about)
    a._emit_samples = noted
    a.connect('K7ABC', 5)
    assert run_until(air, lambda: a.connected and b.connected, 40)
    exchange(air, a, b, ao, bo, payload(400, 1), payload(400, 2))
    close(air, a, a, b)
    return offers, on_burst(ao)


@pytest.mark.parametrize('bandwidth', [500, 1000, 2000])
def test_a_station_that_declined_burst_gets_the_same_offer_again(known, bandwidth):
    offers, burst = met(known, False, bandwidth)
    assert len(offers) >= 2 and not burst and not known.stations()
    assert met(known, False, bandwidth) == (offers, False)
    again, burst = met(known, True, bandwidth)
    assert again == offers[:len(again)] and again and burst
    assert list(known.stations()) == ['K7ABC']
    more, burst = met(known, False, bandwidth)
    assert not burst and more[:len(offers)] == offers and len(more) == 5
    assert list(known.stations()) == ['K7ABC']


def test_only_a_finished_burst_contact_counts_for_that_station_and_ssid(known, tmp_path):
    air, a, b, ao, bo = pair(2000)
    a.burst_known = known
    b.set_mycall('K7ABC-5')
    a.connect('k7abc-5')
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    assert 'K7ABC-5' not in known
    close(air, b, a, b)
    saved = Known(known.path)
    assert 'k7abc-5' in saved
    assert 'K7ABC' not in saved and 'K7ABC-6' not in saved
    assert 'K7ABC-5' not in Known(tmp_path / 'other' / 'burst.json')
    known.keep('k7abc-0')
    assert 'K7ABC' in saved and 'K7ABC-0' in saved


def test_an_answer_alone_does_not_count_as_a_burst_link(known):
    air, a, b, ao, bo = pair(2000, Path(lose=[5, 7, 9]))
    a.burst_known = b.burst_known = known
    a.connect('K7ABC')
    assert run_until(air, lambda: 'BURST-SELECTION NOT ANSWERED' in ao.status, 40)
    assert b._burst.phase == 'agreed'
    close(air, a, a, b)
    assert not known.stations()


def test_a_burst_caller_is_known_to_have_it(known):
    air, a, b, ao, bo = pair(1000)
    b.burst_known = known
    a.burst_connect('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 40)
    exchange(air, a, b, ao, bo, payload(300), payload(200))
    close(air, a, a, b)
    assert list(known.stations()) == ['W9SSJ']


@pytest.mark.parametrize('text', ['', '[]', '{"K7ABC": 1}', '\0', '[' * 200000])
def test_a_damaged_record_of_stations_is_replaced(known, text):
    known.path.parent.mkdir()
    known.path.write_text(text)
    assert not known.stations()
    known.keep('K7ABC')
    assert list(known.stations()) == ['K7ABC']


@pytest.mark.parametrize('fault', ['nested', 'folder', 'writing'])
def test_a_link_ends_whatever_the_record_of_stations_holds(known, fault, monkeypatch):
    known.path.parent.mkdir()
    if fault == 'nested':
        known.path.write_text('[' * 200000)
    elif fault == 'folder':
        known.path.mkdir()
    else:
        def broken(*args):
            raise RuntimeError('no disk')
        monkeypatch.setattr('hfmodem.besra.burst.known.atomic_json', broken)
    offers, burst = met(known, True)
    assert offers and burst
    assert list(known.stations()) == (['K7ABC'] if fault == 'nested' else [])


def test_the_station_daemon_keeps_what_it_learns(known):
    from hfmodem.station.link import BesraLink
    st = SimpleNamespace(cfg=SimpleNamespace(protocols={}), arbiter=None, burst_known=known,
                         audio=SimpleNamespace(samples=0))
    core = BesraLink._modem(SimpleNamespace(validate_options=BesraLink.validate_options,
                                            _output=None), st).core
    assert core.burst_known is known


@pytest.fixture
def arms(tmp_path):
    return tmp_path / 'logs'


@pytest.fixture
def contact(arms):
    def contact(call, end, line='BURST-STREAM CONNECTED id', protocol='ardop'):
        arm = arms / call
        arm.mkdir(parents=True)
        (arm / 'provenance.json').write_text(json.dumps(dict(
            protocol=protocol, call=call, ended_utc=end)))
        (arm / 'arm.log').write_text(f'  {line}\n')

    return contact


def test_station_import_uses_finished_burst_logs_once(tmp_path, arms, contact):
    early, late = '2026-12-20T12:00:00+00:00', '2026-12-21T12:00:00+00:00'
    contact('X0TST-0', late)
    contact('x0tst', early)
    contact('X0TST-5', early)
    contact('X0TST-6', None)
    contact('X0TST-7', late, 'BURST-SELECTION ARMED id')
    contact('X0TST-8', late, protocol='vara')
    contact('X0TST-9', 'bad date')
    saved = Known.for_station(tmp_path, arms=arms)
    assert saved.stations() == {'X0TST': late, 'X0TST-5': early}
    saved.keep('X0NEW')
    contact('X0TST-1', late)
    assert set(Known.for_station(tmp_path, arms=arms).stations()) == {'X0TST', 'X0TST-5', 'X0NEW'}
    record = json.loads(saved.path.read_text())
    assert {k: v for k, v in record.items() if isinstance(v, str)} == saved.stations()


def test_station_import_merges_plain_station_list(tmp_path, known, arms, contact):
    seen = '2026-12-24T14:12:50+00:00'
    later = '2026-12-25T14:12:50+00:00'
    plain = {'X0TST': seen, 'X0TST-5': seen, 'X0TST-7': later}
    known.path.parent.mkdir()
    known.path.write_text(json.dumps(plain, indent=2) + '\n')
    contact('x0tst-0', later)
    contact('X0TST-7', seen)
    contact('X0NEW', seen)
    assert Known.for_station(tmp_path, arms=arms).stations() == {
        **plain, 'X0TST': later, 'X0NEW': seen}


@pytest.mark.parametrize('import_first', [True, False])
def test_station_keeps_newest_link_in_either_import_order(tmp_path, known, arms, contact, import_first):
    future = '9999-01-01T00:00:00+00:00'
    contact('X0TST', '2000-01-01T00:00:00+00:00')
    contact('X0TST-5', future)
    if import_first:
        Known.for_station(tmp_path, arms=arms)
    known.keep('X0TST-0')
    seen = known.stations()['X0TST']
    known.keep('X0TST-5')
    if not import_first:
        Known.for_station(tmp_path, arms=arms)
    assert known.stations() == {'X0TST': seen, 'X0TST-5': future}


def test_station_import_preserves_a_link_saved_during_the_scan(tmp_path, known, arms, monkeypatch):
    def scan(folder):
        assert folder == arms
        known.keep('X0NEW')
        return {'X0TST': '2026-12-20T12:00:00+00:00'}

    monkeypatch.setattr('hfmodem.besra.burst.known._finished', scan)
    assert set(Known.for_station(tmp_path, arms=arms).stations()) == {'X0NEW', 'X0TST'}


def test_station_without_arms_only_reads_the_list(tmp_path, known, arms, contact):
    contact('X0TST', '2026-12-20T12:00:00+00:00')
    assert Known.for_station(tmp_path).stations() == {}
    assert not known.path.exists()
    known.keep('X0NEW')
    assert set(Known.for_station(tmp_path).stations()) == {'X0NEW'}
    assert set(Known.for_station(tmp_path, arms=arms).stations()) == {'X0NEW', 'X0TST'}


@pytest.mark.parametrize('text', ['{', '[]'])
def test_station_import_leaves_unreadable_list_intact(tmp_path, known, arms, text, caplog):
    known.path.parent.mkdir()
    known.path.write_text(text)
    Known.for_station(tmp_path, arms=arms)
    assert known.path.read_text() == text
    assert 'Burst stations not imported' in caplog.text


def test_only_the_expected_caller_gets_a_burst_answer():
    air, a, b, _, bo = pair(1000)
    b._session.accept_caller = lambda caller, target: caller == 'N0TEST'
    a.burst_connect('K7ABC', 1)
    run_until(air, lambda: a.state == ArdopState.DISC, 30)
    assert b.state == ArdopState.DISC and bo.connected_to is None


def test_only_a_call_that_drew_no_answer_ends_calling():
    air, a, b, ao, bo = pair(500, burst=(False, False))
    b.set_listen(False)
    a.connect('K7ABC')
    run_until(air, lambda: any('FAILED' in s for s in ao.status), 90)
    assert a.ended_calling
    b.set_listen(True)
    a.connect('K7ABC')
    assert run_until(air, lambda: any(s.startswith('CONNECTED') for s in ao.status) or a.connected, 90)
    run_until(air, lambda: False, 10)
    assert not a.ended_calling
