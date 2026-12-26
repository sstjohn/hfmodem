# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""SITOR-A on audio: two stations across a path, in sample time."""
import numpy as np
import pytest

from hfmodem.lanner import arq, arqmodem as M
from hfmodem.lanner.identity import Identity

FS = M.FS
NOISE = 0.5 / np.sqrt(2) * np.sqrt(FS / 2 / 3000)       # rms for 0 dB in 3 kHz
FOUR, SEVEN = "32610", "198542593"


class Station:
    def __init__(self, own, *, lead=0.052, turn=0.080, tune=0.0, **options):
        self.events = []
        self.link = arq.Link(own, tell=self.events.append, **options)
        self.modem = M.Modem(self.link, self._send, lead=round(lead * FS), turn=round(turn * FS))
        self.sent, self.now, self.tune = [], 0, tune

    def _send(self, audio, rate, at, answering):
        if at < self.now:
            return None
        self.sent.append((at, audio))
        return at + len(audio)

    @property
    def text(self):
        return "".join(e.text for e in self.events if e.kind == "TEXT")

    @property
    def ended(self):
        return self.link.state == self.link.STANDBY and self.events[-1].kind == "ENDED"


class Path:
    BLOCK = 384
    INPUT = 480                                         # samples from the air to the modem

    def __init__(self, a, b, *, delay=0.003, snr=None, seed=0, off_hz=0.0, ppm=0.0):
        self.ends, self.delay = (a, b), round(delay * FS)
        self.sigma = 0.0 if snr is None else NOISE * 10 ** (-snr / 20)
        self.rng, self.now, self.off, self.ppm = np.random.default_rng(seed), 0, off_hz, ppm
        self.late = [[], []]

    def _heard(self, k, lo):
        hi = lo + self.BLOCK
        x = self.rng.normal(0, self.sigma, self.BLOCK) if self.sigma else np.zeros(self.BLOCK)
        for at, y in self.ends[1 - k].sent[-3:]:
            p = at + self.delay
            u, v = max(lo, p), min(hi, p + len(y))
            if v > u:
                x[u - lo:v - lo] += y[u - p:v - p]
        for at, y in self.ends[k].sent[-2:]:
            x[max(lo, at) - lo:max(0, min(hi, at + len(y)) - lo)] = 0
        return x

    def run(self, seconds, until=lambda: False):
        stop = self.now + seconds * FS
        while self.now < stop:
            if until():
                return True
            for k, me in enumerate(self.ends):
                me.now = self.now + self.BLOCK
                self.late[k].append((self.now, self._heard(k, self.now)))
                while self.late[k] and self.late[k][0][0] + self.BLOCK <= me.now - self.INPUT:
                    me.modem.feed(*self.late[k].pop(0))
                    me.modem.advance()
            self.now += self.BLOCK
        return until()


def contact(call, *, station=None, seconds=30, **path):
    a = Station(["12345", "364775427"], **(station or {}))
    b = Station([FOUR, SEVEN], **(station or {}))
    p = Path(a, b, **path)
    p.run(0.5)
    a.modem.call(Identity.parse(call))
    a.link.send("HELLO 123")
    a.link.over()
    assert p.run(seconds, lambda: b.link.state == b.link.SENDING), a.events
    b.link.send("REPLY 73")
    b.link.close()
    assert p.run(seconds, lambda: a.ended and b.ended), (a.events, b.events)
    return a, b


@pytest.mark.parametrize("call, path", [
    (FOUR, dict()), (SEVEN, dict(snr=0)), (FOUR, dict(snr=-5)), (SEVEN, dict(snr=-3, seed=3)),
    (FOUR, dict(delay=0.0005)), (FOUR, dict(delay=0.015, snr=10))])
def test_a_contact(call, path):
    a, b = contact(call, **path)
    assert (b.text, a.text) == ("HELLO 123+?", "REPLY 73")


def test_the_cycle_and_the_answer_are_where_they_belong():
    a, b = contact(FOUR, delay=0.004, station=dict(turn=0.070))
    starts = np.array([at for at, y in a.sent if len(y) > M.BLOCK]) + M.RAMP
    assert set(np.diff(starts) % M.CYCLE) == {0}
    for at, y in b.sent[2:-2]:
        if len(y) < M.BLOCK:
            gap = (at + M.RAMP - starts[starts < at][-1] - M.BLOCK) / FS
            assert gap == pytest.approx(0.074, abs=0.0015)


def test_an_answer_too_late_to_use_says_so():
    a, b = Station(["12345"], lead=0.110), Station([FOUR], turn=0.080)
    p = Path(a, b, delay=0.002)
    p.run(0.5)
    a.modem.call(Identity.parse(FOUR))
    assert p.run(10, lambda: a.ended)
    assert a.events[-1].text == "answered 84 ms after our call; this station has to have it within 60"


def test_a_mistuned_caller_is_found():
    for hz in (-80, 45, 90):
        audio = np.concatenate([M.burst(b) if k == 0 else np.r_[np.zeros(M.CYCLE - M.BLOCK - 2 * M.RAMP), M.burst(b)]
                                for k, b in enumerate(arq.call_blocks(Identity.parse(FOUR)) * 2)])
        t = np.arange(len(audio)) / FS
        spectrum = np.fft.rfft(audio, 2 * len(audio))
        analytic = 2 * np.fft.ifft(np.r_[spectrum, np.zeros(len(audio) - 1)])[:len(audio)]
        shifted = np.real(analytic * np.exp(2j * np.pi * hz * t))
        ear, search = M.Ear(), M.Search([Identity.parse(FOUR)])
        found = []
        for i in range(0, len(audio) + 4800, 480):
            piece = shifted[i:i + 480]
            ear.push(i, np.r_[piece, np.zeros(480 - len(piece))])
            hit = search.run(ear)
            if hit:
                found.append(hit)
        assert found and all(abs(f[2] - hz) <= 20 for f in found)


def test_noise_neither_calls_nor_answers():
    rng = np.random.default_rng(1)
    a = Station(["12345", SEVEN])
    noise = rng.normal(0, 0.1, FS)
    for k in range(20):
        a.modem.feed(k * FS, noise[rng.permutation(FS)])
        a.modem.advance()
    assert a.link.state == a.link.STANDBY
    a.modem.call(Identity.parse(FOUR))
    start = a.modem.ear.end
    for k in range(round(arq.CALL_CYCLES * arq.CYCLE_S * 10) + 20):
        a.now = start + k * FS // 10
        a.modem.feed(a.now, rng.normal(0, 0.1, FS // 10))
        a.modem.advance()
    assert a.events == [arq.Event("ENDED", "no answer")]


def test_noise_does_not_confirm_what_a_silent_station_missed():
    a = Station(["12345"])
    rng = np.random.default_rng(2)
    signal = np.r_[np.zeros(480 - M.RAMP), M.burst((arq.CS1,)), np.zeros(4800)]
    ear, raw, believed = M.Ear(), 0, 0
    ear.push(0, signal + rng.normal(0, NOISE, len(signal)))
    assert a.modem._believed(ear.read(480, 1)) == (arq.CS1,)
    level = a.modem._level
    for k in range(60):
        ear = M.Ear()
        ear.push(0, rng.normal(0, NOISE, 2 * FS))
        for at in range(0, 2 * FS - 2 * M.WORD, 960):
            slot = ear.read(at, 1)
            a.modem._level = level * 0.93 ** 9
            raw += slot.words[0] is not None
            believed += a.modem._believed(slot)[0] is not None
    assert raw > 40 and believed <= raw / 10


def test_a_station_told_not_to_answer():
    a, b = Station(["12345"]), Station([FOUR])
    b.modem.answering = False
    p = Path(a, b)
    a.modem.call(Identity.parse(FOUR))
    p.run(5)
    assert not b.sent and b.link.state == b.link.STANDBY


def test_refused_bursts_are_reported_once_and_cost_only_time():
    whys = []
    a, b = Station(["12345"]), Station([FOUR])
    a.modem._refused = whys.append
    p, send = Path(a, b), a.modem._send
    a.modem.call(Identity.parse(FOUR))
    p.run(20, lambda: a.link.state == a.link.SENDING)
    a.link.send("ABCDEFGHIJKL")
    a.modem._send = lambda *burst: "not now"
    p.run(5)
    a.modem._send = send
    assert p.run(20, lambda: b.text == "ABCDEFGHIJKL")
    assert whys == ["not now"]


def test_the_burst_fills_what_the_station_declares():
    from hfmodem.core.occupied import keyed_hz
    from hfmodem.lanner import ccir476
    from hfmodem.tests.core.test_occupied import _minus_26db_span
    lo, hi = keyed_hz("sitor")
    spans = [_minus_26db_span(M.burst((w,))) for w in range(128) if ccir476.valid(w)]
    assert lo <= min(s[0] for s in spans) < lo + 10 and hi - 10 < max(s[1] for s in spans) <= hi
