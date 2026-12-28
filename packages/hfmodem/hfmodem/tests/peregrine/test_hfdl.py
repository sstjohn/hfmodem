# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""HFDL: the bursts through noise and fading, the units against octets received
off the air, and the two ends of a channel against each other, in octets and in
audio."""
from __future__ import annotations

import hashlib
import random
import time
import tomllib
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.bateleur import sim
from hfmodem.peregrine import acars, code as C, link as L, pdu as D, phy as P
from hfmodem.peregrine.host import HfdlHost, describe
from hfmodem.peregrine.modem import HfdlModem, settings
from hfmodem.bateleur.measure import spectrum
from hfmodem.core import config
from hfmodem.core.occupied import keyed_hz

MODES = [pytest.param(m, id=f"{m.rate}x{m.slots}") for m in C.MODES]

# Received on 13276 and 21931 kHz.
SQUITTERS = {
    "1084605640010002010000501200000000000000201053f1130000000080123f0100000000001015fe3f3ffe00fe"
    "fefefefefefe003440010091030010380000858c": (4, 1632, 5, 52),
    "10845d19de010000000000000000000000000000000000000000f01f000000b70100bdd11c000000fe00fefefefe"
    "fefefefefefe003450000082a10030780000b0f4": (4, 2397, 1, 52),
}

AIRCRAFT = dict(role="aircraft", icao="A00001", registration="N1TST", flight="HF0001",
                position=[43.05, -87.9], log_on=True)
GROUND = dict(role="ground", gs=9, utc=True, table_version=5, stations=[
    dict(gs=9, position=[40.0, -90.0], frequencies=[[8977000, 0], [5000000, 3]])])



@pytest.mark.parametrize("name, length, digest", [
    ("A", 127, "02e4d3a2866ad7c216cdbcec78f648d774b8087a530952b03180e2ff747f93f2"),
    ("M", 127, "ec828b0c61d81f4cf6c00a928a4f6b2838227accd1ad3bdb30942601abf425ac"),
    ("T", 15, "00abcf978d0bdc4185fe0acb8faf15cbf62d71e2da148ba2e09940d69f56190e"),
    ("SCRAMBLE", 120, "edb088ced528a5bfd2fa8bbe659a1b05f05d7fbea729aff7c0f01abf22be4fec"),
])
def test_the_known_sequences(name, length, digest):
    signs = getattr(C, name)
    assert signs.shape == (length,) and set(signs) == {-1.0, 1.0}
    assert hashlib.sha256((signs < 0).astype(np.uint8).tobytes()).hexdigest() == digest


def _data(m, seed=0):
    return np.random.default_rng(seed).bytes(m.octets)


def _at_sim_rate(x, **how):
    """Through `sim`'s channel, which runs at 9600 Hz."""
    return resample_poly(sim.channel(resample_poly(x, 6, 5), **how), 5, 6)


def _received(x, data, chunk=800):
    rx = P.Receiver(lambda got: got[:len(data)] == data)
    out = [b for k in range(0, x.size, chunk) for b in rx.push(x[k:k + chunk])] + rx.flush()
    return [b for b in out if b.good]


# -- bursts ------------------------------------------------------------------------

@pytest.mark.parametrize("m", MODES)
def test_a_burst_keeps_to_its_slots_band_and_level(m):
    x = P.burst(_data(m), m)
    assert x.size / P.FS < m.slots * L.SLOT_S - 0.1
    lo, hi = spectrum(resample_poly(x, 6, 5))
    want = keyed_hz("hfdl")
    assert want[0] <= lo and hi <= want[1]
    assert np.max(np.abs(x)) < 0.7


@pytest.mark.parametrize("m", MODES)
def test_every_mode_decodes_with_its_time_and_frequency(m):
    data = _data(m)
    x = np.concatenate((np.zeros(3000), P.burst(data, m), np.zeros(1500)))
    b, = _received(_at_sim_rate(x, snr_db=25, freq_hz=-33.0, clock_ppm=40), data)
    assert b.mode == m
    assert b.start == pytest.approx(3000 + P.lead, abs=6)
    assert b.freq_hz == pytest.approx(-33, abs=3)


@pytest.mark.parametrize("rate, snr_db, preset", [
    (300, -2, "awgn"), (600, 1, "awgn"), (1200, 4, "awgn"), (1800, 10, "awgn"),
    (300, 6, "poor"), (600, 9, "poor"), (1200, 14, "poor"), (1800, 21, "poor")])
def test_bursts_survive_noise_and_fading(rate, snr_db, preset):
    m, good = C.mode(rate), 0
    for seed in range(10):
        data = _data(m, seed)
        x = np.concatenate((np.zeros(2400), P.burst(data, m), np.zeros(1200)))
        good += bool(_received(_at_sim_rate(x, snr_db=snr_db, preset=preset, freq_hz=20.0, seed=seed), data))
    assert good >= (9 if preset == "awgn" else 7)


def test_noise_alone_makes_no_burst():
    rx = P.Receiver(D.whole)
    out = rx.push(np.random.default_rng(3).normal(0, 0.1, 30 * P.FS))
    assert not any(b.good for b in out)


def test_the_channel_code_corrects_and_puts_every_bit_back():
    for m in C.MODES:
        bits = np.random.default_rng(m.rate).integers(0, 2, m.octets * 8)
        data = np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()
        symbols = C.encode(data, m)[C.PREAMBLE:].reshape(-1, C.FRAME)[:, :C.UNKNOWN].ravel()
        assert symbols.size == m.frames * C.UNKNOWN
        assert len({complex(np.round(s, 6)) for s in symbols}) == 1 << m.bits


# -- units -------------------------------------------------------------------------

@pytest.mark.parametrize("heard, want", SQUITTERS.items())
def test_squitters_from_the_air_read_and_write_back(heard, want):
    p = D.parse(bytes.fromhex(heard))
    assert (p.station.gs, p.frame, p.offset, p.table) == want
    assert p.encode().hex() == heard


UNITS = (
    D.Unit(D.LOGON_DLS, 0xA1B2C3, payload=D.Frequencies("HF1", (43.0, -88.0), 7200,
                                                        ((9, True, 5, 1),)).encode()),
    D.Unit(D.CONFIRM, 0xA1B2C3, number=17),
    D.Unit(D.DENIED, 0xA1B2C3, reason=1),
    D.Unit(D.LOGOFF, 0xA1B2C3, reason=6),
    D.Unit(D.DATA, payload=D.Performance("HF1", None, 86398, 2, 9, 1, received=(1, 2, 3, 4)).encode()),
    D.Unit(D.ACKED_DATA, payload=D.Other(D.ENVELOPED, acars.Block("N1TST", "H1", "HI", "3", flight="HF1",
                                                                number="M01A").encode()).encode()),
)


@pytest.mark.parametrize("p", [
    D.Down(9, 17, UNITS[:3], want=1200, slots=2), D.Down(9, D.LOGGING_ON, UNITS[3:]),
    D.Up(9, ((255, 300, UNITS[1:3]), (17, 1800, UNITS[4:5]), (18, 600, UNITS[5:]))),
    D.Squitter(D.Station(9, True, 3), 2699, 12, tuple((k, k % 16) for k in range(24)), tuple(range(12)),
               table=4095)])
def test_bursts_read_back_as_written(p):
    data = p.encode()
    assert D.parse(data + bytes(20)) == p
    assert D.whole(data)
    assert not D.whole(data[:-1] + bytes([data[-1] ^ 1]))


def test_a_damaged_unit_costs_only_itself():
    data = bytearray(D.Down(9, 17, UNITS[1:4]).encode())
    data[-10] ^= 0x10
    assert [u is not None for u in D.parse(bytes(data)).units] == [True, False, True]


def test_addresses_are_sent_most_significant_bit_first():
    assert D.Unit(D.LOGOFF, 0x800001, reason=6).encode()[1:4] == bytes([0x01, 0x00, 0x80])


def test_network_units_read_back():
    for u in (UNITS[0], UNITS[4]):
        q = D.network(u.payload)
        assert q.encode() == u.payload
    assert D.network(UNITS[0].payload).position == pytest.approx((43.0, -88.0), abs=1e-3)


def test_the_system_table_travels_in_parts():
    t = D.Table(7, tuple(D.Ground(k, (k - 60.0, 2.0 * k), ((21931000, 1), (8977000 + 100 * k, 12)))
                         for k in range(1, 18)))
    parts = {p.part: D.network(p.encode()) for p in t.parts(100)}
    assert len(parts) > 1
    got = D.table(parts)
    assert got.version == 7 and [g.channels for g in got.grounds] == [g.channels for g in t.grounds]
    assert got.ground(3).position == pytest.approx((-57.0, 6.0), abs=1e-3)


def test_acars_blocks_read_back_and_show_damage():
    b = acars.Block("N1TST", "H1", "WX REQ\r\nKMKE", "3", ack="B", flight="HF0001", number="M07A", more=True)
    assert acars.parse(b.encode()) == b
    raw = bytearray(b.encode())
    raw[20] ^= 0x80
    assert not acars.parse(bytes(raw)).good
    with pytest.raises(ValueError):
        acars.Block("N1TST", "H1", "x" * 300, "3").encode()


# -- the two ends ------------------------------------------------------------------

class World:
    """A ground station and aircraft on one channel, where bursts can collide or
    go unheard."""

    def __init__(self, aircraft=1, loss=0.0, seed=0, start=0, **ground):
        self.rng, self.events, self.n, self.busy = random.Random(seed), [], start * L.SLOTS, []
        self.loss = lambda n: self.rng.random() < loss
        self.ground = L.Ground(9, zero=0.0, tell=self._tell("G"), **ground)
        self.air = [L.Aircraft(0xA00001 + k, f"N{k}TST", f"HF{k}", position=(43.0, -88.0),
                               rng=random.Random(seed * 100 + k), tell=self._tell(k)) for k in range(aircraft)]
        for a in self.air:
            a.log_on()

    def _tell(self, who):
        return lambda e: self.events.append((who, e.kind, e.text))

    def run(self, frames):
        for self.n in range(self.n, self.n + frames * L.SLOTS):
            t, sent = self.n * L.SLOT_S, []
            for s in [self.ground, *self.air]:
                if s.zero is not None and (got := s.burst(s.slot_at(t))) is not None:
                    data, m = got
                    assert len(data) <= m.octets
                    sent.append((s, data, m, self.n + m.slots))
            on = [b for b in self.busy if b[3] > self.n] + sent
            for s, data, m, _ in sent:
                if len(on) == 1 and not self.loss(self.n):
                    for other in [self.ground, *self.air]:
                        if other is not s:
                            other.receive(t, data, 10.0, m.rate)
            self.busy = on
        self.n += 1
        return self

    def told(self, who, kind):
        return [text for w, k, text in self.events if (w, k) == (who, kind)]


def test_an_aircraft_logs_on_and_messages_go_both_ways():
    w = World(3, table=D.Table(5, (D.Ground(9, (40.0, -90.0), ((8977000, 0),)),))).run(20)
    assert [a.state for a in w.air] == [L.Aircraft.ON] * 3
    assert len({a.number for a in w.air}) == 3
    w.air[0].send("SHORT")
    w.air[1].send("LONG " * 200)
    w.ground.send(w.ground.find("N2TST"), "UPLINK " * 100)
    w.run(40)
    assert Counter(w.told("G", "MESSAGE")) == Counter(["SHORT", "LONG " * 200])
    assert w.told(2, "MESSAGE") == ["UPLINK " * 100] == w.told("G", "DELIVERED")
    assert w.told(0, "DELIVERED") == ["SHORT"]
    assert all(a.table.version == 5 for a in w.air)


@pytest.mark.parametrize("loss, aircraft", [(0.1, 10), (0.3, 5)])
def test_a_delivered_message_arrived_once_and_whole(loss, aircraft):
    delivered = asked = 0
    for seed in range(12):
        w = World(aircraft, loss, seed).run(20)
        for k, a in enumerate(w.air):
            a.send(f"DOWN {k} " + "AB CD" * w.rng.choice([1, 100]))
            if a.registration in {g.registration for g in w.ground.aircraft.values()}:
                w.ground.send(w.ground.find(a.registration), f"UP {k} " + "AB CD" * w.rng.choice([1, 100]))
                asked += 1
        asked += aircraft
        w.run(100)
        down, up = w.told("G", "MESSAGE"), [t for k in range(aircraft) for t in w.told(k, "MESSAGE")]
        for text in w.told("G", "DELIVERED"):
            assert text in up
        for text in (t for k in range(aircraft) for t in w.told(k, "DELIVERED")):
            assert down.count(text) == 1
            delivered += 1
        delivered += len(w.told("G", "DELIVERED"))
        assert all(t.startswith(("UP ", "DOWN ")) and len(t) < 520 for t in up + down)
    assert delivered > 0.93 * asked


def test_neighbouring_blocks_to_an_aircraft_never_share_a_letter():
    w = World().run(6)
    a = w.ground.find("N0TST")
    for k in range(6):
        w.ground.send(a, f"{k} " + "X" * 300)
        w.ground.blocks += 24
    letters = [o.block for o in a.queue]
    assert len(letters) > 6 and all(x != y for x, y in zip(letters, letters[1:]))
    w.run(80)
    assert [t[0] for t in w.told(0, "MESSAGE")] == list("012345")


def test_the_channel_runs_through_midnight():
    w = World(start=2690).run(9)
    w.air[0].send("LATE")
    w.run(12)
    assert w.told("G", "MESSAGE") == ["LATE"]
    assert w.told(0, "STATE") == ["logging on", "logged on: aircraft number 1"]


def test_either_end_can_log_off():
    w = World().run(5)
    w.air[0].log_off()
    w.run(8)
    assert w.air[0].state == L.Aircraft.OFF and not w.ground.aircraft
    w.air[0].log_on()
    w.run(8)
    w.ground.log_off(w.ground.find("A00001"))
    w.run(2)
    assert "off: other" in w.told(0, "STATE")


def test_an_aircraft_that_loses_the_station_logs_on_again_and_sends_what_waited():
    w = World().run(6)
    w.loss, usual = (lambda n: True), w.loss
    w.air[0].send("THROUGH THE FADE " * 30)
    w.run(10)
    assert w.air[0].state == L.Aircraft.OFF
    w.loss = usual
    w.run(12)
    assert w.told("G", "MESSAGE") == ["THROUGH THE FADE " * 30] == w.told(0, "DELIVERED")


def test_a_full_station_denies_and_a_silent_aircraft_is_dropped():
    w = World()
    for k in D.AIRCRAFT:
        w.ground.aircraft[k] = L.Logged(k, k, queue=[])
    w.run(6)
    assert "off: no aircraft number free" in w.told(0, "STATE")
    w.run(L.SILENT_FRAMES + 30)
    assert w.air[0].state == L.Aircraft.ON


def test_a_grant_covers_the_slots_asked_for_and_none_twice():
    w = World(12).run(10)
    for a in w.air:
        a.send("X" * 900)
    seen, step = Counter(), w.ground.burst

    def burst(n):
        got = step(n)
        if n % L.SLOTS == 0:
            seen.update(Counter(c for c in D.parse(got[0]).slots if c not in (0, D.RANDOM_SLOT)))
        return got
    w.ground.burst = burst
    w.run(30)
    assert len(w.told("G", "MESSAGE")) == 12 and max(seen.values()) > 1
    assert sum(w.told(k, "DELIVERED") == ["X" * 900] for k in range(12)) == 12


# -- on a station ------------------------------------------------------------------

class Ether:
    """Sound cards in step, each hearing what the others send."""

    def __init__(self, seconds, rate=8000, snr_db=15.0):
        self.rate, self.size, self.now, self.snr_db = rate, int(seconds * rate), 0, snr_db
        self.x, self.modems, self.sent = {}, {}, []

    def add(self, name, options, delay_s=0.004, **kw):
        noise = np.random.default_rng(len(self.x)).normal(0, 1, self.size + 30 * self.rate)
        self.x[name] = noise * P.RMS * 10 ** (-self.snr_db / 20) * np.sqrt(self.rate / 6000)

        def send(audio, rate, at):
            audio = resample_poly(audio, self.rate // rate, 1)
            assert at >= self.now
            self.sent.append((name, at, audio.size))
            for k, x in self.x.items():
                if k != name:
                    begin = at + round(delay_s * self.rate)
                    x[begin:begin + audio.size] += audio
            return at + audio.size
        m = self.modems[name] = HfdlModem(settings(options), send=send, card_rate=self.rate, **kw)
        m.end.rng = random.Random(len(self.x))
        m.host = HfdlHost(m, port=0)
        m.host._on_modem = lambda fn, timeout=None: fn()
        m._feed = lambda item: m._audio(*item)
        return m

    def run(self, until):
        while self.now < min(self.size, until * self.rate):
            at, self.now = self.now, self.now + self.rate // 10
            for name, m in self.modems.items():
                m.feed(at, self.x[name][at:self.now])


def test_a_ground_station_and_an_aircraft_talk_in_audio():
    e = Ether(420, snr_db=9)
    ground = e.add("g", GROUND, clock=lambda: 86400 * 20000 + 86390 + e.now / e.rate)
    air = e.add("a", AIRCRAFT)
    e.run(200)
    assert air.host.command("STATUS").startswith("OK STATUS AIRCRAFT A00001 N1TST LOGGED ON GS 9 NUMBER 1")
    assert ground.host.command("LIST") == "OK LIST 1=A00001,N1TST,HF0001"
    assert air.host.command(r"SEND /5Z line one\r\nline two") == "OK SEND 18"
    assert ground.host.command("SEND N1TST all well") == "OK SEND N1TST 8"
    e.run(420)
    assert r"MESSAGE A00001 N1TST HF0001 /5Z line one\r\nline two" in ground.host.log
    assert "REPORT A00001 FLIGHT HF0001 POSITION 43.050 -87.900" in ground.host.log
    assert "MESSAGE N1TST /H1 all well" in air.host.log
    assert air.host.command("TABLE") == "OK TABLE 5 9 40.000 -90.000 8977,5000"


def test_a_ground_station_keeps_utc():
    e = Ether(70)
    e.add("g", GROUND | dict(offset=4), clock=lambda: 86400 * 20000 + 1000 + e.now / e.rate)
    e.run(70)
    frames = [(1000 + at / e.rate + P.lead / P.FS - 4 * L.SLOT_S) / L.FRAME_S for _, at, _ in e.sent]
    assert frames == pytest.approx([31, 32, 33], abs=0.001)


def test_an_aircraft_answers_in_the_slot_it_was_given_by_its_own_ear():
    e = Ether(200)
    e.add("g", GROUND, clock=lambda: 86400 * 20000 + e.now / e.rate, delay_s=0.02)
    e.add("a", AIRCRAFT, delay_s=0.02)
    e.run(200)
    squitters = [at for name, at, _ in e.sent if name == "g"]
    late = [(at - squitters[0]) / e.rate / L.SLOT_S % 1 * L.SLOT_S for name, at, _ in e.sent if name == "a"]
    assert len(late) >= 2 and late == pytest.approx([0.02] * len(late), abs=0.002)


def test_neighbouring_slots_go_out_as_one_transmission():
    e = Ether(60)
    ground = e.add("g", GROUND, clock=lambda: 86400 * 20000 + e.now / e.rate)
    e.run(20)
    for k in range(3):
        a = ground.station.aircraft[k + 1] = L.Logged(k + 1, k + 1, want=300, registration=f"N{k}TST", queue=[])
        ground.station.send(a, "X" * 60)
    e.run(60)
    assert max(size for _, _, size in e.sent) / e.rate > 2 * L.SLOT_S - 0.2
    assert not any(line.startswith("SEND FAILED") for line in ground.host.log)


def test_an_aircraft_tries_its_channels_in_turn():
    e, tuned = Ether(400), []

    def tune(channel):
        tuned.append((channel, e.now // e.rate))
        return e.now
    air = e.add("a", AIRCRAFT, channels=3, tune=tune)
    e.run(250)
    assert [c for c, _ in tuned] == [0, 1, 2, 0]
    e.add("g", GROUND, clock=lambda: 86400 * 20000 + e.now / e.rate)
    e.modems["g"]._base = e.now
    e.run(400)
    assert air.aircraft.state == L.Aircraft.ON and len(tuned) == 4


def test_a_refused_transmission_is_told_and_tried_again():
    e = Ether(400)
    e.add("g", GROUND, clock=lambda: 86400 * 20000 + e.now / e.rate)
    air = e.add("a", AIRCRAFT)
    send, refused = air._send_audio, []

    def first_refused(*a):
        if refused:
            return send(*a)
        refused.append(a)
        return "the channel is in use"
    air._send_audio = first_refused
    e.run(400)
    assert "SEND FAILED the channel is in use" in air.host.log
    assert air.aircraft.state == L.Aircraft.ON


@pytest.mark.parametrize("line", ["SEND", "SEND /5 text", "LIST", "SEND N1TST", "POSITION 95 10", "FLIGHT TOOLONG1",
                                  "TABLE", "NONSENSE"])
def test_the_host_says_what_it_cannot_do(line):
    m = HfdlModem(settings(AIRCRAFT), send=None)
    host = HfdlHost(m, port=0)
    host._on_modem = lambda fn, timeout=None: fn()
    answer = host.command(line)
    assert answer.startswith("ERR ") == (line != "SEND N1TST")


def test_every_kind_of_burst_can_be_described():
    down = describe(D.Down(9, 17, UNITS + (None,)))
    assert len(down) == 7
    assert "logon" in down[0].lower() and "A1B2C3" in down[0]
    assert "text HI" in down[5] and down[6].endswith("damaged")
    assert describe(D.Up(9, ((255, 300, UNITS[1:3]),)))[1].endswith("no aircraft number free")
    assert describe(D.parse(bytes.fromhex(next(iter(SQUITTERS)))))[0].startswith("squitter gs 4 frame 1632")


@pytest.fixture
def lane():
    """The station's lane as a ground station, on a fake rig and the real arbiter."""
    from hfmodem.core.audio import ReplayAudio
    from hfmodem.core.rig import Cat, Rig
    from hfmodem.station.arbiter import Identity, TxArbiter
    from hfmodem.station.link import HfdlLink
    from hfmodem.tests.core.fakerig import FakePtt, FakeRigctld
    from hfmodem.tests.core.test_link import BENCH
    fake, ptt = FakeRigctld(ptt_type="None"), FakePtt()
    fake.ptt_line = ptt
    rig = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=ptt, profile=BENCH,
              control=config.Control.LOCAL, mycall="N0CALL", transmit=True, max_key_s=20.0)
    rig.arm(prove_ptt=False)
    audio = ReplayAudio(np.zeros(48000 * 8, np.float32))
    cfg = config.parse(_config(role="ground", gs=9))
    station = SimpleNamespace(arbiter=TxArbiter(audio, rig, identity=Identity("N0CALL", interval_s=600.0)),
                              rig=rig, audio=audio, cfg=replace(cfg, rig=replace(cfg.rig, max_key_s=20.0)),
                              lanes={})
    link = HfdlLink(station)
    link.modem._clock.now = lambda: 86400 * 20000 + 28.0 + link.modem._now
    audio.subscribe(link.lane)
    link.start()
    yield link, audio
    link.stop()
    rig.close()
    fake.close()


@pytest.mark.realtime
def test_a_squitter_is_keyed_at_its_card_index(lane):
    link, audio = lane
    deadline = time.monotonic() + 30
    while not link.sent and time.monotonic() < deadline:
        if not audio.exhausted() and link.modem._now > audio.samples / 48000 - 0.2:
            audio.pump(8)
        link.poll()
        time.sleep(0.002)
    assert not link.refusals, list(link.refusals)
    (at, burst), = audio.transmitted
    assert at / 48000 + P.lead / P.FS == pytest.approx(4.0, abs=0.002)
    b, = [b for b in P.Receiver(D.whole).push(np.concatenate((
        resample_poly(np.asarray(burst, float), 1, 6), np.zeros(P.FS)))) if b.good]
    p = D.parse(b.data)
    assert (p.station.gs, p.frame) == (9, 1)


def test_a_contact_in_hfdl_holds_the_other_modes(lane, monkeypatch):
    from hfmodem.station.link import AleLink, HfdlLink
    link, _ = lane
    lanes = link.station.lanes
    ale = SimpleNamespace(waveform=AleLink.waveform, station=link.station, active=False)
    lanes.update(hfdl=link, ale=ale)
    assert not link.active and not AleLink._held(ale) and not link._held()
    monkeypatch.setattr(type(link.modem), 'linked', True)
    assert link.active and AleLink._held(ale) and not link._held()
    ale.active = True
    assert HfdlLink._held(link)


# -- in a station file -------------------------------------------------------------

def _config(**options):
    from hfmodem.tests.core.test_link import _repo
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    p = raw["protocols"]["hfdl"]
    p["enabled"] = True
    p["options"] = p["options"] | options
    return raw


def test_the_example_station_file_is_a_whole_aircraft():
    p = config.parse(_config()).protocols["hfdl"]
    assert settings(p.options).role == "aircraft"


@pytest.mark.parametrize("wrong", [
    dict(role="listener"), dict(icao="0"), dict(icao="ZZ"), dict(registration=""), dict(gs=200),
    dict(position=[95, 0]), dict(flight="TOOLONG1"), dict(colour="red"), dict(role="ground"),
    dict(role="ground", gs=9, offset=13), dict(role="ground", gs=9, stations=[{"gs": 9}]),
    dict(registration=5), dict(role="ground", gs="9")])
def test_a_station_file_that_describes_no_station_is_refused(wrong):
    with pytest.raises(config.ConfigError, match="hfdl"):
        config.parse(_config(**wrong))


def test_a_ground_station_takes_no_channel_list():
    raw = _config(role="ground", gs=9)
    config.parse(raw | {"protocols": raw["protocols"] | {"hfdl": raw["protocols"]["hfdl"] | {"channels": []}}})
    raw["protocols"]["hfdl"]["channels"] = [8_977_000]
    with pytest.raises(config.ConfigError, match="channel"):
        config.parse(raw)
