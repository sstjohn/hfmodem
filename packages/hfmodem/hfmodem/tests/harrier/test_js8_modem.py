# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Two modems on one simulated card and clock, stepped by hand."""
import numpy as np
import pytest

from hfmodem.core.resample import for_card
from hfmodem.harrier import js8
from hfmodem.harrier.js8_modem import Js8Modem
from hfmodem.harrier.js8_station import Js8Station

RATE = 48000


class Bench:
    def __init__(self, speed, *, noise=0.01):
        self.t0, self.at, self.noise = 1_000_000_000.0 + 7.3, 0, noise
        self.air = np.zeros(RATE * 400, np.float32)
        self.rng, self.events, self.refuse = np.random.default_rng(5), {}, set()
        self.modems, self.keying = {}, {}
        for call in ("K1ABC", "W9XYZ"):
            events = self.events[call] = []
            station = Js8Station(call, observe=lambda kind, *v, events=events: events.append((kind, *v)))
            station.speed = speed
            key = lambda *a, call=call: self.key(call, *a)
            self.modems[call] = Js8Modem(key, position=lambda: self.at, station=station,
                                         clock=lambda: self.t0 + self.at / RATE)
        self.keyed = []

    def key(self, call, audio, rate, at, extent_hz):
        if len(self.keyed) in self.refuse:
            self.refuse.discard(len(self.keyed))
            return None
        x = for_card(audio, rate)
        self.keyed.append((at, extent_hz))
        assert at >= self.at
        self.air[at:at + len(x)] += x
        self.keying[call] = at + len(x)     # the station returns when the frame is over
        return at + len(x)

    def run(self, seconds):
        for _ in range(round(seconds * 20)):
            n = RATE // 20
            block = self.air[self.at:self.at + n] + self.rng.normal(0, self.noise, n).astype(np.float32)
            for modem in self.modems.values():
                modem._add(self.at, block)
            self.at += n
            for call, modem in self.modems.items():
                if self.at >= self.keying.get(call, 0):
                    modem.step()


@pytest.mark.parametrize("name", ["ultra", "turbo", "normal"])
def test_frames_go_out_on_the_clock_and_are_read_when_the_slot_ends(name):
    speed = js8.SPEEDS[name]
    b = Bench(speed)
    b.modems["W9XYZ"].station.listening = True
    b.modems["K1ABC"].station.send("W9XYZ HELLO THERE")
    slot = speed.signal.slot_s
    b.run(6.5 * slot)
    begun = [(b.t0 + at / RATE - speed.signal.start_s) / slot for at, _ in b.keyed]
    assert begun == pytest.approx([round(x) for x in begun], abs=1e-3)
    assert np.diff(begun) == pytest.approx(1, abs=1e-3)
    assert [e for e in b.events["W9XYZ"] if e[0] in ("connected", "text")] == [
        ("connected", "K1ABC"), ("text", "HELLO THERE")]


def test_a_message_that_loses_a_slot_to_the_station_starts_over():
    b = Bench(js8.ULTRA)
    b.modems["W9XYZ"].station.listening = True
    b.refuse = {1}
    b.modems["K1ABC"].station.send("W9XYZ HELLO THERE")
    b.run(45)
    assert [e for e in b.events["W9XYZ"] if e[0] == "text"] == [("text", "HELLO THERE")]


def test_nothing_is_sent_or_read_while_another_mode_has_the_station():
    b = Bench(js8.ULTRA)
    for modem in b.modems.values():
        modem.resting = lambda: True
    b.modems["K1ABC"].station.send("W9XYZ HELLO")
    b.run(20)
    assert b.keyed == []
    for modem in b.modems.values():
        modem.resting = lambda: False
    b.run(20)
    assert ("say", "K1ABC: HELLO") in b.events["W9XYZ"]


class Contact:
    held = False

    def admit(self, **kw):
        self.held = True
        return True

    def release_if(self, idle):
        self.held = self.held and not idle()

    def close(self):
        self.held = False


def test_a_refused_goodbye_gives_the_station_back_at_once():
    b = Bench(js8.ULTRA)
    modem = b.modems["W9XYZ"]
    modem.contact, modem.station.listening = Contact(), True
    modem.transmit = lambda *a: None
    b.modems["K1ABC"].station.send("W9XYZ HELLO")
    b.run(14)
    assert modem.station.link is not None and modem.contact.held
    modem.station.end()
    b.run(4.1)
    assert not modem.contact.held and not modem.station._queue


def test_only_the_frame_with_our_callsign_counts_as_identification():
    b = Bench(js8.ULTRA)
    modem, opening = b.modems["K1ABC"], []
    key = modem.transmit
    modem.transmit = lambda *a: opening.append(modem.opening) or key(*a)
    modem.station.send("W9XYZ THE NET MEETS AT NOON ON FORTY METERS TODAY")
    b.run(40)
    assert len(opening) > 2 and opening == [True] + [False] * (len(opening) - 1)


def stalled(visit, name, begun, audio, rate, start, emit):
    import time
    emit(("decoding",))
    time.sleep(120)


def test_live_modem_keys_a_whole_frame_and_stops_with_a_stuck_reader():
    import threading
    from hfmodem.harrier.slot import Decoder

    decoding, sent = threading.Event(), threading.Event()
    now, bursts = [0.], []

    def transmit(samples, rate, at, extent):
        bursts.append((at, len(samples)))
        sent.set()
        return at + len(samples) * RATE // rate

    station = Js8Station("K1ABC")
    station.speed = js8.NORMAL
    modem = Js8Modem(transmit, position=lambda: now[0] * RATE, clock=lambda: now[0], station=station)
    modem.speeds = (js8.NORMAL,)
    modem.timing = lambda line: decoding.set()
    modem.decoder = decoder = Decoder(pytest.fail, stalled)
    modem.start()
    try:
        modem.call(modem.step)
        modem.feed(0, np.zeros(14 * RATE, np.float32))
        now[0] = 14
        modem.call(modem.step)
        assert decoding.wait(10)
        now[0] = 15
        modem.call(station.send, "W9XYZ HELLO")
        assert sent.wait(5)
        assert bursts == [(round(15.5 * RATE), round(js8.NORMAL.signal.duration_s * 12000))]
    finally:
        assert modem.stop(5)
    assert not decoder.process.is_alive()
