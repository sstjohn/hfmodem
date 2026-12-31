# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two whole stations on one simulated HF channel, each with a person at the keyboard, in simulated time.

The sessions, terminals, listeners and modems are the product's own. The sound card, the radio and the
clock are not, and neither is the person, who presses only the keys the screen offers.
"""
from concurrent.futures import Future
from types import SimpleNamespace
import curses
import zlib

import numpy as np
from scipy.signal import firwin, upfirdn

from hfmodem.caracara import sync
from hfmodem.caracara.receiver import Heard
from hfmodem.caracara.sender import confine
from hfmodem.caracara.waveform import FRAME_VALUES, RATE as IQ_RATE, modulate
from hfmodem.contact import autotest, runtime, terminal
from hfmodem.contact.audio import BLOCK, RATE
from hfmodem.contact.digital_voice import ReceiveChain
from hfmodem.contact.frame import literal_fields
from hfmodem.contact.simulation import says_goodbye
from hfmodem.core import config
from hfmodem.core.rig import KeyToken

STEP_S = BLOCK / RATE
UP = RATE // IQ_RATE


class CallbackStop(Exception):
    pass


class Clock:
    now = 1000.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        pass

    def install(self, monkeypatch):
        for module in (runtime, terminal, autotest):
            monkeypatch.setattr(module, 'time', self)


class Path:
    """One direction: two paths 2 ms apart with a 1 Hz spread, and noise, as in the study."""

    def __init__(self, peak_db, fading, seed, minutes=12):
        self.draw = np.random.default_rng(seed)
        self.noise = np.sqrt(10 ** (-peak_db / 10) * IQ_RATE / 3000 / 2)
        self.at, self.before, self.gains = 0, np.zeros(16, complex), None
        if fading:
            slow = 100                      # gains a second
            n = minutes * 60 * slow
            hz = np.fft.fftfreq(n, 1 / slow)
            shape = np.exp(-hz ** 2)
            white = self.draw.normal(size=(2, n, 2)) @ np.array([1, 1j])
            gains = np.fft.ifft(np.fft.fft(white) * shape) / np.sqrt(np.mean(shape ** 2) * 2 * 2)
            self.gains = lambda t: np.stack([np.interp(t, np.arange(n) / slow, g) for g in gains])
        taps = 48 * UP + 1
        self.band = 2 * UP * firwin(taps, 1300, fs=RATE) * np.exp(2j * np.pi * 1500 / RATE * np.arange(taps))
        self.up = np.zeros(48, complex)

    def carry(self, x):
        """A block of complex samples sent, and the sound card's block that arrives."""
        if self.gains is not None:
            first, second = self.gains((self.at + np.arange(len(x))) / IQ_RATE)
            late = np.concatenate([self.before, x])
            self.before = late[-16:]
            x = first * x + second * late[:len(x)]
        self.at += len(x)
        x = x + self.noise * (self.draw.normal(size=(len(x), 2)) @ np.array([1, 1j]))
        x = np.concatenate([self.up, x])
        self.up = x[-48:]
        return (upfirdn(self.band, x, UP)[48 * UP:48 * UP + BLOCK].real * .1).astype(np.float32)


class Radio:
    """Keeps what each key was asked for."""

    def __init__(self):
        self.keys, self.down = [], False

    def key(self, emission, **asked):
        self.keys.append((emission, asked))
        self.down = True
        return KeyToken(len(self.keys), 0, 3, 'voice')

    def unkey(self, token):
        self.down = False

    def close(self):
        pass


class Station:
    def __init__(self, air, call, name, grid, directory, waveform, speech, language):
        voice = config.Voice(exchange=('report', 'location', 'name'), drive=.5, phonetics='nato')
        rig = config.Rig(voice_max_key_s=60, ptt=config.Ptt(settle_s=0))
        cfg = SimpleNamespace(station=config.Station(mycall=call, grid=grid, name=name), rig=rig,
                              selected_rig='ftdx10', voice=voice, models=config.Models(), declared_power_w=10.)
        directory.mkdir(parents=True)
        self.air, self.call, self.name, self.stream = air, call, name, None
        self.session = session = runtime.Session(cfg, directory, output_device=0, dial_hz=7177000, waveform='radev2')
        session.waveform, session.speech, session.language, session.rig = waveform, speech, language, Radio()
        session.executor.shutdown()
        session.executor = SimpleNamespace(submit=self._submit, shutdown=lambda **k: None)
        self.terminal, self.ear = terminal.Terminal(session), session._ear()
        self.to_iq, self.spans = ReceiveChain(), []
        self.person = Person(self)

    def _submit(self, work, *args, **kwargs):
        done = Future()
        try:
            done.set_result(work(*args, **kwargs))
        except Exception as error:
            done.set_exception(error)
        return done

    def sending(self):
        """This station's next block at the antenna, as complex samples."""
        out = np.zeros((BLOCK, 1), np.float32)
        if self.stream is not None:
            try:
                self.stream.callback(out, BLOCK, None, None)
            except CallbackStop:
                ended, self.stream = self.stream.finished_callback, None
                ended()
        if self.session.rig.down:
            if not self.spans or self.spans[-1][1] is not None:
                self.spans.append([self.air.clock.now, None])
        elif self.spans and self.spans[-1][1] is None:
            self.spans[-1][1] = self.air.clock.now
        return self.to_iq.block(out[:, 0]) / self.session.cfg.voice.drive

    def hear(self, sound):
        """The receive loop of a session, one block at a time."""
        session, now = self.session, self.air.clock.now
        own = session.playing is not None or now < session.self_until
        session.blocks.put((sound, own, now, session._candidate))
        self._one_block()

    def _one_block(self):
        session = self.session
        session.stop.clear()
        got = session.blocks.get
        def once(timeout=None):
            session.stop.set()
            return got(timeout=timeout)
        session.blocks.get = once
        session._ear = lambda: self.ear
        try:
            session._receive()
        finally:
            session.blocks.get = got
            session.stop.clear()


class Person:
    """Reads the screen and presses keys, a second or so after there is a reason to."""
    WAIT_S, PATIENCE_S = 1.2, 14.

    def __init__(self, station):
        self.station, self.calls, self.fills = station, False, 0
        self.idle_since, self.seen = 0., 0

    def act(self):
        station, now = self.station, self.station.air.clock.now
        session, screen = station.session, station.terminal
        if session.receiving or session.playing or session.waiting or session.pending or not session.events.empty():
            self.idle_since = now
            return
        quiet = now - self.idle_since
        if quiet < self.WAIT_S:
            return
        contact, draft = session.contact, session.draft
        if screen.editor:
            if screen.editor['kind'] == 'report' and not screen.editor['value']:
                self.type('55')
            self.press('\n')
        elif session._contact_logged:
            if draft and contact.heard.end != 'clear' and self.fresh():
                self.press('\n')           # the partner did not hear the closing
        elif draft and draft['kind'] == 'cq':
            if not session.tx_scripts or quiet > self.PATIENCE_S:
                self.press('\n')
        elif draft and draft['kind'] == 'close' and self.wants():
            self.fresh()
            self.press('f')
        elif draft:
            self.fresh()
            self.press('\n')
        elif contact.state in ('CONFIRM', 'LISTEN') and contact.heard and not contact.partner and contact.heard.de:
            self.press('v')
        elif contact.heard and not contact.partner and self.fresh():
            self.press('f')
        elif contact.partner and self.fresh():
            if contact.partner in contact.heard.de and contact.partner != contact.heard.de:
                self.press('v')
            else:
                self.press('f' if self.wants() else 'b' if contact.exchanged else 's')
        elif not contact.partner:
            if self.calls and (not session.tx_scripts or quiet > self.PATIENCE_S):
                self.press('c')
        elif quiet > self.PATIENCE_S and contact.report_sent:
            self.press('s')

    def wants(self):
        contact = self.station.session.contact
        return self.fills < 3 and contact.missing() in ('report', 'name') and contact.heard.end != 'clear'

    def fresh(self):
        """Whether the screen shows an over nobody has answered."""
        seen, self.seen = self.seen, self.station.session.rx_number
        return seen != self.seen

    def type(self, text):
        for letter in text:
            self.station.terminal.key(letter)

    def press(self, key):
        self.idle_since = self.station.air.clock.now
        self.fills += key == 'f' and bool(self.station.session.contact.partner)
        self.station.air.turn = self.station
        self.station.terminal.key(key)


class Air:
    """The clock, the channel between two stations, and the sound cards' stand-in."""

    def __init__(self, monkeypatch, peak_db=99, fading=False, seed=0):
        import sys
        self.clock = Clock()
        self.clock.install(monkeypatch)
        monkeypatch.setattr(runtime.quiet, 'check', lambda: None)
        monkeypatch.setitem(sys.modules, 'sounddevice', SimpleNamespace(
            OutputStream=self._stream, CallbackStop=CallbackStop, CallbackAbort=CallbackStop))
        self.ways = [Path(peak_db, fading, 1000 * seed + i) for i in (1, 2)]
        self.stations, self.turn = [], None
        #: What a test does to one station's signal on its way: a function of the station and its block.
        self.meddle = lambda station, x: x

    def _stream(self, *, callback, finished_callback, **_):
        station = self.turn
        stream = SimpleNamespace(callback=callback, finished_callback=finished_callback)
        def start():
            station.stream = stream
        def stop():
            station.stream = None
        return SimpleNamespace(start=start, stop=stop, abort=stop, close=lambda: None)

    def step(self):
        a, b = self.stations
        sent = [self.meddle(station, station.sending()) for station in (a, b)]
        self.clock.now += STEP_S
        for station, x, way in ((b, sent[0], self.ways[0]), (a, sent[1], self.ways[1])):
            self.turn = station
            sound = way.carry(x)
            station.hear(np.zeros_like(sound) if station.session.rig.down else sound)
            station.terminal.step()
            station.person.act()
        self.turn = None

    def run(self, minutes=8, until=lambda: False):
        for _ in range(round(minutes * 60 / STEP_S)):
            if until():
                return True
            self.step()
        return until()

    @property
    def overlap_s(self):
        """How long both stations were keyed at once."""
        a, b = ([(x, y or self.clock.now) for x, y in station.spans] for station in self.stations)
        return sum(max(0., min(q, s) - max(p, r)) for p, q in a for r, s in b)

    def close(self):
        for station in self.stations:
            station.session.speech = station.session.language = None
            station.session.close()


class Words:
    """Stands in for the speech models and the nets: each text has carrier values of its own."""

    def __init__(self):
        self.texts, self.said = [], None

    def request(self, operation, **asked):
        if operation == 'synthesize':
            self.said = asked['text']
            if self.said not in self.texts:
                self.texts.append(self.said)
            seconds = .4 * len(self.said.split())
            return dict(audio=np.random.default_rng(1).normal(0, .1, round(24000 * seconds)).tolist(), rate=24000)
        if operation == 'transcribe':
            row = int(asked['spectrum'][0][0])
            return dict(text='' if row < 0 else self.texts[row], probability=.99)
        return dict(ok=True)

    @staticmethod
    def values(text, frames):
        draw = np.random.default_rng(zlib.crc32(text.encode()))
        return .13 * draw.normal(size=(frames, FRAME_VALUES, 2)) @ np.array([1, 1j])

    def send(self, audio, callsign):
        return confine(modulate(self.values(self.said, len(audio) // 640)))

    def hear(self, samples):
        return [self._read(over) for over in sync.overs(samples)]

    def _read(self, over):
        got = over.symbols[:, sync.SPARE:-sync.SPARE]
        best = -1, .25
        for i, text in enumerate(self.texts):
            sent = self.values(text, 1500).reshape(-1, got.shape[1])
            for late in range(8):
                part = got[late:late + 200]
                match = np.abs((part * sent[:len(part)].conj()).sum(1)).sum() / np.sum(
                    np.linalg.norm(part, axis=1) * np.linalg.norm(sent[:len(part)], axis=1))
                # Unequal values match by chance at about the root of one part in fourteen.
                if match - .24 > best[1]:
                    best = i, match - .24
        return Heard(over.starts[0] / IQ_RATE, over.starts[-1] / IQ_RATE, float(np.median(over.offset)), over.ended,
                     over.snr_db, None, np.zeros((1, 20)), np.full((1, 1), best[0], float))


class Literal:
    """Stands in for the language model: only what the words say outright."""
    process = None

    def extract(self, text, own_call, candidates=()):
        return dict(to='', de='', **{'report': '', 'name': '', 'qth': '', **literal_fields(text)}, free='',
                    end='clear' if says_goodbye(text) else 'over')

    def close(self):
        pass


def key_name(key):
    return 'Enter' if key in ('\n', '\r', curses.KEY_ENTER) else key


def pair(monkeypatch, directory, waveforms, speech, language, **channel):
    """A caller and an answerer, listening."""
    air = Air(monkeypatch, **channel)
    air.stations = [Station(air, call, name, grid, directory / call, waveform, speech, language)
                    for (call, name, grid), waveform in zip(
                        (('W9SSJ', 'Sam', 'EN63bb'), ('K5TMH', 'Alex', 'EM12kx')), waveforms, strict=True)]
    air.stations[0].person.calls = True
    return air


def logged(air):
    """Whether both logs hold the other station's call, the report it sent and its name."""
    a, b = air.stations
    return all(len(one.session.contacts) == 1 and one.session.contacts[0]['call'] == other.call
               and one.session.contacts[0]['name'] == other.name
               and one.session.contacts[0]['report_received'] == other.session.contact.report_sent
               for one, other in ((a, b), (b, a)))
