# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Digital voice on the contact screen."""
from __future__ import annotations

from collections import deque
import re
from dataclasses import replace
from enum import IntEnum

import numpy as np
from scipy.signal import firwin, upfirdn

from hfmodem.caracara import checks, speech, waveform, weights
from hfmodem.caracara.nora import Tables, live, receiver, sender
from hfmodem.caracara.nora import waveform as nora
from hfmodem.caracara.pace.live import Listener as PaceListener
from hfmodem.caracara.pace.receiver import Receiver as PaceReceiver
from hfmodem.caracara.pace.sender import Sender as PaceSender
from hfmodem.caracara.live import Listener
from hfmodem.caracara.receiver import Receiver
from hfmodem.caracara.sender import Sender
from hfmodem.station.pskreporter import Spot
from hfmodem.caracara.weights import load, place
from hfmodem.core.levels import at_drive
from hfmodem.core.occupied import keyed_hz

from .audio import BLOCK, RATE, Segment, resample
from .calls import checked
from .frame import Over
from .waveforms import VoiceWaveform

_DOWN = RATE // waveform.RATE
_TAPS = 48 * _DOWN + 1
_BAND = 2 * firwin(_TAPS, 1200, fs=RATE) * np.exp(2j * np.pi * 1500 / RATE * (np.arange(_TAPS) - _TAPS // 2))
_LEVEL = .1             # of the speech, as the sender's net expects it
_BEFORE_S = 1.          # of quiet, in which the other station's receiver finds the signal
_AFTER_S = .3
_TAIL_S = .1            # of silence, so that the end of the over leaves before the key is let go


class ReceiveChain:
    """Card samples to complex ones, 300 to 2700 Hz, 8000 a second."""

    def __init__(self) -> None:
        self._before = np.zeros(_TAPS - 1)

    def block(self, audio) -> np.ndarray:
        audio = np.concatenate([self._before, audio])
        self._before = audio[-(_TAPS - 1):]
        return upfirdn(_BAND, audio, 1, _DOWN)[(_TAPS - 1) // _DOWN:len(audio) // _DOWN]


class Speech:
    """Half a second at a time, with a second of context beyond it."""

    rows = 50
    _extra = 12                 # 80 ms crossfade, then room for the inverse transform

    def __init__(self, rate):
        self.rate = rate
        self._previous = self._prefix = None
        self._history = np.zeros(speech.HOP)
        self._gain = .8

    def window(self, receiver, samples):
        """Place the overlapping reads on one 10 ms clock."""
        start = round(len(samples) * 100 / waveform.RATE) - 100 - self.rows
        piece = np.full((self.rows + self._extra, speech.MELS), -10., np.float32)
        for over in receiver.hear(samples, read_text=False):
            at = start - round(over.start * 100)
            rows = over.spectrum
            # The first symbol of a pair can move by 20 ms between reads.
            if self._previous is not None and self.rows + 4 <= at <= len(rows) - 4:
                def error(shift):
                    before = rows[at + shift - self.rows:at + shift]
                    return np.mean((before - self._previous) ** 2)
                at += min(range(-4, 5), key=error)
            lo, hi = max(0, -at), min(len(piece), len(rows) - at)
            if lo < hi:
                piece[lo:hi] = rows[at + lo:at + hi]
        self._previous = piece[:self.rows] if np.any(piece[:self.rows] > -10) else None
        return piece

    def render(self, rows):
        rows = rows[:self.rows + self._extra]
        count = min(len(rows), self.rows)
        if len(rows) < self.rows + self._extra:
            rows = np.pad(rows, ((0, self.rows + self._extra - len(rows)), (0, 0)), constant_values=-10.)
        onset = self._prefix is None
        if onset and not np.any(rows > -10):
            return np.zeros(count * self.rate // 100, np.float32)
        y = speech.sound(rows, prefix=self._prefix)
        end = count * speech.HOP
        self._prefix = y[end:end + 8 * speech.HOP] if np.any(rows[count:] > -10) else None

        # One hop on either side of the rate converter. Follow loud syllables
        # slowly and cap the gain in pauses, including the lead-in to an over.
        level = np.sqrt(np.percentile(np.mean(y.reshape(-1, speech.HOP) ** 2, axis=1), 90))
        gain = np.clip(self._gain * 1.12, .4, 1.6) if level > .03 else .8
        gain = min(gain, .12 / max(.01, level))
        out = resample(np.concatenate((self._history, y)), speech.RATE, self.rate)
        self._history = y[end - speech.HOP:end]
        out = out[self.rate // 100:(count + 1) * self.rate // 100]
        if onset:
            out[:self.rate // 100] *= np.linspace(0, 1, self.rate // 100)
        ramp = min(len(out), self.rate // 20) if gain < self._gain else len(out)
        out[:ramp] *= np.linspace(self._gain, gain, ramp, endpoint=False)
        out[ramp:] *= gain
        self._gain = gain
        return .8 * np.tanh(out / .8)


class Ear:
    """Overs by their own signal: no guess is made from the sound of them."""

    def __init__(self, receiver: Receiver, longest_s: float) -> None:
        self._chain, self._listener, self._heard_s = ReceiveChain(), Listener(receiver, longest_s), 0.

    @property
    def receiving(self) -> bool:
        return self._listener.doubtful

    @property
    def signal(self) -> dict | None:
        snr = self._listener.snr_db
        return None if snr is None else dict(snr_db=round(snr, 1), offset_hz=round(self._listener.offset_hz), text=self._listener.call or '')

    @property
    def duration(self):
        return self._listener.duration

    def section(self, seconds):
        return self._listener.section(seconds)

    def feed(self, audio, own: bool, at: float) -> list[Segment]:
        self._heard_s += len(audio) / RATE
        return [self._segment(heard, own, at) for heard in self._listener.feed(self._chain.block(audio))]

    def finish(self) -> list[Segment]:
        return [self._segment(heard, False, self._heard_s) for heard in self._listener.finish()]

    def _segment(self, heard, own: bool, at: float) -> Segment:
        start = at - self._heard_s
        return Segment(np.zeros(0, np.float32), own, start + heard.start, start + heard.end, 1.,
                       spectrum=heard.spectrum, signal=dict(
                           snr_db=round(heard.snr_db, 1), text=heard.text or '',
                           offset_hz=round(heard.offset), ended=bool(heard.ended)))


_SIGNING = re.compile(r"\b(?:this is|de|from|call ?sign is|call is|i am|i'm|here is|qrz)\b[\s,.:]*", re.I)
_CLOSING = set('over out clear qsl roger bye now thanks thank you go ahead back to and is standing by listening monitoring '
               'portable mobile 73 73s seventy three qrz qrt'.split())


def signs(call, text, callsigns) -> bool:
    """Whether the speaker gave this call sign as their own, rather than naming somebody or something."""
    def leads(words):
        """How many words the call sign takes at the very start of these."""
        for n in range(1, min(len(words), 14) + 1):
            if call in callsigns(' '.join(words[:n])):
                return 0 if call in callsigns(' '.join(words[1:n])) else n
        return 0
    if any(leads(text[m.end():].split()) for m in _SIGNING.finditer(text)):
        return True
    # "K1ABC, W1AW." at the end of an over or the start of one: the sender's comes second.
    words = text.split()
    last = next((i for i in range(len(words) - 1, -1, -1) if call in callsigns(' '.join(words[i:]))), None)
    if last is None:
        return False
    after = [re.sub(r'\W', '', w).casefold() for w in words[last + leads(words[last:]):]]
    before = ' '.join(words[:last])
    if set(after) <= _CLOSING | {''} and (not before or before[-1] in '.,!?;' or callsigns(' '.join(words[max(0, last - 14):last]))):
        return True
    first = re.split(r'(?<=[.!?])\s', text)[0]
    heard = callsigns(first)
    return len(heard) == 2 and heard[1] == call and len(first.split()) <= 14


class Evidence(IntEnum):
    NONE = 0
    WAIT = 1
    LOCK = 2
    MATCH = 3
    START = 4
    ID = 5


class DigitalWaveform(VoiceWaveform):
    pause_s = 1.
    modes = None
    native_speech = False
    wait_for_pilots = False
    hamdv = True
    report_interval = 1
    digital = True

    def evidence(self, rx, overs, recent):
        if (rx.sounding and rx.call) or any(over.text for over in overs):
            return Evidence.ID
        return Evidence.LOCK if rx.sounding or overs else Evidence.NONE

    def section(self, rx, seconds, *, absolute=False):
        return rx.section(seconds, absolute=absolute)

    def segment(self, over, own, start):
        heard = self.decode(over)
        if not len(heard.spectrum):
            return None
        signal = dict(waveform=self.name, snr_db=round(heard.snr_db, 1), text=heard.text or '',
                      grid=getattr(over, 'grid', '') or '', offset_hz=round(heard.offset), ended=bool(heard.ended))
        return Segment(np.empty(0, np.float32), own, start + heard.start, start + heard.end,
                       1., spectrum=heard.spectrum, signal=signal)

    def open_modem(self, settings, directory):
        self.open_nets(settings)
        self.modes, notices = {}, [self.notice]
        for key, cls in MODES.items():
            mode = self if key == self.name else cls()
            if mode is not self:
                try:
                    mode.open_nets(settings)
                except FileNotFoundError as exc:
                    notices.append(str(exc) if key == 'pacev1' else f'Listening without {mode.label}. {exc}')
                    continue
                notices.append(mode.notice)
            self.modes[key] = mode
        self.notice = ' '.join(filter(None, notices))
        return super().open_modem(settings, directory)

    def ear(self, longest_s: float):
        return DigitalEar(self.modes or {self.name: self}, longest_s)

    def condition(self, audio, rate, drive, *, callsign='', grid=''):
        audio = resample(audio, rate, speech.RATE)
        size = np.sqrt(np.mean(audio ** 2)) if len(audio) else 0
        if not np.isfinite(size) or size <= 1e-6:
            raise ValueError('synthesizer produced silence')
        signal = resample(self.modulate(audio * _LEVEL / size, callsign, grid), waveform.RATE, RATE)
        return at_drive(np.append(signal, np.zeros(round(_TAIL_S * RATE), np.float32)), drive).astype(np.float32)

    def callsign(self, signal) -> str:
        """The call sign in an over's text, or ''."""
        for word in signal['text'].split() if signal else ():
            try:
                return checked(word)
            except ValueError:
                pass
        return ''

    def spot(self, signal, dial, at) -> Spot:
        """A station read from its own signal, for PSKReporter: on the dial, as FreeDV reports it."""
        return Spot(self.callsign(signal), round(dial), round(at), 'decode', self.spotted,
                    signal.get('grid') or '', signal['snr_db'])

    def parse(self, language, result, candidates, own_call):
        """The text beside the voice carries a checksum, so its call sign outranks one heard spoken."""
        call = self.callsign(result.get('signal'))
        if not call or call == own_call:
            raw, over = super().parse(language, result, candidates, own_call)
            if over.de and not signs(over.de, result['text'], self.callsigns):
                over = replace(over, de='', review=(*over.review, f'{over.de} was mentioned, not given as the speaker'))
            return raw, over
        if not result['text']:
            return {}, Over(de=call, review=('no words were recognized',))
        raw, over = super().parse(language, result, list(dict.fromkeys([call, *candidates])), own_call)
        return raw, replace(over, de=call, confidence=dict(over.confidence, de=1.),
                            review=tuple(line for line in over.review if 'callsign' not in line))

    def report(self, signal) -> str:
        """The readability and strength to offer the operator for a measured signal."""
        snr = signal['snr_db']
        return f'{5 if snr >= 0 else 4 if snr >= -4 else 3}{int(np.clip(6 + snr // 4, 1, 9))}'

    def describe(self, signal) -> str:
        return ' | '.join([
            f'SNR {signal["snr_db"]:+.0f} dB', *([f'text: {signal["text"]}'] if signal.get('text') else []),
            *([signal['grid']] if signal.get('grid') else []),
            *([f'{signal["offset_hz"]:+d} Hz off tune'] if abs(signal.get('offset_hz', 0)) >= 10 else []),
            *(['the end was lost'] if not signal.get('ended', True) else [])])

    def sideband(self, dial) -> str:
        return 'USB'

    def emission_edges(self, dial):
        return keyed_hz(self.name)


class RadeV2Waveform(DigitalWaveform):
    name = 'radev2'
    label = 'RADE V2'
    spotted = 'FREEDV'
    hamdv = False
    wait_for_pilots = True
    report_interval = 5
    designator = '965HJ2E'
    symbols = waveform

    @staticmethod
    def net_path(settings):
        return weights.found(place(settings.freedv_nets))

    def open_nets(self, settings):
        nets = load(place(settings.freedv_nets))
        try:
            code = checks.code(nets)
        except ValueError as exc:
            code, self.notice = None, f'{exc}. Call signs come from the speech alone.'
        self.receiver, self.sender = Receiver(nets, code), Sender(nets, code)

    def ear(self, longest_s):
        if self.modes is None:
            return Ear(self.receiver, longest_s)
        return super().ear(longest_s)

    def listener(self, longest_s):
        return Listener(self.receiver, longest_s)

    def decode(self, over):
        return over

    def transmitter(self, drive, *, callsign, grid, compression):
        from .streaming import Rade
        return Rade(self.sender, drive, callsign)

    def modulate(self, audio, callsign, grid):
        quiet = lambda seconds: np.zeros(round(seconds * speech.RATE))
        audio = np.concatenate([quiet(_BEFORE_S), audio, quiet(_AFTER_S)])
        audio += np.random.default_rng(0).normal(0, 3e-5, len(audio))      # true silence is no speech at all
        return self.sender.send(audio, callsign).real

    def logged(self, dial) -> dict:
        return dict(mode='DIGITALVOICE', submode='FREEDV')


class FramedWaveform(DigitalWaveform):
    def section(self, rx, seconds, *, absolute=False):
        over = rx.section(seconds)

        def read():
            heard = self.decode(over)
            return (heard.start if absolute else heard.start - over.start), heard.spectrum
        return read

    def decode(self, over):
        return self.receiver.decode(over)

    def modulate(self, audio, callsign, grid):
        frame = speech.RATE * 120 // 1000
        blocks = np.pad(audio, (0, -len(audio) % frame)).reshape(-1, frame)
        pauses = np.mean(blocks ** 2, axis=1) < .003 ** 2
        return self.sender.send(audio, callsign, grid[:4] or None, pauses=pauses, **self.options)

    def logged(self, dial):
        return dict(mode='DIGITALVOICE', comment=self.label)


class NoraV2Waveform(FramedWaveform):
    options = {}
    name = 'norav2'
    label = 'NORA V2'
    spotted = 'NORAV2'
    designator = '800HJ2E'
    symbols = nora

    @staticmethod
    def net_path(settings):
        return weights.nora_path()

    def open_nets(self, settings):
        nets = weights.load(self.net_path(settings))
        tables = Tables()
        self.receiver = receiver.Receiver(tables, nets)
        self.sender = sender.Sender(tables, nets)

    def listener(self, longest_s):
        return live.Listener(self.receiver.tables, longest_s=longest_s)

    def evidence(self, rx, overs, recent):
        if (rx.sounding and rx.call) or any(over.call for over in overs):
            return Evidence.ID
        if not rx.sounding:
            return Evidence.NONE
        # RADE can match both the NORA start and its pilot comb. Let the
        # two symbol clocks separate before accepting that lock.
        if rx.duration < 1.5:
            return Evidence.WAIT
        if recent is None:
            return Evidence.NONE
        samples = recent(rx.duration)
        if _prefix(samples, nora) > 1.8 * _prefix(samples, waveform) and rx.pilots_match:
            return Evidence.MATCH
        return Evidence.NONE

    def transmitter(self, drive, *, callsign, grid, compression):
        from .streaming import Nora
        return Nora(self.sender, drive, callsign, grid)


class PaceV1Waveform(FramedWaveform):
    name = 'pacev1'
    label = 'PACE V1'
    spotted = 'PACEV1'
    designator = '600HJ2E'
    report_interval = 2
    options = dict(closing_grid=True)

    @staticmethod
    def net_path(settings):
        return weights.pace_path()

    def open_nets(self, settings):
        nets = weights.load(self.net_path(settings))
        self.receiver = PaceReceiver(nets)
        self.sender = PaceSender(nets)

    def listener(self, longest_s):
        return PaceListener(longest_s=longest_s)

    def evidence(self, rx, overs, recent):
        if (rx.sounding and rx.call) or any(over.call for over in overs):
            return Evidence.ID
        if rx.has_start or any(over.ended for over in overs):
            return Evidence.START
        if not rx.pilots_match:
            return Evidence.NONE
        return Evidence.MATCH if rx.confined else Evidence.LOCK

    def transmitter(self, drive, *, callsign, grid, compression):
        from .streaming import Pace
        return Pace(self.sender, drive, callsign, grid)


MODES = {mode.name: mode for mode in (RadeV2Waveform, NoraV2Waveform, PaceV1Waveform)}
DIGITAL = {name: mode.label for name, mode in MODES.items()}


def net_paths(settings, chosen):
    """The nets of the chosen mode, and of each other mode that has them."""
    paths = {chosen: MODES[chosen].net_path(settings)}
    for name in MODES.keys() - {chosen}:
        try:
            paths[name] = MODES[name].net_path(settings)
        except FileNotFoundError:
            pass
    return paths


def _prefix(samples, symbols):
    """Strength of the repeated prefix at a fixed phase of this symbol clock."""
    gap, period, width = symbols.USEFUL, symbols.SYMBOL, symbols.PREFIX
    n = (len(samples) - gap) // period * period
    if n <= 0:
        return 0.
    a, b = samples[:n], samples[gap:gap + n]

    def moving(x):
        folded = x.reshape(-1, period).sum(0)
        return np.convolve(np.r_[folded, folded[:width - 1]], np.ones(width), 'valid')

    energy = moving((abs(a) ** 2 + abs(b) ** 2) / 2)
    match = moving(a.conj() * b) / (energy + 1e-6 * energy.max() + 1e-30)
    return abs(match).max()


class DigitalEar:
    """All listeners share one conversion and compete on the same signal history."""

    def __init__(self, modes, longest_s):
        self.modes = modes
        self.play = None
        self._longest = longest_s
        self._chain = ReceiveChain()
        self._recent = deque()
        self._size = self._samples = 0
        self._listeners = {}
        self._origin = {}
        self._winner = self._own = None
        self._strength = Evidence.NONE
        self._next_vote = 0
        self._at = 0.
        self._next_play = 0
        for name in modes:
            self._reset(name)

    def _reset(self, name):
        self._listeners[name] = self.modes[name].listener(self._longest)
        self._origin[name] = self._samples / waveform.RATE

    @property
    def receiving(self):
        return any(getattr(rx, 'doubtful', rx.sounding) for rx in self._listeners.values())

    @property
    def signal(self):
        if not self._winner:
            return None
        rx = self._listeners[self._winner]
        snr = rx.snr_db
        if snr is None:
            return None
        signal = dict(waveform=self._winner, snr_db=round(snr, 1),
                      offset_hz=round(rx.offset_hz), text=getattr(rx, 'call', '') or '',
                      grid=getattr(rx, 'grid', '') or '')
        if self.modes[self._winner].native_speech and self._strength == Evidence.LOCK:
            signal['tentative'] = True
        return signal

    @property
    def duration(self):
        return self._listeners[self._winner].duration if self._winner else 0.

    def section(self, seconds):
        return self.modes[self._winner].section(self._listeners[self._winner], seconds)

    def _history(self, seconds):
        self._next_vote = self._samples + waveform.RATE // 5
        return np.concatenate(self._recent)[-round(seconds * waveform.RATE):]

    def feed(self, audio, own, at):
        if len(audio) > BLOCK:
            out = []
            for i in range(0, len(audio), BLOCK):
                piece = audio[i:i + BLOCK]
                out.extend(self.feed(piece, own, at - (len(audio) - i - len(piece)) / RATE))
            return out
        self._own, self._at = own, at
        samples = self._chain.block(audio)
        self._recent.append(samples)
        self._size += len(samples)
        self._samples += len(samples)
        while self._size - len(self._recent[0]) >= 3 * waveform.RATE:
            self._size -= len(self._recent.popleft())
        results = {name: rx.feed(samples) for name, rx in self._listeners.items()}
        return self._choose(results)

    def finish(self):
        return self._choose({name: rx.finish() for name, rx in self._listeners.items()})

    def _choose(self, results):
        best = self._strength
        waiting = False
        name = self._winner
        recent = self._history if self._samples >= self._next_vote else None
        for key, rx in self._listeners.items():
            if not rx.sounding and not results[key]:
                continue
            strength = self.modes[key].evidence(rx, results[key], None if key == self._winner else recent)
            if strength == Evidence.WAIT:
                waiting = True
            elif strength > best or strength == best and key == self._winner:
                name, best = key, strength
        if not name or (waiting and not self._winner and self.modes[name].wait_for_pilots
                        and best == Evidence.LOCK and not results[name]):
            return []
        if self._winner and name != self._winner and self.play:
            self.play(None)
            self._next_play = 0
        self._winner, self._strength = name, best
        if self.play and not self._own and self.modes[name].native_speech:
            for block in self._listeners[name].drain():
                self.play(block)
            if results[name]:
                self.play(None)
        playing = self.play and not self._own and not self.modes[name].native_speech
        if not results[name] and self._listeners[name].sounding:
            if playing and self.duration >= 1. and self._samples >= self._next_play:
                # Let the speaker worker decode only the winning listener's history.
                history = 3. if self._next_play else 8.
                self.play(self.modes[name].section(self._listeners[name], history, absolute=True))
                self._next_play = self._samples + waveform.RATE // 2
            return []
        start = self._at - self._samples / waveform.RATE + self._origin[name]
        segments = [part for over in results[name]
                    if (part := self.modes[name].segment(over, self._own, start)) is not None]
        if playing:
            for part in segments:
                self.play((part.started - start, part.spectrum))
            self.play(None)
        self._next_play = 0
        for other in self.modes:
            if other != name:
                self._reset(other)
        self._winner = None
        self._strength = Evidence.NONE
        self._next_vote = 0
        self._recent.clear()
        self._size = 0
        return segments
