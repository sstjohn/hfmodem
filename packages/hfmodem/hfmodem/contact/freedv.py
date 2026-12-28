# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Speech over FreeDV: macagua's voice and words, carried by caracara's RADE V2."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import firwin, upfirdn

from hfmodem.caracara import checks, speech, waveform
from hfmodem.caracara.live import Listener
from hfmodem.caracara.receiver import Receiver
from hfmodem.caracara.sender import Sender
from hfmodem.caracara.weights import load, place
from hfmodem.core.levels import at_drive
from hfmodem.core.occupied import keyed_hz

from .audio import RATE, Segment, resample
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
        return None if snr is None else dict(snr_db=round(snr, 1))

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


class FreedvWaveform(VoiceWaveform):
    name = 'freedv'
    designator = '965HJ2E'
    pause_s = 1.

    def open_modem(self, settings, directory):
        nets = load(place(settings.freedv_nets))
        try:
            code = checks.code(nets)
        except ValueError as exc:
            code, self.notice = None, f'{exc}. Call signs come from the speech alone.'
        self.receiver, self.sender = Receiver(nets, code), Sender(nets, code)
        return super().open_modem(settings, directory)

    def ear(self, longest_s: float) -> Ear:
        return Ear(self.receiver, longest_s)

    def condition(self, audio, rate, drive, *, callsign=''):
        audio = resample(audio, rate, speech.RATE)
        size = np.sqrt(np.mean(audio ** 2)) if len(audio) else 0
        if not np.isfinite(size) or size <= 1e-6:
            raise ValueError('synthesizer produced silence')
        quiet = lambda seconds: np.zeros(round(seconds * speech.RATE))
        audio = np.concatenate([quiet(_BEFORE_S), audio * _LEVEL / size, quiet(_AFTER_S)])
        audio += np.random.default_rng(0).normal(0, 3e-5, len(audio))      # true silence is no speech at all
        signal = resample(self.sender.send(audio, callsign).real, waveform.RATE, RATE)
        return at_drive(np.append(signal, np.zeros(round(_TAIL_S * RATE), np.float32)), drive).astype(np.float32)

    def callsign(self, signal) -> str:
        """The call sign in an over's text, or ''."""
        for word in signal['text'].split() if signal else ():
            try:
                return checked(word)
            except ValueError:
                pass
        return ''

    def parse(self, language, result, candidates, own_call):
        """The text beside the voice carries a checksum, so its call sign outranks one heard spoken."""
        call = self.callsign(result.get('signal'))
        if not call or call == own_call:
            return super().parse(language, result, candidates, own_call)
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
            *([f'{signal["offset_hz"]:+d} Hz off tune'] if abs(signal.get('offset_hz', 0)) >= 10 else []),
            *(['the end was lost'] if not signal.get('ended', True) else [])])

    def logged(self, dial) -> dict:
        return dict(mode='DIGITALVOICE', submode='FREEDV')

    def sideband(self, dial) -> str:
        return 'USB'

    def emission_edges(self, dial):
        return keyed_hz(self.name)
