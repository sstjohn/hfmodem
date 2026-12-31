# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Waveform adapters for a shared contact session. Imports are lazy."""
from dataclasses import replace

from .frame import reconcile


class VoiceWaveform:
    name = 'voice'
    designator = '2K40J3E'
    spoken = True
    digital = False
    #: What the operator should know about the modem once it is open.
    notice = ''
    #: Seconds left after the other station's over, by a waveform that shows when it ends.
    pause_s = None

    def __init__(self):
        from hfmodem.macagua import script
        self.codec = script

    def open_modem(self, settings, directory):
        from hfmodem.macagua.speech import Speech
        return Speech(settings, directory)

    def receive_chain(self):
        from hfmodem.macagua.chain import ReceiveChain
        return ReceiveChain()

    def transmitter(self, drive, *, callsign, grid, compression):
        """One over. push(mono_16k) and finish() return mono 48 kHz blocks at drive."""
        from .streaming import SSB
        return SSB(drive, compression)

    def condition(self, audio, rate, drive, *, compression='soft'):
        from hfmodem.macagua.chain import transmit
        return transmit(audio, rate, drive, compression=compression)

    def callsigns(self, text):
        from hfmodem.macagua.phonetics import callsigns
        return callsigns(text)

    def parse(self, language, result, candidates, own_call):
        try:
            raw, failure = language.extract(result['text'], own_call, candidates), ()
        except RuntimeError as exc:         # the words stand, and what they say outright is found without a model
            raw, failure = {}, (str(exc),)
        over = reconcile(raw, candidates, own_call, result['probability'], result['text'])
        return raw, replace(over, review=over.review + failure)

    def silence_s(self, default):
        return default

    def logged(self, dial):
        return dict(mode='SSB', submode=self.sideband(dial or 10_000_000))

    def sideband(self, dial):
        return 'LSB' if dial < 10_000_000 else 'USB'

    def emission_edges(self, dial):
        return (-2700, -300) if self.sideband(dial) == 'LSB' else (300, 2700)


def select_waveform(name='voice', wpm=20., tone=700.):
    if name == 'voice':
        return VoiceWaveform()
    if name == 'cw':
        from hfmodem.merlin.modem import CwWaveform
        return CwWaveform(wpm, tone)
    from .digital_voice import MODES
    if name in MODES:
        return MODES[name]()
    raise ValueError(f"waveform must be voice, {', '.join(MODES)} or cw")
