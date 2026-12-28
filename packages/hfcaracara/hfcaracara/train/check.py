# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""How well nets receive FreeDV's sender, and are received by FreeDV's receiver, on speech they never heard."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert, resample_poly

from hfmodem.bateleur.sim import channel
from hfmodem.caracara import speech
from hfmodem.caracara.receiver import Receiver
from hfmodem.caracara.sender import Sender
from hfmodem.caracara.waveform import CARRIERS, FRAME_VALUES, RATE, SYMBOL, demodulate, modulate

from .recordings import FRAMES, SAMPLES, Recording, heard, overs

CONDITIONS = [(snr, preset) for snr in (13, 5, -3) for preset in ('awgn', 'poor')]
_LEAD = RATE // 2
_SLIPS = range(-3, 4)


@dataclass(frozen=True)
class Score:
    share: float            # of the frames sent, that were received
    sound: float = np.nan   # dB, between the strengths of the bands of the voice
    pitch: float = np.nan   # share of voiced rows with the pitch more than 5% wrong
    text: float = np.nan    # share of the text channel's bits received wrong

    def __str__(self) -> str:
        if not self.share:
            return f'{"nothing received":>30}'
        text = '' if np.isnan(self.text) else f'{self.text:7.1%}'
        return f'{self.share:7.0%}{self.sound:6.1f} dB{self.pitch:7.1%}{text:>8}'


def compared(got: np.ndarray, wanted: np.ndarray) -> tuple[float, float, float]:
    """Mean square difference of the bands in dB, voiced rows, and those of them off in pitch."""
    got, wanted = got.reshape(-1, speech.SHAPE + 2), wanted.reshape(-1, speech.SHAPE + 2)
    shape = 100 * ((got - wanted)[:, :speech.SHAPE] ** 2).sum(1).mean() / speech.SHAPE
    voiced = wanted[:, -1] > 0
    off = np.abs((got - wanted)[:, speech.SHAPE]) > np.log2(1.05)
    return shape, voiced.sum(), (off & voiced).sum()


def _total(parts: list[tuple[int, float, float, float, float]], sent: int) -> Score:
    if not parts:
        return Score(0.)
    frames, shape, voiced, off, wrong = np.array(parts).T
    return Score(frames.sum() / sent, np.sqrt(np.average(shape, weights=frames)),
                 off.sum() / max(1, voiced.sum()), wrong.sum() / frames.sum())


def _carried(signal: np.ndarray, snr: float, preset: str, seed: int) -> np.ndarray:
    """Through an HF channel, and back to complex samples."""
    sound = resample_poly(np.pad(signal, (_LEAD, _LEAD)).real, 6, 5)
    return hilbert(resample_poly(channel(sound, snr_db=snr, preset=preset, seed=seed), 5, 6))


def receiving(receiver: Receiver, sent: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
              snr: float, preset: str) -> Score:
    """`sent` holds what FreeDV's sender sent, and the features and bits it sent it for."""
    parts = []
    for seed, (signal, features, bits) in enumerate(sent):
        came = _carried(signal, snr, preset, seed)
        for over, text in zip(receiver.hear(came), receiver.text_bits(came)):
            got = over.features.reshape(-1, speech.ROW)
            start = round((over.start * RATE - _LEAD) / (2 * SYMBOL))
            best = None
            for slip in _SLIPS:
                at = np.arange(len(got)) + start + slip
                on = (at >= 0) & (at < FRAMES)
                if on.sum() < 5:
                    continue
                shape, voiced, off = compared(got[on], features[at[on]])
                if best is None or shape < best[1]:
                    best = on.sum(), shape, voiced, off, ((text[on] > 0) != (bits[at[on]] > 0)).sum()
            if best:
                parts.append(best)
    return _total(parts, FRAMES * len(sent))


def sending(sender: Sender, hear: Callable[[np.ndarray], np.ndarray], spoken: list[tuple[np.ndarray, np.ndarray]],
            snr: float, preset: str) -> Score:
    """`hear` is FreeDV's receiver, symbols to features; `spoken` holds speech and its features."""
    parts = []
    for seed, (samples, features) in enumerate(spoken):
        came = _carried(sender.send(samples), snr, preset, seed)
        got = hear(demodulate(came, _LEAD + SYMBOL * np.arange(2 * FRAMES)).reshape(FRAMES, FRAME_VALUES))
        parts.append((FRAMES, *compared(got, features), np.nan))
    return _total(parts, FRAMES * len(spoken))


def run(nets: dict[str, Mapping[str, np.ndarray]], held: list[Recording], peer, seed: int,
        say: Callable[[str], None], count: int = 8) -> None:
    """Print each of `nets` under its name, on one over from each of the first recordings, or more when they are few."""
    import torch
    pieces = [overs(recording, seed) for recording in held[:count]]
    pieces = [piece[i] for i in range(max(map(len, pieces), default=0)) for piece in pieces if i < len(piece)][:count]
    if not pieces:
        raise ValueError(f'the recordings held out for the check are shorter than {SAMPLES // speech.RATE} seconds')
    draw = np.random.default_rng(seed)
    received, spoken = [], []
    for samples in pieces:
        features = heard(speech.frames(samples))
        bits = draw.choice(np.array([-1, 1], np.float32), FRAMES)
        with torch.no_grad():
            symbols = peer.send(torch.from_numpy(features)[None], torch.from_numpy(bits)[None])[0].numpy()
        received.append((modulate(symbols.reshape(-1, len(CARRIERS))), features, bits))
        spoken.append((samples, features))

    def hear(symbols):
        with torch.no_grad():
            return peer.receive(torch.from_numpy(symbols.astype(np.complex64))[None])[0][0].numpy()

    stations = {name: (Receiver(arrays), Sender(arrays)) for name, arrays in nets.items()}
    header = '   frames   sound  pitch    text'
    for title, score in (("Receiving FreeDV's sender", lambda r, s, *c: receiving(r, received, *c)),
                         ("Received by FreeDV's receiver", lambda r, s, *c: sending(s, hear, spoken, *c))):
        say(f'\n{title}, {len(pieces)} overs of {SAMPLES // speech.RATE} s each time')
        say(' ' * 18 + ''.join(f'{name:>31}' for name in stations))
        say(' ' * 18 + header * len(stations))
        for snr, preset in CONDITIONS:
            rows = [score(*station, snr, preset) for station in stations.values()]
            path = 'steady' if preset == 'awgn' else 'fading'
            say(f'{snr:3} dB, {path:10}' + ' '.join(f'{row!s:>30}' for row in rows).rstrip())
    say('\nframes: share of the over received. sound: error in the strength of the voice in its bands.\n'
        'pitch: voiced moments more than 5% off. text: bits of the text channel received wrong.\n'
        'Signal over noise is in 3 kHz. Fading is two paths 2 ms apart, 1 Hz wide.')
