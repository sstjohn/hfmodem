# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Hear RADE V2: overs found in a recording, each read into speech features and the text beside them."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hfmodem.core.ldpc import AccumulatorCode

from . import text
from .net import both_ways, dense
from .speech import MELS
from .sync import SPARE, Over, overs
from .waveform import CARRIERS, FRAME_VALUES, RATE, SPACING
from .weights import load

FEATURES = 20           # to each 10 ms: 18 cepstral values, pitch, voicing
_FEATURES_END = 4 * FEATURES
_STANDS_OUT = .2        # true signals 6 dB below the noise still show twice this


@dataclass(frozen=True)
class Heard:
    start: float            # seconds into the recording
    end: float
    offset: float           # Hz above nominal
    ended: bool             # the sender signed off, rather than fading out
    snr_db: float           # in 3 kHz
    text: str | None        # what the text channel said: usually a call sign
    features: np.ndarray    # vocoder features, 100 rows a second
    spectrum: np.ndarray    # log10 mel power, 100 rows a second, as a speech recognizer takes it
    grid: str | None = None


class Receiver:
    def __init__(self, weights, code: AccumulatorCode | None = None) -> None:
        """`weights` is a mapping of arrays, or an .npz file of them. Without the text channel's `code`,
        no message is read."""
        weights = load(weights)
        self._weights = {name: np.asarray(value, np.float32) for name, value in weights.items()}
        self._code = code
        self._layers = sum(name.startswith('rx.rnn.') and name.endswith('.weight_ih_l0') for name in self._weights)

    def hear(self, samples, *, read_text=True) -> list[Heard]:
        """Every over in a complex recording, 8000 samples a second, tuned within 90 Hz."""
        return [heard for over in overs(samples) if (heard := self._read(over, read_text))]

    def text_bits(self, samples) -> list[np.ndarray]:
        """The text channel's soft bits in each over, one to a frame, positive for zero."""
        return [read[0][:, _FEATURES_END] for over in overs(samples) if (read := self._outputs(over))]

    def _read(self, over: Over, read_text: bool) -> Heard | None:
        read = self._outputs(over)
        if read is None:
            return None
        out, shift = read
        return Heard(over.starts[0] / RATE, (over.starts[-1] + 160) / RATE,
                     float(np.median(over.offset)) + shift * SPACING, over.ended,
                     over.snr_db, text.decode(out[:, _FEATURES_END], self._code) if read_text else None,
                     out[:, :_FEATURES_END].reshape(-1, FEATURES), out[:, _FEATURES_END + 1:].reshape(-1, MELS))

    def _outputs(self, over: Over) -> tuple[np.ndarray, int] | None:
        """What the net makes of an over, a row to a frame, and the carrier shift it was found at."""
        aligned = self._align(over)
        if aligned is None:
            return None
        frames, shift = aligned
        level = np.sqrt((np.abs(frames) ** 2).mean()) + 1e-9
        frames = (frames / level).astype(np.complex64)
        local = np.sqrt((np.abs(frames) ** 2).mean(1, keepdims=True))
        w = self._weights
        layers = [np.tanh(dense(w, 'rx.inp', np.concatenate([frames.view(np.float32), local], 1)))]
        for i in range(self._layers):
            layers.append(both_ways(w, f'rx.rnn.{i}', layers[-1]))
        return dense(w, 'rx.out', np.maximum(dense(w, 'rx.mix', np.concatenate(layers, 1)), 0)), shift

    def _align(self, over: Over) -> tuple[np.ndarray, int] | None:
        """Frames of 28 values, by the one carrier shift and odd or even first symbol that stands out."""
        views = []
        for shift in (0, -1, 1, -2, 2):
            turn = np.exp(-2j * np.pi * shift * SPACING * over.starts / RATE)[:, None]
            at = SPARE + shift
            symbols = (over.symbols[:, at:at + len(CARRIERS)] * turn).astype(np.complex64)
            four = np.lib.stride_tricks.sliding_window_view(symbols, 4, 0).swapaxes(1, 2).reshape(-1, 4 * len(CARRIERS))
            x = np.ascontiguousarray(four).view(np.float32) / (np.sqrt((np.abs(symbols) ** 2).mean()) + 1e-9)
            for layer in ('al.net.0', 'al.net.2'):
                x = np.maximum(dense(self._weights, layer, x), 0)
            score = dense(self._weights, 'al.net.4', x)[:, 0]
            for first in (0, 1):
                views.append((score[first::2].mean(), symbols[first:], shift))
        views.sort(key=lambda view: -view[0])
        (best, symbols, shift), (second, *_) = views[:2]
        if best - second < _STANDS_OUT:
            return None
        return symbols[:len(symbols) // 2 * 2].reshape(-1, FRAME_VALUES), shift
