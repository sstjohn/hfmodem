# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Decode a recording into the same speech features and spectrum as RADE V2."""
from __future__ import annotations

import numpy as np

from ..receiver import Heard
from ..speech import MELS
from .live import Listener, Over
from .nets import FEATURES, Decoder
from .tables import Tables
from .waveform import RATE


class Receiver:
    def __init__(self, tables: Tables, decoder):
        self.tables = tables
        self.decoder = decoder if callable(decoder) else Decoder(decoder)

    def hear(self, samples, *, read_text=True) -> list[Heard]:
        listener = Listener(self.tables)
        return [self.decode(over, read_text=read_text) for over in listener.feed(samples) + listener.finish()]

    def decode(self, over: Over, *, read_text=True) -> Heard:
        """Give the decoder values and log10 SNR in matching rows of 19, one per 30 ms."""
        frames, start = over.frames, over.start
        if isinstance(self.decoder, Decoder):
            start = max(0, frames[0].sample) / RATE
            if over.ended:
                # A complete sign-off has four repeats. A recording can stop between them.
                for i, frame in enumerate(frames[-4:], max(0, len(frames) - 4)):
                    if frame.kind == 'end':
                        frames = frames[:i]
                        break
        if frames:
            values = np.concatenate([frame.values for frame in frames])
            snr = np.concatenate([frame.log_snr for frame in frames])
            features, spectrum = self.decoder(values, snr)
        else:
            features = np.empty((0, FEATURES), np.float32)
            spectrum = np.empty((0, MELS), np.float32)
        offset = float(np.median([frame.offset for frame in over.frames]))
        level = float(np.median([frame.snr_db for frame in over.frames]))
        return Heard(start, over.end, offset, over.ended, level, over.call if read_text else None, features, spectrum, over.grid if read_text else None)
