# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np

from ..receiver import Heard
from .live import Listener, Over
from .nets import Decoder
from .waveform import RATE


class Receiver:
    def __init__(self, decoder):
        self.decoder = decoder if callable(decoder) else Decoder(decoder)

    def hear(self, samples, *, read_text=True) -> list[Heard]:
        listener = Listener()
        return [self.decode(over, read_text=read_text) for over in listener.feed(samples) + listener.finish()]

    def decode(self, over: Over, *, read_text=True) -> Heard:
        frames = over.frames
        values = np.concatenate([f.values for f in frames])
        snr = np.concatenate([f.log_snr for f in frames])
        features, spectrum = self.decoder(values, snr)
        offset = float(np.median([f.offset for f in frames]))
        level = float(np.median([f.snr_db for f in frames]))
        return Heard(max(0, frames[0].sample) / RATE, over.end, offset, over.ended, level,
                     over.call if read_text else None, features, spectrum, over.grid if read_text else None)
