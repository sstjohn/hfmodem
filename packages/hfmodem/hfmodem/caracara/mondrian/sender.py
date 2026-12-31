# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np

from .nets import Encoder
from .waveform import VALUES, cells, modulate


class Sender:
    def __init__(self, encoder):
        self.encoder = encoder if callable(encoder) else Encoder(encoder)

    def send(self, speech, call=None, grid=None, *, peak_db=1.) -> np.ndarray:
        values = np.asarray(self.encoder(speech))
        if values.ndim != 2 or values.shape[1] != VALUES:
            raise ValueError('expected 44 complex values per 30 ms')
        values = np.pad(values, ((0, -len(values) % 4), (0, 0)))
        return modulate(cells(values, call, grid), peak_db=peak_db)
