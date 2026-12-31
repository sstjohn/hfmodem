# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np

from .nets import Encoder
from .waveform import VALUES, cells, modulate


class Sender:
    def __init__(self, encoder):
        self.encoder = encoder if callable(encoder) else Encoder(encoder)

    def send(self, speech, call=None, grid=None, *, peak_db=1., pauses=None, **options):
        values = np.asarray(self.encoder(speech))
        if values.ndim != 2 or values.shape[1] != VALUES:
            raise ValueError('expected 14 complex values per 30 ms')
        values = np.pad(values, ((0, -len(values) % 4), (0, 0)))
        if pauses is None and len(speech) == len(values) * 480:
            power = np.mean(np.asarray(speech, float).reshape(-1, 1920) ** 2, axis=1)
            pauses = power <= power.max(initial=0.) * .001
        return modulate(cells(values, call, grid, pauses=pauses, **options), peak_db=peak_db)
