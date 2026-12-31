# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Adapt a speech encoder to the 8 kHz waveform."""
from __future__ import annotations

import numpy as np

from .nets import Encoder
from .tables import Tables
from .waveform import cells, modulate


class Sender:
    def __init__(self, tables: Tables, encoder):
        self.tables = tables
        self.encoder = encoder if callable(encoder) else Encoder(encoder)

    def send(self, speech, call: str, grid=None, *, pauses=None) -> np.ndarray:
        """The encoder returns one row of 19 complex numbers per 30 ms of speech."""
        values = np.asarray(self.encoder(speech))
        if values.ndim != 2 or values.shape[1] != 19:
            raise ValueError('expected 19 complex values per 30 ms')
        values = np.pad(values, ((0, -len(values) % 4), (0, 0)))
        return modulate(cells(self.tables, values, call, grid, pauses=pauses))
