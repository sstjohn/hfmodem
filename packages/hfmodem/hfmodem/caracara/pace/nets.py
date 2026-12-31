# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Speech at 16 kHz, one row of 14 phases per 30 ms."""

import numpy as np

from ..nora import nets
from .waveform import VALUES


class Encoder(nets.Encoder):
    width = VALUES
    mode = 'PACE V1'

    @staticmethod
    def normalize(values):
        return np.exp(1j * np.angle(values))


class Decoder(nets.Decoder):
    width = VALUES
    mode = 'PACE V1'
