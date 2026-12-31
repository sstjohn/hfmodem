# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Speech at 16 kHz, one row of 44 complex values per 30 ms."""

from ..nora import nets
from .waveform import VALUES


class Encoder(nets.Encoder):
    width = VALUES
    mode = 'Mondrian'


class Decoder(nets.Decoder):
    width = VALUES
    mode = 'Mondrian'
