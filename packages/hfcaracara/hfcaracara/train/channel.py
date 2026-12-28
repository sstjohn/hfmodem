# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The HF path that the nets practise on, applied to symbols so that it can be learned through."""
from __future__ import annotations

import math

import torch
from torch.nn import functional

from hfmodem.caracara.sync import SPARE
from hfmodem.caracara.waveform import CARRIERS, RATE, SPACING, SYMBOL, USEFUL

from .peer import turn

_BANDWIDTH = 3000                       # Hz, in which signal over noise is told
_WAVES = 24                             # that make one path fade
_STEADY = .3                            # of overs


def path(symbols, power, *, snr=None, spread=None, delay=None, rough: bool = False):
    """Rows of 14 carriers as they arrive, with SPARE neighbours each side.

    Two paths fade independently, `spread` Hz wide and `delay` seconds apart, under noise `snr` dB below
    `power`; what is not given is drawn for each over. A rough path adds what a receiver has to live with:
    timing and tuning a little off and wandering, crashes of static, and a steady carrier.
    """
    batch, count, _ = symbols.shape
    device = symbols.device
    draw = lambda *shape: torch.rand(*(shape or (batch, 1, 1)), device=device)
    given = lambda value: torch.full((batch, 1, 1), float(value), device=device)
    symbols = functional.pad(symbols, (SPARE, SPARE))
    time = torch.arange(count, device=device)[None, :, None] * SYMBOL / RATE
    hz = SPACING * torch.arange(CARRIERS[0] - SPARE, CARRIERS[-1] + SPARE + 1, device=device)
    steady = draw() < _STEADY if spread is None else given(0) > 0
    spread = 10 ** (1.5 * draw() - 1.1) if spread is None else given(spread)
    delay = .0035 * draw() if delay is None else given(delay)
    snr = 26 * draw() - 8 if snr is None else given(snr)

    def fade():
        waves = turn(2 * math.pi * (torch.randn(batch, 1, _WAVES, device=device) * spread / 2 * time
                                    + draw(batch, 1, _WAVES)))
        return waves.sum(2, keepdim=True) / math.sqrt(2 * _WAVES)

    gain = fade() + fade() * turn(-2 * math.pi * hz * delay)
    gain = torch.where(steady, torch.ones_like(gain), gain)
    noise = (power * RATE / _BANDWIDTH / USEFUL * 10 ** (-snr / 10) / 2).sqrt()
    if rough:
        wander = lambda size: size * torch.sin(2 * math.pi * (.3 * draw() * time + draw()))
        late = .002 * (draw() - .5) + wander(.0007 * draw())
        cycles = 3 * (draw() - .5) * time + wander(.75 * draw()) + draw() + (hz - hz.mean()) * late
        gain = gain * turn(2 * math.pi * cycles)
        noise = noise * (1 + 5 * (draw(batch, count, 1) < .01) * (draw() < .3))
        place = torch.randint(len(hz), (batch, 1, 1), device=device) == torch.arange(len(hz), device=device)
        carrier = (draw() < .15) * place * draw() * torch.as_tensor(power, device=device).sqrt()
        symbols = symbols * gain + carrier * turn(2 * math.pi * (50 * draw() * time + draw()))
    else:
        symbols = symbols * gain
    return symbols + noise * torch.complex(torch.randn_like(symbols.real), torch.randn_like(symbols.real))
