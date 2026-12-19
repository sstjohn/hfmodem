# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from collections import OrderedDict
from types import SimpleNamespace
import hashlib
import math

import numpy as np
from scipy import fft

from hfmodem.tests.shrike.p4_channel_rng_1215 import canonical, key_for, normal
from hfmodem.tests.shrike.p4_channel_filters_1215 import (
    RATE, AnalyticFilter, Delay, coefficients, filter_receipt,
)

PRESETS = {
    'watterson-good/1': dict(delay_samples=24, spread_hz=.1),
    'watterson-moderate/1': dict(delay_samples=48, spread_hz=.5),
    'watterson-poor-midlat/1': dict(delay_samples=96, spread_hz=1.),
    'watterson-poor-f520/1': dict(delay_samples=96, spread_hz=1.5),
    'watterson-flutter/1': dict(delay_samples=24, spread_hz=10.),
}


class IndexedFIR:
    """Indexed stationary real field. Fixed 4096-point tiles, causal prehistory."""
    def __init__(self, key, h):
        self.key, self.h, self.cache = key, np.asarray(h), OrderedDict()
        self.tile = 4096
        self.nfft = fft.next_fast_len(self.tile + len(h)-1)
        self.response = fft.rfft(h, self.nfft, workers=1)

    def samples(self, start, count):
        parts = []
        while count:
            tile, offset = divmod(start, self.tile)
            if tile not in self.cache:
                x = normal(self.key, tile*self.tile-len(self.h)+1, self.tile+len(self.h)-1)
                y = fft.irfft(fft.rfft(x, self.nfft, workers=1)*self.response, self.nfft, workers=1)
                self.cache[tile] = y[len(self.h)-1:len(self.h)-1+self.tile].copy()
                if len(self.cache) > 4:
                    self.cache.popitem(last=False)
            n = min(count, self.tile-offset)
            parts.append(self.cache[tile][offset:offset+n])
            start, count = start+n, count-n
        return np.concatenate(parts) if parts else np.empty(0)


class Tap:
    """Gaussian spectrum at 32*spread Hz; linear interpolation to bus time.

    h[n] = exp(-pi²*(n/32)²), n=-96..96, normalized by ensemble energy.
    This shapes white noise with sqrt of the Gaussian power spectrum, sigma
    spread/2. No finite-record or instantaneous normalization is performed.
    """
    def __init__(self, spec, tap, *, spread=None, component=None):
        self.spread = PRESETS[spec.model]['spread_hz'] if spread is None else spread
        self.rate = 32*self.spread
        self.stride = round(RATE/self.rate)
        h = np.exp(-np.pi**2*(np.arange(-96, 97)/32)**2)
        self.h = h / np.sqrt(np.sum(h*h))
        fields = dict(root_seed_hex=spec.root_seed_hex, realization_group=spec.realization_group,
                      replicate=spec.replicate, direction=spec.direction, component=component or f'tap{tap}')
        self.keys = {q: key_for(**fields, quadrature=q) for q in ('I', 'Q')}
        self.i, self.q = (IndexedFIR(self.keys[q], self.h) for q in ('I', 'Q'))

    def native(self, start, count):
        return (self.i.samples(start, count) + 1j*self.q.samples(start, count))/np.sqrt(2)

    def samples(self, start, count):
        indices = np.arange(start, start+count, dtype=np.int64)
        lo, rem = np.divmod(indices, self.stride)
        first, last = int(lo[0]), int(lo[-1])+1
        z = self.native(first, last-first+1)
        fraction = rem/self.stride
        return z[lo-first] * (1-fraction) + z[lo-first+1] * fraction


class Channel:
    def __init__(self, model, snr, direction, *, seed='00000000000000000000000020261216',
                 replicate=0, first_path_delay=2400, noise=True):
        self.at = 0
        if model == 'identity/1':
            self.fir, self.padding = None, Delay(first_path_delay, float)
        else:
            receipt = filter_receipt()
            self.fir = AnalyticFilter()
            self.padding = Delay(first_path_delay - receipt['group_delay_samples']
                                 - receipt['processing_latency_samples'], complex)
        spec = SimpleNamespace(model=model, root_seed_hex=seed,
            realization_group='throughput-hf/1/' + model, replicate=replicate, direction=direction)
        self.taps = [Tap(spec, i) for i in range(2)] if model in PRESETS else []
        self.excess = Delay(PRESETS[model]['delay_samples'], complex) if self.taps else None
        key = key_for(root_seed_hex=spec.root_seed_hex, realization_group=spec.realization_group,
            replicate=replicate, direction=direction, component='receiver', quadrature='noise')
        self.noise = IndexedFIR(key, coefficients().real)
        gain = filter_receipt()['reference_integrals_hz']['2500']
        self.sigma = math.sqrt(.12**2 * 10**(-snr/10) * RATE / (2*gain)) if noise else 0.

    def process(self, pcm):
        if not len(pcm):
            return np.empty(0)
        z = self.padding.process(pcm if self.fir is None else self.fir.process(pcm))
        if self.taps:
            z = (self.taps[0].samples(self.at, len(pcm))*z
                 + self.taps[1].samples(self.at, len(pcm))*self.excess.process(z))/np.sqrt(2)
        out = z.real + self.noise.samples(self.at, len(pcm))*self.sigma if self.sigma else z.real.copy()
        self.at += len(pcm)
        return out


def payload(offset, count):
    out = bytearray()
    if offset < 256:
        n = min(count, 256-offset)
        out.extend(bytes(reversed(range(256)))[offset:offset+n])
        offset, count = offset+n, count-n
    while count:
        counter, skip = divmod(offset-256, 32)
        block = hashlib.sha256(canonical(dict(generator='hfinterop.payload/1', direction='B',
                                              generation=0, counter=counter))).digest()
        n = min(count, 32-skip)
        out.extend(block[skip:skip+n])
        offset, count = offset+n, count-n
    return bytes(out)
