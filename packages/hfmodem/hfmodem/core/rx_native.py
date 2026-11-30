# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict, dataclass, replace
from importlib import import_module
import os
from types import MappingProxyType
import warnings

import numpy as np


PYTHON_REFERENCE = 'python-reference'
NATIVE_P1 = 'native-p1-v1'
RESERVED_ARITHMETIC_IDS = ('p1-f32-scalar-h32-v1', 'p1-f32-neon-h32-v1')


@dataclass(frozen=True)
class ArithmeticIdentity:
    arithmetic_id: str
    sample_type: str
    hann_type: str
    statistics_type: str
    fma_policy: str
    reduction_order: str
    oscillator: str
    rebase: str
    sqrt: str
    live_fft: str
    denormal_mode: str
    implementation: str
    parity: str
    admitted: bool = False


def _identity(kind):
    return ArithmeticIdentity(
        arithmetic_id=f'p1-f32-{kind}-h64-v1',
        sample_type='f32', hann_type='f64', statistics_type='f64',
        fma_policy='separate multiply/add; no contraction',
        reduction_order='sequential f32 TwoSum within absolute blocks of 8 and block '
                        'prefixes; corrected block difference then left/right endpoints; '
                        'read compares f64 re*re + im*im of f32 sums; Hann sequential f64 48-sample rectangular sums, '
                        '20 fixed rotations per frame, three-term factorisation, magnitude median',
        oscillator='tones: reduced rational absolute phase; f64 sin_cos rounded to f32; '
                   'Hann: exact rational block-local f64 sin_cos tables',
        rebase='tones: absolute sample multiples of 4096; independent of input blocks; '
               'Hann: fresh local phase per 48-sample block, fixed frame-relative rotations',
        sqrt='Rust f32::sqrt / f64::sqrt; no reciprocal estimate',
        live_fft='f64 mixed-radix, prime Bluestein convolution, scalar RustFFT leaves <=256 points; fixed enumeration, no replay',
        denormal_mode=('IEEE gradual underflow; FTZ/DAZ disabled; AArch64 FPCR.FZ=0 / '
                       'ARMv7 FPSCR.FZ=0 required; round-to-nearest ties-even' if kind == 'scalar' else
                       'AArch64: IEEE gradual underflow, FPCR.FZ=0, FTZ/DAZ disabled; ARMv7: '
                       'Advanced SIMD flushes subnormal operands and nonzero results tiny before rounding to signed zero, '
                       'scalar VFP sqrt remains gradual; FPSCR.FZ=0 required; round-to-nearest ties-even'),
        parity=('diagnostic reference; signed zero follows sequential IEEE operations' if kind == 'scalar' else
                'AArch64: bit-identical to scalar for all accepted finite inputs; ARMv7: '
                'bit-identical unless a SIMD operand is subnormal or a nonzero result is tiny before rounding; flushing differences '
                'may propagate to normal values and decisions; signed zero follows the same operation order'),
        implementation=('scalar f32 P1 tones and original-grid reads (ARMv7 uses scalar VFP); frame-local f64 symmetric Hann profile; receiver '
                        'not implemented' if kind == 'scalar' else
                        'NEON f32 P1 tones (mark.re, mark.im, space.re, space.im); frame-local f64 symmetric Hann profile; receiver not implemented'))


PLAIN_ARITHMETIC_ID = "p1-f32-scalar-h64-single-plan-v1"
_PLAIN_IDENTITY = replace(_identity("scalar"), arithmetic_id=PLAIN_ARITHMETIC_ID,
    live_fft="pinned scalar RustFFT f64; checkpoints between complete transforms; no replay")

LIVE_ARITHMETIC_ID = "p1-f32-scalar-h64-ct-bluestein-v1"
_LIVE_IDENTITY = replace(_identity("scalar"), arithmetic_id=LIVE_ARITHMETIC_ID,
    live_fft="scalar RustFFT f64 sub-plans <=2048; four-step Cooley-Tukey, Bluestein power-of-two convolution; forward per-length sin_cos tables; fixed traversal; no replay")

ARITHMETIC_IDENTITIES = MappingProxyType({
    record.arithmetic_id: record for record in (_identity('scalar'), _identity('neon'), _PLAIN_IDENTITY, _LIVE_IDENTITY)
})
DEFAULT_ARITHMETIC_ID = 'p1-f32-scalar-h64-v1'


def resolve_backend(value=None, *, allow_unadmitted=False):
    if value is None:
        value = os.environ.get('HFMODEM_RX_BACKEND', 'auto')
    if value in ('auto', PYTHON_REFERENCE):
        return PYTHON_REFERENCE
    if value != NATIVE_P1:
        raise ValueError(f'unknown receive backend {value!r}')
    if allow_unadmitted:
        return NATIVE_P1
    warnings.warn('native-p1-v1 is not admitted for live reception; '
                  'using python-reference; test/perf entry points must explicitly '
                  'set allow_unadmitted=True', RuntimeWarning, stacklevel=2)
    return PYTHON_REFERENCE


def owned_buffer(audio, length, *, start=0, backend=None, allow_unadmitted=False,
                 arithmetic_id=DEFAULT_ARITHMETIC_ID):
    selected = resolve_backend(backend, allow_unadmitted=allow_unadmitted)
    if selected != NATIVE_P1:
        raise RuntimeError('owned receive buffers require experimental native-p1-v1')
    expected = ARITHMETIC_IDENTITIES.get(arithmetic_id)
    if expected is None:
        raise ValueError(f'unknown or reserved arithmetic identity {arithmetic_id!r}')
    native = import_module('._dsp', __package__)
    if native.rx_arithmetic_identity(arithmetic_id) != asdict(expected):
        raise RuntimeError('native receive arithmetic identity mismatch')
    return native.RxOwnedBuffer(audio, length, start, arithmetic_id)


def tone_bank(capacity, *, start=0, mark=1400., space=1600., backend=None,
              allow_unadmitted=False, arithmetic_id=DEFAULT_ARITHMETIC_ID):
    selected = resolve_backend(backend, allow_unadmitted=allow_unadmitted)
    if selected != NATIVE_P1:
        raise RuntimeError('tone preparation requires experimental native-p1-v1')
    if arithmetic_id not in ARITHMETIC_IDENTITIES:
        raise ValueError(f'unknown or reserved arithmetic identity {arithmetic_id!r}')
    native = import_module('._dsp', __package__)
    if native.rx_arithmetic_identity(arithmetic_id) != asdict(ARITHMETIC_IDENTITIES[arithmetic_id]):
        raise RuntimeError('native receive arithmetic identity mismatch')
    frequencies = [float(f).as_integer_ratio() for f in (mark, space)]
    return _ToneBank(native.RxP1Tones(start, capacity, frequencies, arithmetic_id),
                     mark, space, arithmetic_id)


class _ToneBank:
    def __init__(self, native, mark, space, arithmetic_id):
        self.arithmetic_id = arithmetic_id
        self._native = native
        self.frequencies = (mark, space)
        self.native_ns = 0

    @property
    def support(self):
        return self._native.start, self._native.end

    @property
    def allocated_bytes(self):
        return self._native.allocated_bytes

    def push(self, audio, *, start=None):
        owned = owned_buffer(audio, len(audio), start=self.support[1] if start is None else start,
                             backend=NATIVE_P1, allow_unadmitted=True, arithmetic_id=self.arithmetic_id)
        self.native_ns += self._native.push(owned)

    def series(self, sps, *, start=None, length=None, pad=False):
        start = self.support[0] if start is None else start
        length = self.support[1] - start if length is None else length
        record = self._native.series(start, length, sps, pad)
        self.native_ns += record.pop('native_ns')
        tones = _Tones(record, self.frequencies)
        tones._source_bank = self
        tones._geometry = (start, length, sps, pad)
        return tones


class _Tones:
    def __init__(self, record, frequencies):
        self.sums = np.frombuffer(record.pop('sums'), np.complex64).reshape(-1, 2).T
        self.magnitudes = np.frombuffer(record.pop('magnitudes'), np.float32).reshape(-1, 2).T
        self.powers = np.frombuffer(record.pop('powers'), np.float32).reshape(-1, 2).T
        self.mark, self.space = self.magnitudes
        self.env = self.mark.astype(np.float64)
        self.env += self.space
        self.n = self.mark.size
        self.frequencies = frequencies
        self.metadata = record

    @property
    def starts(self):
        start = self.metadata['support'][0]
        return np.arange(self.n, dtype=np.int64) + start

    @property
    def allocated_bytes(self):
        return self.sums.nbytes + self.magnitudes.nbytes + self.powers.nbytes + self.env.nbytes

    def fits(self, starts, sps, nbits):
        if sps <= 0 or nbits < 0:
            raise ValueError('invalid symbol geometry')
        starts = np.asarray(starts)
        if starts.dtype.kind not in 'iu':
            raise ValueError('starts must be integer sample indices')
        last = (nbits - 1) * sps
        return (starts >= 0) & (starts < self.n - last)

    def read(self, starts, sps, n, invert):
        starts = np.asarray(starts)
        if starts.ndim != 1 or n < 0 or not np.all(self.fits(starts, sps, n * 8)):
            raise ValueError('read outside tone series')
        idx = starts.astype(np.int64)[:, None] + np.arange(n * 8) * sps
        def power(tone):
            result = self.sums[tone].real[idx].astype(np.float64)
            np.square(result, out=result)
            imag = self.sums[tone].imag[idx].astype(np.float64)
            np.square(imag, out=imag)
            result += imag
            return result
        bits = (power(0) > power(1)) ^ invert
        return bits.reshape(starts.size, n, 8).astype(np.uint8) @ (1 << np.arange(8)).astype(np.uint8)

    def at(self, samples):
        samples = np.asarray(samples)
        lo = self.metadata['support'][0]
        if samples.dtype.kind not in 'iu' or np.any(samples < lo) or np.any(samples >= lo + self.n):
            raise ValueError('sample outside tone series')
        idx = samples.astype(np.int64) - lo
        return self.sums[:, idx], self.magnitudes[:, idx], self.powers[:, idx]


def tone_pairs(audio, sps, pairs, *, start=0, backend=None, allow_unadmitted=False,
               arithmetic_id=DEFAULT_ARITHMETIC_ID):
    for mark, space in pairs:
        bank = tone_bank(len(audio), start=start, mark=mark, space=space, backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
        bank.push(audio)
        yield bank.series(sps)


def hann_bank(capacity, *, start=0, generation=0, backend=None,
              allow_unadmitted=False, arithmetic_id=DEFAULT_ARITHMETIC_ID):
    selected = resolve_backend(backend, allow_unadmitted=allow_unadmitted)
    if selected != NATIVE_P1:
        raise RuntimeError('Hann preparation requires experimental native-p1-v1')
    expected = ARITHMETIC_IDENTITIES.get(arithmetic_id)
    if expected is None:
        raise ValueError(f'unknown or reserved arithmetic identity {arithmetic_id!r}')
    native = import_module('._dsp', __package__)
    if native.rx_arithmetic_identity(arithmetic_id) != asdict(expected):
        raise RuntimeError('native receive arithmetic identity mismatch')
    return _HannBank(native.RxP1Hann(start, capacity, generation, arithmetic_id), arithmetic_id)


class _HannBank:
    def __init__(self, native, arithmetic_id):
        self._native = native
        self.arithmetic_id = arithmetic_id
        self.native_ns = 0

    @property
    def support(self):
        return self._native.start, self._native.end

    @property
    def allocated_bytes(self):
        return self._native.allocated_bytes

    def reset(self, *, start=0, generation=0):
        self._native.reset(start, generation)

    def push(self, audio, *, start=None):
        owned = owned_buffer(audio, len(audio), start=self.support[1] if start is None else start,
                             backend=NATIVE_P1, allow_unadmitted=True, arithmetic_id=self.arithmetic_id)
        self.native_ns += self._native.push(owned)

    def profile(self, *, start=None, length=None, pad=False):
        start = self.support[0] if start is None else start
        length = self.support[1] - start if length is None else length
        record = self._native.profile(start, length, pad)
        self.native_ns += record.pop('native_ns')
        return _Profile(record)


class _Profile:
    def __init__(self, record):
        self.values = tuple(np.frombuffer(record.pop(k), np.float64)
                            for k in ('p1', 'wide', 'centres'))
        self.magnitudes = np.frombuffer(record.pop('magnitudes'), np.float64).reshape(-1, 45)
        self.metadata = record

    @property
    def starts(self):
        return self.metadata['support'][0] + np.arange(self.values[0].size, dtype=np.int64) * 48

    @property
    def frequencies(self):
        return np.arange(350, 2600, 50)


def packet_read(audio, *, backend=None, allow_unadmitted=False,
                arithmetic_id=DEFAULT_ARITHMETIC_ID, observation_limit=1024):
    owned = owned_buffer(audio, len(audio), backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
    return import_module('._dsp', __package__).rx_p1_packet_read(owned, observation_limit)


def packet_memory(*, backend=None, allow_unadmitted=False):
    if resolve_backend(backend, allow_unadmitted=allow_unadmitted) != NATIVE_P1:
        raise RuntimeError('packet memory requires experimental native-p1-v1')
    return import_module('._dsp', __package__).RxP1Memory()


def packet_softs(audio, baud=100, *, backend=None, allow_unadmitted=False,
                 arithmetic_id=DEFAULT_ARITHMETIC_ID):
    owned = owned_buffer(audio, len(audio), backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
    return import_module('._dsp', __package__).rx_p1_packet_softs(owned, baud)


def expected_p1_packet(audio, memory, *, backend=None, allow_unadmitted=False,
                       arithmetic_id=DEFAULT_ARITHMETIC_ID):
    owned = owned_buffer(audio, len(audio), backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
    return memory.propose(owned)



def cs_grid(audio, positions=None, duration=.12, *, since_tx=None, baud=100,
            mark=1400., space=1600., threshold=1.4, msb_first=False, stop_first=True,
            backend=None, allow_unadmitted=False, arithmetic_id=DEFAULT_ARITHMETIC_ID):
    owned = owned_buffer(audio, len(audio), backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
    frequencies = [float(f).as_integer_ratio() for f in (mark, space)]
    record = owned.cs_grid(None if positions is None else list(positions), duration, baud,
                           frequencies, threshold, msb_first, stop_first, since_tx)
    record['frequencies'] = (mark, space)
    for row in record['trials']:
        row['scores'] = np.frombuffer(row['scores'], np.float64)
        row['starts'] = np.arange(row['bounds'][0], row['bounds'][0] + len(row['scores']),
                                  dtype=np.int64)
        row['bits'] = None if row['bits'] is None else tuple(row['bits'])
    return record


def cs_control(audio, t0, *, mode='session', backend=None, allow_unadmitted=False,
               arithmetic_id=DEFAULT_ARITHMETIC_ID):
    owned = owned_buffer(audio, len(audio), backend=backend,
                         allow_unadmitted=allow_unadmitted, arithmetic_id=arithmetic_id)
    record = owned.cs_control(t0, mode)
    for row in record['passes']:
        row['scores'] = np.frombuffer(row['scores'], np.float64)
        for a in row['attempts']:
            a['bits'] = tuple(a['bits'])
    return record

