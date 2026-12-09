# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Private-buffer P3 arithmetic; packet and receiver decisions stay in Python."""
from functools import lru_cache
import os
import sys

import numpy as np

try:
    from ..core import _dsp
except ImportError:
    _dsp = None


def available(kernel, backend='auto'):
    if backend not in ('auto', 'python', 'native'):
        raise ValueError(f'unknown P3 backend {backend!r}')
    present = _dsp is not None and hasattr(_dsp, kernel) and os.environ.get('HFMODEM_NATIVE') != '0'
    if backend == 'native' and not present:
        raise RuntimeError(f'{kernel} native backend unavailable')
    return backend != 'python' and present


@lru_cache(maxsize=32)
def _correction_turn(hz):
    from .p3acquire import FS
    turn = np.exp((-2j * np.pi * hz / FS) * np.arange(1024))
    turn.flags.writeable = False
    return turn


def mix_correction(audio, quadrature, hz, *, backend='auto'):
    """Fuse the real mix without materializing a full-window complex carrier."""
    from . import p3acquire
    supported = all(a.dtype == np.float64 and a.ndim == 1
                    and a.flags.c_contiguous and a.flags.aligned
                    for a in (audio, quadrature))
    if not available('p3_mix_correction', backend) or not supported:
        carrier = p3acquire._carrier(hz, len(audio))
        return audio * carrier.real - quadrature * carrier.imag
    turn = _correction_turn(hz)
    blocks = np.exp((-2j * np.pi * hz / p3acquire.FS) * len(turn)
                    * np.arange((len(audio) + len(turn) - 1) // len(turn)))
    out = np.empty(len(audio))
    _dsp.p3_mix_correction(audio, quadrature, turn, blocks, out)
    return out


# The widest bank `sampled` sends native unless asked. The native sampler reads
# the history once for a tone pair but once per tone beyond that, while on macOS
# the numpy FIR is one Accelerate product whose cost barely grows with the bank:
# native wins there at two tones (81 samples: 0.06 ms against 0.18) and loses
# from six up (18 tones: 0.62 ms against 0.23). Linux keeps native at every
# width; the 2-core flight box is where it earned its place.
_NATIVE_SAMPLED_TONES = 2 if sys.platform == 'darwin' else float('inf')


@lru_cache(maxsize=32)
def _carriers(tones, fs):
    from . import rx
    return np.ascontiguousarray(np.stack([rx._carrier_turn(c, fs) for c in tones], axis=1))


class _SampledBank(dict):
    def __init__(self, tones, reference, reference_at=None):
        super().__init__(tones)
        # Header and field decisions share the same immutable source. Reusing
        # its reference avoids repeating the Python FIR for every decision.
        self.reference = lru_cache(maxsize=1)(reference)
        self.reference_at = reference_at


def _header_rotation(Z, starts, path, fs):
    """Resolve the angle at its source; a later field can put its fold anywhere."""
    from . import p3rx
    bank = Z.reference() if isinstance(Z, _SampledBank) else Z
    return p3rx._header_of_python(bank, starts, path, fs=fs).rot


def sampled(audio, tones, indices, *, origin=0, backend='auto'):
    """Sample private audio, retaining its immutable source through header decisions."""
    from . import rx, rxfront, spec
    tones = tuple(tones)
    indices = np.unique(np.asarray(indices, dtype=np.int64))
    use_native = available('p3_sampled', backend) and (
        backend == 'native' or len(tones) <= _NATIVE_SAMPLED_TONES)
    period = rxfront.FS / spec.TONE_SPACING_HZ
    supported = (audio.dtype in (np.dtype('float32'), np.dtype('float64'))
                 and audio.ndim == 1 and audio.flags.c_contiguous and audio.flags.aligned
                 and period == int(period) and len(tones) > 0)
    if not use_native or not supported:
        out = rxfront._compact_baseband_python(audio, tones, indices)
        if origin:
            for c, z in out.items():
                z.values[:] *= rx.carrier(c, rxfront.FS, origin, 1)[0]
        return out
    pulse = rxfront._matched_filter()
    extent = len(audio) + pulse.size - 1
    if np.any(indices < 0) or np.any(indices >= extent):
        raise IndexError('baseband sample outside convolution')
    values = np.empty((indices.size, len(tones)), complex)
    _dsp.p3_sampled(audio, indices, pulse, _carriers(tones, rxfront.FS), origin, values)
    if not np.isfinite(values).all():
        return sampled(audio, tones, indices, origin=origin, backend='python')
    return _SampledBank(
        {c: rxfront._SampledTone(indices, values[:, i], extent) for i, c in enumerate(tones)},
        lambda: sampled(audio, tones, indices, origin=origin, backend='python'),
        lambda at: sampled(audio, tones, at, origin=origin, backend='python'))


def _score_python(values, units, combs, orders, mode):
    from . import p3frame
    n = len(values)
    d = values[:, :, 1:] * np.conj(values[:, :, :-1])
    d /= np.abs(d) + 1e-12
    diffs = {u: d[:, i] for i, u in enumerate(units)}
    best = np.zeros(n, complex)
    vh, swapped = np.zeros(n, int), np.zeros(n, bool)
    for h, order in enumerate(orders):
        if any(c not in diffs for c in order):
            continue
        v = np.stack([diffs[c] for c in order], axis=2).reshape(n, 16)
        if mode == 'constant':
            corr = np.array([p3frame.VARIABLE_TEMPLATES.conj() @ row for row in v]) / 16
        else:
            corr = v @ p3frame.VARIABLE_TEMPLATES.conj().T / 16
        i = np.abs(corr).argmax(1)
        c = corr[np.arange(n), i]
        take = np.abs(c) > np.abs(best)
        best = np.where(take, c, best)
        vh = np.where(take, i, vh)
        swapped = np.where(take, h >= len(orders) // 2, swapped)
    if mode == 'variable':
        return np.abs(best), np.angle(best), vh, swapped
    corrs = {}
    for u in dict.fromkeys(c for comb in combs for c in comb):
        if u not in diffs:
            continue
        if mode == 'constant':
            corr = np.array([p3frame.CONSTANT_TEMPLATES.conj() @ row for row in diffs[u]])
        else:
            corr = diffs[u] @ p3frame.CONSTANT_TEMPLATES.conj().T
        corrs[u] = corr[np.arange(n), np.abs(corr).argmax(1)]
    fit, rot = None, None
    for comb in combs:
        channels = [c for c in comb if c in corrs]
        if channels:
            vals = np.stack([corrs[c] for c in channels], axis=1)
            mags = np.abs(vals)
            if mode == 'constant':
                mags = np.array([[abs(v) for v in row] for row in vals.tolist()])
                score = np.array([sum(row) for row in mags.tolist()]) / (8 * len(channels))
                unit = np.empty_like(vals)
                unit.real = vals.real / (mags + 1e-12)
                unit.imag = vals.imag / (mags + 1e-12)
            else:
                score = mags.mean(1) / 8
                unit = vals / (mags + 1e-12)
            angle = np.angle(unit.mean(1))
        else:
            score, angle = np.zeros(n), np.zeros(n)
        if fit is None:
            fit, rot = score, angle
        else:
            take = score > fit
            fit, rot = np.where(take, score, fit), np.where(take, angle, rot)
    if mode == 'tracked' and not corrs:
        return np.abs(best), np.angle(best), vh, swapped
    return fit, rot, vh, swapped


def score_samples(values, units, combs, orders, *, mode, backend='auto', gate=None, reference=None):
    """Score every candidate before any packet gate or peak suppression."""
    from . import p3frame
    use_native = available('p3_header_scores', backend)
    units = tuple(units)
    if not len(values):
        return np.empty(0), np.empty(0), np.empty(0, int), np.empty(0, bool)
    if not use_native or values.dtype != np.complex128 or not units:
        return _score_python(values, units, combs, orders, mode)
    masks = np.array([[u in comb for u in units] for comb in combs], np.uint8).reshape(-1, len(units))
    pairs = np.array([[units.index(c) for c in order] for order in orders
                      if all(c in units for c in order)], np.int64).reshape(-1, 2)
    out = np.empty((len(values), 2))
    discrete = np.empty((len(values), 2), np.int64)
    uncertain = np.empty(len(values), np.uint8)
    variable_only = mode == 'variable' or (mode == 'tracked' and not masks.any())
    _dsp.p3_header_scores(np.ascontiguousarray(values), masks, pairs,
                          p3frame.CONSTANT_TEMPLATES, p3frame.VARIABLE_TEMPLATES,
                          variable_only, out, discrete, uncertain)
    fit, rot = out[:, 0], out[:, 1]
    vh, swapped = discrete[:, 0], discrete[:, 1].astype(bool)
    # Roundoff must not choose a gate, codeword or cluster winner.
    gates = (.8, .9) if gate is None else (gate,)
    for threshold in gates:
        uncertain |= np.abs(fit - threshold) <= 1e-10
    order = np.argsort(fit, kind='stable')
    close = np.flatnonzero(np.diff(fit[order]) <= 2e-10)
    uncertain[order[close]] = 1
    uncertain[order[close + 1]] = 1
    if gate is not None:
        uncertain &= fit >= gate - 2e-10
    rows = np.flatnonzero(uncertain)
    if rows.size:
        # A sampled native bank must also redo K1 when its roundoff can affect
        # the header decision; rerunning correlation on that bank is insufficient.
        ref_values = values if reference is None else reference()
        if mode == 'constant':
            ref = _score_python(ref_values[rows], units, combs, orders, mode)
        else:
            # The original matrix reduction depends on its batch shape.
            ref = tuple(a[rows] for a in _score_python(ref_values, units, combs, orders, mode))
        for dest, source in zip((fit, rot, vh, swapped), ref):
            dest[rows] = source
    return fit, rot, vh, swapped


def _supported(Z):
    return all(getattr(z, 'dtype', np.dtype('complex128')) == np.complex128 for z in Z.values())


def _gather(Z, units, idx, offsets=None):
    offsets = offsets or {}
    columns = []
    for unit in units:
        channel = unit[0] if isinstance(unit, tuple) else unit
        columns.append(Z[channel][idx + offsets.get(unit, 0)])
    return np.ascontiguousarray(np.stack(columns, axis=1))


def _reference_gather(Z, units, idx, offsets=None):
    if isinstance(Z, _SampledBank):
        return lambda: _gather(Z.reference(), units, idx, offsets)
    return None


def _packets(ats, scores, reference_rotations):
    from . import p3frame
    fit, rot, vh, swapped = scores
    if len(ats):
        rot = reference_rotations()
    return [p3frame.PacketHeader(int(at), int(v), float(f), float(r), bool(s))
            for at, f, r, v, s in zip(ats, fit, rot, vh, swapped)]


def header_of(Z, starts, path, *, fs=48000, backend='auto'):
    from . import p3frame, p3rx, rx, spec
    if not available('p3_header_scores', backend) or not _supported(Z):
        return p3rx._header_of_python(Z.reference() if isinstance(Z, _SampledBank) else Z,
                                     starts, path, fs=fs)
    sps = fs // 100
    delay = (rx._pulse(sps).size - 1) // 2
    starts = np.asarray(list(starts), dtype=int)
    if not starts.size:
        return None
    offsets = path.clock_offsets(sps)
    arrangements = [path.tones]
    if len(set(offsets)) > 1:
        arrangements.append(tuple(spec.CARRIER_SWAP[c] for c in path.tones))
    ats = np.repeat(starts - p3frame.DATA_OFFSET * sps, len(arrangements))
    clocks = {c: np.tile([offsets[tones.index(c)] for tones in arrangements], starts.size)
              for c in path.tones}
    idx = ats[:, None] + np.arange(9) * sps + delay
    valid = np.ones(len(ats), bool)
    for c in path.tones:
        j = idx + clocks[c][:, None]
        valid &= (j[:, 0] >= 0) & (j[:, -1] < Z[c].size)
    if not valid.any():
        return None
    ats, idx = ats[valid], idx[valid]
    values = _gather(Z, path.tones, idx, {c: clocks[c][valid, None] for c in path.tones})
    comb = tuple(c for c in p3frame.CH_CHANNELS if c in path.tones)
    reference = _reference_gather(Z, path.tones, idx,
                                  {c: clocks[c][valid, None] for c in path.tones})
    scores = score_samples(values, path.tones, [comb], [p3frame.VH_ORDER, p3frame.VH_ORDER[::-1]],
                           mode='tracked', backend=backend, reference=reference)
    # The tracked read selects one header before its caller applies a gate.
    k = int(scores[0].argmax())
    fit, rot, vh, swapped = scores
    return p3frame.PacketHeader(int(ats[k]), int(vh[k]), float(fit[k]),
                                _header_rotation(Z, starts, path, fs),
                                bool(swapped[k]))


def _peaks(ats, scores, gate, sps, reference_rotations):
    rows = np.flatnonzero(scores[0] >= gate)
    headers = _packets(ats[rows], tuple(a[rows] for a in scores),
                       lambda: reference_rotations()[rows])
    peaks = []
    for h in sorted(headers, key=lambda h: -h.fit):
        if all(abs(h.at - p.at) > sps for p in peaks):
            peaks.append(h)
    return sorted(peaks, key=lambda h: h.at)


def header_anchors(Z, span, *, fs=48000, step=None, backend='auto'):
    from . import p3frame, p3rx, rx
    if not available('p3_header_scores', backend) or not _supported(Z):
        return p3rx._header_anchors_python(Z.reference() if isinstance(Z, _SampledBank) else Z,
                                          span, fs=fs, step=step)
    sps = fs // 100
    step = step or sps // 4
    delay = (rx._pulse(sps).size - 1) // 2
    tones = tuple(Z)
    if not tones:
        return []
    last = min(Z[c].size for c in tones) - 8 * sps - delay
    stop = max(0, min(span - p3frame.DATA_OFFSET * sps - delay, last))
    ats = np.arange(0, stop, min(step, max(stop, 1)))
    if not ats.size:
        return []
    idx = ats[:, None] + np.arange(9) * sps + delay
    values = _gather(Z, tones, idx)
    scores = score_samples(values, tones, p3rx.HEADER_COMBS,
                          [p3frame.VH_ORDER, p3frame.VH_ORDER[::-1]], mode='constant', backend=backend, gate=p3rx.HEADER_FIT,
                          reference=_reference_gather(Z, tones, idx))

    def reference_rotations():
        reference = _reference_gather(Z, tones, idx)
        return _score_python(values if reference is None else reference(), tones,
                             p3rx.HEADER_COMBS,
                             [p3frame.VH_ORDER, p3frame.VH_ORDER[::-1]], 'constant')[1]

    return _peaks(ats, scores, p3rx.HEADER_FIT, sps, reference_rotations)


def vh_anchors(Z, span, *, fs=48000, step=None, backend='auto'):
    from . import p3frame, p3rx, rx, spec
    if not available('p3_header_scores', backend) or not _supported(Z):
        return p3rx._vh_anchors_python(Z.reference() if isinstance(Z, _SampledBank) else Z,
                                      span, fs=fs, step=step)
    sps = fs // 100
    step = step or sps // 4
    delay = (rx._pulse(sps).size - 1) // 2
    lead = sps // 2
    need = p3frame.DATA_OFFSET * sps + delay + lead
    n = max(0, (min(span, min(Z[c].size for c in spec.VH_CHANNELS)) - need) // step)
    if not n:
        return []
    ats = np.arange(n) * step
    idx = ats[:, None] + np.arange(9) * sps + delay
    units = tuple((c, off) for c in spec.VH_CHANNELS for off in (0, lead))
    values = _gather(Z, units, idx, {u: u[1] for u in units})
    clocks = [{}] + [{c: lead} for c in spec.VH_CHANNELS]
    orders = [tuple((c, clock.get(c, 0)) for c in order)
              for order in (spec.VH_CHANNELS, spec.VH_CHANNELS[::-1]) for clock in clocks]
    # The original VH sweep visits physical order first, whereas tracked reads
    # start with VH_ORDER. Keep its strict-update order and translate the flag.
    scores = score_samples(values, units, [], orders, mode='variable', backend=backend, gate=p3rx.VH_FIT,
                          reference=_reference_gather(Z, units, idx, {u: u[1] for u in units}))
    scores = (*scores[:3], ~scores[3] & (scores[0] > 0))

    def reference_rotations():
        reference = _reference_gather(Z, units, idx, {u: u[1] for u in units})
        return _score_python(values if reference is None else reference(), units,
                             [], orders, 'variable')[1]

    return _peaks(ats, scores, p3rx.VH_FIT, sps, reference_rotations)
