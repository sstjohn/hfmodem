# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Located SF16 robust-long observations for the shared exact LONG engine."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import p4frame, p4longdecode, p4robustlongtx

SYMBOLS = 348


def _walk(n, stride):
    return np.concatenate([np.arange(j, n, stride) for j in range(stride)])


_SYMBOL_ORDER = _walk(348, 29)
_CHECKS = {
    2: (348, 2, (0, 2, 3), tuple(range(7))),
    3: (580, 10, (0, 1, 3), (0, 1, 2, 3, 6, 8, 9, 11, 12, 15,
                            17, 18, 19, 22, 24, 25, 26, 29, 30)),
}
_CHECKS[4] = (1160, *_CHECKS[3][1:])


HEADER_KNEE, HEADER_MARGIN = .6, .2
_HEADERS = {name: np.exp(1j*np.radians(steps))
            for name, steps in p4robustlongtx.HEADER_STEPS.items()}


@dataclass(frozen=True)
class Header:
    """The best match to a robust long's header ahead of its field."""
    name: str | int
    start: int
    score: float
    margin: float

    @property
    def clear(self):
        # On 259 CRC-valid copies, 12-15 to 12-21, 257 were clear, every start
        # was the field's own, and no repeat read as a level's header.
        return self.score >= HEADER_KNEE and self.margin >= HEADER_MARGIN


def read_header(differential, starts=range(18, 25)):
    """Match the 19 steps that end at each field start."""
    best = {}
    for start in starts:
        steps = differential[max(0, start-20):start-1]
        power = np.vdot(steps, steps).real
        if not power:
            continue
        for name, header in _HEADERS.items():
            known = header[len(header)-len(steps):]
            score = float(np.vdot(known, steps).real / np.sqrt(power*len(steps)))
            if name not in best or score > best[name][0]:
                best[name] = score, start
    if not best:
        return Header('RQ', 20, 0., 0.)
    ranked = sorted(best, key=lambda name: best[name][0], reverse=True)
    score, start = best[ranked[0]]
    return Header(ranked[0], start, score, score-best[ranked[1]][0])


def find_header(steps):
    """The best header over rows of 19 differential steps, one row a start."""
    if not len(steps):
        return Header('RQ', 20, 0., 0.)
    power = np.sqrt(steps.shape[1]*np.sum(abs(steps)**2, axis=1))
    scores = {name: float(np.max((steps @ header.conj()).real/np.maximum(power, 1e-30)))
              for name, header in _HEADERS.items()}
    name = max(scores, key=scores.get)
    best = scores.pop(name)
    return Header(name, 20, best, best-max(scores.values()))


def field_members(field, levels, order=_SYMBOL_ORDER, *, label=''):
    """A located field's differential symbols at each level and weighting.

    The clock's carrier is known within a few hertz, far inside the quarter
    turn per symbol that would make another rotation possible.
    """
    magnitude = np.maximum(abs(field), 1e-30)
    unit = field/magnitude
    turned = unit[order]*np.exp(-1j*np.angle(np.mean(unit**4))/4)
    scores = np.stack((turned.real+turned.imag, turned.real-turned.imag), axis=-1).ravel()
    weights = np.repeat(magnitude[order]/np.mean(magnitude), 2)
    return tuple(p4longdecode.LongMember(p4longdecode.geometry(level), fields,
                                         weighting=weighting, label=label)
                 for level in levels
                 for weighting, fields in (('amplitude', 8*scores*weights), ('unit', 4*scores)))


@dataclass(frozen=True)
class Reception:
    frame: p4frame.Frame
    speedlevel: int
    field_start: int
    fields: np.ndarray
    syndrome_score: float
    corrected_bits: int

    @property
    def packet_symbol(self):
        return self.field_start - 20


@lru_cache(maxsize=None)
def _check_positions(speedlevel):
    """The systematic and the parity bits whose sums agree at each check."""
    D, period, pc, sc = _CHECKS[speedlevel]
    idx = np.arange(max(pc), D//period-4)[:, None]
    return idx*period-np.array(sc), D+idx-np.array(pc)


def syndrome(fields, speedlevel):
    systematic, parity = _check_positions(speedlevel)
    bits = np.asarray(fields) < 0
    odd = np.count_nonzero(bits[systematic], axis=1)+np.count_nonzero(bits[parity], axis=1) & 1
    return (len(odd)-np.count_nonzero(odd))/len(odd)


def build_members(symbols, *, starts=range(18, 25)):
    """Freeze every supported placement, turn, weighting and SL2/3 layout.

    C1 syndrome ranks work only. Each unit member is followed by its amplitude
    partner; no observation is excluded by a syndrome threshold.
    """
    raw = np.asarray(symbols, dtype=complex)
    starts = tuple(starts)
    if (raw.ndim != 1 or not np.all(np.isfinite(raw))
            or any(type(k) is not int or not 18 <= k <= 24 for k in starts)
            or len(set(starts)) != len(starts)):
        raise ValueError('finite symbols and unique starts18..24 required')
    if len(raw) < 367 or not np.any(abs(raw)):
        return ()
    differential = raw[1:] * raw[:-1].conjugate()
    unit = differential / np.maximum(abs(differential), 1e-30)
    phase = np.exp(-1j*np.angle(np.mean(unit**4))/4)
    pairs = []
    for start in starts:
        if start + SYMBOLS > len(differential):
            continue
        observed = differential[start:start + SYMBOLS]
        data = unit[start:start + SYMBOLS][_SYMBOL_ORDER] * phase
        weights = abs(observed[_SYMBOL_ORDER]) / max(np.mean(abs(observed)), 1e-30)
        for turn in range(4):
            rotated = data * (1j**turn)
            fields = 4*np.stack((rotated.real + rotated.imag,
                                 rotated.real - rotated.imag), axis=-1).ravel()
            amplitude = fields * np.repeat(weights, 2) * 2
            for level in (2, 3):
                pair = tuple(p4longdecode.LongMember(
                    p4longdecode.geometry(level), scores, quarter_turn=turn,
                    weighting=weighting, label=str(start))
                    for weighting, scores in (('unit', fields), ('amplitude', amplitude)))
                pairs.append((syndrome(fields, level), pair))
    pairs.sort(key=lambda row: row[0], reverse=True)
    return tuple(member for _, pair in pairs for member in pair)


def decode_symbols(symbols, *, starts=range(18, 25), iterations=2):
    """Read the complete placed SF16 domain through the exact LONG engine."""
    if type(iterations) is not int or not 0 <= iterations <= 2:
        raise ValueError('zero to two iterations required')
    members = build_members(symbols, starts=starts)
    result = p4longdecode.LongSearch(members, iterations=iterations).advance()
    chosen = result.selected_provenance
    if result.frame is None or chosen is None:
        return None
    member = members[chosen.member_index]
    corrected = chosen.agreements[0].hard_disagreements
    return Reception(result.frame, member.geometry.speedlevel, int(member.label),
                     member.fields, syndrome(member.fields, member.geometry.speedlevel), corrected)
