# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Find a named keying among a declared space of names.

A named keying draws every table from its name, so a name that explains what
was heard gives the whole bank. The six parts of a keying are seeded
separately and each seed is 64 bits wide, far past any search; a space of
names is searchable when the caller can state one small enough to enumerate.
The result always rests on that statement and says so.

The search reads one PSK tone row. Band ``b`` of a tone frame is de-rotated by
row ``b`` of the PSK phase grid, column by column, and the grid is drawn in
row order, so a measured cell names its draw. A cell is heard modulo the
frame's symmetry and a row up to one constant; the differences between cells
of a row remain, and each tests a name in two draws.

A name the row admits is accepted only when frames heard decode CRC-clean
under the bank it draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import logging
from math import comb
import sys

import numpy as np

from . import flavors
from .bank import PHASES, Bank

log = logging.getLogger(__name__)

CELLS = 14          # cells of a row a name must reproduce before the whole row is read
CONCENTRATION = .7  # how tightly a row's cells must sit on one lattice to be searched
ROW_SHARE = .9      # share of a row's cells a candidate must reproduce
CLEAN_FRAMES = 2    # minimum; the trial-adjusted bound can require more
FALSE_MATCH = Fraction(1, 1 << 40)
CRC_TRIALS = 4096   # enforced per name, including turbo early-stop CRC checks
_FNV_PRIME = np.uint64(0x100000001B3)
_CHUNK = 1 << 16


@dataclass(frozen=True)
class NameSpace:
    """Every name ``prefix`` followed by ``length`` characters of ``alphabet``."""
    prefix: str
    alphabet: str
    length: int

    def __post_init__(self):
        if self.length < 1 or len(set(self.alphabet)) != len(self.alphabet) or not self.alphabet:
            raise ValueError('a name space needs a positive length and distinct characters')
        if not flavors._NAME.fullmatch(self.prefix + self.alphabet[0] * self.length) or \
                not flavors._NAME.fullmatch(self.alphabet[:64]):
            raise ValueError('a name space must hold keying names: 1 to 64 characters of [A-Za-z0-9._-]')

    @property
    def size(self):
        return len(self.alphabet) ** self.length

    def name(self, index):
        digits = []
        for _ in range(self.length):
            index, digit = divmod(index, len(self.alphabet))
            digits.append(self.alphabet[digit])
        return self.prefix + ''.join(reversed(digits))

    def describe(self):
        return f'{self.prefix!r} followed by {self.length} of {self.alphabet!r} ({self.size} names)'

    def seeds(self, part):
        """``(first index, seeds)`` of ``part`` for every name, in index order."""
        codes = np.frombuffer(self.alphabet.encode('ascii'), np.uint8).astype(np.uint64)
        tail = 1
        while tail < self.length and len(codes) ** (tail + 1) <= _CHUNK:
            tail += 1
        base = flavors.fnv1a64(f'{flavors.KEYGEN_LABEL}{part}/{self.prefix}'.encode('ascii'))
        span = len(codes) ** tail
        with np.errstate(over='ignore'):
            for head in range(len(codes) ** (self.length - tail)):
                text = self.name(head * span)[len(self.prefix):self.length - tail + len(self.prefix)]
                state = np.array([flavors.fnv1a64(text.encode('ascii'), base)], np.uint64)
                for _ in range(tail):
                    state = ((state[:, None] ^ codes) * _FNV_PRIME).ravel()
                yield head * span, state


def _draw_state(cell):
    return np.uint64(((cell + 1) * flavors._GAMMA) & flavors._U64)


def matching(space, row, cells, modulus):
    """The index of every name whose PSK grid row ``row`` holds, between its
    ``cells`` (``(column, value)``, the first the anchor), the differences
    measured modulo ``modulus``."""
    columns = PHASES['psk'][1]
    (anchor, zero), rest = cells[0], cells[1:]
    found = []
    with np.errstate(over='ignore'):
        for first, seeds in space.seeds('psk'):
            base = flavors.splitmix_draws(seeds + _draw_state(row * columns + anchor), 129)
            keep = np.arange(len(seeds))
            for column, value in rest:
                drawn = flavors.splitmix_draws(seeds[keep] + _draw_state(row * columns + column), 129)
                keep = keep[(drawn - base[keep] - (value - zero)) % modulus == 0]
                if not len(keep):
                    break
            found.extend((first + keep).tolist())
    return found


def tone_rows(observations):
    """Each tone row fit for a search, tightest lattice first: its grid row,
    modulus, and cells as ``(column, value)`` with the surest first."""
    rows = []
    for o in observations:
        if o.get('kind') != 'tone':
            continue
        value, conf = -np.asarray(o['phase'], float), np.asarray(o['conf'], float)
        good = np.isfinite(value) & (conf >= .5)
        good[0] = False     # the reference cell carries the row's own fraction
        if good.sum() < 2 * CELLS:
            continue
        lattice = np.mean(np.exp(2j * np.pi * value[good]))
        value = value - np.angle(lattice) / (2 * np.pi)
        error = np.abs(value - np.rint(value))
        order = np.flatnonzero(good)[np.argsort(error[good], kind='stable')]
        rows.append(dict(row=int(o['band']), modulus=128 // o['order'], concentration=float(abs(lattice)),
                         cells=[(int(c), int(np.rint(value[c]))) for c in order],
                         offsets=sorted(o.get('offsets', [0]), key=abs), source=o.get('source')))
    return sorted((r for r in rows if r['concentration'] >= CONCENTRATION), key=lambda r: -r['concentration'])


def _reproduces(name, row, cells, modulus):
    grid = flavors.SplitMixStream(flavors.part_seed('psk', name)).take(
        (row + 1) * PHASES['psk'][1], 129)[row * PHASES['psk'][1]:]
    (anchor, zero), rest = cells[0], cells[1:]
    return np.mean([(grid[c] - grid[anchor] - (v - zero)) % modulus == 0 for c, v in rest]) >= ROW_SHARE


def _transmissions(rows):
    """Independent evidence, conservatively deduplicated before counting.

    Merge connected overlaps (including nested/bridging intervals) within a
    recording or on UTC, and merge any shared decoded CRC word across paths
    and times. Repeated identical words are not independent CRC evidence.
    Without UTC, different paths cannot establish separate transmissions:
    count only the best single-path set, or the UTC-aligned set, whichever
    is larger. Unknown payloads cannot establish independent evidence.
    """
    clean = [r for r in rows if r['crc_clean'] and r.get('payload_hex')]
    parent = list(range(len(clean)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def utc(source):
        if not source.get('utc'):
            return None
        stamp = datetime.fromisoformat(source['utc'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            return None  # a local clock cannot align receivers
        start = stamp.timestamp()
        return start, start + (source['stop'] - source['start']) / source['rate']

    times = [utc(r['source']) for r in clean]
    words = [set(r['payload_hex']) for r in clean]
    for i, row in enumerate(clean):
        a = row['source']
        for j in range(i):
            b = clean[j]['source']
            overlap = (a['path'] == b['path'] and a['start'] < b['stop'] and b['start'] < a['stop'])
            if times[i] is not None and times[j] is not None:
                overlap |= times[i][0] < times[j][1] and times[j][0] < times[i][1]
            if overlap or words[i] & words[j]:
                parent[root(i)] = root(j)
    groups = {}
    for i, row in enumerate(clean):
        groups.setdefault(root(i), []).append(row)
    aligned, paths = [], {}
    for group in groups.values():
        row = group[0]
        sources = [r['source'] for r in group]
        entry = dict(path=row['source']['path'], start=row['source']['start'], stop=row['source']['stop'],
                     kind=row['kind'], bw=row['bw'], record=row.get('decoded_record'),
                     payload_hex=sorted({w for r in group for w in r['payload_hex']}),
                     sources=[{k: s[k] for k in ('path', 'start', 'stop', 'rate', 'utc') if k in s}
                              for s in sources])
        # Report the complete merged interval on the representative path.
        same = [s for s in sources if s['path'] == entry['path']]
        entry.update(start=min(s['start'] for s in same), stop=max(s['stop'] for s in same))
        if any(utc(s) is not None for s in sources):
            aligned.append(entry)
        for path in {s['path'] for s in sources}:
            paths.setdefault(path, []).append(entry)
    return max([aligned, *paths.values()], key=len)


def _confirmation_trial(bank, frames, budget):
    """Bound all CRC attempts in this offline trial without altering decoders.

    Profiling is thread-local and restored even on budget exhaustion. Counting
    the shared CRC entry includes every geometry and turbo iteration, plus
    redundant final checks. An exhausted trial supplies no confirmation.
    """
    from ..coding.crc import crc16_genibus
    from . import recover as recovery

    class BudgetExceeded(Exception):
        pass

    count = 0
    previous = sys.getprofile()
    if previous is not None and not callable(previous):
        raise RuntimeError('named confirmation cannot replace a native profiler')

    def profile(frame, event, arg):
        nonlocal count
        if event == 'call' and frame.f_code is crc16_genibus.__code__:
            if count == budget:
                raise BudgetExceeded
            count += 1
        if previous is not None:
            previous(frame, event, arg)

    try:
        sys.setprofile(profile)
        trial = recovery.confirmation_trial(bank, frames)
    except BudgetExceeded:
        return dict(rows=[], crc_trials=count, budget_exceeded=True)
    finally:
        sys.setprofile(previous)
    return dict(trial, crc_trials=count, budget_exceeded=False)


def _false_match(space, readings, budget):
    """Conditional random-draw / random-syndrome model, NOT a keygen proof.

    For m, q_m = ceil(129/m)*ceil(2**64/129)/2**64 bounds one
    draw's residue mass: the 129-point grid is biased modulo m, and the
    multiply-high draw itself has at most one 64-bit count of bias.
    Conditional on the anchor, 13 independent wrong-name draws pass with
    probability <= q_m**13. Union over N names and S selected row/offset
    searches; the later whole-row check can only reduce this bound.

    With <= B CRC-16 evaluations per name, k independent transmissions
    have bound N * sum_s(q_m**13) * choose(B,k) / 2**(16*k).
    The binomial covers selection of CRC hits across all observations,
    decoder geometries, levels and early-stop iterations; no independence
    between searches, names, or checks of the SAME transmission is needed.
    We assume wrong-name row draws are independent conditional on the anchor,
    and distinct CRC-word transmissions have uniform independent syndromes,
    including conditional on the row filter and previous decoder choices.
    FNV/SplitMix are deterministic, noncryptographic, and do not prove these
    assumptions. UTC alignment and distinct transmissions must be trustworthy;
    residual correlations or adversarial data have no such guarantee.
    """
    draw_mass = Fraction(((1 << 64) + 128) // 129, 1 << 64)
    row_bound = space.size * sum(((((129 + r['modulus'] - 1) // r['modulus']) * draw_mass)
                                  ** (CELLS - 1) for r, _ in readings), Fraction())
    required = CLEAN_FRAMES
    bound = row_bound * Fraction(comb(budget, required), 1 << (16 * required))
    while bound > FALSE_MATCH and required <= budget:
        required += 1
        bound = row_bound * Fraction(comb(budget, required), 1 << (16 * required))
    return dict(target=float(FALSE_MATCH), bound=float(min(1, bound)), required_transmissions=required,
                search_trials=space.size * len(readings), row_survival_bound=float(row_bound),
                crc_trials_per_name=budget, crc_bits=16,
                model='conditional independent wrong-name draws and distinct-transmission CRC syndromes; '
                      'not a deterministic or adversarial keygen guarantee')


def recover(space, observations, *, sweeps=6, crc_trials=CRC_TRIALS):
    """``(bank, evidence)`` for the one name of ``space`` that a heard tone row
    admits and whose independent CRC evidence meets the trial-adjusted
    false-match target (at least ``CLEAN_FRAMES`` transmissions);
    ``(None, evidence)`` when no name or more than one does. Each
    of at most ``sweeps`` row readings costs one pass over the space."""
    if sweeps < 1 or crc_trials < CLEAN_FRAMES:
        raise ValueError('positive sweeps and at least two CRC trials are required')
    frames = list({(f['source']['path'], f['source']['start'], f['kind'], f.get('bw'), f.get('record')): f
                   for f in observations if f.get('kind') in ('index', 'tone', 'ofdm')}.values())
    evidence = dict(status='unresolved', name=None, assumes=f'the keying name is {space.describe()}',
                    space=dict(prefix=space.prefix, alphabet=space.alphabet, length=space.length, size=space.size),
                    sweeps=[])
    # Every row as measured before any row a column to either side.
    readings = sorted(((r, o) for r in tone_rows(observations) for o in r['offsets']), key=lambda ro: abs(ro[1]))
    columns = PHASES['psk'][1]
    readings = [(r, o) for r, o in readings
                if len({c + o for c, _ in r['cells'] if 0 <= c + o < columns}) >= CELLS][:sweeps]
    evidence['false_match'] = _false_match(space, readings, crc_trials)
    required = evidence['false_match']['required_transmissions']
    confirmed, trials = {}, {}
    for reading, offset in readings:
        cells = [(c + offset, v) for c, v in reading['cells'] if 0 <= c + offset < columns]
        log.info('named: PSK row %d at column offset %d over %d names', reading['row'], offset, space.size)
        names = [space.name(i) for i in matching(space, reading['row'], cells[:CELLS], reading['modulus'])]
        names = [n for n in names if _reproduces(n, reading['row'], cells, reading['modulus'])]
        sweep = dict(row=reading['row'], offset=offset, modulus=reading['modulus'], cells=len(cells),
                     source=reading['source'], names=names)
        evidence['sweeps'].append(sweep)
        for name in names:
            if name not in confirmed:
                bank = Bank.from_generator(name, 'xara-keygen-v1', dict(name=name, parts=list(flavors.KEYGEN_PARTS)))
                trial = _confirmation_trial(bank, frames, crc_trials)
                trials[name] = {k: trial[k] for k in ('crc_trials', 'budget_exceeded')}
                confirmed[name] = bank, _transmissions(trial['rows'])
    accepted = {n: v for n, v in confirmed.items() if len(v[1]) >= required}
    evidence['decoder_trials'] = trials
    evidence['confirmed_names'] = list(accepted)
    evidence['confirmation'] = {n: clean for n, (_, clean) in confirmed.items()}
    if len(accepted) != 1:
        evidence['reason'] = ('no tone row fit for a search was heard' if not readings else
                              'no name of the space draws a heard tone row' if not confirmed else
                              f'{len(accepted)} names decode {required} independent transmissions CRC-clean; one must')
        if len(accepted) > 1:
            evidence['status'] = 'ambiguous'
        return None, evidence
    (name, (bank, _)), = accepted.items()
    evidence.update(status='pinned', name=name)
    return bank, evidence
