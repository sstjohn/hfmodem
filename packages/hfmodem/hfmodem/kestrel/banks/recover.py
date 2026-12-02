# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Construct a table bank from observations of received bursts.

:func:`fast` reads ``observe`` rows and ``scan`` rows and writes a partial bank
directory with a sibling ``.evidence.json``. The pipeline: the control seed
offset from keyed handshake tones, the whitener seed from index-frame CRC
syndromes, each bandwidth's generator chain from index allocations, phase cells
from the phase fit, and record tables from frame constraints and observed
symbols. Every candidate is confirmed by CRC-clean decodes of heard frames under a candidate
bank; a field the evidence leaves open is never written.

Generator states always denote the state *before* draw 1. Every state search
covers the whole of [0, 2**24) in ascending order and accepts only a unique
consistent state. Seed-initialization metadata is reported separately and does
not affect state selection, with one exception, which is reported as an
assumption: by default a chain head is first sought among the record-0 classes
the 65,536 heads Randomize reaches, which is fast but leaves open a head outside
them that fits as well, and ``full_scan`` searches the whole range instead.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from itertools import product
import hashlib
import json
import logging
import math
from pathlib import Path
import struct
import time

import numpy as np

from .. import banks
from ..coding import turbo
from ..coding.crc import crc16_genibus
from ..rx import beacon, cq, varahf500, varahf2300, varaofdm, varatone
from ..rx.tablegen import INCR, MASK, MULT, PERIOD as SIZE, affine, draw, draws, jump, permutation, step, whitener
from ..tx import varahf2300_tx
from ..vara import vara_frames as vf, vara_mfsk as mk
from . import fit, observe, plaintext, scan as scanner, vectors
from .bank import BANDWIDTHS, CQ_SLOT, HEADER_KINDS, PHASES, SLOTS, Bank, generate_other, layouts, top, vacant

CHUNK = 1 << 22
log = logging.getLogger(__name__)
randomize_state = vf._start


@lru_cache(maxsize=1)
def randomize_mask():
    mask = np.zeros(SIZE, dtype=bool)
    mask[np.arange(65536, dtype=np.uint32) * 256 + (randomize_state(0) & 255)] = True
    mask.flags.writeable = False
    return mask


R = randomize_mask()


@lru_cache(maxsize=1)
def _preimages():
    found = defaultdict(list)
    for n in range(-100000, 100001):
        found[randomize_state(n)].append(n)
    return found


def randomize_preimages(state):
    """Every integer seed-initialization argument in [-100000, 100000] that reaches
    ``state``, and a fractional one of each sign."""
    state = int(state)
    if not 0 <= state < SIZE or not R[state]:
        return []
    result = list(_preimages().get(state, ()))
    folded = state >> 8
    for upper in (0x3FF0, 0xBFF0):
        hi = (upper << 16) | (folded ^ upper)
        n = struct.unpack("<d", struct.pack("<II", 0, hi))[0]
        if n not in result:
            result.append(n)
    return result


def _permutation_ends(states, n):
    """The state each of ``states`` is left in once it has drawn a permutation of ``n``."""
    s, live = np.asarray(states, dtype=np.uint64), np.arange(len(states))
    seen, count = np.zeros((len(s), n), dtype=bool), np.zeros(len(s), dtype=np.int64)
    end = np.empty(len(s), dtype=np.uint64)
    while len(live):
        s = jump(s, 1)
        values = draws(s, n)
        count[live] += ~seen[live, values]
        seen[live, values] = True
        done = count[live] == n
        end[live[done]] = s[done]
        live, s = live[~done], s[~done]
    return end


@lru_cache(maxsize=2)
def randomize_gaps(n1, n2):
    """The record-0 gap state of every head Randomize reaches, ascending and distinct."""
    heads = np.flatnonzero(R).astype(np.uint64)
    return np.unique(_permutation_ends(_permutation_ends(heads, n1), n2))


def stream(seed, count, n):
    """``count`` scaled integer draws from a 24-bit linear congruential
    generator after ``seed``."""
    state, result = int(seed), np.empty(count, dtype=np.int64)
    for i in range(count):
        state = step(state)
        result[i] = draw(state, n)
    return result


def _matches(states, obs, offset, constants):
    if callable(obs):
        return obs(states, offset)
    if isinstance(obs, dict):
        kind = obs["kind"]
        value = draws(jump(states, obs["draw"] + offset), obs.get("n", 129))
        if kind == "difference":
            prev = draws(jump(states, obs["previous"] + offset), obs.get("n", 129))
            return (value - prev) % obs["modulus"] == obs["value"]
        if kind == "constant":
            key, mod = obs.get("group", 0), obs["modulus"]
            residual = (obs["value"] - value) % mod
            if key not in constants:
                constants[key] = np.zeros((len(states), mod), dtype=np.int32)
            constants[key] += residual[:, None] != np.arange(mod)
            return None
        raise ValueError(f"unknown constraint {kind}")
    index, n, allowed = obs
    values = draws(jump(states, index + offset), n)
    if isinstance(allowed, dict):
        return values % allowed["modulus"] == allowed["residue"]
    return np.isin(values, list(allowed))


class ScanResults:
    """Compact survivors with dict views, including for uninformative scans."""

    def __init__(self):
        self.chunks = []
        self.size = 0

    def add(self, states, errors, offset, constants):
        self.chunks.append(
            (
                states.astype(np.uint32),
                errors.astype(np.uint32),
                int(offset),
                {
                    str(k): v.argmin(axis=1).astype(np.uint32)
                    for k, v in constants.items()
                },
            )
        )
        self.size += len(states)

    def __len__(self):
        return self.size

    @staticmethod
    def _row(chunk, i):
        states, errors, offset, constants = chunk
        return dict(
            state=int(states[i]),
            errors=int(errors[i]),
            offset=offset,
            constants={k: int(v[i]) for k, v in constants.items()},
        )

    def __iter__(self):
        for chunk in self.chunks:
            for i in range(len(chunk[0])):
                yield self._row(chunk, i)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.size))]
        index = index + self.size if index < 0 else index
        if not 0 <= index < self.size:
            raise IndexError(index)
        for chunk in self.chunks:
            if index < len(chunk[0]):
                return self._row(chunk, index)
            index -= len(chunk[0])


def scan(
    observations, *, max_errors=0, start_mask=None, offsets=range(1), chunk_size=CHUNK
):
    """Chunked exhaustive search; dict constraints support offsets and differences.

    Constant constraints share a group and choose its minimum-error residue,
    rather than assuming that the first sample is uncorrupted.
    """
    observations = list(observations)
    if not observations:
        raise ValueError("at least one observation is required")
    if max_errors < 0:
        raise ValueError("max_errors must be nonnegative")
    groups = {
        obs.get("group", 0): obs["modulus"]
        for obs in observations
        if isinstance(obs, dict) and obs.get("kind") == "constant"
    }
    if groups:
        chunk_size = min(chunk_size, max(1, (1 << 25) // sum(groups.values())))
    candidates = None
    if start_mask is not None:
        mask = np.asarray(
            sorted(start_mask)
            if isinstance(start_mask, (set, frozenset))
            else start_mask
        )
        candidates = np.flatnonzero(mask) if mask.dtype == bool else mask
    total = SIZE if candidates is None else len(candidates)
    output = ScanResults()
    for offset in offsets:
        for lo in range(0, total, chunk_size):
            states = (
                np.arange(lo, min(lo + chunk_size, total), dtype=np.uint64)
                if candidates is None
                else np.asarray(candidates[lo : lo + chunk_size], dtype=np.uint64)
            )
            errors = np.zeros(len(states), dtype=np.int32)
            constants = {}
            for obs in observations:
                matched = _matches(states, obs, offset, constants)
                if matched is not None:
                    errors += ~matched
                cost = errors.copy()
                for counts in constants.values():
                    cost += counts.min(axis=1)
                keep = cost <= max_errors
                states, errors = states[keep], errors[keep]
                constants = {k: v[keep] for k, v in constants.items()}
                if not len(states):
                    break
            if len(states):
                output.add(states, cost[keep], offset, constants)
    return output


@lru_cache(maxsize=2)
def _reverse_affines(limit):
    inverse, offset = affine(-1)
    a = np.ones(limit + 1, dtype=np.uint64)
    a[1:] = inverse
    np.multiply.accumulate(a, out=a)
    a &= MASK
    b = np.zeros(limit + 1, dtype=np.uint64)
    b[1:] = np.cumsum(a[:-1], dtype=np.uint64)
    b *= np.uint64(offset)
    b &= MASK
    return a, b


def _permutation_starts(end, n, limit):
    """Return candidates and whether the completing value bounded the window."""
    last = draw(end, n)
    if last >= n:
        return [], True
    a, b = _reverse_affines(limit)
    values = draws((a * np.uint64(end) + b) & MASK, n)
    repeated = np.flatnonzero(values[1:] == last)
    bound = int(repeated[0]) + 1 if len(repeated) else limit
    unique, first = np.unique(values[:bound], return_index=True)
    valid = first[unique < n]
    if len(valid) != n:
        return [], bool(len(repeated))
    minimum = int(valid.max()) + 1
    counts = np.arange(minimum, bound + 1, dtype=np.uint64)
    seeds = (a[counts] * np.uint64(end) + b[counts]) & MASK
    return list(zip(map(int, seeds), map(int, counts))), bool(len(repeated))


def seed_from_gap(gap_state, n1, n2, *, window=None):
    """Return all (seed, draw_count) pairs completing two permutations at gap.

    Reverse coverage prunes the coupon-collector window without replaying a
    whole permutation for every draw count. A completing value's previous
    occurrence bounds the search exactly; otherwise the window is widened.
    """
    limit = window or min(
        SIZE, max(64, int(4 * (n1 + n2) * (math.log(max(n1, n2)) + 1)))
    )
    while True:
        middles, complete = _permutation_starts(gap_state, n2, limit)
        solutions = []
        for middle, d2 in middles:
            starts, done = _permutation_starts(middle, n1, limit)
            complete &= done
            solutions.extend((seed, d1 + d2) for seed, d1 in starts)
        if complete or limit == SIZE or window is not None:
            return sorted(set(solutions), key=lambda x: x[1])
        limit = min(SIZE, limit * 2)


LENGTHS = {bw: [(l.n, l.k) for l in layouts()[bw][:top(bw)]] for bw in BANDWIDTHS}


INDEX = {
    500: [(54, 21, 124, 2, 3), (27, 11, 228, 1, 3), (27, 11, 226, 1, 3)],
    2300: [
        (33, 64, 124, 2, 3),
        (17, 32, 228, 2, 3),
        (17, 32, 228, 2, 4),
        (9, 16, 395, 1, 4),
    ],
    2750: [
        (24, 80, 124, 2, 3),
        (12, 40, 228, 2, 3),
        (12, 40, 228, 2, 4),
        (6, 20, 395, 1, 4),
    ],
    "cq": [(54, 21, 92, 2, 3)],
}


_WIDE_TONE = dict(enumerate([(3, 12, 374), (4, 9, 363), (6, 6, 353), (8, 5, 350), (10, 4, 347)], 4))
TONE = {500: {3: (2, 18, 392), 4: (2, 18, 393), 5: (3, 12, 374)},
        2300: _WIDE_TONE, 2750: {**_WIDE_TONE, 9: (13, 3, 347)}}


def _distinct(state, n, count, add=0):
    values, seen, draws = [], set(), 0
    while len(values) < count:
        state = step(state)
        draws += 1
        value = add + draw(state, n)
        if value not in seen:
            seen.add(value)
            values.append(value)
    return values, state, draws


def gap(bw, record, state):
    if record < len(INDEX[bw]):
        count = INDEX[bw][record][2]
        return (
            {"classes": stream(jump(state, count), 24, 8)},
            jump(state, count + 24),
            count + 24,
        )
    state0 = state
    if record in TONE[bw]:
        bands, npil, ncols = TONE[bw][record]
        rows, draws = [], 0
        for _ in range(bands):
            row, state, d = _distinct(state, ncols - 6, npil, 5)
            rows.append(sorted(row))
            draws += d
        return {"tone_pilots": np.array(rows)}, state, draws
    first, carriers, per = (
        (27, 11, 4) if bw == 500 else ((8, 49, 1) if bw == 2300 else (3, 59, 1))
    )
    qam = record >= {500: 11, 2300: 14, 2750: 15}[bw]
    cells, draws = [], 0
    for carrier in range(first, first + carriers):
        row, state, d = _distinct(state, 19 if qam else 142, per, 0 if qam else 7)
        cells.append(row)
        draws += d
    assert jump(state0, draws) == state
    return {"gap_cells": np.array(cells)}, state, draws


def _fit_index_candidates(frame, seeds, refs, references_relative, max_errors, all_states=False):
    """Vectorized verification of a small, already air-constrained state bank."""
    bw, rec = frame["bw"], frame.get("record") or 0
    first, span = frame["first"], frame["span"]
    ncols, stride0, bits0 = INDEX[bw][rec][2:]
    bits = frame.get("bits") or bits0
    ref_index = {c: k for k, c in enumerate(refs)}
    observed = [(j, v) for j, v in enumerate(frame["lit"]) if v is not None]
    errors = int(len(observed) * .1) if max_errors is None else max_errors
    offsets = [-((frame.get("col0") or 0) + o) for o in frame.get("offsets") or [0]]
    results = []
    states = np.asarray(seeds, dtype=np.uint64)
    minima = np.full(len(states), len(observed), dtype=int)
    for offset in offsets:
        cells = [(j, j + offset, v) for j, v in observed if 0 <= j + offset < ncols]
        if not cells:
            continue
        columns = np.array([c for _, c, _ in cells])
        aa, bb = zip(*(affine(int(c) + 1) for c in columns))
        advanced = (states[:, None] * np.asarray(aa, dtype=np.uint64) + np.asarray(bb, dtype=np.uint64)) & MASK
        values = np.array([v for _, _, v in cells])
        for law in ("plain", "paired"):
            raw = draws(advanced, span if law == "plain" else span // 2 + 1)
            q = raw if law == "plain" else 2 * raw + (columns + 1) % 2
            delta = (values[None, :] - first - q) % span
            data_ok = np.isin(delta, (stride0 * np.arange(1 << bits)) % span)
            for stride in (tuple(dict.fromkeys((0, 2, 4, stride0))) if refs else (stride0,)):
                ok = data_ok.copy()
                for k, (j, col, _) in enumerate(cells):
                    key = j if references_relative else col
                    if key in ref_index:
                        cl = draws(jump(states, ncols + ref_index[key] + 1), 8)
                        ok[:, k] = delta[:, k] == (stride * cl) % span
                counts = (~ok).sum(axis=1)
                if all_states:
                    minima = np.minimum(minima, counts)
                    continue
                for k in np.flatnonzero(counts <= errors):
                    results.append(dict(state=int(states[k]), errors=int(counts[k]), offset=offset, constants={}, law=law, stride=stride, references=[c + offset for c in refs] if references_relative else refs))
    if all_states:
        return [dict(state=int(s), errors=int(e)) for s, e in zip(states, minima) if e <= errors]
    if not results:
        return []
    best = min(v["errors"] for v in results)
    return [v for v in results if v["errors"] == best]


def solve_index(
    frame,
    *,
    references=None,
    references_relative=False,
    max_errors=None,
    start_mask=None,
    all_states=False,
):
    first, span = frame["first"], frame["span"]
    bw, rec = frame["bw"], frame.get("record") or 0
    geometry = INDEX[bw][rec]
    ncols, data_stride = geometry[2:4]
    bits = frame.get("bits") or geometry[4]
    refs = list(references if references is not None else frame.get("references", []))
    ref_index = {c: i for i, c in enumerate(refs)}
    if start_mask is not None:
        seeds = np.asarray(sorted(start_mask) if isinstance(start_mask, (set, frozenset)) else start_mask)
        seeds = np.flatnonzero(seeds) if seeds.dtype == bool else seeds
        if len(seeds) <= 4096:
            return _fit_index_candidates(frame, seeds, refs, references_relative, max_errors, all_states)
    if all_states:
        raise ValueError('per-state index errors require at most 4096 explicit states')
    lit = frame["lit"]
    errors = (
        int(sum(v is not None for v in lit) * 0.1) if max_errors is None else max_errors
    )
    # lit[j] is body column j - col0; the observer leaves +-1 of that open.
    col0 = frame.get("col0") or 0
    offsets = [-(col0 + o) for o in frame.get("offsets") or [0]]
    results = []
    if not refs and start_mask is None and len(set((data_stride * np.arange(1 << bits)) % span)) == span:
        return []
    for law in ("plain", "paired"):
        for stride in (
            tuple(dict.fromkeys((0, 2, 4, data_stride))) if refs else (data_stride,)
        ):
            constraints = []
            for j in sorted(
                range(len(lit)), key=lambda j: -(frame.get("conf") or [1] * len(lit))[j]
            ):
                value = lit[j]
                if value is None:
                    continue

                def constraint(states, offset, j=j, value=value):
                    col = j + offset
                    if not 0 <= col < ncols:
                        return np.ones(len(states), dtype=bool)
                    raw = draws(
                        jump(states, col + 1), span if law == "plain" else span // 2 + 1
                    )
                    q = raw if law == "plain" else 2 * raw + ((col + 1) % 2)
                    delta = (value - first - q) % span
                    ref_col = j if references_relative else col
                    if ref_col in ref_index:
                        cl = draws(jump(states, ncols + ref_index[ref_col] + 1), 8)
                        return delta == (stride * cl) % span
                    return np.isin(delta, (data_stride * np.arange(1 << bits)) % span)

                constraints.append(constraint)
            if not constraints:
                continue
            for result in scan(
                constraints, max_errors=errors, start_mask=start_mask, offsets=offsets
            ):
                result.update(
                    law=law,
                    stride=stride,
                    references=[c + result["offset"] for c in refs]
                    if references_relative
                    else refs,
                )
                results.append(result)
    if not results:
        return []
    best = min(r["errors"] for r in results)
    return [r for r in results if r["errors"] == best]


def verification_frame(frame):
    # Test both the observer's burst-grid origin and the body-grid origin.
    # The post-allocation class draws decide between shift-equivalent fits.
    col0 = frame.get("col0") or 0
    return dict(
        frame, offsets=sorted(set(range(-2, 3)) | {k - col0 for k in range(-2, 3)})
    )


def frame_confidence(frame):
    values = [v for v in frame.get("conf", []) if v is not None]
    return float(np.mean(values)) if values else 1.0


def forward_chain(bw, head, records=None):
    """The chain ``head`` draws at ``bw``, its first ``records`` records (all
    by default): per record the state before it, before its gap, and after it."""
    rows, state = [], int(head)
    for rec, (n1, n2) in enumerate(LENGTHS[bw][:records]):
        _, mid = permutation(n1, state)
        _, g = permutation(n2, mid)
        _, end, _ = gap(bw, rec, g)
        rows.append(dict(record=rec, seed=state, gap_state=g, end_state=end))
        state = end
    return dict(head=int(head), preimages=randomize_preimages(head), records=rows)


def _source_frames(sources):
    unique = {}
    for source in sources:
        unique[(source.get("path"), source.get("start"), source.get("stop"))] = source
    return list(unique.values())


def _receiver_modules():
    return dict(varahf500=varahf500, varahf2300=varahf2300, varaofdm=varaofdm,
                varatone=varatone, cq=cq, beacon=beacon, turbo=turbo)


def observation_frames(paths, *, include_bands=False, include_headers=False):
    frames, seen = [], set()
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            if f["kind"] not in (("index", "tone", "ofdm", "phase_cells", "header", "control")
                                 if include_headers else ("index", "tone", "ofdm")):
                continue
            source = f["source"]
            key = (source["path"], source["start"], source["stop"], f["kind"], f.get("bw"), f.get("record"), f.get("band") if include_bands else None)
            if key not in seen:
                seen.add(key)
                frames.append(f)
    return frames


def _audio_window(frame, margin=0.5):
    from scipy.signal import resample_poly
    s = frame["source"]
    _, total = observe._recording_info(Path(s["path"]))
    rate = int(s["rate"])
    lo = max(0, s["start"] - int(margin * rate))
    hi = min(total, s["stop"] + int(margin * rate))
    audio = observe._read_audio(s["path"], start=lo, stop=hi)
    divisor = math.gcd(rate, 48000)
    if rate != 48000:
        audio = resample_poly(audio, 48000 // divisor, rate // divisor)
    return audio, (s["start"] - lo) * 48000 / rate


def _cq_powers(frame):
    return _cached_cq_powers(json.dumps(frame, sort_keys=True))


@lru_cache(maxsize=16)
def _cached_cq_powers(serialized):
    """Table-free body timing candidates, ranked by the measured lit bins."""
    frame = json.loads(serialized)
    x, onset = _audio_window(frame)
    # The observer's source end bounds its 92 measured columns. Its col0
    # counts training columns included before the body. Re-lock the body grid
    # independently: a sender's pause need not be a whole header symbol.
    source = frame["source"]
    end = onset + (source["stop"] - source["start"]) * 48000 / source["rate"]
    col0 = frame.get("col0") or 0
    nominal = int(end - (92 - col0) * 2048)
    g = observe.Geometry("cq", None, 2048, 54, 21, 92, 0)
    grid, _ = observe._grid(x, max(0, nominal), len(x), g, 70)
    powers = []
    for shift in range(-4, 5):
        start = grid + shift * 2048
        mag = observe._spectrum(x, start, 92, 2048, 54, 21)
        if mag is not None:
            powers.append(mag ** 2)
    return powers


def _decode_observation(frame, modules, *, body_origin=None):
    bw, rec, kind = frame.get("bw"), frame.get("record"), frame["kind"]
    if bw == "cq":
        cq = modules["cq"]
        for power in _cq_powers(frame):
            payload = cq.decode_power(power)
            if payload is not None:
                parsed = cq.parse_frame(payload)
                if parsed:
                    frame["decoded_remote"] = parsed.call
                return [payload], str(parsed)
        return [], None
    audio, onset = _audio_window(frame)
    end = int(onset + (frame["source"]["stop"] - frame["source"]["start"]) * 48000 / frame["source"]["rate"])
    if kind == "tone":
        if bw == 500 and rec in (None, 3):
            base = modules["varahf500"].decode_burst_frames(audio, max(0, int(onset) - 4096), end, level=4)
            clean = [f.frame_bytes for f in base if f.crc_ok and (body_origin is None or f.c0 == body_origin)]
            if body_origin is not None:
                frame['body_origins'] = [f.c0 for f in base if f.crc_ok]
            if clean:
                frame["decoded_record"] = 3
            if clean or rec == 3 or body_origin is not None:
                return clean, None
        if rec is None:
            result = modules["varatone"].decode_burst(audio, bw)
        else:
            result = modules["varatone"].decode_burst(audio, bw, rec + 1)
        frame["decoded_record"] = result.level - 1
        return list(result.frames), None
    if kind == "ofdm":
        result = modules["varaofdm"].decode_burst(audio, bw, None if rec is None else rec + 1)
        frame["decoded_record"] = None if result.level is None else result.level - 1
        return list(result.frames), None
    if bw == 500:
        rx = modules["varahf500"]
        dw = frame.get("fft") or (2048 if rec == 0 else 1024)
        ncols = INDEX[500][rec][2] if rec is not None else len(frame["lit"])
        start = max(0, end - (ncols + (frame.get("col0") or 0) + 1) * dw)
        frames = rx.decode_burst_frames(audio, start, end, level=None if rec is None else rec + 1)
        clean_frames = [f for f in frames if f.crc_ok]
        clean = [f.frame_bytes for f in clean_frames]
        if clean_frames and len({f.level for f in clean_frames}) == 1:
            frame["decoded_record"] = clean_frames[0].level - 1
        text = None
        if frame.get("decoded_record", rec) == 1:
            for payload in clean:
                parsed = modules["beacon"].parse_payload(payload)
                if parsed:
                    text = str(parsed)
        return clean, text
    if rec is None:
        raise banks.Undecodable(f'BW{bw} index frame has no determined record')
    level = rec + (100 if bw == 2750 else 0)
    result = modules["varahf2300"].decode_over(audio, 0, len(audio), level=level)
    return ([result.frame_bytes] if result.crc_ok else []), None


def confirmation_trial(bank, frames, *, modules=None, body_origin=None):
    """Decode each heard frame under the candidate ``bank``. A frame whose
    record the bank lacks is blocked, not tried."""
    modules = _receiver_modules() if modules is None else modules
    rows = []
    with banks.using(bank):
        for original in frames:
            frame = dict(original)
            row = dict(source=frame["source"], kind=frame["kind"], bw=frame.get("bw"), record=frame.get("record"), crc_clean=0, blocked=False)
            covered, part = _covered(bank, frame)
            if not covered:
                row.update(blocked=True, missing_tables=[part])
                rows.append(row)
                continue
            try:
                payloads, text = (_decode_observation(frame, modules) if body_origin is None else
                                  _decode_observation(frame, modules, body_origin=body_origin))
                if 'body_origins' in frame:
                    row['body_origins'] = frame['body_origins']
                row.update(crc_clean=len(payloads), payload_hex=[p.hex() for p in payloads], text=text, decoded_record=frame.get("decoded_record", frame.get("record")), decoded_remote=frame.get("decoded_remote"))
                printable = [p.decode("ascii") for p in payloads if p and all(32 <= c < 127 for c in p)]
                if printable:
                    row["printable"] = printable
            except banks.Undecodable as exc:
                row["error"] = str(exc)
            rows.append(row)
    return _trial_summary(rows)


def _identity(source, decoded_remote=None):
    """A station when one is named; otherwise the transmission itself.

    Receive-only recordings (a public Kiwi) carry no log naming the sender, and
    index overs carry no callsign. Distinct transmissions are then the
    independent witnesses: a wrong candidate passes CRC on each only by chance.
    Two receivers hearing one transmission share its UTC, so it counts once.
    """
    remote = decoded_remote or source.get("remote")
    if remote:
        return remote
    # A remote receiver's sidecar admits only what that receiver heard, as a
    # station log with no transmission does.
    if not str(source.get("tx_exclusion", "")).startswith(("receive-only", "receiver sidecar")) or not source.get("utc"):
        return None
    utc = datetime.fromisoformat(source["utc"].replace("Z", "+00:00")).timestamp()
    return f"anonymous@{round(utc / 2)}"


def _trial_summary(rows):
    clean = [r for r in rows if r["crc_clean"]]
    remotes = {r.get("decoded_remote") or r["source"].get("remote") for r in clean}
    witnesses = {_identity(r["source"], r.get("decoded_remote")) for r in clean}
    return dict(independent_witnesses=len(witnesses - {None}), frames_total=len(rows), frames_tried=sum(not r.get("blocked", False) for r in rows),
                frames_blocked=sum(r.get("blocked", False) for r in rows),
                missing_tables=sorted({t for r in rows for t in r.get("missing_tables", [])}),
                crc_clean=sum(r["crc_clean"] for r in rows), clean_frames=len(clean),
                distinct_remotes=len(remotes - {None, ""}), rows=rows)


def _witnesses(evidence):
    return evidence.get("independent_witnesses", evidence["distinct_remotes"])


def _consistent(trials):
    """Trials whose candidate decodes CRC-clean frames from two witnesses."""
    return [t for t in trials if t["evidence"].get("clean_frames", t["evidence"]["crc_clean"]) >= 2
            and _witnesses(t["evidence"]) >= 2]


def _sides_with(a, b, *, least=16, share=.9):
    """Whether the heard symbols choose ``a`` over ``b``: on the frames both
    decode, where their re-encoded on-air words differ, at least ``least``
    positions, of which the heard hard decisions match ``a`` at ``share``."""
    differ = agree = 0
    for ra, rb in zip(a["evidence"].get("rows", ()), b["evidence"].get("rows", ())):
        if "onair" not in ra or "onair" not in rb:
            continue
        pa, pb, heard = (np.unpackbits(np.frombuffer(bytes.fromhex(x), np.uint8))
                         for x in (ra["onair"], rb["onair"], ra["heard"]))
        mask = pa != pb
        differ += int(mask.sum())
        agree += int((heard[mask] == pa[mask]).sum())
    return differ >= least and agree >= share * differ


def _unique_decode_winner(trials):
    # A search over a whole head class trials hundreds of candidates, and the
    # 16-bit CRC passes one wrong decode in about 65536: a lone chance pass is
    # not consistency, a second independent witness is. Neighbouring heads draw
    # nearly the same permutation, and a turbo decode can absorb the few coded
    # bits it moves; among such candidates the heard symbols themselves must
    # choose one.
    consistent = _consistent(trials)
    chosen = [a for a in consistent if all(b is a or _sides_with(a, b) for b in consistent)]
    return chosen[0] if len(chosen) == 1 else None


def _onair_evidence(row, onair, heard):
    row.update(onair=np.packbits(np.asarray(onair, np.uint8)).tobytes().hex(),
               heard=np.packbits(np.asarray(heard, np.uint8)).tobytes().hex())


def _whitener_syndrome(states, nbytes):
    states = np.asarray(states, dtype=np.uint64).copy()
    crc = np.zeros(len(states), dtype=np.uint16)
    tail = np.zeros(len(states), dtype=np.uint16)
    for byte_index in range(nbytes):
        byte = np.zeros(len(states), dtype=np.uint16)
        for _ in range(8):
            states = step(states)
            byte = (byte << 1) | (states >> 23).astype(np.uint16)
        if byte_index < nbytes - 2:
            crc ^= byte << 8
            for _ in range(8):
                crc = ((crc << 1) ^ np.where(crc & 0x8000, 0x1021, 0)).astype(np.uint16)
        else:
            tail = (tail << 8) | byte
    return crc ^ tail


def scan_whitener_syndromes(constraints, *, start_mask=None):
    """Recover all states from independent frame-length CRC syndromes.

    Whitening is XOR before a linear CRC, so the syndrome of a whitened valid
    frame equals the zero-initialized CRC remainder of its PN sequence.
    The constraints use frame lengths and CRC syndromes.
    """
    constraints = list(constraints)
    if not constraints:
        return []
    candidates = None if start_mask is None else np.asarray(start_mask, dtype=np.uint64)
    nbytes, expected = constraints[0]
    survivors = []
    total = SIZE if candidates is None else len(candidates)
    for lo in range(0, total, 1 << 18):
        states = np.arange(lo, min(lo + (1 << 18), total), dtype=np.uint64) if candidates is None else candidates[lo:lo + (1 << 18)]
        survivors.extend(map(int, states[_whitener_syndrome(states, nbytes) == expected]))
    for nbytes, expected in constraints[1:]:
        states = np.asarray(survivors, dtype=np.uint64)
        survivors = list(map(int, states[_whitener_syndrome(states, nbytes) == expected]))
    return survivors


def frame_syndrome(frame, modules):
    if frame.get("bw") != 500 or frame.get("kind") != "index" or frame.get("record") not in (0, 1, 2):
        return None
    rx, turbo = modules["varahf500"], modules["turbo"]
    rec = frame["record"]
    audio, onset = _audio_window(frame)
    source = frame["source"]
    end = int(onset + (source["stop"] - source["start"]) * 48000 / source["rate"])
    record = rx.INDEX_RECORDS[rec + 1]
    start = max(0, end - (INDEX[500][rec][2] + (frame.get("col0") or 0) + 1) * record.dw)
    off, lead, matched, band = rx._l3_align(audio, start, end, rec + 1)
    if band is None or matched < 18:
        return None
    llr = rx._l3_llr(band, lead, rec + 1, pooled=False)
    perm = rx._l3_tables(rec + 1)[-1]
    if record.rate13:
        bits = turbo.decode_r13(llr, record.n_src, perm, iters=12)
    else:
        bits = turbo.decode_from_coded_llr(llr, record.n_src, perm=perm, iters=12)
    word = np.packbits(bits).tobytes()[:record.frame]
    return rec, crc16_genibus(word[:-2]) ^ int.from_bytes(word[-2:], "big"), len(word)


def fast_stream(frames, modules=None):
    modules = _receiver_modules() if modules is None else modules
    votes = defaultdict(lambda: defaultdict(list))
    records = {}
    for frame in frames:
        if frame.get("bw") != 500 or frame.get("kind") != "index" or frame.get("record") not in (0, 1, 2):
            continue
        rec = str(frame["record"])
        evidence = records.setdefault(rec, dict(frames=0, agreeing=0, syndrome=None, accepted=False))
        evidence["frames"] += 1
        try:
            result = frame_syndrome(frame, modules)
        except banks.Undecodable:
            result = None
        if result is not None:
            _, syndrome, nbytes = result
            votes[rec][nbytes, syndrome].append(frame["source"])
    constraints = []
    for rec, group in votes.items():
        (nbytes, syndrome), sources = max(group.items(), key=lambda item: len(_source_frames(item[1])))
        agreeing = len(_source_frames(sources))
        records[rec].update(agreeing=agreeing, syndrome=syndrome, nbytes=nbytes, accepted=agreeing >= 2)
        if agreeing >= 2:
            constraints.append((nbytes, syndrome))
    states = scan_whitener_syndromes(constraints) if constraints else []
    result = dict(status="pinned" if len(states) == 1 else "ambiguous" if states else "unresolved",
                  seed=states[0] if len(states) == 1 else None, candidates=states, records=records)
    if len(states) == 1:
        result["randomize_reachable"] = bool(R[states[0]])
    if not constraints:
        result["reason"] = "No record accepted under the tested interleavers."
    return result


def index_states(frame, candidates=None, *, chunk_size=1 << 20):
    """Every gap state in [0, 2**24), or among ascending ``candidates``, whose
    draws fit ``frame``'s lit bins within a tenth of its observed columns, under
    any allocation law, reference stride and column offset, ascending, as
    ``(state, fewest errors)``."""
    bw, rec = frame["bw"], frame.get("record") or 0
    first, span = frame["first"], frame["span"]
    ncols, data_stride, bits = INDEX[bw][rec][2:]
    bits = frame.get("bits") or bits
    refs = {c: k for k, c in enumerate(frame.get("references", []))}
    conf = frame.get("conf") or [1] * len(frame["lit"])
    observed = sorted(((j, v) for j, v in enumerate(frame["lit"]) if v is not None), key=lambda c: -conf[c[0]])
    budget = int(len(observed) * .1)
    strides = np.array(tuple(dict.fromkeys((0, 2, 4, data_stride))) if refs else (data_stride,))
    # Indexed by lit - first - q + 2*span, which q in [0, span] keeps in range.
    wrapped = np.arange(4 * span) % span
    bad = ~np.isin(wrapped, (data_stride * np.arange(1 << bits)) % span)
    col0 = frame.get("col0") or 0
    found = {}
    for offset in sorted({-(col0 + o) for o in verification_frame(frame)["offsets"]}):
        cells = [(col, v) for j, v in observed if 0 <= (col := j + offset) < ncols]
        if not cells:
            continue
        total = SIZE if candidates is None else len(candidates)
        for lo in range(0, total, chunk_size):
            states = (np.arange(lo, min(lo + chunk_size, total), dtype=np.uint32) if candidates is None
                      else np.asarray(candidates[lo:lo + chunk_size], dtype=np.uint32))
            # Errors per law (plain, paired) on data columns, and per law and
            # reference stride on reference columns.
            data = np.zeros((2, len(states)), dtype=np.int16)
            ref = np.zeros((2, len(strides), len(states)), dtype=np.int16)
            for i, (col, value) in enumerate(cells):
                u = _unit(states, col + 1)
                q = np.stack(((u * np.float32(span)).astype(np.int32),
                              2 * (u * np.float32(span // 2 + 1)).astype(np.int32) + (col + 1) % 2))
                index = value - first + 2 * span - q
                if col in refs:
                    cl = (_unit(states, ncols + refs[col] + 1) * np.float32(8)).astype(np.int32)
                    ref += wrapped[index][:, None, :] != (strides[:, None] * cl) % span
                else:
                    data += bad[index]
                if i < budget:
                    continue
                keep = (data + ref.min(axis=1)).min(axis=0) <= budget
                if not keep.all():
                    states, data, ref = states[keep], data[:, keep], ref[:, :, keep]
                    if not len(states):
                        break
            fewest = (data + ref.min(axis=1)).min(axis=0)
            fit = fewest <= budget
            for state, e in zip(states[fit].tolist(), fewest[fit].tolist()):
                found[state] = min(found.get(state, e), e)
    return sorted(found.items())


def _unit(states, k):
    """Normalized output after ``k`` linear congruential draws from 24-bit ``states``
    as float32; scaling to integers uses ``(u * n).astype(int)``, as :func:`draw`
    rounds it (a power-of-two scale commutes with float32 rounding)."""
    a, b = affine(k)
    return ((states * np.uint32(a) + np.uint32(b)) & np.uint32(MASK)).astype(np.float32) * np.float32(2**-24)


def _index_errors(frame, gaps):
    count = sum(v is not None for v in frame['lit'])
    unique, inverse = np.unique(gaps, return_inverse=True)
    errors = np.full(len(unique), count, dtype=int)
    if not count:
        return errors[inverse], count
    verification = verification_frame(frame)
    for lo in range(0, len(unique), 2048):
        fits = solve_index(verification, start_mask=unique[lo:lo + 2048], max_errors=count, all_states=True)
        for found in fits:
            errors[np.searchsorted(unique, found['state'])] = found['errors']
    return errors[inverse], count


def _head_class_scores(frames, gaps):
    scores = np.zeros(len(gaps))
    for frame in frames:
        errors, count = _index_errors(frame, gaps[:, frame['record']])
        if count:
            scores += errors / count
    order = np.argsort(scores, kind='stable')
    margin = float(scores[order[1]] - scores[order[0]]) if len(order) > 1 else None
    return order, scores, margin


def _fast_head_trials(bw, heads, frames, stream_seed, modules):
    records = _index_records(bw, heads[0])
    if bw == 500:
        return _bw500_head_trials(candidate_bank(records, whitener=stream_seed), heads, frames, modules)
    # A gap class shares all allocations and later records, so every frame is
    # aligned and demapped once; only record 0's two permutations differ
    # between its origins.
    rx, level = modules["varahf2300"], 100 if bw == 2750 else 0
    r = rx.RECORDS[level]
    prepared = []
    with banks.using(candidate_bank(records, whitener=stream_seed)):
        for frame in frames:
            row = dict(source=frame["source"], kind=frame["kind"], bw=bw, record=0, crc_clean=0)
            llrs = []
            try:
                audio, _ = _audio_window(frame)
                seg = np.concatenate([np.zeros(r.lead * r.dw50), np.asarray(audio, float)])
                llrs = [rx._onair_llr(mag[g:], level) for _, g, mag in rx._alignments(seg, rx._GUARD_TRIES, level)]
            except banks.Undecodable as exc:
                row["error"] = str(exc)
            prepared.append((row, llrs))
    trials = []
    for head in heads:
        chan, state = permutation(LENGTHS[bw][0][0], head)
        turbo_order, _ = permutation(LENGTHS[bw][0][1], state)
        records[bw, 0] = (chan, turbo_order, records[bw, 0][2])
        rows = []
        with banks.using(candidate_bank(records, whitener=stream_seed)):
            for template, llrs in prepared:
                # The best-ranked alignment that decodes, as decode_over takes it.
                found = next(((fr, llr) for fr, llr in ((rx.check_frame(rx.onair_to_frame(llr, level), level), llr)
                                                       for llr in llrs) if fr.crc_ok), None)
                payloads = [found[0].frame_bytes] if found else []
                row = dict(template, crc_clean=len(payloads), payload_hex=[p.hex() for p in payloads])
                if found:
                    _onair_evidence(row, varahf2300_tx.frame_to_onair(found[0].frame_bytes, level), found[1] < 0)
                rows.append(row)
        trials.append(dict(seed=head, evidence=_trial_summary(rows)))
    return trials


def _fast_confirm_class(bw, head, frames, stream, modules):
    gap = forward_chain(bw, head, len(INDEX[bw]))['records'][0]['gap_state']
    origins = [s for s, _ in seed_from_gap(gap, *LENGTHS[bw][0])]
    frames = [f for f in frames if f.get('kind') == 'index' and f.get('bw') == bw and f.get('record') == 0]
    result = dict(status='assumed' if not frames else 'unresolved', head=head if not frames else None,
                  class_heads=len(origins), trials=[])
    if not frames or stream['status'] != 'pinned':
        return result
    result['trials'] = _fast_head_trials(bw, origins, frames, stream['seed'], modules)
    pinned = _unique_decode_winner(result['trials'])
    if pinned:
        result.update(status='pinned', head=pinned['seed'], randomize_reachable=bool(R[pinned['seed']]))
    else:
        result['reason'] = 'Head requires exactly one head decoding clean frames from two witnesses.'
    return result


def _fast_recover_head(bw, frames, stream_evidence, modules, full_scan=False):
    """The chain head: every record-0 gap state the index frames fit, each with
    every head that reaches it, and a head only when one class and then one of
    its heads alone is consistent.

    Unless ``full_scan``, the gap states the 65,536 Randomize heads reach are
    searched first. A head found there is ``assumed``, not pinned: a class no
    Randomize head reaches could fit as well, and only the search over all of
    [0, 2**24) that runs when the prepass finds none rules that out."""
    frames = [f for f in frames if f.get('kind') == 'index' and f.get('bw') == bw
              and f.get('record') in range(min(3, len(LENGTHS[bw]))) and any(v is not None for v in f.get('lit', []))]
    result = dict(status='unresolved', head=None, classes=[], class_margin=None, trials=[])
    if not frames:
        result['reason'] = 'No usable index observations at records 0-2.'
        return result, stream_evidence
    if bw == 500 and not any(len(_source_frames([f['source'] for f in frames if f['record'] == rec])) >= 2 for rec in (1, 2)):
        result['reason'] = 'Need repeated record-1 or record-2 observations to read the stream seed.'
        return result, stream_evidence
    zero, seen = [], set()
    for frame in sorted((f for f in frames if f['record'] == 0), key=frame_confidence, reverse=True):
        identity = json.dumps({k: frame.get(k) for k in
            ('bw', 'record', 'first', 'span', 'bits', 'lit', 'references', 'col0', 'offsets')}, sort_keys=True)
        if identity not in seen:
            seen.add(identity)
            zero.append(frame)
    if not full_scan:
        result, stream = _recover_head_among(bw, frames, zero, stream_evidence, modules,
                                             randomize_gaps(*LENGTHS[bw][0]))
        if result['status'] == 'pinned':
            result.update(status='assumed', search='randomize', assumes='randomize-class',
                          reason='Unique among the classes Randomize heads reach; a head outside '
                                 'them was not searched for (full scan settles it).')
            return result, stream
    result, stream = _recover_head_among(bw, frames, zero, stream_evidence, modules, None)
    result['search'] = 'full'
    return result, stream


def _recover_head_among(bw, frames, zero, stream_evidence, modules, candidates):
    result = dict(status='unresolved', head=None, classes=[], class_margin=None, trials=[])
    # A state consistent with the evidence fits every frame, so one frame's
    # fits hold them all; a later frame is scanned only when an earlier one is
    # too damaged to hold any.
    states = []
    for frame in zero:
        states = index_states(frame, candidates)
        if states:
            break
    classes = [(gap, [s for s, _ in origins]) for gap, _ in states
               if (origins := seed_from_gap(gap, *LENGTHS[bw][0]))]
    if not classes:
        result['reason'] = 'No record-0 gap state fits with a head reaching it.' if zero else 'No record-0 observations.'
        return result, stream_evidence
    class_gaps = np.asarray([[r['gap_state'] for r in forward_chain(bw, heads[0], 3)['records']]
                             for _, heads in classes], dtype=np.uint64)
    _, scores, margin = _head_class_scores(frames, class_gaps)
    result.update(class_margin=margin, classes=[dict(gap_state=gap, heads=len(heads), score=float(score))
                                                 for (gap, heads), score in zip(classes, scores)])
    consistent = np.flatnonzero(scores - scores.min() < .1)
    if len(consistent) > 1:
        result.update(status='ambiguous', candidates=[classes[i][0] for i in consistent],
                      reason='More than one gap class fits the index frames within 0.1.')
        return result, stream_evidence
    heads = classes[consistent[0]][1]
    candidate_stream = stream_evidence
    if bw == 500:
        with banks.using(candidate_bank(_index_records(bw, heads[0]))):
            candidate_stream = fast_stream([f for f in frames if f['record'] in (1, 2)], modules=modules)
        result['stream'] = candidate_stream
    if candidate_stream['status'] != 'pinned':
        result['reason'] = 'Stream seed unresolved under the candidate class.'
        return result, stream_evidence
    trials = _fast_head_trials(bw, heads, [f for f in frames if f['record'] == 0], candidate_stream['seed'], modules)
    result['trials'] = trials
    pinned = _unique_decode_winner(trials)
    if pinned:
        result.update(status='pinned', head=pinned['seed'], randomize_reachable=bool(R[pinned['seed']]))
        return result, candidate_stream
    consistent = [t['seed'] for t in _consistent(trials)]
    if consistent:
        result.update(status='ambiguous', candidates=consistent)
    result['reason'] = 'Head requires exactly one head decoding clean frames from two witnesses.'
    return result, stream_evidence


def _fast_cq(head, seed, frames, modules):
    end = forward_chain(500, head)['records'][-1]['end_state']
    cq_seed = jump(end, 22315)
    bank = candidate_bank(cq=[_cq_record(cq_seed)], whitener=seed)
    evidence = confirmation_trial(bank, [f for f in frames if f.get('bw') == 'cq'], modules=modules)
    confirmed = evidence['clean_frames'] >= 2 and _witnesses(evidence) >= 2
    return dict(seed=cq_seed, status='confirmed' if confirmed else 'unconfirmed', evidence=evidence)


def settled(band):
    """Whether a chain entry's head stands, as found or under the Randomize assumption."""
    return band.get('status') in ('pinned', 'shared') or band.get('assumes') == 'randomize-class'


def fast_chain(frames, stream, full_scan=False):
    """Each bandwidth's chain head, confirmed by decodes under candidate banks."""
    modules = _receiver_modules()
    bands = {}
    chain = dict(status='unresolved', bandwidths=bands, cq=dict(seed=None, status='unresolved'))
    bands['500'], stream = _fast_recover_head(500, frames, stream, modules, full_scan)
    head = bands['500']['head']
    for bw in (2300, 2750):
        default = head if bw == 2300 else bands['2300']['head']
        evidence = [f for f in frames if f.get('kind') == 'index' and f.get('bw') == bw
                    and f.get('record') in range(len(INDEX[bw]))]
        entry = dict(status='assumed', head=default, class_margin=None, trials=[])
        bands[str(bw)] = entry
        if evidence and head is not None:
            predicted = forward_chain(bw, head, len(INDEX[bw]))
            gaps = np.array([[r['gap_state'] for r in predicted['records']]])
            measured = [f for f in evidence if any(v is not None for v in f.get('lit', []))]
            _, scores, _ = _head_class_scores(measured, gaps)
            error = float(scores[0]) / len(measured) if measured else None
            confirmation, origin = None, None
            if stream['status'] == 'pinned':
                confirmation = confirmation_trial(candidate_bank(_index_records(bw, head), whitener=stream['seed']),
                                                   evidence, modules=modules)
                if confirmation['clean_frames'] >= 2 and _witnesses(confirmation) >= 2:
                    origin = _fast_confirm_class(bw, head, evidence, stream, modules)
            if origin is not None and origin['head'] == head:
                entry.update(status='shared', head=head, predicted_error=error, confirmation=confirmation, origin=origin)
            else:
                entry, _ = _fast_recover_head(bw, evidence, stream, modules, full_scan)
                entry.update(predicted_error=error, confirmation=confirmation, origin=origin)
                bands[str(bw)] = entry
    if all(v['head'] is not None for v in bands.values()):
        chain['status'] = 'pinned' if any(v['status'] == 'pinned' for v in bands.values()) else bands['500']['status']
    assumed = sorted(bw for bw, v in bands.items() if v.get('assumes'))
    if assumed:
        chain['assumes'] = dict(heads=assumed, what='randomize-class')
    if head is not None and stream['status'] == 'pinned':
        chain['cq'] = _fast_cq(head, stream['seed'], frames, modules)
    return chain, stream


# --------------------------------------------------------------------------- #
# Control seed offset: the offset a bank adds to every keyed handshake seed,
# searched over all of [0, OFFSETS) in ascending order. CQ, beacon and UI
# headers are no evidence here: each literal fixes a generator state that
# several seeds reach, so none says which seed a bank keys it from.
OFFSETS = 1 << 16
KEYED = {name: kind for name, kind in vars(vf).items() if isinstance(kind, vf.BurstKind)}


@lru_cache(maxsize=1)
def _starts():
    return np.array([vf._start(i) for i in range(32768)], dtype=np.int64)


def _advance(state, draws):
    draws = np.asarray(draws, dtype=np.int64) & MASK
    a, c = MULT, INCR
    while np.any(draws):
        state = np.where(draws & 1, (state * a + c) & MASK, state)
        a, c = (a * a) & MASK, (a * c + c) & MASK
        draws = draws >> 1
    return state


def control_tones(kind, offsets, callsign):
    """The tones keyed burst ``kind`` to ``callsign`` carries, preamble first,
    under a bank with each control seed offset in ``offsets`` (any shape):
    :func:`vara_frames.handshake_tones` for many offsets at once."""
    burst = KEYED[kind]
    cs = vf.normalize_callsign(callsign)
    x = crc16_genibus(cs.encode('ascii')) + burst.seed_off + np.asarray(offsets, dtype=np.int64)
    state = _advance(_starts()[x & 32767], vf._g_hash(cs) + (x >> 15) + burst.preadv)
    alpha, lead = burst.tones, len(burst.preamble)
    out = np.empty(x.shape + (lead + burst.n_payload,), dtype=np.int16)
    out[..., :lead] = burst.preamble
    for j in range(burst.n_payload):
        state = step(state)
        p = (state * alpha.n_p) >> 24
        state = step(state)
        out[..., lead + j] = (alpha.base + alpha.parity(j, burst.par0) + 14 * p + 2 * ((state * 7) >> 24)) & 255
    return out


def _exchange(frame, row):
    """When and what a keyed frame aired. Two witnesses are one exchange only
    when they carry one tone sequence and nothing separates them in time."""
    utc = frame.get('utc') or frame.get('source', {}).get('utc')
    when = round(datetime.fromisoformat(str(utc).replace('Z', '+00:00')).timestamp() / 2) if utc else None
    return when, tuple(row.tolist())


def accept_offset(frames, *, error_fraction=.1, min_tones=12):
    """The control seed offset the keyed frames agree on, accepted once two
    families and two stations support one offset and a later frame's tones
    were predicted by it. Otherwise the surviving class is reported.

    A frame with a known addressee keeps only the offsets that explain it. A
    frame whose addressee is only a candidate heard elsewhere in the corpus
    votes for the offsets some candidate explains it at and never refutes:
    any call whose g_hash matches the true addressee's reproduces the frame at
    some other offset, so explained-somewhere is cheap, while explained at a
    given offset by a wrong call needs a full CRC collision as well.

    A receive-only recording names no station. There the one call explaining
    a frame stands in for its station: the addressee of a request, the sender
    of a response keyed by its own call. Two stand-ins count as two stations
    only from distinct exchanges, apart in time or in their tones."""
    if not 0 <= error_fraction < .5 or min_tones < 1:
        raise ValueError("invalid control evidence thresholds")
    survivors = np.arange(OFFSETS, dtype=np.int64)
    families, stations, inferred, seen, prefixes = set(), set(), set(), set(), []
    votes, clusters, credits, witnesses = {}, set(), defaultdict(list), []
    prediction = leader = None
    cache = {}

    def counted(vote):
        return vote is not None and len(vote['calls']) >= 2 and len(vote['stations'] | vote['inferred']) >= 2

    def qualified():
        """Survivors with two families and two stations, candidate votes
        counting only from two distinct calls and two distinct stations."""
        pool = survivors if len(survivors) == 1 else [d for d in votes if d in set(survivors.tolist())]
        out = []
        for d in pool:
            vote = votes.get(int(d))
            fam = families | (vote['families'] if counted(vote) else set())
            sta = stations | inferred | (vote['stations'] | vote['inferred'] if counted(vote) else set())
            if len(fam) >= 2 and len(sta) >= 2 and (len(survivors) == 1 or counted(vote)):
                out.append(int(d))
        return out

    def stand_in(scope, exchange, call):
        """Whether ``call`` may stand in for this exchange's unnamed station:
        not when the same exchange already stood in another call."""
        when, tones = exchange
        for (seen_when, seen_tones), other in credits[scope]:
            if other != call and seen_tones == tones and (None in (when, seen_when) or when == seen_when):
                return False
        credits[scope].append((exchange, call))
        return True

    for index, frame in enumerate(frames):
        source = frame.get('source', {})
        event = frame.get('event_id')
        if event is None and source.get('path') is not None:
            event = (source['path'], source.get('start'), source.get('stop'))
        if event is not None:
            event = str(event)
            if event in seen:
                continue
            seen.add(event)
        kinds = frame.get('kinds', [frame.get('kind')])
        calls = frame.get('callsigns', [frame.get('callsign')])
        row = np.array([-1 if v is None else v for v in frame['tones']], dtype=int)
        exchange = _exchange(frame, row)
        ready = qualified()
        eligible = len(ready) == 1
        if not eligible or ready[0] != leader:
            prediction, leader = None, ready[0] if eligible else None
        allowed, supported, predictions = np.zeros(len(survivors), bool), set(), []
        explanations, explaining, tests = set(), set(), []
        tested = explained = False
        for kind in kinds:
            lead, count = len(KEYED[kind].preamble), KEYED[kind].n_payload
            heard = row if frame.get('payload_only') else row[lead:]
            if len(heard) != count:
                raise ValueError(f'wrong tone count for {kind}')
            good = heard >= 0
            if good.sum() < min_tones:
                continue
            for call in calls:
                if not call:
                    continue
                tested = True
                key = kind, call
                if key not in cache:
                    cache[key] = control_tones(kind, np.arange(OFFSETS), call)[:, lead:]
                need = good.sum() - math.floor(good.sum() * error_fraction)
                everywhere = np.sum(cache[key][:, good] == heard[good], axis=1) >= need
                # Explained at any offset at all, surviving or not: a known
                # addressee's frame refutes the survivors it contradicts.
                explained |= bool(everywhere.any())
                family = f'keyed:{KEYED[kind].seed_off}'
                explanations.update((int(d), call, family) for d in np.flatnonzero(everywhere))
                model = cache[key][survivors]
                matches = np.sum(model[:, good] == heard[good], axis=1)
                mask = matches >= need
                allowed |= mask
                if mask.any():
                    supported.add(family)
                    explaining.add(call)
                    tests.append((call, everywhere))
                if eligible and len(survivors) == 1:
                    predictions.append(dict(kind=kind, callsign=call, tones=model[0].tolist(),
                                            matches=int(matches[0]), observed=int(good.sum())))
        if not tested:
            continue
        if not explained:
            # No candidate addressee explains it at any offset: it was keyed to
            # some other call, and says nothing about the offset.
            prefixes.append(dict(frame=index, unattributed=True, survivors=len(survivors)))
            continue
        # A called address is not the transmitting station's identity.
        station = frame.get('station') or source.get('remote')
        if frame.get('candidate'):
            # Retries to one addressee reproduce one explanation; it votes once.
            cluster = frozenset((d, call) for d, call, _ in explanations)
            if cluster in clusters:
                prefixes.append(dict(frame=index, candidate=True, repeated=True))
                continue
            clusters.add(cluster)
            named = defaultdict(set)
            for d, call, family in explanations:
                vote = votes.setdefault(d, dict(calls=set(), stations=set(), inferred=set(), families=set()))
                vote['calls'].add(call)
                vote['families'].add(family)
                named[d].add(call)
            for d, explainers in named.items():
                if station:
                    votes[d]['stations'].add(station.upper())
                elif len(explainers) == 1 and stand_in(d, exchange, call := next(iter(explainers))):
                    votes[d]['inferred'].add(call.upper())
            if eligible and prediction is None and any(d == leader for d, _, _ in explanations):
                prediction = dict(frame=index, D=leader, candidate=True)
            prefixes.append(dict(frame=index, candidate=True, offsets=len({d for d, _, _ in explanations})))
            continue
        survivors = survivors[allowed]
        if len(supported) == 1:
            families.update(supported)
        if supported:
            witnesses.extend(tests)
            if station:
                stations.add(station.upper())
            elif len(explaining) == 1 and stand_in('known', exchange, call := next(iter(explaining))):
                inferred.add(call.upper())
        if (eligible and len(survivors) == 1 and prediction is None and
                len({tuple(p['tones']) for p in predictions}) == 1):
            prediction = dict(frame=index, D=int(survivors[0]), codes=predictions)
        if eligible and prediction is None and len(survivors) > 1 and leader in survivors:
            prediction = dict(frame=index, D=leader, known=True)
        if not len(survivors):
            prediction = None
        prefixes.append(dict(frame=index, survivors=survivors.tolist() if len(survivors) <= 64 else len(survivors),
                             families=sorted(families), stations=sorted(stations), inferred=sorted(inferred)))
    ready = qualified()
    accepted = prediction is not None and ready == [prediction['D']]
    class_id = hashlib.sha256(survivors.astype('<u4').tobytes()).hexdigest()[:16]
    result = dict(status='ACCEPTED' if accepted else 'UNRESOLVED',
                  D=prediction['D'] if accepted else None,
                  surviving_class=survivors.tolist(), class_name=f'control-offset-class:{class_id}',
                  low=0, high=OFFSETS, families=sorted(families),
                  stations=sorted(stations), inferred=sorted(inferred), prediction=prediction, prefixes=prefixes,
                  votes={str(d): dict(calls=sorted(v['calls']), stations=sorted(v['stations']),
                                      inferred=sorted(v['inferred']), families=sorted(v['families']))
                         for d, v in votes.items() if len(v['calls']) >= 2 or len(v['stations'] | v['inferred']) >= 2})
    if accepted:
        d, vote = result['D'], votes.get(result['D'])
        vote = vote if counted(vote) else dict(calls=set(), stations=set(), inferred=set())
        observed, standing = stations | vote['stations'], inferred | vote['inferred']
        result['witnesses'] = dict(
            calls=sorted({call for call, at in witnesses if at[d]} | vote['calls']),
            stations=sorted(observed | standing),
            identity=('observed and inferred from addressees' if observed and standing else
                      'observed' if observed else 'inferred from addressees'))
    return result


# --------------------------------------------------------------------------- #
# Header literals. A heard CQ, beacon or UI header fixes the generator state
# behind it; the bank carries the literal that state draws. Several seeds reach
# any state, so one kind alone does not say which seed a bank keys it from,
# but every kind's seed moves by the same offset: the offsets each heard kind
# allows, from every seed in [0, HEADER_SEEDS) behind its built-in literal to
# every seed behind its heard one, are intersected, and an unheard kind is
# filled only when every surviving offset and every seed behind its built-in
# literal draw one header.
HEADER_SEEDS = 1 << 31
HEADER_ERRORS = 10


@lru_cache(maxsize=1)
def _cycle():
    """Every generator state in draw order from state 0, the place of each
    state in that order, and the header tone drawn from each place."""
    width = 1 << 12
    a, c = vf._lcg_jump_coeffs(width)
    columns = np.empty(width, np.int64)
    s = 0
    for i in range(width):
        columns[i] = s
        s = (a * s + c) & MASK
    rows = np.empty((width, width), np.int64)
    for j in range(width):
        rows[j] = columns
        columns = (columns * MULT + INCR) & MASK
    cycle = rows.T.reshape(-1)
    place = np.empty(SIZE, np.int32)
    place[cycle] = np.arange(SIZE, dtype=np.int32)
    tone = (50 + 14 * ((np.roll(cycle, -1) * 2) >> 24) + 2 * ((np.roll(cycle, -2) * 7) >> 24)).astype(np.uint8)
    return cycle.astype(np.int32), place, tone


def header_state(tones, errors=HEADER_ERRORS):
    """The one generator state whose header is within ``errors`` tones of the
    32 measured ``tones`` (unread tones as ``None``), else ``None``."""
    heard = np.array([-1 if v is None else v for v in tones], dtype=np.int64)
    if heard.shape != (32,):
        raise ValueError('a header has 32 tones')
    cycle, _, tone = _cycle()
    heard = heard[1:]
    # Most places are out of reach after half the tones; only those left are read on.
    half = 16
    misses = np.zeros(SIZE, np.uint8)
    for j in range(half):
        misses += np.roll(tone, -2 * j) != heard[j]
    places = np.flatnonzero(misses <= errors)
    misses = misses[places]
    for j in range(half, 31):
        misses += tone[(places + 2 * j) % SIZE] != heard[j]
    places = places[misses <= errors]
    return int(cycle[places[0]]) if len(places) == 1 else None


def header_literal(state):
    return (74, *map(int, vf.header_tones(state)))


def header_seeds(state, limit=HEADER_SEEDS):
    """Every seed in [0, limit) whose :func:`vara_frames.seed_state` is ``state``, ascending."""
    _, place, _ = _cycle()
    lo = np.arange(32768, dtype=np.int64)
    draws = (int(place[state]) - place[_starts()].astype(np.int64)) % SIZE
    seeds = lo + 32768 * (draws - 1)
    return np.sort(seeds[(draws >= 1) & (seeds < limit)])


@lru_cache(maxsize=None)
def _builtin_seeds(kind):
    return header_seeds(header_state(banks.BUILTIN.header(kind).tolist(), errors=0))


def heard_headers(observations, min_frames=2):
    """The state each header kind is heard drawing. Every header frame is
    decoded on its own; a state belongs to the kind most of its frames were
    observed as. A kind takes its state when every frame of it that decodes
    decodes to that one state, at least ``min_frames`` of them; a kind whose
    frames decode to two or more states stays open, with those states in its
    evidence."""
    votes = {kind: defaultdict(int) for kind in HEADER_KINDS}
    undecoded = defaultdict(int)
    for frame in observations:
        if frame.get('kind') != 'header' or frame.get('family') not in votes:
            continue
        state = header_state(frame['tones'])
        if state is None:
            undecoded[frame['family']] += 1
        else:
            votes[frame['family']][state] += 1
    owner = {}
    for state in {s for counts in votes.values() for s in counts}:
        counts = sorted(((votes[k].get(state, 0), k) for k in HEADER_KINDS), reverse=True)
        if counts[0][0] > counts[1][0]:
            owner[state] = counts[0][1]
    states, evidence = {}, {}
    for kind in HEADER_KINDS:
        heard = votes[kind]
        evidence[kind] = dict(frames=sum(heard.values()) + undecoded[kind], undecoded=undecoded[kind],
                              states=len(heard))
        if len(heard) > 1:
            evidence[kind]['conflict'] = {str(s): n for s, n in sorted(heard.items())}
            continue
        for state, n in heard.items():
            if owner.get(state) == kind and n >= min_frames:
                states[kind] = state
                evidence[kind]['support'] = n
    return states, evidence


def recover_headers(observations):
    """``({kind: (literal, provenance)}, evidence)`` from the header frames observed.
    A kind whose frames conflict is neither measured nor predicted."""
    states, evidence = heard_headers(observations)
    literals, offsets = predict_headers(states)
    literals = {kind: v for kind, v in literals.items() if 'conflict' not in evidence[kind]}
    return literals, dict(frames=evidence, kinds={kind: source for kind, (_, source) in literals.items()},
                          offset_count=None if offsets is None else len(offsets),
                          offsets=offsets if offsets is not None and len(offsets) <= 64 else None)


def predict_headers(heard):
    """Literals for every header kind: each heard kind's, and each unheard one
    the offsets every heard kind allows fix to a single state."""
    surviving = None
    for kind, state in heard.items():
        seeds = header_seeds(state, HEADER_SEEDS + OFFSETS)
        offsets = (seeds[:, None] - _builtin_seeds(kind)[None, :]).ravel()
        offsets = np.unique(offsets[(offsets >= 0) & (offsets < OFFSETS)])
        surviving = offsets if surviving is None else np.intersect1d(surviving, offsets)
    literals = {kind: (header_literal(state), 'measured') for kind, state in heard.items()}
    for kind in HEADER_KINDS:
        if kind in heard or surviving is None or not len(surviving):
            continue
        x = (surviving[:, None] + _builtin_seeds(kind)[None, :]).ravel()
        states = np.unique(_advance(_starts()[x & 32767], (x >> 15) + 1))
        if len(states) == 1:
            literals[kind] = (header_literal(int(states[0])), 'generated')
    offsets = None if surviving is None else surviving.tolist()
    return literals, offsets


def handshake_tones(row):
    bw = str(row["bw"])
    kind = vf.connect_request(bw) if row["kind"] == "CR" else vf.connect_response(bw)
    audio, rate = scanner.read(row["recording"])
    audio = scanner.to48k(audio, rate)
    sample = round(row["t"] * scanner.FS)
    n = len(kind.preamble) + kind.n_payload
    span = n * mk.HOP + mk.STRIDE
    clip = np.pad(audio[max(0, sample):max(0, sample + span)], (max(0, -sample), 0))
    shift = round((row.get("offset_hz") or 0) * mk.NFFT / scanner.FS)
    heard = np.asarray(mk.demod_tones(clip[:span], n, band=mk.band_for(bw, shift)))
    return np.where(heard < 0, -1, heard - shift)[len(kind.preamble):].tolist()


def recover_control(observations, handshakes=(), calls=()):
    frames = [dict(row, kind=row['code_kind']) for row in observations if row['kind'] == 'control']
    for row in handshakes:
        kinds = [name for name, kind in KEYED.items()
                 if kind in ([vf.connect_request(str(row['bw']))] if row['family'] == 'CR' else
                             [vf.connect_response(str(row['bw']), level) for level in (1, 2, 3, 4)])]
        frames.append(dict(row, kinds=kinds, candidate=not row.get('callsign'),
                           callsigns=[row['callsign']] if row.get('callsign') else list(calls), payload_only=True))
    # File order is capture order unless the observer supplies a shared clock.
    if frames and all(f.get('utc') is not None or f.get('source', {}).get('utc') is not None for f in frames):
        frames.sort(key=lambda f: str(f.get('utc', f.get('source', {}).get('utc'))))
    return accept_offset(frames)


def recover_phases(observations, **fit_options):
    measured = observe.lattice_rows(observations)
    fitted = fit.recover_cells(measured, **fit_options)
    return observe.materialize(measured, fitted['predictions']), dict(measured=measured, fit=fitted)


def register_bw500_phases(phases, evidence, observations, chain, stream):
    if np.all(phases['mod2_res'][:2, :393] == 128) or stream['status'] != 'pinned':
        return phases
    band = chain['bandwidths'].get('500', {})
    if not settled(band) or band.get('head') is None:
        return phases
    # Only a stage-2 leader that holds its margin offers its origin and bit-5
    # XOR alternatives: 10 per row, 100 combinations.
    choices = {row['row']: row['candidate_predictions'] for row in evidence['fit']['rows']
               if row['family'] == 'psk' and row['row'] < 2 and (row.get('leader') or {}).get('resolved')}
    if not all(choices.get(b) for b in (0, 1)) or math.prod(map(len, choices.values())) > 100:
        return phases
    frames = {}
    for row in observations:
        if row['kind'] == 'tone' and row.get('bw') == 500 and row.get('record') in (None, 3):
            source = row['source']
            frames[source['path'], source['start'], source['stop']] = dict(row, record=3)
    if len(frames) < 2:
        return phases
    record = {(500, 3): _generated_records(500, band['head'])[3]}
    combinations = list(product(choices[0], choices[1]))
    trials = []
    for i, predictions in enumerate(combinations):
        psk = {p['row']: (np.asarray(p['cols']), np.asarray(p['residue'])) for p in predictions}
        try:
            bank = candidate_bank(record, whitener=stream['seed'], psk=psk)
        except ValueError as exc:
            trials.append(dict(seed=i, evidence=_trial_summary([]), refused=str(exc)))
            continue
        # An unconstrained c0 scan can compensate a shifted phase table.
        trials.append(dict(seed=i, evidence=confirmation_trial(bank, list(frames.values()), body_origin=9)))
    winner = _unique_decode_winner(trials)
    evidence['bw500_registration'] = dict(trials=trials, chosen=winner['seed'] if winner else None)
    if winner is None:
        return phases
    selected = combinations[winner['seed']]
    evidence['bw500_registration'].update(head=band['head'], whitener=stream['seed'],
                                         confirmation=winner['evidence'])
    evidence['fit']['predictions'] = [p for p in evidence['fit']['predictions']
                                     if (p['family'], p['row']) not in (('psk', 0), ('psk', 1))] + list(selected)
    for row in evidence['fit']['rows']:
        if row['family'] == 'psk' and row['row'] < 2:
            row.update(materialized=True, materialization_reason='CRC-confirmed symbol origin')
    return observe.materialize(evidence['measured'], evidence['fit']['predictions'])


@lru_cache(maxsize=16)
def _generated_records(bw, head):
    state, records = int(head), []
    for rec, layout in enumerate(layouts()[bw][:len(LENGTHS[bw])]):
        chan, state = permutation(layout.n, state)
        turbo_order, state = permutation(layout.k, state)

        def take(n):
            nonlocal state
            state = step(state)
            return draw(state, n)
        records.append((chan, turbo_order, generate_other(bw, rec, take)))
    return tuple(records)


def plaintext_entries(bw, slot, result):
    """Exact entries determined from frame constraints: permutation positions, hop
    allocation per column and reference bins, None where open."""
    other = result.get('other') or {}
    allocation = [None] * (layouts()[bw][slot].symbols - 1)
    for col, value in zip(other.get('data_columns') or (), other.get('allocation') or ()):
        allocation[col] = value
    return dict(chan=result.get('chan'), turbo=result.get('turbo'), allocation=allocation,
                reference_bins=other.get('reference_bins'))


def write_recovered_bank(out, *, control, stream, chain, phases, phase_evidence,
                         observations, frame_fit=None, record_fit=None, handshakes=()):
    """Write every record the evidence confirms as a partial bank at ``out``.
    A record enters when CRC-clean frames decode under it, or when its chain
    head is pinned by such frames at another record."""
    if control['status'] != 'ACCEPTED' or stream['status'] != 'pinned':
        return dict(written=False, reason='control offset or independent whitener unresolved')
    records = {bw: [None] * SLOTS for bw in BANDWIDTHS}
    readings = []
    # The calls behind the offset, and whether their stations were named or stood in by addressees.
    provenance = dict(control=dict(source='measured', witnesses=control['witnesses']['calls'],
                                               identity=control['witnesses']['identity']))
    res = dict(ofdm=phases['mod1_res'], psk=phases['mod2_res'])
    for name, known in res.items():
        if np.any(known):
            provenance[f'{name}-phase'] = 'measured'
    confirmations = {}
    clean = 0
    modules = _receiver_modules()
    for bw in BANDWIDTHS:
        band = chain['bandwidths'].get(str(bw), {})
        head = band.get('head')
        if head is None:
            continue
        generated = _generated_records(bw, head)
        bank = candidate_bank(_index_records(bw, head), whitener=stream['seed'])
        for rec, record in enumerate(generated):
            layout = layouts()[bw][rec]
            if layout.kind != 'fsk':
                name, first = ('psk', 0) if layout.kind == 'psk' else ('ofdm', layout.first)
                if not (res[name][first:first + layout.carriers, :layout.symbols - 1] == 128).all():
                    continue
            heard = [f for f in observations if f.get('kind') == 'index' and
                     f.get('bw') == bw and f.get('record') == rec]
            confirmation = confirmation_trial(bank, heard, modules=modules) if heard else None
            registration = phase_evidence.get('bw500_registration', {})
            if (bw, rec) == (500, 3) and registration.get('head') == head and registration.get('whitener') == stream['seed']:
                confirmation = registration.get('confirmation')
            if confirmation:
                confirmations[f'{bw}/r{rec:02d}'] = confirmation
                clean += confirmation['crc_clean']
            verified = confirmation is not None and confirmation['crc_clean'] > 0
            if verified or settled(band):
                records[bw][rec] = record
                provenance[f'{bw}/r{rec:02d}'] = 'measured' if verified else 'generated'
    cq_chain = chain.get('cq', {})
    if cq_chain.get('status') == 'confirmed':
        readings.append(_cq_record(cq_chain['seed']))
        provenance['cq'] = 'measured'
        clean += cq_chain['evidence']['crc_clean']
    # A record completed from frame constraints, with its frames CRC-clean
    # under it, where no generator chain has supplied one; else the record a
    # generator behind its exact entries draws, marked generated.
    generators = {}
    for name, result in (frame_fit or {}).items():
        bw, rec = int(name.split('/r')[0]), int(name.split('/r')[1])
        is_cq = (bw, rec) == (500, CQ_SLOT)
        if readings if is_cq else records[bw][rec] is not None:
            continue
        entries = plaintext_entries(bw, rec, result)
        report = None
        if any(v is not None for table in entries.values() for v in table or ()):
            report = fit.fit_record(bw, rec, entries, **(record_fit or {}))
            generators[name] = dict(report, predicted=report['predicted'] is not None)
        if result.get('status') == 'COMPLETE':
            try:
                record = plaintext.record_tables(result)
            except ValueError as exc:
                confirmations[name] = dict(method='frame-fit', refused=str(exc))
                continue
            method, source = dict(method='frame-fit', crc_clean=result['crc_clean']), 'measured'
            clean += result['crc_clean']
        elif report is not None and report['predicted'] is not None:
            record, source = report['predicted'], 'generated'
            method = dict(method='generator', generated=report['generated'])
        else:
            continue
        if is_cq:
            readings.append(record)
        else:
            records[bw][rec] = record
        provenance['cq' if is_cq else name] = source
        confirmations[name] = method
    if not clean:
        return dict(written=False, reason='whitener needs a CRC-clean decode with recovered tables',
                    confirmation=confirmations, generators=generators)
    provenance['whitener'] = 'measured'
    literals, headers = recover_headers(observations)
    provenance.update({f'{kind}-header': source for kind, (_, source) in literals.items()})
    bank = Bank('recovered', records, readings, phases['mod1'], phases['mod2'],
                ofdm_res=phases['mod1_res'], psk_res=phases['mod2_res'],
                whitener=stream['seed'], control_offset=control['D'], provenance=provenance,
                headers={kind: tones for kind, (tones, _) in literals.items()})
    bank = settle_cq(bank, observations)
    bank = bank.replace(vectors=heard_vectors(bank, handshakes, confirmations))
    report = dict(coverage=dict(bank.coverage), confirmation=confirmations, generators=generators,
                  headers=headers, vectors=len(bank.vectors))
    try:
        banks.write(bank, out, partial=True)
    except (OSError, ValueError) as exc:
        return dict(report, written=False, reason=f'bank write failed: {exc}', failed=True)
    candidates = phase_candidates(phase_evidence)
    if candidates:
        _write(str(out) + '.candidates.json', candidates)
    return dict(report, written=True, candidates=len(candidates))


def heard_vectors(bank, handshakes, confirmations):
    """The bank's own proof from what was heard: each connect request heard
    keyed exactly as the bank keys it, and the first CRC-clean frame heard at
    each covered index level, as the bins the bank keys it with. One of each
    per callsign or level."""
    out, seen = [], set()
    with banks.using(bank):
        for row in handshakes:
            call, bw = (row.get('callsign') or '').upper(), int(row['bw'])
            if row['family'] != 'CR' or not call or (call, bw) in seen:
                continue
            kind = vf.connect_request(str(bw))
            tones = vf.handshake_tones(call, kind)
            if list(row['tones']) == tones[len(kind.preamble):]:
                seen.add((call, bw))
                out.append(dict(kind='connect', bw=bw, call=call, form='request', tones=tones))
        for name, confirmation in sorted(confirmations.items()):
            bw, rec = int(name.split('/r')[0]), int(name.split('/r')[1])
            if rec >= len(INDEX[bw]) or bank.records[bw][rec] is None:
                continue
            payload = next((p for row in confirmation.get('rows', ()) for p in row.get('payload_hex', ())), None)
            frame = None if payload is None else bytes.fromhex(payload)
            if frame is not None and vectors.frame_from_bins(vectors.column_bins(frame, bw, rec + 1), bw, rec + 1) == frame:
                out.append(dict(kind='frame', bw=bw, level=rec + 1, payload=payload,
                                bins=vectors.column_bins(frame, bw, rec + 1).tolist()))
    return out


CANDIDATE_KEYS = ('family', 'mapping', 'stride', 'direction', 'xor', 'state', 'sign', 'origin_offset',
                  'margin', 'resolved', 'r')


def phase_candidates(phase_evidence):
    """The stage-2 leader of every phase row the bank leaves open: kept beside
    the bank, never in it."""
    return [dict(table=row['family'], row=row['row'], **{k: row['leader'][k] for k in CANDIDATE_KEYS})
            for row in phase_evidence.get('fit', {}).get('rows', []) if row.get('leader') and not row['materialized']]


def settle_cq(bank, observations):
    """``bank`` with two cq readings settled by the heard cq frames that tell
    them apart; unchanged otherwise."""
    if len(bank.cq_readings) != 2:
        return bank
    heard = [f for f in observations if f.get('kind') == 'index' and f.get('bw') == 'cq']
    return cq.settle(bank, [power for frame in heard for power in _cq_powers(frame)])


def candidate_bank(records=(), *, cq=(), whitener=0, psk=None):
    """A partial bank holding only ``records`` (``{(bw, slot): record}``) and
    the cq readings: under it every other table is absent, so a decode that
    succeeds read nothing it was not given. Phase cells are unknown except the
    ``psk`` rows given as ``{row: (cols, residues)}``."""
    rows = {bw: [None] * SLOTS for bw in BANDWIDTHS}
    for (bw, slot), record in dict(records).items():
        rows[bw][slot] = record
    ofdm_rows, ofdm_cols, _ = PHASES['ofdm']
    psk_rows, psk_cols, _ = PHASES['psk']
    psk_phase = np.zeros((psk_rows, psk_cols), np.int64)
    psk_res = np.zeros((psk_rows, psk_cols), np.uint8)
    for row, (cols, residues) in (psk or {}).items():
        psk_phase[row, cols], psk_res[row, cols] = residues, 128
    return Bank('candidate', rows, cq, np.zeros((ofdm_rows, ofdm_cols), np.int64), psk_phase,
                ofdm_res=np.zeros((ofdm_rows, ofdm_cols), np.uint8), psk_res=psk_res,
                whitener=whitener)


def _covered(bank, frame):
    bw, rec = frame.get("bw"), frame.get("record")
    if bw == "cq":
        return bool(bank.cq_readings), "cq"
    if rec is None:
        return True, None
    return bank.records[bw][rec] is not None, f"{bw}/r{rec:02d}"


def _index_records(bw, head):
    """The index records a chain drawn from ``head`` gives ``bw``."""
    return {(bw, rec): record for rec, record in enumerate(_generated_records(bw, head)[:len(INDEX[bw])])}


def _cq_record(seed):
    """The cq record drawn from generator state ``seed``."""
    layout = layouts()[500][CQ_SLOT]
    chan, state = permutation(layout.n, seed)
    turbo_order, state = permutation(layout.k, state)

    def take(n):
        nonlocal state
        state = step(state)
        return draw(state, n)
    return chan, turbo_order, generate_other(500, CQ_SLOT, take)


def fast(paths, scan_paths, *, out, phase_fit_options=None, record_fit=None, heard=None, full_scan=False):
    """Recover a bank from observation files ``paths`` and scan rows
    ``scan_paths``; write it to ``out`` and the evidence beside it. Returns the
    write result, whose ``written`` says whether a bank was written.

    ``heard`` is the ``(texts, calls)`` this station's host logs report hearing
    (:func:`plaintext.heard_content`); with it, estimation from frame constraints runs
    under the recovered whitener on the records it reads. ``full_scan`` settles
    every chain head over the whole state range rather than assuming one."""
    vacant(out)
    Path(str(out) + '.candidates.json').unlink(missing_ok=True)
    # Tiers above 1 need the native kernel, so they run only when asked for.
    phase_fit_options = dict(top_tier=1) | (phase_fit_options or {})
    record_fit = dict(top_tier=1) | (record_fit or {})
    rows = [json.loads(line) for path in scan_paths for line in Path(path).read_text().splitlines() if line.strip()]
    calls = scanner.call_variants([*(row.get('call', '') for row in rows),
                                   *(call for row in rows for call in row.get('heard', ()))])
    frames = []
    for row in rows:
        if row.get('family') != 'handshake' or row.get('kind') not in ('CR', 'connect-response'):
            continue
        for bw in (row['bw'],) if row.get('bw') else ('500', '2300', '2750'):
            frames.append(dict(tones=handshake_tones(dict(row, bw=bw)), bw=bw,
                               callsign=row.get('call'),
                               family='CR' if row['kind'] == 'CR' else 'CONNECT_RESPONSE',
                               source=dict(path=row['recording'], start=row['t'], stop=None,
                                           remote=row.get('remote'), utc=row.get('utc'))))
    observations = observation_frames(paths, include_bands=True, include_headers=True)
    log.info('recover: %d observed frames, %d handshakes; control offset', len(observations), len(frames))
    control = recover_control(observations, frames, calls)
    log.info('recover: control offset %s; whitener and chain heads', control['status'])
    stream = dict(status='unresolved', seed=None, candidates=[], records={})
    chain, stream = fast_chain(observations, stream, full_scan)
    log.info('recover: whitener %s; phase cells', stream['status'])
    phases, phase_evidence = recover_phases(observations, **phase_fit_options)
    log.info('recover: phase cells fitted; BW500 registration')
    phases = register_bw500_phases(phases, phase_evidence, observations, chain, stream)
    known = {}
    if heard is not None and stream['status'] == 'pinned':
        log.info('recover: frame-fit walk')
        texts, heard_calls = heard
        contents = {(500, 1): plaintext.beacon_content(texts) if texts else None,
                    (500, CQ_SLOT): plaintext.cq_content(heard_calls) if heard_calls else None}
        known = plaintext.recover(paths, whitener(512, stream['seed']), contents=contents)
    log.info('recover: confirming records, header literals and writing the bank')
    result = write_recovered_bank(out, control=control, stream=stream,
                                  chain=chain, phases=phases, phase_evidence=phase_evidence,
                                  observations=observations, frame_fit=known or None,
                                  record_fit=record_fit, handshakes=frames)
    _write(str(out) + '.evidence.json', dict(stream=stream, chain=chain, control=control,
                                           phases=phase_evidence, phase_conflicts=phases['conflicts'],
                                           frame_fit={name: r.get('status') for name, r in known.items()},
                                           **result))
    log.info('recover: %s', 'bank written' if result['written'] else f"no bank: {result['reason']}")
    if result.get('failed'):
        raise ValueError(result['reason'])
    return result


#: Heads a BW500 record-0 class keeps for turbo decoding, ranked by how well
#: each one's permutations make the hard bits agree with their own re-encoded
#: parity; under a wrong head that agreement is a coin toss.
PRESCREEN = 8


@lru_cache(maxsize=1)
def _rsc_check():
    """Taps (a, b), a[0] = b[0] = 1, with sum_i a_i u[n-i] + b_i p[n-i] = 0 mod 2 for
    every constituent output: the local parity check of the recursive code, so
    one wrong bit spoils only the checks within its reach."""
    rng = np.random.default_rng(0)
    u = rng.integers(0, 2, 256)
    p, _, _ = turbo._enc_constituent(u)
    for taps in product((0, 1), repeat=8):
        a, b = (1, *taps[:4]), (1, *taps[4:])
        if not np.any((np.convolve(u, a) + np.convolve(p, b))[:len(u)] % 2):
            return np.array(a), np.array(b)
    raise RuntimeError('no local parity check of depth 4 fits the constituent code')


def parity_agreement(raw, p1, p2, n):
    """The fraction of the two constituent codes' local parity checks the hard
    bits of ``raw`` (on-air LLR rows, one per frame column) satisfy under channel
    order ``p1`` and turbo order ``p2``: near 1 under the true head, a coin toss
    under any other."""
    if not len(raw):
        return 0.
    coded = np.zeros((len(raw), max(p1) + 1))
    coded[:, np.asarray(p1[:raw.shape[1]], dtype=int)] = raw
    hard = (coded[:, :3 * n] < 0).astype(np.int64)
    sys = hard[:, 0::3]
    a, b = _rsc_check()
    depth = len(a) - 1
    held = 0
    for parity, inp in ((hard[:, 1::3], sys), (hard[:, 2::3], sys[:, np.asarray(p2[:n], dtype=int)])):
        check = sum(a[k] * inp[:, depth - k:n - k] + b[k] * parity[:, depth - k:n - k] for k in range(depth + 1)) % 2
        held += int(np.sum(check == 0))
    return held / (2 * (n - depth) * len(raw))


def _bw500_head_trials(bank, heads, frames, modules):
    """Align and demap once under ``bank``; only the two permutations depend on the head."""
    rx, decoder = modules["varahf500"], modules["turbo"]
    trials = []
    with banks.using(bank):
        r = rx.INDEX_RECORDS[1]
        place = rx._l3_tables(1)[-2]
        prepared = []
        for frame in frames:
            row = dict(source=frame["source"], kind=frame["kind"], bw=500, record=0, crc_clean=0)
            raw = []
            try:
                audio, onset = _audio_window(frame)
                end = int(onset + (frame["source"]["stop"] - frame["source"]["start"]) * 48000 / frame["source"]["rate"])
                start = max(0, end - (r.ncols + (frame.get("col0") or 0) + 1) * r.dw)
                _, lead, matched, band = rx._l3_align(audio, start, end, 1)
                row["reference_matches"] = int(matched)
                if band is not None:
                    for c0 in range(lead, len(band) - r.ncols + 1, r.ncols):
                        raw.append(rx._l3_llr(band, c0, 1, pooled=False)[place])
            except banks.Undecodable as exc:
                row["error"] = str(exc)
            prepared.append((row, raw))
        check_crc = lambda decoded: rx._l3_crc_ok(decoded, 1)
        if r.rate13 and len(heads) > PRESCREEN:
            started = time.perf_counter()
            stacked = np.array([bits for _, raw in prepared for bits in raw])
            scored = []
            for head in heads:
                p1, middle = permutation(LENGTHS[500][0][0], head)
                p2, _ = permutation(LENGTHS[500][0][1], middle)
                scored.append((parity_agreement(stacked, p1, p2, r.n_src), head))
            scored.sort(reverse=True)
            kept = [head for _, head in scored[:PRESCREEN]]
            log.info('recover: BW500 head class: %d heads over %d frame columns; kept %d by parity agreement '
                     '(best %.3f, last kept %.3f, first dropped %.3f), %.0f s', len(heads), len(stacked), len(kept),
                     scored[0][0], scored[len(kept) - 1][0], scored[len(kept)][0], time.perf_counter() - started)
            heads = kept
        for head in heads:
            p1, middle = permutation(LENGTHS[500][0][0], head)
            p2, _ = permutation(LENGTHS[500][0][1], middle)
            rows = []
            for template, raw in prepared:
                row = dict(template)
                payloads, words = [], []
                for bits in raw:
                    llr = np.zeros(r.coded)
                    llr[np.asarray(p1[:r.coded], dtype=int)] = bits
                    if r.rate13:
                        decoded = decoder.decode_r13(llr, r.n_src, np.asarray(p2[:r.n_src]), iters=12, check=check_crc)
                    else:
                        decoded = decoder.decode_from_coded_llr(llr, r.n_src, perm=np.asarray(p2[:r.n_src]), iters=12, check=check_crc)
                    if check_crc(decoded):
                        payloads.append(rx._dewhiten(decoded)[:r.frame])
                        words.append((decoded, bits < 0))
                row.update(crc_clean=len(payloads), payload_hex=[p.hex() for p in payloads])
                if len(words) == 1:
                    perm = np.asarray(p2[:r.n_src])
                    coded = (turbo.encode_r13(words[0][0], perm) if r.rate13
                             else turbo.encode(words[0][0], perm=perm))
                    _onair_evidence(row, coded[np.asarray(p1[:r.coded], dtype=int)], words[0][1])
                rows.append(row)
            trials.append(dict(seed=head, evidence=_trial_summary(rows)))
    return trials


def json_value(value):
    if isinstance(value, complex):
        return dict(real=value.real, imag=value.imag)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _write(path, value):
    path = Path(path)
    staging = path.with_name(f'.{path.name}.partial')
    staging.write_text(json.dumps(value, indent=2, default=json_value) + "\n")
    staging.replace(path)
