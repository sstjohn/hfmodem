# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Table-free measurements of received VARA bursts: index columns, MFSK headers,
tone and OFDM phase cells, and the phase-cell accumulation built on them.

Only physical geometry is fixed here; no symbol, allocation, reference or coding
table is read. ``lit`` is the body of an index frame in raw FFT bins, ``conf``
its per-column confidence and ``energies`` the per-bin power of each column over
the measured window, relative to that column's background. ``col0`` counts
training columns ahead of the body and ``offsets`` are alternatives to it.

BW500 index records 0, 1 and 2 are told apart by their reference columns: given
``references`` (the 24 column positions of each record and the bin each lights),
a frame is anchored where one record's references light, and the burst's length
only breaks a tie. Without references the record comes from physical length,
which cannot separate records 1 and 2 on a faded edge. Every burst that fits no
geometry is still written, as a ``burst`` row or an index row with
``record=None``, each with its ``reason``.

A recording is observed only when a receiver sidecar or a station session log
shows it is received audio; anything else is refused.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess

from hfhost import executables
import numpy as np
from scipy.fft import next_fast_len
from scipy.ndimage import binary_closing
from scipy.signal import fftconvolve, find_peaks, firwin, hilbert, resample_poly

from hfhost.recordings import audio_info
from hfmodem.core import wav
from hfmodem.kestrel.tx.bw500_pulse import PULSE as _P500
from hfmodem.kestrel.tx.tone_pulse import P8, P9

FS = 48000


@dataclass(frozen=True)
class Geometry:
    bw: int | str
    record: int | None
    fft: int
    first: int
    span: int
    cols: int
    lead: int
    bits: int | None = 3


# Physical dimensions of the index records: comb, column size, frame and training length.
_GEOMETRIES = (
    Geometry(500, 0, 2048, 54, 21, 124, 2),
    Geometry(500, 1, 1024, 27, 11, 228, 4),
    Geometry(500, 2, 1024, 27, 11, 226, 4),
    Geometry(2300, 0, 2048, 33, 64, 124, 2),
    Geometry(2300, 1, 1024, 17, 32, 228, 4, 3),
    Geometry(2300, 3, 512, 9, 16, 395, 12, 4),
    Geometry(2750, 0, 2048, 24, 80, 124, 2),
    Geometry(2750, 1, 1024, 12, 40, 228, 4, 3),
    Geometry(2750, 3, 512, 6, 20, 395, 12, 4),
    Geometry(2300, 2, 1024, 17, 32, 228, 6, 4),
    Geometry(2750, 2, 1024, 12, 40, 228, 6, 4),
)
_BW500 = {g.record: g for g in _GEOMETRIES if g.bw == 500}
_CQ = Geometry("cq", None, 2048, 54, 21, 92, 0, None)
_HEADER = Geometry(500, None, 2048, 50, 26, 32, 0)
_SHORTEST = min((g.lead + g.cols) * g.fft for g in _GEOMETRIES)

#: Reference columns that must light before a frame is anchored as a record. The
#: right record lights all 24 at its body; a wrong record or column lights a few.
REFERENCE_GUARD = 12


@dataclass(frozen=True)
class Reference:
    """A BW500 index record's 24 reference columns, as body column positions, and
    the bin each lights. These are the tables a bank sets, so they are an input."""
    cols: tuple
    bins: tuple


def references_from(bank):
    """``{record: Reference}`` for the BW500 index records ``bank`` holds."""
    return {record: Reference(*(tuple(map(int, a)) for a in bank.references(500, record)))
            for record in _BW500 if bank.records[500][record] is not None}


def _flac_info(path):
    with Path(path).open("rb") as stream:
        header = stream.read(42)
    if header[:4] != b"fLaC" or len(header) < 42 or header[4] & 127 != 0:
        raise ValueError(f"{path}: missing FLAC STREAMINFO")
    packed = int.from_bytes(header[18:26], "big")
    rate, total = packed >> 44, packed & ((1 << 36) - 1)
    channels, bits = ((packed >> 41) & 7) + 1, ((packed >> 36) & 31) + 1
    if not rate or not total:
        raise ValueError(f"{path}: FLAC length and rate unavailable without a whole-file read")
    return rate, total, channels, bits


def _recording_info(path):
    return audio_info(path)


def _read_audio(path, *, start, stop):
    """Native samples ``[start, stop)``, decoding only that window of a FLAC.

    ``core.wav.read`` restores a whole FLAC first; the FLAC decoder's
    --skip/--until seek instead. Scaling and first-channel selection match
    ``core.wav``.
    """
    path = Path(path)
    if path.suffix.lower() != ".flac":
        return wav.read(path, start=start, stop=stop)
    _, total, channels, bits = _flac_info(path)
    if not 0 <= start < stop <= total or bits not in (8, 16, 24, 32):
        raise ValueError(f"{path}: invalid FLAC sample window or format")
    exe = executables.executable_path("flac")
    if exe is None:
        raise FileNotFoundError("flac is not installed; it decodes FLAC recordings")
    run = subprocess.run([exe, "--decode", "--silent", "--stdout", "--force-raw-format",
                          "--endian=little", "--sign=signed", f"--skip={start}",
                          f"--until={stop}", str(path)], capture_output=True, check=True)
    raw = run.stdout
    expected = (stop - start) * channels * (bits // 8)
    if len(raw) != expected:
        raise ValueError(f"{path}: short FLAC window, {len(raw)} bytes of {expected}")
    if bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        a = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        a = (a ^ 0x800000) - 0x800000
    else:
        a = np.frombuffer(raw, {8: "i1", 16: "<i2", 32: "<i4"}[bits])
    return a.reshape(-1, channels)[:, 0].astype(np.float64) / (1 << (bits - 1))


def _upsampling(rate):
    """Integer factor to 48 kHz. A Kiwi's sidecar rounds its measured clock
    (11999 Hz, say); that is well inside a bin, so the nominal factor applies."""
    factor = round(FS / rate)
    if factor < 1 or abs(rate * factor - FS) > .001 * FS:
        raise ValueError(f"recording rate {rate} Hz is not a whole fraction of {FS} Hz")
    return factor


def _spectrum(x, start, count, fft, first, span):
    if start < 0 or start + count * fft > len(x) or count < 1:
        return None
    blocks = x[start:start + count * fft].reshape(count, fft)
    return np.abs(np.fft.rfft(blocks, axis=1)[:, first:first + span])


def _purity(m):
    power = m * m
    return float(np.mean(power.max(axis=1) / (power.sum(axis=1) + 1e-30)))


def _grid(x, start, stop, g, count=None):
    """Lock symbol phase by concentration, allowing carrier error in the band."""
    first = max(1, g.first - max(3, g.fft // 256))
    span = g.span + 2 * (g.first - first)
    count = min(80, (stop - start) // g.fft - 2) if count is None else count
    if count < 4:
        return start, 0.0

    def score(off):
        m = _spectrum(x, off, count, g.fft, first, span)
        return -1.0 if m is None else _purity(m)

    best = max(range(max(0, start - g.fft // 2), start + g.fft // 2, 32), key=score)
    for radius, step in ((32, 4), (4, 1)):
        best = max(range(max(0, best - radius), best + radius + 1, step), key=score)
    return best, score(best)


def _margin(fft):
    return max(3, fft // 256)


def _measure(x, start, count, g, threshold):
    """Lit bin, confidence and fractional offset per column, each column's power
    across the window relative to its own background, and the lit bins with the
    run's common fractional carrier error taken out (None where unlit)."""
    margin = _margin(g.fft)
    first = max(1, g.first - margin)
    m = _spectrum(x, start, count, g.fft, first, g.span + 2 * margin)
    peak = m.argmax(axis=1)
    # Off-grid tones leak into neighbouring bins; exclude that main lobe from noise.
    background = np.where(abs(np.arange(m.shape[1])[None, :] - peak[:, None]) <= 2,
                          np.nan, m)
    floor = np.nanmedian(background, axis=1) + 1e-15
    ratio = m[np.arange(count), peak] / floor
    conf = np.clip(1 - 1 / np.maximum(ratio, 1), 0, 1)
    lit = [int(k + first) if r >= threshold else None for k, r in zip(peak, ratio)]
    # Oversampling measures fractional bin error without assuming transmitted bins.
    blocks = x[start:start + count * g.fft].reshape(count, g.fft)
    fine = np.abs(np.fft.rfft(blocks, n=8 * g.fft, axis=1))
    centres = (peak + first) * 8
    search = centres[:, None] + np.arange(-4, 5)
    refined = search[np.arange(count), fine[np.arange(count)[:, None], search].argmax(axis=1)] / 8
    good = ratio >= threshold
    frac = ((refined + .5) % 1) - .5
    # Comb endpoints constrain integer error; absent edge bins leave it ambiguous.
    offset, fraction = None, 0.
    if np.count_nonzero(good) >= 8:
        low, high = np.percentile(refined[good], [2, 98])
        lower, upper = high - (g.first + g.span - 1), low - g.first
        fraction = np.angle(np.mean(np.exp(2j * np.pi * frac[good]))) / (2 * np.pi)
        integer = int(np.rint((lower + upper) / 2 - fraction))
        if -.5 < upper - lower < 1.5:
            offset = float(integer + fraction)
    # Near half a bin off, a tone lights either neighbour from column to column.
    aligned = [int(np.rint(r - fraction)) if ok else None for r, ok in zip(refined, good)]
    return lit, conf.tolist(), offset, (m / floor[:, None]) ** 2, aligned


def _bursts(x, bw):
    fft, hop = 2048, 512
    if len(x) < fft:
        return []
    blocks = np.lib.stride_tricks.sliding_window_view(x, fft)[::hop]
    m = np.abs(np.fft.rfft(blocks, axis=1))
    lo, hi = (45, 84) if bw == 500 else (5, 115)
    band = m[:, lo:hi]
    ratio = band.max(axis=1) / (np.median(band, axis=1) + 1e-15)
    on = binary_closing(ratio > 4.5, structure=np.ones(15))
    edges = np.diff(on.astype(int), prepend=0, append=0)
    filtered = fftconvolve(x, firwin(257, [lo * FS / fft, hi * FS / fft],
                                    fs=FS, pass_zero=False), "same")
    envelope = fftconvolve(filtered * filtered, np.ones(256) / 256, "same")
    noise = float(np.percentile(envelope, 15))
    spans = []
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if (b - a) * hop >= int(.8 * FS):
            left, right = max(0, int(a * hop)), min(len(x), int(b * hop + fft))
            local = envelope[left:right]
            gate = noise + .12 * max(0, float(np.percentile(local, 90)) - noise)
            active = np.flatnonzero(local > gate)
            if len(active):
                spans.append((left + int(active[0]), left + int(active[-1]) + 1))
    return spans


def _round(values):
    return [[float(f"{v:.3g}") for v in row] for row in values]


def _index(x, body, g, threshold, col0, training, *, measured=None):
    lit, conf, offset, energies = measured or _measure(x, body, g.cols, g, threshold)[:4]
    return dict(kind="index", bw=g.bw, record=g.record, first=g.first,
                span=g.span, fft=g.fft, bits=g.bits, lit=lit, conf=conf,
                col0=col0, offsets=([-2, -1, 0, 1, 2] if g.record is None
                                    and g.bw in (2300, 2750) else [-1, 0, 1]),
                training=training, energy_first=max(1, g.first - _margin(g.fft)),
                energies=_round(energies)), offset


def _failed(bw, reason, **facts):
    return dict(kind="burst", bw=bw, record=None, reason=reason, **facts)


def _unresolved(row, reason):
    row.update(record=None, reason=reason)
    if row["bw"] == 500:
        row["offsets"] = sorted(set(row["offsets"]) | {-2, -1, 0, 1, 2})
    return row


_NO_REFERENCES = "records 1 and 2 differ by two columns; length cannot separate them"


# --------------------------------------------------------------------------- #
# Reference-column classification (BW500 index records)

def _reference_scores(lit, fft, references):
    """``{record: (lit references, bin shift)}`` at every body column of a run.

    A whole-bin carrier error moves every lit bin together, so each start is
    scored at its best shift within the measurement margin.
    """
    lit = np.array([-1 << 20 if v is None else v for v in lit])
    shifts = np.arange(-_margin(fft), _margin(fft) + 1)
    scores = {}
    for record, g in _BW500.items():
        if g.fft != fft or record not in references:
            continue
        cols, bins = np.asarray(references[record].cols), np.asarray(references[record].bins)
        starts = np.arange(len(lit) - g.cols + 1)
        if not len(starts):
            continue
        counts = ((lit[starts[:, None] + cols] - bins)[:, :, None] == shifts).sum(axis=1)
        scores[record] = (counts.max(axis=1), shifts[counts.argmax(axis=1)])
    return scores


def _tie_break(tied, extent):
    """Among records whose references light equally, the one whose frame best
    fits the burst's measured extent; None while that cannot decide."""
    if extent is None:
        return None
    errors = {record: abs(start - extent[0]) + abs(end - extent[1])
              for record, (start, end) in tied.items()}
    best = min(errors.values())
    winners = [r for r, e in errors.items() if e == best]
    return winners[0] if len(winners) == 1 else None


def _extent(peak, cells):
    """Columns of a run as strong as a tenth of the burst's own reference cells."""
    gate = .1 * float(np.median(peak[cells]))
    active = np.flatnonzero(peak >= gate)
    return (int(active[0]), int(active[-1]) + 1) if len(active) else None


def _anchored_frames(x, a, b, threshold, references):
    """Frames found where a record's reference columns light, in and around a burst.

    The envelope cuts faded heads and tails, so the run measured reaches a frame
    either side; a frame is kept when it overlaps the burst by a quarter or more.
    Burst columns left outside every frame are reported, never dropped.
    """
    runs, candidates = {}, []
    for fft in sorted({g.fft for r, g in _BW500.items() if r in references}, reverse=True):
        g0 = next(g for r, g in _BW500.items() if g.fft == fft and r in references)
        reach = (max(g.lead + g.cols for g in _BW500.values() if g.fft == fft) + 2) * fft
        off, _ = _grid(x, a, b, g0)
        start = off - min(reach, off) // fft * fft
        count = (min(len(x), b + reach) - start) // fft
        if count < g0.cols:
            continue
        lit, conf, _, energies, aligned = _measure(x, start, count, g0, threshold)
        scores = _reference_scores(aligned, fft, references)
        runs[fft] = (start, lit, conf, energies, scores)
        for record, (s, shift) in scores.items():
            g = _BW500[record]
            for c in np.flatnonzero(s >= REFERENCE_GUARD):
                # Bodies only: a chained frame's "training" is its predecessor's tail.
                lo, hi = start + c * fft, start + (c + g.cols) * fft
                if min(hi, b) - max(lo, a) >= (hi - lo) / 4:
                    candidates.append((int(s[c]), fft, record, int(c), int(shift[c]), lo, hi))
    taken = []
    for score, fft, record, c, shift, lo, hi in sorted(candidates, reverse=True):
        if any(lo < t[6] and hi > t[5] for t in taken):
            continue
        start, lit, _, energies, scores = runs[fft]
        g = _BW500[record]
        rivals = {r: (int(c2) - _BW500[r].lead, int(c2) + _BW500[r].cols)
                  for r, (s, _) in scores.items() if r != record
                  for c2 in np.flatnonzero(s == score)
                  if c2 < c + g.cols and c2 + _BW500[r].cols > c}
        reason = None
        if rivals:
            extent = _extent(energies.max(axis=1), c + np.asarray(references[record].cols))
            winner = _tie_break({record: (c - g.lead, c + g.cols), **rivals}, extent)
            if winner is None:
                reason = f"reference tie between records {sorted([record, *rivals])}"
            elif winner != record:
                continue
        taken.append((score, fft, record, c, shift, lo, hi, reason))
    frames = []
    for score, fft, record, c, shift, lo, hi, reason in taken:
        start, lit, conf, energies, scores = runs[fft]
        g = _BW500[record]
        chained = any(t[1] == fft and t[2] == record and t[3] + g.cols == c for t in taken)
        training = None if chained or c < g.lead else lit[c - g.lead:c]
        col0 = 0 if training is None else g.lead
        body = start + c * fft
        sl = slice(c, c + g.cols)
        row, _ = _index(x, body, g, threshold, col0, training,
                        measured=(lit[sl], conf[sl], None, energies[sl]))
        row.update(family="session", reference=dict(
            score=score, shift=shift,
            scores={r: int(s[c]) if c < len(s) else 0 for r, (s, _) in scores.items()}))
        if reason:
            _unresolved(row, reason)
        frames.append((body - col0 * fft, body + g.cols * fft, [row]))
    if not frames:
        return []
    for lo, hi in _uncovered((a, b), _merge([(f[0], f[1]) for f in frames])):
        if hi - lo >= 16 * 1024:
            frames.append((lo, hi, [_failed(500, "burst columns outside every reference-matched frame")]))
    return sorted(frames, key=lambda f: f[0])


def _uncovered(span, covered):
    a, b = span
    gaps, cursor = [], a
    for lo, hi in covered:
        if lo > cursor:
            gaps.append((cursor, min(lo, b)))
        cursor = max(cursor, hi)
    if cursor < b:
        gaps.append((cursor, b))
    return [(lo, hi) for lo, hi in gaps if hi > lo]


def _classify(x, start, stop, row, threshold, references):
    """Re-anchor a BW500 index frame found by length on its reference columns,
    within three columns of where length put it."""
    fft = row["fft"]
    body = stop - len(row["lit"]) * fft
    reach = 3
    longest = max(g.cols for r, g in _BW500.items() if g.fft == fft)
    run = body - reach * fft
    count = longest + 2 * reach
    if run < 0 or run + count * fft > len(x):
        return start, stop, _unresolved(row, "reference columns run past the read window")
    g0 = next(g for g in _BW500.values() if g.fft == fft)
    lit, conf, _, energies, aligned = _measure(x, run, count, g0, threshold)
    scores = _reference_scores(aligned, fft, references)
    best = {r: (int(s[:2 * reach + 1].max()), int(s[:2 * reach + 1].argmax()),
                int(shift[s[:2 * reach + 1].argmax()])) for r, (s, shift) in scores.items()}
    if not best or max(v[0] for v in best.values()) < REFERENCE_GUARD:
        top = max((v[0] for v in best.values()), default=0)
        return start, stop, _unresolved(row, f"reference columns unmatched (best {top} of 24)")
    score = max(v[0] for v in best.values())
    tied = [r for r, v in best.items() if v[0] == score]
    if len(tied) > 1:
        return start, stop, _unresolved(row, f"reference tie between records {sorted(tied)}")
    record = tied[0]
    _, c, shift = best[record]
    g = _BW500[record]
    new_body = run + c * fft
    training = row.get("training")
    if training is not None and new_body - g.lead * fft >= 0:
        training = _measure(x, new_body - g.lead * fft, g.lead, g, 0)[0]
    col0 = g.lead if training is not None else row["col0"]
    fresh, _ = _index(x, new_body, g, threshold, col0, training,
                      measured=(lit[c:c + g.cols], conf[c:c + g.cols], None,
                                energies[c:c + g.cols]))
    fresh.update(family=row.get("family", "session"), reference=dict(
        score=score, shift=shift, scores={r: v[0] for r, v in best.items()}))
    head = start if start < body - row["col0"] * fft else new_body - col0 * fft
    return head, new_body + g.cols * fft, fresh


# --------------------------------------------------------------------------- #
# Index bursts and headers

def _beacon_header(x, body):
    g = _HEADER
    lo = max(0, body - g.cols * g.fft - int(.7 * FS))
    if body - lo < g.cols * g.fft:
        return None
    # Adjacent gap hypotheses share almost all header FFTs.
    blocks = np.lib.stride_tricks.sliding_window_view(x[lo:body], g.fft)[::32]
    m = np.abs(np.fft.rfft(blocks, axis=1))[:, 42:84]
    power = m * m
    q = power.max(axis=1) / (power.sum(axis=1) + 1e-30)
    at = (np.arange(len(m) - (g.cols - 1) * (g.fft // 32))[:, None]
          + np.arange(g.cols) * (g.fft // 32))
    score = q[at].mean(axis=1)
    bins = m.argmax(axis=1)[at] + 42
    raster = np.mean(bins % 2 == 0, axis=1)
    eligible = np.flatnonzero((score > .2) & (np.maximum(raster, 1 - raster) >= .8))
    for candidate in eligible[np.argsort(score[eligible])[::-1]]:
        if len(np.unique(bins[candidate])) < 6:
            continue
        h, hp = _grid(x, lo + int(candidate) * 32, body, g, g.cols)
        hm = _spectrum(x, h, g.cols, g.fft, 42, 42)
        tones = hm.argmax(axis=1) + 42
        if (h + g.cols * g.fft <= body and hp > .2
                and max(np.mean(tones % 2 == p) for p in (0, 1)) >= .8
                and len(np.unique(tones)) >= 6):
            return h
        return None
    return None


def _beacon_frames(x, threshold):
    """Find complete narrow index bodies independently of per-hop burst gates."""
    fft, hop = 1024, 256
    g = _BW500[1]
    hg = _HEADER
    columns, header_samples = g.lead + g.cols, hg.cols * hg.fft
    if len(x) < header_samples + (columns + 12) * fft:
        return
    blocks = np.lib.stride_tricks.sliding_window_view(x, fft)[::hop]
    m = np.abs(np.fft.rfft(blocks, axis=1))[:, 23:42]
    power = m * m
    purity = power.max(axis=1) / (power.sum(axis=1) + 1e-30)
    # A complete body integrates through fades that fragment the per-hop gate.
    width = (columns - 1) * fft // hop + 1
    integrated = np.convolve(purity, np.ones(width) / width, "valid")
    # Edge windows have no preceding noise from which to measure prominence.
    peaks, _ = find_peaks(np.r_[0., integrated, 0.], distance=700,
                         prominence=.02, height=.22)
    for peak in peaks - 1:
        off, quality = _grid(x, int(peak * hop), len(x), g, g.cols)
        back = min(header_samples // fft, off // fft)
        first = off - back * fft
        m = _spectrum(x, first, min(back + 352, (len(x) - first) // fft), fft, 23, 19)
        if m is None or len(m) < back + 214 or quality < .25:
            continue
        power = m * m
        q = power.max(axis=1) / (power.sum(axis=1) + 1e-30)
        # A strong header can pull the integrated peak earlier than the body.
        ends = range(max(columns + 4, back + 200), min(back + 336, len(q) - 12))
        if not ends:
            continue
        end = max(ends, key=lambda j: np.mean(q[j-12:j]) - np.mean(q[j:j+12]))
        start = end - columns
        body = first + start * fft
        if min(np.mean(q[a:a+56]) for a in range(start+4, end-55, 56)) < .22:
            continue
        body_bins = m[start+4:end].argmax(axis=1)
        if np.mean(body_bins[1:] != body_bins[:-1]) < .6:
            continue
        noise = np.mean(q[end:end+12])
        if np.mean(q[end-2:end]) < noise + .1 or np.mean(q[end:end+2]) > noise + .06:
            continue
        starts = [j for j in range(start - 2, start + 3)
                  if np.mean(q[j-2:j]) < noise + .06
                  and np.mean(q[j:j+2]) > noise + .1]
        if not starts:
            continue
        # Record 2 starts two columns later at the same measured end; its onset
        # must be excluded independently before length says record 1.
        certain = start in starts and start + 2 not in starts
        h = _beacon_header(x, body)
        if h is None:
            continue
        selected = g if certain else Geometry(500, None, 1024, 27, 11, 228, 4)
        training = _measure(x, body, 4, g, 0)[0]
        index, offset = _index(x, body + 4 * fft, selected, threshold, 4, training)
        index["family"] = "beacon"
        if not certain:
            _unresolved(index, _NO_REFERENCES)
        tones = _measure(x, h, 32, hg, 0)[0]
        yield h, first + end * fft, [dict(kind="header", family="beacon", tones=tones,
                                        offset_bins=None if offset is None else offset * 2), index]


def _is_index_500(row):
    return row["kind"] == "index" and row["bw"] == 500


def _frames(x, bw, threshold, *, compound=False, references=None):
    frames = list(_burst_frames(x, bw, threshold, compound=compound, references=references))
    if bw in (None, 500):
        for recovered in _beacon_frames(x, threshold):
            matches = [i for i, (_, end, rows) in enumerate(frames)
                       if abs(end - recovered[1]) < .25 * FS
                       and any(_is_index_500(r) and r["fft"] == 1024 for r in rows)]
            if not matches:
                frames = [f for f in frames if f[2][0]["kind"] != "burst"
                          or f[1] <= recovered[0] or f[0] >= recovered[1]]
                frames.append(recovered)
            elif recovered[2][-1]["record"] is not None:
                for i in matches:
                    if (frames[i][2][-1]["record"] is None
                            or all(r["kind"] != "header" for r in frames[i][2])):
                        frames[i] = recovered
            else:
                # A noisy envelope must not overrule evidence for record 2
                # from independently measured symbol edges.
                for i in matches:
                    if frames[i][2][-1]["record"] == 1 and "reference" not in frames[i][2][-1]:
                        frames[i] = recovered
    if references:
        for i, (start, stop, rows) in enumerate(frames):
            index = rows[-1]
            if _is_index_500(index) and "reference" not in index:
                start, stop, rows[-1] = _classify(x, start, stop, index, threshold, references)
                frames[i] = (start, stop, rows)
    yield from sorted(frames, key=lambda f: f[0])


def _burst_frames(x, bw, threshold, *, compound=False, references=None):
    for a, b in _bursts(x, bw):
        duration = b - a
        edge = a <= 0 or b >= len(x)
        # Header geometry must determine timing independently of body tables.
        h, hp = _grid(x, a, b, _HEADER, 32)
        candidates = []
        hm = _spectrum(x, h, 32, 2048, 42, 42)
        header_bins = None if hm is None else hm.argmax(axis=1) + 42
        raster = 0 if header_bins is None else max(np.mean(header_bins % 2 == p) for p in (0, 1))
        is_header = (hp > .42 and raster >= .8 and header_bins is not None
                     and len(np.unique(header_bins)) >= 6)
        if bw in (None, 500) and duration > 4.8 * FS and is_header:
            for family, g in (("beacon", _BW500[1]), ("cq", _CQ)):
                nominal = h + 32 * 2048
                # The gap is measured: CQ senders can pause for almost half a second.
                for start in range(nominal, min(nominal + int(.7 * FS), b - g.cols * g.fft + g.fft) + 1, g.fft):
                    off, purity = _grid(x, start, b, g)
                    end = off + (g.lead + g.cols) * g.fft
                    error = abs(end - b) / g.fft
                    if end <= len(x) and error < 3:
                        candidates.append((purity - .015 * error, family, g, off))
        if candidates:
            quality, family, g, off = max(candidates, key=lambda c: c[0])
            if quality > .32:
                training = None
                if g.lead:
                    training = _measure(x, off, g.lead, g, 0)[0]
                col0 = g.lead
                if family == "cq":
                    count = max(0, (off - (h + 32 * 2048)) // g.fft)
                    if count:
                        prefix = _measure(x, off - count * g.fft, count, g, threshold)[0]
                        trailing = []
                        for value in reversed(prefix):
                            if value is None:
                                break
                            trailing.append(value)
                        training = list(reversed(trailing)) or None
                        col0 = len(training or [])
                index, offset = _index(x, off + g.lead * g.fft, g, threshold, col0, training)
                index["family"] = family
                if family == "beacon" and not references:
                    # A header does not distinguish the two body lengths when
                    # the proposed leading columns are actually the quiet gap.
                    lead = _spectrum(x, off, 2, g.fft, 23, 19)
                    tail = _spectrum(x, off + (g.lead + g.cols) * g.fft,
                                     2, g.fft, 23, 19)
                    end_error = abs(off + (g.lead + g.cols) * g.fft - b) / g.fft
                    if (tail is None or _purity(lead) < _purity(tail) + .1
                            or end_error > .4):
                        _unresolved(index, _NO_REFERENCES)
                tones = _measure(x, h, 32, _HEADER, 0)[0]
                # Offset is reported on the header's grid, not the body's grid.
                header = dict(kind="header", family=family, tones=tones,
                              offset_bins=None if offset is None else offset * 2048 / g.fft)
                yield h, off + (g.lead + g.cols) * g.fft, [header, index]
                continue
        if references and bw in (None, 500):
            anchored = _anchored_frames(x, a, b, threshold, references)
            if any(rows[0]["kind"] == "index" for _, _, rows in anchored):
                yield from anchored
                continue
        candidates = []
        for g in _GEOMETRIES:
            if bw is not None and g.bw != bw:
                continue
            expected = (g.cols + g.lead) * g.fft
            frames = max(1, round((duration / g.fft - g.lead) / g.cols))
            error = abs(duration - (g.lead + frames * g.cols) * g.fft) / g.fft
            trimmed = False
            if error > 3:
                if not compound:
                    continue
                # A short remote control can touch the index over. Anchor its
                # body by the measured end and physical frame length, then
                # require strong one-hot concentration. No reference bins or
                # host levels enter this alternative boundary measurement.
                frames = max(1, int((duration / g.fft - g.lead) / g.cols))
                expected = (g.lead + frames * g.cols) * g.fft
                prefix = duration - expected
                if not 0 < prefix < 1.3 * FS:
                    continue
                off, purity = _grid(x, b - expected, b, g)
                error = abs(off + expected - b) / g.fft
                if purity < .7 or off < a or error > 3:
                    continue
                trimmed = True
            else:
                off, purity = _grid(x, a, b, g)
            if off + expected <= len(x):
                if trimmed and g.bw in (2300, 2750) and g.fft == 1024:
                    # End anchoring cannot distinguish the four/six training
                    # columns when their preceding control boundary is lost.
                    g = Geometry(g.bw, None, g.fft, g.first, g.span, g.cols, g.lead, None)
                candidates.append((purity - .015 * error, g, off, frames))
        if not candidates:
            if bw in (None, 500) and is_header and 1.2 * FS < duration < 2 * FS:
                tones = _measure(x, h, 32, _HEADER, 0)[0]
                yield h, h + 32 * 2048, [dict(kind="header", family=None, tones=tones,
                                             offset_bins=None)]
            else:
                yield a, b, [_failed(bw, "cut by the read window" if edge else
                                     "shorter than half of any index frame" if duration < _SHORTEST / 2 else
                                     "length fits no index geometry within 3 columns"
                                     if not references or bw not in (None, 500) else
                                     "no reference columns matched and length fits no index geometry")]
            continue
        quality, g, off, frames = max(candidates, key=lambda c: c[0])
        if quality < .32:
            yield a, b, [_failed(bw, "column purity below 0.32")]
            continue
        reason = None
        # Two columns separate BW500 records 1/2; an uncertain edge cannot decide.
        if g.bw == 500 and g.fft == 1024:
            n = (b - off) / g.fft
            if abs(n - (g.lead + frames * g.cols)) > .4:
                g = Geometry(500, None, 1024, 27, 11, g.cols, 4)
                reason = _NO_REFERENCES
        if g.bw in (2300, 2750) and g.fft == 1024:
            n = (b - off) / g.fft - frames * g.cols
            if min(abs(n - 4), abs(n - 6)) > .4:
                g = Geometry(g.bw, None, g.fft, g.first, g.span, g.cols, g.lead, None)
        if g.record is None and g.bw in (2300, 2750) and g.fft == 1024:
            reason = "training of four or six columns cannot be told apart by length"
        training = _measure(x, off, g.lead, g, 0)[0]
        for frame in range(frames):
            body = off + (g.lead + frame * g.cols) * g.fft
            if body + g.cols * g.fft > len(x):
                yield body, b, [_failed(bw, "cut by the read window")]
                break
            index, _ = _index(x, body, g, threshold, g.lead if frame == 0 else 0,
                              training if frame == 0 else None)
            if g.bw == 500:
                index["family"] = "session"
            if reason:
                index["reason"] = reason
            if g.record is None and g.bw == 500:
                index["offsets"] = list(range(-1 - 2 * frame, 2 + 2 * frame))
            yield off if frame == 0 else body, body + g.cols * g.fft, [index]


# --------------------------------------------------------------------------- #
# Tone and OFDM phase cells

_PULSES = {"P500": np.asarray(_P500), "P8": np.asarray(P8), "P9": np.asarray(P9)}


@dataclass(frozen=True)
class ToneGeometry:
    bw: int
    record: int
    step: int
    stagger: tuple
    pulse: str
    columns: int                  # reference plus body, excluding eight lead pulses
    order: int = 4

    @property
    def centres(self):
        return 1500 + self.step * (np.arange(len(self.stagger)) - (len(self.stagger) - 1) / 2)


_S3 = (0, 176, 336)
_TONES = [ToneGeometry(500, 3, 300, (0, 256), "P500", 394, 2),
          ToneGeometry(500, 4, 300, (0, 256), "P500", 394),
          ToneGeometry(500, 5, 180, _S3, "P8", 375)]
for _bw, _steps in ((2300, (600, 500, 320, 228, 210)),
                    (2750, (900, 660, 420, 320, 250, 210))):
    for _r, (_nb, _step, _cols) in enumerate(zip((3, 4, 6, 8, 10, 13), _steps,
                                                (375, 364, 354, 351, 348, 348)), 4):
        _TONES.append(ToneGeometry(_bw, _r, _step, _S3 if _nb == 3 else
                                  tuple(256 * (b % 2) for b in range(_nb)),
                                  "P500" if _r < 6 else "P8" if _r < 8 else "P9", _cols))


def _matched(x, centre, pulse, df=0):
    """Pulse-matched band samples, centred on each pulse."""
    t = np.arange(len(x))
    return fftconvolve(x * np.exp(-2j * np.pi * (centre + df) * t / FS),
                       _PULSES[pulse][::-1], "same")


def _sample(y, stagger, n0, count):
    """Cells at each band's stagger on the 512-sample pulse grid, for a measured count."""
    k = n0 + np.asarray(stagger)[:, None] + 512 * np.arange(count)
    return np.take_along_axis(y, np.clip(k, 0, y.shape[1] - 1), 1)


def _phase_conf(v, noise):
    return np.clip(1 - noise / np.maximum(abs(v), 1e-30), 0, 1)


def _lattice_units(v):
    """Canonical [0,128) phases, including a negative epsilon rounding to 128."""
    phase = (np.angle(v) * 128 / (2 * np.pi)) % 128
    return np.where(phase >= 128, 0., phase)


def _tone_cells(x, g, onset, end, *, matched=None):
    """Energy timing only. No grid-row de-rotation or data-dependent CFO removal.

    Random grid increments need not have a nonzero M-th-power mean, so that
    collapse is not a reliable timing objective without a grid. Maximise pulse
    energy instead. Phase[0] uses estimated t=8 (QPSK grid j=0); retain +/-2
    columns of onset uncertainty, including the BW500 DBPSK reference at t=9
    when that geometry remains ambiguous. The phase anchor then differs by an
    unknown band constant; increments remain valid. Carrier drift is left in the
    observations deliberately.
    """
    y = (np.stack([_matched(x, c, g.pulse) for c in g.centres])
         if matched is None else matched)
    e = abs(y[0]) ** 2
    n = len(e) // 512 * 512
    p0 = int(e[:n].reshape(-1, 512).sum(0).argmax())
    # The gate catches the pulse support, before its centre. Find the first
    # significant pulse on this phase, rather than assuming gate==symbol centre.
    k = np.arange(p0, len(e), 512)
    local = e[k]
    gate = .12 * np.percentile(local[(k >= onset) & (k < end)], 85)
    active = k[(k >= onset - 512) & (k < end) & (local > gate)]
    if not len(active):
        return None
    n0 = int(active[0])
    count = min(8 + g.columns, (len(x) - n0 - max(g.stagger) - 1) // 512 + 1)
    if count < 30:
        return None
    offsets = np.arange(-48, 49)
    scores = [np.sum(abs(_sample(y, g.stagger, n0 + int(d), count)) ** 2) for d in offsets]
    n0 += int(offsets[int(np.argmax(scores))])
    cells = _sample(y, g.stagger, n0, count)
    outside = np.r_[abs(y[:, :max(1, onset - 2048)]).ravel(),
                    abs(y[:, min(len(x) - 1, end + 2048):]).ravel()]
    noise = max(float(np.median(outside)) if len(outside) else 0,
                float(np.median(abs(cells))) * .001)
    return cells, n0, _phase_conf(cells, noise)


def _joint_tone_spans(y, g):
    """Simultaneous band illumination separates a tone body from adjacent control.

    Gateway replies often concatenate a short single-tone control with the
    multiband body. A broadband energy gate merges them. On the pulse grid,
    require all stagger-corrected bands, without using any phase/grid table.
    """
    n = y.shape[1] // 512 * 512
    p0 = int((abs(y[0, :n]) ** 2).reshape(-1, 512).sum(0).argmax())
    count = (y.shape[1] - p0 - max(g.stagger) - 1) // 512 + 1
    cells = _sample(y, g.stagger, p0, count)
    power = abs(cells) ** 2
    scale = np.percentile(power, 90, axis=1)[:, None]
    illuminated = np.all(power > .12 * np.maximum(scale, 1e-30), axis=0)
    illuminated = binary_closing(illuminated, structure=np.ones(7))
    edges = np.diff(illuminated.astype(int), prepend=0, append=0)
    return [(p0 + int(a) * 512, p0 + int(b) * 512) for a, b in
            zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a >= 100]


def _tone_choices(x, bws, a, b, *, matched=None):
    """Physical tone fits, ranked by pulse-normalised band projection energy."""
    choices, cache = [], {}
    for g in _TONES:
        if g.bw not in bws:
            continue
        needed = {(float(c), g.pulse) for c in g.centres}
        cache = {key: value for key, value in cache.items() if key in needed}
        bands = []
        for centre in g.centres:
            key = (float(centre), g.pulse)
            if key not in cache:
                cache[key] = (_matched(x, centre, g.pulse) if matched is None
                              else matched(centre, g.pulse))
            bands.append(cache[key])
        y = np.stack(bands)
        spans = _joint_tone_spans(y, g)
        # Fading may erase the first/last few joint-band cells. Retain the
        # broadband boundary as an alternative when its physical length fits.
        if (a, b) not in spans:
            spans.append((a, b))
        for onset, end in spans:
            frames = max(1, round(((end - onset) / 512 - 8) / g.columns))
            error = abs((end - onset) / 512 - (8 + frames * g.columns))
            if error > 7:
                continue
            measured = _tone_cells(x, g, onset, end, matched=y)
            if measured is None:
                continue
            v, n0, conf = measured
            band_energy = np.mean(abs(v) ** 2, axis=1)
            concentration = band_energy / ((np.mean(x[onset:min(end, len(x))] ** 2) + 1e-30) *
                                            np.sum(_PULSES[g.pulse] ** 2))
            if np.mean(concentration >= 3) < .8 or np.median(concentration) < 3:
                continue
            # Total pulse-normalised projection energy selects the band set;
            # a weak edge carrier must not outweigh all the interior bands.
            energy = float(np.sum(band_energy) / np.sum(_PULSES[g.pulse] ** 2))
            choices.append((energy, g, frames, n0, v, conf))
    return choices


def _tone_observations(x, bw, a, b):
    choices = _tone_choices(x, (bw,), a, b)
    if not choices:
        return
    _, g, frames, n0, v, conf = max(choices, key=lambda c: c[0])
    # BW500 DBPSK and QPSK rows share geometry; retain the ambiguity. M=4
    # cancels both constellations, but is explicitly a common symmetry order.
    ambiguous = g.bw == 500 and g.record in (3, 4)
    y = np.stack([_matched(x, c, g.pulse) for c in g.centres])
    for f in range(frames):
        start = 8 + f * g.columns
        # Read each later frame separately; its reference is shared with the
        # preceding frame's last pulse. Never silently pad missing cells.
        count = min(g.columns, (len(x) - n0 - max(g.stagger) - 1) // 512 + 1 - start)
        if count < g.columns - 2:
            continue
        body = _sample(y, g.stagger, n0 + start * 512, count)
        noise = float(np.median(abs(v))) * max(.001, float(np.median(1 - conf)))
        body_conf = _phase_conf(body, noise) * _phase_conf(body[:, :1], noise)
        rows = []
        for band in range(len(g.stagger)):
            phase = _lattice_units(body[band] * np.conj(body[band, 0]))
            row = dict(kind="tone", bw=bw, record=None if ambiguous else g.record,
                       band=band, j0=0, offsets=[-2, -1, 0, 1, 2], phase=phase.tolist(),
                       conf=body_conf[band].tolist(), order=4 if ambiguous else g.order)
            if ambiguous:
                row.update(record_candidates=[3, 4], order_candidates=[2, 4],
                           order_basis="common symmetry; geometry cannot distinguish DBPSK/QPSK")
            rows.append(row)
        yield n0 + start * 512, n0 + (start + count) * 512, rows


def _cell_grid(x):
    """OFDM cells located by the cyclic prefix alone.

    No locate, layout, gap, pilot, constellation or scramble tables are used.
    Return phase-exact bins, prefix CFO and the first row's sample origin.
    """
    tu, cp, sym, backoff = 1024, 128, 1152, 48
    n = len(x) + 2 * sym
    z = hilbert(np.r_[np.zeros(sym), np.asarray(x, float), np.zeros(sym)], next_fast_len(n))[:n]
    c = np.r_[0., np.cumsum(z[tu:] * np.conj(z[:-tu]))]
    e = np.r_[0., np.cumsum(abs(z[:-tu]) ** 2 + abs(z[tu:]) ** 2)]
    m = (len(c) - 1 - cp) // sym * sym
    corr = (c[cp:cp + m] - c[:m]).reshape(-1, sym).sum(0)
    energy = (e[cp:cp + m] - e[:m]).reshape(-1, sym).sum(0)
    quality = abs(corr) / (energy / 2 + 1e-30)
    peak = int(quality.argmax())
    cfo = float(np.angle(corr[peak])) * FS / (2 * np.pi * tu)
    z *= np.exp(-2j * np.pi * cfo * np.arange(n) / FS)
    origin = (peak + cp - 16) % sym
    at = origin - backoff + sym * np.arange((n - origin + backoff - tu) // sym + 1)
    at = at[at >= 0]
    spec = np.fft.fft(z[at[:, None] + np.arange(tu)], axis=1)[:, :64] / 2
    spec *= np.exp(2j * np.pi * np.arange(64) * backoff / tu)
    return spec, cfo, int(at[0] + backoff - sym), float(quality[peak])


def _carrier_population(conf, power=None):
    """At least 90% of the physical carriers must be illuminated above noise.

    A 23 dB dynamic-range allowance admits fading but rejects the tiny analytic
    edge leakage of a single CW tone into neighbouring FFT bins.
    """
    conf = np.asarray(conf)
    if not (conf.ndim == 2 and conf.shape[1] and
            np.mean(np.median(conf, axis=1) >= .5) >= .9):
        return False
    if power is not None:
        power = np.asarray(power)
        if not np.any(power > 0) or np.mean(power >= .005 * power.max()) < .9:
            return False
    return True


def _ofdm_observations(x, bw, a, b):
    cells, cfo, origin, q = _cell_grid(x)
    if q < .45:
        return
    first, carriers, rec0 = {500: (27, 11, 6), 2300: (8, 49, 9), 2750: (3, 59, 10)}[bw]
    # Burst length distinguishes PSK and QAM only; code rates do not change
    # carrier count or symbol count. Never substitute a host level for geometry.
    candidates = []
    for lead, span, qam in ((4, 149, False), (5, 154, True)):
        frames = max(1, round(((b - a) / 1152 - lead) / span))
        error = abs((b - a) / 1152 - lead - frames * span)
        candidates.append((error, lead, span, qam, frames))
    error, lead, span, qam, frames = min(candidates)
    if error > 3:
        return
    energy = np.mean(abs(cells[:, first:first + carriers]) ** 2, axis=1)
    active = np.flatnonzero(energy > .12 * np.percentile(energy, 85))
    if not len(active):
        return
    start = int(active[0]) + lead
    noise_bins = list(range(1, max(2, first - 1))) + list(range(min(63, first + carriers + 1), 64))
    noise = max(float(np.median(abs(cells[:, noise_bins]))),
                float(np.median(abs(cells[:, first:first + carriers]))) * .001)
    for f in range(frames):
        at = start + f * span
        body = cells[at:at + span, first:first + carriers].T
        if body.shape[1] != span:
            continue
        # A continuous tone also repeats at lag 1024. Prefix correlation alone
        # cannot identify OFDM: require the complete carrier population too.
        body_conf = _phase_conf(body, noise) * _phase_conf(body[:, :1], noise)
        carrier_power = np.median(abs(body) ** 2, axis=1)
        if not _carrier_population(body_conf, carrier_power):
            continue
        phase = _lattice_units(body * np.conj(body[:, :1]))
        row = dict(kind="ofdm", bw=bw, record=None, first_bin=first,
                   phase=phase.tolist(), conf=body_conf.tolist(),
                   order=4 if qam else 8,
                   record_candidates=list(range(rec0 + (5 if qam else 0), rec0 + (7 if qam else 5))),
                   order_candidates=[4] if qam else [4, 8],
                   order_basis=("four-fold QAM symmetry" if qam else
                                "common PSK symmetry; geometry cannot distinguish QPSK/8PSK"),
                   offset_hz=cfo, carrier_power=carrier_power.tolist())
        yield origin + at * 1152, origin + (at + span) * 1152, [row]


def _energy_bursts(x):
    """Broad-band energy gate, including multi-carrier bursts missed by one-hot purity."""
    hop = 512
    n = len(x) // hop * hop
    if not n:
        return []
    filtered = fftconvolve(x, firwin(129, [250, 2900], fs=FS, pass_zero=False), "same")
    e = np.mean(filtered[:n].reshape(-1, hop) ** 2, axis=1)
    floor = np.percentile(e, 2)
    gate = max(floor * 4, floor + .035 * (np.percentile(e, 95) - floor))
    on = binary_closing(e > gate, structure=np.ones(9))
    edges = np.diff(on.astype(int), prepend=0, append=0)
    return [(int(a * hop), int(b * hop)) for a, b in
            zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a > 120]


def _phase_frames(x, bw, kinds):
    for a, b in _energy_bursts(x):
        lo, hi = max(0, a - 4096), min(len(x), b + 4096)
        crop = x[lo:hi]
        # Prefix evidence chooses OFDM before trying tone geometry.
        if "ofdm" in kinds:
            rows = list(_ofdm_observations(crop, bw, a - lo, b - lo))
            if rows:
                for s, t, observations in rows:
                    for observation in observations:
                        observation["_analysis_window"] = (lo, hi)
                    yield s + lo, t + lo, observations
                continue
        if "tone" in kinds:
            for s, t, observations in _tone_observations(crop, bw, a - lo, b - lo):
                for observation in observations:
                    observation["_analysis_window"] = (lo, hi)
                yield s + lo, t + lo, observations


# --------------------------------------------------------------------------- #
# Admission and recording sessions

class Refused(ValueError):
    """A recording not shown to be received audio."""


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError(f"not a UTC timestamp: {value!r}")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _json(path):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@lru_cache(maxsize=128)
def _sha256(path, size, mtime_ns):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _merge(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _receiver_sidecar(path):
    """The sidecar a remote receiver's recorder writes beside its file, or the copy
    kept with a 48 kHz session made from one."""
    for side in (Path(path).with_suffix(".json"), Path(path).parent / "kiwi.json"):
        facts = _json(side)
        if facts and isinstance(facts.get("receiver"), str) and facts.get("utc_start"):
            return facts
    return None


def _tx_metadata_check(directory, *, tap=False):
    """Fail closed if any TX indication lacks a usable exclusion clock."""
    host_path, arm_path = directory / "host.jsonl", directory / "arm.log"
    try:
        host = [json.loads(line) for line in host_path.read_text().splitlines() if line.strip()] if host_path.exists() else []
        lines = arm_path.read_text().splitlines() if arm_path.exists() else []
        if any(not isinstance(e, dict) for e in host):
            raise ValueError("host.jsonl contains a non-object event")
        ptt = [e for e in host if "PTT" in str(e.get("raw", "")).upper()]
        host_tx = [e for e in host if re.search(r"\bTX\b|tx_event|ptt", str(e.get("raw", "")), re.I)
                   or e.get("direction") == "tx"]
        tx_lines = [line for line in lines if re.search(r"ptt|tx[_ =]|event=play_", line, re.I)]
        if not host_tx and not tx_lines:
            if missing := [p.name for p in (host_path, arm_path) if not p.exists()]:
                raise ValueError(f"{directory}: {' and '.join(missing)} missing; "
                                 "cannot show the recording is receive-only")
            return "receive-only: no PTT/tx lines in host.jsonl or arm.log"
        if tap:
            # TapSession independently requires matched waveform clocks and
            # uniquely attributed RX turns; no ordinary session clock is used.
            if not any("event=play_start" in line for line in lines):
                raise ValueError("missing tap TX play metadata")
            return "tap TX metadata: waveform clock verification required"
        native = []
        for line in tx_lines:
            if "tx_event " not in line:
                continue
            event = json.loads(line.split("tx_event ", 1)[1])
            if not isinstance(event, dict):
                raise ValueError("missing/unparsable native TX sample bounds")
            a, b = event.get("ptt_start_sample"), event.get("ptt_end_sample")
            valid = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value) and value >= 0
            if not valid(a) or (b is not None and (not valid(b) or b < a)):
                raise ValueError("missing/unparsable native TX sample bounds")
            native.append(event)
        ons = [e for e in ptt if e.get("raw") == "PTT ON"]
        arm_ons = sum(bool(re.search(r"^PTT ON\b", line)) for line in lines)
        if native and len(native) >= max(len(ons), arm_ons):
            return "native TX sample bounds"
        if tx_lines and not native:
            raise ValueError("missing/unparsable native TX metadata")
        provenance = json.loads((directory / "provenance.json").read_text())
        if not isinstance(provenance, dict):
            raise ValueError("provenance.json is not an object")
        _timestamp(provenance.get("started_utc"))
        if not ptt or any(e.get("raw") not in ("PTT ON", "PTT OFF") or not e.get("utc") for e in ptt):
            raise ValueError("missing/unparsable host TX timing")
        opened = False
        for event in ptt:
            _timestamp(event["utc"])
            if event["raw"] == "PTT ON":
                if opened:
                    raise ValueError("unpaired host PTT ON")
                opened = True
            else:
                if not opened:
                    raise ValueError("unpaired host PTT OFF")
                opened = False
        return "UTC host PTT bounds (open TX extends to recording end)"
    except (OSError, ValueError) as exc:
        raise ValueError(f"tx exclusion unavailable: {exc}") from exc


def admission(path):
    """Why a recording counts as received audio, or Refused saying why it does not.

    A remote receiver's sidecar shows the file holds only what that receiver
    heard; one rebuilt from a station session must also record its muted
    transmit time. A station session (provenance.json or tap.json beside the
    file) is admitted when its logs bound every transmission it made.
    """
    path = Path(path)
    facts = _receiver_sidecar(path)
    if facts is not None:
        receiver = facts["receiver"]
        if receiver.startswith("emulated:") and "muted_tx_seconds" not in facts:
            raise Refused(f"{path}: rebuilt recording does not record its muted transmit time")
        return f"receiver sidecar: {receiver}"
    directory, tap = path.parent, path.name.startswith("tap.")
    if (directory / ("tap.json" if tap else "provenance.json")).is_file():
        try:
            return _tx_metadata_check(directory, tap=tap)
        except ValueError as exc:
            raise Refused(f"{path}: {exc}") from exc
    raise Refused(f"{path}: no receiver sidecar or station session log shows it is received audio")


class Session:
    def __init__(self, path, rate, length):
        self.path, self.rate, self.length = path, rate, length
        directory = path.parent
        self.admission = admission(path)
        side = _receiver_sidecar(path) or {}
        provenance = directory / "provenance.json"
        self.provenance = {"started_utc": side.get("utc_start"),
                           "dial_hz": None if side.get("dial_khz") is None
                           else round(side["dial_khz"] * 1000)}
        if provenance.exists():
            self.provenance.update(json.loads(provenance.read_text()))
        self.started = _timestamp(self.provenance["started_utc"]) if self.provenance.get("started_utc") else None
        self.events = _jsonl(directory / "events.jsonl")
        self.host = _jsonl(directory / "host.jsonl")
        arm = directory / "arm.log"
        tx = []
        if arm.exists():
            for line in arm.read_text().splitlines():
                if "tx_event {" in line:
                    tx.append(json.loads(line.split("tx_event ", 1)[1]))
        self.tx = [(e["ptt_start_sample"], e.get("ptt_end_sample") or length)
                   for e in tx if e.get("ptt_start_sample") is not None]
        self.native_tx = bool(self.tx)
        ons = [e for e in self.host if e.get("raw") == "PTT ON" and e.get("utc")]
        self.log_shift = 0.0
        # Provenance precedes recorder startup. Paired PTT edges measure that delay.
        if self.started is not None and len(ons) == len(self.tx) and ons:
            shifts = [_timestamp(h["utc"]) - self.started - a / rate
                      for h, (a, _) in zip(ons, self.tx)]
            if np.ptp(shifts[:5]) < .25:
                self.log_shift = float(np.median(shifts[:5]))
        if self.started is not None:
            opened = None
            for event in self.host:
                if not event.get("utc"):
                    continue  # older host logs have only a monotonic 't'
                raw = event.get("raw")
                if raw == "PTT ON":
                    opened = self.sample(event["utc"])
                elif raw == "PTT OFF" and opened is not None:
                    self.tx.append((opened, self.sample(event["utc"])))
                    opened = None
            if opened is not None:
                self.tx.append((opened, length))
        self.tx = _merge(self.tx)

    def sample(self, utc):
        return round((_timestamp(utc) - self.started - self.log_shift) * self.rate)

    def windows(self, indexed):
        hints = []
        if indexed and self.started is not None:
            hints = [self.sample(e["utc"]) for e in self.events
                     if e.get("kind") == "heard" and e.get("utc")]
            hints += [self.sample(e["utc"]) for e in self.host
                      if re.search(r"BITRATE \(\d+\).* RX", e.get("raw", "")) and e.get("utc")]
        # Without paired clock evidence, startup delay can otherwise cut off headers.
        before = 20 if self.log_shift else 40
        spans = _merge([(max(0, t - before * self.rate), min(self.length, t + 5 * self.rate))
                        for t in hints]) if hints else [(0, self.length)]
        for a, b in spans:
            for start in range(a, b, 50 * self.rate):
                yield start, min(b, start + 60 * self.rate)

    def source(self, start, stop, digest):
        utc = None if self.started is None else datetime.fromtimestamp(
            self.started + self.log_shift + start / self.rate, timezone.utc).isoformat()
        dial = self.provenance.get("dial_hz")
        calls = set()
        heard = []
        for e in self.events:
            if not e.get("utc") or self.started is None:
                continue
            t = self.sample(e["utc"])
            if t <= start and e.get("dial_hz") is not None:
                dial = e["dial_hz"]
            if e.get("kind") == "heard" and abs(t - (start + stop) / 2) <= 5 * self.rate:
                if e.get("call"):
                    calls.add(e["call"])
                    heard.append((abs(t - stop), e))
        if not calls and self.started is not None:
            partner = None
            station = {e["raw"].split()[1] for e in self.host
                       if re.fullmatch(r"MYCALL \S+", e.get("raw", ""))}
            for e in self.host:
                if not e.get("utc") or self.sample(e["utc"]) > stop:
                    continue
                raw = e.get("raw", "")
                if raw.startswith("CONNECTED "):
                    candidates = [c for c in raw.split()[1:3] if c not in station]
                    partner = candidates[0] if len(candidates) == 1 else None
                elif raw == "DISCONNECTED":
                    partner = None
            if partner:
                calls.add(partner)
        source = dict(path=str(self.path), sha256=digest, start=start, stop=stop,
                      rate=self.rate, utc=utc, dial_hz=dial, receiver="station",
                      remote=next(iter(calls)) if len(calls) == 1 else None, origin="onair-rx",
                      tx_exclusion=self.admission)
        if heard:
            event = min(heard, key=lambda h: h[0])[1]
            source.update(heard_beacon=event.get("beacon"), heard_utc=event["utc"])
        return source


class TapSession(Session):
    """Attribute gateway tap frames conservatively, using two recorder clocks.

    capture_samples is the modem input cursor, NOT the tap cursor. Tap UTC and
    provenance UTC do not measure the modem recorder's startup delay. Instead,
    match the sequence of play_start waveform lengths and capture-sample gaps
    against the tap's own energy edges (20 ms envelope, bounded 60 s reads).
    At least three TX pulses, >=60% of all pulses and median edge residual
    <=250 ms are required. The inferred translation maps capture samples to tap
    samples. Matched TX edges use the tap envelope plus 20 ms; unmatched TX
    intervals get an additional 500 ms margin and cannot bound attributed RX.
    An 'rx CALL's over' or connect-response line attributes only the interval
    between the tap edges of its preceding and following matched transmissions.
    Missing timing, failed matching, and unlabeled turns produce no
    observations. Log levels remain search hints, never record classifiers.
    """
    def __init__(self, path, rate, length):
        super().__init__(path, rate, length)
        self.tap = json.loads((path.parent / "tap.json").read_text())
        self.started = _timestamp(self.tap["started_utc"])
        self.rx_turns, self.clock_evidence = [], None
        lines = (path.parent / "arm.log").read_text().splitlines()
        plays, pending, last_end, rx = [], None, None, []
        for i, line in enumerate(lines):
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            if fields.get("event") == "play_start" and "capture_samples" in fields:
                pending = (int(fields["capture_samples"]), int(fields.get("waveform_samples", 0)), i)
            elif fields.get("event") == "play_return" and pending and "capture_samples" in fields:
                a, size, idx = pending
                last_end = int(fields["capture_samples"])
                plays.append((a, last_end, size, idx, i))
                pending = None
            match = re.search(r"\brx ([A-Z0-9/-]+)'s over at level (\d+)", line)
            connect = re.search(r"\brx ([A-Z0-9/-]+) BW\d+ connect-response", line)
            if (match or connect) and last_end is not None:
                rx.append((i, last_end, (match or connect)[1]))
        self.plays = plays
        if len(plays) < 3:
            return
        spans = self._tap_envelope_spans()
        if len(spans) < 3:
            return
        # Hypotheses from every observed edge paired with the first few TXs.
        candidates = {a - p[0] for a, b in spans for p in plays[:4]
                      if abs((b - a) - p[2]) < .4 * rate}
        best = None
        for shift in candidates:
            errors = []
            for a, _, size, _, _ in plays:
                residual = min(max(abs(s - a - shift), abs(t - a - shift - size))
                               for s, t in spans)
                errors.append(residual)
            good = np.asarray(errors) <= .4 * rate
            if good.sum() < max(3, .6 * len(plays)):
                continue
            score = (int(good.sum()), -float(np.median(np.asarray(errors)[good])))
            if best is None or score > best[0]:
                best = (score, shift, errors)
        if best is None or -best[0][1] > .25 * rate:
            return
        _, shift, errors = best
        # Refine translation from both matched endpoints (play_return includes
        # output drain; waveform_samples is the actual emission duration).
        residuals = []
        for a, _, size, _, _ in plays:
            s, t = min(spans, key=lambda st: max(abs(st[0] - a - shift),
                                                abs(st[1] - a - shift - size)))
            if max(abs(s - a - shift), abs(t - a - shift - size)) < .4 * rate:
                residuals.extend([s - a, t - a - size])
        shift = int(np.median(residuals))
        matched = {}
        tx_spans = []
        for p in plays:
            a, b, size, idx, _ = p
            s, t = min(spans, key=lambda st: max(abs(st[0] - a - shift),
                                                abs(st[1] - a - shift - size)))
            if max(abs(s - a - shift), abs(t - a - shift - size)) < .4 * rate:
                matched[idx] = (s, t)
                tx_spans.append((s, t))
            else:
                tx_spans.append((a + shift - rate // 2, max(b, a + size) + shift + rate // 2))
        self.tx = _merge(tx_spans)
        self.clock_evidence = dict(method="tap-energy/play_start sequence", shift_samples=shift,
                                   matched_tx=best[0][0], total_tx=len(plays),
                                   median_edge_error_samples=-best[0][1])
        for i, a, remote in rx:
            preceding = [p for p in plays if p[4] < i]
            following = [p for p in plays if p[3] > i]
            if preceding and following:
                previous, after = preceding[-1], following[0]
                if previous[3] in matched and after[3] in matched:
                    self.rx_turns.append((matched[previous[3]][1], matched[after[3]][0], remote))

    def _tap_envelope_spans(self):
        hop = 960
        envelope = []
        for lo in range(0, self.length, 60 * self.rate):
            x = _read_audio(self.path, start=lo, stop=min(self.length, lo + 60 * self.rate))
            n = len(x) // hop * hop
            envelope.extend(np.mean(x[:n].reshape(-1, hop) ** 2, axis=1).tolist())
        e = np.asarray(envelope)
        floor = np.percentile(e, 12)
        gate = max(4 * floor, floor + .025 * (np.percentile(e, 98) - floor))
        on = binary_closing(e > gate, structure=np.ones(4))
        edge = np.diff(on.astype(int), prepend=0, append=0)
        return [(int(a * hop), int(b * hop)) for a, b in
                zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)) if b - a >= 10]

    def windows(self, indexed):
        # Keep local TX out of detection itself: padding across a TX edge can
        # otherwise close a short turnaround gap and fuse TX with the RX burst.
        for a, b in _merge([(max(0, a + self.rate // 50), min(self.length, b - self.rate // 50))
                            for a, b, _ in self.rx_turns if b - a > self.rate // 25]):
            for lo in range(a, b, 50 * self.rate):
                yield lo, min(b, lo + 60 * self.rate)

    def attributed(self, start, stop):
        return len({call for a, b, call in self.rx_turns if a <= start and stop <= b}) == 1

    def source(self, start, stop, digest):
        source = super().source(start, stop, digest)
        remotes = {call for a, b, call in self.rx_turns if a <= start and stop <= b}
        source.update(remote=next(iter(remotes)) if len(remotes) == 1 else None,
                      receiver="station-tap", clock=self.clock_evidence,
                      tap_started_utc=self.tap["started_utc"])
        return source


# --------------------------------------------------------------------------- #
# Observation

#: How many times its column's background a peak bin must stand to count as lit.
THRESHOLD = 5.0


def _recordings(entry):
    entry = Path(entry).resolve()
    files = sorted(entry.glob("receive.*")) if entry.is_dir() else [entry]
    files = [p for p in files if p.suffix.lower() in (".wav", ".flac")]
    if not files:
        raise ValueError(f"{entry}: no receive recording")
    return entry.is_dir(), files


def observe(paths, out, *, kinds="index,header", limit=None, bw=None, references=None):
    """Write JSONL and return the observations.

    Bare files scan completely in bounded windows; session directories use log
    hints when available. ``limit`` counts frames, not JSON lines. Recordings
    at a whole fraction of 48 kHz (a Kiwi's 12 kHz) are upsampled in memory;
    sample positions stay native. FLAC and large files hash the decoded window
    (sha256_scope says so) rather than read a whole multi-GB container.
    ``references`` (``{record: Reference}``) classifies BW500 index records.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    kinds = set(kinds.split(",") if isinstance(kinds, str) else kinds)
    if not kinds <= {"index", "header", "tone", "ofdm"}:
        raise ValueError("kinds must come from index, header, tone, ofdm")
    if bw not in (None, 500, 2300, 2750):
        raise ValueError("bw must be 500, 2300 or 2750")
    entries = []
    for entry in paths:
        directory, files = _recordings(entry)
        entries.extend((directory, path) for path in files)
    refusals = []
    for _, path in entries:
        try:
            admission(path)
        except Refused as exc:
            refusals.append(str(exc))
    if refusals:
        raise Refused("; ".join(refusals))
    result, seen, frames = [], {}, 0
    for directory, path in entries:
        file_rate, length = _recording_info(path)
        factor = _upsampling(file_rate)
        rate = FS // factor
        session = (TapSession if path.name.startswith("tap.") else Session)(path, rate, length)
        stat = path.stat()
        window_digest = stat.st_size > 256 * 1024 * 1024 or path.suffix == ".flac"
        digest = _sha256(str(path), stat.st_size, stat.st_mtime_ns)
        for lo, hi in session.windows(directory):
            native = _read_audio(path, start=lo, stop=hi)
            audio = resample_poly(native, factor, 1) if factor > 1 else native
            measured = (list(_frames(audio, bw, THRESHOLD, compound=isinstance(session, TapSession),
                                     references=references))
                        if kinds & {"index", "header"} else [])
            if kinds & {"tone", "ofdm"}:
                for bandwidth in ([bw] if bw else [500, 2300, 2750]):
                    measured.extend(_phase_frames(audio, bandwidth, kinds))
            for a, b, observations in measured:
                analysis_lo, analysis_hi = observations[0].get("_analysis_window", (0, len(audio)))
                analysis_lo, analysis_hi = analysis_lo // factor, -(-analysis_hi // factor)
                for observation in observations:
                    observation.pop("_analysis_window", None)
                a, b = a // factor + lo, -(-b // factor) + lo
                failed = observations[0]["kind"] == "burst"
                # A burst cut by a window edge is seen whole by the overlapping window.
                if failed and ((a - lo < rate and lo > 0) or (hi - b < rate and hi < length)):
                    continue
                if isinstance(session, TapSession) and not session.attributed(a, b):
                    continue
                # Counter-timed TX edges need only buffer/jitter headroom. A
                # 500 ms pad wrongly rejects the normal 250..400 ms remote
                # OFDM turnaround seen in host RX logs.
                tx_margin = (rate // 50 if isinstance(session, TapSession) else
                             rate // 10 if session.native_tx else rate // 2)
                if any(a < t1 + tx_margin and b > t0 - tx_margin for t0, t1 in session.tx):
                    continue
                key = (str(path), observations[0]["kind"])
                if any(abs(a - old) < 2048 // factor for old in seen.get(key, [])):
                    continue
                seen.setdefault(key, []).append(a)
                if a < lo or b > hi:
                    continue
                measured_digest = (hashlib.sha256(np.asarray(native[a - lo:b - lo],
                                   dtype="<f8").tobytes()).hexdigest() if window_digest else digest)
                source = session.source(a, b, measured_digest)
                source.update(file_sha256=digest, analysis_sha256_scope="decoded-window-float64-le-mono",
                              read_start=lo, read_stop=hi,
                              analysis_start=lo + analysis_lo, analysis_stop=lo + analysis_hi)
                if file_rate != rate:
                    source["file_rate"] = file_rate
                if window_digest:
                    source["analysis_sha256"] = hashlib.sha256(np.asarray(
                        native[analysis_lo:analysis_hi], dtype="<f8").tobytes()).hexdigest()
                    source.update(sha256_scope="decoded-window-float64-le-mono",
                                  file_size=stat.st_size, file_mtime_ns=stat.st_mtime_ns)
                    if isinstance(session, TapSession):
                        source["recorded_file_sha256"] = session.tap.get("sha256")
                frame_id = hashlib.sha256(f"{path}:{stat.st_size}:{stat.st_mtime_ns}:{a}".encode()).hexdigest()[:24]
                selected = [o for o in observations if o["kind"] in kinds or o["kind"] == "burst"]
                for observation in selected:
                    observation.update(source=source, frame_id=frame_id)
                    result.append(observation)
                frames += any(o["kind"] != "burst" for o in selected)
                if limit is not None and frames >= limit:
                    break
            if limit is not None and frames >= limit:
                break
        if limit is not None and frames >= limit:
            break
    result = _settled(result)
    if hasattr(out, "write"):
        for row in result:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    else:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as stream:
            for row in result:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    return result


def _settled(rows):
    """One reading per stretch of a recording seen by overlapping windows: a
    failed-burst row gives way to a frame, and of two reference-anchored
    session frames over the same columns the better-matched one stays."""
    frames = {}
    for row in rows:
        if row["kind"] != "burst":
            frames.setdefault(row["source"]["path"], []).append(
                (row["source"]["start"], row["source"]["stop"]))
    anchored = [r for r in rows if r["kind"] == "index" and "reference" in r
                and r.get("family") == "session"]

    def overlap(a, b):
        return min(a["stop"], b["stop"]) - max(a["start"], b["start"])

    kept = []
    for row in rows:
        s = row["source"]
        if row["kind"] == "burst":
            covered = sum(max(0, min(b, s["stop"]) - max(a, s["start"]))
                          for a, b in _merge(frames.get(s["path"], [])))
            if covered >= (s["stop"] - s["start"]) / 2:
                continue
        elif any(r is row for r in anchored) and any(
                other is not row and other["source"]["path"] == s["path"]
                and overlap(other["source"], s) > (s["stop"] - s["start"]) / 2
                and (other["reference"]["score"], -other["source"]["start"])
                > (row["reference"]["score"], -s["start"]) for other in anchored):
            continue
        kept.append(row)
    return kept


def summarize(rows):
    """Frames per kind/bandwidth/record, and why each unclassified one stayed so."""
    frames, reasons = Counter(), Counter()
    seen = set()
    for row in rows:
        key = (row["frame_id"], row["kind"])
        if key in seen:
            continue
        seen.add(key)
        frames[f"{row['kind']} {row.get('bw', '-')}/{row.get('record', '-')}"] += 1
        if row.get("reason"):
            reasons[f"{row['kind']}: {row['reason']}"] += 1
    return dict(frames=dict(sorted(frames.items())), reasons=dict(sorted(reasons.items())))


# --------------------------------------------------------------------------- #
# Phase cells

def circular_error(x, modulus):
    return (np.asarray(x) + modulus / 2) % modulus - modulus / 2


def lattice_rows(observations):
    """Convert registered observer rows to the battery's absolute cell format.

    cols are absolute symbols; otherwise j0 plus a single offset sets origin.
    phase_ramp is the calibrated drift of -phase, in lattice units per symbol.
    Without it only a generator fit can remove the integer-ramp ambiguity.
    pilot_symbols maps columns to known transmitted phases in lattice units;
    marker_cols names cells repeating their predecessor, not known symbols.
    measured keeps each cell's unrounded value, ramp removed, on the residue's
    gauge.
    """
    rows, unresolved = [], []
    for observation in observations:
        if observation['kind'] == 'phase_cells':
            rows.extend(observation['rows'])
            continue
        if observation['kind'] not in ('tone', 'ofdm'):
            continue
        offsets = observation.get('offsets', [0])
        if 'cols' not in observation and len(offsets) != 1:
            unresolved.append(dict(source=observation.get('source'), reason='symbol origin unresolved'))
            alternatives = {}
            for offset in offsets:
                registered = lattice_rows([dict(observation, offsets=[offset])])
                for row in registered['rows']:
                    alternatives.setdefault((row['family'], row['row']), []).append(
                        dict(row, origin_offset=offset))
            for group in alternatives.values():
                rows.append(dict(group[0], origin_offsets=list(offsets), origin_alternatives=group,
                                 gauge_resolved=False))
            continue
        family = 'psk' if observation['kind'] == 'tone' else 'ofdm'
        phases = np.atleast_2d(observation['phase'])
        confidence = np.atleast_2d(observation['conf'])
        first = observation.get('band', observation.get('first_bin', 0))
        for i, (phase, conf) in enumerate(zip(phases, confidence)):
            band = first + i
            cols = np.asarray(observation.get('cols', np.arange(len(phase)) +
                              observation.get('j0', 0) + offsets[0]), int)
            if len(cols) != len(phase) or len(conf) != len(phase) or len(set(cols)) != len(cols):
                raise ValueError('phase coordinates and samples must have equal, distinct columns')
            order = observation['order']
            if order not in (2, 4, 8):
                raise ValueError('phase order must be 2, 4, or 8')
            pilot = observation.get('pilot_symbols', {})
            pilot = pilot.get(str(band), {}) if pilot and isinstance(next(iter(pilot.values())), dict) else pilot
            marker = observation.get('marker_cols', [])
            marker = marker.get(str(band), []) if isinstance(marker, dict) else marker
            # QAM data do not lie on a phase lattice. Only its known pilots do.
            qam = family == 'ofdm' and observation.get('qam', order == 4)
            if qam and not pilot:
                pilot = {int(c): 0 for c in cols if (c - band % 2) % 8 == 0}
            modulus = np.full(len(cols), 0 if qam else 128 // order, int)
            values = -np.asarray(phase, float)
            for j, col in enumerate(cols):
                if str(col) in pilot or int(col) in pilot:
                    values[j] += pilot.get(str(col), pilot.get(int(col)))
                    modulus[j] = 128
            calibrated = 'phase_ramp' in observation
            if calibrated:
                ramp = float(observation['phase_ramp'])
            else:
                adjacent = (np.diff(cols) == 1) & np.isfinite(np.diff(values))
                weights = np.minimum(conf[1:], conf[:-1])[adjacent]
                lattice = np.sum(weights * np.exp(2j * np.pi * np.diff(values)[adjacent]))
                ramp = float(np.angle(lattice) / (2 * np.pi))
            values -= ramp * cols
            good = (cols >= 0) & (conf >= .5) & np.isfinite(values) & (modulus > 0)
            if not good.any():
                continue
            anchor = int(np.flatnonzero(good & (modulus == modulus[good].max()))[0])
            values -= values[anchor]
            rounded = np.rint(np.nan_to_num(values)).astype(int)
            good &= abs(circular_error(values - rounded, 128)) < .5
            increments = []
            for j in range(len(cols) - 1):
                if cols[j + 1] != cols[j] + 1 or not (good[j] and good[j + 1]):
                    continue
                exact = int(cols[j + 1]) in marker
                m = 128 if exact else min(modulus[j:j + 2])
                increments.append(dict(col=int(cols[j]), value=float((values[j + 1] - values[j]) % m),
                                       modulus=int(m), exact=exact))
            take = np.flatnonzero(good)
            if not calibrated:
                # Fit increments without letting a drifting cell gauge change rounding.
                runs = np.split(take, np.flatnonzero((np.diff(take) != 1) |
                                                   (np.diff(cols[take]) != 1)) + 1)
                for run in runs:
                    rounded[run] = np.r_[0, np.cumsum(np.rint(np.diff(values[run])).astype(int))]
            rows.append(dict(family=family, row=band, cols=cols[take].tolist(),
                             residue=(rounded[take] % modulus[take]).tolist(),
                             modulus=modulus[take].tolist(), conf=conf[take].tolist(),
                             measured=(values[take] % 128).tolist(), increments=increments, nuisance='offset' if calibrated else 'ramp',
                             gauge_resolved=calibrated, fractional_ramp=ramp,
                             source=observation.get('source', {})))
    return dict(rows=rows, unresolved=unresolved)


def materialize(cellmap, predictions=()):
    """The phase tables the gauge-resolved rows and ``predictions`` give, each
    cell at the resolution of the row that supplied it. Rows register onto the
    finest rows first, and a row with nothing yet to register onto waits for a
    later pass; each row's constant is then fixed at zero on its first finest
    cell. Among rows that connect through shared cells, the order they arrive
    in therefore changes nothing. Rows of one phase row that never connect do
    depend on it: of two at the same resolution, the first placed holds the row
    and the other stays open with a disconnected gauge. A row that disagrees with
    the cells already held beyond its resolution leaves that row open."""
    shapes = {'ofdm': (128, 469), 'psk': (13, 471)}
    arrays = {k: np.full(v, 255, np.uint8) for k, v in shapes.items()}
    resolutions = {k: np.zeros(v, np.uint8) for k, v in shapes.items()}
    conflicts, opened, pending = [], set(), []
    for row in sorted((row for row in [*cellmap['rows'], *predictions] if row.get('gauge_resolved', True)),
                      key=lambda row: -max(row['modulus'], default=0)):
        family, band = row['family'], row['row']
        if family not in shapes or not isinstance(band, int) or not 0 <= band < shapes[family][0]:
            raise ValueError('invalid phase family or row')
        cols, values, mods = (np.asarray(row[k], int) for k in ('cols', 'residue', 'modulus'))
        if np.any(cols < 0) or np.any(cols >= shapes[family][1]) or not np.isin(mods, (16, 32, 64, 128)).all():
            raise ValueError('invalid phase coordinates or resolution')
        pending.append((family, band, cols, values, mods))

    def place(family, band, cols, values, mods):
        """Store the row and return None, or return why it waits."""
        a, res = arrays[family][band], resolutions[family][band]
        overlap = res[cols] > 0
        if overlap.any():
            common = np.minimum(res[cols[overlap]], mods[overlap])
            offsets = np.arange(128)
            votes = np.sum((a[cols[overlap]].astype(int)[:, None] - values[overlap, None] - offsets) %
                           common[:, None] == 0, axis=0)
            if votes.max() != overlap.sum():
                conflicts.append(dict(family=family, row=band, reason='inconsistent phase residues'))
                a[:], res[:] = 255, 0
                opened.add((family, band))
                return None
            # The overlap fixes the row's gauge only modulo its finest common resolution.
            if np.any(mods > common.max()):
                return 'row gauge unresolved'
            values = values + offsets[votes == votes.max()][0]
        elif np.any(res):
            return 'disconnected row gauge'
        better = mods > res[cols]
        a[cols[better]] = values[better] % mods[better]
        res[cols[better]] = mods[better]
        return None

    while True:
        waiting = [(row, reason) for row in pending
                   if row[:2] not in opened and (reason := place(*row))]
        if len(waiting) == len(pending):
            break
        pending = [row for row, _ in waiting]
    conflicts += [dict(family=row[0], row=row[1], reason=reason) for row, reason in waiting
                  if row[:2] not in opened]
    for family, table in arrays.items():
        for a, res in zip(table, resolutions[family]):
            if res.any():
                known = res > 0
                anchor = int(a[np.flatnonzero(res == res.max())[0]])
                a[known] = (a[known].astype(int) - anchor) % res[known]
    return dict(mod1=arrays['ofdm'], mod2=arrays['psk'], mod1_res=resolutions['ofdm'],
                mod2_res=resolutions['psk'], conflicts=conflicts)
