# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Causal evidence gate. All coordinates are half-open input sample intervals.

Spectral shapes only propose tuning centres. Audio is kept around receiver
acquisition evidence, analysed every few seconds over the latest IQ, well inside
the pre-roll delay, so no decision waits on the offline digest.
"""
from collections import deque
from dataclasses import dataclass, asdict
import math

import numpy as np

from .evidence import RUP_STEP, RUP_WINDOW

SESSION_HZ, SESSION_SECONDS = 300, 60


def add_candidates(found, candidates, start_s, end_s):
    """Compact per-clip evidence; roll/startup alone is never a modem detection."""
    for candidate in candidates:
        key = (candidate['centre_hz'], candidate['shape'])
        row = found.setdefault(key, dict(candidate, start_s=start_s, end_s=end_s, blocks=0))
        row['end_s'] = end_s
        row['blocks'] += 1
        row['score_db'] = max(row['score_db'], candidate['score_db'])


def ranked_candidates(found):
    """Merge adjacent search bins, but retain distinct simultaneous channels."""
    out = []
    for row in sorted(found.values(), key=lambda r: (r['blocks'], r['score_db']), reverse=True):
        old = next((c for c in out if c['shape'] == row['shape']
                    and abs(c['centre_hz'] - row['centre_hz']) < 150), None)
        if old is None:
            out.append(dict(row))
        else:
            old['start_s'] = min(old['start_s'], row['start_s'])
            old['end_s'] = max(old['end_s'], row['end_s'])
    return out


class Shapes:
    """Frequency-local modem hypotheses, independent of calling-channel plans.

    A two-FFT-bin grid is finer than the acquisition windows. Incomplete shapes at
    the capture edges are excluded, never wrapped. Fixed calling/QSY centres
    retain the existing weak-signal checks; blind searches need stronger local
    contrast to avoid the multiple-comparison noise penalty.
    """
    def __init__(self, rate):
        bins = np.arange(10, 502, 2)
        self.centres = (bins - 256) * rate / 512
        self.frequencies = (np.arange(512) - 256) * rate / 512
        offsets = np.arange(-64, 65)
        relative = offsets * rate / 512
        masks = [abs(relative + 100) < 45, abs(relative - 100) < 45,
                 (abs(relative) > 300) & (abs(relative) < 700),
                 abs(relative + 420) < 60, abs(relative - 420) < 60,
                 ((abs(relative) > 600) & (abs(relative) < 900)) | (abs(relative) < 250),
                 abs(relative) < 1050,
                 (abs(relative) > 1150) & (abs(relative) < 1400),
                 abs(relative) < 45]
        self.indices = [np.clip(bins[:, None] + offsets[mask], 0, 511) for mask in masks]
        self.complete = np.column_stack([
            abs(self.centres) + extent < rate / 2 for extent in (200, 900, 1400)])

    def candidates(self, db, threshold):
        values = np.fft.fftshift(db)
        mark, space, guard, low, high, middle, wide, outside, centre = (
            values[index] for index in self.indices)
        a, b = np.max(mark, axis=1), np.max(space, axis=1)
        c, d = np.max(low, axis=1), np.max(high, axis=1)
        def guard_level(values):
            # Each side must provide contrast independently. Pooling them
            # mistakes a receiver's one-sided filter skirt for a modem edge.
            half = values.shape[1] // 2
            return np.maximum(np.median(values[:, :half], axis=1),
                              np.median(values[:, half:], axis=1))
        scores = np.column_stack([
            np.minimum(a, b) - guard_level(guard),
            np.minimum(c, d) - guard_level(middle),
            np.percentile(wide, 30, axis=1) - guard_level(outside)])
        # Speech's sloped/harmonic spectrum must not masquerade as a flat
        # occupied modem band. Pair guards separately reject one-tone CW.
        spread = np.percentile(wide, 80, axis=1) - np.percentile(wide, 20, axis=1)
        scores[abs(a-b) > 12, 0] = -120
        scores[abs(c-d) > 12, 1] = -120
        peaks = [self.frequencies[index[np.arange(len(index)), np.argmax(value, axis=1)]]
                 for index, value in zip(self.indices[:5], (mark, space, guard, low, high))]
        # Harmonic speech and other widely spaced tone combs can populate the
        # broad search brackets. Require the peaks themselves to form a pair.
        scores[abs(peaks[1]-peaks[0]-200) > 30, 0] = -120
        scores[abs(peaks[4]-peaks[3]-840) > 45, 1] = -120
        # Quantization products of a near-full-scale birdie are not separate
        # modems. This blind-search dynamic-range bound leaves the original
        # weak calling/QSY checks below unchanged.
        scores[np.minimum(a, b) < np.max(db)-35, 0] = -120
        scores[np.minimum(c, d) < np.max(db)-35, 1] = -120
        scores[np.percentile(wide, 30, axis=1) < np.max(db)-35, 2] = -120
        # Reject a carrier's symmetric FFT skirts and a sweeping tone filling
        # the middle, rather than mistaking either for two separate carriers.
        scores[np.minimum(a, b) - np.max(centre, axis=1) < 3, 0] = -120
        scores[np.minimum(c, d) - np.max(centre, axis=1) < 3, 1] = -120
        scores[spread > 10, 2] = -120
        scores[~self.complete] = -120
        scores = np.nan_to_num(scores, nan=-120)
        candidates = []
        for kind, name in enumerate(('pair-200', 'pair-840', 'wide')):
            selected = []
            for index in np.argsort(scores[:, kind])[::-1]:
                if scores[index, kind] < threshold:
                    break
                centre = float(self.centres[index])
                if any(abs(centre - old) < (250 if kind == 2 else 150) for old in selected):
                    continue
                selected.append(centre)
                candidates.append(dict(centre_hz=centre, shape=name,
                                       score_db=float(scores[index, kind])))
        return candidates


@dataclass(frozen=True)
class Settings:
    block_seconds: float = 0.5
    pre_seconds: float = 25
    post_seconds: float = 6
    merge_seconds: float = 1
    startup_seconds: float = 2
    threshold_db: float = 3
    modem_threshold_db: float = 5.5
    floor_seconds: float = 180
    saturation_seconds: float = 1800
    saturation_fraction: float = 0.98
    duty_period_seconds: float = 300
    duty_keep_seconds: float = 60
    analysis_seconds: float = 4
    window_seconds: float = 8
    shifts_per_window: int = 2

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('gate settings must be positive and finite')
        if self.pre_seconds < 20 or self.block_seconds > 1:
            raise ValueError('pre-roll must be >=20 s; blocks must be <=1 s')
        if not 0 < self.saturation_fraction <= 1:
            raise ValueError('saturation_fraction must be in (0,1]')
        if self.duty_keep_seconds >= self.duty_period_seconds:
            raise ValueError('duty keep must be shorter than period')
        if not RUP_STEP <= self.analysis_seconds <= self.window_seconds <= RUP_WINDOW <= self.pre_seconds:
            raise ValueError('analysis windows must overlap and fit in the pre-roll')


class Gate:
    def __init__(self, rate, settings=Settings(), activity_history=None, acquire=True):
        self.rate, self.settings, self.acquire = rate, settings, acquire
        self.block_frames = round(rate * settings.block_seconds)
        self.cursor = 0
        self.pending = deque()
        self.until = 0
        self.floor = None
        self.updates = 0
        self.window = np.hanning(512)
        self.shapes = Shapes(rate)
        self.recent_shapes = deque()
        # USB audio centres, not dial offsets. The +5 kHz dial's 1500 Hz
        # centre is outside this IQ span; do not wrap its tones through Nyquist.
        frequencies = np.fft.fftfreq(512, 1 / rate)
        self.bands = []
        for centre in (-3500, -1000, 1500, 4000):
            relative = frequencies - centre
            masks = [abs(relative + 100) < 45, abs(relative - 100) < 45,
                     (abs(relative) > 300) & (abs(relative) < 700),
                     abs(relative + 420) < 60, abs(relative - 420) < 60,
                     ((abs(relative) > 600) & (abs(relative) < 900)) | (abs(relative) < 250),
                     abs(relative) < 1050,
                     (abs(relative) > 1150) & (abs(relative) < 1400)]
            if all(np.any(mask) for mask in masks):
                self.bands.append((centre, masks))
        if not self.bands:
            raise ValueError('sample rate does not contain a complete modem passband')
        self.history = activity_history if activity_history is not None else deque(maxlen=max(1, round(settings.saturation_seconds / settings.block_seconds)))
        self.saturated = False
        self.metrics = {}
        self.recent = deque()
        self.proposals = {}
        self.analysed = self.acquired = 0
        self.sessions = {}
        self.evidence = []

    def push(self, iq, provenance=None):
        if iq.ndim != 2 or iq.shape[1] != 2 or not 0 < len(iq) <= self.block_frames:
            raise ValueError('expected one bounded block of interleaved IQ')
        start, end = self.cursor, self.cursor + len(iq)
        self.cursor = end
        z = iq[:, 0].astype(float) + 1j * iq[:, 1]
        if len(z) < 512:
            z = np.pad(z, (0, 512 - len(z)))
        n = len(z) // 512
        power = np.mean(abs(np.fft.fft(z[:n*512].reshape(n, 512) * self.window))**2, axis=0)
        db = 10 * np.log10(np.maximum(power, 1e-12))
        # An isolated near-pure tone can leave quantization harmonics above an
        # otherwise empty numerical floor. Do not impose this floor on ordinary
        # weak captures: sub-count, noise-dithered RUP is decodable there.
        if np.max(db) - np.median(db) > 70:
            db = 10 * np.log10(np.maximum(power, 512.))
        common = float(np.median(db))
        shape = db - common
        if self.floor is None:
            self.floor = shape.copy()
        excess = shape - self.floor
        # Local guards tolerate receiver filter skirts and common gain changes.
        # Both members must rise: a lone carrier/CW tone cannot open the gate.
        scores = []
        for centre, masks in self.bands:
            mark, space, guard, low, high, middle, wide, outside = (db[m] for m in masks)
            p1 = min(np.max(mark), np.max(space)) - np.median(guard)
            p3 = min(np.max(low), np.max(high)) - np.median(middle)
            # A strong lone carrier plus an unrelated noise peak is not a pair.
            if abs(np.max(mark) - np.max(space)) > 12:
                p1 = -120.
            if abs(np.max(low) - np.max(high)) > 12:
                p3 = -120.
            broadband = np.percentile(wide, 30) - np.median(outside)
            scores.append((float(p1), float(p3), float(broadband)))
        scores = np.asarray(scores)
        now = start / self.rate
        while self.recent_shapes and now - self.recent_shapes[0][0] > 4.25:
            self.recent_shapes.popleft()
        candidates = []
        for candidate in self.shapes.candidates(db, self.settings.threshold_db):
            strong = candidate['score_db'] >= self.settings.modem_threshold_db
            # The block clock only resolves a cycle to half a second. A weak
            # reply/repeat can support a previously strong modem at the same
            # centre on a short (1.25 s) or long (3.75 s) PACTOR cycle.
            timed = any(abs(candidate['centre_hz'] - centre) < 100 and
                        min(abs(now - then - 1.25), abs(now - then - 3.75)) <= .5
                        for then, centre in self.recent_shapes)
            if strong or timed:
                candidates.append(dict(candidate, timing_supported=timed))
        self.recent_shapes.extend((now, c['centre_hz']) for c in candidates
                                  if c['score_db'] >= self.settings.modem_threshold_db)
        for (centre, _), (p1, p3, wide) in zip(self.bands, scores):
            for name, value, threshold in [('pair-200', p1, self.settings.threshold_db),
                                          ('pair-840', p3, self.settings.modem_threshold_db),
                                          ('wide', wide, self.settings.modem_threshold_db)]:
                if value >= threshold and not any(c['shape'] == name and abs(c['centre_hz']-centre) < 150
                                                  for c in candidates):
                    candidates.append(dict(centre_hz=centre, shape=name, score_db=float(value)))
        winner = int(np.argmax(np.max(scores, axis=1)))
        score = float(np.max(scores))
        dt = len(iq) / self.rate
        alpha_up = 1 - math.exp(-dt / self.settings.floor_seconds)
        alpha_down = 1 - math.exp(-dt / 60)
        self.updates += 1
        if start < self.settings.startup_seconds * self.rate:
            self.floor += excess / self.updates
        else:
            self.floor += np.where(excess > 0, alpha_up, alpha_down) * excess
        self.pending.append([start, end, iq.copy(), provenance, start < self.until, False])
        self.recent.append((start, iq))
        while self.recent and self.recent[0][0] + len(self.recent[0][1]) <= end - RUP_WINDOW*self.rate:
            self.recent.popleft()
        add_candidates(self.proposals, candidates, start/self.rate, end/self.rate)
        if self.acquire and end - self.analysed >= RUP_STEP*self.rate:
            self._analyse(end)
        self.metrics = dict(noise_median_db=common, noise_bin_db=(self.floor + common).round(2).tolist(),
                            score_db=score, active=bool(self.evidence),
                            candidates=candidates, evidence=self.evidence,
                            centre_hz=self.bands[winner][0],
                            p1_score_db=float(np.max(scores[:, 0])),
                            p3_score_db=float(np.max(scores[:, 1])),
                            wide_score_db=float(np.max(scores[:, 2])))
        return self._drain(end - math.ceil(self.settings.pre_seconds * self.rate))

    def _analyse(self, end, final=False):
        """Run finite acquisition over the latest windows; mark their evidence spans.

        RUP needs a whole 13.7 s frame in view, so it runs every RUP_STEP over
        RUP_WINDOW. The packet modes need shorter windows less often.
        """
        from .evidence import acquire_clip, rup_beacons
        iq = np.concatenate([iq for _, iq in self.recent])
        lo = end - len(iq)
        rows = [(lo, row) for row in rup_beacons(iq, self.rate)]
        if final or end - self.acquired >= self.settings.analysis_seconds*self.rate:
            first = max(0, len(iq) - round(self.settings.window_seconds*self.rate))
            lower = (lo + first) / self.rate
            proposals = [dict(c, start_s=c['start_s']-lower, end_s=c['end_s']-lower)
                         for c in ranked_candidates(self.proposals) if c['end_s'] > lower]
            rows += [(lo + first, row) for row in acquire_clip(
                iq[first:], self.rate, proposals, limit=self.settings.shifts_per_window)]
            self.proposals = {k: v for k, v in self.proposals.items() if v['end_s'] > lower}
            self.acquired = end
            # An acquired P2-P4 session switches speed levels and modes that the
            # finite acquisitions often cannot follow. Hold it while its spectral
            # proposals continue near the acquired centre.
            now = end/self.rate
            self.sessions.update({round(row['centre_hz']): now for _, row in rows if row['mode'] in ('P2', 'P3', 'P4')})
            self.sessions = {c: (now if any(abs(p['centre_hz']-c) < SESSION_HZ for p in proposals) else seen)
                             for c, seen in self.sessions.items() if now - seen <= SESSION_SECONDS}
            if self.sessions:
                self.until = max(self.until, end + round(self.settings.post_seconds*self.rate))
        self.analysed = end
        self.evidence = [row for _, row in rows]
        for origin, row in rows:
            a, b = origin + round(row['start_s']*self.rate), origin + round(row['end_s']*self.rate)
            first = a - round(self.settings.pre_seconds*self.rate)
            self.until = max(self.until, b + round(self.settings.post_seconds*self.rate))
            for block in self.pending:
                if block[1] > first:
                    block[4] = True
                if block[1] > a and block[0] < b:
                    block[5] = True

    def _drain(self, before):
        out = []
        while self.pending and self.pending[0][1] <= before:
            start, end, iq, provenance, requested, active = self.pending.popleft()
            self.history.append(active)
            self.saturated = (len(self.history) == self.history.maxlen and
                              sum(self.history) / len(self.history) >= self.settings.saturation_fraction)
            duty = (start / self.rate % self.settings.duty_period_seconds < self.settings.duty_keep_seconds)
            keep = requested and (not self.saturated or duty)
            reason = 'saturated_duty_drop' if requested and not keep else ('activity' if keep else 'quiet')
            out.append(dict(start=start, end=end, iq=iq, provenance=provenance,
                            keep=keep, reason=reason, active=bool(active), saturated=self.saturated))
        return out

    def finish(self):
        if self.acquire and self.recent and self.acquired < self.cursor:
            self._analyse(self.cursor, final=True)
        return self._drain(math.inf)
