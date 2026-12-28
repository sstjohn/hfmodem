# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Ion HF bursts out of 48 kHz audio."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.fft import fft, ifft
from scipy.signal import resample_poly, spectrogram
from scipy.special import i0e

from . import draft, fec, mfsk, ofdm

_MFSK_GENERATORS = tuple(int(value, 8) for value in ('42101', '77127', '60225', '42073', '64667'))
#: What a tone preamble may lead: mode and header steps, in the order they are complete.
_MFSK_HEADERS = ('R1', 48), ('R1', 64), ('R0', 48), ('R0', 64)


class Heard(NamedTuple):
    start_s: float
    end_s: float
    level: int
    user: int
    extra: int | None
    frames: tuple[bytes | None, ...]
    snr_db: float
    failed: bool
    spread_ms: float
    doppler_hz: float
    freq_hz: float
    partial: bool = False


class Receiver:
    MAX_SAMPLES = 35 * draft.RATE
    SEARCH_OVERLAP = draft.RATE
    SEARCH_STEP = 14400

    def __init__(self):
        _value_trellis(_MFSK_GENERATORS, 15)
        _bit_trellis(_OFDM_GENERATORS, 13)
        self._samples = np.empty(0, np.float32)
        self._first = 0
        self._partials = set()
        self._finished = set()
        self._active = {}
        self._searched_at = 0
        self._ignore_before = 0
        self._harq = []
        self._mfsk_pending = {}
        self._mfsk_tried = {}
        self._strengths = _Strengths()

    @property
    def receiving(self):
        """Whether a burst, or what may be one, has begun and not ended."""
        return bool(self._active)

    def resumed(self):
        """A receiver for audio after a gap, with the frames this one is still combining."""
        fresh = Receiver()
        fresh._harq = self._harq
        return fresh

    def feed(self, samples):
        """More 48 kHz audio; bursts and in-progress header reports read from it."""
        incoming = np.nan_to_num(np.asarray(samples, np.float32), copy=False)
        reports = []
        block = 5 * draft.RATE
        for first in range(0, len(incoming), block):
            found = self._feed(incoming[first:first + block])
            reports.extend(found)
            while any(not one.partial for one in found):
                last_end = max(one.end_s for one in found if not one.partial) * draft.RATE
                if self._first + len(self._samples) - last_end < 13056:
                    break
                found = self._feed(np.empty(0, np.float32))
                if not found:
                    break
                reports.extend(found)
        complete = {(one.start_s, one.end_s, one.level, one.user)
                    for one in reports if not one.partial}
        reports = [one for one in reports
                   if not one.partial or (one.start_s, one.end_s, one.level, one.user) not in complete]
        return sorted(reports, key=lambda heard: (heard.end_s, not heard.partial))

    def _feed(self, incoming):
        self._samples = np.concatenate([self._samples, incoming])
        reports = []
        buffer_end = self._first + len(self._samples)
        active = [(absolute - self._first, kind, mode)
                  for (absolute, kind, mode), ready in sorted(self._active.items(), key=lambda one: one[1])
                  if absolute >= self._first and buffer_end + (480 if kind == 'OFDM' else 0) >= ready]
        # Part of a preamble can match early, so the search goes on until a header is read.
        named = any(key in self._partials for key in self._active)
        if len(self._samples) < 13056:
            return reports
        candidates = list(active)
        if not named and (
                not self._searched_at or buffer_end - self._searched_at >= self.SEARCH_STEP):
            search_first = max(self._first, self._searched_at - self.SEARCH_OVERLAP,
                               self._ignore_before)
            first = search_first - self._first
            search_samples = self._samples[first:]
            self._searched_at = buffer_end
            fresh = [(first + start, 'MFSK', None)
                     for start in _find_mfsk(search_samples)]
            search_base = _baseband(search_samples, search_first)
            fresh += [(first + start * 6, 'OFDM', numerology)
                      for start, numerology in _find_ofdm(search_base, self._strengths(search_base, search_first))]
            fresh = [
                candidate for candidate in fresh
                if np.any(np.abs(self._samples[
                    candidate[0]:candidate[0] + 64]) > 1e-8)
            ]
            fresh.sort(key=lambda candidate: (candidate[1] != 'OFDM', candidate[0]))
            fresh = [candidate for candidate in fresh if not self._known(*candidate)]
            if len(incoming) <= 4800 and fresh:
                for start, kind, mode in fresh[:2]:
                    self._active[self._first + start, kind, mode] = buffer_end + 1
                return reports
            candidates.extend(fresh)
        unique = {}
        for candidate in candidates:
            key = self._first + candidate[0], candidate[1], candidate[2]
            if key not in self._finished:
                unique.setdefault(key, candidate)
        candidates = list(unique.values())
        if len(incoming) <= 4800 and len(candidates) > 1:
            chosen = candidates[:1]
            for start, kind, mode in candidates[1:5]:
                key = self._first + start, kind, mode
                self._active.setdefault(key, buffer_end + 1)
            candidates = chosen
        if not candidates:
            return reports
        base = (_baseband(self._samples, self._first)
                if any(kind == 'OFDM' for _, kind, _ in candidates) else None)
        covered_until = -1
        for start, kind, mode in sorted(candidates):
            absolute = self._first + start
            if absolute < covered_until:
                continue
            key = absolute, kind, mode
            if key in self._finished or start < 0 or absolute < self._ignore_before:
                continue
            try:
                state, heard = (self._try_mfsk(start) if kind == 'MFSK'
                                else self._try_ofdm(start, mode, base))
            except (ArithmeticError, IndexError, TypeError, ValueError):
                state, heard = 'bad', None
            if heard is not None:
                relative_start = heard.start_s
                heard = heard._replace(start_s=absolute / draft.RATE + relative_start,
                                       end_s=(absolute / draft.RATE + relative_start
                                              + heard.end_s))
                covered_until = max(covered_until, round(heard.end_s * draft.RATE))
                if state == 'partial':
                    early = 4800 if kind == 'MFSK' else 0
                    self._active = {key: round(heard.end_s * draft.RATE) - early}
                    if key not in self._partials:
                        reports.append(heard._replace(partial=True))
                        self._partials.add(key)
                else:
                    reports.append(heard)
                    self._finished.add(key)
                    self._ignore_before = max(
                        self._ignore_before, round(heard.end_s * draft.RATE))
                    self._active.clear()
                    self._searched_at = 0
            elif state == 'wait':
                if kind == 'MFSK':
                    self._active[key] = absolute + self._mfsk_next(absolute)
                elif mode != 'Slice':
                    self._active[key] = absolute + round(_ofdm_seconds(mode, 0, False) * draft.RATE)
            if state == 'bad':
                self._finished.add(key)
                self._active.pop(key, None)
                self._mfsk_pending.pop(absolute, None)
            if kind == 'MFSK' and state in ('bad', 'done'):
                self._mfsk_tried.pop(absolute, None)
        keep_from = max(0, len(self._samples) - self.MAX_SAMPLES)
        if keep_from:
            self._samples = self._samples[keep_from:]
            self._first += keep_from
            self._partials = {key for key in self._partials if key[0] >= self._first}
            self._finished = {key for key in self._finished if key[0] >= self._first}
            self._active = {key: value for key, value in self._active.items()
                            if key[0] >= self._first}
            self._mfsk_pending = {key: value for key, value in self._mfsk_pending.items()
                                  if key >= self._first}
            self._mfsk_tried = {key: value for key, value in self._mfsk_tried.items()
                                if key >= self._first}
        return reports

    def _known(self, start, kind, mode):
        """Whether this is a candidate already in hand or settled; tone timing is read to within 2 ms."""
        absolute = self._first + start
        return any(kind == k and mode == m and abs(absolute - at) <= (96 if kind == 'MFSK' else 0)
                   for keys in (self._active, self._finished) for at, k, m in keys)

    def _mfsk_next(self, absolute):
        """The samples from its start that a tone burst needs for its next step."""
        if absolute in self._mfsk_pending:
            return self._mfsk_pending[absolute][4] - 480
        return min(16 * 1344 + count * (1344 if mode == 'R0' else 672)
                   for mode, count in _MFSK_HEADERS if (mode, count) not in self._mfsk_tried[absolute])

    def _try_mfsk(self, start):
        samples = self._samples[start:]
        absolute = self._first + start
        pending = self._mfsk_pending.get(absolute)
        if pending is not None:
            mode, user, level, frames, total, offset, snr, early = pending
            if len(samples) + 480 < total:
                if early is None and total - len(samples) <= 4800:
                    padded = np.pad(samples, (0, total - len(samples)))
                    candidate = _decode_mfsk_frames(padded, mode, level, frames, offset)
                    early = candidate if all(frame is not None for frame in candidate) else False
                    self._mfsk_pending[absolute] = (
                        mode, user, level, frames, total, offset, snr, early)
                    self._active[(absolute, 'MFSK', None)] = total + absolute
                return 'wait', None
            padded = np.pad(samples, (0, max(0, total - len(samples))))
            decoded = (early if early not in (None, False)
                       else _decode_mfsk_frames(padded, mode, level, frames, offset))
            self._mfsk_pending.pop(absolute, None)
            return 'done', Heard(
                0., total / draft.RATE, level, user, None, decoded, snr,
                any(frame is None for frame in decoded), np.nan, np.nan,
                draft.CENTRE_HZ + offset)
        tried = self._mfsk_tried.setdefault(absolute, set())
        for mode, count in _MFSK_HEADERS:
            size = 1344 if mode == 'R0' else 672
            if (mode, count) in tried or len(samples) < 16 * 1344 + count * size:
                continue
            tried.add((mode, count))
            values = _mfsk_likelihood(samples, mode, count, _mfsk_offset(samples))
            header = _mfsk_header(_viterbi_values(values, _MFSK_GENERATORS, 15), mode)
            if header is None:
                continue
            user, data_bits, extra = header
            sent = (mfsk.header_values(mode, user, extra=extra) if data_bits is None
                    else mfsk.header_values(mode, user, data_bits=data_bits))
            offset = _known_tone_offset(samples, 16 * 1344 + np.arange(count) * size,
                                        mode, mfsk.bins(sent, 0, 48 if mode == 'R0' else 32))
            snr = _mfsk_snr(values)
            if data_bits is None:
                end = (16 * 1344 + count * size + 48) / draft.RATE
                return 'done', Heard(0., end, 0 if mode == 'R0' else 1, user, extra, (), snr,
                                     False, np.nan, np.nan, draft.CENTRE_HZ + offset)
            level = user & 15
            if not 0 <= level <= 4 or draft.LEVELS[level].waveform != mode:
                candidates = range(1, 5) if mode == 'R1' else (0,)
                level = min(candidates, key=lambda one: abs(draft.GF_SYMBOLS[draft.LEVELS[one].rate] * 5
                                                             - data_bits))
            symbols_per = draft.GF_SYMBOLS[draft.LEVELS[level].rate]
            frames = max(1, data_bits // (symbols_per * 5))
            total = 16 * 1344 + (count + frames * symbols_per) * size + 48
            self._mfsk_pending[absolute] = mode, user, level, frames, total, offset, snr, None
            if len(samples) + 480 >= total:
                return self._try_mfsk(start)
            return 'partial', Heard(0., total / draft.RATE, level, user, None, (), snr, False,
                                    np.nan, np.nan, draft.CENTRE_HZ + offset)
        return ('bad' if len(tried) == len(_MFSK_HEADERS) else 'wait'), None

    def _try_ofdm(self, start, numerology, whole_base):
        n, cp, _, a_ms, header_count, *_ = draft.NUMEROLOGY[numerology]
        origin = 140 if numerology == 'Slice' else 40
        header_end = origin + round(a_ms * 8) + (1 + header_count) * (n + cp)
        if len(self._samples) - start < (header_end + 4) * 6:
            return 'wait', None
        base_start = start // 6
        parsed = None
        base = whole_base[base_start:]
        if numerology == 'Slice':
            timings = _slice_timings(whole_base, base_start)
        elif numerology == 'Long':
            timings = (2,)
        else:
            timings = (0, -40, 40)
        for timing in timings:
            if base_start + timing < 0:
                continue
            candidate = whole_base[base_start + timing:]
            parsed = _ofdm_header(candidate, numerology)
            if parsed is None and numerology == 'Slice':
                parsed = next((
                    one for centre in (-800., 800.)
                    if (one := _ofdm_header(candidate, numerology, centre)) is not None), None)
            if parsed is not None:
                base = candidate
                break
        if parsed is not None and numerology == 'Long' and (slip := _periods_early(parsed[6])):
            # Matched on a preamble still arriving, whose best period so far was not its first.
            if len(base) < header_end + slip + 4:
                return 'wait', None
            if (again := _ofdm_header(base[slip:], numerology)) is not None:
                parsed, base, timing = again, base[slip:], timing + slip
        if parsed is not None:
            start_adjustment = timing * 6 / draft.RATE
            available = len(self._samples) - start - timing * 6
            constellation, symbols, user, spreading, _, extra, channel, offset, snr = parsed
            if extra is not None:
                level = {'Normal': 9, 'Long': 7, 'Slice': 5}[numerology]
                needed = round(_ofdm_seconds(numerology, 0, True) * draft.RATE)
                heard = Heard(start_adjustment, needed / draft.RATE, level, user, extra, (), snr,
                              False, *_channel_spreads(channel), draft.CENTRE_HZ + offset)
                return ('partial', heard) if available + 480 < needed else ('done', heard)
            level = _ofdm_level(numerology, constellation, symbols, user)
            needed = round(_ofdm_seconds(numerology, symbols, False) * draft.RATE)
            spread, doppler = _channel_spreads(channel)
            partial = Heard(start_adjustment, needed / draft.RATE, level, user, None, (), np.nan,
                            False, spread, doppler, draft.CENTRE_HZ + offset)
            if available + 480 < needed:
                return 'partial', partial
            if available < needed:
                base = np.pad(base, (0, (needed - available + 5) // 6))
            expected = 0 if not self._harq else 1 + len(self._harq) % 3
            if (user >> 14) != expected:
                self._harq = []
            control = user & 15 == 15
            frames, snr, doppler, self._harq = _ofdm_data(
                base, numerology, level, symbols, channel, offset, spreading,
                () if control else self._harq, control)
            return 'done', partial._replace(frames=frames, snr_db=snr, doppler_hz=doppler,
                                            failed=any(frame is None for frame in frames))
        minimum = round(_ofdm_seconds(numerology, 0, False) * draft.RATE)
        return ('bad' if len(self._samples) - start >= minimum else 'wait'), None


def _periods_early(channel):
    """The whole Long preamble periods, in samples, by which a channel's phase slope says we read early."""
    turn = np.angle(np.vdot(channel[1:], channel[:-1])) / (2 * np.pi)
    return max(0, 64 * round(turn * draft.NUMEROLOGY['Long'][0] / 64))


def _slice_timings(base, base_start):
    n, cp, carriers, a_ms, *_ = draft.NUMEROLOGY['Slice']
    a = round(a_ms * 8)
    _, known = ofdm.preamble_carriers('Slice', 'B')
    scored = []
    for multiple in range(-9, 10):
        timing = 2 + 80 * multiple
        b_start = base_start + timing + 140 + a
        if b_start < 0 or b_start + n + cp > len(base):
            continue
        best = 0.
        for offset in (0, -800, 800):
            channel = _grid_symbol(base, b_start, n, cp, carriers, offset) / known
            smooth = np.convolve(
                np.pad(channel, (2, 2), mode='edge'),
                np.array([1, 2, 3, 2, 1]) / 9, 'valid')
            best = max(best, float(np.vdot(smooth, smooth).real
                                   / (np.vdot(channel, channel).real + 1e-30)))
        scored.append((best, timing))
    return tuple(timing for _, timing in sorted(scored, reverse=True)[:1])


def _frame_ok(frame):
    return len(frame) >= 4 and draft.crc32(frame[:-4]).to_bytes(4, 'little') == frame[-4:]


#: Samples in one cycle of the centre frequency.
_TURN = draft.RATE // draft.CENTRE_HZ


def _baseband(samples, first=0):
    turn = np.exp(-2j * np.pi * (first + np.arange(_TURN)) / _TURN)
    return resample_poly(2 * samples * np.resize(turn, len(samples)), 1, 6)


def _find_mfsk(samples):
    preamble = mfsk.preamble()
    minimum = 16 * 1344
    if len(samples) < minimum:
        return []
    _, _, spectrum = spectrogram(samples, fs=draft.RATE, window='boxcar',
                                 nperseg=960, noverlap=768, nfft=960,
                                 detrend=False, mode='magnitude')
    energy = spectrum.T ** 2
    rows = len(energy) - (2 + 7 * 15)
    if rows <= 0:
        return []
    starts = np.arange(rows)[:, None] + 2 + 7 * np.arange(16)
    bins = 7 + preamble
    scores = np.zeros(rows)
    hits = np.zeros(rows, int)
    floor = np.median(energy[:, 5:56], axis=1) + 1e-30
    for shift in (-1, 0, 1):
        own = energy[starts, bins + shift] / floor[starts]
        score = np.minimum(own, 30.).mean(1)
        better = score > scores
        scores[better] = score[better]
        hits[better] = (own[better] > 3.).sum(1)
    good = (scores > 3.8) & (hits >= 7)
    indexes = np.flatnonzero(good)
    if not len(indexes):
        return []
    peaks = indexes[(indexes == 0) | ~good[np.maximum(indexes - 1, 0)]]
    strongest = peaks[np.argsort(scores[peaks])[-1:]]
    peaks = np.unique(np.r_[peaks[:1], strongest])
    found = []
    for peak in peaks:
        at = int(peak * 192)
        if at >= 1344:
            rough = at + 768
            offset = (_mfsk_offset(samples[rough:]) if rough + minimum <= len(samples)
                      else None)
            refined = _refine_mfsk_timing(samples, rough, 0. if offset is None else offset)
            if not found or refined - found[-1] > 1344:
                found.append(refined)
            continue
        near = range(max(0, at - 480), min(len(samples) - minimum, at + 481) + 1, 8)
        coarse = near[_mfsk_preamble_scores(samples, near).argmax()]
        fine = range(max(0, coarse - 8), min(len(samples) - minimum, coarse + 8) + 1)
        refined = fine[_mfsk_preamble_scores(samples, fine).argmax()]
        width = 96
        timing = np.arange(max(0, refined - 1344),
                           min(len(samples) - minimum, refined + 1344) + 1)
        power = np.r_[0., np.cumsum(np.asarray(samples, float) ** 2)]
        before_start = np.maximum(0, timing - width)
        before = (power[timing] - power[before_start]) / np.maximum(
            timing - before_start, 1)
        after = (power[timing + width] - power[timing]) / width
        refined = int(timing[np.argmax(after / (before + 1e-30))])
        if not found or refined - found[-1] > 1344:
            found.append(refined)
    return sorted(found)


def _refine_mfsk_timing(samples, rough, offset):
    minimum = 16 * 1344
    offsets = np.clip(offset + np.array([-24, 0, 24]), -75, 75)
    coarse = np.arange(max(0, rough - 480), min(len(samples) - minimum, rough + 480) + 1, 16)
    if not len(coarse):
        return min(max(rough, 0), len(samples) - minimum)
    scores = _mfsk_preamble_scores(samples, coarse, offsets)
    best = coarse[np.flatnonzero(scores >= .9 * scores.max())[-1]]
    fine = np.arange(max(0, best - 16), min(len(samples) - minimum, best + 16) + 1)
    scores = _mfsk_preamble_scores(samples, fine, offsets)
    return int(fine[np.flatnonzero(scores >= .98 * scores.max())[-1]])


def _mfsk_preamble_scores(samples, starts, offsets=(0.,)):
    """The preamble's share of the power at each of `starts`, at the best of the offsets, from running sums."""
    first, last = starts[0], starts[-1]
    pieces = samples[first + 384 + np.arange(16)[:, None] * 1344 + np.arange(last - first + 960)].astype(float)
    frequencies = draft.CENTRE_HZ + (mfsk.preamble() - 23.5) * 50 + np.asarray(offsets)[:, None]
    turned = pieces * np.exp(-2j * np.pi * frequencies[..., None] * np.arange(pieces.shape[1]) / draft.RATE)
    at = np.asarray(starts) - first

    def sums(values):
        total = np.cumsum(np.pad(values, [(0, 0)] * (values.ndim - 1) + [(1, 0)]), axis=-1)
        return total[..., at + 960] - total[..., at]
    return (np.abs(sums(turned)) ** 2 / (sums(pieces ** 2) * 960 + 1e-30)).sum(-2).max(0)


@lru_cache(maxsize=None)
def _a_template(numerology):
    n, _, carriers, a_ms, *_ = draft.NUMEROLOGY[numerology]
    indexes, values = ofdm.preamble_carriers(numerology, 'A')
    frequency = (indexes - (carriers - 1) / 2) * draft.BASE_RATE / n
    when = np.arange(round(a_ms * 8))
    wave = np.exp(2j * np.pi * np.outer(when, frequency) / draft.BASE_RATE) @ values
    wave /= np.sqrt(len(indexes))
    ramp = (1 - np.cos(np.pi * (np.arange(16) + .5) / 16)) / 2
    wave[:16] *= ramp
    return np.sqrt(2) * wave


#: Samples in one transform of the preamble search: 0.3 s of new audio and the longest preamble.
_BLOCK = 3840


@lru_cache(maxsize=None)
def _a_spectra(numerology):
    template = _a_template(numerology)
    centres = (0, -800, 800) if numerology == 'Slice' else (0,)
    offsets = np.add.outer(centres, np.arange(-60, 61, 10)).ravel()
    turns = np.exp(2j * np.pi * offsets[:, None] * np.arange(len(template)) / draft.BASE_RATE)
    return fft(template * turns, _BLOCK).conj()


def _preamble_strength(base, numerology):
    """The best normalized correlation of one OFDM preamble with the audio from each sample on."""
    template = _a_template(numerology)
    size, count = len(template), len(base) - len(template) + 1
    power = np.cumsum(np.r_[0., base.real ** 2 + base.imag ** 2])
    # Silence after a signal holds the transforms' rounding, which must not read as a match.
    floor = 1e-13 * power[-1] + 1e-30
    norm = (power[size:] - power[:-size] + floor) * np.vdot(template, template).real
    best = np.empty(count)
    step = _BLOCK - size + 1
    for at in range(0, count, step):
        heard = fft(base[at:at + _BLOCK], _BLOCK)
        found = ifft(heard * _a_spectra(numerology), overwrite_x=True)[:, :min(step, count - at)]
        best[at:at + step] = (found.real ** 2 + found.imag ** 2).max(0)
    return np.sqrt(best / norm)


class _Strengths:
    """`_preamble_strength` of each numerology over overlapping searches, worked out once for each sample."""
    #: Baseband samples at the end of a search that its low-pass filter had not all the audio for.
    EDGE = 11

    def __init__(self):
        self._first, self._kept = 0, {}

    def __call__(self, base, first):
        """Strengths over `base`, whose first sample is `first` of the 48 kHz audio."""
        skip, off_grid = divmod(first - self._first, 6)
        reusable = skip >= 0 and not off_grid
        strengths = {}
        for numerology in ('Normal', 'Long', 'Slice'):
            if len(base) < len(_a_template(numerology)):
                continue
            kept = self._kept.get(numerology, np.empty(0))[skip:] if reusable else np.empty(0)
            strengths[numerology] = np.r_[kept, _preamble_strength(base[len(kept):], numerology)]
        self._first, self._kept = first, {name: one[:-self.EDGE] for name, one in strengths.items()}
        return strengths


def _find_ofdm(base, strengths):
    found = []
    taken = np.zeros(len(base) + 9, bool)
    for numerology, best in strengths.items():
        threshold = .22 if numerology == 'Slice' else .25
        candidates = np.flatnonzero(best >= threshold)
        for at in candidates:
            if at and best[at - 1] > best[at]:
                continue
            if at + 1 < len(best) and best[at + 1] > best[at]:
                continue
            origin = 140 if numerology == 'Slice' else 40
            start = int(at - origin)
            if start >= 0 and not taken[max(0, start - 8):start + 9].any():
                taken[start] = True
                found.append((start, numerology, float(best[at])))
    selected = []
    for numerology in ('Normal', 'Long', 'Slice'):
        one_mode = sorted((one for one in found if one[1] == numerology),
                          key=lambda one: one[0])
        a = round(draft.NUMEROLOGY[numerology][3] * 8)
        origin = 140 if numerology == 'Slice' else 40
        period = {'Normal': 40, 'Long': 64, 'Slice': 80}[numerology]
        while one_mode:
            cluster = [one for one in one_mode if one[0] - one_mode[0][0] <= 2 * a]
            def powers(one):
                start = one[0] if numerology == 'Normal' else one[0] + origin
                width = a if numerology == 'Slice' else period
                after = np.mean(np.abs(base[start:start + width]) ** 2)
                prior = base[max(0, start - width):start]
                return float(after), float(np.mean(np.abs(prior) ** 2)) if len(prior) else 0.
            # After silence the filter's first ripple would otherwise be an endless rise in power.
            floor = 1e-3 * max(powers(one)[0] for one in cluster) + 1e-30

            def onset_score(one):
                after, before = powers(one)
                return after - before if numerology == 'Slice' else after / (before + floor)
            chosen = max(cluster, key=onset_score)
            if numerology == 'Normal':
                start = max(0, chosen[0] - origin)
            else:
                start = chosen[0]
            selected.append((start, numerology, onset_score(chosen)))
            one_mode = one_mode[len(cluster):]
    selected.sort(key=lambda one: one[2], reverse=True)
    return sorted((start, numerology) for start, numerology, _ in selected[:8])


#: What a tone's frequency is searched over: the bins of a 16384-point transform within 75 Hz.
_NEAR_HZ = np.array([*range(26), *range(-25, 0)]) * draft.RATE / 16384


def _best_offset(pieces, frequencies):
    """How far off the tones of `frequencies` are, one of them in each of the pieces."""
    when = np.arange(pieces.shape[1]) / draft.RATE
    turned = pieces * np.exp(-2j * np.pi * frequencies[:, None] * when)
    score = np.sum(np.abs(turned @ np.exp(-2j * np.pi * np.outer(when, _NEAR_HZ))) ** 2, axis=0)
    best = int(score.argmax())
    offset = float(_NEAR_HZ[best])
    if 0 < best < len(score) - 1:
        left, middle, right = np.log(score[best - 1:best + 2] + 1e-30)
        offset += float(.5 * (left - right) / (left - 2 * middle + right) * draft.RATE / 16384)
    return offset


def _mfsk_offset(samples):
    pattern = mfsk.preamble()
    starts = np.arange(16) * 1344 + 384
    offset = _best_offset(samples[starts[:, None] + np.arange(960)], draft.CENTRE_HZ + (pattern - 23.5) * 50)
    starts = np.arange(16) * 1344
    energy = _tone_energy(samples, starts, 'R0', 48, offset)
    heard = energy.argmax(1)
    differences = (heard - pattern + 24) % 48 - 24
    shift = int(np.median(differences))
    corrected = offset + shift * 50
    return corrected if abs(corrected) <= 75 else None


def _tone_energy(samples, starts, mode, count, offset):
    size = 1344 if mode == 'R0' else 672
    lead = 384 if mode == 'R0' else 0
    length = 960 if mode == 'R0' else 672
    spacing = 50 if mode == 'R0' else draft.RATE / size
    frequencies = draft.CENTRE_HZ + (np.arange(count) - (count - 1) / 2) * spacing + offset
    turns = np.exp(-2j * np.pi * np.outer(np.arange(length), frequencies) / draft.RATE)
    pieces = samples[np.asarray(starts)[:, None] + lead + np.arange(length)]
    return np.abs(pieces @ turns) ** 2


def _known_tone_offset(samples, starts, mode, bins):
    size = 1344 if mode == 'R0' else 672
    lead = 384 if mode == 'R0' else 0
    length = 960 if mode == 'R0' else 672
    count = 48 if mode == 'R0' else 32
    pieces = samples[np.asarray(starts)[:, None] + lead + np.arange(length)]
    spacing = 50 if mode == 'R0' else draft.RATE / size
    frequencies = draft.CENTRE_HZ + (np.asarray(bins) - (count - 1) / 2) * spacing
    return _best_offset(pieces, frequencies)


def _tone_likelihood(energy):
    noise = np.quantile(energy, .35, axis=0) / -np.log(.65)
    noise = np.maximum(noise, np.median(noise) * .2 + 1e-30)
    normalized = energy / noise
    global_signal = max(float(np.median(normalized.sum(1)) - energy.shape[1]), .1)
    noise_peak = sum(1 / value for value in range(1, energy.shape[1] + 1))
    row_signal = np.maximum(normalized.max(1) - noise_peak, .1)
    if len(row_signal) >= 9:
        padded = np.pad(row_signal, (4, 4), mode='edge')
        row_signal = np.convolve(padded, np.ones(9) / 9, 'valid')
    signal = np.sqrt(global_signal * row_signal)
    argument = 2 * np.sqrt(signal[:, None] * normalized)
    return np.log(i0e(argument)) + argument


def _mfsk_likelihood(samples, mode, count, offset):
    size = 1344 if mode == 'R0' else 672
    tones = 48 if mode == 'R0' else 32
    starts = 16 * 1344 + np.arange(count) * size
    likelihood = _tone_likelihood(_tone_energy(samples, starts, mode, tones, offset))
    indexes = np.arange(count, dtype=np.uint64)
    hops = (draft.m64(indexes ^ np.uint64(0x4D46534B484F5000)) % np.uint64(tones)).astype(int)
    values = likelihood[np.arange(count)[:, None], (hops[:, None] + np.arange(32)) % tones]
    return values[(draft.golden(count, True) * np.arange(count)) % count]


def _mfsk_data_likelihood(samples, mode, first, count, offset):
    size = 1344 if mode == 'R0' else 672
    tones = 48 if mode == 'R0' else 32
    starts = 16 * 1344 + (first + np.arange(count)) * size
    energy = _tone_likelihood(_tone_energy(samples, starts, mode, tones, offset))
    indexes = first + np.arange(count, dtype=np.uint64)
    hops = (draft.m64(indexes ^ np.uint64(0x4D46534B484F5000)) % np.uint64(tones)).astype(int)
    sent = energy[np.arange(count)[:, None], (hops[:, None] + np.arange(32)) % tones]
    values = sent[(draft.golden(count, True) * np.arange(count)) % count]
    scramble = (draft.m64(np.arange(count, dtype=np.uint64)
                           ^ np.uint64(0x53594D425343524D)) % np.uint64(32)).astype(int)
    return values[np.arange(count)[:, None], np.arange(32) ^ scramble[:, None]]


def _mfsk_snr(likelihood):
    likelihood = np.asarray(likelihood)
    signal = np.max(likelihood, axis=1).mean() - 1
    return float(10 * np.log10(max(signal, 1e-6) * draft.SNR_BANDWIDTH_HZ / draft.RATE) - 5)


def _decode_mfsk_frames(samples, mode, level, frames, offset):
    symbols_per = draft.GF_SYMBOLS[draft.LEVELS[level].rate]
    decoded = []
    first = 64
    for _ in range(frames):
        values = _mfsk_data_likelihood(samples, mode, first, symbols_per, offset)
        frame = None
        decoders = (
            lambda: fec.gf_decode_hard(values.argmax(1), draft.LEVELS[level].rate),
            lambda: fec.gf_decode_soft(values, draft.LEVELS[level].rate, 20),
        )
        for decode in decoders:
            information = decode()
            candidate = None if information is None else fec.symbols_frame(information)
            if candidate is not None and _frame_ok(candidate):
                frame = candidate
                break
        decoded.append(frame)
        first += symbols_per
    return tuple(decoded)


def _viterbi_values(values, generators, constraint):
    values = np.asarray(values)
    soft = values.ndim == 2
    if soft:
        count = len(values)
    else:
        values = values.astype(int)
        count = len(values)
        if np.any(values >= 1 << len(generators)):
            return np.zeros(count, np.uint8)
    states = 1 << (constraint - 1)
    outputs, distance = _value_trellis(generators, constraint)
    if soft:
        first = outputs[:states // 2].T.astype(np.intp)
        costs = (-value[first] for _ in range(3) for value in values.astype(np.float32))
    else:
        costs = (distance[:states // 2, :, value].T for _ in range(3) for value in values)
    return _tail_biting(costs, states)[count:2 * count]


def _tail_biting(costs, states):
    """The input bits of the cheapest path through a code whose every generator has its first and last taps.

    States k and k + half lead to 2k and 2k + 1, and what a 0 costs from the one is what a
    1 costs from the other. Each of `costs` is the 0 and the 1 from the lower half."""
    half = states // 2
    metric = np.zeros(states, np.float32)
    history = []
    for zero, one in costs:
        low, high = metric[:half], metric[half:]
        ways = (low + zero, high + one), (low + one, high + zero)
        metric, choose = np.empty(states, np.float32), np.empty(states, bool)
        for bit, (lower, upper) in enumerate(ways):
            choose[bit::2] = upper < lower
            metric[bit::2] = np.minimum(lower, upper)
        history.append(choose)
    state = int(metric.argmin())
    bits = []
    for choose in reversed(history):
        bits.append(state & 1)
        state = (state >> 1) + half * int(choose[state])
    return np.array(bits[::-1], np.uint8)


@lru_cache(maxsize=None)
def _value_trellis(generators, constraint):
    states = 1 << (constraint - 1)
    outputs = np.empty((states, 2), np.uint8)
    for input_bit in (0, 1):
        registers = ((np.arange(states) << 1) | input_bit) & ((1 << constraint) - 1)
        for state, register in enumerate(registers):
            outputs[state, input_bit] = sum(((int(register) & generator).bit_count() & 1) << at
                                            for at, generator in enumerate(generators))
    distance = np.empty((states, 2, 1 << len(generators)), np.uint8)
    for value in range(1 << len(generators)):
        distance[:, :, value] = np.fromiter(((int(item) ^ value).bit_count() for item in outputs.ravel()),
                                            np.uint8, outputs.size).reshape(states, 2)
    return outputs, distance


def _mfsk_header(bits, mode):
    if len(bits) not in (48, 64):
        return None
    body = np.packbits(bits).tobytes()
    initial = {('R0', 48): 0xFFFF, ('R0', 64): 0x1D0F,
               ('R1', 48): 0xB4C8, ('R1', 64): 0x6A39}[(mode, len(bits))]
    if draft.crc16(body[:-2], initial) != int.from_bytes(body[-2:], 'big'):
        return None
    user = int.from_bytes(body[:2], 'big')
    if len(bits) == 48:
        return user, None, int.from_bytes(body[2:4], 'big')
    return user, int.from_bytes(body[4:6], 'big') & 0x7FFF, None


_OFDM_GENERATORS = tuple(int(value, 8) for value in
                         ('14623', '10771', '17567', '10433', '13351', '17265', '15237', '17221'))
_OFDM_XOR = {
    ('Normal', False): 0x0000, ('Normal', True): 0xB7E1,
    ('Long', False): 0x5A0F, ('Long', True): 0xE45B,
    ('Slice', False): 0x6E3A, ('Slice', True): 0x1BC7,
}


def _fft_symbol(base, start, n, cp, offset):
    when = start + cp + np.arange(n)
    piece = base[when] * np.exp(-2j * np.pi * offset * when / draft.BASE_RATE)
    spectrum = np.fft.fft(piece) / n
    return spectrum[(np.arange(-(n // 2), n // 2)) % n]


def _grid_symbol(base, start, n, cp, carriers, offset):
    spectrum = _fft_symbol(base, start, n, cp, offset)
    middle = n // 2
    first = middle - (carriers - 1) // 2
    return spectrum[first:first + carriers]


def _pilot_channel(heard, known, previous):
    cells = np.flatnonzero(known)
    raw = heard[cells] / known[cells]
    prior = previous[cells]
    ratio = np.vdot(prior, raw) / max(float(np.vdot(prior, prior).real), 1e-30)
    predicted = previous * ratio
    residual = raw - predicted[cells]
    indexes = np.arange(len(heard))
    correction = (np.interp(indexes, cells, residual.real)
                  + 1j * np.interp(indexes, cells, residual.imag))
    coherence = (abs(np.vdot(residual[:-1], residual[1:]))
                 / np.sqrt(np.vdot(residual[:-1], residual[:-1]).real
                              * np.vdot(residual[1:], residual[1:]).real + 1e-30)
                 if len(residual) > 1 else 0.)
    channel = predicted + max(.05, float(coherence) ** 2) * correction
    error = heard[cells] - predicted[cells] * known[cells]
    noise = max(float(np.mean(np.abs(error) ** 2)),
                1e-8 * float(np.mean(np.abs(heard) ** 2)), 1e-30)
    return channel, noise


def _ofdm_header(base, numerology, forced_offset=None):
    n, cp, carriers, a_ms, header_count, *_ = draft.NUMEROLOGY[numerology]
    origin = 140 if numerology == 'Slice' else 40
    a = round(a_ms * 8)
    minimum = origin + a + (1 + header_count) * (n + cp)
    if len(base) < minimum:
        return None
    if not np.any(np.abs(base[origin:minimum]) > 1e-20):
        return None
    period = {'Normal': 40, 'Long': 64, 'Slice': 80}[numerology]
    b_start = origin + a
    if forced_offset is None:
        correlation = np.vdot(base[origin + 16:origin + a - period],
                              base[origin + 16 + period:origin + a])
        expected = 0.
        phase = np.angle(correlation) - expected
        phase = (phase + np.pi) % (2 * np.pi) - np.pi
        coarse = float(phase * draft.BASE_RATE / (2 * np.pi * period))
        cp_phase = np.angle(np.vdot(base[b_start:b_start + cp], base[b_start + n:b_start + n + cp]))
        fine = cp_phase * draft.BASE_RATE / (2 * np.pi * n)
        spacing = draft.BASE_RATE / n
        offset = float(fine + round((coarse - fine) / spacing) * spacing)
    else:
        offset = forced_offset
    b = _grid_symbol(base, b_start, n, cp, carriers, offset)
    _, known = ofdm.preamble_carriers(numerology, 'B')
    channel = b / known
    padded = np.pad(channel, (2, 2), mode='edge')
    channel = np.convolve(padded, np.array([1, 2, 3, 2, 1]) / 9, 'valid')
    received = []
    residual_offsets = []
    ratios = []
    for number in range(1, 1 + header_count):
        heard = _grid_symbol(base, b_start + number * (n + cp), n, cp, carriers, offset)
        pilots = ofdm.pilots(numerology, number)
        pilot_cells = np.flatnonzero(pilots)
        raw_pilots = heard[pilot_cells] / pilots[pilot_cells]
        ratio = np.vdot(channel[pilot_cells], raw_pilots)
        residual_offsets.append(
            np.angle(ratio) * draft.BASE_RATE / (2 * np.pi * (n + cp)))
        current, noise = _pilot_channel(heard, pilots, channel)
        ratios.append(noise / float(np.mean(np.abs(current) ** 2)))
        cells = ofdm.data_cells(numerology, number)
        matched = heard[cells] * current[cells].conj()
        scale = 2 * np.sqrt(2) / noise
        received.extend(np.column_stack((matched.real * scale, matched.imag * scale)).ravel())
        channel = current
    slots = np.asarray(received[:360 if numerology == 'Slice' else 352])
    stride = draft.golden(len(slots))
    coded = slots[(stride * np.arange(len(slots))) % len(slots)]
    indexes = np.arange(len(coded), dtype=np.uint32)
    scramble = ((draft.m32(indexes * np.uint32(0x9E3779B9)
                            ^ np.uint32(0x65734844)) >> 7) & 1).astype(bool)
    coded[scramble] *= -1
    flat = np.full(384, np.nan)
    flat[:len(coded)] = coded
    observations = flat.reshape(8, 48).T
    bits = _viterbi_bits_soft(observations, _OFDM_GENERATORS, 13)
    raw = np.packbits(bits).tobytes()
    check = int.from_bytes(raw[4:6], 'big')
    measured_offset = offset + float(np.median(residual_offsets))
    snr = float(10 * np.log10(carriers * draft.BASE_RATE / n / (np.mean(ratios) * draft.SNR_BANDWIDTH_HZ)))
    for header_only in (False, True):
        if draft.crc16(raw[:4]) ^ _OFDM_XOR[(numerology, header_only)] != check:
            continue
        word = int.from_bytes(raw[:4], 'big')
        if header_only:
            return (0, 0, (word >> 4) & 0xFFFF, False, 0, word >> 20 << 4 | word & 15,
                    channel, measured_offset, snr)
        return (word >> 30, (word >> 20) & 0x3FF, (word >> 4) & 0xFFFF,
                bool(word & 8), (word >> 1) & 3, None, channel, measured_offset, snr)
    if forced_offset is None:
        for adjustment in (-spacing, spacing):
            if (parsed := _ofdm_header(base, numerology, offset + adjustment)) is not None:
                return parsed
        if numerology == 'Slice' and abs(offset) > 40:
            other = offset - np.sign(offset) * 100
            for adjustment in (0, -1, 1, -2, 2, -3, 3):
                if (parsed := _ofdm_header(base, numerology, other + adjustment)) is not None:
                    return parsed
    return None


def _viterbi_bits_soft(observations, generators, constraint):
    observations = np.asarray(observations, np.float32)
    states = 1 << (constraint - 1)
    outputs = _bit_trellis(generators, constraint)
    sequence = np.tile(observations, (3, 1))
    signs = 1 - 2 * outputs.astype(np.float32)
    branches = .5 * np.nan_to_num(sequence) @ signs[:states // 2].transpose(1, 2, 0)
    return _tail_biting(-branches.transpose(1, 0, 2), states)[len(observations):2 * len(observations)]


@lru_cache(maxsize=None)
def _bit_trellis(generators, constraint):
    states = 1 << (constraint - 1)
    outputs = np.empty((states, 2, len(generators)), np.uint8)
    for input_bit in (0, 1):
        registers = ((np.arange(states) << 1) | input_bit) & ((1 << constraint) - 1)
        for number, generator in enumerate(generators):
            outputs[:, input_bit, number] = np.fromiter(
                ((int(register) & generator).bit_count() & 1 for register in registers), np.uint8, states)
    return outputs


def _ofdm_seconds(numerology, symbols, header_only):
    n, cp, _, a_ms, header_count, *_ = draft.NUMEROLOGY[numerology]
    header_count *= 2 if header_only else 1
    taps = 1681 if numerology == 'Slice' else 481
    base = round(a_ms * 8) + (1 + header_count + symbols) * (n + cp) + 16
    return (base * 6 + taps - 1) / draft.RATE


def _ofdm_level(numerology, constellation, symbols, user=None):
    modulation = ('QPSK', '8PSK', '16QAM', '64QAM')[constellation]
    candidates = [level for level, item in enumerate(draft.LEVELS)
                  if item.waveform == numerology and item.modulation == modulation]
    if user is not None:
        code = user & 15
        named = code + 3 if code >= 4 else {2: 5, 3: 6}.get(code)
        if named in candidates:
            return named
    cells = len(ofdm.data_cells(numerology, 1 + draft.NUMEROLOGY[numerology][4]))
    width = draft.BITS_PER_CELL[modulation]
    return min(candidates, key=lambda level: abs(
        symbols - int(np.ceil(draft.CODED_BITS[draft.LEVELS[level].rate] / (cells * width)))))


def _ofdm_data(base, numerology, level, count, channel, offset, spreading, retained=(),
               control=False):
    n, cp, carriers, a_ms, header_count, *_ = draft.NUMEROLOGY[numerology]
    origin = 140 if numerology == 'Slice' else 40
    start = origin + round(a_ms * 8) + (1 + header_count) * (n + cp)
    item = draft.LEVELS[level]
    points = []
    variances = []
    phases = []
    heard_symbols = []
    pilot_sets = []
    estimates = []
    for at in range(count):
        number = 1 + header_count + at
        heard = _grid_symbol(base, start + at * (n + cp), n, cp, carriers, offset)
        known_pilots = ofdm.pilots(numerology, number)
        pilot_cells = np.flatnonzero(known_pilots)
        raw = heard[pilot_cells] / known_pilots[pilot_cells]
        indexes = np.arange(carriers)
        estimate = (np.interp(indexes, pilot_cells, raw.real)
                    + 1j * np.interp(indexes, pilot_cells, raw.imag))
        heard_symbols.append(heard)
        pilot_sets.append(known_pilots)
        estimates.append(estimate)
    estimates = np.asarray(estimates)
    smooth = estimates.copy()
    if count > 1:
        smooth[0] = (2 * estimates[0] + estimates[1]) / 3
        smooth[-1] = (estimates[-2] + 2 * estimates[-1]) / 3
    if count > 2:
        smooth[1:-1] = (estimates[:-2] + 2 * estimates[1:-1] + estimates[2:]) / 4
    for at, (heard, known_pilots, current_channel) in enumerate(
            zip(heard_symbols, pilot_sets, smooth)):
        pilot_cells = np.flatnonzero(known_pilots)
        error = heard[pilot_cells] - current_channel[pilot_cells] * known_pilots[pilot_cells]
        noise = max(float(np.mean(np.abs(error) ** 2)),
                    1e-8 * float(np.mean(np.abs(heard) ** 2)))
        phases.append(np.angle(np.vdot(channel, current_channel)))
        channel = current_channel
        number = 1 + header_count + at
        cells = ofdm.data_cells(numerology, number)
        one = heard[cells] / current_channel[cells]
        variance = noise / np.maximum(np.abs(current_channel[cells]) ** 2, 1e-12)
        if spreading:
            one = np.fft.ifft(one) * np.sqrt(len(one))
            variance = np.full(len(one), variance.mean())
        points.extend(one)
        variances.extend(variance)
    points = np.asarray(points)
    variances = np.asarray(variances)
    scale = np.sqrt(max(float(np.mean(np.abs(points) ** 2 - variances)), .1))
    points /= scale
    variances /= scale ** 2
    cells = len(ofdm.data_cells(numerology, 1 + header_count))
    modulation = 'QPSK' if control else item.modulation
    width = draft.BITS_PER_CELL[modulation]
    if control:
        bit_count = 1024
        llr = ofdm.recover_llr(points, modulation, bit_count, variances)
        information = fec.binary_code(16).decode(llr, 50)
        frame = None if information is None else np.packbits(information).tobytes()
        decoded = (frame if frame is not None and _frame_ok(frame) else None,)
        spacing = draft.BASE_RATE / n
        snr = 10 * np.log10(max(
            carriers * spacing / (max(np.mean(variances), 1e-30) * draft.SNR_BANDWIDTH_HZ),
            1e-12)) - 5
        symbol_s = (n + cp) / draft.BASE_RATE
        doppler = (float(np.std(np.diff(np.unwrap(phases))) / (2 * np.pi * symbol_s))
                   if len(phases) > 2 else np.nan)
        return decoded, float(snr), doppler, []
    coded_per_frame = draft.CODED_BITS[item.rate]
    spans = [fec.harq_span(sent, item.rate) for _, sent in retained]
    increment_bits = sum(length for _, length in spans)
    available = count * cells * width
    if increment_bits > available:      # the peer keeps another set than ours
        retained, spans, increment_bits = (), [], 0
    fresh = max(0, (available - increment_bits) // coded_per_frame)
    if not retained:
        fresh = max(1, fresh)
    bit_count = increment_bits + fresh * coded_per_frame
    llr = ofdm.recover_llr(points, modulation, bit_count, variances)
    decoded = []
    next_retained = []
    at = 0
    for (combined, sent), (start, length) in zip(retained, spans):
        update = llr[at:at + length]
        positions = (start + np.arange(length)) % 5760
        combined = combined.copy()
        combined[positions] += update
        cumulative = sent + length
        information = fec.binary_code().decode(combined[:min(cumulative, 5760)], 25)
        frame = None if information is None else np.packbits(information).tobytes()
        decoded.append(frame if frame is not None and _frame_ok(frame) else None)
        if decoded[-1] is None and cumulative < 11520:
            next_retained.append((combined, cumulative))
        at += length
    for frame_number in range(fresh):
        coded = llr[at:at + coded_per_frame]
        information = fec.binary_code().decode(coded, 50 if level == 5 else 25)
        frame = None if information is None else np.packbits(information).tobytes()
        decoded.append(frame if frame is not None and _frame_ok(frame) else None)
        if decoded[-1] is None:
            combined = np.zeros(5760)
            combined[:coded_per_frame] = coded
            next_retained.append((combined, coded_per_frame))
        at += coded_per_frame
    spacing = draft.BASE_RATE / n
    snr = 10 * np.log10(max(carriers * spacing
                            / (max(np.mean(variances), 1e-30) * draft.SNR_BANDWIDTH_HZ), 1e-12)) - 5
    symbol_s = (n + cp) / draft.BASE_RATE
    doppler = float(np.std(np.diff(np.unwrap(phases))) / (2 * np.pi * symbol_s)) if len(phases) > 2 else np.nan
    return tuple(decoded), float(snr), doppler, next_retained


def _channel_spreads(channel):
    if channel is None or not len(channel):
        return np.nan, np.nan
    impulse = np.fft.ifft(channel, 512)
    power = np.abs(impulse) ** 2
    power /= power.sum() + 1e-30
    n = {49: 160, 97: 320, 13: 160}.get(len(channel), len(channel))
    delay = np.minimum(np.arange(len(power)), len(power) - np.arange(len(power))) * n / (
        512 * draft.BASE_RATE)
    mean = np.sum(delay * power)
    spread = np.sqrt(np.sum((delay - mean) ** 2 * power)) * 1000
    return float(spread), np.nan
