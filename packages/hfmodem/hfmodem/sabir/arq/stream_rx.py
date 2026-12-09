# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Sync acquisition and length-delimited receive on a real PCM stream."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import count

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.signal import fftconvolve, find_peaks

from hfmodem.sabir.floor.mfsk import BASE_HZ, COSTAS, DMAX, FINE, HOP, SYM, FloorModem, _plan
from hfmodem.sabir.phy.modem import FS, GUARD_HEAD, GUARD_TAIL, analytic
from hfmodem.sabir.phy.preamble import SEG_LEN

from . import wire
from .fastctl import FastControl
from .modem import HEADER_SAMPLES
from .profiles import BY_ID

_SCAN = 4096
_PEAK_PAD = 1024
_SEARCH = 1024
_HISTORY_PAD = GUARD_HEAD + _SEARCH + HOP
_LOOKAHEAD = 2 * SEG_LEN + 2 * _PEAK_PAD
_FLOOR_BODY_END_SLOP = 32
_FLOOR_SCHEDULE_SCORE = 0.72
_FLOOR_BINS = round(BASE_HZ * SYM * FINE / FS) + np.arange(-DMAX, 6 * FINE + DMAX + 1)
_CFO_BINS = np.arange(2 * DMAX + 1)
_COSTAS_OFFSETS = np.arange(len(COSTAS))[:, None, None] * (SYM // HOP)
_COSTAS_BINS = np.asarray(COSTAS)[:, None, None] * FINE + _CFO_BINS[None, :, None]
_DATA_BINS = np.arange(7)[:, None, None] * FINE + _CFO_BINS[None, :, None]
_TONE_ROWS = np.arange(7)[:, None] * FINE + _CFO_BINS


def _floor_power(pcm):
    windows = np.lib.stride_tricks.sliding_window_view(pcm, SYM)[::HOP]
    return np.abs(rfft(windows, SYM * FINE, axis=1)[:, _FLOOR_BINS].T) ** 2


def _floor_peaks(power):
    pos = np.arange(power.shape[1] - int(_COSTAS_OFFSETS[-1, 0, 0]))[None, None, :]
    best = power[_DATA_BINS[..., 0]].max(axis=0)
    expected = power[_COSTAS_BINS, _COSTAS_OFFSETS + pos]
    times = (_COSTAS_OFFSETS + pos)[:, 0, :]
    strongest = best[:, times].transpose(1, 0, 2)
    relative = expected / np.maximum(strongest, 1e-30)
    background = np.median(power, axis=0)[times]
    contrast = np.median(expected / np.maximum(background[:, None, :], 1e-30), axis=0)
    score = np.where(contrast >= 4.5, relative.mean(axis=0), 0).max(axis=0)
    peaks, _ = find_peaks(np.r_[0, score, 0], height=0.72, distance=SYM // HOP)
    return (peaks - 1) * HOP


def _fast_peaks(pcm, detector):
    lengths = np.r_[0, np.cumsum(pcm.astype(np.float64) ** 2)]
    rms = np.sqrt(np.maximum(lengths[SEG_LEN:] - lengths[:-SEG_LEN], max(lengths[-1] * 1e-12, 1e-300)))

    def match(ref):
        corr = fftconvolve(pcm, np.conj(ref[::-1]), mode="valid")
        return np.abs(corr) / (rms * np.linalg.norm(ref))

    a = match(detector.ref_a)
    b = match(detector.ref_b)
    radius = 2 * detector.max_shift
    near_b = maximum_filter1d(b, 2 * radius + 1)[SEG_LEN:]
    score = np.minimum(a[:near_b.size], near_b)
    peaks, _ = find_peaks(score, height=max(0.075, 3.5 * np.median(score)),
                          prominence=0.035, distance=_PEAK_PAD)
    return peaks


class _History:
    def __init__(self, shape=(2 * _LOOKAHEAD,), compact_at=HEADER_SAMPLES):
        self._data = np.empty(shape, dtype=np.float32)
        self._compact_at = compact_at
        self.reset(0)

    def reset(self, at):
        self.begin = self.end = at
        self._offset = 0

    @property
    def capacity(self):
        return len(self._data)

    def append(self, data):
        kept = self.end - self.begin
        size = kept + len(data)
        if self._offset + size > self.capacity:
            if size > self.capacity:
                buf = np.empty((max(2 * self.capacity, size), *self._data.shape[1:]), dtype=np.float32)
                buf[:kept] = self.get(self.begin, self.end)
                self._data = buf
            else:
                self._data[:kept] = self.get(self.begin, self.end)
            self._offset = 0
        self._data[self._offset + kept:self._offset + size] = data
        self.end += len(data)

    def get(self, begin, end):
        assert self.begin <= begin <= end <= self.end
        return self._data[self._offset + begin - self.begin:self._offset + end - self.begin]

    def discard(self, before):
        self._offset += before - self.begin
        self.begin = before
        kept = self.end - before
        if self._compact_at and self.capacity > 2 * self._compact_at and kept <= self._compact_at:
            buf = np.empty(max(2 * _LOOKAHEAD, 2 * kept), dtype=np.float32)
            buf[:kept] = self.get(before, self.end)
            self._data = buf
            self._offset = 0


class _FloorEvidence:
    def __init__(self, history):
        self._history = history
        self._power = _History((128, _FLOOR_BINS.size), compact_at=None)

    def get(self, lo, end):
        start, stop = lo // HOP, (end - SYM) // HOP + 1
        power = self._power
        if start < power.begin or start > power.end:
            power.reset(start)
        if power.end < stop:
            power.append(_floor_power(self._history.get(power.end * HOP, end)).T)
        return power.get(start, stop).T

    def discard(self, before):
        self._power.discard(max(self._power.begin, min(-(-before // HOP), self._power.end)))


@dataclass(frozen=True, slots=True)
class _HeaderFormat:
    width: int
    n_bytes: int
    fast: FastControl | None = None
    markers: tuple[int, ...] = ()
    floor: FloorModem | None = None
    narrow: str | None = None


def _floor_format(floor, n_bytes, narrow=None):
    n_data = 8 * n_bytes * floor.gear.repeat
    return _HeaderFormat(round(floor.duration_s(n_bytes) * FS), n_bytes,
                         markers=tuple(int(at) * SYM for at in _plan(n_data, floor.seg)[0][::len(COSTAS)]),
                         floor=floor, narrow=narrow)


@dataclass(frozen=True, slots=True)
class _Trial:
    start: int
    header: _HeaderFormat
    late: bool = False


@dataclass(slots=True)
class _Frame:
    blocks: list
    body_at: int
    end: int
    fast: bool
    peer_lease: bool


class StreamReceiver:
    def __init__(self, modem):
        self._modem = modem
        self._history = _History()
        self._floor_evidence = _FloorEvidence(self._history)
        self._next_start = 0
        self._skip_before = 0
        self._last_peak = {False: -_PEAK_PAD, True: -_PEAK_PAD}
        self._tries = []
        self._sequence = count()
        self._frame = None
        self._fast_formats = tuple(
            _HeaderFormat(fast.n_samples(blocks), fast.block_bytes * blocks, fast)
            for fast, blocks in ((modem.short_fast, 1), (modem.fast, 1), (modem.fast, 2))
        )
        self._floor_formats = tuple(
            [_floor_format(modem.floor, width) for width in (wire.CONNECTIONLESS_BYTES, wire.BLOCK_BYTES)]
            + [_floor_format(fm, wire.NARROW_BYTES, gear) for gear, fm in modem.narrow.items()]
        )
        self._floor_lookback = max(f.markers[-1] for f in self._floor_formats)
        self._floor_starts = {fmt: set() for fmt in self._floor_formats}

    @property
    def pending(self):
        return self._frame is not None

    @property
    def lease_until(self):
        return self._frame.end if self._frame and self._frame.peer_lease else 0

    @property
    def buffer_capacity(self):
        return self._history.capacity

    def append(self, pcm):
        self._history.append(pcm)

    def step(self, now):
        if self._frame:
            if now >= self._frame.end:
                self._deliver(now)
            else:
                return

        scan = self._next_start + _SCAN
        if scan + _LOOKAHEAD > now and (not self._tries or self._tries[0][0] > now):
            return
        while scan + _LOOKAHEAD <= now:
            self._scan(scan, scan + _LOOKAHEAD)
            scan += _SCAN
        self._decode_ready(now)
        self._trim()

    def finish(self, now):
        while self._frame or self._next_start < now:
            if self._frame:
                frame = self._frame
                if frame.end == frame.body_at:
                    slop = GUARD_TAIL
                else:
                    slop = 0 if frame.fast else _FLOOR_BODY_END_SLOP
                if frame.end > now + slop:
                    break
                self._deliver(now)
            else:
                self._scan(now, now)
                self._decode_ready(now, eof=True)
        self._frame = None
        self._tries.clear()
        self._history.discard(now)
        self._floor_evidence.discard(now)

    def _decode_ready(self, now, *, eof=False):
        while self._tries and (eof or self._tries[0][0] <= now) and not self._frame:
            _, _, trial = heappop(self._tries)
            if not eof or trial.start + trial.header.width - GUARD_TAIL - HOP <= now:
                self._decode(now, trial, eof=eof)

    def _trim(self):
        keep = max(self._next_start - _HISTORY_PAD - self._floor_lookback,
                   self._skip_before - _HISTORY_PAD - _SCAN)
        keep = min(keep, self._next_start - _PEAK_PAD)
        if self._tries:
            keep = min(keep, min(trial.start for _, _, trial in self._tries) - _SEARCH - HOP)
        if self._frame:
            keep = min(keep, self._frame.body_at)
        self._history.discard(max(self._history.begin, keep))
        self._floor_evidence.discard(self._history.begin)

    def _scan(self, right, end):
        left = self._next_start
        lo = max(0, left - _PEAK_PAD)
        pcm = self._history.get(lo, end)
        self._next_start = right
        if not pcm.any():
            return
        detector = self._modem.fast.phy.detector
        fast_peaks = _fast_peaks(pcm, detector) if pcm.size >= 2 * SEG_LEN + 2 else ()
        floor_peaks = (_floor_peaks(self._floor_evidence.get(lo, end))
                       if pcm.size >= len(COSTAS) * SYM + HOP else ())
        for fast, peaks in ((True, fast_peaks), (False, floor_peaks)):
            for peak in peaks:
                p = int(peak) + lo
                start = int(p) - GUARD_HEAD
                if (left <= p < right and start >= self._skip_before - _SEARCH
                        and p >= self._last_peak[fast] + _PEAK_PAD):
                    self._last_peak[fast] = p
                    if fast:
                        for fmt in self._fast_formats:
                            self._queue(_Trial(start, fmt))
                    else:
                        self._floor_trials(start)

    def _floor_trials(self, marker):
        oldest = marker - self._floor_lookback - _SEARCH
        connected = self._modem.fsm.state == "CONNECTED"
        for fmt in self._floor_formats:
            if fmt.narrow and not connected:
                continue
            seen = self._floor_starts[fmt]
            seen.intersection_update(start for start in seen if start >= oldest)
            for offset in fmt.markers:
                start = marker - offset
                if start < self._skip_before - _SEARCH or any(
                        abs(start - other) <= 2 * HOP for other in seen):
                    continue
                seen.add(start)
                self._queue(_Trial(start, fmt))

    def _floor_score(self, lo, now, estimate, fmt):
        duration = fmt.width - GUARD_HEAD - GUARD_TAIL
        first = max(lo, (estimate + GUARD_HEAD - _SEARCH) // HOP * HOP)
        last = min(estimate + GUARD_HEAD + _SEARCH, now - duration)
        starts = np.arange(first, last + 1, HOP)
        if not starts.size:
            return 0.0
        positions = ((starts - first + np.asarray(fmt.markers)[:, None, None]) // HOP
                     + _COSTAS_OFFSETS[:, 0, 0][None, :, None])
        power = self._floor_evidence.get(first, int(starts[-1]) + duration)
        expected = power[_COSTAS_BINS, positions[:, :, None, :]]
        strength = power[_TONE_ROWS[:, None, :, None], positions[:, None, :, None, :]].max(axis=1)
        totals = strength.sum(axis=(0, 1))
        return np.max(expected.sum(axis=(0, 1)) / np.maximum(totals, 1e-30))

    def _queue(self, trial):
        slack = _SEARCH if trial.late else -GUARD_TAIL // 2
        reach = trial.start + trial.header.width + slack
        heappush(self._tries, (reach, next(self._sequence), trial))

    def _decode(self, now, trial, *, eof=False):
        estimate, fmt = trial.start, trial.header
        lo = max(0, (estimate - _SEARCH) // HOP * HOP)
        end = now
        if not fmt.fast:
            end = min(now, estimate + fmt.width + (_SEARCH if trial.late else 0))
            if self._floor_score(lo, end, estimate, fmt) < _FLOOR_SCHEDULE_SCORE:
                if not eof and not trial.late:
                    self._queue(_Trial(estimate, fmt, late=True))
                return
        samples = analytic(self._history.get(lo, end))
        if fmt.fast:
            width = fmt.fast.block_bytes
            raw, at = fmt.fast.receive(samples, fmt.n_bytes // width, dd=self._modem.dd)
            blocks = [] if raw is None else [
                wire.Control.unpack(raw[i:i + width]) for i in range(0, len(raw), width)
            ]
        elif fmt.narrow:
            raw, stats = fmt.floor.receive(samples, fmt.n_bytes, self._modem._narrow_check(fmt.narrow))
            at = max(0, int(stats["start"]) - GUARD_HEAD) if raw is not None else 0
            blocks = [] if raw is None else [self._modem._narrow_control(raw, fmt.narrow)]
        else:
            raw, stats = fmt.floor.receive(samples, fmt.n_bytes)
            at = max(0, int(stats["start"]) - GUARD_HEAD) if raw is not None else 0
            blocks = [] if raw is None else [self._modem._unpack(raw)]
        start = lo + at
        if not blocks or None in blocks or abs(start - estimate) > _SEARCH:
            if not eof and not trial.late:
                self._queue(_Trial(estimate, fmt, late=True))
            return
        if start < self._skip_before - GUARD_TAIL:
            return
        body_at = start + fmt.width
        ctrl = blocks[-1]
        try:
            extra = self._remaining(ctrl)
        except ValueError:
            return
        end = body_at + extra
        fsm = self._modem.fsm
        if ctrl.type == wire.DATA:
            lease = fsm.on_data_header(ctrl, extra / FS)
        else:
            lease = (ctrl.type == wire.CONNECT_ACK
                     and fsm.state == "CONNECTING" and ctrl.session == fsm.session
                     and ctrl.call == fsm.peer and ctrl.destination == fsm.cfg.callsign)
        self._frame = _Frame(blocks, body_at, end, fmt.fast is not None, lease)
        if now >= end:
            self._deliver(now)

    def _remaining(self, ctrl):
        if ctrl.type in (wire.CONNECT, wire.CONNECT_ACK):
            return ctrl.n_ext * HEADER_SAMPLES
        if ctrl.type == wire.DATA:
            profile = BY_ID.get(ctrl.gear & wire.GEAR_MASK)
            shape = self._modem._data_shape(ctrl)
        elif ctrl.type == wire.DATAGRAM:
            profile, _ = self._modem._datagram_profile(ctrl)
            shape = ctrl.n_symbols, ctrl.n_cw, (0,) * 8
        else:
            return 0
        if profile is None or profile.bandwidth > self._modem.fsm.cfg.bandwidth_hz:
            raise ValueError("unsupported receive profile")
        return round(self._modem.body_duration(profile, *shape) * FS)

    def _deliver(self, now):
        frame = self._frame
        self._frame = None
        self._skip_before = frame.end
        self._next_start = max(self._next_start, (frame.end - _PEAK_PAD) // _SCAN * _SCAN)
        self._tries = [item for item in self._tries if item[2].start >= frame.end - _SEARCH]
        heapify(self._tries)
        self._dispatch(frame, min(now, frame.end))
        self._trim()

    def _dispatch(self, frame, end):
        body = self._history.get(min(frame.body_at, end), end)
        ctrl = frame.blocks[-1]
        if ctrl.type in (wire.CONNECT, wire.CONNECT_ACK):
            for i in range(ctrl.n_ext):
                part = analytic(body[i * HEADER_SAMPLES:(i + 1) * HEADER_SAMPLES])
                extension, _ = self._modem._floor_block(part, 0)
                if extension is not None and extension.type == wire.CAPS:
                    frame.blocks.append(extension)
            body = body[:0]
        self._modem._received(frame.blocks, analytic(body) if body.size else body, frame.fast)
