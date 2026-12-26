# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compare an FTDX10 receive recording with the samples sent to its codec."""
from contextlib import ExitStack
import json
import math
from pathlib import Path
from statistics import median
from time import monotonic
import wave

import numpy as np

from .levels import drive_for_target
from .rates import CARD_RATE_HZ

MONITOR_GAIN_DB = 17.8
BUDGET_S = 3.
_MIN = CARD_RATE_HZ // 10
_BLOCK = CARD_RATE_HZ // 2


def _level(x, y):
    """Measure only the monitor component correlated with our own signal."""
    from scipy.signal import correlate
    if len(x) < _MIN or len(y) < len(x):
        return None
    power = x @ x
    match = np.abs(correlate(y, x, mode='valid', method='fft'))
    at = int(match.argmax())
    part = y[at:at + len(x)]
    if not match[at] > .75 * math.sqrt(power * (part @ part)):
        return None
    peak = match[at] * np.max(np.abs(x)) / power
    return 20 * math.log10(peak) - MONITOR_GAIN_DB


def _window(at, block, heard):
    active = np.flatnonzero(np.abs(block) > 1e-4)
    if not len(active):
        return
    left, right = int(active[0]), int(active[-1]) + 1
    if right - left < _MIN:
        return
    # Leave room for the codec delay even at the end of a recording.
    size = min(right - left, max(_MIN, len(heard) - left - _MIN))
    x = block[left:left + size]
    yield at + left, at + right, _level(x, heard[left:left + size + _BLOCK]), np.max(np.abs(x))


def _summary(windows, target, volume_db, drive, setting):
    """Give each transmission equal weight, regardless of its duration."""
    bursts, previous, peak = [], None, 0.
    for first, end, level, sent in windows:
        if previous is None or first - previous >= _MIN or first < previous:
            bursts.append([])
        previous = end
        peak = max(peak, sent)
        bursts[-1].append(level)

    typical = []
    for burst in bursts:
        matched = [level for level in burst if level is not None]
        if len(matched) * 2 > len(burst):
            typical.append(median(matched))
    if sum(level > target + .5 for level in typical) * 2 <= len(bursts):
        return None
    measured = median(typical)
    suggested = drive_for_target(target, volume_db)
    if (peak if drive is None else drive) < suggested * 10 ** (.5 / 20):
        return 'The radio receives more than the calibration predicts. Run rig drive to measure it again.'
    return (f'Typical recorded peak {measured:.1f} dBFS exceeds the ALC target of {target:.1f} dBFS. '
            f'Use {setting} = {suggested:.4g}.')


def advice(sent, heard, target, volume_db):
    if volume_db is None:
        return None
    sent, heard = np.asarray(sent, dtype=float), np.asarray(heard, dtype=float)
    windows = (window for at in range(0, len(sent), _BLOCK)
               for window in _window(at, sent[at:at + _BLOCK], heard[at:at + 2 * _BLOCK]))
    return _summary(windows, target, volume_db, None, 'tx_drive')


def aligned(root, rows, stack, deadline):
    """Open paired mono streams at their common absolute sample bounds."""
    from hfhost.recordings import intervals
    from . import wav

    streams = {}
    def stream(path):
        if monotonic() >= deadline:
            raise TimeoutError
        if path not in streams:
            if not path.resolve().is_relative_to(root):
                raise ValueError('Recording segment outside the session')
            source = stack.enter_context(wav.opened_source(path, deadline=deadline))
            streams[path] = stack.enter_context(wave.open(source, 'rb'))
        return streams[path]

    for row in rows:
        lanes = row.get('lanes', {})
        if not all(lanes.get(name, {}).get('source') for name in ('rx', 'submitted-tx')):
            continue
        tx, rx = (root / lanes[name]['source'] for name in ('submitted-tx', 'rx'))
        if not all(path.resolve().is_relative_to(root) for path in (tx, rx)):
            continue
        clock = lanes['rx'].get('clock')
        left = row.get('positions', {}).get(clock, 0)
        right = row.get('end_positions', {}).get(clock)
        receive = intervals(rx, start=left, stop=right)
        for (first, end), path in intervals(tx, start=left, stop=right):
            for (lo, hi), other in receive:
                start, stop = max(first, lo, left), min(end, hi, right if right is not None else hi)
                if start >= stop:
                    continue
                sent, heard = stream(path), stream(other)
                if not all(s.getparams()[:3] == (1, 2, CARD_RATE_HZ) for s in (sent, heard)):
                    continue
                yield sent, heard, first, lo, hi, start, stop


def _measurements(root, index, stack, deadline):
    rows = [dict(lanes=row.get('lanes', {})) for row in (index, *index.get('contacts', {}).values())]
    for sent, heard, first, lo, hi, start, stop in aligned(root, rows, stack, deadline):
        sent.setpos(start - first)
        for at in range(start, stop, _BLOCK):
            if monotonic() >= deadline:
                raise TimeoutError
            block = np.frombuffer(sent.readframes(min(stop - at, _BLOCK)), '<i2')
            if not np.any(block):
                continue
            heard.setpos(at - lo)
            monitor = np.frombuffer(heard.readframes(min(hi - at, 2 * _BLOCK)), '<i2')
            yield from _window(at, block / 32768., monitor / 32768.)


def recorded(directory, target, volume_db, *, drive=None, setting='tx_drive', deadline=None):
    """Analyse paired lanes within one budget for decoding and correlation."""
    if volume_db is None:
        return None
    if deadline is None:
        deadline = monotonic() + BUDGET_S
    root = Path(directory).resolve()
    index = json.loads((root / 'recording.json').read_text(encoding='utf-8'))
    try:
        with ExitStack() as stack:
            windows = _measurements(root, index, stack, deadline)
            line = _summary(windows, target, volume_db, drive, setting)
    except TimeoutError:
        return None
    return line if monotonic() < deadline else None
