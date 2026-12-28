# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One operator-facing line for each Ion HF burst."""
from math import isfinite

from . import link, transmit

_TINY = {
    2: 'accepts the call',
    3: 'ACK poll',
    4: 'gives the turn',
    5: 'idle',
    6: 'disconnect',
    7: 'confirms the close',
}


def _seconds(burst):
    try:
        return transmit.seconds(burst)
    except NotImplementedError:
        return 0.


def _what(user, frames, control=None):
    if user.tiny is not None:
        if user.tiny in link.ACK_REPORTS:
            return 'ACK'
        return _TINY.get(user.tiny, f'tiny {user.tiny}')
    if control is not None:
        return 'full ACK'
    read = []
    for raw in frames:
        if raw is not None:
            try:
                read.append(link.read(raw))
            except ValueError:
                pass
    if any(frame.kind == link.REQUEST for frame in read):
        try:
            _, called, _ = link.read_call(next(frame for frame in read if frame.kind == link.REQUEST))
            return f'call {called}'
        except ValueError:
            return 'call'
    if any(frame.kind == link.FULL_ACK for frame in read):
        return 'full ACK'
    return 'data'


def sent(burst):
    user = link.read_user(burst.user)
    what = _what(user, burst.frames, burst.control)
    count = len(burst.frames) + bool(burst.control)
    parts = f', {count} frame{"s" if count != 1 else ""}' if count else ''
    return f'{what}, level {burst.level}{parts}, {_seconds(burst):.1f} s'


def heard(report, size=0, ours=0):
    user = link.read_user(report.user)
    what = _what(user, report.frames)
    got = sum(frame is not None for frame in report.frames)
    expected = len(report.frames)
    line = f'{what}, level {report.level}'
    if isfinite(report.snr_db):
        line += f', {report.snr_db:.0f} dB SNR'
    if expected:
        line += f', {got} of {expected} frame{"s" if expected != 1 else ""} read'
    if size:
        line += f', {size} byte{"s" if size != 1 else ""}'
    if ours and user.tiny in link.ACK_REPORTS:
        ack = link.read_tiny_ack(user.tiny, report.extra)
        arrived = ours if ack.bitmap == 0x3f else min(ours, ack.bitmap.bit_count())
        line += f': {arrived} of our {ours} frames arrived'
    return line


def ended(why, call, ours):
    if why == 'disconnected':
        return 'closed by us' if ours else f'closed by {call}'
    if why.startswith('disconnected'):
        return f'{call} did not confirm the close'
    return f'lost: {why}'
