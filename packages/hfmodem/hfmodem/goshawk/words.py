# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One line for the operator about each Data2G burst."""
from hfmodem.core.spelling import count, signal

from .modes import MODES
from .transfer import pace

#: What a burst that manages the link says, by its extension and first byte.
MESSAGES = {2: 'accepts the call', 3: 'refuses the call', 4: 'disconnect', 5: 'confirms the close'}


def speed(mode):
    return signal(mode.q, mode.k/(mode.n if mode.frames else 960), tones=not mode.frames)


def waveform(header):
    m = header.mode
    return f'{min(m.band, 2300) if m.frames else m.width} Hz {speed(m)}'


def seconds(header):
    return f'{header.samples/8000:.1f} s'


def management(ext):
    if 10 in ext:
        return MESSAGES.get(ext[10][0], 'control')
    return 'station ID' if 16 in ext else 'CQ'


def sent(burst):
    how, air = waveform(burst.header), seconds(burst.header)
    if burst.call:
        return f'call {burst.call}, {how}, {air}'
    first = burst.blocks[0].payload
    kind, controls, again = first[0] >> 6, (first[0] >> 4 & 3)+1, first[2] & 63
    if kind == 1:
        body = b''.join(b.payload for b in burst.blocks)
        return f'{management({body[4]: body[6:]})}, {how}, {air}'
    if kind == 2:
        return f'poll, {how}, {air}: asks what arrived'
    parts = len(burst.blocks)-controls*(2 if burst.mode.frames and kind == 3 else 1)
    if not parts:
        return f'answer, {how}, {air}'
    said = f'data, {how}, {count(parts, "part")}, {air}'
    return said + (f', {again} sent again' if again else '')


def unread(rx):
    return f'{waveform(rx.header)}, {seconds(rx.header)}, {rx.snr:.0f} dB SNR: not read'


def heard(rx, ctl, first, link=None, data=b''):
    """A burst that was read; with `link`, after the link has taken it in."""
    how, air = waveform(rx.header), f'{seconds(rx.header)}, {rx.snr:.0f} dB SNR'
    if ctl.kind == 1:
        return f'{management(ctl.ext)}, {how}, {air}'
    parts = len(rx.soft)-first
    if parts:
        said = f'data, {how}, {count(parts, "part")}, {air}'
        if link.unread:
            said += f', {parts-link.unread} of {parts} parts read'
    else:
        said = f'{"data" if 18 in ctl.ext else "poll" if ctl.kind == 2 else "answer"}, {how}, {air}'
    if data:
        said += f', {count(len(data), "byte")}'
    says = []
    if link.arrived:
        got, of = link.arrived
        says.append(f'{"none" if not got else "all" if got == of else got} of our {of} parts arrived' if of > 1 else
                    'our part arrived' if got else 'our part did not arrive')
    if wanted := MODES.get(link.asked):
        says.append(f'asks for {speed(wanted)}')
        if link.ceiling is not None and pace(link.asked) > pace(link.ceiling):
            says.append(f'we send {speed(MODES[link.ceiling])} until data arrives')
    return said + (': ' + ', '.join(says) if says else '')
