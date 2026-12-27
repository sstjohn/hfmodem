# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One line for the operator about each Aether HF transmission."""
from fractions import Fraction

from hfmodem.core.spelling import count, signal

from . import draft, link, transmit

_TONES = {kind.name: kind for kind in draft.TONE_KINDS}
_SAYS = {'ACCEPT': 'accepts the call', 'DISC': 'disconnect', 'DISC_ACK': 'confirms the close', 'BEACON': 'beacon',
         'ANSWER': 'answer', 'HEADER': 'poll'}


def waveform(kind, air):
    tones = air is None
    hz = kind.tones * 25 * kind.split if tones else air.width
    # A mode's name has its code rate, which its padded payload only comes near.
    rate = kind.payload * 8 / kind.coded if tones or kind is air.control else Fraction(kind.name.partition('-')[2])
    return f'{hz} Hz {signal(kind.bits, rate, tones=tones)}'


def _received(frame):
    """A received frame's kind and air, as a frame to send has them."""
    if frame.kind in _TONES:
        return _TONES[frame.kind], None
    air = draft.AIRS[frame.air]
    return next(kind for kind in (air.control, *air.modes) if kind.name == frame.kind and kind.payload), air


def _head(said, hows, seconds, extra=''):
    """What a transmission is, by its frames: the data's waveform when it has data."""
    data = [how for one, how in zip(said, hows) if one.kind in ('DATA', 'MEASURE')]
    if data:
        parts = max(len(data), next((one.fields['count'] for one in said if one.kind in ('HEADER', 'ANSWER')), 0))
        what, how = 'data', f'{waveform(*data[0])}, {count(parts, "part")}'
    else:
        parts = 0
        what = f'call {said[0].fields["called"]}' if said[0].kind == 'CONNECT_REQ' else _SAYS[said[0].kind]
        how = ' and '.join(dict.fromkeys(waveform(*one) for one in hows))
    line = f'{what}, {how}, {seconds:.1f} s{extra}'
    if len(data) < parts:
        line += f', {len(data)} of {parts} parts read'
    return line


def _asks(said):
    head = next((one for one in said if one.kind == 'HEADER'), None)
    if head is None or any(one.kind == 'DATA' for one in said):
        return []
    n = head.fields['n']
    return ['nothing to send'] if head.fields['flag'] else [f'asks for {count(n, "part")}'] if n else []


def parts(frames):
    """The data frames of a transmission of ours."""
    return sum(link.read(frame).kind == 'DATA' for frame in frames)


def sent(frames):
    said = [link.read(frame) for frame in frames]
    line = _head(said, [(frame.kind, frame.air) for frame in frames], transmit.seconds(frames))
    return line + ''.join(f': {what}' for what in _asks(said))


def heard(read, size, ours):
    """The peer's frames of one turn, the bytes they delivered, and how many parts we had sent it."""
    said, frames = zip(*read)
    seconds = sum(frame.length for frame in frames) / draft.RATE
    snr = sum(frame.snr_db for frame in frames) / len(frames)
    line = _head(said, [_received(frame) for frame in frames], seconds, f', {snr:.0f} dB SNR')
    if size:
        line += f', {count(size, "byte")}'
    says = _asks(said)
    if (head := next((one for one in said if one.kind in ('HEADER', 'ANSWER')), None)) is not None:
        if head.fields['snr_db'] is not None:
            says.append(f'hears us at {head.fields["snr_db"]} dB SNR')
        # 7 says that our header was not read, so how many there were is unknown to it.
        if ours and (missed := head.fields['missed']) < 7:
            got = max(0, ours - missed)
            says.append(('our part arrived' if got else 'our part did not arrive') if ours == 1 else
                        f'{"all" if got == ours else got or "none"} of our {ours} parts arrived')
    return line + (': ' + ', '.join(says) if says else '')


def ended(why, call, ours):
    if why in ('disconnected', 'aborted'):
        return 'closed by us' if ours else f'closed by {call}'
    if why.startswith('disconnected'):
        return f'{call} did not confirm the close'
    return f'lost: {why}'
