# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the pages of a Data2G or Mercury link say alike: signals, places in a stream, and whose audio it was."""
import hashlib
from fractions import Fraction
from functools import partial

import burst_view
import tx_timing
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import from_card
from vara_packets import packet_bytes

RATE = 8000
PAUSE = .6
POINTS = {2: 'QPSK', 4: '16-point', 6: '64-point', 8: '256-point'}


def counted(count, name):
    return f'{count} {name}' + ('' if count == 1 else 's')


def code_rate(k, n):
    rate = Fraction(k, n)
    return str(rate) if rate.denominator <= 12 else f'{float(rate):.2f}'


def runs(blocks):
    """Join the blocks that follow each other in the stream."""
    out = []
    for at, raw in sorted(blocks):
        if out and out[-1][0] + len(out[-1][1]) == at:
            out[-1] = out[-1][0], out[-1][1] + raw
        elif raw:
            out.append((at, raw))
    return out


def confirmed(received, total, peer):
    return (f'has all {received} bytes from {peer}' if received == total and received else
            f'has {received} of {total} bytes from {peer}' if received else f'has nothing from {peer} yet')


def carried(stream, found):
    """The place of these bytes in the sender's stream, and what they are."""
    said = [burst_view._span(at, at + len(raw), len(stream)) for at, raw in found]
    if len(found) == 1:
        (at, raw), = found
        said.append(burst_view._share(burst_view.messages(stream), at, at + len(raw)) or burst_view.said(raw))
    return said


def data_fields(found, name):
    return dict(frame_type='data',
                packet_sha256=hashlib.sha256(b''.join(at.to_bytes(4, 'little') + raw for at, raw in found)).hexdigest(),
                payloads=[packet_bytes(raw, name, position=at) for at, raw in found])


def heard_audio(audio, submitted):
    """The recording at the modem's rate with this station's transmissions as submitted, and when those were."""
    audio = audio.copy()
    keyed = []
    for at, samples in submitted:
        end = at + len(samples)
        audio[at:end] = samples
        # A pause within one transmission can split its audio.
        if keyed and at - keyed[-1][1] < PAUSE * CARD_RATE_HZ:
            keyed[-1][1] = end
        else:
            keyed.append([at, end])
    return from_card(audio, RATE) / 32768, [(a / CARD_RATE_HZ, b / CARD_RATE_HZ) for a, b in keyed]


def ours(event, name):
    """Mark an event that was read from the audio this station submitted."""
    event.update(direction='tx', tx_confirmed=True, acquisition=dict(lane='submitted-tx'),
                 origin=f'{name} audio receiver, submitted transmit audio',
                 attribution='decoded from submitted transmit audio', snr_db=None, offset_hz=None)


def _intervals(protocol, text, recording, kind, duration):
    events = tx_timing.intervals(text, recording, kind, duration, protocol)
    return events, 'Local bursts are read from the audio this station submitted for transmission.'


def intervals(protocol):
    return partial(_intervals, protocol)
