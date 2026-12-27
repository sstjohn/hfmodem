# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the operator reads of each Aether HF transmission."""
import pytest

from hfmodem.kite import draft, link, transmit, words
from hfmodem.kite.receiver import Frame


@pytest.mark.parametrize('kind, air, said', [
    (draft.TONE_KINDS[1], None, '400 Hz 16 tones 3/7'), (draft.TONE_KINDS[5], None, '1600 Hz 16 tones 1/2'),
    (draft.TONE_KINDS[7], None, '400 Hz 4 tones 5/11'), (draft.WIDE.modes[0], draft.WIDE, '2300 Hz 2-point 1/5'),
    (draft.WIDE.modes[13], draft.WIDE, '2300 Hz 64-point 5/6'), (draft.NARROW.modes[3], draft.NARROW, '500 Hz QPSK 1/2')])
def test_waveforms(kind, air, said):
    assert words.waveform(kind, air) == said


def turn(kind, count, **fields):
    mode = draft.WIDE.modes[4]
    head = transmit.Frame(draft.WIDE.control, link.control_frame(kind, 5, count=count, **fields), 0, draft.WIDE)
    data = [transmit.Frame(mode, link.data_frame('DATA', mode.payload, b'x' * 100, seq=n, session=5), 0, draft.WIDE)
            for n in range(count)]
    return [head, *data]


def received(frames):
    return [(link.read(frame), Frame(frame.kind.name, frame.payload, 0, transmit.samples(frame.kind, frame.air), 0., 12.,
                                     air=2300, control=frame.control)) for frame in frames]


def test_a_turn_of_ours():
    assert words.sent(turn('HEADER', 2)).startswith('data, 2300 Hz QPSK 1/2, 2 parts, ')
    assert words.sent(turn('HEADER', 0, n=3)).endswith(' s: asks for 3 parts')
    assert words.sent(turn('HEADER', 0, flag=True)).endswith(' s: nothing to send')
    assert words.sent(turn('DISC', 0)).startswith('disconnect, 2300 Hz ')


@pytest.mark.parametrize('ours, missed, says', [
    (3, 0, 'all of our 3 parts arrived'), (3, 1, '2 of our 3 parts arrived'), (3, 3, 'none of our 3 parts arrived'),
    (1, 1, 'our part did not arrive'), (3, 7, '')])
def test_a_turn_of_the_peers(ours, missed, says):
    line = words.heard(received(turn('ANSWER', 2, snr_db=9, missed=missed))[:2], 100, ours)
    assert line.startswith('data, 2300 Hz QPSK 1/2, 2 parts, ')
    assert ', 12 dB SNR, 1 of 2 parts read, 100 bytes: hears us at 9 dB SNR' in line
    assert line.endswith(says or 'hears us at 9 dB SNR')
