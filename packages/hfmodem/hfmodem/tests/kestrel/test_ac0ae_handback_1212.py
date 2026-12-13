# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 chat call to AC0AE of 2026-12-12, 16:24Z on 20 m.

Twice we answered AC0AE's DATA over with frame 1, and twice it handed the empty
turn back with its f20 idle. The second, under an over that came in at -17 dB,
lost its first preamble pair to a fade; unread, the turn stayed AC0AE's while
our queued text waited behind its turn-requests until it closed the link.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.vara import vara_arq as A, vara_mfsk as MK

HERE = Path(__file__).with_name('fixtures') / 'ac0ae-handback-1212'


def clip_audio(name):
    """The receive audio from our unkey behind the answered over."""
    rate, x = wavfile.read(require_input(HERE / f'{name}.wav'))
    assert rate == MK.FS and x.dtype == np.int16
    return x.astype(float) / 32768


class Clock:
    t = 1000.

    @classmethod
    def monotonic(cls):
        return cls.t


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    Clock.t = 1000.
    monkeypatch.setattr(A, 'time', Clock)


class IO(A.VaraIO):
    def __init__(self):
        self.sent, self.logs = [], []

    def tx(self, samples):
        self.sent.append(np.asarray(samples, float))

    def log(self, msg):
        self.logs.append(msg)


def answered(x):
    """Our caller as it stood on the Air behind its frame-1 answer to AC0AE's
    over, fed the audio from our unkey in live-sized blocks."""
    io = IO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True,
                                compression='TEXT', chat=True)
    hs.role, hs.called, hs.caller = 'initiator', 'AC0AE', 'W9SSJ'
    hs.state, hs.step = A.VaraState.CONNECTED, A._I_CONNECTED
    hs.turn = A._TURN_PEER
    hs._over_answer = ('control', 1)
    hs._hand_back_due = True
    for at in range(0, len(x), 1024):
        Clock.t += 1024 / MK.FS
        hs.on_rx_stream(x[at:at + 1024])
        if hs.turn == A._TURN_OURS:
            return hs, io, at + 1024
    return hs, io, None


@pytest.mark.parametrize('clip', ['handback-over-1', 'handback-over-2'])
def test_the_empty_hand_back_is_held(clip):
    """Held within a block of the hand-back's last symbol, as measured off
    the clip."""
    end = json.loads(require_input(HERE / 'provenance.json').read_text())[clip]['handback_ends_at_sample']
    hs, io, at = answered(clip_audio(clip))
    assert at is not None, io.logs
    assert 0 <= at - end <= A._GRANT_FRESH_S * MK.FS, f"held {(at - end) / MK.FS:+.3f} s from its end"
    assert any("handed back an empty turn" in m for m in io.logs), io.logs


def test_its_frame_0_behind_the_missed_hand_back_is_not_one():
    """AC0AE's next burst, 1.65 s on, is its frame-0 control burst: same
    preamble, another payload."""
    x = clip_audio('handback-over-2')[int(1.3 * MK.FS):]
    hs, io, at = answered(x)
    assert at is None and hs.turn == A._TURN_PEER, io.logs
