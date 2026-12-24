# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 VARA chat call to N4WFF, 2026-12-11 23:10Z on 40 m.

The link came up at level 1 asking 3, and we handed the empty turn over with
the f20. N4WFF had traffic and broke in for the turn, with its 1079/1 and
then its 32-symbol 1078/1, every 7 s; we answered every break with the f20
again, and it never got the turn.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core.wav import source
from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M

HERE = Path(__file__).with_name('fixtures') / 'varac-break-1211'
BLOCK = 1024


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
        self.sent, self.at, self.logs = [], [], []

    def tx(self, samples):
        self.sent.append(np.asarray(samples, float))
        self.at.append(Clock.t)
        Clock.t += len(samples) / M.FS

    def log(self, msg):
        self.logs.append(msg)


def call():
    """Our caller as it stood on the Air, fed the receive lane from the end of
    the connect request. Where we keyed, the lane resumes where our burst
    unkeyed on the air. The clip stays with the recordings and does not ship."""
    rate, x = wavfile.read(source(require_input(HERE / 'n4wff-breaks.flac')))
    prov = json.loads(require_input(HERE / 'provenance.json').read_text())['n4wff-breaks']
    assert rate == M.FS and x.dtype == np.int16
    x = x.astype(float) / 32768
    io = IO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True,
                                compression='TEXT', chat=True)
    hs.originate(prov['called'], 'W9SSJ')
    at = 0
    while at < len(x):
        Clock.t += BLOCK / M.FS
        keyed = len(io.sent)
        hs.on_rx_stream(x[at:at + BLOCK])
        at += BLOCK
        for burst in io.sent[keyed:]:
            end = max([b for a, b in prov['ours'] if a - M.FS // 10 <= at < b]
                      + [at + len(burst)])
            Clock.t += (end - at - len(burst)) / M.FS
            at = end
    return hs, io


def test_each_break_behind_our_f20_is_granted_the_turn():
    hs, io = call()
    assert any('level=1 asking level 3' in m for m in io.logs), io.logs
    assert any('session-connected-ack-short on the receive stream' in m for m in io.logs), io.logs
    f20 = M.synth_burst('N4WFF', F.for_bw(F.SESSION_TURN_IDLE_SHORT, '500'))
    drained = M.synth_burst('N4WFF', F.for_bw(F.SESSION_DRAINED, '500'))
    assert np.array_equal(io.sent[2], f20), io.logs
    answers = io.sent[3:]
    assert len(answers) == 2, io.logs[-6:]
    assert all(np.array_equal(b, drained) for b in answers), io.logs[-6:]


def test_the_remaining_recorded_requests_repeat_the_low_record_traffic_grant():
    """N4WFF arm:957–1029: eight more 1078/1 requests after the clip's two.

    Fits to the receive recording retain its sample clock and capture gap.
    No peer DATA follows these requests on the tape, so none is acknowledged.
    """
    hs, io = call()
    starts = (30442732, 30658188, 31004012, 31284524, 31630732,
              31976428, 32322508, 32537728)
    origin = Clock.t - starts[0] / M.FS
    request = M.synth_burst('W9SSJ', F.for_bw(F.SESSION_TURN_REQUEST_RESPONDER, '500'))
    want = F.handshake_tones('N4WFF', F.for_bw(F.SESSION_DRAINED, '500'))
    assert hs._rec500 == 0 and hs._tx_pending is None
    for start in starts:
        Clock.t = origin + start / M.FS
        request_end = Clock.t + len(request) / M.FS
        sent = len(io.sent)
        x = np.r_[request, np.zeros(int(.15 * M.FS))]
        for at in range(0, len(x), BLOCK):
            block = x[at:at + BLOCK]
            Clock.t += len(block) / M.FS
            hs.on_rx_stream(block)
        assert len(io.sent) == sent + 1, io.logs[-6:]
        assert len(io.sent[-1]) == 65568
        assert M.demod_tones(io.sent[-1], len(want), M.band_for('500')) == want
        assert 0 <= io.at[-1] - request_end <= .15, io.logs[-6:]
        assert hs.turn == A._TURN_PEER and hs._tx_pending is None
        assert hs.payload_ledger.pending == 0
        assert hs.state is A.VaraState.CONNECTED

    hs.send(b'8 73<DISC>')
    assert hs.payload_ledger.pending == 10 and hs._tx_pending is None
