# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 chat call to KQ4QWH, 2026-12-30 06:54Z on 40 m.

It took our level-1 link-setup and keyed its frame-1 control burst at our call
every 3.05 s, past the connected-ack's window. The station reading it was
delivering its receive audio late.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core.wav import source
from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M

HERE = Path(__file__).with_name('fixtures') / 'setup-poll-1230'
BLOCK = 4800


class IO(A.VaraIO):
    def __init__(self):
        self.sent, self.logs = [], []

    def tx(self, samples):
        self.sent.append(np.asarray(samples, float))

    def log(self, msg):
        self.logs.append(msg)


@pytest.fixture(scope='module')
def clip():
    path = require_input(HERE / 'kq4qwh-poll.flac')
    prov = json.loads(require_input(HERE / 'provenance.json').read_text())['kq4qwh-poll']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prov['sha256']
    rate, x = wavfile.read(source(path))
    assert rate == M.FS and x.dtype == np.int16
    return x.astype(float) / 2048, prov['poll_ends']


def heard(clip, behind):
    """Our caller behind its link-setup, fed the lane by a host whose delivery
    runs ``behind`` seconds after capture. Returns it, its IO and the lane
    sample at which it keyed."""
    x, _ = clip
    io = IO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True,
                                compression='TEXT', chat=True)
    hs.originate('KQ4QWH', 'W9SSJ')
    hs.on_rx_tones(F.handshake_tones('KQ4QWH', F.connect_response('500', 1)),
                   F.connect_response('500'))
    assert hs.step == A._I_LINKSETUP_SENT
    io.sent.clear()
    # The host's healthy lag is not counted against a frame  [station_runtime].
    backlog = int(max(0., behind - .1) * M.FS)
    lane = np.r_[np.zeros(2 * M.FS), x]
    for at in range(0, len(lane), BLOCK):
        hs.on_rx_stream(lane[at:at + BLOCK], sample_start=at, backlog=backlog)
        if io.sent:
            return hs, io, at + BLOCK - 2 * M.FS
    return hs, io, None


@pytest.mark.parametrize('behind', [0., .3, .5, .7])
def test_the_poll_connects_a_caller_whose_audio_runs_late(clip, behind):
    hs, io, keyed = heard(clip, behind)
    assert hs.state == A.VaraState.CONNECTED, io.logs
    assert len(io.sent) == 1
    np.testing.assert_allclose(
        io.sent[0], M.synth_burst('KQ4QWH', F.for_bw(F.SESSION_KEEPALIVE_B, '500')))
    age = keyed - clip[1] + behind * M.FS
    assert A._ANSWER_HELD_S * M.FS <= age <= A._POLL_FRESH_S * M.FS + .1 * M.FS


def test_a_poll_too_old_to_answer_before_the_next_is_left(clip):
    hs, io, _ = heard(clip, 1.1)
    assert hs.state == A.VaraState.CONNECTING and not io.sent, io.logs
