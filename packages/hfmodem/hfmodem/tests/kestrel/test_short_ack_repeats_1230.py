# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 chat call to KQ4QWH, 2026-12-30 06:24Z on 40 m.

It offered level 1 and acknowledged our level-1 link-setup with its 17-symbol
frame on the 1079 stream, keyed to our call, every 3.3 s. The first keying
reached us from its ninth symbol on, the repeats whole but past the
connected-ack's window, and the one behind our second link-setup began as our
own keying ended.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core.wav import source
from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as F, vara_mfsk as M

HERE = Path(__file__).with_name('fixtures') / 'short-ack-1230'
BLOCK = 1024
KIND = F.SESSION_CONNECTED_ACK_SHORT
SPAN = A._span(KIND)
#: Clip samples at which the whole repeats end (wav 31.38 and 34.67 s).
REPEATS = (541000, 699000)
#: How far behind a frame's end a scan every 0.1 s still reads it: six of its
#: symbols may have left the window.
LATEST = A._SHORT_ACK_SCAN + 6 * M.HOP + M.FS // 10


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
        self.sent, self.at, self.logs, self.lane = [], [], [], 0

    def tx(self, samples):
        self.sent.append(np.asarray(samples, float))
        self.at.append(self.lane)
        Clock.t += len(samples) / M.FS

    def log(self, msg):
        self.logs.append(msg)


@pytest.fixture(scope='module')
def clip():
    rate, x = wavfile.read(source(require_input(HERE / 'kq4qwh-short-acks.flac')))
    prov = json.loads(require_input(HERE / 'provenance.json').read_text())['kq4qwh-short-acks']
    assert rate == M.FS and x.dtype == np.int16
    return x.astype(float) / 2048, prov


def call(clip, *, until=None, setup_unkeys_at=None):
    """Our caller fed the receive lane from the end of its connect request.
    Behind the link-setup the lane resumes where that burst unkeyed on the air,
    or at ``setup_unkeys_at``."""
    x, prov = clip
    first, second = prov['first_setup'], prov['second_setup']
    io = IO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True,
                                compression='TEXT', chat=True)
    hs.originate(prov['called'], 'W9SSJ')
    at, end = 0, first['lane'][1] if until is None else until
    while at < end and hs.state == A.VaraState.CONNECTING:
        Clock.t += BLOCK / M.FS
        keyed = len(io.sent)
        io.lane = at + BLOCK
        hs.on_rx_stream(x[at:at + BLOCK])
        at += BLOCK
        if len(io.sent) > keyed and hs.state == A.VaraState.CONNECTING:
            assert len(io.sent) == 2, io.logs
            at = first['ours'][1] if setup_unkeys_at is None else setup_unkeys_at
            if setup_unkeys_at is not None:
                end = second['lane'][1]
    return hs, io


def test_the_repeat_behind_the_ack_window_brings_the_link_up(clip):
    hs, io = call(clip)
    assert any('connect-response confirmed for KQ4QWH, level 1' in m for m in io.logs), io.logs
    assert any('level=1 asking level 4' in m for m in io.logs), io.logs
    assert any('session-connected-ack-short on the receive stream' in m for m in io.logs), io.logs
    assert hs.state == A.VaraState.CONNECTED
    f20 = M.synth_burst('KQ4QWH', F.for_bw(F.SESSION_TURN_IDLE_SHORT, '500'))
    assert len(io.sent) == 3 and np.array_equal(io.sent[2], f20), io.logs
    assert 0 <= io.at[2] - REPEATS[0] <= 0.2 * M.FS, io.at


def test_the_first_keying_alone_is_nine_tones_and_is_not_taken(clip):
    hs, io = call(clip, until=REPEATS[0] - SPAN)
    assert hs.state == A.VaraState.CONNECTING and len(io.sent) == 2, io.logs


def test_the_ack_whose_head_lay_under_our_keying_is_read(clip):
    """The second link-setup unkeyed as the ack began; the lane opens 0.1 s on."""
    _, prov = clip
    opened = prov['second_setup']['ours'][1] + M.FS // 10
    hs, io = call(clip, setup_unkeys_at=opened)
    assert any('session-connected-ack-short on the receive stream' in m for m in io.logs), io.logs
    assert hs.state == A.VaraState.CONNECTED
    assert io.at[2] - opened <= 0.9 * M.FS, io.at


def reads(x, call):
    """Clip samples at which the setup step's reader takes the frame for ``call``."""
    tones = np.asarray(F.handshake_tones(call, F.for_bw(KIND, '500')), dtype=np.int32)
    band = M.band_for('500')
    window = SPAN + A._SHORT_ACK_SCAN
    return [end for end in range(window, len(x), M.FS // 10)
            if (fit := A._payload_fit(x[end - window:end], KIND, tones, band=band))[1] + SPAN
            <= window and A._read_whole(fit[0], tones)]


def test_only_our_call_reads_them_and_only_where_they_end(clip):
    x, prov = clip
    x = x[:prov['first_setup']['lane'][1]]
    ours = reads(x, 'W9SSJ')
    assert ours and all(any(0 <= end - r <= LATEST for r in REPEATS)
                        for end in ours), ours
    assert {next(r for r in REPEATS if 0 <= end - r <= LATEST)
            for end in ours} == set(REPEATS)
    for other in ('KQ4QWH', 'W9SSJ-1', 'W9SSK', 'N4SDN', 'KJ7WGM', 'K4DND'):
        assert not reads(x, other), other
