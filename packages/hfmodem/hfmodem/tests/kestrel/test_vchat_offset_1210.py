# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our BW500 VARA chat calls of 2026-12-10, 23:20Z on 20 m, and the answers to them.

KJ0CFW answered all seven of our connect requests and KG9B two of five, every
one about 60 Hz below our grid, and the answer search heard none of them.
KL7QR answered on frequency and NAKed the link-setup we keyed behind it.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.tests.evidence import require_input
from hfmodem.kestrel.rx import varahf500 as RX
from hfmodem.kestrel.tx import varahf500_tx as TX
from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd
from hfmodem.kestrel.vara import vara_arq as A, vara_frames as VF, vara_mfsk as MK, vara_ofdm as OF

HERE = Path(__file__).with_name('fixtures') / 'varac-offset-1210'


def clip_audio(name):
    """A clip of the session's receive audio, which stays with the recordings and
    does not ship."""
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


def call(clip):
    """Our caller as it stood on the Air, fed the receive audio from the end of
    the connect request the clip follows, in the live order."""
    io = IO()
    hs = A.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=True, compression='TEXT')
    x = clip_audio(clip)
    called = json.loads(require_input(HERE / 'provenance.json').read_text())[clip]['called']
    hs.originate(called, 'W9SSJ')
    for at in range(0, len(x), 1024):
        Clock.t += 1024 / MK.FS
        hs.on_rx_stream(x[at:at + 1024])
    hs.on_rx_audio(x)
    return hs, io


def link_setup(io):
    """The frame our last transmission carried, and whether it was keyed on
    our own grid: the burst is exactly the on-grid render of that frame."""
    keyed = io.sent[-1]
    pad = np.zeros(MK.FS // 2)
    res = RX.decode_stream(np.r_[pad, keyed, pad])
    frame = next(bytes(f.frame_bytes) for f in res.frames if f.crc_ok)
    level = VF.link_setup_level(frame, '500')
    render = TX.synth_burst(frame, onset=OF.ONSET_500, ncol=OF._NCOL_500, level=level,
                            lead=VB6Rnd(VF.lead_state('W9SSJ', False, '500')))
    return frame, np.array_equal(keyed, render)


# Where the clips put each peer, read off the bursts themselves (spectral
# cross-correlation against the synthesised answer, and KG9B's beacon at
# 23:23:04Z, -58.2 Hz).
@pytest.mark.parametrize('clip, hz', [('kj0cfw-answer-l1', -64.6), ('kj0cfw-answer-l3', -64.6),
                                      ('kg9b-answer-l1', -58.6)])
def test_an_answer_from_off_our_grid_brings_the_link_setup(clip, hz):
    hs, io = call(clip)
    assert hs._linksetup_tx == 1, io.logs
    assert abs(MK.carrier_to_hz(hs._peer_shift + hs._peer_offset) - hz) < 3, io.logs
    # A stock caller keys its link-setup on its own grid whatever the answer
    # measured: KQ4QWH's to NR5P on 2026-11-08 sat at +4.3 Hz on its own +4.2 Hz
    # request, NR5P's answer at -12.8.
    frame, on_grid = link_setup(io)
    assert VF.caller_from_link_setup(frame) == 'W9SSJ' and on_grid


# What each answer offered, the level our link-setup is keyed at, and the close
# a stock caller keys behind it: the ask by how the answer was heard (12.1, 20.8
# and 12.4 on the tone measure), and the grade that goes with it. A high speed
# caller raises 4 to 6 only at level 4. Offered level 1, stock asked 04 8b on the
# bench (2026-09-20, 500-pos21) and KQ4RGB 04 4b on the air (2026-12-08 13:03Z);
# our ask capped to the offer closed 01 8b, which no stock caller keys, and KL7QR
# NAKed it three times.
@pytest.mark.parametrize('clip, level, close', [('kl7qr-answer-l1', 1, b'\x04\x8b'),
                                                ('kj0cfw-answer-l1', 1, b'\x04\x8b'),
                                                ('kj0cfw-answer-l3', 3, b'\x04\x82')])
def test_the_link_setup_asks_the_greeting_as_stock_does(clip, level, close):
    hs, io = call(clip)
    assert hs._linksetup_tx == 1, io.logs
    frame, on_grid = link_setup(io)
    assert VF.link_setup_level(frame, '500') == level and on_grid
    assert frame[-4:-2] == close, frame.hex()


def test_kq4rgbs_high_speed_level_one_setup_is_the_frame_we_key():
    """KQ4RGB, a high speed TEXT caller, keyed this level-1 link-setup on 7105 kHz
    at 13:03Z on 2026-12-08, asking 04 under grade 40. Ours for the same call,
    level, mode and close is the same twelve bytes: no 6 below level 4."""
    res = RX.decode_stream(clip_audio('kq4rgb-link-setup-l1'))
    heard = next(bytes(f.frame_bytes) for f in res.frames if f.crc_ok)
    assert heard == bytes.fromhex('2d17d21c20000083044bf39f')
    assert VF.link_setup_frame('KQ4RGB', '500', 1, ask=4, grade=0x40, high_speed=True,
                               compression='TEXT') == heard
