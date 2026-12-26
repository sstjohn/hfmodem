# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""An over of two frames: one lead, then the frames back to back."""
import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd
from hfmodem.kestrel.vara import vara_ofdm as OF
from .test_resend_ladders_1020 import _Clock, clock as clock, receiver


def bodies(bw, host):
    size = phy.body_size(bw, phy.level_key(bw, host))
    rng = np.random.default_rng(host)
    return [rng.integers(0, 256, size, np.uint8).tobytes() for _ in range(2)]


@pytest.mark.parametrize('bw,host', [('2300', h) for h in range(1, 17)]
                         + [('2750', h) for h in (4, 7, 11, 17)])
def test_both_frames_are_read_back(bw, host):
    sent = bodies(bw, host)
    audio = OF.data_over_tx(sent, level=phy.level_key(bw, host), bw=bw, lead=VB6Rnd(7))
    got = phy.decode_level(np.pad(audio, 4800), bw, host, expect_pair=True)
    assert list(got.frames) == sent


@pytest.mark.parametrize('host,draws', [(3, 12), (4, 24), (7, 60), (10, 392)])
def test_a_pair_draws_the_lead_the_recorded_pairs_drew(host, draws):
    """VARA HF, BW2300, 2026-10-31: ks-hold3, ks-lim-hold2-1500, ks-hold7, ks-hold10."""
    lead, expected = VB6Rnd(7), VB6Rnd(7)
    OF.data_over_tx(bodies('2300', host), level=phy.level_key('2300', host), lead=lead)
    for _ in range(draws):
        expected.draw()
    assert lead.state == expected.state


@pytest.mark.parametrize('host,snr', [(7, 0), (8, 3), (9, 3)])
@pytest.mark.parametrize('frames', [1, 2])
def test_a_tone_companion_is_placed_wherever_it_can_be_read(host, snr, frames):
    """SNR in 3 kHz. A lone frame places no companion in the noise behind it."""
    rng = np.random.default_rng(host)
    sent = bodies('2300', host)[:frames]
    audio = OF.data_over_tx(sent, level=phy.level_key('2300', host), lead=VB6Rnd(7))
    noise = np.sqrt(np.mean(audio[audio != 0] ** 2) * 8 / 10 ** (snr / 10))
    audio = np.pad(audio, (4800, 200000))
    got = phy.decode_level(audio + noise * rng.normal(size=len(audio)), '2300', host,
                           expect_pair=True)
    assert list(got.frames) == sent and got.located == frames


@pytest.mark.parametrize('bw,host', [('2300', h) for h in range(1, 5)]
                         + [('2750', h) for h in range(1, 5)])
def test_a_speed_limited_pair_is_read_back(bw, host):
    """These links keep no lead stream: the over's number places its preamble."""
    sent, level = bodies(bw, host), phy.level_key(bw, host)
    pair = OF.data_over_tx(sent, over=7, level=level, bw=bw)
    got = phy.decode_level(np.pad(pair, 4800), bw, host, expect_pair=True)
    assert list(got.frames) == sent
    second = OF.data_over_tx(sent[0], over=8, level=level, bw=bw)
    np.testing.assert_allclose(pair[:len(second)], second, atol=1e-9)


@pytest.mark.parametrize('host', [7, 9])
def test_the_second_tone_frame_is_decoded_once_it_can_be_whole(host, clock, monkeypatch):
    """A decode in between finds nothing and can still be running at the over's end."""
    hs, io = receiver('2300', host)
    hs._key(False)
    level = phy.level_key('2300', host)
    sent = [phy.vara_body(bytes([65 + n]) * (phy.body_size('2300', level) - 1), hs.caller, level=4,
                          body_len=phy.body_size('2300', level)) for n in range(2)]
    audio = np.pad(OF.data_over_tx(sent, level=level, lead=VB6Rnd(7)), (9600, 96000))
    audio += 1e-3 * np.random.default_rng(1).normal(size=len(audio))
    reads, decode = [], phy.decode_level

    def counted(*args, **kwargs):
        reads.append(decode(*args, **kwargs))
        return reads[-1]

    monkeypatch.setattr(phy, 'decode_level', counted)
    for at in range(0, len(audio), 960):
        _Clock.t += .02
        hs.on_rx_stream(audio[at:at + 960])
    assert [list(read.frames) for read in reads] == [sent[:1], sent]
    assert len(io.sent) == 1
