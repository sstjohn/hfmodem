# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.besra.frame import frame as F
from hfmodem.besra.phy import modulator
from hfmodem.besra.phy.demodulator import Demodulator, _leader_backed
from hfmodem.besra.radio import RollingDecoder

LEADER_MS = 160
SYMBOL = 240
HEADER = LEADER_MS // 20 * SYMBOL
CONREQ = {200: 0x31, 500: 0x32, 1000: 0x33, 2000: 0x34}
CONACK = {200: 0x39, 500: 0x3a, 1000: 0x3b, 2000: 0x3c}
PAIRS = [('N0AAA', 'N0BBB'), ('AY0V', 'OE4HVG'), ('NY3W', 'K7UIO'), ('WI9RJ', 'N4TIR-11'),
         ('PA3CSJ', 'G5BTC'), ('W4ODN', 'WO8CR'), ('WT8FHD', 'G5YWI-13'), ('K1ABC', 'W9SSJ')]


def heard(samples, expected=None, lead=6000, snr=None, seed=1):
    audio = np.concatenate((np.zeros(lead), samples, np.zeros(9000)))
    if snr is not None:
        level = np.sqrt(np.mean(np.square(samples, dtype=float)) * 2 / 10 ** (snr / 10))
        audio += np.random.default_rng(seed).normal(0, level, len(audio))
    got = []
    receiver = RollingDecoder(Demodulator(expect_session=lambda: expected),
                              lambda _, frame: got.append(frame), resample=False)
    for at in range(0, len(audio), 1200):
        receiver.push(audio[at:at + 1200].astype(np.float32))
        receiver.pump(release_pending=True)
    return got


@pytest.mark.parametrize('snr', [None, 40, 5])
@pytest.mark.parametrize('bandwidth', CONREQ)
def test_a_strong_call_is_heard_once_and_as_itself(bandwidth, snr):
    for i, (caller, target) in enumerate(PAIRS):
        samples = modulator.render_frame(CONREQ[bandwidth], caller=caller, target=target,
                                         leader_ms=LEADER_MS)
        got = heard(samples, lead=6000 + 350 * i, snr=snr)
        assert [(f.type, f.ok, f.caller, f.target) for f in got] == [
            (CONREQ[bandwidth], True, caller, target)], (caller, target)


@pytest.mark.parametrize('bandwidth', CONACK)
def test_a_strong_answer_is_heard_for_any_session(bandwidth):
    for session in (11, 25, 42, *range(bandwidth // 100, 256, 41)):
        samples = modulator.render_frame(CONACK[bandwidth], session_id=session, timing=160,
                                         leader_ms=LEADER_MS)
        got = heard(samples, expected=session)
        assert [(f.type, f.session_id, f.ok) for f in got] == [
            (CONACK[bandwidth], session, True)], session


@pytest.mark.parametrize('bandwidth', CONREQ)
def test_a_call_still_arriving_yields_no_other_frame(bandwidth):
    for caller, target in PAIRS:
        samples = modulator.render_frame(CONREQ[bandwidth], caller=caller, target=target,
                                         leader_ms=LEADER_MS)
        for cut in range(HEADER + 11 * SYMBOL, len(samples) - 2 * SYMBOL, 1500):
            window = np.concatenate((np.zeros(6000), samples[:cut], np.zeros(2400)))
            for frame in Demodulator().decode(window):
                assert frame.type == CONREQ[bandwidth], (caller, target, cut)
                assert not frame.ok or (frame.caller, frame.target) == (caller, target)


def test_two_body_tones_in_turn_are_not_a_leader():
    t = np.arange(SYMBOL) / 12000
    low, high = (8000 * np.sin(2 * np.pi * f * t) for f in (1475, 1525))
    header = np.concatenate([8000 * np.sin(2 * np.pi * (1425 + 50 * s) * t)
                             for s in F.header_symbols(0x10, 0x5d)] + [np.zeros(2 * SYMBOL)])
    leader = np.concatenate((low + high, low + high, header))
    assert _leader_backed(leader, 2 * SYMBOL, 0.)
    for before in ((low, high), (high, low)):
        body = np.concatenate((*before, header))
        assert not any(_leader_backed(body, 2 * SYMBOL + off, 0.) for off in range(-5, 6))
    assert not any(_leader_backed(leader, 3 * SYMBOL + off, 0.) for off in range(-5, 6))
