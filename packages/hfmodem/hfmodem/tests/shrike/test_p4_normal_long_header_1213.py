# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Normal-long new/repeat words agree with every modeled recorded header."""
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import p4longtx, p4rx, spec
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver

FRAMES = json.loads((Path(__file__).parent / 'fixtures' /
                     'p4-normal-long-headers-1213.json').read_text())
SPREAD = np.array([1, -1, 1, 1j, -1, -1, -1, 1j])


def coherence(a, b):
    return abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))


@pytest.mark.parametrize('repeat,root', [(False, 1), (True, 8)])
def test_transition_steps_and_cubic_roots_give_the_same_160_chips(repeat, root):
    n = np.arange(20)
    cubic = (np.exp(2j*np.pi*((root*(n**3-n)) % 19)/19)[:, None] * SPREAD).ravel()
    actual = p4longtx.header(repeat)
    assert actual.shape == (160,)
    np.testing.assert_allclose(actual, cubic, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(actual[:8], actual[8:16])
    np.testing.assert_allclose(abs(actual), 1, atol=1e-15, rtol=0)


@pytest.mark.parametrize('frame', FRAMES, ids=lambda f: f['id'])
def test_every_recorded_normal_long_selects_its_modeled_new_or_repeat_word(frame):
    chips = np.array(frame['header_iq']) @ (1, 1j)
    symbols = chips.reshape(20, 8) @ SPREAD.conj() / 8
    words = [p4longtx.header(repeat) for repeat in (False, True)]
    scores = [coherence(symbols, w.reshape(20, 8) @ SPREAD.conj() / 8) for w in words]
    selected = int(np.argmax(scores))
    assert (1, 8)[selected] == frame['header_root']
    if frame['repeat_observed']:
        assert selected == 1
    # The model's weakest noisy recording is 0.6604 after block despreading;
    # 0.65 retains it, while per-frame references guard against a lower fit.
    assert scores[selected] >= .65
    assert scores[selected] == pytest.approx(frame['symbol_rho'], abs=1e-6)
    assert coherence(chips, words[selected]) == pytest.approx(frame['chip_rho'], abs=1e-6)


def test_recording_fixture_covers_all_44_normal_longs_and_20_observed_repeats():
    assert len(FRAMES) == 44
    assert {f['id'] for f in FRAMES} == {f'F{i:03d}' for i in range(42)} | {'M0', 'M1'}
    assert sum(bool(f['repeat_observed']) for f in FRAMES) == 20
    assert sum(f['header_root'] == 8 for f in FRAMES) == 28
    assert np.median([f['symbol_rho'] for f in FRAMES]) == pytest.approx(.9510, abs=.0001)


@pytest.mark.parametrize('repeat', [False, True])
def test_receiver_reads_both_normal_long_words_with_training_at_2548(repeat):
    fs, at = 48000, 48000
    wave = p4longtx.long_packet(b'normal long', 0x61, fs, repeat=repeat)
    audio = np.r_[np.zeros(2400), wave, np.zeros(4800)]
    z = p4rx.audio_to_baseband(audio, fs)
    from hfmodem.shrike import p4short
    score, start, _ = p4short.place_long(z, 1440+2548, 0.)
    assert p4longtx.HEADER_SAMPLES == 2548
    assert score > .99 and abs(start-(1440+2548)) <= 1
    rx = P4Receiver(fs, admitted=True)
    rx.clock = Clock(Expect.PACKET, at, .33, 3.75, 0.)
    obs, _ = rx._normal_long(audio, at-2400)
    assert obs is not None and obs.frame is not None
    assert obs.frame.data == b'normal long'.ljust(203, bytes([spec.IDLE]))
    assert obs.frame.status.byte == 0x61
    event = next(e for e in rx.live_events if e['event'] == 'long-header')
    assert event['header'] == ('rq' if repeat else 'new')
    assert event['rq' if repeat else 'a'] > .98
