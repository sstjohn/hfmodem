# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80, 11-27: CS1 then CS2, which is observation-only at the bridge.

Use the same delivered cuts as the 11-26 CS1/CS5 regression: no padding,
future samples or decoder replacement. A named CS2 must track as silence.
"""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import onair, p2rx, pactor2, robust, session
from hfmodem.tests.shrike.test_robust_cs1_prefix_1126 import (
    BLOCK_N, FS, HERE, INPUT_LATENCY_N, READ_CUT, SETTLE_N, SLOT, _bridge,
)


def _competing_window(monkeypatch, observed, entry, frames, swapped=False):
    """Synthetic transform: exact words on distinct frame residues.

    Replace only the transform; keep soft-bit decoding, exact-word matching,
    candidate selection, and bridge tracking real.
    """
    origin, reference = round(.906 * FS), round(.065 * FS)
    audio = np.zeros(round(.300 * FS), np.float32)
    z = np.zeros((round(len(audio) / FS * p2rx.ACQ_RATE), 32), complex)
    frame = round(reference / FS * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG
    for word, d in ((observed, 0), (entry, frames)):
        if word is None:
            continue
        signs = 1 - 2 * p2rx.cs_table(True)[word].astype(float)
        pulses = np.r_[1, np.cumprod(signs * np.exp(-1j * np.pi / 4))]
        for tone, lead in zip(p2rx.lane_tones(p2rx.CENTRE_BIN_PAIR, swapped),
                              (0, p2rx.LANE_LEAD_FRAMES)):
            idx = frame + d - lead + np.arange(len(pulses)) * p2rx.FRAMES_PER_SYMBOL
            z[idx, tone] = pulses

    def transform(x, fs):
        assert fs == FS and len(x) == len(audio)
        return z

    monkeypatch.setattr(p2rx, 'bin_phasors', transform)
    return audio, origin, reference


@pytest.mark.parametrize('observed', [1, 4], ids=['cs2', 'cs5'])
@pytest.mark.parametrize('entry', [0, 6], ids=['cs1', 'entry6'])
@pytest.mark.parametrize('frames', [1, 2])
def test_acquire_prefers_actionable_word_over_nearer_observation(monkeypatch, observed, entry, frames):
    audio, _, reference = _competing_window(monkeypatch, observed, entry, frames)
    candidates = robust._exact(audio, reference, round(.030 * FS), FS, False, -16)
    assert {(c[0], c[4]) for c in candidates} == {(0, observed), (frames, entry)}
    got = robust.acquire(audio, reference, radius=round(.030 * FS), lower=-16)
    assert got == robust.Control(entry, reference + round(frames / p2rx.ACQ_RATE * FS), False)


@pytest.mark.parametrize('observed', [1, 4], ids=['cs2', 'cs5'])
@pytest.mark.parametrize('entry', [0, 6], ids=['cs1', 'entry6'])
@pytest.mark.parametrize('frames', [1, 2])
@pytest.mark.parametrize('tracked', [False, True], ids=['acquiring', 'tracked'])
def test_nearer_observation_preserves_actionable_confirmation_and_grant(
        monkeypatch, observed, entry, frames, tracked):
    bridge = robust.Bridge('W9SSJ', round(.991 * FS))
    if tracked:
        bridge.phase = round(.971 * FS)
        bridge.candidate = (0, bridge.phase)
    plain = deepcopy(bridge)
    for slot, word in enumerate((entry, 6, 6), 1):
        swapped = bool((slot - 1) % 2)
        audio, origin, _ = _competing_window(monkeypatch, None, word, frames, swapped)
        expected = plain.read(audio, slot * SLOT + origin, slot * SLOT, slot)
        audio, origin, _ = _competing_window(monkeypatch, observed, word, frames, swapped)
        actual = bridge.read(audio, slot * SLOT + origin, slot * SLOT, slot)
        assert actual == expected and vars(bridge) == vars(plain), (slot, actual, expected)
        assert bridge.heard[-1]['entry'] == word and bridge.silent == 0
        assert bridge.heard[-1]['confirmed'] == (tracked or slot >= 2)
        assert actual[0] == (word == 6 and (tracked or slot >= 2))


@pytest.mark.parametrize('observed', [1, 4], ids=['cs2', 'cs5'])
@pytest.mark.parametrize('frames', [1, 2])
def test_opening_stops_on_cs1_despite_nearer_observation(monkeypatch, tmp_path, observed, frames):
    bridge = robust.Bridge('W9SSJ', round(.991 * FS), max_cycles=1)
    tx = SimpleNamespace(slot=1, refused=False, settle=.040, robust_observer=None)
    tx.aim = lambda raster, slot: setattr(tx, 'slot', slot)
    live = SimpleNamespace(holdback=0, pos=0, wait_until=lambda until: None)

    def read_ready():
        audio, origin, _ = _competing_window(monkeypatch, observed, 0, frames,
                                            bool((tx.slot - 1) % 2))
        live.pos = tx.slot * SLOT + origin + len(audio)
        return audio

    live.read_ready = read_ready
    keyed = []
    monkeypatch.setattr(onair, '_key_robust_bridge',
                        lambda tx, bridge, *, opening: keyed.append((tx.slot, opening)))
    host = SimpleNamespace(arq=SimpleNamespace(terminal_pending=False, state=onair.LINKED[0]))
    args = SimpleNamespace()
    onair._run_robust_bridge(args, bridge, live, SimpleNamespace(boundary=lambda s: s * SLOT),
                            tx, host, SimpleNamespace(), tmp_path)
    assert keyed == [(2, False)]  # The first CS1 ends the countdown before the next key.
    assert [row['entry'] for row in bridge.heard] == [0, 0]
    assert not args._robust_result['granted']


@pytest.fixture(scope='module')
def ve3kpg_tape():
    path = HERE / 've3kpg-1127-robust-cs2.wav'
    meta = json.loads(path.with_suffix('.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
    rate, pcm = wavfile.read(path)
    assert rate == meta['output_rate'] == 12000
    assert pcm.ndim == 1 and pcm.dtype == np.int16
    assert len(pcm) == round(7 * pactor2.K9_OPENING_PERIOD_S * rate)
    assert path.stat().st_size < 211000
    assert meta['source_first_sample'] == round(meta['true_start_s'] * meta['source_rate']) == 2738
    assert meta['true_end_s'] - meta['true_start_s'] == pytest.approx(
        7 * pactor2.K9_OPENING_PERIOD_S)
    assert meta['resample'] == [1, 4]
    assert meta['bridge_slots'] == list(range(1, 7))
    assert meta['cs1_slots'] == [1] and meta['cs2_slots'] == list(range(2, 7))
    assert meta['fsk_entry'] == 0
    assert meta['ptt_settle_s'] * FS == SETTLE_N
    assert meta['holdback_rate'] == FS
    assert meta['holdback_samples'] == BLOCK_N + INPUT_LATENCY_N
    return meta, session.load_wav(str(path), FS)


@pytest.mark.parametrize('missing', [0, BLOCK_N, 4 * BLOCK_N, INPUT_LATENCY_N],
                         ids=['wait-deadline', 'one-block-earlier',
                              'four-blocks-earlier', 'input-latency-earlier'])
def test_bridge_names_gateway_cs2_at_live_cut_without_grant(ve3kpg_tape, missing):
    meta, audio = ve3kpg_tape
    bridge = _bridge(meta)
    for slot in meta['bridge_slots']:
        origin = (slot - 1) * SLOT + READ_CUT - missing
        end = slot * SLOT + READ_CUT - missing
        window, boundary = audio[origin:end], slot * SLOT
        silenced = deepcopy(bridge)
        silenced.read(np.zeros_like(window), origin, boundary, slot)
        grant, report = bridge.read(window, origin, boundary, slot)
        row = bridge.heard[-1]
        entry, name = (0, 'CS1') if slot == 1 else (1, 'CS2')
        assert (row['form'], row['entry'], row.get('name')) == ('P2', entry, name), (slot, missing, row)
        assert report.startswith(f'P2 {name} (entry {entry}) '), (slot, report)
        assert not grant and not row['confirmed'], (slot, row)
        got = robust.read_p2(window, boundary + bridge.fsk_phase - origin,
                             bits=robust.P2_PREFIX_BITS)
        assert got and {c.entry for c in got} == {entry}, (slot, missing, got)
        assert all(c.errors == 0 and robust.P2_PREFIX_BITS <= c.bits <= 20 for c in got)
        if slot in meta['cs2_slots']:
            # Candidate, measured phase, silence expiry, cycles, and every
            # other tracking field must match the same read of silence.
            assert {k: v for k, v in vars(bridge).items() if k != 'heard'} == {
                k: v for k, v in vars(silenced).items() if k != 'heard'
            }, (slot, missing)


@pytest.mark.parametrize('swapped', [False, True], ids=['home', 'swapped'])
@pytest.mark.parametrize('bits', [17, 18, 19, 20])
@pytest.mark.parametrize('tracked', [False, True], ids=['candidate', 'tracked'])
def test_cs2_prefix_tracks_exactly_as_silence(swapped, bits, tracked):
    """No CS2 before 18 bits; a named prefix never creates or refreshes phase."""
    assert robust.P2_PREFIX_BITS == 18
    bridge = robust.Bridge('W9SSJ', round(.991 * FS))
    bridge.candidate = (0, round(.971 * FS))
    bridge.phase = bridge.candidate[1] if tracked else None
    end = READ_CUT - INPUT_LATENCY_N + round((bits - 18) * FS / p2rx.SYMBOL_RATE)
    wave = pactor2.control_signal(1, swapped=swapped)
    audio = np.zeros(SLOT, np.float32)
    at = round(.971 * FS) - pactor2.pulse_lead()
    audio[at:at + len(wave)] = .15 * wave
    for slot in (1, 2):
        silenced = deepcopy(bridge)
        silenced.read(np.zeros(end, np.float32), slot * SLOT, slot * SLOT, slot)
        got = robust.read_p2(audio[:end], bridge.fsk_phase, bits=robust.P2_PREFIX_BITS)
        grant, report = bridge.read(audio[:end], slot * SLOT, slot * SLOT, slot)
        assert not grant
        assert {k: v for k, v in vars(bridge).items() if k != 'heard'} == {
            k: v for k, v in vars(silenced).items() if k != 'heard'
        }, (slot, bits, tracked)
        row = bridge.heard[-1]
        if bits < robust.P2_PREFIX_BITS:
            assert not got and row['form'] != 'P2'
        else:
            assert got and {c.entry for c in got} == {1}
            assert max(c.bits for c in got) == bits
            assert all(c.errors == 0 and c.bits >= robust.P2_PREFIX_BITS for c in got)
            assert (row['form'], row['entry'], row['name']) == ('P2', 1, 'CS2')
            assert report.startswith('P2 CS2 (entry 1) ')
