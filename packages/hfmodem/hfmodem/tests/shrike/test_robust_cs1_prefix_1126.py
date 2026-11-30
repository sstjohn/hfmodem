# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Two gateways, 11-26: the robust bridge lost exact P2 CS1 prefixes.

K4MSU-80 and WS8EOC-80 answered robust, then sent CS1 near B+960..976 ms.
Bridge.read required 20 bits although delivered audio could hold only 18/19.
The wait deadline is B+1190.9 ms, not a recorded delivered-audio endpoint:
callback phase and input latency were not persisted per read. Keep that cut
and earlier delivered cuts, without padding or extending the bridge's wait.
The later P2 CS5 controls are observations only: no opening stop or grant.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import onair, p2rx, p3acquire, pactor2, robust, session
from hfmodem.tests.evidence import OPERATOR_DATA, require_input

FS = onair.FS
SLOT = round(pactor2.K9_OPENING_PERIOD_S * FS)
HERE = Path(__file__).parent / 'fixtures'
# Both 11-26 transcripts: 40 ms settle, block 128, holdback 916 = 128+788.
# _run_robust_bridge: next boundary - round(tx.settle * FS) - live.holdback.
SETTLE_N, BLOCK_N, INPUT_LATENCY_N = round(.040 * FS), 128, 788
READ_CUT = SLOT - SETTLE_N - (BLOCK_N + INPUT_LATENCY_N)
TAPES = {'k4msu': (1, 2, 5), 'ws8eoc': (1, 2, 3, 4, 5)}
CS5_SLOTS = {'k4msu': (7, 8, 9, 10), 'ws8eoc': tuple(range(6, 13))}


@pytest.fixture(scope='module', params=TAPES)
def gateway_tape(request):
    name = request.param
    path = HERE / f'{name}-1126-robust-cs1.wav'
    meta = json.loads(path.with_suffix('.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['sha256']
    rate, pcm = wavfile.read(path)
    assert rate == meta['output_rate'] == 12000
    assert pcm.ndim == 1 and pcm.dtype == np.int16
    assert len(pcm) == round(13 * pactor2.K9_OPENING_PERIOD_S * rate)
    assert path.stat().st_size < 391000
    assert meta['source_first_sample'] == round(meta['true_start_s'] * meta['source_rate'])
    assert meta['true_end_s'] - meta['true_start_s'] == pytest.approx(
        13 * pactor2.K9_OPENING_PERIOD_S)
    assert meta['bridge_slots'] == list(range(1, 13))
    assert meta['cs5_slots'] == list(CS5_SLOTS[name])
    assert meta['ptt_settle_s'] * FS == SETTLE_N
    assert meta['holdback_samples'] == BLOCK_N + INPUT_LATENCY_N
    return name, meta, session.load_wav(str(path), FS)


def _bridge(meta):
    return robust.Bridge('W9SSJ', round(meta['fsk_phase_s'] * FS),
                         fsk_entry=meta['fsk_entry'], fsk_sense=meta['fsk_sense'],
                         fsk_slot=0, offset_hz=meta['offset_hz'])


def _windows(audio, missing=0):
    """Successive read_ready buffers ending at the cut, never the full slot."""
    for slot in range(1, 13):
        origin = (slot - 1) * SLOT + READ_CUT - missing
        end = slot * SLOT + READ_CUT - missing
        yield slot, audio[origin:end], origin, slot * SLOT


@pytest.mark.parametrize('missing', [0, BLOCK_N, 4 * BLOCK_N, INPUT_LATENCY_N],
                         ids=['wait-deadline', 'one-block-earlier',
                              'four-blocks-earlier', 'input-latency-earlier'])
def test_bridge_reads_gateway_cs1_at_live_cut(gateway_tape, missing):
    """Every slot, with the real stateful reader, including reacquisition.

    Today's full-word reader passes the nominal wait cut, but loses CS1 at
    the earlier delivered cuts. At 788 samples earlier the nearest alias has
    18 bits and no alignment holds a full word.
    """
    name, meta, audio = gateway_tape
    bridge = _bridge(meta)
    rows = []
    for slot, window, origin, boundary in _windows(audio, missing):
        bridge.read(window, origin, boundary, slot)
        row = bridge.heard[-1]
        rows.append((slot, row['form'], row['entry']))
        if slot in TAPES[name]:
            # Independently pin the tape's exact available prefix; no synthetic
            # replacement, zero filling, decoder patch or future samples.
            got = robust.read_p2(window, boundary + bridge.fsk_phase - origin,
                                 bits=robust.P2_PREFIX_BITS)
            assert got and {c.entry for c in got} == {0}, (name, slot, missing)
            assert all(c.errors == 0 and robust.P2_PREFIX_BITS <= c.bits <= 20 for c in got)
            if missing == INPUT_LATENCY_N:
                assert got[0].bits == robust.P2_PREFIX_BITS
                assert max(c.bits for c in got) < p2rx.CS_BITS
    assert rows == [(slot, 'P2', 0) if slot in TAPES[name] else
                    (slot, 'P2', 4) if slot in CS5_SLOTS[name] else (slot, None, None)
                    for slot in range(1, 13)], (name, missing, rows)


@pytest.mark.parametrize('missing', [0, BLOCK_N, 4 * BLOCK_N, INPUT_LATENCY_N])
def test_bridge_names_gateway_cs5_at_live_cut_without_grant(gateway_tape, missing):
    name, meta, audio = gateway_tape
    bridge = _bridge(meta)
    # The on-air LSB-first word is CS5, distinct from CS1.
    assert sum(int(b) << i for i, b in enumerate(p2rx.cs_table(True)[4])) == 0x74339
    for slot, window, origin, boundary in _windows(audio, missing):
        if slot in CS5_SLOTS[name]:
            silenced = deepcopy(bridge)
            silenced.read(np.zeros_like(window), origin, boundary, slot)
        grant, report = bridge.read(window, origin, boundary, slot)
        if slot in CS5_SLOTS[name]:
            row = bridge.heard[-1]
            assert (row['form'], row['entry'], row['name']) == ('P2', 4, 'CS5')
            assert 'CS5' in report and not grant
            got = robust.read_p2(window, boundary + bridge.fsk_phase - origin,
                                 bits=robust.P2_PREFIX_BITS)
            assert got and {c.entry for c in got} == {4}, (name, slot, missing)
            assert all(c.errors == 0 and robust.P2_PREFIX_BITS <= c.bits <= 20 for c in got)
            # Only the observation log may differ from a silenced slot;
            # compare every other field, including cycles and silence expiry.
            assert {k: v for k, v in vars(bridge).items() if k != 'heard'} == {
                k: v for k, v in vars(silenced).items() if k != 'heard'
            }, (name, slot, missing)


@pytest.mark.parametrize('swapped', [False, True], ids=['home', 'swapped'])
@pytest.mark.parametrize('bits', [18, 19, 20])
@pytest.mark.parametrize('observed', [1, 4], ids=['cs2', 'cs5'])
def test_bridge_observation_cannot_confirm_the_next_entry6(swapped, bits, observed):
    """CS2/CS5 is logged; only two subsequent entry-6 slots confirm a grant."""
    bridge = robust.Bridge('W9SSJ', round(.991 * FS))
    end = READ_CUT - INPUT_LATENCY_N + round((bits - 18) * FS / p2rx.SYMBOL_RATE)
    reads = []
    for slot, entry in enumerate((observed, 6, 6), 1):
        wave = pactor2.control_signal(entry, swapped=swapped ^ bool((slot - 1) % 2))
        audio = np.zeros(SLOT, np.float32)
        at = round(.971 * FS) - pactor2.pulse_lead()
        audio[at:at + len(wave)] = .15 * wave
        grant, report = bridge.read(audio[:end], slot * SLOT, slot * SLOT, slot)
        reads.append((grant, report, bridge.heard[-1], bridge.candidate,
                      bridge.phase, bridge.silent))
    assert [read[0] for read in reads] == [False, False, True]
    for slot, (grant, report, row, candidate, phase, silent) in enumerate(reads, 1):
        entry = observed if slot == 1 else 6
        assert (row['form'], row['entry']) == ('P2', entry)
        assert grant == (slot == 3), (slot, row)
        assert row['confirmed'] == (slot == 3)
        if slot == 1:
            name = {1: 'CS2', 4: 'CS5'}[observed]
            assert row['name'] == name and f'P2 {name} (entry {observed})' in report
            assert candidate is None and phase is None and silent == 1
        else:
            assert candidate[0] == slot and silent == 0


@pytest.mark.parametrize('entry', [0, 6], ids=['cs1', 'entry6'])
@pytest.mark.parametrize('swapped', [False, True], ids=['home', 'swapped'])
@pytest.mark.parametrize('bits', [17, 18, 19])
def test_bridge_prefix_threshold_and_grant_confirmation(entry, swapped, bits):
    """Both restricted entries start at 18 exact bits, in either arrangement.

    A single entry 6 still cannot grant: the next slot must confirm its phase.
    Seventeen bits cannot stop an opening or establish a grant candidate.
    """
    bridge = robust.Bridge('W9SSJ', round(.991 * FS))
    end = READ_CUT - INPUT_LATENCY_N + round((bits - 18) * FS / p2rx.SYMBOL_RATE)
    for slot in (1, 2):
        wave = pactor2.control_signal(entry, swapped=swapped ^ (slot == 2))
        audio = np.zeros(SLOT, np.float32)
        at = round(.971 * FS) - pactor2.pulse_lead()
        audio[at:at + len(wave)] = .15 * wave
        audio = audio[:end]
        got = robust.read_p2(audio, bridge.fsk_phase, bits=robust.P2_PREFIX_BITS)
        grant, _ = bridge.read(audio, slot * SLOT, slot * SLOT, slot)
        row = bridge.heard[-1]
        if bits < robust.P2_PREFIX_BITS:
            assert not got and row['form'] != 'P2' and bridge.candidate is None
        else:
            assert got and {c.entry for c in got} == {entry}
            assert max(c.bits for c in got) == bits
            assert all(c.errors == 0 and c.bits >= robust.P2_PREFIX_BITS for c in got)
            assert (row['form'], row['entry']) == ('P2', entry)
            assert row['confirmed'] == (slot == 2)
        assert grant == (bits >= robust.P2_PREFIX_BITS and entry == 6 and slot == 2)


def _no_false_p2(bridge, window, origin, boundary, slot, *, cs5=False):
    """Guard CS1, CS2 and entry 6 through the bridge and its 18-bit reader."""
    bridge.read(window, origin, boundary, slot)
    row = bridge.heard[-1]
    assert row['form'] != 'P2' or (cs5 and row['entry'] == 4), row
    got = robust.read_p2(window, boundary + bridge.fsk_phase - origin,
                         offset_hz=bridge.offset_hz, bits=robust.P2_PREFIX_BITS)
    assert not [c for c in (got or []) if c.entry in (0, 1, 6)], (slot, got)


@pytest.mark.parametrize('missing', [0, INPUT_LATENCY_N])
def test_new_tapes_non_cs1_slots_never_claim_cs1_cs2_or_entry6(gateway_tape, missing):
    name, meta, audio = gateway_tape
    bridge = _bridge(meta)
    for slot, window, origin, boundary in _windows(audio, missing):
        if slot not in TAPES[name]:
            _no_false_p2(bridge, window, origin, boundary, slot,
                         cs5=slot in CS5_SLOTS[name])


def test_shipped_no_answer_tape_never_claims_cs1_cs2_or_entry6():
    """The same eighteen 350-ms noise/QRM windows as bridge_0927."""
    audio = session.load_wav(str(HERE / 'k4mck-0925-robust-no-answer.wav'), FS)
    bridge = robust.Bridge('K4MCK', round(.991 * FS), offset_hz=82)
    for slot in range(18):
        _no_false_p2(bridge, audio[slot * 16800:(slot + 1) * 16800],
                     slot * SLOT + round(.9 * FS), slot * SLOT, slot)


def test_shipped_p3_traffic_never_claims_cs1_cs2_or_entry6():
    """The invite_1123 traffic guard includes P2 CS2 and entry 6 at 18 bits.

    Every 10 ms covers the P3 CS1/CS2/CS4 words and their partial tails in
    both arrangements; these are P3 controls, never P2 CS1, CS2 or entry 6.
    """
    audio = p3acquire.compensate(session.load_wav(
        str(HERE / 'k4mck-0925-kiwi-robust-p3-traffic.wav'), FS), 82)
    reads = 0
    for at in range(round(robust.P2_BEFORE_S * FS), len(audio), round(.010 * FS)):
        got = robust.read_p2(audio, at, bits=robust.P2_PREFIX_BITS)
        reads += got is not None
        assert not [c for c in (got or []) if c.entry in (0, 1, 6)], (at, got)
    assert reads > 2000


@pytest.mark.parametrize('name', ['ws8eoc-80', 'kb5lzk-80'])
def test_shipped_held_fsk_tapes_never_claims_cs1_cs2_or_entry6(name):
    from hfmodem.tests.shrike import test_robust_held_answer_0928 as held
    if name not in held.META:
        pytest.skip('robust-held-0928 tapes are not included in this distribution')
    bridge = held._bridge(name)
    for row, window, origin, boundary in held._slots(name):
        if row['kind'] == 'bridge':
            _no_false_p2(bridge, window[:max(0, boundary + READ_CUT - origin)],
                         origin, boundary, row['slot'])


NO_CS1_ARMS_1125 = {
    'ws8eoc-80-1327': 'onair-20261125T132744929552Z-24f5d70c-2762-495a-8d06-859ba52aae68',
    'k4msu-40-1410': 'onair-20261125T141014130330Z-1ce0742b-4d6e-4d72-a570-c3492d7ffab5',
    'ws8eoc-40-1418': 'onair-20261125T141830283904Z-556b60fa-44b8-4f11-88d7-e9b77168a4ff',
}


@pytest.mark.parametrize('name', NO_CS1_ARMS_1125)
def test_1125_no_cs1_robust_p2_arms_never_claim_cs1_cs2_or_entry6(name):
    folder = OPERATOR_DATA / 'captures' / NO_CS1_ARMS_1125[name]
    require_input(folder / 'robust-bridge.json')
    streams = sorted(folder.glob('stream-*.flac'))
    if not streams:
        pytest.skip(f'11-25 {name} RX recording is not available: {folder}')
    assert len(streams) == 1, folder
    data = json.loads((folder / 'robust-bridge.json').read_text())
    answer = data['answer']
    phase = round(answer['phase'] * FS)
    base = round(answer['onset'] * FS) - phase - answer['slot'] * SLOT
    bridge = robust.Bridge('W9SSJ', phase, fsk_entry=answer['entry'],
                           fsk_sense=answer['sense'], fsk_slot=answer['slot'],
                           offset_hz=answer['offset_hz'])
    audio = session.load_wav(str(streams[0]), FS)
    assert len(data['reads']) == 10, name
    for row in data['reads']:
        slot = row['slot']
        boundary = base + slot * SLOT
        origin, end = boundary + round(.85 * FS), boundary + READ_CUT
        assert 0 <= origin < end <= len(audio), (name, slot)
        _no_false_p2(bridge, audio[origin:end], origin, boundary, slot)
