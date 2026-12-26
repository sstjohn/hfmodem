# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""N5TW's P2 words read at the bridge's own cut, and its CS5 drops the call to level 1.

N5TW on 20 m, 2026-12-19 17:17Z, answered our robust call once with entry 0
at d = 125 ms (phase B+1004.7 ms), then answered the k9 opening P2 CS1 in
slots 10-14 and CS5 from slot 15, each word at B+985 ms. The bridge read
every slot to B+1183.6 ms, where those words held 17 bits; at 18 it heard
silence for 36 openings and three callsign packets and the call failed.
"""
import json

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p1rx, pactor2, robust, session
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _burst, _keyed

FS = 48000
SLOT = 60000
CAPTURE = (OPERATOR_DATA / 'captures'
           / 'onair-20261219T171649894290Z-8b9651bb-950a-4a3d-a6eb-9c92ec2c7abe')
FLOWN = [0] * 5 + [4] * 7
"""What N5TW keyed in bridge slots 10-21."""


def _flown():
    record = json.loads(require_input(CAPTURE / 'robust-bridge.json').read_text())
    stream = sorted(CAPTURE.glob('stream-*-s0*.flac'))
    if not stream:
        pytest.skip(f'N5TW 12-19 RX recording is not available: {CAPTURE}')
    answer = record['answer']
    fsk_phase = round(answer['phase'] * FS)
    first = round(answer['onset'] * FS) - fsk_phase - answer['slot'] * SLOT
    reads = [r for r in record['reads'] if 10 <= r['slot'] < 10 + len(FLOWN)]
    audio = wav.read(stream[0], FS, start=0, stop=first + (reads[-1]['slot'] + 2) * SLOT)
    return answer, fsk_phase, first, reads, audio


def _read(answer, fsk_phase, first, reads, audio):
    bridge = robust.Bridge('W9SSJ', fsk_phase, offset_hz=answer['offset_hz'],
                           fsk_entry=answer['entry'], fsk_sense=answer['sense'],
                           fsk_slot=answer['slot'])
    words = []
    for r in reads:
        boundary = first + r['slot'] * SLOT
        origin = boundary + round(r['window_start_ms'] * FS / 1000)
        end = boundary + round(r['window_end_ms'] * FS / 1000)
        bridge.read(audio[origin:end], origin, boundary, r['slot'])
        row = bridge.heard[-1]
        words.append(row['entry'] if row['form'] == 'P2' else None)
    return words


def test_n5tws_words_read_at_the_flown_cut():
    flown = _flown()
    assert [r['window_end_ms'] for r in flown[3]] == pytest.approx([1183.6] * len(FLOWN), abs=1.5)
    assert _read(*flown) == FLOWN


def test_eighteen_bits_over_the_old_bracket_heard_silence(monkeypatch):
    flown = _flown()
    monkeypatch.setattr(robust, 'P2_PREFIX_BITS', 18)
    monkeypatch.setattr(robust, '_bracket', lambda fs: (round(.030 * fs), -16))
    assert _read(*flown) == [None] * len(FLOWN)


def _peer(tmp_path, entries):
    """N5TW's geometry: the answer at B+1004.7 ms, its P2 words at B+985 ms."""
    x = np.zeros((len(entries) + 12) * SLOT)
    answer = _burst(p1rx.ROBUST_CS_WORDS[0], bits=20)
    at = round(1.0047 * FS)
    x[at:at + len(answer)] = answer
    for slot, entry in enumerate(entries, 1):
        wave = pactor2.control_signal(entry, swapped=bool((slot - 1) % 2))
        at = slot * SLOT + round(.985 * FS) - pactor2.pulse_lead()
        x[at:at + len(wave)] = wave * .15
    session.write_wav(str(tmp_path / 'peer.wav'), x)


def test_n5tws_cs1_ends_the_opening_and_its_cs5_drops_to_level_1(tmp_path, monkeypatch):
    _peer(tmp_path, FLOWN)
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '10',
               '--robust-call-text', 'pmc', '--robust-p2-marker-flag', 'inverted',
               '--robust-p2-opening', 'k9')
    assert 'robust answer entry 0 -> PACTOR-2 bridge at counter 1, level 2' in log, log
    assert '[robust opening] cycles=1 cs1_cycle=1' in log, log
    assert log.count('bridge CS5 -> callsign packet repeats at level 1') == 1, log
    bridge = [w for _, w, _ in keyed if 'ROBUST BRIDGE' in w]
    level1 = pactor2.build_field(bytes.fromhex('1e77397373') + b'\x01', pactor2.PATHS[0]).hex()
    form = ['marker=0' in w and f'field={level1}' in w for w in bridge]
    assert form[:5] == [False] * 5 and form[5:] and all(form[5:]), bridge
