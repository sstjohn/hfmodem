# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The normal short's header against the one recorded gateways key.

`fixtures/p4-normal-header/consensus.json` holds the 160 chips ahead of the
first training, on the body's phase and averaged over CRC-valid copies: 47
first copies from five gateways (A) and 111 repeats from four (B)."""
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import p4robusttx, p4rx, p4short, p4shorttx, spec
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.test_p4_normal_short_0928 import FS, read_copy, receiver

RECORDED = {header: np.array(chips) @ (1, 1j) for header, chips in json.loads(
    require_input(Path(__file__).parent / 'fixtures/p4-normal-header/consensus.json',
                  allow_module_level=True).read_text()).items()}
SILENCE = 4800
TRAINING = SILENCE * p4rx.SAMPLE_RATE // 48000 + p4shorttx.HEADER_SAMPLES


def coherence(a, b):
    return abs(np.vdot(a, b)) / np.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)


def db(audio):
    return 10 * np.log10(np.mean(np.square(audio)))


@pytest.mark.parametrize('header,other', ['AB', 'BA'])
def test_the_header_is_the_one_recorded_gateways_key(header, other):
    ours, recorded = p4shorttx.header_chips(header), RECORDED[header]
    assert ours.size == recorded.size == p4shorttx.HEADER_CHIPS == 160
    assert coherence(ours, recorded) >= .98
    assert coherence(p4shorttx.header_chips(other), recorded) <= .35
    assert max(coherence(np.roll(ours, lag), recorded) for lag in (-1, 1)) <= .2
    assert abs(np.degrees(np.angle(np.vdot(ours, recorded)))) <= 10


@pytest.mark.parametrize('header', ['A', 'B'])
def test_the_recorded_header_is_twenty_symbols_on_one_eight_chip_code(header):
    symbols = RECORDED[header].reshape(20, 8) @ p4shorttx.HEADER_SPREAD.conj() / 8
    assert 8 * np.vdot(symbols, symbols).real >= .98 * np.vdot(RECORDED[header], RECORDED[header]).real
    steps = np.degrees(np.angle(symbols[1:] * symbols[:-1].conj()))
    error = (steps - p4robusttx.HEADER_STEPS[header] + 180) % 360 - 180
    assert np.max(abs(error)) <= 15
    assert abs(np.degrees(np.angle(symbols[-1]))) <= 5


@pytest.mark.parametrize('header', ['A', 'B'])
def test_the_first_training_stands_where_the_receiver_expects_it(header):
    audio = p4shorttx.short_packet(b'W9SSJ', 1, header=header)
    assert audio.size / 48000 == pytest.approx(p4shorttx.EMISSION_S, abs=1e-3)
    z = p4rx.audio_to_baseband(np.r_[np.zeros(SILENCE), audio, np.zeros(SILENCE)], 48000)
    assert p4shorttx.read_header(z, TRAINING, 0.)[0] == header
    frame = p4short.decode_body(z, first_training_start=TRAINING)
    assert frame.data == b'W9SSJ'.ljust(40, bytes([spec.IDLE])) and frame.status.byte == 1


@pytest.mark.parametrize('header', ['A', 'B'])
def test_our_receiver_reads_our_normal_short_and_its_header(header):
    at = 2 * FS
    audio = np.zeros(4 * FS)
    packet = p4shorttx.short_packet(b'W9SSJ', 1, FS, header=header)
    audio[at:at + packet.size] = .5 * packet
    r = receiver(at, 0.)
    frames = [x.observation for x in read_copy(r, audio, at) if x.observation.frame]
    assert [(o.frame.data.rstrip(bytes([spec.IDLE])), o.frame.status.byte) for o in frames] == [(b'W9SSJ', 1)]
    assert abs(frames[0].stream_sample - at) <= 48
    assert [e['header'] for e in r.live_events if e.get('event') == 'normal-header'] == [header]


@pytest.mark.parametrize('header', ['A', 'B'])
def test_the_packet_is_keyed_at_the_level_of_the_other_forms(header):
    level = db(p4shorttx.short_packet(bytes(range(40)), 1, header=header))
    assert level == pytest.approx(db(p4robusttx.robust_short(13, 'A', fs=48000)), abs=1.5)
