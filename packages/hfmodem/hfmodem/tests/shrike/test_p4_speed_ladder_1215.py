# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Published speed numbering, accepted T27 steps, repeats and the off switch."""
import numpy as np
import pytest

from hfmodem.shrike import onair, p4longtx, p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import LONG_BYTES, LONG_ANSWER_S
from hfmodem.tests.shrike.test_p4_normal_long_turn_1213 import key
from hfmodem.tests.shrike.test_p4_t27_forms_1213 import answer
from hfmodem.tests.shrike.test_p4turn import FS, machine


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('partial', [False, True])
def test_t27_ladder_steps_one_published_level_and_holds_at_ten(enabled, partial):
    m, arq = machine(data='long', normal_long=True, speed_ladder=enabled,
                     breakin='stock', long_answer_offset=LONG_ANSWER_S)
    source = bytes(range(32, 127))*400
    arq.on_host_data(source)
    m._first_data = False
    m.long_level = 5
    m._heard = 'X27'
    m._data(10*FS)
    packet = m.keyed()
    committed = 0
    for target in (6, 7, 8, 9, 10, 10):
        keys = p4waveforms.reachable_keys(m)
        next_packet = answer(m, 'T27', partial)
        committed += len(packet.payload)
        expected = target if enabled else 5
        assert next_packet.kind == Kind.LONG and next_packet.level == expected
        assert next_packet.payload == source[committed:committed+LONG_BYTES[expected]]
        assert next_packet.status & 3 == (packet.status+1) % 4
        assert next_packet.stream_sample == packet.stream_sample+round(3.75*FS)
        assert key(next_packet) in keys
        assert arq.tx_acked_bytes == committed
        # A held T27 still repeats the unacknowledged field; this switch does
        # not invent new acknowledgement semantics from the header override.
        repeat = answer(m, 'T27')
        assert repeat.repeat and repeat.level == expected
        assert repeat.payload == next_packet.payload and repeat.status == next_packet.status
        assert arq.tx_acked_bytes == committed
        packet = answer(m, 'X27')
        committed += len(next_packet.payload)
        assert packet.level == expected and not packet.repeat
        assert arq.tx_acked_bytes == committed


@pytest.mark.parametrize('level', range(6, 11))
def test_higher_profile_repeat_render_and_downshift_preserve_unacked_bytes(level):
    m, arq = machine(data='long', normal_long=True, breakin='stock')
    arq.on_host_data(b'A'*9000)
    m._first_data = False
    m.long_level = level
    m._heard = 'X27'
    m._data(10*FS)
    packet = m.keyed()
    keys = p4waveforms.reachable_keys(m)
    cache = p4waveforms.Waveforms('off')
    for repeat in (False, True):
        candidate = p4waveforms.cache_key(Kind.LONG, payload=packet.payload,
                                         status=packet.status, level=level, repeat=repeat)
        assert candidate in keys
        actual = p4waveforms.render(cache, candidate, FS)
        np.testing.assert_allclose(actual, p4longtx.long_packet(packet.payload, packet.status,
                                    speedlevel=level, repeat=repeat), atol=1e-12, rtol=0)
    assert m._step_down(packet.stream_sample+round(3.75*FS), refused=True)
    lower = m.keyed()
    assert lower.level == level-1 and lower.payload == packet.payload[:LONG_BYTES[level-1]]
    assert lower.status & 3 == packet.status & 3
    assert arq.tx_acked_bytes == 0
    assert key(lower) in keys


def test_onair_speed_ladder_default_on_and_both_switches():
    parser = onair.build_parser()
    assert parser.parse_args([]).p4_speed_ladder is True
    assert parser.parse_args(['--p4-speed-ladder']).p4_speed_ladder is True
    assert parser.parse_args(['--no-p4-speed-ladder']).p4_speed_ladder is False
    assert parser.parse_args(['--no-p4-speed-ladder', '--p4-speed-ladder']).p4_speed_ladder is True
