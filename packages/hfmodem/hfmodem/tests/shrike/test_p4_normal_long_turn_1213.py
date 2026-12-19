# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import numpy as np
import pytest

from hfmodem.shrike import onair, p4longtx, p4shorttx, p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import CYCLE, LONG_ANSWER_S
from hfmodem.tests.shrike.test_p4_t27_forms_1213 import answer
from hfmodem.tests.shrike.test_p4turn import FS, machine


def key(packet):
    return p4waveforms.cache_key(packet.kind, packet.word, packet.value, packet.header,
                               packet.payload, packet.status, packet.repeat,
                               packet.chirp_slot, packet.level)


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('form', ['sl4', 'normal'])
def test_t27_steps_to_normal_long_only_when_enabled_and_repeats_use_repeat_word(enabled, partial, form):
    # Class B, row 17: neither the old SL5-long nor same-SL5-short pin
    # has SCS sender tape. The default uses S1 88.680's SL6
    # short after WS8EOC 12-16 15:15Z refused long; row 9 keeps its option.
    m, arq = machine(data='long' if form == 'sl4' else 'body',
                     long_level=4, normal_long=enabled, breakin='stock',
                     long_answer_offset=LONG_ANSWER_S)
    source = b'A'*141 + b'B'*203 + b'C'*600
    arq.on_host_data(source)
    m._first_data = False
    m._heard = 'X27'
    m._data(10*FS)
    first = m.keyed()
    keys = p4waveforms.reachable_keys(m)
    assert any(k[0] == Kind.LONG and k[-2] == 5 for k in keys) == (enabled and form == 'sl4')
    following = answer(m, 'T27', partial)
    assert following.stream_sample == first.stream_sample + round(CYCLE[first.kind]*FS)
    assert key(following) in keys
    size = 84 if form == 'normal' else 203 if enabled else 141
    assert following.payload == source[len(first.payload):len(first.payload)+size]
    assert following.kind == (Kind.NORMAL if form == 'normal' else Kind.LONG)
    assert following.level == (6 if form == 'normal' else 5 if enabled else 4)
    assert following.status == (0x61 if following.kind == Kind.LONG else 1)
    assert not following.repeat
    assert arq.tx_acked_bytes == len(first.payload)
    if enabled and form == 'sl4':
        assert m.t[following.kind] == LONG_ANSWER_S
        cache = p4waveforms.Waveforms('off')
        # The actual prewarm path includes both header variants before T27.
        for repeat in (False, True):
            candidate = p4waveforms.cache_key(Kind.LONG, payload=following.payload,
                                              status=following.status, level=5, repeat=repeat)
            assert candidate in keys
            p4waveforms.render(cache, candidate, FS)
            np.testing.assert_allclose(cache[candidate], p4longtx.long_packet(
                following.payload, following.status, repeat=repeat), atol=1e-12, rtol=0)
        again = answer(m, 'T27')
        assert again.repeat and again.payload == following.payload and again.status == following.status
        assert again.level == 5 and again.stream_sample == following.stream_sample+round(3.75*FS)
        assert key(again) in cache
        assert not np.allclose(cache[key(again)], cache[key(following)])
        # A changed word to the normal long also takes the next 203 bytes
        # through key-ahead without advancing the long-class timing.
        next_packet = answer(m, 'X27', True)
        assert next_packet.level == 5 and not next_packet.repeat
        assert next_packet.stream_sample == again.stream_sample+round(3.75*FS)
        assert next_packet.payload == source[len(first.payload)+203:len(first.payload)+406]
        assert arq.tx_acked_bytes == len(first.payload)+203
    elif form == 'normal':
        cache = p4waveforms.Waveforms('off')
        for header in ('A', 'B'):
            candidate = p4waveforms.cache_key(Kind.NORMAL, payload=following.payload,
                status=following.status, level=6, header=header)
            assert candidate in keys
            p4waveforms.render(cache, candidate, FS)
            np.testing.assert_allclose(cache[candidate], p4shorttx.short_packet(
                following.payload, following.status, header=header, speedlevel=6), atol=1e-12, rtol=0)
        again = answer(m, 'T27')
        assert again.repeat and again.header == 'B'
        assert (again.payload, again.status, again.level) == (following.payload, following.status, 6)
        assert again.stream_sample == following.stream_sample+round(1.25*FS)
        assert key(again) in cache
        assert not np.allclose(cache[key(again)], cache[key(following)])
        next_packet = answer(m, 'X27', True)
        assert next_packet.kind == Kind.NORMAL and next_packet.level == 6 and not next_packet.repeat
        assert next_packet.stream_sample == again.stream_sample+round(1.25*FS)
        assert next_packet.payload == source[len(first.payload)+84:len(first.payload)+168]
        assert arq.tx_acked_bytes == len(first.payload)+84


def test_normal_long_option_defaults_on_and_can_revert_to_sl4():
    # Row 9/rule 4 supports SL4 -> normal long, on by default so flights
    # test it. Stock acceptance of our constructed waveform is untested on air.
    parser = onair.build_parser()
    assert parser.parse_args([]).p4_normal_long is True
    assert parser.parse_args(['--p4-normal-long']).p4_normal_long is True
    assert parser.parse_args(['--no-p4-normal-long']).p4_normal_long is False
    option = next(a for a in parser._actions if a.dest == 'p4_normal_long')
    assert 'on by default' in option.help and '--no-p4-normal-long reverts to SL4' in option.help
