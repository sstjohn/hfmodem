# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_chirp_turn_1213 import whole
from hfmodem.tests.shrike.test_p4turn import FS, machine, word


def answer(m, name, partial=False):
    packet = m.last
    at = packet.stream_sample + round(m.t[packet.kind] * FS)
    if partial:
        reg = word(name, at, partial=True, responds_to=packet.stream_sample)
        m.observe(reg, now=at + round(.215 * FS))
        following = m.keyed()
        whole(m, reg, name, keyed=following)
    else:
        m.observe(word(name, at, responds_to=packet.stream_sample),
                  now=at + round(.250 * FS))
        following = m.keyed()
    return following


@pytest.mark.parametrize('partial', [False, True])
def test_row15_t27_to_a_first_body_steps_up_then_lowers_after_two_copies(partial):
    # Class B, row 15 / rule 4: no SCS sender tape covers body T27. Taped T27
    # to a short-class packet draws the next short form up (k0003 1486.810
    # -> 1488.061, S2 4.362 -> 5.610), so c1 is S1 88.680's SL6 short above
    # row 13's SL5; VE3KPG-40 12-17 15:36Z and 12-18 16:42Z never read the
    # long. Rule 2: the same T27 again repeats it on B (S2 5.610 -> 6.840).
    # Stock keys a form twice, then lowers it at its counter (S2
    # 67.460-74.960); a normal short's descent is announced behind v8.
    m, arq = machine(data='long', normal_long=True, breakin='stock')
    source = b'A' * 31 + b'B' * 40 + b'C' * 80
    arq.on_host_data(source)
    m._heard = 'V27'
    m._data(round(64.938 * FS), kind=Kind.BODY)
    first = m.keyed()
    keys = p4waveforms.reachable_keys(m)
    following = answer(m, 'T27', partial)
    assert (following.kind, following.level, following.status, following.payload, following.repeat) == (
        Kind.NORMAL, 6, 1, source[31:115], False)
    assert following.stream_sample == first.stream_sample + round(1.25 * FS)
    assert arq.tx_acked_bytes == 31 and m.outbox.inflight == source[31:115]
    assert p4waveforms.cache_key(following.kind, payload=following.payload,
                                status=following.status, level=6) in keys
    repeat = answer(m, 'T27')
    assert (repeat.kind, repeat.level, repeat.status, repeat.payload, repeat.header, repeat.repeat) == (
        Kind.NORMAL, 6, 1, source[31:115], 'B', True)
    assert repeat.stream_sample == following.stream_sample + round(1.25 * FS)
    lower = answer(m, 'T27')
    assert (lower.kind, lower.value, lower.header, lower.repeat) == (Kind.SHORT, 8, 'A', False)
    assert lower.stream_sample == repeat.stream_sample + round(1.25 * FS)
    assert arq.tx_acked_bytes == 31 and m.counter == 1


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('form,level,up', [
    ('chirp', None, 2), ('long', 2, 3), ('long', 3, 4), ('long', 4, 4),
    ('body', None, 6),
])
def test_rule04_no_new_data_in_the_old_form_after_t27(form, level, up, partial):
    # Row 9/rule 4: S2 86.210 -> 89.962, k0003 1506.488 -> 1510.238.
    # Class B, row 17: no SCS sender tape backs the former SL5-long pin.
    # The default is S1 88.680's SL6 short pending the probe;
    # WS8EOC 15:15Z refused the direct long. This pins only that default.
    # Chirp -> SL2 has no tape.
    m, arq = machine(data=form, normal_long=form == 'body', breakin='stock')
    source = b'A' * 600
    arq.on_host_data(source)
    m._first_data = False
    m._heard = 'X27'
    if level is not None:
        m.long_level = level
    m._data(10 * FS)
    first = m.keyed()
    following = answer(m, 'T27', partial)
    size = 40 if up == 2 else 69 if up == 3 else 141 if up == 4 else 84
    kind, status = (Kind.NORMAL, 1) if form == 'body' else (Kind.LONG, 0x61)
    assert (following.kind, following.level, following.status, following.payload,
            following.repeat) == (kind, up, status,
                                  source[len(first.payload):len(first.payload) + size], False)
    assert following.stream_sample == first.stream_sample + round((1.25 if form == 'body' else 3.75) * FS)
    assert arq.tx_acked_bytes == len(first.payload)
    repeated = answer(m, 'T27')
    assert (repeated.kind, repeated.level, repeated.status, repeated.payload, repeated.repeat) == (
        following.kind, up, following.status, following.payload, True)
    # Row 7 (18/18), S2 67.460-71.210: held T27 keys a long again in its
    # form; Z27 alone lowers it. A normal short's descent goes behind
    # announcing shorts, which supply the counter (S1 0x01 normal ->
    # protocol-0 c3 behind v8/v59).
    for k in range(12):
        later = answer(m, 'T27')
        if form != 'body':
            assert (later.kind, later.level, later.status, later.payload, later.repeat) == (
                Kind.LONG, up, following.status, following.payload, True)
        elif k == 0:
            assert (later.kind, later.level) != (following.kind, following.level)
        assert later.kind == Kind.SHORT or following.payload.startswith(later.payload)
        assert arq.tx_acked_bytes == len(first.payload)


@pytest.mark.parametrize('form,level,up', [('chirp', None, 2), ('long', 2, 3), ('long', 3, 4), ('long', 4, 4)])
@pytest.mark.parametrize('source', [b'A' * 600, b'FQ\r'])
def test_rule04_the_stepped_up_packet_is_reachable_before_t27(form, level, up, source):
    m, arq = machine(data=form, breakin='stock')
    arq.on_host_data(source)
    m._first_data = False
    m._heard = 'X27'
    if level is not None:
        m.long_level = level
    m._data(10 * FS)
    first = m.keyed()
    keys = p4waveforms.reachable_keys(m)
    before = arq.tx_acked_bytes
    following = answer(m, 'T27', True)
    # Class B, rule 6: with FQ\r taken whole, the next packet is the empty
    # offer, keyed in the form the run is in (N5TRS-20 12-16 433.371 SL8,
    # WS8EOC-80 12-17 479.655 SL6, WS8EOC-80 11-06 37.258 SL4).
    assert following.kind == Kind.LONG and following.level == up
    assert following.payload or following.status & 0x60 == 0x40
    assert p4waveforms.cache_key(following.kind, payload=following.payload,
                                status=following.status, level=up) in keys
    assert before == 0 and arq.tx_acked_bytes == len(first.payload)
