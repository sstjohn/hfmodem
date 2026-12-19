# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A refused or unanswered form keeps its bytes and goes again one form down.

Four recorded stock sessions show the sender's side: S1 (VE3KPG, 2026-10-02
22:17Z), S2 (3593.5 kHz, 2026-11-28 04:52Z), S3 (3595.0 kHz, 2026-11-06
04:43Z) and S4 (N9VC, 2026-10-02 21:46Z)."""
import pytest

from hfmodem.shrike import p4waveforms
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import LONG_BYTES, State, announced, announcing, short_counter
from hfmodem.tests.shrike.test_p4turn import FS, machine, word
from hfmodem.tests.shrike.test_p4turn_long_1110 import taking

TEXT = bytes(range(0x30, 0x7b)) * 4
CAMP = bytes.fromhex('5b4250512d362e302e32352e312d4232465749484a4d245d0d0d6465204e3956433e0d')


def answer(m, name):
    at = m.last.stream_sample + round((3.4 if m.last.kind in (Kind.LONG, Kind.CHIRP) else .92) * FS)
    m.observe(word(name, at, responds_to=m.last.stream_sample), now=at + round(.245 * FS))
    return m.keyed()


def silent(m):
    m.silence(m._own_slot() - m.lead)
    return m.keyed()


def sending(**knobs):
    m, a = machine(**knobs)
    a.on_host_data(TEXT)
    m.start(0)
    return m, a, m.keyed()


def normal_short():
    m, a = machine(data='body')
    a.on_host_data(TEXT)
    m._begin_data_turn(0)
    m.keyed()
    return m, a, answer(m, 'X27')


def long(m, level, counter):
    for value, name in zip(m.ladder, ('X27',) * (len(m.ladder) - 1) + ('U27',)):
        assert m.last.value == value
        answer(m, name)
    assert (m.last.kind, m.last.level, m.last.status & 3) == (Kind.LONG, level, counter)
    return m.last


def test_values_from_48_name_the_form_and_the_counter():
    assert [announced(v) for v in (48, 53, 59, 60)] == [2, Kind.CHIRP, 4, 3]
    assert all(announcing(announced(v), short_counter(v)) == v for v in range(48, 64))
    assert announced(13) is None


def test_a_refused_normal_short_goes_again_as_an_sl4_long_behind_v8_and_v59():
    """S1 90.850-95.849: c1 normal short, X27, the same short, Z27, v8 (X27),
    v59 (U27), then an SF8 long c3 whose first 40 bytes are the short's."""
    m, a, c1 = normal_short()
    assert (c1.kind, c1.status, c1.payload) == (Kind.NORMAL, 1, TEXT[31:71])
    assert answer(m, 'X27').payload == c1.payload
    down = answer(m, 'Z27')
    assert (down.kind, down.value, down.header) == (Kind.SHORT, 8, 'A')
    assert bytes(a._outbuf).startswith(c1.payload) and not m.outbox.inflight
    assert (answer(m, 'X27').value, m.last.header) == (59, 'A')
    sf8 = answer(m, 'U27')
    assert (sf8.kind, sf8.level, sf8.status & 3) == (Kind.LONG, 4, 3)
    assert sf8.payload == TEXT[31:31 + LONG_BYTES[4]]
    assert m.close_context is None and m.state == State.ISS_DATA
    after = answer(m, 'X27')
    assert (after.kind, after.level, after.status & 3) == (Kind.LONG, 4, 0)
    assert after.payload == TEXT[31 + LONG_BYTES[4]:][:LONG_BYTES[4]]


@pytest.mark.parametrize('refused', range(4))
def test_the_step_down_from_a_normal_short_follows_the_refused_counter(refused):
    """Only a refused c1 is on tape (S1 93.350-95.849: v8 at counter 2, v59 at
    counter 3, long c3). For c0, c2 and c3 the corpus is silent; they follow
    the rule every taped short does: a short's counter is (2 - value) mod 4,
    the first short stands one past the refused packet, and the announcing
    short and its long two past it."""
    m, a, packet = normal_short()
    while packet.status & 3 != refused:
        packet = answer(m, taking(m))
    first, second = answer(m, 'Z27'), answer(m, 'X27')
    sf8 = answer(m, 'U27')
    assert 8 <= first.value <= 11 and short_counter(first.value) == (refused + 1) % 4
    assert 56 <= second.value <= 59 and short_counter(second.value) == (refused + 2) % 4
    assert (sf8.kind, sf8.level, sf8.status & 3) == (Kind.LONG, 4, (refused + 2) % 4)
    assert sf8.payload.startswith(packet.payload)
    if refused == 1:
        assert (first.value, second.value) == (8, 59)


@pytest.mark.parametrize('refused', range(4))
def test_an_unanswered_step_down_short_never_announces_the_last_acknowledged_counter(refused):
    """Class B / CUTCOUNT: S1 row 12 fixes v8/c2 -> v59/c3.
    No tape shows an unanswered v8; spending A/B extends that planned pair,
    including c+2, instead of applying the unrelated v13 -> SL2 descent."""
    m, a, packet = normal_short()
    while packet.status & 3 != refused:
        packet = answer(m, taking(m))
    first = answer(m, 'Z27')
    assert (silent(m).value, m.last.header) == (first.value, 'B')
    announce = silent(m)
    counter = (refused + 2) % 4
    assert (announce.value, announce.header) == (announcing(4, counter), 'A')
    sl4 = answer(m, 'U27')
    assert (sl4.kind, sl4.level, sl4.status) == (Kind.LONG, 4, counter)
    assert counter != (refused - 1) % 4 and sl4.payload.startswith(packet.payload)


def test_the_step_down_shorts_keep_our_own_raster():
    m, _, c1 = normal_short()
    keys = [c1, answer(m, 'Z27'), answer(m, 'X27'), answer(m, 'U27')]
    assert [b.stream_sample - a.stream_sample for a, b in zip(keys, keys[1:])] == [round(1.25 * FS)] * 3


def test_a_normal_short_nobody_answers_announces_its_step_down_when_its_repeats_are_spent():
    m, a, c1 = normal_short()
    # Class B, FAILDOWN: three copies spend
    # the form. Row 12 lowers it behind v8 and v59 (S1 93.350-95.849);
    # VE3KPG answered unannounced SL4 longs Z27 (12-19 05:19Z, 06:08Z).
    for _ in range(2):
        assert silent(m).payload == c1.payload
    down = silent(m)
    assert (down.kind, down.value, down.header) == (Kind.SHORT, 8, 'A')
    assert m.close_context is None and not m.outbox.inflight
    assert bytes(a._outbuf) == TEXT[31:]
    assert answer(m, 'V27').value == 59
    sl4 = answer(m, 'U27')
    assert (sl4.kind, sl4.level, sl4.status & 3) == (Kind.LONG, 4, 3)
    assert sl4.payload == TEXT[31:31 + LONG_BYTES[4]] and a.tx_acked_bytes == 31


def test_a_refused_v60_is_keyed_again_then_gives_way_to_v48_and_an_sl2_long():
    """S3 0.610-5.600: v13 (X27), v60/A (Z27), v60/B (Z27), v48/A (U27), then
    a 40-byte SF-16 long c2."""
    m, a, v13 = sending(data='long')
    assert v13.value == 13
    assert (answer(m, 'X27').value, m.last.header) == (60, 'A')
    assert (answer(m, 'Z27').value, m.last.header) == (60, 'B')
    assert (answer(m, 'Z27').value, m.last.header) == (48, 'A')
    sl2 = answer(m, 'U27')
    assert (sl2.kind, sl2.level, sl2.status & 3) == (Kind.LONG, 2, 2)
    assert sl2.payload == TEXT[:LONG_BYTES[2]]


def test_a_rung_answered_with_the_same_word_is_keyed_again_and_not_stepped_down():
    """S2 10.282: a v60 answered with the word before it is keyed again on
    header B. The same word to B is no answer either, and the rung gives way
    to the one below (mon 4000.717-4004.449: v13 A and B drew V27, then v49)."""
    m, a, _ = sending(data='long')
    answer(m, 'X27')
    assert (answer(m, 'X27').value, m.last.header) == (60, 'B')
    assert (answer(m, 'X27').value, m.last.header) == (48, 'A')


def test_a_refused_sf8_long_goes_again_as_an_sl3_long_at_its_counter_with_no_short():
    """S2 74.960-86.210: SF8 long c1 held, its repeat Z27, SF-16 long c1 with
    the same first 69 bytes, X27, then a new SF-16 long c2."""
    m, a, _ = sending(data='long', long_level=4)
    sf8 = long(m, 4, 0)
    again = answer(m, 'U27')
    assert again.repeat and again.payload == sf8.payload
    sl3 = answer(m, 'Z27')
    assert (sl3.kind, sl3.level, sl3.status & 3) == (Kind.LONG, 3, sf8.status & 3)
    assert sl3.stream_sample - again.stream_sample == round(3.75 * FS)
    assert sl3.payload == sf8.payload[:LONG_BYTES[3]] and not sl3.repeat
    after = answer(m, 'X27')
    assert (after.kind, after.level, after.status & 3) == (Kind.LONG, 3, (sf8.status + 1) & 3)
    assert after.payload == TEXT[LONG_BYTES[3]:2 * LONG_BYTES[3]]


def unanswered(text):
    m, a = machine(data='long')
    a.on_host_data(text)
    # Class B / CUTCOUNT: seed the taped SL3 c2/0x42 field directly;
    # the old configured c0 ladder did not reproduce this tape's counter.
    m._first_data, m.counter = False, 2
    m._data(round(921.869*FS))
    sl3 = m.keyed()
    return m, sl3, [sl3] + [silent(m) for _ in range(8)]


def test_a_long_nobody_answers_goes_three_in_each_form_and_then_as_chirps():
    """Camp seg-0029 921.869-944.400: 35 bytes as an SL3 long twice, an SL2
    long twice and the first 22 of them as a chirp three times, all c2 and
    3.72-3.79 s apart, with no short between and nothing heard in answer."""
    m, sl3, keys = unanswered(CAMP)
    # Class B, FAILDOWN, row 11/rule 4:
    # k0029's two-copy observation did not establish a silence timer.
    counter = sl3.status & 3
    assert counter == 2
    assert [(k.kind, k.level) for k in keys] == (
        [(Kind.LONG, 3)] * 3 + [(Kind.LONG, 2)] * 3 + [(Kind.CHIRP, None)] * 3)
    assert [k.status & 3 for k in keys] == [counter] * 9
    assert [b.stream_sample - a.stream_sample for a, b in zip(keys, keys[1:])] == [round(3.75 * FS)] * 8
    # Class B, CRC-valid camp fields at 921.869/929.369/936.900:
    # a truncated offer loses 0x40 and never acquires the chirp default 0x60.
    assert [k.status for k in keys] == [0x42] * 6 + [0x02] * 3
    assert [k.payload for k in keys] == [CAMP] * 6 + [CAMP[:22]] * 3
    assert [k.repeat for k in keys] == [False, True, True] * 3
    assert m.close_context is None and m.outbox.inflight == CAMP[:22]


def test_the_chirps_behind_an_unanswered_long_carry_the_tapes_status():
    # CUTCOUNT resolves the old strict xfail: the prefix of a 0x42 offer
    # is not final, and retains c2/ordinary status as at seg-0029 936.900.
    m, sl3, keys = unanswered(CAMP)
    assert sl3.status == 0x42 and keys[6].status == 0x02


def test_a_long_answered_with_another_word_is_not_stepped_down_by_it():
    """A word that is not the acknowledgement asks for the long again
    (w0913: U27 between two bit-identical SL3 longs)."""
    m, a, _ = sending(data='long')
    sl3 = long(m, 3, 0)
    # Class B, FAILDOWN, rows 7/11:
    # two repeats retain w0913's form; a third unchanged U27 spends it.
    for _ in range(2):
        again = answer(m, 'U27')
        assert (again.level, again.payload, again.repeat) == (3, sl3.payload, True)
    lower = answer(m, 'U27')
    assert (lower.kind, lower.level, lower.status, lower.payload, lower.repeat) == (
        Kind.LONG, 2, sl3.status, sl3.payload[:40], False)


def test_an_unanswered_v13_walks_to_v49_v53_and_chirps():
    """S4 82.540-93.800: v13 with no answer heard, v49/A, v49/B, v53/A, then a
    c1 chirp and the same chirp again; o0802 1717.410 keys v13 A then B."""
    m, a, v13 = sending(data='long')
    # Row 3, mon 4005.717/4006.949: unchanged or absent words leave
    # both v53/A and v53/B untaken before the first chirp.
    walk = [v13] + [silent(m) for _ in range(5)]
    assert [(p.value, p.header) for p in walk] == [(13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B')]
    chirp = silent(m)
    assert (chirp.kind, chirp.status, chirp.payload) == (Kind.CHIRP, 0x61, TEXT[:22])
    assert chirp.stream_sample - walk[-1].stream_sample == round(1.25 * FS)
    again = silent(m)
    assert (again.kind, again.payload, again.repeat) == (Kind.CHIRP, chirp.payload, True)
    assert again.stream_sample - chirp.stream_sample == round(3.75 * FS)
    assert (answer(m, 'X27').status, m.last.payload) == (0x62, TEXT[22:44])


def test_the_chirp_floor_budget_retains_source_until_the_no_decode_limit():
    m, a, v13 = sending(data='long')
    # Row 3, mon 4005.717/4006.949: spend both v53 headers first.
    for _ in range(6):
        silent(m)
    # Class B, rows 7/34: thirty is the floor policy;
    # D's twelve never established a stock exhaustion count.
    for _ in range(29):
        assert (silent(m).kind, m.close_context) == (Kind.CHIRP, None)
    # QUIET: a local cap supplies no close authority without the driver's
    # no-decode limit; no stock tape establishes a budget-only close.
    held = silent(m)
    assert (held.kind, held.status, held.payload, held.state, held.repeat) == (
        Kind.CHIRP, 0x61, TEXT[:22], State.ISS_DATA, True)
    assert m.retry_budget() == (29, 30) and m.exhausted_hold is not None
    assert m.reason is None and m.close_context is None
    assert m.outbox.inflight == TEXT[:22] and bytes(a._outbuf) == TEXT[22:]
    assert a.tx_acked_bytes == 0


def test_the_next_turn_starts_in_the_configured_form_again():
    """S1 110.800: after its SF8 longs VE3KPG's next turn is in normal shorts."""
    m, a, c1 = normal_short()
    answer(m, 'Z27')
    assert (m.data_kind, m.long_level) == (Kind.LONG, 4)
    m._begin_data_turn(m._own_slot())
    assert (m.data_kind, m.long_level) == (Kind.BODY, 3)


@pytest.mark.parametrize('level', [3, 4])
def test_the_form_below_is_rendered_before_it_is_asked_for(level):
    m, a, _ = sending(data='long', long_level=level)
    sent = long(m, level, 0)
    reachable = p4waveforms.reachable_keys(m)
    assert p4waveforms.cache_key(Kind.SHORT, value=announcing(level - 1, sent.status & 3)) in reachable
    assert answer(m, 'Z27').repeat
    reachable = p4waveforms.reachable_keys(m)
    refused = answer(m, 'Z27')
    assert refused.level == level - 1
    assert p4waveforms.cache_key(refused.kind, refused.word, refused.value, refused.header,
                                 refused.payload, refused.status, refused.repeat,
                                 refused.chirp_slot, refused.level) in reachable


def test_the_chirp_below_an_sl2_long_is_rendered_before_silence_asks_for_it():
    m, a = machine(data='long', long_level=2)
    a.on_host_data(TEXT[:35])
    m.start(0)
    m.keyed()
    long(m, 2, 0)
    silent(m)
    # Class B, FAILDOWN, row 11/k0029:
    # the lower waveform is owed after the third copy, not the second.
    assert silent(m).level == 2
    reachable = p4waveforms.reachable_keys(m)
    chirp = silent(m)
    assert chirp.kind == Kind.CHIRP
    assert p4waveforms.cache_key(chirp.kind, chirp.word, chirp.value, chirp.header, chirp.payload,
                                 chirp.status, chirp.repeat, chirp.chirp_slot) in reachable


def test_an_announced_chirp_whose_slot_went_by_keys_its_rung_again_and_then_the_chirp():
    """WS8EOC-80 12-12 02:38Z: U27 to v53/B was confirmed after the chirp's
    slot was decided, the chirp went a short slot late, and the gateway's U27s
    stood at 128.186 + 3.425 + 3.75 n, inside our chirps. No tape shows a
    sender that announced a long and did not key it: the rung goes again with
    the other header and the chirp follows the answer to it."""
    m, a, v13 = sending(data='long')
    for _ in range(4):
        silent(m)
    v53 = m.last
    assert (v53.value, v53.header) == (53, 'A')
    at = v53.stream_sample + round(.92 * FS)
    m.observe(word('U27', at, responds_to=v53.stream_sample),
              now=v53.stream_sample + round(1.25 * FS) - m.lead + 1)
    again = m.keyed()
    assert (again.kind, again.value, again.header) == (Kind.SHORT, 53, 'B')
    assert again.stream_sample - v53.stream_sample == round(2.5 * FS)
    chirp = answer(m, 'X27')
    assert (chirp.kind, chirp.status, chirp.payload) == (Kind.CHIRP, 0x61, TEXT[:22])
    assert chirp.stream_sample - again.stream_sample == round(1.25 * FS)
