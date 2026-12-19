# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4turn import FS, machine

# VE3KPG-80 12-19 05:19Z, as keyed: the counter body at 43.792 and the tail
# its T27 at 44.717 sent up as an SL6 normal short.
BODY = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'
TAIL = b'PR: 61446702\r; VE3KPG DE W9SSJ (EN63BC)\rFC EM JRZOJH3TM5KA 11608 4193 0\rF> CB\r'
# VE3KPG-40 12-19 06:08Z, as keyed at 74.988 and 76.238; the bytes after the
# SL6 field are a stand-in for the rest of the compressed message.
BODY_40 = b'\x015W9SSJ PACTOR long test via VE'
FIELD_40 = (b'3KPG 2026-12-19 0608z\x000\x00\x02\xfa]-X-\x00\x00\xec\xfd~\x1c|mgc\xcd\x8b\xda\xeb'
            b'\xf4\xfc\x97nx}\xdf.g-\xd0\xf6\x80|p\xb0w\xdb\xca\xfe\x16\xef{N\xb2\x8f\x8bN\xba\xb6'
            b'\x94\xee%\xad\xa7\x80\x17\xf9\x18\x17')
REST_40 = b'tail' * 60


def gateway_word(name, at):
    return Observation(Kind.WORD, FS, 0, round(at * FS), round(at * FS), .24, 0, .9,
                       word=name, score=.99)


def sl6_trial(source, body, body_at, t27_at, partial):
    turn, queue = machine(data='long', normal_long=True, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    queue.on_host_data(compress.Supervisor().feed(source))
    assert bytes(queue._outbuf) == source
    turn._heard, turn._plain_heard = 'Y27', 'X27'
    turn._data(round(body_at * FS), kind=Kind.BODY)
    keyed = turn.keyed()
    assert (keyed.kind, keyed.status, keyed.payload) == (Kind.BODY, 0, body)
    trial = heard(turn, gateway_word('T27', t27_at), partial)
    assert (trial.kind, trial.level, trial.status & 3) == (Kind.NORMAL, 6, 1)
    assert queue.tx_acked_bytes == len(body)
    return turn, queue, trial


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_0519_held_t27_keys_the_sl6_trial_twice_then_announces_it_down(partial):
    # Two copies, then the form goes down (S1 90.850/92.100 -> 93.350; S2
    # 67.460-74.960; S3 1.850-4.350). This flight held SL6 c1 under T27 for
    # six copies (45.042-51.292), then keyed an unannounced c1 SL4 long at
    # 53.792 that VE3KPG answered Z27 at +3.425. Row 12 lowers a normal
    # short behind v8 and v59; the answers past 47.542 are S1's.
    turn, queue, trial = sl6_trial(BODY + TAIL, BODY, 43.792146, 44.717, partial)
    assert (trial.status, trial.payload) == (0x41, TAIL)

    again = heard(turn, gateway_word('T27', 45.967), partial)
    assert again.repeat and (again.kind, again.level, again.payload) == (Kind.NORMAL, 6, TAIL)

    v8 = heard(turn, gateway_word('T27', 47.217), partial)
    assert v8.stream_sample == round(47.542146 * FS)
    assert (v8.kind, v8.value, v8.header) == (Kind.SHORT, 8, 'A')
    assert queue.tx_acked_bytes == len(BODY)

    v59 = heard(turn, gateway_word('X27', 48.467), partial)
    assert (v59.kind, v59.value, v59.stream_sample) == (Kind.SHORT, 59, round(48.792146 * FS))
    sl4 = heard(turn, gateway_word('U27', 49.717), partial)
    assert sl4.stream_sample == round(50.042146 * FS)
    assert (sl4.kind, sl4.level, sl4.status, sl4.payload) == (Kind.LONG, 4, 0x43, TAIL)
    assert queue.tx_acked_bytes == len(BODY)
    following = heard(turn, gateway_word('X27', 53.467), partial)
    assert following.status & 3 == 0 and queue.tx_acked_bytes == len(BODY + TAIL)


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_0608_held_t27_walks_the_sl6_trial_down_in_shorts(partial):
    # VE3KPG-40 12-19 06:08Z held T27 from 75.912 to 80.912 while this
    # flight keyed SL6 c1 twice, SL5 c1 twice and an unannounced c1 SL4
    # long at 81.238, which drew Z27 at 84.662 (+3.424). Under the same
    # words the step-down goes v8 A/B, then v59 (row 12); with T27 still
    # held, A/B walks each rung to the one below (rows 3/46) and no long
    # or chirp goes before a U27.
    source = BODY_40 + FIELD_40 + REST_40
    turn, queue, trial = sl6_trial(source, BODY_40, 74.987917, 75.912, partial)
    assert (trial.stream_sample, trial.payload) == (round(76.237917 * FS), FIELD_40)
    taped = [77.163, 78.412, 79.662, 80.912]
    keys = [heard(turn, gateway_word('T27', at), partial) for at in taped]
    assert keys[0].repeat and (keys[0].kind, keys[0].level, keys[0].payload) == (
        Kind.NORMAL, 6, FIELD_40)
    assert [(k.kind, k.value, k.header) for k in keys[1:]] == [
        (Kind.SHORT, 8, 'A'), (Kind.SHORT, 8, 'B'), (Kind.SHORT, 59, 'A')]
    assert keys[-1].stream_sample == round(81.237917 * FS)
    walk = [heard(turn, gateway_word('T27', 82.162 + 1.25*k), partial) for k in range(7)]
    assert [(k.kind, k.value, k.header) for k in walk] == [
        (Kind.SHORT, value, header) for value, header in
        ((59, 'B'), (63, 'A'), (63, 'B'), (51, 'A'), (51, 'B'), (55, 'A'), (55, 'B'))]
    assert queue.tx_acked_bytes == len(BODY_40)
    assert turn.outbox.inflight + bytes(queue._outbuf) == FIELD_40 + REST_40
