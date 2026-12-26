# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.tests.shrike import test_p4_k4msu_0528_1216 as flight
from hfmodem.tests.shrike import test_p4_reference_twins_1208 as twins


@pytest.mark.parametrize('arm', ['preset', 'flight', 'late'])
@pytest.mark.parametrize('scenario,counter', [
    ('caller', 1472.786), ('n9vc', 1481.811), ('n9vc-late-bytes', 1481.811)])
def test_recorded_counter_branch_keeps_its_keys_and_our_empty_queue_choice(scenario, counter, arm):
    # Row 22: k0003's counters are recorded output; S2 112.733/119.910
    # and K4MSU 05:28Z keep our empty-queue V27 choice independent of them.
    keys = twins.play(scenario, arm)
    assert len(keys.stock) == len(keys.choices) == 1
    stock, choice = keys.stock[0], keys.choices[0]
    assert stock == twins.on_tape(scenario, counter)
    assert (choice.kind, choice.word) == ('word', 'V27')
    assert choice.t == pytest.approx(counter, abs=.005)
    assert twins.slot(keys, counter) is None
    if scenario == 'caller':
        assert stock.kind == 'body' and stock.status is None
        for onset, expected in ((1473.71, 'V27'), (1474.961, 'X27'), (1476.211, 'U27')):
            got, want = twins.answered(scenario, arm, onset)
            assert got is not None and got.word == want.word == expected
    else:
        assert (stock.kind, stock.status, stock.payload) == ('body', 0x40, b'\x1e' * 31)
        # Rows 18-20/26/29: the caller's V27 1482.737 grants the
        # recorded counter; v13..v10 and the c0 normal retain their slots.
        assert twins.on_tape('caller', 1482.737).word == 'V27'
        # Our late bytes are announced behind v11, where N9VC had none.
        late = scenario == 'n9vc-late-bytes'
        for onset in (1483.06, 1484.31, 1485.56) + (() if late else (1486.81, 1488.061)):
            got, want = twins.slot(keys, onset), twins.on_tape(scenario, onset)
            assert got is not None
            assert (got.kind, got.value, got.header, got.status, got.payload) == (
                want.kind, want.value, want.header, want.status,
                b'' if want.kind == 'normal' else want.payload)
            assert got.t == pytest.approx(want.t, abs=.005)
        for onset in (1488.986, 1490.237):
            got, want = twins.answered(scenario, arm, onset)
            assert got is not None and got.word == want.word
    assert not keys.refused


@pytest.mark.parametrize('queued', [False, True])
def test_k4msu_recorded_request_keeps_v27_and_the_queued_counter_control(queued):
    # Row 22, K4MSU-80 12-16 05:28Z: the checked empty request after
    # our offering long grants with V27 unless application bytes wait.
    turn, queue, payload = flight.offered(queued)
    due = flight.request().stream_sample + flight.n(.925)
    got = turn.decide(due - turn.lead)
    assert got.stream_sample == due
    assert queue.tx_acked_bytes == len(payload)
    if queued:
        assert (got.kind, got.status, got.payload, got.state) == (
            Kind.BODY, 0x40, b'', State.ISS_GRANT)
        assert bytes(queue._outbuf) == b'FS Y\r'
    else:
        assert (got.kind, got.word, got.purpose) == (Kind.WORD, 'V27', 'peer-grant')
        assert not turn._bytes_waiting()
