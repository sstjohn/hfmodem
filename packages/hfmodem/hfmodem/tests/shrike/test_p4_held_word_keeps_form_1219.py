# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.shrike.p4observation import Kind
from hfmodem.tests.shrike.test_p4_t27_flights_1213 import heard
from hfmodem.tests.shrike.test_p4_walkdown_1219 import gateway_word
from hfmodem.tests.shrike.test_p4turn import FS, machine

SOURCE = bytes(range(256)) * 2
MORE = bytes(range(256)) * 4


def keyed_long(level, status, at, heard_word, source=SOURCE):
    turn, queue = machine(data='long', long_level=4, breakin='stock',
                          answer_offset=.925, long_answer_offset=3.425)
    turn.long_level = level
    queue.on_host_data(compress.Supervisor().feed(source))
    size = {4: 141, 6: 514}[level]
    payload = turn.outbox.transfer(size)
    turn.counter, turn._first_data, turn._heard = status & 3, False, heard_word
    turn._next = Proposal(Kind.LONG, round(at * FS), payload=payload, status=status,
                          state=State.ISS_DATA, level=level)
    return turn, queue, turn.keyed()


@pytest.mark.parametrize('partial', [False, True])
def test_ws8eoc_2239_held_x27_keeps_the_sl4_long_in_its_form(partial):
    # Rows 2/7 (18/18): the same word again keys the same packet, same form.
    # WS8EOC-40 12-19 22:39Z held X27 over SL4 c3 from 144.657; the flight
    # cut it to SL3 after three copies, unasked, and WS8EOC answered Z27 to
    # every copy from there down to the chirp.
    turn, queue, first = keyed_long(4, 0x63, 141.233, 'X27')
    copies = [heard(turn, gateway_word('X27', at), partial)
              for at in (144.657, 148.407, 152.157, 155.907, 159.657)]
    assert all((c.kind, c.level, c.status, c.payload) == (Kind.LONG, 4, 0x63, first.payload)
               for c in copies)
    assert queue.tx_acked_bytes == 0
    following = heard(turn, gateway_word('V27', 163.407), partial)
    assert queue.tx_acked_bytes == len(first.payload) and following.status & 3 == 0


@pytest.mark.parametrize('partial', [False, True])
def test_ve3kpg_2224_changed_u27_takes_the_0x02_sl6_long(partial):
    # VE3KPG-40 12-19 22:24Z: Z27, Z27 lowered SL7 c2 to SL6, and the recut
    # left bytes, so its status lost the offer: 0x02. U27 at 144.665 took it,
    # as B1 22:42.247's U27 took a 0x12 chirp, and VE3KPG kept U27 on twelve
    # copies (row 35b) while the flight held c2 and walked it to the chirp.
    turn, queue, first = keyed_long(6, 0x02, 141.240, 'Z27', MORE)
    following = heard(turn, gateway_word('U27', 144.665), partial)
    assert queue.tx_acked_bytes == len(first.payload)
    assert (following.kind, following.level, following.status & 3) == (Kind.LONG, 6, 3)
    assert following.stream_sample == round(144.990 * FS)
    wire = compress.Supervisor().feed(MORE)
    assert first.payload + following.payload == wire[:len(first.payload) + len(following.payload)]
    # The kept U27 (row 35b) takes nothing more: c3 goes again.
    again = heard(turn, gateway_word('U27', 148.415), partial)
    assert again.payload == following.payload and again.status == following.status
    assert queue.tx_acked_bytes == len(first.payload)


@pytest.mark.parametrize('status', [0x62, 0x42])
def test_u27_to_a_long_carrying_more_or_an_offer_takes_nothing(status):
    # mon 4008.223: a 0x61 chirp's U27 asks for it again.
    turn, queue, first = keyed_long(6, status, 141.240, 'Z27', MORE)
    again = heard(turn, gateway_word('U27', 144.665), False)
    assert queue.tx_acked_bytes == 0 and again.payload == first.payload
