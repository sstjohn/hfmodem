# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The request phase of the PACTOR-3 entry runs on from PACTOR-1.

The entry is the packet after the one the grant answered: the next counter and
the opposite header phase. `Called` is the station that grants. With `compares`
it reads only the phase it expects next, across the change of protocol;
without, it goes by the counter alone.
"""
import dataclasses

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p3frame, pactor1, pactor2, rxfront
from hfmodem.shrike.ptc import PtcHost
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.p3_arq_support import Keyed, cs_event, grant
from hfmodem.tests.shrike.test_answer_grant import _announce, _answering

MESSAGE = b"the queued message, in order and once"


class Air(Keyed):
    """The last packet keyed, with the phase its header carries."""

    def send_p1_packet(self, payload, baud, seq, *, header, **kw):
        self._packet(payload)
        self.last = seq, int(header == pactor1.DATA_HEADER), bytes(payload)

    def send_packet(self, sl, payload, status, breakin=False):
        self._packet(payload)
        self.last = status & 3, self.host.arq.p3_tx_request(status), bytes(payload)
        self.requests.append(self.last[1])

    def send_p3_terminal(self, header_bit):
        self.terminals.append(header_bit)
        return 0


class Called:
    def __init__(self, p1, *, compares, word=0):
        self.seq, self.phase, payload = p1
        self.delivered = bytearray(payload)
        self.compares, self.word, self.entered = compares, word ^ 1, False

    def answer(self, packet):
        seq, phase, payload = packet
        if phase != self.phase if self.compares else seq != self.seq:
            self.seq, self.phase = seq, phase
            self.delivered += payload
            self.entered = True
            self.word ^= 1
        return cs_event(self.word, Protocol.PACTOR3) if self.entered else grant()


def announced(*, drop=False, packets=1):
    """A caller whose last PACTOR-1 packet the peer is about to grant behind."""
    air = Air()
    air.requests, air.terminals = [], []
    host = PtcHost(peer=air, mycall="W9SSJ")
    host.p1_grant_only = True
    host.arq.on_host_connect("W9SSJ", "WS8EOC")
    host.on_rx_event(cs_event(pactor1.CS_ACK_A if drop else pactor1.CS_SPEED))
    host.tick()
    if drop:
        host.on_rx_event(cs_event(pactor1.CS_SPEED))
        host.tick()
    host.arq.on_host_data(MESSAGE)
    for n in range(1, packets):
        host.on_rx_event(cs_event(pactor1.CS_ACK_A if n & 1 else pactor1.CS_ACK_B))
        host.tick()
    assert host.p1_baud == 100 and air.last[0] == packets
    return host, air


def run(host, air, called, *, lose=0, cycles=60):
    """Carry the link until the message is across, losing the first `lose` answers
    to an entry the peer has read."""
    host.on_rx_event(grant())
    host.tick()
    for _ in range(cycles):
        event = called.answer(air.last)
        if event.cs is not None and lose:
            lose -= 1
        else:
            host.on_rx_event(event)
        host.tick()
        if bytes(called.delivered).endswith(MESSAGE) and not host.arq._outbuf:
            break
    return bytes(called.delivered)


@pytest.mark.parametrize("drop,packets,header,first", [
    (False, 1, 1, 0), (True, 1, 0, 1), (False, 2, 0, 1), (False, 3, 1, 0)])
def test_the_entry_reads_as_new_behind_the_last_pactor1_packet(drop, packets, header, first):
    host, air = announced(drop=drop, packets=packets)
    assert air.last[1] == header
    host.on_rx_event(grant())
    host.tick()
    assert air.requests == [first]


@pytest.mark.parametrize("drop,requests", [
    (False, [0] * 8 + [1, 1] + [0] * 8 + [1]), (True, [1] * 8 + [0, 0] + [1] * 8 + [0])])
def test_a_long_run_of_grants_tries_the_other_phase_on_the_same_counter(drop, requests):
    host, air = announced(drop=drop)
    for _ in requests:
        host.on_rx_event(grant())
        host.tick()
        assert air.last[0] == 2
    assert air.requests == requests


def test_a_fade_on_the_other_phase_returns_to_the_entrys_own():
    host, air = announced()
    for _ in range(9):
        host.on_rx_event(grant())
        host.tick()
    assert air.requests[-1] == 1
    for _ in range(25):
        host.tick()
    assert air.requests[8:] == [1, 1] + [0] * 24


def test_silence_does_not_change_the_form():
    host, air = announced()
    host.on_rx_event(grant())
    host.tick()
    for _ in range(20):
        host.tick()
    assert len(air.requests) >= 20 and set(air.requests) == {0}


@pytest.mark.parametrize("lose", [0, 1, 2])
@pytest.mark.parametrize("compares", [True, False], ids=["compares", "ignores"])
@pytest.mark.parametrize("drop,word", [(False, 0), (True, 0), (True, 1)])
def test_what_follows_the_entry_is_delivered_once(drop, compares, word, lose):
    host, air = announced(drop=drop)
    called = Called(air.last, compares=compares, word=word)
    start = bytes(called.delivered)
    assert run(host, air, called, lose=lose) == start + MESSAGE
    assert host.protocol is Protocol.PACTOR3


@pytest.mark.parametrize("word", [0, 1])
@pytest.mark.parametrize("lose", [0, 1])
@pytest.mark.parametrize("compares", [True, False], ids=["compares", "ignores"])
@pytest.mark.parametrize("unread", [8, 9, 10, 11])
def test_the_second_form_is_followed_the_same_way(unread, compares, lose, word):
    host, air = announced()
    called = Called(air.last, compares=compares, word=word)
    start = bytes(called.delivered)
    for _ in range(unread):
        host.on_rx_event(grant())
        host.tick()
    # Whatever the peer compares with, it takes the copy now on the air.
    called.phase = air.last[1] ^ 1
    assert run(host, air, called, lose=lose) == start + MESSAGE


@pytest.mark.parametrize("drop", [False, True], ids=["always-100", "drop"])
@pytest.mark.parametrize("gear,opens", [(arq.CS_SPEED_UP, 3), (arq.CS_NAK, 5)])
def test_a_gear_word_on_the_entry_opens_the_next_packet_at_its_level(drop, gear, opens):
    host, air = announced(drop=drop)

    def answered(word):
        host.on_rx_event(cs_event(word, Protocol.PACTOR3))
        host.tick()
        return host.arq._inflight.sl, *air.last[:2]

    host.on_rx_event(grant())
    host.tick()
    entry = air.last[1]
    assert answered(gear) == (opens, 3, entry ^ 1)
    # The word again: unread, and still awaited at that level.
    assert answered(gear) == (opens, 3, entry ^ 1)
    # CS1 is the entry's own word: the same packet, one level lower.
    assert answered(0) == (opens - 1, 3, entry ^ 1)
    # CS2 takes it.
    assert answered(1)[1:] == (0, entry)


def test_an_unread_opening_comes_down_to_the_entry_level_with_the_peer():
    """The words 14 stations gave to this packet when it was not read at SL3."""
    host, air = announced()
    host.arq.drop_waiting()
    host.arq._outbuf.clear()
    host.on_rx_event(grant())
    host.tick()
    flown = []
    for word in (3, 3, 3, 3, 3, 3, 0, 4):
        host.on_rx_event(cs_event(word, Protocol.PACTOR3))
        host.tick()
        flown.append((host.arq._inflight.sl, air.last[0]))
    assert flown == [(3, 3)] * 6 + [(2, 3), (1, 3)]
    assert host.arq.state is arq.State.CONNECTED


def test_an_entry_answered_cs4_takes_cs2_at_once():
    host, air = announced(drop=True)
    host.on_rx_event(grant())
    host.tick()
    for word, seq in ((arq.CS_SPEED_UP, 3), (1, 0), (1, 0), (0, 1)):
        host.on_rx_event(cs_event(word, Protocol.PACTOR3))
        host.tick()
        assert air.last[0] == seq


@pytest.mark.parametrize("phase", [0, 1])
def test_the_header_words_are_the_two_a_called_station_looks_for(phase):
    """`1871374F` follows header AA and `FC06F047` follows 55, two bits a symbol
    from the low end, on the diagonals."""
    word = (0x1871374F, 0xFC06F047)[phase]
    dibits = np.array([word >> 2 * n & 3 for n in range(16)])
    symbols = p3frame.VARIABLE_TEMPLATES[p3frame.variable_header(1, request_status=bool(phase))]
    mapping = dict(zip(dibits, symbols))
    assert len(mapping) == 4 and all(mapping[d] == z for d, z in zip(dibits, symbols))


@pytest.mark.parametrize("drop,flag", [(False, 0), (True, 1)])
def test_the_pactor2_entry_marker_carries_the_same_phase(tmp_path, monkeypatch, drop, flag):
    host, air = announced(drop=drop)
    host.p2_grant_6a9 = True
    markers = []
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.04)
    tx.attach(host)
    monkeypatch.setattr(pactor2, "data_burst", lambda field, path, *, swapped, k: markers.append(k)
                        or np.zeros(64))
    monkeypatch.setattr(tx, "_tx_p2", lambda *a, **kw: None)
    host.on_rx_event(dataclasses.replace(grant(), spare=pactor1.CS_6A9))
    assert host.protocol is Protocol.PACTOR2
    tx.send_p2_entry_packet(b"", 2)
    tx._p2_burst(pactor2.PATHS[0], b"x", 3)
    assert markers == [flag, flag ^ 1]


@pytest.mark.parametrize("order", [(0, 0), (1, 1), (0, 1), (1, 0)])
def test_our_called_station_takes_either_form_and_delivers_it_once(tmp_path, order):
    tx = onair.RadioTx(transmit=False, outdir=tmp_path, settle=.04)
    host, keys = _answering()
    _announce(host, 0x31)
    for n, request in enumerate(order):
        audio, _ = tx._entry_burst(1, b"HELLO", 0x02, False, request)
        event = rxfront.decode_expected_packet(np.pad(audio, 4800))
        assert event is not None and event.packet[3]
        host.on_rx_event(event)
        host.tick()
        assert host.protocol is Protocol.PACTOR3
    assert bytes(host.channel(host.ptchn).rx).count(b"HELLO") == 1


@pytest.mark.parametrize("compares", [True, False], ids=["compares", "ignores"])
@pytest.mark.parametrize("drop", [False, True], ids=["always-100", "drop"])
def test_a_close_in_the_first_turn_goes_on_with_the_same_phase(drop, compares):
    host, air = announced(drop=drop)
    called = Called(air.last, compares=compares)
    run(host, air, called)
    host.p3_qrt_confirm = True
    host.arq.on_host_disconnect()
    for _ in range(12):
        host.on_rx_event(called.answer(air.last))
        host.tick()
        if air.terminals:
            break
    assert air.terminals == [air.last[1] ^ 1]
    host.on_rx_event(cs_event(called.word, Protocol.PACTOR3))        # the QRT's own word
    assert host.arq.state is arq.State.DISCONNECTING
    host.on_rx_event(cs_event(called.word ^ 1, Protocol.PACTOR3))
    assert host.arq.state in (arq.State.DISCONNECTED, arq.State.LISTENING)
