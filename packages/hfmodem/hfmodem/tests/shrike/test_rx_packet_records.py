# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Each packet the peer's field reaches us in is a record for the console, decoded."""
from hfmodem.shrike import compress, spec
from hfmodem.tests.shrike.test_p1_link_rate_0923 import _packet, irs_at_200

#: NC3Z, 2026-12-12: a 200 Bd field of Huffman idle fill.
IDLE = b'\x0f\x8f\x87\xc7\xc3\xe3\xe1\xf1\xf0xx<<\x1e\x1e\x0f\x8f\x87\xc7\xc3'


def test_p1_packets_are_recorded_with_their_text_idle_fill_as_empty_and_a_repeat_as_one():
    host, _ = irs_at_200()
    records = []
    host.arq.rx_listener = records.append
    huffman = spec.DataType.HUFFMAN << 2
    host.on_rx_event(_packet(0x01 | huffman, 200, IDLE))
    host.arq.on_cycle()
    host.on_rx_event(_packet(0x01 | huffman, 200, IDLE))
    host.arq.on_cycle()
    host.on_rx_event(_packet(0x02, 200, compress.transparent(b'7 <AWQ>~#').ljust(20, b'\x1e')))
    host.arq.on_cycle()
    assert records == [record(1, 20, b''), record(1, 20, b'', repeat=True), record(2, 20, b'7 <AWQ>~#')]


def record(seq, size, text, *, recut=False, held=0, repeat=False):
    return dict(direction='rx', breakin=False, recut=recut, qrt=False, seq=seq, size=size,
                speed=f'P1 {100 if size <= 8 else 200} Bd', text=text, held=held, repeat=repeat)


def listening():
    host, _ = irs_at_200()
    records, delivered = [], bytearray()
    host.arq.rx_listener, host.deliver = records.append, delivered.extend
    return host, records, delivered


def send(host, seq, baud, field):
    host.on_rx_event(_packet(seq, baud, field))
    host.arq.on_cycle()


def test_a_200_to_100_bd_recut_narrates_only_what_reaches_the_host():
    host, records, delivered = listening()
    send(host, 1, 200, b'ABCDEFGHIJKLMNOPQRST')
    send(host, 1, 100, b'ABCDEFGH')
    send(host, 2, 100, b'IJKLMNOP')
    send(host, 3, 100, b'QRSTUVWX')
    assert delivered == b'ABCDEFGHIJKLMNOPQRSTUVWX'
    assert records == [record(1, 20, b'ABCDEFGHIJKLMNOPQRST'), record(1, 8, b'', repeat=True), record(2, 8, b'', held=8),
                       record(3, 8, b'UVWX', held=4)]


def test_a_speed_up_recut_narrates_the_characters_it_adds():
    host, records, delivered = listening()
    send(host, 1, 100, b'ABCDEFGH')
    send(host, 1, 200, b'ABCDEFGHIJKLMNOPQRST')
    assert delivered == b'ABCDEFGHIJKLMNOPQRST'
    assert records == [record(1, 8, b'ABCDEFGH'), record(1, 20, b'IJKLMNOPQRST', recut=True)]
