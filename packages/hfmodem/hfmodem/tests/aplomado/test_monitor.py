# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""OHF 2800 stream assembly after the burst checks."""
import pytest

from hfmodem.aplomado import frames as f, messages as m
from hfmodem.aplomado.air import Header, Heard
from hfmodem.contact.ohf2800_monitor import Monitor


def burst(frame, damaged=False):
    data = frame.encode()
    head = Header(frame.src, 'G2', 0, frame.sequence, len(data), 12)
    if damaged:
        data = data[:-1] + bytes([data[-1] ^ 1])
    return Heard(head, None if damaged else data, data if damaged else None, 12., -14., 1512., 300, 80000, False)


def transfer(stream, data, offset=0, seq=1, flags=0, src='W9XYZ', dst='K1ABC'):
    part = f.Part(stream, flags, offset, data)
    return burst(f.Frame(f.DATA, src, dst, seq, 21, flags, stream, part))


def test_recut_utf8_and_interleaved_senders():
    rx = Monitor()
    first = transfer(m.CHAT, b'caf\xc3')
    assert rx.record(first)['text'] == 'caf'
    assert rx.record(first)['text'] is None
    other = transfer(m.CHAT, b'hi\n', src='K1ABC', dst='W9XYZ')
    assert rx.record(other)['text'] == 'hi'
    assert rx.record(transfer(m.CHAT, b'f\xc3\xa9\x1b\n', 2, 2))['text'] == r'é\x1b'
    late = Monitor().record(transfer(m.CHAT, b'good evening', 342))
    assert late['text'] == 'good evening'


def test_only_independently_checked_parts_survive_a_damaged_burst():
    rx = Monitor()
    parts = (f.Part(m.CHAT, 0, 0, b'first'), f.Part(m.CHAT, 0, 5, b' second'))
    frame = f.Frame(f.PARTS, 'K1ABC', 'W9XYZ', 6, 42, 0, 1, parts)
    row = rx.record(burst(frame, damaged=True))
    assert row['grade'] == 'tentative' and 'heard, not read' in row['detail']
    assert row['text'] == 'first' and 'payload_hex' not in row['sent']
    assert row['sent']['detail']['parts'][1] is None
    assert rx.record(burst(frame))['text'] == ' second'
    assert rx.record(burst(frame))['text'] is None


def test_file_must_be_complete_and_match_digest():
    rx = Monitor()
    data = m.file_transfer('notes.txt', b'hello' * 150)
    code, packed = f.compress(data[:300], ('zlib',))
    assert code == 2
    assert rx.record(transfer(m.FILE, data[300:], 300, 2, f.LAST))['text'] is None
    row = rx.record(transfer(m.FILE, packed, flags=code))
    assert row['sent']['payload_hex'] == packed.hex()
    assert row['text'] == 'notes.txt, 750 bytes, verified'
    assert rx.record(transfer(m.FILE, data[:-1]+b'!', seq=3, flags=f.EPOCH | f.LAST))['text'] is None


def winlink():
    from hfmodem.winlink import compose, compress
    body = compress(compose('W9XYZ', 'K1ABC', 'Weather', 'rain', mid='TEST00000001').render())
    head = b'Weather\0' + b'0\0'
    return (b'FF\r' + bytes([1, len(head)]) + head + bytes([2, len(body)]) + body
            + bytes([4, -sum(body) & 255]))


def radiopost():
    from hfmodem.radiopost import wire
    from hfmodem.radiopost.message import Message
    msg = Message.compose('alice', ['bob'], 'Weather', 'rain')
    data = msg.air()
    return b''.join(wire.encode(wire.Pdu.MSG, id=msg.content_id, offset=i, total=len(data), data=data[i:i+16])
                    for i in range(0, len(data), 16))


@pytest.mark.parametrize('make', [winlink, radiopost])
def test_mail_across_frames(make):
    raw = make()
    rx = Monitor()
    rows = [rx.record(transfer(m.MAIL, raw[i:i+7], i, i+1)) for i in range(0, len(raw), 7)]
    assert all(row['kind'] == 'MAIL' for row in rows)
    assert 'Weather' in rows[-1]['text'] and 'rain' in rows[-1]['text']
    assert bytes.fromhex(''.join(row['sent']['payload_hex'] for row in rows)) == raw
    bad = raw[:-1] + bytes([raw[-1] ^ 1])
    assert 'rain' not in (Monitor().record(transfer(m.MAIL, bad))['text'] or '')


def test_unmatched_source_or_sequence_is_only_a_header():
    h = transfer(m.CHAT, b'hello')
    for head in (h.header._replace(call='K2ABC'), h.header._replace(sequence=2)):
        row = Monitor().record(h._replace(header=head))
        assert row['kind'] == 'HEADER' and not row['sent']['check'] and row['text'] is None


def test_short_ack_has_no_named_sender_or_spot():
    from hfmodem.aplomado import wave
    ack = f.Ack(17, 1, True, 0, 'N2')
    row, = Monitor().push(wave.short_ack(ack.short(42, True), robust=True, hz=1700.))
    assert row['kind'] == 'SHORT ACK' and row['sent']['session'] == 42
    assert row['sent']['detail']['sequence'] == 17 and not row['station']


def test_unfinished_frame_at_eof():
    from hfmodem.aplomado import wave
    rx = Monitor()
    x = wave.burst('K1ABC', 'G2', 0, 1, b'hello')
    assert not rx.push(x[:23000])
    row, = rx.flush()
    assert row['kind'] == 'HEADER' and row['station'] == 'K1ABC'
    assert row['sent']['end_sample'] is None and row['sent']['check'] is False
    assert not rx.flush()


def test_parts_on_different_streams_and_contact_with_a_text_stage():
    rx = Monitor()
    parts = (f.Part(m.CHAT, 0, 0, b'hello'), f.Part(m.MAIL, 0, 0, b'FF\r'))
    frame = f.Frame(f.PARTS, 'K1ABC', 'W9XYZ', 6, 42, 0, 1, parts)
    row = rx.record(burst(frame))
    assert row['kind'] == 'CHAT+MAIL' and row['sent']['text'] == 'hello\nFF'
    content = m.datagram(m.CONTACT, dict(m='q', u='A1AA'))
    frame = f.Frame(f.DATAGRAM, 'K1ABC', 'CQ', 2, 0, 0, m.CONTACT, content)
    assert rx.record(burst(frame))['text'] == 'q A1AA'
