# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Compressed PACTOR-4 packets, named by the text type in status bits 2-4."""
import pytest

from hfmodem.shrike import compress, spec
from hfmodem.shrike.p4frame import Frame, Status
from hfmodem.shrike.p4host import P4Host, P4StreamFailure, source_payload
from hfmodem.shrike.p4observation import Kind

TYPES = [t for t in range(1, 8) if t != 3]


def coded(text, mode, size=40):
    return compress._encode_candidate(text, size, mode, False, spec.Protocol.PACTOR3).data


def frame(data, mode, counter):
    return Frame(data, Status(counter, source_mode=mode), 0)


@pytest.mark.parametrize('mode', TYPES)
def test_each_type_delivers_its_text_once(mode):
    host = P4Host()
    for counter, text in enumerate((b'QSL de VE3KPG, ', b'the next packet.')):
        packed = coded(text, mode)
        packet = frame(packed, mode, counter)
        assert source_payload(packet.status, packet.data) == text
        assert host.accept(packet, counted=True) == text
        assert host.accept(packet, counted=True) is None


def test_a_link_changes_type_between_packets():
    host = P4Host()
    got = host.accept(frame(b'plain '.ljust(40, b'\x1e'), 0, 0), counted=True)
    got += host.accept(frame(coded(b'packed ', 1), 1, 1), counted=True)
    got += host.accept(frame(b'plain'.ljust(40, b'\x1e'), 0, 2), counted=True)
    assert got == b'plain packed plain'


def test_the_reserved_type_and_a_split_run_are_not_delivered():
    split = coded(b'ab' + bytes([compress.RUN_PREFIX]), 1)
    for packet in (frame(b'text'.ljust(40, b'\x1e'), 3, 0), frame(split, 1, 0)):
        with pytest.raises(P4StreamFailure, match='unsupported P4 source status'):
            P4Host().accept(packet)


@pytest.mark.parametrize('size', [22, 31, 40, 69, 141])
def test_a_binary_field_of_fill_carries_nothing(size):
    assert source_payload(Status(0), b'\x1e' * size) == b''
    assert P4Host().accept(frame(b'\x1e' * size, 0, 0), counted=True) == b''
    assert P4Host().accept(frame(b'\x1ea\x1eb'.ljust(size, b'\x1e'), 0, 0), counted=True) == b'ab'


@pytest.mark.parametrize('kind,size', [(Kind.BODY, 31), (Kind.NORMAL, 40),
                                        (Kind.LONG, 203), (Kind.CHIRP, 22)])
@pytest.mark.parametrize('prefix', [b'', b'\x01\x01\x01'])
@pytest.mark.parametrize('mode', TYPES)
def test_coded_packet_and_repeat(kind, size, prefix, mode):
    from hfmodem.shrike import p4frame
    from hfmodem.shrike.p4hold import BreakinHold
    from hfmodem.shrike.p4observation import Observation, Registered, RegisteredObservation
    from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import recording
    from hfmodem.tests.shrike.test_p4turn import FS

    text = b'73 de TEST-----\r'
    encoded = compress._encode_candidate(text, size-len(prefix), mode, True, spec.Protocol.PACTOR3)
    assert encoded.consumed == len(text)
    status = Status(0, mode, extended=bool(prefix))
    data = prefix + encoded.data
    wire = p4frame.encode_field(data, status)
    packet = p4frame.decode_field(wire, data_bytes=size)
    if kind in (Kind.BODY, Kind.NORMAL):
        hold = BreakinHold(FS)
        hold._select(kind.value)
        assert hold.status_ok(packet, combined=True)
    turn, events = recording()
    long = kind in (Kind.LONG, Kind.CHIRP)
    for at in (FS, FS + round((3.75 if long else 1.25)*FS)):
        obs = Observation(kind, FS, 0, at, at, 3.28 if long else .796, 0., .9, frame=packet)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=at)
        answer = turn.decide(at + round(turn.t[kind]*FS) - turn.lead)
        assert answer.word == 'X27' and answer.current_slot_accepted
        assert answer.ack_identity == (status.byte, data)
        turn.keyed()
    assert events == [('data', text)]


@pytest.mark.parametrize('status', [0x0c, 0x2c, 0x4c, 0x84])
def test_unread_body_cannot_close_or_grant_the_turn(status):
    from hfmodem.tests.shrike.test_p4turn import body, machine

    turn, queue = machine(role='irs')
    queue.on_host_data(b'queued')
    turn.observe(body(0, b'bad', status))
    answer = turn.decide(44160-turn.lead)
    assert answer.word == 'V27' and not answer.current_slot_accepted
    assert turn.close_context is None and turn.adapter.last is None
    assert turn.application_failure is turn.adapter.failure is None
    assert queue._buffer_raw == 6 and queue.tx_acked_bytes == 0


def test_a_split_run_takes_no_text_or_supervisor_state():
    host = P4Host()
    assert host.accept(frame(coded(b'first\x1c', 4), 4, 0), counted=True) == b'first'
    with pytest.raises(P4StreamFailure):
        host.accept(frame(coded(b'wrong\x1d-', 2), 2, 1), counted=True)
    assert host.failure is None
    assert host.accept(frame(coded(b'~last', 6), 6, 1), counted=True) == b'\x1elast'


def test_changeover_credit_covers_the_decoded_body():
    text = b'WELCOME ' + b'-'*55
    encoded = compress._encode_candidate(text, 28, 4, True, spec.Protocol.PACTOR3)
    host = P4Host()
    packet = Frame(b'\x01\x01\x01' + encoded.data, Status.from_byte(0xd0), 0)
    assert host.accept(packet, changeover=True) == text
    assert host.accept(packet, changeover=True) is None
    repeat = compress._encode_candidate(text+b'END', 40, 6, True, spec.Protocol.PACTOR3)
    assert host.accept(frame(repeat.data, 6, 1), counted=True) == b'END'
    assert host.last_credit == len(text)


def test_nc3z_robust_call_text_and_acknowledgements():
    from pathlib import Path

    from scipy.io import wavfile

    from hfmodem.shrike import p4oracle
    from hfmodem.tests.evidence import require_input
    from hfmodem.tests.shrike.test_p4_greeting_resegment_1010 import recording, receive

    path = Path(__file__).parent / 'fixtures' / 'nc3z-1211-robust-p4.wav'
    rate, pcm = wavfile.read(require_input(path))
    tape = pcm / 32768.
    # The first normal gives the carrier for the preceding Y27.
    normals = [p4oracle.read_normal(tape[round((at-.08)*rate):round((at+.84)*rate)], rate)
               for at in (7.660, 8.910, 10.160)]
    assert all(normals)
    head = p4oracle.word_at(tape, rate, 0, 6.4115, cfo_hz=normals[0].cfo_hz,
                            expected_words={'Y27'})
    assert head is not None and head.word == 'Y27'
    body = p4oracle.body_after(tape, rate, 0, head)
    assert body is not None
    frames = [body, *(read.frame for read in normals)]
    assert [f.status.byte for f in frames] == [0x10, 0x11, 0x92, 0x13]
    assert frames[1].data == spec.field_fill(40)
    assert frames[2].data == b'\x01\x01\x01' + spec.field_fill(37)
    turn, events = recording()
    for i, (packet, text) in enumerate(zip(frames, (b'7 <AWQ>~#', b'', b'', b'6 <VW>~#'))):
        assert source_payload(packet.status, packet.data) == text
        kind = Kind.NORMAL if i else Kind.BODY
        answer = receive(turn, kind, 6.410 + 1.25*i, packet.status.byte, packet.data)
        assert answer.current_slot_accepted and answer.word == ('V27' if i % 2 else 'X27')
        assert answer.ack_identity == (packet.status.byte, packet.data)
    assert events == [('data', b'7 <AWQ>~#'), ('data', b'6 <VW>~#')]


def test_last_byte_of_pmc_text_is_not_a_turn_invitation():
    from hfmodem.tests.shrike.test_p4_normal_short_0928 import decide, normal
    from hfmodem.tests.shrike.test_p4turn import machine

    text = b'the quick brown fox jumps over the lazy dog. the quick 10 de K'
    data = coded(text, 4)
    assert data[-1] == spec.IDLE and source_payload(Status(0, 4), data) == text
    turn, queue = machine(role='irs', data='body', breakin='stock')
    queue.on_host_data(b'next')
    answer = decide(turn, normal(status=0x10, data=data))
    assert answer.word == 'X27' and answer.ack_identity == (0x10, data)
    assert not turn.outbox.inflight


def test_two_recorded_chirps_change_coding_inside_a_chat_record():
    # K9DXI 12-03, 156.77 and 160.97 s. Swapped Huffman followed by German PMC.
    from hfmodem.shrike.p4credit import ReceiptContext

    host = P4Host()
    packets = [
        Frame(bytes.fromhex('68a1137620a5301a8d425d84e2c3b0e76758d42530af'),
              Status.from_byte(0x69), 61708),
        Frame(bytes.fromhex('af3fffd893623f3c1e1e0f8f87c7c3e3e1f1f078783c'),
              Status.from_byte(0x12), 23213),
    ]
    context = ReceiptContext(None, Kind.CHIRP)
    assert b''.join(host.accept(f, receipt_context=context) for f in packets) == (
        b'24 de N1ZZZ <S:VB>\r\n<AWQ>~#')
