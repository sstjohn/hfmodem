# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline restart, disposition and SID contracts, above every transport."""
from datetime import datetime, timezone

import pytest

from hfmodem.winlink import Attachment, B2FSession, compose, compress, summarize, write_inbox
from hfmodem.winlink.lzhuf import crc16
from hfmodem.winlink.receive import ReceivePolicy
from hfmodem.winlink.session import sid_capabilities
from hfmodem.winlink.store import InboxStore
from hfmodem.tests.winlink.test_client import _incompressible
from hfmodem.tests.winlink.test_session import (
    KC9GHZ, _body_stream, _connected, _deliver, _proposal_block, _pump,
)


def message(mid='RESTART00001'):
    return compose('N0CALL', 'N0CMS', 'restart', 'Offline fixture\r\n', mid=mid,
                   date=datetime(2026, 12, 15, tzinfo=timezone.utc),
                   attachments=[Attachment('all.bin', bytes(range(256)) + _incompressible(800))])


def pair(msg, receiver_role, store=None):
    receiver = B2FSession('N0CALL', role=receiver_role, inbox_store=store)
    sender = B2FSession('N0CMS', role='answering' if receiver_role == 'calling' else 'calling',
                        outbox=[msg])
    a, b = (receiver, sender) if receiver_role == 'calling' else (sender, receiver)
    return a, b, receiver, sender


def interrupt(a, b, receiver, offset):
    """Cut the existing pure-byte pump at an exact compressed byte count.

    Includes cuts inside STX payloads, not just at frame boundaries. The lost
    tail is never delivered; the next pump uses entirely new session objects.
    """
    pending = [(a, b.start()), (b, a.start())]
    while pending:
        target, data = pending.pop(0)
        response = bytearray()
        for value in data:
            response += target.feed(bytes([value]))
            if target is receiver and receiver.in_flight and len(receiver.partial_block) == offset:
                assert not receiver.inbox and not receiver.failure
                return
        if response:
            pending.append((b if target is a else a, bytes(response)))
    pytest.fail('wire settled before interruption')


@pytest.mark.parametrize('role', ['calling', 'answering'])
@pytest.mark.parametrize('offset', [1, 2, 5, 6, 7, 124, 125, 249, 250, 251, 511, 'end'])
def test_interrupted_transfer_resumes_in_new_session_once(tmp_path, role, offset):
    msg = message()
    blob = compress(msg.render())
    offset = len(blob) if offset == 'end' else offset
    a, b, receiver, _ = pair(msg, role)
    interrupt(a, b, receiver, offset)
    assert receiver.partial_block == blob[:offset]
    old, new = tmp_path / 'old/mail', tmp_path / 'new/mail'
    write_inbox(receiver, old)

    a, b, receiver, sender = pair(msg, role, InboxStore([old]))
    _pump(a, b, chunk=1)
    assert a.done and b.done and not a.failure and not b.failure
    assert sender.proposals[0].answer == f'!{offset}'
    assert sender.proposals[0].offset == offset
    assert receiver.received_blocks == [(msg.mid, blob)]
    assert crc16(blob[2:]) == int.from_bytes(blob[:2], 'little')
    assert [m.render() for m in receiver.inbox] == [msg.render()]
    write_inbox(receiver, new)
    assert not list(old.glob('*.partial.lzh'))
    assert (new / f'{msg.mid}.b2f').read_bytes() == msg.render()

    a, b, receiver, sender = pair(msg, role, InboxStore([old, new]))
    _pump(a, b, chunk=1)
    assert a.done and b.done and not a.failure and not b.failure
    assert sender.proposals[0].status == 'duplicate'
    assert not receiver.inbox and not receiver.received_blocks


def test_second_interruption_keeps_the_whole_prefix(tmp_path):
    msg = message()
    blob = compress(msg.render())
    for offset in (249, 511):
        a, b, receiver, _ = pair(msg, 'calling', InboxStore([tmp_path]))
        interrupt(a, b, receiver, offset)
        assert receiver.partial_block == blob[:offset]
        write_inbox(receiver, tmp_path)
    a, b, receiver, _ = pair(msg, 'calling', InboxStore([tmp_path]))
    _pump(a, b, chunk=1)
    assert receiver.received_blocks == [(msg.mid, blob)] and not receiver.failure


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_mixed_batch_resets_prefix_and_suffix_checksum_per_message(tmp_path, role):
    messages = [message(f'MIX{i:09}') for i in range(3)]
    blobs = [compress(m.render()) for m in messages]
    for index, offset in ((0, 125), (2, 251)):
        (tmp_path / f'{messages[index].mid}.partial.lzh').write_bytes(blobs[index][:offset])
    a, b, receiver, sender = pair(messages[0], role, InboxStore([tmp_path]))
    sender = B2FSession('N0CMS', role=sender.role, outbox=messages)
    a, b = (receiver, sender) if role == 'calling' else (sender, receiver)
    _pump(a, b, chunk=1)
    assert not a.failure and not b.failure and a.done and b.done
    assert [p.answer for p in sender.proposals] == ['!125', '+', '!251']
    assert receiver.received_blocks == list(zip([m.mid for m in messages], blobs))
    assert [m.render() for m in receiver.inbox] == [m.render() for m in messages]


def test_unselected_partial_waits_without_being_lost(tmp_path):
    msg = message()
    path = tmp_path / f'{msg.mid}.partial.lzh'
    path.write_bytes(compress(msg.render())[:25])
    s = _connected(receive=ReceivePolicy(check=True), inbox_store=InboxStore([tmp_path]))
    assert s.feed(_proposal_block(f'FC EM {msg.mid} 1200 1100 0')).startswith(b'FS =\r')
    write_inbox(s, tmp_path)
    assert path.exists() and not s.inbox


def test_resume_offsets_stay_within_six_decimal_digits():
    store = InboxStore()
    store.partials['LARGE0000001'] = b'\0\0' + (100).to_bytes(4, 'little') + b'x' * 1000000
    s = _connected(inbox_store=store)
    assert s.feed(_proposal_block('FC EM LARGE0000001 100 1000020 0')) == b'FS !999999\r'
    sender = B2FSession('N0CALL', outbox=[message()])
    sender.feed(KC9GHZ)
    assert sender.feed(b'FS !1000000\r') == b''
    assert 'six-digit' in sender.failure


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_corrupt_saved_partial_fails_whole_crc_then_restarts_zero(tmp_path, role):
    msg = message()
    a, b, receiver, _ = pair(msg, role)
    interrupt(a, b, receiver, 251)
    path, = write_inbox(receiver, tmp_path)
    damaged = bytearray(path.read_bytes())
    damaged[70] ^= 1
    path.write_bytes(damaged)

    a, b, receiver, sender = pair(msg, role, InboxStore([tmp_path]))
    _pump(a, b, chunk=1)
    assert sender.proposals[0].answer == '!251'
    assert 'CRC mismatch' in receiver.failure  # suffix EOT checksum was valid
    assert not receiver.inbox and not receiver.partial_block
    write_inbox(receiver, tmp_path)
    assert not path.exists()
    assert (tmp_path / f'{msg.mid}.lzh').exists()  # failed evidence isn't a restart

    a, b, receiver, sender = pair(msg, role, InboxStore([tmp_path]))
    _pump(a, b, chunk=1)
    assert sender.proposals[0].answer == '+'
    assert [m.render() for m in receiver.inbox] == [msg.render()]


@pytest.mark.parametrize('bad', ['length', 'oversize'])
def test_stale_partial_is_replaced_by_new_zero_offset_partial(tmp_path, bad):
    msg = message()
    blob = compress(msg.render())
    path = tmp_path / f'{msg.mid}.partial.lzh'
    path.write_bytes(blob + b'x' if bad == 'oversize' else blob[:2] + b'\x01\0\0\0' + blob[6:100])
    a, b, receiver, sender = pair(msg, 'calling', InboxStore([tmp_path]))
    interrupt(a, b, receiver, 125)
    assert sender.proposals[0].answer == '+'
    write_inbox(receiver, tmp_path)
    assert path.read_bytes() == blob[:125]


@pytest.mark.parametrize('bad', ['offset', 'compressed-length', 'uncompressed-length', 'eot', 'crc', 'mid'])
def test_scripted_resume_rejects_invalid_whole_message(tmp_path, bad):
    msg = message()
    blob = compress(msg.render())
    mid = 'DIFFERENT001' if bad == 'mid' else msg.mid
    path = tmp_path / f'{mid}.partial.lzh'
    offset = 1 if bad == 'uncompressed-length' else 125
    path.write_bytes(blob[:offset])
    s = _connected(inbox_store=InboxStore([tmp_path]))
    # One saved byte has no length field to check until the suffix arrives.
    usize = len(msg.render()) + (1 if bad == 'uncompressed-length' else 0)
    csize = len(blob) + (1 if bad == 'compressed-length' else 0)
    assert s.feed(_proposal_block(f'FC EM {mid} {usize} {csize} 0')) == f'FS !{offset}\r'.encode()
    data = blob[offset:]
    if bad == 'crc':
        data = bytes([data[0] ^ 1]) + data[1:]
    wire = _body_stream(data, offset=b'124' if bad == 'offset' else str(offset).encode())
    if bad == 'eot':
        wire = wire[:-1] + bytes([wire[-1] ^ 1])
    _deliver(s, wire, 1)
    assert s.failure and not s.inbox
    write_inbox(s, tmp_path)
    assert not path.exists()


def _resume_wire(blob, offset, head):
    """A restart's body as the far end sends it: RMS Trimode's leads with the
    blob's CRC and length in a six-byte block of their own and counts them in
    the EOT checksum; Pat's is blob[offset:] alone."""
    lead = bytes((0x02, 6)) + blob[:6] if head else b''
    wire = _body_stream(blob[offset:], offset=str(offset).encode())
    soh = 2 + wire[1]
    wire = wire[:soh] + lead + wire[soh:]
    return wire[:-1] + bytes([(-sum((blob[:6] if head else b'') + blob[offset:])) & 0xFF])


def _resuming(tmp_path, blob, offset, msg):
    (tmp_path / f'{msg.mid}.partial.lzh').write_bytes(blob[:offset])
    s = _connected(inbox_store=InboxStore([tmp_path]))
    reply = s.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
    assert reply == f'FS !{offset}\r'.encode()
    return s


@pytest.mark.parametrize('chunk', [0, 1, 556])
@pytest.mark.parametrize('head', [True, False], ids=['rms-head', 'pat-suffix'])
@pytest.mark.parametrize('offset', [1, 5, 6, 7, 250, 499, 'end-6', 'end'])
def test_a_restart_reads_with_or_without_the_six_byte_head(tmp_path, offset, head, chunk):
    """VE3KPG 40 m, 2026-12-19 06:17Z: FS !499 on a 4658-byte blob, then a
    6-byte block (the blob's CRC and length), 4159 bytes, and an EOT summing
    both. The head taken as data made 4664 and failed the message."""
    msg = message()
    blob = compress(msg.render())
    offset = {'end-6': len(blob) - 6, 'end': len(blob)}.get(offset, offset)
    s = _resuming(tmp_path, blob, offset, msg)
    _deliver(s, _resume_wire(blob, offset, head), chunk)
    assert not s.failure, s.failure
    assert s.received_blocks == [(msg.mid, blob)]
    assert [m.render() for m in s.inbox] == [msg.render()]


def test_a_restart_stopped_at_its_head_keeps_the_saved_prefix(tmp_path):
    msg = message()
    blob = compress(msg.render())
    wire = _resume_wire(blob, 499, True)
    soh = 2 + wire[1]
    for cut, kept in ((soh + 5, 499), (soh + 8, 499), (soh + 8 + 40, 499 + 38)):
        s = _resuming(tmp_path, blob, 499, msg)
        s.feed(wire[:cut])
        assert s.partial_block == blob[:kept]


def test_six_closing_bytes_that_match_the_head_are_still_data(tmp_path):
    """A suffix-only restart whose last six bytes equal the blob's first six:
    the EOT that follows them is what places them, since the six bytes then
    make the blob whole."""
    msg = message()
    blob = compress(msg.render())
    blob = blob[:-6] + blob[:6]
    s = _resuming(tmp_path, blob, len(blob) - 6, msg)
    s.feed(_resume_wire(blob, len(blob) - 6, False))
    assert s.received_blocks == [(msg.mid, blob)]


@pytest.mark.parametrize('answer', ['A6', '!6'])
def test_restart_sender_matches_an_independent_head_wire(answer):
    """Fixed framing oracle, not a self-pair: the opaque compressed bytes keep
    our codec out of it. A restart sends the six-byte CRC and length head,
    then the data from the offset, and the EOT sums both."""
    s = B2FSession('N0CALL', outbox=[message()])
    s.feed(KC9GHZ)
    s._proposed[0].blob = bytes.fromhex('aa bb 03 00 00 00 10 20 30')
    assert s.feed(f'FS {answer}\r'.encode()) == (
        b'\x01\x0arestart\x006\x00\x02\x06\xaa\xbb\x03\x00\x00\x00'
        b'\x02\x03\x10\x20\x30\x04\x38')


def test_a_restart_from_499_sends_the_head_then_the_data(tmp_path):
    """Winlink "Data Flow and Data Packaging", p. 4, in the form RMS Trimode
    sent it from VE3KPG 40 m, 2026-12-19 06:17Z: FS !499, a block holding the
    blob's first six bytes (7e0c c8300000), 4159 bytes from the offset, and an
    EOT checksum of 0x61 over head and data (over the data alone, 0xE3)."""
    msg = message()
    blob = compress(msg.render())
    s = B2FSession('N0CALL', outbox=[msg])
    s.feed(KC9GHZ)
    out = s.feed(b'FS !499\r')
    head, data = blob[:6], blob[499:]
    stx = b''.join(bytes((0x02, len(data[i:i + 250]))) + data[i:i + 250]
                   for i in range(0, len(data), 250))
    assert out == (b'\x01\x0crestart\x00499\x00' + b'\x02\x06' + head + stx
                   + bytes((0x04, -sum(head + data) & 0xFF)))
    assert s.proposals[0].blocks == 1 + -(-len(data) // 250)

    receiver = _resuming(tmp_path, blob, 499, msg)
    receiver.feed(out)
    assert not receiver.failure, receiver.failure
    assert receiver.received_blocks == [(msg.mid, blob)]
    assert [m.render() for m in receiver.inbox] == [msg.render()]


@pytest.mark.parametrize('answers', ['HER-N', 'her-n'])
def test_fs_hold_error_rejection_and_duplicate_continue_session(answers):
    msgs = [message(f'FS{i:010}') for i in range(6)]
    s = B2FSession('N0CALL', outbox=msgs)
    s.feed(KC9GHZ)
    body = s.feed(f'FS {answers}\r'.encode())
    assert body == _body_stream(compress(msgs[0].render()), title='restart')
    assert [p.status for p in s.proposals] == ['held', 'proposal-error', 'rejected', 'duplicate', 'duplicate']
    assert s.sent_mids == [msgs[0].mid] and not s.failure
    report = summarize(s)
    for phrase in ('accepted and held by peer', 'format error', 'proposal rejected', 'already held by peer'):
        assert phrase in report
    assert b'FC EM ' + msgs[5].mid.encode() in s.feed(b'FF\r')
    assert s.feed(b'FS E\r') == b''
    assert s.feed(b'FF\r') == b'FQ\r' and s.done and not s.failure


@pytest.mark.parametrize('policy', [None, ReceivePolicy(check=True), ReceivePolicy(fetch=['OTHER'])])
def test_saved_envelope_mid_is_duplicate_even_if_unselected_or_renamed(tmp_path, policy):
    msg = message()
    (tmp_path / 'renamed.b2f').write_bytes(msg.render())
    (tmp_path / 'broken.b2f').write_bytes(b'not a message')
    s = _connected(receive=policy, inbox_store=InboxStore([tmp_path]))
    response = s.feed(_proposal_block(f'FC EM {msg.mid} 100 80 0'))
    assert response.startswith(b'FS -\r') and not s.inbox


def test_initial_transfer_envelope_must_match_proposal():
    msg = message()
    blob = compress(msg.render())
    s = _connected()
    s.feed(_proposal_block(f'FC EM OTHER0000001 {len(msg.render())} {len(blob)} 0'))
    s.feed(_body_stream(blob))
    assert 'envelope MID' in s.failure and not s.inbox


@pytest.mark.parametrize('mid', ['../outside', 'dir/file', 'dir\\file', 'bad\0mid'])
def test_proposal_mid_cannot_name_a_path_for_saved_state(tmp_path, mid):
    s = _connected(inbox_store=InboxStore([tmp_path]))
    assert s.feed(_proposal_block(f'FC EM {mid} 100 80 0')).startswith(b'FS =\r')
    assert not s.inbox_store.discarded and not s.inbox


@pytest.mark.parametrize('sid,accepted', [
    ('[BPQ-6.0.25.1-B12FWIHJM$]', True), ('[BPQ-6.0.25.1-B1FWIHJM$]', False),
    ('[WL2K-5.0-B2FWIHJM$]', True), ('[B2-client-B2-B1FHM$]', False),
    ('[test-1-B20FHM$]', False), ('[test-1-B23FHM$]', False),
    ('[test-1-BFHM$]', False), ('[test-1-b2fhm$]', True),
    ('[B2FHM$]', False), ('[test-1-FB200$]', False),
])
@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_sid_field_and_numbered_capabilities(sid, accepted, role):
    s = B2FSession('N0CALL', role=role)
    command = 'N0CMS>' if role == 'calling' else 'FF'
    s.feed(f'{sid}\r{command}\r'.encode())
    assert bool(s.failure) != accepted
    assert s.sid.endswith('-B2FHM$]')
    if 'B12' in sid:
        assert {'B1', 'B2'} <= sid_capabilities(sid)


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_recorded_greeting_comments_are_not_free_text_or_errors(role):
    # Identification from the LinBPQ post-office fixture; pending-mail shape
    # from the KN4LQN transcript in test_session (address/subject redacted).
    comments = (b'; W9SSJ-10 DE WI9YZA (EN63bc)\r\n'
                b';PM: W9SSJ WKYC52O6ZESJ 524 op@example.net Offline fixture\r\n'
                b';\r\n') * 12
    # Synthetic unknown extensions exercise error-like words and a trailing >.
    comments += b';X: Invalid login challenge response, 0 attempts remaining\r\n;X: ignore >\r\n'
    s = B2FSession('N0CALL', role=role)
    assert not _deliver(s, comments, 1)
    assert not s.failure and s._free_lines == 0
    assert s.pending['WKYC52O6ZESJ']['size'] == 524
    prompt = b'CMS via KC9GHZ >\r' if role == 'calling' else b'FF\r'
    _deliver(s, b'[WL2K-5.0-B2FWIHJM$]\r' + comments + prompt, 1)
    assert not s.failure


def test_unterminated_unknown_comment_is_not_a_login_refusal():
    s = B2FSession('N0CALL')
    s.feed(b'; extension: 0 attempts remaining')
    s.greeting_stalled()
    assert not s.remote_refusal and 'without a SID' in s.failure
