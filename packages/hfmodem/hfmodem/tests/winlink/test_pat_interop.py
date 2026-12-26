# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Application-layer interoperability with an installed, pinned, real Pat.

Run tools/pat_interop.py to install it privately and retain evidence. No modem,
sound device, CMS, gateway, credentials, or non-loopback connection is used.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile

import pytest

from hfmodem.winlink.lzhuf import decompress
from hfmodem.winlink.message import Attachment, Message, compose
from hfmodem.winlink.receive import ReceivePolicy
from hfmodem.winlink.session import sid_capabilities
from .pat_peer import CACHE, PAT, PAT_VERSION, PatPeer, frames

pytestmark = [pytest.mark.pat,
              pytest.mark.skipif(not PAT.is_file(), reason='run tools/pat_interop.py to install Pat'),
              pytest.mark.skipif(sys.platform != 'darwin', reason='Pat harness uses macOS localhost sandbox')]


@pytest.fixture
def peer(request, monkeypatch, record_property):
    runs = CACHE / 'runs'
    runs.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=request.node.name + '-', dir=runs))
    record_property('pat_evidence', str(root))
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(root / 'ours'))
    result = PatPeer(root)
    yield result


def ours(index=1, *, to='N0CALL', attachment=None):
    return compose('N1CALL', to, f'From N1CALL {index}', 'Hello by callsign\nSecond line.\n',
                   mid=f'HFM{index:09d}', date=datetime(2026, 12, 15, tzinfo=timezone.utc),
                   attachments=[] if attachment is None else [Attachment('payload.bin', attachment)])


def content_equal(actual, original):
    assert actual.body == original.body
    assert [(a.name, a.data) for a in actual.attachments] == [(a.name, a.data) for a in original.attachments]
    assert actual.recipients == original.recipients
    # Pat sorts headers and adds mailbox metadata. Compare all application
    # headers exactly, explicitly excluding only its two known local headers.
    assert sorted((k.lower(), v) for k, v in actual.headers if k.lower() not in ('x-unread', 'x-filepath')) == sorted(
        (k.lower(), v) for k, v in original.headers if k.lower() not in ('x-unread', 'x-filepath'))


def verify_mail(peer, session, wire, sent, received):
    tx = frames(bytes(wire.tx))
    rx = frames(bytes(wire.rx))
    assert len(tx) == len(sent)
    assert len(rx) == len(received)
    for title, offset, blob, checksum in tx + rx:
        assert offset == 0
        assert (sum(blob) + checksum) & 255 == 0
    assert {Message.parse(decompress(blob)).mid: decompress(blob) for _, _, blob, _ in tx} == {
        m.mid: m.render() for m in sent}
    incoming = {Message.parse(decompress(blob)).mid: decompress(blob) for _, _, blob, _ in rx}
    assert set(incoming) == {m.mid for m in received}
    for msg in sent:
        raw = (peer.mailbox / 'in' / f'{msg.mid}.b2f').read_bytes()
        actual = Message.parse(raw)
        content_equal(actual, msg)
        assert actual.get('X-Unread') == 'true'
        expected = Message(headers=[('Mid', msg.mid)] + sorted(
            [h for h in msg.headers if h[0] != 'Mid'] + [('X-Unread', 'true')]),
            body=msg.body, attachments=msg.attachments)
        assert raw == expected.render()  # Exact, documented Pat storage rewrite.
    for msg in received:
        raw = (peer.inbox / f'{msg.mid}.b2f').read_bytes()
        assert raw == incoming[msg.mid]  # Entire wire envelope, not just body.
        actual = Message.parse(raw)
        content_equal(actual, msg)
        assert actual.get('X-Filepath') == str(peer.mailbox / 'out' / f'{msg.mid}.b2f')
        assert actual.get('X-Unread') == ''
        assert (peer.mailbox / 'sent' / f'{msg.mid}.b2f').exists()
        assert not (peer.mailbox / 'out' / f'{msg.mid}.b2f').exists()
    assert sid_capabilities(session.remote_sid) >= {'B2', 'F', 'H', 'M', '$'}
    assert session.remote_sid.startswith(f'[Pat-{PAT_VERSION[1:]}-')
    assert peer.events()[-1]['remote_sid'] == 'B2FHM$'
    assert peer.events()[-1]['remote_fw'] == [{'Proto': '', 'Addr': 'N1CALL'}]
    assert session.sid.encode() in wire.tx


@pytest.mark.parametrize('role', ['calling', 'answering'])
@pytest.mark.parametrize('kind', ['plain', 'seven', 'attachment'])
def test_bidirectional_mail(peer, role, kind, monkeypatch, capsys, tools):
    count = 7 if kind == 'seven' else 1
    payload = bytes(range(256)) * 13 if kind == 'attachment' else None
    outgoing = [ours(i + 1, attachment=payload) for i in range(count)]
    incoming = [peer.compose(f'Pat message {i}', attachment=payload) for i in range(count)]
    session, wire = peer.exchange(role, outbox=outgoing)
    verify_mail(peer, session, wire, outgoing, incoming)
    assert len(list((peer.mailbox / 'in').glob('*.b2f'))) == count
    assert len(list(peer.inbox.glob('*.b2f'))) == count
    if kind == 'seven':
        for direction in (True, False):
            answers = [line for our, line, _ in session.exchange if our == direction and line.startswith('FS ')]
            assert sorted(len(line[3:]) for line in answers) == [2, 5]

    # Exercise both operator readers against the actual delivered stores.
    listing = peer.run('read', input='0\n0\nn\nq\n').stdout
    assert outgoing[0].subject in listing and 'Hello by callsign' in listing
    import console
    from consolelib import mail
    viewed = []
    monkeypatch.setattr(mail, 'page', viewed.append)
    assert console.main(['wl', 'mail', 'inbox']) == 0
    output = capsys.readouterr().out
    for msg in incoming:
        assert msg.mid in output
        assert console.main(['wl', 'mail', 'read', msg.mid]) == 0
        assert msg.subject in viewed[-1] and 'Hello N1CALL' in viewed[-1]
    if payload is not None:
        destination = peer.root / 'saved'
        assert console.main(['wl', 'mail', 'read', incoming[0].mid, '--save', str(destination)]) == 0
        assert (destination / 'payload.bin').read_bytes() == payload


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_multiple_recipients_pat_receives_but_will_not_forward(peer, role):
    outgoing = ours(to=['N0CALL', 'N2CALL'])
    incoming = peer.compose('Several callsigns', to=('N1CALL', 'N2CALL'), cc=('N3CALL',))
    unrelated = peer.compose('Other callsign only', to=('N2CALL',))
    session, wire = peer.exchange(role, outbox=[outgoing])
    verify_mail(peer, session, wire, [outgoing], [])
    for msg in (incoming, unrelated):
        assert (peer.mailbox / 'out' / f'{msg.mid}.b2f').exists()
        assert msg.mid not in bytes(wire.rx).decode('latin-1')
    assert not list(peer.inbox.glob('*.b2f'))


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_duplicate_mid_refused_both_ways(peer, role):
    outgoing, incoming = ours(), peer.compose()
    peer.exchange(role, outbox=[outgoing])
    original_pat = (peer.mailbox / 'in' / f'{outgoing.mid}.b2f').read_bytes()
    original_ours = (peer.inbox / f'{incoming.mid}.b2f').read_bytes()
    shutil.copyfile(peer.mailbox / 'sent' / f'{incoming.mid}.b2f', peer.mailbox / 'out' / f'{incoming.mid}.b2f')
    session, wire = peer.exchange(role, outbox=[outgoing])
    assert session.proposals[0].status == 'duplicate'
    assert session.proposals[0].answer == '-'
    assert b'FS -\r' in wire.tx and b'FS -\r' in wire.rx
    assert frames(bytes(wire.tx)) == frames(bytes(wire.rx)) == []
    assert (peer.mailbox / 'in' / f'{outgoing.mid}.b2f').read_bytes() == original_pat
    assert (peer.inbox / f'{incoming.mid}.b2f').read_bytes() == original_ours
    assert not (peer.mailbox / 'out' / f'{incoming.mid}.b2f').exists()


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_deferred_stays_queued_then_delivers(peer, role):
    outgoing, incoming = ours(), peer.compose()
    # Our existing outbox is file-backed and retained until explicitly managed.
    queue = peer.root / 'ours/outbox'
    queue.mkdir()
    queued = queue / f'{outgoing.mid}.b2f'
    queued.write_bytes(outgoing.render())
    session, wire = peer.exchange(role, outbox=[Message.parse(queued.read_bytes())],
                                  receive=ReceivePolicy(check=True), send_only=True)
    assert session.proposals[0].status == 'deferred'
    assert session.proposals[0].answer == '='
    assert b'FS =\r' in wire.rx and b'FS =\r' in wire.tx
    assert frames(bytes(wire.tx)) == frames(bytes(wire.rx)) == []
    assert queued.read_bytes() == outgoing.render()
    assert (peer.mailbox / 'out' / f'{incoming.mid}.b2f').exists()
    session, wire = peer.exchange(role, outbox=[Message.parse(queued.read_bytes())])
    verify_mail(peer, session, wire, [outgoing], [incoming])


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_resume_from_pat_suffix_crc_and_no_repeated_six_byte_prefix(peer, role):
    incoming = peer.compose('Resume from Pat', attachment=bytes(range(256)) * 31)
    first, wire = peer.exchange(role, cut_rx=317, success=False)
    assert not first.done and not first.failure and first.in_flight
    partial = peer.inbox / f'{incoming.mid}.partial.lzh'
    prefix = partial.read_bytes()
    offset = len(prefix)
    assert 317 <= offset < first.in_flight[2]
    assert offset % 125 != 0  # Cut inside a real Pat STX, not at its boundary.
    assert not list(peer.inbox.glob('*.b2f'))
    assert (peer.mailbox / 'out' / f'{incoming.mid}.b2f').exists()
    resumed, wire = peer.exchange(role)
    assert f'FS !{offset}\r'.encode() in wire.tx
    frame, = frames(bytes(wire.rx))
    _, actual_offset, suffix, checksum = frame
    assert actual_offset == offset
    assert (sum(suffix) + checksum) & 255 == 0
    full = prefix + suffix
    assert resumed.received_blocks == [(incoming.mid, full)]
    assert full[offset:offset + 6] == suffix[:6]
    assert suffix[:6] != prefix[:6]
    assert len(full) == first.in_flight[2]
    raw = decompress(full)  # Full lzhuf CRC, not just the suffix EOT checksum.
    assert raw == (peer.inbox / f'{incoming.mid}.b2f').read_bytes()
    content_equal(Message.parse(raw), incoming)
    assert not partial.exists()
    assert not (peer.mailbox / 'out' / f'{incoming.mid}.b2f').exists()


def test_resume_rejects_damaged_saved_crc(peer):
    incoming = peer.compose('Damaged CRC', attachment=bytes(range(256)) * 31)
    peer.exchange('calling', cut_rx=317, success=False)
    partial = peer.inbox / f'{incoming.mid}.partial.lzh'
    prefix = bytearray(partial.read_bytes())
    prefix[0] ^= 1
    partial.write_bytes(prefix)
    session, wire = peer.exchange('calling', success=False)
    assert 'CRC' in session.failure
    assert not session.inbox and not partial.exists()
    _, _, suffix, checksum = frames(bytes(wire.rx))[0]
    assert (sum(suffix) + checksum) & 255 == 0
    assert (peer.mailbox / 'out' / f'{incoming.mid}.b2f').exists()


@pytest.mark.parametrize('role', ['calling', 'answering'])
def test_pat_receive_reconnect_restarts_at_zero(peer, role):
    outgoing = ours(attachment=bytes(range(256)) * 31)
    first, _ = peer.exchange(role, outbox=[outgoing], cut_tx=317, success=False)
    assert not first.done
    assert not list((peer.mailbox / 'in').glob('*.b2f'))
    session, wire = peer.exchange(role, outbox=[outgoing])
    assert session.proposals[0].answer == '+'
    assert frames(bytes(wire.tx))[0][1] == 0
    verify_mail(peer, session, wire, [outgoing], [])


@pytest.mark.parametrize('answer,disposition', [('Y', 'accept'), ('A0', 'accept'), ('!0', 'accept'),
                                             ('N', 'reject'), ('R', 'reject'),
                                             ('L', 'defer'), ('H', 'defer'), ('E', 'error')])
def test_real_pat_fs_letters(peer, answer, disposition):
    incoming = peer.compose('FS letter ' + answer)
    if disposition == 'reject':
        (peer.inbox / f'{incoming.mid}.b2f').write_bytes(incoming.render())
    receive = ReceivePolicy(check=True) if disposition in ('defer', 'error') else None
    session, wire = peer.exchange('answering', receive=receive, fs=answer,
                                  success=disposition != 'error')
    assert f'FS {answer}\r'.encode() in wire.tx
    if disposition == 'accept':
        assert len(session.inbox) == 1
        content_equal(session.inbox[0], incoming)
    else:
        assert not frames(bytes(wire.rx))
    queued = peer.mailbox / 'out' / f'{incoming.mid}.b2f'
    assert queued.exists() == (disposition in ('defer', 'error'))
    if disposition == 'error':
        assert 'Invalid character (E)' in json.dumps(peer.events()[-1])
