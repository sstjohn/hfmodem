# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import os
from pathlib import Path

import pytest

from hfmodem.core import cbor
from hfmodem.radiopost import signing, wire
from hfmodem.radiopost.errors import Code
from hfmodem.radiopost.identity import DeviceKey, OfficeKey, issue
from hfmodem.radiopost.message import Message, diagnostic, open_air
from hfmodem.radiopost.session import Answerer, Caller
from hfmodem.radiopost.store import Store

from .vectors import message, station

NOW = 1794249600
TEXT = 'rp1-A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg'
FINGERPRINT = '5647 5aa7 5463 474c 0285 df5d'


def test_signed_message_and_public_key_vectors():
    page = Path(__file__).resolve().parents[5] / 'docs/protocols/radiopost-signed-mail.md'
    block = page.read_text(encoding='utf-8').split('## Test vector')[1].split('```text\n')[1].split('```')[0]
    seed, fields, encoding, *chunks, content_id = block.splitlines()
    assert encoding == 'signed ='
    key = DeviceKey(bytes.fromhex(seed.removeprefix('seed = ')))
    encoded = bytes.fromhex(''.join(chunks))
    assert signing.key_text(key.public) == TEXT
    assert signing.parse_key(TEXT) == key.public
    assert signing.fingerprint(key.public) == FINGERPRINT
    plain = Message.compose('a@b', ['c@d'], '', 'OK', date=1)
    assert fields == 'message = ' + diagnostic(plain.fields)
    signed = signing.sign(plain, key)
    assert signed.canonical == encoded
    assert list(Message.decode(encoded).fields)[:2] == [0, 1]
    assert signed.content_id.hex() == content_id.removeprefix('content_id = ')
    assert len(encoded) - len(plain.canonical) == 100
    assert signed.content_id != plain.content_id
    assert Message.decode(encoded) == open_air(signed.air()) == signed
    assert signing.status(signed, {('a@b', key.public): 0}) == 'Signed by a@b with a key you added on 1970-01-01.'
    for bad in (TEXT + '=', TEXT[:-1], TEXT[4:], 'rp2-' + TEXT[4:], 'rp1-?'):
        with pytest.raises(ValueError):
            signing.parse_key(bad)


def test_signature_requires_s_below_the_ed25519_group_order():
    key = DeviceKey(bytes(range(32)))
    signed = signing.sign(message('facundo-direct'), key)
    pins = {(signed.sender, key.public): NOW}
    assert signing.status(signed, pins).startswith('Signed by ')
    value = signed.fields[0]
    order = 2**252 + 27742317777372353535851937790883648493
    scalar = int.from_bytes(value[-32:], 'little')
    for invalid in (order, order + scalar):
        bad = value[:-32] + invalid.to_bytes(32, 'little')
        changed = Message.from_fields({**signed.fields, 0: bad})
        assert signing.status(changed, pins) == signing.MISMATCH


def test_key_83_is_an_ordinary_unknown_field():
    plain = message('facundo-direct')
    key = DeviceKey(bytes(range(32)))
    value = signing.sign(plain, key).fields[0]
    other = Message.from_fields({**plain.fields, 83: value})
    pins = {(plain.sender, key.public): NOW}
    assert signing.status(other, pins).startswith('Warning! Not signed')
    signed = signing.sign(other, key)
    assert signing.status(signed, pins).startswith('Signed by ')
    assert signing.status(Message.from_fields({**signed.fields, 83: b''}), pins) == signing.MISMATCH


def test_every_field_is_signed():
    key = DeviceKey(bytes(range(32)))
    pins = {('a@b', key.public): NOW}
    fields = Message.compose('a@b', ['c@d', 'e@f'], 'abc', 'text', date=NOW, cc=['g@h'],
                             files=[('a', 'text/plain', b'abc')], reply_to=b'x' * 12, priority=1).fields
    fields.update({11: 2, 12: [{1: 'b', 2: 'text/plain', 3: 4, 4: b'ref'}],
                   13: {1: bytes(8), 2: {4: 'yes'}}, 64: {1: [42]}})
    plain = Message.decode(cbor.encode(fields))
    signed = signing.sign(plain, key)
    assert signing.status(signed, pins).startswith('Signed by a@b ')
    assert signing.status(plain, pins).startswith('Warning! Not signed')
    assert not signing.status(plain, {})
    changes = {1: 2, 2: 'new@b', 3: ['e@f', 'c@d'], 4: ['i@j'], 5: NOW + 1, 6: 'ABC', 7: 'new',
               8: [{**fields[8][0], 3: b'xyz'}], 9: 2, 10: bytes(12), 11: 3,
               12: [{**fields[12][0], 4: b'new'}], 13: {1: bytes(8), 2: {4: 'no'}}, 64: {1: [43]}}
    assert changes.keys() == fields.keys()
    for field, replacement in changes.items():
        changed = Message.decode(cbor.encode({**signed.fields, field: replacement}))
        assert signing.status(changed, pins) == signing.MISMATCH
        assert signing.status(changed, {}) == signing.MISMATCH
    value = signed.fields[signing.SIGNATURE]
    for bad in (None, 1, [], {}, value[:-1], b'\x02' + value[1:], value[:33] + bytes(64),
                value[:1] + bytes(32) + value[33:]):
        changed = Message.decode(cbor.encode({**signed.fields, signing.SIGNATURE: bad}))
        assert signing.status(changed, pins) == signing.MISMATCH


def test_an_office_can_issue_credentials_but_cannot_sign_as_a_contact(tmp_path):
    held = station(tmp_path, 'ana', now=NOW)
    original = message('facundo-direct')
    sender = original.sender
    personal = DeviceKey(bytes(range(32)))
    held.add_contact(sender.upper(), personal.public)
    office = DeviceKey(b'o' * 32)
    impostor = DeviceKey(b'i' * 32)
    held.trust('radiopost.org', OfficeKey(office.public))
    credential = issue(office, serial=1, address=sender, operator='N0CALL', device=impostor.public,
                       issued=NOW, expires=NOW + 100)
    assert held.offices.verify(credential, NOW).address == sender
    for key in (impostor, office):
        forged = signing.sign(original, key)
        assert held.signature_status(forged).endswith(f'have not added. Fingerprint {signing.fingerprint(key.public)}.')
        held.add_contact('someone@else', key.public)
        assert 'different address' in held.signature_status(forged)
    held.add_contact(sender, impostor.public)
    assert held.signature_status(signing.sign(original, personal)).startswith(f'Signed by {sender} ')
    held.forget_contact(sender, impostor.public)
    assert 'different address' in held.signature_status(signing.sign(original, impostor))
    held.close()


def test_personal_key_is_portable_and_never_silently_replaced(tmp_path):
    held = station(tmp_path, 'facundo', now=NOW)
    key = held.signing_key(create=True)
    assert held.device.public != key.public
    with pytest.raises(ValueError, match='own address'):
        held.sign(message('ana-to-facundo'))
    path = held.signing_path
    seed = path.read_bytes()
    assert len(seed) == 32
    other = station(tmp_path / 'other', 'facundo', now=NOW)
    other.signing_path.parent.mkdir(mode=0o700)
    other.signing_path.write_bytes(seed)
    other.signing_path.chmod(0o600)
    assert other.signing_key().public == key.public
    other.close()
    if os.name == 'posix':
        assert path.stat().st_mode & 0o777 == 0o600
        path.chmod(0o644)
        with pytest.raises(ValueError, match='owner'):
            held.sign(message('facundo-direct'))
        path.chmod(0o600)
    for bad in (b'', bytes(32), seed + b'x'):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match='Restore .*hfmodem rp sign --new'):
            held.sign(message('facundo-direct'))
    path.unlink()
    with pytest.raises(ValueError, match='Missing'):
        held.signing_key(create=True)
    with pytest.raises(ValueError, match='Missing .*hfmodem rp sign --new'):
        held.sign(message('facundo-direct'))
    assert not held.queued()
    held.close()


@pytest.mark.parametrize('existing', [False, True])
def test_interrupted_key_write_keeps_the_previous_state(tmp_path, monkeypatch, existing):
    held = station(tmp_path, 'facundo', now=NOW)
    before = held.signing_key(create=existing)
    path = held.signing_path

    def interrupt(source, target):
        assert target == path and Path(source).parent == path.parent
        assert len(Path(source).read_bytes()) == 32
        raise OSError('interrupted')

    with monkeypatch.context() as patch:
        patch.setattr(signing.os, 'replace', interrupt)
        with pytest.raises(OSError, match='interrupted'):
            held.signing_key(create=True, new=existing)
    assert path.exists() == existing
    if existing:
        assert held.signing_key().public == before.public
    else:
        assert held.signing_key() is None
    held.close()


def test_queue_preserves_other_senders_mail_and_air_form(tmp_path):
    relay = station(tmp_path, 'ana', now=NOW)
    relay.signing_key(create=True)
    plain = message('facundo-direct')
    signed = signing.sign(plain, DeviceKey(bytes(range(32))))
    for item in (plain, signed):
        air = b'\0' + item.canonical
        assert relay.queue(item, air) == (item, air)
    assert [row.air for row in relay.queued()] == [b'\0' + item.canonical for item in (plain, signed)]
    relay.close()


def test_signed_size_counts_toward_the_inflate_limit(monkeypatch):
    from hfmodem.radiopost import message as protocol
    plain = message('facundo-direct')
    monkeypatch.setattr(protocol, 'INFLATE_LIMIT', len(plain.canonical) + 99)
    with pytest.raises(ValueError, match='at most'):
        signing.sign(plain, DeviceKey(bytes(range(32))))


def test_signed_delivery_both_ways_and_replay_after_restart(tmp_path):
    one = station(tmp_path, 'facundo', now=NOW)
    two = station(tmp_path, 'ana', now=NOW)
    for sender, recipient in ((one, two), (two, one)):
        recipient.add_contact(sender.credential.address, sender.signing_key(create=True).public)
    out, air = one.queue(one.sign(message('facundo-direct')))
    reply = Message.compose(two.credential.address, [], 'News', 'Body', date=NOW - 86400,
                            cc=[one.credential.address.upper()])
    back, _ = two.queue(two.sign(reply))
    caller = Caller(one, 'N0CALL', clock=lambda: NOW)
    answer = Answerer(two, 'N0CALL', clock=lambda: NOW)
    answer.start()
    data = caller.start()
    while data:
        data = caller.feed(answer.feed(data))
    answer.link_lost()
    assert not caller.failure and not answer.failure
    assert caller.received == [back] and answer.received == [out]
    assert one.signature_status(back) in caller.log_lines
    assert two.signature_status(out) in answer.log_lines
    assert one.signature_status(out, outgoing=True) in caller.log_lines
    assert two.signature_status(back, outgoing=True) in answer.log_lines
    two.mark_read(out.content_id)
    two.close()
    two = Store(two.path, clock=lambda: NOW + 1)
    row, = two.inbox()
    assert row.message.canonical == out.canonical and row.id == out.content_id
    assert two.signature_status(row.message).startswith('Signed by facundo@')
    assert not two.receive(row.id, b'\0' + out.canonical, 99)
    assert two.inbox() == [row] and row.read == NOW

    relay = station(tmp_path / 'relay', 'facundo', now=NOW)
    relay.signing_key(create=True)
    relay.queue(out, air)
    assert relay.queued()[0].air == air
    again = Caller(relay, 'N0CALL', clock=lambda: NOW)
    answer = Answerer(two, 'N0CALL', clock=lambda: NOW)
    answer.start()
    welcome = answer.feed(again.start())
    assert wire.decode(welcome[2:2 + int.from_bytes(welcome[:2], 'big')])[1].decline == [
        [out.content_id, Code.ALREADY_HAVE]]
    answer.feed(again.feed(welcome))
    assert not answer.failure and not answer.received and two.inbox() == [row]
    for held in (one, two, relay):
        held.close()


def test_signature_status_waits_for_the_whole_message(tmp_path):
    one = station(tmp_path, 'facundo', now=NOW)
    two = station(tmp_path, 'ana', now=NOW)
    two.add_contact(one.credential.address, one.signing_key(create=True).public)
    signed, air = one.queue(one.sign(message('facundo-direct')))
    caller = Caller(one, 'N0CALL', clock=lambda: NOW)
    answer = Answerer(two, 'N0CALL', clock=lambda: NOW)
    answer.start()
    answer.feed(caller.start())
    before = answer.log_lines.copy()
    answer.feed(wire.encode(wire.Pdu.MSG, id=signed.content_id, offset=0, total=len(air), data=air[:-1]))
    assert answer.log_lines == before and not answer.received
    answer.feed(wire.encode(wire.Pdu.MSG, id=signed.content_id, offset=len(air) - 1, total=len(air), data=air[-1:]))
    assert answer.received == [signed]
    assert answer.log_lines.count(two.signature_status(signed)) == 1
    one.close()
    two.close()


def test_redirecting_signed_mail_never_confirms_the_sender(tmp_path):
    one = station(tmp_path, 'facundo', now=NOW)
    two = station(tmp_path, 'ana', now=NOW)
    two.add_contact(one.credential.address, one.signing_key(create=True).public)
    signed, air = one.queue(one.sign(message('facundo-to-eoc')))
    assert 'someone else' in two.signature_status(signed)
    caller = Caller(one, 'N0CALL', clock=lambda: NOW)
    answer = Answerer(two, 'N0CALL', clock=lambda: NOW)
    answer.start()
    answer.feed(caller.start())
    pushed = wire.encode(wire.Pdu.MSG, id=signed.content_id, offset=0, total=len(air), data=air)
    receipt = answer.feed(pushed + wire.encode(wire.Pdu.DONE))
    assert wire.decode(receipt[2:])[1].failed == [[signed.content_id, Code.REFUSED_BY_POLICY]]
    assert not two.inbox() and not answer.received
    one.close()
    two.close()


def test_another_session_stored_the_message_after_the_offer(tmp_path):
    one = station(tmp_path, 'facundo', now=NOW)
    two = station(tmp_path, 'ana', now=NOW)
    one.signing_key(create=True)
    signed, air = one.queue(one.sign(message('facundo-direct')))
    caller = Caller(one, 'N0CALL', clock=lambda: NOW)
    answer = Answerer(two, 'N0CALL', clock=lambda: NOW)
    answer.start()
    data = caller.feed(answer.feed(caller.start()))
    assert two.receive(signed.content_id, air, 99)
    two.mark_read(signed.content_id)
    caller.feed(answer.feed(data))
    assert caller.sent == [signed] and not answer.received
    row, = two.inbox()
    assert row.session == 99 and row.read == NOW
    one.close()
    two.close()
