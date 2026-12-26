# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every published example: made from its inputs, checked, or refused by name."""
import re

import pytest

from hfmodem.core import cbor
from hfmodem.radiopost import wire
from hfmodem.radiopost.errors import RadioPostError, code_name
from hfmodem.radiopost.identity import (GATEWAY, RECEIVE, SEND, Credential, DeviceKey, PostOffices,
                                        base_call, check_statement, check_time, issue)
from hfmodem.radiopost.message import Message, diagnostic, display_body, id_bytes, id_text, open_air
from hfmodem.radiopost.store import Store

from .vectors import CREDENTIALS, KEYS, MESSAGES, load, message, office_keys, seed

CBOR, PDUS, STATEMENTS = load('cbor'), load('pdus'), load('statements')


def verdict(call):
    try:
        call()
    except RadioPostError as error:
        return code_name(error.code)
    return 'ok'


@pytest.mark.parametrize('case', CBOR['valid'], ids=lambda case: case['what'])
def test_cbor_reads_and_writes_the_same_bytes(case):
    value = cbor.decode_canonical(bytes.fromhex(case['hex']))
    assert cbor.encode(value).hex() == case['hex']
    assert diagnostic(value) == case['diagnostic']


@pytest.mark.parametrize('case', CBOR['invalid'], ids=lambda case: case['why'])
def test_cbor_that_is_not_deterministic_is_refused(case):
    with pytest.raises(ValueError):
        cbor.decode_canonical(bytes.fromhex(case['hex']))


@pytest.mark.parametrize('row', MESSAGES.values(), ids=lambda row: row['name'])
def test_messages(row):
    canonical = bytes.fromhex(row['canonical_hex'])
    decoded = Message.decode(canonical)
    fields = row['fields']
    assert decoded.id == row['content_id_text'] and decoded.content_id.hex() == row['content_id_hex']
    assert id_bytes(decoded.id) == decoded.content_id
    assert all(open_air(bytes.fromhex(form['hex'])) == decoded for form in row['air'])
    assert open_air(decoded.air()) == decoded
    assert len(decoded.air()) <= min(len(form['hex']) // 2 for form in row['air']) + 8
    if not {'flags', 'held', 'form', '64'} & fields.keys():
        written = Message.compose(
            fields['from'], fields['to'], fields['subject'], fields['body'], cc=fields.get('cc', ()),
            files=[(f['name'], f['type'], bytes.fromhex(f['data_hex'])) for f in fields.get('files', ())],
            priority=fields.get('priority', 0), date=fields['date'],
            reply_to=bytes.fromhex(fields['reply_to_hex']) if 'reply_to_hex' in fields else None)
        if all(address == address.lower() for address in decoded.recipients):
            assert written.canonical == canonical
        else:
            assert written.recipients == [address.lower() for address in decoded.recipients]


@pytest.mark.parametrize('case', load('messages')['invalid'] + load('messages')['taken'], ids=lambda case: case['why'])
def test_air_forms_taken_and_refused(case):
    air = bytes.fromhex(case['air_hex'])
    assert verdict(lambda: open_air(air)) == case['expect']
    if case['expect'] == 'ok':
        assert open_air(air).content_id.hex() == case['content_id_hex']


@pytest.mark.parametrize('case', load('messages')['invalid_ids'], ids=lambda case: case['why'])
def test_a_text_that_is_not_a_content_id(case):
    with pytest.raises(ValueError):
        id_bytes(case['text'])


def test_a_form_shows_by_field_number():
    forms = load('forms')
    shown, = forms['shown']
    assert display_body(message(shown['message'])) == shown['text_without_template']
    for row in forms['every_type']['messages']:
        assert display_body(Message.decode(bytes.fromhex(row['canonical_hex']))) == row['text_without_template']


@pytest.mark.parametrize('row', CREDENTIALS.values(), ids=lambda row: row['name'])
def test_credentials_are_issued_and_read(row):
    raw = bytes.fromhex(row['credential_hex'])
    body = {name: value for name, value in row['body'].items() if name not in ('v', 'device_hex')}
    signer = DeviceKey(seed(row['signed_by']))
    assert issue(signer, device=bytes.fromhex(row['body']['device_hex']), **body) == raw
    credential = Credential.parse(raw)
    assert credential.hash.hex() == row['credential_hash_hex'] and credential.kid.hex() == row['kid_hex']
    assert credential.signed.hex() == row['to_be_signed_hex']
    assert {name: getattr(credential, name) for name in body} == body


@pytest.mark.parametrize('case', load('credentials')['verification'], ids=lambda case: case['what'])
def test_credential_verdicts(case):
    offices = PostOffices()
    for domain in case['known_post_offices']:
        for key in office_keys(domain, dns_only=case['dns_only_kids']):
            offices.trust(domain, key)
    for domain, revoked in case['revoked'].items():
        offices.revoked_serials[domain] = set(revoked.get('serials', ()))
        offices.revoked_kids[domain] = {bytes.fromhex(kid) for kid in revoked.get('kids', ())}
    raw = bytes.fromhex(case['credential_hex'] or CREDENTIALS[case['credential']]['credential_hex'])
    need = sum({'send': SEND, 'receive': RECEIVE, 'gateway': GATEWAY}[right] for right in case['need'])
    assert verdict(lambda: offices.verify(raw, case['now'], need)) == case['expect']


@pytest.mark.parametrize('row', STATEMENTS['base_callsigns'], ids=lambda row: row['callsign'])
def test_base_callsigns(row):
    assert base_call(row['callsign']) == row['base']


@pytest.mark.parametrize('row', STATEMENTS['statements'], ids=lambda row: row['name'])
def test_statements_are_signed(row):
    signed = bytes.fromhex(row['statement_hex'])
    key = DeviceKey(seed(CREDENTIALS[row['credential']]['device']))
    assert cbor.encode(cbor.decode_canonical(signed)) == signed
    assert key.sign_statement(signed).hex() == row['signature_hex']


@pytest.mark.parametrize('case', STATEMENTS['verification'], ids=lambda case: case['what'])
def test_statement_verdicts(tmp_path, case):
    signed = bytes.fromhex(case['statement_hex'])
    fields = cbor.decode_canonical(signed)
    credential = Credential.parse(bytes.fromhex(CREDENTIALS[case['credential']]['credential_hex']))
    store = Store(tmp_path / 'station.db')
    for address, nonce in case['seen']:
        store.fresh(address, bytes.fromhex(nonce), case['now'])

    def check():
        check_statement(signed, bytes.fromhex(case['signature_hex']), credential, case['verifier'],
                        exact=case['verifier_role'] == 'gateway')
        if case['sent_nonce_hex'] is not None:
            # A caller rebuilds the statement over its own nonce.
            ours = cbor.encode(fields | {5: bytes.fromhex(case['sent_nonce_hex'])})
            check_statement(ours, bytes.fromhex(case['signature_hex']), credential, case['verifier'])
        elif case['challenge_hex'] is not None:
            ours = cbor.encode(fields | {7: bytes.fromhex(case['challenge_hex'])})
            check_statement(ours, bytes.fromhex(case['signature_hex']), credential, case['verifier'])
        else:
            check_time(fields[4], fields[1], fields[5], case['now'], store)
    assert verdict(check) == case['expect']


@pytest.mark.parametrize('row', PDUS['pdus'], ids=lambda row: row['name'])
def test_pdus(row):
    frames = wire.Frames()
    frames.feed(bytes.fromhex(row['frame_hex']))
    pdu = frames.next()
    assert pdu.hex() == row['pdu_hex'] and frames.next() is None
    kind, fields = wire.decode(pdu)
    assert re.match(r'\w+', row['name'])[0] == kind.name
    assert wire.encode(kind, **vars(fields)).hex() == row['frame_hex']


@pytest.mark.parametrize('case', PDUS['invalid'], ids=lambda case: case['why'])
def test_frames_refused(case):
    frames = wire.Frames(case.get('max_pdu', wire.MAX_PDU))
    frames.feed(bytes.fromhex(case['frame_hex']))
    assert verdict(lambda: wire.decode(frames.next())) == case['expect']


@pytest.mark.parametrize('case', PDUS['subjects'], ids=lambda case: case['what'])
def test_waiting_subjects(case):
    assert wire.cut_subject(case['subject']) == case['cut']


def test_ids_of_every_key():
    from hfmodem.radiopost.identity import key_id
    for key in KEYS.values():
        assert DeviceKey(bytes.fromhex(key['seed_hex'])).public.hex() == key['public_hex']
        assert key_id(bytes.fromhex(key['public_hex'])).hex() == key['kid_hex']
    assert id_text(bytes(12)) == 'a' * 20
