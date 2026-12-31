# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import re
import smtplib

import pytest

from hfmodem.core import cbor
from hfmodem.rpoffice import inbound, mail, outbound
from hfmodem.rpoffice.common import dump, encode
from hfmodem.rpoffice.store import Office
from .vectors import air, load, message

DOMAIN = 'radiopost.org'
FACUNDO = 'facundo@radiopost.org'


@pytest.fixture
def tx(tmp_path):
    config = load('email-door')['context']
    office = Office.setup(tmp_path / 'office', DOMAIN, 'KK4ODA', clock=lambda: 1794246000)
    with office.transaction() as tx:
        for addr, entries in config['accounts'].items():
            tx.sql('insert into accounts(address,name,entries) values(?,?,?)', addr,
                   'Facundo' if addr == FACUNDO else 'Shelter 3', dump(entries))
        for addr, senders in config['lists'].items():
            tx.sql('insert into lists values(?,?)', addr, dump(dict(address=addr, senders=senders)))
        tx.sql('insert into peers values(?,?)', 'hampost.org', dump(dict(keys=[dict(public=encode(tx.key().public))])))
        mail.deliver(tx, FACUNDO, message('maria-419'), mid='<CAF.maria.419@mail.example.com>')
        mail.send(tx, message('facundo-reply'))
        yield tx


@pytest.mark.parametrize('section', ['cases', 'lists', 'submissions', 'list_submissions'])
def test_door(tx, section):
    for r in load('email-door')[section]:
        sender = r['mail_from'].lower()
        targets = r['rcpt_to']
        targets = [a.lower() for a in (targets if isinstance(targets, list) else [targets])]
        for addr in targets:
            verdict = inbound.rcpt(tx, sender, addr, r.get('login'))
            assert verdict == r['expect']['rcpt'], r['what']
        if r['expect']['data']:
            raw = r['email'].encode()
            result = inbound.check(tx, inbound.parse(raw), len(raw), sender, targets, login=r.get('login'),
                                   dmarc=r.get('dmarc'), dkim=r.get('dkim_pass'),
                                   limit=r.get('max_email_bytes', 10485760))
            assert result == r['expect']['data'], r['what']


@pytest.mark.parametrize('row', load('email-in')['emails'], ids=lambda r: r['name'])
def test_incoming(tx, row):
    refs = iter(row['context'].get('held_refs', []))
    msg, saved = inbound.convert(tx, inbound.parse(row['email'].encode()), 16384,
                                 row['context'].get('max_air_bytes', 65536), lambda: bytes.fromhex(next(refs)))
    assert msg.body == row['message']['body']
    assert msg.id == row['content_id_text']
    assert msg.canonical.hex() == row['canonical_hex']
    assert len(saved) == len(row['message'].get('held', []))


def test_bounce(tx):
    r = load('email-in')['bounce']
    tx.now = r['arrival']
    report = inbound.failed(tx, inbound.parse(r['email'].encode()))
    assert report.canonical.hex() == r['canonical_hex']


@pytest.mark.parametrize('r', load('email-out')['emails'], ids=lambda r: r['message'])
def test_outgoing(tx, r):
    name = r['message']
    proof = load('api-exchanges')['story'][18]['request']['body']
    proof.update(session=proof['gateway_session'], path=['N1CALL-10'])
    if name.startswith('shelter'):
        proof.update(statement=encode(cbor.encode({2: 'N3CALL'})), path=['N2CALL-5'],
                     started={'shelter3-priority': 1794234060, 'shelter3-213': 1794233340}.get(name, 1794234240),
                     session=re.search('session=([0-9a-f]+)', r['headers']['Radio-Path'])[1])
    email = inbound.parse(outbound.make(tx, air(name), proof, part=bool(r['part_hex'])))
    expected = inbound.parse(r['email'].encode())
    for field in r['headers']:
        if field == 'Content-Type':
            assert email.get_content_type() == expected.get_content_type()
        else:
            assert email[field] == expected[field], field
    assert email.get_body().get_content() == expected.get_body().get_content()
    if r['part_hex']:
        assert list(email.iter_attachments())[-1].get_payload(decode=True).hex() == r['part_hex']


def test_zoom():
    for r in load('email-out')['map_zooms']:
        assert outbound.zoom(r['within']) == r['zoom']


@pytest.mark.parametrize('case', load('lists')['email'], ids=lambda r: r['what'])
def test_list_email(tx, case):
    ctx = load('lists')['email_context']
    for addr, attach in ctx['accounts'].items():
        tx.sql('''insert into accounts(address,settings,entries) values(?,?,?)
                  on conflict(address) do update set settings=excluded.settings,entries=excluded.entries''',
               addr, dump(dict(attach_bytes=attach)), dump(['maria@example.com']))
    for addr, data in ctx['lists'].items():
        tx.sql('insert or replace into lists values(?,?)', addr, dump(dict(data, address=addr)))
    raw = case['email'].encode()
    sender, = inbound.addresses(inbound.parse(raw), 'From')
    assert inbound.receive(tx, raw, sender, case['rcpt_to'], dmarc='pass', dkim=[]) == inbound.TAKEN
    assert [r[0] for r in tx.room.sql('select address from mail where original is not null order by rowid')] == case['expect']['radio']
    copies = [(item['email'].encode(), addr) for item in case['expect']['copies'] for addr in item['to']]
    assert sorted((r[0], r[1]) for r in tx.room.sql('select raw,recipient from outgoing where raw is not null')) == sorted(copies)


def test_mail_handoff(tmp_path):
    from hfmodem.rpoffice.transport import bridge, flush
    from hfmodem.core.paths import unix_address
    office = Office.setup(tmp_path / 'service', DOMAIN, 'KK4ODA')
    with office.transaction() as tx:
        tx.sql('insert into accounts(address,name,entries) values(?,?,?)', FACUNDO, 'Facundo',
               dump(['maria@example.com']))
    raw = load('email-in')['emails'][0]['email'].encode()
    with bridge(office, 1), unix_address(office.root / 'lmtp.sock') as path:
        with smtplib.LMTP(path, local_hostname='localhost', timeout=5) as client:
            with pytest.raises(smtplib.SMTPRecipientsRefused) as exc:
                client.sendmail('unknown@example.com', [FACUNDO], raw)
            assert exc.value.recipients[FACUNDO][0] == 550
            with pytest.raises(smtplib.SMTPDataError) as exc:
                client.sendmail('maria@example.com', [FACUNDO], b'X-RP-Login: maria@example.com\r\n' + raw)
            assert exc.value.smtp_code == 451
            with pytest.raises(smtplib.SMTPDataError) as exc:
                client.sendmail('maria@example.com', [FACUNDO], b'Authentication-Results: dmarc=pass\r\n' + raw)
            assert exc.value.smtp_code == 451
            client.sendmail('maria@example.com', [FACUNDO], b'X-RP-DMARC: pass\r\nX-RP-DKIM: example.com\r\n' + raw)
        with unix_address(office.root / 'submit.sock') as submission:
            with smtplib.LMTP(submission, local_hostname='localhost', timeout=5) as client:
                client.sendmail('maria@example.com', [FACUNDO], b'X-RP-Login: maria@example.com\r\n' + raw)
    with office.transaction() as tx:
        assert mail.waiting(tx, FACUNDO)[0]['third_party']
        mail.send(tx, message('facundo-reply'))
    calls = []

    def refuse(port, sender, addr, raw):
        calls.append(addr)
        raise smtplib.SMTPRecipientsRefused({addr: (550, b'No address')})

    flush(office, 1, refuse)
    flush(office, 1, refuse)
    assert calls == ['maria@example.com']
    with office.transaction() as tx:
        assert mail.waiting(tx, FACUNDO)[-1]['subject'].startswith('Not delivered:')


def test_read_hook(tx):
    from hfmodem.rpoffice.transport import mark_read
    mid = '<CAF.maria.419@mail.example.com>'
    mark_read(tx, FACUNDO, mid)
    assert mail.waiting(tx, FACUNDO)
    tx.sql('update accounts set settings=? where address=?', dump(dict(radio_skips_read=True)), FACUNDO)
    mark_read(tx, FACUNDO, mid)
    assert not mail.waiting(tx, FACUNDO)


def test_form_fields():
    from hfmodem.rpoffice.forms import fields, fills

    def by_number(value):
        if type(value) is dict:
            return {int(k): by_number(v) for k, v in value.items()}
        return [by_number(v) for v in value] if type(value) is list else value

    forms = load('forms')
    for data in (forms, forms['every_type']):
        template = data.get('templates')[0] if data is forms else data
        items = cbor.decode_canonical(bytes.fromhex(template['canonical_hex']))[2]
        fields(items)
        for row in data['checks']:
            assert fills(items, by_number(row['values'])) == (row['expect'] == 'fills the template'), row['what']
        for row in data.get('values_shown', []):
            f = next(f for f in items if f[1] == row['field'])
            assert outbound.show(f, by_number(row['value']), f[2], []) == row['shown']


def test_each_recipient_has_an_attachment_limit(tx):
    from email.message import EmailMessage
    from email.policy import SMTP
    other = 'k1abc@radiopost.org'
    tx.sql('insert into accounts(address,settings) values(?,?)', other, dump(dict(attach_bytes=1)))
    envelope = EmailMessage(policy=SMTP)
    envelope['From'] = 'maria@example.com'
    envelope['To'] = f'{FACUNDO}, {other}'
    envelope.set_content('See attached.')
    envelope.add_attachment(b'123', maintype='application', subtype='octet-stream', filename='data')
    assert inbound.receive(tx, envelope.as_bytes(), envelope['From'], [FACUNDO, other],
                           login='maria@example.com') == inbound.TAKEN
    assert not mail.waiting(tx, FACUNDO)[-1]['held']
    assert mail.waiting(tx, other)[0]['held']
