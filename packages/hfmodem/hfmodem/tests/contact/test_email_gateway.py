# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest
from hfmodem.contact import vchat as v
from hfmodem.contact.email_gateway import Email
from hfmodem.tests.contact.test_vchat import Desk


def gateway(service='<S:VE>'):
    d = Desk()
    d.hear('CONNECTED W9SSJ N0TEST 500')
    d.flow.dial = 14_105_750
    if service:
        d.receive(service)
    d.host.data.sent.clear()
    return d


def compose(d):
    d.session.command('/email send recipient@example.org reply@example.net Test subject')
    d.session.command('Hello from W9SSJ')


def test_public_p113_envelope_order_and_reply_address():
    assert Email('a@example.org', 'b@example.net', 'Test', 'Hello').wire() == (
        '<SM><TO:a@example.org><SBJ:Test><MSG:Hello><EG><RE:b@example.net>')


@pytest.mark.parametrize('changes', [dict(recipient='x@y.org>'), dict(reply_to='a\r\n@example.org'),
    dict(subject='inject<EG>'), dict(body='x<ER>'), dict(body='\x00'), dict(body='x'*501),
    dict(recipient='a@example.org,b@example.org'), dict(reply_to='Person <a@example.org>')])
def test_invalid_envelope_rejected(changes):
    fields=dict(recipient='a@example.org', reply_to='b@example.org', subject='test', body='body')
    fields.update(changes)
    with pytest.raises(ValueError):
        Email(**fields).wire()


@pytest.mark.parametrize('service', ['<E>', '<EA>', '<S:VE>', 'hello <S:VEB>', '<S:VEABC>'])
def test_console_to_wire_acceptance_then_gateway_confirmation(service):
    d = gateway(service)
    def reply(data):
        d.host.lines('BUFFER 0')
        d.host.data.incoming.append(v.frame_message('<SMR>'))
    d.host.data.respond = reply
    compose(d)
    d.session.command('.')
    d.tick()
    wire=Email('recipient@example.org','reply@example.net','Test subject','Hello from W9SSJ').wire()
    # Class B, f774ddd2d (P1 session 021 message 126, K9AJC 12-16): the
    # count covers the whole VMail, its closing '>' included.
    assert d.host.data.sent[-1] == v.frame_message(wire)
    assert d.session.email.waiting
    assert not any(e.get('event')=='gateway_reported_sent' for e in d.kinds('email'))
    d.receive('notification <ER>')
    assert not d.session.email.waiting
    assert d.kinds('email')[-1]['event'] == 'gateway_reported_sent'
    assert any('the gateway sent the email' in s for s in d.said)


@pytest.mark.parametrize('service', [None, '<S:VAB>', '<EM:a@example.org>'])
def test_missing_gateway_advertisement_warns_and_sends(service):
    d=gateway(service)
    d.session.command('/email send a@example.org b@example.org Test')
    assert d.session.email.draft is not None
    d.session.command('.')
    assert any('<EG>' in text for text in d.texts)
    assert any('Warning:' in line and 'has not offered email' in line for line in d.said)


def test_service_and_draft_cannot_cross_link_generation():
    d=gateway()
    compose(d)
    d.host.client._retire_link_messages()
    d.receive('<E>')
    d.session.command('.')
    assert not d.texts and 'link changed' in d.said[-1]


def test_old_service_is_not_current_but_operator_send_proceeds_with_warning():
    d=gateway()
    d.hear('DISCONNECTED')
    d.hear('PENDING','CONNECTED W9SSJ OTHER 500')
    d.flow.dial=14_105_750
    d.session.command('/email send a@example.org b@example.org Test')
    d.session.command('.')
    assert any('<EG>' in t for t in d.texts)
    assert any('Warning:' in line and 'has not offered email' in line for line in d.said)


@pytest.mark.parametrize('gate', ['calling', 'exchange'])
def test_cf_and_active_exchange_warn_and_send(gate):
    d = gateway()
    if gate == 'calling':
        d.flow.dial = d.session.calling_hz
    else:
        d.session.steps = iter([.1])
    compose(d)
    d.session.command('.')
    assert any('<EG>' in t for t in d.texts)
    assert any(line.startswith('Warning:') for line in d.said)
    assert d.session.email.waiting


@pytest.mark.parametrize('response', ['<EJ>','<SMF>','<SMFP>','<ER><EJ>'])
def test_rejection_never_claims_sent(response):
    d=gateway()
    d.host.data.respond=lambda data: d.host.data.incoming.append(v.frame_message(response))
    compose(d)
    d.session.command('.')
    d.tick()
    assert any('refused' in e['text'] for e in d.kinds('error'))
    assert not any(e.get('event')=='gateway_reported_sent' for e in d.kinds('email'))


def test_modem_ack_and_smr_without_er_timeout_unknown():
    d=gateway()
    compose(d)
    d.session.command('.')
    d.receive('<SMR>')
    d.host.now+=121
    d.tick()
    assert not d.session.email.waiting
    assert any('no answer from the gateway' in e['text'] for e in d.kinds('error'))
    assert not any(e.get('event')=='gateway_reported_sent' for e in d.kinds('email'))


@pytest.mark.parametrize('action', ['/stop','/bye'])
def test_cancel_wait_never_retries_email(action):
    d=gateway()
    compose(d)
    d.session.command('.')
    d.session.command(action)
    assert not d.session.email.waiting
    assert sum('<EG>' in text for text in d.texts)==1
    assert any('may still go out' in s for s in d.said)


def test_disconnect_and_reconnect_cannot_supply_late_confirmation():
    d=gateway()
    compose(d)
    d.session.command('.')
    d.host.client._line('DISCONNECTED')
    d.host.client._line('PENDING')
    d.host.client._line('CONNECTED W9SSJ OTHER 500')
    d.host.client._text(v.frame_message('<E><ER>'))
    d.session._step()
    assert not any(e.get('event')=='gateway_reported_sent' for e in d.kinds('email'))


def test_stale_er_does_not_confirm_new_send_and_reply_retrieval_is_explicit():
    d=gateway()
    d.receive('<ER>')
    compose(d)
    d.session.command('.')
    d.tick()
    assert d.session.email.waiting
    d.session.command('/email get')
    assert 'Replies go to the external reply email address' in d.said[-1]
    d.session.command('/stop')


def test_draft_bound_and_cancel_send_nothing():
    d=gateway()
    compose(d)
    d.session.command('x'*501)
    assert '500-byte' in d.said[-1]
    d.session.command('/stop')
    assert d.session.email.draft is None and not d.texts


def test_second_email_warns_and_sends_without_attributing_ambiguous_confirmation():
    d = gateway()
    compose(d)
    d.session.command('.')
    d.session.command('/stop')
    d.session.command('/email send other@example.org reply@example.org Second')
    d.session.command('.')
    assert sum('<EG>' in t for t in d.texts) == 2
    assert any('Warning:' in line and 'an email already went on this link' in line for line in d.said)
    before = len([e for e in d.kinds('email') if e.get('event') == 'gateway_reported_sent'])
    d.receive('<ER>')
    assert len([e for e in d.kinds('email') if e.get('event') == 'gateway_reported_sent']) == before
    assert any('for one of the two messages sent' in line for line in d.said)
    d.session.command('/stop')


def test_normal_status_preserves_draft_and_explains_gateway_wait():
    d=gateway()
    compose(d)
    for command in ('/status','/help email','/email status'):
        d.session.command(command)
        assert d.session.email.draft is not None
    assert d.session._operator_phase()[0]=='email-compose'
    d.session.command('.')
    d.session.command('/status')
    assert d.session._operator_phase()[0][0]=='email'
    assert any('email queued' in line for line in d.said)
    d.session.command('/stop')


def test_tags_in_unrelated_vmail_body_do_not_confirm_email():
    d=gateway()
    compose(d)
    d.session.command('.')
    d.receive('<SM><SBJ:unrelated><MSG:literal <ER>>')
    assert d.session.email.waiting
    assert not any(e.get('event')=='gateway_reported_sent' for e in d.kinds('email'))
    d.session.command('/stop')


def test_disconnect_during_draft_never_queues_payload():
    d=gateway()
    compose(d)
    d.hear('DISCONNECTED')
    d.session.command('.')
    assert not any('<EG>' in text for text in d.texts)
    assert d.session.email.draft is not None
    assert any('needs a link' in e['text'] for e in d.kinds('error'))


def test_email_frame_roundtrips_existing_vmail_message_framer():
    email=Email('a@example.org','b@example.org','Test','body')
    text=email.wire()
    # Class B, f774ddd2d (P1 session 021 message 126, K9AJC 12-16): the
    # count covers the whole VMail, its closing '>' included.
    framed=v.frame_message(text)
    parser=v.MessageParser()
    assert parser.feed(framed[:-1])==[]
    assert parser.feed(framed[-1:])==[text.encode()]
