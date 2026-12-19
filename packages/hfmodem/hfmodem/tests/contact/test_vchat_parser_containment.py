# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Malformed peer application bytes are shown raw; the contact, the modem host
and the beacon timer all survive them."""
import pytest
from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk


def linked(**responses):
    d = Desk(**responses)
    d.session.set_beacon(15)
    d.session._beacon_due = d.host.now+900
    d.hear('CONNECTED VE6DNL W9SSJ 500')
    d.flow.dial = 14_105_750
    return d


# CRC-clean level2 DATA, session150046533013; decoded-data.json, samples8150000:8427520.
VE6DNL_PAYLOAD = bytes.fromhex('2164c23c598e5b43873984aad410204081020f140000')


def malformed(d, blob=VE6DNL_PAYLOAD):
    d.host.data.incoming.append(blob)
    d.tick()


def warnings(d):
    return [line for line in d.said if '[framing warning' in line]


def test_malformed_peer_bytes_keep_the_contact_host_and_beacon_schedule():
    d = linked()
    due, expires = d.session._beacon_due, d.session._beacon_expires
    malformed(d)
    d.drive()
    assert d.host.client.connected and not d.host.client.closed
    assert not d.host.command.closed and not d.host.data.closed
    assert d.session.contact is not None and not d.session._closing
    assert d.flow.dial == 14_105_750 and 'DISCONNECT' not in d.sent
    assert d.session.beacon == 15 and d.session._beacon_due == due and d.session._beacon_expires == expires
    evidence = d.kinds('peer_protocol_error')
    assert evidence[0]['hex'] == VE6DNL_PAYLOAD.hex()
    assert evidence[0]['bytes'] == 22 and not evidence[0]['truncated']
    assert not d.kinds('rx') and len(d.kinds('rx_unframed')) == 1
    assert not d.kinds('error')


# VA2OPS, 2026-11-08 20:07:54Z (host.jsonl:453): `25 de VA2OPS <R-05> <S:VEAB>` went
# out as three 9-byte blocks and the first, `25 de VA2`, was lost.
VA2OPS_BLOCKS = (b'OPS <R-05', b'> <S:VEAB>')


def test_a_lost_first_block_shows_the_rest_raw_and_the_next_message_is_read():
    d = linked()
    tags = len(d.kinds('tag'))
    for block in VA2OPS_BLOCKS:
        malformed(d, block)
    d.drive()
    assert d.host.client.connected and 'DISCONNECT' not in d.sent
    assert d.session.contact is not None and not d.session._closing
    assert warnings(d) == [
        'VE6DNL [framing warning: Invalid VARA chat message length; raw]: OPS <R-05',
        'VE6DNL [framing warning: Unframed bytes after a framing error; raw]: > <S:VEAB>']
    assert [e['text'] for e in d.kinds('rx_unframed')] == ['OPS <R-05', '> <S:VEAB>']
    assert len(d.kinds('tag')) == tags and not d.kinds('rx')
    d.receive('still here')
    assert [e['text'] for e in d.kinds('rx')] == ['still here']
    assert not d.host.client._resyncing


def test_a_chunk_that_opens_with_a_length_resyncs_even_when_its_body_is_split():
    d = linked()
    malformed(d, VA2OPS_BLOCKS[0])
    malformed(d, b'10 still ')
    assert not d.kinds('rx')
    malformed(d, b'here')
    assert [e['text'] for e in d.kinds('rx')] == ['still here']
    assert len(d.kinds('rx_unframed')) == 1


def test_unframed_bytes_are_escaped_for_the_screen():
    d = linked()
    malformed(d, b'\x1b[2J\x00ok\xff\r\n')
    assert d.kinds('rx_unframed')[0]['text'] == '\\x1b[2J\\x00ok\\xff\\r\\n'


def test_invalid_utf8_in_counted_frame_is_contained_and_next_message_is_read():
    d = linked()
    contact = d.session.contact
    due, expires = d.session._beacon_due, d.session._beacon_expires
    malformed(d, b'5 caf\xc3')
    assert not warnings(d)
    malformed(d, b'\xff!')
    d.drive()
    assert warnings(d) == [
        'VE6DNL [framing warning: Invalid VARA chat UTF-8; raw]: 5 caf\\xc3\\xff!']
    assert [e['text'] for e in d.kinds('rx_unframed')] == ['5 caf\\xc3\\xff!']
    evidence, = d.kinds('peer_protocol_error')
    assert evidence['reason'] == 'Invalid VARA chat UTF-8'
    assert evidence['hex'] == b'5 caf\xc3\xff!'.hex()
    assert evidence['bytes'] == 8 and not evidence['truncated']
    assert not d.kinds('rx') and not d.kinds('error')
    assert d.host.client.connected and not d.host.client.closed
    assert not d.host.command.closed and not d.host.data.closed
    assert d.session.contact is contact and not d.session._closing
    assert 'DISCONNECT' not in d.sent
    assert (d.session._beacon_due, d.session._beacon_expires) == (due, expires)
    d.receive('still here')
    assert [e['text'] for e in d.kinds('rx')] == ['still here']
    assert not d.host.client._resyncing


def test_ordinary_peer_disconnect_also_keeps_beacon_timer_and_host():
    d = linked()
    due, expires = d.session._beacon_due, d.session._beacon_expires
    d.hear('DISCONNECTED')
    assert d.flow.state is v.State.MONITORING
    assert not d.host.client.closed and d.session.beacon == 15
    assert (d.session._beacon_due, d.session._beacon_expires) == (due,expires)


def test_the_next_framed_delivery_after_malformed_input_is_read_on_the_same_contact():
    d = linked()
    malformed(d)
    d.drive()
    d.receive('still here')
    assert [text for _, text in d.host.client.messages] == ['still here']
    assert d.host.client.connected and 'DISCONNECT' not in d.sent


def test_malformed_input_during_our_transmission_starts_no_close():
    d = linked()
    d.hear('PTT ON')
    malformed(d)
    assert d.session.steps is None and not d.session._closing
    d.hear('PTT OFF')
    d.drive()
    assert d.host.client.connected and 'DISCONNECT' not in d.sent


def test_failure_evidence_is_bounded_and_does_not_guess_resynchronization():
    d = linked()
    malformed(d,b'x'*10000+v.frame_message('<AWQ>'))
    d.drive()
    item = d.kinds('peer_protocol_error')[0]
    assert item['bytes'] == 10007 and len(item['hex']) == 8192 and item['truncated']
    assert not d.host.client.messages and d.host.client.connected
    assert warnings(d)[0].startswith('VE6DNL [framing warning: Invalid VARA chat message length; '
                                 'raw] (first 4096 of 10007 bytes): xxx')


def test_real_host_eof_remains_fatal():
    d = linked()
    d.host.data.incoming.append(b'')
    with pytest.raises(v.HostError,match='closed its command or data port'):
        d.tick()
    assert d.host.client.closed


def test_bbs_wait_survives_malformed_bytes_without_request_retry():
    d = linked()
    d.session.command('/bbs list')
    assert d.session._bbs_waiting
    malformed(d)
    assert d.session._bbs_waiting and d.host.client.connected
    assert sum('<BLR>' in text for text in d.texts) == 1
    assert not d.host.client.closed


def test_email_wait_survives_bad_data_without_resend_or_false_confirmation():
    d = linked()
    due, expires = d.session._beacon_due, d.session._beacon_expires
    d.receive('<S:VE>')
    d.session.command('/email send recipient@example.org reply@example.net Test')
    d.session.command('A test body')
    d.session.command('.')
    assert d.session.email.waiting
    malformed(d)
    assert d.session.email.waiting and d.host.client.connected
    assert (d.session._beacon_due, d.session._beacon_expires) == (due, expires)
    assert sum('<EG>' in text for text in d.texts) == 1
    assert not any(event['event'] == 'gateway_reported_sent' for event in d.kinds('email'))


def test_host_eof_quit_records_local_loss_not_peer_disconnect():
    d = linked()
    d.host.data.incoming.append(b'')
    with pytest.raises(v.HostError):
        d.tick()
    with pytest.raises(v.HostError):
        d.session.quit()
    assert d.kinds('link')[-1]['event'] == 'host_lost'
    assert any('peer disconnect and final unkey are unconfirmed' in line for line in d.said)
    assert not any('VE6DNL disconnected' in line for line in d.said)
    assert 'observed before runtime shutdown' in d.kinds('contact')[-1]['line']


def test_late_bad_bytes_after_ordinary_disconnect_do_not_disable_beacons():
    d = linked()
    d.hear('DISCONNECTED')
    assert d.flow.state is v.State.MONITORING
    malformed(d)
    d.drive()
    assert d.flow.state is v.State.MONITORING and not d.session._closing
    assert not d.host.client.closed and d.session.beacon == 15
    assert not d.kinds('rx_unframed')
    d.host.replies['CQFRAME W9SSJ 500']=['OK','PTT ON','PTT OFF','CANCELPENDING']
    d.host.now = d.session._beacon_due+6
    d.tick()
    d.host.now+=6
    d.tick()
    d.drive()
    assert any(c.startswith('CQFRAME W9SSJ') for c in d.sent)


def test_old_fault_cannot_close_new_link_started_in_same_poll():
    d = linked()
    c = d.host.client
    c._text(VE6DNL_PAYLOAD)
    failed_generation = c.link_generation
    c._line('DISCONNECTED')
    c._line('PENDING')
    c._line('CONNECTED OTHER W9SSJ 500')
    c._text(v.frame_message('new link text'))
    before = len(d.sent)
    d.tick()
    assert c.link_generation != failed_generation and c.connected
    assert 'DISCONNECT' not in d.sent[before:]
    assert any(e['text'] == 'new link text' for e in d.kinds('rx'))
    assert d.kinds('peer_protocol_error')[0]['generation'] == failed_generation


def test_ordinary_disconnect_waits_for_host_and_physical_unkey_before_return():
    d = linked()
    due, expires = d.session._beacon_due, d.session._beacon_expires
    d.line = True
    d.hear('PTT ON', 'DISCONNECTED')
    assert d.session.contact is None and d.session.steps is None
    assert d.flow.state is v.State.CONNECTED and d.flow.dial == 14_105_750
    assert d.session.beacon == 15
    assert d.session._operator_phase()[0] == 'settling'
    d.session.command('/status')
    assert any('waiting for the keying line to settle' in line for line in d.said)
    d.hear('PTT OFF')
    assert d.flow.state is v.State.CONNECTED, 'physical HIGH still defers return'
    assert d.session._operator_phase()[0] == 'settling'
    d.line = False
    d.tick()
    assert d.flow.state is v.State.MONITORING and d.flow.dial == 14_105_000
    assert (d.session._beacon_due, d.session._beacon_expires) == (due, expires)
    d.host.replies['CQFRAME W9SSJ 500'] = ['OK', 'PTT ON', 'PTT OFF', 'CANCELPENDING']
    d.host.now = due + 6
    d.tick()
    d.host.now += 6
    d.tick()
    d.drive()
    assert any(c.startswith('CQFRAME W9SSJ') for c in d.sent)
