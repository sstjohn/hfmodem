# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path

import pytest

from hfmodem.ax25 import kiss
from hfmodem.contact import vchat as v
from hfmodem.kestrel.broadcast import Broadcast, encode_ui
from hfmodem.tests.contact.test_vchat import Desk, answered, vmail_arrives


CAPTURE = json.loads((Path(__file__).parent / 'fixtures' / 'forwarded-vmail-1024.json').read_text(encoding='utf-8'))
WIRE = bytes.fromhex(CAPTURE['wire_hex'])
MAIL = '<SM><TME:2026-10-25 12:00:00><FRM:K1ABC><TO:W9SSJ><SBJ:Hello><MSG:café\r\n73>'


def notice(d, source='N0BBS', destination='W9SSJ', payload=b'<SMP>', dial=14105000, command=1):
    d.session.broadcast.received(Broadcast(command, source, destination, payload), dial=dial)


def test_notice_from_kiss_is_addressed_persistent_and_never_transmits(tmp_path):
    d = Desk(mailbox=tmp_path, kiss=True)
    before = (list(d.sent), list(d.texts), list(d.tunes))
    d.host.kiss.incoming.append(kiss.encode(encode_ui('N0BBS', 'W9SSJ', b'<SMP>'), 1))
    d.tick()
    assert (d.sent, d.texts, d.tunes) == before
    assert len(d.kinds('vmail_notice')) == 1
    assert any('/vmail collect N0BBS' in line for line in d.said)
    notice(d)  # repeated notice updates the one row
    restarted = Desk(mailbox=tmp_path)
    restarted.do('/vmail pending')
    assert sum('N0BBS: mail notice' in line for line in restarted.said) == 1
    assert not restarted.mailbox.entries()
    restarted.do('/vmail dismiss N0BBS')
    restarted.do('/vmail pending')
    assert restarted.said[-1] == 'no mail notices'


@pytest.mark.parametrize('args', [
    dict(destination='ALL'), dict(destination='N0TEST'), dict(destination='W9SSJ-1'),
    dict(source='W9SSJ'), dict(payload=b'<SMP>hello'), dict(payload=b'\xff'), dict(command=0),
])
def test_other_broadcasts_do_not_become_mail_or_trigger_collection(args):
    d = Desk()
    before = list(d.sent)
    notice(d, **args)
    assert not d.kinds('vmail_notice') and not d.mailbox.entries()
    assert d.sent == before and not d.texts


def test_notification_to_qsy_to_captured_forwarded_mail_and_read(tmp_path):
    d = Desk(mailbox=tmp_path)
    notice(d)
    def connect():
        d.host.data.incoming.append(v.frame_message('<AWQ>'))
        return ['OK', 'CONNECTED W9SSJ N0BBS 500', 'SN -3.0']
    d.host.replies['CONNECT W9SSJ N0BBS'] = connect
    def reply(data):
        d.host.lines('BUFFER 0')
        if data == v.frame_message('<TL>'):
            # The captured aggregate's shape: QSY acceptance and forwarded mail.
            d.host.data.incoming.append(WIRE[:180])
            d.host.data.incoming.append(WIRE[180:])
    d.host.data.respond = reply
    d.do('/vmail collect n0bbs')
    assert not d.kinds('error')
    assert d.flow.dial == v.slot_frequency(20, 1)
    assert d.session.steps is None and d.host.client.connected
    mail = d.mailbox.read(1)
    assert mail['from'] == 'N0VM' and mail['to'] == 'W9SSJ' and mail['via'] == 'N0BBS'
    assert mail['composed_utc'] == '2026-01-04 23:02:35'
    assert mail['subject'] == 'Synthetic forwarded test mail'
    assert mail['body'].endswith('73\r\nPat\r\n')
    assert d.texts.count('5 <SMR>') == 1
    d.do('/vmail 1')
    assert 'relayed by N0BBS' in d.said
    assert 'composed: 2026-01-04 23:02:35 UTC' in d.said
    d.do('/vmail pending')
    assert any('1 received since notice' in line for line in d.said)
    assert len(d.session.mail_collection._load()) == 1
    d.do('/vmail dismiss N0BBS')
    assert len(d.mailbox.entries()) == 1


def test_captured_counted_packet_reassembles_at_every_split():
    expected = WIRE.partition(b' ')[2]
    assert int(WIRE.partition(b' ')[0]) == len(expected)
    for split in range(len(WIRE) + 1):
        parser = v.MessageParser()
        got = parser.feed(WIRE[:split]) + parser.feed(WIRE[split:] + v.frame_message('next'))
        assert got == [expected, b'next']
        assert not parser.pending
        assert v.VMail.parse(got[0].decode()).sender == 'N0VM'


def test_forwarded_counted_terminator_utf8_and_multiple_mail_frames():
    d = answered()
    wire = v.frame_message(MAIL)
    d.host.data.incoming.append(wire[:-1])
    d.tick()
    assert not d.mailbox.entries() and '5 <SMR>' not in d.texts
    d.host.data.incoming.append(wire[-1:] + v.frame_message('<SM><MSG:second>'))
    d.tick()
    assert len(d.mailbox.entries()) == 2 and d.texts.count('5 <SMR>') == 2
    assert d.mailbox.read(1)['body'] == 'café\r\n73'
    assert d.mailbox.read(2)['from'] == 'N0TEST'


def test_retry_after_reconnect_is_acknowledged_without_duplicate_saved_mail(tmp_path):
    d = answered(mailbox=tmp_path)
    vmail_arrives(d, MAIL)
    restarted = answered(mailbox=tmp_path)
    vmail_arrives(restarted, MAIL)
    assert len(restarted.mailbox.entries()) == 1
    assert restarted.texts.count('5 <SMR>') == 1
    assert any('already saved' in line for line in restarted.said)
    vmail_arrives(restarted, MAIL.replace('12:00:00', '12:01:00'))
    assert len(restarted.mailbox.entries()) == 2


@pytest.mark.parametrize('composed', [False, True])
def test_mail_from_another_relay_uses_author_time_without_changing_peer_custody(tmp_path, composed):
    message = MAIL if composed else MAIL.replace('<TME:2026-10-25 12:00:00>', '')
    first = answered(mailbox=tmp_path)
    first.receive(message)
    original = first.mailbox.read(1)
    first.session.parking.store.close()
    first.host.client.close()

    restarted = Desk(mailbox=tmp_path)
    restarted.flow.dial = v.slot_frequency(20, 1)
    restarted.hear('CONNECTED N0BBS W9SSJ 500')
    mail = v.VMail.parse(message)
    # Durable custody still records the station that actually relayed the copy.
    assert restarted.mailbox.duplicate('W9SSJ', 'N0BBS', mail) is None
    restarted.receive(message)
    assert restarted.texts.count('5 <SMR>') == 1
    assert len(restarted.mailbox.entries()) == (1 if composed else 2)
    assert restarted.mailbox.read(1) == original
    if composed:
        assert any('already saved' in line for line in restarted.said)
    else:
        assert restarted.mailbox.read(2)['via'] == 'N0BBS'


@pytest.mark.parametrize('text', [
    MAIL.replace('<FRM:K1ABC>', '<FRM:K1ABC><FRM:K2ABC>'),
    MAIL.replace('2026-10-25', '2026-99-99'),
    MAIL.replace('<FRM:K1ABC>', '<FRM:>'),
    MAIL + '<EG>', MAIL + '<U>', MAIL.replace('<TME:', '<UNKNOWN:'),
])
def test_wrong_recipient_and_unsupported_envelopes_never_acknowledge(text):
    d = answered()
    d.receive(text)
    assert not d.mailbox.entries() and '5 <SMR>' not in d.texts
    assert d.kinds('rx')[-1]['text'] == text


def test_save_failure_does_not_acknowledge_or_lose_live_contact(monkeypatch):
    d = answered()
    def fail(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(d.mailbox, 'store', fail)
    d.receive(MAIL)
    assert '5 <SMR>' not in d.texts and d.host.client.connected
    assert any('custody refused (SMF): disk full' in line for line in d.said)


def test_failed_call_and_cancel_preserve_notice():
    d = Desk()
    notice(d)
    d.do('/vmail collect N0BBS')
    assert len(d.session.mail_collection._load()) == 1 and not d.mailbox.entries()
    assert any('timed out' in line for line in d.said)
    d.host.replies['CONNECT W9SSJ N0BBS'] = ['OK', 'CONNECTED W9SSJ N0BBS 500']
    d.session.command('/vmail collect N0BBS')
    d.drive(until=lambda: d.host.client.connected)
    d.tick()
    d.do('/stop')
    assert len(d.session.mail_collection._load()) == 1
    assert not any('<QSYF>' in text for text in d.texts)


@pytest.mark.parametrize('guard', ['linked', 'pending', 'ptt', 'physical', 'band-fault', 'steps', 'wrong-band', 'closed'])
def test_collection_guards_preserve_notice_and_do_not_tune_or_send(guard):
    d = Desk()
    notice(d, dial=7105000 if guard == 'wrong-band' else 14105000)
    if guard == 'linked':
        d.hear('CONNECTED N0TEST W9SSJ 500')
    elif guard == 'pending':
        d.host.client.pending = True
    elif guard == 'ptt':
        d.host.client.ptt = True
    elif guard == 'physical':
        d.line = True
    elif guard == 'band-fault':
        d.session._band_fault = True
    elif guard == 'steps':
        d.session.steps = iter([None])
    elif guard == 'closed':
        d.host.client.closed = True
    before = (list(d.sent), list(d.texts), list(d.tunes))
    d.session.command('/vmail collect N0BBS')
    assert (d.sent, d.texts, d.tunes) == before
    assert d.kinds('error') and len(d.session.mail_collection._load()) == 1


def test_collection_returns_to_notice_cf_after_passive_tuning():
    d = Desk(**{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 500']})
    notice(d)
    d.flow.dial = 14105750
    d.session.command('/vmail collect N0BBS')
    d.drive(until=lambda: d.host.client.connected)
    assert d.tunes == [14105000]


def test_corrupt_notification_store_is_preserved(tmp_path):
    d = Desk(mailbox=tmp_path)
    path = tmp_path / 'relay-notices.json'
    path.write_text('{bad', encoding='utf-8')
    d.mailbox.close()
    d.mailbox.bind(d.host.client.mycall, d.mailbox.clock, d.host.client.clock)
    notice(d)
    d.do('/vmail pending')
    assert path.read_text(encoding='utf-8') == '{bad' and not d.kinds('vmail_notice')
    assert not d.texts


def test_slot_notice_uses_saved_channel_and_heard_bandwidth():
    d = Desk(**{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 2300', 'SN -5.0']})
    d.hear('CQFRAME N0BBS-12 2300')
    notice(d, dial=14106500)
    d.do('/vmail collect N0BBS')
    assert d.flow.dial == 14106500 and 'BW2300MAX2750' in d.sent
    assert d.texts == ['15 de W9SSJ <R-05>']
    assert d.host.client.connected and not d.kinds('error')


def test_collection_without_notice_warns_and_uses_current_dial():
    d = Desk(**{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 500']})
    d.flow.dial = 14105750
    d.session.command('/vmail collect N0BBS')
    d.drive(until=lambda: d.host.client.connected)
    assert d.flow.dial == 14105750
    assert 'no saved notice from N0BBS; asking' in d.said
    assert 'CONNECT W9SSJ N0BBS' in d.sent
    assert not d.mailbox.entries()


def test_shared_mailbox_notices_are_scoped_to_local_callsign(tmp_path):
    d = Desk(mailbox=tmp_path)
    notice(d)
    d.host.client.mycall = 'N0TEST'
    d.do('/vmail pending')
    assert d.said[-1] == 'no mail notices'
    d.do('/vmail dismiss N0BBS')
    assert len(d.session.mail_collection._load()) == 1


def test_compact_old_direct_mail_retains_compose_time_and_email_author():
    d = answered()
    d.receive('<SM><TME:2026-10-25 12:00:00><SBJ:Old direct><MSG:hi>')
    assert d.mailbox.read(1)['from'] == 'N0TEST'
    assert d.mailbox.read(1)['composed_utc'] == '2026-10-25 12:00:00'
    d.receive(MAIL.replace('K1ABC', 'sender@example.org'))
    assert d.mailbox.read(2)['from'] == 'sender@example.org'
    assert d.texts.count('5 <SMR>') == 2


def test_outgoing_direct_mail_is_not_displayed_as_relayed():
    d = answered()
    d.do('/vmail send Hello')
    d.do('73')
    d.do('.')
    d.do('/vmail 1')
    assert not any('relayed by' in line for line in d.said)


def test_collection_emits_attempt_before_outbound_connect():
    from hfmodem.contact.chat_session import SessionAdapter
    from hfmodem.contact import chat_state as s
    from hfmodem.tests.contact.test_chat_controller import execute
    desk = Desk()
    notice(desk)
    events = []
    desk.session.semantic = lambda kind, **fields: events.append((kind, fields))
    desk.host.replies['CONNECT W9SSJ N0BBS'] = ['OK', 'CONNECTED W9SSJ N0BBS 500']
    port = SessionAdapter(desk.session)
    req, _ = execute(port, s.VMailCollect('N0BBS'))
    for _ in range(30):
        port.poll(.1)
        if desk.host.client.connected:
            break
    assert [(kind, fields) for kind, fields in events if kind == 'attempt_started'] == [
        ('attempt_started', {'peer': 'N0BBS'})]
    attempt = port._attempts[port._attempt]
    assert attempt['request_id'] == req.id
    assert attempt['generation'] == desk.host.client.link_generation
    assert not attempt['ended']


def test_notice_records_the_transmitting_profile_on_another_default_channel(tmp_path):
    from dataclasses import replace
    from hfmodem.contact.chat_channels import vara_channel
    d = Desk(mailbox=tmp_path, kiss=True)
    d.flow._channel = replace(vara_channel(), protocol='pactor', profile='pchat')
    notice(d)
    row, = d.session.mail_collection._load()
    assert (row['protocol'], row['profile']) == ('vara', 'vchat')
@pytest.mark.parametrize('saved', [False, True])
def test_collect_on_current_link_waits_without_reopening_or_reconnecting(saved):
    d = answered()
    if saved:
        notice(d, source='N0TEST')
    before = d.sent[:], d.texts[:]
    d.session.command('/vmail collect N0TEST')
    assert (d.sent, d.texts) == before
    assert d.host.client.connected and not d.kinds('error')
    if not saved:
        assert 'no saved notice from N0TEST; asking' in d.said


@pytest.mark.parametrize('failure', [OSError('notice file unavailable'), ValueError('bad notices')])
def test_linked_collect_defaults_to_peer_when_notices_are_unreadable(monkeypatch, failure):
    d = answered()
    before = d.sent[:], d.texts[:]

    def unavailable():
        raise failure

    monkeypatch.setattr(d.session.mail_collection, '_load', unavailable)
    d.session.command('/vmail collect')
    assert any('Collecting mail from N0TEST on this link' in line for line in d.said)
    assert any('Warning:' in line and 'notices are unavailable' in line for line in d.said)
    assert (d.sent, d.texts) == before and not d.kinds('error')


def test_collect_without_a_call_asks_the_linked_station_else_the_latest_notice():
    d = answered()
    before = d.sent[:], d.texts[:]
    d.session.command('/vmail collect')
    assert 'no saved notice from N0TEST; asking' in d.said
    assert (d.sent, d.texts) == before and not d.kinds('error')
    idle = Desk()
    idle.session.command('/vmail collect')
    assert any('no linked station and no saved notice' in line for line in idle.said + [str(e) for e in idle.kinds('error')])


@pytest.mark.parametrize('command', ['/vmail collect', '/vmail collect N0TEST'])
@pytest.mark.parametrize('saved', [False, True])
def test_linked_pactor_collect_waits_for_readiness_without_reopening(command, saved):
    from hfmodem.contact.wire_profile import PchatWireProfile
    d = Desk(loc='EN63BC')
    profile = PchatWireProfile()
    c = d.host.client
    c.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
    c._messages = profile.parser()
    c.reports_snr = False
    d.hear('CONNECTED W9SSJ N0TEST 500')
    if saved:
        notice(d, source='N0TEST')
    before = d.sent[:], d.texts[:], d.tunes[:]
    d.session.command(command)
    d.tick()
    assert (d.sent, d.texts, d.tunes) == before
    assert d.flow.qsy_phase == 'waiting for peer auto-QSY readiness (<AWQ> or <Q>)'
    assert d.session._mail_collection_generation == c.link_generation
    assert c.connected and not d.kinds('error')


def test_linked_vara_collect_still_qsys_without_repeating_the_opening():
    d = answered(loc='EN63BC')
    d.flow.dial = d.flow.calling_hz
    d.receive('<AWQ>')
    before = d.texts[:]
    def reply(data):
        d.host.lines('BUFFER 0')
        if data == v.frame_message('<TL>'):
            d.host.data.incoming.append(v.frame_message('<QSYR>'))
    d.host.data.respond = reply
    d.do('/vmail collect')
    assert d.texts[len(before):] == ['25 <QSYF>000014104250</QSYF>', '4 <TL>']
    assert d.tunes[-1] == v.slot_frequency(20, 1)
    assert d.texts.count('15 de W9SSJ <R+06>') == 1
    assert d.texts.count('12 <LOC:EN63BC>') == 1
    assert not d.kinds('error')


def test_relay_disabled_does_not_discard_received_notice():
    d = Desk()
    d.session.parking.store.configure(relay=False)
    notice(d)
    assert len(d.session.mail_collection._load()) == 1
    assert not d.texts



def test_collection_from_own_callsign_warns_and_starts_the_requested_call():
    d = Desk(**{'CONNECT W9SSJ W9SSJ': ['OK', 'CONNECTED W9SSJ W9SSJ 500']})
    d.session.command('/vmail collect W9SSJ')
    assert 'CONNECT W9SSJ W9SSJ' in d.sent
    assert any('Warning:' in line and 'own callsign' in line for line in d.said)



@pytest.mark.parametrize('failure', ['corrupt', 'unreadable'])
def test_collection_with_unavailable_notice_store_warns_and_calls(tmp_path, monkeypatch, failure):
    d = Desk(mailbox=tmp_path, **{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 500']})
    path = tmp_path / 'relay-notices.json'
    path.write_text('{bad', encoding='utf-8')
    d.mailbox.close()
    d.mailbox.bind(d.host.client.mycall, d.mailbox.clock, d.host.client.clock)
    if failure == 'unreadable':
        def fail():
            raise OSError('notice store unreadable')
        monkeypatch.setattr(d.session.mail_collection, '_load', fail)
    d.session.command('/vmail collect N0BBS')
    assert 'CONNECT W9SSJ N0BBS' in d.sent
    assert 'no saved notice from N0BBS; asking' in d.said
    assert any('Warning:' in line and 'notices are unavailable' in line for line in d.said)
    assert path.read_text(encoding='utf-8') == '{bad'



def test_collection_can_replace_a_local_mail_draft_with_warning():
    d = Desk(**{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 500']})
    d.session.command('/vmail park K1ABC local draft')
    d.session.command('/vmail collect N0BBS')
    assert 'CONNECT W9SSJ N0BBS' in d.sent
    assert d.session.parking.draft is None
    assert any('Warning:' in line and 'local VMail draft is active' in line for line in d.said)


def test_mail_forwarded_on_the_calling_frequency_during_the_readiness_wait_is_saved():
    """A peer whose QSY never happens delivers on the calling frequency: NC3Z
    2026-12-17 21:15Z sent `<SM><TME:…>` there after an unanswered `<QSYD>`,
    and WX5OKE 2026-12-19 04:40Z sent its traffic there with no `<AWQ>` at all."""
    d = Desk(**{'CONNECT W9SSJ N0BBS': ['OK', 'CONNECTED W9SSJ N0BBS 500']})
    notice(d)
    d.session.command('/vmail collect N0BBS')
    d.drive(until=lambda: (d.flow.qsy_phase or '').startswith('waiting for peer auto-QSY readiness'))
    d.receive('<SM><FRM:REPLY@EXAMPLE.ORG><SBJ:Re: hey><MSG:Thank you\r\n» hope this email finds you well\r\n»>')
    assert d.flow.qsy_phase.startswith('waiting for peer auto-QSY readiness')
    mail = d.mailbox.read(1)
    assert mail['from'] == 'REPLY@EXAMPLE.ORG' and mail['via'] == 'N0BBS'
    assert mail['body'].endswith('well\r\n»') and d.texts == ['5 <SMR>']
    d.drive()
    assert d.flow.dial == 14_105_000 and d.host.client.connected
    assert len(d.mailbox.entries()) == 1 and d.texts == ['5 <SMR>']
