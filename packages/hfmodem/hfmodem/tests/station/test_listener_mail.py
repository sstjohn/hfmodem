# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
import time

import pytest
from hfhost.config import ConfigError

from hfmodem.core.config import Listener as ListenerConfig
from hfmodem.station.listener import Answer, MODES
from hfmodem.station.listener_chat import Bridge, chat_record
from hfmodem.station.listener_mail import MailAnswer, mail_call
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect
from hfmodem.winlink import B2FSession, MailClient, compose


@pytest.fixture
def mail(listener, tmp_path):
    received, prepared = [], []
    outgoing = compose('W9SSJ', 'K1ABC', 'reply', 'back to the caller', mid='REPLY0000001')

    def prepare(peer):
        prepared.append(peer)
        return [outgoing], received.append

    client = MailAnswer(listener, mycall='W9SSJ-3', client_sid='LOCAL-7.3', prepare=prepare,
                        directory=tmp_path)
    client.received, client.prepared, client.outgoing = received, prepared, outgoing
    yield client
    client.close()


@pytest.mark.parametrize('mode', MODES)
def test_pat_shaped_caller_waits_for_sid_then_exchanges_both_ways(listener, mail, mode, tmp_path):
    to_caller = []
    listener.hosts[mode] = replace(listener.hosts[mode], write=to_caller.append)
    message = compose('K1ABC', mail.mycall, 'hello', 'from the caller', mid='HELLO0000001')
    calling = B2FSession('K1ABC', target=mail.mycall, outbox=[message])
    caller = MailClient(calling, lambda data: listener.events[mode].append(('data', data)))
    caller.link_up()
    assert not listener.events[mode]
    link = connect(listener, mode, mail.mycall)
    assert to_caller[0].startswith(b'[LOCAL-7.3-B2FHM$]\r')
    assert to_caller[0].split(b'\r') == [b'[LOCAL-7.3-B2FHM$]', b';FW: W9SSJ-10',
                                        b'; K1ABC DE W9SSJ-10>', b'']
    limit = time.monotonic() + 30
    while time.monotonic() < limit:
        while to_caller:
            caller.on_link_data(to_caller.pop(0))
        listener.poll()
        if calling.done and mail.received:
            break
    answering, = mail.received
    assert calling.done and answering.done
    assert not calling.failure and not answering.failure
    assert answering.role == 'answering' and answering.client_sid == 'LOCAL-7.3'
    assert [m.render() for m in calling.inbox] == [mail.outgoing.render()]
    assert [m.render() for m in answering.inbox] == [message.render()]
    assert (tmp_path / f'{message.mid}.b2f').read_bytes() == message.render()
    assert mail.prepared == ['K1ABC']
    assert listener.commands[mode][-1] == ('D' if mode == 'pactor' else 'DISCONNECT')
    assert link.answer is mail.registration.answer
    assert not link.answer.claims(b'anything')


@pytest.mark.parametrize('mode', MODES)
def test_base_call_still_goes_to_chat(listener, mail, mode):
    bridge = Bridge(mode, 'W9SSJ')
    listener.register(Answer(frozenset({'W9SSJ'}), frozenset(MODES), False, chat_record), bridge.connected)
    link = connect(listener, mode)
    assert bridge.link is link and not mail.exchanges and not mail.prepared
    assert b'CONNECTED K1ABC W9SSJ' in bridge.command.incoming


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('caller_first', [False, True])
def test_shared_base_call_warns_and_dispatches(listener, mode, caller_first, tmp_path):
    now, chat, written = [0.], [], []
    listener.clock = lambda: now[0]
    listener.hosts[mode] = replace(listener.hosts[mode], write=written.append)
    listener.register(Answer(frozenset({'W9SSJ'}), frozenset(MODES), False, chat_record), chat.append)
    mail = MailAnswer(listener, mycall='W9SSJ', mail_ssid='W9SSJ', client_sid='LOCAL-1',
                      prepare=lambda peer: ([], lambda session: None), directory=tmp_path)
    try:
        link = connect(listener, mode)
        assert not written and not chat
        if caller_first:
            listener.events[mode].append(('data', b'5 <AWQ>'))
            listener.poll()
            assert chat == [link] and not written
        else:
            now[0] = 3.
            listener.poll()
            assert written[0].startswith(b'[LOCAL-1-B2FHM$]') and not chat
            assert written[0].split(b'\r') == [b'[LOCAL-1-B2FHM$]', b';FW: W9SSJ',
                                               b'; K1ABC DE W9SSJ>', b'']
        assert any('mail and chat share W9SSJ' in w and 'mail speaks first' in w for w in listener.warnings)
    finally:
        mail.close()


def test_default_config_and_override(listener, mail):
    assert mail.mycall == 'W9SSJ-10'
    assert mail_call('W9SSJ-3', 'w9ssj-7') == 'W9SSJ-7'
    assert mail_call('W9SSJ', 'W9SSJ-7', 'W9SSJ') == 'W9SSJ'
    assert mail.registration.answer.modes == set(MODES)
    assert ListenerConfig(mail_ssid='W9SSJ-7').mail_ssid == 'W9SSJ-7'
    with pytest.raises(ConfigError, match='mail_ssid'):
        ListenerConfig(mail_ssid='CALL\rINJECT')


def test_disconnect_saves_incomplete_exchange_once(listener, mail):
    listener.hosts['vara'] = replace(listener.hosts['vara'], write=lambda data: None)
    connect(listener, 'vara', mail.mycall)
    listener.events['vara'].append(('line', 'DISCONNECTED'))
    listener.poll()
    listener.poll()
    session, = mail.received
    assert not session.done


def test_close_waits_for_the_ptc_payload_queue(listener, mail):
    drained = [False]
    listener.hosts['pactor'] = replace(listener.hosts['pactor'], write=lambda data: None,
                                      drained=lambda: drained[0])
    connect(listener, 'pactor', mail.mycall)
    listener.events['pactor'].append(('data', b'[PEER-1-B2F$]\rFQ\r'))
    listener.poll()
    assert not mail.received and listener.commands['pactor'][-1] != 'D'
    drained[0] = True
    listener.poll()
    session, = mail.received
    assert session.done and listener.commands['pactor'][-1] == 'D'


def test_registration_uses_only_live_modes(listener, tmp_path):
    listener.drop('vara')
    mail = MailAnswer(listener, mycall='W9SSJ', client_sid='LOCAL-1',
                      prepare=lambda peer: ([], lambda session: None), directory=tmp_path)
    assert mail.registration.answer.modes == {'pactor', 'ardop'}
    mail.close()


def test_pactor_skips_a_mail_call_longer_than_eight_characters(listener, tmp_path):
    mail = MailAnswer(listener, mycall='KD9ABCD', client_sid='LOCAL-1',
                      prepare=lambda peer: ([], lambda session: None), directory=tmp_path)
    assert mail.mycall == 'KD9ABCD-10'
    assert not any('KD9ABCD-10' in command for command in listener.commands['pactor'])
    assert any('KD9ABCD-10' in command for command in listener.commands['vara'])
    assert any('KD9ABCD-10' in command for command in listener.commands['ardop'])
    long_warnings = [w for w in listener.warnings if 'at most 8 characters' in w]
    assert long_warnings == ['pactor: callsigns are at most 8 characters; KD9ABCD-10 cannot be armed']
    mail.close()


@pytest.mark.parametrize('mode', MODES)
def test_a_broken_receive_clears_the_hosts_queue_before_it_disconnects(listener, mail, mode):
    listener.hosts[mode] = replace(listener.hosts[mode], write=lambda data: None,
                                   clear=lambda: listener.commands[mode].append('cleared'))
    connect(listener, mode, mail.mycall)
    listener.events[mode].append(('data', b'[PEER-1-B2F$]\rFC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r1751 '))
    listener.poll()
    session, = mail.received
    assert session.receive_failed
    assert listener.commands[mode][-2:] == ['cleared', 'D' if mode == 'pactor' else 'DISCONNECT']
