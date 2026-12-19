# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K9AJC's 2026-12-16 counted QSYR, Gmail reply, and opening in one message."""
import json
from pathlib import Path

import pytest

from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_vchat import Desk


if not Path(__file__).with_name('fixtures').joinpath('k9ajc-vmail-1216.json').exists():
    pytest.skip('k9ajc-vmail-1216.json is not in this tree', allow_module_level=True)
CAPTURE = json.loads((Path(__file__).parent / 'fixtures' / 'k9ajc-vmail-1216.json').read_text())
WIRE = bytes.fromhex(CAPTURE['wire_hex'])
TEXT = WIRE.partition(b' ')[2].decode('utf-8')
BODY = ('Thank you\r\n\r\n'
        'On Tue, Dec 15, 2026 at 11:48\u202fPM W9SSJ VIA K9AJC «k9ajc.varac@gmail.com»\r\n'
        'wrote:\r\n\r\n'
        '» what is going on\r\n» hope you are well\r\n»\r\n» \r\n»\r\n» \r\n»\r\n')


def k9ajc_desk(tmp_path):
    desk = Desk(mailbox=tmp_path, loc='EN63BC', **{
        'CONNECT W9SSJ K9AJC': ['OK', 'CONNECTED W9SSJ K9AJC 500', 'SN -2.4']})
    def connected():
        desk.host.data.incoming.append(v.frame_message('<AWQ>'))
        return ['OK', 'CONNECTED W9SSJ K9AJC 500', 'SN -2.4']
    desk.host.replies['CONNECT W9SSJ K9AJC'] = connected
    def reply(data):
        desk.host.lines('BUFFER 0')
        if data == v.frame_message('<TL>'):
            split = WIRE.index(b'\xe2\x80\xaf') + 1
            desk.host.data.incoming.extend((WIRE[:split], WIRE[split:]))
    desk.host.data.respond = reply
    return desk


def test_exact_k9ajc_wire_completes_qsy_stores_mail_shows_opening_and_acknowledges(tmp_path):
    assert len(WIRE) == 254 and WIRE.startswith(b'239 ')
    assert len(TEXT) == 239 and len(TEXT.encode()) == 250
    assert v.frame_message(TEXT) == WIRE
    assert TEXT == ('<QSYR>\r\n<SM><FRM:SAUL.STJOHN@GMAIL.COM><SBJ:Re: hey><MSG:'
                    + BODY + '>\r\nde K9AJC <R-02> <S:VEAB>')

    desk = k9ajc_desk(tmp_path)
    desk.do('/call K9AJC')
    assert desk.flow.qsy_phase is None and desk.session.steps is None
    assert not desk.kinds('error') and not desk.kinds('peer_protocol_error')
    assert [text for _, text in desk.host.client.messages if text == TEXT] == [TEXT]
    assert any(e.kind == 'receiving' and e.raw.endswith(' 239') for e in desk.host.events)
    mail = desk.mailbox.read(1)
    assert (mail['direction'], mail['from'], mail['to'], mail['via']) == (
        'in', 'SAUL.STJOHN@GMAIL.COM', 'W9SSJ', 'K9AJC')
    assert mail['subject'] == 'Re: hey' and mail['body'] == BODY
    assert desk.texts.count('5 <SMR>') == 1
    assert not any('<ER>' in text for text in desk.texts)
    assert desk.texts.index('5 <SMR>') > desk.texts.index('4 <TL>')
    assert any('de W9SSJ <R-02>' in text for text in desk.texts)
    assert any('VMail 1 from SAUL.STJOHN@GMAIL.COM via K9AJC: Re: hey' in line for line in desk.said)
    assert 'K9AJC: de K9AJC <R-02> <S:VEAB>' in desk.said
    assert desk.do('/vmail') and any('SAUL.STJOHN@GMAIL.COM' in line for line in desk.said)
    assert desk.do('/vmail 1')
    assert any('11:48\u202fPM W9SSJ VIA K9AJC «k9ajc.varac@gmail.com»' in line for line in desk.said)


@pytest.mark.parametrize('restart', [False, True])
def test_k9ajc_reoffer_across_connections_acknowledges_existing_inbox_entry(tmp_path, restart):
    # Re-offering is unobserved; replay contact 2's exact fixture after a lost SMR.
    desk = k9ajc_desk(tmp_path)
    desk.do('/call K9AJC')
    first = desk.mailbox.read(1)
    assert 'composed_utc' not in first
    assert desk.texts.count('5 <SMR>') == 1
    desk.hear('DISCONNECTED')
    previous_acks = 0
    if restart:
        previous_acks = desk.texts.count('5 <SMR>')
        desk.session.parking.store.close()
        desk.host.client.close()
        desk = k9ajc_desk(tmp_path)
    desk.do('/call K9AJC')
    assert len(desk.mailbox.entries()) == 1
    assert desk.mailbox.read(1) == first
    assert previous_acks + desk.texts.count('5 <SMR>') == 2
    repeat = 'VMail 1 repeated by K9AJC; already saved, acknowledged; /vmail 1 reads it'
    assert repeat in desk.said
    assert not desk.kinds('error') and not desk.kinds('peer_protocol_error')

    desk.receive(TEXT)
    assert desk.said.count(repeat) == 2
    assert len(desk.mailbox.entries()) == 1
    assert previous_acks + desk.texts.count('5 <SMR>') == 3

    desk.receive(TEXT.replace('Thank you', 'Another reply'))
    assert len(desk.mailbox.entries()) == 2
    assert desk.mailbox.read(2)['body'] == BODY.replace('Thank you', 'Another reply')
    assert previous_acks + desk.texts.count('5 <SMR>') == 4


def test_k9ajc_wire_reassembles_at_every_byte_split_and_counts_utf16_units():
    for split in range(len(WIRE) + 1):
        parser = v.MessageParser()
        assert parser.feed(WIRE[:split]) + parser.feed(WIRE[split:]) == [WIRE[4:]]
        assert not parser.pending
    assert v.frame_message('A😀B') == b'4 A\xf0\x9f\x98\x80B'
    parser = v.MessageParser()
    assert parser.feed(b'4 A\xf0\x9f') == []
    assert parser.progress(2) == 1
    assert parser.feed(b'\x98\x80B') == ['A😀B'.encode()]


def test_vara_progress_screen_uses_the_same_character_unit():
    desk = Desk()
    desk.hear('CONNECTED K9AJC W9SSJ 500')
    generation = desk.host.client.link_generation
    desk.session.handle(v.Event('receiving', '108 239', generation=generation))
    desk.host.now += v.RECEIVING_S
    desk.session.handle(v.Event('receiving', '130 239', generation=generation))
    assert 'receiving from K9AJC: 130 of 239 characters' in desk.said
