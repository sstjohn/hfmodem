# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VMail that arrives on an ARDOP chat link: taken, acknowledged, and held or refused when it is for another station."""
import pytest

from hfmodem.contact.vchat import DEFAULT_AWAY, VMail
from hfmodem.contact.wire_profile import ArdopWireProfile, Data2gWireProfile, MercuryWireProfile, PchatWireProfile
from hfmodem.tests.contact.test_pchat_qsy import linked, receive

MODES = [ArdopWireProfile(), MercuryWireProfile(), Data2gWireProfile()]


def link(tmp_path, profile):
    d = linked(tmp_path)
    d.host.client.wire_profile = d.flow.wire_profile = d.session.link.profile = profile
    d.host.client._messages = profile.parser()
    d.host.data.sent.clear()
    return d


def letters(d):
    return [entry for entry in d.mailbox.entries() if entry['direction'] == 'in']


def test_a_letter_is_kept_and_acknowledged_without_a_move_first(tmp_path):
    d = link(tmp_path, ArdopWireProfile())
    letter = d.session.link.profile.vmail(VMail('Antenna', 'The dipole is up.'))
    receive(d, letter)
    assert [entry['subject'] for entry in letters(d)] == ['Antenna']
    assert d.host.data.sent == [d.flow.wire_profile.frame('<SMR>')]
    receive(d, letter)
    assert len(letters(d)) == 1 and d.host.data.sent[1:] == [d.flow.wire_profile.frame('<SMR>')]


@pytest.mark.parametrize('parking, answer', [('on', '<SMR>'), ('off', '<SMFP>')])
def test_a_letter_for_another_station_is_held_or_refused(tmp_path, parking, answer):
    d = link(tmp_path, ArdopWireProfile())
    d.do(f'/vmail parking {parking}')
    receive(d, d.flow.wire_profile.vmail(VMail('Hello', 'For you.', recipient='N0BBS')))
    assert not letters(d) and d.host.data.sent == [d.flow.wire_profile.frame(answer)]
    assert [mail['to'] for mail in d.session.parking.store.pending(d.host.client.mycall)] == (['N0BBS'] if parking == 'on' else [])


def test_taking_mail_neither_moves_the_link_nor_offers_a_service(tmp_path):
    d = link(tmp_path, ArdopWireProfile())
    assert d.session.service_ready('mail', reply=True) and not d.session.service_ready('mail', advertisement=True)
    assert not d.session._mail_receive_enabled


@pytest.mark.parametrize('profile', MODES)
def test_a_letter_that_is_not_utf8_is_neither_kept_nor_acknowledged(tmp_path, profile):
    d = link(tmp_path, profile)
    letter = b'<SM><SBJ:caf\xe9><MSG:na\xefve>'
    receive(d, b'%d %s' % (len(letter), letter))
    assert not letters(d) and not d.host.data.sent


@pytest.mark.parametrize('profile', MODES)
def test_a_held_letter_goes_on_when_its_station_calls(tmp_path, profile):
    d = link(tmp_path, profile)
    store, mycall = d.session.parking.store, d.host.client.mycall
    store.accept(owner=mycall, sender='N0BBS', recipient=d.session.peer, via='N0BBS', subject='Hello',
                 body='For you.', composed=None, contact=0)
    d.session.parking.start_delivery()
    assert not d.host.data.sent
    d.flow.dial += 2500
    d.session.parking.start_delivery()
    sent, = d.host.data.sent
    assert b'<FRM:N0BBS>' in sent and b'<MSG:For you.>' in sent


def test_the_away_message_asks_for_a_letter(tmp_path):
    d = link(tmp_path, ArdopWireProfile())
    d.session.away = DEFAULT_AWAY
    d.session._greet_away()
    assert b'please leave a VMail' in b''.join(d.host.data.sent)


@pytest.mark.parametrize('profile, says', [(ArdopWireProfile(), 'may leave VMails'),
                                           (PchatWireProfile(), 'no VMail is offered')])
def test_away_says_whether_callers_may_leave_mail(tmp_path, profile, says):
    d = link(tmp_path, profile)
    d.do('/away')
    assert says in ' '.join(map(str, d.said))
