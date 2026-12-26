# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.contact.chat_channels import Channel, vara_channel
from hfmodem.contact.chat_services import readiness, route
from hfmodem.contact.vchat import HostError, VMail
from hfmodem.tests.contact.test_chat_controller import adapter
from hfmodem.contact import chat_state as s


def test_14120_calling_channel_denies_services_and_automatic_forwarding():
    desk, port, _ = adapter(connected=True)
    se = desk.session
    se.flow._channel = Channel('explicit20', 'vara', 20, 14120000, 14120000, 'vchat')
    se.flow.dial = 14120000
    for service in ('mail', 'files', 'directory', 'email', 'bbs', 'heard'):
        assert not readiness(se, service).allowed
    before = desk.sent, desk.texts
    se.files.guard()
    assert any('Warning:' in line and 'calling frequency' in line for line in desk.said)
    se.parking.started = se.client.link_generation
    se.parking._deliver()
    assert (desk.sent, desk.texts) == before
    assert port.preflight(s.VMailCompose('subject')).availability == 'allowed'


def test_unverified_transmitting_dialect_blocks_unasked_mail_and_answers_a_directory_request():
    desk, _, _ = adapter(connected=True)
    se = desk.session
    from hfmodem.contact.wire_profile import PchatWireProfile
    se.link.profile = se.flow.wire_profile = PchatWireProfile()
    se.flow.dial = 14104250
    assert se.bbs_host.message('<BLR>') and '<BLJ>' in desk.texts[-1]
    before = desk.sent, desk.texts
    se.parking.deposit(VMail('subject', 'body', recipient='K1ABC'))
    se._take(VMail('subject', 'body'))
    se.bbs_host.advertise()
    assert se.flow.services is None
    se.parking.start_delivery()
    assert (desk.sent, desk.texts) == before


def test_service_generation_ownership_and_settled_exchanges():
    desk, _, _ = adapter(connected=True)
    se = desk.session
    assert readiness(se, 'mail').allowed
    assert not readiness(se, 'mail', generation=999).allowed
    se.link.valid = lambda: False
    assert not readiness(se, 'files', reply=True).allowed
    assert not readiness(se, 'bbs', advertisement=True).allowed
    se.link.valid = lambda: True
    se._opening = True
    assert not readiness(se, 'mail', settled=True).allowed


def test_collection_route_provenance_and_exact_lookup():
    desk, _, _ = adapter()
    se = desk.session
    assert route(se, dict(dial_hz=14105000)) is None
    assert route(se, dict(dial_hz=14104250)) == 1
    with pytest.raises(ValueError):
        route(se, dict(dial_hz=14104251))
    with pytest.raises(ValueError, match='protocol/profile'):
        route(se, dict(dial_hz=14105000, protocol='pactor', profile='pchat'))
    with pytest.raises(ValueError, match='activation'):
        route(se, dict(dial_hz=14105000, channel='previous'))
    # A notice saved before a band change still names a dial this channel reaches.
    se.flow._channel = replace(vara_channel(), revision=2)
    assert route(se, dict(dial_hz=14105000, channel_revision=1)) is None
    assert route(se, dict(dial_hz=14104250, channel_revision=1)) == 1


def test_poisoned_attachment_blocks_tx_but_keeps_exit_and_local_views_available():
    desk, port, _ = adapter(connected=True)
    desk.session.link.connected_loss('missing data')
    assert port.preflight(s.ChatSend('hello')).availability == 'blocked'
    assert port.preflight(s.ChatExit()).availability != 'blocked'
    assert port.preflight(s.HeardList()).availability == 'allowed'


def test_services_and_routes_use_the_link_mode_on_another_default_channel():
    desk, port, _ = adapter(connected=True)
    se = desk.session
    se.flow._channel = replace(vara_channel(), protocol='pactor', profile='pchat')
    se.flow.dial = 14104250
    assert readiness(se, 'mail').allowed
    identity = port.project().identity
    assert (identity.protocol, identity.profile) == ('vara', 'vchat')
    desk.hear('CQFRAME K7QB-1 500')
    entry = se.heard[-1]
    assert entry.observation.profile == 'vchat'
    assert se.check_answer(entry.n) is entry
    assert route(se, dict(dial_hz=14104250)) == 1
    with pytest.raises(ValueError, match='protocol/profile'):
        route(se, dict(dial_hz=14104250, protocol='pactor', profile='pchat'))


@pytest.mark.parametrize('gate', ['dialect', 'calling', 'settled'])
def test_operator_gate_warns_and_queues_while_automatic_stays_gated(gate):
    desk, _, _ = adapter(connected=True)
    se = desk.session
    if gate == 'dialect':
        se.link.profile = replace(se.link.profile, verified_services=frozenset())
    elif gate == 'calling':
        se.flow.dial = se.calling_hz
    else:
        se._opening = True
    assert not readiness(se, 'heard', settled=True).allowed
    se.command('/inquire heard')
    assert desk.texts[-1] == '5 <LHR>'
    assert any(line.startswith('Warning:') for line in desk.said)


@pytest.mark.parametrize('hard', ['generation', 'ownership', 'fenced', 'retired', 'recovery', 'closed', 'unlinked'])
def test_operator_cannot_override_unavailable_attachment(hard):
    desk, _, _ = adapter(connected=True)
    se = desk.session
    policy = dict(operator=True)
    if hard == 'generation':
        policy['generation'] = 999
    elif hard == 'ownership':
        se.link.valid = lambda: False
    elif hard in ('fenced', 'retired'):
        setattr(se.link, hard, True)
    elif hard == 'recovery':
        se.link.recovery_required = True
    else:
        setattr(se.client, 'closed' if hard == 'closed' else 'connected', hard == 'closed')
    before = list(desk.texts)
    with pytest.raises(HostError):
        se.require_service('mail', **policy)
    assert desk.texts == before


@pytest.mark.parametrize('protocol', ['pactor', 'ardop'])
def test_interactive_board_admission_keeps_calling_frequency_and_attachment_checks(protocol):
    from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile
    desk, _, _ = adapter(connected=True)
    session = desk.session
    profile = PchatWireProfile() if protocol == 'pactor' else ArdopWireProfile()
    session.link.profile = session.flow.wire_profile = profile
    assert readiness(session, 'bbs').allowed
    assert not readiness(session, 'bbs', advertisement=True).allowed
    assert readiness(session, 'files').allowed
    session.flow.dial = session.calling_hz
    assert not readiness(session, 'files').allowed
    assert not readiness(session, 'bbs').allowed
    session.flow.dial += 2500
    session.link.fenced = True
    assert not readiness(session, 'bbs').allowed
