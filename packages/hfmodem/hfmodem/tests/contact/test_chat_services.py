# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace

import pytest

from hfmodem.contact.chat_channels import Channel, vara_channel
from hfmodem.contact.chat_services import readiness, route
from hfmodem.contact.varac import HostError, VMail
from hfmodem.tests.contact.test_chat_controller import adapter
from hfmodem.contact import chat_state as s


def test_14120_calling_channel_denies_services_and_automatic_forwarding():
    desk, port, _ = adapter(connected=True)
    se = desk.session
    se.flow._channel = Channel('explicit20', 'vara', 20, 14120000, 14120000, 'varac')
    se.flow.dial = 14120000
    for service in ('mail', 'files', 'directory', 'email', 'bbs', 'heard'):
        assert not readiness(se, service).allowed
    before = desk.sent, desk.texts
    with pytest.raises(HostError, match='calling frequency'):
        se.files.guard()
    se.parking.started = se.client.link_generation
    se.parking._deliver()
    assert (desk.sent, desk.texts) == before
    assert port.preflight(s.VMailCompose('subject')).availability == 'blocked'


def test_unverified_dialect_blocks_receive_replies_and_advertisements():
    desk, _, _ = adapter(connected=True)
    se = desk.session
    se.flow._channel = Channel('pactor20', 'pactor', 20, 14120000, 14120000, 'safecomlink')
    se.flow.dial = 14117500
    before = desk.sent, desk.texts
    assert not se.bbs_host.message('<BLR>')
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
        route(se, dict(dial_hz=14105000, protocol='pactor', profile='safecomlink'))
    with pytest.raises(ValueError, match='activation'):
        route(se, dict(dial_hz=14105000, channel='previous'))
    se.flow._channel = replace(vara_channel(), revision=2)
    with pytest.raises(ValueError, match='revision'):
        route(se, dict(dial_hz=14105000, channel_revision=1))



def test_poisoned_attachment_blocks_tx_but_keeps_exit_and_local_views_available():
    desk, port, _ = adapter(connected=True)
    desk.session.link.connected_loss('missing data')
    assert port.preflight(s.ChatSend('hello')).availability == 'blocked'
    assert port.preflight(s.ChatExit()).availability != 'blocked'
    assert port.preflight(s.HeardList()).availability == 'allowed'
