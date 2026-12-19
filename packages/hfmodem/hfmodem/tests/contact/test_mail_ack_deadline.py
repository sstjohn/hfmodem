# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.tests.contact.test_chat_mail_ack import vmail_adapter


def test_unrelated_queue_changes_do_not_renew_a_mail_ack_wait():
    desk, port, events, req = vmail_adapter(buffer=30)
    c, owner = desk.host.client, desk.session.mail_ack
    owner.tick()
    started = owner.progress_at
    for elapsed, buffer in ((60, 40), (120, 30), (181, 40)):
        desk.host.now = owner.started + elapsed
        c.buffer = buffer
        c._writes[elapsed] = (c.link_generation, b'unrelated chat')
        owner.tick()
    assert owner.state == 'unresolved'
    assert owner.progress_at == started
    assert owner.busy and c.connected
    port.poll(0)
    assert req.id in port._results


def test_real_queue_drain_cannot_renew_the_mail_transaction_forever():
    desk, port, events, req = vmail_adapter(buffer=100)
    c, owner = desk.host.client, desk.session.mail_ack
    owner.tick()
    for elapsed in range(60, 601, 60):
        desk.host.now = owner.started + elapsed
        c.buffer -= 1
        owner.tick()
        if elapsed < 600:
            assert owner.state == 'active'
    assert owner.state == 'unresolved'
    assert owner.busy and c.connected
