# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.contact import chat_state as s
from hfmodem.contact import varac as v
from hfmodem.contact.chat_channels import Channel, vara_channel
from hfmodem.contact.chat_link import LinkEvent
from hfmodem.tests.contact.test_chat_controller import adapter, execute
from hfmodem.tests.contact.test_varac import Desk, Host


@pytest.mark.parametrize('loss', ['connected-gap', 'unknown-write'])
@pytest.mark.parametrize('disconnects', [False, True])
def test_fenced_attachment_finishes_close_and_contact(loss, disconnects):
    desk, port, _ = adapter(connected=True, **{
        'DISCONNECT': ['OK'], 'ABORT': ['OK', 'PTT OFF']})
    link = desk.session.link
    if loss == 'connected-gap':
        link.accept(LinkEvent(link.scope, 'connected-gap', 'lost connected bytes'))
    else:
        desk.host.client.semantic('write_completed', write_id=1, disposition='unknown')
    assert link.fenced and link.recovery_required
    texts, tunes = desk.texts[:], desk.tunes[:]
    req, initial = execute(port, s.ChatClose())
    assert initial.state == 'running' and 'DISCONNECT' in desk.sent
    if disconnects:
        desk.host.lines('DISCONNECTED', 'PTT OFF')
    for _ in range(150):
        port.poll(.1)
        if req.id in port._results and desk.session.contact is None:
            break
    assert desk.session.steps is None
    assert desk.session.contact is None
    assert port._results[req.id].state == 'done'
    assert ('ABORT' in desk.sent) == (not disconnects)
    assert not desk.host.client.connected
    assert link.fenced and link.recovery_required
    assert desk.texts == texts and desk.tunes == tunes


def test_saved_channel_unsuffixed_cq_can_be_answered():
    desk = Desk(**{'CONNECT W9SSJ K7QB': ['OK']})
    desk.flow._channel = Channel('explicit20', 'vara', 20, 14120000, 14120000, 'varac')
    desk.flow.dial = 14120000
    desk.hear('CQFRAME K7QB 500')
    entry = desk.session.heard[-1]
    assert entry.observation.dial_hz == 14120000
    assert desk.session.where(entry) == 14120000
    assert desk.session.check_answer(entry.n) is entry
    desk.session.command(f'/answer {entry.n}')
    assert 'CONNECT W9SSJ K7QB' in desk.sent
    assert desk.flow.dial == 14120000 and not desk.tunes
    desk.session.quit()


def test_broadcast_slot_selection_respects_saved_channel_without_slots():
    desk = Desk(kiss=True)
    desk.flow._channel = Channel('explicit20', 'vara', 20, 14120000, 14120000, 'varac')
    desk.flow.dial = 14120000
    desk.do('/auto off')
    armed = desk.armed[:]
    desk.do('/all slot 11')
    assert any('slot is not in the active channel plan' in line for line in desk.said)
    assert desk.session.broadcast.selected is None
    assert desk.flow.dial == 14120000 and not desk.tunes
    assert desk.armed == armed
    desk.do('/all hello')
    assert not desk.host.kiss.sent


def test_six_metre_default_channel_supports_startup_and_band_transitions():
    channel = vara_channel(6)
    flow = v.Flow(Host().client, lambda dial: None, band=6)
    assert flow.channel_plan == channel
    assert flow.calling_hz == 50330000
    assert dict(channel.slots)[11] == 50330750
    desk = Desk()
    desk.do('/band 6')
    assert desk.flow.band == 6 and desk.flow.dial == 50330000
    assert desk.flow.state is v.State.MONITORING
    desk.do('/band 20')
    assert desk.flow.band == 20 and desk.flow.dial == 14105000
    assert not desk.kinds('error')
