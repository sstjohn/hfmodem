# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import replace
from threading import Event
import time

import pytest

from hfmodem.contact.chat_channels import Channel, Channels, ChannelSwitch, vara_channel
from hfmodem.contact.chat_link import CallingRecord, LinkEvent
from hfmodem.contact.data_writer import DataWriter, WriterUnavailable
from hfmodem.contact.vchat import Identification, VMail
from hfmodem.tests.contact.test_data_writer import Stream
from hfmodem.tests.contact.test_vchat import Desk


def bound():
    desk = Desk()
    return desk, desk.session.link



def advance(link):
    if not link.client.closed:
        link.client.poll(0)
    link.poll_operations()

def finish(link, ident, limit=20):
    for _ in range(limit):
        advance(link)
        if link.operation(ident):
            return link.operation(ident)
    pytest.fail('operation did not finish')


class OwnerRequest:
    def __init__(self, *, done=False):
        self.done, self.cancelled, self.error = done, False, None
        self.host_retired = self.writer_retired = self.modem_retired = False

    def cancel(self, *, timeout):
        if not self.done:
            self.done = self.cancelled = True


def test_saved_channel_roundtrip_selection_and_revision(tmp_path):
    channels = Channels(tmp_path / 'channels.json')
    pactor = Channel('pactor20', 'pactor', 20, 14120000, 14120000, 'pchat',
                     options=(('monitor_source', 'capture'),))
    channels.save(vara_channel())
    channels.save(pactor)
    assert Channels(channels.path).select('pactor20') == pactor
    assert channels.select('pactor20') == pactor
    assert channels.selected == pactor
    with pytest.raises(ValueError, match='newer revision'):
        channels.save(replace(pactor, dial_hz=14117500))
    with pytest.raises(ValueError, match='USB passband'):
        replace(pactor, dial_hz=14349900)
    assert replace(vara_channel(), slots=((1, 14107500),)).slot_for(14107500) == 1
    assert dict(vara_channel().slots)[1] == 14104250
    assert dict(vara_channel().slots)[11] == 14105750


def test_profile_preserves_exact_vara_bytes():
    desk, link = bound()
    c = desk.host.client
    c.connected = True
    # Class B, f774ddd2d (K9AJC 12-16 host.jsonl:359): VARA chat counts
    # UTF-16 units, like the peer.
    for text, expected in (
        ('hello\n', b'6 hello\n'),
        ('é <NAME:José>\r\n', b'15 \xc3\xa9 <NAME:Jos\xc3\xa9>\r\n'),
        ('<QSYF>000014104250</QSYF>', b'25 <QSYF>000014104250</QSYF>'),
    ):
        c.send_text(text)
        assert c.data_socket.sent[-1] == expected
    c.send_vmail(VMail('subject', 'body'))
    # Class B, f774ddd2d (P1 session 021 message 126): the count covers the
    # whole VMail, its closing '>' included.
    assert c.data_socket.sent[-1] == b'27 <SM><SBJ:subject><MSG:body>'
    assert link.profile.tag('R', -4) == '<R-04>'


@pytest.mark.parametrize('fail', (False, True))
def test_link_write_fifo_bounds_terminal_results_and_poison(fail):
    desk, link = bound()
    c = desk.host.client
    c.connected = True
    stream = Stream(fail=fail)
    c.data_writer = DataWriter(stream, max_bytes=6, max_frames=2)
    try:
        scope = link.scope
        first = link.write(scope, b'abc')
        assert stream.entered.wait(5)
        second = link.write(scope, b'def')
        with pytest.raises(WriterUnavailable, match='full'):
            link.write(scope, b'g')
        with pytest.raises(WriterUnavailable, match='stale'):
            link.write(replace(scope, channel_revision=99), b'x')
        stream.release.set()
        end = time.monotonic() + 5
        while c.data_writer.pending and time.monotonic() < end:
            Event().wait(.001)
        results = link.write_results()
        assert [(e.operation_id, e.kind) for e in results] == [(str(first), 'unknown' if fail else 'complete'),
                                                               (str(second), 'cancelled' if fail else 'complete')]
        assert all(e.scope == scope for e in results)
        assert stream.writes == ([] if fail else [b'abc', b'def'])
        if fail:
            assert link.fenced and link.recovery_required
            with pytest.raises(WriterUnavailable):
                link.write(scope, b'z')
        assert link.write_results() == ()
    finally:
        c.data_writer.close()


def test_stale_events_connected_gap_and_receive_overflow_discard_parser():
    desk, link = bound()
    c = desk.host.client
    c.connected = True
    scope = link.scope
    assert not link.accept(LinkEvent(replace(scope, generation=99), 'bytes', b'5 hello'))
    assert not c.messages
    assert link.accept(LinkEvent(scope, 'bytes', b'5 he'))
    assert c._messages.pending
    link.accept(LinkEvent(scope, 'connected-gap', 'dropped chunk'))
    assert not c._messages.pending and link.recovery_required
    assert not link.accept(LinkEvent(scope, 'bytes', b'llo'))
    assert not c.messages
    desk, link = bound()
    for _ in range(128):
        link.accept(LinkEvent(link.scope, 'heard', 'observation'))
    assert not link.accept(LinkEvent(link.scope, 'heard', 'overflow'))
    assert not link.recovery_required
    assert link.poll_events()[0].kind == 'gap'
    assert not link.accept(LinkEvent(link.scope, 'bytes', b'x' * 262145))
    assert link.recovery_required


@pytest.mark.parametrize('boundary', ('id', 'owner', 'tuned'))
@pytest.mark.parametrize('revoke', (False, True))
def test_retune_cancellation_and_revocation_keep_actual_dial_and_reservation(boundary, revoke):
    desk, link = bound()
    se = desk.session
    live = [True]
    request = OwnerRequest()
    calls = []
    def retune(channel, valid):
        calls.append((channel, valid))
        return request
    link.bind_owner(se, retune=retune, valid=lambda: live[0])
    se.owed = True
    def identify():
        yield
        return Identification(True, 0)
    se.identify = identify
    target = replace(link.channel, dial_hz=14117500, revision=2)
    ident = link.retune(link.scope, target)
    assert not calls and link.fenced
    advance(link)
    advance(link)
    if boundary != 'id':
        for _ in range(4):
            advance(link)
            if calls:
                break
        assert calls
    if boundary == 'tuned':
        se.flow.dial = target.dial_hz
        request.done = True
    if revoke:
        live[0] = False
    else:
        link.cancel(ident)
    result = finish(link, ident)
    assert result.outcome == 'cancelled'
    assert result.actual_dial == (target.dial_hz if boundary == 'tuned' else 14105000)
    assert link.fenced and link.recovery_required
    assert se.owed == (boundary == 'id')
    if calls and boundary != 'tuned':
        assert request.cancelled
        assert not calls[0][1]()


def test_failed_identification_and_retirement_proofs_block_replacement():
    desk, link = bound()
    se = desk.session
    se.owed = True
    se.identify = lambda: Identification(True, 0, succeeded=False)
    link.bind_owner(se, retire=lambda: OwnerRequest(done=True))
    created = []
    switch = ChannelSwitch(link, lambda channel: created.append(channel))
    switch.activate(vara_channel(40))
    for _ in range(5):
        switch.poll()
    assert not created and switch.error and se.owed and link.fenced
    desk, link = bound()
    request = OwnerRequest(done=True)
    link.bind_owner(desk.session, retire=lambda: request)
    switch = ChannelSwitch(link, lambda channel: created.append(channel))
    switch.activate(vara_channel(40))
    for _ in range(5):
        switch.poll()
    assert not created and 'owners' in switch.error


def test_successful_switch_waits_for_all_owners_and_unkey():
    desk, link = bound()
    request = OwnerRequest()
    link.bind_owner(desk.session, retire=lambda: request)
    created = []
    replacement = object()
    switch = ChannelSwitch(link, lambda channel: created.append(channel) or replacement)
    target = vara_channel(40)
    ident = switch.activate(target)
    switch.poll()
    switch.poll()
    switch.poll()
    assert not created and link.fenced
    request.done = request.host_retired = request.writer_retired = request.modem_retired = True
    switch.poll()
    assert link.operation(ident).outcome == 'complete'
    assert link.retired and switch.link is replacement and created == [target]


@pytest.mark.parametrize('revoked', (False, True))
def test_retirement_cancel_or_revoke_and_timeout_block_replacement(revoked):
    desk, link = bound()
    request = OwnerRequest()
    live = [True]
    link.bind_owner(desk.session, retire=lambda: request, valid=lambda: live[0])
    ident = link.retire(link.scope)
    advance(link)
    advance(link)
    advance(link)
    if revoked:
        live[0] = False
    else:
        link.cancel(ident)
    assert finish(link, ident).outcome == 'cancelled'
    assert request.cancelled and link.fenced and not link.retired
    desk, link = bound()
    link.bind_owner(desk.session, retire=lambda: OwnerRequest())
    ident = link.retire(link.scope)
    desk.host.now += 31
    assert finish(link, ident).outcome == 'failed'
    assert link.fenced


def test_wire_profile_bounds_encoded_bytes_without_truncation_and_retires_overflow():
    desk, link = bound()
    profile = replace(link.profile, max_text_bytes=4)
    # Class B, f774ddd2d (K9AJC 12-16 host.jsonl:359): VARA chat counts
    # UTF-16 units, like the peer.
    assert profile.frame('éé') == b'2 \xc3\xa9\xc3\xa9'
    with pytest.raises(ValueError, match='encoded text'):
        profile.frame('ééa')
    c = desk.host.client
    c.connected = True
    c._text(b'1000001 x')
    assert link.fenced and link.recovery_required and not c._messages.pending
    assert not link.accept(LinkEvent(link.scope, 'bytes', b'5 hello'))
    assert not c.messages


def test_owner_timeout_reports_failure_and_retains_live_request_and_reservation():
    desk, link = bound()
    request = OwnerRequest()
    request.cancel = lambda **kwargs: None
    link.bind_owner(desk.session, retire=lambda: request)
    ident = link.retire(link.scope)
    advance(link)
    advance(link)
    advance(link)
    desk.host.now += 31
    result = finish(link, ident)
    assert result.outcome == 'failed' and result.actual_dial is None
    assert link.fenced and link._unfinished and not link.retired
    with pytest.raises(WriterUnavailable, match='not retired'):
        link.retire(link.scope)
    request.done = True
    advance(link)
    assert not link._unfinished and not link.retired
    assert link.operation(ident) == result


def test_scoped_configure_connect_disconnect_and_typed_events_keep_wire_order():
    from hfmodem.contact.chat_link import VChatLink
    from hfmodem.tests.contact.test_vchat import Host
    host = Host(replies={
        'CONNECT W9SSJ K7QB': ['OK', 'PENDING', 'CONNECTED W9SSJ K7QB 500', 'PTT OFF'],
        'DISCONNECT': ['OK', 'DISCONNECTED'],
    })
    link = VChatLink(host.client, vara_channel())
    events = []
    def run(ident):
        for _ in range(20):
            events.extend(link.poll(0))
            if result := link.operation(ident):
                assert result.outcome == 'complete', result
                return result
        pytest.fail('control did not complete')
    run(link.configure(link.scope, listening=True))
    connected = run(link.connect(link.scope, 'K7QB'))
    disconnected = run(link.disconnect_link(link.scope))
    assert disconnected.scope.generation > connected.scope.generation
    assert host.command.sent == [b'LISTEN CQ\r', b'CONNECT W9SSJ K7QB\r', b'DISCONNECT\r']
    assert {event.kind for event in events} >= {'peer', 'ptt', 'state'}
    host.client._line('CQFRAME K7QB-2 500')
    assert link.poll_events()[-1].payload == CallingRecord('cq', 'CQFRAME K7QB-2 500')


def test_typed_broadcast_uses_existing_policy_and_treats_commands_as_literal_text():
    from hfmodem.tests.contact.test_broadcast_client import desk, select, wire, observed
    from hfmodem.kestrel.ui import UIFrame
    d = desk()
    select(d)
    link = d.session.link
    ident = link.send_unconnected(link.scope, CallingRecord('broadcast', 'off'))
    for _ in range(5):
        d.tick()
        if wire(d):
            break
    assert len(wire(d)) == 1
    assert UIFrame.from_ax25(wire(d)[0], command=1).info == b'off'
    assert d.flow.dial == d.session.broadcast.selected == 14105750
    observed(d)
    for _ in range(10):
        d.tick()
        if link.operation(ident):
            break
    assert link.operation(ident).outcome == 'complete'


def test_owner_transition_waits_for_listen_off_ack_before_identification_or_tuning():
    desk, link = bound()
    desk.host.replies['LISTEN OFF'] = []
    before = len(desk.host.command.sent)
    called = []
    link.bind_owner(desk.session, retune=lambda *args: called.append('tuned'))
    desk.session.owed = True
    desk.session.identify = lambda: called.append('identified')
    ident = link.retune(link.scope, replace(link.channel, revision=2))
    advance(link)
    advance(link)
    assert desk.host.command.sent[before:] == [b'LISTEN OFF\r']
    assert not called and link.operation(ident) is None
    link.cancel(ident)
    assert finish(link, ident).outcome == 'cancelled'
    assert not called and desk.session.owed and link.fenced


def test_vara_keys_on_a_channel_whose_default_is_pactor():
    from hfmodem.contact.chat_channels import pchat_channel
    from hfmodem.contact.chat_link import VChatLink
    from hfmodem.tests.contact.test_vchat import Host
    host = Host(replies={'CONNECT W9SSJ K7QB': ['OK', 'CONNECTED W9SSJ K7QB 500', 'PTT OFF']})
    link = VChatLink(host.client, pchat_channel())
    ident = link.connect(link.scope, 'K7QB')
    assert finish(link, ident).outcome == 'complete'
    assert link.profile.name == 'vchat'
    assert host.command.sent == [b'CONNECT W9SSJ K7QB\r']


def test_retune_can_change_the_channels_default_mode():
    desk, link = bound()
    target = replace(link.channel, protocol='pactor', profile='pchat', revision=2)
    request = OwnerRequest(done=True)
    link.bind_owner(desk.session, retune=lambda *args: request)
    assert finish(link, link.retune(link.scope, target)).outcome == 'complete'
    assert link.channel == target and link.profile.name == 'vchat'
