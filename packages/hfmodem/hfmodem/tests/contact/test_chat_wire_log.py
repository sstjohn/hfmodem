# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import ast
import threading
from types import SimpleNamespace

import pytest

from hfmodem.contact.vchat import VMail
from hfmodem.contact.wire_profile import ArdopWireProfile, PchatWireProfile, VaraWireProfile
from hfmodem.tests.contact.test_vchat import Desk


def linked(profile):
    desk = Desk()
    client = desk.host.client
    client.wire_profile = desk.flow.wire_profile = desk.session.link.profile = profile
    client._messages = profile.parser()
    desk.hear('CONNECTED W9SSJ N0TEST 500')
    desk.session.log = desk.said.append
    desk.events.clear()
    desk.host.data.sent.clear()
    return desk


@pytest.mark.parametrize('profile', [VaraWireProfile(), PchatWireProfile(), ArdopWireProfile()])
@pytest.mark.parametrize('queued', [False, True])
def test_every_host_send_logs_its_exact_frame_on_the_owner_thread(profile, queued):
    desk = linked(profile)
    client = desk.host.client
    owner = threading.get_ident()
    callbacks = []
    emit = desk.session.emit
    def record(kind, **details):
        callbacks.append(threading.get_ident())
        emit(kind, **details)
    desk.session.emit = record
    if queued:
        client.enable_writer()
    try:
        client.send_text('de W9SSJ')
        client.send_tag('LOC', 'EN63BC')
        client.send_vmail(VMail('subject', 'body'))
        client.send_text('73<DISC>')
        client.send_text(';PR:secret\r\n\x00\x1b\xff')
        client._send(b'\x00\xffBBS/email/mail\r', '')
        if queued:
            deadline = threading.Event()
            for _ in range(10000):
                client._poll_writer()
                if not client.data_writer.pending:
                    break
                deadline.wait(.001)
            assert not client.data_writer.pending
            client._poll_writer()
        records = desk.kinds('tx_record')
        assert [ast.literal_eval(row['data']) for row in records] == desk.host.data.sent
        assert len(records) == 6
        assert callbacks and set(callbacks) == {owner}
        assert all(f"TX record to host: {row['data']}" in desk.said for row in records)
        if profile.name == 'pchat':
            assert records[0]['data'] == "b'10 de W9SSJ~#'"
            assert records[1]['data'] == "b'14 <LOC:EN63BC>~#'"
    finally:
        client.close()


def test_cancelled_frames_are_not_logged_as_host_sends():
    desk = linked(PchatWireProfile())
    client = desk.host.client
    entered, release = threading.Event(), threading.Event()
    def fail(payload):
        entered.set()
        assert release.wait(10)
        raise OSError('unknown partial write')
    desk.host.data.sendall = fail
    client.enable_writer()
    try:
        client.send_text('first')
        assert entered.wait(10)
        client.send_text('cancelled')
        release.set()
        client.data_writer._thread.join(10)
        assert not client.data_writer._thread.is_alive()
        client._poll_writer()
        assert [row['data'] for row in desk.kinds('tx_record')] == ["b'7 first~#'"]
    finally:
        release.set()
        client.close()


def test_incomplete_receive_is_logged_without_waiting_for_disconnect():
    desk = linked(PchatWireProfile())
    fragment = b'93 - DECODE FAILED\r\n;PR:secret\x00\xff'
    desk.host.data.incoming.append(fragment)
    desk.tick()
    record, = desk.kinds('rx_partial')
    assert ast.literal_eval(record['data']) == fragment
    assert f'RX partial record: {fragment!r}' in desk.said
    assert not desk.kinds('rx')
    desk.hear('DISCONNECTED')
    assert any(event.kind == 'incomplete' for event in desk.host.events)
    assert record in desk.kinds('rx_partial')


@pytest.mark.parametrize('profile', [VaraWireProfile(), PchatWireProfile()], ids=['vara', 'pactor'])
@pytest.mark.parametrize('text,marker', [('hello world', b'hello'),
                                       ('A😀café still arriving', b'caf\xc3')],
                         ids=['ascii', 'incomplete-utf8'])
def test_partial_wire_log_precedes_current_generation_receive_progress(profile, text, marker):
    desk = linked(profile)
    client = desk.host.client
    raw = profile.frame(text)
    split = raw.index(marker) + len(marker)
    fragment = raw[:split]
    generation = client.link_generation
    before = len(desk.host.events)
    client._text(fragment)
    header, _, payload = fragment.partition(b' ')
    received = (len(payload) if profile.name == 'pchat' else
                len(payload.decode('utf-8', errors='ignore').encode('utf-16-le')) // 2)
    events = desk.host.events[before:]
    assert [(event.kind, event.raw, event.generation) for event in events] == [
        ('rx_partial', repr(fragment), generation),
        ('receiving', f'{received} {header.decode()}', generation),
    ]
    assert bytes(client._messages.pending) == fragment
    assert ast.literal_eval(desk.kinds('rx_partial')[-1]['data']) == fragment
    assert not client.messages and not desk.kinds('rx')
    client._text(raw[split:])
    assert client.messages[-1][1] == text
    assert not client._messages.pending and not desk.kinds('peer_protocol_error')


def test_console_attachment_keeps_wire_records_in_the_session_log():
    from hfmodem.station.chat import ConsoleAttachment
    desk = linked(PchatWireProfile())
    screen, log = [], []
    def say(text):
        screen.append(text)
    say.log_only = log.append
    attachment = SimpleNamespace(session=desk.session, console_say=say, answer=True)
    ConsoleAttachment._adapter(attachment, None)
    desk.host.client.send_text('de W9SSJ')
    assert screen == []
    assert log == ["TX record to host: b'10 de W9SSJ~#'"]
    assert desk.kinds('tx_record')[0]['data'] == "b'10 de W9SSJ~#'"
