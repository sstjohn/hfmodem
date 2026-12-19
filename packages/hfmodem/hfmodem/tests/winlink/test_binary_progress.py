# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.winlink import MailClient
from hfmodem.winlink.session import SOH, STX, EOT
from hfmodem.tests.winlink.test_session import _connected, _mail, _proposal_block


class Watch:
    def __init__(self):
        self.events = []

    def update(self, **event):
        if 'source' in event:
            self.events.append(event)


def test_complete_binary_elements_advance_the_clients_parser_progress():
    msg, blob = _mail()
    session = _connected()
    session.feed(_proposal_block(f'FC EM {msg.mid} {len(msg.render())} {len(blob)} 0'))
    client = MailClient(session, lambda _: None)
    watch = client.progress = Watch()
    head = b'title\0' + b'0\0'
    start = session.peer_progress
    client.on_link_data(bytes([SOH, len(head)]) + head[:-1])
    assert session.peer_progress == start
    assert watch.events[-1] == dict(source=True, b2_progress=False)
    client.on_link_data(head[-1:])
    assert session.peer_progress == start + 1
    assert watch.events[-1] == dict(source=True, b2_progress=True)
    for chunk in (blob[:3], blob[3:]):
        before = session.peer_progress
        client.on_link_data(bytes([STX, len(chunk)]) + chunk[:-1])
        assert session.peer_progress == before
        client.on_link_data(chunk[-1:])
        assert session.peer_progress == before + 1
        assert watch.events[-1] == dict(source=True, b2_progress=True)
    client.on_link_data(bytes([EOT, (-sum(blob)) & 255]))
    assert not session.failure
    assert [m.render() for m in session.inbox] == [msg.render()]
