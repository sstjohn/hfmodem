# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RadioPost over a modem's host interface: `hfhost.Link`, either dialect."""
import queue
import time

from hfhost.link import BUFFER, CONNECTED, DETACHED, DISCONNECTED

from hfmodem.core.progress import MailScreen, Transfer
from hfmodem.winlink import MailClient

CONNECT_S = 180
CLOSE_S = 120


def _wait(events, kinds, seconds):
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        try:
            event = events.get(timeout=left)
        except queue.Empty:
            break
        if event.kind in kinds:
            return event.kind
    return None


def exchange(link, session, *, poll_s=.2, confirmed=None, say=None):
    """Run `session` over a link that is up, until it is done or the link ends.

    The bytes that came before a disconnection are read before it is believed.
    """
    client = MailClient(session, link.send)
    screen = MailScreen(client, confirmed) if say and confirmed else None
    client.link_up()
    while not session.done:
        if screen:
            for line in screen.changes():
                say(line)
        up = link.connected
        data = link.recv(timeout=poll_s if up else .01)
        if data:
            client.on_link_data(data)
        elif not up:
            session.link_lost()
        else:
            session.tick(sending=link.queue_bytes > 0)
    client.poll()
    if screen:
        for line in screen.changes(ending=True):
            say(line)
    return session


def call(link, session, *, connect_s=CONNECT_S, close_s=CLOSE_S, say=None):
    """Call the station `session` is for, exchange mail and hang up."""
    events = queue.Queue()
    link.subscribe(events)
    outcome = None
    try:
        link.bump_epoch()
        link.connect(session.called)
        outcome = _wait(events, (CONNECTED, DISCONNECTED, DETACHED), connect_s)
        if outcome != CONNECTED:
            session.failure = f'no link with {session.called}'
            return session
        reports = Transfer()

        def confirmed():
            while True:
                try:
                    event = events.get_nowait()
                except queue.Empty:
                    return reports.confirmed
                if event.kind == BUFFER:
                    reports.buffer(event.fields['queue_bytes'], time.monotonic())

        return exchange(link, session, confirmed=confirmed, say=say)
    finally:
        # The last DONE or ERROR may still be going out; a modem sends what it
        # holds before it ends the link.
        if link.connected:
            link.disconnect()
            _wait(events, (DISCONNECTED, DETACHED), close_s)
        if link.attached and (link.connected or outcome is None):
            link.abort()
        link.unsubscribe(events)
