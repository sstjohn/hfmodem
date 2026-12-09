# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import pytest

from hfhost import hostapi
from hfhost.client import NotAttached
from hfhost.link import (BUFFER, CONNECTED, DETACHED, DISCONNECTED, ERROR,
                         OTHER, LinkEvent)
from hfhost.tx_fence import DISCARDED, DRAINED, FAILED, TxFence


class FakeLink:
    def __init__(self, dialect):
        self.dialect = dialect
        self.subs = []
        self.sent = []
        self.state = "IRS"
        self.queries = 0
        self.during_send = []
        self.before_state = []
        self.fail = None
        self.state_error = None

    def subscribe(self, q):
        self.subs.append(q)

    def emit(self, kind, fields=None, raw=None):
        for q in self.subs:
            q.put(LinkEvent(kind, "fake", fields or {}, raw))

    def send(self, data, label="", msg_id=None):
        if self.fail:
            raise self.fail
        self.sent.append((bytes(data), msg_id))
        for kind, fields in self.during_send:
            self.emit(kind, fields)

    def query_state(self):
        self.queries += 1
        if self.state_error:
            raise self.state_error
        for kind, fields in self.before_state:
            self.emit(kind, fields)
        return self.state


def buffer(n):
    return BUFFER, {"queue_bytes": n}


def progress(ref, **fields):
    return LinkEvent(OTHER, "fake", {"m": hostapi.SEND_PROGRESS},
                     {"m": hostapi.SEND_PROGRESS, "id": ref, **fields})


def connected(link):
    fence = TxFence(link)
    link.emit(CONNECTED, {"peer": "K1ABC"})
    return fence


def test_ardop_drains_on_take_then_empty_then_linked_state():
    link = FakeLink("ardop")
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    assert link.sent == [(b"page", None)] and fence.settle() is None
    link.emit(*buffer(4))
    assert fence.settle() is None and link.queries == 0
    link.emit(*buffer(0))
    assert fence.settle() is ticket and ticket.outcome == DRAINED
    assert link.queries == 1 and fence.ticket is None


def test_ardop_stale_zero_before_write_and_zero_without_take_never_drain():
    link = FakeLink("ardop")
    fence = connected(link)
    link.emit(*buffer(0))
    ticket = fence.send(b"page", 1)
    link.emit(*buffer(0))
    assert fence.settle() is None and link.queries == 0 and ticket.outcome is None


def test_ardop_take_and_empty_reported_while_writing_still_need_state():
    link = FakeLink("ardop")
    link.during_send = [buffer(4), buffer(0)]
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    assert fence.settle() is ticket and ticket.outcome == DRAINED


def test_ardop_disconnect_zeroed_queue_is_discarded_not_drained():
    link = FakeLink("ardop")
    link.before_state = [(DISCONNECTED, {})]
    link.state = "DISC"
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    link.emit(*buffer(4))
    link.emit(*buffer(0))
    assert fence.settle() is ticket and ticket.outcome == DISCARDED


@pytest.mark.parametrize("error", [ConnectionResetError("gone"), TimeoutError("late")])
def test_ardop_failed_state_query_fails_the_page(error):
    link = FakeLink("ardop")
    link.state_error = error
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    link.emit(*buffer(4))
    link.emit(*buffer(0))
    assert fence.settle() is ticket and ticket.outcome == FAILED


def test_ardop_unlinked_state_reply_leaves_the_page_open():
    link = FakeLink("ardop")
    link.state = "DISC"
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    link.emit(*buffer(4))
    link.emit(*buffer(0))
    assert fence.settle() is None and ticket.outcome is None
    link.emit(*buffer(2))
    link.state = "IRS"
    assert fence.settle() is None
    link.emit(DISCONNECTED)
    assert fence.settle().outcome == DISCARDED


def test_hostapi_needs_its_own_id_accepted_then_delivered():
    link = FakeLink("hostapi")
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    assert link.sent == [(b"page", ticket.ref)]
    for q in link.subs:
        q.put(progress(ticket.ref + 1, delivered=True))
        q.put(progress(ticket.ref, delivered=True))
    assert fence.settle() is None
    for q in link.subs:
        q.put(progress(ticket.ref, sent=4, total=4, delivered=False))
    assert fence.settle() is None
    for q in link.subs:
        q.put(progress(ticket.ref, delivered=True))
    assert fence.settle() is ticket and ticket.outcome == DRAINED


def test_hostapi_partial_acceptance_never_drains():
    link = FakeLink("hostapi")
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    for q in link.subs:
        q.put(progress(ticket.ref, sent=2, total=4, delivered=False))
        q.put(progress(ticket.ref, delivered=True))
    assert fence.settle() is None


def test_old_contact_progress_and_epoch_change_never_complete_a_page():
    link = FakeLink("hostapi")
    fence = connected(link)
    old = fence.send(b"page", 1)
    link.emit(DISCONNECTED)
    link.emit(CONNECTED, {"peer": "K1ABC"})
    assert fence.settle() is old and old.outcome == DISCARDED
    late = fence.send(b"stale epoch", 1)
    assert late.outcome == DISCARDED and len(link.sent) == 1
    fresh = fence.send(b"page", 2)
    for q in link.subs:
        q.put(progress(old.ref, sent=4, total=4, delivered=False))
        q.put(progress(old.ref, delivered=True))
    assert fence.settle() is None and fresh.outcome is None
    link.emit(CONNECTED, {"peer": "K1ABC"})
    assert fence.settle().outcome == DISCARDED


@pytest.mark.parametrize("kind,outcome", [(DETACHED, DISCARDED), (ERROR, FAILED)])
def test_detach_and_modem_error_settle_without_draining(kind, outcome):
    link = FakeLink("ardop")
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    link.emit(*buffer(4))
    link.emit(kind, {"detail": "boom"})
    link.emit(*buffer(0))
    assert fence.settle() is ticket and ticket.outcome == outcome and link.queries == 0


def test_writer_failure_and_overlap():
    link = FakeLink("ardop")
    fence = connected(link)
    ticket = fence.send(b"page", 1)
    with pytest.raises(RuntimeError):
        fence.send(b"more", 1)
    link.emit(DISCONNECTED)
    link.emit(CONNECTED, {"peer": "K1ABC"})
    link.fail = NotAttached("gone")
    failed = fence.send(b"page", 2)
    assert ticket.outcome == DISCARDED and failed.outcome == FAILED
    assert fence.settle() is failed


def test_sequences_increase_across_tickets():
    link = FakeLink("hostapi")
    fence = connected(link)
    seen = []
    for _ in range(3):
        ticket = fence.send(b"x", 1)
        for q in link.subs:
            q.put(progress(ticket.ref, sent=1, total=1, delivered=False))
            q.put(progress(ticket.ref, delivered=True))
        seen.append(fence.settle().sequence)
    assert seen == sorted(set(seen))


def test_only_dialects_with_drain_evidence():
    with pytest.raises(ValueError):
        TxFence(FakeLink("vara"))
