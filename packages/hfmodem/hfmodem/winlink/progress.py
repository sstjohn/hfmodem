# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What a mail exchange has moved, for any thread to read.

The mail client makes a new :class:`Traffic` at each step, on the thread that
took the step. `MailMeter.read` joins the latest one to the link's own count of
acknowledged bytes. It takes no lock and waits for no thread, so a screen may
call it as often as it likes.
"""
from typing import Callable, NamedTuple


class Sent(NamedTuple):
    """One message of ours. `size` is its body as the link carries it, framing
    included, once the far end has accepted it, and its compressed size before."""
    mid: str
    confirmed: int      # bytes of it the link has had acknowledged
    size: int
    state: str          # waiting, offered, sent, held, delivered, duplicate, rejected, deferred...
    answer: str         # the far end's FS answer


class Received(NamedTuple):
    """One message of theirs that this station accepted."""
    mid: str
    received: int
    size: int
    state: str = ''     # saving, saved, refused, unsaved, damaged, or empty until known


class Traffic(NamedTuple):
    """The exchange as its session last left it."""
    stage: str = ''
    done: bool = False
    queued_total: int = 0           # every byte the session has given the link
    outgoing: tuple = ()            # (mid, first, last, csize, state, answer)
    incoming: tuple = ()            # Received


class Progress(NamedTuple):
    stage: str
    done: bool
    received: int                   # bytes the link delivered to the mail client
    confirmed: int                  # bytes the peer has acknowledged
    queued: int                     # bytes given to the link and not yet acknowledged
    outgoing: tuple[Sent, ...]
    incoming: tuple[Received, ...]


class MailMeter:
    """`confirmed()` returns the payload bytes the peer has acknowledged on this
    link, counted from its start, and must not take the modem's lock."""

    def __init__(self, client, confirmed: Callable[[], int]):
        self.client, self.confirmed = client, confirmed

    def read(self) -> Progress:
        client = self.client
        confirmed = self.confirmed()    # first: a byte is queued before it is acknowledged
        traffic = client.traffic
        outgoing = tuple(
            Sent(mid, last - first if state == 'delivered' else
                 min(max(confirmed - first, 0), last - first), last - first or csize, state, answer)
            for mid, first, last, csize, state, answer in traffic.outgoing)
        return Progress(traffic.stage, traffic.done, client.delivered, confirmed,
                        max(traffic.queued_total - confirmed, 0), outgoing, traffic.incoming)
