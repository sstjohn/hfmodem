# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Settle one host write on fresh modem evidence that its bytes left the queue.

`Link.send` returns once the bytes reach a socket, which says nothing about the
modem. A fence opens a ticket before the write and drains it only on evidence the
modem produced after that write, within the same contact:

- hostapi: SendProgress for the ticket's own id, first accepting the whole block,
  then reporting it delivered (acknowledged by the peer).
- ardop: a BUFFER report above zero (the modem took the bytes), a later BUFFER 0,
  then a STATE reply showing the link still up. The command socket is ordered, so
  that reply arrives behind any DISCONNECTED that emptied the queue instead.

A connect, disconnect, detach or modem error while a ticket is open settles it
as discarded or failed, never as drained.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from . import hostapi
from .client import ModemError
from .link import BUFFER, CONNECTED, DETACHED, DISCONNECTED, ERROR, OTHER

DRAINED, DISCARDED, FAILED = "drained", "discarded", "failed"
_LINKED = frozenset({"ISS", "IRS", "IDLE", "IRSTOISS"})


@dataclass
class Ticket:
    contact: int
    size: int
    ref: int
    outcome: str | None = None
    detail: str = ""
    sequence: int = 0
    written: bool = False
    accepted: bool = False
    emptied: bool = False


class TxFence:
    """One outstanding write on one Link. Subscribe it before the Link listens."""

    def __init__(self, link) -> None:
        if link.dialect not in ("ardop", "hostapi"):
            raise ValueError(f"no drain evidence for the {link.dialect} dialect")
        self.link = link
        self.contact = 0
        self.connected = False
        self.ticket: Ticket | None = None
        self._ref = 0
        self._sequence = 0
        self._lock = threading.Lock()
        link.subscribe(self)

    def put(self, event, block=True, timeout=None) -> None:
        """Link fan-out, called on the modem reader thread in arrival order."""
        with self._lock:
            kind = event.kind
            if kind == CONNECTED:
                self._settle(DISCARDED, "new contact")
                self.contact += 1
                self.connected = True
            elif kind in (DISCONNECTED, DETACHED):
                self._settle(DISCARDED, kind)
                self.connected = False
            elif kind == ERROR:
                self._settle(FAILED, str(event.fields.get("detail")))
            elif self.ticket is not None and self.ticket.outcome is None:
                self._progress(self.ticket, event)

    def _progress(self, ticket: Ticket, event) -> None:
        if event.kind == BUFFER and self.link.dialect == "ardop":
            queued = event.fields.get("queue_bytes", 0)
            ticket.accepted |= queued > 0
            ticket.emptied = ticket.accepted and queued == 0
            return
        raw = event.raw
        if (event.kind != OTHER or not isinstance(raw, dict)
                or raw.get("m") != hostapi.SEND_PROGRESS or raw.get("id") != ticket.ref):
            return
        if raw.get("delivered"):
            ticket.emptied = ticket.accepted
            if ticket.written and ticket.emptied:
                self._settle(DRAINED)
        elif raw.get("sent") == raw.get("total") == ticket.size:
            ticket.accepted = True

    def _settle(self, outcome: str, detail: str = "") -> None:
        ticket = self.ticket
        if ticket is None or ticket.outcome is not None:
            return
        self._sequence += 1
        ticket.outcome, ticket.detail, ticket.sequence = outcome, detail, self._sequence

    def send(self, data: bytes, contact: int, label: str = "") -> Ticket:
        """Write once for `contact`; a contact that has ended gets no bytes."""
        with self._lock:
            if self.ticket is not None and self.ticket.outcome is None:
                raise RuntimeError("a write is already outstanding")
            self._ref += 1
            ticket = self.ticket = Ticket(contact, len(data), self._ref)
            if not data or contact != self.contact or not self.connected:
                self._settle(DISCARDED, "contact ended before the write")
                return ticket
        try:
            if self.link.dialect == "hostapi":
                self.link.send(data, label, msg_id=ticket.ref)
            else:
                self.link.send(data, label)
        except (ModemError, OSError) as exc:
            with self._lock:
                self._settle(FAILED, str(exc))
            return ticket
        with self._lock:
            ticket.written = True
            if self.link.dialect == "hostapi" and ticket.emptied:
                self._settle(DRAINED)
        return ticket

    def settle(self) -> Ticket | None:
        """Advance the open ticket from the writer's thread; return it once settled."""
        ticket = self.ticket
        if ticket is None:
            return None
        if (ticket.outcome is None and ticket.written and ticket.emptied
                and self.link.dialect == "ardop"):
            try:
                state = self.link.query_state()
            except (ModemError, OSError) as exc:
                with self._lock:
                    self._settle(FAILED, str(exc))
            else:
                with self._lock:
                    if ticket.outcome is None and ticket.emptied and state.upper() in _LINKED:
                        self._settle(DRAINED)
        with self._lock:
            if ticket.outcome is None:
                return None
            if self.ticket is ticket:
                self.ticket = None
        return ticket
