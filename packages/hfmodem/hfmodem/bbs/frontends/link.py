# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""BBS entrance over an hfhost Link (ARDOP or the structured host dialect).

Board work runs on the station BBS owner thread; all modem I/O runs on this
entrance's I/O thread. Pages drain only on hfhost TxFence evidence.
"""
import queue
import time

from hfhost.client import ModemError
from hfhost.link import CONNECTED, DETACHED, DISCONNECTED
from hfhost.tx_fence import DRAINED, FAILED, TxFence
from .stream import Drain, Entrance

EARLY_BYTES = 1024
# A contact's first bytes can overtake its CONNECTED across reader threads by
# milliseconds; bytes older than this belonged to a contact that already ended.
EARLY_S = 1.0


class LinkEntrance(Entrance):
    """Own an unattached Link and lend the board to its callers, idle periods included."""

    def __init__(self, owner, link, mycall, *, observe=None, capabilities=None):
        self.link, self.mycall = link, mycall
        self.link_events = queue.Queue()
        self.fence = TxFence(link)
        link.subscribe(self.link_events)
        super().__init__(owner, observe=observe, capabilities=capabilities)

    @property
    def name(self):
        return self.link.dialect

    def link_busy(self):
        return (super().link_busy() or not self.link.connected or self.link.queue_bytes > 0
                or not self.link_events.empty())

    def _run(self):
        link = self.link
        try:
            link.configure(self.mycall)
            link.set_listen(True)
            link.attach()
            self.ready.set()
            self._serve()
        except BaseException as error:
            self.failure = error
            if link.connected:
                self._abort(lambda kind, /, **fields: self.observe(
                    {'epoch': None, 't': time.monotonic(), **fields, 'kind': kind}))
        finally:
            link.close()
            self.ready.set()

    def _abort(self, note):
        try:
            self.link.abort()
        except (ModemError, OSError) as error:
            note('abort-failed', value=str(error))
        # ABORT drops an ARDOP link without the closing ID a DISCONNECT keys.
        identify = getattr(self.link, 'send_id', None)
        if identify is not None:
            try:
                identify()
                note('send-id')
            except (ModemError, OSError) as error:
                note('send-id-refused', value=str(error))

    def _serve(self):
        link, fence = self.link, self.fence
        epoch = 0
        connected = False
        closing = page = None
        early, early_at = bytearray(), 0.0

        def note(kind, /, **fields):
            self.observe({'epoch': epoch, 't': time.monotonic(), **fields, 'kind': kind})

        def retire(reason):
            nonlocal connected, page
            if connected:
                self._emit('down', epoch, reason)
            connected, page = False, None

        def hangup():
            nonlocal closing, page
            closing = min(time.monotonic() + self.disconnect_s, self.deadline - 1)
            page = None
            note('disconnect')
            try:
                link.disconnect()
            except (ModemError, TimeoutError) as error:
                note('disconnect-failed', value=str(error))
                closing = time.monotonic()

        def force():
            note('abort')
            self._abort(note)
            retire('disconnect deadline expired')

        while True:
            if closing is None:
                if self.stop.is_set():
                    if not connected:
                        return
                    hangup()
                elif connected and self._abort_epoch == epoch:
                    hangup()
            elif time.monotonic() >= closing:
                force()
                closing = None
                if self.stop.is_set():
                    return
            if self.events.qsize() > self.events.maxsize - 4:
                time.sleep(.01)
                continue
            for _ in range(4):
                try:
                    event = self.link_events.get_nowait()
                except queue.Empty:
                    break
                if event.kind == CONNECTED:
                    if connected:
                        raise ModemError('CONNECTED inside a connected epoch')
                    connected = True
                    epoch += 1
                    self._emit('up', epoch, event.peer)
                    if early and time.monotonic() - early_at <= EARLY_S:
                        self._emit('data', epoch, bytes(early))
                    elif early:
                        note('discarded', value=len(early))
                    early.clear()
                    break
                if event.kind == DISCONNECTED:
                    retire('link disconnected')
                    stale = link.bump_epoch()
                    if stale:
                        note('discarded', value=len(stale))
                    if closing is not None:
                        closing = None
                        if self.stop.is_set():
                            return
                elif event.kind == DETACHED:
                    raise ModemError('modem host detached')
            data = link.recv(None, timeout=.01)
            if data:
                if connected and closing is None:
                    self._emit('data', epoch, data)
                elif not connected:
                    if not early:
                        early_at = time.monotonic()
                    early += data
                    if len(early) > EARLY_BYTES:
                        note('discarded', value=len(early))
                        early.clear()
            if page is not None:
                ticket = fence.settle()
                if ticket is not None:
                    token, output_id, _ = page
                    page = None
                    note('settled', output_id=output_id, value=ticket.outcome, detail=ticket.detail)
                    if ticket.outcome == DRAINED and connected and ticket.contact == epoch:
                        self._emit('drain', epoch, Drain(token, output_id, ticket.size, ticket.size,
                                                         ticket.sequence))
                    elif ticket.outcome == FAILED and connected and closing is None:
                        hangup()
            if connected and closing is None and page is None:
                try:
                    token, output_id, data = self.commands.get_nowait()
                except queue.Empty:
                    continue
                if token.epoch != epoch:
                    continue
                page = token, output_id, fence.send(data, epoch, label=output_id)
                note('sent', output_id=output_id, session_id=token.session_id, value=data.hex())
