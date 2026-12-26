# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The ARDOP modem as the station's WMHI interface drives it, in the terms VARA's host session uses.

The modem has one owner for as long as the station runs. `HostServer` lends it, and
has its own host's settings put back afterwards.
"""
from __future__ import annotations

from hfmodem.besra.host import protocol as P
from hfmodem.besra.host.modem_core import ModemObserver
from hfmodem.core.hostio import report_over
from hfmodem.kestrel.host.modem_core import ModemCore

#: Connect requests in one call.
_CALLS = 10


class ArdopLink(ModemCore, ModemObserver):
    def __init__(self, server):
        self.server, self.modem, self.observer = server, server.modem, None
        self._calls = []
        self._dialled = False
        self._answering = False
        self._called = ''
        self._sound = True
        self._depth = 0

    def start(self, observer):
        self.observer = observer
        self.server.report_to(self)
        self.modem.set_listen(False)
        self.modem.set_call_bandwidth(None, False)
        self.modem.set_protocolmode('ARQ')

    def stop(self):
        if self.observer is None:
            return
        self.observer = None
        self.modem.set_listen(False)
        # A second abort would end the first one's goodbye.
        if self._answering or self.modem.state != P.ArdopState.DISC:
            self.modem.abort()
        self.modem.purge_buffer()
        self.modem.forget_purged()

    # -- what the host asks for

    def set_mycall(self, calls):
        self.modem.set_mycall(calls[0])
        self.modem.set_myaux(calls[1:])
        self._calls = list(calls)

    def set_bandwidth(self, bw):
        self.modem.set_bandwidth(int(bw), False)

    def set_listen(self, on):
        self.modem.set_listen(on)

    def set_cwid(self, on):
        self.modem.set_cwid('TRUE' if on else 'FALSE')

    def request_heartbeat(self, reply):
        if not getattr(self.modem, 'stopped', False):
            reply()

    def connect(self, src, dst, vias=None):
        if src != self._calls[0]:
            self.set_mycall([src, *(call for call in self._calls if call != src)])
        self._dialled = True
        try:
            self.modem.connect(dst, _CALLS)
        except BaseException:
            self._dialled = False
            raise

    def transmit(self, blob):
        getattr(self.modem, 'reply', self.modem.transmit)(blob)

    @property
    def unacknowledged(self):
        """As last reported: a link that ends says no more of it, where `queued` goes to 0."""
        return self._depth

    @property
    def connected(self):
        return self.modem.connected

    def disconnect(self):
        if self._dialled:       # the modem's own disconnect calls on to the last request
            self.modem.abort()
        else:
            self.modem.disconnect()

    def abort(self):
        self._answering = False
        self.modem.abort()

    # -- what the modem reports

    def modem_newstate(self, state):
        if state == P.ArdopState.DISC and self._dialled:
            self._dialled = False
            self._tell('modem_disconnected')

    def modem_connected(self, remote, bw):
        dialled, self._dialled, self._sound, self._depth = self._dialled, False, True, 0
        self._answering = False
        mine = self._calls[0] if self._calls else ''
        self._tell('modem_connected', *((mine, remote) if dialled else (remote, self._called or mine)), str(bw))

    def modem_target(self, call):
        self._called = call

    def modem_over(self, orderly, unacknowledged):
        if self.observer is not None:
            report_over(self.observer, orderly and self._sound, unacknowledged)

    def modem_disconnected(self):
        self._tell('modem_disconnected')

    def modem_ptt(self, on):
        self._tell('modem_ptt', on)

    def modem_buffer(self, nbytes):
        self._depth = nbytes
        self._tell('modem_buffer', nbytes)

    def modem_data_received(self, kind, blob):
        if kind == 'ARQ':
            self._tell('modem_data_received', blob)

    def modem_pending(self, cancel=False):
        self._answering = not cancel
        self._tell('modem_pending', cancel)

    def modem_fault(self, text):
        # What arrived is not what the other station sent.
        self._sound = self._sound and 'DIGEST MISMATCH' not in text
        self._tell('modem_warning', text)

    def _tell(self, name, *args):
        if self.observer is not None:
            getattr(self.observer, name)(*args)
