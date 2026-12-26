# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The PACTOR modem as the station's WMHI interface drives it, in the terms VARA's host session uses.

It is one more program on the station's PTC, in hostmode. The PTC's serial name is taken away
while it is there, and `StationPtcRuntime` puts the settings back once it has gone.
"""
from __future__ import annotations

import re
import threading
import time

from hfhost.ptc import DATA, FAIL, LINK, MAX_DATA, OK, SENT_ECHO, Packet, PtcClient, PtcError
from hfmodem.core.ptystream import PtyStream
from hfmodem.core.hostio import report_over
from hfmodem.kestrel.host.modem_core import ModemCore

_POLL_S = .1
#: Bytes held for the PTC, and how many 256-byte blocks of them it is given ahead of the air.
_LIMIT, _AHEAD, _AT_ONCE = 65536, 64, 8
#: How long the PTC may take to end a contact and serve its next program.
_RETIRE_S = 4.
#: Refusals of a call that pass by themselves.
_SOON = ('IDENTIFICATION PENDING', 'NOT RETIRED', 'OWNER BUSY')
#: The highest MYLevel within each width: PACTOR-1 and 2 are 500 Hz modes.
_NARROW, _NARROW_LEVEL = 500, 2


class _Lost(PtcError, RuntimeError):
    """The PTC stopped answering, or is no longer ours."""


class PactorLink(ModemCore):
    def __init__(self, runtime):
        self.runtime, self.observer = runtime, None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = self._client = None
        self._calls = []
        self._idle()

    def _idle(self):
        self._dialling = self._peer = self._probe = None
        self._up = self._answering = self._closing = self._aborted = False
        self._waiting, self._given, self._acked = bytearray(), 0, 0

    def start(self, observer):
        self.observer = observer
        stream = PtyStream(self.runtime.endpoint)
        self.runtime.withdraw()
        self._client = PtcClient(stream, channel=self.runtime.host.ptchn)
        self._client.enter_hostmode(timeout=.2)
        for command in ('%M 1', '#CONTYPE 0', '#PDUPLEX 1', '#PDTIMER 5'):
            self._ask(command)
        if self._client.status().state:
            raise PtcError('a contact began first')
        self._thread = threading.Thread(target=self._run, name='wmhi-ptc', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        client = self._client
        if client is None:
            return
        client.stream.deadline = 0.             # an exchange under way ends now
        if self._thread is not None:
            self._thread.join(2)
        runtime, served = self.runtime, self.runtime.served
        client.stream.close()
        until = time.monotonic() + _RETIRE_S
        while runtime.served == served and runtime.serving and time.monotonic() < until:
            time.sleep(.02)

    # -- what the host asks for

    def set_mycall(self, calls):
        with self._lock:
            self._ask(f'#MYCALL {calls[0]}')
            self._ask(f'#MYAUX {" ".join(calls[1:]) or ","}')
            self._calls = list(calls)

    def set_bandwidth(self, bw):
        level = self.runtime.mylevel
        self._ask(f'#MYLEVEL {min(level, _NARROW_LEVEL) if int(bw) <= _NARROW else level}')

    def set_listen(self, on):
        self._ask(f'#CONTYPE {3 if on else 0}')

    def request_heartbeat(self, reply):
        if self._thread is not None and self._thread.is_alive() and self.runtime.serving:
            reply()

    def connect(self, src, dst, vias=None):
        with self._lock:
            if src != self._calls[0]:
                self.set_mycall([src, *(call for call in self._calls if call != src)])
            self._idle()
            self._dialling = dst
            try:
                self._dial()
            except BaseException:
                self._dialling = None
                raise

    def _dial(self):
        try:
            self._ask(f'C {self._dialling}')
        except ValueError as error:
            if not any(reason in str(error) for reason in _SOON):
                raise
        else:
            self._peer = self._dialling

    def transmit(self, blob):
        with self._lock:
            if not self._up or self._closing:
                raise ValueError('the link takes no data')
            self._waiting += blob

    @property
    def room(self):
        return _LIMIT - len(self._waiting)

    @property
    def unacknowledged(self):
        return len(self._waiting) + max(0, self._given - self._acked)

    @property
    def connected(self):
        return self._up

    def disconnect(self):
        with self._lock:
            if self._up:
                self._closing = True            # once the PTC has every byte
            elif self._peer:
                self._ask('D')
            elif self._dialling:
                self._over(False)

    def abort(self):
        with self._lock:
            self._aborted = True
            if self._up or self._peer or self._answering:
                self._ask('DD')
            elif self._dialling:
                self._over(False)

    # -- the PTC

    def _ask(self, text):
        try:
            answer = self._client.ask(text)
        except (PtcError, OSError) as error:
            raise _Lost(str(error)) from error
        if answer.code == FAIL:
            raise ValueError(f'{text}: {answer.text}')
        return answer

    def _run(self):
        while not self._stop.wait(_POLL_S):
            try:
                with self._lock:
                    self._poll()
            except (PtcError, OSError) as error:
                if not self._stop.is_set():
                    self.observer.modem_warning(f'PTC: {error}')
                    self._over(False)
                return
            except ValueError as error:
                self.observer.modem_warning(f'PTC: {error}')

    def _poll(self):
        if self._up:
            self._probe = getattr(self.runtime.tx, 'p4_probe', None) or self._probe
        acked = self._acked
        while (block := self._ask('G')).code != OK:
            if block.code == DATA and self._up:
                self.observer.modem_data_received(bytes(block.data))
            elif block.code == SENT_ECHO:
                self._acked += len(block.data)
            elif block.code == LINK:
                self._reported(block.text)
        if self._acked != acked:
            self.observer.modem_buffer(self.unacknowledged)
        status = self._client.status()
        if not status.state:
            if status.link_events:
                return
            if self._up or self._peer:
                self._over(False)
            elif self._answering:
                self._answered(False)
            elif self._dialling:
                try:
                    self._dial()
                except ValueError as error:
                    self.observer.modem_warning(f'PTC: {error}')
                    self._over(False)
        elif self._up:
            self._send(_AHEAD - status.unsent - status.unacked)
        elif not self._peer:
            self._answered(True)

    def _send(self, blocks):
        for _ in range(min(blocks, _AT_ONCE)):
            if not self._waiting or self._aborted:
                break
            block = bytes(self._waiting[:MAX_DATA])
            answer = self._client.exchange(Packet(self._client.channel, False, block))
            if answer.code != OK:
                return                          # the link is ending, and its last report says how
            del self._waiting[:len(block)]
            self._given += len(block)
        if self._closing and not self._waiting and not self._aborted:
            self._aborted = True                # a second D would break the link
            self._ask('D')

    def _answered(self, on):
        if on != self._answering:
            self._answering = on
            self.observer.modem_pending(not on)

    def _reported(self, text):
        if up := re.fullmatch(r'\(\d+\) CONNECTED to (\S+?)(?: via (\S+))?', text):
            calling = self._peer
            self._idle()
            self._up, self._peer = True, calling or up[1]
            self._before = next(iter(self._heard()), None)
            mine = up[2] or self._calls[0]
            self.observer.modem_connected(*((mine, calling) if calling else (up[1], mine)), '')
        elif re.match(r'\(\d+\) (DISCONNECTED fm|LINK FAILURE with) ', text):
            if self._up or self._peer:
                self._over(text.split()[1] == 'DISCONNECTED' and self._goodbye())
            else:
                self._answered(False)

    def _heard(self):
        """The station's records of packets heard and keyed, newest first."""
        while True:
            try:
                return list(self.runtime.link.station.transmissions)[::-1]
            except RuntimeError:                # one was added meanwhile
                pass

    def _goodbye(self):
        """Whether one station's QRT ended the link and the other took it. The PTC's own
        words are the same for a link that ran out of repeats."""
        if self.runtime.host.arq.goodbye_acked or getattr(self._probe, 'reason', None) == 'peer closed':
            return True
        for record in self._heard():
            if record is self._before:
                break
            if record.get('direction') == 'rx' and 'qrt' in record:
                return record['qrt']
        return False

    def _over(self, orderly):
        was_up, lost = self._up, self.unacknowledged
        self._idle()
        if was_up:
            report_over(self.observer, orderly, lost)
        self.observer.modem_disconnected()
