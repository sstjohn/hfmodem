# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Winlink Modem Host Interface, WMHI 1.1, in front of one of the station's modems.

It has a control port and, one above it, a data port. A host arms one data connection
for each session. The modem is any that VARA's host session can drive; while a host is
attached here the modem's usual interface takes none, and the other way round.
"""
from __future__ import annotations

import logging
import queue
import re
import select
import threading
import time
from typing import NamedTuple

from hfhost.waits import join
from hfmodem.core import software
from hfmodem.core.hostio import PEEK, Connection, listen
from hfmodem.core.socketpair import hang_up
from hfmodem.kestrel.host.modem_core import ModemObserver

LINE_LIMIT = 512
#: The host's bytes are read while fewer than this wait for an acknowledgement.
WAITING_LIMIT = 65536
CONNECTING_S, PENDING_S = 120., 20.
#: How long before its stated bound a call, or a detection, is given up.
_EARLY_S = 2.
DRAIN_S = 58.
ALIVE_S = 30.
#: A stopped modem says that its call or link is over once its transmission is. One that has
#: not by now is let go with its host, for its report would be taken for the next call's.
_STOP_S = 120.
#: How long a finished data connection waits for the host to end its side.
_LEAVE_S = 5.
_TICK_S = .1

_CALL = re.compile(r'[A-Z0-9]{3,7}(-(\d|1[0-5]|[TRL]))?')
_HINTS = {'COMPRESSION OFF', 'COMPRESSION TEXT', 'COMPRESSION FILES', 'COMPRESSION ON', 'PUBLIC ON',
          'PUBLIC OFF', 'WINLINK SESSION', 'P2P SESSION', 'CHAT OFF'}
IDLE, PENDING, CALLING, SESSION, STOPPING = 'idle', 'pending', 'calling', 'session', 'stopping'
_LOG = logging.getLogger(__name__)


class Profile(NamedTuple):
    """What CAPABILITIES says of a modem: `widths` are the ceilings it can be held to, in Hz."""
    name: str
    widths: tuple[int, ...]
    features: tuple[str, ...] = ()

    @property
    def line(self):
        return (f'CAPABILITIES WMHI=1.1 PROFILE=HF NAME={self.name} VER={software.VERSION} KEYING=MODEM '
                f'BW={",".join(map(str, self.widths))}'
                + (f' FEATURES={",".join(self.features)}' if self.features else ''))


class Lines:
    """Control lines out of a byte stream; None stands for one that cannot be read."""

    def __init__(self):
        self._line, self._bad, self._after_cr = bytearray(), False, False

    def feed(self, data):
        out = []
        for byte in data:
            after_cr, self._after_cr = self._after_cr, byte == 13
            if byte == 13:
                out.append(None if self._bad or not self._line.strip() else self._line.decode('ascii'))
                self._line, self._bad = bytearray(), False
            elif byte == 10 and after_cr:
                pass
            elif not 32 <= byte < 127 or len(self._line) == LINE_LIMIT:
                self._bad = True
            elif not self._bad:
                self._line.append(byte)
        return out


class _Armed:
    """One data connection, from DATAREADY to the end of the session that uses it."""

    def __init__(self, conn, post):
        self.conn = conn
        self.readable = threading.Event()
        self.readable.set()
        self.ended = False                  # the host has written all it will
        self.taken = 0                      # bytes the session has had
        self._read_in, self._reading = 0, threading.Lock()
        self.leave_at = None
        self._post = post
        self.reader = threading.Thread(target=self._read, name='wmhi-data', daemon=True)
        self.reader.start()

    def _read(self):
        while not self.conn.closed:
            if not self.readable.wait(.2):
                continue
            try:
                if not select.select([self.conn.sock], [], [], .2)[0]:
                    continue
                with self._reading:
                    data = self.conn.recv(4096)
                    self._read_in += len(data)
            except (OSError, ValueError):
                data = b''
            self.readable.clear()
            self._post('_host_wrote', self, data)
            if not data:
                return

    @property
    def behind(self):
        """Whether the host wrote bytes that the session never had."""
        with self._reading:
            if self._read_in != self.taken:
                return True
            try:
                return bool(select.select([self.conn.sock], [], [], 0)[0] and self.conn.sock.recv(1, PEEK))
            except (OSError, ValueError):
                return False


class _Gone(Exception):
    """The attachment is over: the host left, or broke a rule that ends it."""


class Host(ModemObserver):
    """One attached host. Every event is taken by the thread in `run`, one at a time."""

    def __init__(self, conn, address, modem, profile):
        self.conn, self.address, self.modem, self.profile = conn, address, modem, profile
        self.discovered = self._tells_mode = False
        self._events = queue.SimpleQueue()
        self._reader = threading.Thread(target=self._read, name='wmhi-control', daemon=True)
        self._closed = False
        self.state = IDLE
        self.calls, self.width = {}, None
        self.wants_calls = self._listening = self._busy = False
        self.armed, self._leaving = None, []
        self._contact = 0
        self._until, self._alive_at = None, 0.
        self._begin()

    def _begin(self):
        self._held = bytearray()            # the host's bytes the modem has yet to take
        self._given, self._told = 0, 0      # bytes the modem took, and the last BUFFER
        self._over, self._ending = None, False
        self._hung_up = self._closing = self._unwanted = self._strayed = False
        self._contact += 1
        self._failure = self._link = None

    def _post(self, name, *args):
        self._events.put((name, args))

    # -- life

    def run(self):
        try:
            self.modem.start(self)
            self._alive_at = time.monotonic() + ALIVE_S
            self._reader.start()
            while True:
                try:
                    name, args = self._events.get(timeout=_TICK_S)
                except queue.Empty:
                    pass
                else:
                    getattr(self, name)(*args)
                self._tick(time.monotonic())
        except _Gone as gone:
            _LOG.info('WMHI host left: %s', gone)
        finally:
            self.close()

    def leave(self, why):
        """End the attachment, from any thread."""
        self._post('_leave', why)

    def _leave(self, why):
        raise _Gone(why)

    def close(self):
        if self._closed:
            return
        self._closed = True
        for conn in self._connections():
            conn.close()
        try:
            self.modem.abort()
        except Exception as error:  # noqa: BLE001 -- it is stopped next, whatever this was
            _LOG.info('WMHI: %s', error)
        self.modem.stop()

    def _connections(self):
        armed = [self.armed] if self.armed else []
        return [self.conn, *(each.conn for each in armed + self._leaving)]

    def ensure_retired(self, *, deadline=None):
        deadline = time.monotonic() + 2 if deadline is None else deadline
        readers = [each.reader for each in ([self.armed] if self.armed else []) + self._leaving]
        if self._reader.ident is not None:
            readers.append(self._reader)
        if not all([join(reader, deadline) for reader in readers]):
            raise RuntimeError('WMHI host reader did not retire')
        for conn in self._connections():
            conn.join_workers(deadline=deadline)

    def _read(self):
        lines = Lines()
        while True:
            try:
                data = self.conn.recv(4096)
            except OSError:
                data = b''
            if not data:
                return self.leave('its control connection closed')
            for line in lines.feed(data):
                self._post('_command', line)

    def _say(self, line):
        self.conn.send_later(line.encode('ascii', 'replace') + b'\r')

    def _tick(self, now):
        if self.conn.closed:
            raise _Gone('its control connection closed, or was not read')
        if self.armed and self.armed.conn.closed and not self.armed.ended:
            raise _Gone('its data connection closed, or was not read')
        for old in [old for old in self._leaving if old.conn.closed or now >= old.leave_at]:
            old.conn.cancel()
            old.readable.set()
            self._leaving.remove(old)
        if now >= self._alive_at:
            self._alive_at = now + ALIVE_S
            self.modem.request_heartbeat(lambda: self._post('_say', 'IAMALIVE'))
        if self.state == SESSION:
            self._move()
        if self._until is not None and now >= self._until:
            self._run_out()

    def _run_out(self):
        self._until = None
        if self.state == STOPPING:
            raise _Gone('the modem did not end its call')
        elif self.state == CALLING:
            self._stop(self._hang_up)
        elif self.state == PENDING:
            self._cancel_pending()
        elif self.state == SESSION:
            self._failure = 'DRAIN_TIMEOUT'
            self._stop(self._abort)

    # -- commands

    def _command(self, line):
        words = (line or '').upper().split()
        handler = None
        if words and (self.discovered or words == ['CAPABILITIES']):
            handler = getattr(self, f'_do_{words[0].lower()}', None)
        if words and self.discovered and handler is None:
            if ' '.join(words) in _HINTS:
                handler = self._hint
            elif re.fullmatch(r'BW\d+', words[0]):
                handler = self._bandwidth
        try:
            if handler is None or handler(words) is False:
                self._say('WRONG')
        except (OSError, RuntimeError, ValueError) as error:
            _LOG.warning('WMHI: %s refused: %s', words[0], error)
            self._say('WRONG')

    def _hint(self, words):
        self._say('OK')

    def _do_capabilities(self, words):
        if len(words) != 1:
            return False
        first, self.discovered = not self.discovered, True
        self._say(self.profile.line)
        if first and 'BUSY' in self.profile.features:
            self._say_busy()

    def _do_mycall(self, words):
        given = words[1:]
        if self.state != IDLE or not 1 <= len(given) <= 5 or not all(map(_CALL.fullmatch, given)):
            return False
        # An SSID of 0 is none, and the host hears its call as it first wrote it.
        calls = {call.removesuffix('-0'): call for call in reversed(given)}
        self.modem.set_mycall(list(dict.fromkeys(call.removesuffix('-0') for call in given)))
        self.calls = calls
        self._say('OK')
        self._listen()

    def _bandwidth(self, words):
        width = int(words[0][2:])
        if len(words) != 1 or self.state != IDLE or width not in self.profile.widths:
            return False
        self.modem.set_bandwidth(str(width))
        self.width = width
        self._say('OK')
        self._listen()

    def _do_listen(self, words):
        if words[1:] not in (['ON'], ['OFF']):
            return False
        self.wants_calls = words[1] == 'ON'
        self._say('OK')
        if self.state == PENDING and not self.wants_calls:
            self._cancel_pending()
        self._listen()

    def _do_cwid(self, words):
        able = 'CWID' in self.profile.features
        if words[1:] not in (['ON'], ['OFF']) or words[1] == 'ON' and not able:
            return False
        if able:
            self.modem.set_cwid(words[1] == 'ON')
        self._say('OK')

    def _do_modes(self, words):
        modes = getattr(self.modem, 'modems', None)
        if len(words) != 1 or not modes:
            return False
        self._tells_mode = True
        self._say('MODES ' + ' '.join(modes).upper())

    def _do_mode(self, words):
        if len(words) != 2 or self.state != IDLE or not hasattr(self.modem, 'call_in'):
            return False
        self.modem.call_in(words[1].lower())
        self._say('OK')

    def _do_connect(self, words):
        if (len(words) != 3 or self.state != IDLE or not self._ready
                or not all(map(_CALL.fullmatch, words[1:])) or words[1].removesuffix('-0') not in self.calls):
            return False
        self.modem.connect(*(call.removesuffix('-0') for call in words[1:]))
        self._begin()
        self._link = tuple(words[1:])
        self._to(CALLING, CONNECTING_S - _EARLY_S)
        self._say('OK')
        self._say(f'CONNECTING {CONNECTING_S * 1000:.0f}')

    def _do_disconnect(self, words):
        if len(words) != 1:
            return False
        self._say('OK')
        if self.state == PENDING:
            self._cancel_pending()
        elif self.state == CALLING:
            self._stop(self._hang_up)
        elif self.state == SESSION and not self._hung_up:
            self._hung_up = True
            self._drain()

    def _do_abort(self, words):
        if len(words) != 1:
            return False
        self._say('OK')
        if self.state == PENDING:
            self._cancel_pending()
        elif self.state in (CALLING, SESSION):
            self._failure = 'ABORTED' if self.state == SESSION else None
            self._stop(self._abort)
        elif self.state == STOPPING:
            self._try(self._abort)

    # -- state

    def _to(self, state, seconds=None):
        self.state = state
        self._until = None if seconds is None else time.monotonic() + seconds

    @property
    def _ready(self):
        return bool(self.armed and not self.armed.ended and self.calls and self.width)

    def _listen(self):
        """Have the modem answer calls while the host can take one."""
        listening = self.wants_calls and self._ready
        if self.state == IDLE and listening != self._listening:
            self.modem.set_listen(listening)
            self._listening = listening

    def _stop(self, how):
        self._to(STOPPING, _STOP_S)
        self._try(how)

    def _hang_up(self):
        getattr(self.modem, 'hang_up', self.modem.disconnect)()

    def _abort(self):
        told = getattr(self.modem, 'abort_with_completion', None)
        if told is None:
            self.modem.abort()
        else:                               # it reports the end of a link, and not of a call
            contact = self._contact
            told(lambda: self._post('_aborted', contact))

    def _aborted(self, contact):
        if self.state == STOPPING and contact == self._contact:
            self._finish()

    def _try(self, how):
        try:
            how()
        except (OSError, RuntimeError, ValueError) as error:
            _LOG.info('WMHI: %s', error)

    def _cancel_pending(self):
        self._to(IDLE)
        self._say('CANCELPENDING')
        self.modem.abort()
        self._listen()

    def _finish(self):
        """The call or the session is over."""
        if self._unwanted:
            self._begin()
            self._to(IDLE)
            return self._listen()
        session = self.armed if self._link is None else None
        if self._failure:
            self._say(f'SESSIONFAILED {self._failure}')
        if session:
            self._say('BUFFER 0')
            self.armed = None
            session.leave_at = time.monotonic() + _LEAVE_S
            self._leaving.append(session)
            session.readable.set()
            try:
                session.conn.finish()
            except OSError:
                pass
        self._say('DISCONNECTED')
        self._begin()
        self._to(IDLE)
        self._listen()

    # -- the data connection

    def arm(self, sock):
        self._post('_arm', sock)

    def _arm(self, sock):
        if not self.discovered or self.armed is not None:
            return hang_up(sock)
        try:
            conn = Connection(sock, raw=True)
        except OSError:                     # the host reset it already
            return hang_up(sock)
        self.armed = _Armed(conn, self._post)
        self._say('DATAREADY')
        self._listen()

    def _host_wrote(self, armed, data):
        if armed is not self.armed:
            if data:
                armed.readable.set()
            else:
                armed.conn.cancel()
            return
        if not data and armed.conn.closed:
            raise _Gone('its data connection was not read')
        if self.state == STOPPING and self._link is None and not self._unwanted:
            armed.ended = armed.ended or not data
            return armed.readable.set()
        if self.state != SESSION:
            raise _Gone('payload before a session' if data else 'its data connection ended before a session')
        if data:
            armed.taken += len(data)
            self._held += data
        else:
            armed.ended = True
            self._drain()

    def _drain(self):
        if self._until is None:
            self._until = time.monotonic() + DRAIN_S

    def _move(self):
        """Give the modem what it has room for, say what waits, and close a link that has nothing left."""
        while self._held and (room := getattr(self.modem, 'room', WAITING_LIMIT)) > 0:
            part = bytes(self._held[:room])
            try:
                getattr(self.modem, 'reply', self.modem.transmit)(part)
            except (OSError, RuntimeError, ValueError) as error:
                _LOG.info('WMHI: not taken: %s', error)
                break
            # A link that had ended by now may have ended before it took these.
            self._strayed = self._strayed or not self.modem.connected
            del self._held[:len(part)]
            self._given += len(part)
        waiting = len(self._held) + self.modem.unacknowledged
        if self._ending:
            return
        if waiting != self._told:
            self._told = waiting
            self._say(f'BUFFER {waiting}')
        if waiting < WAITING_LIMIT:
            self.armed.readable.set()
        if self._hung_up and self.armed.ended and not self._held and not self._closing:
            self._closing = True
            try:
                self.modem.disconnect()
            except (OSError, RuntimeError, ValueError) as error:
                _LOG.info('WMHI: %s', error)

    # -- the modem's reports, from its own threads

    def modem_connected(self, src, dst, bw):
        self._post('_connected', src, dst, bw)

    def modem_disconnected(self):
        self._post('_disconnected')

    def modem_over(self, orderly, unacknowledged):
        # From here the modem's count is of no link, and may be 0.
        self._ending = True
        self._post('_ended', orderly, unacknowledged, self._given)

    def modem_data_received(self, blob):
        self._post('_received', blob)

    def modem_pending(self, cancel=False):
        self._post('_pending', cancel)

    def modem_mode(self, mode):
        """Which of several modems the next report of a call or a link is from."""
        self._post('_in_mode', mode)

    def modem_busy(self, on):
        self._post('_heard', on)

    def modem_ptt(self, on):
        pass

    def modem_buffer(self, nbytes):
        self._post('_buffered')

    def modem_warning(self, message):
        _LOG.warning('WMHI: %s', message)

    # -- the same, in turn

    def _buffered(self):
        """`_tick` reads what waits."""

    def _heard(self, on):
        self._busy = on
        if self.discovered and 'BUSY' in self.profile.features:
            self._say_busy()

    def _say_busy(self):
        self._say(f'BUSY {"ON" if self._busy else "OFF"}')

    def _in_mode(self, mode):
        if self._tells_mode:
            self._say(f'MODE {mode.upper()}')

    def _pending(self, cancel):
        if cancel and self.state == PENDING:
            self._to(IDLE)
            self._say('CANCELPENDING')
            self._listen()
        elif not cancel and self.state == IDLE and self._listening:
            self._to(PENDING, PENDING_S - _EARLY_S)
            self._say(f'PENDING {PENDING_S * 1000:.0f}')

    def _connected(self, src, dst, bw):
        if self.state == CALLING:
            src, dst = self._link
        elif self.state in (IDLE, PENDING) and self._listening:
            if self.state == IDLE:
                self._say(f'PENDING {PENDING_S * 1000:.0f}')
            dst = self.calls.get(dst, dst)
        elif self.state == STOPPING:
            return self._try(self._abort)
        else:                               # it came as the host stopped listening
            self._unwanted = True
            return self._stop(self._abort)
        self._begin()
        self._to(SESSION)
        self._say(f'CONNECTED {src} {dst} {bw or self.width}')

    def _received(self, blob):
        if self.state == SESSION:
            self.armed.conn.send_later(blob)

    def _ended(self, orderly, unacknowledged, given):
        self._over = orderly, unacknowledged, given

    def _disconnected(self):
        if self.state == PENDING:
            self._pending(cancel=True)
        elif self.state in (CALLING, STOPPING):
            self._finish()
        elif self.state == SESSION:
            orderly, unacknowledged, given = self._over or (False, 0, self._given)
            if not orderly:
                self._failure = 'DELIVERY_FAILED'
            # What the modem took after it had counted went nowhere.
            elif (self._held or unacknowledged or self._strayed or self._given != given
                  or self.armed.behind):
                self._failure = 'DATA_LOST'
            self._finish()


class WmhiServer:
    """`native` is the modem's usual server. `serve(make)` gives `make` the modem, and runs
    and closes the `Host` it returns."""

    def __init__(self, native, serve, profile, *, port, host='127.0.0.1'):
        self.native, self.serve, self.profile = native, serve, profile
        self._address, self._wanted = host, port
        self.port = self.data_port = None
        self._listeners = ()
        self._host = self._worker = self._thread = None
        self._stop = threading.Event()

    def start(self):
        control = listen(self._address, self._wanted)
        self.port = control.getsockname()[1]
        try:
            data = listen(self._address, self.port + 1)
        except OSError:
            control.close()
            raise
        self.data_port, self._listeners = self.port + 1, (control, data)
        self._thread = threading.Thread(target=self._accept, name='wmhi-accept', daemon=True)
        self._thread.start()

    def stop(self, timeout=5.):
        deadline = time.monotonic() + timeout
        self._stop.set()
        for listener in self._listeners:
            hang_up(listener)
        host = self._host
        if host is not None:
            host.leave('the station is stopping')
        for thread in (self._thread, self._worker):
            if thread is not None and not join(thread, deadline):
                raise RuntimeError('the WMHI host did not retire')
        return True

    def _accept(self):
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select(self._listeners, [], [], .1)
            except (OSError, ValueError):
                return
            for listener in ready:
                try:
                    sock, address = listener.accept()
                except OSError:
                    continue
                if listener is self._listeners[1]:
                    host = self._host
                    if host is not None and host.address == address[0]:
                        host.arm(sock)
                    else:
                        hang_up(sock)
                elif self._worker is not None and self._worker.is_alive() or not self.native.lend():
                    hang_up(sock)
                else:
                    self._worker = threading.Thread(target=self._attach, args=(sock, address[0]),
                                                    name='wmhi-host', daemon=True)
                    self._worker.start()

    def _attach(self, sock, address):
        def make(modem):
            self._host = Host(conn, address, modem, self.profile)
            if self._stop.is_set():
                self._host.leave('the station is stopping')
            return self._host
        conn = None
        try:
            conn = Connection(sock)
            self.serve(make)
        except Exception as error:  # noqa: BLE001 -- the next host may do better
            _LOG.warning('WMHI: %s: %s', self.profile.name, error)
        finally:
            self._host = None
            conn.cancel() if conn else hang_up(sock)
            self.native.take_back()


def serve_with(factory):
    """`serve` for a modem made for each host."""
    def serve(make):
        host = make(factory())
        host.run()
        host.ensure_retired()
    return serve


def profile(name, burst=False, mylevel=3):
    """The `Profile` of the station's modem for protocol `name`, or None where it has none."""
    return {
        'vara': Profile('hfmodem-VARA', (500, 2300, 2750), ('BUSY',)),
        'mercury': Profile('hfmodem-Mercury', (500, 2300, 2750)),
        'data2g': Profile('hfmodem-Data2G', (500, 1200, 2300), ('BUSY',)),
        'aether': Profile('hfmodem-Aether', (500, 2300)),
        'ion': Profile('hfmodem-Ion', (2450,)),
        'modem73': Profile('hfmodem-MODEM73', (2400,)),
        'ohf2800': Profile('hfmodem-OHF2800', (500, 2800)),
        'pactor': Profile('hfmodem-PACTOR', (500, 2400) if mylevel > 2 else (500,)),
        'ardop': Profile('hfmodem-ARDOP', (200, 500, 1000, 2000) + ((2400,) if burst else ()), ('CWID',)),
    }.get(name)
