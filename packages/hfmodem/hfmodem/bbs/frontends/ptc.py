# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Exclusive CRC hostmode client; all modem I/O is off the BBS owner loop."""
import os
import queue
import re
import select
import threading
import time

from hfhost.ptc import PtcClient, PtcError, Packet, OK, MSG, LINK, DATA
from hfmodem.core import posix
from ..config import normalize_address
from ..model import BusyError
from .stream import Drain, StreamPump

fcntl = posix.module('fcntl')
termios = posix.module('termios')
tty = posix.module('tty')


class PtyStream:
    """Complete bounded writes for PtcClient, which expects a write-all stream."""
    def __init__(self, path, *, trace=None):
        self.trace = trace or (lambda direction, data: None)
        self.deadline = float('inf')
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.original = termios.tcgetattr(self.fd)
            tty.setraw(self.fd)
        except BaseException:
            os.close(self.fd)
            raise

    def _check(self):
        if time.monotonic() >= self.deadline:
            raise PtcError('PTC I/O deadline expired')

    def read(self, size):
        self._check()
        try:
            data = os.read(self.fd, min(size, 4096))
        except (BlockingIOError, InterruptedError):
            return b''
        except OSError as error:
            raise PtcError('PTC detached') from error
        if not data:
            raise PtcError('PTC EOF')
        self.trace('read', data)
        return data

    def write(self, data):
        offset = 0
        while offset < len(data):
            self._check()
            try:
                n = os.write(self.fd, data[offset:])
            except (BlockingIOError, InterruptedError):
                select.select([], [self.fd], [], .01)
                continue
            except OSError as error:
                raise PtcError('PTC write failed') from error
            if n <= 0:
                raise PtcError('PTC writer made no progress')
            self.trace('write', data[offset:offset + n])
            offset += n
        return offset

    def close(self):
        if self.fd is not None:
            fd, self.fd = self.fd, None
            try:
                termios.tcsetattr(fd, termios.TCSANOW, self.original)
            except OSError:
                pass
            finally:
                os.close(fd)


#: How long setup waits for one reply; a loaded computer can take a second over it.
REPLY_S = 5


def setup(client, mycall, *, idle=False):
    """Recover framing without resetting a contact; configure only proven idle."""
    normalize_address(mycall, protocol_ssid=False)
    stream = client.stream
    stream.deadline = time.monotonic() + 3
    stream.write(b'\x1b')
    try:
        client.status(31, timeout=.1, retries=0)
    except PtcError:
        if not idle:
            raise PtcError('terminal recovery requires exclusive admission and idle proof') from None
        stream.deadline = time.monotonic() + 3
        stream.write(b'\x1b')
        client.enter_hostmode(timeout=.2)
    for channel in range(1, 32):
        stream.deadline = time.monotonic() + REPLY_S + 1
        status = client.status(channel, timeout=REPLY_S, retries=0)
        if status.state or status.unsent or status.unacked or status.rx_frames or status.link_events:
            raise PtcError('PTC setup requires an idle, drained contact')
    client.leave_hostmode(timeout=REPLY_S)
    for name, value in (('MYCALL', mycall), ('MYLEVEL', '3'), ('PTCHN', '31'),
                        ('STATUS', '2'), ('PDUPLEX', '1'), ('PDTIMER', '5'), ('LISTEN', '1')):
        stream.deadline = time.monotonic() + REPLY_S + 1
        stream.write(f'{name} {value}\r'.encode('ascii'))
        # Only this name's own readback ends the wait; what an earlier command left is passed over.
        answer = client.command(name, timeout=REPLY_S, until=rf'\*\*\* (?:{name}: .*|ERROR.*)\n'.encode())
        if not re.search(rf'\*\*\* {name}: {re.escape(value)}\r?\n', answer):
            raise PtcError(f'PTC {name} readback mismatch: {answer!r}')
    client.enter_hostmode(timeout=.2)
    client.channel = 31
    stream.deadline = time.monotonic() + REPLY_S + 1
    response = client.ask(f'I {mycall}', channel=0, timeout=REPLY_S)
    if response.code != OK or client.ask('I', channel=0, timeout=REPLY_S).text != mycall:
        raise PtcError('PTC channel-0 MYCALL mismatch')
    if client.status().state:
        raise PtcError('contact arrived during closed admission setup')


class PtcEntrance:
    """Hold the station BBS driver lease from start to retirement, idle periods included.

    Board work runs on the owner thread; all modem I/O runs on this entrance's I/O thread.
    """
    # A P3 disconnect may wait out a changeover and the QRT exchange, several
    # 3.75 s long cycles, before the modem reports state 0.
    disconnect_s = 30

    def __init__(self, owner, path, mycall, *, idle=False, trace=None, observe=None, capabilities=None):
        self.owner, self.path, self.mycall, self.trace = owner, path, mycall, trace
        self.idle = idle
        self.observe = observe or (lambda event: None)
        self.capabilities = capabilities
        self.pump = None
        self.events = queue.Queue(16)
        self.commands = queue.Queue(1)
        self.stop = threading.Event()
        self.deadline = float('inf')
        self.ready = threading.Event()
        self.failure = None
        self._abort_epoch = None
        self._drain = None
        self.driver = owner.submit(self._drive, self._stop)

    def _stop(self, deadline):
        self.deadline = min(self.deadline, deadline)
        self.stop.set()

    def _drive(self):
        try:
            self.pump = StreamPump(self.owner.borrow().core, self)
        except BaseException as error:
            self.failure = error
            self.ready.set()
            raise
        worker = threading.Thread(target=self._run, name='bbs-ptc-io', daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                self.tick()
                time.sleep(.005)
            self.tick()
        finally:
            # The lease must outlive any contact: hang up and retire the I/O
            # thread first. Its disconnect and per-exchange deadlines bound the join.
            self.stop.set()
            worker.join()
        self.pump.down(self.pump.token, str(self.failure or 'operator stop'))
        if self.failure is not None:
            raise self.failure

    def _clear(self):
        while True:
            try:
                self.commands.get_nowait()
            except queue.Empty:
                return

    def begin(self, token, output_id, size):
        # A page begins only after the previous one drained or its epoch ended,
        # so anything still queued is stale; only this thread enqueues.
        self._clear()
        self.commands.put_nowait(('page', token, output_id, size))

    def write(self, token, output_id, data):
        try:
            self.commands.put_nowait(('data', token, output_id, bytes(data[:256])))
        except queue.Full:
            return 0
        return min(256, len(data))

    def drain(self, token, output_id):
        evidence = self._drain
        if evidence is not None and evidence.token == token and evidence.output_id == output_id:
            self._drain = None
            return evidence

    def abort(self, token, reason):
        self._abort_epoch = token.epoch
        self._drain = None

    def tick(self):
        for _ in range(16):
            try:
                kind, epoch, value = self.events.get_nowait()
            except queue.Empty:
                break
            token = self.pump.token
            if kind == 'up':
                try:
                    self.pump.up('ptc', epoch, value, self.capabilities)
                except (BusyError, ValueError):
                    self._abort_epoch = epoch
            elif token is not None and token.epoch == epoch:
                if kind == 'data':
                    self.pump.receive(token, value)
                elif kind == 'down':
                    self.pump.down(token, value)
                elif kind == 'drain':
                    self._drain = value
        if self.failure is not None or self.stop.is_set():
            self.pump.down(self.pump.token, str(self.failure or 'operator stop'))
        self.pump.tick()

    def _emit(self, kind, epoch, value):
        self.observe(dict(kind=kind, epoch=epoch,
            value=value.hex() if isinstance(value, bytes) else
            dict(output_id=value.output_id, session_id=value.token.session_id,
                 written=value.written, confirmed=value.confirmed, sequence=value.sequence)
            if isinstance(value, Drain) else value))
        # The poll loop stops reading the modem while the queue is nearly full,
        # so this waits only on a brief owner stall, or ends with the owner.
        while not self.stop.is_set():
            try:
                self.events.put((kind, epoch, value), timeout=.1)
                return
            except queue.Full:
                pass

    def _run(self):
        stream = None
        try:
            stream = PtyStream(self.path, trace=self.trace)
            client = PtcClient(stream, channel=31, name='bbs')
            setup(client, self.mycall, idle=self.idle)
            self.ready.set()
            self._poll(client)
        except BaseException as error:
            self.failure = error
            if self.ready.is_set():
                try:
                    stream.deadline = time.monotonic() + 1
                    client.ask('DD', retries=0)
                except (PtcError, OSError):
                    pass
        finally:
            if stream is not None:
                stream.close()
            self.ready.set()

    def _poll(self, client):
        epoch = sequence = state = 0
        connected = False
        page = closing = None
        sent = confirmed = baseline = shortfall = 0
        early = bytearray()

        def bounded():
            client.stream.deadline = min(time.monotonic() + 2, self.deadline)

        def ask(text, channel=31):
            bounded()
            response = client.ask(text, channel=channel)
            if response.channel != channel or response.code == 2:
                raise PtcError(f'{text}: {response}')
            return response

        def status():
            bounded()
            return client.status()

        def total():
            response = ask('%T')
            if response.code != MSG or not response.text.isdecimal():
                raise PtcError('invalid payload counter')
            return int(response.text)

        def retire(reason):
            nonlocal connected, page
            if connected:
                self._emit('down', epoch, reason)
            connected, page = False, None
            early.clear()

        def hangup():
            nonlocal closing, page
            closing = min(time.monotonic() + self.disconnect_s, self.deadline - 1)
            page = None
            ask('D')

        while True:
            if closing is None:
                if self.stop.is_set():
                    if not connected and state == 0:
                        return
                    hangup()
                elif connected and self._abort_epoch == epoch:
                    hangup()
            elif time.monotonic() >= min(closing, self.deadline - 1):
                ask('DD')
                retire('PTC disconnect deadline expired')
                closing = None
                if self.stop.is_set():
                    return
            # Leave the modem holding link messages and data while the owner catches up;
            # one pass emits at most four events.
            pending = ask('G', 255) if self.events.qsize() <= self.events.maxsize - 4 else None
            if pending is not None and pending.code != MSG:
                raise PtcError('invalid general poll')
            for entry in pending.data if pending is not None else ():
                channel = entry - 1
                if channel == 254:
                    extended = ask('G3', 254)
                    if extended.code != DATA or len(extended.data) != 4:
                        raise PtcError('invalid extended status')
                elif channel == 31:
                    response = ask('G')
                    if response.code == LINK:
                        match = re.fullmatch(r'\(31\) CONNECTED to ([A-Z0-9/-]+)', response.text)
                        if match:
                            if connected or closing is not None:
                                raise PtcError('unexpected connection epoch')
                            connected = True
                            epoch += 1
                            self._emit('up', epoch, match[1])
                            if early:
                                self._emit('data', epoch, bytes(early))
                                early.clear()
                        else:
                            retire(response.text)
                    elif response.code == DATA:
                        if connected and closing is None:
                            self._emit('data', epoch, response.data)
                        elif closing is None:
                            early.extend(response.data)
                            if len(early) > 1024:
                                raise PtcError('early PTC data overflow')
            link = status()
            state = link.state
            sequence += 1
            if state == 0:
                retire('PTC link no longer connected')
                if closing is not None and not link.link_events and not link.rx_frames:
                    closing = None
                    if self.stop.is_set():
                        return
            # States 1 and 3 are setup and disconnect-pending: still one epoch, but no new output.
            if connected and closing is None and state == 4:
                if page is not None:
                    confirmed = total() - baseline
                    if not 0 <= confirmed <= sent:
                        # L and %T are separate exchanges. A disconnect can
                        # reset %T after L still reported state 4. Consume the
                        # link transition on the next poll without crediting
                        # this page or carrying its baseline into a new epoch.
                        boundary = status()
                        if boundary.state != 4 or boundary.link_events:
                            continue
                        raise PtcError('PTC payload counter crossed epoch/page boundary')
                    queued = link.unsent or link.unacked
                    # L and %T are separate reads, and a modem may empty its queue
                    # a moment before crediting %T; only a lasting shortfall is loss.
                    shortfall = shortfall + 1 if not queued and confirmed < sent else 0
                    if shortfall >= 3:
                        retire('PTC lost queued payload without confirmation')
                        hangup()
                        continue
                    if confirmed == sent == page[2] and not queued:
                        link = status()
                        if link.state != 4 or link.link_events or link.unsent or link.unacked:
                            continue
                        token, output_id, size = page
                        self._emit('drain', epoch, Drain(token, output_id, size, confirmed, sequence))
                        page = None
                if page is None or confirmed == sent:
                    try:
                        kind, token, output_id, value = self.commands.get_nowait()
                    except queue.Empty:
                        pass
                    else:
                        if token.epoch != epoch:
                            continue
                        if kind == 'page':
                            if page is not None or link.unsent or link.unacked:
                                raise PtcError('PTC page overlap')
                            baseline, sent, confirmed, shortfall = total(), 0, 0, 0
                            page = (token, output_id, value)
                        elif page is not None and page[:2] == (token, output_id):
                            bounded()
                            response = client.exchange(Packet(31, False, value))
                            if response.channel != 31 or response.code != OK:
                                raise PtcError('PTC did not accept payload')
                            sent += len(value)
                            self.observe(dict(kind='sent', epoch=epoch, output_id=output_id,
                                              session_id=token.session_id, value=value.hex()))
            time.sleep(.01)

    def close(self, *, deadline=None):
        """Stop admission, hang up within the deadline and return the lease."""
        self._stop(deadline if deadline is not None else time.monotonic() + self.disconnect_s + 5)
        try:
            # After the I/O deadline, the owner's driver retirement has its own five seconds.
            error = self.driver.exception(max(0, self.deadline - time.monotonic()) + 5)
        except TimeoutError:
            raise RuntimeError('PTC entrance did not retire') from None
        if error is not None:
            raise RuntimeError('PTC entrance retirement failed') from error
