# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Supervised PC CAT ownership. Daemon acceptance is never RF evidence."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
import json
import logging
import math
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time

from hfhost import executables
from hfhost.waits import sleep_until

from . import claim, native, pipeio, posix, quiet, serialline
from .cat import RigctldCat, RigError, _Refused
from .operations import leased
from .ptt import PttError
from .rig import OFF_ATTEMPTS, ReentrantEvent
from .rigs import clamp_key_limit, refuse_device_in_test

ON_S = 1.25
OFF_S = 3.0
HEARTBEAT_S = .1
LIVENESS_S = 2.0
RAW_OFF = bytes.fromhex('FE FE A4 E0 1C 00 00 FD')
# Eight bytes take ~4 ms at 19200 baud; the write gets this long from its own
# start, which covers a loaded kernel stalling the USB CDC write that long, and
# a longer stall raises.
RAW_OFF_WRITE_S = .25
# Held back from holder discovery for the serial OFF: the write's whole deadline
# plus .25 s for open_port, an allowance rather than a bound since its
# open/termios/TIOCEXCL calls carry no timeout of their own.
SERIAL_OFF_RESERVE_S = RAW_OFF_WRITE_S + .25
# The least discovery time the daemon phase must leave (the old fixed cap).
DISCOVERY_MIN_S = .5
DAEMON_STOP_S = .5
RECOVERY_S = 4.0
HELPER_STOP_S = .75
FATAL_CLEANUP_S = HELPER_STOP_S + RECOVERY_S
# From the stop to the helper's exit, OFF being accepted by then. On Windows that
# includes ending the Job rigctld runs in.
CLOSE_S = 1.25 if os.name == 'posix' else 5.
STDERR_TAIL = 2048
TERMINAL = frozenset(('accepted', 'negative', 'transport_error', 'expired', 'unknown'))
LOG = logging.getLogger(__name__)


@dataclass
class Receipt:
    """A daemon outcome for one generation/direction/attempt, with no RF assertion.

    `written` means the complete request reached the daemon socket. `raw` is
    daemon text, not a CI-V trace. Received outcomes run callbacks on the
    dispatcher, outside the receipt lock. Terminal states cannot be overwritten.
    """
    generation: int
    on: bool
    state: str = 'pending'
    detail: str = ''
    raw: str = ''
    provenance: str = 'daemon evidence only; RF unknown'
    attempt: int = 0
    submitted: float | None = None
    _event: threading.Event = field(default_factory=ReentrantEvent, repr=False)
    _accounted: threading.Event = field(default_factory=ReentrantEvent, repr=False)
    _lock: object = field(default_factory=threading.RLock, repr=False)
    _callbacks: list = field(default_factory=list, repr=False)

    @property
    def done(self):
        return self._event.is_set()

    def wait(self, timeout=None):
        return self._event.wait(timeout)

    def add_done_callback(self, callback):
        with self._lock:
            call = self.done
            if not call:
                self._callbacks.append(callback)
        if call:
            callback(self)
        return self

    def update(self, state, detail='', raw='', provenance=None):
        with self._lock:
            if self.done:
                return
            self.state, self.detail, self.raw = state, detail, raw
            if provenance is not None:
                self.provenance = provenance
            callbacks = []
            if state in TERMINAL:
                self._event.set()
                callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            try:
                callback(self)
            except Exception:
                LOG.exception('CAT receipt callback failed')
        if state in TERMINAL:
            self._accounted.set()


@dataclass
class _Transaction:
    message: dict
    line: str
    submitted: float
    deadline: float
    offset: int = 0
    cancelled: bool = False
    retry: int = 0
    not_before: float = 0.

    @property
    def key(self):
        return self.message['op'] == 'key'

    @property
    def payload(self):
        return ('+' + self.line + '\n').encode('ascii')


HEADERS = {'T': 'set_ptt', 'f': 'get_freq', 'F': 'set_freq', 'm': 'get_mode',
           'M': 'set_mode', 'l': 'get_level', 'L': 'set_level', 'u': 'get_func',
           'U': 'set_func', '\\dump_caps': 'dump_caps', '\\get_conf': 'get_conf',
           '\\power2mW': 'power2mW', '\\send_raw': 'send_raw', '\\set_cache': 'set_cache'}
RPRT = re.compile(rb'(?:^|\n)(?:Reply: )?RPRT (-?\d+)\r?\n')


def _ordinary_line(line):
    if (not isinstance(line, str) or not line.strip() or
            any(c in line for c in '\r\n\0') or
            line.split()[0] not in HEADERS or line.split()[0] == 'T'):
        raise ValueError('unsupported ordinary CAT command')
    line.encode('ascii')
    quiet.check_rigctld(line, ValueError)
    return line


class Scheduler:
    """Single daemon transaction, one ordinary slot, ordered generation keys.

    `clock`, `emit`, and byte writes are injectable for deterministic fault
    tests. A timed-out connection must be discarded before dispatch resumes;
    replies on it can never be attributed to a newer request.
    """
    def __init__(self, emit, *, clock=time.monotonic, maximum=180., label='X6100'):
        self.emit, self.clock, self.maximum, self.label = emit, clock, maximum, label
        self.keys = deque()
        self.ordinary = None
        self.active = None
        self.known = {}
        self.caps = {}
        self.buf = b''
        self.discard = False
        self.closing = False
        self.latest = -1

    def _receipt(self, tx, state, detail='', raw=''):
        if tx.key:
            provenance = ('cancellation-consistent; unknown cause' if tx.cancelled
                          else 'unknown cause') if state == 'negative' else 'daemon evidence only; RF unknown'
            msg = dict(op='receipt', generation=tx.message['generation'], on=tx.message['on'],
                       attempt=tx.message.get('attempt', 0),
                       state=state, detail=detail, raw=raw, provenance=provenance,
                       command=tx.line, submitted_ns=int(tx.submitted * 1e9))
            self.known[(msg['generation'], msg['on'], msg['attempt'])] = msg
            if not msg['on']:
                msg['retry'] = tx.retry
                if state == 'accepted':
                    self.caps.pop(msg['generation'], None)
                elif state in TERMINAL:
                    msg['warning'] = (f'{self.label} helper generation {msg["generation"]}, '
                                      f'OFF attempt {msg["attempt"] + 1} (id {msg["attempt"]}): {state}; '
                                      'RF state unknown; still sending OFF')
                    with suppress(OSError):
                        os.write(2, (msg['warning'] + '\n').encode())
        else:
            msg = dict(op='result', id=tx.message['id'], state=state, detail=detail, raw=raw)
        self.emit(msg)
        if tx.key:
            self._prune()

    def _prune(self):
        for generation in {g for g, on, attempt in self.known}:
            off = self._off(generation)
            if off is None:
                continue
            # The latest attempt also fences delayed IPC for pruned attempts.
            for key in [key for key in self.known
                        if key[0] == generation and not key[1] and key[2] < off['attempt']]:
                self.known.pop(key)
            if generation < self.latest and off['state'] == 'accepted':
                for key in [key for key in self.known if key[0] == generation]:
                    self.known.pop(key)

    def _off(self, generation):
        return max((msg for (g, on, attempt), msg in self.known.items()
                    if g == generation and not on), key=lambda msg: msg['attempt'], default=None)

    def _accepted_off(self, generation):
        off = self._off(generation)
        return off is not None and off['state'] == 'accepted'

    def _ensure_off(self, generation):
        off = self._off(generation)
        if self._accepted_off(generation):
            return
        if off is None:
            attempt = 0
        elif off['state'] not in TERMINAL:
            return
        else:
            attempt = off['attempt'] + 1
        self.request(dict(op='key', generation=generation, on=False, attempt=attempt))

    def request(self, message):
        now = self.clock()
        op = message['op']
        if op == 'key':
            generation, on = message['generation'], message['on']
            if type(generation) is not int or generation < 0 or type(on) is not bool:
                raise ValueError('invalid generation or direction')
            if on:
                quiet.check(ValueError)
            attempt = message.get('attempt', 0)
            if type(attempt) is not int or attempt < 0 or on and attempt != 0:
                raise ValueError('invalid key attempt')
            prior = self.known.get((generation, on, attempt))
            if prior is not None:
                self.emit(prior)
                return
            off = self._off(generation)
            if not on and off is not None and (attempt <= off['attempt'] or off['state'] == 'accepted'):
                self.emit(off)
                return
            # Both processes use the same monotonic clock; IPC delay consumes
            # the request's accounting envelope rather than restarting it.
            submitted = message.get('submitted', now)
            if type(submitted) not in (int, float) or not math.isfinite(submitted):
                raise ValueError('invalid submission clock')
            submitted = min(now, submitted)
            limit = message.get('limit_s', self.maximum)
            if type(limit) not in (float, int) or not math.isfinite(limit) or limit <= 0:
                raise ValueError('invalid key limit')
            code = message.get('code', 1) if on else 0
            if code not in (0, 1, 3):
                raise ValueError('invalid key command')
            tx = _Transaction(message, f'T {code}', submitted, submitted + (ON_S if on else OFF_S))
            if (generation < self.latest and (generation, True, 0) not in self.known
                    and self._off(generation) is None):
                self.emit(dict(op='receipt', generation=generation, on=on,
                               attempt=attempt,
                               state='unknown', detail='generation retired', raw='',
                               provenance='daemon evidence only; RF unknown'))
                return
            if not on and off is not None:
                # Main's timeout can precede our tick. Fence the old stream so
                # its reply cannot accept the replacement's main attempt id.
                for pending in [self.active, *self.keys]:
                    if (pending and pending.key and not pending.message['on']
                            and pending.message['generation'] == generation):
                        self._receipt(pending, 'expired', 'OFF superseded; success fenced for this attempt')
                        if pending is self.active:
                            self.active, self.buf, self.discard = None, b'', True
                        else:
                            self.keys.remove(pending)
                # Retry ordinals count attempts independently of main's ids,
                # which can jump ahead after independently expiring receipts.
                tx.retry = off['retry'] + 1
                if tx.retry >= OFF_ATTEMPTS:
                    tx.not_before = off['submitted_ns'] / 1e9 + OFF_S
                    tx.submitted = max(tx.submitted, tx.not_before)
                    tx.deadline = tx.submitted + OFF_S
            self._receipt(tx, 'pending')
            if on:
                if self.closing or generation <= self.latest or self._off(generation) is not None:
                    self._receipt(tx, 'unknown', 'ON cancelled before submission')
                    return
                if self.latest >= 0:
                    self._ensure_off(self.latest)
                self.latest = generation
                self._prune()
                self.caps[generation] = submitted + min(limit, self.maximum)
            else:
                for pending in [self.active, *self.keys]:
                    if pending and pending.key and pending.message['generation'] == generation and pending.message['on']:
                        pending.cancelled = True
                        if pending.offset == 0:
                            self._receipt(pending, 'unknown', 'ON cancelled before write')
                            if pending is self.active:
                                self.active = None
                            else:
                                self.keys.remove(pending)
                        # A written ON keeps its reply stream until ON_S (1.25 s)
                        # so its reply cannot be mistaken for OFF acceptance.
            if on:
                self.keys.append(tx)
            else:
                # A retry must precede a newer ON on the same physical keying line.
                position = next((i for i, queued in enumerate(self.keys)
                                 if queued.message['generation'] > generation), len(self.keys))
                self.keys.insert(position, tx)
            if self.active is not None and not self.active.key:
                # A key never queues behind a read: a slow daemon would spend
                # the ON's whole envelope and lose its slot. The connection goes
                # with the read, as at its deadline, so its reply cannot answer the key.
                # This helps only when the delay is ours or on TCP: if the radio
                # or rigctld's serial timeout is the slow party, the abandoned
                # read still runs inside rigctld and the ON can wait out ON_S.
                self._receipt(self.active, 'transport_error', 'ordinary CAT preempted by a key; reply discarded',
                              self.buf.decode('ascii', 'replace'))
                self.active, self.buf, self.discard = None, b'', True
        elif op == 'command':
            line = message['line']
            try:
                _ordinary_line(line)
            except (ValueError, UnicodeError) as exc:
                self.emit(dict(op='result', id=message['id'], state='transport_error',
                               detail=str(exc), raw=''))
                return
            tx = _Transaction(message, line, now, now + ON_S)
            if self.closing or self.ordinary or (self.active and not self.active.key) or self.keys or self.caps:
                self._receipt(tx, 'transport_error', 'ordinary CAT busy; polling coalesced')
            else:
                self.ordinary = tx
        elif op == 'stop':
            self.survive()
        elif op != 'heartbeat':
            raise ValueError('unknown control operation')

    def survive(self):
        if self.closing:
            return
        self.closing = True
        if self.ordinary:
            self._receipt(self.ordinary, 'transport_error', 'owner stopped')
            self.ordinary = None
        generations = {g for g, on, attempt in self.known} or {max(0, self.latest)}
        for generation in sorted(generations):
            self._ensure_off(generation)

    def tick(self):
        now = self.clock()
        for generation in sorted({g for g, on, attempt in self.known if not on}):
            self._ensure_off(generation)
        for generation, deadline in list(self.caps.items()):
            if now >= deadline:
                self.emit(dict(op='limit', generation=generation, detail='independent key ceiling; transmission truncated'))
                # Keep the generation fenced without repeating the ceiling warning.
                self.caps[generation] = math.inf
                self._ensure_off(generation)
        for tx in list(self.keys):
            if now >= tx.deadline:
                self.keys.remove(tx)
                self._receipt(tx, 'expired', 'ON unwritten deadline' if tx.message['on'] else 'OFF accounting expired; success fenced for this attempt')
        if self.ordinary and now >= self.ordinary.deadline:
            self._receipt(self.ordinary, 'expired', 'ordinary CAT deadline')
            self.ordinary = None
        tx = self.active
        if tx and now >= tx.deadline:
            self._receipt(tx, 'expired' if not tx.key or not tx.message['on'] or tx.offset == 0 else 'unknown',
                          'OFF accounting expired; success fenced for this attempt' if tx.key and not tx.message['on'] else 'daemon reply deadline; wire/RF unknown',
                          self.buf.decode('ascii', 'replace'))
            self.active, self.buf, self.discard = None, b'', True

    def dispatch(self):
        self.tick()
        for generation in sorted({g for g, on, attempt in self.known if not on}):
            self._ensure_off(generation)
        if self.active is None and not self.discard:
            if self.keys and self.clock() < self.keys[0].not_before:
                return None
            if self.keys and self.keys[0].message['on']:
                generation = self.keys[0].message['generation']
                # A deferred OFF still precedes a queued newer ON.
                if any(g < generation and not on and msg['state'] != 'accepted'
                       for (g, on, attempt), msg in self.known.items()):
                    return None
            self.active = self.keys.popleft() if self.keys else self.ordinary
            if self.active is self.ordinary:
                self.ordinary = None
            tx = self.active
            if tx and tx.key and not tx.message['on'] and self._accepted_off(tx.message['generation']):
                self.active = None
                self._receipt(tx, 'unknown', 'OFF already accepted for generation; no further write')
                return self.dispatch()
        return self.active

    def write(self, send):
        tx = self.dispatch()
        if tx is None or tx.offset == len(tx.payload):
            return
        count = send(tx.payload[tx.offset:])
        if count <= 0:
            raise OSError('daemon write made no progress')
        tx.offset += count
        if tx.offset == len(tx.payload) and tx.key:
            self._receipt(tx, 'written', 'request written to daemon; wire timing unknown')

    def feed(self, chunk):
        self.tick()
        tx = self.active
        if tx is None or tx.offset != len(tx.payload):
            self.emit(dict(op='unattributed', raw=chunk.decode('ascii', 'replace'),
                           detail='unsolicited daemon data; RF unknown'))
            self.transport_error('unsolicited daemon data before a complete request')
            return
        self.buf += chunk.replace(b'\0', b'\n')
        if len(self.buf) > 1024 * 1024:
            raise OSError('daemon reply exceeds limit')
        match = RPRT.search(self.buf)
        if not match:
            return
        raw = self.buf[:match.end()].decode('ascii')
        tail = self.buf[match.end():]
        header = HEADERS[tx.line.split()[0]]
        first = raw.splitlines()[0]
        expected_ptt = tx.line[2:] if tx.line.startswith('T ') else None
        bare_negative = int(match[1]) < 0 and raw.strip() == f'RPRT {int(match[1])}'
        if bare_negative and not tail:
            self._receipt(tx, 'negative', 'negative daemon outcome; unknown cause', raw)
            self.discard = True
        elif (not raw.startswith(header + ':') or tail or
                expected_ptt is not None and first.partition(':')[2].strip() != expected_ptt):
            self._receipt(tx, 'unknown', 'ambiguous daemon reply', raw)
            self.discard = True
        else:
            code = int(match[1])
            self._receipt(tx, 'accepted' if code == 0 else 'negative',
                          'daemon acceptance; RF unknown' if code == 0 else 'negative daemon outcome; unknown cause', raw)
            if tx.line.startswith('\\get_conf '):
                self.discard = True
        self.active, self.buf = None, b''

    def transport_error(self, why):
        if self.active:
            self._receipt(self.active, 'transport_error', str(why), self.buf.decode('ascii', 'replace'))
        self.active, self.buf, self.discard = None, b'', True

    @property
    def finished(self):
        unaccepted = any(not on and msg['state'] != 'accepted'
                         for (g, on, attempt), msg in self.known.items())
        return (self.closing and not unaccepted and not self.caps and
                not self.keys and self.active is None)


def _endpoint(port):
    # Windows numbers its ports in the order they were first seen, which names neither.
    if not port or '\0' in port or os.name == 'posix' and os.path.basename(os.path.realpath(port)).endswith('1'):
        raise RigError('X6100 CAT requires its suffix-3 endpoint; never the suffix-1 console')
    refuse_device_in_test(port)
    return port


def _recv(end):
    """What has arrived on one end of the control channel; empty once the other side is gone."""
    if not isinstance(end, socket.socket):
        return os.read(end.fileno(), 65536)
    try:
        return end.recv(65536)
    except ConnectionError:
        return b''


def _send(end, data):
    return end.send(data) if isinstance(end, socket.socket) else os.write(end.fileno(), data)


def _unblock(end):
    end.setblocking(False) if isinstance(end, socket.socket) else os.set_blocking(end.fileno(), False)


def _stop_child(child, budget=.5):
    if child is None:
        return True
    return native.end_bounded(child, budget)


def recover(daemon, endpoint, baud, *, connect=socket.create_connection,
            serial_factory=None, clock=time.monotonic, deadline=None, last_off=None):
    """One survivor OFF, only after helper exit; never reopen beside a live owner.

    The daemon is a pinned NativeChild (pid/start identity), not an adopted
    service. The returned text distinguishes acceptance from a raw write;
    neither is RF down. `clock` must share the time.monotonic frame that
    claim's discovery deadlines use. The raw OFF write may finish up to
    RAW_OFF_WRITE_S past the deadline. `last_off(endpoint, baud)` replaces the
    X6100's raw OFF on a radio that speaks something else.
    """
    deadline = clock() + RECOVERY_S if deadline is None else deadline
    # A hung daemon must still leave its stop, one discovery and the serial OFF.
    wire_cap = deadline - DAEMON_STOP_S - DISCOVERY_MIN_S - SERIAL_OFF_RESERVE_S
    open_deadline = min(clock() + .5, wire_cap)
    accepted = False
    owner_possible = daemon is not None
    if daemon is not None:
        try:
            owner_possible = native.owner_alive(daemon, deadline=min(open_deadline, clock() + .25))
        except (claim.ClaimError, subprocess.TimeoutExpired, OSError):
            pass
    if owner_possible:
        try:
            remaining = open_deadline - clock()
            if remaining <= 0:
                raise TimeoutError('recovery connect budget exhausted')
            with connect(('127.0.0.1', daemon.endpoint_port), remaining) as sock:
                cat = RigctldCat()
                cat._wire(sock, 'T 0', min(wire_cap, clock() + OFF_S))
                accepted = True
        except (OSError, RigError, UnicodeError):
            pass
        if not _stop_child(daemon, min(DAEMON_STOP_S, max(0, deadline - clock()))):
            if accepted:
                return 'daemon accepted recovery OFF; RF unknown; daemon exit unverified; serial reopen forbidden'
            raise RigError('OFF unavailable: owned daemon exit unresolved; serial reopen forbidden')
    if accepted:
        return 'daemon accepted recovery OFF; RF unknown'
    # lsof walks every process's descriptors, so under load it gets whatever
    # the budget can spare rather than a fixed cap.
    discovery_deadline = deadline - SERIAL_OFF_RESERVE_S
    if clock() >= discovery_deadline:
        raise RigError('OFF unavailable: recovery budget exhausted')
    if last_off is None:
        _endpoint(endpoint)
    try:
        # Windows opens a serial port for one holder at a time, so the open below proves this.
        owned = os.name == 'posix' and claim.settled_openers(claim.serial_nodes(endpoint), deadline=discovery_deadline)
    except claim.ClaimError as exc:
        raise RigError(f'OFF unavailable: CAT endpoint ownership unresolved ({exc}); '
                       'serial reopen forbidden') from exc
    if owned:
        raise RigError('OFF unavailable: CAT endpoint still owned; serial reopen forbidden')
    if last_off is not None:
        return last_off(endpoint, baud)
    if serial_factory is None:
        import serial
        serial_factory = serial.Serial
    # Discovery returned before discovery_deadline, so the reserve is intact.
    ser = serialline.open_port(serial_factory, endpoint, baudrate=baud, rts=False,
                              dtr=False, write_timeout=RAW_OFF_WRITE_S)
    try:
        # Timed from its own start: a late open_port overruns the deadline by
        # at most RAW_OFF_WRITE_S rather than losing the OFF.
        serialline.write(ser, RAW_OFF, clock() + RAW_OFF_WRITE_S)
    finally:
        ser.close()
    return 'one raw recovery OFF written; acceptance and RF unknown'


def helper(config):
    """Own the daemon and the only persistent CAT connection until OFF/reap."""
    external = config.get('external', False)
    label = config.get('label', 'X6100')
    endpoint = config['endpoint'] if external or 'label' in config else _endpoint(config['endpoint'])
    address = (config.get('host', '127.0.0.1'), config['port'])
    held, control, parent = native.control_channel()
    _unblock(control)
    _unblock(parent)
    # Diagnostics must not suspend OFF if the parent stops draining.
    os.set_blocking(2, False)
    output, input_buf = bytearray(), bytearray()
    detached = False
    def emit(message):
        message['monotonic_ns'] = time.monotonic_ns()
        message['wire_evidence'] = 'unavailable'
        if not detached:
            output.extend((json.dumps(message) + '\n').encode())
            if len(output) > 1024 * 1024:
                raise OSError('control output backlog')
    engine = Scheduler(emit, maximum=config['maximum'], label=label)
    child = sock = None
    stopped = []
    for sig in (signal.SIGTERM, signal.SIGINT, posix.SIGHUP):
        signal.signal(sig, lambda *args: stopped.append(True))
    def published(daemon):
        nonlocal child
        child = daemon
        # Publish identity before readiness so a startup crash is recoverable.
        message = dict(op='daemon', pid=daemon.pid, started=daemon.started, port=config['port'])
        data = (json.dumps(message) + '\n').encode()
        if _send(parent, data) != len(data):
            raise OSError('cannot publish daemon identity')
    last_main = time.monotonic()
    next_beat = last_main
    try:
        if not external:
            child = native.spawn_owned_rigctld(config['argv'], claim_fd=held, device=endpoint, published=published)
        sock = socket.create_connection(address, native.X6100_OPEN_S)
        cache_free = False
        try:
            RigctldCat()._wire(sock, '\\set_cache 0', time.monotonic() + native.X6100_OPEN_S)
            cache_free = True
        except _Refused:
            pass
        sock.setblocking(False)
        emit(dict(op='ready', cache_free=cache_free))
        last_main = time.monotonic()
        while True:
            now = time.monotonic()
            if stopped:
                engine.survive()
            engine.tick()
            if engine.finished:
                break
            if child is not None and not child.alive():
                raise RigError('owned rigctld exited')
            if engine.discard:
                if sock:
                    sock.close()
                sock = None
                engine.discard = False
            if sock is None and (engine.keys or engine.ordinary):
                try:
                    sock = socket.create_connection(address, .5)
                    sock.setblocking(False)
                except OSError as exc:
                    sock = None
                    # Windows keeps trying a port nobody listens on, past the half second.
                    gone = ConnectionRefusedError if os.name == 'posix' else (ConnectionRefusedError, TimeoutError)
                    if (external and config.get('recoverable') and isinstance(exc, gone)
                            and any(not off['on'] and off['state'] != 'accepted' for off in engine.known.values())):
                        # The daemon is gone with the radio perhaps keyed; the parent can reach it another way.
                        raise RigError('rigctld went away before it accepted OFF') from exc
                    if engine.dispatch():
                        engine.transport_error(exc)
            if now >= next_beat:
                emit(dict(op='heartbeat'))
                next_beat = now + HEARTBEAT_S
            tx = engine.dispatch() if sock else None
            readers = ([] if detached or engine.closing else [control]) + ([sock] if sock else [])
            writers = ([sock] if sock and tx and tx.offset < len(tx.payload) else [])
            if output and not detached:
                writers.append(parent)
            if readers or writers:
                readable, writable, _ = select.select(readers, writers, [], .01)
            else:       # which Windows refuses to wait on
                readable = writable = ()
                time.sleep(.01)
            if control in readable:
                chunk = _recv(control)
                if not chunk:
                    detached = True
                    output.clear()
                    engine.survive()
                else:
                    input_buf.extend(chunk)
                    try:
                        if len(input_buf) > 1024 * 1024:
                            raise ValueError('control frame exceeds limit')
                        while b'\n' in input_buf:
                            line, _, rest = input_buf.partition(b'\n')
                            input_buf[:] = rest
                            last_main = time.monotonic()
                            engine.request(json.loads(line))
                    except (ValueError, TypeError, KeyError, UnicodeError):
                        input_buf.clear()
                        engine.survive()
            if time.monotonic() - last_main > LIVENESS_S:
                engine.survive()
            if sock in writable:
                try:
                    engine.write(sock.send)
                except (OSError, ValueError) as exc:
                    engine.transport_error(exc)
            if sock in readable:
                try:
                    chunk = sock.recv(65536)
                    if not chunk:
                        raise OSError('daemon EOF')
                    engine.feed(chunk)
                except (OSError, UnicodeError) as exc:
                    engine.transport_error(exc)
            if parent in writable:
                try:
                    del output[:_send(parent, output)]
                except BlockingIOError:
                    time.sleep(.002)
                except ConnectionError:
                    detached = True
                    output.clear()
                    engine.survive()
        status = 0
    except BaseException as exc:
        with suppress(OSError):
            os.write(2, f'{label} helper failure: {exc}\n'.encode())
        status = 70
    finally:
        if sock:
            sock.close()
        if not _stop_child(child):
            os.write(2, f'{label} daemon termination unresolved\n'.encode())
            status = 70
        else:
            if external and not engine.finished:
                with suppress(Exception):
                    RigctldCat(*address).emergency_unkey()
            if (config.get('last_off') and engine.known and not engine.finished
                    and (detached or time.monotonic() - last_main > LIVENESS_S)):
                from .generic_cat import orphaned_off
                try:
                    orphaned_off(config, address, claim_fd=held)
                except Exception as exc:  # noqa: BLE001 - the last word on a radio nobody is left to unkey
                    with suppress(OSError):
                        os.write(2, f'{label} last OFF failed: {exc}\n'.encode())
            # Final receipts precede EOF when the parent is still draining them.
            if output and not detached:
                with suppress(OSError):
                    _send(parent, output)
    return status


class CatKeyingLine:
    """Asynchronous Ptt capability for job-3 Rig policy.

    `submit(on, generation)` returns a stable Receipt immediately. Repeated
    ONs return that receipt; failed OFFs advance through at most three attempts.
    OFF cancels unwritten ON.
    `assert_` allocates an internal generation on each ON, submits only, and
    raises PttError only for an already lost helper or, on Windows, for an ON
    outside a key window: the helper performs the key-up, and this process keeps
    a live deadline over it all the same. `sense` is cached daemon
    attribution (possibly None), never RF or a status poll. `release` posts OFF
    if a key exists and drains each remaining 3 s OFF accounting envelope.
    """
    asynchronous = True
    released_low = None

    def __init__(self, driver):
        self.driver, self.port = driver, driver.endpoint
        self._generation = 0
        self._latest_on = -1
        self._current = None
        self._late_off = {}
        self._released = False
        self._lock = threading.RLock()
        self.receipts = {}
        self._off_at = {}

    def latest(self, generation, on=False):
        with self._lock:
            for attempt in reversed(range(1 if on else OFF_ATTEMPTS)):
                receipt = self.receipts.get((generation, on, attempt))
                if receipt is not None:
                    return receipt

    def _prune(self):
        with self._lock:
            for generation in list(self._off_at):
                off = self.latest(generation)
                receipts = [r for (g, on, attempt), r in self.receipts.items()
                            if g == generation and not on]
                complete = (generation in self._late_off or self._accepted_off(generation) is not None or
                            off is not None and off.attempt == OFF_ATTEMPTS - 1)
                if (generation < self._generation - 1 and complete and
                        all(r._accounted.is_set() for r in receipts)):
                    for key in [key for key in self.receipts if key[0] == generation]:
                        self.receipts.pop(key)
                    self._off_at.pop(generation, None)
                    self._late_off.pop(generation, None)

    def _accepted_off(self, generation):
        with self._lock:
            return next((r for (g, on, attempt), r in self.receipts.items()
                         if g == generation and not on and r.state == 'accepted'), None)

    def open(self):
        self.driver.open()

    def submit(self, on: bool, generation: int) -> Receipt:
        if type(on) is not bool or type(generation) is not int or generation < 0:
            raise ValueError('expected bool and nonnegative integer generation')
        if on:
            quiet.check(PttError)
        if on and os.name == 'nt':
            posix.require_key_window()
        failure = None
        exhausted = False
        with self._lock:
            prior = self.latest(generation, on)
            accepted = self._accepted_off(generation)
            if prior is not None:
                if on or not prior.done or accepted is not None or generation in self._late_off:
                    return accepted if not on and accepted is not None else prior
                if prior.attempt == OFF_ATTEMPTS - 1:
                    exhausted = True
                else:
                    attempt = prior.attempt + 1
            else:
                attempt = 0
            if exhausted:
                receipt = prior
            elif (generation < self._generation - 1 and (generation, True, 0) not in self.receipts
                  and prior is None):
                receipt = Receipt(generation, on)
                failure = ('unknown', 'generation retired' if on else
                           'generation retired; no further OFF writes for this generation')
            else:
                receipt = self.receipts[generation, on, attempt] = Receipt(
                    generation, on, attempt=attempt, submitted=time.monotonic())
                if on and (self._released or generation <= self._latest_on or self.latest(generation) is not None):
                    failure = ('unknown', 'ON cancelled before submission')
                else:
                    self._generation = max(self._generation, generation)
                    self._prune()
                    if on:
                        self._latest_on = generation
                        self._current = generation
                    else:
                        self._off_at[generation] = receipt.submitted
                    if generation == self._current:
                        self.driver._state = None
                    message = dict(op='key', on=on, generation=generation, attempt=attempt,
                                   limit_s=self.driver.key_limit_s(), submitted=receipt.submitted)
                    if on and self.driver.on_code != 1:
                        message['code'] = self.driver.on_code
                    if not self.driver._post(message):
                        failure = ('transport_error', 'helper unavailable')
        if exhausted:
            self.driver.warning(f'Transmission {generation}: OFF failed after retries, RF state unknown. '
                                'Three main OFF attempts exhausted; no further OFF writes by main for this generation; '
                                'helper continues until acceptance or exit.')
        if failure:
            receipt.update(*failure)
            if not on and 'generation retired' in failure[1]:
                self.driver.warning(f'Transmission {generation}: OFF {failure[1]}, RF state unknown.')
        return receipt

    def assert_(self, on):
        with self._lock:
            if self.driver.failure is not None:
                raise PttError(f'{self.driver.label} helper lost: {self.driver.failure}')
            if on:
                self._generation += 1
                generation = self._generation
            else:
                generation = self._current if self._current is not None else self._generation
            try:
                if on and os.name == 'nt':
                    posix.submit_native_key(self.submit, True, generation)
                else:
                    self.submit(bool(on), generation)
            except OSError as exc:
                raise PttError(str(exc)) from None

    def sense(self):
        return self.driver._state

    def release(self):
        with self._lock:
            self._released = True
            generation = self._current
        receipt = self.submit(False, generation) if generation is not None else None
        while receipt is not None:
            sleep_until(lambda: receipt.done, self._off_at[generation] + OFF_S)
            if not receipt.done:
                receipt.update('expired', 'OFF accounting expired; success fenced for this attempt')
            if receipt.state == 'accepted':
                break
            following = self.submit(False, generation)
            if following is receipt:
                break
            receipt = following
        self._prune()


class X6100PcCat(RigctldCat):
    """CAT surface routed exclusively through a supervised helper and its daemon."""
    #: Declared, not inferred: the station's fatal path chooses CAT recovery on it.
    ptt_backend = "cat"
    label = 'X6100'
    external_daemon = False
    #: Hamlib's ON for this radio: 1, or 3 where it keys the data input.
    on_code = 1
    #: The helper is the only way to this radio, and it takes one request at a time.
    freq_aside = None
    fatal_cleanup_budget_s = FATAL_CLEANUP_S + RAW_OFF_WRITE_S

    def __init__(self, endpoint, *, profile='x6100', baud=19200, claim_fd=9,
                 max_key_s=30., voice_max_key_s=180., tune_max_key_s=20.,
                 profile_name=None, warning=None, daemon_port=None):
        super().__init__(profile=profile)
        self.endpoint, self.baud, self.claim_fd = endpoint, baud, claim_fd
        if daemon_port is not None and (type(daemon_port) is not int or not 0 < daemon_port < 65536):
            raise ValueError('expected a private daemon port')
        self._daemon_port = daemon_port
        self.profile_name = profile_name or (profile if isinstance(profile, str) else 'x6100')
        self.limits = tuple(clamp_key_limit(value, profile=self.profile, name=self.profile_name,
                                           setting=setting)
                            for value, setting in ((max_key_s, 'max_key_s'),
                                (voice_max_key_s, 'voice_max_key_s'), (tune_max_key_s, 'tune_max_key_s')))
        self.warning = warning or (lambda text: LOG.warning(text))
        self._line = CatKeyingLine(self)
        self._helper = self._daemon = None
        self.failure = None
        self._state = None
        self.reads_ptt = self.cache_free = False
        self._closed = ReentrantEvent()
        self._ready = ReentrantEvent()
        self._request_lock = threading.Lock()
        self._pending = None
        self._request_id = 0
        self.ordinary_at = None
        self.ordinary_uncertain = False
        self._last_helper = time.monotonic()
        self._protection_limit = None
        self._outbox = deque()
        self._outbox_lock = threading.RLock()
        self._helper_gone = ReentrantEvent()
        self._messages = queue.Queue()
        self._closing = False
        self._recovery_lock = threading.RLock()
        self._recovery_attempted = False
        self._recovery_thread = None
        self._recovered = ReentrantEvent()
        self._recovery_result = None
        self._recovery_error = None
        self._recovery_active = False
        self.before_fatal_cleanup = None
        self.lost = self._unowned_loss

    def _unowned_loss(self, why):
        try:
            self.fatal_cleanup()
        finally:
            os.write(2, f'{why}; RF unknown\n'.encode())
            os._exit(70)

    def keying_line(self):
        return self._line

    def session_warning(self):
        return session_warning(self)

    def key_limit_s(self):
        return self._protection_limit or self.limits[0]

    def set_key_limit(self, seconds):
        self._protection_limit = seconds

    @contextmanager
    def try_hold(self, deadline_index=None):
        owner = threading.get_ident()
        admitted = False
        with self.operations.lease():
            with self._condition:
                if (deadline_index is None or self.clock() < deadline_index):
                    if self._holder == owner:
                        self._depth += 1
                        admitted = True
                    elif self._holder is None and self._active_deadline is None:
                        self._holder, self._depth = owner, 1
                        admitted = True
            try:
                yield admitted
            finally:
                if admitted:
                    with self._condition:
                        self._depth -= 1
                        if not self._depth:
                            self._holder = None
                            self._condition.notify_all()

    def _check(self, deadline, arming):
        with self._condition:
            if not arming:
                now = self.clock()
                if any(end is None or now < end for start, end in self._intervals.values()
                       if now + 1.40 * 48000 >= start):
                    raise RigError('CAT quiet window; polling suppressed')
            super()._check(deadline, arming)

    def protect(self, start_index, end_index):
        token = super().protect(start_index, end_index)
        if end_index is not None:
            self._protection_limit = (end_index - start_index) / 48000
        return token

    def unprotect(self, token):
        super().unprotect(token)

    def _post(self, message):
        with self._outbox_lock:
            if (self.failure is not None or self._helper is None or
                    self._closed.is_set() or self._helper_gone.is_set()):
                return False
            if len(self._outbox) >= 1024:
                return False
            self._outbox.append((json.dumps(message) + '\n').encode())
        return True

    def open(self):
        if self.failure:
            raise RigError(f'{self.label} helper lost: {self.failure}; restart forbidden')
        if self._helper is not None:
            return
        self._check_endpoint()
        claim.inherited(self.claim_fd)
        config = self._helper_config()
        self._closed.clear()
        self._helper_gone.clear()
        self._messages = queue.Queue()
        self._ready.clear()
        self._closing = False
        self._daemon = None
        self._line._released = False
        self._last_helper = time.monotonic()
        self._helper = native.spawn_control_helper([sys.executable, '-m', 'hfmodem.core.x6100_pc', json.dumps(config)],
                                                   claim_fd=self.claim_fd)
        for stream in (self._helper.stdin, self._helper.stdout, self._helper.stderr):
            if isinstance(stream, socket.socket) or os.name == 'posix':
                _unblock(stream)
        self._dispatcher = threading.Thread(target=self._dispatch_messages, args=(self._messages,),
                                            name='x6100-dispatch', daemon=True)
        self._dispatcher.start()
        self._reader = threading.Thread(target=self._pump, name='x6100-control', daemon=True)
        self._reader.start()
        startup = native.rigctld_open_s(config.get('argv')) + native.X6100_OPEN_S
        if not self._ready.wait(startup) or self.failure:
            why = f'{self.label} helper did not open: {self.failure or "deadline"}'
            try:
                self.close()
            except Exception as exc:
                raise RigError(f'{why}; recovery: {exc}') from exc
            raise RigError(why)
        self.warning(self.session_warning())

    def _check_endpoint(self):
        _endpoint(self.endpoint)

    def _helper_config(self):
        self._check_endpoint()
        program = executables.executable_path('rigctld')
        if not program:
            raise RigError('rigctld is required for X6100 PC CAT')
        port = self._daemon_port
        if port is None:
            with socket.socket() as reservation:
                reservation.bind(('127.0.0.1', 0))
                port = reservation.getsockname()[1]
        return dict(endpoint=self.endpoint, baud=self.baud, port=port, maximum=max(self.limits),
                      argv=native.x6100_rigctld_argv(program, self.endpoint, self.baud, port))

    def _receive(self, msg):
        self._last_helper = time.monotonic()
        op = msg['op']
        if op == 'daemon':
            if self._daemon is not None:
                raise RigError('duplicate daemon identity')
            self._daemon = native.NativeChild(msg['pid'], msg['started'], None, None, None)
            self._daemon.endpoint_port = msg['port']
        elif op == 'ready':
            if self._daemon is None and not self.external_daemon:
                raise RigError('helper ready without daemon identity')
            self.cache_free = msg.get('cache_free', False)
            self._ready.set()
        if op != 'heartbeat':
            self._messages.put(msg)

    def _dispatch_messages(self, messages):
        while True:
            msg = messages.get()
            if msg is None:
                return
            try:
                self._message(msg)
            except Exception:
                LOG.exception('CAT message dispatch failed')

    def _accept_late_off(self, generation, attempt):
        with self._line._lock:
            if generation != self._line._current:
                return
            if self.failure is None:
                self._line._late_off[generation] = attempt
                self._state = False
        self.warning(f'Transmission {generation}: OFF accepted late '
                     f'(attempt {attempt}), RF state unknown')

    def _message(self, msg):
        op = msg['op']
        LOG.info('%s helper evidence %s', self.label, msg)
        if op == 'lost':
            self._state = None
            for receipt in list(self._line.receipts.values()):
                receipt.update('transport_error', msg['detail'])
        elif op == 'result':
            pending = self._pending
            if pending and msg['id'] == pending['id']:
                pending['result'] = msg
                pending['done'].set()
        elif op == 'receipt':
            key = (msg['generation'], msg['on'], msg.get('attempt', 0))
            if not msg['on'] and key[2] >= OFF_ATTEMPTS and msg['state'] == 'accepted':
                self._accept_late_off(msg['generation'], key[2])
            if msg.get('warning'):
                self.warning(msg['warning'])
            if not msg['on'] and key[2] >= OFF_ATTEMPTS:
                if not msg.get('warning'):
                    self.warning(f'Transmission {msg["generation"]}: helper OFF attempt {key[2] + 1} '
                                 f'(id {key[2]}): {msg["state"]}; RF state unknown' +
                                 ('; still sending OFF' if msg['state'] in TERMINAL and msg['state'] != 'accepted' else '.'))
                return
            with self._line._lock:
                receipt = self._line.receipts.get(key)
                if receipt is None:
                    if msg['generation'] < self._line._generation - 1 and self._line.latest(msg['generation']) is None:
                        return
                    # An independent helper ceiling or survivor may submit OFF first.
                    submitted = msg.get('submitted_ns', time.monotonic() * 1e9) / 1e9
                    receipt = self._line.receipts[key] = Receipt(
                        msg['generation'], msg['on'], attempt=key[2], submitted=submitted)
                    if not msg['on']:
                        self._line._off_at[msg['generation']] = submitted
            receipt.update(msg['state'], msg['detail'], msg['raw'], msg['provenance'])
            # The main timer can fence accounting even while this message is
            # being dispatched. Preserve acceptance evidence without reopening it.
            if not msg['on'] and msg['state'] == 'accepted' and receipt.state != 'accepted':
                self._accept_late_off(msg['generation'], key[2])
                return
            with self._line._lock:
                if self.failure is not None:
                    self._state = None
                elif self._line._current in self._line._late_off:
                    self._state = False
                elif receipt.state == 'accepted' and msg['generation'] == self._line._current:
                    opposite = self._line.latest(msg['generation'], not msg['on'])
                    self._state = msg['on'] if not msg['on'] or opposite is None else None
                elif (msg['generation'] == self._line._current and receipt.done
                      and self._line.latest(msg['generation'], msg['on']) is receipt):
                    self._state = None
                accepted = (receipt.generation in self._line._late_off or receipt.state == 'accepted'
                            or self._line._accepted_off(receipt.generation) is not None)
                self._line._prune()
            if not msg['on']:
                state = ('accepted' if accepted else receipt.state
                         if receipt.state in ('pending', 'written') else 'failed')
                detail = (f'Transmission {msg["generation"]}: OFF {state}, RF state unknown. '
                          f'Attempt {receipt.attempt + 1}/{OFF_ATTEMPTS}: {receipt.state}.')
                if receipt.done and receipt.state != 'accepted' and not accepted:
                    detail += ' Success accounting fenced for this attempt.'
                    detail += (' Main failed after retries; no further OFF writes by main for this generation; '
                               'helper continues until acceptance or exit.'
                               if receipt.attempt == OFF_ATTEMPTS - 1 else ' OFF retry requested.')
                self.warning(detail)
                if (receipt.done and receipt.state != 'accepted' and not accepted
                        and receipt.attempt < OFF_ATTEMPTS - 1):
                    self._line.submit(False, receipt.generation)
        elif op == 'limit':
            self.warning(f'Transmission {msg["generation"]}: {msg["detail"]}; OFF requested; RF unknown')

    def _pump(self):
        buf, sending = b'', b''
        next_beat = 0
        stderr = self._helper.stderr
        tail = b''
        # Windows waits on sockets and not on pipes, so there a thread reads this one.
        said = None
        if isinstance(self._helper.stdout, socket.socket):
            said, stderr = pipeio.Reader(stderr), None
        try:
            while not self._closed.is_set():
                now = time.monotonic()
                if not sending:
                    with self._outbox_lock:
                        if self._outbox:
                            sending = self._outbox.popleft()
                    if not sending and now >= next_beat and not self._closing:
                        sending = b'{"op":"heartbeat"}\n'
                        next_beat = now + HEARTBEAT_S
                readers = [self._helper.stdout] + ([stderr] if stderr is not None else [])
                readable, writable, _ = select.select(readers, [self._helper.stdin] if sending else [], [], .02)
                if stderr in readable:
                    # OFF failures also arrive as receipt evidence. Drain this
                    # pipe independently of warning callbacks so retries cannot block.
                    data = os.read(stderr.fileno(), 65536)
                    if not data:
                        stderr = None
                    tail = (tail + data)[-STDERR_TAIL:]
                if writable:
                    # A full pipe can still select as writable on macOS.
                    try:
                        count = _send(self._helper.stdin, sending)
                    except BlockingIOError:
                        count = 0
                        time.sleep(.002)
                    sending = sending[count:]
                if readable:
                    while True:
                        try:
                            chunk = _recv(self._helper.stdout)
                        except BlockingIOError:
                            break
                        if not chunk:
                            if self._closing:
                                return
                            raise RigError('helper control EOF')
                        buf += chunk
                        if len(buf) > 1024 * 1024:
                            raise RigError('helper frame exceeds limit')
                        while b'\n' in buf:
                            line, _, buf = buf.partition(b'\n')
                            self._receive(json.loads(line))
                if (self._ready.is_set() and time.monotonic() - self._last_helper > LIVENESS_S
                        and not self._closing):
                    raise RigError('helper heartbeat expired')
        except Exception as exc:
            if not self._closing and not self._closed.is_set():
                # The helper's own account of its exit is often still unread.
                for _ in range(16):
                    try:
                        data = stderr and os.read(stderr.fileno(), 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    tail = (tail + data)[-STDERR_TAIL:]
                if said is not None:
                    said.done.wait(.25)
                    tail = b''.join(said.queue.queue)[-STDERR_TAIL:]
                lines = tail.decode(errors='replace').strip().splitlines()[-3:]
                reason = f'{exc}; helper stderr: {" / ".join(lines)}' if lines else str(exc)
                with self._outbox_lock:
                    self.failure = reason
                    self._helper_gone.set()
                self._state = None
                self._ready.set()
                if self._pending:
                    self._pending['done'].set()
                self._messages.put(dict(op='lost', detail=f'helper lost: {reason}'))
                self.lost(f'{self.label} helper lost: {reason}')
        finally:
            if said is not None:
                said.close()
            self._helper_gone.set()
            self._messages.put(None)

    @leased
    def command(self, line, *, _arming=False):
        try:
            _ordinary_line(line)
        except (ValueError, UnicodeError) as exc:
            raise RigError(str(exc)) from exc
        if not self._request_lock.acquire(blocking=False):
            raise RigError('ordinary CAT busy; polling coalesced')
        submitted = False
        try:
            with self._condition:
                self._check(time.monotonic() + ON_S, _arming)
                if self._active_deadline is not None or self._holder not in (None, threading.get_ident()):
                    raise RigError('ordinary CAT busy; polling coalesced')
                self._active_deadline = time.monotonic() + ON_S
                self.ordinary_at = time.monotonic()
            self._request_id += 1
            pending = dict(id=self._request_id, done=threading.Event(), result=None)
            self._pending = pending
            if not self._post(dict(op='command', id=pending['id'], line=line)):
                raise RigError(f'{self.label} helper unavailable')
            submitted = True
            if not pending['done'].wait(ON_S + .1) or pending['result'] is None:
                raise RigError(f'{self.label} ordinary CAT deadline or helper loss')
            result = pending['result']
            # The daemon answered, so nothing of ours is still in flight there.
            self.ordinary_uncertain = result['state'] not in ('accepted', 'negative')
            if result['state'] == 'negative':
                raise _Refused(result['raw'])
            if result['state'] != 'accepted':
                raise RigError(result['detail'])
            return result['raw'].strip()
        except RigError:
            if submitted:
                self.ordinary_uncertain = True
            raise
        finally:
            self._pending = None
            with self._condition:
                self._active_deadline = None
                self._condition.notify_all()
            self._request_lock.release()

    def sole_ptt_owner(self, notes):
        if not self._ready.is_set() or self.failure or self._closing:
            notes.append('X6100 helper ownership unavailable')
            return False
        notes.append(f'helper owns dedicated rigctld pid {self._daemon.pid}, ptt_type=RIG, CAT {self.endpoint}; lease unverified')
        return True

    def ptt_state(self, *, _arming=False):
        return self._state

    def emergency_unkey(self):
        generation = self._line._current if self._line._current is not None else self._line._generation
        self._line.submit(False, generation)
        return None

    def fatal_cleanup(self):
        """Stop/reap a wedged helper before taking its one recovery OFF path."""
        with self._recovery_lock:
            attempted = self._recovery_attempted
            if not attempted:
                self._recovery_attempted, self._recovery_thread = True, threading.get_ident()
        if attempted:
            # A caller that went on to exit would end the process under the one OFF still being sent.
            if self._recovery_thread != threading.get_ident():
                self._recovered.wait(self.fatal_cleanup_budget_s)
            if self._recovery_result is not None:
                return self._recovery_result
            raise RigError(self._recovery_error or 'OFF recovery already in progress')
        deadline = time.monotonic() + FATAL_CLEANUP_S
        self._closing = True
        self._closed.set()
        self.failure = self.failure or 'fatal cleanup; restart forbidden'
        self._recovery_active = True
        try:
            if self.before_fatal_cleanup is not None:
                self.before_fatal_cleanup()
            if self._helper and not _stop_child(self._helper, HELPER_STOP_S):
                raise RigError('OFF unavailable: helper exit unresolved; recovery forbidden')
            self._recovery_result = self._recover(deadline)
            return self._recovery_result
        except BaseException as exc:
            self._recovery_error = str(exc)
            raise
        finally:
            self._recovery_active = False
            self._recovered.set()

    def _recover(self, deadline):
        return recover(self._daemon, self.endpoint, self.baud, deadline=deadline)

    def close(self):
        if self._helper is None:
            return
        self._line.release()
        self._closing = True
        self._post(dict(op='stop'))
        if not self._helper.wait_gone(CLOSE_S):
            result = self.fatal_cleanup()
            raise RigError(f'{self.label} helper failed to close; {result}')
        elif self._helper.exit_code:
            result = self.fatal_cleanup()
            raise RigError(f'{self.label} helper exited abnormally; {result}')
        self._closed.set()
        if self._reader is not threading.current_thread():
            reader = self._reader
            if not sleep_until(lambda: not reader.is_alive(), time.monotonic() + .25):
                self.failure = 'control reader did not exit; restart forbidden'
                raise RigError(self.failure)
        for stream in (self._helper.stdin, self._helper.stdout, self._helper.stderr):
            if stream:
                stream.close()
        self._helper = None
        self._ready.clear()
        self._state = None


def session_warning(driver):
    p = driver.profile
    if driver.external_daemon:
        return (f'Generic CAT PTT through {driver.endpoint}; rig timing unverified. '
                'Reserve this rigctld for this station. '
                'CAT OFF is best effort; serial close does not unkey.')
    finite, voice, tune = driver.limits
    ceiling = p.get('key_ceiling_s')
    tail = (f'Hardware cutoff at {ceiling:g} s interrupts a longer key.'
            if ceiling else 'No hardware cap or verified PC-loss bound.')
    return (f'Selecting {driver.profile_name} selects CAT PTT on {driver.endpoint}. Serial close does not unkey. '
            f'Finite/unattended limit {finite:g} s starts cleanup; OFF may take longer. '
            f'Attended voice limit {voice:g} s, tune {tune:g} s. {tail}\n'
            f'Settle {p["settle"]:g} and TR {p["tr_switch_s"]:g} are provisional; TR includes D_off from nominal packet end. '
            'Gridded lead loses scheduler holdback. The relay onset tail cannot fit the 51 ms P1 settle ceiling; '
            'stock has no nominal P1 readable band. Clipped heads and missed replies are possible.\n'
            'Timing is from PC CAT keying observed with the R1CBU GUI, an estimate for unknown firmware; factory firmware is unmeasured. '
            f'Lease unverified; S/TR/slack {p["settle"]:g}/{p["tr_switch_s"]:g}/{p["tr_recovery_slack_s"]:g} s; '
            f'latency {p["tx_latency_ms"]:g} ms {p["tx_latency_status"]}. Limits resolved from station configuration/profile ceiling; pairing unverified.')


if __name__ == '__main__':
    raise SystemExit(helper(json.loads(sys.argv[1])))
