# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
import logging
import math
import os
import re
import socket
import sys
import threading
import time
from typing import ContextManager, Protocol

from .operations import OperationGate, leased
from .rig import IdentityMismatch, RigError
from .rigs import RIGS
from .rxreadiness import RadioMode
from hfhost.waits import join, sleep_until, wait_until
from . import posix, quiet, serialline


EXCHANGE_S = 1.0
OPEN_QUIET_S = 0.1
OPEN_DRAIN_S = 0.5
WRITE_S = 0.25
EMERGENCY_S = 0.4
#: How long the line must hold one answer to the emergency unkey and nothing else.
STRAY_S = 0.05
REPLY_LIMIT = 4096
SAMPLE_RATE = 48000


@cache
def _scale_notice(saved, live):
    print(f'The station file says {saved:g} W at full power. Hamlib reports {live:g} W. '
          f'Using {max(saved, live):g} W.', file=sys.stderr, flush=True)


def power_scale(profile, command, *, saved=None, listed=None):
    """Watts at RFPOWER 1.0, on the current band. Call only with the radio unkeyed."""
    saved = saved or profile.get('max_watts')
    if profile.get('audio_chain') != 'generic':
        return saved
    model = profile.get('radio_model') or profile.get('model')
    own = next((row['max_watts'] for row in RIGS.values()
                if model and row['model'] == model and row.get('max_watts')), None)
    if own:
        return saved or own
    if command is None:
        return saved or (listed() if listed else None)

    def ask(line, field):
        reply = command(line) or ''
        if ':' in reply:
            return RigctldCat._reading(reply, field)
        return reply.strip().partition('\n')[0]

    try:
        dial = ask('f', 'Frequency')
        mode = ask('m', 'Mode')
        if not dial.isdecimal() or int(dial) <= 0 or not re.fullmatch(r'[\w-]+', mode, re.ASCII):
            raise ValueError
        mw = ask(f'\\power2mW 1.0 {dial} {mode}', 'Power mW')
        if not mw.isdecimal() or not 0 < int(mw) <= 2**31 - 1:
            raise ValueError
        live = int(mw) / 1000
    except (RigError, OSError, ValueError):
        # These drivers can exceed their listed HF power even on USB.
        if model in (1020, 1029, 1041, 2029, 2043, 2044, 2045, 2047):
            return None
        return saved or (listed() if listed else None)
    if saved and saved != live:
        _scale_notice(saved, live)
    return max(saved or 0, live)


class QueryRefused(RigError):
    """The radio answered '?;': Yaesu's reply while it is busy."""


class CatDesync(RigError):
    """A reply nothing was waiting for: the link no longer pairs replies with queries."""


class CatDriver(Protocol):
    operations: OperationGate
    keyed_probe: Callable[[], bool]
    clock: Callable[[], float]
    reads_ptt: bool
    cache_free: bool
    model: int

    def open(self) -> None: ...
    def close(self) -> None: ...
    def hold(self, deadline_index=None) -> ContextManager[bool]: ...
    def protect(self, start_index: int, end_index: int | None) -> object: ...
    def unprotect(self, token: object) -> None: ...
    def identify(self) -> str: ...
    def sole_ptt_owner(self, notes) -> bool: ...
    def freq(self) -> int: ...
    def set_freq(self, hz: int) -> None: ...
    def mode(self) -> RadioMode: ...
    def mode_name(self) -> str: ...
    def set_mode(self, mode: str, width_hz: int) -> bool: ...
    def receiver_filters(self) -> tuple[RadioMode, int | None]: ...
    def ptt_state(self, *, _arming=False) -> bool | None: ...
    def set_power(self, watts: float) -> None: ...
    def read(self, command: str, prefix: str) -> str: ...
    def write(self, command: str) -> None: ...
    def emergency_unkey(self) -> bool | None: ...  # PTT state: False confirms down.


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RigError('CAT deadline expired')
    return remaining


def _row(profile):
    return dict(RIGS[profile] if isinstance(profile, str) else profile)


class _Driver:
    def __init__(self, profile):
        self.profile = _row(profile)
        self.model = self.profile['model']
        self.operations = OperationGate()
        self.keyed_probe = lambda: False
        self.clock = lambda: time.monotonic() * SAMPLE_RATE
        self.reads_ptt = self.cache_free = True
        self.poisoned = False
        self._condition = threading.Condition(threading.RLock())
        self._active_deadline = None
        self._holder = None
        self._depth = 0
        self._intervals = {}
        self._window_end = None

    @property
    def source(self):
        return 'poisoned' if self.poisoned else 'live'

    def protect(self, start_index, end_index):
        if end_index is not None and end_index < start_index:
            raise ValueError('protected interval ends before it starts')
        token = object()
        with self._condition:
            self._intervals[token] = (start_index, end_index)
        return token

    def unprotect(self, token):
        with self._condition:
            self._intervals.pop(token, None)

    def revive(self, timeout):
        """Open again on a port that went away and returned."""
        self.close()
        self.open()

    @contextmanager
    def hold(self, deadline_index=None, *, wait=True):
        owner = threading.get_ident()
        admitted = False
        with self.operations.lease():
            with self._condition:
                while True:
                    now = self.clock()
                    if deadline_index is not None and now >= deadline_index:
                        break
                    if self._holder == owner:
                        self._depth += 1
                        admitted = True
                        break
                    if self._holder is None and self._active_deadline is None:
                        self._holder, self._depth = owner, 1
                        admitted = True
                        break
                    if not wait:
                        break
                    if deadline_index is not None:
                        budget = (deadline_index - now) / SAMPLE_RATE
                        if (self._holder is not None or
                                self._active_deadline - time.monotonic() > budget):
                            break
                        self._condition.wait(budget)
                    else:
                        self._condition.wait()
            try:
                yield admitted
            finally:
                if admitted:
                    with self._condition:
                        self._depth -= 1
                        if not self._depth:
                            self._holder = None
                            self._condition.notify_all()

    @contextmanager
    def receiver_window(self, seconds):
        """Try the whole receiver change before starting its first setter."""
        with self.hold(wait=False) as held:
            if not held:
                yield False
                return
            deadline = time.monotonic() + seconds
            try:
                self._check(deadline, False)
            except RigError:
                yield False
                return
            self._window_end = deadline
            try:
                yield True
            finally:
                self._window_end = None

    def _deadline(self, timeout):
        end = time.monotonic() + timeout
        if self._window_end is not None and self._holder == threading.get_ident():
            return min(end, self._window_end)
        return end

    def _check(self, deadline, arming):
        with self._condition:
            if self.poisoned:
                raise RigError('CAT transport poisoned')
            remaining = _remaining(deadline)
            if arming:
                return
            now = self.clock()
            self._intervals = {token: (start, end)
                               for token, (start, end) in self._intervals.items()
                               if end is None or now < end}
            if self.keyed_probe() or any(
                    now + remaining * SAMPLE_RATE > start
                    for start, end in self._intervals.values()):
                raise RigError('protected interval')

    @contextmanager
    def _executing(self, deadline, arming=False, owner=None, aside=False):
        owner = threading.get_ident() if owner is None else owner
        with self._condition:
            while self._active_deadline is not None or self._holder not in (None, owner):
                if aside:
                    raise RigError('CAT is in use')
                self._check(deadline, arming)
                self._condition.wait(min(_remaining(deadline), 0.01))
            self._check(deadline, arming)
            if not aside:
                self._active_deadline = deadline
        if aside:
            yield
            return
        try:
            yield
        finally:
            with self._condition:
                self._active_deadline = None
                self._condition.notify_all()

    def _power(self, watts, maximum):
        if maximum is None:
            raise RigError('power scaling unknown for this rig')
        if (not isinstance(watts, (float, int)) or isinstance(watts, bool)
                or not math.isfinite(watts)
                or not self.profile.get('min_watts', 0) <= watts <= maximum):
            raise RigError('power outside rig range')
        return maximum


@dataclass
class _Request:
    command: str
    prefix: str | None
    deadline: float
    read_after: str | None = None
    owner: int = field(default_factory=threading.get_ident)
    arming: bool = False
    #: A read nobody's hold waits for: a key goes ahead while its reply is on the way.
    aside: bool = False
    sent: bool = False
    replying: bool = False
    setter_refused: bool = False
    done: threading.Event = field(default_factory=threading.Event)
    result: str | None = None
    error: Exception | None = None
    _finish_lock: threading.Lock = field(default_factory=threading.Lock)

    def finish(self, result=None, error=None):
        with self._finish_lock:
            if not self.done.is_set():
                self.result, self.error = result, error
                self.done.set()


class SerialTransport(_Driver):
    @property
    def serial_port(self):
        """The serial endpoint, distinct from RigctldCat's TCP port."""
        return self.port

    def __init__(self, port, profile='ft891', *, serial_factory=None):
        super().__init__(profile)
        self.port = port
        self._serial_factory = serial_factory
        self._serial = None
        self._thread = None
        self._queue = deque()
        self._pending = None
        self._emergency = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._open_error = None
        self._runtime_error = None
        self.discarded_open_bytes = 0
        self._owed = deque()
        self._buf = b''
        self.uncertain = self.wedged = self._reader_gone = False
        #: Something nobody asked for has come in since the port was opened.
        self._strayed = False

    @property
    def source(self):
        return 'poisoned' if self.poisoned else 'uncertain' if self.uncertain else 'live'

    @leased
    def open(self):
        with self._condition:
            if self._thread is not None:
                if self._thread.is_alive() and self._ready.is_set() and not self._open_error:
                    return
                raise RigError('CAT transport must be closed before reopening')
            if self.profile.get('ptt_port') and serialline.same_port(self.port, self.profile['ptt_port']):
                raise RigError('CAT must not open the PTT port')
            try:
                serialline.require_role(self.port, 'cat')
            except OSError as exc:
                raise RigError(str(exc)) from exc
            for key in ('cat_rts', 'cat_dtr'):
                if not isinstance(self.profile.get(key), bool):
                    raise RigError(f'{key} must be a profile boolean')
            deadline = time.monotonic() + EXCHANGE_S
            self.discarded_open_bytes = 0
            self._reader_gone = False
            self._thread = threading.Thread(target=self._run, args=(deadline,),
                                            name='cat-serial', daemon=True)
            self._thread.start()
        if not wait_until(self._ready.wait, deadline):
            self._stop.set()
            self.poisoned = True
            raise RigError('CAT open deadline expired')
        if self._open_error:
            raise RigError(f'CAT open failed: {self._open_error}')

    def close(self):
        self._stop.set()
        self._poison('CAT closed')
        thread = self._thread
        if thread is not None:
            if not join(thread, time.monotonic() + EXCHANGE_S):
                raise RigError('CAT transport did not close')
            self._close_port()
        with self._condition:
            self._thread = None
            self._stop.clear()
            self._ready.clear()
            self._open_error = None
            self._runtime_error = None
            self._buf = b''
            self._owed.clear()
            self._emergency = None
            self._intervals.clear()
            self.poisoned = self.uncertain = self.wedged = self._strayed = False

    def _poison(self, why, kind=RigError):
        with self._condition:
            self.poisoned = True
            error = kind(why)
            if self._pending:
                self._pending.finish(error=error)
            while self._queue:
                self._queue.popleft().finish(error=error)
            self._condition.notify_all()

    def exchange(self, command, prefix=None, *, timeout=EXCHANGE_S, _arming=False):
        prefixes = {'AI', 'ID', 'FA', 'FB', 'MD0', 'MD1', 'SH0', 'NA0',
                    'RF0', 'PC', 'TX', 'VS', 'IS0', 'RT', 'XT', 'FT',
                    'GT0', 'PA0', 'RA0', 'RG0', 'NR0', 'BC0', 'NB0', 'CO00'}
        prefixes.update('EX' + item for item in self.profile['readback']['menu_items'])
        if prefix not in prefixes or command != prefix + ';':
            raise RigError('expected a known CAT query; use YaesuCat.write for setters')
        return self._exchange(command, prefix, timeout=timeout, _arming=_arming)

    @leased
    def _exchange(self, command, prefix=None, *, timeout=EXCHANGE_S, _arming=False,
                  _read_after=None, _aside=False):
        if (not command.isascii() or not command.endswith(';') or ';' in command[:-1]
                or any(c in command for c in '\r\n\0')):
            raise RigError('expected one semicolon-terminated CAT command')
        if prefix is not None and not re.fullmatch(r'[A-Z][A-Z0-9]*', prefix):
            raise RigError('invalid CAT reply prefix')
        if _read_after is not None and (prefix is None or _read_after != prefix + ';'):
            raise RigError('invalid CAT setter readback')
        request = _Request(command, prefix, self._deadline(min(timeout, EXCHANGE_S)),
                           read_after=_read_after, arming=_arming, aside=_aside)
        with self._condition:
            self._check(request.deadline, _arming)
            if self._serial is None or self._stop.is_set():
                raise RigError('CAT is not open')
            self._queue.append(request)
            self._condition.notify_all()
        wait_until(request.done.wait, request.deadline)
        with self._condition:
            if not request.done.is_set():
                if request.sent and request.prefix:
                    self.uncertain = True
                # The worker waits for a reply on this same deadline, so while it
                # does, either expiry is the reply's timeout.
                timeout = 'CAT reply timed out' if request.replying else 'CAT exchange timed out'
                raise RigError('refusal after setter; ' + timeout if request.setter_refused else timeout)
        if request.error:
            raise request.error
        return request.result

    def emergency_unkey(self):
        request = _Request('TX0;TX;', 'TX', time.monotonic() + EMERGENCY_S)
        with self._condition:
            self._poison('CAT emergency unkey')
            if self._serial is None or self.wedged or self._emergency:
                return None
            if self._reader_gone:
                self._unkey_unread()
                return None
            self._emergency = request
            self._condition.notify_all()
        sleep_until(request.done.is_set, request.deadline)
        return False if request.result == 'TX0;' else None

    def _unkey_unread(self):
        """Send the unkey where no reply can be read, or none could be trusted."""
        try:
            self._write('TX0;', time.monotonic() + WRITE_S)
        except (OSError, RigError):
            pass

    def _write(self, command, deadline):
        quiet.check_serial(command, RigError)
        raw = command.encode('ascii')
        deadline = min(deadline, time.monotonic() + WRITE_S)
        try:
            serialline.write(self._serial, raw, deadline)
        except (OSError, RigError) as exc:
            self.wedged = True
            self._poison('CAT write wedged')
            raise RigError(f'CAT write failed: {exc}') from exc

    def _everything_said(self, deadline):
        """All that comes in until `STRAY_S` after the first whole reply."""
        said = b''
        while (left := deadline - time.monotonic()) > 0:
            answered = b';' in said
            said += serialline.read(self._serial, min(0.01, left))
            if not answered and b';' in said:
                deadline = time.monotonic() + STRAY_S
        return said

    def _packets(self, wait, errors='strict'):
        try:
            chunk = serialline.read(self._serial, wait)
        except EOFError as exc:
            self._poison('CAT serial disconnected')
            raise RigError('CAT serial disconnected') from exc
        if not chunk:
            return []
        self._buf += chunk
        parts = self._buf.split(b';')
        self._buf = parts.pop()
        if len(self._buf) > REPLY_LIMIT:
            self._drop(self._buf.decode('ascii', 'replace'))
            self._buf = b''
        try:
            return [(part + b';').decode('ascii', errors) for part in parts]
        except UnicodeError as exc:
            self._poison('non-ASCII CAT reply')
            raise CatDesync('non-ASCII CAT reply') from exc

    def _drop(self, stray):
        if not self._strayed:
            logging.getLogger(__name__).warning(
                'dropped CAT input nobody asked for (%.40r); the radio may have auto information on, '
                'or another program may be using its CAT', stray)
        self._strayed = True

    def _idle_input(self):
        """Take late replies to queries that timed out, and drop what nobody asked for."""
        before = self._buf
        for reply in self._packets(0.01, 'replace'):
            if self._owed and (reply == '?;' or reply.startswith(self._owed[0])):
                self._owed.popleft()
            else:
                self._drop(reply)
        if not self._owed and self._buf and self._buf == before:
            self._drop(self._buf.decode('ascii', 'replace'))
            self._buf = b''

    def _consume(self, packets, expected=None, sentinel=False):
        result = None
        for reply in packets:
            if sentinel and reply.startswith(expected):
                pattern = {'ID': r'ID\d{4};', 'VS': r'VS[01];', 'FA': r'FA\d{9};'}[expected]
                if not re.fullmatch(pattern, reply):
                    self._poison('invalid resynchronization sentinel', CatDesync)
                    raise CatDesync('invalid resynchronization sentinel')
                self._owed.clear()
                self.uncertain = False
                result = reply
                sentinel = False
            elif not self._owed:
                why = f'unsolicited or ambiguous CAT reply {reply!r}'
                self._poison(why, CatDesync)
                raise CatDesync(why)
            elif reply == '?;' or reply.startswith(self._owed[0]):
                prefix = self._owed.popleft()
                if not self._owed and prefix == expected:
                    result = reply
            else:
                why = f'CAT parser desync: expected {self._owed[0]}, got {reply}'
                self._poison(why, CatDesync)
                raise CatDesync(why)
        if not self._owed and self._buf:
            self._poison('unsolicited partial CAT reply', CatDesync)
            raise CatDesync('unsolicited partial CAT reply')
        return result

    def _reply(self, expected, deadline, *, sentinel=False, setter=None):
        after_setter = setter is not None
        refusal = False
        while True:
            if self._stop.is_set() or self.poisoned:
                raise RigError('CAT transport poisoned')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.uncertain = True
                raise RigError('refusal after setter; CAT reply timed out' if refusal
                               else 'CAT reply timed out')
            packets = self._packets(min(0.01, remaining))
            with self._condition:
                if self._stop.is_set() or self.poisoned:
                    raise RigError('CAT transport poisoned')
                if after_setter and packets:
                    # A successful setter is silent. Its optional refusal precedes
                    # the matching query's reply on this FIFO link. Drain that
                    # readback before returning the error to the setter's caller.
                    after_setter = False
                    if packets[0] == '?;':
                        # A readback '?;' is indistinguishable: report setter
                        # refusal and fail safe to uncertain when readback expires.
                        refusal = True
                        setter.setter_refused = True
                        packets = packets[1:]
                result = self._consume(packets, expected, sentinel)
            if result is not None:
                if time.monotonic() > deadline:
                    self.uncertain = True
                    raise RigError('CAT reply timed out')
                if refusal:
                    raise RigError('refusal after setter')
                if result == '?;':
                    raise QueryRefused('radio refused CAT query')
                return result

    def _resync(self, deadline):
        sentinels = ('ID', 'VS', 'FA') if self.profile['answers_vs'] else ('ID', 'FA')
        prefix = next((p for p in sentinels if not any(
            owed.startswith(p) or p.startswith(owed) for owed in self._owed)), None)
        if prefix is None:
            raise RigError('CAT uncertain: no distinct resynchronization sentinel')
        self._write(prefix + ';', deadline)
        self._owed.append(prefix)
        self._reply(prefix, deadline, sentinel=True)

    def _drain_open(self, deadline):
        now = time.monotonic()
        cap = min(now + OPEN_DRAIN_S, deadline)
        quiet = now + OPEN_QUIET_S
        while True:
            if self._stop.is_set():
                raise RigError('CAT open stopped')
            now = time.monotonic()
            if now >= deadline:
                raise RigError('CAT open deadline expired')
            if now >= cap:
                raise RigError('CAT open drain cap reached; serial line never went quiet')
            try:
                chunk = serialline.read(self._serial, max(0, min(0.01, quiet - now, cap - now)))
            except EOFError as exc:
                raise RigError('CAT serial disconnected during open drain') from exc
            if chunk:
                self.discarded_open_bytes += len(chunk)
                quiet = time.monotonic() + OPEN_QUIET_S
            elif now >= quiet and time.monotonic() < cap:
                return

    def _raise_lines(self, lines, deadline):
        """Hold a profile's CAT lines high on Windows only once the radio says it
        is receiving. Such a line can be the rig's PTT input, and no adapter
        identity rules that wiring out: raising it is a key-up, made inside a key
        window through the native gate, and lowered again unless `TX;` reads TX0.
        """
        quiet.check(RigError)
        low_confirmed = False

        def lower():
            nonlocal low_confirmed
            failed = False
            for line in lines:
                try:
                    serialline.drive(self._serial, line, False)
                except Exception:
                    failed = True
            state = serialline.read_outputs(self._serial)
            mask = sum(serialline.SERIAL_RTS_STATE if line == 'rts'
                       else serialline.SERIAL_DTR_STATE for line in lines)
            low_confirmed = not failed and state is not None and not state & mask
            if not low_confirmed:
                raise OSError('CAT line OFF not confirmed; native deadline retained')

        def raise_and_prove():
            for line in lines:
                serialline.drive(self._serial, line, True)
            # Replies the rig queued while the line was low prove nothing now.
            self._drain_open(deadline)
            self._write('TX;', deadline)
            reply = b''
            while not reply.endswith(b';'):
                if self._stop.is_set() or time.monotonic() >= deadline:
                    raise RigError('radio did not report receive with CAT lines high')
                reply += serialline.read(self._serial, 0.01)
            if reply != b'TX0;':
                raise RigError(f'radio did not report receive with CAT lines high: {reply!r}')

        try:
            with posix.open_guard(EXCHANGE_S + 1, safe=lambda: low_confirmed):
                posix.submit_native_key(raise_and_prove, undo=lower)
        except OSError as exc:
            raise RigError(f'cannot hold CAT lines high: {exc}') from exc

    def _run(self, deadline):
        try:
            if self._serial_factory is None:
                import serial
                factory = serial.Serial
            else:
                factory = self._serial_factory
            def create(**kwargs):
                self._serial = factory(**kwargs)
                return self._serial

            # A CAT line can be the rig's PTT input, so a quiet session leaves both low.
            high = [line for line in ('rts', 'dtr') if self.profile['cat_' + line] and not quiet.on()]
            windows = os.name == 'nt'
            self._serial = serialline.open_port(
                create, self.port, baudrate=self.profile['baud'],
                rts='rts' in high and not windows,
                dtr='dtr' in high and not windows,
                write_timeout=WRITE_S, stopbits=self.profile['cat_stopbits'])
            if windows and high:
                if (posix._windows_deadman is None or not posix._windows_deadman.native
                        or posix._windows_deadman._gate is None):
                    logging.getLogger(__name__).warning(
                        'Windows native key gate unavailable (unsupported architecture or '
                        'dynamic-code policy); CAT %s kept LOW; receive and CAT queries '
                        'remain available; keying through these lines is refused',
                        '/'.join(line.upper() for line in high))
                else:
                    self._raise_lines(high, deadline)
            # A busy radio answers AI0; with '?;'. Draining after it, not before,
            # keeps that refusal from answering the first query.
            self._write('AI0;', deadline)
            self._drain_open(deadline)
            _remaining(deadline)
            self._ready.set()
            while not self._stop.is_set():
                with self._condition:
                    emergency, self._emergency = self._emergency, None
                    request = None if emergency or not self._queue else self._queue.popleft()
                    self._pending = request
                if emergency:
                    try:
                        if self.wedged:
                            emergency.finish()
                            continue
                        _remaining(emergency.deadline)
                        if self.uncertain or self._owed or self._buf or self._strayed:
                            # A reply could belong to something else, so none is asked for.
                            self._unkey_unread()
                            emergency.finish()
                            continue
                        self._write(emergency.command, emergency.deadline)
                        said = self._everything_said(emergency.deadline)
                        # A radio still letting go says so, or refuses, and may be asked again.
                        self._strayed = said not in (b'TX0;', b'TX1;', b'TX2;', b'?;')
                        emergency.finish(said.decode('ascii', 'replace'))
                    except (RigError, OSError, EOFError):
                        emergency.finish()
                elif request:
                    try:
                        with self._executing(request.deadline, request.arming, request.owner, request.aside):
                            if self.uncertain:
                                self._resync(request.deadline)
                            # Without VS, CAT cannot report the operating VFO; setters address VFO-A.
                            if request.read_after and self.profile['answers_vs']:
                                # Guard and setter/readback share this request's
                                # deadline and cannot interleave with other calls.
                                self._write('VS;', request.deadline)
                                request.sent = True
                                self._owed.append('VS')
                                request.replying = True
                                vfo = self._reply('VS', request.deadline)
                                request.replying = False
                                if vfo == 'VS1;':
                                    raise RigError('VFO-B selected; CAT writes VFO-A only')
                                if vfo != 'VS0;':
                                    raise RigError('unknown VFO')
                            self._check(request.deadline, request.arming)
                            self._write(request.command, request.deadline)
                            request.sent = True
                            result = None
                            if request.prefix:
                                self._owed.append(request.prefix)
                                if request.read_after:
                                    # The FT-891 needs time to apply a setter before accepting its query.
                                    delay = self.profile['setter_readback_delay_s']
                                    if delay:
                                        try:
                                            if wait_until(self._stop.wait, time.monotonic() + min(delay, _remaining(request.deadline))):
                                                raise RigError('CAT transport stopped')
                                            self._check(request.deadline, request.arming)
                                        except RigError:
                                            # The setter went out and its refusal may still arrive.
                                            self.uncertain = True
                                            raise
                                    self._write(request.read_after, request.deadline)
                                request.replying = True
                                result = self._reply(request.prefix, request.deadline,
                                                     setter=request if request.read_after else None)
                            request.finish(result)
                    except (RigError, OSError) as exc:
                        kind = type(exc) if isinstance(exc, RigError) else RigError
                        request.finish(error=kind(str(exc)))
                        if isinstance(exc, (OSError, CatDesync)):
                            self._strayed = True
                            self._poison(str(exc), kind)
                    finally:
                        with self._condition:
                            self._pending = None
                else:
                    self._idle_input()
        except (OSError, RigError, ValueError, ImportError) as exc:
            if self._ready.is_set():
                self._runtime_error = exc
            else:
                self._open_error = exc
            self._poison(str(exc), type(exc) if isinstance(exc, RigError) else RigError)
        finally:
            self._ready.set()
            with self._condition:
                self._reader_gone = True
                if self._emergency:
                    if self._serial is not None and not self.wedged:
                        self._unkey_unread()
                    self._emergency.finish()
                    self._emergency = None
            # After a fault the port stays open for an emergency unkey, until `close`.
            if self._runtime_error is None:
                self._close_port()

    def _close_port(self):
        # A close can block, and an emergency unkey waits for nothing but this lock.
        with self._condition:
            port, self._serial = self._serial, None
        if port is not None:
            port.close()


class YaesuCat(SerialTransport):
    def __init__(self, port, profile='ft891', *, serial_factory=None):
        super().__init__(port, profile, serial_factory=serial_factory)
        self.freq_retry_at = 0.0
        self._freq_backoff = 0.3

    def read(self, command, prefix):
        reply = self.exchange(command, prefix)
        if len(reply) <= len(prefix) + 1:
            raise RigError('empty CAT readback')
        return reply[len(prefix):-1]

    def write(self, command):
        # Only known read forms can safely fence a setter's optional '?;'.
        # VFO-B forms (FB, MD1, SH1, ...) are deliberately absent.
        prefixes = {'FA', 'MD0', 'SH0', 'NA0', 'RF0', 'PC',
                    'IS0', 'RT', 'XT', 'GT0', 'PA0', 'RA0',
                    'RG0', 'NR0', 'BC0', 'NB0', 'CO00'}
        prefixes.update('EX' + item for item in self.profile['readback']['menu_items'])
        prefix = next((p for p in sorted(prefixes, key=len, reverse=True)
                       if command.startswith(p) and len(command) > len(p) + 1), None)
        if prefix is None:
            raise RigError('unsupported CAT setter; CAT writes VFO-A only')
        self._exchange(command, prefix, _read_after=prefix + ';')

    def identify(self):
        if self.read('ID;', 'ID') != self.profile['id']:
            raise IdentityMismatch('unexpected Yaesu CAT identity')
        return self.profile['name']

    def sole_ptt_owner(self, notes):
        return True

    def freq(self):
        with self._condition:
            self._check(time.monotonic() + 0.3, False)
            if time.monotonic() < self.freq_retry_at:
                raise RigError('CAT frequency retry backoff')
        try:
            hz = self._fa(self.exchange('FA;', 'FA', timeout=0.3))
        except RigError:
            with self._condition:
                self._freq_backoff = min(10.0, self._freq_backoff * 2)
                self.freq_retry_at = time.monotonic() + self._freq_backoff
            raise
        with self._condition:
            self.freq_retry_at = 0.0
            self._freq_backoff = 0.3
        return hz

    def freq_aside(self):
        """The dial, read without keeping a hold, and so a key, waiting for the reply."""
        if time.monotonic() < self.freq_retry_at:
            raise RigError('CAT frequency retry backoff')
        return self._fa(self._exchange('FA;', 'FA', timeout=0.3, _aside=True))

    @staticmethod
    def _fa(reply):
        if not re.fullmatch(r'FA\d{9};', reply) or int(reply[2:-1]) <= 0:
            raise RigError('invalid frequency readback')
        return int(reply[2:-1])

    def set_freq(self, hz):
        if isinstance(hz, bool) or not isinstance(hz, int) or not 0 < hz < 10**9:
            raise RigError('invalid frequency')
        self.write(f'FA{hz:09d};')
        with self._condition:
            self.freq_retry_at = 0.0
            self._freq_backoff = 0.3

    def _mode_code(self):
        vfo = ''
        prefix = 'MD0'
        if self.profile['answers_vs']:
            vfo = self.exchange('VS;', 'VS')
            if vfo not in ('VS0;', 'VS1;'):
                raise RigError('unknown VFO')
            prefix = 'MD' + vfo[2]
        mode = self.exchange(prefix + ';', prefix)
        code = mode[len(prefix):-1]
        names = self.profile['readback']['mode_codes']
        if code not in names:
            raise RigError('unknown mode code')
        name = {'DATA-U': 'PKTUSB', 'DATA-L': 'PKTLSB'}.get(names[code], names[code])
        return code, name, vfo + mode

    def mode_name(self):
        return self._mode_code()[1]

    def mode(self):
        code, name, raw = self._mode_code()
        if code not in self.profile['width_modes']:
            raise RigError('no width table for this mode')
        width = self.exchange('SH0;', 'SH0')
        narrow = self.exchange('NA0;', 'NA0')
        match = re.fullmatch('SH0' + self.profile['width_prefix'] + r'(\d{2});', width)
        if not match or narrow not in ('NA00;', 'NA01;'):
            raise RigError('unknown width or narrow readback')
        index = int(match[1])
        widths = self.profile['data_widths']
        if not 1 <= index <= len(widths):
            raise RigError('width index outside rig table')
        hz = widths[index - 1]
        if narrow == 'NA01;':
            hz = min(hz, 500)
        return RadioMode(name, hz, raw + width + narrow)

    def set_mode(self, mode, width_hz=0):
        name = {'PKTUSB': 'DATA-U', 'PKTLSB': 'DATA-L'}.get(mode, mode)
        codes = self.profile['readback']['mode_codes']
        code = next((key for key, value in codes.items() if value == name), None)
        if code is None or (width_hz and (code not in self.profile['width_modes'] or
                                        width_hz not in self.profile['data_widths'])):
            raise RigError('mode or width outside rig table')
        self.write(f'MD0{code};')
        if width_hz:
            index = self.profile['data_widths'].index(width_hz) + 1
            self.write('NA00;')
            self.write(f"SH0{self.profile['width_prefix']}{index:02d};")
        return True

    def receiver_filters(self):
        mode = self.mode()
        roofs = self.profile.get('roofing_codes')
        if not roofs:
            return mode, None
        reply = self.read('RF0;', 'RF0')
        if reply not in roofs:
            raise RigError('roofing code outside rig table')
        return mode, roofs[reply]

    def ptt_state(self, *, _arming=False):
        try:
            result = self.exchange('TX;', 'TX', _arming=_arming)
        except CatDesync:
            raise   # not a radio that will not say: a link whose next reply is suspect
        except RigError:
            self.reads_ptt = False
            return None
        state = {'TX0;': False, 'TX1;': True, 'TX2;': True}.get(result)
        self.reads_ptt = state is not None
        return state

    def set_power(self, watts):
        self._power(watts, self.profile.get('max_watts'))
        if watts != int(watts):
            raise RigError('Yaesu power requires whole watts')
        self.write(f'PC{int(watts):03d};')


class _Refused(RigError):
    pass


_UNREPORTED_PTT_TYPE = (
    'this rigctld does not report its PTT type ({}), as is typical of distro Hamlib '
    'packages. Use the pinned Hamlib build, source commit '
    'a475dad9d7c98eec52e7f818104af7b76c7cf41e, built by '
    'publish/qualification_hamlib.py as publish/README.md describes')


class RigctldCat(_Driver):
    def __init__(self, host='127.0.0.1', port=4532, *, profile='generic', max_watts=None):
        super().__init__(profile)
        if max_watts is not None:
            if isinstance(max_watts, bool) or not math.isfinite(max_watts) or max_watts <= 0:
                raise ValueError('max_watts must be positive and finite')
            self.profile['max_watts'] = max_watts
        self.host, self.port = host, port
        self._sock = None
        self._buf = b''

    def _connect(self, deadline):
        return socket.create_connection((self.host, self.port), _remaining(deadline))

    def _wire(self, sock, line, deadline, *, persistent=False):
        quiet.check_rigctld(line, RigError)
        sock.settimeout(_remaining(deadline))
        sock.sendall(('+' + line + '\n').encode('ascii'))
        buf = self._buf if persistent else b''
        while True:
            match = re.search(rb'(?:^|\n)(?:Reply: )?RPRT (-?\d+)\r?\n', buf)
            if match:
                if persistent:
                    self._buf = buf[match.end():]
                data = buf[:match.end()].decode('ascii')
                _remaining(deadline)
                if int(match[1]) != 0:
                    raise _Refused(f'rigctld refused {line!r}: RPRT {int(match[1])}')
                # Plain setters also return RPRT 0. Only an extended-response
                # header proves that the daemon honoured our '+' framing.
                if not re.match(r'[A-Za-z_][A-Za-z0-9_]*:[^\r\n]*\r?\n', data):
                    raise RigError('rigctld reply lacks extended-response header')
                return data.strip()
            if len(buf) > 1024 * 1024:
                raise RigError('rigctld reply exceeds limit')
            sock.settimeout(_remaining(deadline))
            chunk = sock.recv(65536)
            if not chunk:
                raise RigError('rigctld closed the connection')
            buf += chunk.replace(b'\0', b'\n')

    def _open(self, deadline):
        if self._sock is not None:
            return
        self._sock = self._connect(deadline)
        self._buf = b''
        self.cache_free = True
        try:
            self._wire(self._sock, '\\set_cache 0', deadline, persistent=True)
        except _Refused:
            self.cache_free = False
            self._wire(self._sock, 'f', deadline, persistent=True)

    @leased
    def open(self):
        deadline = time.monotonic() + EXCHANGE_S
        with self._condition:
            if self._sock is None:
                self.poisoned = False
        with self._executing(deadline):
            try:
                self._open(deadline)
            except (OSError, RigError, UnicodeError) as exc:
                self._disconnect()
                raise RigError(f'no rigctld at {self.host}:{self.port}: {exc}. Start rigctld first. It owns the CAT port.') from exc

    def _disconnect(self):
        sock, self._sock = self._sock, None
        self._buf = b''
        if sock:
            sock.close()

    def revive(self, timeout):
        """Open again on a port that went away and returned.

        rigctld reopens it before it answers, which takes about 3 s, and works
        first through every question somebody gave up on, so this asks only once.
        """
        self.close()
        deadline = time.monotonic() + timeout
        with self._connect(deadline) as sock:
            self._wire(sock, 'f', deadline)
        self.open()

    def close(self):
        with self._condition:
            self.poisoned = True
            self._intervals.clear()
            self._condition.notify_all()
        self._disconnect()

    @leased
    def command(self, line, *, _arming=False):
        if not line or any(c in line for c in '\n\r\0'):
            raise RigError('expected one rigctld command')
        deadline = self._deadline(EXCHANGE_S)
        disposable = line.startswith('\\get_conf ')
        setup_complete = False
        with self._executing(deadline, _arming):
            try:
                self._open(deadline)
                setup_complete = True
                if disposable:
                    # Hamlib may close this connection after answering get_conf.
                    with self._connect(deadline) as sock:
                        try:
                            self._wire(sock, '\\set_cache 0', deadline)
                        except _Refused:
                            self._wire(sock, 'f', deadline)
                        result = self._wire(sock, line, deadline)
                else:
                    result = self._wire(self._sock, line, deadline, persistent=True)
                if self.poisoned:
                    raise RigError('CAT transport poisoned')
                return result
            except _Refused:
                raise
            except (OSError, RigError, UnicodeError) as exc:
                if not disposable or not setup_complete:
                    self._disconnect()
                raise RigError(f'CAT command {line!r} failed: {exc}') from exc

    @staticmethod
    def _field(data, name):
        values = [line.partition(':')[2].strip() for line in data.splitlines()
                  if line.partition(':')[0].strip() == name]
        if len(values) != 1:
            raise RigError(f'missing or ambiguous {name} field')
        return values[0]

    @classmethod
    def _reading(cls, data, name):
        # rigctld labels a level or func ("Level Value: 0.5"); the X6100 helper relays
        # hamlib's extended reply, which prints the value bare between the header and RPRT.
        if any(line.partition(':')[0].strip() == name for line in data.splitlines()):
            return cls._field(data, name)
        bare = [line.strip() for line in data.splitlines()
                if line.strip() and ':' not in line and not line.startswith('RPRT')]
        if len(bare) != 1:
            raise RigError(f'missing or ambiguous {name} reading')
        return bare[0]

    def identify(self):
        return self._field(self.command('\\dump_caps'), 'Model name')

    def get_conf(self, name, *, _arming=False):
        if not name or any(c.isspace() for c in name):
            raise ValueError('configuration token must be one word')
        return self.command('\\get_conf ' + name, _arming=_arming)

    def sole_ptt_owner(self, notes):
        try:
            data = self.get_conf('ptt_type', _arming=True)
        except _Refused as exc:
            notes.append(_UNREPORTED_PTT_TYPE.format(exc))
            return False
        except RigError as exc:
            notes.append(f'rigctld PTT ownership is unverified: {exc}')
            return False
        values = re.findall(r'(?m)^ptt_type=([^\r\n]*)$', data)
        if not values:
            notes.append(_UNREPORTED_PTT_TYPE.format('it answered without a ptt_type'))
            return False
        # Only an explicit None proves ownership; empty is unverified too.
        if len(values) != 1 or not values[0].strip():
            notes.append('rigctld did not name its PTT owner')
            return False
        if values[0].strip().lower() == 'none':
            return True
        raise RigError(f'rigctld is configured to key the radio itself (ptt_type={values[0]!r})')

    def freq(self):
        return self._hz(self.command('f'))

    @leased
    def freq_aside(self):
        """The dial, asked on a connection of its own, so that no hold and no key waits for it."""
        deadline = time.monotonic() + EXCHANGE_S
        with self._condition:
            if self._holder is not None or self._active_deadline is not None:
                raise RigError('CAT is in use')

        def ask(sock, line):
            self._check(deadline, False)
            return self._wire(sock, line, deadline)
        try:
            with self._connect(deadline) as sock:
                try:
                    ask(sock, '\\set_cache 0')
                except _Refused:
                    ask(sock, 'f')
                return self._hz(ask(sock, 'f'))
        except (OSError, UnicodeError) as exc:
            raise RigError(f'CAT dial read failed: {exc}') from exc

    @classmethod
    def _hz(cls, data):
        value = cls._field(data, 'Frequency')
        try:
            hz = float(value)
            if not math.isfinite(hz) or hz <= 0 or hz != int(hz):
                raise ValueError
            return int(hz)
        except ValueError as exc:
            raise RigError('invalid frequency readback') from exc

    def set_freq(self, hz):
        if isinstance(hz, bool) or not isinstance(hz, int) or hz <= 0:
            raise RigError('invalid frequency')
        self.command(f'F {hz}')

    def mode(self):
        reply = self.command('m')
        name, width = self._field(reply, 'Mode'), self._field(reply, 'Passband')
        if not name or not width.isdecimal():
            raise RigError('invalid mode readback')
        return RadioMode(name, int(width), reply)

    def mode_name(self):
        return self.mode().mode

    def set_mode(self, mode, width_hz=0):
        if (not re.fullmatch(r'[A-Za-z0-9_-]+', mode) or not isinstance(width_hz, int)
                or isinstance(width_hz, bool) or width_hz < 0):
            raise RigError('invalid mode or width')
        try:
            self.command(f'M {mode} {width_hz}')
        except _Refused:
            return False
        return True

    def receiver_filters(self):
        mode = self.mode()
        roofs = self.profile.get('roofing_codes')
        if not roofs:
            return mode, None
        reply = self.read('RF0;', 'RF0')
        if reply not in roofs:
            raise RigError('roofing code outside rig table')
        return mode, roofs[reply]

    def ptt_state(self, *, _arming=False):
        try:
            reply = self.command('t', _arming=_arming)
            state = {'0': False, '1': True}.get(self._field(reply, 'PTT'))
        except RigError:
            state = None
        self.reads_ptt = state is not None
        return state

    def set_power(self, watts):
        maximum = self._power(watts, power_scale(self.profile, self.command))
        self.command(f'L RFPOWER {watts / maximum:g}')

    def read(self, command, prefix):
        data = self.command('\\send_raw ; ' + command)
        body = '\n'.join(line.removeprefix('Reply: ') for line in data.splitlines()
                         if not line.startswith(('send_cmd:', 'send_raw:', 'RPRT ')))
        replies = re.findall(r'[^;\s]+;', body)
        if (len(replies) != 1 or not replies[0].startswith(prefix)
                or len(replies[0]) <= len(prefix) + 1):
            raise RigError('missing or ambiguous raw CAT reply')
        return replies[0][len(prefix):-1]

    def write(self, command):
        self.command('\\send_raw 0 ' + command)

    def emergency_unkey(self):
        with self._condition:
            self.poisoned = True
            self._condition.notify_all()
        deadline = time.monotonic() + EMERGENCY_S
        try:
            with self._connect(deadline) as sock:
                # The unkey goes first: a daemon held up by the radio may answer nothing.
                self._wire(sock, 'T 0', deadline)
                try:
                    self._wire(sock, '\\set_cache 0', deadline)
                except _Refused:
                    return None
                reply = self._wire(sock, 't', deadline)
                return {'0': False, '1': True}.get(self._field(reply, 'PTT'))
        except (OSError, RigError, UnicodeError):
            return None


class QuietRigctldCat(RigctldCat):
    """CAT for a quiet session, which gives up a rigctld of its own once the radio stops answering.

    rigctld would open the CAT port again after each command that fails, and that raises RTS and DTR."""

    OFF = 'CAT is off until the chat is started again: the radio stopped answering'
    #: Called once when that happens; None leaves the daemon alone.
    silent = None
    off = False

    def command(self, line, *, _arming=False):
        if self.off:
            raise RigError(self.OFF)
        quiet.check_rigctld(line, RigError)
        try:
            return super().command(line, _arming=_arming)
        except RigError as exc:
            if self.silent is None or self.poisoned or self._answers():
                raise
            with self._condition:
                first, self.off = not self.off, True
            if first:
                self.silent()
            raise RigError(self.OFF) from exc

    def _answers(self):
        try:
            return bool(self._hz(super().command('f')))
        except RigError:
            return False

    def freq_aside(self):
        return self.freq()
