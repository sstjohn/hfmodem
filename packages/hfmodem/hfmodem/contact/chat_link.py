# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Epoch-bound carriage and asynchronous modem-owner transactions."""
from collections import deque
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from .data_writer import WriterUnavailable
from .chat_channels import MODES


@dataclass(frozen=True)
class Scope:
    attachment: str
    channel_revision: int
    generation: int


@dataclass(frozen=True)
class Capabilities:
    receive: bool = True
    connected_tx: bool = True
    unconnected_tx: bool = True
    verified_profile: str = 'vchat'
    max_bytes: int = 262144
    max_records: int = 64
    unavailable_reason: str = ''
    identify: bool = False
    retune: bool = False
    retire: bool = False
    connected: bool = False
    typed: bool = False
    width_hz: int | None = None
    confirmed_bytes: int | None = None
    gateway: bool = False
    connect_s: int = 90
    unconnected_kinds: tuple[str, ...] = ('cq', 'beacon', 'broadcast')


@dataclass(frozen=True)
class LinkEvent:
    scope: Scope
    kind: str
    payload: object = None
    operation_id: str | None = None


@dataclass(frozen=True)
class CallingRecord:
    kind: str
    text: str


@dataclass(frozen=True)
class OperationResult:
    id: str
    scope: Scope
    kind: str
    outcome: str
    actual_dial: int | None
    unkeyed: bool
    detail: str = ''


class ChatLink(Protocol):
    scope: Scope
    capabilities: Capabilities

    def configure(self, scope: Scope, *, listening: bool): ...
    def connect(self, scope: Scope, peer: str): ...
    def write(self, scope: Scope, payload: bytes): ...
    def send_unconnected(self, scope: Scope, record: CallingRecord): ...
    def disconnect_link(self, scope: Scope): ...
    def abort(self, scope: Scope): ...
    def identify(self, scope: Scope): ...
    def retune(self, scope: Scope, channel): ...
    def retire(self, scope: Scope): ...
    def cancel(self, operation_id: str): ...
    def poll_events(self, limit: int = 64): ...
    def write_results(self, limit: int = 64): ...
    def operation(self, operation_id: str): ...
    def consume_operation(self, operation_id: str): ...


class VChatLink:
    @property
    def carrier(self):
        return MODES[self.profile.protocol]

    @property
    def capabilities(self):
        writer = self.client.data_writer
        blocked = self.fenced or self.retired or self.recovery_required or self.client.closed or not self.valid()
        reason = ('attachment admission is fenced' if blocked
                  else 'owner retirement hook unavailable' if self.owner_retire is None else '')
        kinds = self.carrier.kinds
        return Capabilities(connected=self.client.connected, typed=self.carrier.typed, width_hz=self.client.width,
                            confirmed_bytes=self.confirmed(), verified_profile=self.profile.name,
                            gateway=bool(self.carrier.announcements), connect_s=self.carrier.connect_s,
                            unconnected_kinds=kinds, receive=not self.client.closed and not self.retired,
                            connected_tx=not blocked, unconnected_tx=bool(kinds) and not blocked,
                            max_bytes=getattr(writer, 'max_bytes', 262144),
                            max_records=getattr(writer, 'max_frames', 64), unavailable_reason=reason,
                            identify=self.session is not None, retune=self.owner_retune is not None,
                            retire=self.owner_retire is not None)

    def __init__(self, client, channel, *, profile=None, valid=lambda: True):
        self.confirmed = lambda: None
        self.profile = profile or client.wire_profile
        if channel.profile_for(self.profile.protocol) != self.profile.name:
            raise ValueError('wire profile does not belong to transmit protocol')
        self.client, self.channel = client, channel
        self.valid = valid
        self.attachment = str(uuid4())
        self.fenced = False
        self.retired = False
        self.recovery_required = False
        self.session = None
        self.owner_retune = self.owner_retire = None
        self._events = deque()
        self._event_bytes = 0
        self._ops, self._results = {}, {}
        self._unfinished = []
        self._write_scopes = {}
        self._write_results = deque()
        self._write_serial = 0
        self._legacy_semantic = client.semantic
        client.semantic = self._semantic
        client.write_admission = self.check_admission
        client.chat_link = self

    @property
    def scope(self):
        return Scope(self.attachment, self.channel.revision, self.client.link_generation)

    def check(self, scope, *, admission=True):
        if scope != self.scope or not self.valid():
            raise WriterUnavailable('stale attachment, channel, generation or ownership')
        if self.retired or admission and (self.fenced or self.recovery_required):
            raise WriterUnavailable('attachment admission is fenced')

    def check_admission(self):
        self.check(self.scope)

    def _semantic(self, kind, **details):
        if kind == 'outbound_bound':
            for op in self._ops.values():
                if op['kind'] == 'connect' and op['scope'].generation == details['old']:
                    op['scope'] = self.scope
        if kind == 'write_completed':
            binding = self._write_scopes.pop(details['write_id'], None)
            if binding is not None:
                scope, serial = binding
                self._write_results.append(LinkEvent(scope, details['disposition'], operation_id=str(serial)))
            if details['disposition'] == 'unknown':
                self.connected_loss('unknown partial write')
        self._legacy_semantic(kind, **details)

    def write(self, scope, payload):
        self.check(scope)
        c = self.client
        if not c.connected or c.closed:
            raise WriterUnavailable('connected carriage unavailable')
        if len(self._write_scopes) + len(self._write_results) >= self.capabilities.max_records:
            raise WriterUnavailable('write queue full: unconsumed completions')
        if c.data_writer is None:
            c.enable_writer()
        from .vchat import HostError
        try:
            ident = c._send(bytes(payload), '')
        except HostError as error:
            raise WriterUnavailable(str(error)) from error
        self._write_serial += 1
        self._write_scopes[ident] = scope, self._write_serial
        return self._write_serial

    def write_results(self, limit=64):
        self.client._poll_writer()
        return tuple(self._write_results.popleft() for _ in range(min(limit, len(self._write_results))))

    def accept(self, event, *, dispatch=True):
        if event.scope != self.scope or self.retired:
            return False
        size = self._event_size(event)
        if len(self._events) >= 128 or self._event_bytes + size > 262144:
            connected = event.kind == 'bytes' or any(e.kind == 'bytes' for e in self._events)
            self._events.clear()
            self._event_bytes = 0
            if connected:
                self.connected_loss('connected receive overflow')
            self._events.append(LinkEvent(event.scope, 'gap', 'coverage incomplete' if not connected else 'stream retired'))
            self._event_bytes = 1
            return False
        if event.kind == 'connected-gap':
            self.connected_loss(str(event.payload))
        elif event.kind == 'bytes':
            if self.fenced or self.recovery_required:
                return False
            if dispatch:
                self.client._text(event.payload)
        self._events.append(event)
        self._event_bytes += size
        return True

    def received(self, payload):
        return self.accept(LinkEvent(self.scope, 'bytes', bytes(payload)), dispatch=False)

    @staticmethod
    def _event_size(event):
        payload = event.payload.text if isinstance(event.payload, CallingRecord) else event.payload
        return len(payload.encode('utf-8')) if isinstance(payload, str) else len(payload) if isinstance(payload, bytes) else 1

    def observe(self, event):
        if event.kind in ('kiss', 'broadcast'):
            self.accept(LinkEvent(self.scope, 'unconnected', CallingRecord(
                'beacon' if event.kind == 'kiss' else 'broadcast', event.raw)), dispatch=False)
            return
        if event.kind != 'host':
            return
        word = event.raw.split(' ', 1)[0]
        if word == 'CQFRAME':
            self.accept(LinkEvent(self.scope, 'unconnected', CallingRecord('cq', event.raw)), dispatch=False)
        if word == 'DISCONNECTED':
            for operation in self._ops.values():
                if operation['kind'] in ('disconnect', 'abort'):
                    operation['scope'] = self.scope
        kind = {'CONNECTED': 'peer', 'DISCONNECTED': 'state', 'PTT': 'ptt',
                'BUSY': 'busy', 'SN': 'metrics', 'BITRATE': 'metrics', 'BUFFER': 'progress'}.get(word)
        if kind:
            self.accept(LinkEvent(self.scope, kind, event.raw), dispatch=False)

    def poll(self, timeout=.1):
        if self.client.closed and any(op['kind'] == 'retire' for op in self._ops.values()):
            self.client._poll_writer()
        elif not self.retired:
            self.client.poll(timeout)
        self.poll_operations()
        return self.poll_events()

    def poll_events(self, limit=64):
        if not 1 <= limit <= 128:
            raise ValueError('event poll limit must be 1..128')
        events = tuple(self._events.popleft() for _ in range(min(limit, len(self._events))))
        self._event_bytes = sum(self._event_size(e) for e in self._events)
        return tuple(event for event in events if event.scope == self.scope)

    def connected_loss(self, reason):
        c = self.client
        self.fenced = self.recovery_required = True
        c._stream_poisoned = True
        c._messages = self.profile.parser()
        c.messages.clear()
        c._held_text.clear()
        if c.data_writer is not None:
            c.data_writer.close(timeout=0)

    def bind_owner(self, session, *, retune=None, retire=None, valid=None, execute=None,
                   tuner=None, read_dial=None, close_host=None, host_retired=None, modem_retired=None):
        from .chat_owner import retire_owner, retune_owner
        if execute is not None:
            retune = retune_owner(execute, session, tuner, read_dial)
        if close_host is not None:
            retire = retire_owner(self.client, close_host, host_retired, modem_retired)
        self.session = session
        self.owner_retune, self.owner_retire = retune, retire
        if valid is not None:
            self.valid = valid

    def _start(self, scope, kind, steps, *, exclusive=False, timeout=30):
        self.check(scope, admission=kind != 'retire')
        if self._unfinished:
            raise WriterUnavailable('previous owner transaction has not retired')
        if len(self._ops) + len(self._results) >= 64 or self._ops and kind != 'retire':
            raise WriterUnavailable('operation queue full or owner transaction already pending')
        ident = str(uuid4())
        if kind != 'retire' and self.session is not None and self.session.steps is not None:
            raise WriterUnavailable('settle the current application operation first')
        if kind == 'retire':
            for operation in self._ops.values():
                operation['cancelled'] = True
        if exclusive:
            self.fenced = True
        self._ops[ident] = dict(scope=scope, kind=kind, steps=steps, cancelled=False,
                               exclusive=exclusive, deadline=self.client.clock() + timeout)
        return ident

    def configure(self, scope, *, listening):
        steps = self._control(self.client.set_listening, on=listening)
        return self._start(scope, 'configure', steps)

    def connect(self, scope, peer):
        if self.carrier.mount:
            timeout = self.carrier.connect_s
            return self._start(scope, 'connect', self.client.connect_steps(peer, timeout=timeout), timeout=timeout)
        return self._start(scope, 'connect', self.client.connect_steps(peer))

    def send_unconnected(self, scope, record):
        if record.kind == 'cq':
            steps = self.client.cq_steps(record.text)
        elif record.kind == 'beacon':
            steps = self.client.beacon_steps(record.text)
        elif record.kind == 'broadcast' and self.session is not None:
            steps = self._broadcast(record.text)
        else:
            raise ValueError('unverified unconnected record type')
        return self._start(scope, record.kind, steps)

    def _broadcast(self, text):
        broadcast = self.session.broadcast
        broadcast.send(text)
        try:
            while broadcast.active:
                yield
            if broadcast.outcome != 'complete':
                raise ValueError('broadcast has no confirmed local completion')
        finally:
            if broadcast.active:
                broadcast.cancel()

    def disconnect_link(self, scope):
        return self._start(scope, 'disconnect', self._control(self.client.end_link))

    def abort(self, scope):
        return self._start(scope, 'abort', self._control(self.client.end_link, abort=True))

    def _control(self, change, **options):
        after = change(wait=False, **options)
        if after is not None:
            yield from self.client.confirm_steps(after)

    def identify(self, scope):
        return self._start(scope, 'identify', self._identify(), exclusive=True)

    def _identify(self):
        if self.session is None:
            raise ValueError('identification owner unavailable')
        if self.session.owed and not (yield from self.session._identify_steps()):
            raise ValueError('identification failed; debt retained')
        if self.session.line_state() is not False:
            raise ValueError('identification lacks confirmed unkeying')

    def retune(self, scope, channel):
        if self.owner_retune is None:
            raise WriterUnavailable('modem-owner retune unavailable')
        if channel.revision <= self.channel.revision:
            raise ValueError('retune requires a newer channel revision')
        if self.client.connected:
            raise ValueError('connected QSY requires the wire-profile handshake')
        return self._start(scope, 'retune', self._retune(scope, channel), exclusive=True)

    def _actual_channel(self, request):
        if getattr(request, 'attempted', False):
            self.session.flow.tuned(request.actual_dial)
            if request.actual_dial is None:
                self.recovery_required = True

    def _retune(self, scope, channel):
        yield from self._stop_listening()
        yield from self._identify()
        yield
        self.check(scope, admission=False)
        if self.client.pending or self.client.ptt or self.client.data_writer and self.client.data_writer.pending:
            raise ValueError('retune requires settled carriage')
        request = self.owner_retune(channel, lambda: self.valid() and self.scope == scope and not self.recovery_required
                                                and not any(op['cancelled'] for op in self._ops.values()))
        for op in self._ops.values():
            if op['scope'] == scope:
                op['request'] = request
        try:
            while not request.done:
                yield
            self._actual_channel(request)
            if request.error is not None:
                raise request.error
            if request.cancelled:
                raise ValueError('owner retune cancelled')
            self.check(scope, admission=False)
            if self.session.flow.dial != channel.dial_hz:
                raise ValueError('owner did not acknowledge the actual channel')
            self.channel = channel
            self.session.flow._channel = channel
            self.session.flow.band = channel.band
            self.client._messages = self.profile.parser()
            self.client.messages.clear()
            self.client._held_text.clear()
        finally:
            request.cancel(timeout=0)
            self._actual_channel(request)
            if self.session.flow.dial != self.channel.dial_hz:
                self.recovery_required = True

    def retire(self, scope):
        if self.owner_retire is None:
            raise WriterUnavailable('modem-owner retirement unavailable; reservation retained')
        return self._start(scope, 'retire', self._retire(scope), exclusive=True)

    def _stop_listening(self):
        yield from self._control(self.client.set_listening, on=False)
        if self.session is not None:
            self.session.auto = False

    def _retire(self, scope):
        while len(self._ops) > 1:
            yield
        se = self.session
        if se is None:
            raise ValueError('application owner unavailable')
        if se.steps is not None:
            steps, se.steps = se.steps, None
            steps.close()
        if self.client.connected or self.client.pending or self.client.ptt:
            raise ValueError('disconnect and confirm unkeying before replacing the attachment')
        yield from self._stop_listening()
        se.repeat = False
        se.set_beacon(None)
        se.mail_ack.interrupt('attachment retired')
        se.bbs.hard_stop('attachment retired')
        se.files.end('attachment retired')
        se.bbs_host.reset()
        self.client._messages = self.profile.parser()
        self.client.messages.clear()
        self.client._held_text.clear()
        yield from self._identify()
        yield
        self.check(scope, admission=False)
        request = self.owner_retire()
        for op in self._ops.values():
            if op['scope'] == scope:
                op['request'] = request
        try:
            while not request.done:
                yield
            if request.error is not None:
                raise request.error
            if request.cancelled or not request.host_retired or not request.writer_retired or not request.modem_retired:
                raise ValueError('owners did not acknowledge retirement; reservation retained')
            if self.session.owed or self.session.line_state() is not False:
                raise ValueError('retirement lacks identification/unkey proof; reservation retained')
            self.client._messages = self.profile.parser()
            self.retired = True
        finally:
            request.cancel(timeout=0)

    def cancel(self, operation_id):
        self._ops[operation_id]['cancelled'] = True

    def operation(self, operation_id):
        return self._results.get(operation_id)

    def consume_operation(self, operation_id):
        return self._results.pop(operation_id)

    def poll_operations(self):
        for kind, request in tuple(self._unfinished):
            if request.done:
                if kind == 'retune':
                    self._actual_channel(request)
                self._unfinished.remove((kind, request))
        for ident, op in tuple(self._ops.items()):
            outcome, detail = None, ''
            try:
                if op['cancelled'] or not self.valid():
                    outcome = 'cancelled'
                elif self.client.clock() >= op['deadline']:
                    outcome, detail = 'failed', 'operation timed out; reservation retained'
                elif op['scope'] != self.scope:
                    outcome, detail = 'failed', 'attachment generation changed'
                else:
                    next(op['steps'])
            except StopIteration:
                outcome = 'complete'
            except Exception as error:
                outcome, detail = 'failed', str(error)
            if outcome is None:
                continue
            request = op.get('request')
            unfinished = False
            if request is not None and not request.done:
                try:
                    request.cancel(timeout=0)
                except TimeoutError:
                    self.recovery_required = True
                if not request.done:
                    if self.client.clock() < op['deadline']:
                        continue
                    outcome, detail = 'failed', 'owner transaction timed out; reservation retained'
                    self._unfinished.append((op['kind'], request))
                    unfinished = True
            try:
                op['steps'].close()
            except Exception as error:
                outcome, detail = 'failed', str(error)
            del self._ops[ident]
            if op['exclusive']:
                if outcome == 'complete' and not self.retired and not self.recovery_required:
                    self.fenced = False
                elif outcome != 'complete':
                    self.recovery_required = True
            self._results[ident] = OperationResult(ident, op['scope'], op['kind'], outcome,
                self.session.flow.dial if self.session is not None and not unfinished else None,
                self.session is not None and self.session.line_state() is False, detail)
