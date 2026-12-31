# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
import json
import os
import queue
import select
import socket
import threading
import time
from types import SimpleNamespace

from hfmodem.contact import chat_state as s
from hfmodem.contact.chat_session import SessionAdapter
from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact.vchat import Client, Flow, HostError, Identification, Session, CALLING_HZ
from hfmodem.core.contactlog import mark_game
from hfhost.waits import join, wait_until
from hfmodem.kestrel.host.server import ReportingSession
from .diagnostics import LostAudio
from .sessions import Refused


class AttachmentGate:
    def __init__(self):
        self._lock = threading.Lock()
        self._owner = None
        self._retirement = None

    def reserve(self, owner):
        with self._lock:
            if self._retirement is not None and self._retirement():
                self._owner = self._retirement = None
            if self._owner is not None:
                raise Refused('chat-attached', 'VARA attachment exists or awaits retirement')
            self._owner = owner

    def release(self, owner):
        with self._lock:
            if self._owner is not owner:
                raise RuntimeError('attachment reservation mismatch')
            self._owner = None
            self._retirement = None

    def await_retirement(self, owner, check):
        with self._lock:
            if self._owner is not owner:
                raise RuntimeError('attachment reservation mismatch')
            self._retirement = check


class ReceiveSink:
    def __init__(self):
        self._queue = queue.Queue(128)
        self.failed = False
        self.closed = False

    def deliver(self, payload):
        self.deliver_frame(2, payload.encode('ascii') if isinstance(payload, str) else payload)

    def deliver_frame(self, command, payload):
        if self.closed:
            return
        try:
            self._queue.put_nowait((0, command, bytes(payload)))
        except queue.Full:
            self.failed = True

    def drain(self, client, unread=lambda: False):
        """Hand the queued frames to ``client`` behind the host lines written
        ahead of them: a beacon's SN line goes out before the beacon, and
        while ``unread`` says lines wait the frames wait with them."""
        if self.failed:
            raise HostError('private receive bridge overflow')
        queued = self._queue.qsize()
        if not queued or unread():
            return
        for _ in range(queued):
            client.receive_frame(*self._queue.get_nowait())

    def close(self):
        self.closed = True
        while not self._queue.empty():
            self._queue.get_nowait()


class PrivateSession(ReportingSession):
    def __init__(self, *args, fence, **kwargs):
        self.fence = fence
        super().__init__(*args, data_admission=self._admit_data, **kwargs)
        self.submitter_live = True

    def _admit_data(self):
        if not self.fence():
            raise ConnectionAbortedError('chat authority revoked')

    def _dispatch_live(self, command):
        if command not in ('ABORT', 'LISTEN OFF', 'DISCONNECT') and not self.fence():
            raise ValueError('chat authority revoked')
        super()._dispatch_live(command)

    def beacon_submit(self, text):
        if not wait_until(lambda r: self._operation_lock.acquire(True, r), time.monotonic() + 1):
            raise HostError('beacon admission deadline expired before submission')
        try:
            self.fence.check()
            if not self.submitter_live or self._closed:
                raise HostError('chat attachment retired')
            self._modem.send_beacon(text)
        finally:
            self._operation_lock.release()

    def broadcast_submit(self, command, payload):
        if not wait_until(lambda r: self._operation_lock.acquire(True, r), time.monotonic() + 1):
            raise HostError('broadcast admission deadline expired before submission')
        try:
            self.fence.check()
            if not self.submitter_live or self._closed:
                raise HostError('chat attachment retired')
            if not self._modem.kiss_tx_queue.broadcast(command, payload):
                raise HostError('chat broadcast queue refused the frame')
        finally:
            self._operation_lock.release()


class Attachment:
    def __init__(self, chat):
        self.chat, self.station, self.fence = chat, chat.station, chat.fence
        self.runtime = None
        self.session = self.client = self.host = self.worker = None
        self.capture = self.bbs = self.lost_audio = None
        self.deadline = None
        self._startup_deadline = time.monotonic() + 30
        self._initializing = True
        self._held = ExitStack()
        self._reserved = self._closed = self._cleaning = False
        self._armed = False
        self._authority = None
        self._diagnostics = queue.Queue(256)
        self._diagnostic_lost = 0
        self._diagnostic_lock = threading.Lock()
        self._stream = None
        self._host_error = None
        self.sink = ReceiveSink()

    def line_state(self):
        if getattr(self.station.rig, "asynchronous", False):
            return self.station.rig.keyed
        return {'low': False, 'none': False, 'high': True}.get(self.station.rig.line_state)

    def allowed(self):
        return self._armed and self.fence()

    def arm(self, on):
        if on:
            self.fence.check()
            if not self.station.is_ready or self.line_state() is not False:
                raise HostError('station is not ready with a verified low line')
        self._armed = bool(on)

    def _ready(self, streams, timeout):
        if not self._cleaning:
            self.fence.check()
            if self._initializing and time.monotonic() >= self._startup_deadline:
                raise HostError('chat startup deadline expired')
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise HostError('chat cleanup deadline expired')
        if self.runtime.failure is not None or self._host_error is not None:
            raise HostError(f'chat host failed: {self.runtime.failure or self._host_error}')
        if self.capture is not None:
            self.capture.drain()
            if note := self.capture.overflow_notice():
                self._say(note)
        if self.client is not None:
            self.sink.drain(self.client, lambda: bool(
                select.select([self.client.command_socket], [], [], 0)[0]))
        if self.session is not None:
            if self.lost_audio is not None and (note := self.lost_audio.notice()):
                self.session.say(note)
            while not self._diagnostics.empty():
                kind, fields = self._diagnostics.get_nowait()
                self.session.diagnostic(kind, **fields)
            with self._diagnostic_lock:
                lost = self._diagnostic_lost
                self._diagnostic_lost = 0
            if lost:
                self.session.diagnostic('dropped', count=lost)
        return select.select(streams, [], [], min(timeout, .05))[0]

    def _diagnostic(self, kind, **fields):
        try:
            self._diagnostics.put_nowait((kind, dict(fields)))
        except queue.Full:
            with self._diagnostic_lock:
                self._diagnostic_lost += 1

    def _emit(self, kind, /, **fields):
        if self._stream is not None:
            self._stream.write(json.dumps({**fields, 'kind': kind}) + '\n')
            self._stream.flush()
            mark_game(Path(self._stream.name).parent, kind, fields)
        if kind == 'contact' and self.capture is not None:
            self.capture.contact(fields, deadline=self.deadline)

    def _say(self, text):
        self._emit('notice', text=text)

    def _host_run(self):
        try:
            self.host.run()
        except BaseException as error:
            self._host_error = error

    def open(self):
        from hfmodem.bbs.store import OwnershipError
        from hfmodem.contact.slots import SlotWatch
        from hfmodem.core.band import AMATEUR_HF_BANDS
        from hfmodem.core.wav import CaptureRecorder, resume_stores
        from hfmodem.contact import air
        from .bursts import Bursts, BurstMeter
        from .chat_capture import ChatCapture, CaptureStartupCleanup
        from .contactlog import ContactLog

        try:
            self.fence.check()
            link = self.station.lanes.get('vara')
            if link is None or self.station.arbiter is None or self.station.rig is None:
                raise Refused('chat-unavailable', 'owned station VARA lane required')
            self.runtime = link.runtime
            self.runtime.attachments.reserve(self)
            self._reserved = True
            config = self.station.cfg
            if self.station.bbs.path:
                try:
                    self.station.bbs.config()
                except (OSError, ValueError, TypeError, KeyError) as error:
                    raise Refused('bbs-config', str(error)) from error
                try:
                    self.bbs = self.station.bbs.borrow()
                except OwnershipError as error:
                    raise Refused('bbs-owned', str(error)) from error
            root = Path(os.environ.get('HFMODEM_DATA_DIR', 'operator-data'))
            directory, vmail = self._places(root)
            directory.mkdir(parents=True, exist_ok=False)
            self.chat.session = self.station.sessions.start(
                kind='chat', lane='vara', attended=True, holds_rig=True,
                directory=directory, client=self.fence.identity[0],
                recording_origin_index=int(self.station.audio.samples))
            self._authority = self.chat.session.authority
            self._stream = self._held.enter_context((directory / 'events.jsonl').open('w'))
            dial = self.station.rig.dial()
            band = next((m for lo, hi, m in AMATEUR_HF_BANDS if lo * 1e6 <= dial <= hi * 1e6), None)
            if band not in CALLING_HZ:
                raise Refused('chat-band', 'this band has no narrow CHAT calling frequency')
            slots = SlotWatch(dial, CALLING_HZ[band], mycall=config.station.mycall,
                              passband=config.rig.filter_hz)
            slots.engaged = lambda: self.station.arbiter.contact is not None
            bursts = self.station.bursts = self.station.arbiter.bursts = Bursts(self.station.audio)
            self._held.callback(setattr, self.station, 'bursts', None)
            self._held.callback(setattr, self.station.arbiter, 'bursts', None)
            recorder = None
            resume_stores(directory.parent.parent, '*/*/receive.json')
            try:
                recorder = CaptureRecorder(directory / 'receive.wav', rate=48000, source='station chat',
                                           store_behind=True)
                self.capture = ChatCapture(self.station.audio, recorder, slots,
                    keyed=lambda: self.line_state() is not False, contact_log=ContactLog(directory),
                    meter=BurstMeter(bursts))
            except BaseException:
                # Ownership has not transferred to ChatCapture yet. Retain the
                # partial consumers and their bounded cleanup worker just as
                # for a fully constructed capture; never compress on this owner.
                self.capture = CaptureStartupCleanup(slots, recorder)
                raise
            evidence = self._held.enter_context(self.runtime.owner.subscribe_payload_evidence())
            self.lost_audio = LostAudio(self.station)
            self._held.callback(self.station.diagnostics.subscribe(self._authority, self._diagnostic))
            command, host_command = socket.socketpair()
            data, host_data = socket.socketpair()
            for stream in (command, host_command, data, host_data):
                stream.settimeout(1)
                self._held.callback(stream.close)
            modem = self.runtime.modem_factory(authority=self._authority, fence=self.allowed)
            self.host = PrivateSession(host_command, host_data, modem, kiss=self.sink, fence=self.fence)
            self.worker = threading.Thread(target=self._host_run, name='station-chat-adapter')
            self.worker.start()
            self.client = Client(command, data, ready=self._ready, beacon_submit=self.host.beacon_submit,
                                 broadcast_submit=self.host.broadcast_submit)
            self.client.initialize(config.station.mycall, cfg=config, dial=dial, warn=self._say)
            self.client.enable_writer()
            self.client.data_writer.before_write = self.fence.check
            flow = Flow(self.client, self.tune, band=band,
                        profile={'NAME': config.station.name, 'QTH': config.station.qth, 'LOC': config.station.grid})
            flow.dial = dial
            self.session = Session(self.client, flow, say=self._say, emit=self._emit,
                arm=self.arm, line_state=self.line_state, mailbox=ChatRows(vmail, data=root, station=self.station.station_file),
                slots=slots, band_tuner=self.tune, identify=self.identify,
                idcall=config.station.idcall or config.station.mycall,
                id_interval_s=config.station.id_interval_s, id_reminder=config.station.id_reminder,
                power=self.power if self.station.rig.cat is not None else None,
                power_clamp_w=config.rig.power_clamp_w,
                bbs_core=self.bbs.core if self.bbs else None,
                bbs_catalog=self.bbs.catalog if self.bbs else None,
                bbs_reload=self.bbs.reload if self.bbs else None)
            self.session.id_enabled = config.station.id_mode != 'none'
            self.session.key_left = lambda: getattr(self.station.rig, 'key_left_s', None)
            self._held.callback(self.session.parking.store.close)
            air.follow(self.session, bursts, 'vara').vara(lambda: self.runtime.transport)
            if self.station.arbiter.identity is not None:
                # The station counts every VARA burst as unidentified; the session knows
                # which named us, and the station's PTC keys nothing while an ID is owed.
                self.session.beacon_identity = self.station.arbiter.identity
                self.session.station_identified = self.station.arbiter.identity.note_sent
            from hfmodem.contact.chat_session import received_retune_adapter
            flow.received_retune_steps = received_retune_adapter(
                self.runtime.owner, self.client, lambda hz: self._tune_boundary(hz, received=True),
                lambda: self.line_state() is False, completed=flow.received_tuned,
                quitting=lambda: self._cleaning or not self.fence())
            self.session.link.bind_owner(self.session,
                execute=self.runtime.retune, tuner=self._tune_boundary, read_dial=self.station.rig.dial,
                close_host=self._retire_owner, host_retired=lambda: self._closed,
                modem_retired=lambda: self.host._modem._retired_attachment, valid=self.fence)
            adapter = self._adapter(evidence)
            self._hold_power()
            self.session.monitor()
            self._initializing = False
            self.station.sessions.running(self.chat.session.id)
            return adapter
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup:
                raise error from cleanup
            raise

    def _places(self, root):
        """This attachment's record directory and the mailbox it shares."""
        return root / 'chat' / self.chat.service.incarnation / str(self.chat.generation), root / 'vmail'

    def _adapter(self, evidence):
        return AttachedSession(self, delivery_evidence=evidence, delivery_boundary=self.host.delivery_boundary)

    def power(self, watts=None):
        from hfmodem.core.rig import RigError
        from .power import read
        self.fence.check()
        rig, config = self.station.rig, self.station.cfg
        if rig.cat is None:
            return None
        deadline = rig.cat.clock() + 48000
        with rig.operations.lease(), rig.hold(deadline) as held:
            self.fence.check()
            if not held:
                raise HostError('station CAT lease refused')
            if watts is not None:
                if self.line_state() is not False or self.client.ptt:
                    raise HostError('power change requires a verified low line')
                from hfmodem.core.config import clamp_power
                watts = clamp_power(watts, config.rig.power_clamp_w, '/power')[0]
                try:
                    rig.cat.set_power(watts)
                except RigError as error:
                    raise OSError(str(error)) from error
            self.fence.check()
            return read(rig, config)

    def _hold_power(self):
        clamp = self.station.cfg.rig.power_clamp_w
        if clamp is None or self.station.rig.cat is None:
            return
        found = self.power()
        if found is None:
            self._say(f'warning: RFPOWER did not read, so the {clamp:g} W station clamp is unchecked')
        elif found > clamp + .5:
            self._say(f'RFPOWER reads {found:g} W, above the {clamp:g} W station clamp; lowering it to {clamp:g} W')
            self.session._apply_power(clamp, clamp)

    def tune(self, hz):
        self.fence.check()
        timeout = min(10., max(0., (self.deadline or time.monotonic() + 10.) - time.monotonic()))
        return self.runtime.retune(lambda: self._tune_boundary(hz), valid=self.fence, timeout=timeout)

    def _tune_boundary(self, hz, *, received=False):
        from hfmodem.core.rig import RigError
        from .tuning import tune
        self.fence.check()
        arbiter = self.station.arbiter
        deadline = min(self.deadline or float('inf'), time.monotonic() + 10.)
        token = self.runtime.transport.contact.token
        hold = (arbiter.try_contact_hold('vara', token, authority=self._authority,
                fence=self.host._modem.control_fence, paused=lambda: received or self.runtime.paused)
                if token is not None else arbiter.try_hold(protocol='vara'))
        with hold as acquired:
            if not acquired or self.line_state() is not False:
                raise HostError('station retune admission refused')
            self.fence.check()
            if time.monotonic() >= deadline:
                raise HostError('station retune deadline expired')
            bandwidth = self.client.bandwidth if self.client is not None else 500
            try:
                return tune(self.station, hz, deadline=deadline, check=self.fence.check, say=self._say,
                            bandwidth=bandwidth, lane=getattr(self.station, 'lanes', {}).get('vara'),
                            retuned=self.runtime.transport.retuned, error=HostError)
            except RigError as error:
                raise HostError(f'the rig did not confirm {hz / 1000:.1f} kHz: {error}') from error

    def identify(self, bandwidth, after_peer):
        from .arbiter import ERRAND, IDENT_WAIT_S, RequestState, TxRequest
        from hfmodem.core import cwid
        from hfmodem.core.regulatory import centred
        arbiter = self.station.arbiter
        identity = arbiter.identity
        if identity is None:
            raise HostError('station identification is not configured')
        cancel, state = threading.Event(), RequestState()
        errors = []
        completed = threading.Event()
        def work():
            try:
                start = time.monotonic()
                def listening():
                    if arbiter.contact is not None:
                        return True
                    hold = identity.hold
                    if hold is not None:
                        return self.station.audio.samples < hold.place()[0]
                    return after_peer and (time.monotonic() - start < .5 or
                        self.runtime.transport.receiving and time.monotonic() - start < IDENT_WAIT_S)
                while listening():
                    self.fence.check()
                    if cancel.wait(.05):
                        return
                self.fence.check()
                if cancel.is_set():
                    return
                request = TxRequest(ERRAND, -1, protocol='ident', audio=identity.burst(),
                    emission=centred(self.station.rig.dial(), cwid.BANDWIDTH_HZ,
                        centre_hz=identity.tone_hz, power_w=self.station.cfg.declared_power_w),
                    authority=self._authority, control_fence=self.host._modem.control_fence,
                    state=state, settle_s=self.station.cfg.rig.ptt.settle_s)
                result = arbiter.submit_result(request)
                if result.outcome != 'sent' or result.end is None or result.end <= 0:
                    raise HostError('station identification has no completion evidence: '
                                    f'{result.outcome}: {result.reason}')
                # TxArbiter records note_sent only after positive completion.
                completed.set()
            except BaseException as error:
                errors.append(error)
        worker = threading.Thread(target=work, name='station-chat-ident')
        worker.start()
        timeout = 20.
        if getattr(identity.hold, 'peer_closed', False):
            timeout += self.station.rig.max_key_s
        end = min(self.deadline or float('inf'), time.monotonic() + timeout)
        try:
            while worker.is_alive() and time.monotonic() < end:
                self.fence.check()
                yield .05
        finally:
            cancel.set()
            state.cancel()
            if worker.is_alive():
                self.station.arbiter.stop(self.chat.session.id)
            now = time.monotonic()
            if not join(worker, min(now + 3, self.deadline or now + 3)):
                raise HostError('chat identification worker did not retire')
            if errors:
                raise HostError(f'chat identification failed: {errors[0]}') from errors[0]
            if not completed.is_set():
                raise HostError('chat identification did not complete')
        # Session._identify_steps credits the ID, and so ends a close, only on this receipt.
        return Identification(self.line_state() is False, self.client.transmission_count)

    def _retire_owner(self, deadline):
        self.deadline = deadline
        self._quit_called = True
        self.close()

    def close(self, *, unwinding=None):
        if self._closed:
            return
        self._cleaning = True
        self.deadline = self.deadline or time.monotonic() + 30
        failures = []
        def close(callback):
            try:
                callback()
            except BaseException as error:
                failures.append(error)
        if self.session is not None and not getattr(self, '_quit_called', False):
            # open() can fail after creating Session and then be cleaned again
            # by Controller's factory-failure path. Quit changes backend state
            # and must never be replayed by that retry.
            self._quit_called = True
            try:
                self.session.quit(unwinding=unwinding)
            except BaseException as error:
                self._quit_error = error
        self._armed = False
        if getattr(self, '_quit_error', None) is not None:
            failures.append(self._quit_error)
        if self.client is not None:
            close(lambda: self.client.close(deadline=self.deadline))
            writer = getattr(self.client, 'data_writer', None)
            if writer is not None:
                # DataWriter.close's short compatibility wait is not proof of
                # retirement. Closing Client's sockets should wake a blocked
                # write; retain admission until its actual worker has exited.
                def retire_writer():
                    if not join(writer._thread, self.deadline):
                        raise RuntimeError('chat data writer did not retire')
                close(retire_writer)
        if self.host is not None:
            self.host.submitter_live = False
            close(lambda: self.host.close(deadline=self.deadline))
        if self.worker is not None:
            if not join(self.worker, self.deadline):
                failures.append(RuntimeError('chat host worker did not retire'))
            else:
                close(lambda: self.host.ensure_retired(deadline=self.deadline))
                while not self.host._modem._retired_attachment and time.monotonic() < self.deadline:
                    time.sleep(.01)
                if not self.host._modem._retired_attachment:
                    failures.append(RuntimeError('runtime did not acknowledge modem retirement'))
        close(self.sink.close)
        if self.capture is not None:
            close(lambda: self.capture.close(deadline=self.deadline))
        if self.bbs is not None:
            close(lambda: self.station.bbs.release(deadline=self.deadline))
        if not getattr(self, '_held_closed', False):
            self._held_closed = True
            try:
                self._held.close()
            except BaseException as error:
                self._held_error = error
        if getattr(self, '_held_error', None) is not None:
            failures.append(self._held_error)
        # A refusal before reserving an attachment never owned a transmitter.
        # In particular, a station with no rig must be able to refuse startup
        # without turning that expected refusal into incomplete cleanup.
        if self._reserved or self.chat.session is not None or self.host is not None:
            try:
                if self.line_state() is not False:
                    failures.append(RuntimeError('chat teardown lacks low-line proof'))
            except BaseException as error:
                failures.append(error)
        if failures:
            raise RuntimeError('; '.join(map(str, failures))) from failures[0]
        self._closed = True

    def release(self):
        if not self._closed:
            raise RuntimeError('chat resources have not retired')
        if self.chat.session is not None and not getattr(self, '_authority_revoked', False):
            self.station.arbiter.stop(self.chat.session.id)
            self._authority_revoked = True
        if self.chat.session is not None and not getattr(self, '_session_ended', False):
            self.station.sessions.end(self.chat.session.id, outcome='stopped', verdict={'line': 'low'})
            self._session_ended = True
        if self._reserved:
            self.runtime.attachments.release(self)
            self._reserved = False


class AttachedSession(SessionAdapter):
    def __init__(self, attachment, **kwargs):
        self.attachment = attachment
        super().__init__(attachment.session, **kwargs)

    def _client_semantic(self, kind, **details):
        if kind in ('command_submitting', 'write_submitting', 'operation_started'):
            command = details.get('command')
            if not (self.attachment._cleaning and command in ('LISTEN OFF', 'ABORT', 'DISCONNECT')):
                self.attachment.fence.check()
        super()._client_semantic(kind, **details)

    def _semantic(self, kind, **details):
        if kind == 'operation_resuming' and not self.attachment._cleaning:
            self.attachment.fence.check()
        super()._semantic(kind, **details)

    def execute(self, request):
        if s.effect(request.action) is not s.Effect.R:
            self.attachment.fence.check()
        return super().execute(request)

    def poll(self, timeout_s):
        self.attachment.fence.check()
        return super().poll(timeout_s)

    def project(self):
        result = super().project()
        a = self.attachment
        client, control, generation = a.fence.identity
        return replace(result, ownership=s.Ownership('station', client, control, generation,
                       a.fence.expires_utc, 'ready' if a.fence() else 'revoked', a.fence() and not a._cleaning))

    def quit(self, *, unwinding=None):
        if not self._quit:
            self._quit = True
            try:
                self.attachment.close(unwinding=unwinding)
                self._finish_exit()
            finally:
                self._observe_line()
                self._flush()


class OwnFence:
    """The authority of the process that owns its Station outright: no control lease, live until revoked."""
    expires_utc = None

    def __init__(self, client):
        self.identity = (client, None, 0)
        self._live = True

    def __call__(self):
        return self._live

    def revoke(self):
        self._live = False

    def check(self):
        if not self._live:
            raise Refused('authority-stale', f'{self.identity[0]} has left the station')


class ConsoleAttachment(Attachment):
    """VARA on the Station's own runtime for the console that owns that Station.

    No station service, control lease or controller: the console drives the VARA chat
    Session itself, sees what it says and emits, and keeps its records in
    `directory` and its mail in `vmail`.
    """

    def __init__(self, station, directory, vmail, *, say, emit, client='console', answer=True):
        super().__init__(SimpleNamespace(station=station, fence=OwnFence(client), session=None))
        self.directory, self.vmail = Path(directory), Path(vmail)
        self.console_say, self.console_emit = say, emit
        self.answer = answer

    def _places(self, root):
        return self.directory, self.vmail

    def _adapter(self, evidence):
        self.session.log = getattr(self.console_say, 'log_only', self.console_say)
        self.session.auto = self.answer
        return None

    def line_state(self):
        if self.station.rig is None:
            # Torn down: the station observes again only once it released its keying line.
            return False if self.station.state == 'observing' else None
        return super().line_state()

    def _say(self, text):
        super()._say(text)
        self.console_say(text)

    def _emit(self, kind, /, **fields):
        super()._emit(kind, **fields)
        self.console_emit(kind, **fields)


@contextmanager
def console_vara(station, directory, vmail, *, say, emit, client='console', answer=True):
    """The VARA chat Session on an owned Station's VARA lane, retired with proof of a low line on exit."""
    attachment = ConsoleAttachment(station, directory, vmail, say=say, emit=emit, client=client, answer=answer)
    try:
        attachment.open()
        yield attachment.session
    finally:
        try:
            attachment.close()
        except BaseException:
            station.stop_transmit()
            raise
        finally:
            attachment.fence.revoke()
        attachment.release()
