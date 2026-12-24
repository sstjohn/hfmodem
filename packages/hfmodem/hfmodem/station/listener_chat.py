# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager, ExitStack
from dataclasses import replace
import queue
import re
import threading
import time
from types import SimpleNamespace

from hfhost.waits import join
from hfmodem.contact import pchat
from hfmodem.contact.chat_roam import Stack
from hfmodem.contact.vchat import (Client, Flow, HostError, Identification, Operator, Session, State,
                                  RETUNE_WAIT_S, Unlent, Unsupported, base_call, callsign, status_letter)
from hfmodem.contact.wire_profile import ArdopWireProfile
from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rig import RigBusy, RigError
from hfmodem.kestrel.host.server import SessionState
from hfmodem.kestrel.tx.ui import packetize
from hfmodem.kestrel.ui import UIFrame
from .arbiter import Refused
from .listener import Answer, Burst, Host, HostSend, Listener, MODES


NAMES = {'vara': 'VARA', 'pactor': 'PACTOR', 'ardop': 'ARDOP'}
#: ARDOP chat's FEC form, for its beacon, CQ and broadcast.
FEC_MODE = '4FSK.500.100'
#: An owed CW ID waits this long for a clear channel, then keys.
IDENT_WAIT_S = 8.


def fec_room(mycall):
    """Bytes of broadcast text that one FEC frame carries from MYCALL in its type-3 envelope."""
    from hfmodem.besra.frame.frame import FRAMES
    frame = next(fd for fd in FRAMES.values() if fd.name == FEC_MODE + '.E')
    return (frame.net_payload - len(pchat.envelope(3, mycall, 'ALL'))) // 4 * 3


def chat_record(data):
    match = re.match(rb'\s*([0-9]{1,9}) (.*)', data, re.S)
    if match is None:
        return False
    size = int(match[1])
    if not 0 < size <= 1_000_000 or len(match[2]) < size:
        return False
    record = match[2][:size]
    return record.endswith(b'~#') or re.search(rb'<[A-Z][A-Z0-9]*(?:[:+-][^<>]*)?>', record) is not None


def plan(channel, mode):
    return replace(channel, protocol=mode, profile=channel.profile_for(mode),
                   slots=channel.slot_dials if mode == 'vara' else ())


def linked_retune_adapter(session, tuner):
    def retune(target, generation):
        end = session.client.clock() + RETUNE_WAIT_S
        while True:
            while session.client.ptt or session.client.pending or session.line_state() is not False:
                if session.client.clock() >= end:
                    raise TimeoutError('Connected retune waited for unkey')
                yield .1
            if session.client.link_generation != generation or not session.client.connected:
                raise HostError('Link changed before connected retune')
            try:
                return tuner(target, generation)
            except (Refused, Unlent):
                # WHY: a live ARQ link keys every cycle; the hold waits for a gap between keyings.
                if session.client.clock() >= end:
                    raise
                yield .1
    return retune


@contextmanager
def linked_hold(arbiter, mode, token, *, authority, fence, unkeyed):
    with arbiter.try_contact_hold(mode, token, authority=authority, fence=fence,
                                 paused=unkeyed) as held:
        yield held


class _Sink:
    def __init__(self, write):
        self.sendall = write

    def shutdown(self, how):
        pass

    def close(self):
        pass


class ChatClient(Client):
    def initialize(self, mycall, bandwidth=500):
        self.mycall, self.bandwidth = callsign(mycall), bandwidth

    def listen(self):
        self.listening = True

    def set_bandwidth(self, bandwidth):
        if self.bridge.mode == 'pactor':
            return super().set_bandwidth(bandwidth)
        if bandwidth != self.bandwidth:
            self.bridge.listener.warn(f'{self.bridge.mode}: bandwidth set to {bandwidth} Hz')
            self.bridge.host.command(f'BW{bandwidth}' if self.bridge.mode == 'vara'
                                     else f'ARQBW {bandwidth}MAX')
            self.bandwidth = bandwidth

    def check_broadcast(self, text):
        # Our own ARDOP receivers read each FEC frame alone, as they read a beacon.
        if self.bridge.mode == 'ardop' and len(text.encode()) > (room := fec_room(self.mycall)):
            raise ValueError(f'an ARDOP broadcast is one FEC frame: at most {room} bytes of text')

    def cq_steps(self, command, *, timeout=20, retry=True):
        if not self.bridge.explicit:
            yield from super().cq_steps(command, timeout=timeout, retry=retry)
            return
        command = command.replace('CQFRAME ', 'CQFRAMEFORCE ', 1)
        sequence = yield from self._keyed_steps(lambda: self.request(command),
            'CQFRAMEFORCE', 'CQ', timeout=timeout, retry=False, force=True)
        self._identified_frame(command.split()[1], 'CQ frame', sequence)


class Bridge:
    def __init__(self, mode, mycall):
        self.mode, self.mycall = mode, mycall
        self.listener = self.session = self.native = None
        self.outgoing = False
        #: The packets an FEC job reports once keyed: a broadcast's, so its wait completes; None with no job.
        self.fec = None
        self.link = None
        self.events = queue.Queue(512)
        self.command = pchat._Port(self.commands)
        self.data = pchat._Port(self.write)
        self.client = None
        self._shown = 0
        self.capture = None

    @property
    def explicit(self):
        return self.session is not None and self.session.operator_send

    def emit(self, kind, payload):
        self.events.put_nowait((kind, payload))

    def line(self, text):
        self.command.incoming.extend((text + '\r').encode('ascii', errors='replace'))

    def factory(self, *args, **kwargs):
        self.client = ChatClient(self.command, self.data, ready=self.ready, clock=time.time,
                                 beacon_submit=self.beacon, broadcast_submit=self.broadcast)
        self.client.bridge = self
        self.client.reports_snr = self.mode == 'vara'
        return self.client

    def connected(self, link):
        self.link = link
        self.line(f'CONNECTED {link.caller} {link.called} {link.bandwidth or 500}')

    def retuned(self):
        if self.link is not None or self.outgoing:
            return
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        self.command.incoming.clear()
        self.data.incoming.clear()
        if self.mode == 'pactor' and self.native is not None:
            self.native.command.incoming.clear()
            self.native.data.incoming.clear()

    def write(self, data):
        if self.link is not None:
            return self.link.write(data)
        if self.outgoing:
            return (self.host.reply or self.host.write)(data)
        # A writer thread may finish after its link has ended; its text goes nowhere.

    def admit(self, kind, submit):
        listener, session = self.listener, self.session
        channel = listener.channel
        dial = session.flow.dial
        slot = next((n for n, hz in channel.slot_dials if hz == dial),
                    0 if dial == (channel.calling_hz or channel.dial_hz) else f'hz:{dial}')
        if self.mode == 'ardop':
            form = FEC_MODE if kind != 'call' else 'ardop-' + str(session.client.bandwidth)
        elif self.mode == 'pactor':
            level = (session.call_options[0] or listener.caps.get('pactor') or 3) if kind == 'call' else 1
            form = 'p4-wide' if level == 4 else 'p3-wide' if level > 1 else 'p1-unproto-100'
        else:
            width = session.client.bandwidth
            form = f'vara-500-{"beacon" if kind == "beacon" else "cq"}' if width == 500 else f'vara-{width}'
        # A broadcast has waited out its own clear spell, or the operator forced it.
        override = self.explicit or kind == 'broadcast'
        result = listener.send(form, channel, slot, HostSend(submit), override=override)
        if result.warnings and not override:
            raise Unsupported('automatic beacon skipped after listener warnings')

    def beacon(self, text):
        self.admit('beacon', lambda: self._beacon(text))

    def broadcast(self, command, payload):
        if self.mode == 'vara':
            self.native.broadcast_submit(command, payload)
            return
        frame = UIFrame.from_ax25(payload, command=command)
        if self.mode == 'pactor':
            self.admit('broadcast', lambda: self.native.broadcast(frame))
        else:
            self.admit('broadcast', lambda: self._fec(pchat.broadcast_payload(frame), len(packetize(frame)[1])))

    def _beacon(self, text):
        if self.mode == 'vara':
            self.native._modem.send_beacon(text, force=self.explicit)
        elif self.mode == 'pactor':
            self.native.beacon(text)
        else:
            self._fec(pchat.beacon_payload(text), identify=False)

    def _fec(self, payload, packets=0, *, identify=True):
        self.fec = packets
        self.line('PENDING')
        self.listener.placing(self.mode, self.mycall)
        for command in ('FECMODE ' + FEC_MODE, 'FECREPEATS 0', f'FECID {str(identify).upper()}'):
            self.host.command(command)
        self.host.write(payload)
        self.host.command('FECSEND TRUE')

    def commands(self, data):
        for text in data.decode('ascii').split('\r'):
            if not text:
                continue
            words = text.split()
            verb = words[0]
            if verb == 'LISTEN':
                # The listener reads the operator's auto-answer itself: a session stops
                # listening for reasons of its own, which must not deafen the others.
                if self.listener is not None:
                    self.listener.refresh()
                self.line('OK')
            elif verb.startswith('CQFRAME'):
                self.admit('cq', lambda text=text: self._command(text))
            elif verb == 'BEACONFORCE':
                self.beacon(words[1])
                self.line('OK')
            elif verb == 'CONNECT':
                self.admit('call', lambda text=text: self._command(text))
            else:
                self._command(text)

    def _command(self, text):
        words = text.split()
        if words[0] == 'CONNECT':
            self.outgoing = True
            self.listener.placing(self.mode, self.mycall)
        if self.mode != 'ardop':
            if self.mode == 'pactor':
                self.native._commands((text + '\r').encode('ascii'))
            else:
                self.host.command(text)
            return
        verb = words[0]
        if verb.startswith('CQFRAME'):
            aux = '0' + status_letter(self.session.flow.services) if self.session is not None else '0A'
            self._fec(pchat.cq_payload(words[1], aux), identify=False)
        elif verb == 'CONNECT':
            self.host.command('ARQCALL ' + words[2] + ' 5')
        elif verb in ('DISCONNECT', 'ABORT'):
            self.host.command(verb)
        elif verb == 'CLEANTXBUFFER':
            self.host.command('PURGEBUFFER')
            self.line('CLEANTXBUFFER OK')
            return
        elif verb == 'VERSION':
            # The client's fence ahead of an ABORT, answered here in order with it.
            self.line('VERSION ARDOP')
            return
        else:
            raise HostError(f'unsupported ARDOP chat command {verb}')
        self.line('OK')

    def receive(self):
        if self.mode == 'pactor':
            self.native.pump()
            lines = bytes(self.native.command.incoming).decode('ascii').split('\r')
            self.native.command.incoming.clear()
            for line in filter(None, lines):
                self.emit('line', line)
            if self.native.data.incoming:
                self.emit('data', bytes(self.native.data.incoming))
                self.native.data.incoming.clear()
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'data':
                if self.outgoing:
                    self.data.incoming.extend(payload)
                else:
                    yield kind, payload
            elif kind == 'fault' and payload == 'BURST DIGEST MISMATCH':
                self.session.say(f'{NAMES[self.mode]}: the two ends disagree about the bytes '
                                 'this contact carried (BURST DIGEST MISMATCH)')
            elif kind == 'fault':
                raise HostError('FAULT ' + payload)
            elif kind != 'line':
                yield kind, payload
            elif payload.startswith('CONNECTED '):
                words = payload.split()
                if self.mode == 'ardop':
                    payload = f'CONNECTED {words[1]} {self.mycall} {words[2]}'
                if self.outgoing:
                    if self.mode == 'ardop':
                        payload = f'CONNECTED {self.mycall} {words[1]} {words[2]}'
                    self.line(payload)
                else:
                    yield 'line', (payload if self.mode != 'ardop'
                                   else 'CONNECTED ' + ' '.join(words[1:]))
            else:
                if payload == 'DISCONNECTED':
                    self.outgoing, self.link = False, None
                if self.mode == 'ardop':
                    if self.fec is not None and payload in ('PENDING', 'CANCELPENDING'):
                        continue           # an incoming call, not the frame we are sending
                    if payload.split() == ['NEWSTATE', 'DISC'] and self.fec is not None:
                        # Reported as the VARA host reports a keyed KISS job.
                        for _ in range(self.fec):
                            self.line('BITRATE (1) 100 bps TX')
                        self.fec = None
                        self.line('CANCELPENDING')
                    if payload.startswith(('TARGET ', 'NEWSTATE ', 'FEC', 'ARQBW ', 'MYCALL ', 'GRIDSQUARE ')):
                        yield 'line', payload
                        continue
                    if payload.startswith('FAULT '):
                        self._refused(payload[len('FAULT '):])
                        continue
                    if payload in ('PTT TRUE', 'PTT FALSE'):
                        payload = 'PTT ' + ('ON' if payload.endswith('TRUE') else 'OFF')
                    if payload in ('BUSY TRUE', 'BUSY FALSE'):
                        payload = 'BUSY ' + ('ON' if payload.endswith('TRUE') else 'OFF')
                if not payload.startswith('CQFRAME '):
                    yield 'line', payload
                self.line(payload)

    def _refused(self, reason):
        """A command or transmission the modem declined, its stack still running."""
        self.session.say(f'{NAMES[self.mode]}: {reason}')
        self.line('WRONG')
        if self.fec is not None:
            self.fec = None
            self.line('CANCELPENDING')
        if self.outgoing and self.link is None:
            self.outgoing = False
            self.line('DISCONNECTED')

    def ready(self, streams, timeout):
        if self.capture is not None:
            self.capture.drain()
            if note := self.capture.overflow_notice():
                self.session.say(note)
        self.listener.poll()
        if self.link is not None:
            self.data.incoming.extend(self.link.read())
        if self.session is not None and self.mode == 'ardop':
            for entry in self.listener.heard[self._shown:]:
                if entry.observation is not None and entry.observation.protocol == 'ardop':
                    self.session.say(self.session.listing(entry))
                    self.session.emit('heard', call=entry.call, n=entry.n, band_m=entry.band,
                        dial_hz=entry.observation.dial_hz, channel=entry.observation.channel,
                        beacon=entry.beacon, grid=entry.grid, status=entry.status,
                        frame_kind=entry.observation.frame_kind, validation=entry.observation.validation,
                        bandwidth_hz=entry.bw, received_unix=int(time.time()))
            self._shown = len(self.listener.heard)
        waiting = [stream for stream in streams if stream.incoming]
        if not waiting and timeout:
            time.sleep(min(timeout, .05))
        return waiting


def retire_client(client, *, deadline):
    client.close(deadline=deadline)
    writer = client.data_writer
    if writer is not None and not join(writer._thread, deadline):
        raise RuntimeError('chat data writer did not retire')


@contextmanager
def open_chat(station, channel, *, mycall, profile, mailbox, say, emit, monitor, beacon_min, directory,
              bandwidth=None, bbs_service=None, reporter=None, services=None, answer=True):
    """Chat stacks on one Listener, and the runtimes that start and retire each
    protocol's stack again; a protocol that does not start is reported and the others carry on.
    With `answer` False no call to `mycall` is answered until `/auto on`."""
    from hfhost.ptc import FAIL, PtcClient
    from hfmodem.bbs.frontends.ptc import PtyStream
    from hfmodem.besra.host.server import HostServer
    from . import hosts
    from .chat import OwnFence, PrivateSession, ReceiveSink
    from .chat_capture import ChatCapture, CaptureStartupCleanup
    from .contactlog import ContactLog
    from hfmodem.contact.slots import SlotWatch
    from hfmodem.core.wav import CaptureRecorder

    board = (dict(bbs_core=bbs_service.core, bbs_catalog=bbs_service.catalog, bbs_reload=bbs_service.reload)
             if bbs_service is not None else {})
    with ExitStack() as held:
        record = station.sessions.start(kind='chat', lane='vara', attended=True, holds_rig=True,
            directory=directory, client='listener', recording_origin_index=int(station.audio.samples))
        fence = OwnFence('listener')
        held.callback(station.sessions.end, record.id, outcome='stopped')
        held.callback(station.arbiter.stop, record.id)
        held.callback(fence.revoke)
        runtime = station.lanes['vara'].runtime
        directory.mkdir(parents=True, exist_ok=True)
        sink = ReceiveSink()
        sink_lock = threading.RLock()
        held.callback(sink.close)
        #: Each running protocol's bridge, its own runtime resources, and its stack.
        bridges, owned, live = {}, {}, {}

        def close_owned():
            with ExitStack() as closing:
                for own in owned.values():
                    closing.enter_context(own)
        held.callback(close_owned)
        recordings = 0
        attached = (None, 0)
        listener = link = modem = None
        #: Shared by every session, a restarted one included.
        operator = Operator(auto=answer)

        def start_vara(vara, own):
            nonlocal modem, recordings
            here = listener.channel if listener is not None else channel
            dial = here.calling_hz or here.dial_hz
            # The capture owns its watch and closes it, so each VARA start has its own.
            slots = SlotWatch(dial, dial, mycall=mycall, passband=station.cfg.rig.filter_hz)
            recorder = None
            recordings += 1
            try:
                # A restarted VARA records beside the earlier capture, never over it.
                name = 'receive.wav' if recordings == 1 else f'receive-{recordings}.wav'
                recorder = CaptureRecorder(directory / name, rate=48000, source='listener chat')
                vara.capture = ChatCapture(station.audio, recorder, slots,
                    keyed=lambda: station.rig.keyed, contact_log=ContactLog(directory))
            except BaseException:
                own.callback(CaptureStartupCleanup(slots, recorder).close)
                raise
            own.callback(vara.capture.close)
            modem = runtime.modem_factory(authority=record.authority, fence=fence)
            vara.native = PrivateSession(_Sink(lambda data: vara.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: vara.emit('data', bytes(data))), modem, kiss=sink, fence=fence)
            own.callback(vara.native.close)
            modem.start(vara.native)

            def retuned():
                runtime.transport.retuned()
                vara.retuned()
                with sink_lock:
                    while not sink._queue.empty():
                        sink._queue.get_nowait()
            vara.host = Host(vara.native._dispatch, vara.receive,
                retune=lambda work: runtime.retune(work, fence), retuned=retuned,
                write=modem.transmit, reply=modem.reply, clear=modem.clean_tx_buffer,
                engaged=lambda host=vara.native, modem=modem: modem.incoming_pending or host.state not in (
                    SessionState.DISCONNECTED, SessionState.LISTENING))

        def start_ardop(ardop, own):
            if station.lanes['ardop'].modem.stopped:
                station.lanes['ardop'].restart()
            ardop.native = HostServer(station.lanes['ardop'].modem, quiet=True)
            ardop.native._send_cmd = lambda text: ardop.emit('line', text)
            # A fault of the modem's own ends its stack; a FAULT line only answers a command.
            ardop.native.modem_fault = lambda text: ardop.emit('fault', text)
            ardop.native._send_data = lambda kind, data: ardop.emit(
                'fec' if kind == 'FEC' else 'data' if kind == 'ARQ' else 'id', bytes(data))
            ardop.native.modem.start(ardop.native, authority=record.authority, fence=fence)
            own.callback(ardop.native.modem.stop)
            ardop.host = Host(ardop.native._dispatch, ardop.receive, retuned=ardop.retuned,
                              write=ardop.native.modem.transmit, reply=ardop.native.modem.reply,
                              clear=ardop.native.modem.purge_buffer,
                              engaged=lambda modem=ardop.native.modem: modem.active)

        def start_pactor(ptc, own):
            nonlocal link, attached
            owner = station.lanes['pactor'].runtime
            if owner.failure is not None:
                hosts.restart(station, 'pactor')
            elif attached[0] is owner:
                # The endpoint our last link held retires before a fresh one serves this link.
                end = time.monotonic() + 5
                while owner.served <= attached[1] and owner.failure is None:
                    if time.monotonic() >= end:
                        raise HostError('the PTC served no fresh endpoint')
                    time.sleep(.05)
            served = station.hosts['pactor']
            endpoint, = served.endpoints
            link = pchat.PtcLink(PtcClient(PtyStream(endpoint), channel=31), base_call(mycall),
                                 robust_calls=served.server.runtime.robust_calls,
                                 max_level=served.server.runtime.max_level)
            link.unproto_max_s = lambda: getattr(getattr(served.server.runtime, 'tx', None), 'unproto_max_s', None)
            link.heard_baud = lambda: getattr(served.server.runtime.host, 'heard_baud', None)
            own.callback(link.client.close)
            link.open(idle=True)
            link.answer(operator.auto)
            own.callback(link.hang_up)
            owner = station.lanes['pactor'].runtime
            attached = (owner, owner.served)
            ptc_link = link

            def ptc_command(command):
                name, _, value = command.partition(' ')
                if name in ('D', 'DISCONNECT'):
                    return ptc_link.disconnect()
                answer = ptc_link._ask(f'#{name} {value}')
                if answer.code == FAIL:
                    raise HostError(answer.text)
                if name == 'MYLEVEL':
                    ptc_link.mylevel = int(value)
            ptc.host = Host(ptc_command, ptc.receive, retuned=ptc.retuned, write=ptc_link.write,
                            drained=lambda: ptc_link.queued == 0, clear=ptc_link.clear,
                            engaged=lambda: not ptc_link.idle or ptc_link.answering)

        starts = {'vara': start_vara, 'ardop': start_ardop, 'pactor': start_pactor}

        def configure(mode, bridge):
            if mode == 'vara':
                for command in ('PUBLIC ON', 'CWID OFF', 'COMPRESSION TEXT', 'CHAT ON'):
                    bridge.host.command(command)
            elif mode == 'ardop' and profile.get('LOC'):
                bridge.host.command('GRIDSQUARE ' + profile['LOC'][:8])

        def abandon(mode):
            bridges.pop(mode, None)
            if listener is not None:
                listener.drop(mode)
            own = owned.pop(mode, None)
            if own is not None:
                try:
                    own.close()
                except Exception as error:
                    say(f'{NAMES[mode]} left something open: {error}')

        for mode in ('vara', 'ardop', 'pactor'):
            bridge, own = Bridge(mode, base_call(mycall)), ExitStack()
            owned[mode] = own
            try:
                starts[mode](bridge, own)
                configure(mode, bridge)
            except Exception as error:
                say(f'{NAMES[mode]} did not start: {error}')
                abandon(mode)
                continue
            bridges[mode] = bridge
        if not bridges:
            raise HostError('no chat protocol started')
        bridges = {mode: bridges[mode] for mode in MODES if mode in bridges}
        listener = Listener(station, {mode: bridge.host for mode, bridge in bridges.items()},
                            warn=say, clock=time.time, authority=record.authority, fence=fence,
                            vara_bandwidth=bandwidth)
        held.callback(listener.close)
        for mode, bridge in bridges.items():
            bridge.listener = listener
        listener.enter(channel)

        def tuner(dial, *, at_owner=False, linked_mode=None, generation=None):
            contact = runtime.transport.contact
            hold = None
            if 'vara' in listener.hosts and station.arbiter.contact_protocol == 'vara' and contact.token is not None:
                hold = lambda: station.arbiter.try_contact_hold('vara', contact.token,
                    authority=record.authority, fence=modem.control_fence, paused=lambda: at_owner or runtime.paused)
            elif linked_mode is not None:
                linked_contact = (station.lanes['pactor'].runtime.contact if linked_mode == 'pactor'
                                  else station.lanes['ardop'].modem.contact)
                hold = lambda: linked_hold(station.arbiter, linked_mode, linked_contact.token,
                    authority=record.authority,
                    fence=fence, unkeyed=lambda: (
                        bridges[linked_mode].session.client.link_generation == generation
                        and bridges[linked_mode].session.client.connected
                        and bridges[linked_mode].session.line_state() is False))
            try:
                listener._tune(dial, listener.channel.slot_width_hz, hold=hold, at_owner=at_owner,
                               lane=linked_mode or 'vara')
            except (Refused, RigBusy) as error:
                raise Unlent(str(error)) from error
            except HostError:
                raise
            except (RigError, RuntimeError) as error:
                raise HostError(str(error)) from error
            for bridge in bridges.values():
                if bridge.session is not None:
                    if bridge.session.client.connected:
                        bridge.session.flow.received_tuned(dial)
                    else:
                        bridge.session.flow.dial = dial

        def identify(session):
            from hfmodem.contact.chat_geometry import TransmitForm
            from hfmodem.core import cwid
            identity = station.arbiter.identity
            if identity is None:
                raise HostError('station identification is not configured')
            centre = identity.tone_hz - 1500
            form = TransmitForm('CW ID', 'ident', cwid.BANDWIDTH_HZ,
                                (centre - cwid.BANDWIDTH_HZ / 2, centre + cwid.BANDWIDTH_HZ / 2))
            # The contact this ID closes can outlast its link; any other is a new one.
            ending = station.arbiter.contact

            def contact():
                if (other := session.contact_elsewhere()) is not None:
                    return f'{other} has the contact'
                if (not session.idle and not session._quitting
                        or station.arbiter.contact not in (None, ending)):
                    return 'a new contact has begun'
                return None

            def outcome(succeeded, **why):
                return Identification(session.line_state() is False, session.client.transmission_count,
                                      succeeded=succeeded, **why)

            def admit():
                # No contact can begin once the arbiter has admitted the burst.
                if (why := contact()) is not None:
                    raise Refused(why)
            clock = session.client.clock
            end = clock() + IDENT_WAIT_S
            while ((held := contact()) is None and session.owed and not session.operator_send
                   and clock() < end and listener.occupied(form) is not None):
                yield .1
            if held is not None:
                return outcome(False, held=held)
            if not session.owed:
                return outcome(True)
            try:
                result = listener.send(form, listener.channel, f'hz:{session.flow.dial}',
                    Burst(identity.burst(), 48000), override=True, admit=admit)
            except (Refused, RigError, OSError, BurstInvalidated) as error:
                if (held := contact()) is not None:
                    return outcome(False, held=held)
                # A burst cut short once keyed may be sent again only if the key let go.
                unkeyed = isinstance(error, (Refused, RigBusy)) or session.line_state() is False
                return outcome(False, refused=str(error) if unkeyed else None)
            sent = result.end is not None and result.end > 0
            if sent:
                # One CW ID names the station for every mode that keyed before it.
                for bridge in bridges.values():
                    other = bridge.session
                    if other is not None and other is not session and other.owed:
                        other._identified(transmissions=other.client.transmission_count)
            return outcome(sent)

        def session_emit(kind, protocol, /, **fields):
            capture = bridges['vara'].capture if 'vara' in bridges else None
            if kind == 'contact' and capture is not None:
                capture.contact(fields)
            fields.setdefault('mode', {'vara': 'VARAC', 'pactor': 'SAFECOM', 'ardop': 'ARDOP'}[protocol])
            emit(kind, **fields)

        def start_session(mode, bridge):
            here = listener.channel or channel
            if mode == 'pactor':
                if monitor.audio is None:
                    monitor.attach(station.audio)
                session = pchat.chat(link, plan(here, mode), say=say, mailbox=mailbox,
                    emit=lambda kind, **fields: session_emit(kind, mode, **fields),
                    profile=profile, monitor=monitor, beacon_min=beacon_min,
                    band_tuner=tuner, retune=tuner, client_factory=bridge.factory,
                    transmissions=getattr(station, 'transmissions', None), **board)
                bridge.native = session.host_bridge
                # The listener sets what the PTC answers, for every client on it.
                bridge.native.answers = lambda: True
                ptc_link = link
                monitor.context = lambda: listener.dial_hz if ptc_link.idle else None
            else:
                client = bridge.factory()
                cap = listener.caps[mode]
                width = int(cap[2:] if mode == 'vara' else cap[:-3]) if cap else 500
                client.initialize(base_call(mycall), width)
                flow = Flow(client, tuner, band=here.band, channel=plan(here, mode), profile=dict(profile),
                            wire_profile=ArdopWireProfile() if mode == 'ardop' else None)
                flow.dial = listener.dial_hz
                session = Session(client, flow, say=say, mailbox=mailbox, bandwidth=width,
                    emit=lambda kind, **fields: session_emit(kind, mode, **fields),
                    slots=bridge.capture.monitor if mode == 'vara' else None,
                    beacon_min=beacon_min, band_tuner=tuner, **board)
                client.event = session.handle
            held.callback(session.parking.store.close)
            bridge.session = session
            if operator.offered is None:
                operator.offered = session.offered
            session.operator = operator
            session.reporter = reporter
            if services is not None:
                session.offered = services
            session.keyer = lambda bandwidth, after_peer: identify(session)
            session.contact_elsewhere = lambda: (
                None if (owner := station.arbiter.contact_protocol) in (None, mode) else NAMES.get(owner, owner))
            if station.arbiter.identity is not None:
                session.station_identified = station.arbiter.identity.note_sent
            session.line_state = lambda: (station.rig.keyed if getattr(station.rig, 'asynchronous', False)
                                         else {'low': False, 'high': True}.get(station.rig.line_state))
            session.heard = listener.heard
            if mode != 'vara':
                session.flow.received_retune_steps = linked_retune_adapter(
                    session, lambda hz, generation: tuner(hz, linked_mode=mode, generation=generation))
            if mode == 'vara':
                from hfmodem.contact.chat_session import received_retune_adapter
                session.flow.received_retune_steps = received_retune_adapter(
                    runtime.owner, session.client, lambda hz: tuner(hz, at_owner=True),
                    lambda: session.line_state() is False,
                    completed=session.flow.received_tuned, quitting=lambda: session._quitting)
                ready = bridge.client.ready

                def drained(streams, timeout):
                    waiting = ready(streams, timeout)
                    with sink_lock:
                        sink.drain(bridge.client)
                    return waiting
                bridge.client.ready = drained
            session.flow.state = State.MONITORING
            return Stack(mode, session)

        for mode, bridge in list(bridges.items()):
            try:
                live[mode] = start_session(mode, bridge)
            except Exception as error:
                say(f'{NAMES[mode]} did not start: {error}')
                abandon(mode)
        if not live:
            raise HostError('no chat protocol started')
        registration = listener.register(Answer(frozenset({base_call(mycall)}), frozenset(MODES),
            speaks_first=False, claims=chat_record), lambda incoming: bridges[incoming.mode].connected(incoming),
            answers=lambda mode: operator.auto or (
                (session := bridges[mode].session) is not None and session.takes_calls))
        held.callback(listener.unregister, registration)

        def start(mode):
            """A fresh stack for `mode` on the listener's channel; a failed station
            owner behind it is replaced first."""
            if mode in live:
                raise HostError(f'{mode} is running')
            bridge, own = Bridge(mode, base_call(mycall)), ExitStack()
            owned[mode] = own
            try:
                starts[mode](bridge, own)
                # CHAT ON makes VARA listen, so it comes before the listener says what is answered.
                configure(mode, bridge)
                bridge.listener, bridges[mode] = listener, bridge
                listener.add(mode, bridge.host)
                live[mode] = start_session(mode, bridge)
            except BaseException:
                abandon(mode)
                raise
            return live[mode]

        def retire(mode, *, quit=False):
            """Retire `mode`'s stack and close its runtime. A failed runtime is not
            asked to close its link; what fails on the way is said, not raised."""
            stack = live.pop(mode, None)
            problems = []
            if stack is not None:
                if quit and not stack.session._quitting:
                    try:
                        stack.session.quit()
                    except Exception as error:
                        problems.append(error)
                try:
                    retire_client(stack.session.client, deadline=time.monotonic() + 5)
                except Exception as error:
                    problems.append(error)
            abandon(mode)
            for problem in problems:
                say(f'{NAMES[mode]} retirement: {problem}')

        def unready():
            """Why nothing may key yet, or None: the keying line reads low and the capture runs."""
            if getattr(station, 'state', None) == 'failed':
                return 'the station has failed'
            rig = station.rig
            if rig.keyed if getattr(rig, 'asynchronous', False) else rig.line_state != 'low':
                return 'the keying line is not verified low'
            try:
                station.audio.alive()
            except Exception as error:
                return f'the audio capture is not running ({error})'
            return None

        station.sessions.running(record.id)
        try:
            yield listener, list(live.values()), SimpleNamespace(start=start, retire=retire, unready=unready)
        finally:
            failure = None
            for mode, stack in list(live.items()):
                try:
                    if mode in listener.hosts and not stack.session._quitting:
                        stack.session.quit()
                except BaseException as error:
                    failure = failure or error
                finally:
                    try:
                        retire_client(stack.session.client, deadline=time.monotonic() + 5)
                    except BaseException as error:
                        failure = failure or error
            if failure is not None:
                raise failure
