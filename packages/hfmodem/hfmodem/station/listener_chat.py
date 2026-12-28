# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from contextlib import contextmanager, ExitStack, suppress
from dataclasses import replace
import os
import queue
import threading
import time
from types import SimpleNamespace

from hfhost.waits import join
from hfmodem.ax25 import aprs_log
from hfmodem.ax25.connected import State as PacketState, callsign as ax25_call
from hfmodem.besra.burst.cipher import NOTICE
from hfmodem.contact import pchat
from hfmodem.core.progress import Transfer, burst_seconds
from hfmodem.contact.chat_channels import MODES as CARRIED, widths
from hfmodem.contact.chat_geometry import FORMS
from hfmodem.contact.chat_roam import NotYet, Stack
from hfmodem.contact.vchat import (Client, Flow, HostError, Identification, Occupied, Operator, Session, State,
                                  RETUNE_WAIT_S, Unlent, Unsupported, base_call, callsign, khz, status_letter)
from hfmodem.contact.wire_profile import ArdopWireProfile, Data2gWireProfile, Js8WireProfile, MercuryWireProfile, HfPacketWireProfile, PacketWireProfile, SitorWireProfile, VaraWireProfile
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rig import RigBusy, RigError
from hfmodem.kestrel.host.server import SessionState
from hfmodem.kestrel.tx.ui import packetize
from hfmodem.kestrel.ui import UIFrame
from .arbiter import IDENT_WAIT_S, Refused
from .listener import Burst, Host, HostSend, Listener, MODES, PACKET, Service, TYPED, VARA_HOSTS


NAMES = {mode: one.name for mode, one in CARRIED.items()}
PROFILES = {'ardop': ArdopWireProfile, 'mercury': MercuryWireProfile, 'data2g': Data2gWireProfile,
            'aether': lambda: VaraWireProfile(protocol='aether'),
            'ion': lambda: VaraWireProfile(protocol='ion', auto_qsy=False, follow_qsy=False, slot_hz=2450),
            'js8': Js8WireProfile,
            'rpr': PacketWireProfile, 'packet': HfPacketWireProfile, 'sitor': SitorWireProfile}
#: ARDOP chat's FEC form, for its beacon, CQ and broadcast.
FEC_MODE = '4FSK.500.100'
#: How long a close waits for a disk that has stalled, once nothing can key.
SAVE_WAIT_S = 60.


def fec_room(mycall):
    """Bytes of broadcast text that one FEC frame carries from MYCALL in its type-3 envelope."""
    from hfmodem.besra.frame.frame import FRAMES
    frame = next(fd for fd in FRAMES.values() if fd.name == FEC_MODE + '.E')
    return (frame.net_payload - len(pchat.envelope(3, mycall, 'ALL'))) // 4 * 3


def plan(channel, mode):
    return replace(channel, protocol=mode, profile=channel.profile_for(mode),
                   slots=channel.slot_dials if mode in VARA_HOSTS else (),
                   saved_slots=channel.slots or channel.saved_slots)


def show_slots(slots, sessions):
    """One running session shows the slot watch; the one that has it keeps it."""
    if sessions and not any(session.slots is slots for session in sessions):
        sessions[0].slots = slots


def hand_slots(slots, leaving, sessions):
    """LEAVING's place at the watch goes to another session, with what it was showing."""
    if leaving.slots is not slots:
        return
    leaving.slots = None
    show_slots(slots, sessions)
    if sessions:
        sessions[0].take_follow(leaving)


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
    @property
    def greeted(self):
        return self.bridge.link is not None and self.bridge.link.greeted

    def initialize(self, mycall, bandwidth=500):
        self.mycall, self.bandwidth = callsign(mycall), bandwidth

    def listen(self):
        self.listening = True

    def receive_frame(self, port, command, payload):
        super().receive_frame(port, command, payload)
        if not port and command in (0, 1):
            with suppress(ValueError):
                frame = UIFrame.from_ax25(payload, command=command)
                to, source, *path = frame.addresses
                aprs_log.note(self.bridge.mode, source.call, to.call, frame.info,
                              ', '.join(one.call + '*' * one.h for one in path))

    def _line(self, raw):
        if raw == 'IDENTIFIED':
            return self._identified_frame(self.identity, f'{NAMES[self.bridge.mode]} text', self.sequence)
        super()._line(raw)

    def set_bandwidth(self, bandwidth):
        if self.bridge.mode in TYPED:
            return
        if self.bridge.mode == 'pactor':
            return super().set_bandwidth(bandwidth)
        if bandwidth != self.bandwidth:
            if self.bridge.mode == 'vara':
                self.bridge.listener.set_vara_width(bandwidth)
                bandwidth = self.bridge.listener.vara_call_width
            else:
                self.bridge.host.command(f'BW{bandwidth}' if self.bridge.mode in VARA_HOSTS else f'ARQBW {bandwidth}MAX')
            self.bandwidth = bandwidth
            self.bridge.listener.warn(f'{self.bridge.mode}: bandwidth set to {bandwidth} Hz')

    @property
    def answer_max(self):
        return self.bridge.listener.vara_answer_max

    def check_broadcast(self, text):
        if not CARRIED[self.bridge.mode].broadcasts:
            raise ValueError(f'{NAMES[self.bridge.mode]} carries no broadcast; name another mode')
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
        #: Whether the modem has begun the ARDOP call we asked for.
        self.placed = False
        #: The packet contact this session has reached; what it writes is for that one.
        self.contact = None
        #: The packets an FEC job reports once keyed: a broadcast's, so its wait completes; None with no job.
        self.fec = None
        self.link = self.board = None
        self.events = queue.Queue(512)
        self.command = pchat._Port(self.commands)
        self.data = pchat._Port(self.write)
        self.client = None
        self._shown = 0
        self.transfer = None
        self.seconds = None
        self.keyed = 0
        #: Called once a poll: the station's recorder takes what the capture queued.
        self.record = lambda: None
        self.lost_audio = None

    @property
    def explicit(self):
        return self.session is not None and self.session.operator_send

    def takes_calls(self, caller=None):
        session = self.session
        if session is None:
            return False
        if session.takes_calls:
            return True
        # Only these responders check the caller before acknowledging the link.
        return self.mode in ('vara', 'ardop') and session.accepts_callback(caller)

    def accept_caller(self, caller, called):
        if self.listener is None:
            return False
        if self.listener.table.get(called) not in ('chat', 'sense'):
            return True
        return self.takes_calls(caller)

    def emit(self, kind, payload):
        self.events.put_nowait((kind, payload))

    def line(self, text):
        self.command.incoming.extend((text + '\r').encode('ascii', errors='replace'))

    def factory(self, *args, **kwargs):
        self.client = ChatClient(self.command, self.data, ready=self.ready, clock=time.time,
                                 beacon_submit=self.beacon, broadcast_submit=self.broadcast)
        self.client.bridge = self
        self.client.reports_snr = self.mode in VARA_HOSTS
        if self.mode == 'data2g':
            self.client.connect_timeout_s = 180
        return self.client

    def connected(self, link, board=None):
        """Take `link`; `board` is when its caller enters the BBS (`Session.board_entry`)."""
        self.link, self.board = link, board
        self.line(f'CONNECTED {link.caller} {link.called} {link.bandwidth or 500}')

    def released(self, link):
        """The link goes on with another service: for this session it has ended."""
        self.link = None
        self.data.incoming.clear()
        self.line('DISCONNECTED')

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
        elif self.mode in ('mercury', 'data2g'):
            form = f'{self.mode}-{session.client.bandwidth}'
        elif self.mode == 'aether':
            form = f'aether-{session.client.bandwidth if kind == "call" else 500}'
        elif self.mode == 'ion':
            form = 'ion-2450'
        elif self.mode == 'pactor':
            if kind == 'call':
                self._call_dial = dial
            level = (session.call_options[0] or listener.caps.get('pactor') or 3) if kind == 'call' else 1
            form = 'p4-wide' if level == 4 else 'p3-wide' if level > 1 else 'p1-unproto-100'
        elif self.mode in TYPED:
            form = self.mode
        elif self.mode in PACKET:
            form = f'{self.mode}-500'
        else:
            width = session.client.bandwidth
            form = f'vara-500-{"beacon" if kind == "beacon" else "cq"}' if width == 500 else f'vara-{width}'
        # The operator's own broadcast has waited out its clear spell; a trip's waits for as long as its stop does.
        override = self.explicit or kind == 'broadcast' and not session.broadcast.polite
        waits = kind in ('beacon', 'broadcast') or getattr(session, 'intent', None) == 'beacon'
        result = listener.send(form, channel, slot, HostSend(submit, 'calling' if kind in ('call', 'cq') else 'sending',
                                                             waits=waits), override=override)
        if result.busy is not None and waits:
            raise Occupied(result.busy, holder=result.busy)
        if result.warnings and not override:
            raise Unsupported('automatic beacon skipped after listener warnings')

    def redial(self, place):
        listener, session = self.listener, self.session
        if (listener.dial_hz != self._call_dial or session.flow.dial != self._call_dial
                or session.transmit_refusal is not None or session._band_fault):
            raise pchat.PtcError('cannot call again on the original dial')
        if listener.occupied(FORMS['p3-wide']) is None:
            result = listener.send('p3-wide', listener.channel, f'hz:{self._call_dial}', HostSend(place, 'calling'))
            if result.warnings:
                raise pchat.PtcError('PACTOR-2 call skipped after listener warnings')

    def beacon(self, text):
        if not CARRIED[self.mode].beacons:
            raise Unsupported(f'{NAMES[self.mode]} has no beacon; /cq calls instead')
        if self.mode in PACKET:
            raise Unsupported('the chat sends no packet beacon; it lists the ones it hears')
        self.admit('beacon', lambda: self._beacon(text))

    def broadcast(self, command, payload):
        if self.mode == 'js8':
            raise Unsupported('a JS8 broadcast is a line to a group: /js8 @ALLCALL TEXT')
        if self.mode == 'vara':
            self.native.broadcast_submit(command, payload)
            return
        if not CARRIED[self.mode].broadcasts:
            raise Unsupported(f'{NAMES[self.mode]} carries no broadcast; name another mode')
        frame = UIFrame.from_ax25(payload, command=command)
        if self.mode == 'pactor':
            self.admit('broadcast', lambda: self.native.broadcast(frame))
        else:
            self.admit('broadcast', lambda: self._fec(pchat.broadcast_payload(frame), len(packetize(frame)[1])))

    def _beacon(self, text):
        if self.mode == 'js8':
            raise Unsupported('JS8 has heartbeats instead: /js8 heartbeat MINUTES')
        if self.mode in ('vara', 'aether'):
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
            elif verb.startswith('CQFRAME') and self.mode == 'js8':
                raise Unsupported('call CQ on JS8 with /js8 CQ CQ CQ')
            elif verb.startswith('CQFRAME') and self.mode == 'sitor':
                raise Unsupported('SITOR-A has no CQ; name the station to call')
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
            self.outgoing, self.placed = True, False
            self.listener.placing(self.mode, self.mycall)
        if self.mode in PACKET:
            return self._packet_command(text)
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
            self.placed = False         # the client ends this call itself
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

    def _packet_command(self, text):
        verb = text.split()[0]
        if verb == 'VERSION':
            self.line(f'VERSION {NAMES[self.mode].upper()}')
            return
        try:
            self.host.command(text)
        except ValueError as error:
            self._refused(str(error))
        else:
            self.line('CLEANTXBUFFER OK' if verb == 'CLEANTXBUFFER' else 'OK')

    def packet(self, frame):
        """A packet frame off the air: an unconnected one is a beacon, or a call to everyone."""
        if frame.control & 0xEF != 3:
            return
        to, source, *path = map(ax25_call, frame.addresses)
        via = ','.join(call + '*' * (raw[6] >> 7) for call, raw in zip(path, frame.addresses[2:]))
        text = ''.join(c if c.isprintable() else ' ' for c in frame.info.decode('utf-8', 'replace')).strip()
        aprs_log.note(self.mode, source, to, frame.info, via.replace(',', ', '))
        self.emit('ui', (source, via, text[:200]))

    def told(self, way, text):
        if way == 'tx':
            self.seconds = burst_seconds(text)

    def confirmed(self):
        if self.mode in ('aether', 'ion'):
            return self.native._modem.confirmed
        return self.transfer.confirmed if self.transfer else 0

    def in_flight(self):
        return max(0, self.keyed - self.confirmed())

    def _progress(self, kind, payload):
        if kind == 'line' and payload == 'PTT OFF':
            self.seconds = None
        if kind == 'line' and payload.startswith('CONNECTED '):
            self.transfer, self.keyed = Transfer(), 0
        if not self.transfer:
            return
        if kind == 'data':
            self.transfer.received += len(payload)
        elif kind == 'line':
            if payload.startswith('BUFFER ') and payload[7:].isdigit():
                self.transfer.buffer(int(payload[7:]), time.time())
            elif payload == 'PTT ON':
                self.keyed = self.transfer.written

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
            if self.mode in ('aether', 'ion', 'mercury', 'data2g'):
                self._progress(kind, payload)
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
            elif kind == 'contact':
                self.contact = payload
            elif kind == 'refused':
                if self.session is not None:
                    self.session.say(f'{NAMES[self.mode]}: a frame was not sent: {payload}')
            elif kind != 'line':
                yield kind, payload
            elif payload.startswith('CONNECTED '):
                words = payload.split()
                if self.mode == 'ardop':
                    payload = f'CONNECTED {words[1]} {self.mycall} {words[2]}'
                if self.outgoing:
                    self.listener.accepted_width(self.mode, words[-1])
                    if self.mode == 'data2g':
                        self.host.routed('chat')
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
                    if self.outgoing and payload.split() == ['NEWSTATE', 'ISS']:
                        self.placed = True
                    elif self.outgoing and self.placed and payload.split() == ['NEWSTATE', 'DISC']:
                        # ARDOP says DISCONNECTED of a link only, never of a call that failed.
                        self.outgoing = self.placed = False
                        self.line('DISCONNECTED')
                    if payload.startswith(('REJECTEDBUSY ', 'REJECTEDBW ')):
                        why, call = payload.split()
                        if self.outgoing:
                            self.session.say(f'{NAMES[self.mode]}: {call} refused the call: ' + (
                                'its channel is busy' if why == 'REJECTEDBUSY' else 'no common bandwidth'))
                        continue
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
                    if payload.startswith(notice := 'STATUS ' + NOTICE):
                        self.session.say(f'{NAMES[self.mode]}: {payload[len(notice):]}')
                        continue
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
        self.record()
        if (self.session is not None and self.lost_audio is not None
                and (note := self.lost_audio.notice())):
            self.session.say(note)
        self.listener.poll()
        if self.link is not None:
            self.data.incoming.extend(self.link.read())
        if self.session is not None and self.mode in ('ardop', *PACKET):
            for entry in self.listener.heard[self._shown:]:
                if entry.observation is not None and entry.observation.source == self.mode:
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


def pactor_payload(arq, link):
    ledger = arq.payload_ledger
    return ledger.accepted - ledger.discarded + len(link.outbox), ledger.confirmed


def vara_payload(modem):
    return modem.accepted_total - modem.discarded_total, modem.confirmed_total


def engaged(native):
    """Whether a session that speaks VARA's commands has a contact, or one being set up."""
    return lambda: native.state not in (SessionState.DISCONNECTED, SessionState.LISTENING)


def retire_client(client, *, deadline):
    client.close(deadline=deadline)
    writer = client.data_writer
    if writer is not None and not join(writer._thread, deadline):
        raise RuntimeError('chat data writer did not retire')


@contextmanager
def open_chat(station, channel, *, mycall, profile, mailbox, say, emit, monitor, beacon_min, directory,
              bandwidth=None, bbs_service=None, bbs_catalog=None, reporter=None, services=None, peers=None,
              answer=True):
    """Chat stacks on one Listener, and the runtimes that start and retire each
    protocol's stack again; a protocol that does not start is reported and the others carry on.
    With `answer` False a requested callback can still reach the operator."""
    from hfhost.ptc import FAIL, PtcClient
    from hfmodem.core.ptystream import PtyStream
    from hfmodem.besra.arq.session import HOST_BUFFER_LIMIT
    from hfmodem.besra.host.server import HostServer
    from . import hosts
    from .chat import OwnFence, PrivateSession, ReceiveSink
    from .contact import ContactOwner
    from .chat_capture import ChatCapture, CaptureStartupCleanup
    from .contactlog import ContactLog
    from .bursts import Bursts, BurstMeter
    from .diagnostics import LostAudio
    from hfmodem.contact.air import Air
    from hfmodem.contact.slots import SlotWatch
    from hfmodem.core.wav import CaptureRecorder, resume_stores

    board = (dict(bbs_core=bbs_service.core, bbs_catalog=bbs_service.catalog, bbs_reload=bbs_service.reload)
             if bbs_service is not None else dict(bbs_catalog=bbs_catalog))
    with ExitStack() as held:
        record = station.sessions.start(kind='chat', lane='vara' if 'vara' in station.lanes else next(iter(station.lanes)), attended=True, holds_rig=True,
            directory=directory, client='listener', recording_origin_index=int(station.audio.samples))
        fence = OwnFence('listener')
        held.callback(station.sessions.end, record.id, outcome='stopped')
        capture, recording = None, True

        def close_capture():
            if capture is None:
                return
            try:
                try:
                    capture.close()
                except Exception:
                    if not capture.saving:
                        raise
                    say('the disk is slow; still saving the recording')
                    capture.close(timeout=SAVE_WAIT_S)
            except Exception as error:
                if recording:
                    say(f'recording not saved cleanly: {error}')
        # Below the modems and the arbiter: nothing can key while the recording is saved.
        held.callback(close_capture)
        held.callback(station.arbiter.stop, record.id)
        held.callback(fence.revoke)
        observations = queue.Queue(256)

        def observed(kind, **fields):
            if kind in ('answer_late', 'peer_heard'):
                with suppress(queue.Full):
                    observations.put_nowait((kind, fields))
        held.callback(station.diagnostics.subscribe(record.authority, observed))
        runtime = station.lanes['vara'].runtime if 'vara' in station.lanes else None
        directory.mkdir(parents=True, exist_ok=True)
        sink = ReceiveSink()
        sink_lock = threading.RLock()
        held.callback(sink.close)
        #: Shared by every session, a restarted one included.
        operator = Operator(auto=answer, bursts=True)
        station.bursts = station.arbiter.bursts = Bursts(station.audio)
        held.callback(setattr, station, 'bursts', None)
        held.callback(setattr, station.arbiter, 'bursts', None)
        air = Air(station.bursts, say=say, log=getattr(say, 'log_only', lambda text: None), emit=emit,
                  verbose=lambda: operator.verbose)

        def plain():
            operator.bursts = operator.steady = False
        air.stopped = plain
        #: Each running protocol's bridge, its own runtime resources, and its stack.
        bridges, owned, live = {}, {}, {}

        def close_owned():
            with ExitStack() as closing:
                for own in owned.values():
                    closing.enter_context(own)
        held.callback(close_owned)
        def not_recording(error):
            nonlocal recording
            recording = False
            say(f'not recording: {error}; the station goes on and logs contacts without audio')

        # The station's own recorder and contact log, whichever protocols run.
        slots = SlotWatch(channel.calling_hz or channel.dial_hz, channel, modes=station.lanes,
                          mycall=mycall, passband=station.cfg.rig.filter_hz)
        slots.engaged = lambda: station.arbiter.contact is not None
        contacts, recorder = ContactLog(directory), None
        resume_stores(directory.parent, '*/receive.json')
        try:
            recorder = CaptureRecorder(directory / 'receive.wav', rate=48000, source='listener chat',
                                       store_behind=True)
            capture = ChatCapture(station.audio, recorder, slots, keyed=lambda: station.rig.keyed,
                                  contact_log=contacts, meter=BurstMeter(station.bursts))
        except BaseException as error:
            held.callback(CaptureStartupCleanup(slots, recorder).close)
            if not isinstance(error, Exception):
                raise
            not_recording(error)

        def record_audio():
            if not recording:
                return
            try:
                capture.drain()
            except Exception as error:
                return not_recording(error)
            if note := capture.overflow_notice():
                say(note)

        def log_contact(contact):
            protocol = NAMES[contact['protocol']]
            contact['application'] = {'bbs': f'BBS over {protocol}', 'mail': f'Winlink mail over {protocol}',
                                      }.get(contact.get('service'), f'{protocol} chat')
            try:
                if recording:
                    return capture.contact(contact)
            except Exception as error:
                not_recording(error)
            try:
                contacts.update(contact)
            except Exception as error:
                say(f'contact with {contact["peer"]} not logged: {error}')
        attached = (None, 0)
        listener = link = modem = None
        lost_audio = LostAudio(station)

        def start_vara(vara, own):
            nonlocal modem, runtime
            runtime = station.lanes['vara'].runtime
            modem = runtime.modem_factory(authority=record.authority, fence=fence)
            vara.native = PrivateSession(_Sink(lambda data: vara.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: vara.emit('data', bytes(data))), modem, kiss=sink, fence=fence)
            vara.native.modem_accept_caller = vara.accept_caller
            vara.native.modem_peer_idle = lambda: vara.emit('idle', None)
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
                write=modem.transmit, reply=modem.reply, room=lambda: modem.room,
                clear=modem.withdraw_tx_buffer,
                confirmed=lambda modem=modem: modem.confirmed_total,
                payload_counts=lambda modem=modem: vara_payload(modem),
                in_flight=lambda modem=modem: modem.station.keyed_bytes,
                receiving=lambda: runtime.transport.receiving,
                engaged=lambda modem=modem, session=engaged(vara.native): modem.incoming_pending or session())

        def attendance(modem):
            def routed(service):
                modem.attended = service == 'chat' and station.arbiter.contact_attended
            return routed

        def start_ardop(ardop, own):
            if station.lanes['ardop'].modem.stopped:
                station.lanes['ardop'].restart()
            ardop.native = HostServer(station.lanes['ardop'].modem, quiet=True)
            ardop.native._send_cmd = lambda text: ardop.emit('line', text)
            # A fault of the modem's own ends its stack; a FAULT line only answers a command.
            ardop.native.modem_fault = lambda text: ardop.emit('fault', text)
            ardop.native.modem_accept_caller = ardop.accept_caller
            ardop.native.modem_peer_idle = lambda: ardop.emit('idle', None)
            ardop.native._send_data = lambda kind, data: ardop.emit(
                'fec' if kind == 'FEC' else 'data' if kind == 'ARQ' else 'id', bytes(data))
            own.callback(setattr, ardop.native.modem, 'identified', ardop.native.modem.identified)
            ardop.native.modem.identified = lambda: ardop.emit('line', 'IDENTIFIED')
            ardop.native.modem.start(ardop.native, authority=record.authority, fence=fence)
            own.callback(ardop.native.modem.stop)
            ardop.host = Host(ardop.native._dispatch, ardop.receive, retuned=ardop.retuned,
                              routed=attendance(ardop.native.modem.core),
                              write=ardop.native.modem.transmit, reply=ardop.native.modem.reply,
                              room=lambda: HOST_BUFFER_LIMIT - ardop.native.modem.queued,
                              clear=ardop.native.modem.purge_buffer,
                              confirmed=lambda: ardop.native.modem.core.confirmed,
                              in_flight=lambda: ardop.native.modem.core.in_flight,
                              ahead=lambda: ardop.native.modem.core.ahead,
                              engaged=lambda modem=ardop.native.modem: modem.active)

        def report_js8(message):
            if reporter is None or listener is None or message.begun < listener.dialled_at:
                return
            from hfmodem.harrier.station_runtime import js8_spot
            if (told := js8_spot(message, listener.dial_hz)) is not None:
                reporter.offer(told)

        def start_js8(js8, own):
            from .js8_host import Js8Host
            from hfmodem.harrier.js8_station import Inbox
            lane = station.lanes['js8']
            lane.restart()
            js8.native = Js8Host(lane.modem, js8.emit, say=say, report=report_js8)
            lane.modem.station.inbox = Inbox(directory.parent.parent.parent / 'js8-inbox.json')
            lane.on_ptt = js8.native.ptt
            js8.native.start(authority=record.authority, fence=fence)
            own.callback(lane.modem.stop)
            js8.host = Host(js8.native.command, js8.receive, retuned=js8.retuned, write=js8.native.write,
                            receiving=lambda: lane.modem.receiving,
                            engaged=lambda: lane.modem.station.link is not None)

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
            if not os.path.lexists(endpoint):
                raise HostError('a WMHI host has the PACTOR modem')
            link = pchat.PtcLink(PtcClient(PtyStream(endpoint), channel=31), base_call(mycall),
                                 robust_calls=served.server.runtime.robust_calls)
            link.station = served.server.runtime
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
                            room=lambda: ptc_link.room,
                            confirmed=lambda: owner.host.arq.payload_ledger.reached,
                            payload_counts=lambda: pactor_payload(owner.host.arq, ptc_link),
                            in_flight=lambda: owner.host.arq.keyed_bytes,
                            engaged=lambda: not ptc_link.idle or ptc_link.answering)

        def start_granted(bridge, own):
            runtime = station.lanes[bridge.mode].runtime
            modem = runtime.modem_factory(authority=record.authority, fence=fence)
            bridge.native = PrivateSession(_Sink(lambda data: bridge.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: bridge.emit('data', bytes(data))), modem, fence=fence)
            bridge.native.modem_peer_idle = lambda: bridge.emit('idle', None)
            own.callback(bridge.native.close)
            modem.start(bridge.native)
            bridge.host = Host(bridge.native._dispatch, bridge.receive, retuned=bridge.retuned,
                               write=modem.transmit, room=lambda: modem.room, clear=modem.clean_tx_buffer,
                               confirmed=bridge.confirmed, in_flight=bridge.in_flight,
                               ahead=lambda: modem.ahead, engaged=engaged(bridge.native))

        def revive(lane):
            if not lane.revive():
                raise NotYet('it is starting')

        def start_mercury(mercury, own):
            revive(station.lanes['mercury'])
            owner = station.lanes['mercury'].runtime
            attachment = owner.attach(authority=record.authority, fence=fence)
            mercury.native = PrivateSession(
                _Sink(lambda data: mercury.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: mercury.emit('data', bytes(data))), attachment, fence=fence)
            own.callback(mercury.native.close)
            mercury.native.modem_warning = say
            attachment.notice = lambda text: say(f'Mercury: {text}')
            attachment.fault = lambda text: mercury.emit('fault', text)
            attachment.on_idle = lambda: mercury.emit('idle', None)
            attachment.start(mercury.native)
            if owner.advice:
                say(owner.advice)
            mercury.host = Host(mercury.native._dispatch, mercury.receive, retuned=mercury.retuned,
                                write=attachment.transmit, reply=attachment.reply,
                                clear=attachment.clean_tx_buffer, room=lambda: attachment.room,
                                confirmed=mercury.confirmed, in_flight=mercury.in_flight,
                                receiving=lambda: owner.state.arriving, engaged=engaged(mercury.native))

        def start_data2g(bridge, own):
            lane = station.lanes['data2g']
            revive(lane)
            modem = lane.modem_factory(authority=record.authority, fence=fence)
            bridge.native = PrivateSession(
                _Sink(lambda data: bridge.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: bridge.emit('data', bytes(data))), modem, fence=fence)
            bridge.native.modem_peer_idle = lambda: bridge.emit('idle', None)
            bridge.native.modem_warning = say
            own.callback(bridge.native.close)
            if lane.runtime:
                modem.notice = lambda text: say(f'Data2G: {text}')
                modem.fault = lambda text: bridge.emit('fault', text)
            modem.start(bridge.native)
            bridge.host = Host(bridge.native._dispatch, bridge.receive, retuned=bridge.retuned,
                               routed=attendance(modem), write=modem.transmit,
                               reply=modem.reply, clear=modem.withdraw_tx_buffer, room=lambda: modem.room,
                               receiving=lambda: lane.arriving, others_on=lambda: lane.others_on,
                               confirmed=bridge.confirmed, in_flight=bridge.in_flight, engaged=engaged(bridge.native))
            if lane.advice:
                say(lane.advice)

        def start_packet(packet, own):
            lane = station.lanes[packet.mode]
            packet.native = lane.runtime(mycall=base_call(mycall), contact=ContactOwner(station.arbiter, packet.mode),
                                         authority=record.authority, fence=fence)
            packet.native.start()
            own.callback(packet.native.stop)
            attachment = packet.native.attach('chat', packet.emit, failed=lambda why: packet.emit('fault', why))
            own.callback(packet.native.detach_and_wait, attachment)
            lane.monitor = packet.packet
            lane.on_ptt = lambda on: packet.emit('line', f'PTT {"ON" if on else "OFF"}')

            def unhook():
                lane.monitor = lane.on_ptt = None
            own.callback(unhook)

            def owner(work, *args):
                return packet.native._call(lambda: work(*args))
            host = attachment.host
            packet.host = Host(lambda text: owner(host.command, text), packet.receive, retuned=packet.retuned,
                               write=lambda data: owner(host.write, data, packet.contact), room=lambda: host.room,
                               drained=lambda: not packet.native.engine.pending_bytes,
                               clear=lambda: owner(host.command, 'CLEANTXBUFFER'),
                               receiving=lambda: lane.receiver.held,
                               engaged=lambda: packet.native.engine.state is not PacketState.DISCONNECTED)

        def start_sitor(sitor, own):
            from .sitor_host import SitorHost
            lane = station.lanes['sitor']
            sitor.native = SitorHost(lane.attach(authority=record.authority, fence=fence,
                                                 on_ptt=lambda on: sitor.native.ptt(on)), sitor.emit, say=say)
            lane.start()
            own.callback(lane.halt)
            sitor.host = Host(sitor.native.command, sitor.receive, retuned=sitor.retuned, write=sitor.native.write,
                              receiving=lambda: sitor.native.receiving,
                              engaged=lambda: sitor.native.link.linked,
                              clear=lambda: sitor.native.command('CLEANTXBUFFER'))

        starts = {'vara': start_vara, 'ardop': start_ardop, 'mercury': start_mercury, 'data2g': start_data2g,
                   'aether': start_granted, 'ion': start_granted, 'js8': start_js8,
                   'rpr': start_packet, 'packet': start_packet, 'sitor': start_sitor,
                  'pactor': start_pactor}

        def configure(mode, bridge):
            if mode == 'vara':
                for command in ('PUBLIC ON', 'CWID OFF', 'COMPRESSION TEXT', 'CHAT ON'):
                    bridge.host.command(command)
            elif mode in ('aether', 'ion'):
                bridge.host.command('CHAT ON')
            elif mode in ('ardop', 'js8') and profile.get('LOC'):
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

        #: Those that take a while join the console once they are up; it waits only for a first one.
        starting = [mode for mode in starts
                    if (wanted := station.cfg.protocols.get(mode)) is not None and wanted.enabled]
        while starting and not bridges:
            for mode in list(starting):
                bridge, own = Bridge(mode, base_call(mycall)), ExitStack()
                bridge.lost_audio = lost_audio
                owned[mode] = own
                try:
                    starts[mode](bridge, own)
                    configure(mode, bridge)
                except NotYet:
                    abandon(mode)
                    continue
                except Exception as error:
                    say(f'{NAMES[mode]} did not start: {error}')
                    abandon(mode)
                else:
                    bridges[mode] = bridge
                starting.remove(mode)
            if not bridges:
                time.sleep(.05)
        for mode in (*bridges, *starting):
            if using := getattr(station.lanes[mode], 'using', None):
                say(f'{NAMES[mode]}: {using}' + (', which joins as soon as it has started' if mode in starting else ''))
        if not bridges:
            raise HostError('no chat protocol started')
        bridges = {mode: bridges[mode] for mode in MODES if mode in bridges}
        listener = Listener(station, {mode: bridge.host for mode, bridge in bridges.items()},
                            mycall=mycall, warn=say, clock=time.time, authority=record.authority, fence=fence,
                            vara_bandwidth=bandwidth, log=log_contact, starting=starting)
        held.callback(listener.close)
        for mode, bridge in bridges.items():
            bridge.listener = listener
        listener.enter(channel)

        def tuner(dial, *, at_owner=False, linked_mode=None, generation=None):
            contact = runtime.transport.contact if runtime is not None else None
            hold = None
            if 'vara' in listener.hosts and station.arbiter.contact_protocol == 'vara' and contact.token is not None:
                hold = lambda: station.arbiter.try_contact_hold('vara', contact.token,
                    authority=record.authority, fence=modem.control_fence, paused=lambda: at_owner or runtime.paused)
            elif linked_mode is not None:
                lane = station.lanes[linked_mode]
                linked_contact = (lane if linked_mode in ('data2g', 'sitor') else lane.modem if linked_mode in ('ardop', 'js8')
                                  else bridges[linked_mode].native if linked_mode in PACKET else lane.runtime).contact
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
                    if bridge.mode == 'vara':
                        bridge.session.client.bandwidth = listener.vara_call_width
                    if bridge.session.client.connected:
                        bridge.session.flow.received_tuned(dial)
                    else:
                        bridge.session.flow.dial = dial
                        bridge.session._check_modem_id()
            # Any mode's move is the watch's; only the session that shows it hears of its own.
            slots.retune(dial)

        def identify(session):
            from hfmodem.contact.chat_geometry import TransmitForm
            from hfmodem.core import cwid
            identity = station.arbiter.identity
            if identity is None:
                raise HostError('station identification is not configured')
            centre = identity.tone_hz - 1500
            form = TransmitForm('Morse ID', 'ident', cwid.BANDWIDTH_HZ,
                                (centre - cwid.BANDWIDTH_HZ / 2, centre + cwid.BANDWIDTH_HZ / 2))
            # The contact this ID closes can outlast its link; any other is a new one.
            ending = station.arbiter.contact
            dial = session._tx_dial

            def contact():
                if listener.dial_hz != dial or session.flow.dial != dial:
                    return f'waiting for {khz(dial)} kHz'
                if (other := session.contact_elsewhere()) is not None:
                    return f'{other} has the contact'
                if session.contact is None and any(not other.closed for other in listener.incoming.values()):
                    return 'the link goes on with another service'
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
            protocol = session.link.profile.protocol
            end = clock() + IDENT_WAIT_S
            budgeted = None
            while session.owed:
                if protocol in ('ardop', *PACKET, 'pactor', 'data2g') and not identity.unnamed:
                    return outcome(True)
                hold = identity.hold
                if hold is not budgeted and session._id_deadline is not None and hasattr(hold, 'deadline'):
                    budgeted = hold
                    left = (hold.deadline - station.audio.samples) / CARD_RATE_HZ
                    if left > 0:
                        session._id_deadline = max(session._id_deadline, clock() + left + 1.)
                if protocol == 'ardop' and identity.ardop_wait_s:
                    if session.id_now:
                        return outcome(False, held='ARDOP has an ID pending')
                    yield .1
                    continue
                if (held := contact()) is not None:
                    return outcome(False, held=held)
                if session._id_deadline is not None and clock() >= session._id_deadline:
                    return outcome(False, held='the time for identification is up')
                if station.arbiter.contact is None:
                    if hold is not None and session._closing_dial is not None:
                        if station.audio.samples >= hold.place()[0]:
                            break
                    elif listener.occupied(form) is None or clock() >= end:
                        break
                if session.id_now:
                    return outcome(False, held='the channel is busy')
                yield .1
            if not session.owed:
                return outcome(True)
            try:
                if station.rig.dial() != dial:
                    return outcome(False, held='the dial was turned')
                result = listener.send(form, listener.channel, f'hz:{dial}',
                    Burst(identity.burst(), 48000), override=True, admit=admit)
            except (Refused, RigError, OSError, BurstInvalidated) as error:
                if (held := contact()) is not None:
                    return outcome(False, held=held)
                # A burst cut short once keyed may be sent again only if the key let go.
                unkeyed = isinstance(error, (Refused, RigBusy)) or session.line_state() is False
                return outcome(False, refused=str(error) if unkeyed else None)
            sent = result.end is not None and result.end > 0
            if sent:
                # One CW ID names the station for every mode that keyed here.
                for bridge in bridges.values():
                    other = bridge.session
                    if other is not None and other is not session and other.owed and other._tx_dial == dial:
                        other._identified(transmissions=other.client.transmission_count)
            return outcome(sent)

        #: The station's number for a call a session placed; a restarted session counts from one again.
        placed = {}

        def session_emit(kind, protocol, /, **fields):
            if kind == 'contact' and fields['how'] != 'incoming':
                # The listener logs who called us; a call we placed is known here.
                key = protocol, fields['n']
                if key not in placed:
                    listener.contacts += 1
                    placed[key] = listener.contacts
                log_contact({**fields, 'n': placed[key], 'protocol': protocol})
                if fields['ended_utc']:
                    del placed[key]
            fields.setdefault('mode', {'vara': 'VARAC', 'pactor': 'SAFECOM'}.get(protocol, protocol.upper()))
            air.event(kind, dict(fields, protocol=protocol))
            emit(kind, **fields)

        def follow_air(mode, bridge):
            """What the status line asks of `mode`'s modem."""
            if mode in ('aether', 'ion', 'mercury', 'data2g'):
                bridge.native.modem_told = bridge.told
                air.transfers[mode] = lambda: (bridge.native._modem.runtime.transfer if mode in ('aether', 'ion')
                                               else bridge.transfer, bridge.seconds)
            elif mode == 'vara':
                air.vara(lambda: runtime.transport)
            elif mode == 'ardop':
                air.ardop(lambda: station.lanes[mode])
            elif mode == 'pactor':
                air.ptc(station.lanes[mode].runtime, bridge.native.transmissions)

        def start_session(mode, bridge):
            here = listener.channel or channel
            settings = station.cfg.station
            if mode == 'pactor':
                if monitor.audio is None:
                    monitor.attach(station.audio)
                session = pchat.chat(link, plan(here, mode), say=say, mailbox=mailbox,
                    id_interval_s=settings.id_interval_s, id_reminder=settings.id_reminder,
                    emit=lambda kind, **fields: session_emit(kind, mode, **fields),
                    profile=profile, monitor=monitor, beacon_min=beacon_min,
                    band_tuner=tuner, retune=tuner, client_factory=bridge.factory,
                    transmissions=getattr(station, 'transmissions', None), **board)
                link.redial = bridge.redial
                bridge.native = session.host_bridge
                # The listener sets what the PTC answers, for every client on it.
                bridge.native.answers = lambda: True
                bridge.native.peer_idle = lambda: bridge.emit('idle', None)
                ptc_link = link
                # Another mode's contact rests it, as it rests the receivers.
                monitor.context = lambda: (listener.dial_hz if ptc_link.idle
                    and station.arbiter.last_contact_protocol in (None, mode) else None)
            else:
                client = bridge.factory()
                cap = listener.caps[mode]
                width = ((cap if mode in TYPED else int(cap[2:] if mode in VARA_HOSTS else cap[:-3])) if cap
                         else min(widths(mode), default=500))
                client.initialize(base_call(mycall), width)
                flow = Flow(client, tuner, band=here.band, channel=plan(here, mode), profile=dict(profile),
                            wire_profile=PROFILES[mode]() if mode in PROFILES else None)
                flow.dial = listener.dial_hz
                session = Session(client, flow, say=say, mailbox=mailbox, bandwidth=width,
                    id_interval_s=settings.id_interval_s, id_reminder=settings.id_reminder,
                    emit=lambda kind, **fields: session_emit(kind, mode, **fields),
                    beacon_min=beacon_min, band_tuner=tuner, **board)
                client.event = session.handle
            held.callback(session.parking.store.close)
            bridge.session, bridge.record = session, record_audio
            if operator.offered is None:
                operator.offered = session.offered
            session.operator, session.call_mode = operator, mode
            session.reporter, session.peers = reporter, peers
            if mode == 'js8':
                client.connect_timeout_s = 600
                bridge.native.station.silent = lambda: not operator.auto
                bridge.native.station.answers = lambda: bridge.native.auto and operator.auto
            if services is not None:
                session.offered = services
            session.board_entry = lambda: bridge.board
            session.id_enabled = settings.id_mode != 'none'
            session.keyer = lambda bandwidth, after_peer: identify(session)
            session.contact_elsewhere = lambda: (
                None if (owner := station.arbiter.contact_protocol) in (None, mode) else NAMES.get(owner, owner))
            if station.arbiter.identity is not None:
                session.station_identified = station.arbiter.identity.note_sent
                if mode == 'ardop':
                    def modem_id_sent():
                        core = bridge.native.modem.core
                        # A refusal leaves the frame queued for a retry.
                        pending = core.owes_identification and core._id_refusal is None
                        if not station.arbiter.identity.unnamed:
                            return True
                        return None if pending else False
                    session.modem_id_sent = modem_id_sent
            session.line_state = lambda: (station.rig.keyed if getattr(station.rig, 'asynchronous', False)
                                         else {'low': False, 'none': False, 'high': True}.get(station.rig.line_state))
            session.key_left = lambda: getattr(station.rig, 'key_left_s', None)
            session.heard = listener.heard
            if mode != 'vara':
                session.flow.received_retune_steps = linked_retune_adapter(
                    session, lambda hz, generation: tuner(hz, linked_mode=mode, generation=generation))
            if mode == 'vara':
                from hfmodem.contact.chat_session import received_retune_adapter
                def completed(dial):
                    # The host command lock is taken outside the modem owner's lock.
                    listener.set_vara_width(session.client.bandwidth, retune=True)
                    session.flow.received_tuned(dial)

                session.flow.received_retune_steps = received_retune_adapter(
                    runtime.owner, session.client, lambda hz: tuner(hz, at_owner=True),
                    lambda: session.line_state() is False,
                    completed=completed, quitting=lambda: session._quitting)
                ready = bridge.client.ready

                def drained(streams, timeout):
                    waiting = ready(streams, timeout)
                    with sink_lock:
                        sink.drain(bridge.client)
                    while not observations.empty():
                        kind, fields = observations.get_nowait()
                        session.diagnostic(kind, **fields)
                    return waiting
                bridge.client.ready = drained
            follow_air(mode, bridge)
            session.flow.state = State.MONITORING
            session.receiving = live.keys
            return Stack(mode, session)

        for mode, bridge in list(bridges.items()):
            try:
                live[mode] = start_session(mode, bridge)
            except Exception as error:
                say(f'{NAMES[mode]} did not start: {error}')
                abandon(mode)
        if not live:
            raise HostError('no chat protocol started')
        show_slots(slots, [stack.session for stack in live.values()])

        def released(incoming):
            bridges[incoming.mode].released(incoming)

        def seat(incoming):
            # A caller who asked for the BBS by SSID enters at once; one we greeted, or
            # who typed first, enters with the first line.
            bridges[incoming.mode].connected(incoming, 'line' if incoming.sensed or incoming.greeted
                                             else 'settled')

        def sensed(attribute):
            return any(stack.session._auto_answer and getattr(stack.session, attribute) for stack in live.values())

        def takes(mode):
            return operator.auto or (bridge := bridges.get(mode)) is not None and bridge.takes_calls()
        answering = [Service('chat', lambda incoming: bridges[incoming.mode].connected(incoming), released,
                             sensed=lambda: sensed('_auto_answer') or any(map(takes, live)), answers=takes)]
        if bbs_service is not None:
            answering.append(Service('bbs', seat, released,
                sensed=lambda: sensed('bbs_answer'), answers=lambda mode: operator.auto))
        for service in answering:
            listener.register(service)
            held.callback(listener.unregister, service)

        def start(mode):
            """A fresh stack for `mode` on the listener's channel; a failed station
            owner behind it is replaced first."""
            if mode in live:
                raise HostError(f'{mode} is running')
            bridge, own = Bridge(mode, base_call(mycall)), ExitStack()
            bridge.lost_audio = lost_audio
            owned[mode] = own
            try:
                if mode not in station.lanes:
                    station.add_lane(mode)
                    slots.read(station.lanes)
                starts[mode](bridge, own)
                # CHAT ON makes VARA listen, so it comes before the listener says what is answered.
                configure(mode, bridge)
                bridge.listener, bridges[mode] = listener, bridge
                listener.add(mode, bridge.host)
                live[mode] = start_session(mode, bridge)
                show_slots(slots, [stack.session for stack in live.values()])
            except BaseException:
                abandon(mode)
                raise
            return live[mode]

        def retire(mode, *, quit=False):
            """Retire `mode`'s stack and close its runtime. A failed runtime is not
            asked to close its link; what fails on the way is said, not raised. With `quit`
            the operator turned it off, and its lane goes too, with what it runs."""
            stack = live.pop(mode, None)
            if stack is not None:
                hand_slots(slots, stack.session, [other.session for other in live.values()])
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
            if quit:
                try:
                    if mode == 'pactor':
                        monitor.close()
                    station.drop_lane(mode)
                except Exception as error:
                    problems.append(error)
                slots.read(station.lanes)
            if stack is not None:
                stack.session._check_modem_id()
            for problem in problems:
                say(f'{NAMES[mode]} retirement: {problem}')

        def unready():
            """Why nothing may key yet, or None: the keying line reads low and the capture runs."""
            if getattr(station, 'state', None) == 'failed':
                return 'the station has failed'
            rig = station.rig
            if rig.keyed if getattr(rig, 'asynchronous', False) else rig.line_state not in ('low', 'none'):
                return 'the keying line is not verified low'
            try:
                station.audio.alive()
            except Exception as error:
                return f'the audio capture is not running ({error})'
            return None

        station.sessions.running(record.id)
        try:
            yield listener, list(live.values()), SimpleNamespace(start=start, retire=retire, unready=unready,
                                                                       starting=starting, air=air)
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
