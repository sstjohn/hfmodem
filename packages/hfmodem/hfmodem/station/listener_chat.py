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
from hfmodem.contact import mail_carriers, pchat
from hfmodem.core.beacon_services import services, status_letter
from hfmodem.core.progress import Transfer, burst_seconds
from hfmodem.contact.chat_channels import MODES as CARRIED, widths
from hfmodem.contact.chat_geometry import FORMS, fits
from hfmodem.contact.chat_roam import NotYet, Stack
from hfmodem.contact.vchat import (Client, Flow, HostError, Identification, Occupied, Operator, Session, State,
                                  RETUNE_WAIT_S, Unlent, Unsupported, base_call, callsign, khz)
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rig import RigBusy, RigError
from hfmodem.kestrel.host.server import SessionState
from hfmodem.kestrel.ui import UIFrame
from .arbiter import IDENT_WAIT_S, Refused
from .listener import Burst, Host, HostSend, Listener, Service, TYPED, VARA_HOSTS


NAMES = {mode: one.name for mode, one in CARRIED.items()}
PROFILES = {mode: one.records for mode, one in CARRIED.items()}
#: How long a close waits for a disk that has stalled, once nothing can key.
SAVE_WAIT_S = 60.


def plan(channel, mode):
    return replace(channel, protocol=mode, profile=channel.profile_for(mode),
                   slots=channel.slot_dials if mode in VARA_HOSTS or CARRIED[mode].slots else (),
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


class Ear:
    """What the receiver hears of a linked peer, and a stop on the link's own keying while a dial is listened to."""

    def __init__(self, air, arbiter, mode, clear):
        self.quiet_s, self.data_within = air.quiet_s, air.data_within
        self._arbiter, self._mode = arbiter, mode
        #: Whether the last few seconds of the dial hold no one's signal.
        self.clear = clear

    def hush(self):
        self._arbiter.hush(self._mode)

    def speak(self):
        self._arbiter.speak(self._mode)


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


class _Port:

    def __init__(self, written):
        self.written, self.incoming = written, bytearray()

    def sendall(self, data):
        self.written(bytes(data))

    def recv(self, size):
        chunk = bytes(self.incoming[:size])
        del self.incoming[:size]
        return chunk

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
            return self._identified_frame(self.identity, f'{self.bridge.carrier.name} text', self.sequence)
        super()._line(raw)

    def set_bandwidth(self, bandwidth):
        if self.bridge.mode in TYPED:
            return
        if self.bridge.carrier.levels:
            return
        if bandwidth != self.bandwidth:
            if self.bridge.carrier.split_width:
                self.bridge.listener.set_vara_width(bandwidth)
                bandwidth = self.bridge.listener.vara_call_width
            else:
                listener = self.bridge.listener
                if self.bridge.carrier.mount or listener.config.answer_bw is not None:
                    cap = listener.caps.get(self.bridge.mode)
                    if not cap or bandwidth > int(cap.removeprefix('BW').removesuffix('MAX')):
                        raise Unsupported('bandwidth exceeds channel ceiling')
                self.bridge.host.command(self.bridge.carrier.width_command.format(bandwidth))
            self.bandwidth = bandwidth
            self.bridge.listener.warn(f'{self.bridge.mode}: bandwidth set to {bandwidth} Hz')

    @property
    def answer_max(self):
        return self.bridge.listener.vara_answer_max

    def check_broadcast(self, text):
        if not CARRIED[self.bridge.mode].broadcasts:
            raise ValueError(f'{self.bridge.carrier.name} carries no broadcast; name another mode')
        self.bridge.carrier.check_broadcast(self.bridge, text)

    def queued_kiss_steps(self, frame, *, cancelled=lambda: False, valid=lambda: True,
                          writing=lambda: None, written=lambda: None):
        ohf = self.bridge.mode == 'ohf2800'
        modem = self.bridge.native._modem if ohf else self.direct
        if not ohf and not self.bridge.carrier.mount:
            return (yield from super().queued_kiss_steps(frame, cancelled=cancelled, valid=valid, writing=writing, written=written))
        if cancelled() or not valid():
            raise InterruptedError('broadcast cancelled')
        writing()
        self._admit()
        self.bridge.admit('broadcast', lambda: modem.broadcast(frame.text if ohf else frame))
        written()
        while modem.sending:
            if cancelled() or not valid():
                if ohf:
                    modem.cancel_frame()
                raise InterruptedError('broadcast cancelled')
            yield .1
        if modem.failure:
            raise HostError(modem.failure)

    def send_beacon_steps(self, text, *, force):
        bridge = self.bridge
        if not bridge.carrier.rendered_beacon:
            if bridge.mode in ('ohf2800', 'aether') and text is None:
                text = f'20{status_letter(bridge.session.flow.services)}-{base_call(self.mycall)}'
                self._admit()
                yield from self._keyed_steps(lambda: bridge.beacon(text), 'beacon', 'beacon',
                                             timeout=20, retry=False, force=force)
                self._identified_frame(self.mycall, 'CHAT beacon', self.sequence)
                return
            yield from super().send_beacon_steps(text, force=force)
            return
        listener = bridge.listener
        channel = listener.channel
        call = base_call(self.mycall)
        text = text or f'20{status_letter(bridge.session.flow.services)}-{call}'
        body = b'CHAT ' + text.encode('ascii')
        if not mail_carriers.BEACON.fullmatch(body):
            raise Unsupported(f'{bridge.carrier.name} cannot carry this beacon')
        self._admit()
        tx = mail_carriers.prepare(listener, channel, bridge.carrier.announcements, beacon=body, call=call)
        if tx is None:
            raise Unsupported(f'no {bridge.carrier.name} beacon fits {channel.id} and the station limits')

        def admit():
            self._admit()
            if bridge.session.flow.cancelled:
                raise Unsupported('beacon cancelled')
            if (self.closed or listener.channel != channel or listener.dial_hz != (channel.calling_hz or channel.dial_hz)
                    or bridge.session.transmit_refusal or bridge.session._band_fault or self.connected
                    or not mail_carriers.in_filter(listener, tx.form)):
                raise Unsupported('station or channel changed')

        due = None
        if tx.slot_s:
            due = ((self.clock() + .4 - tx.start_s) // tx.slot_s + 1) * tx.slot_s + tx.start_s
        for index in range(len(tx.frames)):
            if due is not None:
                while due - self.clock() > .65:
                    admit()
                    yield .1
                if due - self.clock() < .2:
                    raise Unsupported('missed the JS8 slot')
            admit()
            try:
                mail_carriers.send(listener, channel, tx, index, due, admit, self.clock, beacon=True, force=force)
            except (Refused, BurstInvalidated, RigError, OSError) as error:
                raise Unsupported(str(error)) from error
            if due is not None:
                due += tx.slot_s
        self._identified_frame(self.identity, 'CHAT beacon', self.sequence)

    def cq_steps(self, command, *, timeout=20, retry=True):
        if not self.bridge.explicit or self.direct is not None:
            yield from super().cq_steps(command, timeout=timeout, retry=retry)
            return
        command = command.replace('CQFRAME ', 'CQFRAMEFORCE ', 1)
        sequence = yield from self._keyed_steps(lambda: self.request(command),
            'CQFRAMEFORCE', 'CQ', timeout=timeout, retry=False, force=True)
        self._identified_frame(command.split()[1], 'CQ frame', sequence)


class Bridge:
    def __init__(self, mode, mycall):
        self.mode, self.mycall = mode, mycall
        self.carrier = CARRIED[mode]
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
        self.command = _Port(self.commands)
        self.data = _Port(self.write)
        self.client = None
        self._shown = 0
        self._mercury_part = None
        self.reports = None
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
        return self.carrier.callback and session.accepts_callback(caller)

    def accept_caller(self, caller, called):
        if self.listener is None:
            return False
        if self.listener.away:
            return (caller, called) == self.listener.expected
        if self.listener.table.get(called) not in ('chat', 'sense'):
            return True
        return self.takes_calls(caller)

    def emit(self, kind, payload):
        self.events.put_nowait((kind, payload))

    def line(self, text):
        self.command.incoming.extend((text + '\r').encode('ascii', errors='replace'))

    def mount(self, station, authority, fence, own):
        self.native = self.carrier.mount(self, station.lanes[self.mode], authority, fence, own)

    def factory(self, *args, direct=None, **kwargs):
        self.client = ChatClient(self.command, self.data, ready=self.ready, clock=time.time,
                                 beacon_submit=self.beacon, broadcast_submit=self.broadcast)
        self.client.bridge = self
        self.client.direct = direct
        if direct is not None:
            self.client.place = self.place
            self.client.solicit = lambda call: self.admit('cq', lambda: direct.cq(call))
        self.client.reports_snr = self.mode in VARA_HOSTS
        self.client.connect_timeout_s = self.carrier.connect_s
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
        self._mercury_part = None
        if self.link is not None or self.outgoing:
            return
        while True:
            try:
                self.events.get_nowait()
            except queue.Empty:
                break
        self.command.incoming.clear()
        self.data.incoming.clear()
        if self.carrier.levels and self.native is not None:
            self.native.read()

    def place(self, peer):
        def start():
            self.listener.placing(self.mode, self.mycall)
            self.native.call(peer)
            self.outgoing, self.placed = True, False
        self.admit('call', start)

    def write(self, data):
        if self.link is not None:
            return self.link.write(data)
        if self.outgoing:
            return (self.host.reply or self.host.write)(data)
        # A writer thread may finish after its link has ended; its text goes nowhere.

    def link_busy(self):
        link = self.link
        if link is None and not self.outgoing:
            return True
        if link and (link.closed or link.data or link.queued):
            return True
        if self.carrier.unread(self):
            return True
        return bool(self.data.incoming or not self.events.empty() or self.host.receiving()
                    or self.host.in_flight() or self.host.ahead())

    def admit(self, kind, submit):
        listener, session = self.listener, self.session
        channel = listener.channel
        dial = session.flow.dial
        slot = next((n for n, hz in channel.slot_dials if hz == dial),
                    0 if dial == (channel.calling_hz or channel.dial_hz) else f'hz:{dial}')
        width = session.client.bandwidth
        if self.carrier.levels:
            if kind == 'call':
                self._call_dial = dial
                width = session.call_options[0] or listener.caps.get(self.mode) or 3
            else:
                width = 1
        if self.carrier.mount and not listener.caps.get(self.mode):
            raise Unsupported(f'{self.carrier.name} does not fit this channel')
        if kind == 'beacon' and self.mode == 'ohf2800':
            width = self.beacon_width()
        if self.mode == 'vara' and kind == 'cq' and getattr(session, 'intent', None) == 'beacon':
            width = 500
        form = self.carrier.form(kind, width)
        if self.carrier.levels and kind != 'call' and self.native:
            if self.native.lead_fits():
                form = 'robust-unproto'
            elif self.native.link.unproto_mode != '1':
                form = 'p1-unproto-200'
        if self.carrier.levels and width == 2 and listener.config.answer_bw is not None:
            form = 'p2'
        if kind == 'beacon' or getattr(session, 'intent', None) == 'beacon':
            base = FORMS[form] if isinstance(form, str) else form
            actual = mail_carriers.identified_form(base, listener.station.arbiter.identity, self.mycall)
            if not fits(channel, actual, dial_hz=dial):
                raise Unsupported(f'no {self.carrier.name} beacon fits {channel.id}')
            if actual is not base:
                form = actual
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

    def beacon_width(self):
        for choice in self.carrier.announcements:
            form = mail_carriers.identified_form(choice.form, self.listener.station.arbiter.identity, self.mycall)
            if fits(self.listener.channel, form, dial_hz=self.session.flow.dial) and mail_carriers.in_filter(self.listener, form):
                return form.nominal_hz
        raise Unsupported(f'no {self.carrier.name} beacon fits {self.listener.channel.id}')

    def beacon(self, text):
        if not CARRIED[self.mode].beacons:
            raise Unsupported(f'{self.carrier.name} has no beacon; /cq calls instead')
        self.admit('beacon', lambda: self.carrier.beacon(self, text))

    def broadcast(self, command, payload):
        if not self.carrier.broadcasts:
            raise Unsupported(self.carrier.broadcast_error or
                              f'{self.carrier.name} carries no broadcast; name another mode')
        self.carrier.broadcast(self, command, payload)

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
                if self.carrier.cq_error:
                    raise Unsupported(self.carrier.cq_error)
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
        self.carrier.command(self, text)

    def heard_beacon(self, call, grid, width, sn, status):
        self.emit('beacon', dict(call=call, slot=None, bw=width, sn=sn, at=0., grid=grid.upper(),
                                 status=status, beacon=True,
                                 offers=services(status) if status.startswith('2') else status))

    def group(self, source, body, sn=None):
        if match := mail_carriers.BEACON.fullmatch(body):
            status, grid, call = (part.decode() for part in match.groups())
            if source and call != source:
                return False
            self.heard_beacon(call, '' if grid == '-' else grid, self.client.bandwidth, sn, status)
        elif report := mail_carriers.parse(source, body):
            self.emit('gateway', (report, sn))
        else:
            return False
        return True

    def public_frame(self, data, sn):
        try:
            if self.mode == 'mercury':
                first, self._mercury_part = self._mercury_part, None
                if len(data) == 14 and data[0] == 0xe2:
                    self._mercury_part = time.monotonic(), data
                    return
                if len(data) == 14 and data[0] == 0xe3:
                    if not first or time.monotonic() - first[0] > 10:
                        return
                    head = first[1]
                    if head[1:3] != data[1:3] or data[1:3] != data[-2:]:
                        return
                    source, body = '', head[3:] + data[3:]
                else:
                    source, body = mail_carriers.mercury_body(data)
            elif self.mode == 'data2g':
                source, body = mail_carriers.unpack_call(data[:6]), data[6:]
            else:
                source, body = '', data
        except (IndexError, ValueError):
            return
        self.group(source, body, sn)

    def packet(self, frame):
        """A packet frame off the air: an unconnected one is a beacon, or a call to everyone."""
        if frame.control & 0xEF != 3:
            return
        to, source, *path = map(ax25_call, frame.addresses)
        if report := mail_carriers.ui(frame, source, to):
            self.emit('gateway', (report, None))
            return
        if to == 'ALL' and frame.pid == 0xf0 and frame.info.startswith(b'CHAT ') and self.group(source, frame.info):
            return
        via = ','.join(call + '*' * (raw[6] >> 7) for call, raw in zip(path, frame.addresses[2:]))
        text = ''.join(c if c.isprintable() else ' ' for c in frame.info.decode('utf-8', 'replace')).strip()
        aprs_log.note(self.mode, source, to, frame.info, via.replace(',', ', '))
        self.emit('ui', (source, via, text[:200]))

    def told(self, way, text):
        if way in ('chat', 'file', 'warn') and self.mode == 'ohf2800':
            self.emit('notice', text)
        if self.reports and ' ack=' in text:
            self.reports.put('receipt', protocol=self.mode, way=way, text=text)
        if way == 'tx':
            self.seconds = burst_seconds(text)

    def confirmed(self):
        return self.carrier.confirmed(self)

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
        if self.carrier.levels:
            self.native.pump()
        if self.carrier.levels or self.carrier.mount and hasattr(self.native, 'read'):
            for kind, payload in self.native.read():
                if kind == 'data':
                    self.emit(kind, payload)
                else:
                    for line in Client.status_lines(kind, payload):
                        self.emit('line', line)
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'delivered':
                self.told('rx', f'acknowledged ack={payload}')
                continue
            if kind == 'notice':
                if self.session is not None:
                    self.session.say(f'{self.carrier.name}: {payload}')
                continue
            if kind == 'broadcast':
                if self.session is not None and not self.listener.away:
                    self.session.broadcast.received(payload, dial=self.listener.dial_hz, mode=self.mode)
                continue
            if kind == 'gateway':
                notice, sn = payload
                if self.session is not None and not self.listener.away:
                    self.session.gateways.receive(notice.call, 'ALL', notice.text().encode(), self.mode,
                                                  self.listener.dial_hz, self.session.say, sn=sn)
                continue
            if self.listener is not None and self.listener.away:
                if kind == 'contact':
                    self.contact = payload
                else:
                    yield kind, payload
                continue
            if self.carrier.progress:
                self._progress(kind, payload)
            if kind == 'data':
                if self.outgoing:
                    self.data.incoming.extend(payload)
                else:
                    yield kind, payload
            elif kind == 'fault' and payload == 'BURST DIGEST MISMATCH':
                self.session.say(f'{self.carrier.name}: the two ends disagree about the bytes '
                                 'this contact carried (BURST DIGEST MISMATCH)')
            elif kind == 'fault':
                raise HostError('FAULT ' + payload)
            elif kind == 'contact':
                self.contact = payload
            elif kind == 'refused':
                if self.session is not None:
                    self.session.say(f'{self.carrier.name}: a frame was not sent: {payload}')
            elif kind != 'line':
                yield kind, payload
            elif payload.startswith('CONNECTED '):
                if self.outgoing:
                    self.listener.accepted_width(self.mode, payload.split()[-1])
                    self.line(self.carrier.placed(self, payload))
                else:
                    yield 'line', payload
            else:
                if payload == 'DISCONNECTED':
                    self.outgoing, self.link = False, None
                if status := self.carrier.status(self, payload):
                    payload, forward = status
                    if not payload.startswith('CQFRAME '):
                        yield 'line', payload
                    if forward:
                        self.line(payload)

    def _refused(self, reason):
        """A command or transmission the modem declined, its stack still running."""
        self.session.say(f'{self.carrier.name}: {reason}')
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
        if self.session is not None and self.mode not in ('vara', 'pactor'):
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
            if kind in ('answer_late', 'peer_heard', 'receive_late'):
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

        def report_js8(bridge, message):
            if listener is None or message.begun < listener.dialled_at:
                return
            handled = (message.whole and message.call and message.to == '@ALLCALL'
                       and bridge.group(message.call, message.text.encode(), message.snr_db))
            if reporter is None:
                return handled
            from hfmodem.harrier.station_runtime import js8_spot
            if (told := js8_spot(message, listener.dial_hz)) is not None:
                reporter.offer(told)
            return handled

        def start_js8(js8, own):
            from .js8_host import Js8Host
            from hfmodem.harrier.js8_station import Inbox
            lane = station.lanes['js8']
            lane.restart()
            js8.native = Js8Host(lane.modem, js8.emit, say=air.notice, report=lambda message: report_js8(js8, message))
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
            link.narrow_unproto = lambda: setattr(served.server.runtime.host, 'unproto_robust', False)
            link.heard_baud = lambda: getattr(served.server.runtime.host, 'heard_baud', None)
            own.callback(link.client.close)
            link.open(idle=True)
            link.answer(operator.auto and station.cfg.listener.answer_bw is None)
            own.callback(link.hang_up)
            owner = station.lanes['pactor'].runtime
            attached = (owner, owner.served)
            ptc_link = link

            def ptc_command(command):
                name, _, value = command.partition(' ')
                if name in ('D', 'DISCONNECT'):
                    return ptc_link.disconnect()
                if name == 'CONNECT':
                    return ptc.native.call(value.split()[-1])
                if name == 'ABORT':
                    return ptc.native.close(abort=True)
                if name == 'MYLEVEL' and station.cfg.listener.answer_bw is not None:
                    return ptc_link.answer_level(int(value), owner)
                answer = ptc_link._ask(f'#{name} {value}')
                if answer.code == FAIL:
                    raise HostError(answer.text)
                if name == 'MYLEVEL':
                    ptc_link.mylevel = int(value)
                elif name == 'MYCALL':
                    ptc_link.mycall = value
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

            def datagram(message, sn):
                if report := mail_carriers.datagram(message):
                    bridge.emit('gateway', (report, sn))
            bridge.native.modem_datagram = datagram
            if bridge.mode == 'ohf2800':
                modem.chat_beacon = bridge.heard_beacon
            else:
                bridge.native.modem_beacon = bridge.heard_beacon
            bridge.native.modem_group = bridge.group
            bridge.native.modem_public_frame = bridge.public_frame
            streams = {}
            if bridge.mode in ('ohf2800', 'modem73'):
                modem.fault = lambda text: bridge.emit('fault', text)
                modem.notice = lambda text: bridge.emit('refused', text)
            if bridge.mode == 'ohf2800':
                streams = dict(routed=modem.routed, mail_banner=modem.mail_banner)
                from ..kestrel.broadcast import Broadcast
                runtime.downloads = mailbox.root / 'downloads'
                bridge.native.modem_public = lambda call, text: bridge.emit(
                    'broadcast', Broadcast(1, call, 'ALL', text.encode()))
            own.callback(bridge.native.close)
            modem.start(bridge.native)
            bridge.host = Host(bridge.native._dispatch, bridge.receive, retuned=bridge.retuned,
                               write=modem.transmit, room=lambda: modem.room, clear=modem.clean_tx_buffer,
                               confirmed=bridge.confirmed, in_flight=bridge.in_flight,
                               ahead=lambda: modem.ahead, engaged=engaged(bridge.native), **streams)

        def start_mercury(mercury, own):
            if not station.lanes['mercury'].revive():
                raise NotYet('it is starting')
            owner = station.lanes['mercury'].runtime
            attachment = owner.attach(authority=record.authority, fence=fence)
            mercury.native = PrivateSession(
                _Sink(lambda data: mercury.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: mercury.emit('data', bytes(data))), attachment, fence=fence)
            own.callback(mercury.native.close)
            mercury.native.modem_public_frame = mercury.public_frame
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
            modem = lane.modem_factory(authority=record.authority, fence=fence)
            bridge.native = PrivateSession(
                _Sink(lambda data: bridge.emit('line', data.decode('ascii').rstrip('\r'))),
                _Sink(lambda data: bridge.emit('data', bytes(data))), modem, fence=fence)
            bridge.native.modem_peer_idle = lambda: bridge.emit('idle', None)
            bridge.native.modem_public_frame = bridge.public_frame
            bridge.native.modem_warning = say
            own.callback(bridge.native.close)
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
            attachment.host.told = packet.told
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
            from .sitor_host import Collective, SitorHost
            lane = station.lanes['sitor']
            sitor.native = SitorHost(lane.attach(authority=record.authority, fence=fence,
                                                 on_ptt=lambda on: sitor.native.ptt(on)), sitor.emit, say=air.notice)
            lane.start()
            own.callback(lane.halt)

            def collective(line):
                with suppress(ValueError, UnicodeError):
                    sitor.group(*mail_carriers.telex(line))

            sitor.host = Host(sitor.native.command, sitor.receive, retuned=sitor.retuned, write=sitor.native.write,
                              collective=Collective(collective),
                              receiving=lambda: sitor.native.receiving,
                              engaged=lambda: sitor.native.link.linked,
                              clear=lambda: sitor.native.command('CLEANTXBUFFER'))

        starts = {'vara': start_vara, 'ardop': start_ardop, 'mercury': start_mercury, 'data2g': start_data2g,
                   'aether': start_granted, 'ion': start_granted, 'ohf2800': start_granted,
                   'modem73': start_granted, 'js8': start_js8,
                   'rpr': start_packet, 'packet': start_packet, 'sitor': start_sitor,
                  'pactor': start_pactor}

        def mount(bridge, own):
            bridge.mount(station, record.authority, fence, own)

        starts.update(dict.fromkeys((m for m, one in CARRIED.items() if one.mount), mount))

        def configure(bridge):
            for command in bridge.carrier.host_commands:
                bridge.host.command(command)
            if bridge.carrier.grid and profile.get('LOC'):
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
                    say(f'{CARRIED[mode].name} left something open: {error}')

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
                    configure(bridge)
                except NotYet:
                    abandon(mode)
                    continue
                except Exception as error:
                    say(f'{CARRIED[mode].name} did not start: {error}')
                    abandon(mode)
                else:
                    bridges[mode] = bridge
                starting.remove(mode)
            if not bridges:
                time.sleep(.05)
        if not bridges:
            raise HostError('no chat protocol started')
        bridges = {mode: bridges[mode] for mode in CARRIED if mode in bridges}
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
            owner = station.arbiter.contact_protocol
            if contact and contact.token is not None and owner in listener.hosts and CARRIED[owner].split_width:
                hold = lambda: station.arbiter.try_contact_hold(owner, contact.token,
                    authority=record.authority, fence=modem.control_fence, paused=lambda: at_owner or runtime.paused)
            elif linked_mode is not None:
                lane = station.lanes[linked_mode]
                linked_contact = CARRIED[linked_mode].owner(bridges[linked_mode], lane)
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
                    if bridge.carrier.split_width:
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
                if CARRIED[protocol].credit_id and not identity.unnamed:
                    return outcome(True)
                hold = identity.hold
                if hold is not budgeted and session._id_deadline is not None and hasattr(hold, 'deadline'):
                    budgeted = hold
                    left = (hold.deadline - station.audio.samples) / CARD_RATE_HZ
                    if left > 0:
                        session._id_deadline = max(session._id_deadline, clock() + left + 1.)
                if CARRIED[protocol].burst and identity.ardop_wait_s:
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

        def start_session(mode, bridge):
            here = listener.channel or channel
            settings = station.cfg.station
            if bridge.carrier.levels:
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
                bridge.native.limit_unproto(session.flow, station.arbiter.identity)
                bridge.native.peer_idle = lambda: bridge.emit('idle', None)
                ptc_link = link
                # Another mode's contact rests it, as it rests the receivers.
                monitor.context = lambda: (listener.dial_hz if (ptc_link.idle or session.peer_unread)
                    and station.arbiter.last_contact_protocol in (None, mode) else None)
            else:
                client = bridge.factory(direct=bridge.native if bridge.carrier.mount else None)
                cap = listener.caps[mode]
                width = (int(str(cap).removeprefix('BW').removesuffix('MAX')) if cap
                         else min(widths(mode), default=500))
                client.initialize(base_call(mycall), width)
                flow = Flow(client, tuner, band=here.band, channel=plan(here, mode), profile=dict(profile),
                            wire_profile=bridge.carrier.records())
                flow.dial = listener.dial_hz
                session = Session(client, flow, say=say, mailbox=mailbox, bandwidth=width,
                    id_interval_s=settings.id_interval_s, id_reminder=settings.id_reminder,
                    emit=lambda kind, **fields: session_emit(kind, mode, **fields),
                    beacon_min=beacon_min, band_tuner=tuner, **board)
                client.event = session.handle
            held.callback(session.parking.store.close)
            session.link.confirmed = bridge.host.confirmed
            bridge.session, bridge.record = session, record_audio
            if operator.offered is None:
                operator.offered = session.offered
            session.operator, session.call_mode = operator, mode
            session.reporter, session.peers = reporter, peers
            bridge.carrier.attach(bridge, operator, station.arbiter.identity)
            if services is not None:
                session.offered = services
            session.board_entry = lambda: bridge.board
            session.bbs.link_busy = bridge.link_busy
            session.id_enabled = settings.id_mode != 'none'
            session.keyer = lambda bandwidth, after_peer: identify(session)
            session.contact_elsewhere = lambda: (
                None if (owner := station.arbiter.contact_protocol) in (None, mode) else NAMES.get(owner, owner))
            if station.arbiter.identity is not None:
                session.station_identified = station.arbiter.identity.note_sent
            session.line_state = lambda: (station.rig.keyed if getattr(station.rig, 'asynchronous', False)
                                         else {'low': False, 'none': False, 'high': True}.get(station.rig.line_state))
            session.key_left = lambda: getattr(station.rig, 'key_left_s', None)
            session.heard = listener.heard
            if bridge.carrier.heard:
                listener.broadcast = lambda via, message: session.broadcast.received(
                    message, dial=listener.dial_hz, mode=via)
            if not bridge.carrier.split_width:
                session.flow.received_retune_steps = linked_retune_adapter(
                    session, lambda hz, generation: tuner(hz, linked_mode=mode, generation=generation))
            else:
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
                        sink.drain(bridge.client, lambda: bool(bridge.command.incoming)
                                   or not bridge.events.empty())
                    while not observations.empty():
                        kind, fields = observations.get_nowait()
                        session.diagnostic(kind, **fields)
                    return waiting
                bridge.client.ready = drained
            bridge.reports = air.bursts
            bridge.carrier.follow(bridge, air, station.lanes[mode])
            session.peer_air, session.say = air, air.notice
            if session.flow.wire_profile.accept_before_move:
                session.flow.ear = Ear(air, station.arbiter, mode, lambda: listener.occupied(FORMS[
                    bridge.carrier.form('call', session.client.bandwidth)]) is None)
            session.flow.state = State.MONITORING
            session.receiving = live.keys
            return Stack(mode, session)

        for mode, bridge in list(bridges.items()):
            try:
                live[mode] = start_session(mode, bridge)
            except Exception as error:
                say(f'{CARRIED[mode].name} did not start: {error}')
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
            def available():
                return getattr(bbs_service.core, 'available', True)

            answering.append(Service('bbs', seat, released,
                sensed=lambda: available() and sensed('bbs_answer'), answers=lambda mode: available() and operator.auto))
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
                configure(bridge)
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
                    if CARRIED[mode].levels:
                        monitor.close()
                    station.drop_lane(mode)
                except Exception as error:
                    problems.append(error)
                slots.read(station.lanes)
            if stack is not None:
                stack.session._check_modem_id()
            for problem in problems:
                say(f'{CARRIED[mode].name} retirement: {problem}')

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
                                                                       starting=starting, air=air, record=record_audio)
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
