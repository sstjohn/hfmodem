# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import dataclass
from typing import Callable

from . import mail_carriers as reports, wire_profile as wire


@dataclass(frozen=True)
class Mode:
    """What chat needs to know of a modem. Its transmit forms are in `chat_geometry`,
    and `station.listener_chat` starts it."""
    #: What a person calls it.
    name: str
    #: Its wire profile, and what its calling channels are named after.
    records: Callable[[], wire.WireProfile] | None
    #: A channel's slots where its plan does not say.
    slot_width_hz: int
    spacing_hz: int
    #: The widest form heard on its calling frequency.
    cf_widest: str
    #: The host command that holds the modem to each form, narrowest first.
    ceilings: tuple
    #: Whether it has a frame a beacon can go in, and one for a broadcast.
    beacons: bool = True
    broadcasts: bool = True
    #: The modes read in each of its channels' slots where the plan does not say.
    slot_modes: tuple = ('vara', 'ardop')
    announcements: tuple = ()
    rendered_beacon: bool = False
    levels: bool = False
    modem_id: bool = False
    mail_notices: bool = False
    up_only: bool = False
    route: str = ''
    typed: bool = False
    cq: bool = True
    connect_s: int = 90
    callback: bool = False
    calling_form: str = ''
    beacon_form: str = ''
    mount: Callable | None = None
    lane: type | None = None
    slots: bool = False
    heard: bool = False
    shared_beacon: bool = False
    drop_silent: bool = True
    hold_s: int = 120
    close_confirmed: bool = False
    speed: Callable | None = None
    legacy_slots = split_width = burst = progress = grid = False
    host_commands = ()
    vara_host = packet = fixed_width = False
    offset_hz = 0
    credit_id = False
    cq_error = broadcast_error = ''
    wait_s = 6
    width_command = 'BW{}'
    cap_command = '{}'

    def confirmed(self, b):
        return 0

    def owner(self, b, lane):
        return b.native.contact if self.mount else lane.runtime.contact

    def check_broadcast(self, b, text):
        b.native.check_broadcast(text)

    def broadcast(self, b, command, payload):
        from ..kestrel.ui import UIFrame
        frame = UIFrame.from_ax25(payload, command=command)
        b.admit('broadcast', lambda: b.native.broadcast(frame))

    def beacon(self, b, text):
        b.native.beacon(text)

    def command(self, b, text):
        b.host.command(text)

    def placed(self, b, line):
        return line

    def status(self, b, payload):
        return payload, True

    def follow(self, b, air, lane):
        pass

    def attach(self, b, operator, identity):
        pass

    def unread(self, b):
        return False

    def ceiling(self, channel, limit=None):
        from .chat_geometry import FORMS, fits
        for key, cap in reversed(self.ceilings):
            form = FORMS[key] if isinstance(key, str) else key
            if fits(channel, form) and (limit is None or form.nominal_hz <= limit):
                return cap

    @property
    def profile(self):
        return self.records().name if self.records else None

    def prepare(self, listener, channel, notice):
        return reports.prepare(listener, channel, self.announcements, notice)

    @property
    def kinds(self):
        return tuple(kind for kind, available in (
            ('cq', self.cq), ('beacon', self.beacons), ('broadcast', self.broadcasts)) if available)

    def form(self, kind, width):
        if self.beacon_form and kind == 'beacon':
            return self.beacon_form

        if kind != 'call' and self.calling_form:
            return self.calling_form
        if len(self.ceilings) == 1:
            return self.cf_widest
        for name, cap in self.ceilings:
            if cap in (f'BW{width}', f'{width}MAX'):
                return name
        raise ValueError(f'{self.name} has no {width} Hz form')


class TextHost(Mode):
    vara_host = True

    def beacon(self, b, text):
        b.native._modem.send_beacon(text, force=b.explicit)


class Vara(TextHost):
    legacy_slots = split_width = True
    offset_hz = 10
    host_commands = ('PUBLIC ON', 'CWID OFF', 'COMPRESSION TEXT', 'CHAT ON')

    def check_broadcast(self, b, text):
        pass

    def broadcast(self, b, command, payload):
        b.native.broadcast_submit(command, payload)

    def follow(self, b, air, lane):
        air.vara(lambda: lane.runtime.transport)


class Ptc(Mode):
    credit_id = True
    wait_s = 4
    cap_command = 'MYLEVEL {}'

    def form(self, kind, width):
        return 'p4-wide' if width == 4 else 'p3-wide' if width > 1 else 'p1-unproto-100'

    def follow(self, b, air, lane):
        air.ptc(lane.runtime, b.native.transmissions)


class Transfer(TextHost):
    progress = True
    wait_s = 8

    def confirmed(self, b):
        return b.transfer.confirmed if b.transfer else 0

    def transfer(self, b):
        return b.transfer

    def follow(self, b, air, lane):
        b.native.modem_told = b.told
        air.transfers[b.mode] = lambda: (self.transfer(b), b.seconds)


class Granted(Transfer):
    def beacon(self, b, text):
        grid = '' if text[3] == '-' else text[3:9]
        b.native._modem.send_beacon(text, force=b.explicit, grid=grid, chat=True)

    host_commands = ('CHAT ON',)
    wait_s = 6

    def confirmed(self, b):
        return b.native._modem.confirmed

    def transfer(self, b):
        return b.native._modem.runtime.transfer


class Ohf2800(Granted):
    credit_id = True

    def beacon(self, b, text):
        grid = '' if text[3] == '-' else text[3:9]
        b.native._modem.send_beacon(text, force=b.explicit, narrow=b.beacon_width() == 500,
                                    grid=grid, bbs=bool(ord(text[2]) & 8))

    def check_broadcast(self, b, text):
        pass

    def attach(self, b, operator, identity):
        from .peer import Peer
        introduce = b.client.introduce
        b.client.introduce = lambda call: (Peer(call, 'plain', 'utf-8') if b.native._modem.native_chat
                                           else introduce(call))


class Ion(Granted):
    wait_s = 10
    fixed_width = True


class Modem73(Granted):
    credit_id = fixed_width = True


class Data2g(Transfer):
    credit_id = True
    wait_s = 6

    def placed(self, b, line):
        b.host.routed('chat')
        return line

    def owner(self, b, lane):
        return lane.contact


class Js8(Mode):
    grid = fixed_width = True
    wait_s = 60
    cq_error = 'call CQ on JS8 with /js8 CQ CQ CQ'
    broadcast_error = 'a JS8 broadcast is a line to a group: /js8 @ALLCALL TEXT'

    def owner(self, b, lane):
        return lane.modem.contact

    def attach(self, b, operator, identity):
        b.native.station.silent = lambda: not operator.auto
        b.native.station.answers = lambda: b.native.auto and operator.auto


class Sitor(Mode):
    fixed_width = True
    wait_s = 10
    cq_error = 'SITOR-A has no CQ; name the station to call'

    def owner(self, b, lane):
        return lane.contact

    def unread(self, b):
        return b.native._heard


class Packet(TextHost):
    packet = credit_id = True
    wait_s = 4

    def owner(self, b, lane):
        return b.native.contact

    def command(self, b, text):
        verb = text.split()[0]
        if verb == 'VERSION':
            b.line(f'VERSION {self.name.upper()}')
            return
        try:
            b.host.command(text)
        except ValueError as error:
            b._refused(str(error))
        else:
            b.line('CLEANTXBUFFER OK' if verb == 'CLEANTXBUFFER' else 'OK')

class Ardop(Mode):
    grid = burst = credit_id = True
    width_command = 'ARQBW {}MAX'
    cap_command = 'ARQBW {}'

    def owner(self, b, lane):
        return lane.modem.contact

    def follow(self, b, air, lane):
        air.ardop(lambda: lane)

    def attach(self, b, operator, identity):
        if identity is None:
            return

        def sent():
            core = b.native.modem.core
            if not identity.unnamed:
                return True
            return None if core.owes_identification and core._id_refusal is None else False
        b.session.modem_id_sent = sent

    def check_broadcast(self, b, text):
        from ..besra.frame.frame import FRAMES
        from .pchat import envelope
        frame = next(fd for fd in FRAMES.values() if fd.name == self.calling_form + '.E')
        room = (frame.net_payload - len(envelope(3, b.mycall, 'ALL'))) // 4 * 3
        if len(text.encode()) > room:
            raise ValueError(f'an ARDOP broadcast is one FEC frame: at most {room} bytes of text')

    def broadcast(self, b, command, payload):
        from ..kestrel.tx.ui import packetize
        from ..kestrel.ui import UIFrame
        from .pchat import broadcast_payload
        frame = UIFrame.from_ax25(payload, command=command)
        b.admit('broadcast', lambda: self.fec(b, broadcast_payload(frame), len(packetize(frame)[1])))

    def beacon(self, b, text):
        from .pchat import beacon_payload
        self.fec(b, beacon_payload(text), identify=False)

    def fec(self, b, payload, packets=0, *, identify=True):
        b.fec = packets
        b.line('PENDING')
        b.listener.placing(b.mode, b.mycall)
        for command in ('FECMODE ' + self.calling_form, 'FECREPEATS 0', f'FECID {str(identify).upper()}'):
            b.host.command(command)
        b.host.write(payload)
        b.host.command('FECSEND TRUE')

    def command(self, b, text):
        from . import pchat
        from .vchat import HostError, status_letter
        words = text.split()
        verb = words[0]
        if verb.startswith('CQFRAME'):
            aux = '0' + status_letter(b.session.flow.services) if b.session is not None else '0A'
            self.fec(b, pchat.cq_payload(words[1], aux), identify=False)
        elif verb == 'CONNECT':
            b.host.command('ARQCALL ' + words[2] + ' 5')
        elif verb in ('DISCONNECT', 'ABORT'):
            b.placed = False         # the client ends this call itself
            b.host.command(verb)
        elif verb == 'CLEANTXBUFFER':
            b.host.command('PURGEBUFFER')
            b.line('CLEANTXBUFFER OK')
            return
        elif verb == 'VERSION':
            # The client's fence ahead of an ABORT, answered here in order with it.
            b.line('VERSION ARDOP')
            return
        else:
            raise HostError(f'unsupported CHAT over ARDOP command {verb}')
        b.line('OK')

    def placed(self, b, line):
        _, peer, width = line.split()
        return f'CONNECTED {b.mycall} {peer} {width}'

    def status(self, b, payload):
        from ..besra.burst.cipher import NOTICE
        if b.fec is not None and payload in ('PENDING', 'CANCELPENDING'):
            return           # an incoming call, not the frame we are sending
        if payload.split() == ['NEWSTATE', 'DISC'] and b.fec is not None:
            # Reported as the VARA host reports a keyed KISS job.
            for _ in range(b.fec):
                b.line('BITRATE (1) 100 bps TX')
            b.fec = None
            b.line('CANCELPENDING')
        if b.outgoing and payload.split() == ['NEWSTATE', 'ISS']:
            b.placed = True
        elif b.outgoing and b.placed and payload.split() == ['NEWSTATE', 'DISC']:
            # ARDOP says DISCONNECTED of a link only, never of a call that failed.
            b.outgoing = b.placed = False
            b.line('DISCONNECTED')
        if payload.startswith(('REJECTEDBUSY ', 'REJECTEDBW ')):
            why, call = payload.split()
            if b.outgoing:
                b.session.say(f'{self.name}: {call} refused the call: ' + (
                    'its channel is busy' if why == 'REJECTEDBUSY' else 'no common bandwidth'))
            return
        if payload.startswith(('TARGET ', 'NEWSTATE ', 'FEC', 'ARQBW ', 'MYCALL ', 'GRIDSQUARE ')):
            return payload, False
        if payload.startswith('FAULT '):
            b._refused(payload[len('FAULT '):])
            return
        if payload in ('PTT TRUE', 'PTT FALSE'):
            payload = 'PTT ' + ('ON' if payload.endswith('TRUE') else 'OFF')
        if payload in ('BUSY TRUE', 'BUSY FALSE'):
            payload = 'BUSY ' + ('ON' if payload.endswith('TRUE') else 'OFF')
        if payload.startswith(notice := 'STATUS ' + NOTICE):
            b.session.say(f'{self.name}: {payload[len(notice):]}')
            return
        return payload, True
