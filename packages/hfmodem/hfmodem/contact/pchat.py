# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""PACTOR chat over the station PTC: VARA chat records on PACTOR links, P1 unproto calling.

A call on the calling dial is a Robust Connect, as PACTOR chat stations place them
there, unless capped at P1; anywhere else it is the ordinary P1 call that
upgrades to P3. The operator may name the variant and cap the level of one
call (`/call CALL p1 normal`). The PTC answers both kinds wherever it listens, at its default
CONType 3 [6.23].

The PTC host owns the link: the call, the P3 upgrade, ISS/IRS changeover
(`PDUPLEX 1`) and the caller announcement that identifies us at setup.
`PtcVaraHost` gives the VARA chat Session this link, and `chat` builds that
session on a saved PACTOR channel. Its counted records carry chat, service
announcements and linked QSY exchanges.
"""
from __future__ import annotations

import base64
import json
import re
import time

from hfhost.ptc import DATA, FAIL, LINK, MSG, OK, Deframer, Packet, PtcError

from ..bbs.frontends.ptc import setup
from ..core.band import centre_hz
from ..shrike.pchat_unproto import Envelope, Parser, envelope
from ..shrike.spec import STATUS_QRT
from .vchat import BEACON_MIN, BEACON_TEXT, VARIANTS, Client, HostError, Unsupported, status_letter
from .wire_profile import PchatWireProfile

CHANNEL = 31
#: The PACTOR chat calling dials (USB).
CALLING_HZ = {160: 1_980_000, 80: 3_610_000, 60: 5_360_000, 40: 7_120_000, 20: 14_120_000,
              17: 18_115_000, 15: 21_115_000, 12: 24_935_000, 10: 28_305_000, 6: 50_350_000}
#: How long the opening line waits for P3. A callee that grants P3 does so at once;
#: one that does not leaves the link in P1 until payload invites the upgrade, and
#: the opening line is that payload.
OPENING_HOLD_S = 10


def beacon_payload(text):
    match = BEACON_TEXT.fullmatch(text.strip())
    if match is None:
        raise ValueError('not a VARA chat beacon')
    status, grid, call = match.groups()
    # PACTOR chat beacons carry the locator in capitals; RUP frames no other.
    return envelope(1, call, status[1:], grid.upper())


def cq_payload(call, aux='0A'):
    base, sep, slot = call.rpartition('-')
    return envelope(1, base, aux) if sep and slot == '9' else envelope(2, call)


def broadcast_payload(frame):
    """A UI frame's broadcast or message as its type-3 envelope: sender, recipient, base64 body."""
    return envelope(3, frame.source, frame.destination, base64.b64encode(frame.info).decode('ascii'))


class PtcLink:
    """The station PTC's PACTOR channel; every host action is one serialized exchange.

    It places and takes calls, carries their bytes, and sends P1 unproto. Bytes
    that arrive with no link up are unproto heard by the PTC's listen mode.
    """
    disconnect_s = 30
    #: 256-byte chunks the host may hold unsent or unacknowledged before we write more.
    window = 2
    #: PTC hostmode reports PACTOR and speed levels, never a signal-to-noise ratio.
    snr = None
    #: Unproto mode 1: PACTOR-1, 100 Bd FSK, as every heard PACTOR chat envelope.
    unproto_mode = '1'
    #: The MYLevel `setup` leaves; a call capped below it restores it once its link ends.
    mylevel = 3
    #: The baud of the unproto the PTC last heard, where the station's own PTC says.
    heard_baud = staticmethod(lambda: None)
    #: The longest unproto job the station's own PTC keys, in seconds; None with no known limit.
    unproto_max_s = staticmethod(lambda: None)

    def __init__(self, client, mycall, *, clock=time.monotonic, robust_calls=True, max_level=4):
        self.client, self.mycall, self.clock = client, mycall, clock
        #: Whether the PTC behind `client` places Robust Connects; the station's own does not.
        self.robust_calls = robust_calls
        #: The highest level a call through that PTC can reach.
        self.max_level = max_level
        self.outbox = bytearray()
        self.peer = None
        self.called = None
        self.connected = self.sending = False
        self.not_sent = None
        self.closing = None
        self.level = 0
        #: The commands that put back what this call changed, once its link ends.
        self._restore = []
        #: The PTC's status reads PACTOR-ARQ: it is setting up or holding a link.
        self.arq = False
        self._tearing_down = False
        self.disconnect_reason = None
        #: The link's L state reads setup again: its upgrade has no answer, so text cannot move.
        self.setting_up = False

    def _ask(self, text, channel=CHANNEL):
        self.client.stream.deadline = time.monotonic() + 2
        response = self.client.ask(text, channel=channel)
        if response.channel != channel or response.code == FAIL:
            raise PtcError(f'{text}: {response.text or response.code}')
        return response

    def _status(self):
        status = self._ask('G3', 254)
        if status.code == DATA and len(status.data) == 4:
            self.level = status.data[1]
            self.arq = (status.data[0] >> 4) & 7 == 0b010
            if not self.arq:
                self._tearing_down = False

    def _state(self):
        self.client.stream.deadline = time.monotonic() + 2
        return self.client.status()

    def _unproto_on(self):
        """The status byte says PACTOR-FEC while an unproto job is on [6.90]."""
        status = self._ask('G0', 254)
        return bool(status.code == DATA and status.data and (status.data[0] >> 4) & 7 == 0b100)

    def _busy(self):
        link = self._state()
        return bool(link.state or link.unsent or link.unacked) or self._unproto_on()

    @property
    def idle(self):
        return self.peer is None and not self.sending

    @property
    def answering(self):
        """The PTC is answering a call that is not yet a link of ours."""
        return self.idle and self.arq and not self._tearing_down

    def open(self, *, idle=False):
        setup(self.client, self.mycall, idle=idle)

    def call(self, peer, *, variant='normal', level=None, type4=False):
        """`C %PEER` is a Robust Connect and `C !PEER` a Longpath one, in hostmode as at the
        terminal [6.22.2]. A `level` caps this link through MYLevel, sent as BPQ32 sends it."""
        if not self.idle:
            raise PtcError('the PTC channel is busy')
        if level is not None and level != self.mylevel:
            self._for_this_call(f'#MYL {level}', f'#MYL {self.mylevel}')
        if type4:
            # EXPERIMENT KNOB for the NC3Z A/B, to be removed or adopted after it:
            # the P3 entry declares data type 4 (PMC German, 0x12), as KJ5XF's stock entry does.
            self._for_this_call('#ENTRYT 4', '#ENTRYT 6')
        try:
            self.disconnect_reason = None
            self._ask(f'C {_OPERATOR[variant]}{peer}')
        except PtcError:
            self._uncap()
            raise
        self.peer = peer

    def _for_this_call(self, command, restore):
        self._ask(command)
        self._restore.append(restore)

    def _uncap(self):
        while self._restore:
            self._ask(self._restore.pop())

    def unproto(self, payload, copies=2):
        """Send `payload` as one P1 unproto job, `copies` of each field (the PTC default is 2 [6.100]);
        `poll` reports ('sent', None) once the PTC keyed it and is idle again, or ('not sent', reason)
        when the job ended without keying."""
        if not self.idle:
            raise PtcError('unproto requires an idle PTC channel')
        self._ask(f'U {self.unproto_mode}*{copies}')
        self.sending, self.not_sent = True, None
        try:
            self.client.stream.deadline = time.monotonic() + 2
            if self.client.exchange(Packet(CHANNEL, False, payload)).code != OK:
                raise PtcError('PTC did not accept the unproto payload')
            self._ask('D')
        except BaseException:
            try:
                self._ask('DD')
                self.sending = False
            except PtcError:
                pass            # still sending: hang_up repeats D and DD
            raise

    def write(self, payload):
        if not self.connected or self.closing is not None:
            raise PtcError('text requires a connected link')
        if len(self.outbox) + len(payload) > 65536:
            raise PtcError('transmit queue full')
        self.outbox.extend(payload)

    def disconnect(self):
        if self.closing is None and self.peer is not None:
            self.outbox.clear()
            self.closing = self.clock() + self.disconnect_s
            self._ask('D')

    def hold_calls(self):
        """Take no calls for the next ten seconds: SCS's scanner hold [%W0].
        True once the PTC is in it, so the rig may move."""
        return self._ask('%W0').text == '1'

    def release_calls(self):
        """Take calls again [%W1]."""
        self._ask('%W1')

    def answer(self, on):
        """Whether the PTC answers calls: CONType 3, both kinds, or 0, none. It still hears and calls."""
        self._ask(f'#CONTYPE {3 if on else 0}')

    @property
    def busy(self):
        """A link, or an unproto job, is up on the PTC."""
        return self._busy()

    @property
    def holds_link(self):
        """The PTC's status shows a link, whether or not it ever reported one."""
        return not self.sending and bool(self._state().state)

    def abort(self):
        if not self.idle:
            self.outbox.clear()
            self._ask('DD')
            if self.sending:
                self.not_sent = self.not_sent or 'aborted'

    def _ended(self):
        self._tearing_down = True
        self.outbox.clear()
        self.peer, self.connected, self.sending, self.closing, self.level = None, False, False, None, 0
        self.setting_up = False
        self.called = None
        self._uncap()

    def hang_up(self, *, wait=lambda: time.sleep(.05), abort=False):
        """Leave no link up, however the session ended: `D`, then `DD` past the deadline.
        With `abort`, `DD` at once: a link nobody announced has no peer to say goodbye to."""
        self.outbox.clear()
        # A reaction left unread by an interrupted exchange would answer the D.
        try:
            self.client.poll(timeout=.1)
        except (PtcError, OSError):
            pass
        self.client.deframer = Deframer()
        for command, seconds in (('D', self.disconnect_s), ('DD', 5))[abort:]:
            try:
                if not self.sending and not self._busy():
                    break
                self._ask(command)
                end = self.clock() + seconds
                while self.clock() < end and self._busy():
                    wait()
                self.sending = False
            except PtcError:
                continue
        if self._busy():
            raise PtcError('link or unproto still up after D and DD')
        self._ended()

    def poll(self):
        """Events since the last poll: ('connected', call), ('data', bytes), ('unproto', bytes),
        ('link', text), ('down', reason), and ('sent', None) or ('not sent', reason) once an
        unproto job is done. The PTC posts a refusal before it leaves the job, so a job seen
        ended here has its refusal in this same poll."""
        events = []
        ended = self.sending and not self._unproto_on()
        pending = self._ask('G', 255)
        if pending.code != MSG:
            raise PtcError('invalid general poll')
        for entry in pending.data:
            if entry - 1 == 254:
                self._status()
            elif entry - 1 == CHANNEL:
                while (response := self._ask('G')).code != OK:
                    if response.code == DATA:
                        events.append(('data' if self.connected else 'unproto', bytes(response.data)))
                    elif response.code == LINK:
                        if ': capture fault: ' in response.text:
                            self.disconnect_reason = response.text.split(': capture fault: ', 1)[1]
                        match = re.fullmatch(rf'\({CHANNEL}\) CONNECTED to ([A-Z0-9/-]+)(?: via ([A-Z0-9/-]+))?', response.text)
                        refused = re.fullmatch(rf'\({CHANNEL}\) UNPROTO NOT SENT: (.*)', response.text)
                        if refused and self.sending:
                            self.not_sent = refused[1]
                        elif match and not self.sending:
                            self.disconnect_reason = None
                            self._tearing_down = False
                            self.connected = True
                            self.called = match[2] or self.mycall
                            self.peer = self.peer or match[1]
                            events.append(('connected', match[1]))
                        else:
                            events.append(('link', response.text))
        if ended:
            reason, self.not_sent = self.not_sent, None
            self._ended()
            events.append(('not sent', reason) if reason else ('sent', None))
        if self.connected and self.level < 3:
            self._status()
        if self.sending:
            return events
        link = self._state()
        if link.state == 1:  # a fresh acquisition, rather than retained ARQ status
            self._tearing_down = False
        self.setting_up = self.connected and link.state == 1
        if link.state == 0 and not link.link_events and not link.unsent and not link.unacked:
            if self.peer is not None:
                self._ended()
                events.append(('down', 'link disconnected'))
        elif self.closing is not None and self.clock() >= self.closing:
            self._ask('DD')
            self.closing = None
        elif self.connected and self.closing is None and self.outbox and link.unsent + link.unacked < self.window:
            chunk = bytes(self.outbox[:256])
            self.client.stream.deadline = time.monotonic() + 2
            if self.client.exchange(Packet(CHANNEL, False, chunk)).code != OK:
                raise PtcError('PTC did not accept payload')
            del self.outbox[:len(chunk)]
        return events

    def clear(self):
        """Drop what the peer has not been sent, ours and the PTC's own."""
        self.outbox.clear()
        self._ask('%C')

    @property
    def queued(self):
        """Bytes not yet acknowledged by the peer, as far as the host shows: ours plus its unsent and unacknowledged chunks."""
        link = self._state()
        return len(self.outbox) + 256 * (link.unsent + link.unacked)


_OPERATOR = {'normal': '', 'robust': '%', 'longpath': '!'}
_CONTROL = {'BREAK-IN': 'changeover request', 'SPEED-UP': 'speed-up request', 'CYCLE-TOG': 'cycle toggle',
            'ACK': 'acknowledge', 'REQ': 'repeat request'}
_P1_CONTROL = {1: 'acknowledge', 2: 'acknowledge', 3: 'changeover request', 4: 'speed change'}
_UPGRADE = {'0x59A': 'P3 upgrade grant', '0x6A9': 'P2 upgrade grant'}
_UNPROTO = {b'1': 'beacon', b'2': 'CQ', b'3': 'broadcast'}
_OUTCOMES = {'sent': 'sent', 'dry_run': 'dry run, not keyed', 'late': 'keyed late', 'interrupted': 'interrupted',
             'unconfirmed': 'sent, key not confirmed'}


def _control(meaning):
    if match := re.fullmatch(r'ACK seq=(\d+)', meaning):
        return f'ACK of pkt {match[1]}'
    if match := re.fullmatch(r'REPEAT/await seq=(\d+)', meaning):
        return f'repeat request, awaiting pkt {match[1]}'
    return _CONTROL.get(meaning, meaning)


class Transmissions:
    """The PTC's transmissions, one line each, for `/verbose`: what was keyed, why, and how it went.

    `records` is the station's deque, appended on the keying and link threads
    and drained here on the console's. A run of identical misses is one line
    once it ends. A CW ID sent with the line read back low goes to `identified`
    with its call. Each packet received carries what reached the host from it;
    a run of idle ones is a line when it starts and a count once it ends: at
    the next packet that carries text, IDLE_QUIET_S without one, or `flush`.
    A record whose outcome is `heard` is a word the link setup read from the peer.
    """
    QUIET_S = 2
    IDLE_QUIET_S = 8

    def __init__(self, records, *, peer=lambda: None, clock=time.monotonic, identified=lambda call: None):
        self.records, self.peer, self.clock, self.identified = records, peer, clock, identified
        #: What the next P1 unproto job carries.
        self.unproto = 'unproto'
        self._run = None
        self._idle = None

    def explain(self, label):
        """What a burst label keyed and why, with its level and speed."""
        peer = self.peer() or 'the peer'
        if match := re.match(r'connect->(\S+)', label):
            return f'call to {match[1]} (P1 100 Bd)'
        if match := re.match(r'(0x59A|0x6A9) ', label):
            return f'{_UPGRADE[match[1]]} (P1 {match[1]})'
        if match := re.match(r'P1 CS(\d)', label):
            return f'{_P1_CONTROL[int(match[1])]} (P1 CS{match[1]})'
        if match := re.match(r'P1 (pkt|BREAK-IN )#(\d+) (\d+)Bd (\d+)B(.*)', label):
            kind, count, baud, size, flags = match.groups()
            if 'QRT' in flags.split():
                return f'QRT to {peer} (disconnect, P1 {baud} Bd)'
            what = 'break-in' if kind != 'pkt' else 'changeover request' if 'BK' in flags.split() else 'data'
            return f'{what} pkt {count}, {size} B (P1 {baud} Bd)'
        if match := re.match(r'(?:(RUP|robust lead) \S+ \+ )?P1 unproto (\d+)Bd x(\d+) (\d+)B', label):
            lead, baud, copies, size = match.groups()
            return f'{self.unproto}, {size} B x{copies} ({lead + " + " if lead else ""}P1 unproto {baud} Bd)'
        if match := re.match(r'SL(\d) ENTRY', label):
            return f'P3 entry SL{match[1]} (upgrade)'
        if label.startswith('P4 SL1 CHIRP ENTRY'):
            return 'P4 entry SL1 (upgrade)'
        if match := re.match(r'SL(\d)( LONG)? pkt (\d+)B status=0x([0-9a-f]{2})', label):
            level, long, size, status = match.groups()
            speed = f'P3 SL{level}{", long cycle" if long else ""}'
            if int(status, 16) & STATUS_QRT:
                return f'QRT to {peer} (disconnect, {speed})'
            return f'{"idle packet" if size == "0" else f"data {size} B"} ({speed})'
        if match := re.match(r'P3 BREAK-IN (\d+)B -> SL(\d)', label):
            return f'break-in, {match[1]} B (P3 SL{match[2]})'
        if label.startswith('P3 TERMINAL'):
            return 'close marker (P3)'
        if match := re.fullmatch(r'CS(\d) (.+?)(?: \[(.*)\])?', label):
            level = 'P1' if match[3] == 'pactor-1' else 'P3'
            return f'{_control(match[2])} ({level} CS{match[1]})'
        if match := re.match(r'P2 CS(\d) (\S+)', label):
            # P and Q alternate as acknowledgements; only the same one twice asks again.
            meaning = 'acknowledge' if match[1] in '12' else _control(match[2])
            return f'{meaning} (P2 CS{match[1]})'
        if match := re.match(r'P2 (\S+) pkt (\d+)B', label):
            return f'data {match[2]} B (P2 {match[1]})'
        if match := re.fullmatch(r'ID (\S+)', label):
            return f'ID {match[1]} (CW)'
        return label

    @staticmethod
    def _backlog(record):
        backlog = record.get('backlog_n')
        return f' (receive backlog {backlog / 48:.0f} ms)' if backlog else ''

    def _outcome(self, record):
        outcome = record['outcome']
        if outcome == 'refused':
            late = record.get('late_ms')
            return ('not keyed' + ('' if record.get('reason') != 'late' else
                                   ': late' if late is None else f': late by {late:g} ms')
                    + self._backlog(record))
        if outcome == 'error':
            return f'failed: {record.get("reason") or "unknown"}'
        if (moved := record.get('moved_from')) is not None:
            return f'late to slot {moved[0]} by {moved[1]:g} ms, keyed on slot {record.get("slot")}'
        return _OUTCOMES.get(outcome, outcome)

    def _end_run(self):
        what, misses, _ = self._run
        self._run = None
        if len(misses) == 1:
            return f'TX {what}: {self._outcome(misses[0])}'
        late = [m['late_ms'] for m in misses if m.get('late_ms') is not None]
        span = (f' (late {min(late):g}–{max(late):g} ms)' if late and min(late) != max(late)
                else f' (late {late[0]:g} ms)' if late else '')
        return f'TX {what}: not keyed ×{len(misses)}{span}' + self._backlog(max(
            misses, key=lambda m: m.get('backlog_n') or 0))

    def _received(self, record):
        speed = record['speed']
        if record['qrt']:
            return self.flush() + [f'RX QRT from {self.peer() or "the peer"} (disconnect, {speed})']
        what = 're-cut' if record['recut'] else 'break-in' if record['breakin'] else 'data'
        head = f'RX {what} pkt {record["seq"]}, {record["size"]} B ({speed})'
        if not record['text'] and record['held']:
            return self.flush() + [f'{head}: {record["held"]} characters already delivered']
        if not record['text']:
            if self._idle is not None and self._idle[0] == speed:
                self._idle[1] += 1
                self._idle[2] = self.clock()
                return []
            lines = self.flush()
            self._idle = [speed, 1, self.clock()]
            return lines + [f'RX idle ({speed}): the peer has nothing to send']
        return self.flush() + [
            f'{head}: ' + json.dumps(record['text'].decode('utf-8', 'replace'), ensure_ascii=False)]

    def flush(self):
        """The count of an idle run still open, once it is over."""
        run, self._idle = self._idle, None
        return [f'RX idle ×{run[1]} ({run[0]})'] if run and run[1] > 1 else []

    def lines(self):
        lines = []
        while True:
            try:
                record = self.records.popleft()
            except IndexError:
                break
            if record.get('direction') == 'rx':
                lines.extend(self._received(record))
                continue
            if record['outcome'] == 'heard':
                if self._run is not None:
                    lines.append(self._end_run())
                lines.append(f"RX {record['label']}")
                continue
            if record['outcome'] == 'sent' and (call := re.fullmatch(r'ID (\S+)', record.get('label') or '')):
                self.identified(call[1])
            what = self.explain(record.get('label') or 'burst')
            missed = record['outcome'] == 'refused' and record.get('reason') == 'late'
            if self._run is not None and (self._run[0] != what or not missed):
                lines.append(self._end_run())
            if missed:
                self._run = (what, (self._run[1] if self._run else []) + [record], self.clock())
            else:
                lines.append(f'TX {what}: {self._outcome(record)}')
        if self._run is not None and self.clock() - self._run[2] >= self.QUIET_S:
            lines.append(self._end_run())
        if self._idle is not None and self.clock() - self._idle[2] >= self.IDLE_QUIET_S:
            lines.extend(self.flush())
        return lines


class _Port:
    """One side of the VARA host interface: what Client writes goes to `written`, `incoming` is what it reads."""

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


class PtcVaraHost:
    """The VARA host interface over a PTC, so the VARA chat Client, Flow and Session run PACTOR chat.

    CONNECT, DISCONNECT and ABORT become C, D and DD; CQFRAME (a `-9` call is a
    beacon), the advanced beacon and KISS UI broadcasts become P1 unproto
    envelopes; the station PTC keys a beacon envelope behind its RUP beacon,
    and a broadcast or message behind its robust lead with each field once,
    as one transmission. PTC hostmode reports neither SNR nor PTT: PENDING and PTT lines
    bracket only an unproto job, from its admission until the PTC is idle;
    BUSY brackets a call the PTC is answering, so a scheduled beacon waits it out.
    An outgoing link is reported CONNECTED once it reaches P3, or the level its
    call was capped at, or after OPENING_HOLD_S when the callee grants nothing
    and our opening line must invite the upgrade. Unproto heard with no link up
    goes to `heard`.
    """
    #: A `-9` beacon's rank and service letter: rank 0, no services, as the VARA chat beacon text.
    aux = '0A'

    #: How often a held PTC is told again to take no calls; SCS lets a hold lapse after 10 s.
    HOLD_S = 5

    def __init__(self, link, *, heard=lambda record: None, sleep=time.sleep, hold_calls=lambda: False):
        from ..ax25 import kiss
        self.link, self.heard, self.sleep = link, heard, sleep
        self.hold_calls, self._held_at = hold_calls, None
        #: Whether the PTC should answer calls, read on every pump; it answers from the start.
        self.answers, self._taking = lambda: True, True
        self.command = _Port(self._commands)
        self.data = _Port(self._data)
        self.kiss = _Port(self._kiss)
        self._kiss_parser = kiss.Parser()
        self._envelopes = Parser()
        self._outgoing = False
        self._packets = None
        self.notice = lambda text: None
        self._linked = None
        self._reported = False
        self._held = bytearray()
        self._buffer = 0
        self._answering = False
        self._cap = 3
        self.beacon_aux = lambda: self.aux
        #: Whether the rig is on the calling dial, where calls go out as Robust Connects.
        #: The level cap, variant and entry-coding knob the operator gave the call being placed.
        self.call_options = lambda: (None, None, False)
        #: What the last unproto job keys and for how long: ('RUP + P1 unproto 100 Bd', 22.4).
        self.keyed = None
        self.transmissions = None
        self.narrate = lambda line: None
        #: Called once a pump, on the chat's thread: a passive monitor shows what it read here.
        self.watch = lambda: None

    def _lines(self, *lines):
        self.command.incoming += ''.join(line + '\r' for line in lines).encode('ascii')

    def ready(self, streams, timeout):
        self.pump()
        waiting = [stream for stream in streams if stream.incoming]
        if not waiting and timeout:
            self.sleep(min(timeout, .05))
        return waiting

    def _commands(self, data):
        for command in data.decode('ascii').split('\r')[:-1]:
            try:
                self._lines(*self._command(command.split()))
            except PtcError as error:
                self._lines(f'WRONG {error}')

    def _command(self, words):
        mycall = self.link.mycall
        verb = words[0]
        if verb == 'VERSION':
            return ['VERSION PTC']
        if verb == 'MYCALL':
            return ['OK' if words[1:] == [mycall] else 'WRONG']
        if verb in ('LISTEN', 'PUBLIC', 'CWID', 'COMPRESSION', 'CHAT') or verb.startswith('BW'):
            return ['OK']
        if verb == 'CONNECT':
            level, variant, type4 = self.call_options()
            if variant is None:
                # Placed calls go normal: NA PACTOR chat callees answer a robust call with entry 3, which the normal call avoids
                variant = 'normal'
            if level is not None and level > self.link.max_level:
                level = self.link.max_level
                self.notice(f'this station places PACTOR calls up to P{level}; calling {words[2]} at P{level}')
            self.link.call(words[2], variant=variant, level=level, type4=type4)
            self._outgoing, self._cap = True, level or self.link.mylevel
            return ['OK']
        if verb == 'DISCONNECT':
            self.link.disconnect()
            return ['OK']
        if verb == 'ABORT':
            self.link.abort()
            return ['OK']
        if verb == 'CANCELFRAME':
            return ['FRAME ACTIVE' if self.link.sending else 'FRAME CANCELLED']
        if verb == 'CLEANTXBUFFER':
            self.link.outbox.clear()
            return ['CLEANTXBUFFER OK']
        if verb in ('CQFRAME', 'CQFRAMEFORCE'):
            return self._unproto(cq_payload(words[1], self.beacon_aux()))
        if verb == 'BEACONFORCE':
            return self._unproto(self.beacon(words[1], submit=False))
        return ['WRONG']

    def beacon(self, text, *, submit=True):
        """The VARA chat advanced beacon text `2` rank letter locator call, as a P1 beacon."""
        payload = beacon_payload(text)
        if submit:
            try:
                self._lines(*self._unproto(payload)[1:])
            except PtcError as error:
                raise Unsupported(str(error)) from error
        return payload

    def _job(self, payload):
        """The copies `payload` goes out in, its form as the operator reads it, and its keyed seconds."""
        from ..shrike import unproto
        ahead = unproto.lead(payload)
        copies = ahead.copies if ahead else unproto.COPIES
        baud = 100 if self.link.unproto_mode == '1' else 200
        return copies, (f'{ahead.name + " + " if ahead else ""}P1 unproto {baud} Bd',
                        unproto.keyed_seconds(payload, baud, copies))

    def check_broadcast(self, text):
        longest = self.link.unproto_max_s()

        def fits(form):
            body = base64.b64encode(form.encode()).decode('ascii')
            return self._job(envelope(3, self.link.mycall, 'ALL', body))[1][1] <= longest
        if longest is None or fits(text):
            return
        room = next((n for n in range(len(text) - 1, 0, -1) if fits(text[:n])), 0)
        raise ValueError(f'a PACTOR broadcast keys for at most {longest:.0f} s on this station: '
                         f'{room} of these {len(text)} characters fit')

    def _unproto(self, payload, packets=1):
        """PENDING now; the key-up lines only once the PTC reports the job keyed."""
        copies, keyed = self._job(payload)
        self.link.unproto(payload, copies)
        self.keyed = keyed
        if self.transmissions is not None:
            self.transmissions.unproto = _UNPROTO.get(payload[1:2], 'unproto')
        self._packets = packets
        return ['OK', 'PENDING']

    def hang_up(self, *, abort=False):
        """End any link and unproto job now, and tell the client what ended."""
        linked, job = self._reported or self._linked is not None or self._outgoing, self._packets is not None
        try:
            self.link.hang_up(wait=lambda: self.sleep(.05), abort=abort)
        except PtcError as error:
            raise HostError(f'the PTC did not hang up: {error}') from error
        self._held.clear()
        if job:
            self.notice('unproto job ended unsent')
            self._ended_job('CANCELPENDING')
        if linked:
            self._linked, self._reported, self._outgoing = None, False, False
            self._lines('DISCONNECTED')

    def hang_up_unreported(self):
        """End a link the PTC holds that the client was never told of; True if there was one."""
        if self._reported or not self.link.holds_link:
            return False
        self.hang_up(abort=True)
        return True

    def _ended_job(self, *lines):
        if self._packets is not None:
            self._packets = None
            self._lines(*lines)

    def _kiss(self, data):
        from ..kestrel.ui import UIFrame
        for port, command, payload in self._kiss_parser.feed(data):
            self.broadcast(UIFrame.from_ax25(payload, command=command))

    def broadcast(self, frame):
        """A UI frame as one unproto job: its type-3 envelope, behind its robust lead where it fits."""
        from ..kestrel.tx.ui import packetize
        try:
            self._lines(*self._unproto(broadcast_payload(frame), len(packetize(frame)[1]))[1:])
        except PtcError as error:
            raise OSError(str(error)) from error

    def _listen(self, data):
        now, baud = self.link.clock(), self.link.heard_baud()
        for message in self._envelopes.feed(data, now, source='ptc'):
            if isinstance(message, Envelope):
                self.heard(dict(monitor=dict(unproto=True, event='envelope', raw=message.raw.hex(),
                                             first_heard=message.first_heard, last_heard=message.last_heard,
                                             source='ptc', epoch=0,
                                             form=f'P1 unproto {baud} Bd' if baud else 'P1 unproto')))

    def _data(self, payload):
        try:
            self.link.write(payload)
        except PtcError as error:
            raise HostError(str(error)) from error
        self._buffer = None

    def _connected(self):
        self._reported, self._linked = True, None
        mycall, peer = self.link.mycall, self.link.peer
        if not self._outgoing:
            mycall = getattr(self.link, "called", None) or mycall
        self._lines(f'CONNECTED {mycall} {peer} 500' if self._outgoing else f'CONNECTED {peer} {mycall} 500')
        self.data.incoming += self._held
        self._held.clear()

    def pump(self):
        if self.transmissions is not None:
            for line in self.transmissions.lines():
                self.narrate(line)
        if self.hold_calls() and self.link.idle and (self._held_at is None
                                                   or self.link.clock() - self._held_at >= self.HOLD_S):
            self.link.hold_calls()
            self._held_at = self.link.clock()
        if self.link.idle and not self.link.answering and (taking := self.answers()) != self._taking:
            self.link.answer(taking)
            self._taking = taking
        for kind, value in self.link.poll():
            if kind == 'connected':
                if self._outgoing:
                    self._linked = self.link.clock()
                else:
                    self._connected()
            elif kind == 'data':
                (self.data.incoming if self._reported else self._held).extend(value)
            elif kind == 'unproto':
                self._listen(value)
            elif kind == 'sent':
                self._ended_job(*['BITRATE (1) 100 bps TX'] * (self._packets or 0), 'PTT ON', 'PTT OFF',
                                'CANCELPENDING')
            elif kind == 'not sent':
                self.notice(f'unproto not sent: {value}')
                self._ended_job('CANCELPENDING')
            elif kind == 'down':
                if self.transmissions is not None:
                    for line in self.transmissions.flush():
                        self.narrate(line)
                self._held.clear()
                self._linked, self._reported, self._outgoing = None, False, False
                self._lines('DISCONNECTED')
        if self.link.answering != self._answering:
            self._answering = self.link.answering
            self._lines('BUSY ON' if self._answering else 'BUSY OFF')
            if self._answering:
                # SCS reports an incoming link once the caller's first line names it.
                self.notice(f'answering a call to {self.link.mycall}; '
                            'the link shows once the caller names itself')
            elif not self._reported:
                self.notice(f'the call to {self.link.mycall} was not completed')
        if self._linked is not None and (self.link.level >= self._cap
                                         or self.link.clock() - self._linked >= OPENING_HOLD_S):
            self._connected()
        if self.link.connected:
            queued = self.link.queued
            if queued != self._buffer:
                self._buffer = queued
                self._lines(f'BUFFER {queued}')
        self.watch()


def chat(link, channel, *, say, mailbox, emit=lambda kind, **record: None, profile=None,
         sleep=time.sleep, wait_seconds=None, transmit_refusal=None, band_tuner=None, band_channel=None,
         retune=None, beacon_min=BEACON_MIN, transmissions=None, monitor=None, client_factory=Client,
         bbs_core=None, bbs_catalog=None, bbs_reload=None):
    """The VARA chat Session on the PTC, on the saved PACTOR channel's calling dial, which the station tunes.

    Keying and identification belong to the PTC: every unproto envelope names
    us, and so does the caller announcement of every link we place. With a
    `transmit_refusal` nothing is keyed from the session and the PTC takes no
    calls. `/band` ends any link or unproto job, then moves to the
    `band_channel` of that band through `band_tuner`. With `retune`, which puts
    the rig on a dial inside a live link, a peer's QSY is followed and the rig
    comes back to the calling dial once the link ends; without it, invitations
    are declined with <QSYJ>. Retiring the attachment hangs up and ends any
    unproto job before another attaches. With `/verbose`, every PTC transmission
    the station appends to `transmissions` is explained (`Transmissions`).
    A `monitor` reads the rig's audio while the PTC is idle and the session is
    not parked, and shows what it read from this chat's own pump.
    """
    from .vchat import SLOT_WAIT_S, Flow, Session

    def tune(dial):
        if retune is not None:
            if dial != flow.dial:
                retune(dial)
        elif dial != flow.calling_hz:
            raise HostError(f'the rig stays on {flow.calling_hz / 1000:.1f} kHz; no QSY to {dial / 1000:.1f}')

    def received_retune(target, generation):
        yield
        if client.link_generation != generation or not client.connected:
            raise HostError('Link changed before PACTOR retune')
        retune(target)

    ptc = PtcVaraHost(link, sleep=sleep, hold_calls=lambda: transmit_refusal is not None)
    client = client_factory(ptc.command, ptc.data, ptc.kiss, clock=link.clock, ready=ptc.ready,
                    beacon_submit=ptc.beacon, kiss_connect=lambda: ptc.kiss)
    client.check_broadcast = ptc.check_broadcast
    client.reports_snr = False
    client.disconnect_reason = lambda: link.disconnect_reason
    client.link_unconfirmed = lambda: link.setting_up
    client.keying = lambda: ptc.keyed
    client.initialize(link.mycall)
    flow = Flow(client, tune, band=channel.band, channel=channel, profile=profile,
                wire_profile=PchatWireProfile(),
                received_retune_steps=received_retune if retune is not None else None)
    flow.dial = flow.calling_hz
    session = Session(client, flow, say=say, mailbox=mailbox, emit=emit, line_state=lambda: False,
                      id_interval_s=0, closing_cwid=False, wait_seconds=wait_seconds or SLOT_WAIT_S,
                      band_tuner=band_tuner, beacon_min=beacon_min,
                      bbs_core=bbs_core, bbs_catalog=bbs_catalog, bbs_reload=bbs_reload)
    client.event = session.handle
    session.transmit_refusal = transmit_refusal
    session.band_channel, session.band_hang_up = band_channel, ptc.hang_up
    session.unreported_hang_up = ptc.hang_up_unreported
    ptc.call_options = lambda: session.call_options
    session.call_variants = VARIANTS if link.robust_calls else ('normal',)
    ptc.hold_calls = lambda: session.transmit_refusal is not None or session._band_fault
    ptc.answers = lambda: session.takes_calls
    session.link.bind_owner(session, close_host=lambda deadline: link.hang_up(wait=lambda: sleep(.05)),
                            host_retired=lambda: link.idle, modem_retired=lambda: link.idle)
    ptc.notice = session.say
    if transmissions is not None:
        ptc.transmissions = Transmissions(transmissions, peer=lambda: link.peer, clock=link.clock,
            identified=lambda call: client._identified_frame(call, 'CW ID', client.sequence))

        def narrate(line):
            if session.verbose:
                session.say(line)
        ptc.narrate = narrate

    def heard(record):
        if session.parked:
            # The PTC decodes whatever channel the rig is on, not ours.
            return
        entry = session.ingest_monitor(record, channel=flow.channel_plan.id, band=flow.band, dial_hz=flow.calling_hz)
        if entry is None:
            return
        obs = entry.observation
        # Only a checked beacon or CQ on our own calling dial is a direct decode worth reporting.
        reportable = obs.actionable and obs.frame_kind in ('beacon', 'cq') and obs.validation == 'application check valid'
        session.emit('heard', call=entry.call, frame_kind=obs.frame_kind, validation=obs.validation, band_m=entry.band,
                     dial_hz=obs.dial_hz, channel=obs.channel, received_unix=int(time.time()),
                     **(dict(rf_source=obs.frame_kind, rx_frequency_hz=centre_hz(obs.dial_hz)) if reportable else {}))

    ptc.heard = heard
    ptc.beacon_aux = lambda: '0' + status_letter(flow.services)
    session.host_bridge = ptc
    if monitor is not None:
        monitor.context = lambda: None if session.parked or not link.idle else flow.dial
        ptc.watch = lambda: monitor.deliver(session, heard)
        session.calling_monitor = monitor
    return session
