# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit unlinked broadcast workflow; never a connected application message."""
from . import chat_help, mailgate
from ..kestrel.broadcast import encode_ui
from ..kestrel.ui import UIFrame
from ..kestrel.tx.ui import packetize


class BroadcastClient:
    def __init__(self, session):
        self.session = session
        self.selected = None
        self.active = False
        self.phase = None
        self.cancelled = False
        self.possibly_outstanding = 0
        self._retune_command = None
        self._arm_restore_pending = False
        self.result = None
        self.outcome = None
        self.waiting = None
        #: Whether what goes out now waits for a clear channel to the last moment.
        self.polite = False
        self.announcement = None

    def help(self):
        for line in chat_help.explain('all'):
            self.session.say(line)

    def status(self):
        place = ('no slot selected' if self.selected is None else
                 f'{self.selected / 1000:.3f} kHz USB dial')
        phase = self.phase or ('pending; waiting for a clear channel' if self.waiting is not None else None)
        self.session.say(f'Broadcast: {phase or self.result or "idle"}; {place}; '
                         f'{self.possibly_outstanding} may still go out')

    def reconnected(self):
        if self.possibly_outstanding:
            self.session.say(f'{self.possibly_outstanding} frames written to the host may still key '
                             'after reconnect; /all clear acknowledges them')

    def confirm_retune(self, command):
        return self.session.prepare_retune(command)

    def _confirm_retune(self, command):
        if not self.possibly_outstanding:
            return True
        if self._retune_command != command:
            self._retune_command = command
            self.session.say(f'{self.possibly_outstanding} frames written to the host may still key '
                             'on the new frequency. Proceed? /all yes moves, '
                             '/all no stays here')
        return False

    def warn_retune(self):
        """Automatic moves warn without acknowledging the host's outstanding queue."""
        if self.possibly_outstanding:
            self.session.say(f'{self.possibly_outstanding} frames written to the host may still key '
                             'on the new frequency. /all clear acknowledges them')

    def check_idle(self):
        from .vchat import HostError
        s, c = self.session, self.session.client
        for blocked, why in (
                (self.active, 'a broadcast operation is already in progress'),
                (s.steps is not None, f'{s.intent or "another operation"} is in progress'),
                (s._closing, 'the session is closing'),
                (s._quitting, 'the session is quitting'),
                (c.closed, 'the host connection is closed'),
                (c.connected, 'a link is up'),
                (c.pending, 'the host has a connection pending'),
                (c.ptt, 'the host reports PTT on'),
                (s.contact is not None, 'a contact is still open'),
                (s._band_fault, 'the rig is not confirmed on this band'),
                (s.transmit_refusal is not None, s.transmit_refusal)):
            if blocked:
                raise HostError(f'Broadcast refused: {why}')

    def idle(self, *, arming=False):
        from .vchat import HostError
        s, c = self.session, self.session.client
        self.check_idle()
        if arming and s.line_state() is None:
            # A session that is not answering holds no keyer, so its line reads only once armed.
            s.arm(True)
            if s.line_state() is not False:
                s.arm(s._auto_answer)
        line = s.line_state()
        if line is not False:
            raise HostError('Broadcast refused: the keying line is '
                            + ('HIGH' if line else 'unverified (no keyer held)'))
        if c.buffer not in (None, 0):
            raise HostError('Broadcast refused while connected-data bytes remain queued')

    def command(self, text):
        from .vchat import State
        s, c = self.session, self.session.client
        words = text.split()
        if not words or words == ['help']:
            self.help()
            return
        if words == ['status']:
            self.status()
            return
        if words == ['clear']:
            self.possibly_outstanding = 0
            self._retune_command = None
            s.say('Possibly outstanding frames acknowledged; the host queue is unchanged')
            return
        if words in (['yes'], ['no']):
            command, self._retune_command = self._retune_command, None
            if command is None:
                s.say('No broadcast retune acknowledgement is pending')
            elif words == ['yes']:
                self.possibly_outstanding = 0
                if callable(command):
                    command()
                else:
                    s.command(command)
            else:
                s.say('staying here')
            return
        selecting = words == ['cf'] or words[:1] == ['slot']
        if selecting:
            if words != ['cf'] and len(words) != 2:
                raise ValueError('usage: /all slot N')
            target = (s.calling_hz if words == ['cf'] else
                      s.flow.slot_frequency(int(words[1])))
            self.idle(arming=True)
            place = 'calling frequency' if words == ['cf'] else f'slot {words[1]}'
            if target != self.selected and not self.confirm_retune('/all ' + text):
                return
            c.set_listening(False)
            self.selected = None
            s.flow._state(State.CALLING)
            s.flow.tune(target)
            self.selected = target
            s._clear_since = None
            s.arm(True)
            self.result = None
            s.say(f'Broadcast {place} selected: {target / 1000:.3f} kHz USB dial; '
                  'auto-answer and beacons are off here; '
                  '/all TEXT sends, /all off returns to monitoring.')
            return
        if words == ['off']:
            self.idle(arming=True)
            if not self.confirm_retune('/all off'):
                return
            self.selected = None
            s.monitor()
            s.say('Broadcast slot hold ended; normal monitoring and beacon schedule resumed')
            return
        if words[0] == 'force':
            text = text.split(None, 1)[1] if len(words) > 1 else self.waiting
            if text is None:
                s.say('No broadcast pending; /all force TEXT sends now')
                return
            self.send(text, force=True)
            return
        self.send(text)

    def send(self, text, *, force=False, announcement=None):
        from .vchat import BEACON_CLEAR_S, HostError
        s, c = self.session, self.session.client
        if ('<GW:' in text or '<GWM:' in text) and (announcement is None or force or not announcement()):
            raise HostError('GW and GWM tags are reserved for /advertise mail')
        self.idle()
        if self.selected is None or self.selected != s.flow.dial:
            raise HostError('Select a channel first with /all cf or /all slot N; no broadcast sent')
        if not text.isprintable():
            raise ValueError('Broadcast text must be one printable line')
        c.check_broadcast(text)
        self.announcement = announcement
        listening = announcement is not None and (
            s._clear_since is None or c.clock() - s._clear_since < BEACON_CLEAR_S)
        if not force and (c.busy is True or self.waiting is not None or listening):
            replaced = self.waiting is not None
            self.waiting = text
            force_hint = '' if announcement else '/all force sends now, '
            s.say(f'{"pending broadcast replaced" if replaced else "broadcast pending"}; '
                  f'waiting for {BEACON_CLEAR_S} s clear; {force_hint}/stop cancels')
            return
        self.waiting = None
        self._start('ALL', text.encode('utf-8'), self.selected, force=force, valid=announcement or (lambda: True))

    def tick(self):
        """Send a pending broadcast once the channel has been clear as long as a beacon waits."""
        from .vchat import BEACON_CLEAR_S, HostError
        s = self.session
        if self.waiting is None or self.active or s.steps is not None:
            return
        if self.selected is None or self.selected != s.flow.dial:
            self.waiting = None
            s.say('Pending broadcast dropped: its channel is no longer selected')
            return
        if s._clear_since is None or s.client.clock() - s._clear_since < BEACON_CLEAR_S:
            return
        text, self.waiting = self.waiting, None
        try:
            self.send(text, announcement=self.announcement)
        except (HostError, ValueError, OSError) as error:
            s._error(HostError(f'pending broadcast not sent: {error}'))

    def directed(self, recipient, payload=b'<SMP>', *, valid=lambda: True,
                 before_admit=lambda: None):
        from .vchat import HostError
        s, c = self.session, self.session.client
        def admit():
            if c.busy is not False or c._writes or c.buffer != 0:
                raise HostError('broadcast waits: the channel is busy or text is still going out')
            before_admit()
        try:
            self.idle(arming=True)
            if c.busy is not False or c._writes or c.buffer != 0:
                raise HostError('broadcast waits: the channel is busy or text is still going out')
            if not valid():
                raise HostError('Directed broadcast is no longer eligible')
            c.set_listening(False)
            self._start(recipient, payload, s.flow.dial, valid=valid,
                        before_admit=admit, directed=True)
        except (HostError, ValueError, OSError):
            if s.steps is None and not self.active:
                self._restore_arm()
            raise

    def _restore_arm(self):
        s, c = self.session, self.session.client
        if c.connected or c.closed or s._closing or s._quitting:
            self._arm_restore_pending = False
            return
        if c.pending or c.ptt:
            self._arm_restore_pending = True
            return
        self._arm_restore_pending = False
        c.set_listening(s._auto_answer)
        s.arm(s._auto_answer)

    def restore_when_settled(self):
        """Finish a directed notice's cleanup without keeping its wait alive."""
        s, c = self.session, self.session.client
        if not self._arm_restore_pending:
            return
        if (c.connected or c.closed or s._closing or s._quitting
                or self.selected is not None or s._follow_tuned):
            self._arm_restore_pending = False
        elif not self.active and s.steps is None:
            self._restore_arm()

    def _start(self, recipient, payload, dial, *, valid=lambda: True,
               before_admit=lambda: None, directed=False, force=False):
        s, c = self.session, self.session.client
        frame = UIFrame.from_ax25(encode_ui(c.mycall, recipient, payload, command=1), command=1)
        packetize(frame)
        if c.broadcast_submit is None and c.kiss_socket is None and c._kiss_connect is None:
            from .vchat import HostError
            raise HostError('the VARA host has no KISS port; for Kestrel, set kiss_port under [protocols.vara] in station.toml')
        self.active, self.cancelled, self.result = True, False, None
        self.outcome = None
        self.phase = 'preparing KISS write; nothing written'
        s._run(self._send(frame, dial, c.link_generation, valid=valid,
                          before_admit=before_admit, directed=directed, force=force))

    def cancel(self):
        if self.waiting is not None:
            self.waiting = None
            self.session.say('Pending broadcast cancelled; nothing sent')
            return True
        if self.active:
            self.cancelled = True
            self.phase = 'stopping wait; the host may still key this frame'
            self.session.say(self.phase)
            return True
        return False

    def _valid(self, dial, generation):
        c = self.session.client
        return (not c.closed and not c.connected and not c.link_pending
                and c.link_generation == generation and self.session.flow.dial == dial)

    def _settle(self):
        self.session.say('Broadcast wait stopped; the host may still key this frame')
        yield from ()

    def _send(self, frame, dial, generation, *, valid=lambda: True,
              before_admit=lambda: None, directed=False, force=False):
        from .vchat import HostError, Occupied
        s, c = self.session, self.session.client
        attempted = False
        def writing():
            nonlocal attempted
            attempted = True
            s.semantic('broadcast_submitting')
            self.possibly_outstanding += 1
            self._retune_command = None
        def written():
            self.phase = self.result = 'written; no matching transmission observed yet'
            s.say('Broadcast ' + self.phase)
        try:
            yield .1
            if self.cancelled:
                raise InterruptedError('broadcast wait cancelled')
            if not self._valid(dial, generation) or not valid():
                raise InterruptedError('broadcast is no longer eligible')
            if c.busy is True and not force and not directed:
                raise Occupied('the modem hears a signal')
            if c.pending or c.ptt or s.line_state() is not False or c.busy is True and not force:
                raise HostError('Channel/keying state changed; broadcast not sent')
            before_admit()
            if not self._valid(dial, generation) or not valid():
                raise InterruptedError('broadcast is no longer eligible after admission reservation')
            if (c.pending or c.ptt or s.line_state() is not False
                    or (c.busy is not False if directed else c.busy is True and not force)
                    or directed and (c._writes or c.buffer != 0)):
                raise HostError('Channel/keying or drain state changed during admission reservation')
            wait = c.queued_kiss_steps(frame, cancelled=lambda: self.cancelled,
                valid=lambda: self._valid(dial, generation) and (attempted and not directed or valid()),
                writing=writing, written=written)
            try:
                for delay in wait:
                    yield delay
                    # A queued frame cannot key while the ID holds the modem
                    # lock. Pause this wait after the short submission hold,
                    # then resume waiting for the same frame without resending.
                    if (not self.cancelled and self._valid(dial, generation) and valid()
                            and s._periodic_due(broadcast_wait=True)):
                        identification = s._identify_steps()
                        try:
                            for hint in identification:
                                yield hint
                                if self.cancelled:
                                    raise InterruptedError('broadcast wait cancelled')
                        finally:
                            identification.close()
            finally:
                wait.close()
            # A matching host transmission settles this submission, even though
            # remote reception is unconfirmed. /all clear may already have
            # acknowledged it while the wait was active.
            self.possibly_outstanding = max(0, self.possibly_outstanding - 1)
            s.semantic('broadcast_sent')
            if (keyed := c.keying()) is not None:
                what = 'broadcast' if frame.destination == 'ALL' else f'message to {frame.destination}'
                s.say(f'TX {what} ({keyed[0]}, {keyed[1]:.1f} s)')
            self.outcome = 'complete'
            self.result = 'a host transmission matching this frame followed'
            s.say('Broadcast: ' + self.result)
        except InterruptedError as error:
            self.outcome = 'unknown' if attempted else 'cancelled'
            self.result = str(error)
            yield from self._settle()
            s.semantic('broadcast_cancelled')
        except Occupied as error:
            self.possibly_outstanding -= attempted
            s.semantic('broadcast_cancelled')
            if self.cancelled:
                self.outcome, self.result = 'cancelled', 'cancelled before it was sent'
            else:
                self.waiting = frame.info.decode('utf-8')
                s.wait_for_clear(error)
        except (HostError, OSError) as error:
            self.outcome = 'unknown' if attempted else 'failed'
            self.result = str(error)
            if attempted:
                s.say('Broadcast write or wait failed; the host may still key this frame')
            raise HostError(str(error)) from error
        finally:
            self.active, self.phase = False, None
            if directed:
                self._restore_arm()

    def received(self, message, *, dial, via='current channel', mode=None):
        s = self.session
        try:
            preview = repr(message.text)
        except UnicodeDecodeError:
            preview = f'{len(message.info)} opaque bytes, hex={message.info.hex()}'
        s.say(f'[broadcast {dial / 1000:.3f} kHz {via}] '
              f'{message.source} → {message.destination}: {preview} '
              '(broadcast)')
        s.emit('broadcast_rx', source=message.source, destination=message.destination,
               command=message.command, payload_hex=message.info.hex(), dial_hz=dial, via=via)
        if (message.info.startswith(mailgate.PREFIXES) and getattr(message, 'pid', 0xf0) == 0xf0
                and getattr(message, 'control', 3) == 3):
            s.gateways.receive(message.source, message.destination, message.info,
                               mode or s.link.profile.protocol, dial, s.say, sn=message.sn)
        s.mail_collection.notice(message, dial=dial)
