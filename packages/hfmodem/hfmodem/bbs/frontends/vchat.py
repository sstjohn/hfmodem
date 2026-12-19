# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VARA chat application ownership and one-page socket/drain handoff.

This is attached to the existing contact.vchat.Session. It never consumes a
second socket, tunes a radio, or asserts that drain means human receipt.
"""
from collections import deque
import json
import re

from ..model import BusyError, Presentation
from ..policy import ConnectionLease
from ..presentation import StyleParser, pages


def escape_markup(text):
    """Length-preserving printable substitutions before VARA chat framing."""
    return text.replace('<', '[').replace('>', ']').replace('&IT&', '&I T')


class VchatEntrance:
    def __init__(self, session, core=None, *, say=None, reload=None):
        self.session, self.core = session, core
        self.say = say or session.say
        self.reload = reload
        self.reload_future = None
        self.sid = None
        self.connection = None
        self.identity = None
        self.generation = None
        self.dial = None
        self.inflight = None
        self._outbox = deque()
        self.serial = 0
        self.remote_view = False
        self.remote_ansi = False
        self.remote_dimensions = (80, 24)
        self.requested_term = None
        self.parser = StyleParser()
        self._poison_closed = False
        if core:
            core.transfer_supported = session.bbs_host.catalog is not None
            session.client.enable_writer()

    @property
    def active(self):
        return self.sid is not None

    @property
    def owned(self):
        return self.active or self.remote_view

    @property
    def game(self):
        if not self.active:
            return False
        s = self.core.session
        return s is not None and s.id == self.sid and s.state not in ('lobby', 'transfer', 'closed')

    def linked(self):
        c, s = self.session.client, self.session
        self.generation, self.dial = c.link_generation, s.flow.dial
        self._poison_closed = False
        if self.core:
            try:
                limits = self.core.config.effective_limits(s.peer)
                self.identity = self.core.config.resolve(s.peer)
                selected = True
            except (TypeError, ValueError):
                limits, selected = self.core.config.limits, False
                self.identity = None
            self.connection = ConnectionLease.start(limits, self.core.clock(), selected=selected)

    def detach(self, reason='attachment ended'):
        if self.active:
            self.core.close(self.sid, reason)
        self.sid, self.inflight = None, None
        self._outbox.clear()
        self.remote_view, self.remote_ansi = False, False
        self.requested_term = None
        self.parser = StyleParser()

    def ended(self, reason='link ended'):
        self.detach(reason)
        self.connection = None
        self.identity = None

    def hard_stop(self, reason='operator stop'):
        """Fence a blocked local writer before modem clear/abort commands."""
        c = self.session.client
        if c.data_writer and c.data_writer.pending:
            c._stream_poisoned = True
            c.data_writer.close()
        self.detach(reason)

    def _select_identity(self):
        if self.core and self.connection and not self.connection.selected:
            try:
                limits = self.core.config.effective_limits(self.session.peer)
                self.connection.select(limits, self.core.clock())
                self.identity = self.core.config.resolve(self.session.peer)
            except (TypeError, ValueError):
                pass

    def settled(self):
        from ...contact.vchat import State
        s, c = self.session, self.session.client
        # PTT also keys answers to received DATA; outgoing text is guarded
        # by pending, fresh buffer evidence and the writer, not the key alone.
        return bool(c.connected and not c.closed and not s._closing and not s._quitting
                    and s.flow.state is State.CONNECTED and not s.on_calling_channel() and s.service_ready('bbs')
                    and not (s.steps is not None or s._opening or s.flow.qsy_phase or s.flow.qsy_receiving
                             or s.files.active or s.bbs_host.active or s.email.waiting or s.mail_ack.busy or s.parking.active
                             or s.compose is not None or s.email.draft is not None
                             or c.pending or s._data_status()[0]
                             or c.data_writer and c.data_writer.pending))

    def _output_blocked(self):
        s = self.session
        return s._identifying or s.steps is not None or s._closing or s._quitting

    def _send(self, text):
        if self._output_blocked() or self._outbox:
            self._outbox.append(text)
        else:
            self.session.client.send_text(text)

    @staticmethod
    def _control(text):
        from ...contact.vchat import decode_application
        application = decode_application(text)
        if '<SM>' in text and application.envelope is None:
            return False
        return application.envelope is not None or any(part.tag for part in application.parts) or bool(
            re.search(r'<(?:SF|BG|BL|EA|EJ|EM|SM|E:|E>)[^>]*>', text))

    @staticmethod
    def _link_control(text):
        # A farewell travels as its text with <DISC> appended, in one message.
        return bool(re.fullmatch(r'<(?:Q:-?[0-9]+|QF:[0-9]+)>|<QSYF>[0-9]{12}</QSYF>|(?s:.*)<DISC>', text))

    def message(self, raw):
        """Called once, from complete messages, before service side effects."""
        s, c = self.session, self.session.client
        self._select_identity()
        if self.connection and self.connection.expired(self.core.clock()):
            self._close_contact('Connection allowance expired.')
            return True
        text = raw[:-2] if raw.endswith('\r\n') else raw[:-1] if raw.endswith('\n') else raw
        if self.remote_view:
            if self._link_control(text):
                self.detach('peer link control')
                return False
            if self._control(text):
                if text.startswith('<SF:'):
                    self._send('<SFFA>')
                    s.say('Binary offers in the interactive view are refused; use the native file service separately.')
                else:
                    s.emit('bbs_control_refused', text=raw, owner='remote-bbs')
                return True
            match = re.fullmatch(r'BBS TERM OK (PLAIN|ANSI16) ([0-9]+) ([0-9]+)', text)
            if match:
                selected = (match[1].lower(), int(match[2]), int(match[3]))
                if self.requested_term == selected:
                    self.remote_ansi = selected[0] == 'ansi16'
                    self.remote_dimensions = selected[1:]
                    self.requested_term = None
            if text == 'BBS EXIT OK':
                self.detach('return to chat')
                s.say('Returned to ordinary chat.')
                return True
            document = self.parser.feed(raw)
            s.semantic('bbs_document', document=document)
            mode = 'ansi16' if self.remote_ansi else 'plain'
            width, height = self.remote_dimensions
            presentation = Presentation(mode, width, height, 32768, self.remote_ansi)
            for page in pages(document, presentation):
                self.say(page)
            return True
        if self.active:
            if self._link_control(text):
                self.detach('peer link control')
                return False
            if self._control(text):
                # Native file requests receive their documented refusal or
                # acquire the settled lobby lease in BBSServer.message.
                if text == '<BLR>' or text.startswith('<BG:') or text in ('<SFRD>', '<SFOK>', '<SFFA>', '<SFAB>'):
                    return False
                s.emit('bbs_control_refused', text=raw, owner='game' if self.game else 'lobby')
                return True
            self.serial += 1
            input_id = f'{c.link_generation}:{self.serial}'
            accepted = self.core.input(self.sid, input_id, text)
            s.emit('bbs_input', session_id=self.sid, input_id=input_id, accepted=accepted,
                   player_id=self.core.session.player.id if self.core.session.player else None)
            return True
        if text.strip().upper() in ('BBS', 'BBS HELP') and self.core:
            if s.on_calling_channel():
                s.request_bbs_qsy(text)
                return True
            if not self.settled():
                self._send('BBS entry requires a settled link off the calling frequency and no active exchange.')
                return True
            if self.connection is None or not self.connection.selected:
                # Never manufacture a fresh allowance from BBS entry.
                self._send('BBS connection policy is unavailable; reconnect before entry.')
                return True
            if self.core.config.resolve(s.peer) != self.identity:
                self._send('Connection identity changed; reconnect before BBS entry.')
                return True
            try:
                self.sid = self.core.open(s.peer, Presentation(page_bytes=600),
                                          connection=self.connection, mode='vchat')
                self.generation, self.dial = c.link_generation, s.flow.dial
                s.emit('bbs_enter', session_id=self.sid, peer=s.peer)
            except (BusyError, ValueError):
                self._send('BBS is busy or this connection allowance has expired.')
            return True
        return False

    def native_file_lease(self):
        """None means refusal; False means no interactive attachment owns it."""
        if not self.active:
            return False
        token = self.core.claim_transfer(self.sid)
        if token is None:
            return None
        return self.sid, token, self.session.client.link_generation, self.session.flow.dial

    def transfer_done(self, lease, disposition):
        if not lease:
            return
        sid, output_id, generation, dial = lease
        if sid == self.sid and generation == self.session.client.link_generation and dial == self.session.flow.dial:
            self.core.output_done(sid, output_id, disposition)

    def writer_completion(self, raw):
        record = json.loads(raw)
        if record['disposition'] == 'unknown':
            self._close_contact('Data write extent is unknown; no further framed output is safe.')
            return
        if self.inflight and self.inflight['write_id'] == record['write_id'] and record['generation'] == self.generation:
            if record['disposition'] == 'complete':
                self.inflight['after'] = record['after']
            else:
                self._close_contact('BBS output was discarded before completion.')

    def _close_contact(self, reason):
        s = self.session
        self.hard_stop(reason)
        if s._closing or s._quitting:
            return
        if s.steps is not None:
            s.steps.close()
            s.steps = None
        s._force_close = s._closing = True
        s.repeat = False
        s.say(reason)
        # Host control only: never append farewell or DISC on a poisoned stream.
        s._run(s.flow.close_steps(cancelled=lambda: True))

    def tick(self):
        s, c = self.session, self.session.client
        if self.core:
            self.core.tick()
        self._select_identity()
        if self.reload_future is not None and self.reload_future.done():
            future, self.reload_future = self.reload_future, None
            try:
                config = future.result()
                revision = self.core.reload_policy(config)
                s.semantic('reload_finished', revision=revision)
                s.say(f'BBS daily policy reloaded (revision {revision}); connection allowances keep their snapshots.')
            except (OSError, ValueError, RuntimeError) as error:
                s.semantic('reload_failed', error=error)
                s.say(f'BBS policy reload refused: {error}')
        if c._stream_poisoned and not self._poison_closed:
            self._poison_closed = True
            self._close_contact('Data stream poisoned; closing through host control without application frames.')
            return
        if not c.connected or c.closed:
            self.ended()
            return
        if self.connection and self.connection.expired(self.core.clock()) and not s._closing:
            self._close_contact('Connection allowance expired.')
            return
        if self.owned and (self.generation != c.link_generation or self.dial != s.flow.dial):
            self.detach('link generation or frequency changed')
            return
        if self._output_blocked():
            return
        if self._outbox:
            if not (c.data_writer and c.data_writer.pending or s._data_status()[0]):
                c.send_text(self._outbox.popleft())
            return
        if not self.active:
            return
        state = self.core.session
        if state and state.id == self.sid and state.state == 'closed':
            event = state.pending[0] if state.pending else None
            reason = event.text if event else 'BBS closed'
            farewell = event.farewell if event else None
            self.inflight = None
            if reason == 'exit':
                self.detach('exit')
                if farewell:
                    self._send(farewell)
                self._send('BBS EXIT OK')
            elif reason == 'goodbye':
                self.detach('goodbye')
                s._run(s._farewell(escape_markup(farewell) if farewell else '73'))
            else:
                self._close_contact(reason)
            return
        if self.inflight:
            after = self.inflight['after']
            if after is None:
                return
            if c._discard_sequence > after:
                self._close_contact('BBS output queue was discarded; delivery unconfirmed.')
                return
            if (c.buffer_sequence > after and c.buffer == 0 and not c.ptt and not c.pending
                    and not (c.data_writer and c.data_writer.pending)):
                event, self.inflight = self.inflight['event'], None
                self.core.output_done(self.sid, event.output_id, 'complete')
            return
        if c.data_writer and c.data_writer.pending or s._data_status()[0]:
            return
        events = self.core.poll(self.sid)
        if not events:
            return
        event = events[0]
        if event.kind == 'transfer':
            lease = self.sid, event.output_id, c.link_generation, s.flow.dial
            try:
                s.bbs_host.offer_snapshot(event.payload, lease=lease)
            except (OSError, ValueError):
                self.transfer_done(lease, 'failed')
            return
        if event.kind in ('exit', 'close'):
            return  # closed state handled at the next owner tick
        write_id = c.send_text(escape_markup(event.text))
        self.inflight = dict(event=event, write_id=write_id, after=None)

    def check_enter(self):
        from ...contact.vchat import HostError
        s = self.session
        if s._closing or s._quitting:
            raise HostError('BBS entry unavailable while this link is closing')
        self.session.require_service('bbs', operator=True, settled=True)
        if not self.settled():
            from ...contact.chat_services import warn
            warn(self.session, 'interactive BBS entry normally waits for a settled off-calling-frequency link')

    def check_term(self, mode, width, height):
        from ...contact.vchat import HostError
        if self.session._closing or self.session._quitting:
            raise HostError('BBS presentation unavailable while this link is closing')
        self.session.require_service('bbs', operator=True, settled=True)
        if not self.remote_view:
            from ...contact.chat_services import warn
            warn(self.session, 'no interactive BBS view; requesting presentation anyway')
        Presentation(mode, width, height, ansi_capable=mode == 'ansi16')

    def command(self, line):
        """True if the explicit local command/BBS client view consumed it."""
        s, c = self.session, self.session.client
        words = line.split()
        if words in (['/status'], ['/help'], ['/help', 'bbs']):
            return False
        if words[:2] == ['/bbs', 'reload']:
            if words != ['/bbs', 'reload'] or self.reload is None or self.core is None:
                s.say('BBS reload is available only for a configured local service.')
            elif self.reload_future is not None:
                s.say('BBS policy reload is already pending.')
            else:
                self.reload_future = self.reload()
                s.say('BBS policy reload requested.')
            return True
        if self.active:
            if words[:1] in (['/stop'], ['/bye'], ['/qsy'], ['/quit']):
                if words[:1] == ['/qsy'] and (self.inflight or c.data_writer and c.data_writer.pending):
                    s.say('Wait for BBS output to settle before QSY, or /stop ends this contact.')
                    return True
                self.detach('operator control')
                return False
            from ...contact.chat_services import warn
            warn(s, 'remote BBS owns this conversation; returning control to the operator')
            self.detach('operator control')
            if words[:1] != ['/bbs']:
                return False
        if words == ['/bbs', 'enter']:
            from ...contact.vchat import HostError
            try:
                self.check_enter()
            except (HostError, ValueError, OSError) as error:
                s._error(error)
                return True
            c.enable_writer()
            self.remote_view, self.remote_ansi = True, False
            self.generation, self.dial = c.link_generation, s.flow.dial
            self.parser = StyleParser()
            self._send('BBS')
            return True
        if words[:2] == ['/bbs', 'term']:
            from ...contact.vchat import HostError
            try:
                mode = words[2].lower()
                width, height = map(int, words[3:]) if len(words) == 5 else (80, 24)
                if len(words) not in (3, 5):
                    raise ValueError()
                self.check_term(mode, width, height)
            except HostError as error:
                s._error(error)
                return True
            except (IndexError, ValueError):
                s.say('Use /bbs term plain or /bbs term ansi16 80 24.')
                return True
            if not self.remote_view:
                c.enable_writer()
                self.remote_view = True
                self.generation, self.dial = c.link_generation, s.flow.dial
                self.parser = StyleParser()
            self.requested_term = mode, width, height
            if mode == 'plain':
                self.remote_ansi = False  # local disable is always immediate
            self._send(f'BBS TERM {mode.upper()} {width} {height}')
            return True
        if self.remote_view:
            if words[:1] in (['/stop'], ['/bye'], ['/qsy'], ['/quit']):
                if words[:1] == ['/qsy'] and c.data_writer and c.data_writer.pending:
                    s.say('Wait for BBS output to settle before QSY, or /stop ends this contact.')
                    return True
                self.detach('operator control')
                return False
            if line.startswith('/'):
                from ...contact.chat_services import warn
                warn(s, 'interactive BBS view owns this conversation; returning control to the operator')
                self.detach('operator control')
                return False
            else:
                self._send(line if line else 'BBS MORE')
            return True
        return False
