# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Supervised radio terminal and optional automatic computer-only QSO pilot."""
from bisect import bisect_right
import curses
import queue
import textwrap
import time
import unicodedata
from dataclasses import replace
from datetime import datetime, timezone
from hfmodem.contact.calls import checked
from hfmodem.contact.simulation import asks_repeat
from hfmodem.core.rig import RigError
from hfmodem.station.freedv_reporter import HamDV, Reporter
from .txmark import Tag
from .digital_voice import DIGITAL


PASTE_STARTS, PASTE_ENDS = '[200~', '\x1b[201~'


def edit_layout(value, width):
    """Wrapped text plus the screen position of every insertion point."""
    width = max(2, width)
    rows, positions = [''], []
    row = column = 0
    for char in value:
        size = 0 if unicodedata.combining(char) else 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1
        if char != '\n' and column + size > width:
            rows.append('')
            row, column = row + 1, 0
        positions.append((row, column))
        if char == '\n':
            rows.append('')
            row, column = row + 1, 0
        else:
            rows[row] += char
            column += size
            if column == width:
                rows.append('')
                row, column = row + 1, 0
    positions.append((row, column))
    return rows, positions


def dial_hz(text):
    """A typed dial: MHz up to 60, kHz above that."""
    try:
        value = float(text.replace(',', ''))
        hz = round(value * (1e6 if value < 100 else 1e3))
    except (ValueError, OverflowError):
        hz = 0
    if not 1_000_000 <= hz <= 60_000_000:
        raise ValueError('Type a dial in MHz or kHz, such as 14.236 or 14236.')
    return hz


class Conversation:
    def __init__(self):
        self.anchor = None
        self.lines = []
        self.height = self.top = 0
        self._wrapped = {}

    def move(self, key):
        if key == curses.KEY_END:
            self.anchor = None
            return
        distance = self.height if key in (curses.KEY_PPAGE, curses.KEY_NPAGE) else 1
        if key in (curses.KEY_PPAGE, curses.KEY_UP):
            distance = -distance
        self.top = max(0, self.top + distance)
        self.anchor = self.lines[self.top][:2] if self.top + self.height < len(self.lines) else None

    def _words(self, number, text, width):
        cached = self._wrapped.get(number)
        if cached and cached[:2] == (text, width):
            return cached[2]
        lines, start = [], 0
        words = ' '.join(text.split())
        for line in textwrap.wrap(words, width, break_on_hyphens=False):
            start = words.index(line, start)
            lines.append((number, start, line))
            start += len(line)
        self._wrapped[number] = text, width, lines
        return lines

    def view(self, turns, width, height):
        lines = self.lines = []
        for number, turn in enumerate(turns):
            mode = DIGITAL.get(turn.mode, 'SSB' if turn.mode == 'voice' else turn.mode.upper())
            direction = 'TX interrupted' if turn.cancelled else 'TX' if turn.sent else 'RX'
            title = f'{turn.utc[11:19]}Z  {direction}  {turn.call or "?"}  {mode}'
            signal = turn.signal or {}
            if 'snr_db' in signal:
                title += f': SNR {signal["snr_db"]:+.1f} dB'
            if signal.get('grid'):
                title += '  ' + signal['grid']
            if signal.get('text') and signal['text'] != turn.call:
                title += '  ' + signal['text']
            if abs(signal.get('offset_hz', 0)) >= 10:
                title += f'  {signal["offset_hz"]:+d} Hz off tune'
            if not signal.get('ended', True):
                title += '  end lost'
            lines.append((number, -1, title))
            lines.extend(self._words(number, turn.text, width))
        self.height = height
        self.top = max(0, len(lines) - height)
        if self.anchor is not None:
            # Keep the same character of the same over in view across a rewrap.
            self.top = max(0, bisect_right(lines, self.anchor, key=lambda row: row[:2]) - 1)
        return lines[self.top:self.top + height]


class Terminal:
    def __init__(self, session):
        self.session = session
        self.conversation = Conversation()
        self.keyboard = None
        self.sent_color, self.help_color = curses.A_BOLD, curses.A_DIM
        self.notice = 'Enter sends the ready draft. v confirms/edits the caller; s chooses your report.'
        self.map = self.reporter = getattr(session, 'reporter', None)
        self.qsy = ''
        self.qsy_until = 0.
        self.dial = None
        self.listing = False
        self.page = 0
        self.rows = []
        self.selection = None
        self.editor = self.editor_mode = None
        self.edit_width = 78
        self.edit_height = 10
        self.last_escape = 0.
        self.heard = ''
        self.partner_text = ''
        self.signal = None
        self.reviews = []
        self.draft_text = ''
        self.state_at_draft = ''
        self.receive_ok = True
        self.received_mark = None
        self.mark_evidence = None
        self.mark_redraft = None
        self.auto = None
        if session.simulation is not None:
            from .autotest import AutoTest
            self.auto = AutoTest(self)

    def draft(self, kind, text, *, mode=None):
        self.draft_text = text
        self.state_at_draft = self.session.contact.state
        if mode:
            self.session.make_draft(kind, text, mode=mode)
        else:
            self.session.make_draft(kind, text)
        self.notice = 'Preparing the draft…'

    def exchange(self):
        session = self.session
        if not session.contact.partner:
            self.notice = 'Press v to confirm/edit the caller first.'
        elif self.auto:
            self.draft('exchange', self.session.codec.greeting(session.contact.own_call, session.contact.partner,
                                                 session.facts, session.contact.report_sent))
        elif not session.contact.report_sent:
            self.edit('report', self.offered_report(), 'Your signal report to the partner (e.g. 57)')
        else:
            self.draft('exchange', self.session.codec.exchange(session.contact.own_call, session.contact.partner,
                session.contact.report_sent, session.facts, session.contact.heard, session.cfg.voice.exchange))

    def offered_report(self):
        signal = (self.session.latest or {}).get('recognition', {}).get('signal')
        return self.session.waveform.report(signal) if signal else ''

    def edit(self, kind, value, label):
        self.session.cancel_draft()
        self.editor = dict(kind=kind, value=value, label=label, cursor=len(value), scroll=0)

    def edited(self):
        session = self.session
        kind, value = self.editor['kind'], self.editor['value'].strip()
        if kind == 'dial':
            hz = dial_hz(value)
            self.editor = None
            self.dial = hz, time.monotonic() + 15
            return
        self.editor = None
        session.edits.append(dict(kind=kind, value=value))
        session.event('operator_edit', field=kind, value=value)
        if kind == 'mark_code':
            self.change_mark(Tag('code', value) if value else Tag())
        elif kind == 'call':
            call = checked(value)
            session.select_partner(call)
            self.exchange()
        elif kind == 'report':
            lengths = (2, 3) if session.waveform.name == 'cw' else (2,)
            if len(value) not in lengths or value[0] not in '12345' or any(c not in '123456789' for c in value[1:]):
                raise ValueError('A voice report is two digits: readability 1–5, strength 1–9.')
            session.contact.report_sent = value
            self.exchange()
        elif kind == 'script':
            # The renderer identifies once, after the operator's edit is final.
            self.draft(self.edit_draft_kind, value, mode=self.editor_mode)
        elif kind.startswith('heard_'):
            field = kind.removeprefix('heard_')
            from hfmodem.contact.frame import Over
            contact = session.contact
            contact.heard = replace(contact.heard or Over(), **{field: value})
            contact.copied = replace(contact.copied or contact.heard, **{field: value})
            self.notice = 'Received field updated. v confirms the call; s sets your report; t opens conversation.'

    def heard_event(self, event):
        session = self.session
        if event['kind'] != 'self' or session.waveform.name not in DIGITAL:
            session.latest = event
        text = event.get('content_text', event['recognition']['text'])
        self.received_mark = event.get('transmission_mark')
        self.mark_evidence = event.get('mark_evidence')
        if event['kind'] == 'self':
            self.notice = ('Self copy: ' + text) if event.get('loopback_calls_ok') else 'Self copy: callsign missing; replay/check the audio.'
            return
        self.signal = event['recognition'].get('signal')
        self.heard = text or '(speech segment produced no trusted words)'
        if text:
            self.partner_text = text
        self.reviews = []
        if self.signal and session.waveform.name in DIGITAL:
            session.remember_mode(self.signal, (event['over'] or {}).get('de', ''))
        if not event['over']:
            return
        from hfmodem.contact.frame import Over
        over = Over(**event['over'])
        self.reviews = list(over.review)
        if self.auto and not self.editor:
            self.auto.heard(over, text)
            return
        if (session.waveform.spoken and session.contact.partner
                and text.strip().lower().strip('.!?') == 'over'
                and not any((over.de, over.report, over.name, over.qth))):
            self.notice = 'Over heard; the current draft is unchanged.'
            return
        state = session.contact.state
        session.contact.receive(over)
        if session.monitor:
            self.notice = 'Receive only.'
            return
        session.cancel_draft()
        self.draft_text = ''
        if self.editor or self.keyboard or getattr(session, 'live', None):
            self.notice = 'New over heard; finish your edit to draft a reply.'
            return
        if asks_repeat(text) and session.last_over and over.de in session.contact.partner:
            session.contact.state = state
            self.draft(*session.last_over)
            return
        if self.reviews:
            self.notice = 'Review the heard over; v confirms/edits the call, s sets your report, f asks for a fill.'
            return
        if session.contact.state == 'CONFIRM' or (session.contact.state == 'LISTEN' and not session.contact.partner):
            self.notice = f'First copy: {over.de or "uncertain"}. Press v to confirm or edit.'
        elif session.contact.state == 'FREE':
            session.make_free(over.free)
            self.draft_text = 'Drafting a brief reply…'
            self.notice = 'The local model is drafting from station facts and partner words.'
        elif session.contact.state == 'CLOSE':
            self.draft('close', self.session.codec.close(session.contact.own_call, session.contact.partner))
        else:
            self.exchange()

    def remember_mark_draft(self):
        draft = self.session.draft
        self.mark_redraft = (draft['kind'], draft.get('source_text', draft['text'])) if draft else None

    def change_mark(self, tag):
        if self.auto:
            self.auto.paused = True
        self.session.set_tx_mark(tag)
        self.draft_text = ''
        if self.mark_redraft:
            kind, source = self.mark_redraft
            self.mark_redraft = None
            self.draft(kind, source)
        self.notice = f'TX mark: {tag.label}. Draft regenerated; Space resumes automatic mode.' if self.auto else f'TX mark: {tag.label}.'

    def live_speakers(self):
        session = self.session
        if getattr(session, 'speakers', None) is not None and not (session.test or session.replay):
            return session.speakers

    def _view_map(self, name):
        session = self.session
        modes = session.waveform.modes
        if name not in session.reporters:
            if modes[name].hamdv:
                names = [key for key, mode in modes.items() if mode.hamdv]
                viewer = HamDV(mode=modes[name].spotted, modes=tuple(modes[key].spotted for key in names))
                session.reporters.update(dict.fromkeys(names, viewer))
            else:
                session.reporters[name] = Reporter().start()
        self.map = session.reporters[name]
        self.reporter = self.map.watch() if isinstance(self.map, HamDV) else self.map
        self.selection, self.page, self.rows = None, 0, []

    def peer_key(self, key):
        if key == 'l':
            self.listing = not self.listing
            if self.listing:
                self._view_map(self.session.send_mode)
        elif key == 'x':
            for name, mode in (self.session.waveform.modes or {}).items():
                if mode.hamdv != isinstance(self.map, HamDV):
                    self._view_map(name)
                    break
        elif key in (curses.KEY_RIGHT, curses.KEY_LEFT):
            self.page = max(0, self.page + (1 if key == curses.KEY_RIGHT else -1))
            self.selection = None
        elif isinstance(key, str) and key in '0123456789':
            self.selection = self.rows[int(key) - 1] if 1 <= int(key) <= len(self.rows) else None
        elif key in ('\n', '\r', curses.KEY_ENTER) and self.selection:
            peer, self.selection = self.selection, None
            peers, _ = self.reporter.roster.peers(mode=peer.mode)
            if not self.reporter.ready.is_set() or not any(
                    (p.sid, p.callsign, p.freq, p.sideband) ==
                    (peer.sid, peer.callsign, peer.freq, peer.sideband) for p in peers):
                raise ValueError('Station moved or left. Choose again.')
            if peer.sideband not in ('', 'USB') or not peer.freq:
                raise ValueError('Choose a station with a dial on USB.')
            self.session.retune(peer.freq)
            self.tuned(f'Tuned to {peer.callsign} on {peer.freq / 1e6:.6f} MHz USB.')

    def tuned(self, notice):
        self.listing = False
        self.draft_text = self.heard = self.partner_text = ''
        self.signal, self.reviews = None, []
        self.notice = notice

    def go(self):
        """Tune to the typed dial, once anything still being read out of the last over is done."""
        hz, until = self.dial
        try:
            self.session.retune(hz, leave=True)
        except ValueError:
            if time.monotonic() < until and not self.session.receive_failure:
                self.notice = f'Going to {hz / 1e6:.6f} MHz…'
                return
            self.dial = None
            raise
        except Exception:
            self.dial = None
            raise
        self.dial = None
        self.tuned(f'Tuned to {hz / 1e6:.6f} MHz.')

    def draw_reporter(self, show, width, height):
        from hfmodem.station.freedv_reporter import clipped
        session, client = self.session, self.reporter
        roster = client.roster
        now = datetime.now(timezone.utc)
        own = session.contact.own_call
        peers, _ = roster.peers(show_all=True)
        state = 'Publishing' if self.map.publishing else 'Viewing'
        if isinstance(client, HamDV) and not self.listing and not client.ready.is_set() and not self.map.publishing:
            show('Press l for stations on HamDV')
            return
        if not client.ready.is_set():
            state += ' (offline)'
        tx = ', '.join(p.callsign for p in peers if p.callsign != own and p.freq == session.dial_hz and p.transmitting)
        show(clipped(f'Press l for stations | {state}' + (f' | Transmitting here: {tx}' if tx else ''), width))
        heard = {r.receiver: r.snr for r in roster.recent(now) if r.callsign == own}
        if heard:
            show(clipped('Heard us  ' + ', '.join(f'{c} {s:+g} dB' for c, s in heard.items()), width))
        if time.monotonic() < self.qsy_until:
            show(clipped(self.qsy, width))
        if not self.listing:
            return
        if session.playing or session.waiting:
            show(('PLAYING' if session.playing else 'Waiting to send') + ' | Esc cancels')
        elif session.receiving:
            show('RECEIVING')
        modes = client.modes if isinstance(client, HamDV) else (client.mode,)
        peers = [p for p in peers if p.callsign != own and p.mode in modes]
        size = max(1, min(9, height - 9))
        self.page = min(self.page, max(0, (len(peers) - 1) // size))
        self.rows = peers[self.page * size:(self.page + 1) * size]
        pages = max(1, (len(peers) + size - 1) // size)
        title = client.title if len(modes) > 1 else client.mode
        switch = ' | x map' if any(mode.hamdv != isinstance(client, HamDV)
                                   for mode in (session.waveform.modes or {}).values()) else ''
        show(clipped(f'{title} {self.page + 1}/{pages} Left/Right | 1–9 select | Enter tune{switch} | h hear | l back', width))
        if self.selection:
            show(clipped(f'Tune to {self.selection.callsign} on {self.selection.freq} Hz?', width))
        else:
            show(clipped(self.notice, width))
        for number, peer in enumerate(self.rows, 1):
            dial = f'{peer.freq / 1e6:.6f}' if peer.freq else '-'
            prefix = f'{number} {dial:>9} {peer.sideband or "-":3} '
            if len(modes) > 1:
                prefix += f'{peer.mode} '
            show(clipped(prefix + peer.line(session.cfg.station.grid, now, width), width))

    def macro(self, number):
        session = self.session
        contact = session.contact
        call, own = contact.partner, contact.own_call
        if number in (2, 3, 4, 5) and not call:
            raise ValueError('No call yet. Ctrl-K takes it from what was received.')
        report = contact.report_sent
        if number in (3, 4) and not report:
            raise ValueError('Choose your report with s before opening the typing line.')
        serial = f'{len(session.contacts) + 1:03d}'
        return (f'CQ CQ CQ. This is {own}, {own}. Over.',
                f'{call}, this is {own}, {own}. Over.',
                f'{call}, this is {own}. You are {report}, {report}. Grid {session.cfg.station.grid}. Over.',
                f'{call}, {report}, {serial}, {serial}.',
                f'{call}, this is {own}. Thank you, 73.',
                f'This is {own}.', f'QRZ, this is {own}. Over.')[number - 1]

    def read(self, screen):
        """One key, or pasted text as ('paste', text), so that its letters never act as keys."""
        key = screen.get_wch()
        if key != '\x1b':
            return key
        screen.timeout(25)
        try:
            taken = ''
            for expected in PASTE_STARTS:
                try:
                    following = screen.get_wch()
                except curses.error:
                    following = None
                if following != expected:
                    if following is not None:
                        (curses.ungetch if isinstance(following, int) else curses.unget_wch)(following)
                    for char in reversed(taken):
                        curses.unget_wch(char)
                    return key
                taken += following
            screen.timeout(1000)
            text = ''
            while not text.endswith(PASTE_ENDS):
                try:
                    following = screen.get_wch()
                except curses.error:
                    break
                if isinstance(following, str):
                    text += following
            return 'paste', text.removesuffix(PASTE_ENDS)
        finally:
            screen.timeout(40)

    def paste(self, text):
        text = ''.join(c for c in ' '.join(text.split()) if c.isprintable())
        if self.keyboard:
            self.keyboard.edit(self.keyboard.waiting + text)
        elif self.editor:
            value, cursor = self.editor['value'], self.editor['cursor']
            text = text[:max(0, 1000 - len(value))]
            self.editor.update(value=value[:cursor] + text + value[cursor:], cursor=cursor + len(text))
            self.editor.pop('column', None)
        else:
            self.notice = 'Pasted text ignored. Open a line to type in first: k, e or g.'

    def type_key(self, key):
        line, session = self.keyboard, self.session
        if key in ('\x03', '\x11'):
            session.finish_playback(cancelled=True)
            self.keyboard = None
            return False
        if key in ('\t', '\x1b'):
            if session.playing:
                line.turn()
            elif key == '\x1b' or session.live:
                session.finish_playback(cancelled=True)
                self.keyboard = None
            else:
                session.begin_live(line)
                self.draft_text = ''
                self.notice = ''
        elif key == '\x0b' and not session.live:
            if not session.contact.heard or not session.contact.heard.de:
                raise ValueError('No callsign heard yet.')
            session.select_partner(session.contact.heard.de)
        elif key == '\x05' and not session.live:
            if not session.contact.partner:
                raise ValueError('No call yet. Ctrl-K takes it from what was received.')
            session.log_contact()
            self.notice = 'Contact logged.'
        elif isinstance(key, int) and curses.KEY_F1 <= key <= curses.KEY_F7:
            number = key - curses.KEY_F1 + 1
            line.edit(line.waiting + self.macro(number) + '\n')
            if number == 1 and not session.live:
                session.begin_live(line)
                self.draft_text = ''
                self.notice = ''
        elif key in ('\n', '\r', curses.KEY_ENTER):
            line.edit(line.waiting + '\n')
        elif key in (curses.KEY_BACKSPACE, '\x7f', '\b'):
            line.edit(line.waiting[:-1])
        elif isinstance(key, str) and key.isprintable():
            line.edit(line.waiting + key)
        return True

    def key(self, key):
        session = self.session
        if self.keyboard:
            return self.type_key(key)
        if key == 'u' and not self.editor and not self.listing:
            self.notice = session.filters.toggle() if session.filters else 'No filter control on this radio.'
            return True
        live = getattr(session, 'live', None)
        if live and key not in ('\x1b', 'q', '\x03'):
            if key == ' ':
                if live.deadline is None:
                    session.finish_playback(cancelled=True)
                    self.notice = 'Cancelled.'
                else:
                    live.stop.set()
            return True
        if key == '\x03' and live:
            session.finish_playback(cancelled=True)
            return False
        if key == '\x1b':
            self.listing = False
            self.selection = None
            now = time.monotonic()
            session.finish_playback(cancelled=True)
            if getattr(session, 'speakers', None) is not None:
                session.speakers.discard(replay_only=True)
            session.cancel_draft()
            self.editor = self.dial = None
            self.draft_text = ''
            if self.auto:
                self.auto.paused = True
                self.auto.ready_at = self.auto.listen_at = self.auto.next_cq_at = None
            self.notice = 'Cancelled and unkeyed. Esc again within 2s quits; c drafts CQ.'
            if now - self.last_escape < 2:
                return False
            self.last_escape = now
            return True
        if self.editor:
            editor = self.editor
            value, cursor = editor['value'], min(editor['cursor'], len(editor['value']))
            if key in ('\n', '\r', curses.KEY_ENTER):
                self.edited()
            elif key in (curses.KEY_LEFT, curses.KEY_RIGHT):
                editor['cursor'] = max(0, min(len(value), cursor + (-1 if key == curses.KEY_LEFT else 1)))
                editor.pop('column', None)
            elif key in (curses.KEY_HOME, '\x01'):
                editor['cursor'] = 0
                editor.pop('column', None)
            elif key in (curses.KEY_END, '\x05'):
                editor['cursor'] = len(value)
                editor.pop('column', None)
            elif key in (curses.KEY_UP, curses.KEY_DOWN, curses.KEY_PPAGE, curses.KEY_NPAGE):
                _, positions = edit_layout(value, self.edit_width)
                row, column = positions[cursor]
                editor.setdefault('column', column)
                amount = self.edit_height if key in (curses.KEY_PPAGE, curses.KEY_NPAGE) else 1
                row += -amount if key in (curses.KEY_UP, curses.KEY_PPAGE) else amount
                row = max(0, min(positions[-1][0], row))
                choices = [i for i, point in enumerate(positions) if point[0] == row]
                editor['cursor'] = min(choices, key=lambda i: abs(positions[i][1] - editor['column']))
            elif key in (curses.KEY_BACKSPACE, '\x7f', '\b'):
                editor['value'] = value[:max(0, cursor - 1)] + value[cursor:]
                editor['cursor'] = max(0, cursor - 1)
                editor.pop('column', None)
            elif key == curses.KEY_DC:
                editor['value'] = value[:cursor] + value[cursor + 1:]
                editor.pop('column', None)
            elif key == '\x15':
                editor['value'], editor['cursor'] = value[cursor:], 0
                editor.pop('column', None)
            elif key == '\x0b':
                editor['value'] = value[:cursor]
                editor.pop('column', None)
            elif isinstance(key, str) and key.isprintable() and len(value) < 1000:
                editor['value'] = value[:cursor] + key + value[cursor:]
                editor['cursor'] = cursor + len(key)
                editor.pop('column', None)
            return True
        if key == 'q':
            session.finish_playback(cancelled=True)
            return False
        if key == 'h' and self.live_speakers():
            session.speakers.toggle()
            return True
        if key == 'g' and not session.playing:
            if not session.tune_radio:
                raise ValueError('This session has no radio to tune.')
            self.listing = False
            self.edit('dial', '', 'Dial, in MHz or kHz (14.236 or 14236)')
            return True
        if self.reporter and (self.listing or key == 'l'):
            self.peer_key(key)
            return True
        if key in (curses.KEY_PPAGE, curses.KEY_NPAGE, curses.KEY_UP, curses.KEY_DOWN, curses.KEY_END):
            self.conversation.move(key)
            return True
        if self.auto and key == ' ':
            self.auto.paused = not self.auto.paused
            if self.auto.paused:
                self.auto.finished(session.finish_playback(cancelled=True))
                self.notice = 'Automatic computer QSO paused. Space resumes; q quits.'
            else:
                self.auto.ready()
                self.auto.listen_at = time.monotonic()
                self.notice = 'Automatic computer QSO resumed.'
            return True
        if session.playing:
            return True
        if key == 'p' and session.latest:
            session.replay_heard()
            return True
        if session.monitor:
            return True
        if key in ('k', ' ') and session.waveform.spoken and not self.auto and not session.test:
            if key == 'k':
                from .livetalk import Keyboard
                if session.waiting:
                    session.cancel_draft()
                self.keyboard = Keyboard(session)
                self.notice = 'Type ahead. Tab sends.'
            else:
                session.begin_live()
                if session.live:
                    self.draft_text = self.notice = ''
                else:
                    self.notice = 'Use --mic or --mic NAME. Listing inputs…'
            return True
        if key == 'x' and session.waveform.name in DIGITAL:
            if self.auto:
                self.auto.paused = True
            ready = session.draft
            name = session.change_mode()
            self.notice = 'Preparing the draft…' if ready else f'You will send {DIGITAL[name]}. Replies use the mode you heard.'
            return True
        if key in ('m', 'd', 'z'):
            if not session.test:
                self.notice = 'Mark controls are available in computer test mode.'
                return True
            if self.auto:
                self.auto.paused = True
            self.remember_mark_draft()
            if key == 'd':
                self.edit('mark_code', session.tx_mark.code, 'Four-digit implicit code (blank switches marking off)')
            else:
                self.change_mark(Tag() if key == 'z' or session.tx_mark.mode == 'hfmodem' else Tag('hfmodem'))
            return True
        if key in ('\n', '\r', curses.KEY_ENTER):
            if not self.receive_ok:
                self.notice = 'Receive failed; restart before sending.'
            else:
                session.send()
                if session.waiting:
                    self.notice = 'Your over goes out as soon as the other station has finished. Esc stops it.'
        elif key == 'a':
            session.play(preview=True)
        elif key == 'c':
            if self.auto:
                self.auto.cq()
                return True
            session.reset_partner()
            session.history.clear()
            session.edits.clear()
            self.heard, self.partner_text, self.signal = '', '', None
            from .runtime import utc
            session.contact_started = utc()
            self.draft('cq', self.session.codec.cq(session.contact.own_call))
        elif key == 'v':
            if self.auto:
                self.auto.paused = True
            call = session.contact.heard.de if session.contact.heard else session.contact.partner
            self.edit('call', call, 'Confirmed partner callsign')
        elif key == 's':
            if self.auto:
                self.auto.paused = True
            self.edit('report', session.contact.report_sent or self.offered_report(), 'Your signal report to the partner')
        elif key in ('h', 'n', 'w'):
            field = {'h': 'report', 'n': 'name', 'w': 'qth'}[key]
            heard = session.contact.heard
            self.edit('heard_' + field, getattr(heard, field, ''), 'Confirmed received ' + field)
        elif key == 'e':
            if self.auto:
                self.auto.paused = True
            text = session.draft['text'] if session.draft else self.draft_text
            self.editor_mode = session.draft.get('waveform') if session.draft and session.waveform.name in DIGITAL else None
            self.edit_draft_kind = session.draft['kind'] if session.draft else 'free'
            self.edit('script', text, 'Edit the next over (existing callsign and ending are preserved)')
        elif key == 'b':
            if not session.contact.partner:
                self.notice = 'Confirm the partner with v first.'
            else:
                self.draft('close', self.session.codec.close(session.contact.own_call, session.contact.partner))
        elif key == 'f':
            self.draft('fill', self.session.codec.fill(session.contact.own_call, session.contact.missing() or 'last over'))
        elif key in ('t', 'r'):
            if not session.contact.partner:
                self.notice = 'Confirm the partner with v first.'
            elif key == 'r' and session.contact.state != 'FREE':
                self.notice = 'Redraft applies to FREE only; t opens conversation.'
            else:
                session.contact.state = 'FREE'
                heard = self.partner_text or 'The operator opens conversation.'
                session.make_free(heard)
                self.draft_text = 'Drafting a brief reply…'
        return True

    def draw(self, screen):
        session = self.session
        screen.erase()
        height, width = screen.getmaxyx()
        if self.editor:
            self.draw_editor(screen, height, width)
            return
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        width = max(1, width - 1)
        header, footer = [], []

        def show(text, attr=0):
            header.append((text, attr))

        mode = 'COMPUTER AUDIO — NO RIG' if session.test else 'RECEIVE ONLY' if session.monitor else 'RADIO'
        speakers = self.live_speakers()
        hear = f' | Hear {"on" if speakers.enabled else "off"}' if speakers else ''
        sending = session.reply_mode() if self.keyboard or getattr(session, 'live', None) else session.send_mode
        show(f'{sending.upper()} | {mode} | {session.contact.own_call} | {session.contact.state}{hear}', curses.A_BOLD)
        if self.reporter:
            self.draw_reporter(show, width, height)
            if self.listing:
                self._paint(screen, header, width, height)
                return
        if session.dial_hz:
            setting = getattr(session, 'rx_filter', None)
            width_text = f' | {setting.effective} Hz' if setting else ''
            show(f'Dial {session.dial_hz / 1e6:.6f} MHz{width_text} | {session.cfg.selected_rig.upper()}')
        if session.test or self.received_mark or self.mark_evidence:
            mark = 'TX mark: ' + session.tx_mark.label + (' (shared key)' if session.watermark_key else '')
            if self.received_mark:
                mark += ' | RX mark: ' + Tag(**self.received_mark).label
            elif self.mark_evidence:
                mark += f" | RX mark: {self.mark_evidence['evidence']} distinct words in {self.mark_evidence['overs']} overs"
            show(mark)
        if self.auto:
            show('AUTOMATIC SIMULATED QSO' + (' — PAUSED' if self.auto.paused else '')
                 + ' | Space pauses/resumes | say 73 to finish')
            if self.auto.options.report:
                show('Simulated report to send: ' + self.auto.options.report)
        if session.waveform.name != 'cw' and session.cfg.voice.synthesis_backend == 'piper':
            show('Banjo / Timothy Ferguson; Data Craftsman CC BY 4.0; base Jenny (Dioco)')

        def bottom(text, attr=0):
            footer.append((text, attr))

        if session.contact.heard:
            over = session.contact.heard
            bottom(f'Call: {over.de or "?"} | report received: {over.report or "?"} | name: {over.name or "?"} | QTH: {over.qth or "?"}')
        if self.reviews:
            bottom('REVIEW: ' + ' | '.join(self.reviews), curses.A_BOLD)
        talking = getattr(session, 'live', None)
        if talking or self.keyboard:
            bottom(talking.status() if talking else 'Type ahead. Tab sends.', curses.A_REVERSE | curses.A_BOLD)
            if self.keyboard:
                bottom(self.keyboard.sent.replace('\n', ' ')[-width:], self.sent_color)
                bottom(('> ' + self.keyboard.waiting.replace('\n', '|'))[-width:])
                bottom('^C stop+quit  Tab send/turn  Esc turn  Enter phrase  ^Q quit', self.help_color)
                bottom('F1 CQ  F2-F7 macros  ^K call  ^E log', self.help_color)
            else:
                bottom('Space finish | Esc stop now | Give your call sign.')
        elif not session.monitor:
            title = 'DRAFT'
            if session.waveform.name in DIGITAL and (session.draft or session.pending):
                title += ' | ' + DIGITAL[session.draft_mode] + ' | x change mode'
            if session.draft:
                title += f' | {session.draft["duration_s"]:.1f}s'
            if session.pending:
                title += ' | Working…'
            if session.playing:
                title += ' | PLAYING — Esc cancels immediately'
            elif getattr(session, 'waiting', False):
                title += ' | Waiting to send — Esc cancels'
            bottom(title, curses.A_BOLD)
            draft = session.draft['text'] if session.draft else self.draft_text
            rows = textwrap.wrap(draft, width) or ['']
            limit = max(3, height // 8)
            if len(rows) > limit:
                rows[limit - 1] = rows[limit - 1][:max(0, width - 20)] + '…  e reads full text'
            for row in rows[:limit]:
                bottom(row)
        if session.contacts:
            bottom('CONTACTS  ' + ' | '.join(f'{r["call"]} sent {r["report_sent"]} received {r["report_received"]}'
                                           for r in session.contacts[-3:]))
        limit = max(2, height // 3) if self.notice.startswith('Use --mic') else 2
        for row in textwrap.wrap(self.notice, width, max_lines=limit, placeholder='…') or ['']:
            bottom(row)
        if not talking and not self.keyboard:
            if not session.monitor and not session.test and session.waveform.spoken:
                bottom('Space microphone | k type to speak')
            bottom('Up/Down scroll | PgUp/PgDn page | End latest'
                   + (' | g frequency' if session.tune_radio else '')
                   + (' | u filter' if getattr(session, 'filters', None) else '')
                   + (' | x mode' if session.waveform.name in DIGITAL and not session.monitor else ''))
            keys = '' if session.monitor else 'Enter send | a preview | '
            if speakers:
                keys += 'h hear | '
            if self.reporter:
                keys += 'l peers | '
            bottom(keys + 'p replay | Esc stop | q quit')
            if not session.monitor:
                bottom('c CQ | v call | s report | e edit | t talk | r redraft | f fill | b say 73')
                if session.test:
                    bottom('m hfmodem/off | d four-digit code | z mark off')
        bottom('Record: ' + str(session.directory))

        status = 'CONVERSATION'
        turns = list(getattr(session, 'conversation', ()))
        live = getattr(session, 'running', None)
        if live and (live.turn.text or not (live.turn.signal or {}).get('tentative')):
            turns.append(live.turn)
        if getattr(session, 'receiving', False):
            status = 'RECEIVING'
            if session.signal and not session.signal.get('tentative'):
                label = DIGITAL.get(session.signal.get('waveform', session.waveform.name), '')
                status += ' | ' + session.waveform.describe(session.signal) + ' | ' + label
        view = self.conversation
        rows = view.view(turns, width, max(1, height - len(header) - len(footer) - 1))
        if view.top + view.height < len(view.lines):
            status = 'More below | End latest | ' + status
        show(status, curses.A_BOLD)
        for _, offset, text in rows:
            show(text, curses.A_BOLD if offset < 0 else 0)
        header.extend([('', 0)] * (height - len(footer) - len(header)))
        self._paint(screen, header + footer, width, height)

    @staticmethod
    def _paint(screen, rows, width, height):
        for line, (text, attr) in enumerate(rows[:height]):
            try:
                screen.addnstr(line, 0, text, width, attr)
            except curses.error:
                pass
        screen.refresh()

    def draw_editor(self, screen, height, width):
        editor = self.editor
        self.edit_width = max(2, width - 2)
        start = min(5, max(1, height - 3))
        self.edit_height = max(1, height - start - 2)
        rows, positions = edit_layout(editor['value'], self.edit_width)
        cursor = min(editor['cursor'], len(editor['value']))
        row, column = positions[cursor]
        scroll = min(editor['scroll'], max(0, len(rows) - self.edit_height))
        if row < scroll:
            scroll = row
        elif row >= scroll + self.edit_height:
            scroll = row - self.edit_height + 1
        editor['scroll'] = scroll
        def put(y, text, attr=0):
            if 0 <= y < height - 1:
                try:
                    screen.addnstr(y, 0, text, max(1, width - 1), attr)
                except curses.error:
                    pass
        put(0, f'EDIT | {self.session.contact.own_call} | {self.session.contact.state}', curses.A_BOLD)
        put(1, editor['label'])
        put(2, 'Arrows move | Home/End | Backspace/Delete | Ctrl-U/K trim | Enter accepts | Esc cancels')
        if start > 3:
            put(3, 'HEARD: ' + self.heard[-max(1, width - 9):])
        for i, text in enumerate(rows[scroll:scroll + self.edit_height]):
            put(start + i, text, curses.A_REVERSE)
        put(height - 2, f'Character {cursor + 1}/{len(editor["value"]) + 1} | Enter accepts; another Enter sends')
        try:
            curses.curs_set(1)
            screen.move(start + row - scroll, column)
        except curses.error:
            pass
        screen.refresh()

    def run(self, screen):
        print('\x1b[?2004h', end='', flush=True)  # The terminal marks pasted text.
        try:
            self._run(screen)
        finally:
            print('\x1b[?2004l', end='', flush=True)

    def _run(self, screen):
        screen.timeout(40)
        if hasattr(curses, 'set_escdelay'):
            curses.set_escdelay(25)
        if curses.has_colors():
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_YELLOW, -1)
            self.sent_color, self.help_color = curses.color_pair(1), curses.color_pair(2)
        screen.keypad(True)
        if not self.session.monitor:
            self.draft('cq', self.session.codec.cq(self.session.contact.own_call))
        while not self.session.stop.is_set():
            try:
                self.step()
                self.draw(screen)
                try:
                    key = self.read(screen)
                except curses.error:
                    continue
                if isinstance(key, tuple):
                    self.paste(key[1])
                elif not self.key(key):
                    return
            except KeyboardInterrupt:
                self.session.finish_playback(cancelled=True)
                return
            except (ValueError, RuntimeError, OSError, RigError) as exc:
                if self.auto:
                    self.auto.paused = True
                self.notice = str(exc)

    def step(self):
        """One nonblocking terminal iteration, also usable by a headless rehearsal."""
        self.session.check_receive()
        if self.session.receive_failure:
            self.receive_ok = False
            self.session.cancel_draft()
            if self.auto:
                self.auto.paused = True
            if self.session.playing and not self.session.playing['preview']:
                self.keyboard = None
                self.session.finish_playback(cancelled=True)
                self.notice = 'Receive failed; playback cancelled and unkeyed. Restart the session.'
        if getattr(self.session, 'live', None):
            try:
                if self.session.receive_failure:
                    self.session.finish_playback(cancelled=True)
                else:
                    self.session.poll_live()
                    if not self.session.live:
                        self.notice = 'Voice key limit reached. Transmission stopped.'
            finally:
                if not self.session.live:
                    self.keyboard = None
        if self.session.output_done.is_set() and self.session.playing:
            playing = self.session.finish_playback()
            self.keyboard = None
            if playing.get('audio_status'):
                playing['notice'] = f"Over cut off: {playing.get('notice') or playing['audio_status']}. The rest was not sent."
            self.notice = (playing.get('truncation') or playing.get('notice') or
                           ('Playback failed or cancelled; draft retained for review.' if playing['cancelled'] else
                            'Listening for the replying station. c prepares another CQ.'))
            if not playing['cancelled'] and playing['draft']['kind'] == 'cq' and not self.auto:
                self.notice = 'Listening. Enter repeats this CQ; c prepares a CQ; v confirms the caller.'
            if self.auto:
                self.auto.finished(playing)
        if getattr(self.session, 'waiting', False):
            self.session.take_turn()
        if self.dial:
            self.go()
        result = self.session.poll_draft()
        if result:
            self.draft_text = result['text']
            if result.get('review_error'):
                self.notice = result['review_error'] + '. e edits this text; r redrafts; f asks for a fill.'
                if self.auto:
                    self.auto.paused = True
                    self.auto.ready_at = None
            else:
                self.notice = 'Reply ready; playing through the computer speakers.' if self.auto else 'Draft ready. Review it, then Enter sends.'
                if self.auto:
                    self.auto.ready()
        # A new heard over invalidates a pending reply before any automatic playback.
        if not self.session.playing:
            try:
                event = self.session.events.get_nowait()
            except queue.Empty:
                event = None
            if event:
                if event['kind'] in ('heard', 'self'):
                    self.heard_event(event)
                else:
                    self.notice = event.get('text', '')
                    if event['kind'] == 'receive_error':
                        self.receive_ok = False
                        self.session.cancel_draft()
                        if self.auto:
                            self.auto.paused = True
        if filters := getattr(self.session, 'filters', None):
            self.notice = filters.update() or self.notice
        if self.reporter and self.reporter.roster.notices and not self.editor and time.monotonic() >= self.qsy_until:
            self.qsy = self.reporter.roster.notices.popleft()
            self.qsy_until = time.monotonic() + 15
        if self.auto and self.session.events.empty():
            self.auto.tick()


def run(session):
    curses.wrapper(Terminal(session).run)
