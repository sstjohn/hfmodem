# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Board mail. One session owns its drafts, sign-in and outstanding pickup."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import uuid

from ..mailroom import cross
from ..mailroom.address import Box, Incomplete, parse, show
from ..mailroom.room import Draft, Room, _ROWS, target
from ..mailroom.signin import ATTEMPTS, Authority
from ..rpoffice.third_party import permitted
from .presentation import plain

PAGE = 5
BODY_BYTES = 2048
NETWORKS = ('wl', 'rp', 'chat', 'email', 'bbs')
MENU = 'Network? 1 Winlink 2 RadioPost\n3 CHAT 4 E-mail 5 Board'
HELP = 'LIST NEXT READ n REPLY n SEND\nSTATUS KILL n CODE 6 digits Q back'


def refusal(mailbox, box):
    if box.net == 'bbs':
        return
    if mailbox is None or not cross.permission(mailbox.room, mailbox.source, 'bbs', box.net):
        return 'This board does not carry mail to other networks.'


def sender(row):
    return Box(row['net'], row['name'], row['office'])


def subject(row):
    if row['answers'] and row['target_net'] == 'bbs' and row['net'] != 'bbs':
        return cross.reply_subject(row['subject'])
    return row['subject']


def body(row):
    raw = row['raw']
    if row['form'] == 'wl':
        from ..winlink import Message, decompress
        msg = Message.parse(decompress(raw))
        return msg.body.decode('latin-1'), [a.name for a in msg.attachments]
    if row['form'] == 'rp':
        from ..radiopost.message import display_body, open_air
        msg = open_air(raw)
        return display_body(msg), [f[1] for f in (msg.files or []) + (msg.held or [])]
    if row['form'] == 'chat':
        return json.loads(raw)['body'], []
    return raw.decode(), []


def label(box, upper):
    if upper and box.net == 'email':
        return f'{box.name} AT {box.office}'
    return show(box)


def operator(room):
    return Box('bbs', room.mycall or 'SYSOP')


def open_room(root):
    from ..core import config
    from ..core.paths import config_dir, installed_data
    from ..mailroom.migrate import board_mail
    from ..operator.bootstrap import tools_root

    data = os.environ.get('HFMODEM_DATA_DIR')
    station = os.environ.get(config.STATION_ENV)
    if not data or not station:
        checkout, installed = tools_root()
        data = data or (installed_data() if installed else checkout / 'operator-data')
        station = station or (config_dir() if installed else checkout) / 'station.toml'
    room = Room.open(data=Path(data).expanduser(), station=station)
    try:
        board_mail(room, root / 'players.sqlite')
    except BaseException:
        room.close()
        raise
    return room


@dataclass
class MailDraft:
    step: str = 'network'
    net: str = ''
    office: str = ''
    offices: tuple = ()
    name: str = ''
    to: Box | None = None
    subject: str = ''
    answers: int | None = None
    lines: list = field(default_factory=list)
    key: str = field(default_factory=lambda: uuid.uuid4().hex)
    attempted: bool = False

    @property
    def body(self):
        return '\n'.join(self.lines)


class Mailbox:
    """All room operations run on the same worker, including release on disconnect."""

    def __init__(self, session, root):
        self.session = session.id
        self.root = root
        self.auth = Authority(session.callsign, ssh=session.mode == 'ssh')
        self.radio = None if session.mode in ('local', 'ssh') else self.auth.call
        self.upper = session.mode.lower() in ('rtty', 'baudot', 'sitor')
        self.room = None
        self.draft = None
        self.cursor = None

    def run(self, operation, *args):
        if self.room is None:
            self.room = open_room(self.root)
        return operation(*args)

    def close(self):
        if self.room:
            self.room.close()

    def login(self, code):
        return self.auth.login(self.room, code)

    @property
    def source(self):
        return self.auth.account or Box('bbs', self.auth.call)

    def offices(self):
        return tuple(row[0] for row in self.room._rows("""
            SELECT office FROM book WHERE net='rp' UNION SELECT office FROM home WHERE net='rp'
            UNION SELECT domain FROM office_key ORDER BY 1 LIMIT 10"""))

    def rows(self, status=False, number=None, before=None):
        # Use copy numbers so a message for two boxes cannot acknowledge both.
        query = _ROWS if number else """SELECT m.net,m.name,m.office,m.subject,m.answers,c.id AS copy_id,
                    c.net AS target_net,c.name AS target_name,c.office AS target_office,c.state
                    FROM copy c JOIN message m ON m.id=c.message """
        query += "LEFT JOIN board_submission b ON b.message=m.id "
        if status:
            query += "WHERE m.via_door='bbs' AND m.via_peer=? AND (? OR b.session=?)"
            params = [self.auth.call, self.auth.proven, self.session]
        else:
            query += """LEFT JOIN message q ON q.id=m.answers
                LEFT JOIN board_submission origin ON origin.message=q.id
                WHERE upper(c.name)=? AND (
                (c.net IN ('wl','chat') AND c.office='') OR
                (c.net='bbs' AND c.office='' AND (? OR
                    (c.name NOT IN ('SYSOP',?) AND coalesce(b.authenticated,0)=0
                     AND coalesce(origin.authenticated,0)=0 AND (
                         m.proof IN ('none','callsign') OR
                         (m.proof='operator' AND m.net='bbs' AND c.box='out' AND
                          (m.via_door='migrated' OR (q.net='bbs' AND q.name=c.name
                              AND q.proof IN ('none','callsign')))))))) OR
                (? AND EXISTS(SELECT 1 FROM home h WHERE (h.net,h.name,h.office)=(c.net,c.name,c.office))))
                AND (c.net!='rp' OR ? OR c.office=?)
                AND ((c.box='in' AND ?) OR (c.box='mailbox' AND (c.route!='third-party' OR ?)
                    AND (c.expires IS NULL OR c.expires>?))
                    OR (c.box='out' AND c.state IN ('waiting','unconfirmed')
                    AND c.why!='paused' AND c.route!='gateway' AND (c.expires IS NULL OR c.expires>?))
                    OR (c.state IN ('collected','delivered') AND (c.net='bbs' OR EXISTS(
                        SELECT 1 FROM attempt WHERE copy=c.id AND door='bbs' AND outcome='collected'))))"""
            account = self.auth.account
            now = self.room._now()
            station = self.auth.call.partition('-')[0] == self.room.mycall.partition('-')[0]
            params = [self.auth.call, self.auth.proven, self.room.mycall, self.auth.proven,
                      self.auth.ssh, account.office if account and account.net == 'rp' else None,
                      not station or self.auth.proven or self.radio is None,
                      self.radio is None or permitted(self.room.mail.country, self.radio), now, now]
        if number:
            query += ' AND c.id=?'
            params.append(number)
        if before:
            query += ' AND c.id<?'
            params.append(before)
        return self.room._rows(query + ' ORDER BY c.id DESC LIMIT ?', *params, PAGE + 1)

    def listing(self, status, before=None):
        rows = self.rows(status, before=before)
        lines = []
        for row in rows[:PAGE]:
            number = row['copy_id']
            if status:
                state = dict(unconfirmed='May have arrived', taken='Sent', offered='Sending',
                             unread='Filed', read='Read').get(row['state'], row['state'].capitalize())
                lines.append(f"{number} {label(target(row), self.upper)} {state}")
            else:
                mark = '*' if row['state'] not in ('read', 'collected', 'delivered') else ' '
                title = ' '.join(plain(subject(row)).split())
                lines.append(f"{mark}{number} {label(sender(row), self.upper)[:20]} {title[:15]}")
        self.cursor = (status, rows[PAGE-1]['copy_id']) if len(rows) > PAGE else None
        if self.cursor:
            lines.append('NEXT for more')
        if not status and not before:
            lines.append('READ n REPLY n SEND ?')
        return '\n'.join(lines) if rows else ('No submissions.' if status else 'No mail. SEND or ?')

    def kill(self, number):
        with self.room._change():
            if self.rows(True, number) and self.room.withdraw(number):
                return f'{number} withdrawn.'
        return 'Cannot withdraw that copy.'

    def read(self, number, reply):
        with self.room._change():
            rows = self.rows(number=number)
            if not rows:
                return 'No such mail.'
            row, = rows
            if reply:
                return row
            text, files = body(row)
            if row['state'] in ('waiting', 'unconfirmed'):
                if not self.room._claim(rows, radio=self.radio):
                    return 'Mail unavailable.'
            if row['reference'] and row['form'] == 'text':
                return row, plain(f'{subject(row)}\n{text}')
            proof = ' (unverified)' if row['proof'] in ('none', 'callsign') else ''
            heading = f"From {label(sender(row), self.upper)}{proof}\n{row['subject']}\n"
            if files:
                heading += 'Files: ' + ', '.join(files) + '\n'
            return row, plain(heading + text)

    def finish(self, row, complete):
        if row['state'] in ('waiting', 'unconfirmed'):
            outcome, detail = 'collected' if complete else 'dropped', ''
            if complete and target(row).net == 'bbs':
                outcome = 'delivered'
                detail = 'Board read after sign-in' if self.auth.proven else 'Board read by callsign only'
            self.room.settle(row['copy_id'], outcome, detail=detail,
                             station=self.auth.call, kind='collected', door='bbs')
        elif complete and row['state'] == 'unread':
            self.room.read(row['id'], target(row), copy_id=row['copy_id'])

    def letter(self, draft):
        proof = 'office' if self.source.net == 'rp' else 'callsign'
        return Draft('text', draft.key, draft.body.encode(), self.source, proof,
                     draft.subject, self.room._now(), (draft.to,), answers=draft.answers)

    def preview(self, draft):
        if draft.to == Box('bbs', 'SYSOP'):
            draft.to = operator(self.room)
        if draft.to.net == 'bbs':
            route = ('Operator inbox' if draft.to == operator(self.room)
                     else f'Held until {draft.to.name} calls')
        else:
            try:
                form, lost = cross.preview(self.room, self.letter(draft), 'bbs')
            except ValueError as error:
                draft.step = 'text'
                return f'{error}\n.cancel stops.'
            network = {'wl': 'Winlink', 'rp': 'RadioPost', 'chat': 'CHAT'}[form]
            route = f'Via {network}\nNot carried: {", ".join(lost) or "nothing"}.'
        return f'To {label(draft.to, self.upper)}\n{route}\nFile Y/N?'

    def submit(self, draft):
        with self.room._change() as db:
            filed = self.room.file(self.letter(draft), door='bbs', peer=self.auth.call)
            if not filed.ok:
                return filed.why
            db.execute('INSERT OR IGNORE INTO board_submission VALUES(?,?,?)',
                       (filed.id, self.session, self.auth.proven))
            number, = db.execute('SELECT id FROM copy WHERE message=?', (filed.id,)).fetchone()
        return f'Filed {number}. STATUS to check.'


class MailUI:
    def __init__(self, core):
        self.core = core
        self.state = self._executor = self._future = self._reading = None

    @property
    def busy(self):
        return self._future is not None

    @property
    def drafting(self):
        return bool(self.state and self.state.draft)

    def attach(self):
        self.state = Mailbox(self.core.session, self.core.config.state_root)

    def invalidate(self):
        if self.state and self._executor:
            self._executor.submit(self.state.close)
        self.state = self._future = self._reading = None

    def shutdown(self):
        self.invalidate()
        if self._executor:
            self._executor.shutdown(wait=False)

    def _display(self, text):
        self.core._display(text.upper() if self.state.upper else text)

    def _request(self, operation, *args):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bbs-mail')
        self._future = operation, self._executor.submit(self.state.run, operation, *args)
        self.core._busy()
        return True

    def tick(self):
        if not self.busy or not self._future[1].done():
            return
        operation, future = self._future
        self._future = None
        state = self.state
        try:
            result = future.result()
        except Exception:
            if operation == state.submit:
                self._display('Not confirmed. Y retries this mail.')
            else:
                if operation == state.preview:
                    state.draft.step = 'text'
                self._display('Mail unavailable. Try again.')
            return
        if state.auth.wrong >= ATTEMPTS:
            self.core.close(state.session, 'Three wrong codes. Goodbye.')
            return
        if self.core.session.state != 'lobby':
            if operation == state.read and isinstance(result, tuple):
                self._request(state.finish, result[0], False)
            return
        if operation == refusal:
            if result:
                self._display(f'{label(state.draft.to, state.upper)}\n{result}')
                state.draft = None
            else:
                self._ask_subject()
        elif operation == state.offices:
            draft = state.draft
            draft.offices = result
            choices = ''.join(f'{n} {office}\n' for n, office in enumerate(draft.offices, 1))
            self._display(choices + 'Office?')
        elif operation == state.read and not isinstance(result, str):
            if isinstance(result, tuple):
                row, text = result
                self._reading = row, text
                self._page()
            else:
                title = ' '.join(subject(result).split())
                if not title.lower().startswith('re:'):
                    title = 'Re: ' + title
                state.draft = MailDraft(answers=result['id'], subject=title.encode()[:72].decode('utf8', 'ignore'))
                self._address(sender(result))
        else:
            if operation == state.submit:
                state.draft = None
            if result:
                self._display(result)

    def _page(self):
        row, text = self._reading
        end = 1024
        if len(text) > end:
            end = max(text.rfind(' ', 0, end), text.rfind('\n', 0, end)) + 1 or end
        part, rest = text[:end], text[end:]
        self._reading = row, rest
        if self.state.upper:
            part = part.upper()
        self.core._display(part, kind='mail-body',
                           payload=lambda index, total: (row['copy_id'], index + 1 == total))

    def delivered(self, event):
        if event.kind != 'mail-body' or not self._reading:
            return
        row, rest = self._reading
        if event.payload != (row['copy_id'], True):
            return
        if rest:
            self._page()
        else:
            self._reading = None
            self._request(self.state.finish, row, True)

    def skip(self):
        if self._reading:
            row, _ = self._reading
            self._reading = None
            self._request(self.state.finish, row, False)

    def command(self, command):
        state, session = self.state, self.core.session
        verb, _, arg = command.strip().partition(' ')
        verb = verb.upper()
        if verb == 'MAIL':
            verb, _, arg = arg.strip().partition(' ')
            verb = verb.upper() or 'LIST'
        elif verb == 'SYSOP':
            verb, arg = ('SEND', 'bbs:SYSOP ' + arg) if arg else ('LIST', '')
        elif verb == 'AREA' and arg.lower() == 'sysop':
            verb, arg = 'LIST', ''
        elif session.view != 'mail' or verb not in ('', '?', 'HELP', 'CODE', 'LIST', 'NEXT',
                                                    'SEND', 'READ', 'REPLY', 'STATUS', 'KILL'):
            return None
        if self.busy or self._reading:
            self._display('Finish the last request first.')
            return False
        self.core.message_ui.navigate('mail')
        session.view = 'mail'
        arg = arg.strip()
        if verb == 'CODE':
            return self._request(state.login, arg)
        if verb in ('LIST', 'STATUS') and not arg:
            return self._request(state.listing, verb == 'STATUS')
        if verb == 'NEXT' and not arg:
            if not state.cursor:
                self._display('No more mail.')
                return False
            return self._request(state.listing, *state.cursor)
        if verb in ('READ', 'REPLY', 'KILL'):
            if not (arg.isascii() and arg.isdigit() and 0 < int(arg) < 2**63):
                self._display(f'{verb} number')
                return False
            if verb == 'KILL':
                return self._request(state.kill, int(arg))
            return self._request(state.read, int(arg), verb == 'REPLY')
        if verb == 'SEND':
            address, _, subject = arg.partition(' ')
            state.draft = MailDraft(subject=subject.strip())
            if not address:
                self._display(MENU)
                return True
            try:
                return self._address(parse(address, typed_on='uppercase' if state.upper else 'keyboard'))
            except Incomplete as error:
                state.draft.name = error.name
                return self._office()
            except ValueError:
                state.draft = None
                self._display('Give a mailbox or use SEND.')
                return False
        self._display(HELP)
        return verb in ('?', 'HELP', '')

    def _office(self):
        self.state.draft.step = 'office'
        return self._request(self.state.offices)

    def _address(self, box):
        state = self.state
        state.draft.to = box
        if box.net != 'bbs':
            return self._request(refusal, state, box)
        return self._ask_subject()

    def _ask_subject(self):
        draft = self.state.draft
        draft.step = 'subject'
        if draft.subject:
            return self._subject(draft.subject)
        self._display('Subject?')
        return True

    def _subject(self, subject):
        if not subject or len(subject.encode()) > 72:
            self._display('Subject? 1-72 bytes')
            return False
        draft = self.state.draft
        draft.subject, draft.step = subject, 'text'
        self._display('Text. /EX ends. .cancel stops.')
        return True

    def draft_input(self, action):
        state, draft = self.state, self.state.draft
        text = action.strip()
        control = text.upper()
        if self.busy:
            self._display('Wait for the answer.')
            return False
        if control == '.CANCEL' or draft.step == 'confirm' and control == 'N':
            state.draft = None
            self._display('Check STATUS for this mail.' if draft.attempted else 'Draft discarded.')
            return True
        if control.startswith('BBS ') or control in ('G', 'Q', 'EXIT', 'GOODBYE', 'MENU', 'MAIL') or control.startswith('MAIL '):
            self._display('Draft open. .cancel stops.')
            return False
        if draft.step == 'network':
            if text not in ('1', '2', '3', '4', '5'):
                self._display(MENU)
                return False
            draft.net = NETWORKS[int(text) - 1]
            if draft.net == 'rp':
                return self._office()
            draft.step = 'name'
            self._display('Name? Uses lowercase.' if draft.net == 'email' and state.upper else 'Name?')
            return True
        if draft.step in ('office', 'name', 'domain'):
            try:
                if not text or '@' in text or ':' in text or ' ' in text:
                    raise ValueError()
                if draft.step == 'office':
                    if text.isdecimal() and 1 <= int(text) <= len(draft.offices):
                        text = draft.offices[int(text)-1]
                    if '/' in text or '\\' in text:
                        raise ValueError()
                    if draft.name:
                        return self._address(parse(f'rp:{text}/{draft.name}'))
                    draft.office, draft.step = text, 'name'
                    self._display('Name?')
                    return True
                if draft.step == 'domain':
                    return self._address(parse(f'{draft.name}@{text}',
                                               typed_on='uppercase' if state.upper else 'keyboard'))
                if draft.net == 'email':
                    draft.name, draft.step = text, 'domain'
                    self._display('Domain?')
                    return True
                prefix = f'rp:{draft.office}/' if draft.net == 'rp' else draft.net + ':'
                return self._address(parse(prefix + text))
            except ValueError:
                self._display(draft.step.capitalize() + '?')
                return False
        if draft.step == 'subject':
            return self._subject(text)
        if draft.step == 'confirm':
            if control != 'Y':
                self._display('File Y/N?')
                return False
            draft.attempted = True
            return self._request(state.submit, draft)
        if control == '.PREVIEW':
            self._display(f'{draft.subject}\n{draft.body}')
            return True
        if control in ('/EX', '.SEND'):
            if not draft.body.strip():
                self._display('Add text or .cancel.')
                return False
            draft.step = 'confirm'
            return self._request(state.preview, draft)
        line = '' if control == '.BLANK' else action
        if len('\n'.join([*draft.lines, line]).encode()) > BODY_BYTES:
            self._display(f'Limit {BODY_BYTES} bytes. /EX or .cancel')
            return False
        draft.lines.append(line)
        return True
