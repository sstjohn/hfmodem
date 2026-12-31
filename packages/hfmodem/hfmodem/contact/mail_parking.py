# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from datetime import datetime, timezone
import hashlib
import json
import math
import re

from ..core.session_transcript import Said
from ..kestrel.broadcast import Broadcast, encode_ui


PENDING = frozenset(('queued', 'in_flight', 'uncertain'))
TERMINAL = frozenset(('delivered', 'cancelled', 'expired'))
STORE_MAX_BYTES = 32 * 1024 * 1024
ENVELOPE_MAX_BYTES = 8192
NOTICE_COOLDOWN_S = 1800
LIFECYCLE_RESERVE_BYTES = 2048
COOLDOWN_RESERVE_BYTES = 512
ERROR_MAX_BYTES = 512
DEFAULT_SETTINGS = dict(parking=True, relay=True, expiry_days=30,
                        per_destination=100, total=1000)


class ParkingDisabled(ValueError):
    pass


def parking_address(value):
    from ..kestrel.rx.broadcast import packetize
    if not isinstance(value, str):
        raise ValueError('Parking requires a radio callsign')
    match = re.fullmatch(r'([A-Z0-9]{1,7})(?:-([0-9]{1,2}))?', value.upper())
    if match is None or match[1] in ('ALL', 'CQ'):
        raise ValueError('Parking requires an individual radio callsign')
    base, ssid = match[1], int(match[2] or 0)
    if not any(c.isalpha() for c in base) or not any(c.isdigit() for c in base):
        raise ValueError('Parking requires an individual radio callsign')
    call = base + (f'-{ssid}' if ssid else '')
    encode_ui(call, call, b'<SMP>', command=1)
    packetize(Broadcast(1, call, call, b'<SMP>'))
    return call


def validate_content(subject, body, *, local=False):
    if not isinstance(subject, str) or not isinstance(body, str):
        raise ValueError('VMail subject and body must be text')
    if (local and not subject) or any(c in subject for c in '<>\r\n') or any(c in body for c in '<>'):
        raise ValueError('A VMail needs a one-line subject, and no < or > in it or its text')
    normalized = body.replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\r\n')
    from .vchat import VMAIL_MAX
    if len(subject) + len(normalized) > VMAIL_MAX:
        raise ValueError(f'VMail subject plus body exceeds the {VMAIL_MAX}-character admission limit')


def _utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _key(owner, sender, recipient, composed, subject, body):
    if composed is None:
        return None
    fields = [owner, sender, recipient, composed, subject, body]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def _notice_key(owner, recipient):
    return parking_address(owner) + '/' + parking_address(recipient)


def _error_text(error):
    return str(error).encode('utf-8')[:ERROR_MAX_BYTES].decode('utf-8', errors='ignore')


def _settings(settings):
    if not isinstance(settings, dict) or settings.keys() != DEFAULT_SETTINGS.keys():
        raise ValueError('invalid parking settings')
    if any(type(settings[k]) is not bool for k in ('parking', 'relay')):
        raise ValueError('invalid parking switches')
    if any(type(settings[k]) is not int or settings[k] < 1
           for k in ('expiry_days', 'per_destination', 'total')):
        raise ValueError('parking limits must be positive integers')


def validate_snapshot(data):
    from .vchat import canonical_call
    if (not isinstance(data, dict) or type(data.get('version')) is not int
            or data['version'] != 1):
        raise ValueError('unsupported parking snapshot schema')
    _settings(data['settings'])
    if (type(data['next_id']) is not int or data['next_id'] < 1
            or not isinstance(data['records'], list)
            or not isinstance(data['dedup'], dict)
            or not isinstance(data['cooldowns'], dict)):
        raise ValueError('invalid parking snapshot')
    ids, dedup = set(), {}
    for row in data['records']:
        if not isinstance(row, dict) or type(row.get('id')) is not int:
            raise ValueError('invalid parking record')
        if row['id'] in ids or not 0 < row['id'] < data['next_id']:
            raise ValueError('invalid parking record ID')
        ids.add(row['id'])
        for name in ('owner', 'from', 'to', 'via'):
            address = canonical_call if row.get('origin') == 'direct' else parking_address
            if address(row[name]) != row[name]:
                raise ValueError('noncanonical parking address')
        validate_content(row['subject'], row['body'])
        composed = row['composed_utc']
        if composed is not None:
            datetime.strptime(composed, '%Y-%m-%d %H:%M:%S')
        for name in ('received_unix', 'expires_unix'):
            if type(row[name]) not in (int, float) or not math.isfinite(row[name]):
                raise ValueError('invalid parking timestamp')
        for name in ('received_utc', 'estimated_composed_utc'):
            datetime.strptime(row[name], '%Y-%m-%dT%H:%M:%SZ')
        for name in ('delivered_utc', 'cancelled_utc', 'expired_utc'):
            if row[name] is not None:
                datetime.strptime(row[name], '%Y-%m-%dT%H:%M:%SZ')
        if (row['origin'] not in ('local', 'remote', 'direct')
                or row['state'] not in PENDING | TERMINAL
                or type(row['attempts']) is not int or row['attempts'] < 0
                or type(row['cancel_requested']) is not bool
                or not isinstance(row['last_error'], (str, type(None)))
                or not isinstance(row['notification'], dict)):
            raise ValueError('invalid parking record state')
        if row['notification']:
            _validate_notice(row['notification'])
        key = _key(row['owner'], row['from'], row['to'], composed,
                   row['subject'], row['body'])
        if row['dedup_key'] != key or key is not None and key in dedup:
            raise ValueError('invalid parking deduplication identity')
        if key is not None:
            dedup[key] = row['id']
    if data['dedup'] != dedup:
        raise ValueError('invalid parking deduplication index')
    for key, notice in data['cooldowns'].items():
        owner, recipient = key.split('/')
        if key != _notice_key(owner, recipient) or not isinstance(notice, dict):
            raise ValueError('invalid parking notification identity')
        _validate_notice(notice)


def _validate_notice(notice):
    if set(notice) != {'last_attempt', 'next_eligible', 'last_sent'}:
        raise ValueError('invalid parking notification fields')
    for field in ('last_attempt', 'next_eligible', 'last_sent'):
        value = notice[field]
        if value is None and field == 'last_sent':
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('invalid parking notification timestamp')
    if notice['next_eligible'] < notice['last_attempt'] + NOTICE_COOLDOWN_S:
        raise ValueError('invalid parking notification cooldown')

class RefusedMail(ValueError):
    def __init__(self, tag, notice=''):
        self.tag, self.notice = tag, notice


class MailParking:
    def __init__(self, session, store, *, local=True):
        self.local = local
        self._contact = object()
        self.session = session
        self.letters = []
        self.store = store
        self.draft = None
        self.collected = False
        self.started = None
        self.stopped = None
        self.candidates = {}
        self.notifying = None
        self.clear_since = None
        self.clear_context = None
        self.busy_events = None

    @property
    def parking_enabled(self):
        return self.store.settings['parking']

    @property
    def relay_enabled(self):
        return self.store.available and self.store.settings['relay']

    @property
    def active(self):
        s = self.session
        return s.mail_ack.busy or bool(self.started == s.client.link_generation
                                       and self.stopped != self.started and self.peek_pending())

    def peek_pending(self):
        s = self.session
        if not self.local or not self.store.available or not s.peer:
            return []
        # Guards and projections must observe the same committed lifecycle state.
        return self.store.peek_pending(s.client.mycall, s.peer, snapshot=False)

    def pending(self):
        s = self.session
        if not self.local or not self.store.available or not s.peer:
            return []
        try:
            return self.store.pending(s.client.mycall, s.peer, snapshot=False)
        except OSError as error:
            s.say(f'VMail queue unavailable: {error}')
            return []
        except ValueError:
            return []

    def summary(self):
        s = self.session
        if not self.store.available:
            return f'VMail queue unavailable: {self.store.error}'
        settings = self.store.settings
        try:
            count = len(self.store.pending(s.client.mycall, snapshot=False))
        except (OSError, ValueError) as error:
            return f'VMail queue unavailable: {error}'
        return (f'VMail parking {"on" if settings["parking"] else "off"}; '
              f'relay notices {"on" if settings["relay"] else "off"}; {count} pending; '
              f'expiry {settings["expiry_days"]} days; limits '
              f'{settings["per_destination"]}/destination, {settings["total"]} total')

    def deposit(self, mail):
        if not self.session.service_ready('mail', reply=True):
            return
        s, c = self.session, self.session.client
        try:
            if len(mail.wire().encode('utf-8')) > ENVELOPE_MAX_BYTES:
                raise ValueError('VMail envelope exceeds 8 KiB')
            record, duplicate = self.store.accept(
                owner=c.mycall, sender=mail.sender or s.peer, recipient=mail.recipient,
                via=s.peer, subject=mail.subject, body=mail.body, composed=mail.composed,
                contact=(self._contact, c.link_generation))
        except ParkingDisabled as error:
            s.say(str(error))
            raise RefusedMail('SMFP') from error
        except (OSError, ValueError) as error:
            s.say(f'VMail parking refused: {error}')
            raise RefusedMail('SMF') from error
        s.say(f'Parked VMail {record["id"]} for {record["to"]}: '
              + ('already queued' if duplicate else 'queued, not delivered yet'))
        s.emit('vmail_parked', id=record['id'], duplicate=duplicate, recipient=record['to'])
        return True

    def start_delivery(self):
        from .vchat import HostError
        s, c = self.session, self.session.client
        if not c.connected or s.on_calling_channel() or not s.service_ready('mail'):
            return
        if self.started != c.link_generation:
            self.started = c.link_generation
            self.stopped = None
            self.release()
            self.collected = False
            try:
                self._deliver(opening=True)
            except (OSError, ValueError, HostError) as error:
                self.stopped = c.link_generation
                s.say(f'VMail forwarding stopped; kept in the queue: {error}')

    def release(self):
        while self.letters:
            copy_id, _ = self.letters.pop(0)
            try:
                self.session.mail.handed(copy_id, None)
            except (OSError, ValueError) as error:
                self.session.say(f'VMail could not be returned: {error}')

    def _send(self, copy_id, mail, *, direct=False):
        from .vchat import HostError
        s = self.session

        def outcome(ack, reason):
            try:
                s.mail.handed(copy_id, ack)
            finally:
                if ack != 'SMR':
                    self.stopped = s.client.link_generation
                    self.release()

        try:
            s.mail_ack.reserve('direct' if direct else 'parking', copy_id, outcome, operator=direct)
        except (HostError, ValueError, OSError):
            outcome(None, None)
            raise
        try:
            s.client.send_vmail(mail)
        except (OSError, ValueError, HostError):
            s.mail_ack.interrupt('write failed after possible admission')
            raise

    def _deliver(self, *, opening=False):
        s, c = self.session, self.session.client
        if (self.started != c.link_generation or self.stopped == c.link_generation
                or not c.connected or c.closed or s._closing or s._quitting
                or s.on_calling_channel() or s.mail_ack.busy
                or c._messages.pending
                or s.bbs.owned or s.files.active or s.bbs_host.active or s._bbs_waiting
                or s.email.draft is not None or s.compose is not None
                or not opening and (s._data_status()[0] or c.data_writer and c.data_writer.pending)):
            return
        if not s.service_ready('mail'):
            return
        if not self.letters and (not self.collected or self.local and self.peek_pending()):
            self.letters = s.mail.waiting(s.peer)
            self.collected = True
        if self.letters:
            self._send(*self.letters.pop(0))

    def check_direct(self, *, preflight=False):
        self.session.require_service('mail', operator=True, settled=True)
        from .chat_services import warn
        s = self.session
        if s.bbs.owned or s.parking.active or s.email.draft is not None:
            warn(s, 'other mail or another exchange is under way')
        if preflight:
            s.mail_ack.check(operator=True)

    def send_direct(self, mail, *, composed=None):
        self.check_direct()
        s, c = self.session, self.session.client
        composed = composed or datetime.fromtimestamp(self.store.clock(), timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
        row, duplicate = self.store.accept(owner=c.mycall, sender=c.mycall, recipient=s.peer,
                                           via=c.mycall, subject=mail.subject, body=mail.body,
                                           composed=composed, origin='direct')
        if not duplicate:
            self._send(*self.store.take(row['id'], compact=True), direct=True)
        s.compose = None
        s.emit('vmail', direction='out', peer=s.peer, id=row['id'], subject=mail.subject)

    def local_command(self, line, words):
        if words[:1] != ['/vmail']:
            return False
        s, c = self.session, self.session.client
        args = words[1:]
        if args[:1] in (['parking'], ['relay']):
            if len(args) > 2 or len(args) == 2 and args[1] not in ('on', 'off'):
                raise ValueError('usage: /vmail parking|relay [on|off]')
            if len(args) == 2:
                self.store.configure(**{args[0]: args[1] == 'on'})
                if args == ['relay', 'off']:
                    self.candidates.clear()
                    if self.notifying:
                        s.broadcast.cancel()
            s.say(self.summary())
        elif args[:1] == ['park'] or args[:1] == ['send'] and not c.connected:
            if len(args) < 3:
                raise ValueError('usage: /vmail park CALL SUBJECT (or send CALL SUBJECT while unlinked)')
            target, subject = parking_address(args[1]), ' '.join(args[2:])
            if target == parking_address(c.mycall):
                raise ValueError('Cannot queue mail to the active local callsign')
            validate_content(subject, '', local=True)
            self.draft = dict(owner=parking_address(c.mycall), recipient=target, subject=subject,
                              composed=datetime.fromtimestamp(self.store.clock(), timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
                              lines=[])
            s.say(f'Local VMail for {target}; . saves it to the queue, /stop drops it')
        elif args[:1] == ['parked']:
            rows = ([self.store.get(int(args[1]))] if len(args) == 2 else self.store.records)
            if len(args) > 2:
                raise ValueError('usage: /vmail parked [N]')
            for row in rows:
                if row['owner'] != parking_address(c.mycall):
                    continue
                s.say(f'Parked {row["id"]}: {row["from"]} via {row["via"]} to {row["to"]}; '
                      f'{row["state"]}; attempts {row["attempts"]}; received {row["received_utc"]}; '
                      f'expires {_utc(row["expires_unix"]) if row["expires_unix"] else "-"}; notice {row["notification"]}; error {row["last_error"]}')
                if len(args) == 2:
                    s.say('composed: ' + (row['composed_utc'] + ' UTC' if row['composed_utc']
                                          else row['estimated_composed_utc'] + ' (local receive-time estimate; original unknown)'))
                    s.say(Said('subject: ', row['subject']))
                    s.say(Said('', row['body']))
            if not rows:
                s.say('No locally parked VMails')
        elif args[:1] == ['cancel'] and len(args) == 2:
            row = self.store.get(int(args[1]))
            if row['owner'] != parking_address(c.mycall):
                raise ValueError('Parked VMail belongs to another local identity')
            self.store.cancel(row['id'])
            if not self.store.pending(c.mycall, row['to']):
                self.candidates.pop(row['to'], None)
            s.say(f'VMail {row["id"]} cancelled')
        else:
            return False
        return True

    def line(self, line):
        s = self.session
        if line == '.':
            d = self.draft
            row, _ = self.store.accept(owner=d['owner'], sender=d['owner'], recipient=d['recipient'],
                                       via=d['owner'], subject=d['subject'], body='\r\n'.join(d['lines']),
                                       composed=d['composed'], origin='local')
            self.draft = None
            s.say(f'VMail {row["id"]} queued for {row["to"]}')
        elif line.startswith('/'):
            raise ValueError('Local VMail draft active; . saves or /stop drops it')
        else:
            validate_content(self.draft['subject'], '\r\n'.join(self.draft['lines'] + [line]), local=True)
            self.draft['lines'].append(line)

    def heard(self, call, dial):
        s = self.session
        if (not self.relay_enabled or dial != s.calling_hz or dial != s.flow.dial
                or s.client.connected or s.client.pending):
            return
        try:
            call = parking_address(call)
            owner = parking_address(s.client.mycall)
            if s.client.ptt:
                return
            for row in self.store.pending(owner, snapshot=False):
                recipient = row['to']
                if (recipient == call or '-' not in call and recipient.split('-')[0] == call):
                    if self.store.eligible(owner, recipient):
                        self.candidates.setdefault(recipient, (s.client.clock() + 300, dial,
                                                               s.client.link_generation, owner))
        except (OSError, ValueError) as error:
            s.say(f'VMail notice deferred: {error}')

    def invalidate_notices(self):
        self.candidates.clear()
        self.clear_since = self.clear_context = None
        if self.notifying:
            self.session.broadcast.cancel()

    def notify(self, call):
        s = self.session
        call = parking_address(call)
        from .chat_services import warn
        if not self.store.pending(s.client.mycall, call):
            warn(s, f'no pending mail for {call}')
        if not self.relay_enabled:
            warn(s, 'relay notices are disabled')
        if not self.store.eligible(s.client.mycall, call):
            warn(s, 'VMail notice cooldown has not elapsed')
        if s.flow.dial != s.calling_hz or s.hopping.cooldown(s.flow.band):
            warn(s, 'VMail notices normally use the calling frequency outside band cooldowns')
        if s.client.busy is not False or self.clear_since is None:
            warn(s, 'VMail notices normally wait for five seconds known clear')
        s.broadcast.idle(arming=True)
        s.client.set_listening(False)
        s.broadcast._start(call, b'<SMP>', s.flow.dial, force=True,
                           before_admit=lambda: self.store.reserve_notice(s.client.mycall, call, operator=True))

    def _notice_valid(self, owner, recipient, dial, generation):
        s, c = self.session, self.session.client
        return (self.relay_enabled and parking_address(c.mycall) == owner
                and recipient != owner
                and bool(self.store.pending(owner, recipient, snapshot=False))
                and not c.connected and not c.link_pending and not c.closed
                and c.link_generation == generation and s.flow.dial == dial == s.calling_hz
                and not (s._closing or s._quitting or s._band_fault or s.contact or s.following or s._follow_tuned
                         or s.files.active or s.bbs.active or s.bbs_host.active)
                and not s.hopping.cooldown(s.flow.band))

    def _notice_tick(self):
        from .vchat import BEACON_CLEAR_S, HostError, State
        s, c = self.session, self.session.client
        now = c.clock()
        context = (s.flow.dial, c.link_generation, c.mycall)
        clear = (c.busy is False and self.busy_events == c.busy_events
                 and context == self.clear_context)
        self.clear_context = context
        self.busy_events = c.busy_events
        self.clear_since = (now if self.clear_since is None else self.clear_since) if clear else None
        if c.connected or c.pending or c.closed or not self.relay_enabled:
            self.candidates.clear()
        if self.notifying:
            if not s.broadcast.active:
                self.notifying = None
            elif not self._notice_valid(*self.notifying):
                s.broadcast.cancel()
            return
        self.candidates = {call: candidate for call, candidate in self.candidates.items()
                           if candidate[0] > now and candidate[1:3] == context[:2]
                           and candidate[3] == parking_address(c.mycall)
                           and self.store.pending(c.mycall, call, snapshot=False)}
        if (not self.candidates or not self.relay_enabled or s.steps is not None
                or s.broadcast.active or s.broadcast.selected is not None
                or s.flow.state is not State.MONITORING or self.clear_since is None
                or now - self.clear_since < BEACON_CLEAR_S):
            return
        owner = parking_address(c.mycall)
        for recipient in list(self.candidates):
            args = (owner, recipient, s.flow.dial, c.link_generation)
            expires = self.candidates[recipient][0]
            if not self._notice_valid(*args) or not self.store.eligible(owner, recipient):
                continue
            def valid():
                return self._notice_valid(*args)
            def before_admit():
                if (not valid() or c.busy is not False or c.ptt or s.line_state() is not False
                        or c.clock() >= expires
                        or c.busy_events != self.busy_events or self.clear_since is None
                        or c.clock() - self.clear_since < BEACON_CLEAR_S):
                    raise HostError('VMail notice eligibility changed before admission')
                self.store.reserve_notice(owner, recipient)
                self.candidates.pop(recipient, None)
            try:
                s.broadcast.directed(recipient, valid=valid, before_admit=before_admit)
                self.candidates.pop(recipient, None)
                self.notifying = args
            except (OSError, ValueError, HostError) as error:
                self.candidates.pop(recipient, None)
                s.say(f'VMail notice deferred: {error}')
            break

    def tick(self):
        from .vchat import HostError
        try:
            if self.store.available:
                self.store.expire()
            self._deliver()
            self._notice_tick()
        except (OSError, ValueError, HostError) as error:
            self.session.say(f'VMail parking unavailable: {error}')
