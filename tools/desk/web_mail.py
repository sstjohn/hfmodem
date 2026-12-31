# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station mail, with local drafts and explicit gateway calls."""
from __future__ import annotations

import base64
from contextlib import closing, suppress
from datetime import datetime, timezone
import json
import mimetypes
import os
import sqlite3
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import parse_qs, quote, urlsplit

from consolelib import drafts, gateways, mail, odds, onboarding, outcomes, planner, radiopost, roster, station
from consolelib.modes import resolve
from hfmodem.core import claim, config
from hfmodem.winlink.lzhuf import MAX_MESSAGE, compress
from hfmodem.mailroom.address import NETWORKS, Box, parse, show
from hfmodem.mailroom import evidence
from hfmodem.mailroom.reticulum import contact
from hfmodem.mailroom.room import target
from hfmodem.mailroom.migrate import timestamp
from hfmodem.radiopost.message import INFLATE_LIMIT
from hfmodem.radiopost.session import MAX_AIR
from hfmodem.winlink.message import Attachment, Message, MessageError

PREFIX = '/mail'
#: Attachments travel as base64 in JSON.
MOST = INFLATE_LIMIT * 3 // 2
SENT_SHOWN = 200
#: What Winlink takes in one message unless its owner has changed it.
USUAL_LIMIT = 120_000
PLAN_S = 90


class Refusal(ValueError):
    """A request that does not fit what the station holds now."""


class WebMail:
    def __init__(self, service):
        self.service = service
        self._lock = threading.Lock()
        self._calls = {}

    def room(self):
        return closing(mail.room(self.service.station_file))

    def listing(self):
        cfg = self._config()
        held = self.held()
        with self.room() as store:
            offices = {r['office'] for r in store.book() if r['net'] == 'rp'}
            if store.credential:
                offices.add(store.credential.domain)
            from hfmodem.mailroom import cross
            via = cross.service(store, store.mail.email_via) or ''
            internet = ''
            if store.mail.internet:
                from hfmodem.mailroom.internet import describe
                internet = describe(store.mail.internet)
            box = dict(inbox=[], queue=[], held=[], networks={k: n.title for k, n in NETWORKS.items()},
                       lx=store.lx.listing() if store.mail.lx else None,
                       text_only=[k for k, n in NETWORKS.items() if not n.files],
                       offices=sorted(offices), via=via, internet=internet,
                       notes=list(store.notes), queue_incomplete=bool(store.notes),
                       held_status=held and 'Winlink ' + held['status'], busy=self.busy(), **self.accounts())
            for row in store.headers():
                item = _summary(store, row)
                box['queue' if item['out'] else 'inbox'].append(item)
                if row['state'] in ('waiting', 'offered', 'unconfirmed') and mail.held_here(store, row, cfg.held_mail.named):
                    box['held'].append(item)
        self._drafts(box)
        box['older'] = [_file(path) for path in mail.left_behind()]
        return box

    def detail(self, number, *, download=False):
        with self.room() as store:
            row = store.copy(number)
            result = _summary(store, row)
            result['attempts'] = [dict(at=radiopost.when(a['at']), outcome=a['outcome'],
                station=mail.one_line(a['station']), mode=mail.one_line(a['mode']), hz=a['dial_hz'],
                detail=mail.one_line(a['detail']), bytes=a['bytes'], sent_as=a['sent_as'], delivery=evidence.DELIVERY[a['delivery']]) for a in store.attempts(number)]
            if not result['personal']:
                if download:
                    raise LookupError('No attachment here.')
                return result
            text, files = mail._contents(row)
            if download:
                return files
            result.update(body=mail.printable(text),
                          files=[dict(name=mail.one_line(_name(f)), size=len(f.data)) for f in files])
            if not result['out'] and row['form'] == 'wl':
                from hfmodem.winlink import decompress
                from hfmodem.mailroom.address import wl_address
                message = Message.parse(decompress(row['raw']))
                for field in ('To', 'Cc'):
                    result[field.lower()] = ', '.join(mail.one_line(show(wl_address(a))) for a in message.get_all(field))
            if row['form'] == 'rp':
                from hfmodem.radiopost.message import open_air
                msg = open_air(row['raw'])
                if not result['out']:
                    for field in ('to', 'cc'):
                        result[field] = ', '.join(mail.one_line(show(store.rp_box(a))) for a in getattr(msg, field) or ())
                result.update(signature=radiopost.one_line(store.signature_status(msg, outgoing=result['out'])),
                              held=[dict(name=mail.one_line(f[1]), size=f[3]) for f in msg.held or ()])
            return result

    def respond_copy(self, sent):
        reply = sent.get('forward') is not True
        with self.room() as store:
            row = store.copy(sent['copy'], inbox=True)
            box, subject, body, files, held = mail.answer(row, reply)
        destinations = [_recipient(box)] if reply else []
        attached = [dict(drafts.attached(name, _base64(data)), mime=mime) for name, mime, data in files]
        fields = dict(to=show(box) if reply else '', cc='', subject=subject, body=body)
        return self._saved(drafts.save(fields, attached, system='room', recipients=destinations,
                                       reply=row['copy_id'] if reply else None, held_files=held))

    def enqueue(self, draft):
        with self.room() as store, store._change():
            # The database commit can survive a crash before finishing() removes the draft.
            key = 'web-draft/' + draft['id']
            if revision := store._get(key):
                if revision != str(draft['rev']):
                    raise Refusal('An earlier revision was queued. Check the outbox before writing again.')
                return {}
            groups = {'to': [], 'cc': []}
            for recipient in draft['recipients']:
                groups[recipient['role']].append(_mailbox(recipient))
            if not groups['to'] or not draft['subject'].strip():
                raise ValueError('A message needs somebody in To, and a subject.')
            if not draft['subject'].isprintable():
                raise ValueError('The subject must fit on one line.')
            parent = store.copy(draft['reply'], inbox=True) if draft['reply'] else None
            to, cc = (mail.destinations(store, boxes, parent) for boxes in groups.values())
            if len(to | cc) != len(draft['recipients']):
                raise ValueError('Use each mailbox only once.')
            files = [(f.name, row.get('mime') or mimetypes.guess_type(f.name)[0] or 'application/octet-stream', f.data)
                     for row, f in zip(draft['attachments'], drafts.attachments(draft))]
            notes = mail.enqueue(store, to, cc, draft['subject'], draft['body'], files, draft['held'], parent=parent)
            store._set(key, str(draft['rev']))
            return dict(notes=notes)

    def change(self, sent):
        if sent.get('action') not in ('retry', 'withdraw'):
            raise ValueError('Choose retry or withdraw.')
        with self.room() as store:
            return dict(note=mail.change_copy(store, sent['action'], int(sent['copy'])))

    def routes(self, sent):
        selector = None
        if sent.get('copy') is not None:
            number = int(sent['copy'])
            if number <= 0:
                raise ValueError('Give a waiting copy number.')
            selector = str(number)
        plans = []
        with self.room() as store:
            for row, steps in mail._routes(store, selector):
                step = mail.callable_step(steps)
                plans.append(dict(copy=row['copy_id'], to=mail.one_line(show(target(row))), subject=mail.one_line(row['subject']),
                                  state=mail.standing(store, row), steps=[mail._spell_step(s) for s in steps],
                                  station=step and step.station, office=bool(step and step.kind == 'office'),
                                  internet=bool(step and step.protocol == 'internet'),
                                  password=bool(step and step.protocol == 'wl' and step.kind == 'gateway' and not _password()),
                                  key=[row['copy_id'], *mail.call_key(step)] if step else None))
        return dict(plans=plans)

    def exchange(self, sent):
        number = int(sent['copy'])
        plan, = self.routes(dict(copy=number))['plans']
        key = plan['key']
        if sent.get('confirmed') is not True or not key or key != sent.get('key'):
            raise Refusal('Check the plan and confirm the call again.')
        if not (plan['office'] or plan['internet']) and not self._config().station.transmit:
            raise Refusal(onboarding.RECEIVE_ONLY)
        env = {'HFMODEM_WEB_MAIL_PLAN': json.dumps(key)}
        if plan['password']:
            if not (password := _text(sent.get('password', ''))):
                raise Refusal('A Winlink password is needed.')
            env.update({config.PASSWORD_ENV: password, config.PASSWORD_TYPED_ENV: '1'})
        why = self.service.run.start(['mail', 'call', str(number), '--yes'], plan['steps'][0], env=env, kind='mail')
        if why:
            raise Refusal(f'Not started: {why}.')

    def reticulum(self, sent):
        with self.room() as store:
            lx = store.lx
            info = lx.listing()
            action = sent.get('action')
            if action == 'add':
                lx.add(_text(sent['address']), _text(sent.get('name', '')))
                return {}
            if sent.get('confirmed') is not True or sent.get('address') != info['address']:
                raise Refusal('Check the Reticulum address and confirm again.')
            if action == 'backup':
                from hfmodem.lxmf.store import backup
                path = lx.path.with_name(f'reticulum-{time.time_ns()}.db')
                backup(lx.path, path)
                return dict(path=str(path))
            if (action not in ('listen', 'announce', 'collect', 'kiss') or not info['dial']
                    or sent.get('dial') != info['dial'] or sent.get('via') != info['via']):
                raise Refusal('Check the Reticulum channel and post office again.')
            if not self._config().station.transmit:
                raise Refusal(onboarding.RECEIVE_ONLY)
            command = ['modem73', 'kiss'] if action == 'kiss' else ['mail', 'lx', action]
            why = self.service.run.start([*command, '--yes'], 'Reticulum ' + action, kind='mail')
            if why:
                raise Refusal(f'Not started: {why}.')

    def internet(self, sent):
        from hfmodem.mailroom.internet import describe
        account = describe(self._config().mail.internet)
        options = {'check': ['--check'], 'exchange': [], 'older': ['--older']}
        action = sent.get('action')
        if (sent.get('confirmed') is not True or sent.get('account') != account
                or action not in options):
            raise Refusal('Check the account and confirm Internet mail again.')
        why = self.service.run.start(['mail', 'internet', *options[action]], 'Internet mail', kind='mail')
        if why:
            raise Refusal(f'Not started: {why}.')

    def inbox(self, everywhere=False, *, damaged=None):
        return mail.inbox_messages(damaged=damaged)

    def box(self, everywhere=False):
        inbox, notes = mail.network_inbox()
        box = dict(inbox=inbox, drafts=[], queue=[], older=[], sent=[], held=None, busy=self.busy(), queue_incomplete=False)
        for label, load in [('Winlink', self._winlink), ('RadioPost', self._radiopost), ('Draft', self._drafts)]:
            try:
                load(box)
            except (OSError, sqlite3.Error, ValueError, LookupError, TypeError, AttributeError, OverflowError):
                notes.append(f'{label} mail is unavailable.')
                if label != 'Draft':
                    box['queue_incomplete'] = True
        for name in ('queue', 'sent'):
            box[name].sort(key=lambda r: (timestamp(r["date"]), r["mid"]), reverse=True)
        accounts = self.accounts()
        if not accounts['systems'] and not inbox and not notes:
            notes.append(mail.START_MAIL)
        order = [m['system'] for m in inbox]
        accounts['systems'].sort(key=lambda system: order.index(system) if system in order else len(order))
        return dict(box, notes=list(dict.fromkeys(notes)), **accounts)

    @staticmethod
    def _drafts(box):
        box['drafts'] = [_draft(row) for row in drafts.listing(both=True)]

    def _winlink(self, box):
        paths, sent = mail.queued(), self.sent()[:SENT_SHOWN]
        with self._lock:
            calls = mail.carried(paths + sent, known=self._calls)
        box['queue'].extend(dict(_file(path), **_standing(calls.get(path.stem, []))) for path in paths)
        box['sent'].extend(dict(_file(path), last=next((c for c in reversed(calls.get(path.stem, []))
                                                      if c['fate'] in ('sent', 'held')), None)) for path in sent)
        box['older'] = [_file(path) for path in mail.left_behind()]
        box['held'] = self.held()

    @staticmethod
    def _radiopost(box):
        shown = 0
        with suppress(FileNotFoundError), closing(mail.post_store()) as store:
            from hfmodem.mailroom.address import to_rp_wire
            evidence = {(r['native'], to_rp_wire(target(r))): r['why'] for r in store.outbox()
                        if r['form'] == 'rp' and r['state'] == 'delivered'}
            for message, size, receipts in store.outgoing():
                waiting = any(at is None for _, at, _ in receipts)
                if not waiting:
                    if shown >= SENT_SHOWN:
                        continue
                    shown += 1
                delivery = []
                for to, at, peer in receipts:
                    if why := evidence.get((message.content_id.hex(), to)):
                        delivery.append(f'{to} Delivered. {why} at {radiopost.when(at)}')
                    elif at is None:
                        delivery.append(f'{to} waiting')
                    else:
                        delivery.append(f'{to} taken by {peer or "a station"} at {radiopost.when(at)}')
                box['queue' if waiting else 'sent'].append(dict(
                    _post_row(message), size=size, files=len(message.files or ()),
                    delivery=mail.printable('. '.join(delivery))))

    def accounts(self):
        return mail.accounts(self._config().station.mycall)

    def choice(self, value):
        systems = self.accounts()['systems']
        if value is None and len(systems) == 1:
            return systems[0]
        if value not in systems:
            raise ValueError('Choose a mail system set up on this station.')
        return value

    def source(self, fields):
        system = fields.get('system')
        if system is None:
            return self.choice(None)
        if system not in config.MAIL_SYSTEMS:
            raise ValueError('Unknown mail system.')
        return system

    def busy(self):
        """What has the radio now, other than a call a page started."""
        if self.service.web.chat is not None:
            return 'A chat is running. A mail call can start when the chat has ended.'
        holder = None if self.service.run.running() else claim.current_holder()
        if holder is None or holder.pid == os.getpid():
            return None
        return (f'The radio is in use by {holder.operation} (pid {holder.pid}). '
                'A mail call can start when it has let go.')

    @staticmethod
    def sent():
        return sorted((mail.outbox_directory() / 'sent').glob('*.b2f'), key=lambda p: p.stat().st_mtime, reverse=True)

    @staticmethod
    def held():
        """Mail kept here for other stations: how much and for whom, as the terminal tells it."""
        store = mail.held_store()
        if store is None:
            return None
        with closing(store):
            store.tidy()
            return dict(status=store.status_line(), rows=[
                {**{key: mail.printable(str(row[key])) for key in ('mid', 'recipient', 'sender', 'subject', 'state')},
                 'size': row['csize']} for row in store.listing()])

    def message(self, box, mid):
        if box == 'inbox':
            found = self.inbox().get(mid)
            message = found and found[0]
        else:
            kept = {'queue': mail.queued, 'sent': self.sent, 'older': mail.left_behind}.get(box)
            path = next((p for p in kept() if p.stem == mid), None) if kept else None
            message = path and Message.parse(path.read_bytes())
        if not message:
            raise LookupError(f'No message {mid} there now.')
        return message

    def whole(self, asked, *, download=False):
        if 'copy' in asked:
            return self.detail(int(asked['copy']), download=download)
        box, mid = asked.get('box'), asked.get('mid')
        if self.source(asked) == 'wl':
            msg = self.message(box, mid)
            return msg.attachments if download else _whole(msg)
        with closing(mail.post_store()) as store:
            msg = _post_message(store, box, mid)
            files = _post_files(msg)
            if download:
                return files
            return dict(_post_row(msg), body=mail.printable(radiopost.display_body(msg)),
                        signature=radiopost.one_line(store.signature_status(msg, outgoing=box != 'inbox')),
                        files=[dict(name=mail.printable(_name(f)), size=len(f.data)) for f in files],
                        held=[dict(name=mail.printable(f[1]), size=f[3]) for f in msg.held or ()])

    def mark(self, sent):
        if 'copy' in sent:
            with self.room() as store:
                row = store.copy(sent['copy'], inbox=True)
                store.read(row['id'], target(row))
            return
        mid = sent.get('mid')
        if self.source(sent) == 'rp':
            with closing(mail.post_store()) as store:
                store.mark_read(_post_message(store, 'inbox', mid).content_id)
        else:
            mail.mark_read(self.message('inbox', mid).mid)

    # Writing

    def save(self, sent):
        fields = {key: _text(sent.get(key, '')) for key in drafts.TEXT}
        files = [each if isinstance(each, str) else drafts.attached(_text(each['name']), each['data'])
                 for each in sent.get('files', [])]
        system = sent.get('system')
        if system == 'room':
            rows = [{k: _text(row.get(k, '')) for k in ('role', 'net', 'value', 'office')}
                    for row in sent.get('recipients', [])]
            if any(r['role'] not in ('to', 'cc') for r in rows):
                raise ValueError('Choose To or Cc.')
            for role in ('to', 'cc'):
                fields[role] = ', '.join(_draft_address(r) for r in rows if r['role'] == role)
            return self._saved(drafts.save(fields, files, sent.get('id'), sent.get('rev', 0),
                                           _text(sent.get('by', '')), system=system, recipients=rows))
        if system is None:
            # Older Winlink pages saved drafts even before the callsign was set.
            system = self.choice(None) if self.accounts()['systems'] else 'wl'
        elif system and system not in self.accounts()['systems'] and not sent.get('rev'):
            raise ValueError('Choose a mail system set up on this station.')
        if system not in ('', 'rp', 'wl'):
            raise ValueError('Unknown mail system.')
        return self._saved(drafts.save(fields, files, sent.get('id'), sent.get('rev', 0),
                                       _text(sent.get('by', '')), system=system, explicit=sent.get('explicit', True)))

    @staticmethod
    def _saved(draft):
        """The draft as a page shows it, with what it will cost to send."""
        result = dict(_draft(draft), body=draft['body'])
        if result['system'] == 'room':
            return dict(result, recipients=draft['recipients'], held=list(map(mail.one_line, draft['held'])))
        if not result['system']:
            return result
        if result['system'] == 'rp':
            try:
                with closing(mail.post_store()) as store:
                    msg = _compose_post(store, draft, preview=True)
                    return dict(result, size=len(msg.canonical), csize=len(msg.air()), limit=INFLATE_LIMIT,
                                air_limit=MAX_AIR)
            except (ValueError, OSError, sqlite3.Error):
                return dict(result, warning='Check the RadioPost account and the 16 MiB message limit.')
        files, fields = drafts.attachments(draft), {key: draft[key] for key in drafts.TEXT}
        message = mail.written(dict(fields, to=mail.addresses(draft['to']) or ['N0CALL'],
                                    cc=mail.addresses(draft['cc']), subject=' '.join(draft['subject'].split())),
                               files, call='N0CALL')
        data = message.render()
        if len(data) > MAX_MESSAGE:
            return dict(result, warning='Winlink mail must fit in 4 MiB including attachments.')
        return dict(result, size=len(data), csize=len(compress(data)), limit=USUAL_LIMIT,
                    lost=mail.lost(*fields.values(), *(file.name for file in files))[:40])

    def respond(self, sent):
        if 'copy' in sent:
            return self.respond_copy(sent)
        mid, system, forward = sent.get('mid'), self.source(sent), sent.get('forward') is True
        if system == 'rp':
            with closing(mail.post_store()) as store:
                message = _post_message(store, 'inbox', mid)
            fields = radiopost.response_fields(message, forward=forward)
            files = _post_files(message)
        else:
            message = self.message('inbox', mid)
            fields = mail.response(message, forward=forward)
            files = message.attachments
        fields.update(to=', '.join(fields['to']), cc='')
        kept = [drafts.attached(_name(each), _base64(each.data)) for each in files] if forward else []
        return self._saved(drafts.save(fields, kept, system=system, reply=None if forward else mid, explicit=not forward))

    def queue(self, name, rev):
        with drafts.finishing(name, rev) as draft:
            if draft.get('system') == 'room':
                return self.enqueue(draft)
            system = self.choice(draft.get('system', 'wl'))
            if system == 'rp':
                with closing(mail.post_store()) as store:
                    message = _compose_post(store, draft)
                    air = message.air()
                    if len(air) > MAX_AIR:
                        raise ValueError('RadioPost mail must fit in 1 MiB after compression.')
                    store.queue(message, air)
                    return dict(mid=message.id, system=system)
            fields = mail.envelope(*(draft[key] for key in drafts.TEXT))
            if not fields['to'] or not fields['subject'].strip():
                raise ValueError('A message needs somebody in To, and a subject.')
            message = mail.written(fields, drafts.attachments(draft), mid=name)
            if len(message.render()) > MAX_MESSAGE:
                raise ValueError('Winlink mail must fit in 4 MiB including attachments.')
            # The draft names its message. One that was queued before the draft could be removed is
            # not queued twice, and one changed since is another message.
            path = mail.outbox_directory() / f'{name}.b2f'
            before = next((p for p in (path, path.parent / 'sent' / path.name) if p.exists()), None)
            if before is None:
                mail.queue(message)
            elif _said(Message.parse(before.read_bytes())) != _said(message):
                message = mail.written(fields, drafts.attachments(draft))
                mail.queue(message)
        return dict(mid=message.mid, system=system)

    def take_back(self, sent):
        """A waiting message that no gateway has been offered becomes a draft again."""
        if self.source(sent) != 'wl':
            raise Refusal('A queued RadioPost message cannot be edited.')
        mid = sent.get('mid')
        path = next((p for p in mail.queued() if p.stem == mid), None)
        if path is None:
            raise LookupError(f'{mid} is not waiting any more.')
        if self.service.run.running() or self.busy():
            raise Refusal('The radio is in use, and this message may be going out. Try again when the call has ended.')
        if any(row['fate'] != 'refused' for row in mail.carried([path]).get(mid, ())):
            raise Refusal('A gateway may have this message already, so it stays as it is.')
        with mail._mail_lock(path.with_suffix('.lock')):
            message = Message.parse(path.read_bytes())
            draft = drafts.save(dict(to=_names(message, 'To'), cc=_names(message, 'Cc'),
                                     subject=message.subject, body=mail.body_text(message)),
                                [drafts.attached(_name(each), _base64(each.data)) for each in message.attachments])
            with closing(mail.room()) as store, store._change():
                for row in store.outbox():
                    if row['form']=='wl' and row['native']==mid:
                        if row['state']!='waiting' or not store.withdraw(row['copy_id']):
                            raise Refusal('This message may already be on its way.')
            path.unlink()
        return self._saved(draft)

    # Calling

    def setup(self):
        cfg = self._config()
        return dict(**self.accounts(), start=mail.START_MAIL, mycall=cfg.station.mycall, transmit=cfg.station.transmit,
                    receive_only=onboarding.RECEIVE_ONLY, direct=_running_modes(cfg),
                    modes=[dict(id=mode, name=name, password=not _password())
                           for name, mode in onboarding.MAIL_MODEMS],
                    unconfirmed=mail.UNCONFIRMED.format('This button') + '.')

    def _config(self):
        return config.load(Path(self.service.station_file))

    def stations(self, mode, band=None, system=None):
        """The gateways a terminal would offer for this mode and band now, the likeliest first."""
        if mode not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError(f'No mail mode {mode!r}.')
        now, cfg, profile = datetime.now(timezone.utc), self._config(), resolve(mode)
        system = self.choice(system)
        every = [peer for peer in roster.peers(profile) if system in (gateways.systems(peer) or ('wl',))]
        peers = onboarding.eligible(every, cfg, mode, system=system)
        bands = sorted({peer['band_m'] for peer in peers}, reverse=True)
        steps = [dict(peer=peer, do='call', mode=mode, call=peer['call'].upper(), band_m=peer['band_m'],
                      hours=peer.get('hours') or '') for peer in peers if band in (None, peer['band_m'])]
        known = planner.evidence(outcomes.read())
        planner.score(dict(steps=[]), steps, known, now)
        called = {odds.station_of(past.call) for past in known.outcomes}
        steps.sort(key=planner.turn)
        compiled = roster.compiled_utc(profile)
        age = (now - planner.parse(compiled)).days if compiled else None
        return dict(bands=bands, listed=len(every), age=age,
                    stations=[dict(id=step['peer']['id'], call=step['peer']['call'], band_m=step['band_m'],
                                   dial_hz=step['peer']['dial_hz'], qth=step['peer'].get('qth') or '',
                                   chance=planner.in_ten(step['chance']), why=step['why'],
                                   called=odds.station_of(step['call']) in called) for step in steps])

    def _asked(self, sent):
        """The call a page described: its peer, its words and what it does, all as the terminal has them."""
        mode, send = sent.get('mode'), sent.get('send') or None
        if mode not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError('Choose a mail mode.')
        cfg = self._config()
        system = self.choice(sent.get('system'))
        receive = []
        if system == 'rp':
            if sent.get('check'):
                receive.append('--check')
            if 'fetch' in sent:
                ids = _text(sent['fetch']).split()
                if not ids or receive:
                    raise ValueError('To fetch mail, give one or more RadioPost IDs without --check.')
                for value in ids:
                    radiopost.id_bytes(value)
                receive += ['--fetch', *ids]
        if send and send != mail.OUTBOX and not (system == 'rp' and send in (*mail.COMPOSED, mail.AGAIN)):
            if system == 'rp' and _text(send).startswith('noise:'):
                mail.noise_size(send)
            else:
                path = next((p for p in mail.queued() if p.stem == send), None)
                if path is None:
                    if system == 'rp':
                        raise ValueError('Choose a waiting message or a delivery test.')
                    raise Refusal('That message is not waiting any more.')
                send = path
        if 'direct' in sent:
            if system != 'rp' or mode not in _running_modes(cfg):
                raise ValueError('Choose a RadioPost modem set up on this station.')
            call = radiopost.callsign(_text(sent['direct']).strip())
            words = ['rp', 'mail', 'call', call, '--mode', mode, '--host', '127.0.0.1']
            job = 'Send personal mail and offer the outbox to a gateway'
            if sent.get('gateway') is True:
                words.append('--gateway')
            elif sent.get('gateway') is False:
                words.append('--direct')
                job = f'Require a signed answer and send mail for {call}'
            if send:
                words += ['--send', str(send)]
                if send != mail.OUTBOX:
                    job = 'Send the selected mail' + (' after a signed answer' if '--direct' in words else '')
            action = 'list waiting mail' if sent.get('check') else 'receive selected mail' if receive else 'receive'
            return system, mode, dict(id=call, call=call), words + receive, [
                f'RadioPost · {mode.upper()} on the current frequency. {job} and {action}.']
        peer = next((p for p in roster.peers(resolve(mode)) if p['id'] == sent.get('peer')), None)
        if not peer or not onboarding.eligible([peer], cfg, mode, system=system):
            raise ValueError('Choose a gateway from the list for this system.')
        if system == 'rp' and not send and mode != 'vara':
            raise ValueError('This RadioPost call sends and receives.')
        slow = station.vox_warning(mode, cfg)
        return (system, mode, peer, onboarding.call_words(mode, peer, send, system=system) + receive,
                [*([slow] if slow else []), *onboarding.call_plan(cfg, mode, peer, send, system=system)])

    def plan(self, sent):
        """What the terminal shows before this call. Nothing is opened and nothing is sent."""
        _, _, _, words, said = self._asked(sent)
        if 'direct' not in sent:
            words.append('--dry-run')
        try:
            ran = subprocess.run([*self.service.run.command, *words], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=PLAN_S,
                                 env=dict(os.environ, HFMODEM_STATION=self.service.station_file))
        except subprocess.TimeoutExpired:
            raise Refusal(f'The plan was not ready in {PLAN_S} s.') from None
        return dict(said=said, ready=ran.returncode == 0,
                    detail=mail.printable(ran.stdout.decode('utf-8', 'replace').replace('\r\n', '\n')))

    def call(self, sent):
        system, mode, peer, words, _ = self._asked(sent)
        if not self._config().station.transmit:
            raise Refusal(onboarding.RECEIVE_ONLY)
        password = _text(sent.get('password') or '') if system == 'wl' else ''
        if system == 'wl' and not password and not _password():
            raise Refusal('A Winlink password is needed.')
        why = self.service.run.start([*words, '--execute'], f'{config.MAIL_SYSTEMS[system]} {mode.upper()} call to {peer["call"]}',
                                     env={config.PASSWORD_ENV: password, config.PASSWORD_TYPED_ENV: '1'} if password else None,
                                     kind='mail', mode=mode, peer=peer['id'], call=peer['call'], send=sent.get('send'))
        if why is not None:
            raise Refusal(f'Not started: {why}.')
        return {}

    def refresh(self, sent):
        """Bring one mode's station list up to date, as `console peers refresh` does."""
        if (mode := sent.get('mode')) not in dict(map(reversed, onboarding.MAIL_MODEMS)):
            raise ValueError('Choose a mail mode.')
        if (why := self.service.run.start(['peers', 'refresh', mode], f'{mode.upper()} station list update',
                                          kind='peers', mode=mode)) is not None:
            raise Refusal(f'Not started: {why}.')

    # The wire

    def handle(self, request):
        url = urlsplit(request.path)
        path, asked = url.path.removeprefix(PREFIX), {k: v[0] for k, v in parse_qs(url.query).items()}
        if not self.service.web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        try:
            if request.command == 'GET':
                return self._get(request, path, asked)
            if request.command != 'POST' or path not in self.POSTS:
                return request.reply(404, {'error': 'not found'})
            if (sent := self.service.web.body(request, MOST)) is None:
                return
            answer = self.POSTS[path](self, sent)
            request.reply(200, answer or {})
        except drafts.Changed as error:
            request.reply(409, {'error': str(error)})
        except Refusal as error:
            request.reply(409, {'error': str(error)})
        except LookupError as error:
            request.reply(404, {'error': str(error)})
        except (sqlite3.Error, OSError):
            request.reply(409, {'error': 'The mailbox is unavailable. Try again later.'})
        except MessageError as error:
            request.reply(400, {'error': str(error)})

    def _get(self, request, path, asked):
        if path == '/setup':
            return request.reply(200, self.setup())
        if path == '/room':
            return request.reply(200, self.listing())
        if path == '/box':
            return request.reply(200, self.box('all' in asked))
        if path == '/message':
            return request.reply(200, self.whole(asked))
        if path == '/draft':
            return request.reply(200, self._saved(drafts.find(asked.get('id', ''), both=True)))
        if path == '/stations':
            band = int(asked['band']) if 'band' in asked else None
            return request.reply(200, self.stations(asked.get('mode'), band, asked.get('system')))
        if path == '/file':
            files = self.whole(asked, download=True)
            number = int(asked.get('n', -1))
            if not 0 <= number < len(files):
                raise LookupError('No such attachment.')
            return _download(request, files[number])
        request.reply(404, {'error': 'not found'})

    POSTS = {
        '/routes': routes,
        '/internet': internet,
        '/lx': reticulum,
        '/exchange': exchange,
        '/change': change,
        '/read': lambda self, sent: self.mark(sent),
        '/save': lambda self, sent: self.save(sent),
        '/discard': lambda self, sent: drafts.delete(_text(sent.get('id')), sent.get('rev')),
        '/respond': lambda self, sent: self.respond(sent),
        '/queue': lambda self, sent: self.queue(_text(sent.get('id')), sent.get('rev')),
        '/back': lambda self, sent: self.take_back(sent),
        '/plan': lambda self, sent: self.plan(sent),
        '/call': lambda self, sent: self.call(sent),
        '/refresh': lambda self, sent: self.refresh(sent),
    }


def _summary(store, row):
    out = row['box'] == 'out'
    sender = Box(row['net'], row['name'], row['office'])
    recipient = target(row)
    state = mail.standing(store, row)
    personal = not out or row['via_door'] == 'operator' or (
        row['via_door'] == 'migrated' and row['route'] != 'hold' and not row['operator'])
    proof = evidence.PROOF.get(row['proof'], 'Sender unverified')
    sent_as, delivery = evidence.summary(store, row) if out else ('', '')
    crossed = contact(store, row)
    return dict(copy=row['copy_id'], out=out, personal=personal, sent_as=mail.one_line(sent_as), delivery=delivery, system=sender.net, thread=row['thread'],
                sender=mail.one_line(show(sender)), to=mail.one_line(show(recipient)), role=row['role'],
                subject=mail.one_line(row['subject']), date=radiopost.when(row['date']), proof=proof,
                contact=crossed.capitalize(), contact_help=evidence.CONTACT.get(crossed, ''),
                unread=row['state'] == 'unread', files=row['files'], state=state, why=mail.one_line(row['why']),
                last=row['last'], station=mail.one_line(row['station']), mid=row['native'] if row['form'] == 'wl' else None, form=row['form'],
                pending=row['state'] in ('waiting', 'unconfirmed'), queued=state.startswith('Queued at '),
                retry=row['state'] in ('refused', 'expired'))


def _recipient(box):
    return dict(role='to', net=box.net, value=show(box) if box.net == 'email' else box.name,
                office=box.office if box.net == 'rp' else '')


def _draft_address(r):
    if r['net'] == 'rp':
        return f"rp:{r['office']}/{r['value']}"
    if r['net'] in NETWORKS and r['net'] != 'email':
        return f"{r['net']}:{r['value']}"
    return r['value']


def _mailbox(r):
    net, value, office = r['net'], r['value'].strip(), r['office'].strip()
    if net == 'rp':
        if not office or '/' in office or '\\' in office or not value:
            raise ValueError('Give the RadioPost office and name.')
    elif net not in NETWORKS or ':' in value:
        raise ValueError('Choose a network and give its address.')
    box = parse(_draft_address(dict(net=net, value=value, office=office)))
    if box.net != net:
        raise ValueError('Check the mailbox and network.')
    return box


def _text(value):
    if not isinstance(value, str):
        raise ValueError('expected text')
    return value


def _base64(data):
    return base64.b64encode(data).decode()


def _name(attachment):
    try:
        return mail.attachment_name(attachment)
    except ValueError:
        return 'attachment'


def _password():
    """Whether a call finds a password on the station."""
    return bool(os.environ.get(config.PASSWORD_ENV) or config.password_file())


def _standing(calls):
    """How a waiting message stands: its last call, and whether it may be changed, which one that may have arrived may not."""
    return dict(last=calls[-1] if calls else None, free=all(row['fate'] == 'refused' for row in calls))


def _said(message):
    return ([message.get_all(name) for name in ('To', 'Cc', 'Subject')], message.body,
            [(each.name.encode('latin-1', 'replace'), each.data) for each in message.attachments])


def _names(message, header):
    return ', '.join(name.removeprefix('SMTP:') for name in message.get_all(header))


def _row(message):
    say = mail.printable
    return dict(system='wl', mid=message.mid, sender=say(message.sender.removeprefix('SMTP:')), subject=say(message.subject),
                to=say(_names(message, 'To')), cc=say(_names(message, 'Cc')), date=say(message.get('Date') or ''))


def _file(path):
    try:
        message = Message.parse(path.read_bytes())
    except (OSError, ValueError):
        return dict(system='wl', mid=path.stem, sender='', to='', cc='', date='', size=0, files=0,
                    subject='This file cannot be read.', broken=True)
    return dict(_row(message), mid=path.stem, size=path.stat().st_size, files=len(message.attachments))


def _whole(message):
    return dict(_row(message), body=mail.printable(mail.body_text(message)),
                files=[dict(name=mail.printable(_name(each)), size=len(each.data)) for each in message.attachments])


def _draft(draft):
    files = [dict(key=row['key'], name=mail.printable(row['name']), size=len(row['data']) * 3 // 4 - row['data'].count('='))
             for row in draft['attachments']]
    return dict(system=draft.get('system', 'wl'), reply=draft.get('reply'), explicit=draft.get('explicit', True),
                **{key: draft[key] for key in ('id', 'rev', 'saved', 'to', 'cc', 'subject')}, files=files)


def _download(request, attachment):
    """An attachment as a file to save, never as a page to show."""
    request.send_response(200)
    request.send_header('Content-Type', 'application/octet-stream')
    request.send_header('Content-Disposition', f"attachment; filename*=UTF-8''{quote(_name(attachment), safe='')}")
    request.send_header('Content-Security-Policy', "default-src 'none'; sandbox")
    request.send_header('Cache-Control', 'no-store')
    request.send_header('Content-Length', str(len(attachment.data)))
    request.end_headers()
    request.wfile.write(attachment.data)


def _running_modes(cfg):
    return [mode for mode in ('vara', 'ardop', 'aether')
            if (lane := cfg.protocols.get(mode)) is not None and lane.enabled and lane.cmd_port]


def _post_row(msg):
    return dict(system='rp', mid=msg.id, sender=mail.printable(msg.sender), subject=mail.printable(msg.subject),
                to=mail.printable(', '.join(msg.to)), cc=mail.printable(', '.join(msg.cc or ())),
                date=datetime.fromtimestamp(msg.date, timezone.utc).isoformat())


def _post_files(msg):
    return [Attachment(item[1], item[3]) for item in msg.files or ()]


def _post_message(store, box, mid):
    if box == 'inbox':
        for row in store.rp_inbox():
            if row.message.id == mid:
                return row.message
    if box in ('queue', 'sent'):
        for msg, _, receipts in store.outgoing():
            if msg.id == mid and (box == 'queue') == any(at is None for _, at, _ in receipts):
                return msg
    raise LookupError('No such RadioPost message.')


def _compose_post(store, draft, *, preview=False):
    account = radiopost.account(store)
    to, cc = mail.addresses(draft['to']), mail.addresses(draft['cc'])
    if not preview:
        if not to or not draft['subject'].strip():
            raise ValueError('A message needs somebody in To, and a subject.')
        if any(a.count('@') != 1 or a.startswith('@') or a.endswith('@') or ':' in a
               or not a.isprintable() or any(c.isspace() for c in a) for a in to + cc):
            raise ValueError('RadioPost needs addresses in the form name@domain.')
    files = [(f.name, mimetypes.guess_type(f.name)[0] or 'application/octet-stream', f.data)
             for f in drafts.attachments(draft)]
    msg = radiopost.Message.compose(account.address, to or [account.address], draft['subject'], draft['body'],
                                    cc=cc, files=files, date=datetime.fromisoformat(draft['saved']).timestamp(),
                                    reply_to=radiopost.id_bytes(draft['reply']) if draft.get('reply') else None)
    return store.sign(msg)
