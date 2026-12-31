# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shared receive policy above every B2F link; no modem-specific mail decisions.

New links use MailClient and add_receive_argument/session_options at their CLI seam.
The console supplies a Mode profile and peers source; mail stays in this layer.
"""
from __future__ import annotations

import json
import math
import select
import time

from ..core.session_transcript import one_line

# B2F has no negotiated inactivity limit. Our shortest application-progress
# watchdog defaults to 120 s (shrike.p3progress); reserve at least half of it.
# A smaller local session budget further reduces the operator's allowance.
MAX_CHOOSE_SECONDS = 60.0


def parse_pending(line):
    parts = line.split(maxsplit=5)
    if len(parts) < 5 or parts[0] != ';PM:':
        return None
    _, call, mid, size, sender, *subject = parts
    if not size.isascii() or not size.isdigit() or len(mid) > 12:
        return None
    return dict(call=call, mid=mid, size=int(size), sender=sender,
                subject=subject[0] if subject else '')


def match_prefixes(prefixes, mids):
    """Resolve against one known inventory; ambiguous selections never accept mail."""
    result = set()
    mids = set(mids)
    for prefix in prefixes:
        matches = {mid for mid in mids if mid.upper().startswith(prefix.upper())}
        if len(matches) > 1:
            raise ValueError(f'Ambiguous MID prefix {prefix!r}: {", ".join(sorted(matches))}')
        result.update(matches)
    return result


def parse_choice(text, count):
    text = text.strip().lower()
    if text == 'all':
        return set(range(count))
    if text in ('none', ''):
        return set()
    try:
        numbers = {int(n) for n in text.replace(',', ' ').split()}
    except ValueError:
        raise ValueError('Choose numbers, all or none.') from None
    if not numbers or any(n < 1 or n > count for n in numbers):
        raise ValueError(f'Choose numbers from 1 to {count}, all or none.')
    return {n - 1 for n in numbers}


class TerminalChoice:
    """Poll a controlling terminal without ever waiting on the link thread.

    The console passes its terminal device because launchers detach their sessions
    and may reserve stdin for stop commands. Direct clients use /dev/tty.
    No extra wire traffic is generated while the operator considers a batch.
    """
    def __init__(self, rows, timeout, *, clock=time.monotonic, terminal=None):
        self.clock = clock
        self.deadline = clock() + timeout
        self.count = len(rows)
        self.terminal = None
        print('No.\tMID\tFrom\tSize\tSubject', flush=True)
        for i, row in enumerate(rows, 1):
            print(f'{i}\t{one_line(row["mid"])}\t{one_line(row.get("sender", "?"))}\t'
                  f'{row["size"]}\t{one_line(row.get("subject", "?"))}', flush=True)
        print(f'Pull numbers (e.g. 1,3), all or none [{timeout:g}s; timeout = none]:', flush=True)
        try:
            self.terminal = open(terminal or '/dev/tty', 'r', encoding='utf-8')
        except OSError:
            print('No operator terminal; deferring this batch.', flush=True)

    def close(self):
        if self.terminal is not None:
            self.terminal.close()
            self.terminal = None

    def poll(self):
        if self.terminal is None or self.clock() >= self.deadline:
            self.close()
            return set()
        if not select.select([self.terminal], [], [], 0)[0]:
            return None
        text = self.terminal.readline()
        try:
            chosen = parse_choice(text, self.count)
        except ValueError as error:
            print(str(error), flush=True)
            return None
        self.close()
        return chosen


class ReceivePolicy:
    def __init__(self, *, check=False, fetch=None, choose=False, timeout=60,
                 prompt=TerminalChoice, terminal=None):
        if sum((bool(check), fetch is not None, bool(choose))) > 1:
            raise ValueError('Use only one of --check, --fetch and --choose.')
        if not math.isfinite(timeout) or not 0 < timeout <= MAX_CHOOSE_SECONDS:
            raise ValueError('--choose-timeout must be greater than 0 and at most 60 seconds.')
        self.check, self.fetch, self.choose = check, fetch, choose
        self.timeout = timeout
        self.prompt = (prompt if terminal is None else
                       lambda rows, seconds: prompt(rows, seconds, terminal=terminal))
        self.waiting = None

    def select(self, props, pending):
        if self.check:
            return set()
        if self.fetch is not None:
            return match_prefixes(self.fetch, [p.mid for p in props] + list(pending))
        if not self.choose:
            return {p.mid for p in props}
        if self.waiting is None:
            rows = [dict(pending.get(p.mid, {}), mid=p.mid, size=p.usize) for p in props]
            self.waiting = self.prompt(rows, self.timeout)
        chosen = self.waiting.poll()
        if chosen is None:
            return None
        self.waiting = None
        return {p.mid for i, p in enumerate(props) if i in chosen}

    def close(self):
        if self.waiting is not None:
            self.waiting.close()
            self.waiting = None


def add_receive_argument(parser):
    parser.add_argument('--mail-receive', default='', help='mail receive policy (JSON)')
    parser.add_argument('--mail-radiopost', action='store_true', help='exchange mail with a RadioPost gateway')


def prepare_mail(parser, args):
    from ..core import config
    if args.mail_radiopost:
        if args.mail_send:
            parser.error('--mail-send is for Winlink messages')
        args.mail_fetch = True
    else:
        args.mail_password = config.mail_password(args.mail_password, args.mail_password_file)


def station_session(mycall, *, target, outbox, role='calling', **options):
    from . import B2FSession
    return B2FSession(mycall, role=role, target=target, outbox=outbox, **options)


def calling_session(args, target, **options):
    if getattr(args, 'mail_radiopost', False):
        from ..mailroom.doors import gateway
        return gateway(args.mycall, target, args.mail_receive)
    from ..core import config
    from . import load_outbound
    outbox = [load_outbound(p, args.mycall, to=args.mail_to, subject=args.mail_subject)
              for p in args.mail_send or ()]
    return station_session(args.mycall, target=target, password=args.mail_password, outbox=outbox,
                           client_sid=config.client_sid(args.mail_sid), **options, **session_options(args))


def session_options(args):
    from .store import InboxStore
    value = getattr(args, 'mail_receive', '')
    options = json.loads(value) if value else {}
    directories = options.pop('inbox_dirs', [])
    destination = getattr(args, 'mail_out', None)
    if destination:
        directories.append(destination)
    if path := options.pop('room', None):
        from ..mailroom.room import Room
        held = Room.open(path, mycall=getattr(args, 'mycall', '') or '', outbox=options.pop('outbox', None))
        result = {'inbox_store': InboxStore(room=held)}
    else:
        result = {'inbox_store': InboxStore(directories, save_to=destination)}
    if not options:
        return result
    budget = getattr(args, 'mail_timeout', None)
    progress = getattr(args, 'p3_mail_progress_seconds', 120.)
    limits = [MAX_CHOOSE_SECONDS, float(progress) / 2]
    if budget is not None:
        limits.append(float(budget) / 4)
    options['timeout'] = min(float(options.get('timeout', 60)), *limits)
    return dict(result, receive=ReceivePolicy(**options))
