# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Mailbox names on the console and in radio messages."""
from typing import NamedTuple
import re


class Box(NamedTuple):
    net: str
    name: str
    office: str = ''


class Holding(NamedTuple):
    mailbox: Box
    messages: int
    space: int
    days: int

    def remaining(self, count, used):
        return self.space - used if count < self.messages else 0

    def expires(self, now, deadline=None):
        until = now + self.days * 86400
        return min(until, deadline) if deadline is not None else until


class Network(NamedTuple):
    title: str
    syntax: str
    forms: tuple
    routes: tuple
    peer: str
    limit: int | None
    acknowledgement: str
    files: bool = False
    email: bool = False
    subject: int | None = None


NETWORKS = {
    'bbs': Network('BBS', 'bbs:CALL', ('text',), ('hold',), 'call', None, 'collected'),
    'chat': Network('CHAT', 'chat:CALL', ('chat', 'text'), ('direct', 'relay', 'hold'),
                    'call', 500, 'peer', email=True),
    'email': Network('E-mail', 'name@domain', ('internet',), ('submission',),
                     'account', 10 << 20, 'server', True, True),
    'lx': Network('Reticulum', 'lx:32-hex-digits', ('lx',), ('direct', 'node'), 'identity',
                  31000, 'signed'),
    'rp': Network('RadioPost', 'rp:OFFICE/NAME', ('rp',), ('office', 'gateway', 'direct', 'relay', 'hold'),
                  'account', 1 << 20, 'account', True, True),
    'wl': Network('Winlink', 'wl:CALL', ('wl',), ('gateway', 'direct'), 'call', 4 << 20, 'peer',
                  True, True, 76),
}
SERVICES = {net.forms[0]: net for net in NETWORKS.values() if net.email}
FORMS = 'Use ' + ', '.join(n.syntax for n in NETWORKS.values()) + '.'

_CALL = re.compile(r'(?=[A-Z0-9]*[A-Z])[A-Z0-9]+(?:-[0-9]{1,2}|/[A-Z0-9]+)?', re.I | re.ASCII)


class NotAnAddress(ValueError):
    forms = FORMS

    def __init__(self, text):
        super().__init__(f'{text!r} is not a mailbox. {FORMS}')


class Incomplete(ValueError):
    def __init__(self, name, known):
        self.name, self.known = name, list(known)
        choices = ', '.join(map(show, self.known))
        super().__init__(f'Give the office for rp:{name}. {choices or FORMS}')


def parse(text, *, typed_on='keyboard', known=()):
    text = text.strip()
    prefix, colon, value = text.partition(':')
    net = prefix.lower()
    if not text.isprintable() or any(c.isspace() for c in text):
        raise NotAnAddress(text)
    if not colon and text.count('@') == 1:
        name, domain = text.split('@')
        if name and domain and '/' not in domain:
            return Box('email', name.lower() if typed_on == 'uppercase' else name, domain.lower())
    if net in NETWORKS and NETWORKS[net].peer == 'call' and _CALL.fullmatch(value):
        return Box(net, value.upper())
    if net == 'lx' and re.fullmatch('[0-9A-Fa-f]{32}', value):
        return Box(net, value.lower())
    if net == 'rp' and value and '@' not in value and ':' not in value:
        office, slash, name = value.replace('\\', '/', 1).lower().partition('/')
        if not slash and '.' not in value:
            raise Incomplete(value, (b for b in known if b.net == 'rp' and b.name == value.lower()))
        if office and name and '\\' not in name:
            return Box('rp', name, office)
    raise NotAnAddress(text)


def show(box):
    if box.net == 'email':
        return f'{box.name}@{box.office}'
    if box.net == 'rp':
        name = box.name.upper() if _CALL.fullmatch(box.name) and any(c.isdigit() for c in box.name) else box.name
        return f'rp:{box.office}/{name}'
    return f'{box.net}:{box.name}'


def to_rp_wire(box):
    if box.net not in ('email', 'rp') or not box.office:
        raise NotAnAddress(show(box))
    return f'{box.name}@{box.office}'


def rp_account(address):
    name, _, domain = address.lower().partition('@')
    return Box('rp', name, domain)


def chat_box(name):
    if '@' in name:
        return parse(name, typed_on='uppercase' if name.isupper() else 'keyboard')
    return Box('chat', name.upper())


def wl_address(address):
    value = re.sub('^SMTP:', '', address.strip(), flags=re.I)
    if '@' in value:
        name, _, domain = value.partition('@')
        return Box('email', name, domain.lower())
    return Box('wl', value.upper())


def routed(message, boxes):
    email = [to_rp_wire(b) for b in boxes if b.net == 'email']
    if {a.lower() for a in email} & {to_rp_wire(b).lower() for b in boxes if b.net == 'rp'}:
        raise ValueError('Send separate messages to the e-mail and RadioPost boxes at the same address.')
    return message.with_email(email)


def internet_address(value):
    """A single ASCII mailbox, preserving the local part exactly."""
    local, _, host = value.partition('@')
    if (len(value) > 254 or len(local) > 64 or not value.isascii()
            or not re.fullmatch(r"[\w!#$%&'*+/=?^`{|}~-]+(?:\.[\w!#$%&'*+/=?^`{|}~-]+)*", local)
            or not all(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', label)
                       for label in host.split('.'))):
        raise ValueError('Give one Internet address in the form name@domain.')
    return Box('email', local, host.lower())
