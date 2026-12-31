# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Sender verification and delivery, in increasing order of certainty."""
from .address import NETWORKS, Box, show

PROOF = {
    'none': 'Sender unverified',
    'callsign': 'Sender unverified',
    'dmarc': 'Domain checked by the receiving server',
    'office': 'Office account',
    'rp-session': 'Account checked during the call',
    'operator': 'This station',
    'rp-signed': 'Signed by the sender',
    'lx-signed': 'Signed by the Reticulum sender',
}
CONTACT = {
    'private': 'Only the recipient can read the mail.',
    'open': 'Anyone listening can read both sides.',
    'plain': 'Signed clear text. Anyone listening can read it.',
}
DELIVERY = {
    'none': '',
    'uncertain': 'Unconfirmed',
    'server': 'Accepted by SMTP server',
    'gateway': 'Accepted by gateway',
    'peer': 'Accepted by peer',
    'collected': 'Collected',
    'account': 'Confirmed by account',
    'office': 'Signed office receipt',
    'resource': 'Resource received',
    'signed': 'Signed by the recipient',
}


def verified(proof):
    return proof in PROOF and list(PROOF).index(proof) >= list(PROOF).index('dmarc')


def level(door, kind, outcome):
    if outcome == 'unconfirmed':
        return 'uncertain'
    if outcome == 'collected':
        return 'collected'
    if outcome not in ('taken', 'duplicate', 'delivered'):
        return 'none'
    if kind == 'node':
        return 'gateway'
    if kind == 'resource':
        return 'resource'
    if kind == 'submission':
        return 'server'
    if kind in ('gateway', 'relay', 'office'):
        return 'office' if kind == 'office' and outcome == 'delivered' else 'gateway'
    if door == 'rp' and outcome != 'delivered':
        return 'peer'
    return NETWORKS[door].acknowledgement if door in NETWORKS else 'peer'


def sent_as(room, row):
    form = row['form']
    if form == 'email':
        return ''
    if form == 'wl' and row['target_net'] == 'email':
        return (row['operator'] or row['name']) + '@winlink.org'
    if row['operator']:
        if form == 'lx':
            from ..lxmf.mail import Message
            return 'lx:' + Message.read(room.copy(row['copy_id'])['raw']).source.hex()
        if form == 'rp':
            from ..radiopost.message import open_air
            return open_air(room.copy(row['copy_id'])['raw']).sender
        if form == 'internet':
            from .internet import parse, sender
            return show(sender(parse(room.copy(row['copy_id'])['raw'])))
        return row['operator']
    box = Box(row['net'], row['name'], row['office'])
    return show(box)


def summary(room, row):
    attempts = room.attempts(row['copy_id'])
    best = max((a['delivery'] for a in attempts), default='none', key=list(DELIVERY).index)
    return (attempts[0]['sent_as'] if attempts and row['state'] != 'waiting' and attempts[0]['sent_as'] else sent_as(room, row),
            DELIVERY[best])
