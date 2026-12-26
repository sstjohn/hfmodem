# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The RadioPost project's published vectors, and stations made from them."""
import json
from pathlib import Path

import pytest

from hfmodem.radiopost.identity import OfficeKey
from hfmodem.radiopost.message import open_air
from hfmodem.radiopost.store import Store

pytest.importorskip('cryptography')


def load(name):
    return json.loads((Path(__file__).parent / 'fixtures' / f'{name}.json').read_text(encoding='utf-8'))


KEYS = {key['label']: key for key in load('keys')['keys']}
CREDENTIALS = {row['name']: row for row in load('credentials')['credentials']}
MESSAGES = {row['name']: row for row in load('messages')['messages']}


def seed(label):
    return bytes.fromhex(KEYS[label]['seed_hex'])


def office_keys(domain, *, dns_only=()):
    for label, key in KEYS.items():
        if label.split(':')[:2] == ['po', domain]:
            period = () if key['kid_hex'] in dns_only else (key['not_before'], key['not_after'])
            yield OfficeKey(bytes.fromhex(key['public_hex']), *period)


def air(name):
    """A message's uncompressed air form, as the session vectors carry it."""
    return bytes.fromhex(MESSAGES[name]['air'][0]['hex'])


def message(name):
    return open_air(air(name))


def station(path, name, *, now, outgoing=(), trusts=('radiopost.org', 'hampost.org')):
    store = Store(path / f'{name}.db', clock=lambda: now)
    row = CREDENTIALS[name]
    store._set('device', seed(row['device']))
    store.keep_credential(bytes.fromhex(row['credential_hex']))
    for domain in trusts:
        for key in office_keys(domain):
            store.trust(domain, key)
    for queued in outgoing:
        store.queue(message(queued), air(queued))
    return store


def drawing(*values):
    """`os.urandom` for a session whose random values a vector fixes."""
    values = [bytes.fromhex(value) for value in values]

    def draw(size):
        value = values.pop(0)
        assert len(value) == size
        return value
    return draw
