# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""LXMF delivery, signed messages, ticket stamps and sealed node transfers."""
from dataclasses import dataclass, field
import hmac
import math
from secrets import token_bytes

from .codec import pack, unpack
from .crypto import digest, seal, short, valid, verify, work
from .wire import DELIVERY, destination

DAY = 86400
GET = short(b'/get')
WARNING = 'Open link. Anyone listening can read both sides.'


def delivery_app(name, cost=None, compress=True):
    return pack([name, math.ceil(cost) if cost is not None else None, [0] if compress else [],
                 float(cost) if cost is not None else None])


def node_app(name, now, accepting=True, limit=32, sync=32, costs=(22.5, 3., 32.),
             version=b'1.0.0', program=b'hfmodem'):
    return pack([False, int(now), accepting, limit, sync, list(map(math.ceil, costs)),
                 {0: version, 1: name, 254: program}, list(map(float, costs))])


def ticket_stamp(ticket, message_id):
    return short(ticket + message_id)


def ticket_field(now):
    return [now+21*DAY, token_bytes(16)]


def message(identity, dest, now, content, title=b'', fields=None, *, cost=0, ticket=None, stamp=None):
    if len(dest) != 16:
        raise ValueError('invalid LXMF address')
    addresses = dest + destination(DELIVERY, identity.public)
    payload = [float(now), title, content, fields or {}]
    original = addresses + pack(payload)
    mid = digest(original)
    if ticket:
        stamp = ticket_stamp(ticket, mid)
    elif cost and stamp is None:
        stamp = work(mid, cost)
    if stamp:
        payload.append(stamp)
    return addresses + identity.ed.sign(original + mid) + pack(payload)


@dataclass(frozen=True, repr=False)
class Message:
    id: bytes
    dest: bytes
    source: bytes
    time: float
    title: bytes
    content: bytes
    fields: dict = field(repr=False)
    verified: bool
    stamped: bool
    wire: bytes
    mode: str = ''

    @classmethod
    def read(cls, raw, public=None, cost=0, tickets=()):
        data = unpack(raw[96:])
        if (not isinstance(data, list) or len(data) not in (4, 5) or type(data[0]) is not float
                or not math.isfinite(data[0]) or not isinstance(data[1], bytes) or not isinstance(data[2], bytes)
                or type(data[3]) is not dict or any(type(k) is not int for k in data[3])):
            raise ValueError('invalid message')
        original = raw[:32] + pack(data[:4])
        mid = digest(original)
        if public is not None:
            if destination(DELIVERY, public) != raw[16:32]:
                raise ValueError('wrong signing identity')
            verify(public[32:], raw[32:96], original+mid)
        stamp = data[4] if len(data) == 5 else b''
        if not isinstance(stamp, bytes):
            raise ValueError('invalid stamp')
        stamped = (not cost or (len(stamp) == 32 and valid(mid, stamp, cost))
                   or (len(stamp) == 16 and any(hmac.compare_digest(ticket_stamp(t, mid), stamp) for t in tickets)))
        return cls(mid, raw[:16], raw[16:32], *data[:4], public is not None, stamped, raw)

    def ticket(self, now):
        value = self.fields.get(12)
        if (self.verified and isinstance(value, list) and len(value) == 2
                and type(value[0]) in (int, float) and now < value[0] <= now+22*DAY
                and isinstance(value[1], bytes) and len(value[1]) == 16):
            return value


def propagate(raw, public, ratchet=None, **options):
    if destination(DELIVERY, public) != raw[:16]:
        raise ValueError('wrong recipient')
    sealed, aes = seal(public, raw[16:], ratchet, **options)
    return raw[:16]+sealed, aes


def upload(transient, now, cost, stamp=None):
    return pack([float(now), [transient + (stamp or work(digest(transient), cost))]])
