# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-5 encodings and request checks."""
import base64
import hashlib
import json
import re

from hfmodem.radiopost.errors import Code, RadioPostError, code_name
from hfmodem.radiopost.identity import callsign, key_id, lowercase, verifies

DAY = 86400
MAX_AIR = 65536
MAX_EMAIL = 10 << 20
QUEUE_BYTES = 4 << 20
QUEUE_ITEMS = 512
STATUS = (0, 400, 400, 422, 422, 422, 422, 422, 422, 422, 403, 413, 507, 403, 409, 404, 502, 429, 504, 500)
BAD = (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, RecursionError)


class Problem(RadioPostError):
    def __init__(self, code, status=None, **details):
        super().__init__(code)
        self.status = status or STATUS[code]
        self.details = details


def require(ok, code=Code.MALFORMED, status=None, **details):
    if not ok:
        raise Problem(code, status, **details)


def fault(error):
    code = getattr(error, 'code', Code.MALFORMED)
    return dict(code=int(code), name=code_name(code))


def problem(error):
    result = fault(error)
    status = getattr(error, 'status', STATUS[result['code']])
    title = result['name'].replace('-', ' ').capitalize()
    return status, dict(type='about:blank', title=title, status=status, **result,
                        **getattr(error, 'details', {}))


def digest(raw):
    return hashlib.sha256(raw).digest()


def encode(raw):
    return base64.urlsafe_b64encode(raw).decode().rstrip('=')


def decode(value, size=None):
    raw = base64.urlsafe_b64decode(value + '=' * (-len(value) % 4))
    require(encode(raw) == value and (size is None or len(raw) == size))
    return raw


def dump(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def parse(raw):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items))
        return obj
    obj = json.loads(raw.decode(), object_pairs_hook=unique)
    require(type(obj) is dict)
    dump(obj).encode()
    return obj


def jws(key, data):
    header = dict(alg='EdDSA', kid=key_id(key.public).hex())
    signed = encode(dump(header).encode()) + '.' + encode(dump(data).encode())
    return signed + '.' + encode(key.sign(signed.encode()))


def verify_jws(compact, keys):
    head, body, sig = compact.split('.')
    header, payload, signature = parse(decode(head)), parse(decode(body)), decode(sig)
    require(header.get('alg') == 'EdDSA' and 'crit' not in header and any(
        key_id(key).hex() == header.get('kid') and verifies(key, signature, f'{head}.{body}'.encode())
        for key in keys), Code.SIGNATURE_INVALID)
    return payload


def number(n):
    require(type(n) is int and 0 <= n < 2**63)
    return n


def array(v):
    require(type(v) is list)
    return v


def call(value):
    require(value.isascii())
    return callsign(value)


def domain(value):
    require(len(value) <= 253 and all(re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?', p)
                                      for p in value.split('.')))
    return lowercase(value)


def address(value, *, entry=False, account=False):
    name, sep, host = value.partition('@')
    require(sep and len(name.encode()) <= 64 and len(value.encode()) <= 254)
    if name or not entry:
        require(re.fullmatch(r'[A-Za-z0-9._-]+' if account else r"[\w.!#$%&'*+/=?^|\x60{}~-]+", name)
                and not name.startswith('.') and not name.endswith('.') and '..' not in name)
    return lowercase(name) + '@' + domain(host)


def unique(values):
    return list(dict.fromkeys(values))
