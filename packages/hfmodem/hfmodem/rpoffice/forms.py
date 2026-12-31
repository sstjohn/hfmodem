# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-2 §8.1 template store."""
import re

from hfmodem.core import cbor
from hfmodem.radiopost.errors import Code
from .common import array, decode, digest, encode, number, require


def fields(items, column=False):
    used = set()
    for f in array(items):
        require(type(f) is dict and set(f) <= set(range(1, 11)))
        n, kind = number(f[1]), number(f[3])
        require(1 <= n <= 255 and n not in used and kind <= 11 and type(f[2]) is str)
        used.add(n)
        require(not column or (kind not in (1, 10, 11) and 6 not in f))
        require(kind != 11 or not set(f).intersection((4, 5, 6, 7)))
        require(type(f.get(4, False)) is bool and 1 <= number(f.get(6, 1)) <= 3)
        number(f.get(7, 0))
        require((kind in (5, 9)) == (5 in f))
        if 5 in f:
            require(array(f[5]) and all(type(v) is str for v in f[5]) and (kind != 9 or len(f[5]) <= 64))
        if 8 in f or 9 in f:
            require(kind == 4 and 1 <= number(f.get(8, 1)) <= 9 and type(f.get(9, '')) is str)
        require((kind == 10) == (10 in f))
        if kind == 10:
            require(f[10])
            fields(f[10], True)


def template(tx, fingerprint, body=None):
    require(re.fullmatch('[0-9a-f]{16}', fingerprint))
    if body is None:
        row = tx.one('select data from forms where id=?', fingerprint)
        require(row, Code.UNKNOWN_MESSAGE)
        return dict(template=encode(row[0]))
    data = decode(body['template'])
    require(len(data) <= 65536, Code.TOO_LARGE)
    require(digest(data)[:8].hex() == fingerprint)
    form = cbor.decode_canonical(data)
    require(type(form) is dict and set(form) <= {1, 2, 3} and type(form[1]) is str
            and type(form.get(3, '')) is str)
    fields(form[2])
    tx.sql('insert or ignore into forms values(?,?)', fingerprint, data)
    return dict(fingerprint=fingerprint)


def fills(fields, values):
    available = {f[1]: f for f in fields if f[3] != 11 and 6 not in f}
    if type(values) is not dict or not values.keys() <= available.keys():
        return False
    for n, f in available.items():
        if n not in values:
            if f.get(4):
                return False
            continue
        v = values[n]
        kind = f[3]
        if kind in (0, 1):
            if not v or type(v) is not str or len(v) > f.get(7, len(v)):
                return False
            if ('\n' in v if kind == 0 else v.endswith('\n')):
                return False
        elif kind == 6:
            if type(v) is not bool:
                return False
        elif kind == 7:
            if not (type(v) is list and len(v) in (2, 3) and all(type(i) is int for i in v)
                    and abs(v[0]) <= 900000000 and abs(v[1]) <= 1800000000 and (len(v) == 2 or v[2] > 0)):
                return False
        elif kind == 10:
            if not (type(v) is list and v and len(v) <= f.get(7, len(v))
                    and all(row and fills(f[10], row) for row in v)):
                return False
        elif type(v) is not int or (kind != 4 and v < 0):
            return False
        elif kind == 3 and v >= 1440 or kind == 5 and v >= len(f[5]):
            return False
        elif kind == 9 and not 0 < v < 1 << len(f[5]):
            return False
    return True
