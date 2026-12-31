# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""File transfers and the contents of datagrams."""
from collections import OrderedDict
from hashlib import sha256

from hfmodem.core import cbor
from .frames import LIMIT, checksum, expand, fields, ordered

CHAT, FILE, MAIL = 1, 2, 5
TELEMETRY, CONTACT, BULLETIN, RELAY = 7, 10, 13, 14
MAX_FILE = 16 << 20


def file_transfer(name, data):
    head = cbor.encode_map(dict(name=name, size=len(data), sha256=sha256(data).hexdigest()))
    if len(head) > LIMIT or len(data) > MAX_FILE:
        raise ValueError('file or header too large')
    return len(head).to_bytes(4) + head + data


def read_file(raw):
    n = int.from_bytes(raw[:4])
    if n > LIMIT or len(raw) < n + 4:
        raise ValueError('bad file header')
    head, data = fields(raw[4:4+n]), raw[4+n:]
    if (not isinstance(head.get('name'), str) or len(data) > MAX_FILE
            or len(data) != head.get('size') or sha256(data).hexdigest() != head.get('sha256')):
        raise ValueError('file check failed')
    return head['name'], data


def datagram(stream, content):
    if stream in (BULLETIN, RELAY, 3, 4):
        raise ValueError('no transmitter for this stream')
    if stream == CONTACT and not isinstance(content, str):
        return ordered({k: v for k, v in content.items() if v not in ('', None)}, 'm x u r s g n')
    if stream == TELEMETRY:
        return cbor.encode_map(content)
    return content.encode() if isinstance(content, str) else bytes(content)


def message(frame):
    data = expand(frame.flags & 3, frame.body)
    if frame.stream in (0, CHAT):
        return data.decode()
    if frame.stream in (TELEMETRY, CONTACT, BULLETIN, RELAY):
        try:
            body = fields(data)
        except ValueError:
            if frame.stream != CONTACT:
                raise
            return data.decode()    # a short contact may be plain text
        if frame.stream == RELAY:
            if (body.get('v') != 1 or body.get('hop') != 1 or not isinstance(body.get('orig'), str)
                    or type(body.get('seq')) is not int or type(body.get('sid')) is not int
                    or not isinstance(body.get('data'), bytes) or len(body['data']) > 2048):
                raise ValueError('bad relay')
        return body
    return data


class Bulletins:
    """Hold blocks by author and bulletin number until the text checks out."""

    def __init__(self):
        self.open = OrderedDict()

    def take(self, sender, body):
        orig = body.get('orig', sender)
        bid, op = body.get('bid'), body.get('op')
        if not isinstance(orig, str) or type(bid) is not int or not 1 <= bid <= 65535:
            raise ValueError('bad bulletin number')
        if op == 'req':
            if not isinstance(body.get('miss'), list) or len(body['miss']) > 64:
                raise ValueError('bad bulletin request')
            return
        count = body.get('nblk')
        if type(count) is not int or not 1 <= count <= 256:
            raise ValueError('bad block count')
        key = orig, bid
        header, blocks = self.open.get(key, (None, {}))
        if op == 'hdr':
            title, digest = body.get('title'), body.get('sha8')
            size, width = body.get('size'), body.get('bsz')
            if (not isinstance(title, str) or len(title) > 64 or not isinstance(digest, bytes)
                    or len(digest) != 8 or type(size) is not int or not 0 <= size <= 65536
                    or type(width) is not int or not 16 <= width <= 1024 or body.get('comp') not in (0, 1, 2)
                    or bid != (int.from_bytes(checksum(orig.encode() + title.encode() + digest)) or 1)):
                raise ValueError('bad bulletin header')
            header = body
        elif op == 'blk':
            i, data = body.get('idx'), body.get('data')
            if type(i) is not int or not 0 <= i < count or not isinstance(data, bytes) or len(data) > 1024:
                raise ValueError('bad bulletin block')
            blocks[i] = data
        else:
            raise ValueError('unknown bulletin operation')
        self.open[key] = header, blocks
        if len(self.open) > 32:
            self.open.popitem(last=False)
        if header and all(i in blocks for i in range(header['nblk'])):
            del self.open[key]
            raw = b''.join(blocks[i] for i in range(header['nblk']))
            text = expand(header['comp'], raw, 65536)
            if len(text) != header['size'] or sha256(text).digest()[:8] != header['sha8']:
                raise ValueError('bulletin check failed')
            return orig, header['title'], text.decode()
