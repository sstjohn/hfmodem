# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Single-message CHAT file codec.

Offer integer and MD5 cover the gzip bytes; SFB carries their base64 encoding.
Limits are local policy.
"""
import base64
import binascii
import hashlib
import re
import zlib

MAX_COMPRESSED = 32768
MAX_OUTPUT = 1048576
#: What a station's program puts behind the name of a compressed file; the word is its own.
SUFFIX = re.compile(r'\.[A-Za-z0-9]+_gzip\Z')
#: A transfer ends after this long without a byte moving.
STALL_SECONDS = 600

from ..core.downloads import save_file  # noqa: F401  callers save what they decode
from .filetransfer import RawTransferCapture


class DownloadCapture(RawTransferCapture):
    """A checked transfer lasts as long as it moves; opaque experiments remain 120 s."""
    max_seconds = STALL_SECONDS


def offers(offer, name):
    """Whether `offer` is for the file `name`, as it is or compressed."""
    return name in (offer.wire_name, SUFFIX.sub('', offer.wire_name))


def validate_offer(offer):
    if not SUFFIX.search(offer.wire_name):
        raise ValueError('Only the CHAT gzip file format is supported')
    if not 0 < offer.declared_integer <= MAX_COMPRESSED:
        raise ValueError('File exceeds the 32 KiB compressed download limit')


def decode_file(offer, message):
    validate_offer(offer)
    if not message.startswith('<SFB>'):
        raise ValueError('Expected an SFB file message')
    encoded = message[5:]
    if len(encoded) != 4 * ((offer.declared_integer + 2) // 3):
        raise ValueError('File encoded length does not match offer')
    try:
        compressed = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError('Invalid file base64') from error
    if len(compressed) != offer.declared_integer:
        raise ValueError('File compressed length does not match offer')
    if hashlib.md5(compressed).hexdigest().upper() != offer.digest_text.upper():
        raise ValueError('File checksum does not match offer')
    decoder = zlib.decompressobj(31)
    try:
        data = decoder.decompress(compressed, MAX_OUTPUT + 1)
    except zlib.error as error:
        raise ValueError('Invalid gzip file') from error
    if len(data) > MAX_OUTPUT or decoder.unconsumed_tail:
        raise ValueError('File exceeds the 1 MiB expanded download limit')
    if not decoder.eof or decoder.unused_data:
        raise ValueError('Incomplete gzip file or unexpected trailing data')
    return data
