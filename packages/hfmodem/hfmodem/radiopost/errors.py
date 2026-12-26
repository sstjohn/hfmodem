# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The error codes RP-0 §9.3 gives every RadioPost protocol."""
from enum import IntEnum


class Code(IntEnum):
    UNSUPPORTED_VERSION = 1
    MALFORMED = 2
    CREDENTIAL_INVALID = 3
    CREDENTIAL_EXPIRED = 4
    CREDENTIAL_REVOKED = 5
    CREDENTIAL_REQUIRED = 6
    UNKNOWN_POST_OFFICE = 7
    SIGNATURE_INVALID = 8
    TIME_SKEW = 9
    NOT_AUTHORIZED = 10
    TOO_LARGE = 11
    QUOTA_EXCEEDED = 12
    REFUSED_BY_POLICY = 13
    ALREADY_HAVE = 14
    UNKNOWN_MESSAGE = 15
    POST_OFFICE_UNREACHABLE = 16
    BUSY = 17
    TIMEOUT = 18
    INTERNAL = 19


def code_name(code):
    """A code as the specification writes it; a later number is shown as it is."""
    try:
        return Code(code).name.lower().replace('_', '-')
    except ValueError:
        return f'code {code}'


class RadioPostError(ValueError):
    def __init__(self, code, text=''):
        super().__init__(f'{code_name(code)}: {text}' if text else code_name(code))
        self.code, self.text = code, text


def malformed(text):
    return RadioPostError(Code.MALFORMED, text)
