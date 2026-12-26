# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""JS8 word numbers and 28-bit short callsigns."""

import re
from math import prod
from string import ascii_uppercase, digits

# Word numbers: base-9 leading digits (sent offset by 7), then one base-7 last digit.
_LAST = 7
_LEADING = 9


def _first_with(leading: int) -> int:
    """Smallest number written with this many leading digits."""
    return _LAST * (_LEADING**leading - 1) // (_LEADING - 1)


def encode_word_number(number: int) -> str:
    if number < 0:
        raise ValueError(f"word number must not be negative: {number}")
    leading = 0
    while number >= _first_with(leading + 1):
        leading += 1
    high, last = divmod(number - _first_with(leading), _LAST)
    nibbles = [last]
    for _ in range(leading):
        high, digit = divmod(high, _LEADING)
        nibbles.append(digit + _LAST)
    return "".join(f"{n:04b}" for n in reversed(nibbles))


def decode_word_number(bits: str) -> tuple[int, str]:
    """Read one number off the front of `bits`, returning it and the unread bits."""
    high = 0
    for leading, start in enumerate(range(0, len(bits) - 3, 4)):
        nibble = bits[start : start + 4]
        # int() alone would accept signs, underscores and whitespace
        if not set(nibble) <= {"0", "1"}:
            raise ValueError(f"not a bit string: {nibble!r}")
        digit = int(nibble, 2)
        if digit < _LAST:
            return _first_with(leading) + high * _LAST + digit, bits[start + 4 :]
        high = high * _LEADING + digit - _LAST
    raise ValueError(f"word number is cut short: {bits!r}")


_ALNUM = digits + ascii_uppercase
_SUFFIX = ascii_uppercase + " "
_PLACES = (_ALNUM + " ", _ALNUM, digits, _SUFFIX, _SUFFIX, _SUFFIX)
_CALLSIGNS = prod(map(len, _PLACES))
_FITS = re.compile(r"(?=[0-9]?[A-Z])[0-9A-Z]{1,2}[0-9][A-Z]{0,3}")


def pack_callsign(callsign: str) -> tuple[int, bool] | None:
    """Return (number, has /P), or None if the callsign needs another format."""
    base = callsign.removesuffix("/P")
    portable = base != callsign
    if base.startswith("3DA0"):
        base = "3D0" + base[4:]
    base = re.sub(r"^3X(?=[A-Z])", "Q", base)
    if not _FITS.fullmatch(base):
        return None
    if not (len(base) > 2 and base[2] in digits):
        base = " " + base
    number = 0
    for alphabet, char in zip(_PLACES, base.ljust(len(_PLACES))):
        number = number * len(alphabet) + alphabet.index(char)
    return number, portable


def unpack_callsign(number: int, portable: bool = False) -> str | None:
    """Return the callsign, or None if the number does not hold one."""
    if not 0 <= number < _CALLSIGNS:
        return None
    chars = []
    for alphabet in reversed(_PLACES):
        number, value = divmod(number, len(alphabet))
        chars.append(alphabet[value])
    call = "".join(reversed(chars)).strip()
    if not _FITS.fullmatch(call):
        return None
    if call.startswith("3D0"):
        call = "3DA0" + call[3:]
    call = re.sub(r"^Q(?=[A-Z])", "3X", call)
    return call + "/P" if portable else call
