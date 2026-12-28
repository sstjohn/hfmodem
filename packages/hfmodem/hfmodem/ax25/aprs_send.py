# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""APRS information fields for sending: a position, a status, a message and its acknowledgement."""
from __future__ import annotations

from hfmodem.core.locator import GRID, grid_to_latlon

#: Who the frames are addressed to, which names the program. APZ is for experimental ones.
SOFTWARE = 'APZHFM'
COMMENT_MOST, STATUS_MOST, MESSAGE_MOST = 43, 62, 67


def _text(text: str, most: int, *, without: str = '|~') -> str:
    if not text.isascii() or not text.isprintable() or any(c in without for c in text):
        raise ValueError(f'APRS text is plain ASCII without {" ".join(without)}')
    if len(text) > most:
        raise ValueError(f'that is {len(text)} characters, and APRS has room for {most}')
    return text


def check_symbol(symbol: str) -> str:
    if len(symbol) != 2 or not (symbol[0] in '/\\' or symbol[0].isdigit() or 'A' <= symbol[0] <= 'Z') \
            or not '!' <= symbol[1] <= '~':
        raise ValueError('an APRS symbol is two characters, its table and its code, such as /- for a house')
    return symbol


def _angle(degrees: float, width: int, signs: str, withheld: int) -> str:
    whole, minutes = divmod(round(abs(degrees) * 6000), 6000)
    if withheld:
        # Digits left out are cut off, never rounded, so the square stays inside what is left open.
        whole, minutes = divmod(int(abs(degrees) * 6000), 6000)
    digits = f'{minutes:04}'
    digits = digits[:4 - withheld] + ' ' * withheld
    return f'{whole:0{width}}{digits[:2]}.{digits[2:]}{signs[degrees < 0]}'


def position(comment: str = '', *, exact: tuple[float, float] | None = None, grid: str = '',
             symbol: str = '/-', messaging: bool = False) -> bytes:
    """Where we are, no finer than it is known.

    A six-character grid square goes out as its middle with the last three digits left out,
    which leaves 10 minutes open. A four-character one is wider than any position APRS can
    leave open, so it goes out as the square itself, in a status.
    """
    check_symbol(symbol)
    if exact is None:
        if not GRID.fullmatch(grid):
            raise ValueError('no position: set [station] grid, or latitude and longitude')
        if len(grid) < 6:
            comment = _text(comment, STATUS_MOST - 8)
            return f'>{grid.upper()}{symbol}{" " + comment if comment else ""}'.encode()
    (lat, lon), withheld = (exact, 0) if exact else (grid_to_latlon(grid), 3)
    return (f'{"=" if messaging else "!"}{_angle(lat, 2, "NS", withheld)}{symbol[0]}'
            f'{_angle(lon, 3, "EW", withheld)}{symbol[1]}{_text(comment, COMMENT_MOST)}').encode()


def status(text: str) -> bytes:
    if not text.strip():
        raise ValueError('a status needs some text')
    return b'>' + _text(text, STATUS_MOST).encode()


def message(to: str, text: str, number: str = '') -> bytes:
    """`number` asks for an acknowledgement."""
    from hfmodem.ax25.frame import address
    address(to.upper())
    if not text.strip():
        raise ValueError('a message needs some text')
    return f':{to.upper():<9}:{_text(text, MESSAGE_MOST, without="|~{")}{"{" + number if number else ""}'.encode()


def acknowledge(to: str, number: str) -> bytes:
    return f':{to.upper():<9}:ack{number}'.encode()
