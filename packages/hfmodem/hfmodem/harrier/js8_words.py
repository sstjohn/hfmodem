# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The dense word code of JS8 text: each word or character is a number in a published list.

A number is a run of four-bit digits: any of nine continuers, then one of seven stoppers
and a bit that says a space follows. The single characters are known here, so text can
always be sent. Reading what others send takes the list, which its project publishes and
`console data init` fetches.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

from hfmodem.core.public_data import HOW, PublicFile
from hfmodem.harrier.js8_packing import decode_word_number, encode_word_number

LIST = PublicFile(
    name='JSC_map.cpp',
    url='https://raw.githubusercontent.com/JS8Call-improved/JS8Call-improved/{revision}/JS8_JSC/JSC_map.cpp',
    revision='a455f086c3b80aadeb7c66a8e68fb2ae31d52a18',
    sha256='ab2bd62ef594f4629a2c93b6de43f5469b1fd6fe67ebf4d24f915bd11ccef813',
    licence='GPL-3.0')
SIZE = 1 << 18
MISSING = f'Typed text that JS8 stations send needs a word list. Run `{HOW}` once to fetch it.'

#: What stands in the text for a word this cannot read.
UNREAD = '\N{HORIZONTAL ELLIPSIS}'

_FIRST = 'ETAOINSHRDLCUMWFGYPB,.VK-+"?!\'X)(0J1Q=2:Z3549867_/&$%#@*><[]{}|;^`~ \\\n'
_LATIN = '¡¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞ'
LETTERS = dict(enumerate(_FIRST)) | dict(enumerate(_LATIN, 10704))

_ENTRY = re.compile(r'\{"((?:[^"\\]|\\.)*)"[^{}]*?,\s*(\d+),\s*(\d+)\}')
_ESCAPES = {'n': '\n', '\\': '\\', '"': '"'}


def _literal(text: str) -> str:
    return re.sub(r'\\(x[0-9A-Fa-f]{2}|.)',
                  lambda m: _ESCAPES.get(m[1]) or chr(int(m[1][1:], 16)), text)


class Words:
    """The code over the words it was given, `{number: word}`."""

    def __init__(self, words: dict[int, str]) -> None:
        self.words = words
        self.whole = len(words) == SIZE
        self._codes: dict[str, str] = {}
        for index in sorted(words, reverse=True):
            self._codes[words[index]] = encode_word_number(index)
        self._longest = max(map(len, words.values()))

    def encode(self, text: str) -> list[tuple[str, int]]:
        """The shortest run of codes for `text`, each with how many characters it covers."""
        best: list[tuple[float, str, int]] = [(0, '', 0)] * (len(text) + 1)
        for at in range(len(text) - 1, -1, -1):
            choices = []
            for size in range(1, min(self._longest, len(text) - at) + 1):
                code = self._codes.get(text[at:at + size])
                if code is None:
                    continue
                spaced = text[at + size:at + size + 1] == ' '
                took = size + spaced
                choices.append((len(code) + 1 + best[at + took][0], code + '01'[spaced], took))
            best[at] = min(choices, key=lambda c: (c[0], -c[2]), default=(math.inf, '', 0))
        if best[0][0] == math.inf:
            raise ValueError(f'JS8 cannot say {text!r}')
        out, at = [], 0
        while at < len(text):
            out.append(best[at][1:])
            at += best[at][2]
        return out

    def decode(self, bits: str) -> str:
        out = []
        while bits:
            try:
                index, bits = decode_word_number(bits)
            except ValueError:
                break
            if index >= SIZE:
                break
            out.append(self.words.get(index, UNREAD) + ' ' * (bits[:1] == '1'))
            bits = bits[1:]
        return ''.join(out)


@lru_cache(maxsize=1)
def words() -> Words:
    """The published list if the operator has it, or the single characters alone."""
    data = LIST.read()
    if data is None:
        return Words(LETTERS)
    # An entry stands for its first `size` characters, whatever else it shows.
    found = {int(index): _literal(text)[:int(size)]
             for text, size, index in _ENTRY.findall(data.decode('utf-8'))}
    if len(found) != SIZE:
        raise ValueError(f'{LIST.name} holds {len(found)} words where {SIZE} were expected')
    return Words(found)
