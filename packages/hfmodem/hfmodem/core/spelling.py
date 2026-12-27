# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from fractions import Fraction

#: Typed or pasted characters with an ASCII spelling that says the same.
SPELLED = str.maketrans({
    'ß': 'ss', 'æ': 'ae', 'Æ': 'AE', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D',
    '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '…': '...',
    ' ': ' ', '•': '*', '×': 'x', '°': ' deg', '→': '->', '←': '<-', '½': '1/2', '¼': '1/4', '\t': ' '})


def count(n, what):
    return f'{n} {what}' + ('' if n == 1 else 's')


def signal(bits, rate, tones=False):
    """A waveform by its alphabet, of `bits` a symbol, and its code rate."""
    code = Fraction(rate).limit_denominator(12) if rate > 1/8 else f'1/{1/rate:.0f}'
    return (f'{1 << bits} tones' if tones else 'QPSK' if bits == 2 else f'{1 << bits}-point') + f' {code}'
