# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

#: Typed or pasted characters with an ASCII spelling that says the same.
SPELLED = str.maketrans({
    'ß': 'ss', 'æ': 'ae', 'Æ': 'AE', 'ø': 'o', 'Ø': 'O', 'ł': 'l', 'Ł': 'L', 'đ': 'd', 'Đ': 'D',
    '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', '…': '...',
    ' ': ' ', '•': '*', '×': 'x', '°': ' deg', '→': '->', '←': '<-', '½': '1/2', '¼': '1/4', '\t': ' '})
