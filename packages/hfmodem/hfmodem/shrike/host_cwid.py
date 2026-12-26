# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""SCS CWID 4 2 selects audio-only CW at contact close."""

CENTER_HZ = 1400


def parse(value):
    words = value.split()
    if len(words) in (1, 2) and words[0] == '0':
        if len(words) == 1:
            return '0 0'
        if words[1] in ('0', '1', '2', '3'):
            return ' '.join(words)
    if words == ['4', '2']:
        return '4 2'
    raise ValueError('supported CWID profiles are 0 and audio-only 4 2')
