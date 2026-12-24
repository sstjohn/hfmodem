# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Service letters in a chat beacon."""

#: A beacon's status letter is '@' plus the bits of the station's <S:...> letters, on VARA chat
#: and PACTOR chat alike: KL7QR's <S:VEB> beacons 20K over VARA, NC3Z's <S:VEBC> 1K and N1ZZZ's
#: <S:VB> 0I over PACTOR. C (cluster) has no bit.
SERVICE_BITS = ((1, 'VMail'), (2, 'email'), (4, 'AI'), (8, 'BBS'))
SERVICE_LETTERS = {'V': 1, 'E': 2, 'A': 4, 'B': 8}


def status_letter(offered):
    """The beacon letter for the services in an <S:...> tag; VMail, the one we take, by default."""
    return chr(ord('@') + sum(SERVICE_LETTERS.get(c, 0) for c in set(offered or 'V')))


def services(status):
    bits = ord(status[-1]) - ord('@')
    return ' '.join(name for bit, name in SERVICE_BITS if bits & bit) or 'none'
