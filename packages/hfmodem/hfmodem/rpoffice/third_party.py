# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""RP-6 §5.1. The receiving station's operating call determines where it is."""
import re

from hfmodem.radiopost.identity import base_call

US = re.compile(
    r'K|N|W|A[A-L]|V2|L[O-W]|VK|V3|CP|E7|P[P-Y]|VE|VO|VY|C[A-E]|H[JK]|D6|TI|TE|CM|CO|HI|J7|'
    r'H[CD]|YS|C5|9G|J3|TG|8R|HH|H[QR]|4[XZ]|6Y|JY|EL|V7|X[A-I]|V6|YN|H[OP]|ZP|O[A-C]|D[U-Z]|'
    r'V4|J6|J8|9L|Z[R-U]|3DA|9[YZ]|T[A-C]|GB|C[V-X]|Y[V-Y]|4U1ITU|4U1VIC')


def location(operator):
    call = operator.upper().partition('-')[0]
    parts = call.split('/')
    if 'MM' in parts or 'AM' in parts:
        return None
    for part in parts:
        if part in ('P', 'M', 'QRP', 'A') or re.fullmatch('[0-9]', part):
            continue
        if not re.fullmatch('[A-Z0-9]+[0-9][A-Z]{1,4}', part):
            return part
    return base_call(call)


def permitted(country, operator):
    where = location(operator)
    return bool(where and (country == 'GB' or country == 'US' and US.match(where)))
