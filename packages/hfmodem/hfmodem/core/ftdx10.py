# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FTDX10 tune readback and raw receive-filter CAT."""
from __future__ import annotations

import re

from .rigs import RIGS
from .rig import RigError

DATA_WIDTHS = dict(enumerate((0, *RIGS['ftdx10']['data_widths'])))
ROOFS = {'6': 12000, '7': 3000, '9': 500, 'A': 300}
ROOF_SET = {12000: '1', 3000: '2', 500: '4', 300: '5'}


def rigctld(*commands):
    """Commands as one rigctld connection in its extended framing, closed by `q`."""
    return ''.join(f'+\\{command}\n' for command in commands) + 'q\n'


#: `AC P1 P2 P3;`, P3 0 off, 1 on, 2 tuning: the ATU's match memory is not on the CAT.
TUNER = rigctld('send_cmd AC;')


def tuner(reply):
    """True on, False off, None unread."""
    state = answer(r'\bAC00([0-2]);', reply)
    return None if state is None else state != '0'


def answer(pattern, reply):
    """The one answer to a query, never the setter's own echo on its header line."""
    found = re.findall(pattern, '\n'.join(line for line in reply.splitlines()
                                         if not line.startswith(('send_cmd:', 'send_raw:'))))
    return found[0] if len(found) == 1 else None


def read_filters(reply):
    width, roof = answer(r'\bSH00(\d{2});', reply), answer(r'\bRF0([0-9A]);', reply)
    return (None if width is None else DATA_WIDTHS.get(int(width)),
            None if roof is None else ROOFS.get(roof))


def read_shift(reply):
    shift = answer(r'\bIS00([+-]\d{4});', reply)
    return None if shift is None else int(shift)


def daemon_part(reply, *headers):
    """The answers under these headers, each ending at its own RPRT line: the `RPRT 0`
    that answers the closing `q` has no header, and would otherwise join the last block."""
    blocks = re.split(r'(?m)^(?=(?:set_vfo|get_vfo|send_cmd|send_raw|set_level|get_level):)', reply)
    return '\n'.join(re.sub(r'(?ms)^(RPRT -?\d+)$.*', r'\1', block) for block in blocks
                     if block.splitlines() and block.splitlines()[0] in headers)


def reply_failure(reply, rc=0, daemon=False, count=2):
    error = re.search(r'error =[^\n]*|RPRT -\d+', reply)
    if error:
        return error.group()
    if rc:
        return f'exit {rc}'
    if daemon and reply.splitlines().count('RPRT 0') != count:
        return 'incomplete rigctld reply'
    return None


def normal(reply):
    # Some rigctld builds end a send_cmd reply with NUL rather than a newline
    # and prefix its status with "Reply: "; read both as the plain form.
    return re.sub(r'(?m)^Reply: (RPRT -?\d+)$', r'\1', reply.replace('\0', '\n'))


def native_exchange(run):
    def exchange(commands, keys):
        words = [word for cmd in commands for word in ('send_raw', '0', cmd)]
        result = run(*words, *(word for key in keys for word in ('w', key + ';')))
        reply = normal(result.stdout)
        failed = reply_failure(reply + (getattr(result, 'stderr', '') or ''), result.returncode)
        if failed and not keys:
            raise RigError(f'DIAL UNVERIFIED -- {failed}')
        return {key: None if failed else answer(r'\b' + key + r'([^;\s]+);', reply) for key in keys}
    return exchange


def daemon_exchange(batch):
    def exchange(commands, keys):
        reply = normal(batch(rigctld(*(f'send_raw 0 {cmd}' for cmd in commands),
                                     *(f'send_cmd {key};' for key in keys))))
        if commands and any(reply_failure(daemon_part(reply, f'send_raw: 0 {cmd}'), daemon=True, count=1)
                            for cmd in commands):
            if not keys:
                raise RigError('DIAL UNVERIFIED -- CAT write failed')
            return dict.fromkeys(keys)

        def value(key):
            if key == 'FA' and 'RPRT -' in reply:
                return None
            part = daemon_part(reply, f'send_cmd: {key};')
            if not reply_failure(part, daemon=True, count=1):
                return answer(r'\b' + key + r'([^;\s]+);', part)
        return {key: value(key) for key in keys}
    return exchange


def data(exchange, dial, *, front_end=False, say=print):
    """Tune VFO A, then DATA-U and its receiver. Discard recalled state after either change."""
    from . import dialcheck, rxwidth

    def frequency(state=None):
        value = (state or exchange([], ['FA']))['FA']
        if not value or not re.fullmatch(r'\d{9}', value):
            raise RigError('DIAL UNVERIFIED -- the rig reported no frequency')
        return int(value)

    def move(hz):
        exchange([f'FA{hz:09d};'], [])

    def confirm(got=None):
        return dialcheck.hold_dial(dial, frequency, move, got=got,
                                   say=lambda line, **kw: say(line))

    profile = RIGS['ftdx10']
    wanted = list(rxwidth.listening(profile).registers(profile))
    keys = ['VS', 'FA']
    if front_end:
        wanted.extend([('GT0', '0', '0'), ('PA0', '0', '0')])
    else:
        keys.extend(['MD0', *(key for key, _, _ in wanted)])
    first = exchange([], keys)
    vfo = (dialcheck.registers(exchange, [('VS', '0', '0')], known=first)['VS']
           if front_end else first['VS'])
    if vfo != '0' and not front_end:
        raise RigError('VFO A unverified')
    start = frequency(first)
    got = confirm(dialcheck.point(dial, frequency, move, got=start))
    known = first if start == dial and first['VS'] == '0' else {}

    def recheck():
        nonlocal got, known
        known = {}
        got = confirm()

    mode = dialcheck.raw_mode(exchange, 'C', recheck, known=known)
    try:
        state = dialcheck.registers(exchange, wanted, known=known)
    except OSError:
        if not front_end:
            raise
        state = {}
    state.update(VS=vfo, MD0=mode)
    return got, state


def setup(exchange, dial, *, say=print, strict=False):
    got, state = data(exchange, dial, front_end=True, say=say)
    say(f'  dial {got} verified')
    profile = RIGS['ftdx10']
    good = True
    for label, key, value, expected, description in (
            ('VFO', 'VS', state['VS'], '0', 'VFO-A'), ('AGC', 'GT0', state.get('GT0'), '0', 'AGC off'),
            ('IPO', 'PA0', state.get('PA0'), '0', 'IPO'), ('mode', 'MD0', state['MD0'], 'C', 'DATA-U'),
            ('NARROW', 'NA0', state.get('NA0'), '0', 'NARROW off')):
        if value == expected:
            say(f'  {description} verified')
        else:
            good = False
            why = f'reads {value} (not {description.split()[-1]})' if value else 'unverified'
            say(f'  !! {label} {why}')
    reply = ''.join(f'{k}{v};' for k, v in state.items() if v)
    for label, value, expected in (('width', read_filters(reply)[0], profile['rx_width_hz']),
                                   ('roofing filter', read_filters(reply)[1], profile['roofing_hz']),
                                   ('IF shift', read_shift(reply), profile['if_shift_hz'])):
        if value is None:
            say(f'  !! {label} unverified')
        elif value == expected:
            shown = f'{value:+d} Hz' if label == 'IF shift' else value
            say(f'  {label} {shown} verified')
        else:
            say(f'  !! {label} reads {value}')
        good &= value == expected
    if strict and not good:
        raise RigError('setup unverified; transmitter remains disarmed')
    return got
