# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console MODE monitor --wav FILE --json OUT`: docs/monitor-json.md."""
from contextlib import nullcontext
import json
import os
import subprocess
import sys

import hfmodem
from creance.monitor import default_specs
from hfmodem.monitor import FS
from hfmodem.monitor import transmissions as T

from . import arm, monitor_modes

#: The modes whose receivers know where one transmission ends and the next begins.
MODES = ('ardop', 'pactor', 'pactor4', 'vara', 'packet', 'rpr', 'data2g', 'mercury', 'aether', 'ion', 'ohf2800', 'modem73',
         'ft8', 'wspr', 'ohfd', 'ale', 'selcall', 'dsc', 'flsu', 'hfdl', 'air-selcal', 'selcal')
#: Read a recording to its end, whatever time it takes.
_WHOLE = {'shrike': '--recording', 'p4': '--recording', 'kestrel': '--deep'}
_LIVE_OR_LINES = ('freq', 'span', 'dial', 'minutes', 'exhaustive', 'device', 'peer', 'band', 'pskreporter')


def _line(mode, row):
    """A receiver's record of a whole transmission, in the schema's names."""
    known = dict(start_sample=round(row['t'] * FS), start_is=T.DETECTED, kind=row['kind'],
                 offset_hz=T.rounded(row.get('offset_hz')), text=row.get('text'))
    if row.get('station') and row.get('role') == 'sender':
        known.update(sender=row['station'], sender_from='callsign')
    known |= {name: value for name, value in row['sent'].items() if value is not None}
    if 'snr_db' in known:
        known['snr_db'] = T.rounded(known['snr_db'])
    if mode.startswith('pactor'):
        known['detail'] = dict(protocol=row['protocol'], **known.get('detail', {}))
    return T.transmission(mode, **known)


def _received(mode, spec, pcm):
    env = {k: v for k, v in os.environ.items() if k not in ('HFMODEM_STATION', 'MYCALL')}
    done = subprocess.Popen([spec.interpreter, spec.runner, *spec.args], cwd=spec.cwd, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rows = [json.loads(line) for line in done.communicate(pcm.tobytes())[0].splitlines()]
    error = f'the {spec.name} receiver stopped with status {done.returncode}' if done.returncode else None
    return [_line(mode, row) for row in rows if 'sent' in row], error


def _receivers(args, mode):
    if mode == 'ardop':
        return [dict(name='besra', args=[])], None
    specs = monitor_modes.selected(args, default_specs())
    specs = [monitor_modes.replace(s, args=(*s.args, _WHOLE[s.name])) if s.name in _WHOLE else s for s in specs]
    specs = monitor_modes.timed(specs, False, None)
    for spec in specs:
        if why := spec.unavailable():
            raise RuntimeError(f'{mode} monitor cannot start: {spec.name}: {why}')
    return [dict(name=s.name, args=list(s.args)) for s in specs], specs


def report(args):
    mode = args.monitor_mode
    if not args.wav:
        raise ValueError('--json reads a recording; give --wav.')
    if mode not in MODES:
        raise ValueError(f'{mode} has no transmissions to list; --json reads {", ".join(MODES)}.')
    if given := [name for name in _LIVE_OR_LINES if getattr(args, name, None)]:
        raise ValueError(f'--json reads the whole recording; omit --{given[0]}.')
    receivers, specs = _receivers(args, mode)
    head = arm.git_head()
    known = head['head'] != 'unknown'
    with nullcontext(sys.stdout) if args.json == '-' else open(args.json, 'w', encoding='utf-8') as out:
        pcm, error = T.read(args.wav)
        lines = []
        if mode == 'ardop':
            from hfmodem.monitor import ardop
            lines = ardop.read(pcm)
        else:
            for spec in specs:
                more, stopped = _received(mode, spec, pcm)
                lines += more
                error = error or stopped
        for line in sorted(lines, key=lambda line: line['start_sample']):
            out.write(T.dump(line) + '\n')
        out.write(T.dump(T.end(len(pcm), error, mode=mode, hfmodem=hfmodem.__version__,
                               commit=head['head'] if known else None, modified=head['dirty'],
                               receivers=receivers)) + '\n')
    if error:
        print(f'{args.wav}: {error}', file=sys.stderr)
    return 1 if error else 0
