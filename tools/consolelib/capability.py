# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Windows capabilities of the operator console."""
from __future__ import annotations

import sys
import threading


WARNING = 'Windows support is experimental; please report what you see'
_warned = False
_warning_lock = threading.Lock()


GAIN = 'codec gain control is macOS-only; set the level in Windows Sound settings'


def windows():
    return sys.platform == 'win32'


def check(path=None, needs=None):
    """Warn once per console process; runtime preflights decide what can run."""
    global _warned
    if windows():
        with _warning_lock:
            if not _warned:
                print(WARNING, file=sys.stderr, flush=True)
                _warned = True


def flight(path, args):
    if getattr(args, 'ale', False):
        check(f'{path} --ale', 'hflink')
    if getattr(args, 'kiwi', None) is not None:
        check(f'{path} --kiwi', 'kiwi')
    if getattr(args, 'prepare_radio', False):
        check(f'{path} --prepare-radio', 'cat')
    if not getattr(args, 'dry_run', False):
        if getattr(args, 'sense', False) or getattr(args, 'pounce', 0):
            check(path, 'sense')
        verb = path.split()[0]
        if verb == 'campaign':
            verb = 'pounce'
        elif verb in ('rpr', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73', 'sabir') and path != 'sabir proof':
            verb += '-mail'
        if path in {'vara chat', 'vara txcal', 'pactor chat'}:
            verb = path.replace(' ', '-')
        check(path, verb)


def monitor(args):
    if args.list_modes:
        return
    path = f'{args.monitor_mode} monitor' if getattr(args, 'monitor_mode', None) else 'monitor'
    if args.kiwi:
        check(f'{path} --kiwi', 'kiwi')
    if not (args.wav or args.arm):
        check(path, 'cat')


def sabir(args):
    if args.action == 'proof':
        flight('sabir proof', args)
        if args.channel is None:
            check('sabir proof without --channel', 'cat')


def attached(station_file, path='attach/own'):
    # Use the common station client's managed cold-start/attach lifecycle.
    check(path, 'cold_start')
    return None


def codec(device=None, scope='input'):
    if windows():
        return dict(status='unsupported', device=device, scope=scope, value=None,
                    writable=False, error=GAIN)
    return None


def gain():
    result = codec()
    if result is not None:
        print(result['error'])
        return result
    return None
