# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Keyboard CW on a data USB dial."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from hfmodem.core import config, morse
from hfmodem.core.recording_policy import add_recording_argument

from . import arm, operator, rtty, station

HOLDS = SimpleNamespace(name='cw', lock=operator.mode_root('cw-qso') / 'arm.lock',
                        arms=operator.mode_root('cw-qso') / 'sessions')


def parser():
    p = argparse.ArgumentParser(
        prog='console cw qso',
        description='Listen first. Tab opens an over and sends as you type. A pause lets you '
                    'listen. Esc or Tab finishes the over. Ctrl-C stops and quits. '
                    'Use [ and ] for speed and { and } for tone between overs.')
    p.add_argument('--freq', type=float, metavar='KHZ',
                   help='CW signal frequency in kHz. Omit to keep the current dial.')
    p.add_argument('--wpm', type=int, default=20, help='sending speed, 10 to 40 WPM (default 20)')
    p.add_argument('--tone', type=int, default=700, metavar='HZ',
                   help='CW tone above the USB dial (default 700 Hz)')
    p.add_argument('--hang', metavar='SECONDS|off',
                   help='time to stay keyed after a character (default eight dits)')
    p.add_argument('--station', type=Path, metavar='FILE', help='station file')
    p.add_argument('--power', type=float, metavar='W', help='RF power in watts, subject to the station clamp')
    add_recording_argument(p)
    return rtty.contact_arguments(p)


def plan(args, now):
    env = os.environ.copy()
    path = args.station or operator.station_file()
    if args.station or path.is_file():
        env[config.STATION_ENV] = str(path.expanduser().resolve())
    selection = station.resolve_selection(environ=env)
    station.warn_receive_only(selection)
    cfg = selection._STATION_CONFIG
    signal = dial = None
    if args.freq is not None:
        if not math.isfinite(args.freq) or not args.tone < args.freq * 1000 <= 60_000_000:
            raise ValueError('Choose a CW signal frequency in kHz')
        signal = round(args.freq * 1000)
        dial = signal - args.tone
    options = ['--wpm', str(args.wpm), '--tone', str(args.tone)]
    if args.hang is not None:
        morse.hang_seconds(args.hang)
        options += ['--hang', args.hang]
    power = args.power
    if power is not None:
        if not 0 < power <= 100:
            raise ValueError('Choose a power above 0 and at most 100 W')
        if cfg:
            power, warning = config.clamp_power(power, cfg.rig.power_clamp_w, '--power')
            if warning:
                print(warning)
        options += ['--power', str(power)]
    morse.check(args.wpm, args.tone, dial, cfg, power)
    built = rtty.contact_plan(args, now, selection, HOLDS, dial, options, signal_hz=signal,
                              tx_centre_hz=args.tone, wpm=args.wpm, hang=args.hang)
    if config.STATION_ENV in env:
        built['env'][config.STATION_ENV] = env[config.STATION_ENV]
    if args.recording:
        built['env']['HFMODEM_RECORDING'] = args.recording
    if power is not None:
        built['adjustments']['power_w'] = power
    return built


def header(plan):
    dial, tone = plan['dial_hz'], plan['tx_centre_hz']
    place = (f'signal {(dial + tone) / 1000:.3f} kHz, dial {dial / 1000:.3f} kHz USB'
             if dial else f'signal {tone} Hz above the current USB dial')
    return f'CW {place}, tone {tone} Hz, {plan["wpm"]} WPM'


def run(argv):
    args = parser().parse_args(argv)
    args.console_argv = ['cw', 'qso', *argv]
    built = plan(args, datetime.now(timezone.utc))
    if args.dry_run:
        print(header(built))
        print(json.dumps(built, indent=2))
        print(arm.spelled(built))
        return 0
    return rtty.fly(built, holds=HOLDS, header=header)
