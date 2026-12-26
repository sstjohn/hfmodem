# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Foreground SITOR-A radiotelex station: calls, answers and typed text."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
import tomllib
import uuid

from hfmodem.core import band, config
from hfmodem.core.rig import RigError
from . import claim, hflink, station

HELP = """Commands:
  /call NUMBER    call a station: 4, 5 or 9 digits, or its letters
  /over           hand the traffic over once our text has gone (sends +?)
  /break          take the traffic from the other end
  /wru            ask for the other end's answerback
  /bye            end the contact once our text has gone
  /abort          stop at once
  /status | /help | /quit
In a contact, any other line is sent as text, with a line end. Out of one, the slash is optional.
DELIVERED means that the other station has confirmed everything sent so far.
"""
COMMANDS = {'call': 'CALL', 'over': 'OVER', 'break': 'BREAK', 'wru': 'WRU', 'bye': 'BYE',
            'abort': 'ABORT', 'status': 'STATUS'}
CENTRE_HZ = 1700


def parser():
    p = argparse.ArgumentParser(prog='console sitor-a', description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    run = sub.add_parser('station', help='call, answer and exchange text in the foreground')
    run.add_argument('--config', default=os.environ.get(config.STATION_ENV, str(station.ROOT / 'station.toml')),
                     help='the station file to use')
    run.add_argument('--rig', choices=('ft891', 'ftdx10'), help="rig profile to use; default the station's")
    run.add_argument('--address', nargs='+', required=True, metavar='NUMBER',
                     help='own numbers: 4 or 5 digits, and/or 9 digits for identified calls; or four letters')
    run.add_argument('--freq', type=float, metavar='KHZ',
                     help=f'tune to this USB dial first; the signal sits {CENTRE_HZ} Hz above it')
    run.add_argument('--answerback', default='', metavar='TEXT', help='sent when the other end asks who we are')
    run.add_argument('--no-answer', action='store_true', help='call only; let calls to us go by')
    run.add_argument('--reply-ms', type=float, metavar='MS',
                     help='answer this long after a received signal; default the least the radio and card allow')
    run.add_argument('--log-dir', type=Path, help='new session directory; default below the configured capture directory')
    execute = run.add_mutually_exclusive_group(required=True)
    execute.add_argument('--dry-run', action='store_true', help='show the plan; open no audio, CAT, PTT or ports')
    execute.add_argument('--execute', action='store_true', help='run; configured transmit=true is still required')
    return p


def configuration(args):
    with Path(args.config).expanduser().open('rb') as f:
        raw = tomllib.load(f)
    if args.freq is not None:
        raw.setdefault('rig', {})['centre_hz'] = hflink.dial(args.freq) + band.DIAL_OFFSET_HZ
    options = dict(answerback=args.answerback, answer=not args.no_answer)
    if args.reply_ms is not None:
        options['reply_ms'] = args.reply_ms
    raw['protocols'] = {'sitor': dict(enabled=True, host='sitor', port=0, listen=True,
                                      addresses=args.address, options=options)}
    cfg = config.parse(raw, rig_name=args.rig)
    if args.execute and not cfg.station.transmit:
        raise ValueError('station transmit=false; --execute does not override it')
    return cfg


def plan(cfg, args):
    from hfmodem.lanner.identity import Identity
    p = cfg.protocols['sitor']
    return dict(callsign=cfg.station.mycall, rig=cfg.selected_rig, control=cfg.control.value,
                regulatory=cfg.profile.name, transmit=cfg.station.transmit,
                dial_khz=args.freq or 'current radio dial',
                signal_khz=args.freq + CENTRE_HZ / 1000 if args.freq else None,
                addresses=[str(Identity.parse(a)) for a in p.addresses], options=dict(p.options),
                ptt=cfg.rig.ptt.backend, ptt_settle_ms=cfg.rig.ptt.settle_s * 1000,
                input=cfg.audio.input, output=cfg.audio.output, **station.planned_drive(cfg))


def command(line, linked):
    """The operator's line in the host's words; None for one the console keeps."""
    if any(ord(c) < 32 or ord(c) > 126 for c in line):
        raise ValueError('use printable ASCII on one line')
    if linked and not line.startswith('/'):
        return 'LINE ' + line.replace('\\', '\\\\')
    word, _, rest = line.strip().lstrip('/').partition(' ')
    word = word.lower()
    if word in ('', 'help', 'quit', 'exit'):
        return None
    if word not in COMMANDS:
        raise ValueError('unknown command; type /help')
    return f'{COMMANDS[word]} {rest}'.rstrip()


class Operator(hflink.Station):
    def __init__(self, cfg, *, output, args):
        super().__init__(cfg)
        self.output, self.args = output, args

    def open_rig(self, **kw):
        super().open_rig(**kw)
        try:
            mode = self.rig.cat._field(self.rig.cat.command('m'), 'Mode')
            if mode not in ('USB', 'PKTUSB'):
                raise RigError(f'SITOR-A needs USB/PKTUSB; radio reports {mode!r}. Set USB on the rig.')
            if self.args.freq is not None:
                self.rig.tune(hflink.dial(self.args.freq) + band.DIAL_OFFSET_HZ)
        except BaseException:
            self.rig.close()
            raise

    def ready(self, _station):
        if 'sitor' not in self.hosts:
            raise RuntimeError('the SITOR host failed to start; station stopped')
        self.host = self.hosts['sitor'].server
        self.lanes['sitor'].modem.observer = self
        self.output.line('sitor', self.host.command('STATUS'))
        self.output.line('console', 'Ready. /call NUMBER to call, /help for the rest, /quit to stop.')
        threading.Thread(target=self.inputs, name='sitor-operator', daemon=True).start()

    def event(self, ev):
        for line in self.host.event(ev):
            self.output.line('sitor', line)

    def inputs(self):
        while not self._stop.is_set():
            line = sys.stdin.readline()
            if not line:
                self.output.line('console', 'Input closed; stopping.')
                self._stop.set()
            if self._stop.is_set():
                return
            try:
                native = command(line.rstrip('\r\n'), self.lanes['sitor'].active)
                if native is not None:
                    self.output.line('sitor', self.host.command(native))
                elif 'help' in line.lower():
                    with self.output.lock:
                        print(HELP, file=self.output.stream, flush=True)
                elif line.strip(' /\r\n'):
                    self.output.line('console', 'Stopping station.')
                    self._stop.set()
            except Exception as exc:
                self.output.line('console', f'ERR {exc}')


def run(argv):
    args = parser().parse_args(argv)
    cfg = configuration(args)
    description = plan(cfg, args)
    if args.dry_run:
        print(json.dumps(description, indent=2))
        return 0
    print(f'{description["callsign"]} / {description["rig"]}: {", ".join(description["addresses"])}, '
          f'dial {description["dial_khz"]}')
    cfg.require_audio('SITOR-A station', input=True, output=True, drive=True)
    if cfg.rig.ptt.backend not in ('cat', 'vox') and not cfg.rig.ptt.port:
        raise ValueError('a SITOR-A station needs the configured [rig.ptt] port')
    directory = args.log_dir
    if directory is None:
        if not cfg.audio.capture_dir:
            raise ValueError('set [audio] capture_dir or supply --log-dir')
        directory = Path(cfg.audio.capture_dir) / f'sitor-a-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}'
    directory = directory.expanduser()
    with claim.lease('sitor-a', env={config.STATION_ENV: str(args.config)}):
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'plan.json').write_text(json.dumps(description, indent=2) + '\n')
        with (directory / 'events.jsonl').open('w') as journal:
            output = hflink.Output(journal, verbose=True)
            output.line('console', f'Full event log: {directory / "events.jsonl"}')
            operator = Operator(cfg, output=output, args=args)
            try:
                return operator.run(on_ready=operator.ready)
            finally:
                output.line('console', 'Station closed.')
