# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One Winlink exchange on a private station: Robust Packet, Mercury, Data2G, Aether HF or Ion HF."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import date, datetime, time
import json
import math
import os
from pathlib import Path
import socket
import signal
import sys
import tomllib

from hfmodem.core import console
from hfmodem.core.pipeio import Reader
from hfmodem.core import config
from hfmodem.core.hamlib import NET_RIGCTL, address, networked, rigctld_port
from hfmodem.winlink import MAIL_LIMIT_S


def toml_value(value):
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (date, datetime, time)):
        return value.isoformat()
    if isinstance(value, list):
        return '[' + ', '.join(map(toml_value, value)) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(f'{toml_value(k)} = {toml_value(v)}' for k, v in value.items()) + '}'
    raise TypeError(f'Unsupported TOML value {type(value).__name__}')


def write_toml(body):
    lines = []
    def table(data, prefix=()):
        if prefix:
            lines.append('[' + '.'.join(toml_value(k) for k in prefix) + ']')
        for key, value in data.items():
            if not isinstance(value, dict):
                lines.append(f'{toml_value(key)} = {toml_value(value)}')
        for key, value in data.items():
            if isinstance(value, dict):
                table(value, (*prefix, key))
    table(body)
    return '\n'.join(lines) + '\n'


def private_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as stream:
        if isinstance(text, str):
            text = text.encode('utf-8')
        stream.write(text)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


#: Each mode and its host dialect; only Robust Packet's mail host is started.
MODES = {'rpr': 'mail', 'mercury': 'mercury', 'data2g': 'vara', 'aether': 'vara', 'ion': 'vara'}


def derive_station(source, centre, directory, *, port=None, mode='rpr'):
    body = tomllib.loads(Path(source).read_text(encoding='utf-8'))
    station = body.setdefault('station', {})
    station['port'] = free_port()
    # The launcher has already resolved explicit identity overrides from the
    # operator's station defaults; freeze that same identity for this arm.
    for field, variable in (('mycall', 'MYCALL'), ('idcall', 'IDCALL')):
        if variable in os.environ:
            station[field] = os.environ[variable]
    rig = body.setdefault('rig', {})
    profile = config.parse(body).resolved_profile if rig.get('model') == 'generic' else {}
    if networked(profile.get('cat_port')) and profile['ptt_backend'] != 'cat':
        # The launcher's own rigctld serves this radio, so the arm starts none.
        rig['profiles'] = {'generic': dict(rig.get('profiles', {}).get('generic', {}), model=NET_RIGCTL,
                                           cat_port=address('127.0.0.1', port or rigctld_port(source)))}
    rig.update(centre_hz=centre, cat='rigctld', host='127.0.0.1',
               port=rigctld_port(source) if port is None else port)
    audio = body.setdefault('audio', {})
    audio['capture_dir'] = str(directory)
    for chain in audio.get('chains', {}).values():
        chain['capture_dir'] = str(directory)
    protocols = body.setdefault('protocols', {})
    # Only the arm's modem may own a host or emit on this held channel.
    for protocol in protocols.values():
        protocol['enabled'] = False
    lane = protocols.setdefault(mode, {})
    lane.update(enabled=True, host=MODES[mode])
    lane.pop('port', None)
    if mode == 'rpr':
        lane.setdefault('options', {})['tx_events'] = str(directory/'tx_events.jsonl')
    return body


def flown(cfg):
    """The one mode a prepared station runs."""
    return next(name for name, protocol in cfg.protocols.items() if protocol.enabled)


def prepare(source, centre, directory, *, port=None, send=None, to='', subject='', mode='rpr'):
    from hfmodem.core import config
    from hfmodem.winlink import load_outbound
    directory = Path(directory).resolve()
    body = derive_station(source, centre, directory, port=port, mode=mode)
    for path in send or []:
        load_outbound(path, body['station']['mycall'], to=to, subject=subject)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = directory/'station.toml'
    private_write(path, write_toml(body))
    config.load(path)
    return path


STOP_MARGIN_S = 5.


def stop_bound(path, *, cwid_optional=False):
    """Budget close, one committed burst, closing CW and lifecycle overhead."""
    from hfmodem.core import config, cwid, identification
    cfg = config.load(path)
    mode = flown(cfg)
    if mode == 'rpr':
        from hfmodem.brubru.host.mail import STOP_CLOSE_S, RETIRE_MARGIN_S
    else:
        from hfmodem.station.mail_call import STOP_CLOSE_S, RETIRE_MARGIN_S
    settle = cfg.rig.ptt.settle_s
    closing = 0.
    if cfg.station.transmit:
        identity = identification.from_station(cfg.station)
        if identity.closing_required(mode, optional=cwid_optional):
            closing = cwid.duration(identity.cw_call) + settle
    return math.ceil(cfg.rig.max_key_s + settle + STOP_CLOSE_S + RETIRE_MARGIN_S
                     + closing + STOP_MARGIN_S)


def unhosted(cfg):
    """The same station with its one modem on no port: the exchange drives the lane in process."""
    mode = flown(cfg)
    return replace(cfg, protocols=dict(cfg.protocols, **{mode: replace(cfg.protocols[mode], host='')}))


@console.off_thread
def run_station(path, gateway, *, mail_send=None, mail_fetch=False, mail_to='',
                mail_subject='', mail_sid='', mail_out=None, mail_timeout=MAIL_LIMIT_S, mail_receive='',
                cwid_optional=False, launcher_control=False, bandwidth=500, mail_radiopost=False, mail_scan=0):
    from hfmodem.core import config, goodbye, identification
    from hfmodem.core.dialcheck import hold_station_dial
    from hfmodem.core.rig import RigError
    from hfmodem.station.process import Station
    from hfmodem.station.service import Service
    from hfmodem.winlink import B2FSession, load_outbound
    from hfmodem.winlink.client import progress_to_stdout
    cfg = config.load(path)
    mode = flown(cfg)
    bound = stop_bound(path, cwid_optional=cwid_optional)
    if launcher_control and os.name == 'nt':
        from hfmodem.core import winproc
        winproc.declare_grace(bound)
    outbox = [load_outbound(p, cfg.station.mycall, to=mail_to, subject=mail_subject)
              for p in mail_send or []]
    from hfmodem.winlink.receive import session_options
    from types import SimpleNamespace
    mail_out = Path(mail_out) if mail_out else Path(path).resolve().parent/'mail'
    held, receive = None, {}
    if mail_radiopost:
        from consolelib.radiopost import account, store
        from hfmodem.radiopost.message import id_bytes
        from hfmodem.radiopost.session import AUTO, Caller
        options = json.loads(mail_receive or '{}')
        held = store()
        account(held)
        session = Caller(held, gateway, operator=cfg.station.mycall, direct=False, auto=options.get('auto', AUTO),
                         want=[id_bytes(value) for value in options.get('want', ())])
    else:
        receive = session_options(SimpleNamespace(mail_receive=mail_receive, mail_timeout=mail_timeout,
                                                  mail_out=mail_out))
        session = B2FSession(cfg.station.mycall, target=gateway, password=config.mail_password(),
                             outbox=outbox, client_sid=config.client_sid(mail_sid, path=path), **receive)
    result = 1

    def on_dial(station):
        if cfg.station.transmit:
            hold_station_dial(station.rig, cfg.rig.dial_hz)

    def exchange(station):
        nonlocal result
        shared = dict(timeout=mail_timeout, outdir=mail_out,
                      stopped=lambda: bool(station._signal_number) or station._stop.is_set(),
                      burst_limit=cfg.rig.max_key_s + cfg.rig.ptt.settle_s,
                      ready=lambda: on_dial(station))
        width = getattr(station, 'rx_width', None)
        try:
            if width:
                width.call(mode, bandwidth)
            if mail_radiopost:
                from hfmodem.station.mail_call import run_radiopost
                result = run_radiopost(station.lanes[mode], session, bandwidth, timeout=mail_timeout, scan_s=mail_scan,
                                       stopped=shared['stopped'], burst_limit=shared['burst_limit'],
                                       ready=shared['ready'])
            elif mode == 'rpr':
                from hfmodem.brubru.host.mail import run_exchange
                result = run_exchange(station.hosts['rpr'].server, session, gateway, **shared)
            else:
                from hfmodem.station.mail_call import run_exchange
                result = run_exchange(station.lanes[mode], session, gateway, bandwidth, scan_s=mail_scan, **shared)
        except RigError as error:
            print(error, flush=True)
        finally:
            station._stop.set()
            if width:
                width.restore()
    identity = identification.from_station(cfg.station) if cfg.station.transmit else None
    if identity is not None:
        identity.announce(optional=cwid_optional)
    service = Service(path)
    try:
        service.bind()
        # The arm already owns admission; match ardop-mail without station measurements.
        station = Station(cfg if mode == 'rpr' else unhosted(cfg), station_file=path,
                          ownership_preflight=False, graceful_signals=True,
                          closing_cwid=bool(identity and identity.closing_required(
                              mode, optional=cwid_optional)))
        if mode != 'rpr':
            station.starts_rigctld = True
            station.closing_lane = mode
        station.service = service
        service.station = station
        control = StationControl(sys.stdin.buffer, station) if launcher_control else None
        choosing = getattr(receive.get('receive'), 'choose', False)
        print(goodbye.announcement(bound, ctrl_g=not choosing), flush=True)

        def press():
            # SIGUSR1 asks once. The station takes any signal after that as a second stop.
            os.kill(os.getpid(), signal.SIGINT if station._signals else signal.SIGUSR1)

        # The launcher owns the keys, or the message chooser needs whole lines.
        keys = nullcontext() if launcher_control or choosing else goodbye.keys(press)
        try:
            with progress_to_stdout(), keys:
                code = station.run(on_ready=exchange)
        finally:
            if control is not None and not control.close():
                raise RuntimeError('mail launcher control reader did not stop')
        return code or result
    finally:
        service.close()
        if held is not None:
            held.close()


class StationControl(Reader):
    def __init__(self, stream, station):
        self.station, self.requests = station, 0
        super().__init__(stream)

    def request(self):
        self.requests += 1
        # Ctrl-C reaches both processes in either order. The pipe's first
        # request must not count as a second signal in the station.
        if self.requests == 1:
            self.station._stop.set()
            self.station._own_cancel.set()
            return
        if not self.station._signals:
            self.station._signal(signal.SIGTERM, None)
        self.station._signal(signal.SIGINT, None)

    def _run(self):
        pending = b''
        try:
            for block in self._blocks():
                pending += block
                while b'\n' in pending:
                    word, pending = pending.split(b'\n', 1)
                    if word == b'stop':
                        self.request()
            if not self.stop.is_set() and not self.requests:
                self.request()
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()


def mail_flags(parser):
    from hfmodem.winlink.limit import HELP, seconds
    from hfmodem.winlink.receive import add_receive_argument
    add_receive_argument(parser)
    parser.add_argument('--mail-send', type=Path, action='append', default=[])
    parser.add_argument('--mail-fetch', action='store_true')
    parser.add_argument('--mail-radiopost', action='store_true', help='call a RadioPost gateway, not a Winlink one')
    parser.add_argument('--mail-to', default='')
    parser.add_argument('--mail-subject', default='')
    parser.add_argument('--mail-sid', default='')
    parser.add_argument('--mail-out', type=Path)
    parser.add_argument('--mail-scan', type=seconds, default=0)
    parser.add_argument('--mail-timeout', type=seconds, default=MAIL_LIMIT_S, help=HELP)
    parser.add_argument('--cwid-optional', action='store_true')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('source', type=Path)
    prep.add_argument('centre', type=int)
    prep.add_argument('directory', type=Path)
    prep.add_argument('--rigctld-port', type=int)
    prep.add_argument('--mode', choices=MODES, default='rpr')
    mail_flags(prep)
    run = sub.add_parser('run')
    run.add_argument('path', type=Path)
    run.add_argument('gateway')
    run.add_argument('--bandwidth', type=int, default=500, metavar='HZ')
    run.add_argument('--launcher-control', action='store_true', help=argparse.SUPPRESS)
    mail_flags(run)
    bound = sub.add_parser('stop-bound')
    bound.add_argument('path', type=Path)
    bound.add_argument('--cwid-optional', action='store_true')
    lane = sub.add_parser('receive-lane')
    lane.add_argument('session', type=Path)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.source, args.centre, args.directory, port=args.rigctld_port, send=args.mail_send,
                to=args.mail_to, subject=args.mail_subject, mode=args.mode)
    elif args.action == 'stop-bound':
        print(stop_bound(args.path, cwid_optional=args.cwid_optional))
    elif args.action == 'receive-lane':
        from hfmodem.station.capture import receive_lane
        if lane := receive_lane(args.session):
            print('|'.join(map(str, lane)))
    else:
        options = vars(args).copy()
        options.pop('action')
        raise SystemExit(run_station(**options))


if __name__ == '__main__':
    main()
