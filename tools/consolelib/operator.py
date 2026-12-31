# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Portable operator storage and optional services; station.toml owns identity."""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path
import tomllib

from hfmodem.core.occupied import SABIR_FORMS

ROOT = Path(__file__).resolve().parents[2]


def data_root():
    return Path(os.environ.get('HFMODEM_DATA_DIR', ROOT / 'operator-data')).expanduser().resolve()


def mode_root(name):
    return data_root() / 'working' / name


MODES = ('pactor', 'vara', 'ardop', 'rpr', 'mercury', 'data2g', 'aether', 'ion', 'ohf2800', 'modem73', 'sabir')
WIDTHS = {'vara': (500, 2300, 2750), 'ardop': (200, 500, 1000, 2000, 2400), 'rpr': (500,),
          'mercury': (500, 2300, 2750), 'data2g': (500, 1200, 2300), 'aether': (500, 2300),
          'ion': (2450,), 'ohf2800': (500, 2800), 'modem73': (2400,), 'sabir': tuple(SABIR_FORMS)}
_WAVEFORM_ALIASES = {'freedv': 'radev2', 'nora': 'norav2', 'hear-freedv': 'hear-radev2'}


def waveform_name(name):
    return _WAVEFORM_ALIASES.get(name, name)


def report_mode(mode):
    return waveform_name(mode.lower()).upper()


class BandList(argparse.Action):
    """An option that takes bands spelled with commas, spaces or both."""

    def __init__(self, *args, bands, every=False, **kw):
        super().__init__(*args, **kw)
        self.bands, self.every = bands, every

    def __call__(self, parser, namespace, values, option_string=None):
        from hfmodem.contact.beacon_hop import band_list
        try:
            setattr(namespace, self.dest, band_list(values, self.bands, self.every))
        except ValueError as error:
            raise argparse.ArgumentError(self, str(error)) from None


def read_roster(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'peers': []}


def write_atomic(path, text):
    """Replace a file whole, so a reader or an interruption never meets half of it."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}')
    try:
        temporary.write_text(text, encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_roster(path, listing):
    write_atomic(path, json.dumps(listing, indent=2, ensure_ascii=False) + '\n')


def other_rosters(name):
    """Where else this mode's list may be when HFMODEM_DATA_DIR names no folder.

    A git worktree has no operator data of its own, and an installed hfmodem
    keeps its data in the user's folder rather than in a checkout.
    """
    if 'HFMODEM_DATA_DIR' in os.environ:
        return []
    from hfmodem.core.paths import installed_data
    roots = [installed_data()]
    link = ROOT / '.git'
    if link.is_file():
        worktree = Path(link.read_text(encoding='utf-8').partition('gitdir:')[2].strip())
        if worktree.parent.name == 'worktrees':
            roots.insert(0, worktree.parents[2] / 'operator-data')
    return [root / 'working' / name / 'peers.json' for root in roots]


def roster_file(name):
    """The one list of stations a mode has, for everything that reads or writes it.

    With no stations here, the first other place that has some supplies them, and
    the whole list is copied here with the fields the operator added.
    """
    path = mode_root(name) / 'peers.json'
    try:
        here = read_roster(path)
    except ValueError:
        return path  # Unreadable is not empty; whoever reads the stations says so.
    if not here['peers']:
        for other in other_rosters(name):
            found = read_roster(other)
            if found['peers']:
                try:
                    write_roster(path, {**here, **found, 'copied_from': str(other)})
                except OSError:
                    return other
                break
    return path


def settings():
    path = data_root() / 'operator.toml'
    return tomllib.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def station_file():
    return Path(os.environ.get('HFMODEM_STATION', ROOT / 'station.toml')).expanduser().resolve()


def identity():
    from hfmodem.core.config import load
    path = station_file()
    if not path.is_file():
        raise ValueError('Set HFMODEM_STATION to your station.toml; station identity is required.')
    station = load(path).station
    if not station.mycall:
        raise ValueError("Set station.mycall in your station file; no hardware was opened.")
    return station


def delivery_identity(*, station=None):
    from hfmodem.core import config
    sender = config.mycall(str(station or station_file()))
    recipient = os.environ.get('HFMODEM_DELIVERY_TO') or settings().get('delivery_to')
    if not recipient or not isinstance(recipient, str) or any(c.isspace() for c in recipient):
        raise ValueError('Delivery tests need delivery_to in operator.toml or HFMODEM_DELIVERY_TO.')
    return sender, recipient


def witness_inventory():
    named = os.environ.get('HFMODEM_WITNESS_CANDIDATES') or settings().get('witness_candidates')
    return Path(named).expanduser().resolve() if named else data_root() / 'kiwi-candidates.csv'


def public_files():
    """Every file a mode reads from another project's publication."""
    from hfmodem.harrier import js8_words
    return (js8_words.LIST,)


def fetch_public(root):
    for file in public_files():
        if file.read(root) is not None:
            continue
        print(f'Fetching {file.name} ({file.licence}) from {file.url.format(revision=file.revision)}')
        try:
            print(f'  kept in {file.fetch(root)}')
        except (OSError, ValueError) as error:
            print(f'  not fetched: {error}. Run `console data init` again to retry.')


def build_parser():
    parser = argparse.ArgumentParser(prog='console data', description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('init', help='create empty per-mode rosters and fetch published '
                   'tables that some modes read, without replacing existing data')
    imp = sub.add_parser('import-roster', help='validate and import an explicitly named JSON roster')
    imp.add_argument('mode', choices=MODES, help='the mode whose list it is')
    imp.add_argument('path', type=Path, help='the station list, as JSON')
    imp.add_argument('--replace', action='store_true', help='replace an existing nonempty roster')
    calls = sub.add_parser('import-calls', help='learn from the calls logged in another folder')
    calls.add_argument('folder', type=Path, help='the folder that holds the working folder, or one mode\'s own; only read')
    refresh = sub.add_parser('refresh', help='bring one mode\'s stations up to date, as `console peers refresh MODE`, '
                             'or with kiwi the public KiwiSDR witness inventory')
    refresh.add_argument('mode', choices=(*MODES, 'kiwi'), help='whose stations, or kiwi for the receivers')
    refresh.add_argument('--csv', type=Path, help='read a saved winlink.org channel CSV and download nothing')
    field = sub.add_parser('field')
    field.add_argument('name', choices=('mycall', 'grid', 'data-root', 'witness-inventory'))
    return parser


def run(argv):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.action == 'refresh' and args.mode == 'kiwi':
        import kiwi_witness
        print(f'{kiwi_witness.refresh(witness_inventory())} receivers in {witness_inventory()}')
        return 0
    if args.action == 'refresh':
        from . import gateways
        print('\n'.join(gateways.refresh([args.mode], csv_path=args.csv)))
        return 0
    if args.action == 'import-calls':
        from . import outcomes, planner
        if not planner.home_grid():
            print('No station grid is set, so no distances are kept; import again once it is.')
        added, known, left = outcomes.import_from(args.folder)
        print(f'{added} call(s) added, {known} already known, {left} left out '
              '(chat contacts, and records with no station or no readable result)')
        return 0
    if args.action == 'field':
        value = (data_root() if args.name == 'data-root' else witness_inventory()
                 if args.name == 'witness-inventory' else getattr(identity(), args.name))
        print(value)
        return 0
    if args.action == 'init':
        for name in MODES:
            path = roster_file(name)
            if not path.exists():
                write_roster(path, {'peers': []})
        print(f'Operator data: {data_root()}')
        fetch_public(data_root())
        print('Fetch the stations to call: console peers refresh')
        return 0
    from hfmodem.core.band import DIAL_OFFSET_HZ
    data = json.loads(args.path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('peers'), list):
        raise ValueError('Roster must be a JSON object with a peers list.')
    seen = set()
    for peer in data['peers']:
        if not isinstance(peer, dict) or not all(k in peer for k in ('id', 'call', 'band_m', 'centre_hz', 'dial_hz')):
            raise ValueError('Every peer needs id, call, band_m, centre_hz and dial_hz.')
        if (not isinstance(peer['id'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', peer['id'])
                or peer['id'] in seen):
            raise ValueError('Peer IDs must be nonempty and unique.')
        seen.add(peer['id'])
        if (widths := WIDTHS.get(args.mode)) and peer.get('bw_hz') not in widths:
            raise ValueError(f'{args.mode} peers need bw_hz in {widths}.')
        if (not isinstance(peer['call'], str) or not peer['call']
                or (not isinstance(peer['band_m'], int) and not (args.mode == 'rpr' and peer['band_m'] is None))
                or not isinstance(peer['centre_hz'], int) or not isinstance(peer['dial_hz'], int)
                or peer['dial_hz'] != peer['centre_hz'] - DIAL_OFFSET_HZ):
            raise ValueError('Invalid peer identity or frequencies; dial must be centre minus 1500 Hz.')
    target = roster_file(args.mode)
    if read_roster(target)['peers'] and not args.replace:
        raise ValueError('Roster already contains peers; use --replace to replace it.')
    write_roster(target, data)
    print(f'Imported {len(seen)} peers into {target}')
    return 0


if __name__ == '__main__':
    import sys
    try:
        raise SystemExit(run(sys.argv[1:]))
    except (ValueError, OSError) as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        raise SystemExit(2)
