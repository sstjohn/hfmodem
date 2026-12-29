# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which mail system a call uses.

`--mail` decides, then the station lists when they have
the peer for one system alone, then `[station] mail_system`.
"""
import json
from pathlib import Path
import sys

from hfmodem.core import ending
from hfmodem.core.config import MAIL_SYSTEMS, load

from . import gateways, operator


def add_choice(parser):
    parser.add_argument('--mail', choices=tuple(MAIL_SYSTEMS),
                        help='the mail system: ' + ', '.join(f'{short} is {name}' for short, name in MAIL_SYSTEMS.items())
                             + '. Otherwise use the only system listed for this channel, then [station] mail_system. '
                               'RadioPost sends queued messages and fetches waiting mail.')


def post_flags(args):
    options = dict(getattr(args, 'post_receive', {}))
    if getattr(args, 'direction', None) == 'rx':
        options['send'] = False
    return ['--mail-radiopost'] + (['--mail-receive', json.dumps(options)] if options else [])


def password_file(args):
    if args.mail_password_file and getattr(args, 'mail_system', None) != 'rp':
        return str(Path(args.mail_password_file).expanduser().resolve())


def setting():
    path = operator.station_file()
    return load(path).station.mail_system if path.is_file() else ''


def choose(mode, peer, args):
    """dict(system, why) for this call, with `ends` where the choice is a default on its way out.

    None for a call that carries no mail.
    """
    if mode.mails and not mode.mails(args):
        return None
    listed, saved, ends = gateways.systems(peer), setting(), None
    if system := args.mail:
        why = 'chosen with --mail'
    elif len(listed) == 1:
        system, why = listed[0], f'the only system {peer["call"]} is listed for'
    elif saved:
        system, why = saved, 'set in the station file'
    elif row := ending.default('--mail'):
        system, why, ends = row.new.split()[1], 'because none was chosen', ending.after(row)
    else:
        raise ValueError('No mail system is chosen for this call: ' + ', or '.join(ways(mode)) + '.')
    if system != 'wl' and (named := names_winlink(args)):
        raise ValueError(f'--{named} works on Winlink messages. A {MAIL_SYSTEMS[system]} call sends what '
                         f'`hfmodem {system} mail list` shows and fetches what waits.')
    return dict(system=system, why=why, **(dict(ends=ends) if ends else {}))


def names_winlink(args):
    """The first option given that means something to Winlink only."""
    return next((name for name in ('send', 'check', 'fetch', 'choose') if getattr(args, name, None)), None)


def ways(mode):
    """The two ways to choose, each as a command to the reader."""
    return ('add ' + ' or '.join(f'--mail {system}' for system in mode.mail) + ' to the command',
            'put ' + ' or '.join(f'mail_system = "{system}"' for system in mode.mail)
            + ' under [station] in the station file')


def spelled(peer, chosen):
    """The plan's line on it, and a warning where the lists disagree."""
    said = f'Mail: {MAIL_SYSTEMS[chosen["system"]]}, {chosen["why"]}.'
    listed = gateways.systems(peer)
    if listed and chosen['system'] not in listed:
        said += (f'\nwarning: {peer["call"]} is listed for '
                 + ' and '.join(MAIL_SYSTEMS[system] for system in listed) + ' only.')
    return said


def warn(mode, chosen):
    """On stderr, where it does not mix with the plan. A call that needs no warning prints nothing."""
    if not chosen or 'ends' not in chosen:
        return
    rule = '!' * 78
    print(f'\n{rule}\n'
          f'WARNING: no mail system was chosen, so this call uses {MAIL_SYSTEMS[chosen["system"]]}.\n'
          f'From {chosen["ends"]} the same command will stop with an error. To choose now:\n'
          f'  {"\n  or ".join(ways(mode))}\n{rule}\n', file=sys.stderr, flush=True)


def left_out(peer, args):
    """Why a campaign passes this channel by, or None: its mail is for another system."""
    listed = gateways.systems(peer)
    wanted = getattr(args, 'mail', None) or (names_winlink(args) and 'wl')
    if listed and wanted and wanted not in listed:
        return f'not listed for {MAIL_SYSTEMS[wanted]}'
    if listed == ('rp',) and not wanted and not has_account():
        return 'listed for RadioPost only, and this station has no RadioPost account'
    return None


def has_account():
    from contextlib import closing
    if not (operator.data_root() / 'radiopost' / 'station.db').is_file():
        return False
    from . import radiopost
    with closing(radiopost.store()) as held:
        return held.credential is not None
