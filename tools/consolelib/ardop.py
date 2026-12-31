# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The ARDOP profile: one mail exchange over one held link, `onair.sh ardop-mail`.

besra's `run_server` owns the radio and the mail session together, and `onair.sh`
gates the channel at the width the line names before it starts. The line is the
one every ARDOP arm on record was pasted as -- `ardop-mail GW CENTRE BW
--mail-fetch --mail-timeout S` -- so the console builds that and adds only what
the substrate adds to every mode.

Every channel carries the width it is listed at. An arm
calls at that width unless `--bw` names another, and a narrower call is one the
gateway takes: KN4LQN, listed at 2000, has connected six times of six at 500.

Channel assessment, the three outcomes and the stopping conditions follow
the VARA campaign rules: `ardop-mail` passes the same gate with its own emission and width, and
leaves by the same exit codes and the same refusals.

A channel may carry `offset_hz`, where the gateway was found to answer rather
than where it is listed: KN4LQN answered six of six 8 Hz above its listing. The
arm calls and senses there; the record keeps the listed centre, the offset and
the called centre side by side. A refresh keeps the offset.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from hfmodem.core.config import add_recognition
from hfmodem.winlink import limit
from logbook_view import link

from . import mailsystem, vara
from .modes import Mode, Readout, highest, spoken
from .operator import mode_root
from .roster import retrieved_utc
from .station import launcher_command, winlink_password

from .mail import send_flags
BANDWIDTHS = (200, 500, 1000, 2000, 2400)

# The rig's own setting on every ARDOP arm on record. Nothing here asks the radio
# for watts, so it stands as the ceiling a preset may name.
AUTHORISED_WATTS = 50.0

LEVELS = {
    'current': dict(note='RFPOWER as the rig sits, read back into the arm rather than set by it'),
}

# A gateway that turns the request down has heard it, and a campaign that read
# that as silence would keep calling a station that already answered. The rest
# unanchored, where the modem's own logger stamps the line.
MILESTONES = link.MILESTONES['ardop']
ENDED = re.compile(r'^session ended: (.+)$', re.M)
REFUSED = re.compile(r'^!! (.+)$', re.M)


def called(peer):
    return peer['centre_hz'] + peer.get('offset_hz', 0)


def width(args, peer):
    return args.bw or peer['bw_hz']


def widths(args):
    asked = args.bw if isinstance(args.bw, list) else [args.bw] if args.bw else []
    return list(dict.fromkeys(asked))


def width_rank(peer, bw):
    """The listed width fits best, a narrower one is taken, a wider one is not asked."""
    if peer['bw_hz'] == bw or bw == 2400 and peer['bw_hz'] == 2000:
        return 0
    return 1 if bw < peer['bw_hz'] else None


def channel_rank(peer, args):
    fits = [fit for fit in (width_rank(peer, bw) for bw in widths(args)) if fit is not None]
    return min(fits, default=None) if widths(args) else 0


def channel_arms(args, peer):
    """One arm for each named width this channel takes, or one at the width it lists."""
    if not widths(args):
        return [(args, '')]
    at = [argparse.Namespace(**dict(vars(args), bw=bw)) for bw in widths(args)]
    return [(one, f'BW{one.bw}') for one in at if width_rank(peer, one.bw) is not None]


def arguments(air):
    air.add_argument('--bw', type=int, choices=BANDWIDTHS,
                     help='the width this arm calls at; default the width the channel '
                          'is listed at')
    varied(air)


def campaign_arguments(many):
    many.add_argument('--bw', type=int, nargs='+', choices=BANDWIDTHS,
                      help="the width(s) this campaign may call at; a channel is called at "
                           "each of them it takes before the pass moves on. Default each "
                           "channel's listed width")
    varied(many)


def varied(air):
    air.add_argument('--try-burst-more', action='store_true',
                     help='offer Burst up to five times on this call')
    air.add_argument('--burst-only', action='store_true',
                     help='exchange mail only over Burst. Close the link if the gateway does not answer the offers.')
    air.add_argument('--burst-call', action='store_true',
                     help='open with a Burst call, up to five times, and no legacy ARDOP connection. '
                          'Default: the usual call, with Burst offered once linked')
    add_recognition(air, upgrade=False)
    air.add_argument('--mail-timeout', type=limit.seconds, default=limit.MAIL_LIMIT_S, metavar='S', help=limit.HELP)
    air.add_argument('--mail-password-file', metavar='PATH',
                     help='a Winlink password file; otherwise it goes into the '
                          "arm's environment and never into the transcript")


def head(mode, peer, args, name):
    """`ardop-mail` reads its width as a bare word before the flags, as `vara-mail` does."""
    return launcher_command(mode.launcher) + [peer['call'], str(called(peer)),
            str(width(args, peer)), '--log', name]


def flags(peer, level, args, directory, send):
    if getattr(args, 'mail_system', None) == 'rp':
        words = mailsystem.post_flags(args) + ['--mail-timeout', str(args.mail_timeout)]
    else:
        words = ['--mail-fetch', '--mail-timeout', str(args.mail_timeout),
                 '--mail-sid', args.client_sid, '--mail-out', str(mode_root('ardop') / 'mail')]
    for name in ('recognize', 'wide'):
        if (value := getattr(args, name, None)) is not None:
            words.append(f'--{"" if value else "no-"}{name}')
    if getattr(args, 'burst_only', False):
        if width(args, peer) < 500:
            raise ValueError('--burst-only needs a bandwidth of at least 500 Hz')
        words.append('--burst-only')
    if getattr(args, 'try_burst_more', False):
        if width(args, peer) < 500:
            raise ValueError('--try-burst-more needs a bandwidth of at least 500 Hz')
        words.append('--try-burst-more')
    if getattr(args, 'burst_call', False):
        if width(args, peer) < 500:
            raise ValueError('--burst-call needs a bandwidth of at least 500 Hz')
        if getattr(args, 'burst_only', False) or getattr(args, 'try_burst_more', False):
            raise ValueError('--burst-call sends no offers; leave out --burst-only and --try-burst-more')
        words.append('--burst-call')
    if send:
        words += send_flags(send)
    password = mailsystem.password_file(args)
    if password:
        words += ['--mail-password-file', password]
    return words, dict(bw_hz=width(args, peer), listed_bw_hz=peer['bw_hz'],
                       called_centre_hz=called(peer), offset_hz=peer.get('offset_hz', 0),
                       mail_timeout_s=args.mail_timeout, mail_password_file=password,
                       advertised_hours_utc=peer.get('hours'),
                       roster_retrieved_utc=retrieved_utc('ardop'))


def ready(mode, plan):
    from .roster import burst_known
    burst_known()
    return winlink_password(plan['adjustments']['mail_password_file'])


def assess(mode, peer, dwell_s=vara.WINDOW_S):
    return vara.sense(mode.name, dict(peer, dial_hz=peer['dial_hz'] + peer.get('offset_hz', 0)),
                      dwell_s)


def verdict(mode, directory):
    """The milestones, the launcher's refusals, and the session's own last word.

    `session ended:` is run_server's, printed on its way out whatever became of
    the link; an arm the gate refused never started it, and its `!!` line is the
    verdict instead.
    """
    log = Path(directory) / 'arm.log'
    if not log.is_file():
        return dict(reached=[], line='no transcript', keyed=False, connected=False, stops=[])
    text = vara.ANSI.sub('', log.read_text(encoding='utf-8', errors='replace'))
    reached = [name for name, pattern in mode.milestones if pattern.search(text)]
    return call_result(mode.name, text, reached, ENDED.findall(text))


def call_result(protocol, text, reached, ended):
    answers = link.CALL_ANSWER.findall(text)
    if answers and 'answer' not in reached:
        reached = link.merged(reached, ['answer'], protocol)
    said = ended or answers or REFUSED.findall(text)
    if answers and said[-1] == 'no link':
        said = answers
    return dict(reached=reached, line=said[-1].strip() if said else 'no session line',
                **(dict(call_answer=answers[-1]) if answers and 'connect' not in reached else {}),
                keyed='keyed' in reached, connected='connect' in reached,
                answered='answer' in reached or 'connect' in reached,
                mail='complete' if 'mail' in reached else 'unknown',
                stops=[line.strip() for line in text.splitlines()
                       if vara.LAUNCHER_STOP.search(line)])


def readout(mode, record, text):
    said = record.get('verdict') or {}
    return Readout(
        rung=highest(mode, said.get('reached')),
        did=(said['line'],) if said.get('line') else (),
        said=spoken(vara.ANSI.sub('', text)),
        crossed='mail exchange complete' if said.get('mail') == 'complete' else '',
        anomalies=tuple((1, f'the launcher refused this channel: {stop}')
                        for stop in said.get('stops') or []),
        caveats=(('the launcher exit code', vara.EXIT_CANNOT_SAY),))


PROFILE = Mode(
    name='ardop',
    launcher='ardop-mail',
    entry=('hfmodem.besra.host.run_server',),
    bands=(80, 40, 30, 20),
    levels=LEVELS,
    phases=(),
    drives=(),
    authorised_watts=AUTHORISED_WATTS,
    flags=flags,
    arguments=arguments,
    campaign_arguments=campaign_arguments,
    milestones=MILESTONES,
    head=head,
    ready=ready,
    channel_rank=channel_rank,
    channel_arms=channel_arms,
    verdict=verdict,
    disposition=vara.disposition,
    assess=assess,
    dwell_floor_s=vara.WINDOW_S,
    outcome=vara.outcome,
    readout=readout,
)
