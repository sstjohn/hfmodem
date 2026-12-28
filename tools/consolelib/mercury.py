# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Mercury profile: one Winlink exchange on the station's own Mercury modem.

`consolelib.data2g` and `consolelib.aether` are the same profile over Data2G and
Aether HF. The launcher starts a private station with the one mode in it, which owns
the radio and the mail session together. A call goes out as wide as the station's
entry says. Mercury and Data2G then use the narrower of the two ends' widths; an
Aether HF link is as wide as the call.
"""
from contextlib import nullcontext
import json
from pathlib import Path

from hfmodem.winlink import limit
from logbook_view import link

from . import ardop, vara
from .gateways import BANDS
from .mail import send_flags
from .modes import Mode
from .operator import WIDTHS, mode_root
from .roster import retrieved_utc
from .station import ONAIR

MAIL_TIMEOUT_S = limit.MAIL_LIMIT_S


def profile(name):
    def timed(air):
        air.add_argument('--mail-timeout', type=limit.seconds, default=MAIL_TIMEOUT_S, metavar='S', help=limit.HELP)
        air.add_argument('--mail-password-file', metavar='PATH',
                         help='file holding the Winlink password; default WINLINK_PASSWORD, WINLINK_PASSWORD_FILE '
                              'or ~/.winlink-pw, else asks')

    def arguments(air):
        air.add_argument('--bw', type=int, choices=WIDTHS[name],
                         help="the width to call at, in Hz; default the station's listed width")
        air.add_argument('--radiopost', action='store_true',
                         help='the station is a RadioPost gateway: exchange the mail `console rp mail list` shows')
        timed(air)

    def campaign_arguments(many):
        many.add_argument('--bw', type=int, nargs='+', choices=WIDTHS[name],
                          help="the width(s) to call at, in Hz; default each station's listed width")
        timed(many)

    def flags(peer, level, args, directory, send):
        scan = peer.get('scan_s') or 0
        timeout = max(args.mail_timeout, scan)
        words = ['--mail-fetch', '--mail-timeout', str(timeout), '--mail-sid', args.client_sid,
                 '--mail-out', str(mode_root(name) / 'mail')]
        if getattr(args, 'radiopost', False):
            words = ['--mail-radiopost', '--mail-timeout', str(timeout)]
            if getattr(args, 'post_receive', None):
                words += ['--mail-receive', json.dumps(args.post_receive)]
        elif send:
            words += send_flags(send)
        if scan and name == 'aether':
            words += ['--mail-scan', str(scan)]
        password = str(Path(args.mail_password_file).expanduser().resolve()) if args.mail_password_file else None
        if password:
            words += ['--mail-password-file', password]
        width = ardop.width(args, peer)
        if name == 'ion' and width != 2450:
            raise ValueError('Ion HF links are only 2450 Hz wide')
        return words, dict(bw_hz=width, listed_bw_hz=peer['bw_hz'],
                           called_centre_hz=ardop.called(peer), offset_hz=peer.get('offset_hz', 0),
                           mail_timeout_s=timeout, mail_password_file=password,
                           advertised_hours_utc=peer.get('hours'), roster_retrieved_utc=retrieved_utc(name))

    def ready(mode, plan):
        return nullcontext() if '--mail-radiopost' in plan['command'] else ardop.ready(mode, plan)

    return Mode(name=name, launcher=f'{name}-mail',
                entry=('hfmodem.station.process', 'hfmodem.station.mail_call', str(ONAIR.parent / 'rpr_mail.py')),
                bands=tuple(BANDS), levels=ardop.LEVELS, phases=(), drives=(),
                authorised_watts=ardop.AUTHORISED_WATTS, flags=flags, arguments=arguments,
                campaign_arguments=campaign_arguments, milestones=link.MILESTONES[name], head=ardop.head, ready=ready,
                channel_rank=ardop.channel_rank, channel_arms=ardop.channel_arms, verdict=ardop.verdict,
                disposition=vara.disposition, assess=ardop.assess, dwell_floor_s=vara.WINDOW_S,
                outcome=vara.outcome, readout=ardop.readout)


PROFILE = profile('mercury')
