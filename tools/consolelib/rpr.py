# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Robust Packet arms run the station's own mail client over AX.25."""
from pathlib import Path
import re

from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.core.regulatory.part97 import DATA_SEGMENTS, Licence
from hfmodem.core.tx_events import read_line
from hfmodem.winlink import limit

from .mail import send_flags
from . import ardop, mailsystem, vara
from .modes import CLEARED, Mode
from .roster import retrieved_utc
from .station import launcher_command, ONAIR, winlink_password


def band_m(hz):
    return next((band for lo, hi, band in AMATEUR_HF_BANDS
                 if lo * 1e6 <= hz <= hi * 1e6), None)


# Band order and configured General data segments by band.
SEGMENTS = {band_m(s.lo): (s.lo, s.hi) for s in DATA_SEGMENTS[Licence.GENERAL]}
# Configured discrete 60 m channel centres.
# The 2K80J2D carrier is 1.5 kHz below the centre, matching the USB dial offset.
SIXTY_METRE_CHANNELS = (5_332_000, 5_348_000, 5_373_000, 5_405_000)
# Frequency ranges excluded by the configured data-segment table.
PHONE_IMAGE = ((3_600_000, 4_000_000), (7_125_000, 7_300_000),
               (14_150_000, 14_350_000), (18_110_000, 18_168_000),
               (21_200_000, 21_450_000), (24_930_000, 24_990_000),
               (28_300_000, 29_700_000))
AUTHORISED_WATTS = 50.0
LEVELS = ardop.LEVELS
MILESTONES = (
    ('cleared', CLEARED),
    ('keyed', re.compile(r'PTT ON|tx_event .*"outcome"\s*:\s*"sent"')),
    ('answer', re.compile(r'\brpr RX from ([A-Z0-9-]+) control=0x[0-9a-f]+')),
    ('connect', re.compile(r'\bCONNECTED [A-Z0-9-]+')),
    ('greeting', re.compile(r'\bmail: remote SID ')),
    ('mail', re.compile(r'\bmail: exchange complete')),
)


def arguments(parser):
    parser.add_argument('--mail-timeout', type=limit.seconds, default=limit.MAIL_LIMIT_S, metavar='S', help=limit.HELP)
    parser.add_argument('--mail-password-file', metavar='PATH',
                        help='file holding the Winlink password; default WINLINK_PASSWORD, WINLINK_PASSWORD_FILE or ~/.winlink-pw, else asks')


def head(mode, peer, args, name):
    return launcher_command(mode.launcher) + [peer['call'], str(ardop.called(peer)), '--log', name]


def flags(peer, level, args, directory, send):
    if getattr(args, 'mail_system', None) == 'rp':
        words = mailsystem.post_flags(args) + ['--mail-timeout', str(args.mail_timeout)]
    else:
        words = ['--mail-fetch', '--mail-timeout', str(args.mail_timeout),
                 '--mail-sid', args.client_sid]
    if send:
        words += send_flags(send)
    password = mailsystem.password_file(args)
    if password:
        words += ['--mail-password-file', password]
    return words, dict(bw_hz=500, called_centre_hz=ardop.called(peer),
                       offset_hz=peer.get('offset_hz', 0), mail_timeout_s=args.mail_timeout,
                       mail_password_file=password, advertised_hours_utc=peer.get('hours'),
                       roster_retrieved_utc=retrieved_utc('rpr'))


def ready(mode, plan):
    return winlink_password(plan['adjustments']['mail_password_file'])


def assess(mode, peer, dwell_s=vara.WINDOW_S):
    return vara.sense('rpr', dict(peer, dial_hz=peer['dial_hz'] + peer.get('offset_hz', 0)), dwell_s)


def verdict(mode, directory):
    log = Path(directory) / 'arm.log'
    if not log.is_file():
        return dict(reached=[], line='no transcript', keyed=False, connected=False, stops=[])
    text = vara.ANSI.sub('', log.read_text(encoding='utf-8', errors='replace'))
    reached = [name for name, pattern in MILESTONES if pattern.search(text)]
    # Closing identification can be the only completed transmission after the exchange fails.
    if 'keyed' in reached and 'PTT ON' not in text:
        if not any((event := read_line(line)) and event['protocol'] in {'rpr', 'ident'} and
                   event['event'] == 'completed' and event['outcome'] == 'sent'
                   for line in text.splitlines()):
            reached.remove('keyed')
    call = re.search(r'RPR mail \S+ <-> (\S+),', text)
    if 'answer' in reached and (not call or not re.search(
            rf'\brpr RX from {re.escape(call[1])} control=', text)):
        reached.remove('answer')
    ended = ardop.ENDED.findall(text)
    if 'mail' in reached and ('mail: exchange failed' in text or
            ended and ended[-1].strip() != 'the exchange finished and the link was closed'):
        reached.remove('mail')
    said = ended or ardop.REFUSED.findall(text)
    return dict(reached=reached, keyed='keyed' in reached, connected='connect' in reached,
                answered='answer' in reached or 'connect' in reached,
                mail='complete' if 'mail' in reached else 'unknown',
                line=said[-1].strip() if said else 'no session line',
                stops=[line.strip() for line in text.splitlines() if vara.LAUNCHER_STOP.search(line)])


def readout(mode, record, text):
    return ardop.readout(mode, record, text)


def mhz(hz):
    whole, fraction = divmod(hz, 1_000_000)
    decimals = f'{fraction:06d}'.rstrip('0').ljust(3, '0')
    return f'{whole}.{decimals}'


def warning(centre, licence):
    lo, hi = centre - 255, centre + 255
    segments = DATA_SEGMENTS[licence]
    if (any(s.contains(lo, hi) for s in segments)
            or (licence is not Licence.TECHNICIAN and centre in SIXTY_METRE_CHANNELS)):
        return None
    outside = next((s.hi + 1 for s in segments if s.lo <= lo <= s.hi), lo)
    band = band_m(outside)
    name = licence.value.title()
    phone = next(((a, b) for a, b in PHONE_IMAGE if a <= outside <= b), None)
    if phone:
        a, b = phone
        reason = f'{mhz(a)}–{mhz(b)} MHz is outside the configured data segments'
    elif band is None:
        reason = f'{mhz(outside)} MHz is outside the configured band ranges'
    elif licence is Licence.TECHNICIAN:
        reason = f'{band} m has no configured {name} data segment'
    elif band == 60:
        reason = ('configured 60 m data is 5.3515–5.3665 MHz or centred on '
                  '5.332, 5.348, 5.373 or 5.405 MHz')
    else:
        start = next(s.lo for s in DATA_SEGMENTS[licence] if band_m(s.lo) == band)
        reason = f'{band} m configured {name} data starts at {mhz(start)} MHz'
    return f'outside the configured {name} data segments: {reason}'


def licence(station):
    """The class the data segments are read for: the station's, or US General where it records none."""
    named = station.regulatory_settings.get('licence') if station and station.regulatory == 'part97' else None
    return Licence(named) if named else Licence.GENERAL


PROFILE = Mode(name='rpr', launcher='rpr-mail', entry=('hfmodem.station.process', str(ONAIR.parent/'rpr_mail.py')),
               bands=tuple(SEGMENTS), levels=LEVELS, phases=(), drives=(),
               authorised_watts=AUTHORISED_WATTS, flags=flags, arguments=arguments,
               campaign_arguments=arguments, milestones=MILESTONES, head=head, ready=ready,
               verdict=verdict, readout=readout, assess=assess, dwell_floor_s=vara.WINDOW_S,
               disposition=vara.disposition, outcome=vara.outcome)
