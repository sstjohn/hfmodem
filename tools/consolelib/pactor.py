# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The PACTOR profile: the assessed flight, and every flag an arm may vary from it.

`FLOWN` is the profile that flew every assessed arm and is not an adjustment.
What an arm may change is a flag, and what it changed is recorded in the arm's
own provenance beside the line that went out.

The roster and the arms directory stay where they were written: 57 flown arms,
the spacing figures and `status` all read out of
the configured per-mode operator data directory, and the lock lives there too, so the console
that supersedes the one in that directory cannot key over it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from hfmodem.contact.longpath import LONGPATH_MILES as LONGPATH_MILES, suggestion
from hfmodem.core.launcher_args import mail_words
from hfmodem.core import config
from hfmodem.shrike.arq import ArqConfig
from hfmodem.shrike.compress import supervisor_block
from hfmodem.shrike.p4turn import ANSWER_S
from hfmodem.shrike.p3trial import reply_offsets

from .modes import (ANSWERED, CLEARED, NOT_ATTEMPTED, NO_REPLY, Assessment, Mode, Readout,
                    highest, spoken)
from . import claim, mailsystem, roster, station
from .station import ROOT

from .mail import send_flags


# The PACTOR-3 phases are authorised at RFPOWER 1.0 and PACTOR-1 at the rig's
# current setting. A preset may not ask the radio for more than that.
AUTHORISED_WATTS = 100.0

LEVELS = {
    'current': dict(p1_watts=None, p3_watts=None, tx_drive=0.97, p1_drive=0.62,
                    note="the rig's own power setting and the standard drives"),
    'p3-100': dict(p1_watts=None, p3_watts=100.0, tx_drive=0.97, p1_drive=0.62,
                   note='PACTOR-1 on the rig\'s own level, PACTOR-3 phases at RFPOWER 1.0'),
    'split-25-60': dict(p1_watts=25.0, p3_watts=60.0, tx_drive=0.97, p1_drive=0.62,
                        note='PACTOR-1 at 25 W, PACTOR-3 at 60 W'),
    'p4-bench': dict(p1_watts=None, p3_watts=None, tx_drive=0.6, p1_drive=1.0,
                     hold=12,
                     note='PACTOR-4 chirp/entry bench: '
                          'drive split for the chirp waveform, a short hold'),
}

# The assessed profile, unchanged. Everything an arm may vary is a flag below.
FLOWN = ('--retries', '20', '--max-cycles', '32', '--hold', '96',
         '--p1-grant-only', '--p1-status-bits45', '3', '--p1-setup-phase', 'call',
         '--p3-entry', 'template', '--announce-lower', '--p3-entry-stagger',
         '--p3-entry-rise', '--p3-speed-up', 'auto', '--over',
         '--p3-control-waveform', 'current',
         '--p3-wideband-prekey')

# Older arm logs call the robust answer the link; newer ones, link setup.
ROBUST_ANSWER = re.compile(r'robust answer (?:\(entry \d+\) -> link up|entry \d+ -> link setup)')

# The mail lines unanchored, where the log's clock stamps some of them.
MILESTONES = (
    ('cleared', CLEARED),
    ('keyed', re.compile(r'TX\[\d+\][^\n]*-- keying|^keyed [1-9]\d* of', re.M)),
    ('answer', re.compile(rf'^control signals decoded [1-9]|{ROBUST_ANSWER.pattern}', re.M)),
    ('connect', re.compile(r'\*\* CONNECTED to |state CONNECTING -> CONNECTED')),
    ('grant', re.compile(r'0x59A grant -> PACTOR-3 entry packet|'
                         r'0x6A9 experimental entry response -> PACTOR-2 SL1|'
                         r"the bridge's entry 6: PACTOR-2 -> PACTOR-3")),
    ('entry read', re.compile(r'the peer answered the entry packet')),
    ('packet acknowledged', re.compile(r'^verdict: ACKNOWLEDGED', re.M)),
    ('greeting', re.compile(r'\bmail: remote SID ')),
    ('login', re.compile(r'\bmail: stage (awaiting proposal answer|their turn|receiving|closed)')),
    ('mail', re.compile(r'\bmail: (received|wrote|accepted) ')),
)


# Every P4 key, from the opening probe on, leads the rig profile by this much.
# A third-party receiver put our keys 15 ms late at 15 (K4MSU-80 12-11 05:57Z,
# WS8EOC-80 06:02Z), and 30 moved them 17.7 ms earlier (K4MSU-80 06:37Z). A
# station's own calibration in its chain replaces this.
P4_ANSWER_RESIDUAL_MS = 30.
P4_ARMS = {
    'replica': ('baseline caller sequence', {}),
    'chain-a': ('does the packet toggle advance at baseline timing?', {'--p4-data': 'body'}),
    'chain-b': ('does keying 20 ms earlier advance more packets?', {'--p4-data': 'body'}),
    'sl2': ('does the SL2/v49 pair admit data?', {'--p4-long-level': '2', '--p4-ladder-values': '49'}),
    'spug-off': ('does SPUG prevent data acceptance?', {'--p4-spug': 'off'}),
    'sl4': ('does the SL4/v8,59 pair admit data?', {'--p4-long-level': '4', '--p4-ladder-values': '8,59'}),
    'u27-ack': ('does U27 acknowledge counted data?', {'--p4-iss-u27': 'ack'}),
    'y27-c1': ('does K4MSU take the first body after a bare Y27 as c1?', {'--p4-y27-first-body': 'c1'}),
    'turn-ladder': ('robust-short ladder after the local hand-back body',
                    {'--p4-turn-entry': 'ladder'}),
}


def _arm_overrides(args, name, defaults):
    overrides = dict(P4_ARMS[name][1])
    if name == 'chain-b' or getattr(args, 'p4_answer_residual_ms', None) is not None:
        overrides['--p4-answer-residual-ms'] = defaults['--p4-answer-residual-ms']
    given = {field: (flag, getattr(args, field)) for field, flag in getattr(args, 'pactor_given', {}).items()
             if field.startswith('p4_')}
    words = iter(group[0] for group in mail_words(_said(args)))
    for word in words:
        flag, equals, value = word.partition('=')
        if flag.startswith(('--p4-', '--no-p4-')):
            field = flag.removeprefix('--').removeprefix('no-').replace('-', '_')
            if hasattr(args, field):
                if isinstance(getattr(args, field), bool):
                    value = True
                elif not equals:
                    value = next(words, '')
                given[field] = flag, value
    for field, (flag, value) in given.items():
        if field not in ('p4_mail', 'p4_arm', 'p4_link'):
            overrides[flag] = None if isinstance(value, bool) else str(value)
    return overrides


def _arguments(air):
    mail = air.add_argument_group('mail and presets')
    mail.add_argument('--mail-password-file', help='Winlink password file; default WINLINK_PASSWORD, WINLINK_PASSWORD_FILE or ~/.winlink-pw, else asks')
    mail.add_argument('--p4-mail', action='store_true',
                      help='PACTOR-4 mail in place of PACTOR-3 (experimental): SL3 robust-long data, per-packet ACK toggle, '
                           'body turn request, QRM guard off, fetching mail client; --level p4-bench by default; '
                           'explicit flags and --modem-arg override')
    mail.add_argument('--p3-mail', action='store_true',
                      help='PACTOR-3 mail: robust call, long cycles, confirmed close. '
                           'The default; a station listed with PACTOR-1 or PACTOR-2 only gets that mail preset '
                           'unless this is named')
    mail.add_argument('--p2-mail', action='store_true',
                      help='experimental P2 mail: P1 setup/fallback, P2 maximum, 0x6A9 entry at SL1, '
                           '+18.75 ms P2 phase; never enters P3')
    mail.add_argument('--p1-mail', action='store_true',
                      help='P1 ceiling preset: stay in P1, announce '
                           'nothing, open on the call phase. Forgoes P3 entirely')
    mail.add_argument('--no-mail', action='store_true',
                      help='omit every generated --mail-* flag, for an arm with no mail client (e.g. a '
                           '--p4-link --modem-arg arm). Conflicts with --send and the mail presets')
    mail.add_argument('--no-wait-greeting', action='store_true',
                      help='take the turn rather than wait for a greeting the peer cannot send while we hold it')

    drive = air.add_argument_group('drive')
    drive.add_argument('--tx-drive', type=float, default=None,
                       help="PACTOR-3 phase drive (the modem's --tx-drive); default: the --level's own figure")
    drive.add_argument('--p1-drive', type=float, default=None,
                       help="PACTOR-1 phase drive (the modem's --p1-drive); default: the --level's own figure")

    connect = air.add_argument_group('connect and PACTOR-1')
    connect.add_argument('--call-hush', metavar='N,M',
                         help='go off the air for M cycles after every N unanswered calls (such as 4,6); '
                              'default: call every cycle')
    connect.add_argument('--link-retries', type=int, metavar='CYCLES',
                         help='live-link retry limit (modem default 8); separate from connect --retries and '
                              'the hold budget')
    connect.add_argument('--robust', action=argparse.BooleanOptionalAction, default=None,
                         help="use robust calling (host `C %%CALL`); the default for PACTOR-3 mail, whose "
                              "P2 bridge grants P3; --no-robust calls with the PACTOR-1 upgrade instead")
    connect.add_argument('--longpath', action='store_true',
                         help='call a distant station in PACTOR-1 to PACTOR-4 on 1.4 s and 4.2 s cycles '
                              '(host `C !CALL`). Uses an ordinary call. Cannot combine with --robust')
    connect.add_argument('--connect-fallback-after', type=int, metavar='N',
                         help='with --robust, key the remaining retries as an ordinary connect after N '
                              'unanswered robust calls from the total --retries budget; no extra retries')
    connect.add_argument('--after-connect', choices=('arq', 'listen', 'p1-robust'),
                         default='arq',
                         help="after the answered call: arq runs the link; listen keys nothing; p1-robust follows with the robust opening "
                              "(implied by --p4-link, the P4 opening route)")
    connect.add_argument('--after-connect-cycles', type=int, default=6, metavar='N',
                         help='with --after-connect listen, peer cycles to read before teardown (default %(default)s)')
    connect.add_argument('--no-observe-after-link-down', dest='observe_after_link_down',
                         action='store_false',
                         help='stop when the ARQ gives up instead of listening out the hold')
    connect.add_argument('--pactor1-only', action='store_true',
                         help="never offer the upgrade; the session stays on 1400/1600 Hz and the channel sense "
                              "judges only 1200-1800 Hz. Drops the assessed profile's grant flag")
    connect.add_argument('--pactor2-only', action='store_true',
                         help="run as a PACTOR-2-capped station (the modem's --pactor2-only): announce bits45=1, "
                              "enter P2 only on 0x6A9 or a peer leading into it, never P3 or P4. "
                              "Drops the assessed profile's grant flag")
    connect.add_argument('--unannounced', action='store_true',
                         help='advertise nothing and go up anyway (--p3-uninvited in place of the grant flag). '
                              'The uninvited entry opens at SL3; --entry-sl 1 removes that confound')
    connect.add_argument('--setup-phase', choices=('reply', 'call'), default='call',
                         help="the PACTOR-1 sender's FSK phase: call keeps our call train's (default); "
                              "reply adopts the peer's control-signal sense")
    connect.add_argument('--p1-level-digit', type=int, choices=(1, 2, 3, 4), default=1,
                         help="the announcement's leading digit, the 1990 level declaration (default %(default)s)")
    connect.add_argument('--p1-supervisor', nargs='+', default=[], metavar='BLOCK',
                         help="function blocks after the announcement, each a code and its parameters ('A 3' 'B')")
    connect.add_argument('--p1-supervisor-every', type=int, default=3, metavar='N',
                         help='acknowledged packets between --p1-supervisor blocks (default %(default)s)')

    entry = air.add_argument_group('PACTOR-3 entry')
    entry.add_argument('--entry-sl', type=int, choices=range(1, 7), default=3, metavar='1..6',
                       help='speed level an UNINVITED P3 entry opens at (default %(default)s); a granted one '
                            'always opens at 1. All 27 uninvited entries on record opened at 3, which voids them')
    entry.add_argument('--changeover-answer', choices=('auto', 'cs1', 'cs4', 'cs5', 'cs5-every'),
                       default='auto', help='P3 changeover answer; cs4/cs5 apply to up to three copies '
                       'of the same changeover, each read in its own slot (default %(default)s)')
    entry.add_argument('--p3-breakin-cs5', choices=('accept', 'repeat'), default=ArqConfig.p3_breakin_cs5,
                       help='a CS5 to our P3 changeover: take it as the acknowledgement and open the turn at SL5, '
                            'or key the changeover again (default %(default)s)')
    entry.add_argument('--changeover-p1-cs', action='store_true',
                       help="answer the peer's P3 changeover with a PACTOR-1 codeword in the P3 answer slot "
                            "(a P1 CS1 made a banner cross at KB5LZK, WS8EOC, VE1YZ)")
    entry.add_argument('--p3-fallback', action='store_true', help='allow the fall back to PACTOR-1')

    traffic = air.add_argument_group('PACTOR-3 traffic and speed')
    traffic.add_argument('--traffic-sl', type=int, choices=range(1, 7), default=1, metavar='1..6',
                         help='PACTOR-3 speed level after entry, 1 to 6 (default %(default)s)')
    traffic.add_argument('--speed-up', choices=('auto', 'hold'), default='auto',
                         help='auto requests a higher P3 speed after --speed-up-after consecutive cycles delivering new '
                              'payload; hold never asks (default %(default)s)')
    traffic.add_argument('--speed-up-after', type=int, choices=range(1, 10), default=ArqConfig.p3_speed_up_after, metavar='N',
                         help='clean loaded cycles before our P3 IRS asks CS4 (1..9, default %(default)s)')
    traffic.add_argument('--speed-policy', metavar='POLICY', choices=('current', 'stock'), default='current',
                         help="sender speed and cycle policy; current is the default; the compatibility alternative is experimental")
    traffic.add_argument('--p3-max-try', type=int, choices=range(1, 10), default=2, metavar='N',
                         help='MAXTry: speed-up trial transmissions (1..9, default %(default)s)')
    traffic.add_argument('--p3-max-down', type=int, choices=range(2, 31), default=ArqConfig.p3_max_down, metavar='N',
                         help='MAXDown: consecutive receive errors before asking for a lower speed '
                              '(2..30, default %(default)s)')
    traffic.add_argument('--p3-maxdown-hold', choices=('held', 'once'), default=ArqConfig.p3_maxdown_hold,
                         help='CS5 held until packet recovery; once is accepted as another spelling (default %(default)s)')
    traffic.add_argument('--repeat-gear', type=int, default=3,
                         help='after this many identical packets in a row, ask the gateway to change speed; 0 turns it off (default %(default)s)')
    traffic.add_argument('--p3-soft-combine', action=argparse.BooleanOptionalAction,
                         default=ArqConfig.p3_soft_combine,
                         help='combine failed P3 long-cycle SL2/SL3 receive cycles (default on)')
    traffic.add_argument('--p3-cs4-parity', action=argparse.BooleanOptionalAction,
                         default=ArqConfig.p3_cs4_parity,
                         help='a CS4 acknowledges only an odd packet counter; on an even one it asks '
                              'for the packet again, and the third CS4 on one counter acknowledges it '
                              '(the IRS in PIII_Complete_1; default on)')
    traffic.add_argument('--p3-repeat-bound', action=argparse.BooleanOptionalAction, default=True,
                         help='compatibility option; both forms have no effect. Repeat recovery uses safe descent; '
                              'silence and local refusal limits remain independent')
    traffic.add_argument('--p3-unread-after-gear', choices=('parity', 'repeat'), default=ArqConfig.p3_unread_after_gear,
                         help="IRS unread copies after CS4 below SL6 or CS6: answer the last accepted "
                              "counter's parity, or repeat the keyed command (default %(default)s)")
    traffic.add_argument('--p3-repeated-cs4', choices=('repeat', 'ack'), default=ArqConfig.p3_repeated_cs4,
                         help='P3 ISS CS4 at the speed ceiling: repeat the pending packet, or '
                              'restore acknowledgement; below the ceiling CS4 can '
                              'still acknowledge and climb (default %(default)s)')
    traffic.add_argument('--p3-tx-gear-hold', action='store_true',
                         help='outbound P3 trial: a repeated CS5 retains the pending packet')
    traffic.add_argument('--control-instant', choices=('raster', 'peer'), default='raster',
                         help='short P3 IRS data controls on our raster or relative to the peer '
                              '(default %(default)s)')
    traffic.add_argument('--p3-irs-reply-offset-ms', type=reply_offsets, default=0.0, metavar='N',
                         help='with PACTOR-3 mail: shift IRS control pulses N ms from their selected short aim '
                              '(raster or peer) and from where the first long ACK keyed; short:N or long:N moves one, '
                              'short:N,long:M each (negative is earlier; default %(default)s)')
    traffic.add_argument('--p3-qrt-confirm', action='store_true',
                         help='on in PACTOR-3 mail: send the terminal marker after the QRT ACK and await opposite '
                              'ACK parity')
    traffic.add_argument('--long-cycle', '--long-cycles', action=argparse.BooleanOptionalAction,
                         default=None, help='use long cycles (default in PACTOR-3 and PACTOR-4 mail)')
    traffic.add_argument('--qrm-guard', action=argparse.BooleanOptionalAction, default=None,
                         help='keep the modem timing guard (default on; --p4-mail turns it off unless given); '
                              '--no-qrm-guard permits bursts crossing predicted peer reply slots')
    traffic.add_argument('--p3-observed-overlap-standdown', choices=('off', 'on'), default='off',
                         help='allow the P3 overlap guard to stand down after repeated decoded '
                              'collisions (default %(default)s)')
    traffic.add_argument('--p3-final-ack-overlap', choices=('observed', 'age'), default='observed',
                         help='P3 final ACK refuses decoded overlap; age also refuses projected '
                              'overlap from a packet at most one cycle old (default %(default)s)')

    p4 = air.add_argument_group('PACTOR-4 link and ACK policy', 'experimental; needs --p4-link or --p4-mail')
    p4.add_argument('--p4-link', action='store_true',
                    help='enable the P4 turn machine; use --p4-mail for the explicit mail preset')
    p4.add_argument('--p4-after-t27-normal-short', choices=('same', 'up', 'announce', 'long'),
                    default='up', help='sender policy after changed T27 to a normal short (default %(default)s)')
    p4.add_argument('--p4-probe-t27-normal-short', action='store_true',
                    help='once per link, answer the second clean peer normal short with changed T27')
    p4.add_argument('--p4-speed-ladder', action=argparse.BooleanOptionalAction, default=True,
                    help='enable T27 steps above SL5 through SL10 (experimental; default on)')
    # Row 9/rule 4 supports SL4 -> normal long.
    p4.add_argument('--p4-normal-long', action=argparse.BooleanOptionalAction, default=True,
                    help='203-byte normal longs on T27 above SL4, on by default; '
                         '--no-p4-normal-long reverts to SL4 as the top form (3.750 s cycle)')
    p4.add_argument('--p4-data', choices=('none', 'body', 'chirp', 'long'), default=None,
                    help='the data policy each turn keys (default none)')
    p4.add_argument('--p4-train-policy', choices=('repeat', 'passive'), default='repeat',
                    help='opening and first body response train policy (default %(default)s)')
    p4.add_argument('--p4-robust-parity', metavar='POLICY', choices=('current', 'stock'), default=None,
                    help='compatibility alternative places opening v6/A in a normal-polarity slot; default current')
    p4.add_argument('--p4-word-render', metavar='POLICY', choices=('off', 'stock'), default=None,
                    help="control-word carrier placement: with --p4-link or --p4-mail each word and the "
                    "request body's Y27 head sit at their taped offsets from the body carrier by "
                    'default; off uses zero offsets.')
    p4.add_argument('--p4-link-timeout', type=float, default=None, metavar='SECONDS',
                    help='fixed session limit in seconds; unset ends the link after 16 cycles without a decode')
    p4.add_argument('--p4-hold-cycles', type=int, default=None, metavar='N',
                    help='idle cycles before the hold gives up (default 6; 16 with --p4-mail)')
    p4.add_argument('--p4-answer-offset', type=float, default=None, metavar='SECONDS',
                    help=f'answer after a peer short, body or normal onset (default {ANSWER_S} s, 1.075 s with --longpath)')
    p4.add_argument('--p4-breakin', metavar='POLICY', choices=('stock', 'body', 'y27'), default='stock',
                    help="the default answers every offered turn with Y27 + an idle 0x40 body; body is the "
                         "11-25 entry, a bare Y27 to a long peer and V27 taken as the grant; y27 always asks bare")

    p4.add_argument('--p4-opening', metavar='V[,V...]', help='opening robust shorts (default 7,38; 6,9,8 with --after-robust p4-robust)')
    p4.add_argument('--p4-entry-timeout', type=float, default=20.,
                    help='seconds to wait for the PACTOR-4 opening to be answered, at most 120 (default %(default)s)')
    p4.add_argument('--p4-arm', metavar='POLICY', choices=P4_ARMS, help='named mail-arm variant, only with --p4-mail (default replica)')
    from hfmodem.shrike.onair import build_parser
    accepted = build_parser()._option_string_actions
    for flag in sorted({'--p4-answer-residual-ms'} | {f for _, overrides in P4_ARMS.values() for f in overrides}):
        if flag in accepted and flag not in air._option_string_actions:
            option = accepted[flag]
            choices = None if option.choices is None else tuple(map(str, option.choices))
            p4.add_argument(flag, default=None, choices=choices,
                            help=option.help.replace('%(default)s', str(option.default)))


    robust = air.add_argument_group('Robust connect and the PACTOR-2 bridge')
    robust.add_argument('--after-robust', choices=('listen', 'p1', 'p2', 'p3', 'p4-robust'),
                        help="after the robust answer: listen keys nothing; p2 (default outside P4) sends our callsign in "
                             "P2 and waits for the P3 grant; p1 a P1 packet opening with our call; p3 uses "
                             "the same P2 bridge and requires peer entry 6; p4-robust (default with P4) the robust shorts (6,9,8 on header A unless "
                             "--p4-opening)")
    robust.add_argument('--robust-call-text', choices=('pmc', 'ascii'), default='pmc',
                        help='how the callsign is coded in the robust bridge: pmc (compressed) or ascii (default %(default)s)')
    robust.add_argument('--robust-p2-max', type=int, default=10,
                        help='the most PACTOR-2 bridge cycles to key before giving up (default %(default)s)')
    robust.add_argument('--robust-p2-marker-flag', choices=('parity', 'inverted'),
                        default='inverted',
                        help="bit 0 of the bridge's P2 marker: the counter's parity, or its complement "
                             "(keys k=2 as K4MCK's did); default %(default)s")
    robust.add_argument('--robust-p2-opening', choices=('none', 'k9'), default='k9',
                        help="k9 keys until the first P2 CS1 or entry 6, at most 36 countdown cycles; "
                             "--robust-p2-max counts only the following callsign slots (default %(default)s)")
    robust.add_argument('--robust-p2-opening-cycles', type=int, choices=range(1, 37),
                        metavar='N', help='key exactly N k9 opening cycles, ignoring replies; '
                             '1 through 36, off by default')
    robust.add_argument('--robust-p3-without-grant', type=int, metavar='K',
                        help='after K bridge cycles without a grant, go on to PACTOR-3 anyway; off by default')

    keying = air.add_argument_group('PACTOR-3 keying experiments', 'waveform variants for comparison arms')
    keying.add_argument('--follow-offset', choices=('none', 'control', 'all'), default='all',
                        help='key PACTOR-3 on the carrier offset the peer arrives at: all, control codewords only, or none (default %(default)s)')
    keying.add_argument('--keep-slots', choices=('all', 'controls', 'none'), default='all',
                        help='which cycles may run a fraction of a symbol past their slot: all, controls or none (default %(default)s)')
    keying.add_argument('--control-placement', choices=('pulse-center', 'audio-start'),
                        default='audio-start',
                        help="where the control burst sits in its slot: audio-start is the modem's default")
    keying.add_argument('--control-tail', choices=('off', 'repeat'), default='off',
                        help='repeat adds a 22nd control symbol')
    keying.add_argument('--control-stagger', choices=('off', 'lead-5', 'lead-12'),
                        default='off',
                        help='5 ms half-symbol carrier stagger, alternating from this foot. The wrong foot is '
                             'worse than off: fly one arm on each')
    keying.add_argument('--control-phase', choices=('axis', 'diagonal'), default='axis',
                        help='control codeword steps (--p3-control-phase): axis keys 0/180 degrees; '
                             'diagonal (experimental) keys 315/135 and removes offset following from '
                             'that convention')
    keying.add_argument('--crest-limit', default='off', metavar='off|DB',
                        help='experimental: hold every P3 data packet and control burst to this peak-to-average '
                             'ratio in dB (--p3-crest-limit); 6 raises average power: watch ALC '
                             'and PA temperature')

    trials = air.add_argument_group('timing trials', 'bounded experiments, no mail')
    trials.add_argument('--timing-trial', choices=('A', 'B'),
                        help='P3 receive timing: A keeps current placement; B rotates the entry phase by 600 ms. '
                             '12 reply opportunities / 20 s')
    trials.add_argument('--entry-timing-trial', choices=('A', 'B'),
                        help='P3 entry acquisition: A uses zero delay; B the default 4.875 ms. Stops at P3 '
                             'acquisition or 20 s from first entry')
    trials.add_argument('--timing-reply-delay', type=float, choices=(0.0, 3.125),
                        help='with --timing-trial B, shift the reply grid by this many ms (3.125 targets '
                             'entry +603.125 ms)')
    trials.add_argument('--timing-unbounded', action='store_true',
                        help='with --timing-trial, receive without experiment or hold cutoffs until peer QRT, '
                             'turn change, link loss or operator stop')


def _levels(text):
    if not re.fullmatch(r'\s*[1-4](?:\s*,\s*[1-4])*\s*', text):
        raise argparse.ArgumentTypeError('--pactor takes a nonempty comma list of 1-4')
    return sorted({int(part) for part in text.split(',')})


class _Given:
    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        namespace.pactor_given = dict(getattr(namespace, 'pactor_given', {}), **{self.dest: option_string})


def _track(air, before):
    for action in air._actions:
        if action not in before:
            action.__class__ = type(type(action).__name__, (_Given, type(action)), {})


def arguments(air):
    """What a PACTOR arm may vary."""
    before = set(air._actions)
    _arguments(air)
    _track(air, before)


def campaign_arguments(air):
    before = set(air._actions)
    _arguments(air)
    air.add_argument('--pactor', type=_levels, metavar='LEVELS',
                     help='allow these advertised PACTOR generations and select their mail presets')
    _track(air, before)


NEUTRAL_FLAGS = ('--pactor', '--mail-password-file', '--no-wait-greeting',
                 '--tx-drive', '--p1-drive', '--long-cycle', '--qrm-guard',
                 '--speed-up', '--call-hush', '--link-retries', '--longpath')


# Options PACTOR-3 mail refuses or would overwrite: what each is when nobody
# gives it, then any other value the preset itself flies.
OWN_CALL = dict(
    no_mail=(False,), pactor1_only=(False,), pactor2_only=(False,), unannounced=(False,),
    p4_link=(False,), after_connect=('arq',), after_robust=(None, 'p2'), setup_phase=('call',),
    control_placement=('audio-start',), changeover_p1_cs=(False,), p3_fallback=(False,),
    timing_trial=(None,), entry_timing_trial=(None,), timing_reply_delay=(None,),
    timing_unbounded=(False,), p1_level_digit=(1,), p1_supervisor=([],),
    entry_sl=(3, 1), traffic_sl=(1,), repeat_gear=(3, 0))
OWN_MODEM_WORDS = frozenset((
    '--pactor1-only', '--pactor2-only', '--pactor3-only', '--offer-pactor2', '--p2-mail', '--p4-link',
    '--p3-uninvited', '--decline-grant', '--message', '--listen-every', '--cycle', '--no-mail-fetch',
    '--p1-setup-phase', '--p3-changeover-p1-cs', '--p3-control-placement', '--p3-entry',
    '--p3-entry-delay', '--no-p3-entry-stagger', '--no-p3-entry-rise', '--no-p3-rise', '--p3-entry-sl',
    '--p3-traffic-sl', '--p3-repeat-gear', '--p3-timing-trial', '--p3-entry-timing-trial',
    '--p3-timing-reply-delay', '--p3-timing-unbounded'))
# What the PACTOR-1 and PACTOR-2 presets refuse as well.
HELD_MODEM_WORDS = OWN_MODEM_WORDS | {
    '--p1-grant-only', '--p1-act-on-grant', '--no-p3-fallback', '--p1-status-bits45'}
# Options that do nothing on a call that stays below PACTOR-3.
P3_OPTIONS = frozenset('''
    robust connect_fallback_after after_robust robust_call_text robust_p2_max robust_p2_marker_flag
    robust_p2_opening robust_p2_opening_cycles robust_p3_without_grant
    entry_sl changeover_answer p3_breakin_cs5 traffic_sl speed_up_after speed_policy p3_max_try
    p3_max_down p3_maxdown_hold repeat_gear p3_soft_combine p3_cs4_parity p3_repeat_bound
    p3_unread_after_gear p3_repeated_cs4 p3_tx_gear_hold control_instant p3_irs_reply_offset_ms
    p3_qrt_confirm long_cycle p3_observed_overlap_standdown p3_final_ack_overlap
    follow_offset keep_slots control_tail control_stagger control_phase crest_limit'''.split())


def _p3_options(args):
    """The options given that ask for something only a PACTOR-3 call has."""
    given = getattr(args, 'pactor_given', {})
    return [given[field] for field in sorted(P3_OPTIONS & set(given))
            if getattr(args, field, None) is not False]


def own_call(args, held=False):
    """Whether the operator's options shape a call no mail preset makes.

    `held`: the preset would be the PACTOR-1 or PACTOR-2 one."""
    given = getattr(args, 'pactor_given', {})
    for field, (unset, *flown) in OWN_CALL.items():
        value = getattr(args, field, unset)
        # Naming the usual value asks for it where the preset flies another.
        if value not in flown if value != unset else flown and field in given:
            return True
    if getattr(args, 'level', None) == 'p4-bench':
        return True
    words = [part for word in _said(args) for part in word.split('=', 1)]
    return (any(word in (HELD_MODEM_WORDS if held else OWN_MODEM_WORDS) for word in words)
            or any(pair[0] == '--connect' and pair[1] != 'robust'
                   or pair[0] == '--after-connect' and pair[1] != 'arq'
                   for pair in zip(words, words[1:])))


def fly_as(args, record):
    """Put a chosen preset on `args`. A station held to PACTOR-1 or PACTOR-2
    leaves robust calls unanswered, so unasked it gets an ordinary one."""
    setattr(args, f'p{record["level"]}_mail', True)
    if (record['by'] == 'default' and max(record['advertised'] or (3,)) < 3
            and getattr(args, 'robust', None) is None
            and getattr(args, 'connect_fallback_after', None) is None):
        args.robust = False


def generation(args, peer):
    """Choose from the operator's words, before a preset supplies any defaults."""
    allowed = getattr(args, 'pactor', None)
    named = [n for n in range(1, 5) if getattr(args, f'p{n}_mail', False)]
    advertised = peer.get('pactor_levels')
    top, asked = max(advertised or (3,)), _p3_options(args)
    default = not named and not own_call(args, held=top < 3 and not asked)
    if allowed is None and not named and not default:
        return None
    ceiling = next((n for n in (1, 2) if allowed is not None
                    and getattr(args, f'pactor{n}_only', False)), None)
    neutral = {flag[2:].replace('-', '_') for flag in NEUTRAL_FLAGS}
    given = getattr(args, 'pactor_given', {})
    shaped = [given[field] for field in sorted(set(given) - neutral)]
    words = iter(_said(args))
    for word in words:
        if word in ('--rig', '--radio') and next(words, None) is not None:
            continue
        if word.startswith(('--rig=', '--radio=')):
            continue
        shaped.append('--modem-arg')
        break
    warnings = []
    level = named[0] if len(named) == 1 else None
    by = 'operator'
    if allowed is not None and not shaped and not named and ceiling is None:
        overlap = set(advertised or ()).intersection(allowed)
        level = max(overlap) if overlap else min(allowed)
        by = 'advertisement' if overlap else 'fallback'
        if not overlap:
            reason = ('advertised PACTOR generations unknown' if advertised is None else
                      'no longer advertising an allowed PACTOR generation')
            warnings.append(f'{peer["id"]} {reason}; flying P{level} mail')
    else:
        if default:
            by, level = 'default', 3
            if top < 3 and asked:
                warnings.append(f'{peer["id"]} lists P{top} at most; flying P3 mail for '
                                + ', '.join(asked))
            elif top < 3:
                level = top
            if allowed is not None and level not in allowed:
                warnings.append(f'P{level} mail is outside --pactor ' + ','.join(map(str, allowed)))
        if allowed is not None and shaped:
            warnings.append('filter only; selection off: ' + ', '.join(dict.fromkeys(shaped)))
        if len(named) > 1:
            warnings.append('several PACTOR mail presets were named')
        elif level is not None and by == 'operator':
            if advertised is None:
                warnings.append(f'{peer["id"]} advertised PACTOR generations unknown; '
                                f'flying named P{level} mail')
            elif level not in advertised:
                warnings.append(f'{peer["id"]} does not advertise P{level}; flying named P{level} mail')
            if allowed is not None and level not in allowed:
                warnings.append(f'named P{level} mail is outside --pactor '
                                + ','.join(map(str, allowed)))
        if ceiling is not None:
            if advertised is None:
                warnings.append(f'{peer["id"]} advertised PACTOR generations unknown; '
                                f'flying with P{ceiling} ceiling')
            elif not set(advertised) & set(allowed) & set(range(1, ceiling + 1)):
                warnings.append(f'{peer["id"]} advertises no allowed PACTOR generation '
                                f'within the P{ceiling} ceiling')
    return dict(allowed=list(allowed) if allowed is not None else None,
                advertised=list(advertised) if advertised is not None else None,
                level=level, preset=f'--p{level}-mail' if level is not None else None,
                ceiling=ceiling, by=by, warning='; '.join(warnings) or None)


def choice(plan):
    """The kind of call, in the words an operator reads first."""
    made, record = plan['adjustments'], plan.get('generation') or {}
    level = next((n for n in (4, 3, 2, 1) if made.get(f'p{n}_mail')), None)
    if level is None:
        if made.get('connect') == 'longpath' and made.get('p4_link'):
            return 'PACTOR-4 longpath call without a mail preset'
        return 'PACTOR call without a mail preset, set by your options'
    said = f'PACTOR-{level} mail'
    if made.get('connect') == 'longpath':
        said += ', longpath call'
    if level > 2:
        cycles = [w for w in plan['command'] if w.rstrip('s') in ('--long-cycle', '--no-long-cycle')]
        said += ', long cycles' if cycles and cycles[-1].startswith('--long') else ', short cycles'
    if level == 3:
        said += ', confirmed close'
    if record.get('by') == 'default':
        advertised = record['advertised'] or ()
        if level < 3:
            said += ', the highest this station lists'
        elif 4 in advertised:
            said += ' (--p4-mail for PACTOR-4)'
    return said


def _without(words, *drop):
    """FLOWN minus named flags; a (flag, n) pair drops the flag and its n values."""
    taking = {d if isinstance(d, str) else d[0]: 0 if isinstance(d, str) else d[1] for d in drop}
    out, skip = [], 0
    for word in words:
        if skip:
            skip -= 1
        elif word in taking:
            skip = taking[word]
        else:
            out.append(word)
    return out


def _qrm_guard(args, default=True):
    """`--qrm-guard`, resolved: unset (None -- neither flag given) falls back to `default`."""
    value = getattr(args, 'qrm_guard', None)
    return default if value is None else value


def _said(args):
    """The operator's own launcher words, split as `arm.passthrough` splits them."""
    return [word for chunk in getattr(args, 'modem_arg', ()) for word in shlex.split(chunk)]


def robust_call(args):
    """Whether this call is robust: PACTOR-3 mail is unless --no-robust says otherwise."""
    if getattr(args, 'longpath', False):
        if (getattr(args, 'robust', None) or getattr(args, 'after_robust', None)
                or getattr(args, 'connect_fallback_after', None) is not None
                or getattr(args, 'after_connect', 'arq') == 'p1-robust'):
            raise ValueError('--longpath is an ordinary call, not a robust one')
        args.robust = False
    if getattr(args, 'robust', None) is None:
        # The P2 bridge reaches P3 without the P1 0x59A/SL1 entry.
        args.robust = bool(getattr(args, 'p3_mail', False))
    return args.robust


def mails(args):
    return not (getattr(args, 'no_mail', False) or getattr(args, 'timing_trial', None)
                or getattr(args, 'entry_timing_trial', None) or getattr(args, 'after_connect', 'arq') == 'listen')


def flags(peer, level, args, directory, send):
    """The launcher words between the shared head and the shared witness/force tail."""
    robust_call(args)
    # An explicit --tx-drive/--p1-drive wins; short of that, the chosen level's own
    # figure does, ahead of any hard-coded default.
    if getattr(args, 'selected_rig', station.RIG_NAME) == 'ft891' and not getattr(args, 'selected_audio', None):
        if args.tx_drive is None:
            args.tx_drive = level['tx_drive']
        if args.p1_drive is None:
            args.p1_drive = level['p1_drive']
    else:
        audio = getattr(args, 'selected_audio', None)
        preset = ('p4' if level.get('name') == 'p4-bench' or
                  any(getattr(args, flag, False) for flag in
                      ('p4_mail', 'p4_link')) else 'p3')
        sources = dict(tx_drive='operator', p1_drive='operator')
        if args.tx_drive is None:
            value = config.chain_drive(audio, preset)
            sources['tx_drive'] = 'station-toml' if value is not None else 'provisional-fallback'
            args.tx_drive = value if value is not None else config.ChainAudio().drive_for()
        if args.p1_drive is None:
            sources['p1_drive'] = ('station-toml' if getattr(audio, 'p1_drive', None) is not None
                                   else 'p1-share-default')
            args.p1_drive = config.chain_p1_share(audio)
        args.drive_sources = sources
    after_robust = _after_robust(args)
    p4_mail_preset = getattr(args, 'p4_mail', False)
    longpath = getattr(args, 'longpath', False)
    if getattr(args, 'p4_arm', None) and not p4_mail_preset:
        raise ValueError('--p4-arm requires --p4-mail')
    arm_name = getattr(args, 'p4_arm', None) or 'replica'
    arm_defaults = dict(P4_ARMS[arm_name][1]) if p4_mail_preset else {}
    residual = getattr(args, 'p4_answer_residual_ms', None)
    calibrated = getattr(getattr(args, 'selected_audio', None), 'p4_answer_residual_ms', 0)
    if p4_mail_preset and (residual is not None or arm_name == 'chain-b' or not calibrated):
        if residual is None:
            residual = (calibrated or P4_ANSWER_RESIDUAL_MS) + 20. * (arm_name == 'chain-b')
        arm_defaults['--p4-answer-residual-ms'] = str(float(residual))
    if p4_mail_preset:
        overrides = _arm_overrides(args, arm_name, arm_defaults)

    if getattr(args, 'long_cycle', None) is None:
        args.long_cycle = p4_mail_preset or bool(getattr(args, 'p3_mail', False))
    if p4_mail_preset:
        # The preset's own door into the P4 turn machine; everything else it
        # implies is resolved once `after_connect` is in scope, below.
        args.p4_link = True
    no_mail = getattr(args, 'no_mail', False)
    if no_mail and (send or p4_mail_preset or getattr(args, 'p2_mail', False)
                    or getattr(args, 'p3_mail', False) or args.p1_mail):
        raise ValueError('--no-mail drops the mail client; --send, --p1-mail, --p2-mail, '
                         '--p3-mail and --p4-mail all need it')
    p4_link = args.p4_link = getattr(args, 'p4_link', False) or after_robust == 'p4-robust'
    robust_parity = getattr(args, 'p4_robust_parity', None)
    if robust_parity is not None and not p4_link:
        raise ValueError('--p4-robust-parity requires --p4-link or --p4-mail or --after-robust p4-robust')
    p4_data = getattr(args, 'p4_data', None) or 'none'
    p4_train_policy = getattr(args, 'p4_train_policy', 'repeat')
    p4_word_render = getattr(args, 'p4_word_render', None)
    if p4_word_render is None and p4_mail_preset:
        p4_word_render = 'stock'
    if p4_word_render == 'stock' and not p4_link:
        raise ValueError('the selected --p4-word-render policy requires --p4-link or --p4-mail')
    p4_link_timeout = getattr(args, 'p4_link_timeout', None)
    p4_hold_cycles = getattr(args, 'p4_hold_cycles', None)
    if p4_hold_cycles is None:
        p4_hold_cycles = 16 if p4_mail_preset else 6
    p4_answer_offset = getattr(args, 'p4_answer_offset', None)
    if p4_answer_offset is None and not (p4_link and longpath):
        p4_answer_offset = ANSWER_S
    p4_breakin = getattr(args, 'p4_breakin', 'stock')
    if not p4_link and (p4_data != 'none'
                        or p4_link_timeout is not None or p4_hold_cycles != 6
                        or p4_answer_offset != ANSWER_S or p4_breakin != 'stock'
                        or p4_train_policy != 'repeat'
                        or getattr(args, 'p4_after_t27_normal_short', 'up') != 'up'
                        or getattr(args, 'p4_probe_t27_normal_short', False)):
        raise ValueError('P4 policy (--p4-train-policy and other P4 knobs) requires --p4-link or --p4-mail')
    supervisor = _supervisor_channel(args, send)
    if getattr(args, 'p2_mail', False):
        words, adjustments = _p2_mail_flags(level, args, directory, send)
        return words + _longpath(args, adjustments) + _call_hush(args, adjustments), adjustments
    words = list(FLOWN)
    hold = level.get('hold')
    if hold is not None:
        words[words.index('--hold') + 1] = str(hold)
    # Both spellings would reach the parser and the last would win, but the line
    # is the record of what flew: one waveform per line or the tape is scored
    # against a guess.
    if any(group[0] == '--p3-control-waveform' for group in mail_words(_said(args))):
        words = _without(words, ('--p3-control-waveform', 1))
    speed_up = getattr(args, 'speed_up', 'auto')
    words[words.index('--p3-speed-up') + 1] = speed_up
    for name, flag, default, low, high, always in (
            ('speed_up_after', '--p3-speed-up-after', ArqConfig.p3_speed_up_after, None, None, False),
            ('p3_max_try', '--p3-max-try', 2, 1, 9, True),
            ('p3_max_down', '--p3-max-down', ArqConfig.p3_max_down, 2, 30, True)):
        value = getattr(args, name, default)
        if low is not None and not low <= value <= high:
            raise ValueError(f'{flag} must be {low}..{high}')
        if always or value != default:
            words += [flag, str(value)]
    maxdown_hold = getattr(args, 'p3_maxdown_hold', ArqConfig.p3_maxdown_hold)
    if maxdown_hold != ArqConfig.p3_maxdown_hold:
        words += ['--p3-maxdown-hold', maxdown_hold]
    if getattr(args, 'p3_tx_gear_hold', False):
        words += ['--p3-tx-gear-hold']
    answer = getattr(args, 'changeover_answer', 'auto')
    if answer != 'auto':
        words += ['--p3-changeover-answer', answer]
    breakin_cs5 = getattr(args, 'p3_breakin_cs5', ArqConfig.p3_breakin_cs5)
    if breakin_cs5 != ArqConfig.p3_breakin_cs5:
        words += ['--p3-breakin-cs5', breakin_cs5]
    if getattr(args, 'p3_cs4_parity', ArqConfig.p3_cs4_parity):
        words += ['--p3-cs4-parity']
    else:
        words += ['--no-p3-cs4-parity']
    if not getattr(args, 'p3_soft_combine', ArqConfig.p3_soft_combine):
        words += ['--no-p3-soft-combine']
    if not getattr(args, 'p3_repeat_bound', True):
        words += ['--no-p3-repeat-bound']
    unread_after_gear = getattr(args, 'p3_unread_after_gear', ArqConfig.p3_unread_after_gear)
    if unread_after_gear != ArqConfig.p3_unread_after_gear:
        words += ['--p3-unread-after-gear', unread_after_gear]
    repeated_cs4 = getattr(args, 'p3_repeated_cs4', ArqConfig.p3_repeated_cs4)
    if repeated_cs4 != ArqConfig.p3_repeated_cs4:
        words += ['--p3-repeated-cs4', repeated_cs4]
    instant = getattr(args, 'control_instant', 'raster')
    if instant != 'raster':
        words += ['--p3-control-instant', instant]
    for name, default in (('p3_observed_overlap_standdown', 'off'),
                          ('p3_final_ack_overlap', 'observed')):
        value = getattr(args, name, default)
        if value != default:
            words += ['--' + name.replace('_', '-'), value]
    offset = getattr(args, 'p3_irs_reply_offset_ms', 0.0)
    if offset:
        words += ['--p3-irs-reply-offset-ms', f'short:{offset[0]:g},long:{offset[1]:g}'
                  if isinstance(offset, tuple) else f'{offset:g}']
    speed_policy = getattr(args, 'speed_policy', 'current')
    if speed_policy != 'current':
        words += ['--p3-speed-policy', speed_policy]
    link_retries = getattr(args, 'link_retries', None)
    if link_retries is not None:
        if link_retries < 1:
            raise ValueError('--link-retries must be a positive cycle count')
        words += ['--link-retries', str(link_retries)]
    timing_trial = getattr(args, 'timing_trial', None)
    entry_trial = getattr(args, 'entry_timing_trial', None)
    unbounded = getattr(args, 'timing_unbounded', False)
    reply_delay = getattr(args, 'timing_reply_delay', None)
    p3_mail = getattr(args, 'p3_mail', False)
    qrt_confirm = p3_mail or getattr(args, 'p3_qrt_confirm', False)
    if qrt_confirm:
        if not p3_mail:
            raise ValueError('--p3-qrt-confirm requires --p3-mail')
        words += ['--p3-qrt-confirm']
    if p3_mail:
        if (timing_trial or entry_trial or unbounded or reply_delay is not None
                or p4_link or args.unannounced
                or args.p1_mail or args.pactor1_only
                or args.changeover_p1_cs or args.p3_fallback
                or args.setup_phase != 'call'
                or args.control_placement != 'audio-start'):
            raise ValueError('--p3-mail requires the granted P3 profile '
                             'without timing trials or forced modes')
        words += ['--p3-mail']
        args.repeat_gear = 0
        args.entry_sl = args.traffic_sl = 1
        args.observe_after_link_down = False
    if reply_delay is not None and (timing_trial != 'B' or entry_trial):
        raise ValueError('--timing-reply-delay requires --timing-trial B')
    if unbounded and (not timing_trial or entry_trial):
        raise ValueError('--timing-unbounded requires --timing-trial A or B')
    if p4_mail_preset:
        if not longpath:
            if getattr(args, 'after_connect', 'arq') not in ('arq', 'p1-robust'):
                raise ValueError('--p4-mail requires --after-connect p1-robust')
            args.after_connect = 'p1-robust'
        if getattr(args, 'p4_data', None) is None:
            p4_data = args.p4_data = arm_defaults.get('--p4-data', 'long')
        if getattr(args, 'qrm_guard', None) is None:
            args.qrm_guard = False
    if p4_link:
        if (p4_link_timeout is not None and not 0 < p4_link_timeout < float('inf')
                or p4_hold_cycles < 0):
            raise ValueError('P4 link timeout must be positive and hold cycles nonnegative')
    after_connect = getattr(args, 'after_connect', 'arq')
    if after_connect == 'p1-robust' and not p4_link:
        raise ValueError('--after-connect p1-robust requires --p4-link')
    p4_entry = p4_link or after_robust == 'p4-robust'
    qrm_guard = _qrm_guard(args)
    if args.p4_opening is not None and not p4_entry:
        raise ValueError('--p4-opening requires --p4-link or --p4-mail or --after-robust p4-robust')
    if p4_entry:
        if (timing_trial or entry_trial or args.unannounced or args.p1_mail or args.pactor1_only
                or after_connect == 'listen'):
            raise ValueError('P4 opening conflicts with forced modes or P3 timing trials')
        timeout = args.p4_entry_timeout
        if not 0 < timeout <= 120:
            raise ValueError('--p4-entry-timeout must be positive and at most 120 seconds')
        values = _opening(args.p4_opening if args.p4_opening is not None else
                          '6,9,8' if after_robust == 'p4-robust' else '7,38')
        words = _without(words, ('--hold', 1), ('--p3-entry', 1), ('--p3-speed-up', 1), '--over')
        if p4_link:
            words.append('--p4-link')
        if p4_mail_preset and not args.robust and not longpath:
            words += ['--connect', 'normal']
        if p4_mail_preset or longpath:
            words = _without(words, ('--p1-status-bits45', 1))
            # k0003 CS1 -> v7; no stock tape makes twelve P1 requests an entry.
            words += ['--p1-status-bits45', '2']
        if p4_mail_preset or args.p4_opening is not None:
            words += ['--p4-opening', ','.join(map(str, values))]
        if p4_mail_preset or timeout != 20:
            words += ['--p4-entry-timeout', str(timeout)]
        if p4_link and (p4_mail_preset or args.p4_data is not None):
            words += ['--p4-data', p4_data]
        for flag, value, default in (
                ('--p4-link-timeout', p4_link_timeout, None),
                ('--p4-hold-cycles', p4_hold_cycles, 6),
                ('--p4-answer-offset', p4_answer_offset, None if longpath else ANSWER_S),
                ('--p4-breakin', p4_breakin, 'stock'),
                ('--p4-train-policy', p4_train_policy, 'repeat')):
            if p4_link and value is not None and (p4_mail_preset or value != default):
                words += [flag, str(value)]
        if p4_mail_preset:
            words += ['--p4-arm', arm_name]
            long_defaults = {'--p4-long-level': '3', '--p4-spug': 'queued', '--p4-iss-u27': 'repeat'}
            for flag in ('--p4-y27-first-body', '--p4-turn-entry'):
                if getattr(args, flag[2:].replace('-', '_'), None):
                    long_defaults[flag] = getattr(args, flag[2:].replace('-', '_'))
            for flag, value in (long_defaults | arm_defaults).items():
                if flag not in ('--p4-answer-offset', '--p4-data', '--p4-ladder-values'):
                    words += [flag, str(getattr(args, flag[2:].replace('-', '_'), None) or value)]
        ladder_values = getattr(args, 'p4_ladder_values', None)
        if ladder_values is None:
            ladder_values = arm_defaults.get('--p4-ladder-values')
        if ladder_values is not None:
            words += ['--p4-ladder-values', ladder_values]
        if p4_mail_preset:
            words += ['--p4-v53-hold', '24', '--p4-rx-scan', 'legacy']
        args.repeat_gear = 0
    if robust_parity is not None:
        words += ['--p4-robust-parity', robust_parity]
    if p4_link:
        words += ['--p4-after-t27-normal-short', getattr(args, 'p4_after_t27_normal_short', 'up')]
        if getattr(args, 'p4_probe_t27_normal_short', False):
            words += ['--p4-probe-t27-normal-short']
    if not getattr(args, 'p4_speed_ladder', True):
        words += ['--no-p4-speed-ladder']
    # Rule 4: a flight's opt-out must reach the default-on child.
    words += ['--p4-normal-long' if getattr(args, 'p4_normal_long', True)
              else '--no-p4-normal-long']
    if p4_word_render is not None:
        words += ['--p4-word-render', p4_word_render]
    robust = getattr(args, 'robust', False)
    fallback = getattr(args, 'connect_fallback_after', None)
    if fallback is not None and not robust:
        raise ValueError('--connect-fallback-after falls back FROM --robust')
    if robust:
        words += ['--connect', 'robust', '--after-robust', after_robust]
        if after_robust in ('p2', 'p3'):
            words += ['--robust-call-text', getattr(args, 'robust_call_text', 'pmc'),
                      '--robust-p2-max', str(max(1, getattr(args, 'robust_p2_max', 10)))]
            forced = getattr(args, 'robust_p3_without_grant', None)
            if forced is not None:
                words += ['--robust-p3-without-grant', str(max(1, forced))]
            words += ['--robust-p2-marker-flag', getattr(args, 'robust_p2_marker_flag', 'inverted'),
                      '--robust-p2-opening', getattr(args, 'robust_p2_opening', 'k9')]
            opening_cycles = getattr(args, 'robust_p2_opening_cycles', None)
            if opening_cycles is not None:
                words += ['--robust-p2-opening-cycles', str(opening_cycles)]
        if fallback is not None:
            if fallback < 1:
                raise ValueError('--connect-fallback-after counts unanswered calls')
            words += ['--connect-fallback-after', str(fallback)]
    if after_connect != 'arq':
        if send and not (after_connect == 'p1-robust' and p4_link):
            raise ValueError(f'--after-connect {after_connect} keys no data packet, '
                             'so it can carry no --send')
        words += ['--after-connect', after_connect]
        if after_connect == 'listen':
            cycles = getattr(args, 'after_connect_cycles', 6)
            if cycles < 1:
                raise ValueError('--after-connect-cycles reads at least one peer cycle')
            words += ['--after-connect-cycles', str(cycles)]
    if not qrm_guard:
        words.append('--no-qrm-guard')
    if timing_trial and entry_trial:
        raise ValueError('--entry-timing-trial and --timing-trial test separate phases')
    if timing_trial or entry_trial:
        if (args.unannounced or args.p1_mail or args.pactor1_only or send
                or args.long_cycle or getattr(args, 'longpath', False)
                or args.changeover_p1_cs or args.p3_fallback
                or args.control_placement != 'audio-start'
                or args.control_tail != 'off' or args.control_stagger != 'off'):
            raise ValueError('--timing-trial requires the granted P3 '
                             'audio-start profile without mail, alternate controls '
                             'or long cycles')
        args.repeat_gear = 0
        args.observe_after_link_down = False
        if not any(group[0] == '--p3-control-waveform' for group in mail_words(_said(args))):
            words[words.index('--p3-control-waveform') + 1] = 'historical'
        words = _without(words, ('--p3-speed-up', 1), ('--hold', 1))
        words += ['--p3-speed-up', 'hold', '--hold', '32',
                  '--p3-entry-timing-trial' if entry_trial else '--p3-timing-trial',
                  entry_trial or timing_trial]
        if unbounded:
            words.append('--p3-timing-unbounded')
        if reply_delay is not None:
            words += ['--p3-timing-reply-delay', str(reply_delay)]
    if args.unannounced and (args.p1_mail or args.pactor1_only):
        raise SystemExit('--unannounced goes up without asking; --p1-mail and '
                         '--pactor1-only forgo going up at all. Pick one.')
    if args.unannounced:
        # Dropping the grant flag alone leaves a mail arm with no door named, and
        # `onair._arm_defaults` then holds it in PACTOR-1: three arms flew that way
        # on 2026-09-17 and one keyed no entry packet at all.
        words = _without(words, '--p1-grant-only', ('--p1-status-bits45', 1))
        words.append('--p3-uninvited')
    if args.p1_mail:
        args.pactor1_only = True
    if args.pactor1_only:
        # The modem zeroes the announce bits itself for a PACTOR-1 mail arm, but only
        # where the flag was left unset. Hard-coding them here advertised an upgrade
        # this arm then declines, and WS8EOC answered the advertisement with a grant.
        words = _without(words, '--p1-grant-only', ('--p1-status-bits45', 1))
        words.append('--pactor1-only')
    if getattr(args, 'pactor2_only', False):
        if args.unannounced or args.pactor1_only:
            raise ValueError('--pactor2-only sets its own announcement and ceiling; '
                             'drop --unannounced and --pactor1-only')
        words = _without(words, '--p1-grant-only', ('--p1-status-bits45', 1))
        words.append('--pactor2-only')
    if args.setup_phase != 'call':
        words = _without(words, ('--p1-setup-phase', 1)) + ['--p1-setup-phase', args.setup_phase]
    words += ['--tx-drive', f'{args.tx_drive:g}', '--p1-drive', f'{args.p1_drive:g}']
    for flag, watts in (('--p1-watts', level['p1_watts']), ('--p3-watts', level['p3_watts'])):
        if watts is not None:
            words += [flag, f'{watts:g}']
    control_phase = getattr(args, 'control_phase', 'axis')
    crest_limit = getattr(args, 'crest_limit', 'off')
    if not p4_entry:
        words += ['--p3-follow-offset', args.follow_offset,
                  '--p3-entry-sl', str(args.entry_sl),
                  '--p3-traffic-sl', str(args.traffic_sl),
                  '--p3-repeat-gear', str(args.repeat_gear),
                  '--p3-keep-slots', args.keep_slots,
                  '--p3-control-placement', args.control_placement,
                  '--long-cycle' if args.long_cycle else '--no-long-cycle']
        for flag, value in (('--p3-control-tail', args.control_tail),
                            ('--p3-control-stagger', args.control_stagger)):
            if value != 'off':
                words += [flag, value]
        if control_phase != 'axis':
            words += ['--p3-control-phase', control_phase]
        if crest_limit != 'off':
            try:
                db = float(crest_limit)
            except ValueError:
                db = 0.0
            if db <= 0:
                raise ValueError('--crest-limit takes off or a positive dB target')
            words += ['--p3-crest-limit', f'{db:g}']
        if args.changeover_p1_cs:
            words.append('--p3-changeover-p1-cs')
    else:
        words.append('--long-cycle' if args.long_cycle else '--no-long-cycle')
    if not args.p3_fallback and not getattr(args, 'pactor2_only', False):
        words += ['--no-p3-fallback']
    # The flag defers our break-in until the mail client has a reply, and the mail
    # client cannot have a reply until we break in: VE3KPG 2026-09-18 keyed 19
    # empty SL1 packets at a gateway that acknowledged nine of them while the
    # banner it was holding had nowhere to go. Forward the explicit override
    # so the P3 mail preset cannot restore its default greeting wait.
    if mails(args):
        words += _mail_flags(args, directory)
    if send:
        words += send_flags(send)
    if any(group[0] == '--mail-fetch' for group in mail_words(words)):
        words += _password_flags(args)
    words += supervisor
    if args.observe_after_link_down and not p4_entry:
        words += ['--observe-after-link-down']
    adjustments = dict(follow_offset=args.follow_offset, entry_sl=args.entry_sl,
                       traffic_sl=args.traffic_sl,
                       repeat_gear=args.repeat_gear, keep_slots=args.keep_slots,
                       control_placement=args.control_placement,
                       control_tail=args.control_tail,
                       control_stagger=args.control_stagger,
                       control_phase=control_phase,
                       crest_limit=crest_limit,
                       changeover_p1_cs=args.changeover_p1_cs,
                       long_cycle=args.long_cycle, p3_fallback=args.p3_fallback,
                       pactor1_only=args.pactor1_only, setup_phase=args.setup_phase,
                       p1_mail=args.p1_mail, unannounced=args.unannounced,
                       tx_drive=args.tx_drive, p1_drive=args.p1_drive,
                       mail='none' if no_mail else _mail_action(words, send),
                       send_file=([str(p) for p in send] if isinstance(send, list) else str(send)) if send else None,
                       observe_after_link_down=args.observe_after_link_down)
    if link_retries is not None:
        adjustments['link_retries'] = link_retries
    words += _longpath(args, adjustments) + _call_hush(args, adjustments)
    adjustments['p3_max_try'] = getattr(args, 'p3_max_try', 2)
    adjustments['p3_max_down'] = getattr(args, 'p3_max_down', ArqConfig.p3_max_down)
    adjustments['p3_maxdown_hold'] = getattr(args, 'p3_maxdown_hold', ArqConfig.p3_maxdown_hold)
    adjustments['speed_policy'] = speed_policy
    if qrt_confirm:
        adjustments['p3_qrt_confirm'] = True
    if getattr(args, 'p3_tx_gear_hold', False):
        adjustments['p3_tx_gear_hold'] = True
    adjustments['p3_cs4_parity'] = getattr(args, 'p3_cs4_parity', ArqConfig.p3_cs4_parity)
    adjustments['p3_soft_combine'] = getattr(args, 'p3_soft_combine', ArqConfig.p3_soft_combine)
    if not getattr(args, 'p3_repeat_bound', True):
        adjustments['p3_repeat_bound'] = False
    adjustments['p3_repeated_cs4'] = getattr(args, 'p3_repeated_cs4', ArqConfig.p3_repeated_cs4)
    adjustments['p3_unread_after_gear'] = getattr(args, 'p3_unread_after_gear', ArqConfig.p3_unread_after_gear)
    adjustments['p3_breakin_cs5'] = getattr(args, 'p3_breakin_cs5', ArqConfig.p3_breakin_cs5)
    if getattr(args, 'p3_irs_reply_offset_ms', 0.0):
        adjustments['p3_irs_reply_offset_ms'] = args.p3_irs_reply_offset_ms
    if supervisor:
        adjustments.update(p1_level_digit=args.p1_level_digit,
                           p1_supervisor=list(args.p1_supervisor),
                           p1_supervisor_every=args.p1_supervisor_every)
    if timing_trial:
        adjustments.update(timing_trial=timing_trial, mail='none', speed_up='hold',
                           timing_unbounded=unbounded,
                           trial_reply_opportunities=None if unbounded else 12,
                           trial_seconds=None if unbounded else 20,
                           trial_ordinary_fields=None if unbounded else 3,
                           hold_unbounded=unbounded)
        if reply_delay is not None:
            adjustments.update(timing_reply_delay_ms=reply_delay,
                               target_entry_rotation_ms=600+reply_delay)
    if p3_mail:
        adjustments.update(p3_mail=True, speed_up=speed_up,
                           initial_reply_rotation_ms=603.125,
                           mail_wait_greeting='--mail-wait-greeting' in words)
    if entry_trial:
        adjustments.update(entry_timing_trial=entry_trial, mail='none', speed_up='hold',
                           entry_delay_ms=0 if entry_trial == 'A' else 4.875,
                           trial_seconds_from_first_entry=20)
    if p4_entry:
        adjustments.update(p4_entry=True, p4_entry_timeout=timeout, p4_opening=list(values),
                           qrm_guard=qrm_guard, observe_after_link_down=False)
        if p4_link:
            adjustments.update(p4_link=True, p4_data=p4_data,
                               p4_link_timeout=p4_link_timeout, p4_hold_cycles=p4_hold_cycles,
                               p4_answer_offset=p4_answer_offset, p4_breakin=p4_breakin)
        if p4_mail_preset:
            adjustments.update(p4_mail=True, p4_arm=arm_name, p4_arm_overrides=overrides,
                               p4_default_residual=not calibrated and '--p4-answer-residual-ms' not in overrides,
                               p4_arm_purpose=P4_ARMS[arm_name][0])
    elif not qrm_guard:
        adjustments['qrm_guard'] = False
    adjustments['p4_after_t27_normal_short'] = getattr(args, 'p4_after_t27_normal_short', 'up')
    adjustments['p4_probe_t27_normal_short'] = getattr(args, 'p4_probe_t27_normal_short', False)
    adjustments['p4_speed_ladder'] = getattr(args, 'p4_speed_ladder', True)
    if getattr(args, 'p4_normal_long', False):
        adjustments['p4_normal_long'] = True
    if p4_word_render is not None:
        adjustments['p4_word_render'] = p4_word_render
    if robust:
        adjustments.update(connect='robust', after_robust=after_robust,
                           robust_calls=int(words[words.index("--retries")+1]), call_hush=getattr(args, 'call_hush', None))
        if after_robust in ('p2', 'p3'):
            adjustments.update(robust_call_text=getattr(args, 'robust_call_text', 'pmc'),
                               robust_p2_max=max(1, getattr(args, 'robust_p2_max', 10)))
            if getattr(args, 'robust_p3_without_grant', None) is not None:
                adjustments['robust_p3_forced'] = max(1, args.robust_p3_without_grant)
            adjustments.update(robust_p2_marker_flag=getattr(args, 'robust_p2_marker_flag', 'inverted'),
                               robust_p2_opening=getattr(args, 'robust_p2_opening', 'k9'))
            if getattr(args, 'robust_p2_opening_cycles', None) is not None:
                adjustments['robust_p2_opening_cycles'] = args.robust_p2_opening_cycles
        if fallback is not None:
            adjustments['connect_fallback_after'] = fallback
    if after_connect != 'arq' and not (after_connect == 'p1-robust' and p4_link):
        adjustments.update(after_connect=after_connect, mail='none')
        if after_connect == 'listen':
            adjustments['after_connect_cycles'] = cycles
    if p4_entry:
        from hfmodem.shrike.onair import build_parser
        actions = build_parser()._option_string_actions
        filtered = []
        i = 0
        while i < len(words):
            word = words[i]
            if word.startswith('--p3-'):
                action = actions[word]
                i += 1 if action.nargs == 0 else 2
            else:
                filtered.append(word)
                i += 1
        words = filtered
    return words, adjustments


def _longpath(args, adjustments):
    if not getattr(args, 'longpath', False):
        return []
    adjustments['connect'] = 'longpath'
    return ['--connect', 'longpath']


def suggest_longpath(plan):
    """The line for a station too far for the ordinary cycle, or None."""
    from hfmodem.core.locator import grid_miles

    peer, made = plan['peer'], plan['adjustments']
    if made.get('after_connect') or made.get('timing_trial') or made.get('entry_timing_trial'):
        return None
    miles = roster.distance_km(peer) / 1.609344
    if miles == float('inf') and peer.get('grid'):
        miles = grid_miles(station.station_grid(plan), peer['grid'])
    return suggestion(plan['call'], miles, made.get('connect'), option='--longpath')


def _call_hush(args, adjustments):
    hush = getattr(args, 'call_hush', None)
    if hush is None:
        return []
    try:
        calls, quiet = (int(v) for v in hush.split(','))
    except ValueError:
        raise ValueError('--call-hush takes N,M, e.g. 4,6') from None
    if calls < 1 or quiet < 1:
        raise ValueError('--call-hush takes two positive counts')
    adjustments['call_hush'] = f'{calls},{quiet}'
    return ['--call-hush', f'{calls},{quiet}']


def _supervisor_channel(args, send):
    """The supervisor-channel words: a sense arm's, so nothing that carries mail
    or keys PACTOR-4 rides with them."""
    digit = getattr(args, 'p1_level_digit', 1)
    blocks = getattr(args, 'p1_supervisor', None) or []
    every = getattr(args, 'p1_supervisor_every', 3)
    if digit == 1 and not blocks:
        return []
    beside = [flag for flag, on in (
        ('--send', send),
        ('--p1-mail', getattr(args, 'p1_mail', False)),
        ('--p2-mail', getattr(args, 'p2_mail', False)),
        ('--p3-mail', getattr(args, 'p3_mail', False)),
        ('--p4-mail', getattr(args, 'p4_mail', False)),
        ('--p4-link', getattr(args, 'p4_link', False)),
    ) if on]
    if beside:
        raise ValueError('--p1-level-digit and --p1-supervisor sound the supervisor '
                         f'channel on a sense arm; not with {", ".join(beside)}')
    if every < 1:
        raise ValueError('--p1-supervisor-every counts acknowledged packets: 1 or more')
    for block in blocks:
        supervisor_block(block)
    words = ['--p1-level-digit', str(digit)] if digit != 1 else []
    if blocks:
        words += ['--p1-supervisor', *blocks, '--p1-supervisor-every', str(every)]
    return words


def _after_robust(args):
    """`--after-robust` resolved, with the probe it implies set up on `args`."""
    after = getattr(args, 'after_robust', None)
    if after is None:
        if getattr(args, 'robust', False):
            # The P2 bridge grants P3. Its entry must not be replaced by the
            # P1/P4 opening selected by the P4 preset (K4MSU 2026-12-05).
            p4 = getattr(args, 'p4_mail', False) or getattr(args, 'p4_link', False)
            after = 'p4-robust' if p4 else 'p2'
        args.after_robust = after
        return after
    if not getattr(args, 'robust', False):
        raise ValueError(f'--after-robust {after} follows a robust answer; --robust draws one')
    if after == 'p3':
        closed = next((flag for flag in ('pactor1_only', 'p1_mail', 'p2_mail')
                       if getattr(args, flag, False)), None)
        if closed:
            raise ValueError(f"--after-robust p3 keys a PACTOR-3 entry packet, which "
                             f"--{closed.replace('_', '-')} rules out")
    return after


def _opening(text):
    from hfmodem.shrike.onair import _opening_values
    try:
        return _opening_values(text)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(str(exc)) from None


def _p2_mail_flags(level, args, directory, send):
    """A level-2 mail arm does not inherit the assessed P3 entry experiments."""
    incompatible = ('p1_mail', 'p3_mail', 'pactor1_only', 'unannounced',
                    'p4_link', 'p4_mail', 'timing_trial', 'entry_timing_trial',
                    'timing_unbounded', 'p3_qrt_confirm', 'p3_tx_gear_hold',
                    'changeover_p1_cs')
    if (any(getattr(args, name, False) for name in incompatible)
            or getattr(args, 'timing_reply_delay', None) is not None
            or args.setup_phase != 'call'
            or args.control_placement != 'audio-start'
            or args.control_tail != 'off' or args.control_stagger != 'off'):
        raise ValueError('--p2-mail requires the P2 mail profile without P1/P3/P4 '
                         'presets, timing trials or alternate controls')
    words = ['--retries', '20', '--max-cycles', '32', '--hold', '96',
             '--p2-mail', '--announce-lower',
             '--p3-speed-up', args.speed_up,
             '--tx-drive', f'{args.tx_drive:g}', '--p1-drive', f'{args.p1_drive:g}',
             '--long-cycle' if args.long_cycle else '--no-long-cycle']
    words += _mail_flags(args, directory)
    if '--mail-fetch' in words:
        words += _password_flags(args)
    for flag, watts in (('--p1-watts', level['p1_watts']), ('--p3-watts', level['p3_watts'])):
        if watts is not None:
            words += [flag, f'{watts:g}']
    retries = getattr(args, 'link_retries', None)
    if retries is not None:
        if retries < 1:
            raise ValueError('--link-retries must be a positive cycle count')
        words += ['--link-retries', str(retries)]
    if not _qrm_guard(args):
        words.append('--no-qrm-guard')
    if send:
        words += send_flags(send)
    return words, dict(p2_mail=True, max_pactor_level=2,
                       p1_status_bits45=1, p1_entry_response='0x6A9',
                       entry_sl=1, max_speed_level=3, setup_phase='call',
                       speed_up=args.speed_up,
                       long_cycle=args.long_cycle, link_retries=retries,
                       tx_drive=args.tx_drive, p1_drive=args.p1_drive,
                       qrm_guard=_qrm_guard(args),
                       mail=_mail_action(words, send),
                       send_file=([str(p) for p in send] if isinstance(send, list) else str(send)) if send else None,
                       mail_wait_greeting='--mail-wait-greeting' in words,
                       observe_after_link_down=False)


# WHAT IS ON THE CHANNEL, WITH TODAY'S INSTRUMENT, WHICH IS THE WRONG ONE.
#
# `sense_channel` measures energy and shape in the band the emission would fill.
# It reads an empty window as occupancy -- one with nothing in it has measured
# 2258 Hz against a real PACTOR-3 reception at 1344 Hz -- and on a good night it
# pegs on traffic nowhere near the station being called. What it cannot do at all
# is say WHO is there, which is the only question a campaign has: a gateway in a
# session will not answer, and a free one answers under other traffic.
#
# So it answers `is_target` with None and `confidence` with 0.0, and says so in
# its own detail line. The one exception is real: a Free Signal carries an
# eight-character ident behind a CRC-16 and the sense demands two bursts agreeing
# before it reports one, so exit 5 names a station and means it.
#
# rig.sh's exit codes: 0 clear, 1 busy, 2 deaf, 3 the wait ran out, 5 a host on
# the channel with no link in progress.
INSTRUMENT = 'energy sense, tools/lib/rig.sh'
# `core.busy.WINDOW_S`. The dwell a scan asks for cannot be honoured below this:
# the shell sense reads one fixed window, and its only other setting is a pounce
# that wants three clear 3 s windows in a row. A 2 s read at each stop is one of
# the things the decode assessor behind this same seam buys.
WINDOW_S = 8.0
CANNOT_SAY = 'energy and shape only'
HOST_FREE = ROOT / 'logs/sense/host-free'
SENSE_MEANING = {
    0: (False, 'nothing above the threshold in the band this emission would fill'),
    1: (True, 'something is in the band; ' + CANNOT_SAY),
    2: (None, 'the receiver delivered nothing to judge -- the station is deaf, '
              'and the launcher will refuse to key'),
    3: (True, 'still occupied when the wait ran out; ' + CANNOT_SAY),
}


def assess(mode, peer, dwell_s=WINDOW_S):
    """Tune to the channel, read one window, and report what little it can tell.

    Never a wait. A scan spends its time across frequency rather than sitting on
    one dial, and the launcher does its own sensing at key-down, so a budget spent
    here would be spent twice.
    """
    short = f' (a {dwell_s:g}s dwell was asked for; this instrument reads {WINDOW_S:g}s)' \
        if dwell_s < WINDOW_S else ''
    try:
        heard = claim.assess('assessment', peer['dial_hz'], 'pactor',
                             env=dict(CAT_PORT=station.CAT_PORT, DXCALL=peer['call']))
    except (subprocess.SubprocessError, OSError) as trouble:
        return Assessment(occupied=None, instrument=INSTRUMENT,
                          detail=f'the sense did not run ({type(trouble).__name__}); '
                                 'the launcher gate still decides at key-down')
    refusal = heard.stderr.partition('!! ')[2].strip()
    if refusal:
        return Assessment(occupied=None, instrument=INSTRUMENT, detail=f'the channel was not read: {refusal}')
    said = [line.strip() for line in heard.stdout.splitlines() if line.strip()]
    detail = said[-1] if said else heard.stderr.strip()
    if heard.returncode == 5 and HOST_FREE.is_file():
        ident = HOST_FREE.read_text().split()[0]
        return Assessment(occupied=True, occupant=f'{ident}, no link in progress',
                          is_target=ident.upper() == peer['call'].upper(), inviting=True,
                          confidence=0.9, instrument=INSTRUMENT, spent_s=WINDOW_S,
                          detail=f'{ident} is inviting a call ({detail})')
    occupied, meaning = SENSE_MEANING.get(heard.returncode,
                                          (None, f'unexpected exit {heard.returncode}'))
    return Assessment(occupied=occupied, instrument=INSTRUMENT, spent_s=WINDOW_S,
                      detail=meaning + short + (f' -- {detail}' if detail else ''))


# DID WE KEY, AND DID ANYTHING COME BACK. Two readings out of the arm's own
# transcript, and neither is an inference.
#
# `TRANSMIT ARMED` is printed where the transmitter is armed, which is past the
# occupancy gate: across the 57 arms flown by the console this one supersedes, no
# transcript refused at the gate carries it and every transcript that keyed does.
# So its absence is "never attempted" and nothing else has to be enumerated.
#
# `control signals decoded N` is the count the arm itself prints at teardown. The
# milestone reader is not used for this: it reads the transcript for phrases and
# has been shown to under-report, and a station dropped from an elimination
# campaign on a missed phrase is a station that never gets called again.
KEYED = re.compile(r'TRANSMIT ARMED')
DECODED = re.compile(r'^control signals decoded (\d+)', re.M)


def robust_observations(directory):
    """Read only the modem's final observations, independent of capture paths."""
    path = Path(directory) / 'arm.log'
    text = path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''
    rows = re.findall(r'^\[robust result\] (.+)$', text, re.M)
    if not rows:
        return {}
    try:
        data = json.loads(rows[-1])
    except json.JSONDecodeError:
        return {}  # An interrupted modem may leave its final line incomplete.
    return dict(robust_answer=data.get('answer'), robust_bridge=data,
                robust_calls_sent=data.get('robust_calls', 0))


def outcome(mode, record, code):
    """Which of the three this arm was. The transcript decides; the exit code does not."""
    log = Path(record['directory']) / 'arm.log'
    text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
    if not KEYED.search(text):
        return NOT_ATTEMPTED
    if ROBUST_ANSWER.search(text):
        return ANSWERED
    decoded = DECODED.search(text)
    # `experiment`, not `p4_chirp_counter`: every arm this ever flew, before and
    # after that flag was named, recorded this same string.
    if (record.get('adjustments') or {}).get('experiment') == 'grant-chirp-counter-v2':
        decoded = re.search(r'session ended: [^\n]*; (\d+) controls decoded before probe takeover', text)
    return ANSWERED if decoded and int(decoded.group(1)) else NO_REPLY


# WHAT THE ARM ITSELF SAID IT DID, past the rung it reached. Every pattern here
# reads a line the arm prints at teardown or a line it prints where the thing
# happened; none of them measures anything and none infers. The phrases handed
# back quote the transcript, so an operator reading the report and the log side
# by side sees the same words in both.
HELD = re.compile(r'the peer answered \d+ held cycles \([^)]+\)'
                  r'(?: and never alternated|, alternating \d+ times)')
ALTERNATED = re.compile(r'the peer never alternated its acknowledgement \([^)]*\)')
PACKETS = re.compile(r'^packet counters sent: (.+)$', re.M)
COUNTER = re.compile(r'#(\d+)')
DECODED_FULL = re.compile(r'^control signals decoded (\d+) \(([^)]*)\)', re.M)
NULL = re.compile(r'^connect candidates: (.+?) -- ', re.M)
UPGRADED = re.compile(r'link upgraded to PACTOR-3(?: at SL\d+)?(?: ([^\n]+))?')
GRANT = re.compile(r'0x59A')
MAIL_MOVED = re.compile(r'^mail: (?:received|wrote|accepted) .+$', re.M)
MAIL_STAGE = re.compile(r'^mail: stage (.+)$', re.M)
# The one refusal a gateway states outright, read out of the gateway's own words
# rather than out of a waveform. WS8EOC and VE3KPG both hung up on 09-17 with
# "This RMS channel (<call>) is set to only accept Pactor levels above 2 -
# Disconnecting", and it names the CHANNEL rather than the station or the
# software, so it is a sysop setting on that frequency and not a property of a
# Trimode build. Matched against what `spoken` gathered, so a refusal that came
# after the banner still finds it.
LEVEL_POLICY = re.compile(r'accept Pactor levels above (\d)', re.I)

# THE OBSERVATIONS THAT BECOME FINDINGS. An occupied answer slot, a receiver
# that cannot carry the arm, a transmit slot lost to a missed deadline, and an
# onset the arm could not attribute -- unexplained behaviour is a finding in its
# own right, so a report that drops it is the wrong report.
#
# PTT LEAD SHORT is deliberately not here. It fired on 374 lines of this corpus
# and is a property of this rig rather than of any contact; `view.py` already
# states it once and counts it, and a campaign report that led with it would
# bury the three that matter.
ANOMALIES = (
    ('an answer slot stood above the session\'s own floor and no reader took any of it',
     re.compile(r'!! ANSWER SLOT OCCUPIED')),
    ('a transmit slot was lost to a missed deadline', re.compile(r'SLOT \d+ IS GONE')),
    ('a changeover the arm would not place', re.compile(r'!! CHANGEOVER NOT PLACED')),
    ('a PACTOR-3 reply held back for want of a fresh packet clock',
     re.compile(r'!! P3 REPLY CLOCK')),
    ('an answer the arm could not attribute -- onset by energy alone',
     re.compile(r'onset by energy .*unattributed')),
    ('the receiver was clipping; an answer would have arrived undecodable',
     re.compile(r'-> CLIPPING')),
    ('the receive level could not carry the arm', re.compile(r'receive level cannot carry')),
    ('samples the converter timestamped and the arm never received',
     re.compile(r'CAPTURE LOSS')),
    ('the witness could not be registered, so silence in it is not the peer\'s',
     re.compile(r'WITNESS UNALIGNED|WITNESS UNREGISTERED|WITNESS DEAF|!! NO WITNESS')),
)


def counters(said):
    """The distinct packet counters that went out, and whether more than one did.

    "did we get more than one data packet" is this line and nothing else: the arm
    prints what it sent against what was acknowledged, and a counter that never
    left #1 is a session that repeated one packet however many times it keyed.
    """
    seen = list(dict.fromkeys(COUNTER.findall(said)))
    if not seen:
        return ''
    return (f' -- the counter reached #{max(seen, key=int)}' if len(seen) > 1 else
            f' -- the counter never advanced past #{seen[0]}')


def readout(mode, record, text):
    """What one PACTOR arm did, in the arm's own words, with the limits on each figure."""
    reached = (record.get('verdict') or {}).get('reached') or []
    said = record.get('adjustments') or {}
    did, caveats = [], []
    if identification := re.search(r'^P4 identification: (.+)$', text, re.M):
        did.append(identification.group(1))
    if ended := re.search(r'!! robust setup ended: (.+?); words seen', text):
        did.append(f'robust call answered; {ended[1]}')
    elif 'PACTOR-2 -> PACTOR-3' in text:
        did.append('P2 bridge reached P3 entry')
    for pattern in (ALTERNATED, HELD):
        if found := pattern.search(text):
            did.append(found.group(0))
            break
    if packets := PACKETS.search(text):
        did.append(f'packet counters sent: {packets.group(1)}{counters(packets.group(1))}')
    if decoded := DECODED_FULL.search(text):
        did.append(f'control signals decoded {decoded.group(1)} ({decoded.group(2)})')
        # THE NULL GOES BESIDE THE COUNT, not into a footnote. A bare count reads
        # as evidence about the channel, and the arm has already worked out what
        # chance alone gives on the same windows.
        if (null := NULL.search(text)) and int(decoded.group(1)):
            did.append(f'and the arm\'s own null beside it: {null.group(1)}')
            caveats.append(('a control-signal count on its own',
                            'read it against the null beside it, which the arm computes on '
                            'the same windows'))
        if not UPGRADED.search(text):
            caveats.append((f'{decoded.group(2).split(", ")[-1]} in that count',
                            'the PACTOR-3 control reader only runs inside a PACTOR-3 link and '
                            'this arm never entered one'))
    if upgraded := UPGRADED.search(text):
        did.append(f"the link upgraded to PACTOR-3 {upgraded.group(1) or ''}".rstrip())
    if 'link upgraded to PACTOR-2' in text:
        did.append('the link entered PACTOR-2')
    if said.get('p2_mail'):
        caveats.append(('PACTOR-2 mail is experimental',
                        'transmit speed is capped at SL3'))
    crossed = ''
    if moved := MAIL_MOVED.search(text):
        crossed = moved.group(0)
    elif stage := MAIL_STAGE.search(text):
        crossed = f'nothing moved; the mail client stopped at {stage.group(1)}'
    spoke = spoken(text)
    if said.get('experiment') == 'grant-chirp-counter-v2':
        if result := re.search(r'^P4 experiment: .+$', text, re.M):
            did.append(result.group(0))
        crossed = 'no mail transferred; P4 setup/counter experiment only'
        caveats.append(('the counter changed deliberately',
                        'it was an experimental stimulus'))
    suggests = ''
    if refused := LEVEL_POLICY.search(spoke):
        suggests = (f'the gateway refused in its own words -- it takes only Pactor levels '
                    f'above {refused.group(1)} -- so a PACTOR-1 session is not served on this '
                    'channel however it is flown, and only a pass that is already upgraded '
                    'when the mail client speaks can be')
    elif said.get('pactor1_only') and GRANT.search(text):
        suggests = ('this arm flew --pactor1-only and the peer sent 0x59A; an arm without '
                    'it is what puts that grant to the test.')
    elif any(pattern.search(text) for phrase, pattern in ANOMALIES[-3:-1]):
        suggests = 'set the codec gain before another arm here; the receive level was the fault.'
    return Readout(
        rung=highest(mode, reached), did=tuple(did), crossed=crossed, suggests=suggests,
        said=spoke,
        anomalies=tuple((many, what) for what, pattern in ANOMALIES
                        if (many := len(pattern.findall(text)))),
        caveats=tuple(caveats))


def _mail_action(words, send):
    if '--mail-radiopost' in words:
        return 'exchange'
    return 'send' if send else 'fetch-only'


def _mail_flags(args, directory):
    if getattr(args, 'mail_system', None) == 'rp':
        return mailsystem.post_flags(args) + ['--no-mail-wait-greeting']
    return ['--mail-fetch', '--no-mail-wait-greeting' if args.no_wait_greeting else '--mail-wait-greeting',
            '--mail-sid', args.client_sid, '--mail-out', str(directory / 'mail')]


def _password_flags(args):
    named = getattr(args, 'mail_password_file', None)
    if not named and not os.environ.get('WINLINK_PASSWORD') and not os.environ.get('WINLINK_PASSWORD_FILE'):
        named = config.password_file()
    return ['--mail-password-file', str(Path(named).expanduser())] if named else []


def ready(mode, plan):
    from contextlib import nullcontext
    from .station import winlink_password
    groups = list(mail_words(plan['command']))
    if not any(group[0] == '--mail-fetch' for group in groups):
        return nullcontext()
    named = None
    for group in groups:
        flag, separator, value = group[0].partition('=')
        if flag == '--mail-password-file':
            named = value if separator else group[1]
            break
    return winlink_password(named)


PROFILE = Mode(
    name='pactor',
    launcher='pactor',
    # `onair.sh pactor` runs `python -m hfmodem.shrike.onair`, and that import is
    # the whole of what this arm resolves out of the candidate.
    entry=('hfmodem.shrike.onair',),
    bands=(160, 80, 60, 40, 30, 20, 17, 15, 12, 10),
    levels=LEVELS,
    phases=('p1_watts', 'p3_watts'),
    drives=('tx_drive', 'p1_drive'),
    authorised_watts=AUTHORISED_WATTS,
    flags=flags,
    ready=ready,
    arguments=arguments,
    campaign_arguments=campaign_arguments,
    milestones=MILESTONES,
    assess=assess,
    dwell_floor_s=WINDOW_S,
    outcome=outcome,
    readout=readout,
    mails=mails,
)
