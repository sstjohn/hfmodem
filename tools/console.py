# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""usage: hfmodem console COMMAND [options]   (tools/console in a source checkout)

COMMAND --help lists every option.
MODE is pactor, vara, ardop, rpr, mercury, data2g, aether, ion, ohf2800,
modem73 or sabir.
With --dry-run a command prints its plan and sends nothing; put --execute in its
place to send. Chat takes --dry-run too, and sends without --execute.

Start here
  setup                    set up the radio, audio and callsign; sends nothing
  wl mail                  pick a gateway for Winlink mail, step by step
  rp mail                  show the RadioPost inbox and queue
  peers refresh            fetch the stations on the air now
  computer                 which modes this computer is probably fast enough
                           for; needs no radio and sends nothing

Listen
  monitor                  decode every mode on the rig's dial; never sends
  monitor --freq 7104      set the dial first, in kHz
  monitor --kiwi HOST --freq 7104
                           listen through a remote KiwiSDR receiver
  monitor --wav FILE       decode a recording
  monitor --arm NAME       decode the recording of one of our own calls
  MODE monitor             decode one mode only; monitor pactor is the same
  beacon monitor           which NCDXF beacons are heard on 20 m, and how well
  beacon monitor --hop     the same on 20, 17, 15, 12 and 10 m in turn
  wspr monitor --hop       another band every two minutes, by the schedule
                           other WSPR stations use
  wspr heard               who has heard this station's WSPR in the last day;
                           --days N looks further back
  monitor --list-modes     the other modes: rtty, cw, ale, navtex, wwv and more
  pactor collect --preview
                           rank the busiest PACTOR channels
  pactor collect --execute
                           listen to them in turn and record; never sends

Chat
  talk                     list the stations around, newest first
  talk CALL                talk with a station; mode and frequency are found
                           for you, and --find looks for a better path
  bbs                      list the BBSes worth trying now
  bbs CALL --dry-run       call one and use it from here
  chat --band 40           answer in every mode, add --ale for mail scans
  vara chat --band 20      VARA chat alone
  pactor chat --band 40    PACTOR chat alone
  ohf2800 chat --band 40   OHF 2800 chat alone
  modem73 chat --band 40   MODEM73 chat alone
  cw qso --freq 7055       type CW on 7055 kHz and listen between words
  rtty qso --freq 14080    type RTTY; nothing is sent until you key
  ft8 qso --band 40        FT8 contacts by typing; you pick whom to work
  ft8|wspr send --band 40 --dry-run
                           send one call in its time slot; --times N for more
  wspr send --hop 80,40,20 --tx 40,20 --dry-run
                           WSPR on another band for each slot; --tx names those
                           to send on if not all
  packet position          send this station's APRS position on 30 m, after
                           showing it
  packet status TEXT       send one line of APRS status
  packet message CALL TEXT
                           send an APRS message until it is acknowledged
  packet beacon --every 30 --dry-run
                           send it every 30 minutes until stopped
  ohfd send --band 20 --speed 60 --dry-run
                           send a slow beacon, which needs no clock
  voice peers --waveform radev2|norav2|pacev1
                           find stations on FreeDV Reporter or HamDV
  voice fly --dial 14.285 --cq --dry-run
                           speech or CW contact; Enter sends each over
  voice test               the same through speakers and microphone, no radio
  voice monitor            receive SSB, FreeDV's RADE V2, NORA V2, PACE V1 or CW
  voice levels --wav-out FILE
                           write a spoken CQ to a WAV file
  voice channel --payload TEXT
                           try sending text as chosen words, with no radio
  hflink|ale station --channels 7102 10145.5 --no-sound --dry-run
                           automatic ALE station: scan, calls and text
  selcall station --freq 7102 --no-sound --dry-run
                           selective calls and text pages on one channel
  sitor-a station --address 12345 --freq 14080 --dry-run
                           radiotelex contacts, calling and answering
  games                    games in the saved chats; --text shows each contact

Send and receive mail
  hflink|ale gateway --dry-run
                           preview a scan, use --reach CALL --mail WL or RP
  mail                     list received messages on every network
  mail read N              read a message
  mail reply N             reply to the sender on the same network
  mail forward N [MAILBOX ...]
                           forward a message with attachments where supported
  mail save N [DIR]        save attachments
  mail new [MAILBOX ...]   write and queue a message
  mail out                 show each recipient and the last attempt
  mail box list            mailboxes with board sign-in codes
  mail box add|remove MAILBOX
                           make or remove a mailbox and its sign-in codes
  mail internet            send and collect Internet mail over TLS
  mail lx                  Reticulum address, backup, mailboxes and calls
  modem73 lx|kiss          listen for Reticulum mail or serve local KISS
  mail plan                show routes for waiting mail, or for copy N alone
  mail call                show the plan and ask before calling, --yes confirms
  mail retry N             try a refused or expired copy again
  mail withdraw N          stop offering a copy
  mail held                list mail waiting for collection
  mail book                list remembered mailboxes
  mail book card NAME MAILBOX
                           keep one person's mailboxes under a name
  inbox [ID]               list or read mail, --save DIR saves attachments
  wl mail new              write a message and queue it
  wl mail drafts           show the drafts saved on the station page
  wl mail heard            list heard peers or preview a call with CALL --dial N
                           add --execute to call once
  rp mail heard            list heard RadioPost stations or preview a call
  wl mail list             show the queue
  wl mail inbox            show received mail; --pending shows what waits
  wl mail read MID         read a message; --save DIR keeps its attachments
  wl mail reply|forward MID
                           answer or pass on a message
  wl mail listen --band 40
                           answer Winlink callers beside chat
  wl mail held status|list|refused
                           mail held here for other stations
  wl mail held headers|pause|release|delete MID
                           look at a held message, or say what becomes of it
  MODE fly CALL --band 40 --sense --dry-run
                           call one gateway at its listed width,
                           pactor is PACTOR-3 unless you add --p4-mail;
                           --mail SYSTEM is wl or rp
  MODE fly CALL --sense --mail wl --send outbox --dry-run
                           send the Winlink queue and fetch mail
  MODE campaign --band 80 --cycles 3 --sense --dry-run
                           call each gateway on a band until it answers
  campaign --band 80 --sense --dry-run --with pactor --with vara --bw 2300
                           one campaign in several modes
  plan new --goal both --band 80 40
                           rank Winlink gateways; --go also calls them
  plan show|run FILE       show a plan and its results, or carry it on
  rp peers                 list RadioPost gateways and their channels
  rp key|credential|trust  this station's RadioPost account
  rp sign                  make or show a signing key, replace it with --new
  rp contact [ADDRESS KEY [FINGERPRINT]]
                           list contact keys or add one
  rp forget ADDRESS FINGERPRINT
                           remove a contact key
  rp distrust DOMAIN       stop accepting a post office's accounts
  rp gateway setup --office URL
                           register your call or an SSID as a gateway
  rp gateway run           answer for the office and your account beside chat
                           add --ale for scans or --advertise-mail on trips
  rp gateway status        show partners, paths and queued mail
  rp gateway hold|retry|drop ID
                           control a queued record or transfer
  rp office hold|retry|drop DIR ID
                           control outgoing mail by message ID
  rp office setup DIR DOMAIN CALL
                           create a RadioPost post office
  rp office run DIR        serve the office
  rp office dns|rotate DIR
                           show DNS records or rotate the signing key
  rp office accounts|applications|status DIR
                           list accounts, applications or totals
  rp office approve|postcard DIR ID
                           approve an application or make a code for posting
  rp office decline DIR ID TEXT
                           refuse an application
  rp office code DIR ACCOUNT CALL
                           make an enrollment code
  rp office revoke DIR 42  revoke the device with credential 42
  rp issue ADDRESS CALL KEY
                           sign an account as a post office of your own
  rp mail new              write a RadioPost message and queue it
  rp mail list|inbox       show the queue, or received messages
  rp mail read|reply|forward|withdraw MID
                           read, answer, pass on or take back a message
  rp mail CALL             plan personal and office mail, --execute calls
  rp mail call CALL        same exchange, --direct requires a signed peer
  rp call CALL             short form of rp mail call
  rp mail listen --band 40
                           answer RadioPost callers, beside chat

Stations and past calls
  peers                    where each mode's station list came from, and its age
  MODE peers               the stations listed; --refresh updates them first
  data init                make empty station lists, fetch the JS8 words
  data refresh kiwi        update the list of remote receivers
  data import-roster vara FILE
                           use your own station list
  data import-calls FOLDER
                           learn from the calls logged in another folder
  MODE status              recent calls in one mode and how they ended
  log --station CALL       every call made, in every mode
  logbook --export DIR     write the public logbook; --imap ACCOUNT checks mail
  fingerprints             what past calls show about each station's timing

Radio and station
  rig drive                measure drive at operating power, or --low-power
                           the radio's lowest setting
  rig bench                time your radio on a dummy load; saves its profile
  rig save|load FILE       share a radio's profile, or use one somebody shared
  MODE rig                 read the rig's settings
  MODE levels              the power and audio drive presets
  MODE gain                suggest a receive level; --set applies it
  vara txcal --band 40 --dry-run
                           find the transmit audio level; --set saves it
  power status|on|off|cycle
                           the radio's mains supply, through a smart plug
  attach                   connect to the station service; leaves the rig alone
  own                      give the service the rig, with a short PTT test;
                           --receive to listen only
  release                  give the rig back

Experiments
  sabir prepare DIR --callsign CALL
                           make a one-way test transmission, offline
  sabir proof FILE --sense --dry-run
                           send it, with a remote receiver recording
  sabir verify FILE WAV    decode that recording
  vara tables --help       measure VARA signals in recordings
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from difflib import get_close_matches
from itertools import takewhile
import json
import os
from pathlib import Path
import re
import signal
import sys
import textwrap

if __name__ == '__main__':
    from hfmodem.core.childproc import load_single_threaded
    load_single_threaded()         # `hfmodem console` does this before it imports us

from consolelib import (arm, campaign, capability, claim, fingerprints, logbook, mailsystem, modes,
                        multimode, power, roster, station)
from hfmodem.core import ending

INTERRUPTED = 130

CAMPAIGN = """usage: console campaign [options] [--with MODE [options]] ...

Call each listed station on a band, in the mode that suits it.
Options before the first --with go to every mode. Those after each --with are for
that mode alone. Each mode takes the options of `console MODE campaign`; see its
--help. With no --with, all the modes run.

  console campaign --band 80 --cycles 3 --sense --dry-run \\
      --with pactor --level p3-100 \\
      --with vara --bw 2300
"""


def help_text():
    text = __doc__
    if capability.windows():
        text += '\n\nCtrl-C stops the session. Ctrl-Break is the hang-up key.'
    return text


def commands():
    """The help's sections, each with its (command, whole help line) pairs."""
    found = {}
    for line in __doc__.splitlines():
        if re.fullmatch(r'\S[^.:]*', line):
            section = found.setdefault(line, [])
        elif re.match(r'  \S', line):
            command = takewhile(re.compile(r'MODE|[a-z][a-z0-9|-]*').fullmatch, line.split('  ')[1].split())
            section.append((' '.join(command), line))
        elif line.startswith('   '):
            section[-1] = section[-1][0], f'{section[-1][1]}\n{line}'
    return found


def first_words():
    return {word for rows in commands().values() for command, _ in rows
            for word in command.split()[0].split('|') if word != 'MODE'} | set(modes.KNOWN)


def summary(rows):
    """A section's commands: the first word alone where several share it, except for a mode's own."""
    pairs = [command.split()[:2] for command, _ in rows]
    covered = [[name, *rest] for first, *rest in pairs if '|' in first for name in first.split('|')]
    pairs = [pair for pair in pairs if pair not in covered]
    shared = {first: {tuple(p) for p in pairs if p[0] == first} for first, *_ in pairs}
    return ', '.join(dict.fromkeys(
        ' '.join(pair) if pair[0] in ('MODE', *modes.KNOWN) or len(shared[pair[0]]) == 1 and '|' not in pair[-1]
        else pair[0]
        for pair in pairs))


def nearest(word):
    """The real command WORD looks like, or none."""
    from consolelib import monitor_modes
    near = {name: name for name in first_words()} | {'listen': 'monitor'}
    listed = [command.split() for rows in commands().values() for command, _ in rows]
    for command in sorted(listed, key=lambda command: command[0] != 'MODE'):
        for at, part in enumerate(command[1:], 2):
            for name in part.split('|'):
                near.setdefault(name, ' '.join([*command[:at - 1], name]))
    for name in (*monitor_modes.NAMES, *monitor_modes.ALIASES):
        near.setdefault(name, f'{name} monitor')
    guess = get_close_matches(word, near, 1, .7)
    return near[guess[0]] if guess else None


def unknown(argv):
    """What to type instead of a command that is not one, or not all of one."""
    from consolelib import monitor_modes
    word = argv[0]
    mode = monitor_modes.canonical(word) if monitor_modes.known(word) else word
    if mode in first_words():
        lines = [line for rows in commands().values() for command, line in rows
                 if mode in command.split()[0].split('|')]
        if mode in modes.KNOWN:
            lines.append(f'  {mode} fly CALL --band 40 --sense --dry-run')
        if mode in monitor_modes.NAMES:
            lines.append(f'  {f"{mode} monitor":<24} listen')
        return '\n'.join([f'console {mode} needs one of these:', *lines])
    if mode in monitor_modes.NAMES:
        send = {
            'pchat': 'pactor chat --band 40',
            'pactor4': 'pactor fly CALL --band 40 --sense --p4-mail --dry-run',
            'js8': 'chat --channel js820 --modes js8',
            'rsid': 'rtty qso --rsid',
        }.get(mode)
        monitor = f'hfmodem console {word} monitor'
        return f'{monitor}\nTo send, use hfmodem console {send}' if send else monitor
    guess = nearest(word)
    said = [f'No command {word!r}.' + (f' Did you mean: {guess}?' if guess else ''), '']
    for section, rows in commands().items():
        said += textwrap.wrap(summary(rows), 80, initial_indent=f'  {section:<25}',
                              subsequent_indent=' ' * 27, break_on_hyphens=False)
    return '\n'.join([*said, *textwrap.wrap(f'MODE is {", ".join(modes.KNOWN[:-1])} or {modes.KNOWN[-1]}.', 80),
                      'All the help: hfmodem console --help'])


def vara_gateways():
    """The cached Winlink VARA gateway calls, never fetched: an offline scan
    reads a handshake to an unlisted gateway as a candidate."""
    from consolelib import operator
    from hfmodem.kestrel.monitor import vara_gateways
    cache = operator.data_root() / 'cache' / 'winlink-vara-gateways.csv'
    return [call for call, _ in vara_gateways(cache.read_text(encoding='utf-8-sig'))] if cache.is_file() else []


def watts(text):
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError(f'{text} W is not in (0, 100]')
    return value


def fly_arguments(parser, mode, own, flight):
    """Everything that shapes one arm: the substrate's flags, then the mode's own."""
    from hfmodem.core.rfgain import add_choice
    add_choice(flight)
    from hfmodem.core import rxwidth
    rxwidth.add_choice(flight)
    flight.add_argument('--level', default='current', choices=tuple(mode.levels),
                        help='transmit power and drive preset for this arm (default %(default)s)')
    choice = flight.add_mutually_exclusive_group(required=True)
    choice.add_argument('--sense', action='store_true',
                        help='check occupancy once; refuse if busy')
    choice.add_argument('--pounce', type=int, metavar='SECONDS', default=0,
                        help='wait up to this long for three clear windows')
    choice.add_argument('--force', action='store_true',
                        help='bypass the measured busy status; every other guard stands')
    flight.add_argument('--execute', action='store_true', help='key the rig')
    flight.add_argument('--dry-run', action='store_true', help='print the command and stop')
    flight.add_argument('--prepare-radio', action='store_true',
                        help='apply and verify supported Yaesu data-audio settings and configured RF power before calling')
    flight.add_argument('--power', type=watts, metavar='W',
                        help="RF power for this arm, set at its start in place of the preset's; "
                             'held to [rig] power_clamp_w')
    flight.add_argument('--cwid-optional', action='store_true',
                        help='skip the closing CW ID only when digital and CW callsigns are equal')
    if mode.name in modes.KNOWN:
        flight.add_argument('--idcall', help='CW station callsign, independent of the digital caller; '
                            'default: IDCALL, [station] idcall, then digital mycall')
    mailsystem.add_choice(flight)
    from consolelib.mail import call_arguments
    call_arguments(flight)
    flight.add_argument('--mail-sid', dest='client_sid', default='',
                        help='Winlink client name and version to announce; defaults to [station] client_sid')

    recording = parser.add_argument_group('witness and recording')
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(recording)
    recording.add_argument('--record', type=Path, help='select everything and its destination')
    recording.add_argument('--no-record', action='store_true', help='select off')
    recording.add_argument('--no-witness', dest='witness', action='store_false',
                           help='do not place a remote receiver to record the session')
    recording.add_argument('--witness-seconds', type=int, default=arm.WITNESS_SECONDS,
                           help='how long the remote receiver records, in seconds (default %(default)s)')
    recording.add_argument('--kiwi', metavar='HOST',
                           help='place this receiver rather than the nearest free one')
    recording.add_argument('--witness-near', choices=('us', 'peer'), default='us',
                           help='place the witness near us or the peer (default: %(default)s); --kiwi wins')
    recording.add_argument('--no-retune', dest='retune', action='store_false',
                           help='leave the dial alone; set it yourself')
    recording.add_argument('--tap-tail', type=float, default=arm.TAP_TAIL_S, metavar='S',
                           help='keep the tap recording this long after teardown (default %(default)s)')

    own(parser)

    launcher = parser.add_argument_group('launcher')
    launcher.add_argument('--qualify', metavar='MANIFEST',
                          help='fly the snapshot this frozen manifest describes; refuse the arm, before the rig '
                               'is claimed, if the interpreter resolves anything else')
    launcher.add_argument('--modem-arg', action='append', default=[], metavar='WORDS',
                          help='hand this to the launcher unchanged, after every generated word, so a later word '
                               'overrides (repeatable, unchecked). A flag and its value are one word '
                               "(--modem-arg '--over-continue long'); a lone flag needs the equals form "
                               '(--modem-arg=--no-mail-fetch)')


def sections_help(prog):
    return argparse.HelpFormatter(prog, max_help_position=34, width=100)


def parser_for(mode):
    parser = argparse.ArgumentParser(prog=f'console {mode.name}',
                                     description=f'Listen, call and look things up in {mode.name}. '
                                                 f'`console {mode.name} COMMAND --help` lists the options.')
    if mode.name == 'sabir':
        parser.epilog = 'For a one-way proof, use sabir prepare, sabir proof and sabir verify.'
    commands = parser.add_subparsers(dest='action', required=True)
    from consolelib import monitor_modes
    if mode.name in monitor_modes.NAMES:
        commands.add_parser('monitor', parents=[monitor_parser(mode.name)], add_help=False,
                            help='decode this mode only; never sends')
    if mode.name == 'pactor':
        import corpus_watch
        commands.add_parser('collect', parents=[corpus_watch.parser()], add_help=False,
                            help='record the busiest channels, receive only')
    if mode.name in ('vara', 'pactor'):
        commands.add_parser('chat', add_help=False, help=f'chat in {mode.name}')
    if mode.name == 'vara':
        commands.add_parser('txcal', add_help=False, help='find the transmit audio level')
        commands.add_parser('tables', add_help=False, help='measure VARA signals in recordings')
    listed = commands.add_parser('peers', help='the stations listed')
    roster.peer_arguments(listed)
    commands.add_parser('levels', help='the power and audio drive presets')
    level = commands.add_parser('gain', help='suggest a receive level for what is on the band')
    level.add_argument('--seconds', type=float, default=20.0, help='how long to listen')
    level.add_argument('--device', help=f'default {station.AUDIO_DEVICE}; name the tap to do the tap')
    level.add_argument('--set', dest='apply', action='store_true',
                       help='write the scalar it recommends; without this it only says')
    dump = commands.add_parser('rig', help="read the rig's settings")
    dump.add_argument('--json', dest='as_json', action='store_true', help='the raw record')
    dump.add_argument('--against', metavar='ARM',
                      help='an arm name under arms/, or a path to a provenance.json')
    dump.add_argument('--watch', type=float, default=0, metavar='S',
                      help='re-read every S seconds and print only what moved')
    dump.add_argument('--band', type=int, metavar='M',
                      help="name a band and the codec line reads exactly as an arm's does")
    recent = commands.add_parser('status', help='recent calls and how they ended')
    recent.add_argument('--limit', type=int, default=12,
                        help='how many recent arms to show (default %(default)s)')

    air = commands.add_parser('fly', help='call one station; --dry-run prints the plan and stops',
                              usage=f'console {mode.name} fly PEER (--sense | --pounce SECONDS | --force) '
                                    '[--dry-run | --execute] [options]',
                              formatter_class=sections_help)
    air.add_argument('peer', help=f'a call, full ID from `console {mode.name} peers`, or last to repeat the last channel')
    flight = air.add_argument_group('flight')
    flight.add_argument('--band', type=int, choices=tuple(mode.bands),
                        help='the band to call on, in metres')
    fly_arguments(air, mode, mode.arguments, flight)

    many = commands.add_parser(
        'campaign', help='call each station on a band until it answers',
        usage=f'console {mode.name} campaign --band BAND [BAND ...] (--sense | --pounce SECONDS | --force) '
              '[--dry-run | --execute] [options]',
        formatter_class=sections_help)
    pick = many.add_argument_group('campaign selection')
    pick.add_argument('--band', type=int, nargs='+', choices=tuple(mode.bands), default=[],
                      help='the band(s) this campaign may call; never called by omission')
    pick.add_argument('--skip', nargs='*', default=[], metavar='CALL',
                      help='calls or IDs this campaign leaves alone')
    pick.add_argument('--only', nargs='+', default=[], metavar='CALL',
                      help='restrict this campaign to these calls or full peer IDs')
    pick.add_argument('--limit', type=int, default=0, help='call at most this many channels')
    pick.add_argument('--order', choices=tuple(roster.ORDERS), default='roster',
                      help='the order channels are tried in (default %(default)s)')
    pick.add_argument('--prefer', choices=('near', 'far', 'dx'),
                      help='try this distance group first: near <1000 km, far 1000–4000 km, '
                           'dx >=4000 km; other stations remain eligible')
    pick.add_argument('--from-grid', metavar='GRID',
                      help='origin for distances; defaults to the configured station grid')
    pick.add_argument('--min-distance-km', type=float, metavar='KM',
                      help='exclude nearer stations and stations with unknown distance')
    pick.add_argument('--max-distance-km', type=float, metavar='KM',
                      help='exclude farther stations and stations with unknown distance')
    pick.add_argument('--cycles', type=int, default=1, metavar='N',
                      help='go through the list N times; a station that answers is dropped and the '
                           'remaining passes go where the answer is still unknown')
    pick.add_argument('--dwell', type=float, default=campaign.DWELL_S, metavar='S',
                      help='how long the scan asks the assessor to spend at each stop')
    pick.add_argument('--no-assess', dest='assess', action='store_false',
                      help='do not ask the mode what is on a channel before keying at it')
    flight = many.add_argument_group('flight')
    fly_arguments(many, mode, mode.campaign_arguments or mode.arguments, flight)
    return parser


def sections(words):
    """A multimode campaign's words: the shared ones, then each `--with MODE`'s own.

    There is no parser of its own here on purpose. The shared words are handed to
    every mode's own campaign parser, so a multimode pass reads exactly the flags
    the per-mode campaigns read, refuses what they refuse, and defaults to what
    they default to -- and a mode's required flags are named by that mode.
    """
    shared, named, own = [], [], None
    words = iter(words)
    for word in words:
        if word != '--with':
            (shared if own is None else own).append(word)
            continue
        name = next(words, None)
        if name is None:
            raise ValueError('--with wants a mode name after it, and there is none. '
                             f'This console flies {", ".join(modes.KNOWN)}.')
        if any(name == taken for taken, _ in named):
            raise ValueError(f'--with {name} twice: give that mode all its words once.')
        own = []
        named.append((name, own))
    return shared, named or [(name, []) for name in modes.KNOWN]


def multimode_modes(words):
    """Each named mode, and the campaign arguments it reads out of this one line."""
    shared, named = sections(words)
    chosen = []
    for name, own in named:
        mode = modes.resolve(name)
        chosen.append((mode, parser_for(mode).parse_args(['campaign'] + shared + own)))
    return chosen


def power_parser():
    parser = argparse.ArgumentParser(
        prog='console power',
        description="Mains to the transceiver. `cycle` is what brings the rig's CAT "
                    'interface back after the ATU has hunted a match and taken it down '
                    'with its RFI; the tuner keeps its stored matches across the cut. It '
                    'refuses to switch a rig that is drawing more than idle receive.')
    parser.add_argument('action', choices=('status', 'on', 'off', 'cycle'),
                        help='report the outlet, switch it on or off, or cycle it off and on')
    return parser


def monitor_parser(mode=None):
    parser = argparse.ArgumentParser(
        prog=f'console {mode} monitor' if mode else 'console monitor',
        description='What the receiver is hearing, one line a detection, and every record '
                    'in events.jsonl beside provenance.json. Receive-only: the rig is '
                    'tuned once when --freq asks, and never keyed.')
    from hfmodem.core.rfgain import add_choice
    add_choice(parser)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--kiwi', metavar='HOST[:PORT]', help='a remote KiwiSDR, in IQ')
    source.add_argument('--wav', metavar='PATH',
                        help='replay a recording, or the capture directory a monitor or a '
                             'flight wrote, as fast as it decodes')
    source.add_argument('--arm', metavar='NAME', help="decode the recording of one of our calls: its folder "
                                                  "name in the mode's arms/")
    if mode:
        parser.add_argument('--json', metavar='FILE',
                            help='with --wav: write a JSON line for each transmission to FILE, or - for '
                                 'the screen, and nothing else; docs/monitor-json.md')
    parser.add_argument('--freq', type=float, metavar='KHZ',
                        help="the rig's dial, set once before listening; a Kiwi's dial")
    parser.add_argument('--span', type=int, nargs='+', metavar='HZ',
                        help="a Kiwi's width, 12000 by default; or LO HI, the band of a "
                             "recording to hear in place of the station's filter")
    parser.add_argument('--dial', type=int, metavar='HZ', help='label a run whose dial is unknown')
    parser.add_argument('--minutes', type=float, metavar='N', help='stop after N minutes of audio')
    parser.add_argument('--exhaustive', action='store_true',
                        help='with --wav: every decoder on every track with no time budget, '
                             'a transcript beside the events, and what the capture\'s own '
                             'run did not write')
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(parser)
    parser.add_argument('--no-record', action='store_true', help='events only, no audio to disk')
    parser.add_argument('--no-rtty-usos', action='store_true',
                        help='keep RTTY in figures across spaces instead of returning to letters')
    parser.add_argument('--device', help=f'the receive input; default [audio] input, '
                                          f'else {station.AUDIO_DEVICE}')
    parser.add_argument('--cap', type=int, default=12, metavar='N',
                        help='decoders running at once across all tracks, loudest '
                             'tracks first (default 12)')
    alone = parser.add_mutually_exclusive_group()
    alone.add_argument('--whole-band', dest='dispatch', action='store_const',
                       const='whole-band', help='only one of each decoder over the whole '
                                                'band, unshifted, as `creance monitor` runs them')
    alone.add_argument('--per-track', dest='dispatch', action='store_const',
                       const='per-track', help="only each track's own decoders, which miss some frames "
                                              'the whole-band ones find')
    parser.set_defaults(dispatch='both')
    if mode == 'wwv':
        parser.add_argument('--hear', nargs='?', const='', metavar='NAME',
                            help='play AM voice on the default output or the one named')
    parser.add_argument('--list-modes', action='store_true', help='list passive monitor commands')
    if mode:
        parser.add_argument('peer', nargs='?', help='saved callsign or full peer channel ID')
        parser.add_argument('--peer', dest='peer_option', help='same as the optional peer argument')
        parser.add_argument('--band', type=int, metavar='M', help='select a peer channel on this band'
                            + (', or the usual packet frequency there' if mode == 'packet' else ''))
        parser.add_argument('--mode', metavar='NAME', help='receive waveform setting; see --list-modes')
        parser.add_argument('--framing', default='SYNC', metavar='SYNC|8N1|7E1',
                            help='Bateleur character framing (default: raw synchronous bytes)')
        parser.add_argument('--bit-order', choices=('lsb', 'msb'), default='lsb',
                            help='bit order of each received character (default %(default)s)')
        parser.add_argument('--audio-centre', type=float, metavar='HZ',
                            help='CW audio tone (default: 700 Hz), or the middle of the DSC tones '
                                 '(default: 1700 Hz), packet tones (default: 1500 Hz) or OHFD band '
                                 '(default: 2600 Hz)')
        from consolelib import harrier
        if mode in harrier.REPORTED:
            harrier.add_choice(parser)
        if mode == 'wspr':
            harrier.add_hopping_monitor(parser)
            harrier.wsprnet.add_choice(parser)
        if mode == 'ohfd':
            harrier.ohfd_org.add_choice(parser)
        parser.set_defaults(monitor_mode=mode, dispatch='whole-band')
    return parser


def mode_first(argv):
    """`monitor [OPTIONS] MODE` as `MODE monitor [OPTIONS]`; anything else as it came."""
    from consolelib import monitor_modes

    def named(words):
        return bool(words) and (words[0] in ('voice', 'beacon') or monitor_modes.known(words[0]))

    words = argv[1:]
    rest = words if named(words) else monitor_parser().parse_known_args(words)[1]
    if not named(rest):
        return argv
    mode = rest[0]
    words.remove(mode)
    return [mode, 'monitor', *words]


def peers_parser():
    from consolelib.gateways import HUBS, RADAR, SPOTS, WINLINK
    parser = argparse.ArgumentParser(
        prog='console peers', description="Each mode's list of stations to call. With no words, where "
                                          'each list is, what it came from and how old it is.')
    commands = parser.add_subparsers(dest='action', help='refresh updates the lists first')
    refresh = commands.add_parser(
        'refresh', help='bring in the stations on the air now and say what moved',
        description=f'Read gateways from {RADAR} and radiopost.org, and which have a BBS from {HUBS}. Your own fields stay, and a '
                    'station that is no longer listed is kept as inactive.')
    refresh.add_argument('modes', nargs='*', metavar='MODE',
                         help=f'{", ".join(modes.KNOWN)}; default all of them')
    refresh.add_argument('--spots', action='store_true',
                         help=f'also ask {SPOTS} which chat stations were heard in the last hour')
    choice = refresh.add_mutually_exclusive_group()
    choice.add_argument('--winlink', action='store_true',
                        help=f'also read the list {WINLINK} serves, which stands where the two differ')
    choice.add_argument('--csv', type=Path, help=f'read a saved {WINLINK} channel CSV and download nothing')
    return parser


def peers(args):
    if args.action == 'refresh':
        from consolelib import gateways
        for name in args.modes:
            modes.resolve(name)
        print('\n'.join(gateways.refresh(args.modes or modes.KNOWN, winlink=args.winlink,
                                         spots=args.spots, csv_path=args.csv)))
        return 0
    for name in modes.KNOWN:
        print(roster.provenance(modes.resolve(name)))
    return 0


def log_parser():
    parser = argparse.ArgumentParser(
        prog='console log',
        description='Every arm this station has flown, across modes, read out of the '
                    'provenance each one wrote.')
    parser.add_argument('--mode', nargs='*', choices=modes.KNOWN, metavar='NAME',
                        help='only arms in these modes')
    parser.add_argument('--station', metavar='CALL', help='only arms with this station')
    parser.add_argument('--band', type=int, metavar='M', help='only arms on this band, in metres')
    parser.add_argument('--hours', metavar='HH-HH',
                        help='UTC hours, inclusive, and they may wrap midnight')
    parser.add_argument('--since', metavar='WHEN', help='a date, 2026-09-16, or a timestamp')
    parser.add_argument('--until', metavar='WHEN', help='a date or a timestamp to stop at')
    parser.add_argument('--reached', action='store_true',
                        help='only the arms that reached a milestone')
    parser.add_argument('--limit', type=int, default=0,
                        help='show at most this many arms; 0 shows them all')
    return parser


def log(args):
    rows, waiting = logbook.entries(
        names=args.mode or None, station=args.station, band=args.band, hours=args.hours,
        since=args.since, until=args.until, reached=args.reached, limit=args.limit)
    for line in logbook.spell(rows, waiting):
        print(line)
    return 0


def fingerprint_parser():
    parser = argparse.ArgumentParser(
        prog='console fingerprints',
        description='Where each gateway answers on the raster, how its cycle runs against '
                    'our own stream clock, and which codeword arrives beside which -- read '
                    'off the transcripts the arms already wrote.')
    parser.add_argument('--write', nargs='?', const=str(fingerprints.FOUND), metavar='FILE',
                        help='also save the whole census as JSON')
    return parser


def fingerprint(args):
    found = (fingerprints.write(args.write) if args.write else fingerprints.fingerprints())
    for line in fingerprints.spell(found):
        print(line)
    if args.write:
        print(f'\n{args.write}')
    return 0


def dispatch(mode, args):
    if args.action in ('fly', 'campaign'):
        if args.execute == args.dry_run:
            raise ValueError('Choose --dry-run or --execute; an arm keys the rig and a dry run '
                             'opens nothing.')
        capability.flight(f'{mode.name} {args.action}', args)
    if args.action == 'rig':
        capability.check(f'{mode.name} rig', 'cat')
    if args.action == 'peers':
        if args.refresh:
            from consolelib import gateways
            print('\n'.join(gateways.refresh([mode.name])), end='\n\n')
        from consolelib import mailgate
        if not any((args.level, args.near, args.open_now, args.auto_ok, args.best)):
            mailgate.book().show(print, mode=mode.name, metres=args.band)
        for line in roster.spell_peers(mode, args):
            print(line)
        return 0
    if args.action == 'levels':
        for line in modes.spell_levels(mode):
            print(line)
        return 0
    if args.action == 'status':
        return arm.status(mode, args.limit)
    if args.action == 'gain':
        if capability.gain() is not None:
            return 0
        with claim.lease(mode):
            return station.gain_report(args.seconds, args.apply, args.device)
    if args.action == 'rig':
        with claim.lease(mode):
            return station.rig_report(mode, args.as_json, args.against, args.watch, args.band)
    now = datetime.now(timezone.utc)
    from consolelib import mail
    if not mail.GUIDED.get() and (cfg := station.resolve_selection()._STATION_CONFIG):
        if slow := station.vox_warning(mode.name, cfg):
            print(slow, flush=True)
    if args.action == 'campaign':
        return campaign.run(mode, args, now)
    plan = arm.plan(mode, args, now)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        arm.said_first(mode, plan)
        print(arm.spelled(plan))
        arm.warn_after_robust_p3(mode, plan)
        mailsystem.warn(mode, plan.get('mail_system'))
        if args.qualify:
            print(f'A flight would put the snapshot {args.qualify} names on this arm\'s '
                  'PYTHONPATH and refuse, before the lock, anything the interpreter '
                  'resolved elsewhere. Nothing is imported in a dry run.')
        return 0
    return arm.fly(mode, plan, args.qualify)


def reticulum_command(argv):
    return argv[:2] in (['modem73', 'lx'], ['modem73', 'kiss'])


def run(argv):
    argv = ending.respelled(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help', 'help'):
        print(help_text().strip())
        return 0 if argv else 2
    if argv[0] == 'monitor':
        argv = mode_first(argv)
    if argv[1:2] != ['monitor'] and argv[0] not in first_words():
        print(unknown(argv), file=sys.stderr)
        return 2
    try:
        if reticulum_command(argv):
            from contextlib import closing
            from consolelib import mail, modem73
            args = modem73.contact_parser(argv[1]).parse_args(argv[2:])
            with closing(mail.room()) as room:
                return modem73.command(room, args)
        if argv[0] == 'mail':
            from consolelib import mail
            return mail.common(argv[1:])
        if argv[0] == 'inbox':
            from consolelib import mail
            return mail.inbox_command(argv[1:])
        if argv[0] == 'wl':
            from consolelib import mail
            return mail.run_namespace(argv[1:])
        if argv[0] == 'rp':
            from consolelib import radiopost
            return radiopost.run(argv[1:])
        if argv[0] == 'power':
            capability.check('power', 'cat')
        if argv[0] == 'logbook':
            from desk.face import main
            return main(argv[1:])
        if argv[0] in ('attach', 'own', 'release'):
            parser = argparse.ArgumentParser(prog=f'console {argv[0]}', description={
                'attach': 'Connect to the station service and show its state. The rig is left alone.',
                'own': 'Give the station service the rig. A short PTT test keys it, with no audio.',
                'release': 'Take the rig back from the station service, and wait until it has let go.'}[argv[0]])
            parser.add_argument('station', nargs='?', help='station file; default the saved one')
            if argv[0] == 'own':
                parser.add_argument('--receive', action='store_true', help='listen only, with no PTT test')
            args = parser.parse_args(argv[1:])
            if argv[0] == 'own':
                result = claim.own(args.station, receive=args.receive)
            else:
                client = (claim.attach(args.station) if argv[0] == 'attach' else
                          claim.release(args.station, resume=False))
                result = client.state() if client is not None else {'state': 'not running'}
            print(json.dumps(result, indent=2))
            return 0
        if argv[0] == 'setup':
            from consolelib import onboarding
            return onboarding.setup(argv[1:])
        if argv[0] == 'computer':
            from consolelib import computer
            return computer.main(argv[1:])
        if argv[0] == 'rig':
            capability.check('rig', 'cat')
            from consolelib import rigprofile
            return rigprofile.run(argv[1:])
        if argv[0] == 'voice':
            capability.check('voice', 'voice')
            from consolelib import voice
            return voice.run(argv[1:])
        if argv[0] == 'beacon' and argv[1:]:
            from consolelib import beacons
            return beacons.run(argv[1:])
        if len(argv) >= 2 and argv[1] == 'monitor':
            from consolelib import monitor, monitor_modes
            mode = monitor_modes.canonical(argv[0])
            args = monitor_parser(mode).parse_args(argv[2:])
            if args.peer and args.peer_option:
                raise ValueError('Give a peer once, as an argument or --peer.')
            args.peer = args.peer or args.peer_option
            if getattr(args, 'hop', None) is not None:
                from consolelib import harrier
                return harrier.monitor_hopping(args, vars(monitor_parser(mode).parse_args([])))
            if getattr(args, 'hop_order', None):
                raise ValueError('--hop-order goes with --hop.')
            args.console_argv = argv
            return monitor.report(args)
        if argv[0] in ('ft8', 'wspr', 'ohfd'):
            from consolelib import harrier
            if (args := harrier.parser(argv[0]).parse_args(argv[1:])).action != 'heard':
                capability.flight(argv[0], args)
            return harrier.run(argv[0], argv[1:])
        if argv[0] == 'packet':
            from consolelib import packet
            capability.flight('packet', packet.parser().parse_args(argv[1:]))
            return packet.run(argv[1:])
        if argv[:2] == ['cw', 'qso']:
            from consolelib import cw
            capability.flight('cw qso', cw.parser().parse_args(argv[2:]))
            return cw.run(argv[2:])
        if argv[:2] == ['rtty', 'qso']:
            from consolelib import rtty
            capability.flight('rtty qso', rtty.parser().parse_args(argv[2:]))
            return rtty.run(argv[2:])
        if argv[:1] == ['chat']:
            from consolelib import chat
            capability.flight('chat', chat.parser(None).parse_args(argv[1:]))
            return chat.run(argv[1:], protocol=None)
        if argv[:2] == ['vara', 'chat']:
            from consolelib import chat
            capability.flight('vara chat', chat.parser().parse_args(argv[2:]))
            return chat.run(argv[2:])
        if argv[:2] == ['pactor', 'chat']:
            from consolelib import chat
            capability.flight('pactor chat', chat.parser('pactor').parse_args(argv[2:]))
            return chat.run(argv[2:], protocol='pactor')
        if argv[0] in ('ion', 'ohf2800', 'modem73') and argv[1:2] == ['chat']:
            from consolelib import chat
            words = [*argv[2:], '--modes', argv[0]]
            capability.flight('chat', chat.parser(None).parse_args(words))
            return chat.run(words, protocol=None)
        if argv[:2] == ['vara', 'txcal']:
            from consolelib import txcal
            args = txcal.parser().parse_args(argv[2:])
            args.dry_run = not args.execute
            capability.flight('vara txcal', args)
            return txcal.run(argv[2:])
        if argv[:2] == ['vara', 'tables']:
            from hfmodem.kestrel.banks import cli
            return cli.main(argv[2:], gateways=vara_gateways())
        if argv[:2] == ['pactor', 'collect']:
            import corpus_watch
            if corpus_watch.parser().parse_args(argv[2:]).execute:
                capability.check('pactor collect --execute', 'cat')
            return corpus_watch.main(argv[2:])
        if argv[0] == 'data':
            from consolelib import operator
            return operator.run(argv[1:])
        if argv[0] == 'talk':
            from consolelib import talk
            return talk.run(argv[1:])
        if argv[0] == 'games':
            from consolelib import games
            return games.run(argv[1:])
        if argv[0] == 'bbs':
            from consolelib import bbs
            return bbs.run(argv[1:])
        if argv[0] == 'peers':
            return peers(peers_parser().parse_args(argv[1:]))
        if argv[0] == 'log':
            return log(log_parser().parse_args(argv[1:]))
        if argv[0] == 'monitor':
            args = monitor_parser().parse_args(argv[1:])
            args.console_argv = argv
            from consolelib import monitor
            return monitor.report(args)
        if argv[0] == 'power':
            return power.report(power_parser().parse_args(argv[1:]).action)
        if argv[0] == 'fingerprints':
            return fingerprint(fingerprint_parser().parse_args(argv[1:]))
        if argv[0] == 'sabir' and argv[1:2] in (['prepare'], ['verify'], ['proof']):
            from consolelib import sabir
            return sabir.run(argv[1:])
        if argv[0] in ('hflink', 'ale', 'selcall'):
            capability.check(argv[0], 'hflink' if argv[0] == 'ale' else argv[0])
            from consolelib import hflink
            return hflink.run(argv[1:], family=argv[0])
        if argv[0] == 'plan':
            from consolelib import planner
            return planner.run(argv[1:])
        if argv[0] == 'sitor-a':
            capability.check(argv[0], argv[0])
            from consolelib import sitor
            return sitor.run(argv[1:])
        if argv[0] == 'campaign' and argv[1:] in (['-h'], ['--help']):
            print(CAMPAIGN.strip())
            return 0
        if argv[0] == 'campaign':
            chosen = multimode_modes(argv[1:])
            first = chosen[0][1]
            if first.execute == first.dry_run:
                raise ValueError('Choose --dry-run or --execute; an arm keys the rig and a '
                                 'dry run opens nothing.')
            for _, args in chosen:
                capability.flight('campaign', args)
                args.console_argv = argv
            return multimode.run(chosen, datetime.now(timezone.utc))
        if argv[0] not in modes.KNOWN:
            print(unknown(argv), file=sys.stderr)
            return 2
        mode = modes.resolve(argv[0])
    except (claim.station_client.ClientError, ValueError, RuntimeError, OSError, KeyError) as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        return claim.exit_code(error)
    args = parser_for(mode).parse_args(argv[1:])
    args.console_argv = argv
    try:
        return dispatch(mode, args)
    except (claim.station_client.ClientError, ValueError, RuntimeError, OSError, KeyError) as error:
        print(f'REFUSED: {error}', file=sys.stderr)
        return claim.exit_code(error)


def main(argv=None):
    """A ^C is the operator saying stop now, and it is answered, never traced back.

    What brought the arm down and whether the keying line was proved low is said
    by `arm.fly` on its way out; this is the one line that covers every other
    place an interrupt can land, and the status a shell reads as interrupted.
    """
    capability.check()
    if os.environ.get('HFMODEM_RUN_HEADLESS'):
        # A page's Stop is a SIGINT, which a console started in the background was told to ignore.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    argv = list(sys.argv[1:] if argv is None else argv)
    # RadioPost reserves hardware only after it finds a gateway to tune.
    deferred = (argv[:1] in (['mail'], ['inbox'], ['wl'], ['rp'], ['computer'])
                or reticulum_command(argv))
    if not deferred or argv[1:3] in (['mail', 'listen'], ['gateway', 'run']):
        claim.hardware.reserve()
    try:
        return run(argv)
    except KeyboardInterrupt:
        print('\ninterrupted.', file=sys.stderr)
        return INTERRUPTED


if __name__ == '__main__':
    raise SystemExit(main())
