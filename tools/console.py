# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The station console: one tool for every mode this station flies.

    console <mode> <verb> [...]        pactor, vara, ardop and rpr

    console attach [STATION]          attach to the service without taking the rig
    console own [STATION] [--receive]  ask the service to own the rig
    console release [STATION]         release the rig and wait for observing

    console pactor peers               the channels this station has worked
    console pactor levels              the per-phase power presets
    console pactor status              recent arms and their verdicts
    console pactor collect --preview   rank receive-only corpus channels
    console pactor collect --execute   hop idle channels and retain PACTOR exchanges
    console pactor rig                 the same readback an arm takes, off the air
    console pactor gain                what the codec gain should be for the band
    console pactor fly KB5LZK --band 40 --level p3-100 --sense --dry-run
    console pactor campaign --band 80 --cycles 3 --sense --dry-run

    console vara fly K0SI-40m-7104000-2300 --bw 2300 --sense --dry-run
    console vara campaign --band 40 --bw 2750 2300 --cycles 3 --sense --dry-run
    console chat --band 40                     VARA chat and PACTOR chat in one session; /channel, /band N [vara|pactor]
    console vara chat --band 20                the VARA chat session: heard CQs, /answer N, /cq, /call CALL
    console pactor chat --channel pchat40        the same session with PACTOR chat stations
    console vara txcal --band 40 --execute     stepped drives with power and ALC read keyed; --set records one

    console ardop peers [--refresh]
    console ardop fly W6IDS-40m-7061500-500 --sense --dry-run
    console ardop campaign --band 80 40 --bw 500 --cycles 2 --sense --dry-run

    console campaign --band 80 --cycles 3 --sense --dry-run \
        --with pactor --level p3-100 \
        --with vara --bw 2300

    console logbook --export DIR              public logbook snapshot
    console logbook --imap ACCOUNT            confirm mail delivery from the inbox once
    console wl mail new --to CALL --subject TEXT  edit and queue outgoing Winlink mail
    console wl mail list                         list queued mail; fly with --send outbox
    console wl mail inbox [--pending]             received mail or the last CMS check
    console wl mail read MID                      read in PAGER; --save DIR saves attachments
    console wl mail reply|forward MID             edit and queue a quoted message
    console wl mail listen --band 40              answer P2P mail beside chat on one listener
    console log --station KB5LZK --band 40     every arm, every mode, one view
    console fingerprints                       what the transcripts measure of each peer
    console sabir prepare OUT --callsign CALL   render a one-way proof offline
    console sabir proof MANIFEST [...]          witness a bounded transmission
    console sabir verify MANIFEST CAPTURE       decode a recording offline
    console power status|on|off|cycle          mains to the rig, on the station's smartplug
    console hflink station --help             automatic ALE, calls and native text
    console selcall station --help            held-channel calls and text pages

    console monitor                            listen on the station's receive device
    console monitor --freq 7104                after setting the rig's dial, once
    console monitor --kiwi HOST --freq 7104 --span 12000   a remote receiver, any width
    console monitor --minutes 30               and stop
    console monitor --wav FILE                 replay a recording, as fast as it decodes
    console monitor --arm NAME                 rehear one of our arms, our keyings labelled
    console monitor --dial 7104000             label a run whose CAT is down
    console monitor --no-record                events only, no audio to disk
    console monitor --no-rtty-usos             keep RTTY in figures across spaces
    console monitor --wav FILE --whole-band    only the decoders unshifted over the whole band
    console monitor --wav FILE --per-track     only each track's own decoders

    console pactor monitor                    PACTOR only, on the current dial
    console pactor monitor --wav DIR --exhaustive   a capture decoded whole, against its own run
    console rtty monitor --freq 14080          tune once (kHz), then listen
    console rtty qso --freq 14080              the RTTY terminal; you key every over
    console voice test                        speakers/microphone, no rig
    console voice fly --dial 14.285 --cq --execute   supervised SSB; Enter keys each over
    console vara monitor NS0A --band 40        listen on a saved peer channel
    console stanag4285 monitor --mode 1200L    choose the receive rate/interleaver
    console monitor --list-modes              every single-mode monitor and alias

`monitor` runs the whole-band and the per-track decoders together by default.
`--per-track` alone is a comparison mode: on this station's own recordings it
misses frames the whole-band decoders find, our keyings under the mute and the
answers at the unmute. Under `--arm` a PACTOR-1 connect naming the station the
arm called is ours, which would mislabel a third station calling that gateway.

One campaign over a band calls every station in the mode that is right for it.
The words before the first `--with` are the ones every mode reads; the words
after each `--with` are that mode's own, and are exactly what `console <mode>
campaign` would take.

A flight requires `--dry-run` or `--execute`. Sabir's dry run reads CAT when
the channel is omitted; it never tunes, records remotely or transmits.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from consolelib import (arm, campaign, capability, claim, fingerprints, logbook, modes, multimode,
                        power, roster, station)

INTERRUPTED = 130


def help_text():
    text = __doc__
    if capability.windows():
        text += '\n\nCtrl-C stops the session. Ctrl-Break is the hang-up key.'
    return text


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
    if mode.name in ('pactor', 'vara', 'ardop', 'rpr'):
        flight.add_argument('--idcall', help='CW station callsign, independent of the digital caller; '
                            'default: IDCALL, [station] idcall, then digital mycall')
    flight.add_argument('--send', metavar='FILE|delivery|long|noise[:SIZE]|outbox',
                        help='a message to send; `delivery` sends a test message addressed out of Winlink, '
                             'its subject naming this gateway and mode; `long` sends lorem text '
                             '(about 11.6 KB raw, 4.1 KB compressed) so the link can step up; '
                             '`noise:SIZE` attaches SIZE random bytes, which B2F cannot compress, to the '
                             "delivery test, whose body gives the file's name, size and SHA-256; SIZE is "
                             'bytes or KiB with a k suffix (default 4k, at most 64k); `outbox` offers all '
                             'queued messages, oldest first. Accepted messages move to sent/ only '
                             'after the mail session completes. Default: fetch all waiting mail and close cleanly.')
    from consolelib.mail import receive_arguments
    receive_arguments(flight)
    if mode.name in modes.KNOWN:
        flight.add_argument('--mail-sid', dest='client_sid', default='',
                            help='client name and version to announce; defaults to [station] client_sid')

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
    parser = argparse.ArgumentParser(prog=f'console {mode.name}', description=help_text(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('monitor', parents=[monitor_parser(mode.name)], add_help=False,
                        help='receive only this protocol, on the current dial or a named channel')
    if mode.name == 'pactor':
        import corpus_watch
        commands.add_parser('collect', parents=[corpus_watch.parser()], add_help=False,
                            help='receive-only corpus watch ranked by Winlink sessions')
    listed = commands.add_parser('peers', help=f'the {mode.name} channels this station has worked')
    roster.peer_arguments(listed)
    if mode.refresh:
        listed.add_argument('--refresh', action='store_true',
                            help='rebuild the roster from the live gateway listing and say '
                                 'what was added, dropped or changed')
    commands.add_parser('levels', help='the per-phase power presets')
    level = commands.add_parser('gain', help='what the codec gain should be for what is on the band')
    level.add_argument('--seconds', type=float, default=20.0, help='how long to listen')
    level.add_argument('--device', help=f'default {station.AUDIO_DEVICE}; name the tap to do the tap')
    level.add_argument('--set', dest='apply', action='store_true',
                       help='write the scalar it recommends; without this it only says')
    dump = commands.add_parser('rig', help='the same readback an arm takes, off the air')
    dump.add_argument('--json', dest='as_json', action='store_true', help='the raw record')
    dump.add_argument('--against', metavar='ARM',
                      help='an arm name under arms/, or a path to a provenance.json')
    dump.add_argument('--watch', type=float, default=0, metavar='S',
                      help='re-read every S seconds and print only what moved')
    dump.add_argument('--band', type=int, metavar='M',
                      help="name a band and the codec line reads exactly as an arm's does")
    recent = commands.add_parser('status', help='recent arms and their verdicts')
    recent.add_argument('--limit', type=int, default=12,
                        help='how many recent arms to show (default %(default)s)')

    air = commands.add_parser('fly', help='one arm; --dry-run prints it and opens nothing',
                              usage=f'console {mode.name} fly PEER (--sense | --pounce SECONDS | --force) '
                                    '[--dry-run | --execute] [options]',
                              formatter_class=sections_help)
    air.add_argument('peer', help=f'a call, full ID from `console {mode.name} peers`, or last to repeat the last channel')
    flight = air.add_argument_group('flight')
    flight.add_argument('--band', type=int, choices=tuple(mode.bands),
                        help='the band to call on, in metres')
    fly_arguments(air, mode, mode.arguments, flight)

    many = commands.add_parser(
        'campaign', help='one arm at each open channel on a band, again until it answers',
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--kiwi', metavar='HOST[:PORT]', help='a remote KiwiSDR, in IQ')
    source.add_argument('--wav', metavar='PATH',
                        help='replay a recording, or the capture directory a monitor or a '
                             'flight wrote, as fast as it decodes')
    source.add_argument('--arm', metavar='NAME', help='rehear one of our arms off its tap')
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
                       const='per-track', help="only each track's own decoders")
    parser.set_defaults(dispatch='both')
    parser.add_argument('--list-modes', action='store_true', help='list passive monitor commands')
    if mode:
        parser.add_argument('peer', nargs='?', help='saved callsign or full peer channel ID')
        parser.add_argument('--peer', dest='peer_option', help='same as the optional peer argument')
        parser.add_argument('--band', type=int, metavar='M', help='select a peer channel on this band')
        parser.add_argument('--mode', metavar='NAME', help='receive waveform setting; see --list-modes')
        parser.add_argument('--framing', default='SYNC', metavar='SYNC|8N1|7E1',
                            help='Bateleur character framing (default: raw synchronous bytes)')
        parser.add_argument('--bit-order', choices=('lsb', 'msb'), default='lsb',
                            help='bit order of each received character (default %(default)s)')
        parser.add_argument('--audio-centre', type=float, default=700, metavar='HZ',
                            help='CW audio tone (default: 700 Hz)')
        parser.set_defaults(monitor_mode=mode, dispatch='whole-band')
    return parser


def log_parser():
    parser = argparse.ArgumentParser(
        prog='console log',
        description='Every arm this station has flown, across modes, read out of the '
                    'provenance each one wrote. Nothing here writes anything.')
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
                    'off the transcripts the arms already wrote. Derived, and regenerable.')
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
        for line in (mode.refresh(mode) if getattr(args, 'refresh', False)
                     else roster.spell_peers(mode, args)):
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
    if args.action == 'campaign':
        return campaign.run(mode, args, now)
    plan = arm.plan(mode, args, now)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        print(arm.spelled(plan))
        arm.warn_after_robust_p3(mode, plan)
        if args.qualify:
            print(f'A flight would put the snapshot {args.qualify} names on this arm\'s '
                  'PYTHONPATH and refuse, before the lock, anything the interpreter '
                  'resolved elsewhere. Nothing is imported in a dry run.')
        return 0
    return arm.fly(mode, plan, args.qualify)


def run(argv):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(help_text().strip())
        return 0 if argv else 2
    try:
        if argv[0] == 'wl':
            from consolelib import mail
            return mail.run_namespace(argv[1:])
        if argv[0] == 'power':
            capability.check('power', 'cat')
        if argv[0] == 'logbook':
            from desk.face import main
            return main(argv[1:])
        if argv[0] in ('attach', 'own', 'release'):
            parser = argparse.ArgumentParser(prog=f'console {argv[0]}')
            parser.add_argument('station', nargs='?')
            if argv[0] == 'own':
                parser.add_argument('--receive', action='store_true')
            args = parser.parse_args(argv[1:])
            if argv[0] == 'own':
                result = claim.own(args.station, receive=args.receive)
            else:
                client = getattr(claim, argv[0])(args.station)
                result = client.state() if client is not None else {'state': 'not running'}
            print(json.dumps(result, indent=2))
            return 0
        if argv[0] == 'setup':
            from consolelib import onboarding
            return onboarding.setup(argv[1:])
        if argv[0] == 'winlink':
            from consolelib import onboarding
            return onboarding.winlink(argv[1:])
        if argv[0] == 'voice':
            capability.check('voice', 'voice')
            from consolelib import voice
            return voice.run(argv[1:])
        if len(argv) >= 2 and argv[1] == 'monitor':
            from consolelib import monitor, monitor_modes
            mode = monitor_modes.canonical(argv[0])
            args = monitor_parser(mode).parse_args(argv[2:])
            if args.peer and args.peer_option:
                raise ValueError('Give a peer once, as an argument or --peer.')
            args.peer = args.peer or args.peer_option
            args.console_argv = argv
            return monitor.report(args)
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
        if argv[0] == 'sabir':
            from consolelib import sabir
            return sabir.run(argv[1:])
        if argv[0] in ('hflink', 'ale', 'selcall'):
            capability.check(argv[0], 'hflink' if argv[0] == 'ale' else argv[0])
            from consolelib import hflink
            return hflink.run(argv[1:], family=argv[0])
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
    argv = list(sys.argv[1:] if argv is None else argv)
    # Editing and listing mail are local file operations, with no hardware lease.
    if argv[:1] != ['wl'] or argv[:3] == ['wl', 'mail', 'listen']:
        claim.hardware.reserve()
    try:
        return run(argv)
    except KeyboardInterrupt:
        print('\ninterrupted.', file=sys.stderr)
        return INTERRUPTED


if __name__ == '__main__':
    raise SystemExit(main())
