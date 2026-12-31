# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Contact CHAT stations over VARA.

The session listens on the band's calling frequency and lists the stations and
CQs it hears. Type /answer N to answer one, /cq to call CQ, or /call CALL to call
a station; each goes out on your word. Incoming calls are answered until you type
/auto off. After a contact the session returns to the calling frequency.
/help lists the commands, and /help COMMAND explains one.

With `--channel pchatBAND` or a saved channel that defaults to PACTOR, the session runs
as in `console pactor chat`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from hfmodem.core import quiet
from hfmodem.core.config import add_answer_width, add_recognition
from hfmodem.contact.chat_channels import MODES, mode_list
from hfmodem.contact.vchat import (AWAY_LINK_S, BANDWIDTHS, BEACON_MIN, CALLING_HZ, CLEAR_S,
                                   CQ_FRAMES, CQ_PERIOD_S, DEFAULT_BW, SLOT_WAIT_S,
                                   SNIFF_S, emit_tag)
from hfmodem.station import pskreporter
from . import arm, operator, rtty, station

HOLDS = SimpleNamespace(name='vara', lock=operator.mode_root('vara-chat') / 'arm.lock',
                        arms=operator.mode_root('vara-chat') / 'sessions')
PROFILE = ('name', 'qth', 'loc', 'services')
#: Bands in the CHAT calling plans.
BANDS = tuple(sorted({*CALLING_HZ, 160, 60, 6}))
BW_HELP = (f'VARA call and CQ width. Defaults to {DEFAULT_BW} Hz in CHAT over VARA or the widest call '
           'that fits a slot in multimode chat. Answers 500, 2300 and 2750 Hz callers where the band rules '
           'allow. /answer uses the width advertised in the CQ.')


def add_bandwidth(parser, *, multimode, default=None):
    choices = sorted((*BANDWIDTHS, 2000, 2400, 2450, 2800)) if multimode else BANDWIDTHS
    help_text = BW_HELP + (' Use 2000 or 2400 for the ARDOP ceiling or 2800 for OHF 2800.' if multimode else '')
    parser.add_argument('--bw', type=int, choices=choices, default=default, help=help_text)
    add_answer_width(parser)


def answer_limit(args, cfg):
    return getattr(args, 'answer_bw', None) or getattr(getattr(cfg, 'listener', None), 'answer_bw', None)


def answer_notice(limit):
    return f'Answer limit is {limit} Hz, including upgrades.'


def answer_modes(modes, limit, say):
    from hfmodem.contact.chat_geometry import FORMS
    if limit is None:
        return modes
    kept = []
    for mode in modes:
        carrier = MODES[mode]
        minimum = FORMS[carrier.ceilings[0][0]].nominal_hz
        if minimum <= limit:
            kept.append(mode)
        else:
            reason = f'{carrier.name} needs at least {minimum} Hz. It will not start.'
            if len(modes) == 1:
                raise ValueError(f'{reason} {answer_notice(limit)}')
            say(reason)
    return kept


def chosen_modes(text):
    try:
        return mode_list(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def add_modes(parser):
    parser.add_argument('--modes', type=chosen_modes, action='extend', metavar='MODE,MODE',
                        help='listen and answer in the modes named, as in vara,ardop,sabir. Use /monitor to change '
                             f'modes later. Defaults to [listener] modes, else {", ".join(MODES)}')
    parser.add_argument('--only', dest='modes', type=chosen_modes, action='extend', help=argparse.SUPPRESS)


PACTOR = """Contact CHAT stations over PACTOR.

The session listens on the band's wide CHAT calling frequency (7120 kHz USB on 40 m)
and lists the beacons, CQs and broadcasts it hears. --channel names another
channel, such as vchat40 for 500 Hz, pchat80 for wide signals or a saved ID.

/answer N and /call CALL use the levels that fit. Beacons and broadcasts
use PACTOR-1 with a robust lead where it fits. A contact left on
the calling frequency closes after 4 minutes, with warnings. Incoming calls are
answered until you type /auto off.
/help lists the commands, and /help COMMAND explains one.

A literal \\n in --name or --qth is sent as a line break.
"""


ANY = """Run CHAT in every mode this station answers, on one frequency at a time.

All the modes listen together, and incoming calls in any of them are answered
until you type /auto off. --modes vara,ardop keeps to those, which takes less
computing; /monitor turns modes on and off while it runs. The session starts on the narrow CHAT calling frequency of
--band; --channel starts it elsewhere: vchat20 is narrow on 20 m, pchat20
is wide. /channel ID and /band N [vara|pactor|js8] move it.

One list holds everyone heard. /answer N answers in the mode that station used,
moving to its channel first; /call CALL uses the mode CALL was last heard in.
/mode sets the mode for /cq, /beacon and /call when nothing else decides it.
/help lists the commands, and /help COMMAND explains one.
"""


def parser(protocol='vara'):
    p = argparse.ArgumentParser(prog=f'console {protocol} chat' if protocol else 'console chat',
                                description=PACTOR if protocol is not None and MODES[protocol].levels else ANY if protocol is None else __doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.set_defaults(pactor=protocol == 'pactor')
    from hfmodem.core.rfgain import add_choice
    add_choice(p)
    from hfmodem.core import rxwidth
    rxwidth.add_choice(p)
    if protocol is not None:
        p.add_argument('--ui', choices=('auto', 'textual', 'line'), default='auto',
                       help='chat interface (default: sense a rich terminal)')
    else:
        add_modes(p)
        p.add_argument('--mail', action='store_true', help='also answer P2P mail on this listener')
        p.add_argument('--ale', action='store_true', help='scan for mail in [protocols.ale.options] scan_minutes')
        p.add_argument('--rp-gateway', action='store_true', help='exchange office and personal RadioPost mail on the registered call')
        p.add_argument('--radiopost', action='store_true', help='answer directly on RadioPost calls outside the gateway')
        p.add_argument('--bbs-answer', action='store_true',
                       help='answer every caller, in any mode, into the BBS (/bbs answer off stops it)')
        p.add_argument('--advertise', metavar='"BANDS [MODES] every N [dwell S]"',
                       help='from the home --dial, make advertising trips to those bands\' calling frequencies '
                            '(/advertise)')
        add_mail_advertising(p)
        p.add_argument('--advertise-text', metavar='TEXT',
                       help='the trip broadcast (default: call, board, home dial, games and modes)')
    p.add_argument('--no-answer', action='store_true',
                   help='start with auto-answer off; /auto on turns it on'
                        + ('; with --mail, calls to the mail callsign are still answered' if protocol is None else ''))
    p.add_argument('--quiet', action='store_true',
                   help='receive only: nothing is transmitted, whatever is typed or received, until the session ends')
    p.add_argument('--channels', type=Path, help='saved channel JSON file')
    p.add_argument('--channel', help='start on vchatBAND (500 Hz), pchatBAND (wide) or a saved channel')
    if protocol is not None:
        p.add_argument('--heard-events', type=Path, help='read-only PACTOR CHAT monitor JSONL history')
    p.add_argument('--band', type=int, choices=BANDS, default=20,
                   help='the band to start on (default 20)' if protocol is None else
                        'the band whose calling frequency to monitor (default 20)')
    p.add_argument('--dial', type=int, metavar='HZ', help='start on this USB dial')
    add_bandwidth(p, multimode=protocol is None, default=DEFAULT_BW if protocol else None)
    helps = dict(loc='sent as <LOC:...> in the opening and in the beacon '
                     '(default [station] grid; not sent when there is none)',
                 services='sent as <S:...> in the opening report')
    for field in PROFILE:
        p.add_argument('--' + field, help=helps.get(field, f'sent as <{field.upper()}:...> in the opening'))
    p.add_argument('--bbs-directory', help='serve this directory and advertise BBS; overrides station.toml')
    p.add_argument('--no-bbs', action='store_true', help='disable the configured BBS export')
    p.add_argument('--bbs-config', help='shared BBS config; overrides station.toml [bbs] config')
    p.add_argument('--no-bbs-service', action='store_true', help='disable interactive BBS service')
    pskreporter.add_choice(p)
    if protocol is None:
        add_recognition(p)
    p.add_argument('--idcall', help='CW call for the closing ID (default IDCALL, [station] idcall, then MYCALL)')
    p.add_argument('--kiwi', nargs='?', const='', metavar='HOST',
                   help='place a KiwiSDR witness, preferring HOST when one is named')
    p.add_argument('--dry-run', action='store_true', help='print the plan and stop')
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(p)
    p.add_argument('--record', type=Path, help='select everything and its destination')
    p.add_argument('--no-record', action='store_true', help='select off')
    return p


def recognition_words(args):
    return [f'--{"" if value else "no-"}{name}' for name in ('recognize', 'upgrade', 'wide')
            if (value := getattr(args, name, None)) is not None]


def add_mail_advertising(p):
    p.add_argument('--advertise-mail', action='store_true',
                   help='announce mail services in place of the beacon on --advertise trips')
    p.add_argument('--advertise-names', action='store_true',
                   help='include calls with waiting mail in --advertise-mail reports')


def plan(args, now, talk=None):
    """`talk` is a station to call, the `Way`s to reach it, and whether to probe for it."""
    from hfmodem.contact.chat_channels import spoken_modes
    from hfmodem.core import config
    from hfmodem.bbs.config import configured_path

    agnostic = getattr(args, 'agnostic', False)
    hush = getattr(args, 'quiet', False)
    if hush:
        if sends := quiet_conflicts(args, talk=talk):
            raise ValueError(f'--quiet transmits nothing, and {" and ".join(sends)} would; leave one of them out')
        if getattr(args, 'kiwi', None) is not None:
            raise ValueError('--quiet makes no witness recording; leave out --kiwi')
        args.no_bbs = args.no_bbs_service = True
    station_path = os.environ.get(config.STATION_ENV)
    if not station_path and (station.ROOT / 'station.toml').is_file():
        station_path = station.ROOT / 'station.toml'
    board_path = (None if getattr(args, 'no_bbs_service', False) else
                  configured_path(getattr(args, 'bbs_config', None), station_path=station_path))
    args.bbs_config = str(board_path) if board_path is not None else None

    if getattr(args, 'bbs_config', None) and not getattr(args, 'no_bbs_service', False):
        # Reject bad/conflicting catalogs before the shell launcher touches radio setup.
        from hfmodem.bbs.config import load as load_bbs
        from hfmodem.bbs.service import catalog_root
        from hfmodem.contact.bbs import HostCatalog
        from hfmodem.contact.bbs_server import configured_directory
        board = load_bbs(args.bbs_config)
        root = catalog_root(board, configured_directory(getattr(args, 'bbs_directory', None)))
        if root is not None:
            check = HostCatalog()
            try:
                check.enable(root)
            finally:
                check.close()
    selection = station.resolve_selection()
    limit = answer_limit(args, selection._STATION_CONFIG)
    notices = [answer_notice(limit)] if limit else []
    if agnostic:
        # A call to a station takes the mode it needs, whatever the station usually listens in.
        usual = () if talk is not None or getattr(args, 'call', None) else getattr(
            getattr(selection._STATION_CONFIG, 'listener', None), 'modes', ())
        requested = list(mode_list(','.join(getattr(args, 'modes', None) or usual or MODES)))
        args.modes = answer_modes(requested, limit, notices.append)
    selected_channel = start_channel(args) if agnostic else saved_channel(args)
    launch_channel = selected_channel
    if agnostic and not args.channel and args.bw == 2800:
        from hfmodem.contact.chat_roam import home_channel
        args.dial = args.dial or selected_channel.dial_hz
        selected_channel = home_channel(args.dial, selected_channel.band, width=2800)
    if agnostic and not args.channel and args.dial is not None and args.modes in (['ion'], ['modem73']):
        from hfmodem.contact.chat_channels import fixed_channel
        selected_channel = fixed_channel(selected_channel, args.modes[0])
        args.bw = selected_channel.slot_width_hz
    if not hush:
        station.warn_receive_only(selection)
    from hfmodem.core.recording import resolve_recording
    selected = resolve_recording(getattr(args, 'recording', None), config=selection._STATION_CONFIG,
        record=getattr(args, 'record', None), no_record=getattr(args, 'no_record', False), environ=dict(os.environ))
    stamp = now.strftime('%Y%m%dT%H%M%S%fZ')
    directory = Path(args.record) if getattr(args, 'record', None) is not None else HOLDS.arms / stamp
    pactor = selected_channel is not None and MODES[selected_channel.protocol].levels and not agnostic
    verb = 'chat' if agnostic else 'pactor-chat' if pactor else 'vara-chat'
    if agnostic:
        args.band = selected_channel.band
        dial = (selected_channel.dial_hz if args.dial is None else in_band(args.dial, args.band))
    elif not pactor and args.band not in CALLING_HZ:
        raise ValueError(f'CHAT over VARA has no calling frequency on {args.band} m')
    else:
        dial = CALLING_HZ[args.band] if args.dial is None else in_band(args.dial, args.band)
    if getattr(args, 'heard_events', None) is not None and not args.heard_events.is_file():
        raise ValueError('heard-events must name an existing monitor JSONL file')
    if not agnostic and args.bw != DEFAULT_BW and not pactor:
        print(f'warning: CHAT keeps its calling frequencies and slots at {DEFAULT_BW} Hz; '
              f'this session calls at {args.bw} Hz')
    head = quiet_command(verb, selection) if hush else station.launcher_command(verb) + [str(dial)]
    command = [*head, '--band', str(args.band),
               *([] if pactor or args.bw is None else ['--bw', str(args.bw)]), '--session', str(directory)]
    if limit:
        command += ['--answer-bw', str(limit)]
    ale = None
    if agnostic and getattr(args, 'ale', False):
        from .ale_gateway import Plan
        if talk or getattr(args, 'call', None):
            raise ValueError('--ale needs a listener without an initial call')
        if not station_path:
            raise ValueError('--ale needs a station file with [protocols.ale.options]')
        ale = Plan.listener(station_path, args.modes, args)
        command += ['--ale']
    if agnostic and requested != list(MODES):
        command += ['--modes', ','.join(requested)]
    if agnostic and getattr(args, 'mail', False):
        command += ['--mail']
    if agnostic and getattr(args, 'rp_gateway', False):
        command += ['--rp-gateway']
    if agnostic and getattr(args, 'radiopost', False):
        command += ['--radiopost']
    if talk is not None:
        command += ['--talk', talk[0], *['--find'] * talk[2], *(word for way in talk[1] for word in ('--way', way.word()))]
    if getattr(args, 'call', None):
        command += ['--call', args.call]
    if selected_channel is not None:
        command += [*(['--channels', str(args.channels)] if args.channels else []),
                    '--channel', launch_channel.id]
    if getattr(args, 'heard_events', None) is not None:
        command += ['--heard-events', str(args.heard_events)]
    if getattr(args, 'ui', 'auto') != 'auto':
        command += ['--ui', args.ui]
    if getattr(args, 'no_answer', False):
        command += ['--no-answer']
    if getattr(args, 'dial', None) is not None:
        command += ['--dial', str(dial)]
    if getattr(args, 'no_bbs', False):
        command += ['--no-bbs']
    elif getattr(args, 'bbs_directory', None) is not None:
        command += ['--bbs-directory', args.bbs_directory]
    if getattr(args, 'no_bbs_service', False):
        command += ['--no-bbs-service']
    elif getattr(args, 'bbs_config', None):
        command += ['--bbs-config', args.bbs_config]
    if getattr(args, 'bbs_answer', False):
        if not args.bbs_config:
            raise ValueError('--bbs-answer needs a board: [bbs] config in station.toml or --bbs-config')
        command += ['--bbs-answer']
    if getattr(args, 'advertise_text', None) and ('<GW:' in args.advertise_text or '<GWM:' in args.advertise_text):
        raise ValueError('GW and GWM tags are reserved for --advertise-mail')
    if getattr(args, 'advertise_names', False) and not args.advertise_mail:
        raise ValueError('--advertise-names needs --advertise-mail')
    if getattr(args, 'advertise_mail', False):
        if not args.advertise or args.advertise_text or not (args.rp_gateway or args.radiopost or args.mail):
            raise ValueError('--advertise-mail needs --advertise and mail answering, without --advertise-text')
        cfg = selection._STATION_CONFIG
        if not cfg or cfg.station.transmit is not True:
            raise ValueError('mail announcements need [station] transmit = true')
        command.append('--advertise-mail')
        if args.advertise_names:
            command.append('--advertise-names')
    if getattr(args, 'advertise', None):
        if args.dial is None:
            raise ValueError('--advertise needs --dial, the home dial the trips leave from and return to')
        command += ['--advertise', args.advertise]
        if args.advertise_text:
            command += ['--advertise-text', args.advertise_text]
    if (choice := getattr(args, 'pskreporter', None)) is not None:
        command += ['--pskreporter' if choice else '--no-pskreporter']
    command += recognition_words(args)
    if getattr(args, 'rx_width', None):
        command += ['--rx-width', args.rx_width]
    if getattr(args, 'rf_gain', None) is not None:
        command.append('--rf-gain' if args.rf_gain else '--no-rf-gain')
    reports = pskreporter.wanted(selection._STATION_CONFIG, choice)
    if args.idcall is not None:
        command += ['--idcall', args.idcall]
    env = dict(CAT_PORT=selection.CAT_PORT, **({} if hush else dict(PTT_PORT=selection.PTT_PORT)),
               HFMODEM_STATION=os.environ.get(config.STATION_ENV)
                              or str(station.ROOT / 'station.toml'))
    env['HFMODEM_RECORDING'] = selected.policy
    if args.loc is None:
        args.loc = station.station_grid(dict(env=env)) or None
    for field in PROFILE:
        value = getattr(args, field)
        if value is not None:
            emit_tag('S' if field == 'services' else field.upper(), value)
            command += ['--' + field, value]
    if selection.RIG_NAME != 'ft891':
        env['HFMODEM_RIG'] = selection.RIG_NAME
    answers = ('quiet: receive only; nothing is transmitted' if hush else
               'incoming calls are answered until /auto off' if not getattr(args, 'no_answer', False) else
               'incoming calls go unanswered until /auto on, except calls to the mail callsign'
               if getattr(args, 'mail', False) else 'incoming calls go unanswered until /auto on')
    if hush and notices:
        answers += '. ' + ' '.join(notices)
        notices = []
    if agnostic:
        from hfmodem.contact.chat_geometry import modem_caps
        cfg = selection._STATION_CONFIG
        caps = modem_caps(selected_channel, answer_bw=limit, protocols=getattr(cfg, 'protocols', None))
        beacons = "|".join(mode for mode, one in MODES.items() if one.beacons)
        speeds = [f'{one.name} uses {one.speed(caps[mode])}'
                  for mode in args.modes if (one := MODES[mode]).speed]
        return dict(arm=f'chat-{stamp}', directory=str(directory), mode='chat', call='',
                    band_m=selected_channel.band, dial_hz=dial, bandwidth_hz=args.bw, locator=args.loc,
                    protocol=selected_channel.protocol, profile=selected_channel.profile,
                    channel=selected_channel.id, protocols=args.modes,
                    **({'ale': ale.preview(None)} if ale else {}),
                    pskreporter=reports,
                    rig=selection.RIG_NAME, rig_mode=cfg.rig.mode if cfg else 'PKTUSB',
                    power_w=cfg.rig.power_w if cfg else None,
                    power_clamp_w=cfg.rig.power_clamp_w if cfg else None,
                    flow=[*notices, *speeds, f'the rig is claimed once; {spoken_modes(args.modes)} '
                          'run in-process on one listener, '
                          'all of them receiving on one channel; /monitor turns modes on and off',
                          f'starts on {selected_channel.id}; /channel ID and /band N [vara|pactor] move, '
                          'read back before anything keys',
                          'one heard list: /answer N moves to where N was heard; /call CALL uses the mode CALL '
                          'was last heard in, else the default; /call CALL [MODE]',
                          f'/beacon hop [auto] BANDS [{beacons}] [every MINUTES] visits the calling frequencies '
                          'on each band. Each mode beacons where it fits once the channel clears. '
                          'The default interval is 15 minutes and the minimum is 5.',
                          '/cq, /beacon now, /answer and /call act at once and hold the hop until the contact '
                          'ends; a step due during a link waits a full interval',
                          answers,
                          'a channel whose readback fails leaves the hop until named again; '
                          'a protocol that stops leaves the other carrying the session',
                          *(['every caller enters the BBS once its link settles; on a calling channel it types '
                             'BBS and moves off first; typing here takes a link back']
                            if getattr(args, 'bbs_answer', False) else []),
                          *([f'Mail announcement from armed services on {args.advertise}, home {dial} Hz, '
                             'waiting calls ' + ('on' if args.advertise_names else 'off')]
                            if getattr(args, 'advertise_mail', False) else []),
                          *([f'advertising trips {args.advertise} from home {dial} Hz: beacon and broadcast the '
                             'home dial at each calling frequency, listen, return; a caller is invited home']
                            if getattr(args, 'advertise', None) and not getattr(args, 'advertise_mail', False) else [])],
                    adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                    console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                    env=env, command=command, recording=dict(policy=selected.policy, source=selected.source))
    if pactor:
        cfg = selection._STATION_CONFIG
        from hfmodem.contact.chat_geometry import FORMS, fits
        wide = fits(selected_channel, FORMS['robust-unproto'])
        return dict(arm=f'{verb}-{stamp}', directory=str(directory), mode='chat', call='',
                    band_m=args.band, dial_hz=dial, locator=args.loc, protocol='pactor',
                    profile=selected_channel.profile, channel=selected_channel.id,
                    pskreporter=reports,
                    rig=selection.RIG_NAME, rig_mode=cfg.rig.mode if cfg else 'PKTUSB',
                    power_w=cfg.rig.power_w if cfg else None,
                    power_clamp_w=cfg.rig.power_clamp_w if cfg else None,
                    flow=[*notices, 'the rig is claimed, tuned to the dial in its data mode and set to the station power',
                          "shrike's PACTOR runs in-process behind a private PTC; heard beacons, CQs and "
                          'broadcasts list as they come',
                          '/answer N and /call CALL use the levels that fit. '
                          '[p1|p2|p3|p4] [normal|robust|longpath] set the highest level and name the call',
                          'a link left on the calling dial closes at 4 min',
                          '/cq, /beacon now and /all TEXT use PACTOR-1 unproto'
                          + (' with a robust lead for beacons and broadcasts' if wide else ''),
                          f'{answers}; /bye ends a link, /quit the session'],
                    adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                    console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                    env=env, command=command,
                    recording=dict(policy=selected.policy, source=selected.source))
    return dict(arm=f'vara-chat-{stamp}', directory=str(directory), mode='chat', call='',
                band_m=args.band, dial_hz=dial, bandwidth_hz=args.bw, locator=args.loc,
                protocol='vara', profile='vchat', channel=selected_channel.id if selected_channel else None,
                pskreporter=reports,
                flow=[*notices, 'monitor the calling frequency; list heard CQs as they come',
                      "/answer N: QSY to that CQ's slot at its bandwidth and connect",
                      f'/cq [SLOT]: sniff the slot for {SNIFF_S} s, send {CQ_FRAMES} CQFRAMEs '
                      f'{CQ_PERIOD_S:g} s apart on the calling frequency, wait {SLOT_WAIT_S} s on the slot',
                      f'/cq [SLOT] repeat: the same, {SLOT_WAIT_S} s back on the calling frequency '
                      'between cycles, until a station connects or /stop',
                      '/call CALL [SLOT]: connect on the slot, or on the calling frequency',
                      'after a contact, or a CQ nobody answers, return to the calling frequency',
                      f'/beacon [MINUTES|now|force|off]: CALL-9 on the calling frequency every {BEACON_MIN} min '
                      f'(or whole MINUTES, 5 at the lowest, which also lowers /beacon min) while monitoring, once clear {CLEAR_S} s; '
                      'now sends once without changing the timer; force sends once despite QRM; '
                      'off resets the timer and cancels a pending one-shot',
                      '/beacon hop BANDS [every MINUTES]: rotate through calling channels; '
                      'default 15 min, 5 at the lowest; one clear-channel beacon on arrival',
                      '/beacon hop auto [BANDS] [every MINUTES]: choose using local heard activity; '
                      'explore every third choice; /beacon hop status shows the schedule; /beacon off stops hopping',
                      answers,
                      '/band N: the calling frequency of band N, refused while linked or keying; '
                      'the filters are set again and read back, and the witness moves with it',
                      '/away [MESSAGE]: turns auto-answer on; a caller gets <AWAY> and the message, may leave a VMail, is '
                      f'acknowledged with <SMR> and closed after it or at {AWAY_LINK_S // 60} min; '
                      '/back counts the new VMails',
                      '/vmail lists the VMail mailbox, /vmail N reads one, /vmail send SUBJECT '
                      'composes one for the linked station; /vmail pending lists parked-mail notices, '
                      '/vmail collect [CALL] connects to collect (default: the linked station), /vmail dismiss CALL removes a notice'],
                adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                env=env, command=command, recording=dict(policy=selected.policy, source=selected.source))


def pactor_distances(home, talk=None):
    """Read the local roster once, before chat starts taking calls."""
    from hfmodem.core.locator import grid_miles
    from . import roster

    miles = {}
    try:
        listing = operator.read_roster(operator.mode_root('pactor') / 'peers.json')
        for peer in listing['peers']:
            distance = grid_miles(home, peer.get('grid'))
            if distance == float('inf'):
                distance = roster.distance_km(peer) / 1.609344
            if distance < float('inf'):
                for call in (peer['call'], peer.get('bbs')):
                    if call:
                        miles[call.upper()] = distance
        if talk and talk not in miles:
            # The directory also knows stations heard since the last roster refresh.
            from . import directory
            miles[talk] = next((one['miles'] for one in directory.known(talk)
                                if one['miles'] < float('inf')), float('inf'))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return miles


def pchat_channel(band):
    """The wide CHAT calling channel on `band`, saved as `pchat<band>`."""
    from hfmodem.contact.chat_channels import pchat_channel as builtin_pchat
    from hfmodem.contact.pchat import CALLING_HZ as PCHAT_HZ
    if band not in PCHAT_HZ:
        raise ValueError(f'CHAT over PACTOR has no calling dial on {band} m')
    return builtin_pchat(band)


def pactor_channel(channel):
    """A saved plan for CHAT over PACTOR. A `ptc` option from the external-PTC days is ignored."""
    from dataclasses import replace
    options = dict(channel.options)
    if 'ptc' in options:
        print(f'{channel.id}: ignoring its old ptc option; the chat runs PACTOR in-process')
        del options['ptc']
    if options:
        raise ValueError('CHAT over PACTOR takes no link options')
    return replace(channel, options=())


def band_channel(channels, band):
    """The saved plan for that band, else its wide CHAT calling channel."""
    from hfmodem.contact.chat_channels import Channels
    if channels:
        saved = [c for c in Channels(channels).entries.values() if MODES[c.protocol].levels and c.band == band]
        if saved:
            return pactor_channel(saved[0])
    return pchat_channel(band)


def channel_lookup(channels=None):
    """`vchatBAND`, `pchatBAND` or a saved channel's ID; a saved channel stands in
    for the built-in channel of its band."""
    from hfmodem.contact.chat_channels import Channels
    from hfmodem.contact.chat_names import current
    from hfmodem.contact.chat_roam import PREFIX, builtin
    saved = Channels(channels).entries if channels else {}
    standing = {f'{PREFIX[c.protocol]}{c.band}': c for c in reversed(saved.values()) if c.protocol in PREFIX}

    def lookup(ident):
        channel = saved.get(ident) or standing.get(current(ident)) or builtin(ident)
        return pactor_channel(channel) if MODES[channel.protocol].levels else channel
    return lookup


def start_channel(args):
    lookup = channel_lookup(args.channels)
    if args.channel:
        return lookup(args.channel)
    return calling_channel(lookup, args.band, getattr(args, 'modes', None))


def calling_channel(lookup, band, modes=None):
    """The band's narrow CHAT calling channel, or the one of the only mode asked for where that has its own."""
    from hfmodem.contact.chat_roam import NAMED
    alone = NAMED[modes[0]] if modes and len(modes) == 1 and modes[0] in NAMED else 'vchat'
    try:
        return lookup(f'{alone}{band}')
    except ValueError:
        return lookup(f'vchat{band}' if alone == 'pchat' else f'pchat{band}')


def saved_channel(args):
    from dataclasses import replace
    if not getattr(args, 'channel', None) and not getattr(args, 'channels', None):
        return None
    if not args.channel:
        raise ValueError('--channels needs --channel')
    selected = channel_lookup(args.channels)(args.channel)
    if getattr(args, 'pactor', False) and not MODES[selected.protocol].levels:
        selected = replace(selected, protocol='pactor', profile='pchat', slots=(),
                           saved_slots=selected.slot_dials, options=())
    options = dict(selected.options)
    if MODES[selected.protocol].levels:
        selected = pactor_channel(selected)
        args.band, args.dial = selected.band, selected.calling_hz or selected.dial_hz
        return selected
    if not MODES[selected.protocol].split_width:
        raise ValueError(f'use console chat for {selected.id}')
    if set(options) - {'bandwidth'}:
        raise ValueError('unsupported VARA link option')
    args.band, args.dial = selected.band, selected.dial_hz
    args.bw = int(options.get('bandwidth', args.bw))
    if args.bw not in BANDWIDTHS:
        raise ValueError('unsupported VARA bandwidth')
    return selected


def in_band(dial, band):
    from hfmodem.core.band import AMATEUR_HF_BANDS
    if not any(m == band and lo * 1e6 <= dial and dial + 3000 <= hi * 1e6
               for lo, hi, m in (*AMATEUR_HF_BANDS, (50.0, 54.0, 6))):
        raise SystemExit(f'--dial {dial} does not put a 3 kHz passband inside the {band} m band')
    return dial


#: What `--quiet` cannot be given with, by argument name.
SENDING = {'ale': '--ale', 'rp_gateway': '--rp-gateway', 'mail': '--mail', 'radiopost': '--radiopost', 'bbs_answer': '--bbs-answer', 'advertise': '--advertise',
           'advertise_mail': '--advertise-mail', 'advertise_names': '--advertise-names',
           'advertise_text': '--advertise-text', 'bbs_directory': '--bbs-directory', 'call': '--call', 'talk': '--talk'}


def quiet_conflicts(args, talk=None):
    given = [flag for name, flag in SENDING.items() if getattr(args, name, None)]
    return given if talk is None else [*given, f'a call to {talk[0]}']


def quiet_command(verb, selection):
    """The chat itself, with neither the launcher that keys nor a device to key with."""
    from .launch import CHATS
    cfg = selection._STATION_CONFIG
    if not (mycall := os.environ.get('MYCALL') or cfg and cfg.station.mycall):
        raise ValueError('set [station] mycall in station.toml, or MYCALL')
    flags = CHATS[verb][1] if CHATS[verb][0] == 'chat_terminal.py' else ()
    return [sys.executable, str(station.ROOT / 'tools' / 'chat_terminal.py'), *flags, '--quiet',
            '--mycall', mycall,
            '--rx-device', selection.AUDIO_IN]


def fly_quiet(plan):
    """Run the chat in this terminal. It takes the station's receive claim itself."""
    directory = Path(plan['directory'])
    directory.mkdir(parents=True)
    (directory / 'provenance.json').write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    print(header(plan), flush=True)
    process = subprocess.Popen(plan['command'], cwd=station.ROOT, env=dict(os.environ, **plan['env']))
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            pass        # the chat has it too, and closes itself


def fly(plan):
    if plan.get('quiet'):
        return fly_quiet(plan)
    return rtty.fly(plan, holds=HOLDS, header=header)


def header(plan):
    """The launch in one line; the rig readings and the command go to arm.log."""
    if plan.get('quiet'):
        return (f"quiet: receive only; {plan['channel'] or plan['protocol'] + ' chat'} on "
                f"{plan['dial_hz'] / 1e3:.3f} kHz, nothing is transmitted")
    power = plan['readings'].get('rfpower')
    locator = f", locator {plan['locator']}" if plan['locator'] else ', no locator set'
    width = 'in PACTOR' if MODES[plan['protocol']].levels else f"at {plan['bandwidth_hz']} Hz"
    if 'protocols' in plan:
        from hfmodem.contact.chat_channels import spoken_modes
        return (f"chat on {plan['channel']}: {plan['dial_hz'] / 1e3:.3f} kHz, "
                f"{spoken_modes(plan['protocols'])}, "
                + (f'RFPOWER {power}' if power else 'RFPOWER unread') + locator)
    return (f"{plan['protocol']} chat {plan['band_m']} m: calling frequency {plan['dial_hz'] / 1e3:.3f} kHz "
            f"{width}, " + (f'RFPOWER {power}' if power else 'RFPOWER unread')
            + locator)


def run(argv, *, protocol='vara', talk=None):
    """`protocol` None is the protocol-agnostic `console chat`; `talk` is what `plan` takes."""
    args = parser(protocol).parse_args(argv)
    args.console_argv = [*([protocol] if protocol else []), 'chat', *argv]
    args.agnostic = protocol is None
    if protocol is not None and MODES[protocol].levels and not args.channel:
        args.channel = pchat_channel(args.band).id
    built = plan(args, datetime.now(timezone.utc), talk)
    if args.quiet:
        built.update(quiet=True, env=dict(built['env'], **{quiet.ENV: '1'}),
                     flow=[line for line in built['flow'] if line.startswith('quiet')] or built['flow'])
    if not args.quiet and (cfg := station.resolve_selection()._STATION_CONFIG):
        for mode in args.modes if args.agnostic else [built['protocol']]:
            if slow := station.vox_warning(mode, cfg):
                print(slow, flush=True)
    if args.dry_run:
        print(json.dumps(built, indent=2))
        print(arm.spelled(built))
        return 0
    return fly(built)
