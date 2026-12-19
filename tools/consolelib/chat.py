# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""`console vara chat`: an attended Kestrel chat session speaking VARA chat, and its record.

`console pactor chat` (or a PACTOR channel, `--channel pchatBAND` or a saved one)
runs the same session with PACTOR chat stations: the rig is claimed and tuned
the same way, and shrike's PACTOR stack runs in-process in place of VARA.

The session monitors the band's calling frequency and lists the CQs it hears.
`/answer N` QSYs to that CQ's slot at its bandwidth and connects; `/cq [SLOT]` sniffs
a slot, calls CQ twice on the calling frequency and waits on the slot, and with
`repeat` does so until a station connects or `/stop`; `/call CALL
[SLOT]` connects to a station. After a contact, or a CQ nobody answers, the session
is back on the calling frequency. Launching it is the attended start; each answer,
CQ or call is the go-ahead for that transmission. Incoming connects are answered,
as a VARA chat station answers them, until `/auto off`. `/away [MESSAGE]` is the AWAY mode: a
caller gets `<AWAY>` and the message, may leave a VMail, is acknowledged with `<SMR>`
and the link is closed; `/back` says how many arrived. `/vmail` lists the VMail mailbox under the operator-data root, `/vmail N` reads one, and `/vmail send SUBJECT` composes one
for the linked station. `/vmail pending` lists saved parked-mail notices;
`/vmail collect [CALL]` (default: the linked station, else the latest notice) connects and QSYs to collect forwarded mail, and
`/vmail dismiss CALL` removes a notice without deleting mail.
`/band N` moves the session to another band's calling frequency
while nothing is linked or going out, and a KiwiSDR witness moves with it.
`/beacon hop 80 40 20 every 15` rotates through those calling channels;
`/beacon hop auto` selects from them using locally heard activity and
periodic exploration. Each arrival requests one clear-channel beacon once the
band's retune reads back; `/beacon off` stops hopping.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace

from hfmodem.contact.vchat import (AWAY_LINK_S, BANDWIDTHS, BEACON_MIN, CALLING_HZ, CLEAR_S,
                                   CQ_FRAMES, CQ_PERIOD_S, DEFAULT_BW, SLOT_WAIT_S,
                                   SNIFF_S, emit_tag)
from . import arm, operator, rtty, station

HOLDS = SimpleNamespace(name='vara', lock=operator.mode_root('vara-chat') / 'arm.lock',
                        arms=operator.mode_root('vara-chat') / 'sessions')
PROFILE = ('name', 'qth', 'loc', 'services')
#: The VARA chat calling bands and the PACTOR chat ones.
BANDS = tuple(sorted({*CALLING_HZ, 160, 60, 6}))


PACTOR = """`console pactor chat`: a PACTOR chat, in one window.

The rig is claimed, tuned to the channel's calling dial in its data mode and
set to the station power, and shrike's PACTOR stack runs in-process. Heard
PACTOR chat beacons, CQs and broadcasts list as they come. `--channel pchatBAND`
picks the PACTOR chat calling dial on a band (pchat40 is 7120 kHz USB), or name a
saved PACTOR channel with --channels. `/answer N` and `/call CALL` place a
Robust Connect on the calling dial and an ordinary PACTOR-1 call elsewhere,
either upgrading to PACTOR-3; `p1` or `p2` after either caps that link's level
and `normal`, `robust` or `longpath` names the call. A link left on the calling
dial closes at 4 min, with warnings a minute and half a minute ahead. `/cq`,
`/beacon` and `/all` go out as PACTOR-1 unproto; incoming calls are answered
until `/auto off`.
A literal \\n in --name or --qth is sent as a line break.
`/band N` moves to another band's calling dial, `/bye` ends a link and
`/quit` the session. The rig must read back on the dial before anything keys.
"""


ANY = """`console chat`: VARA, PACTOR and ARDOP in one session, on one channel at a time.

The rig is claimed once; all three protocols receive on the listener's one dial.
`vchatBAND` is the VARA chat calling channel on a band and `pchatBAND` the PACTOR chat one;
`--channels FILE` stands a saved PACTOR channel in for the built-in one of its
band. `--band` and `--channel` only choose where the session starts (VARA chat on
the band unless a channel is named).

`/channel ID` and `/band N [vara|pactor]` move, the rig read back before
anything keys; `/band N` alone keeps the protocol. One heard list holds both
protocols: `/answer N` moves to the channel N was heard on, and `/call CALL`
to where CALL was last heard within 15 min (`/call CALL ID` names it). On
PACTOR, `p1|p2|p3|p4` and `normal|robust|longpath` follow either to set the
link's highest level and name the call; `p4` lets one call reach PACTOR-4.
`/beacon hop BANDS [vara|pactor|ardop] [every N]` walks VARA chat then PACTOR chat
within each band. With no mode named, ARDOP also beacons wherever its FEC form fits;
`ardop` alone visits both sets of channels. `/beacon hop auto` chooses
from what was heard, answered and spotted there. `/beacon hop status` shows why.
This console runs in the line terminal.
"""


def parser(protocol='vara'):
    p = argparse.ArgumentParser(prog=f'console {protocol} chat' if protocol else 'console chat',
                                description=PACTOR if protocol == 'pactor' else ANY if protocol is None else __doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    if protocol is not None:
        p.add_argument('--ui', choices=('auto', 'textual', 'line'), default='auto',
                       help='chat interface (default: sense a rich terminal)')
    else:
        p.add_argument('--mail', action='store_true', help='also answer P2P mail on this listener')
        p.add_argument('--mail-ssid', help='mail called callsign; overrides [listener] mail_ssid')
    p.add_argument('--channels', type=Path, help='saved channel JSON file')
    p.add_argument('--channel', help='channel to start on' if protocol is None else 'saved channel to activate')
    if protocol is not None:
        p.add_argument('--heard-events', type=Path, help='read-only PACTOR chat monitor JSONL history')
    p.add_argument('--band', type=int, choices=BANDS, default=20,
                   help='the band to start on (default 20)' if protocol is None else
                        'the band whose calling frequency to monitor (default 20)')
    p.add_argument('--dial', type=int, metavar='HZ', help='start on this USB dial')
    p.add_argument('--bw', type=int, choices=BANDWIDTHS, default=DEFAULT_BW if protocol else None,
                   help=f'VARA bandwidth override (default: channel cap in multimode chat, else {DEFAULT_BW}); '
                        '/answer uses the bandwidth the CQ advertised')
    helps = dict(loc='sent as <LOC:...> in the opening and in the beacon '
                     f'(default [station] grid, else {station.STATION_GRID})',
                 services='sent as <S:...> in the opening report')
    for field in PROFILE:
        p.add_argument('--' + field, help=helps.get(field, f'sent as <{field.upper()}:...> in the opening'))
    if protocol is not None:
        p.add_argument('--bbs-directory', help='serve this directory and advertise BBS; overrides station.toml')
        p.add_argument('--no-bbs', action='store_true', help='disable the configured BBS export')
    p.add_argument('--bbs-config', help='shared BBS config; overrides station.toml [bbs] config')
    p.add_argument('--no-bbs-service', action='store_true', help='disable interactive BBS service')
    p.add_argument('--pskreporter', action='store_true',
                   help='opt in to public PSKReporter CQ/beacon reports (default off)' if protocol else
                        'opt in to public PSKReporter CQ/beacon reports and to asking it who hears us (default off)')
    p.add_argument('--idcall', help='CW call for the closing ID (default IDCALL, [station] idcall, then MYCALL)')
    p.add_argument('--kiwi', nargs='?', const='', metavar='HOST',
                   help='place a KiwiSDR witness, preferring HOST when one is named')
    p.add_argument('--dry-run', action='store_true', help='print the plan and stop')
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(p)
    p.add_argument('--record', type=Path, help='select everything and its destination')
    p.add_argument('--no-record', action='store_true', help='select off')
    return p


def plan(args, now):
    from hfmodem.core import config
    from hfmodem.bbs.config import configured_path

    agnostic = getattr(args, 'agnostic', False)
    selected_channel = start_channel(args) if agnostic else saved_channel(args)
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
    station.warn_receive_only(selection)
    from hfmodem.core.recording import resolve_recording
    selected = resolve_recording(getattr(args, 'recording', None), config=selection._STATION_CONFIG,
        record=getattr(args, 'record', None), no_record=getattr(args, 'no_record', False), environ=dict(os.environ))
    stamp = now.strftime('%Y%m%dT%H%M%S%fZ')
    directory = Path(args.record) if getattr(args, 'record', None) is not None else HOLDS.arms / stamp
    pactor = selected_channel is not None and selected_channel.protocol == 'pactor' and not agnostic
    verb = 'chat' if agnostic else 'pactor-chat' if pactor else 'vara-chat'
    if agnostic:
        args.band = selected_channel.band
        dial = (selected_channel.dial_hz if args.dial is None else in_band(args.dial, args.band))
    elif not pactor and args.band not in CALLING_HZ:
        raise ValueError(f'VARA chat has no calling frequency on {args.band} m')
    else:
        dial = CALLING_HZ[args.band] if args.dial is None else in_band(args.dial, args.band)
    if getattr(args, 'heard_events', None) is not None and not args.heard_events.is_file():
        raise ValueError('heard-events must name an existing monitor JSONL file')
    if not agnostic and args.bw != DEFAULT_BW and not pactor:
        print(f'warning: VARA chat keeps its calling frequencies and slots at {DEFAULT_BW} Hz; '
              f'this session monitors and calls at {args.bw} Hz')
    command = station.launcher_command(verb) + [str(dial), '--band', str(args.band),
               *([] if pactor or args.bw is None else ['--bw', str(args.bw)]), '--session', str(directory)]
    if agnostic and (getattr(args, 'mail', False) or getattr(args, 'mail_ssid', None)):
        command += ['--mail']
        if args.mail_ssid:
            command += ['--mail-ssid', args.mail_ssid]
    if selected_channel is not None:
        command += [*(['--channels', str(args.channels)] if args.channels else []),
                    '--channel', selected_channel.id]
    if getattr(args, 'heard_events', None) is not None:
        command += ['--heard-events', str(args.heard_events)]
    if getattr(args, 'ui', 'auto') != 'auto':
        command += ['--ui', args.ui]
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
    if getattr(args, 'pskreporter', False):
        command += ['--pskreporter']
    if args.idcall is not None:
        command += ['--idcall', args.idcall]
    env = dict(CAT_PORT=selection.CAT_PORT, PTT_PORT=selection.PTT_PORT,
               HFMODEM_STATION=os.environ.get(config.STATION_ENV)
                              or str(station.ROOT / 'station.toml'))
    env['HFMODEM_RECORDING'] = selected.policy
    if args.loc is None:
        args.loc = station.station_grid(dict(env=env))
    for field in PROFILE:
        value = getattr(args, field)
        if value is not None:
            emit_tag('S' if field == 'services' else field.upper(), value)
            command += ['--' + field, value]
    if selection.RIG_NAME != 'ft891':
        env['HFMODEM_RIG'] = selection.RIG_NAME
    if agnostic:
        cfg = selection._STATION_CONFIG
        return dict(arm=f'chat-{stamp}', directory=str(directory), mode='chat', call='',
                    band_m=selected_channel.band, dial_hz=dial, bandwidth_hz=args.bw, locator=args.loc,
                    protocol=selected_channel.protocol, profile=selected_channel.profile,
                    channel=selected_channel.id, protocols=['vara', 'pactor', 'ardop'],
                    pskreporter=bool(getattr(args, 'pskreporter', False)),
                    rig=selection.RIG_NAME, rig_mode=cfg.rig.mode if cfg else 'PKTUSB',
                    power_w=cfg.rig.power_w if cfg else None,
                    power_clamp_w=cfg.rig.power_clamp_w if cfg else None,
                    flow=['the rig is claimed once; VARA, PACTOR and ARDOP run in-process on one listener, '
                          'all three receiving on one channel',
                          f'starts on {selected_channel.id}; /channel ID and /band N [vara|pactor] move, '
                          'read back before anything keys',
                          'one heard list: /answer N moves to where N was heard; /call CALL to where CALL '
                          'was last heard, else the channel default; /call CALL [vara|pactor|ardop]',
                          '/beacon hop [auto] BANDS [vara|pactor|ardop] [every MINUTES]: VARA chat then PACTOR chat '
                          'within each band, plus ARDOP wherever its FEC form fits; ardop alone visits both; '
                          'beacons on arrival once clear; '
                          'default 15 min, 5 at the lowest',
                          '/cq, /beacon now, /answer and /call act at once and hold the hop until the contact '
                          'ends; a step due during a link waits a full interval',
                          'a channel whose readback fails leaves the hop until named again; '
                          'a protocol that stops leaves the other carrying the session'],
                    adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                    console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                    env=env, command=command, recording=dict(policy=selected.policy, source=selected.source))
    if pactor:
        cfg = selection._STATION_CONFIG
        return dict(arm=f'{verb}-{stamp}', directory=str(directory), mode='chat', call='',
                    band_m=args.band, dial_hz=dial, locator=args.loc, protocol='pactor',
                    profile=selected_channel.profile, channel=selected_channel.id,
                    pskreporter=bool(getattr(args, 'pskreporter', False)),
                    rig=selection.RIG_NAME, rig_mode=cfg.rig.mode if cfg else 'PKTUSB',
                    power_w=cfg.rig.power_w if cfg else None,
                    power_clamp_w=cfg.rig.power_clamp_w if cfg else None,
                    flow=['the rig is claimed, tuned to the dial in its data mode and set to the station power',
                          "shrike's PACTOR runs in-process behind a private PTC; heard beacons, CQs and "
                          'broadcasts list as they come',
                          '/answer N and /call CALL: a Robust Connect on the calling dial, an ordinary '
                          'PACTOR-1 call elsewhere, either upgrading to PACTOR-3; '
                          '[p1|p2|p3|p4] [normal|robust|longpath] set the highest level and name the call',
                          'a link left on the calling dial closes at 4 min',
                          '/cq, /beacon now and /all TEXT: PACTOR-1 unproto on the calling dial',
                          'incoming calls are answered until /auto off; /bye ends a link, /quit the session'],
                    adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                    console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                    env=env, command=command,
                    recording=dict(policy=selected.policy, source=selected.source))
    return dict(arm=f'vara-chat-{stamp}', directory=str(directory), mode='chat', call='',
                band_m=args.band, dial_hz=dial, bandwidth_hz=args.bw, locator=args.loc,
                protocol='vara', profile='vchat', channel=selected_channel.id if selected_channel else None,
                pskreporter=bool(getattr(args, 'pskreporter', False)),
                flow=['monitor the calling frequency; list heard CQs as they come',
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
                      'incoming connects are answered until /auto off',
                      '/band N: the calling frequency of band N, refused while linked or keying; '
                      'the filters are set again and read back, and the witness moves with it',
                      '/away [MESSAGE]: a caller gets <AWAY> and the message, may leave a VMail, is '
                      f'acknowledged with <SMR> and closed after it or at {AWAY_LINK_S // 60} min; '
                      '/back counts the new VMails',
                      '/vmail lists the VMail mailbox, /vmail N reads one, /vmail send SUBJECT '
                      'composes one for the linked station; /vmail pending lists parked-mail notices, '
                      '/vmail collect [CALL] connects to collect (default: the linked station), /vmail dismiss CALL removes a notice'],
                adjustments=dict(kiwi=args.kiwi, witness_seconds=rtty.SESSION_S, retune=True),
                console_argv=getattr(args, 'console_argv', None), git=arm.git_head(),
                env=env, command=command, recording=dict(policy=selected.policy, source=selected.source))


def pchat_channel(band):
    """The PACTOR chat calling channel on `band`, saved as `pchat<band>`."""
    from hfmodem.contact.chat_channels import pchat_channel as builtin_pchat
    from hfmodem.contact.pchat import CALLING_HZ as PCHAT_HZ
    if band not in PCHAT_HZ:
        raise ValueError(f'PACTOR chat has no calling dial on {band} m')
    return builtin_pchat(band)


def pactor_channel(channel):
    """A saved PACTOR channel as chat flies it; a `ptc` option from the external-PTC days is ignored."""
    from dataclasses import replace
    options = dict(channel.options)
    if 'ptc' in options:
        print(f'{channel.id}: ignoring its old ptc option; the chat runs PACTOR in-process')
        del options['ptc']
    if options:
        raise ValueError('a PACTOR channel takes no link options')
    return replace(channel, options=())


def band_channel(channels, band):
    """The PACTOR channel `/band` moves to: the saved one on that band, else the PACTOR chat calling channel."""
    from hfmodem.contact.chat_channels import Channels
    if channels:
        saved = [c for c in Channels(channels).entries.values() if c.protocol == 'pactor' and c.band == band]
        if saved:
            return pactor_channel(saved[0])
    return pchat_channel(band)


def channel_lookup(channels=None):
    """`vchatBAND`, `pchatBAND` or a saved channel's ID; a saved PACTOR channel stands in
    for the built-in channel of its band."""
    from hfmodem.contact.chat_channels import Channels
    from hfmodem.contact.chat_names import current
    from hfmodem.contact.chat_roam import PREFIX, builtin
    saved = Channels(channels).entries if channels else {}
    for channel in saved.values():
        if channel.protocol != 'pactor':
            raise ValueError(f'{channel.id}: console chat keeps VARA chat on its calling plan; '
                             'only PACTOR channels may be saved')
    standing = {f'{PREFIX[c.protocol]}{c.band}': c for c in reversed(saved.values())}

    def lookup(ident):
        channel = saved.get(ident) or standing.get(current(ident)) or builtin(ident)
        return pactor_channel(channel) if channel.protocol == 'pactor' else channel
    return lookup


def start_channel(args):
    lookup = channel_lookup(args.channels)
    if args.channel:
        return lookup(args.channel)
    try:
        return lookup(f'vchat{args.band}')
    except ValueError:
        return lookup(f'pchat{args.band}')


def saved_channel(args):
    from hfmodem.contact.chat_channels import Channels
    from hfmodem.contact.chat_names import current
    if not getattr(args, 'channel', None) and not getattr(args, 'channels', None):
        return None
    if not args.channel:
        raise ValueError('--channels needs --channel')
    if not args.channels:
        band = current(args.channel).removeprefix('pchat')
        if not current(args.channel).startswith('pchat') or not band.isdigit():
            raise ValueError('--channel names a saved channel in --channels, or pchatBAND')
        selected = pchat_channel(int(band))
    else:
        selected = Channels(args.channels).select(args.channel)
    options = dict(selected.options)
    if selected.protocol == 'pactor':
        selected = pactor_channel(selected)
        args.band, args.dial = selected.band, selected.calling_hz or selected.dial_hz
        return selected
    if selected.protocol != 'vara':
        raise ValueError(f'{selected.protocol.upper()} channels cannot activate a transmitter yet')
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


def fly(plan):
    return rtty.fly(plan, holds=HOLDS, header=header)


def header(plan):
    """The launch in one line; the rig readings and the command go to arm.log."""
    power = plan['readings'].get('rfpower')
    width = 'in PACTOR' if plan['protocol'] == 'pactor' else f"at {plan['bandwidth_hz']} Hz"
    if 'protocols' in plan:
        return (f"chat on {plan['channel']}: {plan['dial_hz'] / 1e3:.3f} kHz, VARA, PACTOR and ARDOP, "
                + (f'RFPOWER {power}' if power else 'RFPOWER unread') + f", locator {plan['locator']}")
    return (f"{plan['protocol']} chat {plan['band_m']} m: calling frequency {plan['dial_hz'] / 1e3:.3f} kHz "
            f"{width}, " + (f'RFPOWER {power}' if power else 'RFPOWER unread')
            + f", locator {plan['locator']}")


def run(argv, *, protocol='vara'):
    """`protocol` None is the protocol-agnostic `console chat`."""
    args = parser(protocol).parse_args(argv)
    args.console_argv = [*([protocol] if protocol else []), 'chat', *argv]
    args.agnostic = protocol is None
    if protocol == 'pactor' and not args.channel:
        args.channel = f'pchat{args.band}'
    built = plan(args, datetime.now(timezone.utc))
    if protocol == 'pactor' and built['protocol'] != 'pactor':
        raise ValueError(f'{args.channel} is not a PACTOR channel')
    if args.dry_run:
        print(json.dumps(built, indent=2))
        print(arm.spelled(built))
        return 0
    return fly(built)
