#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Kestrel chat terminal speaking VARA chat, launched under the console claim."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial
import io
from importlib.util import find_spec
import json
import os
from pathlib import Path
import queue
import re
import select
import signal
import sys
import threading
import time

from consolelib.chat import BANDS
from hfmodem.contact import chat_help
from hfmodem.contact.vchat import (BANDWIDTHS, CALLING_HZ, DEFAULT_BW, Client, Flow, HostError, Identification,
                                   Mailbox, Session, Unlent, emit_tag, utc)
from hfmodem.core import posix
from hfmodem.core.rig import RigBusy, RigError
from hfmodem.station.contactlog import ContactLog

termios = posix.module("termios")


def tune_station(station, dial, say, *, hold=None, seconds=10, lane='pactor'):
    """The rig on `dial` in its data mode, proven by readback; None, or why nothing may key."""
    from contextlib import nullcontext
    from hfmodem.station.tuning import tune as tune_rig
    if station.rig is None or station.rig.cat is None:
        return 'the station has no CAT to put the rig on the dial'
    try:
        with (hold() if hold is not None else station.arbiter.try_hold() if station.arbiter is not None
              else nullcontext(True)) as held:
            if not held:
                return 'the station would not lend the rig for tuning'
            tuned = tune_rig(station, dial, deadline=time.monotonic() + seconds, say=say,
                             lane=station.lanes.get(lane), error=HostError)
    except (HostError, OSError, RuntimeError, RigError) as error:
        return f'the rig did not confirm {dial / 1000:.1f} kHz: {error}'
    if not tuned['verified']:
        return f'the rig could not be read back on {dial / 1000:.1f} kHz'
    say(f'rig on {dial / 1000:.1f} kHz USB in {station.cfg.rig.mode}, confirmed by readback')
    return None


#: How long the PTC's scanner hold [%W0] takes no calls, from its latest renewal.
WAIT_S = 10


def quiet_tune(station, link, dial, say, *, poll=.1):
    """Tune with the PTC in its scanner hold, so no call is answered while the
    rig moves, waiting out an identification still owed; a link or job refuses.
    The tune ends inside the hold it starts with. Calls are taken again only on
    the confirmed dial; after a failed tune the hold stays, and the chat renews it."""
    runtime = station.lanes['pactor'].runtime
    deadline = time.monotonic() + station.rig.max_key_s + 10
    while not link.hold_calls():
        if link.busy:
            return 'a PACTOR link or unproto job is up'
        if time.monotonic() >= deadline:
            return 'the station PACTOR owner stayed busy'
        time.sleep(poll)
    refused = tune_station(station, dial, say, hold=runtime.retune_hold, seconds=WAIT_S - 2)
    if refused is None:
        link.release_calls()
        return None
    return f'{refused}; no calls are taken until /band succeeds'


@contextmanager
def open_pactor_chat(args, rig=None, admission=None, bbs_service=None, *, output=None, station_factory=None):
    """The chat on a PACTOR channel with shrike's PACTOR stack in-process.

    The station runtime keys and identifies exactly as it does behind the
    station's PTC; here the PTC is private to this session. Leaving, however
    it happens, hangs up, ends any unproto job and releases the rig.
    """
    from hfhost.ptc import PtcClient
    from hfmodem.bbs.frontends.ptc import PtyStream
    from consolelib.pactor_monitor import CallingMonitor
    from hfmodem.contact.pchat import PtcLink, chat
    from hfmodem.core import config
    from hfmodem.station.process import Station, pactor_chat_config
    channel = args.saved_channel
    dial = channel.calling_hz or channel.dial_hz
    args.session.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        tty = output if output is not None else line_terminal(held, args.session.parent.parent / 'history', 'line')
        events = held.enter_context((args.session / 'events.jsonl').open('a', encoding='utf-8'))
        console = held.enter_context((args.session / 'console.log').open('a', encoding='utf-8'))
        say = logging_say(tty, console)
        say(f'session records: {args.session}')
        reporter = None
        if getattr(args, 'pskreporter', False):
            from hfmodem.station.pskreporter import Config, Reporter
            reporter = Reporter(Config(args.mycall, args.loc, enabled=True))
            held.callback(lambda: close_reporter(reporter, say, emit))

        def emit(kind, /, **record):
            if kind == 'heard' and reporter is not None:
                reporter.accept_heard(record, live=True, mode='SAFECOM')
            events.write(json.dumps({'utc': utc(), **record, 'kind': kind}, ensure_ascii=False) + '\n')
            events.flush()

        station_path = os.environ.get(config.STATION_ENV)
        cfg = pactor_chat_config(config.load(station_path, environ=os.environ), dial, getattr(args, 'rigctld', None),
                             ptt_device=getattr(args, 'ptt_device', None), tx_device=getattr(args, 'tx_device', None),
                             rx_device=getattr(args, 'rx_device', None),
                             expect_model=getattr(args, 'expect_model', None))
        station = (station_factory or Station)(cfg, station_file=station_path)
        args.station_rig = lambda: station.rig
        held.callback(station.shutdown)
        say(f'claiming the rig for PACTOR on {dial / 1000:.1f} kHz USB')
        monitor = CallingMonitor(args.mycall)
        held.callback(monitor.close)
        station.own()
        served = station.hosts['pactor']
        endpoint, = served.endpoints
        link = PtcLink(PtcClient(PtyStream(endpoint), channel=31), args.mycall,
                       robust_calls=served.server.runtime.robust_calls,
                       max_level=served.server.runtime.max_level)
        link.unproto_max_s = lambda: getattr(getattr(served.server.runtime, 'tx', None), 'unproto_max_s', None)
        held.callback(link.client.close)
        link.open(idle=True)
        held.callback(link.hang_up)
        answer = not getattr(args, 'no_answer', False)
        link.answer(answer)
        refusal = tune_station(station, dial, say)
        monitor.attach(station.audio)
        def band_tuner(dial):
            refused = quiet_tune(station, link, dial, say)
            session.transmit_refusal = refused and f'not transmitting: {refused}'
            if refused is not None:
                raise HostError(session.transmit_refusal)

        def retune(dial):
            from hfmodem.station.tuning import tune
            if not session.client.connected:
                # A link just ended keys its identification before its owner lends the rig.
                if link.busy or not link.hold_calls():
                    raise Unlent('the station PACTOR owner is closing its last contact')
                band_tuner(dial)
                return
            with station.lanes['pactor'].runtime.contact_hold() as held:
                if not held:
                    raise Unlent('the PACTOR link is keying')
                try:
                    tune(station, dial, deadline=time.monotonic() + 10, say=say,
                         lane=station.lanes['pactor'], error=HostError)
                except RigBusy as error:
                    raise Unlent(str(error)) from error
                except RigError as error:
                    raise HostError(str(error)) from error

        from consolelib.chat import band_channel
        from hfmodem.station.listener_chat import linked_retune_adapter
        session = chat(link, channel, say=say, emit=emit, mailbox=Mailbox(args.session.parent.parent / 'vmail'),
                       beacon_min=cfg.beacon.min_interval_min,
                       profile={field.upper(): value for field in ('name', 'qth', 'loc')
                                if (value := getattr(args, field, None))},
                       transmit_refusal=refusal and f'not transmitting: {refusal}', band_tuner=band_tuner,
                       band_channel=lambda band: band_channel(getattr(args, 'channels', None), band),
                       transmissions=getattr(station, 'transmissions', None),
                       monitor=monitor, retune=retune)
        session.flow.received_retune_steps = linked_retune_adapter(session, lambda hz, generation: retune(hz))
        session.reporter = reporter
        session.auto = answer
        if refusal is not None:
            say(session.transmit_refusal)
        if getattr(args, 'heard_events', None):
            from hfmodem.contact.chat_heard import MonitorLog
            session.monitor_log = MonitorLog(args.heard_events)
        say('PSKReporter ' + ('on: checked PACTOR chat CQ/beacon decodes as SAFECOM, five-minute batches; '
                              '/pskreporter status or off' if reporter is not None else 'off'))
        say(chat_help.START)
        station.audio.freeze()
        try:
            yield session, tty
        except BaseException as error:
            if isinstance(error, Exception):
                say(f'error: {str(error) or type(error).__name__}')
                failure = getattr(getattr(station.lanes.get('pactor'), 'runtime', None), 'failure', None)
                if failure is not None:
                    say(f'station PACTOR owner stopped: {failure}')
            raise
        finally:
            session.parking.store.close()


@contextmanager
def open_station_chat(args, rig=None, admission=None, bbs_service=None, *, output=None, station_factory=None):
    """The chat on VARA with one in-process Station owning the rig, audio and keying line.

    VARA runs on the station's own lane, as the station's chat does, so every
    transmission is the arbiter's, and `/band` retunes through it with readback.
    """
    from hfmodem.core import config
    from hfmodem.station.chat import console_vara
    from hfmodem.station.process import Station, chat_config
    dial = args.dial or CALLING_HZ[args.band]
    args.session.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        tty = output if output is not None else line_terminal(held, args.session.parent.parent / 'history', 'line')
        events = held.enter_context((args.session / 'events.jsonl').open('a', encoding='utf-8'))
        console = held.enter_context((args.session / 'console.log').open('a', encoding='utf-8'))
        say = logging_say(tty, console)
        say(f'session records: {args.session}')
        reporter = None
        if getattr(args, 'pskreporter', False):
            from hfmodem.station.pskreporter import Config, Reporter
            reporter = Reporter(Config(args.mycall, args.loc, enabled=True))
            held.callback(lambda: close_reporter(reporter, say, emit))

        def emit(kind, /, **record):
            if kind == 'heard' and reporter is not None:
                reporter.accept_heard(record, live=True)
            events.write(json.dumps({'utc': utc(), **record, 'kind': kind}, ensure_ascii=False) + '\n')
            events.flush()

        station_path = os.environ.get(config.STATION_ENV)
        cfg = chat_config(config.load(station_path, environ=os.environ), dial, getattr(args, 'rigctld', None),
                          protocols=('vara',), ptt_device=getattr(args, 'ptt_device', None),
                          tx_device=getattr(args, 'tx_device', None), rx_device=getattr(args, 'rx_device', None),
                          expect_model=getattr(args, 'expect_model', None))
        station = (station_factory or Station)(cfg, station_file=station_path)
        args.station_rig = lambda: station.rig
        held.callback(station.shutdown)
        say(f'claiming the rig for VARA on {dial / 1000:.1f} kHz USB')
        station.own()
        refusal = tune_station(station, dial, say, lane='vara')
        session = held.enter_context(console_vara(station, args.session / 'vara', args.session.parent.parent / 'vmail',
                                                  say=say, emit=emit, answer=not getattr(args, 'no_answer', False)))
        session.reporter = reporter
        session.transmit_refusal = refusal and f'not transmitting: {refusal}'
        if refusal is not None:
            say(session.transmit_refusal)
        say('PSKReporter ' + ('on: validated CQ/beacon decodes, five-minute batches; '
                              '/pskreporter status or off' if reporter is not None else 'off'))
        say(chat_help.START)
        station.audio.freeze()
        try:
            yield session, tty
        except BaseException as error:
            if isinstance(error, Exception):
                say(f'error: {str(error) or type(error).__name__}')
                failure = getattr(getattr(station.lanes.get('vara'), 'runtime', None), 'failure', None)
                if failure is not None:
                    say(f'station VARA owner stopped: {failure}')
            raise


def spot_watch(call, roam, held):
    """PSKReporter sightings of our call in each chat mode, polled off the chat thread
    one mode at a time, evenly spaced through each mode's query interval."""
    from itertools import cycle
    from hfmodem.contact.chat_roam import MODES
    from hfmodem.station.pskreporter import QUERY_INTERVAL, SpotWatch
    watch, stop = SpotWatch(call), threading.Event()

    def run():
        for mode in cycle(MODES):
            if stop.wait(QUERY_INTERVAL / len(MODES)):
                return
            roam.spots.append(watch.poll(mode))
    worker = threading.Thread(target=run, name='spot-watch', daemon=True)
    worker.start()
    held.callback(stop.set)


@contextmanager
def open_any_chat(args, rig=None, admission=None, bbs_service=None, *, output=None, station_factory=None):
    """Chat sessions on one listener with all three receivers live."""
    from hfmodem.contact.chat_roam import PREFIX, Roam
    from consolelib.pactor_monitor import CallingMonitor
    from hfmodem.core import config
    from hfmodem.station.listener_chat import open_chat
    from hfmodem.station.process import Station, chat_config
    from consolelib.chat import channel_lookup
    lookup = channel_lookup(getattr(args, 'channels', None))
    start = args.start_channel
    if args.dial is not None and args.dial != start.dial_hz:
        start = dial_channel(args.band, args.dial)
    args.session.mkdir(parents=True, exist_ok=True)
    with ExitStack() as held:
        tty = output if output is not None else line_terminal(held, args.session.parent.parent / 'history', 'line')
        events = held.enter_context((args.session / 'events.jsonl').open('a', encoding='utf-8'))
        console = held.enter_context((args.session / 'console.log').open('a', encoding='utf-8'))
        say = logging_say(tty, console)
        say(f'session records: {args.session}')
        reporter = None
        if getattr(args, 'pskreporter', False):
            from hfmodem.station.pskreporter import Config, Reporter
            reporter = Reporter(Config(args.mycall, args.loc, enabled=True))
            held.callback(lambda: close_reporter(reporter, say, emit))

        def emit(kind, /, mode='VARAC', **record):
            if kind == 'heard' and reporter is not None:
                reporter.accept_heard(record, live=True, mode=mode)
            events.write(json.dumps({'utc': utc(), **record, 'kind': kind}, ensure_ascii=False) + '\n')
            events.flush()

        station_path = os.environ.get(config.STATION_ENV)
        cfg = chat_config(config.load(station_path, environ=os.environ), start.calling_hz or start.dial_hz,
                          getattr(args, 'rigctld', None), protocols=('vara', 'pactor', 'ardop'),
                          ptt_device=getattr(args, 'ptt_device', None),
                          tx_device=getattr(args, 'tx_device', None), rx_device=getattr(args, 'rx_device', None),
                          expect_model=getattr(args, 'expect_model', None))
        if getattr(args, 'no_bbs_service', False):
            cfg = replace(cfg, bbs=replace(cfg.bbs, config=''))
        elif getattr(args, 'bbs_config', None):
            cfg = replace(cfg, bbs=replace(cfg.bbs, config=str(Path(args.bbs_config).expanduser().resolve())))
        station = (station_factory or Station)(cfg, station_file=station_path)
        args.station_rig = lambda: station.rig
        held.callback(station.shutdown)
        say(f'claiming the rig for VARA, PACTOR and ARDOP; starting on {start.id}')
        monitor = CallingMonitor(args.mycall)
        held.callback(monitor.close)
        station.own()
        from hfmodem.station.bbs import BBSDriver, BusyError, OwnedChat
        driver = None
        if station.bbs.path is not None:
            try:
                driver = held.enter_context(BBSDriver(station.bbs))
            except BusyError as error:
                say(f'Interactive BBS unavailable: {error}')

        @contextmanager
        def attach():
            with ExitStack() as attached:
                service = station.bbs.borrow() if driver is not None else None
                listener, stacks, runtimes = attached.enter_context(open_chat(station, start, mycall=args.mycall,
                    profile={field.upper(): value for field in ('name', 'qth', 'loc')
                             if (value := getattr(args, field, None))},
                    mailbox=Mailbox(args.session.parent.parent / 'vmail'), say=say, emit=emit,
                    monitor=monitor, beacon_min=cfg.beacon.min_interval_min, directory=args.session / 'vara',
                    bandwidth=args.bw, bbs_service=service, reporter=reporter, services=args.services,
                    answer=not getattr(args, 'no_answer', False)))
                if getattr(args, 'mail', False) or getattr(args, 'mail_ssid', None):
                    from hfmodem.contact.vchat import base_call
                    from hfmodem.station.listener_mail import MailAnswer
                    from consolelib.mail import prepare_p2p
                    mail = MailAnswer(listener, mycall=args.mycall, client_sid=cfg.station.client_sid,
                        grid=cfg.station.grid, mail_ssid=getattr(args, 'mail_ssid', '') or '',
                        directory=args.session.parent.parent / 'mail',
                        prepare=lambda peer: prepare_p2p(peer, args.session.parent.parent / 'mail', station_path, say=say))
                    attached.callback(mail.close)
                    say(f'P2P mail: answering {mail.mycall} on {", ".join(listener.hosts)}; chat: {base_call(args.mycall)}')
                roam = Roam(listener, stacks, start, say=say, log=say.log_only, lookup=lookup,
                            beacon_min=cfg.beacon.min_interval_min, runtimes=runtimes,
                            home=start if start.calling_hz is None else None)
                roam.typing = getattr(tty, 'typing', roam.typing)
                if getattr(args, 'bbs_answer', False):
                    roam.command('/bbs answer on')
                if getattr(args, 'advertise_text', None):
                    roam.command('/advertise text ' + args.advertise_text)
                if getattr(args, 'advertise', None):
                    roam.command('/advertise ' + args.advertise)
                if reporter is not None:
                    spot_watch(args.mycall, roam, attached)
                say('PSKReporter ' + ('on: checked CQ/beacon decodes, five-minute batches, and who hears us; '
                                      '/pskreporter status or off' if reporter is not None else 'off'))
                say('channels: ' + ', '.join(f'{prefix}BAND' for protocol, prefix in PREFIX.items()
                                             if any(stack.protocol == protocol for stack in stacks))
                    + '; /channel ID or /band N [vara|pactor] moves there')
                say(chat_help.START)
                # Chat sessions live as long as the stream; a full collection skips them.
                station.audio.freeze()
                yield roam

        if driver is None:
            roam = held.enter_context(attach())
        else:
            roam = OwnedChat(driver.enter_context(attach()), driver)
        try:
            yield roam, tty
        except BaseException as error:
            if isinstance(error, Exception):
                say(f'error: {str(error) or type(error).__name__}')
            raise


def any_main(args):
    """`console chat`: the station runtime opens CAT and the keying line itself, as for PACTOR."""
    from consolelib.chat import channel_lookup
    from hfmodem.core import identification
    from hfmodem.core.rig import unkey_on_signal
    if args.pskreporter:
        from hfmodem.station.pskreporter import Config
        Config(args.mycall, args.loc or '', enabled=True)
    args.identity = identification.resolve(args.mycall, args.idcall)
    args.identity.announce()
    lookup = channel_lookup(getattr(args, 'channels', None))
    if args.channel:
        args.start_channel = lookup(args.channel)
    else:
        try:
            args.start_channel = lookup(f'vchat{args.band}')
        except ValueError:
            args.start_channel = lookup(f'pchat{args.band}')
    from hfmodem.contact.chat_roam import Stopped
    with unkey_on_signal(lambda: getattr(args, 'station_rig', lambda: None)()):
        try:
            with open_any_chat(args) as (roam, tty):
                terminal(roam, tty)
        except Stopped:
            # Said on the screen as the opener unwound; the rig is released.
            return 1
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ui', choices=('auto', 'textual', 'line'), default='auto',
                   help='chat interface (default: sense a rich terminal)')
    p.add_argument('--no-answer', action='store_true',
                   help='start with auto-answer off: no incoming call is answered until /auto on')
    p.add_argument('--channels', type=Path)
    p.add_argument('--channel')
    p.add_argument('--mail', action='store_true', help='answer P2P mail beside multimode chat')
    p.add_argument('--mail-ssid', help='mail called callsign; overrides [listener] mail_ssid')
    p.add_argument('--heard-events', type=Path, help='read-only PACTOR chat monitor JSONL history')
    p.add_argument('--mycall', type=str.upper, required=True,
                   help='the digital call, as the fly path takes it: a tactical call such as X-W9SSJ is fine')
    p.add_argument('--idcall', help='CW call for the closing ID; default IDCALL, [station] idcall, then --mycall')
    p.add_argument('--band', type=int, choices=BANDS, required=True)
    p.add_argument('--dial', type=int, help="start on this USB dial")
    p.add_argument('--bw', type=int, choices=BANDWIDTHS,
                   help=f'VARA bandwidth override (default: channel cap, or {DEFAULT_BW} in VARA chat)')
    for field in ('name', 'qth', 'loc', 'services'):
        p.add_argument('--' + field)
    p.add_argument('--bbs-directory', help='serve this directory and advertise BBS; overrides station.toml')
    p.add_argument('--no-bbs', action='store_true', help='disable the configured BBS export')
    p.add_argument('--bbs-config', type=Path, help='shared BBS config; overrides station.toml [bbs] config')
    p.add_argument('--no-bbs-service', action='store_true', help='disable interactive BBS service')
    p.add_argument('--bbs-answer', action='store_true',
                   help='every caller, in any protocol, enters the BBS once its link settles (/bbs answer)')
    p.add_argument('--advertise', metavar='"BANDS [MODES] every N [dwell S]"',
                   help='advertising trips from the home --dial (/advertise)')
    p.add_argument('--advertise-text', help='the trip broadcast text (/advertise text)')
    p.add_argument('--pskreporter', action='store_true',
                   help='opt in to public PSKReporter CQ/beacon uploads; requires --loc GRID')
    p.add_argument('--monitor-wide', action='store_true',
                   help='set the dial off each channel worked by the offset that fits the most VARA chat '
                        'channels in the passband, so the slot monitor hears more of them; our audio '
                        'is moved to match both ways')
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--rigctld', default='127.0.0.1:4532')
    p.add_argument('--expect-model', required=True)
    p.add_argument('--ptt-device', required=True)
    p.add_argument('--tx-device', required=True)
    p.add_argument('--rx-device', required=True)
    from hfmodem.core.recording import add_recording_argument
    add_recording_argument(p)
    p.add_argument('--record', type=Path)
    p.add_argument('--no-record', action='store_true')
    return p


def dial_offset(args):
    from hfmodem.contact.slots import wide_offset
    return wide_offset() if args.monitor_wide else 0


def dial_channel(band, dial):
    from dataclasses import replace
    from hfmodem.contact.chat_channels import vara_channel, pchat_channel
    from hfmodem.contact.pchat import CALLING_HZ as pactor_calling
    choices = (vara_channel(band),) + ((pchat_channel(band),) if band in pactor_calling else ())
    channel = next((c for c in choices if c.calling_hz == dial), None)
    return channel or replace(choices[0], id=f'dial:{band}:{dial}', dial_hz=dial, calling_hz=None, slots=())


def validate(args):
    args.bw = args.bw or DEFAULT_BW
    from hfmodem.core import identification
    if getattr(args, 'pskreporter', False):
        from hfmodem.station.pskreporter import Config
        Config(args.mycall, args.loc or '', enabled=True)
    from consolelib.chat import saved_channel
    args.saved_channel = saved_channel(args)
    args.identity = identification.resolve(args.mycall, args.idcall)
    if args.dial is not None and args.saved_channel is None:
        from dataclasses import replace
        channel = dial_channel(args.band, args.dial)
        args.saved_channel = replace(channel, protocol='vara', profile='vchat', slots=channel.slot_dials)
    args.identity.announce()
    for field in ('name', 'qth', 'loc', 'services'):
        value = getattr(args, field, None)
        if value is not None:
            emit_tag('S' if field == 'services' else field.upper(), value)


class _ConnectionLine(str):
    def __new__(cls, value, recording_id):
        line = super().__new__(cls, value)
        line.recording_id = recording_id
        return line


def chat_server(recording_events=None):
    """A host that reports CQ frames whatever its listen state, so the session can
    monitor with auto-answer off; its port bytes otherwise follow the VARA host protocol."""
    from hfmodem.kestrel.host.server import ReportingSession as BaseSession, SessionState, VaraServer

    class ReportingSession(BaseSession):
        transmission_count = 0

        def modem_ptt(self, on):
            self.transmission_count += int(on)
            super().modem_ptt(on)

        def modem_connected(self, src, dst, bw):
            self.state = SessionState.CONNECTED
            cid = getattr(getattr(self._modem, 'station', None), '_recording_id', None)
            line = f'CONNECTED {src} {dst}' + (f' {bw}' if bw else '')
            self._event('command', _ConnectionLine(line, cid))

        def _write_event(self, kind, value):
            if recording_events is not None and isinstance(value, _ConnectionLine):
                recording_events.append(value.recording_id)
            super()._write_event(kind, value)

    class ChatServer(VaraServer):
        session_class = ReportingSession

    return ChatServer


#: How long a peer's closing ident may hold ours back. A station keys its
#: ident 0.09 s behind its close and holds it 3.25 s for a six-letter call at 28 WPM.
PEER_IDENT_S = 8.0
PEER_IDENT_GAP_S = 0.5
IDENT_TIMEOUT_S = 20.0


class _IdentificationSteps:
    """Keep the final receipt available even when generator cancellation discards its return."""

    def __init__(self, host, call, bandwidth, after_peer, say):
        self.result = None
        self._steps = host._identify_steps(call, bandwidth, after_peer, say, self)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._steps)

    def close(self):
        self._steps.close()


class Host:
    def __init__(self, transport, *, runtime_factory=None, server_factory=None, release=None):
        from kestrel_host import AudioHostRuntime
        self.transport = transport
        self._recording_events = deque()
        self.release = release
        self.runtime = (runtime_factory or AudioHostRuntime)(transport)
        self.server_factory = server_factory or chat_server(self._recording_events)
        self.server = None
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.stepping = threading.Event()
        self.stepping.set()
        self.error = None
        self.attachment_retired = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def stamp_event(self, item):
        if item.kind == 'host' and item.raw.startswith('CONNECTED '):
            cid = self._recording_events.popleft() if self._recording_events else None
            return replace(item, recording_id=cid)
        return item

    def _run(self):
        try:
            while not self.stop.is_set():
                with self.lock:
                    self.runtime.step()
                self.stepping.wait()
        except BaseException as error:
            self.error = error
            self.stop.set()

    def retune(self, callback, valid):
        self.stepping.clear()
        try:
            with self.lock:
                self.check()
                if self.stop.is_set() or not valid():
                    raise HostError('retune ownership revoked')
                try:
                    return callback()
                finally:
                    self.transport.retuned()
        finally:
            self.stepping.set()

    def _host_log(self, kind, detail):
        if kind == 'rejected':
            self.transport.log(f'host command rejected: {detail}')

    def __enter__(self):
        try:
            self.server = self.server_factory(host='127.0.0.1', cmd_port=0, data_port=0, kiss_port=0,
                                              modem_factory=self.runtime.modem_factory,
                                              log=self._host_log)
            self.transport.start()
            self.server.start_background()
            self.thread.start()
        except BaseException:
            self.close()
            raise
        return self

    def identify(self, call, bandwidth, after_peer=False, say=print, *, cancelled=None):
        """Key ours only once the channel is clear of the peer's closing ID.

        On VARA HF the closer IDs first and the other side waits it out, so when the
        peer closed, ours waits for a clear gap; when we closed, a clear channel
        keys at once. Clear means PEER_IDENT_GAP_S without reception, longer
        than a Morse word space at the peer's speed; PEER_IDENT_S bounds the wait.
        """
        import kestrel_connect
        cancelled = cancelled or threading.Event()
        self.stepping.clear()
        try:
            with self.lock:
                start = clear_since = time.monotonic()
                waiting = after_peer
                while (now := time.monotonic()) - start < PEER_IDENT_S:
                    if self.transport.receiving:
                        waiting, clear_since = True, None
                    elif clear_since is None:
                        clear_since = now
                    if clear_since is not None and (not waiting or now - clear_since >= PEER_IDENT_GAP_S):
                        break
                    if cancelled.wait(.05):
                        break
                sent = False
                if cancelled.is_set():
                    from hfmodem.core.cwid import unsent
                    unsent(call, 'identification cancelled', say)
                else:
                    sent = kestrel_connect.identify(self.transport, call, bandwidth, say, cancelled=cancelled)
                    if kestrel_connect._wedged is not None:
                        raise kestrel_connect._wedged
                unkey = getattr(self.transport, 'unkey_confirmed', None)
                confirmed = unkey is not None and unkey() is True
                if sent is True and not confirmed:
                    from hfmodem.core.cwid import unsent
                    unsent(call, 'CW unkey not confirmed', say)
                    self.stop.set()
                    raise HostError('CW unkey not confirmed; stopping runtime')
                if confirmed:
                    return Identification(True, self.runtime.modem.observer.transmission_count,
                                          succeeded=sent is True)
                return False
        finally:
            self.stepping.set()

    def identify_steps(self, call, bandwidth, after_peer=False, say=print):
        return _IdentificationSteps(self, call, bandwidth, after_peer, say)

    def _identify_steps(self, call, bandwidth, after_peer, say, attempt):
        cancelled = threading.Event()
        failures = []
        results = []
        end = time.monotonic() + IDENT_TIMEOUT_S
        def identify():
            try:
                result = self.identify(call, bandwidth, after_peer, say, cancelled=cancelled)
                results.append((result, time.monotonic()))
            except BaseException as error:
                self.stop.set()
                failures.append(error)
        worker = threading.Thread(target=identify, daemon=True)
        worker.start()
        try:
            while worker.is_alive() and time.monotonic() < end:
                yield .05
        finally:
            cancelled.set()
            worker.join(3)
            if worker.is_alive():
                self.stop.set()
                raise HostError('CW identification did not stop')
            if failures:
                raise HostError(f'CW identification failed: {failures[0]}') from failures[0]
            result = results[0][0] if results else False
            if isinstance(result, Identification) and result.succeeded is True and results[0][1] >= end:
                from hfmodem.core.cwid import unsent
                unsent(call, 'identification deadline expired', say)
                result = replace(result, succeeded=False)
            attempt.result = result
        return attempt.result

    def arm(self, on):
        # The runtime's unkey fence reads this line; mid-open it reads unconfirmed.
        with self.lock:
            self.transport.rig.armed = on

    def check(self):
        if self.error is not None:
            raise HostError(f'Kestrel host stopped: {self.error}') from self.error

    def close(self):
        self.stop.set()
        self.stepping.set()
        try:
            if self.thread.ident is not None:
                self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise HostError('Kestrel runtime did not stop')
            try:
                if self.server is not None:
                    self.server.stop()
            finally:
                if self.runtime.modem:
                    self.runtime.modem.stop()
                    self.runtime.modem.poll()
        finally:
            try:
                # Recording transports separate device teardown from storage waits.
                # Stop audio before retiring the keyer, including on failed closes.
                getattr(self.transport, 'stop_audio', self.transport.stop)()
            finally:
                try:
                    if self.release is not None:
                        self.release()
                finally:
                    stop_recording = getattr(self.transport, 'stop_recording', None)
                    if stop_recording is not None:
                        stop_recording()

    def retire_attachment(self, deadline):
        session = self.server._session
        self.server.stop(timeout=max(0, deadline - time.monotonic()))
        if session is not None:
            session.ensure_retired(deadline=deadline)
        self.attachment_retired = True

    def __exit__(self, *exc):
        self.close()


def tune(rig, dial, bandwidth, say=print):
    from hfmodem.core.band import QSY_TOLERANCE_HZ
    from hfmodem.core.rigs import RIGS, mode_passband, resolve_rig
    if rig.keyed:
        raise HostError('Cannot QSY a keyed transmitter')
    try:
        rig.set_freq(dial)
        rig.set_mode('PKTUSB', mode_passband(RIGS[resolve_rig()], 3000))
        state = rig.state()
    except OSError as error:
        raise HostError(f'CAT failed during QSY to {dial} Hz: {error}') from error
    if (state['frequency_hz'] is None or abs(state['frequency_hz'] - dial) > QSY_TOLERANCE_HZ
            or state['mode'] != 'PKTUSB' or (state['passband_hz'] or 0) < 500):
        raise HostError(f'QSY did not take: requested {dial} Hz PKTUSB, read {state}')
    if state['passband_hz'] < bandwidth:
        say(f'warning: the rig passband reads {state["passband_hz"]} Hz, narrower than the '
            f'{bandwidth} Hz session')


def change_band(rig, dial, bandwidth, say=print, settle=1.0):
    """The rig to another band's calling frequency. The FTDX10's band stack brings back
    that band's own mode, width and roofing, so it gets the arm's whole `tune` again,
    read back as the arm reads it; another rig gets a QSY. The ATU's match memory is not
    on the CAT and a tune keys a carrier, so the operator is asked to press TUNE."""
    from hfmodem.core import ftdx10
    from hfmodem.core.band import QSY_TOLERANCE_HZ
    from hfmodem.core.rigs import resolve_rig
    if resolve_rig() != 'ftdx10':
        return tune(rig, dial, bandwidth, say)
    if rig.keyed:
        raise HostError('Cannot change band on a keyed transmitter')
    try:
        reply = ftdx10.normal(rig.batch(ftdx10.session_batch(dial)))
        got = ftdx10.session_frequency(reply, daemon=True)
        if not got or abs(int(got) - dial) > QSY_TOLERANCE_HZ:
            raise HostError(f'band change did not take: asked {dial} Hz, the rig reads {got or "no dial"}')
        say(f'  dial {got} verified')
        if not ftdx10.session_report(reply, daemon=True, say=say):
            raise HostError('band change setup unverified; transmitter remains disarmed')
        # A reply inside the batch that set the filters answers before the rig has settled.
        time.sleep(settle)
        if not ftdx10.readback_report(ftdx10.normal(rig.batch(ftdx10.READBACK)), daemon=True, say=say):
            raise HostError('band change filters unverified; transmitter remains disarmed')
        on = ftdx10.tuner(ftdx10.normal(rig.batch(ftdx10.TUNER)))
    except OSError as error:
        raise HostError(f'CAT failed during the band change to {dial} Hz: {error}') from error
    if on is not False:
        say(f'tuner {"on" if on else "unread"}: if the ATU holds no match for {dial / 1e6:.3f} MHz, '
            'press TUNE on the rig; the session keys no tune carrier')
    return dict(verified=True, tuner_on=on, atu_match_known=False)


class Log(io.TextIOWrapper):
    def fileno(self):
        # input() edits a line only when sys.stdout claims fd 1, which now holds the terminal.
        return 1


class Terminal:
    """The operator's line, edited by readline in a reader thread; screen lines print above it.

    The console pipes stdout to arm.log, so that pipe moves behind sys.stdout and the
    terminal takes fds 0 and 1, where readline reads and draws."""
    PROMPT = '> '

    def __init__(self, held, history):
        tty = os.open('/dev/tty', os.O_RDWR)
        held.callback(os.close, tty)
        held.callback(termios.tcsetattr, tty, termios.TCSANOW, termios.tcgetattr(tty))
        sys.stdout.flush()
        log = os.dup(1)
        os.dup2(tty, 0)
        os.dup2(tty, 1)
        sys.stdout = Log(io.FileIO(log, 'w'), line_buffering=True)
        self.screen = held.enter_context(open(os.dup(tty), 'w', buffering=1))
        self.history, self.lines, self.editing = history, queue.Queue(), False
        import readline  # libedit settles at import whether fds 0 and 1 are a terminal
        self.edit = readline
        if readline.backend == 'editline':
            readline.parse_and_bind('bind ^R em-inc-search-prev')
        readline.set_history_length(1000)
        try:
            readline.read_history_file(history)
        except OSError:
            pass
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            self.editing = True
            try:
                line = input(self.PROMPT) + '\n'
            except EOFError:
                line = ''
            self.editing = False
            if line.strip():
                self.edit.write_history_file(self.history)
            self.lines.put(line)
            if not line:
                return

    def readline(self):
        """The next operator line, '' at EOF, or None when nothing waits."""
        try:
            return self.lines.get_nowait()
        except queue.Empty:
            return None

    def typing(self):
        """A line is half typed: libedit keeps a sent line, newline and all, until the next keystroke."""
        typed = self.edit.get_line_buffer() if self.editing else ''
        return bool(typed) and not typed.endswith('\n')

    def write(self, text):
        if self.editing:
            # libedit keeps the line just sent, newline and all, as its buffer until the next keystroke.
            typed = self.edit.get_line_buffer()
            text = '\r\x1b[K' + text + self.PROMPT + ('' if typed.endswith('\n') else typed)
        self.screen.write(text)

    def write_bbs(self, text):
        """Render a filtered BBS page without a callsign prefix or styled editor."""
        self.write('\x1b[0m' + text + '\x1b[0m\n')

    def flush(self):
        self.screen.flush()


class WindowsTerminal(Terminal):
    """A cancellable console record reader with an independent edit buffer."""

    def __init__(self, held, history):
        from hfmodem.core import winconsole as win
        from consolelib.claim import defer_interrupts
        from contextlib import ExitStack
        self.held = ExitStack()
        self.thread = None
        self.exit = None
        self.lock = threading.RLock()
        self.lines = queue.Queue()
        self.typed = ''
        self.surrogate = ''
        self.error = None
        self.history = []
        self.position = 0
        self.draft = ''
        self.win = win
        self.api = win.api()
        held.callback(self.close)
        try:
            if self.api.ReadConsoleInputExW is None:
                raise RuntimeError('Windows line UI unavailable: ReadConsoleInputExW is missing on this build')
            self.console = self.held.enter_context(win.Console())
            self.screen = self.console
            self.vt = self.console.enable_vt()
            self.exit = win.checked(self.api.CreateEventW(None, True, False, None), 'CreateEventW')
            self.held.callback(self.api.CloseHandle, self.exit)
            self.console.write(self.PROMPT)
            self.thread = threading.Thread(target=self._read, name='chat-console-reader')
            # Finish the native-to-Python startup handoff before interruption can unwind it.
            with defer_interrupts():
                self.thread.start()
        except BaseException:
            self.close()
            raise

    def close(self):
        from consolelib.claim import defer_interrupts
        with defer_interrupts():
            if self.exit is not None:
                self.win.checked(self.api.SetEvent(self.exit), 'SetEvent')
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join()
            try:
                self.held.close()
            finally:
                self.exit = None

    def _read(self):
        import ctypes as C
        from ctypes import wintypes as W
        handles = (W.HANDLE * 2)(self.exit, self.console.input)
        records = (self.win.InputRecord * 64)()
        try:
            while True:
                ready = self.api.WaitForMultipleObjects(2, handles, False, self.win.SLICE_MS)
                if ready == 0:
                    return
                if ready == 258:
                    continue
                if ready != 1:
                    raise OSError('WaitForMultipleObjects failed for the line UI')
                count = W.DWORD()
                self.win.checked(self.api.ReadConsoleInputExW(
                    self.console.input, records, len(records), C.byref(count),
                    self.win.CONSOLE_READ_NOWAIT), 'ReadConsoleInputExW')
                with self.lock:
                    for record in records[:count.value]:
                        if record.kind == 1 and record.event.key.down:
                            key = record.event.key
                            for _ in range(key.repeat):
                                self._key(key.vk, key.char.UnicodeChar)
        except BaseException as error:
            self.error = error
            self.lines.put('')

    def _redraw(self):
        self.console.write(('\r\x1b[K' if self.vt else '\n') + self.PROMPT + self.typed)

    def _key(self, vk, char):
        pending, self.surrogate = self.surrogate, ''
        code = ord(char) if len(char) == 1 else 0
        if 0xd800 <= code <= 0xdbff:
            self.surrogate = char
            return
        if pending and 0xdc00 <= code <= 0xdfff:
            char = chr(0x10000 + ((ord(pending) - 0xd800) << 10) + code - 0xdc00)
        if vk == 13:
            line = self.typed
            self.console.write('\r\n' + self.PROMPT)
            self.lines.put(line + '\n')
            if line.strip():
                self.history.append(line)
                del self.history[:-1000]
            self.typed, self.draft = '', ''
            self.position = len(self.history)
        elif vk == 8:
            if self.typed:
                self.typed = self.typed[:-1]
                if self.vt:
                    self._redraw()
                else:
                    self.console.write('\b \b')
        elif vk in (38, 40):
            if self.position == len(self.history):
                self.draft = self.typed
            self.position = min(len(self.history), max(0, self.position + (-1 if vk == 38 else 1)))
            self.typed = self.history[self.position] if self.position < len(self.history) else self.draft
            self._redraw()
        elif char and char.isprintable():
            self.typed += char
            self.console.write(char)

    def readline(self):
        if self.error is not None:
            raise self.error
        return super().readline()

    def typing(self):
        return bool(self.typed)

    def write(self, text):
        with self.lock:
            if self.vt:
                self.console.write('\r\x1b[K' + text + self.PROMPT + self.typed)
            else:
                text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text)
                self.console.write('\n' + text + ('' if text.endswith('\n') else '\n')
                                   + self.PROMPT + self.typed)


def line_terminal(held, history, ui='auto'):
    if ui not in ('auto', 'line'):
        raise ValueError('Textual runs through textual_session, not a line terminal')
    return (WindowsTerminal if os.name == 'nt' else Terminal)(held, history)


class Diagnostics:
    """Bounded runtime-to-terminal mailbox; audio threads never write the screen."""
    def __init__(self):
        self.events = queue.Queue(maxsize=256)
        self.recovery = queue.Queue(maxsize=16)
        self.dropped = 0

    def put(self, kind, **details):
        if kind in ('link_recovery', 'capture_rate'):
            # Keep recovery/closing notices despite a flood of verbose frames.
            # If the operator thread stalls, retain the newest bounded history.
            try:
                self.recovery.put_nowait((kind, details))
            except queue.Full:
                try:
                    self.recovery.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.recovery.put_nowait((kind, details))
                except queue.Full:
                    pass
            return
        try:
            self.events.put_nowait((kind, details))
        except queue.Full:
            self.dropped += 1

    def drain(self, session):
        for _ in range(16):
            try:
                kind, details = self.recovery.get_nowait()
            except queue.Empty:
                break
            session.diagnostic(kind, **details)
        if self.dropped:
            dropped, self.dropped = self.dropped, 0
            session.diagnostic('dropped', count=dropped)
        for _ in range(256):
            try:
                kind, details = self.events.get_nowait()
            except queue.Empty:
                break
            session.diagnostic(kind, **details)


def terminal(session, tty):
    """Operator lines go to the session between its ticks; EOF or /quit ends it."""
    if isinstance(session, Session):
        from hfmodem.contact.chat_controller import LineAdapter
        from hfmodem.contact.chat_session import SessionAdapter
        session = LineAdapter(lambda session=session: SessionAdapter(session, legacy=True))
    failure = None
    try:
        while True:
            session.tick()
            line = tty.readline()
            if line is None:
                continue
            if not line or not session.command(line):
                break
    except KeyboardInterrupt:
        pass
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            session.quit()
        except BaseException as cleanup_error:
            if failure is not None and cleanup_error is not failure:
                # Preserve the initiating fault while retaining the close failure
                # in the traceback. The outer runtime/keyer teardown still runs.
                raise failure from cleanup_error
            raise


from hfmodem.contact.chat_session import received_retune_adapter


def close_reporter(reporter, say, emit):
    before = reporter.status()['submitted']
    result = reporter.close()
    emit('pskreporter_shutdown', **result)
    say(f"PSKReporter shutdown: {result['submitted'] - before} final UDP reports submitted; "
        f"{result['unsent_at_shutdown']} unsent, {result['inflight_at_shutdown']} in flight/unknown. "
        "Server receipt is unconfirmed.")


ESCAPES = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]|\a')


def logging_say(screen, log):
    """The operator's screen, each line also kept UTC-stamped in the session's console.log."""
    def log_only(text):
        for line in ESCAPES.sub('', text).split('\n'):
            log.write(f'{utc()} {line}\n')
        log.flush()

    def say(text):
        screen.write(text + '\n')
        screen.flush()
        log_only(text)

    say.log_only = log_only
    return say


@contextmanager
def open_chat(args, rig, admission, bbs_service=None, *, output=None):
    bandwidth = args.bw or DEFAULT_BW
    with ExitStack() as held:
        radio = ExitStack()
        radio.callback(rig.shutdown)
        held.callback(radio.close)
        import numpy as np
        from hfmodem.contact.slots import SlotWatch
        from hfmodem.core import config, identification
        idcall = identification.resolve(args.mycall, args.idcall).cw_call
        station_path = os.environ.get(config.STATION_ENV)
        try:
            loaded = config.load(station_path, environ=os.environ) if station_path else None
        except (OSError, ValueError) as exc:
            raise config.ConfigError(f'{config.STATION_ENV} names {station_path}: {exc}') from exc
        station = loaded.station if loaded is not None else config.Station()
        beacon = loaded.beacon if loaded is not None else config.Beacon()
        from kestrel_connect import AudioVaraIO
        from hfmodem.contact.bbs import HostCatalog
        from hfmodem.contact.bbs_server import configured_directory

        offset = dial_offset(args)
        scale_w, clamp_w = config.power_limits()[:2]
        root = configured_directory('' if args.no_bbs else args.bbs_directory)
        catalog = bbs_service.catalog if bbs_service is not None else None
        if bbs_service is None and root:
            catalog = HostCatalog()
            held.callback(catalog.close)
            catalog.enable(root)
        tty = output if output is not None else line_terminal(held, args.session.parent.parent / 'history', 'line')
        transcript = held.enter_context((args.session / 'host.jsonl').open('w', encoding='utf-8'))
        events = held.enter_context((args.session / 'events.jsonl').open('a', encoding='utf-8'))
        console = held.enter_context((args.session / 'console.log').open('a', encoding='utf-8'))
        contacts = held.enter_context((args.session / 'contacts.jsonl').open('a', encoding='utf-8'))
        session = None
        reporter = None
        if getattr(args, 'pskreporter', False):
            from hfmodem.station.pskreporter import Config, Reporter
            reporter = Reporter(Config(args.mycall, args.loc, enabled=True))
            held.callback(lambda: close_reporter(reporter, say, emit))

        say = logging_say(tty, console)
        say(f'session records: {args.session}')

        def bbs_say(text):
            tty.write_bbs(text)
            tty.flush()

        def emit(kind, /, **record):
            if kind == 'heard' and reporter is not None:
                reporter.accept_heard(record, live=True)
            line = json.dumps({'utc': utc(), **record, 'kind': kind}, ensure_ascii=False) + '\n'
            for stream in (events, contacts) if kind == 'contact' else (events,):
                stream.write(line)
                stream.flush()
            if kind == 'contact':
                recorder = getattr(audio, 'rec', None)
                contact_log.update(record, sample=getattr(recorder, 'position', None), offset_hz=offset,
                                   recording_id=record.get('recording_id'))
            if kind == 'band':
                # arm.log's reader, the console, moves the KiwiSDR witness on this line.
                print(f'BAND {record["band_m"]} m {record["dial_hz"]} Hz', flush=True)

        def event(item):
            stamp = getattr(host, 'stamp_event', None)
            if stamp is not None:
                item = stamp(item)
            transcript.write(json.dumps(dict(utc=utc(), kind=item.kind, raw=item.raw),
                                        ensure_ascii=False) + '\n')
            transcript.flush()
            if session is not None:
                session.handle(item)

        audio = AudioVaraIO(args.tx_device, args.rx_device, config.tx_drive(), rig,
                            record=args.session / 'receive.wav', offset_hz=offset,
                            resolved=getattr(args, 'recording_selection', None))
        contact_log = ContactLog(args.session, mycall=args.mycall,
                                recording=getattr(getattr(audio, 'rec', None), 'session', None))
        diagnostics = Diagnostics()
        audio.diagnostic = diagnostics.put
        saved = getattr(args, 'saved_channel', None)
        calling = (saved.calling_hz or saved.dial_hz) if saved else CALLING_HZ[args.band]
        slots = SlotWatch(calling, calling, offset=offset, mycall=args.mycall)
        radio.callback(slots.close)
        # Our own transmission comes back through the codec; the watch hears silence then.
        def monitor(frame):
            slots.put(np.zeros_like(frame) if rig.keyed else frame)
        monitor.gap = slots.gap
        audio.taps.append(monitor)
        host_owner = Host(audio)
        host_owner.release = radio.close
        host = held.enter_context(host_owner)
        subscribe = getattr(getattr(host, 'runtime', None), 'subscribe_payload_evidence', None)
        delivery_evidence = held.enter_context(subscribe()) if subscribe is not None else None
        if offset:
            say(f'monitor-wide: the dial sits {abs(offset)} Hz {"below" if offset < 0 else "above"} '
                f'each channel; we key and hear the channel at {1500 - offset} Hz audio')

        def closing():
            if (rec := getattr(audio, 'rec', None)) is not None:
                say(f'recording {rec.session.policy}: {rec.session.directory}')
        held.callback(closing)
        admission.opened()
        from hfmodem.core import claim
        from hfmodem.core.pipeio import Owner
        owner_fd = (claim.extra('owner', optional=True) if os.name == 'nt' else
                    int(os.environ['HFMODEM_OWNER_FD']) if 'HFMODEM_OWNER_FD' in os.environ else None)
        owner = Owner(owner_fd) if owner_fd is not None else None
        if owner is not None:
            held.callback(owner.close)

        def ready(sockets, timeout):
            host.check()
            if session is not None:
                diagnostics.drain(session)
            while not rig.meter_reports.empty():
                emit('tx_meters', **rig.meter_reports.get())
            if rig.retired:
                raise HostError('Station session was retired')
            if owner is not None and owner.gone():
                rig.shutdown()
                raise HostError('Console owner exited')
            timeout = min(timeout, .1) if owner else timeout
            if not sockets:
                time.sleep(timeout)
                return []
            return select.select(sockets, [], [], timeout)[0]

        with Client.open(command_port=host.server.cmd_port, data_port=host.server.data_port,
                         kiss_port=getattr(host.server, "kiss_port", None), event=event, ready=ready,
                         beacon_submit=getattr(host.server, '_kiss_text', None)) as client:
            client.initialize(args.mycall, bandwidth)
            flow = Flow(client, lambda hz: tune(rig, hz + offset, bandwidth, say), band=args.band,
                        channel=getattr(args, 'saved_channel', None),
                        profile={field.upper(): getattr(args, field) for field in ('name', 'qth', 'loc')},
                        services=args.services)
            flow.received_retune_steps = received_retune_adapter(
                host.runtime, client, flow.tuner,
                lambda: not rig.keyed and rig.line_state() is False,
                completed=flow.received_tuned, quitting=lambda: session is not None and session._quitting)
            flow.dial = args.dial or flow.calling_hz
            def report(line):
                print(line, flush=True)
                say(line.strip())

            def identify(bandwidth, after_peer):
                return host.identify_steps(idcall, bandwidth, after_peer, report)

            session = Session(client, flow, say=say, emit=emit, arm=host.arm,
                              line_state=rig.line_state, bandwidth=bandwidth, reporter=reporter,
                              delivery_evidence=delivery_evidence,
                              capture_health=getattr(audio, 'capture_health', lambda: None),
                              delivery_boundary=getattr(getattr(host.server, '_session', None),
                                                        'delivery_boundary', None),
                              identify=identify, idcall=idcall, ident_report=report,
                              id_interval_s=station.id_interval_s, closing_cwid=station.closing_cwid,
                              power=partial(rig.power_w, scale_w=scale_w), power_clamp_w=clamp_w,
                              caller=lambda: getattr(host.runtime.modem, 'attempt_caller', None),
                              mailbox=Mailbox(args.session.parent.parent / 'vmail'), slots=slots,
                              band_tuner=lambda hz: change_band(rig, hz + offset, bandwidth, say),
                              bbs_catalog=None if args.no_bbs else catalog,
                              bbs_core=bbs_service.core if bbs_service is not None else None,
                              bbs_say=bbs_say,
                              bbs_reload=bbs_service.reload if bbs_service is not None else None,
                              beacon_min=beacon.min_interval_min)
            session.auto = not getattr(args, 'no_answer', False)
            session.link.bind_owner(session,
                execute=host.retune, tuner=lambda hz: tune(rig, hz + offset, bandwidth, say),
                read_dial=lambda: rig.state()['frequency_hz'] - offset,
                close_host=host.retire_attachment, host_retired=lambda: host.attachment_retired,
                modem_retired=lambda: host.runtime.modem._retired_attachment)
            if getattr(args, 'heard_events', None):
                from hfmodem.contact.chat_heard import MonitorLog
                session.monitor_log = MonitorLog(args.heard_events)
            session.say(session.parking.summary())
            if catalog is not None and not args.no_bbs:
                export = bbs_service.config.export_root if bbs_service is not None else root
                say(f'BBS hosting enabled: {export}; advertised in advanced beacons and opening reports')
            if bbs_service is not None:
                say(f'Interactive BBS enabled: {bbs_service.config.title}; peer enters with BBS')
            say('PSKReporter ' + ('on: validated CQ/beacon decodes, five-minute batches; '
                                    '/pskreporter status or off' if reporter is not None else 'off'))
            say(chat_help.START)
            try:
                yield session, tty
            except BaseException as error:
                if isinstance(error, Exception):
                    say(f'error: {str(error) or type(error).__name__}')
                session.identification_unsent()
                raise
            finally:
                session.parking.store.close()


def sense_ui(requested):
    from hfmodem.ui import choose_chat_ui
    available = requested == 'line' or find_spec('textual') is not None
    stdin_tty = requested != 'line' and os.isatty(0)
    tty, columns, rows = False, 0, 0
    if stdin_tty or requested == 'textual':
        try:
            fd = os.open('/dev/tty', os.O_RDWR)
            try:
                tty = True
                try:
                    columns, rows = os.get_terminal_size(fd)
                except OSError:
                    pass
            finally:
                os.close(fd)
        except OSError:
            pass
    return choose_chat_ui(requested, textual_available=available, stdin_tty=stdin_tty,
                          controlling_tty=tty, term=os.environ.get('TERM'),
                          inside_emacs=os.environ.get('INSIDE_EMACS'), columns=columns, rows=rows)


class TextualOutput:
    def __init__(self):
        self.pending = []
        self.port = None

    def write(self, text):
        from hfmodem.contact.chat_state import Notice
        if self.port is None:
            self.pending.append(text)
        else:
            self.port._queue(Notice(text.rstrip('\n'), 'info'))

    def write_bbs(self, text):
        # Structured BBS documents arrive through SessionAdapter's semantic hook.
        pass

    def flush(self):
        pass

    def attach(self, port):
        self.port = port
        # SessionAdapter already publishes Session.say; direct runtime notices
        # still use this sink, including final reporter and recording notices.
        port._old_say = port._old_say.log_only
        for text in self.pending:
            self.write(text)
        self.pending.clear()


@contextmanager
def textual_tty():
    from hfmodem.ui.textual_chat import defer_interrupts
    fd = os.open('/dev/tty', os.O_RDWR)
    with defer_interrupts(), open(fd, 'w', buffering=1) as stream:
        attrs = termios.tcgetattr(stream.fileno())
        try:
            yield stream
        finally:
            termios.tcsetattr(stream.fileno(), termios.TCSANOW, attrs)


def textual_session(args, rig, admission, tty, bbs_service=None, *, opener=None):
    from hfmodem.ui.textual_chat import defer_interrupts
    with defer_interrupts():
        return _textual_session(args, rig, admission, tty, bbs_service, opener=opener or open_chat)


def _textual_session(args, rig, admission, tty, bbs_service=None, *, opener=None):
    from hfmodem.contact.chat_controller import Controller
    from hfmodem.contact.chat_session import OwnedSessionAdapter
    from hfmodem.ui.textual_chat import ChatApp, finish_controller
    failure = None
    app = None
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Runtime print callbacks share the line console's evidence-pipe guarantee.
        sys.stdout.reconfigure(line_buffering=True)

    def screen_failure():
        return failure or (app.failure if app is not None else None)

    def factory():
        cleanup = ExitStack()
        port = None
        try:
            output = TextualOutput()
            session, _ = cleanup.enter_context((opener or open_chat)(args, rig, admission, bbs_service,
                                                                     output=output))
            if rig is not None:
                observed_line = session.line_state

                def line_state():
                    # A closed keyer has no live readback; hand_back retains its proof.
                    if rig.retired and not rig.line_held:
                        return False if rig.released_low is True else None
                    return observed_line()

                session.line_state = line_state
            port = OwnedSessionAdapter(session, cleanup=cleanup, failure=screen_failure)
            output.attach(port)
            session.monitor()
            return port
        except BaseException as error:
            try:
                if port is not None:
                    port._runtime_failure = error
                    port.quit()
                else:
                    cleanup.__exit__(*sys.exc_info())
            except BaseException as cleanup_error:
                if cleanup_error is not error:
                    raise error from cleanup_error
            raise

    controller = Controller(factory)
    try:
        app = ChatApp(controller, title='Kestrel chat', terminal=tty, stdout=sys.stdout,
                      stderr=sys.stderr, exit_on_failure=True,
                      interrupt=lambda: os.kill(os.getpid(), signal.SIGINT))
        app.run()
        if app.failure is not None:
            raise app.failure
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            finish_controller(controller)
        except BaseException as cleanup_error:
            if failure is not None and cleanup_error is not failure:
                raise failure from cleanup_error
            raise


def run(args, rig, admission, bbs_service=None, *, opener=None):
    opener = opener or open_chat
    ui, reason = sense_ui(getattr(args, 'ui', 'auto'))
    if reason:
        print(reason, file=sys.stderr, flush=True)
    if ui == 'textual':
        # A terminal can disappear between sensing and opening the driver.
        try:
            tty_context = textual_tty()
            tty = tty_context.__enter__()
        except (OSError, termios.error) as error:
            print(f'Textual terminal unavailable: {error}; using line console.', file=sys.stderr, flush=True)
        else:
            try:
                textual_session(args, rig, admission, tty, bbs_service, opener=opener)
            finally:
                tty_context.__exit__(*sys.exc_info())
            return 0
    with opener(args, rig, admission, bbs_service) as (session, tty):
        session.monitor()
        terminal(session, tty)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pactor = argv[:1] == ['--pactor']
    both = argv[:1] == ['--all-protocols']
    p = parser()
    args = p.parse_args(argv[pactor or both:])
    from hfmodem.core.recording import resolve_recording
    try:
        args.recording_selection = resolve_recording(args.recording, no_record=args.no_record, record=args.record)
    except ValueError as exc:
        p.error(str(exc))
    print(f'Recording: {args.recording_selection.policy} ({args.recording_selection.source})')
    if args.record is not None:
        args.session = args.record
    if both:
        return any_main(args)
    validate(args)
    if pactor:
        if args.saved_channel is None or args.saved_channel.protocol != 'pactor':
            p.error('--pactor needs a PACTOR --channel')
    elif args.band not in CALLING_HZ:
        p.error(f'VARA chat has no calling frequency on {args.band} m')
    if pactor:
        return pactor_main(args)
    from hfmodem.bbs.config import configured_path
    args.bbs_config = None if args.no_bbs_service else configured_path(args.bbs_config)
    # Validate dependencies and acquire the BBS owner before touching the rig.
    with ExitStack() as held:
        service = None
        if args.bbs_config and not args.no_bbs_service:
            from hfmodem.bbs.service import open_service
            from hfmodem.contact.bbs_server import configured_directory
            legacy = configured_directory(args.bbs_directory)
            service = held.enter_context(open_service(args.bbs_config, legacy_root=legacy))
        return claimed_main(args, service)


def pactor_main(args):
    """The station runtime takes the launcher's claim and opens CAT and the keying line itself;
    a fatal signal while it holds the line unkeys through that rig, as claimed_main's does."""
    from hfmodem.core.rig import unkey_on_signal
    with unkey_on_signal(lambda: getattr(args, 'station_rig', lambda: None)()):
        return run(args, None, None, opener=open_pactor_chat)


def claimed_main(args, bbs_service=None):
    from hfmodem.core.claim import received
    from hfmodem.core.ptt import arming_refusal
    from rig_client import Rig, _install_unkey_handlers

    if refusal := arming_refusal(args.ptt_device):
        raise ValueError(refusal)
    admission = received(launch=True)
    rig = None
    try:
        rig = Rig(args.rigctld, False, print, ptt_device=args.ptt_device, line_ptt=True)
        _install_unkey_handlers(rig)
        model, dial = rig.identify()
        if args.expect_model.lower() not in model.lower() or not dial.isdigit():
            raise HostError(f'Rig identification failed: {model!r}, dial {dial!r}')
        tune(rig, (args.dial or CALLING_HZ[args.band]) + dial_offset(args), args.bw or DEFAULT_BW)
        return run(args, rig, admission, bbs_service)
    finally:
        try:
            if rig is not None:
                rig.shutdown()
                print('PTT VERDICT: ' + ('keying line handed back LOW' if rig.released_low else
                      'CANNOT PROVE PTT IS DOWN'), flush=True)
        finally:
            admission.failed()


if __name__ == '__main__':
    from kestrel_connect import exit_status
    raise SystemExit(exit_status(main))
