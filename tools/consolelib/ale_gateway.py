# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An unattended mail station sharing its dial between ALE and connected mail."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
import tomllib

import numpy as np

from hfmodem.bateleur.ale import hflink as preset, words
from hfmodem.bateleur.ale.controller import Trw
from hfmodem.bateleur.ale.gateway import Gateway, Move, Window, destination, offer, slots
from hfmodem.bateleur.ale.history import CALL, History
from hfmodem.bbs.store import OwnerLock
from hfmodem.core import band, busy, config
from hfmodem.core.mail_cap import MAIL_CAP_S
from hfmodem.core.occupied import BURST_OFDM_HZ, keyed_hz
from hfmodem.core.progress import elapsed
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Control, Emission, NotPermitted
from hfmodem.core.rig import RigError
from hfmodem.station import mail_call, power
from hfmodem.station.link import AleLink
from hfmodem.winlink import InboxStore
from hfmodem.winlink.receive import station_session
from . import mail, operator, radiopost

WIDTHS = {**operator.WIDTHS, 'packet': (500,), 'pactor': (500, 2500)}
MODES = tuple(WIDTHS)


def span(mode, width):
    if mode == 'burst':
        return keyed_hz('ardop', str(BURST_OFDM_HZ[width]))
    if mode == 'pactor':
        return keyed_hz(mode, '1' if width == 500 else '')
    return keyed_hz(mode, str(width))


def fastest(choices, lqa):
    from hfmodem.contact.choose import MODEMS, SLOW
    signal = lqa['sinad'] - lqa['ber']

    def speed(pair):
        name, hz = pair.lower().split('/')
        width = int(hz)
        modem = MODEMS['ardop' if name == 'burst' else name]
        if modem.need_db:
            margin = signal - modem.need_db[SLOW]
            rate = 3000 / modem.seconds(margin, 3000, SLOW)
            if name == 'ardop':
                rate *= .5
            if name == 'pactor':
                if width == 500:
                    rate = min(rate, 12)
            else:
                scale = width / modem.width_hz
                rate *= scale ** .5 if margin > 6 else min(1, 1 / scale)
        else:
            margin = signal - (0 if name == 'rpr' else 6)
            rate = 20 if name == 'rpr' else 30
        return (margin >= 0, rate if margin >= 0 else margin, rate)

    return sorted(choices, key=speed, reverse=True)


def widths(mode, protocol, answer_bw=None):
    choices = WIDTHS[mode]
    setting = protocol.bandwidth
    if mode == 'ardop':
        setting = protocol.arqbw.removesuffix('MAX').removesuffix('FORCED')
    ceiling = setting or str({'ardop': 2000, 'pactor': 2500}.get(mode, choices[0]))
    if ceiling not in map(str, choices):
        raise ValueError(f'set [protocols.{mode}] bandwidth to one of {choices} in quotes')
    if answer_bw and mode == 'pactor' and protocol.options.get('mylevel', 3) < 3:
        ceiling = '500'
    for width in choices:
        if width > int(ceiling) or answer_bw is not None and width > answer_bw:
            break
        if mode == 'ardop':
            if protocol.arqbw.endswith('FORCED'):
                if width == int(ceiling):
                    yield width, mode
                continue
            if width >= 500 and protocol.options.get('burst', True):
                yield width, 'burst'
            if width == 2400:
                continue
        yield width, mode


def say(text):
    print(f'{datetime.now(timezone.utc):%H:%M:%SZ} {text}', flush=True)


def numbers(values, lo, hi, name, *, empty=False):
    if (not isinstance(values, (list, tuple)) or not values and not empty
            or any(type(v) is not int or not lo <= v <= hi for v in values)
            or len(set(values)) != len(values)):
        raise ValueError(f'{name} needs distinct whole numbers from {lo} to {hi}')
    return list(values)


class Plan:
    @classmethod
    def listener(cls, path, modes, args):
        from types import SimpleNamespace
        plan = cls(SimpleNamespace(config=path, reach=None, heard=None, answer_bw=getattr(args, 'answer_bw', None)))
        plan.widths = [(w, m) for w, m in plan.widths if ('ardop' if m == 'burst' else m) in modes]
        for dial in plan.working:
            if not plan.allowed(dial):
                raise ValueError(f'no enabled listener mail mode at {dial} Hz')
        if 'WL' in plan.services:
            args.mail = True
        if 'RP' in plan.services and not args.rp_gateway:
            args.radiopost = True
        return plan

    def __init__(self, args):
        self.reach = args.reach
        self.path = Path(args.config).expanduser()
        raw = tomllib.loads(self.path.read_text(encoding='utf-8'))
        raw.setdefault('station', {})['control'] = 'automatic'
        protocols = raw.get('protocols', {})
        ale = protocols.get('ale', {})
        options = ale.pop('options', {})
        if not isinstance(options, dict) or set(options) - {'working', 'scan_minutes', 'mail', 'peers', 'gateways'}:
            raise ValueError('ALE options are working, scan_minutes, mail, peers and gateways')
        self.working = numbers(options.get('working'), 1500000, 30000000, 'working')
        self.minutes = sorted(numbers(options.get('scan_minutes'), 0, 59, 'scan_minutes', empty=True))
        self.channels = numbers(ale.get('channels'), 1500000, 30000000, 'channels')
        choice = options.get('mail', raw['station'].get('mail_system'))
        if isinstance(choice, str):
            choice = [choice]
        if not isinstance(choice, list) or not choice or any(
                not isinstance(v, str) or v.lower() not in config.MAIL_SYSTEMS for v in choice):
            raise ValueError('set [protocols.ale.options] mail = ["WL", "RP"], "WL" or "RP", '
                             'or [station] mail_system = "wl" or "rp"')
        self.services = tuple(v.upper() for v in choice)
        if len(set(self.services)) != len(choice):
            raise ValueError('list each mail system once')
        self.service = self.services[0] if len(choice) == 1 else raw['station'].get('mail_system', '').upper()
        if getattr(args, 'mail', None):
            if not args.reach:
                raise ValueError('--mail needs --reach')
            self.service = args.mail
        if args.reach and self.service not in self.services:
            raise ValueError('choose an enabled service for --reach with --mail WL or --mail RP')
        self.gateways = {}
        offices = options.get('gateways', [])
        if not isinstance(offices, list) or offices and 'RP' not in self.services:
            raise ValueError('gateways needs a list of calls and RP mail')
        for call in offices:
            if not isinstance(call, str) or not re.fullmatch(r'[A-Z0-9]{1,9}(?:-(?:[1-9]|1[0-5]))?', call):
                raise ValueError('expected a RadioPost gateway call, optionally with SSID 1 to 15')
            base, _, ssid = call.partition('-')
            if base in self.gateways:
                raise ValueError('list one RadioPost gateway call per station')
            self.gateways[base] = 'RP/' + (ssid or '0')
        self.peers = options.get('peers', [])
        if not isinstance(self.peers, list):
            raise ValueError('peers must be a list of individual callsigns')
        if args.heard is not None and args.reach is not None:
            raise ValueError('choose --heard or --reach')
        if not self.minutes and (args.reach or self.peers):
            raise ValueError('outbound calls need scan_minutes')
        if ale.get('lp_level') or ale.get('conventions', 'hflink') != 'hflink':
            raise ValueError('mail gateways use clear HFLINK')
        mycall = raw['station'].get('mycall', '').upper()
        ale.update(enabled=True, host='ale', conventions='hflink', directory=[])
        ale.setdefault('addresses', [mycall])
        raw['protocols'] = {'ale': ale, **{m: protocols[m] for m in MODES if protocols.get(m, {}).get('enabled')}}
        cfg = config.parse(raw)
        if limit := getattr(args, 'answer_bw', None):
            cfg = replace(cfg, listener=replace(cfg.listener, answer_bw=limit))
        self.cfg = cfg
        if type(cfg.station.transmit) is not bool:
            raise ValueError('[station] transmit must be true or false')
        self.me = cfg.station.mycall.upper()
        p = cfg.protocols['ale']
        if not CALL.fullmatch(self.me) or list(p.addresses) != [self.me]:
            raise ValueError('use the station callsign as the only ALE address (1 to 9 letters or digits)')
        if type(p.base) is not bool:
            raise ValueError('base must be true or false')
        if p.pilot_channels:
            numbers(p.pilot_channels, 1500000, 30000000, 'pilot_channels')
        if p.nets:
            raise ValueError('gateway calls use individual addresses only')
        for peer in self.peers + ([args.reach] if args.reach is not None else []):
            if not isinstance(peer, str) or not CALL.fullmatch(peer) or peer in (self.me, *preset.NETS):
                raise ValueError('expected another individual station callsign')
        self.widths = []
        for mode in MODES:
            if mode in cfg.protocols:
                if cfg.protocols[mode].enabled is not True:
                    raise ValueError(f'[protocols.{mode}] enabled must be true or false')
                self.widths.extend(widths(mode, cfg.protocols[mode], cfg.listener.answer_bw))
        self.widths.sort(key=lambda item: -item[0])
        if not self.widths:
            if cfg.listener.answer_bw and 'ion' in cfg.protocols:
                raise ValueError(f'Ion HF needs 2450 Hz. No mail mode fits the {cfg.listener.answer_bw} Hz answer limit.')
            raise ValueError('enable a connected mail mode in the station file: ' + ', '.join(MODES))
        for dial in self.channels:
            try:
                self.check(dial, 'ale', '')
            except NotPermitted as exc:
                raise ValueError(f'ALE {dial} Hz refused by {cfg.profile.name}: {exc}') from None
        for dial in self.working:
            if not self.allowed(dial):
                raise ValueError(f'no permitted mail mode at {dial} Hz')
        self.schedule = slots(self.me, self.minutes, p.pilot_channels or self.channels) if p.base and self.minutes else {}
        self.folder = operator.data_root() / 'ale' / self.me

    def check(self, dial, mode, width):
        edges = span(mode, width)
        if mode == 'burst' and (limits := self.cfg.resolved_profile.get('tx_passband_hz')):
            if edges[0] < limits[0] or edges[1] > limits[1]:
                raise NotPermitted('Burst exceeds the transmit passband')
        emission = Emission(dial, *edges, technique='ardop' if mode == 'burst' else mode,
                            power_w=self.cfg.declared_power_w)
        self.cfg.profile.check(emission, control=getattr(self, 'control', Control.AUTOMATIC))

    def allowed(self, dial):
        choices = []
        if dial in self.working:
            for width, mode in self.widths:
                try:
                    self.check(dial, mode, width)
                except NotPermitted:
                    continue
                choices.append(f'{mode.upper()}/{width}')
        return choices

    def outbound(self, peer, service):
        return self.gateways.get(peer, 'RP') if service == 'RP' else service

    def fits(self, pair, peer, service, calling):
        mode = pair.split('/')[0].lower()
        src, dst = (self.me, peer) if calling else (peer, self.me)
        dst = destination(dst, service)
        if mode == 'sabir':
            return max(len(src), len(dst)) <= 12
        if mode in ('packet', 'rpr'):
            return max(len(src), len(dst.partition('-')[0])) <= 6
        if mode in ('ardop', 'burst'):
            return all(3 <= len(c.partition('-')[0]) <= 7 for c in (src, dst))
        if mode == 'pactor':
            return max(len(src), len(dst)) <= 8
        return max(len(src), len(dst.partition('-')[0])) <= 8 and len(dst) <= {
            'aether': 9, 'data2g': 10}.get(mode, 11)

    def preview(self, reach):
        p = self.cfg.protocols['ale']
        each = len(words.address_words(self.me, words.TIS)) * Trw
        repeats = int(preset.CALL_S / each + .999) + 2
        offers = []
        for peer in [reach] if reach else self.peers or [None]:
            for service in (self.service,) if reach else self.services:
                target = self.outbound(peer, service)
                for dial in self.working:
                    choices = [pair for pair in self.allowed(dial)
                               if not peer or self.fits(pair, peer, target, True)]
                    if choices:
                        offers.append(offer(target, 'XXXXXX', dial, choices))
        return dict(callsign=self.me, control='automatic', regulatory=self.cfg.profile.name,
                    transmit=self.cfg.station.transmit, power_w=self.cfg.declared_power_w,
                    max_key_s=self.cfg.rig.max_key_s, scan_minutes=self.minutes,
                    scan_hz=self.channels, scan_rate=p.scan_rate, due_seconds_utc_hour=self.schedule,
                    sound=(f'{"TIS" if p.sound_invites else "TWAS"} {self.me} x {repeats}, clear only'
                           if self.schedule else 'off'),
                    sound_seconds_per_hour=round(len(self.schedule) * repeats * each, 3),
                    queued_peers=self.peers, reach=reach, mail=self.services, gateways=self.gateways,
                    call=f'TO {reach or "PEER"} TIS {self.me}' if self.peers or reach else 'answer only',
                    offers=list(dict.fromkeys(offers)),
                    answer='READY XXXXXX HZ MODE/WIDTH HEARD LIST or NO XXXXXX',
                    move='GO XXXXXX HZ MODE/WIDTH')


class Fixed(Plan):
    minutes = peers = ()
    gateways = {}
    services = ('RP',)
    service = 'RP'
    reach = None

    def __init__(self, listener):
        self.cfg = listener.station.cfg
        self.me = self.cfg.station.mycall.upper()
        self.folder = operator.data_root() / 'ale' / self.me
        self.working = []
        self.widths = [pair for name in listener.hosts if name in MODES
                       for pair in widths(name, self.cfg.protocols[name], self.cfg.listener.answer_bw)]


class Mail:
    visit = None

    def __init__(self, plan, office=None):
        self.plan, self.office = plan, office
        self.schedule = getattr(office, 'schedule', None)
        self.store = None
        if 'RP' in plan.services and (not office or plan.peers or plan.service == 'RP' and plan.reach):
            self.store = radiopost.store()
            try:
                radiopost.account(self.store)
            except BaseException:
                self.store.close()
                raise
        self.directory = operator.data_root() / 'winlink' / 'p2p' / 'mail'

    def lock(self, call):
        base = call.partition('-')[0]
        if CALL.fullmatch(base):
            return OwnerLock(self.plan.folder / f'{base}.lock')

    def accepts(self, service):
        if service.startswith('RP/'):
            return ('RP' in self.plan.services and self.office is not None
                    and self.office.call == destination(self.plan.me, service))
        if service == 'RP' and self.office:
            return 'RP' in self.plan.services and self.office.service.accepts_call(self.plan.me)
        return service in self.plan.services

    def waiting(self, peer, service):
        if service == 'RP':
            if peer in self.plan.gateways or radiopost.listed_gateway(peer):
                from hfmodem.mailroom.route import gateway_ids
                return frozenset(bytes.fromhex(mid) for mid in gateway_ids(self.store))
            return frozenset(item.id for address in self.store.accounts(peer)
                             for item in self.store.queued(address))
        outbox, _ = mail.prepare_p2p(peer, self.directory, self.plan.path, say=say)
        return frozenset(item.mid for item in outbox)

    def exchange(self, move, host):
        peer, calling = move.peer, move.calling
        if move.service != 'WL':
            from hfmodem.mailroom.doors import Answerer, Caller
            if calling and self.visit:
                from hfmodem.rpoffice.partner import ForwardCaller
                from hfmodem.station.listener_radiopost import Background
                visit = self.visit
                if destination(peer, move.service) != visit.peer:
                    raise ValueError('wrong forwarding partner')
                session = ForwardCaller(self.schedule.gateway, visit.peer, role=visit.role,
                                        destination=visit.destination, outward=visit.outward, batch=visit.batch)
                worker = self.office.worker
                return Background(session, worker), lambda call: worker.submit(
                    call.finish, lambda result: radiopost.report(result, say=say))
            if not calling and self.office:
                from hfmodem.station.listener import Incoming
                link = Incoming(move.protocol, peer, destination(self.plan.me, move.service), move.width, host)
                return self.office._session(link)
            if calling:
                called = destination(peer, move.service)
                configured = self.plan.gateways.get(peer)
                gateway = (configured and destination(peer, configured) == called) or radiopost.listed_gateway(called)
                if getattr(self.plan, 'require_proof', False):
                    gateway = False
                session = Caller(self.store, called, operator=self.plan.me, direct=not gateway)
            else:
                session = Answerer(self.store, self.plan.me)

            def finish(session):
                session.link_lost()
                radiopost.report(session, say=say)
            return session, finish
        self.directory.mkdir(parents=True, exist_ok=True)
        outbox, finish = mail.prepare_p2p(peer, self.directory, self.plan.path, say=say)
        held = mail.held_store(self.plan.path)
        try:
            if held:
                inbox = held.visit(peer, self.directory)
                outbox.extend(inbox.outbox)
            else:
                inbox = InboxStore(room=finish.room())
            return station_session(self.plan.me, target=peer, outbox=outbox,
                                   client_sid=config.client_sid(path=str(self.plan.path)),
                                   role='calling' if calling else 'answering', inbox_store=inbox), finish
        except BaseException:
            if held:
                held.close()
            raise


class Contact:
    """One listener host on loan to a MailCall until disconnect."""

    def __init__(self, box, listener, move, now):
        self.box, self.listener, self.move = box, listener, move
        self.host = listener.hosts[move.protocol]
        self.call = self.lock = self.target = None
        self.closing = self.down = self.cutoff = False
        self.framed = move.service.startswith('RP/')
        self.deadline = now + 90
        me = box.plan.me
        self.src = me if move.calling else move.peer
        self.dst = destination(move.peer if move.calling else me, move.service)
        command = self.host.command
        mode, width = move.protocol, move.width
        listener._armed_calls.pop(mode, None)
        command('MYCALL ' + (me if move.calling else self.dst))
        if mode in ('ardop', 'pactor'):
            command('MYAUX ,')
        if mode == 'ardop':
            burst = move.mode == 'burst'
            command('BESRABURST ' + str(burst).upper())
            command(f'ARQBW {width}{"MAX" if burst else "FORCED"}')
        elif mode == 'pactor':
            command('MYLEVEL 1' if width == 500 else 'MYLEVEL 3')
        elif mode == 'vara':
            command(f'BW{width}MAX{width}')
        elif mode != 'ion':
            command(f'BW{width}')
        for kind, text in self.host.receive():
            if kind == 'fault' or kind == 'line' and text.startswith(('FAULT', 'WRONG')):
                raise ValueError(f'{mode} setup refused: {text}')
        self.host.routed('mail' if move.service == 'WL' else 'radiopost')
        if move.calling:
            if mode == 'ardop':
                command(f'{"BURSTCALL" if burst else "ARQCALL"} {self.dst} 5')
            else:
                command(f'CONNECT {me} {self.dst}')
        else:
            listener._listening(mode, True)

    @property
    def room(self):
        room = self.host.room()
        if not self.framed:
            return room
        if self.cutoff or not self.host.drained():
            return 0
        size = 2 + int.from_bytes(self.call._unsent[:2], 'big')
        return size if room >= 2 * size else 0

    def transmit(self, data):
        (self.host.reply or self.host.write)(data)

    def clean_tx_buffer(self):
        self.host.clear()

    def _start(self, src, dst, width, now):
        move = self.move
        if (src != self.src or dst != self.dst or self.call or
                width != move.width and not (move.mode == 'pactor' and width == 500
                                             or move.mode == 'burst' and move.width == 2400 and width == 2000)):
            raise ValueError('unexpected connected station or width')
        self.lock = self.box.lock(move.peer)
        session, self.finish = self.box.exchange(move, self.host)
        self.listener.accepted_width(move.protocol, width)
        self.call = mail_call.MailCall(self, session, move.protocol)
        self.call.modem_connected(src, dst, width)
        self.deadline = now + MAIL_CAP_S

    def poll(self, now):
        if self.framed and self.call and not self.closing and now >= self.deadline:
            self.closing = self.cutoff = True
            self.call.client.leave()
            self.listener.end(self.move.protocol)
            self.deadline = now + mail_call.CLOSE_S
        for kind, payload in self.host.receive():
            if kind == 'fault':
                return f'{self.move.mode} fault: {payload}'
            if kind == 'data' and self.call:
                self.call.modem_data_received(payload)
            if kind != 'line':
                continue
            words = payload.split()
            if not words:
                continue
            if words[0] == 'TARGET':
                self.target = words[1]
            elif words[0] == 'CONNECTED':
                if self.move.protocol == 'ardop':
                    src, dst = (self.src, words[1]) if self.move.calling else (words[1], self.target)
                else:
                    src, dst = words[1:3]
                self._start(src, dst, int(words[-1]), now)
            elif words[0] == 'BUFFER' and self.call:
                self.call.modem_buffer(int(words[1]))
            elif words[0] in ('FAULT', 'WRONG', 'REJECTEDBW', 'REJECTEDBUSY'):
                return payload
            elif words[0] == 'DISCONNECTED':
                self.down = True
                if self.call:
                    self.call.modem_disconnected()
                    session = self.call.client.session
                    if self.cutoff:
                        return 'mail session time limit'
                    if self.move.calling and self.box.visit and not session.done:
                        return 'partner disconnected before settlement'
                    return session.failure or 'link closed'
                return 'mail link failed'
        if now >= self.deadline:
            return 'mail link timed out'
        if self.call:
            client = self.call.client
            client.poll()
            self.call.push()
            if self.move.service != 'WL':
                client.session.tick(sending=not self.call.written or self.call.confirmed() < self.call._given)
            if client.done and self.call.written and self.host.drained() and not self.closing:
                self.closing = True
                self.deadline = now + mail_call.CLOSE_S
                if self.move.calling or self.move.service == 'WL':
                    self.listener.end(self.move.protocol)

    def close(self):
        try:
            self.listener._listening(self.move.protocol, False)
            if not self.down:
                self.host.command('ABORT')
        finally:
            try:
                if self.call:
                    session = self.call.client.session
                    if self.move.service == 'WL':
                        self.call.client.wait_saved()
                        if session.contact:
                            session.settle()
                    try:
                        self.finish(session)
                    finally:
                        if self.move.service == 'WL':
                            inbox = session.inbox_store
                            (getattr(inbox, 'held', None) or inbox.room).close()
            finally:
                if self.lock:
                    self.lock.close()
                if self.call:
                    self.listener._ended(self.move.protocol, 'mail handover ended')


class GatewayLane(AleLink):
    """One owner for all channel changes. Park ALE throughout a mail contact."""

    def __init__(self, listener, box, history, *, dedicated=False):
        self.listener, self.dedicated = listener, dedicated
        station = listener.station
        self.phase = 'home'
        self.failure = None
        self.scanning = self.posted = False
        self.plan, self.box = box.plan, box
        self.fixed = self.gateway = None
        self.next_visit = 0
        if history is None:
            self.station = station
        else:
            super().__init__(station)
            self.modem.observer = self
            ctl = self.modem.ctl
            ctl._sound_due = []
            self.gateway = Gateway(ctl, history, self.dials, self.plan.working,
                                   self.plan.services, self.allowed, say, rank=fastest,
                                   accepts=box.accepts, fits=self.plan.fits, default=self.plan.service)
        self.contact = self.listening = None
        self.samples = deque(maxlen=1024)
        self.next_check = self.retry = 0
        self.move_started = None
        self.tried = {}
        self.retries = {}

    def allowed(self, dial):
        plan = self.box.schedule.local if self.fixed and self.box.schedule else self.plan
        return [pair for pair in plan.allowed(dial)
                if ('ardop' if pair.startswith('BURST/') else pair.split('/')[0].lower()) in self.listener.hosts]

    def _held(self):
        return not self.scanning or super()._held()

    def _tune_back(self):
        # A gateway only tunes its listed channels, including on shutdown.
        pass

    def _dial(self, dial):
        s = self.station
        with s.arbiter.try_hold() as held:
            if not held or s._stop.is_set():
                return None
            self.release_dial_pin()
            s.rig.tune(band.centre_hz(dial))
            if s.rig.cat.mode_name() not in ('USB', 'PKTUSB'):
                raise RigError('set USB or PKTUSB on the radio')
            if s.rig.dial_provenance != 'read':
                raise RigError('gateway needs dial readback')
            if getattr(self, 'last_band', None) != dial // 1000000:
                watts = power.hold(s.rig, s.cfg, s.cfg.declared_power_w, say=say)
                clamp = s.cfg.rig.power_clamp_w
                if clamp is not None and (watts is None or watts > clamp):
                    raise RigError('could not verify station power clamp')
                self.last_band = dial // 1000000
            at = int(s.audio.sample_now())
            for name, lane in s.lanes.items():
                if name in ('packet', 'rpr'):
                    lane.retuned(at)
                elif name != 'ale':
                    lane.lane.flush_to(at)
            return at

    def _tune(self, channel):
        if not self._held():
            try:
                return self._dial(self.dials[channel])
            except RigError as exc:
                say(f'ALE tune refused: {exc}')

    def transmit(self, audio, **kw):
        return super().transmit(audio, authority=self.listener.authority, fence=self.listener.fence, **kw)

    def _send(self, audio, rate):
        if self._held() or self.station._stop.is_set():
            return 'ALE suspended'
        return super()._send(audio, rate)

    def event(self, ev):
        if len(self.modem.ctl.lqa) > 4096:
            self.modem.ctl.lqa.pop(next(iter(self.modem.ctl.lqa)))
        if ev.kind in ('HEARD', 'LINKED', 'CALLED', 'AMD', 'SOUNDED', 'CALL_FAILED',
                       'LINK_ENDED', 'TX_REFUSED', 'TUNE_FAILED'):
            dial = self.dials[ev.channel] if ev.channel >= 0 else '-'
            say(f'{ev.kind} {ev.peer} {dial} Hz {ev.text} {ev.lqa or ""}'.rstrip())
        self.gateway.event(ev)

    def poll(self):
        if self.scanning:
            super().poll()
        else:
            for chunk in self.lane.poll():
                self._expect_audio = chunk.at + len(chunk.samples)
                if self.listening:
                    self.samples.append(chunk)
        if self.phase == 'ale' and not self.posted:
            self.posted = True
            self.modem.post(self._step)
        return []

    def _step(self):
        try:
            if not self.station._stop.is_set():
                self.step(time.time(), time.monotonic())
        except Exception as exc:
            say(f'Gateway stopped: {exc}')
            self.failure = exc
            self.phase = 'failed'
        finally:
            self.posted = False

    def _scan(self, utc):
        self.scanning = True
        ctl = self.modem.ctl
        ctl._tuned = False
        if not ctl._go(ctl.channel):
            self.scanning = False
            return
        self.modem._now_index = self.modem._valid_from
        now = self.modem.now
        if not ctl._sound_due and self.plan.schedule:
            ctl.schedule_sounds(now + (self.plan.schedule[d] - utc) % 3600 if d in self.plan.schedule
                                else float('inf') for d in self.dials)
        say('Scanning for ALE calls')

    def _park(self):
        self.scanning = False
        self.modem._valid_from = float('inf')
        self.modem.ctl._tuned = False

    def _due(self, utc, now, ale=None):
        if (not self.box.schedule or self.box.visit or now < self.next_visit
                or self.gateway and self.gateway.target):
            return
        self.next_visit = now + 5
        return self.box.schedule.plan(int(utc), ale=ale)

    def _visit(self, visit, utc, *, ale=False):
        schedule = self.box.schedule
        self.box.visit = visit
        if visit.batch and visit.dial not in schedule.local.working:
            schedule.local.working.append(visit.dial)
        schedule.start(visit, int(utc))
        peer, _, ssid = visit.peer.partition('-')
        service = 'RP/' + (ssid or '0')
        pair = f'{visit.mode.upper()}/{visit.width}'
        if ale:
            state = schedule.history(visit.peer)
            window = Window(visit.dial, pair, self.modem.now + visit.end - utc,
                            state['round'] + state['tries'] - 1)

            def result(future):
                if why := future.exception():
                    say(f'{visit.peer}: {why}')
                    self._report(False)
            self.gateway.reach(peer, service, window=window).add_done_callback(result)
        else:
            self.fixed = Move(peer, visit.dial, visit.mode, visit.width, True, service)

    def _report(self, success):
        visit, self.box.visit = self.box.visit, None
        if visit:
            self.box.schedule.finish(visit, success, int(time.time()))

    def _queue(self, now):
        utc = time.time()
        if visit := self._due(utc, now, self.gateway):
            self._visit(visit, utc, ale=True)
            return
        if self.gateway.target or now < self.next_check:
            return
        self.next_check = now + 30
        for peer in self.plan.peers:
            for service in self.plan.services:
                key = peer, service
                waiting = self.box.waiting(peer, service)
                fresh = waiting - self.tried.get(key, set())
                self.tried[key] = waiting
                if not waiting or fresh:
                    self.retries.pop(key, None)
                if waiting and now >= self.retries.get(key, (0, 0))[0]:
                    self.request(peer, service)
                    return

    def request(self, peer, service):
        def report(result):
            key = peer, service
            why = result.exception()
            if peer in self.plan.peers:
                previous = self.retries.get(key, (0, 0))[1]
                delay = min(24 * 3600, max(3600, previous * 2)) if why else 3600
                self.retries[key] = time.monotonic() + delay, delay if why else 0
            if why:
                say(f'{peer}: {why}')
            else:
                say(f'{peer} connected for {service} mail')
        self.gateway.reach(peer, self.plan.outbound(peer, service)).add_done_callback(report)

    def _end(self, why, now):
        self.listening = None
        if getattr(self.plan, 'once', None):
            self.result = int(why != 'link closed')
        if self.contact:
            contact, self.contact = self.contact, None
            contact.close()
        if self.fixed or self.gateway and self.gateway.move and self.gateway.matches_target():
            self._report(why == 'link closed')
            self.fixed = None
        if self.gateway and self.gateway.move:
            self.gateway.returned(why, self.station.audio.sample_now() / CARD_RATE_HZ)
        else:
            say(why)
        self.listener.expected = None
        self.phase = 'return'
        self.retry = now + 1
        self.move_started = None

    def _work(self, move, now):
        if move.calling and self.box.visit:
            if time.time() >= self.box.visit.end:
                raise ValueError('partner window closed')
            pair = f'{move.mode.upper()}/{move.width}'
            if not self.plan.fits(pair, move.peer, move.service, True):
                raise ValueError('partner callsign does not fit')
        if f'{move.mode.upper()}/{move.width}' not in self.allowed(move.dial):
            raise ValueError('working channel refused')
        if not self.listening:
            if self.move_started is None:
                self.move_started = now
            if now - self.move_started > 10:
                raise ValueError('station still busy')
            at = self._dial(move.dial)
            if at is None:
                return
            self.samples.clear()
            self.listening = move
            self.start_at = at
            say(f'{move.dial} Hz {move.mode.upper()} {move.width} Hz, '
                + (f'calling {move.peer}' if move.calling else f'listening for {move.peer}'))
        # The answerer checks first. The caller leaves time for TWAS to decode.
        elapsed = (self.station.audio.sample_now() - self.start_at) / CARD_RATE_HZ
        extra = (2 if self.fixed else 6) if move.calling else .25
        if elapsed < busy.POUNCE_WINDOW_S + extra:
            if now - self.move_started > 15 + extra:
                raise ValueError('working channel receive timeout')
            return
        captured, end = [self.listener._capture_audio()] if self.fixed else [], None
        while self.samples and not self.fixed:
            chunk = self.samples.popleft()
            if chunk.faults or captured and chunk.at != end:
                captured.clear()
            end = chunk.at + len(chunk.samples)
            captured.append(chunk.samples[max(0, self.start_at - chunk.at):])
        window = int(CARD_RATE_HZ * busy.POUNCE_WINDOW_S)
        if (not captured or sum(map(len, captured)) < window or
                busy.is_busy(np.concatenate(captured)[-window:], CARD_RATE_HZ,
                             span(move.mode, move.width))[0]):
            raise ValueError('working channel busy or no clear reading')
        if abs(self.station.rig.dial() - move.dial) > band.QSY_TOLERANCE_HZ:
            raise RigError('working dial changed')
        self.move_started = None
        self.listener._retuned()
        self.station.arbiter.unpark(move.protocol)
        if not move.calling:
            self.listener.expected = move.peer, destination(self.plan.me, move.service)
        try:
            self.contact = Contact(self.box, self.listener, move, now)
        except Exception:
            self.listener._listening(move.protocol, False)
            self.listener.hosts[move.protocol].command('ABORT')
            raise
        self.listening = None

    def step(self, utc, now):
        g, ctl = self.gateway, self.modem.ctl
        scan = int(utc // 60) % 60 in self.plan.minutes
        if self.scanning:
            if self.modem.now < ctl._tx_end:
                return
            if not g.move and (scan or ctl.state != ctl.AVAILABLE or self.modem.now < ctl._pause_until):
                if scan:
                    self._queue(now)
                g.tick(self.modem.now, scanning=scan)
                if not g.move:
                    return
            self._park()
        if not g.move and scan:
            self.modem._valid_from = 0
            try:
                self._scan(utc)
            except RigError as exc:
                self._park()
                self._end(str(exc), now)
            return
        self.phase = 'work' if g.move else 'return'

    def tick(self, roam):
        """The listener owner hands the dial to the ALE worker and takes it back for mail."""
        if self.failure:
            raise self.failure
        utc, now = time.time(), time.monotonic()
        scan = int(utc // 60) % 60 in self.plan.minutes
        listener, arbiter = self.listener, self.station.arbiter
        if self.phase == 'home':
            visit = None if scan or self.dedicated else self._due(utc, now)
            if not visit and not scan and not self.dedicated:
                return False
            if not listener.suspend(lambda: roam._busy(pending=True) or roam.following is not None
                                    or any(restart.first for restart in roam.restarts.values())
                                    or roam.prober and roam.prober.pending()):
                return False
            if roam.prober:
                roam.prober.retuned()
            self.home = listener.dial_hz
            if getattr(self.plan, 'once', None):
                self.fixed = self.plan.once
                self.phase = 'work'
            elif visit:
                self._visit(visit, utc)
                self.phase = 'work'
            else:
                self.phase = 'ale' if scan else 'return'
        roam.runtimes.record()
        for mode, host in listener.hosts.items():
            if self.contact is None or mode != self.contact.move.protocol:
                for _ in host.receive():
                    pass
        if self.phase == 'work' and not self.posted:
            try:
                if self.contact:
                    ended = self.contact.poll(now)
                    if self.contact.call and not self.fixed:
                        self.gateway.connected(self.contact.call)
                    if ended:
                        self._end(ended, now)
                else:
                    self._work(self.fixed or self.gateway.move, now)
            except Exception as exc:
                self._end(f'Mail failed: {exc}', now)
        if self.box.office and self.box.office.maintenance:
            self.box.office.maintenance.update('session' if self.contact else 'stopped', [])
        if self.phase == 'return' and now >= self.retry and not self.posted:
            if arbiter.contact_protocol or any(host.engaged() for host in listener.hosts.values()):
                return True
            for mode in listener.hosts:
                arbiter.park(mode)
            if scan:
                self.phase = 'ale'
            elif not self.dedicated:
                try:
                    if self._dial(self.home) is None:
                        raise RigError('radio still busy')
                    dial = self.station.rig.dial()
                    if abs(dial - self.home) > band.QSY_TOLERANCE_HZ:
                        raise RigError(f'read back {dial} Hz')
                except (RigError, OSError) as exc:
                    say(f'Cannot return to {self.home} Hz: {exc}. Listener suspended. Retrying in 5 seconds.')
                    self.retry = now + 5
                    return True
                listener._retuned()
                if 'ardop' in listener.hosts:
                    burst = self.station.cfg.protocols['ardop'].options.get('burst', True)
                    listener.hosts['ardop'].command('BESRABURST ' + str(burst).upper())
                listener._warnings(listener._ceilings(listener.channel, tuple(listener.hosts)))
                listener.resume()
                self.phase = 'home'
                say(f'Answering on {self.home} Hz')
        return True

    def stop(self):
        if self.gateway:
            super().stop()
        if self.contact:
            self.contact.close()
        self._report(False)


@contextmanager
def scheduled(roam, plan, office=None, *, dedicated=False):
    station = roam.station
    if plan is None:
        plan = office.schedule.local
    plan.folder.mkdir(parents=True, exist_ok=True)
    box = Mail(plan, office)
    try:
        history = None if isinstance(plan, Fixed) else History(plan.folder / 'heard.db')
        lane = GatewayLane(roam.listener, box, history, dedicated=dedicated)
        if plan.reach:
            if plan.reach in plan.peers:
                lane.tried[plan.reach, plan.service] = box.waiting(plan.reach, plan.service)
            lane.request(plan.reach, plan.service)
        if history is not None:
            station.audio.subscribe(lane.lane)
            station.lanes = {**station.lanes, 'ale': lane}
        try:
            if history is not None:
                lane.start()
            roam.listener.mail_lock = box.lock
            roam.scanner = lane
            yield lane
        finally:
            roam.listener.mail_lock = None
            roam.scanner = None
            if history is not None:
                station.drop_lane('ale')
            else:
                lane.stop()
    finally:
        if box.store:
            box.store.close()


def run(args):
    plan = Plan(args)
    if args.heard is not None:
        path = plan.folder / 'heard.db'
        if not path.exists():
            print('No ALE reports yet')
            return 0
        history = History(path)
        for item in history.recent():
            if not args.heard or item.via == args.heard:
                when = datetime.fromtimestamp(time.time() - item.age_s, timezone.utc)
                worked = {None: '-', True: 'linked', False: 'no link'}[item.worked]
                print(f'{item.via} {item.dial} Hz {when:%Y-%m-%d %H:%MZ} quality {item.quality} {worked}')
        if args.heard:
            for hint in history.who_can_reach(args.heard):
                print(f'{args.heard} via {hint.via} quality {hint.quality} {elapsed(hint.age_s)} ago (reported)')
        return 0
    preview = plan.preview(args.reach)
    if plan.cfg.listener.answer_bw:
        preview['answer_bw'] = plan.cfg.listener.answer_bw
        if 'ion' in plan.cfg.protocols and plan.cfg.listener.answer_bw < 2450:
            preview['skipped'] = ['Ion HF needs 2450 Hz. It will not start.']
    print(json.dumps(preview, indent=2), flush=True)
    if args.dry_run:
        return 0
    return operate(plan)


def operate(plan):
    once = getattr(plan, 'once', None)
    if not plan.cfg.station.transmit:
        raise ValueError('station transmit=false')
    plan.cfg.require_audio('ALE gateway', input=True, output=True, drive=True)
    from chat_terminal import Headless, open_any_chat, parser
    from hfmodem.core.rig import unkey_on_signal
    from hfmodem.contact.chat_channels import Channel
    if not plan.minutes and not once:
        raise ValueError('set scan_minutes or run console chat for answering only')
    dial = plan.working[0]
    metres = next((b for lo, hi, b in band.AMATEUR_HF_BANDS if lo*1e6 <= dial <= hi*1e6), None)
    modes = [once.protocol] if once else [mode for mode in MODES if mode in plan.cfg.protocols]
    directory = plan.folder / 'sessions' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    chat = parser(multimode=True).parse_args([
        '--mycall', plan.me, '--band', str(metres), '--dial', str(dial), '--modes', ','.join(modes),
        '--session', str(directory), '--rx-device', plan.cfg.audio.input, '--no-answer',
        '--no-bbs', '--no-bbs-service', '--no-pskreporter'])
    chat.start_channel = Channel('ale', 'vara', metres, dial, None, 'vchat')
    chat.scanner, chat.rigctld = plan, None
    with unkey_on_signal(lambda: getattr(chat, 'station_rig', lambda: None)()):
        with open_any_chat(chat, output=Headless()) as (roam, _):
            while not roam.station._stop.is_set():
                roam.tick()
                if once and roam.scanner.phase == 'return':
                    return roam.scanner.result
    return int(bool(once))
