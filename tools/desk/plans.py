# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Soundings and campaigns for the station page: `console plan`, with the map of what it found.

A plan is made here by `consolelib.planner` and run by `console plan run` in a
process of its own, through the one command a page may have under way
(`hfmodem.station.web_run`). So the order, the limits and the record are the ones
a terminal gives, and a page that is closed stops nothing.

A plan the operator has not saved or started is kept in memory only. A page says
which form of a plan it shows, by its `revision`, and one that has changed since
is neither saved nor started.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlsplit

from consolelib import directory, modes, operator, outcomes, planner, roster, sounding
from hfmodem.ax25 import aprs_log
from hfmodem.caracara import weights
from hfmodem.core import claim, config
from hfmodem.station import ending

PREFIX = '/plans'
IDENT = re.compile(r'\d{8}T\d{6}Z-[\w-]+')
BANDS = (160, 80, 60, 40, 30, 20, 17, 15, 12, 10)
DRAFTS = 32
LISTED = 200
#: What the map goes back over.
KEPT = timedelta(days=30)
MOST = 3000
BODY = 1 << 16
MILE_KM = 1.609344
#: How long a run started in a terminal has to end once it is interrupted.
END_S = 12


class Conflict(ValueError):
    """What the page asked for no longer fits what is so."""


def revision(plan, watts):
    """What a page shows of a plan, in one word: the plan, and the power its calls are made with."""
    return hashlib.sha256(json.dumps([plan, watts], sort_keys=True).encode()).hexdigest()[:16]


def power(plan, cfg):
    """The watts a plan transmits with, or None where the radio keeps its own setting."""
    asked = plan['limits']['power_w']
    return cfg.declared_power_w if asked is None else config.clamp_power(asked, cfg.rig.power_clamp_w, '')[0]


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def place(grid, home):
    """Latitude, longitude and miles of a locator; each None when it does not read as one."""
    from hfcapture import distance_km, grid_to_latlon
    if not isinstance(grid, str) or not roster.GRID.fullmatch(grid.strip()):
        return dict(lat=None, lon=None, miles=None)
    where = grid_to_latlon(grid.strip())
    return dict(lat=where[0], lon=where[1], miles=round(distance_km(home, where) / MILE_KM) if home else None)


def number(body, name, low, high, default=None):
    value = body.get(name, default)
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} is a number from {low:g} to {high:g}')
    return value


def names(body, name, known, *, convert=None):
    """A list of `known` things, each once."""
    listed = body.get(name, [])
    if convert and isinstance(listed, list):
        listed = [convert(one) if isinstance(one, str) else one for one in listed]
    if not isinstance(listed, list) or any(type(one) not in (int, str) or one not in known for one in listed):
        raise ValueError(f'{name}: not one of those offered')
    return list(dict.fromkeys(listed))


def evidence_of(seen):
    """What kind of evidence there is on a path. Silence where somebody listened is evidence; no sounding is none."""
    return ('heard' if seen.reports else 'quiet' if seen.silent else
            'calls' if seen.tried or seen.elsewhere[0] else 'none')


class Plans:
    def __init__(self, service):
        self.service = service
        self._lock = threading.Lock()
        #: Each draft beside the choices it was made from.
        self._drafts = OrderedDict()
        self._peers = None

    # -- the station --------------------------------------------------------------

    def config(self):
        return config.load(self.service.station_file)

    def home(self, cfg):
        from hfcapture import grid_to_latlon
        grid = cfg.station.grid
        return grid_to_latlon(grid) if grid and roster.GRID.fullmatch(grid) else None

    def setup(self):
        cfg = self.config()
        station, home = cfg.station, self.home(cfg)
        ready = set(sounding.SOUNDERS)
        try:
            weights.pace_path()
        except FileNotFoundError:
            ready.difference_update(('pacev1', 'hear-pacev1'))
        return dict(
            station=dict(call=station.mycall.upper(), grid=station.grid, **place(station.grid, None)),
            transmit=station.transmit, power_w=cfg.declared_power_w, clamp_w=cfg.rig.power_clamp_w,
            bands=BANDS, signals=[dict(name=name, what=what, sends=not name.startswith('hear-'),
                                       ready=name in ready) for name, what in sounding.SIGNALS.items()],
            modes=[dict(name=name, bands=list(modes.resolve(name).bands)) for name in modes.KNOWN],
            goals={name: what for name, what in planner.GOALS.items() if name not in ('sound', 'chat')},
            report=dict(on=sounding.reporting(cfg) and home is not None, can=bool(station.mycall and home)))

    def busy(self):
        """What has the radio, in words, or None."""
        web = self.service.web
        state = web.state if web is not None else None
        if web is not None and web.chat is not None:
            return ('A chat is running' + (
                f', connected with {state["peer"]}' if state and state.get('linked') and state.get('peer') else ''))
        holder = claim.current_holder()
        if holder is None or holder.pid == os.getpid():
            return None
        return f'{holder.operation or holder.kind} has the radio (pid {holder.pid})'

    # -- plans --------------------------------------------------------------------

    @staticmethod
    def file(ident):
        if not isinstance(ident, str) or not IDENT.fullmatch(ident):
            raise ValueError('no such plan')
        return planner.running_file().with_name(f'{ident}.json')

    def read(self, ident):
        """The plan as it is, saved or not."""
        path = self.file(ident)
        if ident in self._drafts:
            return self._drafts[ident][0]
        try:
            return planner.load(path)
        except FileNotFoundError:
            raise ValueError('no such plan; make it again') from None

    def shown(self, ident, plan=None):
        """A plan for the page, with what its soundings would send and without the lists the map has."""
        plan, cfg = plan or self.read(ident), self.config()
        steps = [dict(step, results=[
            {k: len(v) if k in ('heard_us', 'we_heard') else v for k, v in result.items()
             if k in ('at', 'said', 'state', 'heard_us', 'we_heard', 'listeners')}
            for result in step['results']]) for step in plan['steps']]
        return dict(id=ident, saved=ident not in self._drafts, revision=revision(plan, power(plan, cfg)), power_w=power(plan, cfg),
                    goal=plan['goal'],
                    created=plan['created_utc'], stop=plan['stop'], limits=plan['limits'], notes=plan['notes'],
                    report=plan.get('report', False), replan=plan['replan'], progress=plan['progress'], steps=steps,
                    sends=planner.sends_of(plan, cfg))

    def draft(self, body):
        """A new plan from what the page chose, in place of the draft it `replaces`. Nothing is saved, opened or sent."""
        replaces = body.pop('replaces', None)
        cfg, now = self.config(), datetime.now(timezone.utc)
        goal = body.get('goal')
        if goal not in planner.GOALS or goal == 'chat':
            raise ValueError('goal: not one of those offered')
        bands = names(body, 'bands', BANDS)
        signals = names(body, 'signals', sounding.SOUNDERS, convert=operator.waveform_name)
        if not bands:
            raise ValueError('Choose at least one band.')
        if goal == 'sound' and not signals:
            raise ValueError('Choose what to send, or listening only.')
        given = {}
        if goal != 'sound':
            wanted = names(body, 'modes', modes.KNOWN) or list(modes.KNOWN)
            peers = body.get('peers', [])
            if not isinstance(peers, list) or not all(isinstance(one, str) for one in peers):
                raise ValueError('peers is a list of channels')
            for name in wanted:
                ids = [peer['id'] for peer in roster.peers(modes.resolve(name)) if peer['id'] in peers]
                if ids or not peers:
                    given[name] = ['--only', *ids] if ids else []
            if not given:
                raise ValueError('None of the chosen stations is on the current lists in these modes.')
        report = body.get('report', sounding.reporting(cfg))
        if type(report) is not bool:
            raise ValueError('report is true or false')
        try:
            plan = planner.build(
                goal, bands, given, minutes=number(body, 'minutes', 1, 1440, 60), tries=int(number(body, 'tries', 1, 9, 2)),
                power_w=number(body, 'power_w', .001, 1500), sound=signals, report=report and bool(signals), now=now,
                calls=outcomes.read(skipped=[]) if goal != 'sound' else [], grid=cfg.station.grid,
                reports=planner.recent_reports(now))
        except SystemExit:
            raise ValueError('a mode did not take these choices') from None
        planner.voice_dials(plan, cfg)
        with self._lock:
            ident = f'{now:%Y%m%dT%H%M%SZ}-{goal}'
            stem, n = ident, 1
            while ident in self._drafts or self.file(ident).exists():
                n += 1
                ident = f'{stem}-{n}'
            self._drafts[ident] = plan, body
            if isinstance(replaces, str):
                self._drafts.pop(replaces, None)
            while len(self._drafts) > DRAFTS:
                self._drafts.popitem(last=False)
        return self.shown(ident)

    def agreed(self, body):
        """The plan a page shows, with the steps still waiting in the order it gives them. One it leaves out goes."""
        ident = body.get('id')
        plan = self.read(ident)
        if revision(plan, power(plan, self.config())) != body.get('revision'):
            raise Conflict('This plan has changed since the page showed it. Look at it again first.')
        plan = json.loads(json.dumps(plan))
        waiting = {step['id']: step for step in plan['steps'] if step['state'] == 'waiting'}
        order = body.get('order', list(waiting))
        if not isinstance(order, list) or len(set(map(str, order))) != len(order) or any(
                type(one) is not int or one not in waiting for one in order):
            raise ValueError('order names steps that are not waiting in this plan')
        left = [one for one in waiting if one in order]
        if order != left:
            plan['replan'] = False      # The operator's own order stands, whatever the results say.
        plan['steps'] = [step for step in plan['steps'] if step['state'] != 'waiting'] + [waiting[one] for one in order]
        return ident, plan

    def not_running(self, ident):
        run = self.under_way()
        if run is not None and run['id'] == ident:
            raise Conflict('This plan is running. Stop it before changing it.')

    def save(self, body):
        with self._lock:
            self.not_running(body.get('id'))
            ident, plan = self.agreed(body)
            planner.save(plan, self.file(ident))
            self._drafts.pop(ident, None)
            return self.shown(ident, plan)

    def start(self, body):
        with self._lock:
            if (run := self.under_way()) is not None:
                raise Conflict(f'A plan is already running (pid {run["pid"]}).')
            ident, plan = self.agreed(body)
            if ident in self._drafts and self._drafts[ident][1] != body.get('choices'):
                raise Conflict('The choices have changed since this was worked out. Look at it again first.')
            if busy := self.busy():
                raise Conflict(f'Not started: {busy}. It was left alone. Start this plan once the radio is free.')
            if not any(step['state'] == 'waiting' for step in plan['steps']):
                raise Conflict('No step of this plan is left to take.')
            path = self.file(ident)
            before = path.read_bytes() if path.exists() else None
            planner.save(plan, path)
            what = ('Sounding' if plan['goal'] == 'sound' else 'Campaign') + (
                f' on {", ".join(map(str, plan["limits"]["bands_m"]))} m')
            if problem := self.service.run.start(['plan', 'run', str(path)], what, plan=ident):
                if before is None:
                    path.unlink()
                else:
                    path.write_bytes(before)
                raise Conflict(f'Not started: {problem}.')
            self._drafts.pop(ident, None)
            return self.shown(ident, plan)

    # -- the run --------------------------------------------------------------------

    def under_way(self):
        """The plan that runs now, started from a page or a terminal, or None."""
        run = planner.running()
        started = self.service.run.run if self.service.run is not None and self.service.run.running() else None
        ours = started is not None and started.get('plan')
        if run is None:
            return dict(id=ours, pid=started['pid'], page=True, starting=True, pause=False, why='', skip=[]) if ours else None
        path = Path(run['plan'])
        asked = planner.asked_of(run)
        return dict(id=path.stem if path.parent == planner.running_file().parent.resolve() else None, pid=run['pid'],
                    page=bool(ours), starting=False, pause=asked['pause'], why=asked['why'], skip=asked['skip'])

    def now(self, ident):
        run = self.under_way()
        ident = ident or (run and run['id'])
        try:
            plan = self.shown(ident) if ident else None
        except (OSError, ValueError):
            plan = None
        ours = self.service.run.seen() if self.service.run is not None else None
        return dict(run=run, plan=plan, busy=None if run else self.busy(),
                    stopping=bool(ours and ours.get('plan') and ours['stopping']))

    def ask(self, body, **asked):
        run = planner.running()
        if run is None or Path(run['plan']).stem != body.get('id'):
            raise Conflict('That plan is not running now.')
        with self._lock:
            planner.ask(run, **asked)
        return {}

    def pause(self, body):
        if type(body.get('pause')) is not bool:
            raise ValueError('pause is true or false')
        return self.ask(body, pause=body['pause'])

    def skip(self, body):
        """Leave a step out, a band of a sounding like any other."""
        plan = self.read(body.get('id'))
        step = next((one for one in plan['steps'] if one['id'] == body.get('step')), None)
        if step is None or step['state'] not in ('waiting', 'running'):
            raise Conflict('That step is over.')
        return self.ask(body, skip=[step['id']])

    def stop(self, body):
        """STOP for the plan alone: a chat or another session is not touched."""
        run = planner.running()
        if run is not None:
            planner.ask(run, stop=True)
        stopped = self.service.run.stop() if (self.service.run is not None and self.service.run.running()
                                              and self.service.run.run.get('plan')) else None
        if stopped is not None:
            return dict(state='done' if stopped.done else 'failed', detail=stopped.detail)
        if run is None:
            return dict(state='done', detail='no plan was running')
        process = ending.process(run['pid'], run['started'])
        try:
            process.interrupt()
            ended = ending.wait(lambda: not process.alive(), END_S)
        except (OSError, claim.ClaimError) as error:
            ended, why = False, f' ({error})'
        else:
            why = ''
        return (dict(state='done', detail='the plan running in a terminal was stopped') if ended else
                dict(state='failed', detail=f'the plan running in a terminal (pid {run["pid"]}) has not ended{why}, and '
                                            'may still be transmitting. Stop it where it runs, or run: '
                                            f'hfmodem down "{self.service.station_file}"'))

    # -- what is known ----------------------------------------------------------------

    def listed(self):
        found = []
        for path in planner.plans()[:LISTED]:
            try:
                plan = planner.load(path)
                calls = [step for step in plan['steps'] if step['do'] == 'call']
                found.append(dict(
                    id=path.stem, goal=plan['goal'], created=plan['created_utc'], bands=plan['limits']['bands_m'],
                    signals=sorted({step['signal'] for step in plan['steps'] if step['do'] == 'sound'}),
                    sounded=sum(any('heard_us' in one for one in step['results']) for step in plan['steps']),
                    calls=len(calls), called=sum(bool(step['results']) for step in calls),
                    waiting=sum(step['state'] == 'waiting' for step in plan['steps']),
                    because=plan['progress'].get('stopped_because')))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                found.append(dict(id=path.stem, unread=True))
        return found

    def map(self):
        """Every reception of the soundings kept here, and what each sounding came to."""
        cfg = self.config()
        home, now = self.home(cfg), datetime.now(timezone.utc)
        heard, sounded, dropped = [], [], 0
        for path in planner.plans():
            try:
                plan = planner.load(path)
                if now - planner.parse(plan['created_utc']) > KEPT:
                    break
                for step in plan['steps']:
                    for result in step['results']:
                        if step['do'] != 'sound' or 'heard_us' not in result:
                            continue
                        about = dict(plan=path.stem, band=step['band_m'], signal=step['signal'])
                        rows = [dict(about, way=way, at=one['at'], call=str(one['call']), grid=str(one.get('grid') or ''),
                                     snr=finite(one.get('snr_db')), mode=one.get('mode') or step['signal'].upper(),
                                     source=one.get('source') or (sounding.OUR_RECEIVER if way == 'we heard' else 'PSKReporter'),
                                     **place(one.get('grid'), home))
                                for way, key in (('heard us', 'heard_us'), ('we heard', 'we_heard')) for one in result[key]]
                        sounded.append(dict(about, at=result['at'], **{key: sorted({str(one['call']) for one in result[key]}) for key in ('heard_us', 'we_heard')},
                                            listeners=result.get('listeners'),
                                            said=result['said']))
                        dropped += max(0, len(heard) + len(rows) - MOST)
                        heard += rows[:max(0, MOST - len(heard))]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
        return dict(receptions=heard, soundings=sounded, dropped=dropped)

    def aprs(self):
        """The stations whose APRS reports this one heard, in any mode."""
        return dict(aprs=aprs_log.stations(time.time() - KEPT.total_seconds(), self.config().station.place))

    def peers(self):
        """Every channel that could be called, and how likely an answer looks there with the reason."""
        newest = max((path.stat().st_mtime for path in planner.plans()[:20]), default=0)
        if self._peers is None or self._peers[0] != newest or time.monotonic() - self._peers[1] > 60:
            self._peers = newest, time.monotonic(), self.ranked()
        return dict(peers=self._peers[2])

    def ranked(self):
        cfg, now = self.config(), datetime.now(timezone.utc)
        home = self.home(cfg)
        known = planner.evidence(outcomes.read(skipped=[]), cfg.station.grid, planner.recent_reports(now))
        weights = known.weights(now)
        listed = {name: {peer['id'] for peer in roster.peers(modes.resolve(name))} for name in modes.KNOWN}
        found = []
        for one in directory.stations(now=now):
            name, grid = one['mode'], one.get('grid') or ''
            seen = known.odds(name, one['call'], one['band_m'], now, weights)
            where = place(grid, home)
            kind = evidence_of(seen)
            why = planner.reason(dict(mode=name, band_m=one['band_m']), seen,
                                 where['miles'] * MILE_KM if where['miles'] is not None else math.nan, now)
            found.append(dict(
                id=one['id'], call=one['call'], bbs=one['bbs'], kind=one['kind'], mode=name, band=one['band_m'],
                dial_hz=one['dial_hz'], grid=grid, hours=one.get('hours') or '', warnings=one['warnings'],
                can_call=one['id'] in listed.get(name, ()), evidence=kind, chance=round(seen.chance, 3) if kind != 'none' else None,
                likely=planner.in_ten(seen.chance) if kind != 'none' else 'not tried yet', why=why, **where))
        return found

    # -- the page -----------------------------------------------------------------------

    def handle(self, request):
        """Every request needs the console's key, and one that changes anything has to come from the page itself."""
        url = urlsplit(request.path)
        path, web = url.path.removeprefix(PREFIX), self.service.web
        if not web.admits(request.headers):
            return request.reply(403, {'error': 'open the console page first'})
        asked = {k: v[0] for k, v in parse_qs(url.query).items()}
        if request.command == 'GET':
            look = {'/setup': self.setup, '/now': lambda: self.now(asked.get('id')), '/list': self.listed,
                    '/map': self.map, '/aprs': self.aprs, '/peers': self.peers, '/one': lambda: self.shown(asked.get('id'))}.get(path)
            return request.reply(200, look()) if look else request.reply(404, {'error': 'not found'})
        act = {'/draft': self.draft, '/save': self.save, '/start': self.start, '/pause': self.pause,
               '/skip': self.skip, '/stop': self.stop}.get(path)
        if request.command != 'POST' or act is None:
            return request.reply(404, {'error': 'not found'})
        if (body := web.body(request, BODY)) is None:
            return
        try:
            request.reply(200, act(body))
        except Conflict as error:
            request.reply(409, {'error': str(error)})
