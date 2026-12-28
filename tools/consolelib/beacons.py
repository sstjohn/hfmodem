# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Which of the eighteen NCDXF beacons are heard, how well, and on which bands. It never sends.

Each beacon has ten seconds on a frequency, and all of them have been on it after three
minutes. A beacon that is not heard in its turn is only that: it may be off the air, or
heard the next time.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import itertools
import math
import statistics
import sys
import time

import numpy as np

from hfmodem.core import timecheck
from hfmodem.core.audio import AudioError, BurstInvalidated, StreamLane
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.rig import RigError
from hfmodem.melierax import beacon

from . import operator

STATUS_URL = 'https://www.ncdxf.org/beacon/IBPStatus.csv'
STATUS_KEPT_S = 86_400
#: The audio a radio passes in USB, where a recording of an unknown dial is searched.
PASSBAND_HZ = 300, 2700
TURNS = len(beacon.STATIONS)
PLACE = max(len(s.place) for s in beacon.STATIONS)


def positive(text):
    value = float(text)
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError('a number above 0')
    return value


def count(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('at least 1')
    return value


def moment(text):
    """A UTC date and time as a Unix time."""
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError('a UTC time such as 2026-12-27T07:12:00') from None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


def parser():
    top = argparse.ArgumentParser(prog='console beacon', description=__doc__)
    verbs = top.add_subparsers(dest='action', required=True)
    p = verbs.add_parser('monitor', help='show which beacons are heard, and how well; never sends',
                         description=__doc__)
    where = p.add_mutually_exclusive_group()
    where.add_argument('--band', type=int, choices=tuple(beacon.BANDS), default=20,
                       help='the band to listen on (default %(default)s)')
    where.add_argument('--hop', action=operator.BandList, bands=tuple(beacon.BANDS), nargs='*', metavar='M',
                       help='listen on these bands in turn, or on all five with none named')
    p.add_argument('--rounds', type=count, default=1, metavar='N',
                   help='with --hop: how many rounds of three minutes to spend on each band (default %(default)s)')
    p.add_argument('--minutes', type=positive, metavar='N', help='stop after N minutes; the default is at Ctrl-C')
    p.add_argument('--time-server', default=timecheck.SERVER, metavar='HOST',
                   help="checks this computer's clock first; `none` skips it (default %(default)s)")
    p.add_argument('--wav', metavar='FILE', help='read a recording or a monitor\'s capture directory instead')
    p.add_argument('--start', type=moment, metavar='UTC',
                   help='with --wav: when the recording began; without it the beacons themselves are asked')
    p.add_argument('--tone', type=float, metavar='HZ',
                   help='with --wav: the audio frequency the beacons are at; without it the passband is searched')
    return top


# -- what is shown -------------------------------------------------------------------

def bearing(here, there):
    """The way to turn an antenna, in degrees from north."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*here, *there))
    return math.degrees(math.atan2(math.sin(lon2 - lon1) * math.cos(lat2), math.cos(lat1) * math.sin(lat2)
                                   - math.sin(lat1) * math.cos(lat2) * math.cos(lon2 - lon1))) % 360


def path_to(grid, station):
    """(miles, degrees) from a locator to a beacon, or None without one."""
    from hfmodem.core.locator import GRID, distance_km, grid_to_latlon
    if not grid or not GRID.fullmatch(grid):
        return None
    here, there = grid_to_latlon(grid), grid_to_latlon(station.grid)
    return distance_km(here, there) / 1.609344, bearing(here, there)


def watts(power):
    return f'{power:g} W'


def heading(grid, times='UTC'):
    return (f'  {times:<9}{"station":<8}{"place":<{PLACE + 2}}' + (f'{"miles":>6}{"bearing":>9}' if grid else '')
            + f'{"signal":>9}  lowest power heard')


def line(h, grid, *, off=None, clock=None):
    """One slot. `clock` spells its time where there is no date to go by."""
    at = clock(h.at) if clock else f'{datetime.fromtimestamp(h.at, timezone.utc):%H:%M:%S}'
    where = path_to(grid, h.station)
    said = (f'{"?" if h.grade == "possible" else " "} {at:<9}{h.station.call:<8}{h.station.place:<{PLACE + 2}}'
            + (f'{where[0]:>6,.0f}{f"{where[1]:.0f}°":>9}' if where else ''))
    if not h.grade:
        return said + f'{"":>9}  not heard this time' + (f'; {off}' if off else '')
    said += f'{f"{h.snr_db:+.0f} dB":>9}  '
    if h.grade == 'possible':
        return said + 'possible'
    said += watts(h.lowest_w)
    if h.rounds > 1:
        said += f', over {h.rounds} rounds'
    return said + ('' if h.read else ', known by its time') + ('; it was listed as off the air' if off else '')


class Table:
    """Every beacon on every band listened to, each as well as it was heard."""

    def __init__(self):
        self.best: dict[tuple[str, int], beacon.Heard] = {}
        self.bands: list[int] = []

    @staticmethod
    def worth(h):
        return h.grade == 'heard', h.grade == 'possible', -(h.lowest_w or math.inf), h.snr_db or -math.inf

    def add(self, h):
        if h.band_m not in self.bands:
            self.bands.append(h.band_m)
        key = h.station.call, h.band_m
        if key not in self.best or self.worth(h) > self.worth(self.best[key]):
            self.best[key] = h

    def heard(self, band_m=None):
        return [h for h in self.best.values() if h.grade == 'heard' and band_m in (None, h.band_m)]

    def cell(self, call, band_m):
        h = self.best.get((call, band_m))
        return '' if h is None else watts(h.lowest_w) if h.grade == 'heard' else '?' if h.grade else '-'

    def lines(self):
        if not self.bands:
            yield 'No beacon\'s turn was heard to its end.'
            return
        bands = [band for band in beacon.BANDS if band in self.bands]
        yield 'The lowest power heard from each beacon:'
        yield f'  {"station":<8}{"place":<{PLACE + 2}}' + ''.join(f'{f"{band} m":>8}' for band in bands)
        for station in beacon.STATIONS:
            yield (f'  {station.call:<8}{station.place:<{PLACE + 2}}'
                   + ''.join(f'{self.cell(station.call, band):>8}' for band in bands)).rstrip()
        yield '  ? possibly heard   - not heard this time' + ('   blank: no turn yet' if any(
            (s.call, band) not in self.best for s in beacon.STATIONS for band in bands) else '')


def clock_said(late_s, *, recording=False):
    """What stations that come this late say of the clock, or of a recording's start."""
    way = 'fast' if late_s > 0 else 'slow'
    if recording:
        return (f'the beacons come {abs(late_s):.1f} s {"later" if late_s > 0 else "earlier"} than the time this '
                'recording was said to begin at; give --start')
    return (f'this computer\'s clock is {abs(late_s):.1f} s {way} by the beacons, too much to tell them apart by time; '
            '`hfmodem clock --set` sets it from WWV')


# -- who is off the air --------------------------------------------------------------

def read_status(text):
    """The stations the project lists as off the air, and the day it last changed the list."""
    changed, *rows = [row for row in csv.reader(io.StringIO(text)) if row]
    known = {s.call for s in beacon.STATIONS}
    states = {row[0].strip().upper(): row[1].strip().upper() for row in rows if len(row) > 1}
    if not states.keys() & known:
        raise ValueError('no beacon is in this list')
    day = datetime.fromisoformat(changed[0].strip())
    return {call: f'listed as off the air on {day:%d %b %Y}'.replace(' 0', ' ')
            for call, state in states.items() if call in known and state != 'OK'}


def status(get=None):
    """`read_status` of the project's own file, asked for once a day; of the last copy when it cannot be had."""
    from . import gateways
    name = 'ncdxf-beacon-status.csv'
    try:
        return read_status(gateways.download(name, get or (lambda: gateways.get(STATUS_URL)), read_status,
                                             STATUS_KEPT_S)[0])
    except (OSError, ValueError, gateways.HTTPException):
        kept = operator.data_root() / 'cache' / name
        try:
            return read_status(kept.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}


# -- a recording ---------------------------------------------------------------------

def samples_of(path):
    """A recording as one channel at `beacon.RATE`."""
    from scipy.signal import resample_poly
    from hfmodem.core import wav
    params, raw = wav.read_pcm(path)
    if params.sampwidth != 2:
        raise ValueError('a recording is read with 16-bit samples')
    audio = np.frombuffer(raw, '<i2')[::params.nchannels].astype(np.float32) / 32768
    shared = math.gcd(params.framerate, beacon.RATE)
    return audio if params.framerate == beacon.RATE else resample_poly(
        audio, beacon.RATE // shared, params.framerate // shared).astype(np.float32)


def replay(args, grid, off, say):
    from . import monitor
    path, provenance, rows = monitor.capture(args.wav)
    band, dial = args.band, provenance.get('dial_hz')
    low, high = PASSBAND_HZ
    if args.tone is None and dial and low < (tone := beacon.BANDS[band] - dial) < high:
        args.tone = tone
    if args.tone is not None:
        low, high = args.tone - beacon.TUNING_HZ, args.tone + beacon.TUNING_HZ
    audio, clock = samples_of(path), None
    start = args.start if args.start is not None else monitor.origin_of(rows) or monitor.opened(provenance)
    if start is None:
        start = beacon.begins(audio, band, low, high)
        if start is None:
            raise ValueError('no beacon here is strong enough to tell when the recording began; give --start')
        began = start

        def clock(at):
            into = max(0, round(at - began))
            return f'{into // 3600}:{into // 60 % 60:02}:{into % 60:02}'
        say(f'The beacons put its start {began // 60:.0f} min {began % 60:.0f} s into their three minutes. '
            'Times are from the start of the recording.')
    listener = beacon.Listener(band, centre_hz=(low + high) / 2, width_hz=(high - low) / 2)
    table = Table()
    say(f'{band} m, {beacon.BANDS[band] / 1e3:.0f} kHz')
    say(heading(grid, 'time' if clock else 'UTC'))
    step = beacon.SLOT_S * beacon.RATE
    ends = start + len(audio) / beacon.RATE
    for at in range(0, len(audio), step):
        part = audio[at:at + step]
        show(listener.push(part, start + (at + len(part)) / beacon.RATE), table, grid, off, say, clock)
    show(listener.flush(ends), table, grid, off, say, clock)
    if listener.clock_off_s is not None:
        say(clock_said(listener.clock_off_s, recording=True))
    return table


def show(found, table, grid, off, say, clock=None):
    for h in found:
        table.add(h)
        say(line(h, grid, off=off.get(h.station.call), clock=clock))


# -- the radio -----------------------------------------------------------------------

class Ear:
    """The station's receiver on one beacon frequency after another."""

    def __init__(self, station, clock, *, checked=False, say=print):
        from hfmodem.core.resample import FirDecimator
        self.station, self.clock, self.say = station, clock, say
        self.lane = station.audio.subscribe(StreamLane(CARD_RATE_HZ, depth=65536))
        self.decimator = FirDecimator(CARD_RATE_HZ, beacon.RATE, cutoff=2800)
        self.listener = beacon.Listener(next(iter(beacon.BANDS)), checked=checked)
        self.dial_hz = self._next = self._told = None

    @property
    def stopped(self):
        return self.station._stop.is_set()

    def tune(self, band_m):
        from hfmodem.station.tuning import retune
        self.dial_hz = beacon.BANDS[band_m] - beacon.TONE_HZ
        retune(self.station, self.dial_hz, protocol='beacon')
        self.lane.poll()
        self._next = None
        self.listener.tune(band_m)

    def moved(self):
        """Where the dial is now, if it was moved from the beacons."""
        dial = self.station.rig.dial()
        return dial if abs(dial - self.dial_hz) > beacon.TUNING_HZ / 2 else None

    def listen(self):
        audio, found = self.station.audio, []
        for chunk in self.lane.poll():
            samples, end = chunk.samples, chunk.at + len(chunk.samples)
            if self._next is not None and chunk.at > self._next:
                gap = min(chunk.at - self._next, beacon.CYCLE_S * CARD_RATE_HZ)
                samples = np.concatenate([np.zeros(gap, np.float32), samples])
            self._next = end
            found += self.listener.push(self.decimator.push(samples),
                                        self.clock() - (audio.sample_now() - end) / CARD_RATE_HZ)
        if self.listener.clock_off_s != self._told:
            self._told = self.listener.clock_off_s
            self.say(clock_said(self._told))
        return found

    def hear(self, band_m, slots, heard, given_up=lambda: ''):
        """Every turn on a band, `slots` of them or without end. Why it was cut short, or nothing."""
        self.tune(band_m)
        while slots > 0:
            if self.stopped:
                return ''
            if why := given_up():
                return why
            for h in self.listen():
                if (dial := self.moved()) is not None:
                    return f'the dial was moved to {dial / 1e3:g} kHz'
                heard(h)
                slots -= 1
            audio = self.station.audio
            try:
                audio.wait_until(round(audio.sample_now() + CARD_RATE_HZ / 4), cancelled=lambda: self.stopped)
            except BurstInvalidated:
                pass
        return ''


def checked_clock(server, say=print):
    """The time of day, and whether a time server has put it right."""
    from hfmodem.harrier.station_runtime import Clock
    clock, answered = Clock(), []

    def ask(name):
        found = timecheck.offset(name)
        answered.append(found is not None)
        return found
    clock.check(None if server == 'none' else server, ask=ask, say=say)
    return clock, any(answered)


def hear(cfg, path, session, hand_on=lambda found, stopped: False, *, server=timecheck.SERVER, say=print):
    """Borrow the station's receiver and run `session(ear)`, then set the radio as it was found."""
    from hfmodem.station import errand
    from . import claim
    clock, checked = checked_clock(server, say)
    claim.release(path)
    return errand.receive(cfg, path, lambda station: session(Ear(station, clock, checked=checked, say=say)),
                          hand_on=hand_on)


def live(args, cfg, path, grid, off, say):
    bands = itertools.cycle(args.hop or beacon.BANDS) if args.hop is not None else iter((args.band,))
    slots = args.rounds * TURNS if args.hop is not None else math.inf
    until = time.monotonic() + args.minutes * 60 if args.minutes else math.inf
    table, late = Table(), []

    def heard(h):
        if h.grade == 'heard' and h.rounds == 1:
            late.append(h.late_s)
        show([h], table, grid, off, say)

    def up():
        return 'the minutes are up' if time.monotonic() >= until else ''

    def session(ear):
        for band in bands:
            say(f'{band} m, {beacon.BANDS[band] / 1e3:.0f} kHz')
            say(heading(grid))
            why = ear.hear(band, slots, heard, up)
            if why and not up():
                say(f'{band} m cut short: {why}')
            if ear.stopped or up():
                return
    try:
        code = hear(cfg, path, session, server=args.time_server, say=say)
    except KeyboardInterrupt:
        code = 130
    if late and abs(middle := statistics.median(late)) > 0.5:
        say(f'The beacons came {abs(middle):.1f} s {"late" if middle > 0 else "early"} by this computer\'s clock, '
            'and that was allowed for. `hfmodem clock` checks it.')
    return table, code


def keep(table, now=None):
    """File what was heard as a sounding, so that plans and the station page have it. Where to, or None."""
    from . import executor
    now = now or datetime.now(timezone.utc)
    return executor.filed([sounding_of(table.heard(band), band, now) for band in table.bands if table.heard(band)],
                          'console beacon monitor', now)


def sounding_of(heard, band_m, at, note=''):
    """What was heard on a band, as the sounders tell it. Silence is told as nothing known."""
    from hfmodem.station.pskreporter import Reception
    from . import sounding
    return sounding.Sounding(band_m, 'hear-beacons', at, note=note, we_heard=[
        Reception(h.station.call, datetime.fromtimestamp(h.at, timezone.utc), band_m, 'CW', h.station.grid,
                  round(h.snr_db, 1), sounding.OUR_RECEIVER) for h in heard if h.grade == 'heard'])


def run(argv):
    from hfmodem.core import config
    from . import claim
    args = parser().parse_args(argv)
    if args.wav and args.hop is not None:
        raise ValueError('A recording is of one band; name it with --band.')
    if not args.wav and (args.start is not None or args.tone is not None):
        raise ValueError('--start and --tone describe a recording; give --wav.')
    path = operator.station_file()
    cfg = config.load(path) if path.is_file() else None
    if cfg is None and not args.wav:
        raise ValueError('There is no station file yet; `hfmodem console setup` writes one.')
    grid = cfg.station.grid if cfg else ''

    def say(text):
        print(text, flush=True)
    if not grid:
        say('Set grid under [station] in the station file to see distances and bearings.')
    off = status()
    if args.wav:
        table, code = replay(args, grid, off, say), 0
    else:
        try:
            table, code = live(args, cfg, path, grid, off, say)
        except (RigError, AudioError, BurstInvalidated, claim.station_client.ClientError) as error:
            print(error, file=sys.stderr)
            return 1
    say('')
    for text in table.lines():
        say(text)
    if not args.wav and (kept := keep(table)):
        say(f'Plans made in the next three hours count this: {kept}')
    return code
