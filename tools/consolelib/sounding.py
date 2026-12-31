# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A short signal on a band, and who heard it.

A sounder sends one signal on one band, listens, and gathers whatever reports
of it arrive. It takes its own station lease and keys through the same station
paths a call does, so the executor above it only ever sees what came back. It is
given all its bands at once, because one question to PSKReporter covers them all
and only one may be asked every five minutes. CW and RTTY are read off the Reverse
Beacon Network's live spots while they are sent.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from functools import partial
import math
import signal as signals
import threading
import time
from typing import Protocol

from hfmodem.harrier.turns import Turns
from hfmodem.station import rbn, wsprnet
from hfmodem.station.pskreporter import HeardUs, Reception
from hfmodem.station.tuning import retune

from .odds import Report, report_weight

#: What each signal is, and who reports it. `console plan --sound` takes these names.
SIGNALS = {
    'wspr': 'a WSPR transmission, reported by WSPRnet and PSKReporter listeners',
    'ft8': 'two FT8 calls, reported by PSKReporter listeners',
    'ohfd': 'one OHFD30 beacon, reported on PSKReporter and ohfd.org',
    'radev2': 'one RADE V2 voice test, reported on PSKReporter and FreeDV Reporter',
    'pacev1': 'one PACE V1 voice test, reported on PSKReporter and HamDV',
    'cw': 'two CW calls, reported by Reverse Beacon Network skimmers',
    'rtty': 'two RTTY calls, reported by Reverse Beacon Network skimmers',
    'vara-chat': 'a VARA chat beacon, reported to PSKReporter by chat stations',
    'pactor-chat': 'a PACTOR chat beacon, reported to PSKReporter by chat stations',
    'ardop-chat': 'an ARDOP chat beacon, and whom we hear on its frequency',
    'hear-ft8': 'listening for FT8, sending nothing',
    'hear-wspr': 'listening for WSPR, sending nothing',
    'hear-ohfd': 'listening for OHFD at all three speeds, sending nothing',
    'hear-radev2': 'listening for RADE V2 callsigns, sending nothing',
    'hear-pacev1': 'listening for PACE V1 callsigns, sending nothing',
    'hear-beacons': 'listening for the NCDXF beacons, sending nothing',
}
#: The signals whose listening WSPRnet may be told of.
FOR_WSPRNET = ('wspr', 'hear-wspr')
OUR_RECEIVER = 'our receiver'


def reporting(cfg):
    """Whether the station file has this station tell PSKReporter whom it hears."""
    return bool(getattr(getattr(cfg, 'pskreporter', None), 'report', False))


class Stopped(KeyboardInterrupt):
    """The operator's stop, with what was learned before it."""

    def __init__(self, soundings):
        super().__init__()
        self.soundings = soundings


def dials_for(cfg, mode, bands_m, watts, *, sends=True):
    """The dial on each band, and why the other bands have none."""
    from hfmodem.harrier import station_runtime as air
    dials, left_out = {}, {}
    for band in bands_m:
        try:
            dials[band] = air.dial_for(mode, band, cfg, watts)
            hz = sum(mode.usual_hz) / 2 if not mode.clocked else 1500
            why = (air.refusal(mode, dials[band], hz, cfg, watts) or air.too_low(cfg, watts, dials[band])) if sends else None
        except ValueError as error:
            why = str(error)
        if why:
            dials.pop(band, None)
            left_out[band] = why
    return dials, left_out


def preview(signal, bands_m, power_w, cfg, **options):
    """What one sounding would send on each band, before anything opens: `Sounder.preview`, or why there is none."""
    if (sounder := SOUNDERS.get(signal)) is None:
        return [dict(signal=signal, band_m=band, why_not=f'no {signal} sounder is installed') for band in bands_m]
    return sounder.preview(bands_m, power_w, cfg, **options)


def weak_mode(signal):
    from hfmodem.harrier.slot import MODES
    name = signal.removeprefix('hear-')
    return MODES['ohfd30' if name == 'ohfd' else name]


def slot_preview(signal, bands_m, power_w, cfg):
    """What Harrier would send or listen for."""
    from hfmodem.core.rig import RigError
    from hfmodem.harrier import station_runtime as air
    from hfmodem.harrier import terminal
    from hfmodem.harrier.slot import FT8, WSPR
    sends = not signal.startswith('hear-')
    mode = weak_mode(signal)
    watts = air.power_for(cfg, mode, power_w)[0]
    if sends:
        try:
            air.check(cfg, mode, watts)
            text = air.introductions(mode, cfg.station.mycall.upper(), cfg.station.grid, watts)[0]
        except (RigError, ValueError) as error:
            return [dict(signal=signal, band_m=band, why_not=str(error)) for band in bands_m]
    dials, left_out = dials_for(cfg, mode, bands_m, watts, sends=sends)
    rows = []
    for band in bands_m:
        row = dict(signal=signal, band_m=band, why_not=left_out.get(band))
        if band in dials:
            row['dial_hz'] = dials[band]
        if band in dials and sends:
            low, high = (1420, 1580) if mode is WSPR else (terminal.LOW_HZ, terminal.HIGH_HZ + 50)
            if not mode.clocked:
                low, high = (sum(mode.usual_hz) / 2 + edge for edge in mode.spread_hz)
            row.update(times=2 if mode is FT8 else 1, seconds=mode.duration_s, power_w=watts,
                       low_hz=dials[band] + low, high_hz=dials[band] + high, text=text)
        rows.append(row)
    return rows


@dataclass(frozen=True)
class Sounding:
    band_m: int
    signal: str
    at: datetime
    heard_us: list[Reception] = field(default_factory=list)
    we_heard: list[Reception] = field(default_factory=list)
    #: Whether receivers that report this signal were listening on the band. Only
    #: then does silence say anything; None is not known.
    listeners: bool | None = None
    note: str = ''

    def reports(self):
        """What this sounding says about the band, in the terms `odds` weighs."""
        from hfcapture import grid_to_latlon
        from .roster import GRID
        found = [Report(r.at, self.band_m, r.call, grid_to_latlon(r.grid) if GRID.fullmatch(r.grid) else None,
                        weight=report_weight(r.mode, r.snr_db))
                 for r in (*self.heard_us, *self.we_heard)]
        if not found and self.listeners:
            found = [Report(self.at, self.band_m, heard=False)]
        return found


class Sounder(Protocol):
    signal: str
    minutes: float      # what one band costs, for the plan's time
    asking: float       # what gathering the reports costs, once for all bands

    def preview(self, bands_m: list[int], power_w: float | None, cfg) -> list[dict]:
        """What `sound` would send on each band, by the same rules and with nothing opened.

        Each is `band_m`, `signal`, `why_not` (or None), and where it can go `dial_hz`, `low_hz` and
        `high_hz` it may land between, the `times` it is sent, `seconds` for each, `text` and `power_w`.
        A band that is only listened to has no `times`.
        """

    def sound(self, bands_m: list[int], *, power_w: float | None, report: bool | None = None,
              turns: Turns | None = None) -> list[Sounding]:
        """`report` is whether PSKReporter is told whom we hear, None leaving it to the station file.
        An operator's stop is raised as `Stopped`.

        `turns.next(band)` is asked before each band, and a band it refuses is not in the answer.
        """


def stated_power(cfg, power_w):
    """The watts to state for a transmission: the ones asked for, within the station's own limit."""
    from hfmodem.core import config
    return cfg.declared_power_w if power_w is None else config.clamp_power(power_w, cfg.rig.power_clamp_w, '')[0]


def station_setup(power_w):
    """The station file's path, what it says, and the power to state."""
    from hfmodem.core import config
    from . import operator
    path = operator.station_file()
    cfg = config.load(path)
    return path, cfg, stated_power(cfg, power_w)


def on_air(run, wanted, sent, ended, left_out):
    """Run a sounder's turn at the station, and say whether the operator stopped it.

    A fault after something went out keeps what was sent."""
    from hfmodem.core.audio import AudioError, BurstInvalidated
    from hfmodem.core.rig import RigError
    from . import claim
    try:
        with handlers_kept():
            return run() >= 128
    except KeyboardInterrupt:
        return True
    except (RigError, AudioError, BurstInvalidated, claim.station_client.ClientError,
            ValueError, RuntimeError, OSError) as error:
        if not any(sent.values()):
            raise RuntimeError(str(error)) from error
        *_, last = sent
        ended[last] = f'cut short: {error}'
        left_out |= {band: f'not sounded: {last} m was {ended[last]}' for band in wanted if band not in sent}
        return False


UNASKED = 'stopped before anyone was asked who heard us'
YET = 'nobody has been asked yet who heard us'


def stop_note(ended, band, why):
    return '; '.join(filter(None, (ended.get(band), why)))


def letting_go(turns, so_far):
    """What a station asks as it lets the radio go: the results are kept first, then a contact may have it."""
    def hand_on(found, stopped):
        try:
            turns.keep(so_far())
        except (OSError, ValueError) as error:
            print(f'  !! the results so far were not saved: {error}', flush=True)
        return not stopped and turns.hands_on(found)
    return hand_on


def counted(result, whole):
    """Silence says nothing of a band that no whole transmission went out on."""
    return result if result.heard_us or result.band_m in whole else replace(result, listeners=None)


class Asker:
    """What every sounder that asks PSKReporter does once the station is handed back."""
    UPLOAD_S = 330
    barred = False

    def gather(self, turns, asked, began, finish, so_far):
        if began is None:
            return finish([])
        if hasattr(turns, 'defer'):
            turns.defer(self, asked, began, finish, so_far)
            return []
        try:
            return finish(self.ask(asked, began))
        except KeyboardInterrupt:
            raise Stopped(so_far(UNASKED)) from None

    def ask(self, asked, began):
        """Everybody who heard us since `began`, or None if PSKReporter did not say.

        It waits once: a query limit that still says no after that may never say yes."""
        left = max(self.UPLOAD_S, asked.wait_s())
        print(f'  asking PSKReporter who heard us in {left / 60:.0f} min', flush=True)
        self.sleep(left)
        self.barred = asked.wait_s() > 0
        return asked.since(datetime.fromtimestamp(began, timezone.utc))

    def unasked(self, asked):
        return (f'PSKReporter was not asked: {asked.error or "another program had the turn"}' if self.barred
                else f'PSKReporter did not answer: {asked.error}')


@contextmanager
def weak_reports(on, signal, cfg, report, to_wsprnet, **options):
    from . import harrier
    ohfd = signal.removeprefix('hear-') == 'ohfd'
    with harrier.on_ohfd_org(None if ohfd else False, cfg) as directory:
        if directory:
            on.listened = lambda: directory.listening(on.station.rig.dial)
        with harrier.reports(report, cfg, directory=directory, to_wsprnet=to_wsprnet, **options) as tell:
            yield tell


class SlotSounder(Asker):
    """FT8, OHFD or WSPR on each band in turn, then one question to PSKReporter about them all.

    The station is handed back before the wait for the reports: receivers send theirs
    within five minutes of hearing us. Most WSPR receivers send theirs to WSPRnet, so a
    sounder given `wsprnet` asks there too. Its page cannot cheaply tell who else was
    listening, so silence there is not known to mean anything.
    """

    def __init__(self, signal, minutes, *, fly=None, reports=HeardUs, wsprnet=None, clock=time.time, sleep=time.sleep,
                 reporter=None):
        self.signal, self.minutes, self.asking = signal, minutes, self.UPLOAD_S / 60
        self.fly, self.reports, self.clock, self.sleep = fly, reports, clock, sleep
        self.wsprnet, self.unanswered = wsprnet, ''
        self.reporter = reporter

    def preview(self, bands_m, power_w, cfg):
        return slot_preview(self.signal, bands_m, power_w, cfg)

    def sound(self, bands_m, *, power_w, report=None, to_wsprnet=None, turns=None):
        from hfmodem.core.rig import RigError
        from hfmodem.harrier import station_runtime as air
        from hfmodem.station import ohfd_tally
        mode = weak_mode(self.signal)
        path, cfg, _ = station_setup(power_w)
        watts = air.power_for(cfg, mode, power_w)[0]
        turns = turns or Turns()
        try:
            air.check(cfg, mode, watts)
            if not mode.clocked:
                air.introductions(mode, cfg.station.mycall.upper(), cfg.station.grid, watts)
        except RigError as error:
            raise RuntimeError(str(error)) from error
        asked = self.reports(cfg.station.mycall.upper())
        dials, why_not = dials_for(cfg, mode, bands_m, watts)
        left_out = {band: f'not sounded: {why}' for band, why in why_not.items()}
        sent, ended, whole, heard, stopped = {}, {}, set(), [], False
        beacons = {}

        def so_far(why=YET):
            return [replace(self.told(band, ended.get(band), sent[band], heard, asked, [], [], cfg, air),
                            listeners=None, note=stop_note(ended, band, why if sent[band] else ''))
                    for band in sent if sent[band] or any(h.band_m == band for h in heard)]
        if dials:
            def session(on):
                # Reports and transmissions use the same clock.
                asked.wall = on.clock

                with weak_reports(on, self.signal, cfg, report, to_wsprnet if self.signal == 'wspr' else False,
                                  make=self.reporter, clock=on.clock) as tell:
                    def take(h):
                        print(air.spell(h), flush=True)
                        heard.append(h)
                        tell(h)
                    try:
                        air.sounding(on, dials, None, heard=take, sent=sent, ended=ended,
                                     whole=whole, turns=turns)
                    finally:
                        if not mode.clocked:
                            from hfmodem.harrier import ohfd_message
                            for end, hz, text in on.went:
                                msg = ohfd_message.unpack(ohfd_message.pack(text))
                                beacons[air.band_of(hz)] = ohfd_tally.Sent(end, hz, mode.name, msg.call, msg.power_dbm)
            stopped = on_air(
                lambda: (self.fly or fly)(cfg, path, mode, session, watts if power_w is not None else None,
                                          letting_go(turns, so_far)),
                dials, sent, ended, left_out)
        turns.over()
        times = sorted(at for band in sent.values() for at in band)
        if stopped:
            raise Stopped(so_far(UNASKED))

        def finish(found):
            from http.client import HTTPException
            self.unanswered = ''
            spots = self.ask_wsprnet(cfg.station.mycall.upper(), times) if times and self.wsprnet else []
            for band, one in beacons.items():
                if band in whole:
                    try:
                        spots.extend(ohfd_tally.receptions(one))
                    except (OSError, ValueError, HTTPException) as error:
                        ended[band] = stop_note(ended, band, f'ohfd.org did not answer: {error}')
            return [counted(self.told(band, left_out.get(band) or ended.get(band), sent.get(band), heard, asked, found,
                                      spots, cfg, air), whole)
                    for band in bands_m if band in left_out or band in sent]
        return self.gather(turns, asked, times[0] - mode.slot_s if times else None, finish, so_far)

    def ask_wsprnet(self, call, times):
        self.unanswered = ''
        print('  asking WSPRnet who heard us', flush=True)
        try:
            return self.wsprnet(call, times[0], times[-1], sleep=self.sleep)
        except (OSError, ValueError) as error:
            self.unanswered = f'WSPRnet did not answer: {error}'
            return []

    def told(self, band, left_out, sent, heard, asked, found, spots, cfg, air):
        at = datetime.fromtimestamp(sent[0] if sent else self.clock(), timezone.utc)
        result = Sounding(band, self.signal, at, we_heard=received(heard, band, air))
        if not sent:
            return replace(result, note=left_out or 'nothing was sent')
        notes = [left_out] if left_out else []
        notes += [f'{call} answered us' for call in dict.fromkeys(
            h.call for h in heard if h.band_m == band and h.call and h.to == cfg.station.mycall.upper())]
        if found is None:
            notes.append(self.unasked(asked))
        if self.unanswered:
            notes.append(self.unanswered)
        mode, listeners = weak_mode(self.signal).name.upper(), None
        modes = (mode, 'OHFD') if self.signal == 'ohfd' else (mode,)
        if found is not None and not self.wsprnet:
            listeners = any((name, band) in asked.listening for name in modes)
            if not listeners:
                notes.append(f'nobody reports {mode} to PSKReporter on this band')
        ours = [replace(r, source='PSKReporter') for r in found or [] if r.mode in modes and r.band_m == band]
        if self.signal == 'ohfd':
            ours = [r for r in ours if sent[0] - 1 <= r.at.timestamp() <= sent[0] + 90]
            ours = combined(ours, [r for r in spots if r.band_m == band])
        else:
            known = {r.call for r in ours}
            ours += [replace(r, source='WSPRnet') for r in spots if r.band_m == band and r.call not in known]
        return replace(result, heard_us=ours, listeners=listeners, note='; '.join(notes))


def combined(primary, other):
    """One report per receiver, preferring one with a locator."""
    found = {}
    for r in (*primary, *other):
        if r.call not in found or not found[r.call].grid and r.grid:
            found[r.call] = r
    return list(found.values())


class Spotted:
    """The Reverse Beacon Network's feed, read beside the transmissions it is to report."""
    READY_S = rbn.RECONNECT_S + 3 * rbn.ANSWER_S

    def __init__(self, call, connect, clock):
        self.error, self.found = None, []
        self._done, self._up = threading.Event(), threading.Event()
        self._connect = connect
        self.feed = rbn.Feed(call, self._lines, wall=lambda: datetime.fromtimestamp(clock(), timezone.utc))
        self._reader = threading.Thread(target=self._read, name='rbn-feed', daemon=True)

    def _lines(self, call):
        try:
            for line in self._connect(call, self._done.is_set):
                self._up.set()
                yield line
        except OSError as error:
            self.error = str(error) or type(error).__name__

    def _read(self):
        try:
            self.found = self.feed.receptions(math.inf)
        finally:
            if not self._done.is_set():
                self.error = self.error or 'the feed ended early'
            self._up.set()

    def __enter__(self):
        self._reader.start()
        try:
            self._up.wait(self.READY_S)
        except BaseException:
            self._done.set()
            raise
        if self.error or not self._up.is_set():
            self._done.set()
            raise RuntimeError('the Reverse Beacon Network cannot be read, so nothing was sent: '
                               + (self.error or 'no answer'))
        return self

    def __exit__(self, *exc):
        self._done.set()
        self._reader.join(5)


class SkimmerSounder:
    """A CQ in CW or RTTY on each band, with the Reverse Beacon Network's feed read meanwhile.

    The feed has no history, so it is opened before the first call and read for a while
    after the last. It carries every spot there is, which also tells the bands that had a
    skimmer listening from those that did not.
    """
    TAIL_S = 90
    #: How far a skimmer's clock may be from ours.
    CLOCKS_S = 120

    def __init__(self, signal, minutes, *, fly=None, connect=None, clock=time.time, sleep=time.sleep):
        self.signal, self.minutes, self.asking = signal, minutes, self.TAIL_S / 60
        self.fly, self.connect, self.clock, self.sleep = fly, connect, clock, sleep

    @property
    def form(self):
        from hfmodem.station import skimmed
        return {'cw': skimmed.CW, 'rtty': skimmed.RTTY}[self.signal]

    def ready(self, cfg):
        """The callsign to send, or a `RigError` saying what the station file lacks."""
        from hfmodem.core import identification
        from hfmodem.station import skimmed
        call = identification.from_station(cfg.station).cw_call
        skimmed.check(cfg, self.form, call)
        return call

    def keyed_s(self, call):
        from hfmodem.core.rates import CARD_RATE_HZ
        from hfmodem.station import skimmed
        return len(self.form.render(self.form.text(call), skimmed.TONES_HZ[0])) / CARD_RATE_HZ

    def preview(self, bands_m, power_w, cfg):
        from hfmodem.core.rig import RigError
        from hfmodem.station import skimmed
        form, watts = self.form, stated_power(cfg, power_w)
        try:
            text = form.text(call := self.ready(cfg))
        except (RigError, ValueError) as error:
            return [dict(signal=self.signal, band_m=band, why_not=str(error)) for band in bands_m]
        seconds, half = self.keyed_s(call), form.width_hz / 2
        return [dict(signal=self.signal, band_m=band, why_not=why) if (
                    why := skimmed.refusal(cfg, form, band, watts)) else
                dict(signal=self.signal, band_m=band, why_not=None, dial_hz=form.dials[band], times=skimmed.TIMES,
                     seconds=seconds, power_w=watts, text=text,
                     low_hz=form.dials[band] + skimmed.TONES_HZ[0] - half,
                     high_hz=form.dials[band] + skimmed.TONES_HZ[-1] + half) for band in bands_m]

    def sound(self, bands_m, *, power_w, report=None, turns=None):
        """It decodes nobody, so there is nothing for `report` to tell."""
        from hfmodem.core.rig import RigError
        from hfmodem.station import skimmed
        path, cfg, watts = station_setup(power_w)
        form, turns = self.form, turns or Turns()
        try:
            call = self.ready(cfg)
        except RigError as error:
            raise RuntimeError(str(error)) from error
        left_out = {band: f'not sounded: {why}' for band in bands_m
                    if (why := skimmed.refusal(cfg, form, band, watts))}
        bands, sent, ended = [band for band in bands_m if band not in left_out], {}, {}
        whole = set()
        spotted, stopped = None, False

        def so_far(why='the skimmers have had no time to report yet'):
            told = [self.told(band, ended.get(band), sent[band], spotted) for band in bands if sent.get(band)]
            return [replace(one, listeners=True if one.heard_us else None, note=stop_note(ended, one.band_m, why))
                    for one in told]
        if bands:
            with Spotted(call, self.connect or partial(
                    rbn.connect, node=cfg.rbn.address, suffix=cfg.rbn.suffix), self.clock) as spotted:
                def session(station):
                    skimmed.sounding(station, form, bands, call, watts=watts, sent=sent, ended=ended,
                                     whole=whole, turns=turns, clock=self.clock)
                stopped = on_air(
                    lambda: (self.fly or fly_station)(cfg, path, session, watts if power_w is not None else None,
                                                      letting_go(turns, so_far)),
                    bands, sent, ended, left_out)
                turns.over()
                if any(sent.values()) and not stopped:
                    print(f'  reading the Reverse Beacon Network for {self.TAIL_S} s more', flush=True)
                    try:
                        self.sleep(self.TAIL_S)
                    except KeyboardInterrupt:
                        stopped = True
        if stopped:
            raise Stopped(so_far('stopped before every skimmer had time to report'))
        return [counted(self.told(band, left_out.get(band) or ended.get(band), sent.get(band), spotted), whole)
                for band in bands_m if band in left_out or band in sent]

    def told(self, band, said, sent, spotted):
        at = datetime.fromtimestamp(sent[0] if sent else self.clock(), timezone.utc)
        if not sent:
            return Sounding(band, self.signal, at, note=said or 'nothing was sent')
        mode, notes = self.form.name, [said] if said else []
        # A spot gives the minute only.
        first, last = sent[0] // 60 * 60 - self.CLOCKS_S, sent[-1] + self.keyed_s(spotted.feed.call) + self.CLOCKS_S
        ours = list({r.call: replace(r, source='Reverse Beacon Network') for r in spotted.found
                     if (r.mode, r.band_m) == (mode, band) and first <= r.at.timestamp() <= last}.values())
        listeners = (mode, band) in spotted.feed.listening
        if spotted.error:
            notes.append(f'the Reverse Beacon Network was not read to the end: {spotted.error}')
            listeners = True if ours else None
        elif not listeners:
            notes.append(f'no skimmer spotted anybody in {mode} on this band')
        return Sounding(band, self.signal, at, heard_us=ours, listeners=listeners, note='; '.join(notes))


#: How long the chat beacons of a fixed length key the transmitter.
BEACON_S = {'vara': 5.4, 'ardop': 3.8}
#: Each chat mode's calling channels, and the name PSKReporter has for it.
CHATS = {'vara': ('vchat', 'VARAC'), 'pactor': ('pchat', 'SAFECOM'), 'ardop': ('vchat', None)}


class ChatSounder(Asker):
    """One beacon from the chat itself on each band's calling frequency, and a minute's listening.

    The chat runs this mode, beside the VARA its listener is built on, and answers nobody.
    It holds the beacon until the channel has been clear for a few seconds, as it always does.
    """
    CLEAR_S, LISTEN_S = 60.0, 60.0

    def __init__(self, signal, minutes, *, opened=None, reports=HeardUs, clock=time.time, sleep=time.sleep,
                 steady=time.monotonic):
        self.signal, self.minutes, self.mode = signal, minutes, signal.removesuffix('-chat')
        self.prefix, self.reported = CHATS[self.mode]
        self.asking = self.UPLOAD_S / 60 if self.reported else 0.0
        self.opened, self.reports, self.clock, self.sleep, self.steady = opened, reports, clock, sleep, steady

    def where(self, band_m):
        from hfmodem.contact import pchat, vchat
        return (pchat if self.prefix == 'pchat' else vchat).CALLING_HZ.get(band_m)

    @property
    def edges(self):
        from hfmodem.core.occupied import keyed_hz
        return keyed_hz(self.mode, '1' if self.mode == 'pactor' else '500')

    @staticmethod
    def unready(cfg):
        if not cfg.station.transmit:
            return 'transmit is disabled for this station: [station] transmit is false'
        return None if cfg.station.mycall else 'no callsign: set [station] mycall'

    def refusal(self, cfg, band_m, watts):
        """Why no beacon goes out on that band here, or None."""
        from hfmodem.core.regulatory import Emission, NotPermitted
        if (dial := self.where(band_m)) is None:
            return 'this chat has no calling frequency there'
        try:
            cfg.profile.check(Emission(dial, *self.edges, technique=self.mode, power_w=watts), control=cfg.control)
        except NotPermitted as error:
            return str(error)
        return None

    def keyed_s(self, call, grid):
        if self.mode != 'pactor':
            return BEACON_S[self.mode]
        from hfmodem.shrike import pchat_unproto, unproto
        return unproto.keyed_seconds(pchat_unproto.envelope(1, call, '0A', grid.upper()))

    def preview(self, bands_m, power_w, cfg):
        watts, rows = stated_power(cfg, power_w), []
        for band in bands_m:
            why = self.unready(cfg) or self.refusal(cfg, band, watts)
            row = dict(signal=self.signal, band_m=band, why_not=why)
            if why is None:
                call, dial = cfg.station.mycall.upper(), self.where(band)
                # The beacon has room for a locator of six characters and no other.
                grid = cfg.station.grid if len(cfg.station.grid) == 6 else ''
                row.update(dial_hz=dial, times=1, seconds=self.keyed_s(call, grid), power_w=watts,
                           low_hz=dial + self.edges[0], high_hz=dial + self.edges[1], text=f'{call} {grid}'.strip())
            rows.append(row)
        return rows

    def sound(self, bands_m, *, power_w, report=None, turns=None):
        from hfmodem.station import power
        path, cfg, watts = station_setup(power_w)
        turns = turns or Turns()
        if why := self.unready(cfg):
            raise RuntimeError(why)
        left_out = {band: f'not sounded: {why}' for band in bands_m if (why := self.refusal(cfg, band, watts))}
        dials = {band: self.where(band) for band in bands_m if band not in left_out}
        asked = self.reports(cfg.station.mycall.upper()) if self.reported else None
        sent, ended, heard, stopped = {}, {}, {}, False

        # `beacon` looks at `left` on every tick, and the chat is stopped only from its own thread.
        turns.halt = lambda: None

        def so_far(why=YET):
            return [replace(self.told(band, ended.get(band), sent[band], heard.get(band, []), None, None),
                            note=stop_note(ended, band, why)) for band in dials if sent.get(band)]

        def run():
            with (self.opened or open_chat)(cfg, path, self.mode, f'{self.prefix}{next(iter(dials))}',
                                            report, letting_go(turns, so_far)) as (roam, rig, said):
                if power_w is not None:
                    power.hold(rig, cfg, watts)
                for stack in roam.stacks.values():
                    stack.session.command('/auto off')
                for band, dial in dials.items():
                    if turns.next(band):
                        self.beacon(roam, rig, said, band, dial, sent, ended, heard, turns)
            return 0
        if dials:
            stopped = on_air(run, dials, sent, ended, left_out)
        turns.over()
        times = [at for band in sent.values() for at in band]
        if stopped:
            raise Stopped(so_far(UNASKED))

        def finish(found):
            return [self.told(band, left_out.get(band) or ended.get(band), sent.get(band), heard.get(band, []), asked,
                              found) for band in bands_m if band in left_out or band in sent]
        return self.gather(turns, asked, min(times) if times and asked else None, finish, so_far)

    def beacon(self, roam, rig, said, band, dial, sent, ended, heard, turns):
        sent[band], said.wrong = [], ''
        roam.command(f'/channel {self.prefix}{band}')
        if roam.listener.dial_hz != dial:
            ended[band] = f'not sounded: {said.wrong or "the radio did not reach the channel"}'
            return
        if skipped := turns.left(band):
            ended[band] = f'not sent: {skipped}'
            return
        before, began = self.sent_at(roam, band), self.steady()
        already, wall = len(roam.heard), self.clock()
        print(f'  {band} m, {dial / 1e3:g} kHz: one {self.mode.upper()} chat beacon once the channel is clear', flush=True)
        history = roam.listener.station.arbiter.transmit_history
        overs = history().sequence
        roam.command(f'/beacon now {self.mode}')
        try:
            while (session := self.session(roam)).beacon_pending or session.steps is not None:
                if not skipped and (skipped := turns.left(band)):
                    roam.command('/stop')
                elif session.beacon_pending and self.steady() - began > self.CLEAR_S:
                    session.cancel_beacon()
                    said.wrong = f'the channel was not clear in {self.CLEAR_S:.0f} s'
                roam.tick()
        except BaseException:
            if rig.keyed:
                ended[band] = 'the beacon was cut short'
            if rig.keyed or history().sequence > overs:
                sent[band].append(wall)
            raise
        roam.tick()  # the chat shows why it sent nothing on the tick after
        if self.sent_at(roam, band) == before:
            ended[band] = f'not sent: {skipped or said.wrong or "the chat did not say why"}'
        else:
            sent[band].append(wall)
            until = self.steady() + self.LISTEN_S
            while self.steady() < until and not turns.left(band):
                roam.tick()
                self.session(roam)
            if skipped := turns.left(band):
                ended[band] = f'cut short: {skipped}'
        now = datetime.fromtimestamp(self.clock(), timezone.utc)
        heard[band] = [Reception(entry.call.upper(), now, band, self.reported or self.mode.upper(), entry.grid or '',
                                 entry.sn, OUR_RECEIVER) for entry in roam.heard[already:]
                       if entry.observation is None or entry.observation.protocol == self.mode]

    def session(self, roam):
        if self.mode not in roam.stacks:
            raise RuntimeError(f'{self.mode} stopped')
        return roam.stacks[self.mode].session

    def sent_at(self, roam, band):
        return self.session(roam).hopping.last_tx.get(band)

    def told(self, band, said, sent, heard, asked, found):
        at = datetime.fromtimestamp(sent[0] if sent else self.clock(), timezone.utc)
        result = Sounding(band, self.signal, at, we_heard=list({r.call: r for r in heard}.values()))
        if not sent:
            return replace(result, note=said or 'nothing was sent')
        notes, listeners = [said] if said else [], None
        if asked is not None and found is None:
            notes.append(self.unasked(asked))
        elif asked is not None:
            listeners = (self.reported, band) in asked.listening
            if not listeners:
                notes.append('no chat station reports to PSKReporter on this band')
        ours = [replace(r, source='PSKReporter') for r in found or [] if (r.mode, r.band_m) == (self.reported, band)]
        return replace(result, heard_us=ours, listeners=listeners, note='; '.join(notes))


def received(heard, band, air):
    """Each station our own receiver heard on a band, as it was last."""
    here = [spot for h in heard if h.band_m == band and (spot := air.spot(h))]
    return list({spot.call: Reception(spot.call, datetime.fromtimestamp(spot.received_at, timezone.utc), band,
                                      spot.mode, spot.grid, float(spot.snr_db), OUR_RECEIVER) for spot in here}.values())


class EarSounder:
    """FT8, OHFD or WSPR heard on each band in turn. It never opens the transmitter, and asks nobody anything."""
    asking = 0.0

    def __init__(self, signal, slots, *, hear=None, clock=time.time):
        self.signal, self.slots, self.hear, self.clock = signal, slots, hear, clock
        self.mode = weak_mode(signal)
        #: Up to a slot goes by before the first whole one.
        self.minutes = (slots + int(self.mode.clocked)) * self.mode.slot_s / 60

    def preview(self, bands_m, power_w, cfg):
        return slot_preview(self.signal, bands_m, power_w, cfg)

    def sound(self, bands_m, *, power_w=None, report=None, to_wsprnet=None, turns=None):
        from hfmodem.core import config
        from hfmodem.core.audio import AudioError, BurstInvalidated
        from hfmodem.core.rig import RigError
        from hfmodem.harrier import station_runtime as air
        from . import operator
        path = operator.station_file()
        cfg, turns = config.load(path), turns or Turns()
        dials, left_out = dials_for(cfg, self.mode, bands_m, None, sends=False)
        heard, began, ended, code = [], {}, {}, 0

        def session(on):
            with weak_reports(on, self.signal, cfg, report, to_wsprnet if self.signal == 'hear-wspr' else False) as tell:
                def take(h):
                    print(air.spell(h), flush=True)
                    heard.append(h)
                    tell(h)
                air.listening(on, dials, self.slots, heard=take, began=began, ended=ended, turns=turns)

        def so_far():
            return [Sounding(band, self.signal, datetime.fromtimestamp(began[band], timezone.utc),
                             we_heard=received(heard, band, air), note=ended.get(band, ''))
                    for band in bands_m if band in began]
        if dials:
            try:
                with handlers_kept():
                    code = (self.hear or hear)(cfg, path, self.mode, session, letting_go(turns, so_far))
            except (RigError, AudioError, BurstInvalidated) as error:
                if not began:
                    raise RuntimeError(str(error)) from error
                *_, last = began
                ended[last] = f'cut short: {error}'
                left_out |= {band: f'{last} m was {ended[last]}' for band in dials if band not in began}
        turns.over()
        found = []
        for band in bands_m:
            if band not in left_out and band not in began:
                continue
            at = datetime.fromtimestamp(began.get(band, self.clock()), timezone.utc)
            why = f'not listened to: {left_out[band]}' if band in left_out else ended.get(band, '')
            found.append(Sounding(band, self.signal, at, we_heard=received(heard, band, air), note=why))
        if code >= 128:
            raise Stopped([replace(one, note='stopped while listening') for one in found if one.band_m in began])
        return found


class VoiceSounder(Asker):
    minutes = 1.0

    def __init__(self, signal, *, reports=HeardUs, clock=time.time, sleep=time.sleep):
        self.signal, self.reports, self.clock, self.sleep = signal, reports, clock, sleep
        self.mode = signal.removeprefix('hear-')
        self.sends = signal == self.mode
        self.asking = self.UPLOAD_S / 60 if self.sends else 0.

    def preview(self, bands_m, power_w, cfg, *, choices=None):
        from . import radev2_sound as voice
        watts = stated_power(cfg, power_w)
        if choices is None:
            with voice.viewer(cfg, self.mode) as client:
                choices = {b: voice.choose(client, b, cfg, watts, self.sends, self.mode) for b in bands_m}
        return list(voice.preview(self.signal, bands_m, cfg, watts, choices))

    def sound(self, bands_m, *, power_w=None, report=None, turns=None, previewed=None):
        from contextlib import ExitStack
        from hfmodem.station import errand
        from . import claim, radev2_sound as voice, harrier
        path, cfg, watts = station_setup(power_w)
        mode = voice.MODES[self.mode]
        about = cfg.hamdv if mode.hamdv else cfg.freedv_reporter
        call, turns = cfg.station.mycall.upper(), turns or Turns()
        sent, began, ended, heard, whole = {}, {}, {}, {}, set()
        live, listening, notes, changes = {}, set(), {}, {}

        def so_far(why=YET):
            return [Sounding(band, self.signal, datetime.fromtimestamp(start, timezone.utc),
                             heard_us=live.get(band, []), we_heard=list(heard[band].values()),
                             note=stop_note(changes, band, stop_note(ended, band, why if sent[band] else '')))
                    for band, start in began.items()]

        def work(station):
            turns.halt = station.stop_transmit if self.sends else lambda: None
            with ExitStack() as stack:
                offer = stack.enter_context(harrier.offering(report, cfg))
                client = viewer
                for band in bands:
                    if station._stop.is_set() or not turns.next(band):
                        continue
                    choice = voice.choose(viewer, band, cfg, watts, self.sends, self.mode)
                    if 'why_not' in choice:
                        left_out[band] = choice['why_not']
                        continue
                    dial = choice['dial_hz']
                    if choice['listener_count']:
                        listening.add(band)
                    if previewed and band in previewed and previewed[band] != dial:
                        before = f'{previewed[band] / 1000:.8g} kHz' if previewed[band] else 'no dial'
                        changes[band] = f'preview was {before}, now {choice["dial_reason"]}'
                        print(f'  {band} m {mode.label}: {changes[band]}', flush=True)
                    began[band], sent[band], heard[band] = self.clock(), [], {}
                    retune(station, dial, protocol=self.mode)
                    if viewer and client is viewer and about.report:
                        client = voice.reporter(cfg, dial, self.sends, self.mode)
                        stack.callback(client.close)
                    elif client:
                        client.tuned(dial)
                    try:
                        voice.visit(station, wave, audio, band, dial, watts, turns, sent=sent, ended=ended, whole=whole,
                                     heard=heard, client=client, offer=offer, clock=self.clock)
                    finally:
                        if client and sent[band]:
                            now = datetime.fromtimestamp(self.clock(), timezone.utc)
                            live[band] = voice.reports(viewer.roster, call, band, dial, sent[band][0], now,
                                                       self.mode, cfg.station.grid)
                            if not viewer.ready.is_set():
                                notes[band] = f'{viewer.title} did not answer'

        def run():
            claim.release(path)
            return (errand.run if self.sends else errand.receive)(cfg, path, work, hand_on=letting_go(turns, so_far))

        with voice.viewer(cfg, self.mode) as viewer:
            choices = {b: voice.choose(viewer, b, cfg, watts, self.sends, self.mode) for b in bands_m}
            rows = self.preview(bands_m, power_w, cfg, choices=choices)
            bands = [row['band_m'] for row in rows if not row['why_not']]
            left_out = {row['band_m']: row['why_not'] for row in rows if row['why_not']}
            asked = self.reports(call) if self.sends and bands else None
            if bands:
                wave, audio = voice.prepare(cfg, self.sends, self.mode)
                if on_air(run, bands, sent if self.sends else began, ended, left_out):
                    turns.over()
                    raise Stopped(so_far(UNASKED))
        turns.over()

        def finish(found):
            results = {r.band_m: r for r in so_far('')}
            for band, why in left_out.items():
                results[band] = Sounding(band, self.signal, datetime.fromtimestamp(self.clock(), timezone.utc), note=why)
            for band, times in sent.items():
                if not times:
                    continue
                result = results[band]
                psk = [replace(r, source='PSKReporter', mode=self.mode.upper()) for r in found or []
                       if (r.mode, r.band_m) == (mode.spotted, band)
                       and times[0] - 1 <= r.at.timestamp() <= times[0] + 60]
                ours = combined(result.heard_us, psk)
                # A PSKReporter band alone cannot place a listener on this dial.
                listeners = True if ours or band in listening else None
                note = '; '.join(filter(None, (result.note, notes.get(band), self.unasked(asked) if found is None else '')))
                results[band] = counted(replace(result, heard_us=ours, listeners=listeners, note=note), whole)
            return [results[b] for b in bands_m if b in results]
        times = [t for values in sent.values() for t in values]
        return self.gather(turns, asked, min(times) - 1 if times else None, finish, so_far)


class BeaconEar:
    """The NCDXF beacons on each band in turn, for a round of theirs. It never opens the transmitter.

    A beacon that is heard says that its part of the world is open on that band. One that is not says nothing."""
    signal, asking = 'hear-beacons', 0.0
    #: A round, and up to a slot before its first whole one.
    minutes = 3.5

    def __init__(self, *, hear=None, clock=time.time):
        self.hear, self.clock = hear, clock

    @staticmethod
    def refusal(band):
        from hfmodem.melierax import beacon
        return None if band in beacon.BANDS else f'the beacons are on {", ".join(map(str, beacon.BANDS))} m only'

    def preview(self, bands_m, power_w, cfg):
        from hfmodem.melierax import beacon
        return [dict(signal=self.signal, band_m=band, why_not=why) if (why := self.refusal(band)) else
                dict(signal=self.signal, band_m=band, why_not=None, dial_hz=beacon.BANDS[band] - beacon.TONE_HZ)
                for band in bands_m]

    def sound(self, bands_m, *, power_w=None, report=None, turns=None):
        from hfmodem.core import config
        from hfmodem.core.audio import AudioError, BurstInvalidated
        from hfmodem.core.rig import RigError
        from . import beacons, operator
        path = operator.station_file()
        cfg, turns = config.load(path), turns or Turns()
        left_out = {band: f'not listened to: {why}' for band in bands_m if (why := self.refusal(band))}
        table, began, ended, code = beacons.Table(), {}, {}, 0

        def told(band, note=''):
            at = datetime.fromtimestamp(began.get(band, self.clock()), timezone.utc)
            return beacons.sounding_of(table.heard(band), band, at, note)

        def session(ear):
            for band in bands_m:
                if band in left_out or ear.stopped or not turns.next(band):
                    continue
                began[band] = self.clock()
                print(f'{band} m: listening for the beacons for {self.minutes:g} min', flush=True)

                def heard(h):
                    table.add(h)
                    if h.grade:
                        print(beacons.line(h, cfg.station.grid), flush=True)
                if why := ear.hear(band, beacons.TURNS, heard, lambda: turns.left(band)):
                    ended[band] = f'cut short: {why}'

        def so_far():
            return [told(band, ended.get(band, '')) for band in began]
        if any(band not in left_out for band in bands_m):
            try:
                with handlers_kept():
                    code = (self.hear or beacons.hear)(cfg, path, session, letting_go(turns, so_far))
            except (RigError, AudioError, BurstInvalidated) as error:
                if not began:
                    raise RuntimeError(str(error)) from error
                *_, last = began
                ended[last] = f'cut short: {error}'
                left_out |= {band: f'not listened to: {last} m was {ended[last]}'
                             for band in bands_m if band not in began and band not in left_out}
        turns.over()
        if code >= 128:
            raise Stopped([told(band, 'stopped while listening') for band in began])
        return [told(band, left_out.get(band) or ended.get(band, '')) for band in bands_m
                if band in left_out or band in began]


@contextmanager
def handlers_kept():
    """A station takes the signals over for as long as it runs; a plan needs them back."""
    from hfmodem.station.process import FATAL_SIGNALS
    kept = {s: signals.getsignal(s) for s in (*FATAL_SIGNALS, getattr(signals, 'SIGUSR1', None)) if s}
    try:
        yield
    finally:
        for s, handler in kept.items():
            signals.signal(s, handler)


def fly(cfg, path, mode, session, watts, hand_on):
    from hfmodem.core import timecheck
    from hfmodem.harrier import station_runtime as air
    from . import claim
    clock = air.Clock()
    if mode.clocked:
        clock.check(timecheck.SERVER)
    claim.release(path)
    return air.fly(cfg, path, mode, session, dial_hz=None, watts=watts, clock=clock, hand_on=hand_on)


def fly_station(cfg, path, session, watts, hand_on):
    from hfmodem.station import errand, power
    from . import claim
    claim.release(path)

    def work(station):
        power.hold(station.rig, cfg, watts)
        session(station)
    return errand.run(cfg, path, work, hand_on=hand_on)


def give_back(found):
    """Set the radio as a sounding found it, after a run that went on to a contact and made none."""
    from hfmodem.core import config
    from hfmodem.core.audio import AudioError
    from hfmodem.core.rig import RigError
    from hfmodem.station import errand
    from . import claim, operator
    path = operator.station_file()
    try:
        claim.release(path)
        with handlers_kept():
            errand.put_back(config.load(path), path, found)
    except (claim.station_client.ClientError, AudioError, RigError, ValueError, RuntimeError, OSError) as error:
        print(f'  !! RADIO NOT RESTORED: it was found on {found} ({error})', flush=True)


class Faults:
    """The screen of a chat nobody watches: it keeps the last thing that went wrong."""
    wrong = ''

    def write(self, text):
        for line in text.splitlines():
            if line.startswith(('error: ', 'beacon held: ', 'beacon not sent: ')) or line.endswith(
                    'waiting for it to clear'):
                self.wrong = line.removeprefix('error: ')

    write_bbs = write

    def readline(self):
        return None

    def typing(self):
        return False

    def flush(self):
        pass


@contextmanager
def open_chat(cfg, path, mode, channel, report, hand_on):
    """The chat console's own session for one mode, as `(roam, rig, faults)`."""
    import os
    import chat_terminal
    from hfmodem.core import config
    from hfmodem.core.rig import unkey_on_signal
    from . import chat, claim
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    start = chat.channel_lookup()(channel)
    args = chat_terminal.parser().parse_args([
        '--mycall', cfg.station.mycall, '--band', str(start.band), '--session', str(chat.HOLDS.arms / stamp),
        '--rigctld', '', '--expect-model', '', '--ptt-device', '', '--tx-device', '', '--rx-device', '',
        '--no-bbs-service', *(['--loc', cfg.station.grid] if cfg.station.grid else [])])
    args.hand_on = hand_on
    args.start_channel, args.only, args.pskreporter = start, tuple(dict.fromkeys(('vara', mode))), report
    os.environ[config.STATION_ENV] = str(path)
    claim.release(path)
    # A stop unwinds the chat, which unkeys and hands the radio back; anything harsher unkeys and ends.
    stops = {s: signals.getsignal(s) for s in (signals.SIGINT, signals.SIGTERM, getattr(signals, 'SIGHUP', None)) if s}
    faults = Faults()
    with unkey_on_signal(lambda: getattr(args, 'station_rig', lambda: None)()):
        for s, handler in stops.items():
            signals.signal(s, handler)
        with chat_terminal.open_any_chat(args, output=faults) as (roam, _):
            try:
                yield roam, args.station_rig(), faults
            except BaseException:
                args.off_air()
                raise
        if args.interrupted():
            raise KeyboardInterrupt


def hear(cfg, path, mode, session, hand_on):
    from hfmodem.core import timecheck
    from hfmodem.harrier import station_runtime as air
    from . import claim
    clock = air.Clock()
    if mode.clocked:
        clock.check(timecheck.SERVER)
    claim.release(path)
    return air.hear(cfg, path, mode, session, clock=clock, hand_on=hand_on)


#: The sounders this station has, by signal.
SOUNDERS: dict[str, Sounder] = {
    'wspr': SlotSounder('wspr', 5.0, wsprnet=wsprnet.heard_us), 'ft8': SlotSounder('ft8', 1.5),
    'ohfd': SlotSounder('ohfd', 1.25), 'hear-ohfd': EarSounder('hear-ohfd', 130),
    **{name: VoiceSounder(name) for name in ('radev2', 'hear-radev2', 'pacev1', 'hear-pacev1')},
    'cw': SkimmerSounder('cw', 1.5), 'rtty': SkimmerSounder('rtty', 1.0),
    'vara-chat': ChatSounder('vara-chat', 2.0), 'pactor-chat': ChatSounder('pactor-chat', 2.0),
    'ardop-chat': ChatSounder('ardop-chat', 2.0),
    'hear-ft8': EarSounder('hear-ft8', 4), 'hear-wspr': EarSounder('hear-wspr', 2),
    'hear-beacons': BeaconEar()}


class FakeSounder:
    """Answers from a script and opens nothing: band -> the `Sounding` fields it returns."""

    def __init__(self, signal, script, *, clock, minutes=1.0, asking=0.0):
        self.signal, self.script, self.clock, self.minutes = signal, script, clock, minutes
        self.asking = asking
        self.sent = []

    def sound(self, bands_m, *, power_w, report=None, turns=None):
        turns = turns or Turns()
        bands_m = [band for band in bands_m if turns.next(band)]
        turns.over()
        self.sent.append((bands_m, power_w))
        self.report = report
        return [Sounding(band, self.signal, self.clock(), **self.script.get(band, {})) for band in bands_m]
