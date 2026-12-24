# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Send a WWV-style time signal through the station, or render one to a WAV."""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from hfmodem.core.audio import BurstInvalidated
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.regulatory import Emission
from hfmodem.core.resample import for_card
from hfmodem.core.rig import RigError
from hfmodem.melierax import programme
from hfmodem.station.arbiter import LIVE, MissedIndex, Refused, TxRequest, longest_burst_s

NAME = "wwv"
HEADROOM_S = 2.0


def whole_second(t: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(math.ceil(t), dt.timezone.utc)


def last_minute(start: dt.datetime, minutes: float) -> dt.datetime:
    """The first whole minute with at least `minutes` behind it."""
    return whole_second(math.ceil((start.timestamp() + minutes * 60) / 60) * 60)


def names_us(begin: dt.datetime, seconds: float, call: str) -> bool:
    """Whether a stretch carries a whole call."""
    base = begin.replace(second=0)
    for k in range(int(seconds // 60) + 2):
        at = (base - begin).total_seconds() + 60 * k
        if at + programme.CALL_AT_S >= 0 and at + programme.call_ends(call) <= seconds:
            return bool(call)
    return False


def _compose(begin, seconds, call) -> np.ndarray:
    return for_card(programme.over(begin, seconds, call=call), programme.RATE)


def send(station, *, minutes: float, call: str, clock=time.time, say=print) -> int:
    """Key `minutes` of the signal in stretches the station's key limit allows; count them."""
    arbiter, audio, cfg = station.arbiter, station.audio, station.cfg
    settle = cfg.rig.ptt.settle_s
    longest = longest_burst_s(station.rig.max_key_s, settle)
    headroom, sent = HEADROOM_S, 0
    begin = whole_second(clock() + headroom)
    stop = last_minute(begin, minutes)

    with ThreadPoolExecutor(1) as ahead:
        def prepare(at):
            stretch = next(programme.overs(at, stop, longest, call), None)
            return stretch and (*stretch, ahead.submit(_compose, *stretch, call))

        current = prepare(begin)
        while current is not None and not station._stop.is_set():
            begin, seconds, waveform = current
            following = prepare(begin + dt.timedelta(seconds=math.ceil(seconds)))
            waveform = waveform.result()
            due = begin.timestamp() - programme.LEAD_S - clock()
            request = TxRequest(
                priority=LIVE, seq=sent, protocol=NAME, audio=waveform, rate=CARD_RATE_HZ,
                emission=Emission(station.rig.dial(), *programme.SPAN_HZ, technique=NAME,
                                  power_w=cfg.declared_power_w),
                at=round(audio.sample_now() + due * CARD_RATE_HZ), settle_s=settle)
            try:
                arbiter.submit(request)
            except MissedIndex:
                headroom *= 2
                current = prepare(whole_second(clock() + headroom))
                continue
            sent += 1
            say(f"sent {begin:%Y-%m-%d %H:%M:%S} UTC, {seconds:.0f} s")
            if names_us(begin, seconds, call) and arbiter.identity is not None:
                arbiter.identity.note_sent()
            current = following
    return sent


def _tune(station, dial_hz: int) -> None:
    from hfmodem.station.tuning import tune
    with station.arbiter.try_hold(protocol=NAME) as held:
        if not held:
            raise RigError("the station is busy; not tuned")
        tune(station, dial_hz, deadline=time.monotonic() + 10, bandwidth=2400, error=RigError)


def fly(cfg, path, args, say=print) -> int:
    from hfmodem.station.process import Station
    if not cfg.station.transmit:
        raise RigError("transmit is disabled for this station")
    station = Station(replace(cfg, protocols={}), station_file=path, ownership_preflight=False,
                      graceful_signals=True, closing_cwid=cfg.station.id_mode == "cw")

    def work(station):
        try:
            station.own()
            if station.arbiter is None:
                raise RigError("this station file names no rig to key")
            if args.freq:
                _tune(station, round(args.freq * 1000))
            say(f"dial {station.rig.dial() / 1e3:.1f} kHz USB, "
                f"carrier {(station.rig.dial() + programme.CARRIER_HZ) / 1e3:.1f} kHz")
            send(station, minutes=args.minutes, call=station.arbiter.identity.mycall, say=say)
        except (BurstInvalidated, Refused):
            if not station._stop.is_set():
                raise
        finally:
            station._stop.set()

    return station.run(on_ready=work, detach=True)


def render(path, *, minutes: float, call: str, drive: float, start: dt.datetime | None = None) -> None:
    from hfmodem.core import levels, wav
    start = start or last_minute(whole_second(time.time()), 0)
    audio = _compose(start, (last_minute(start, minutes) - start).total_seconds(), call)
    wav.write(path, levels.at_drive(audio, drive), CARD_RATE_HZ, source="hfmodem.melierax",
              starts=(start - dt.timedelta(seconds=programme.LEAD_S)).isoformat(), callsign=call)


def run(args) -> int:
    from hfmodem.core import config
    from hfmodem.core.audio import AudioError
    path = args.file or os.environ.get(config.STATION_ENV)
    cfg = config.load(path) if path else None
    if args.wav:
        render(args.wav, minutes=args.minutes, call=cfg.station.mycall if cfg else "",
               drive=config.tx_drive(None))
        print(f"wrote {args.wav}")
        return 0
    if cfg is None:
        print("Sending needs a station file; --wav writes the signal to a file instead.",
              file=sys.stderr)
        return 2
    try:
        return fly(cfg, path, args)
    except (RigError, AudioError, BurstInvalidated, Refused, OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1
