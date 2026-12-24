# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Set this computer's clock from WWV or WWVH, for a station with no network and no GPS.

Receive only, and it reads until told to write: without `--set` it reports how far
off the clock is. A time is used only after two separate readings agree.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import subprocess
import sys
import time
from collections import deque

import numpy as np

from hfmodem.core.audio import CARD_RATE_HZ, StreamLane
from hfmodem.melierax.reader import Fix, Reader

STATIONS = {"WWV": (40.678, -105.047), "WWVH": (21.989, -159.763)}
LAYER_KM, HOP_KM, EARTH_KM, C_KM_S = 300.0, 3000.0, 6371.0, 299792.458
#: The battery clock the X6100's Linux reads at boot; rtc0 is the processor's own.
X6100_RTC = "/dev/rtc1"
FIRST_YEAR = 2026
TUNE = ("Tune 1.5 kHz below WWV in USB: 2498.5, 4998.5, 9998.5, 14998.5, 19998.5 "
        "or 24998.5 kHz on the dial.")


class ClockError(RuntimeError):
    pass


def place(grid: str) -> tuple[float, float]:
    """Latitude and longitude of the middle of a 4 or 6 character locator."""
    g = grid.strip().upper()
    if len(g) not in (4, 6) or not (g[:2].isalpha() and g[2:4].isdigit()) or max(g[:2]) > "R" \
            or not (len(g) == 4 or g[4:].isalpha() and max(g[4:]) <= "X"):
        raise ClockError(f"{grid!r} is not a 4 or 6 character locator")
    lon = (ord(g[0]) - 65) * 20 + int(g[2]) * 2 - 180
    lat = (ord(g[1]) - 65) * 10 + int(g[3]) - 90
    if len(g) == 4:
        return lat + 0.5, lon + 1.0
    return lat + (ord(g[5]) - 64.5) / 24, lon + (ord(g[4]) - 64.5) / 12


def travel_s(station: str | None, grid: str) -> float:
    """How long the signal was on its way, over the fewest hops off the F layer."""
    if not grid or station is None:
        return 0.0
    (a, b), (c, d) = (map(math.radians, p) for p in (place(grid), STATIONS[station]))
    arc = 2 * math.asin(math.sqrt(math.sin((a - c) / 2) ** 2
                                  + math.cos(a) * math.cos(c) * math.sin((b - d) / 2) ** 2))
    hops = max(1, math.ceil(arc * EARTH_KM / HOP_KM))
    half, top = arc / hops / 2, EARTH_KM + LAYER_KM
    leg = math.sqrt(EARTH_KM ** 2 + top ** 2 - 2 * EARTH_KM * top * math.cos(half))
    return 2 * hops * leg / C_KM_S


class SystemClock:
    def __init__(self, rtc: str | None = None) -> None:
        self.rtc = rtc

    def now(self) -> float:
        return time.time()

    def step(self, seconds: float) -> None:
        try:
            time.clock_settime(time.CLOCK_REALTIME, time.time() + seconds)
        except AttributeError:
            raise ClockError("this system has no way to set the clock from here") from None
        except PermissionError:
            raise ClockError("setting the clock needs root") from None

    def save(self) -> None:
        if self.rtc is None:
            return
        try:
            done = subprocess.run(["hwclock", "-w", "-u", "-f", self.rtc],
                                  capture_output=True, text=True)
            failed = done.stderr.strip() if done.returncode else None
        except OSError as exc:
            failed = str(exc)
        if failed is not None:
            raise ClockError(f"the clock is set, but {self.rtc} is not: {failed}")


class StampedLane(StreamLane):
    """The capture in order, and when the converter took it."""

    def __init__(self) -> None:
        super().__init__(CARD_RATE_HZ, depth=65536)
        self.stamps: deque[tuple[int, float]] = deque(maxlen=4000)

    def push(self, block) -> None:
        if not self.stamps or block.n0 - self.stamps[-1][0] >= CARD_RATE_HZ // 4:
            self.stamps.append((block.n0, block.adc_time))
        super().push(block)

    def heard_at(self, sample: float, start: int, end: int) -> float:
        """The monotonic time of `sample`, from the stamps between `start` and `end`."""
        n, t = np.array([s for s in self.stamps if start <= s[0] <= end]).T
        slope, at = np.polyfit(n - sample, t - t[0], 1)
        return float(t[0] + at)


def spell(fix: Fix) -> str:
    where = fix.station or "WWV or WWVH"
    return f"{where} {fix.latest[0]:%Y-%m-%d %H:%M:%S} UTC"


def listen(audio, *, delay_s: float = 0.0, grid: str = "", limit_s: float = 900.0,
           clock=None, write: bool = False, say=print) -> float:
    """Hear two readings that agree; return how far behind the clock was, in seconds."""
    clock = clock or SystemClock()
    lane = audio.subscribe(StampedLane())
    reader, base, expect = Reader(), 0, None
    audio.open()
    try:
        while (expect or 0) < limit_s * CARD_RATE_HZ:
            audio.alive()
            chunks = lane.poll()
            if not chunks:
                time.sleep(0.05)
                continue
            for at, samples in chunks:
                if at != expect or chunks[0].faults:
                    reader, base = Reader(), at
                expect = at + len(samples)
                for fix in reader.push(samples):
                    if not fix.confirmed:
                        say(f"heard {spell(fix)}; waiting for a second reading that agrees")
                        continue
                    heard = lane.heard_at(base + fix.sample, base + fix.start, base + fix.end)
                    late = travel_s(fix.station, grid) + delay_s

                    def behind():
                        return fix.utc.timestamp() + late + time.monotonic() - heard - clock.now()

                    return _finish(fix, behind, clock, write, say)
    finally:
        audio.close()
    raise ClockError(f"no two readings agreed in {limit_s / 60:.0f} minutes; "
                     "try another WWV frequency")


def _finish(fix, behind, clock, write, say) -> float:
    off = behind()
    side = "behind" if off > 0 else "ahead"
    say(f"{spell(fix)}, confirmed by two readings")
    say(f"the clock is {abs(off):.3f} s {side}" + ("" if fix.fine else ", to about 0.02 s"))
    if not write:
        return off
    if fix.utc.year < FIRST_YEAR:
        raise ClockError(f"the signal says {fix.utc.year}, so this is not live; nothing set")
    clock.step(off)
    if abs(behind()) > 0.1:
        raise ClockError("the clock did not take the new time")
    say(f"clock set: {dt.datetime.fromtimestamp(clock.now(), dt.timezone.utc):%Y-%m-%d %H:%M:%S} UTC")
    clock.save()
    if clock.rtc:
        say(f"battery clock {clock.rtc} set")
    return off


def replay(path, say=print) -> int:
    from hfhost.audio import WavReplaySource
    reader, count = Reader(), 0
    with WavReplaySource(path, realtime=False) as source:
        for _, pcm in source.frames():
            for fix in reader.push(np.frombuffer(pcm, "<i2") / 32768):
                count += 1
                say(f"{fix.latest[1] / CARD_RATE_HZ:9.3f} s  {spell(fix)}"
                    + ("  confirmed" if fix.confirmed else ""))
    return count


def run(args) -> int:
    from hfmodem.core import claim, config
    from hfmodem.core.audio import AudioError, StationAudio
    from hfmodem.core.devices import find_device
    if args.wav:
        if args.set:
            print("--wav is a recording, and a recording cannot set the clock.", file=sys.stderr)
            return 2
        return 0 if replay(args.wav) else 1
    path = args.file or os.environ.get(config.STATION_ENV)
    cfg = config.load(path) if path else None
    profile = cfg.resolved_profile if cfg else {}
    onboard = profile.get("cat") == "x6100_base"
    name = args.device or (cfg.audio.input if cfg else None)
    if not name:
        print("No audio input: give --device, or a station file that names one.", file=sys.stderr)
        return 2
    grid = args.grid or (cfg.station.grid if cfg else "")
    try:
        if grid:
            place(grid)
        device = find_device(name, "in", required=True)
        held = claim.acquire("tool", "clock", devices=claim.Devices(capture=device))
        try:
            print(TUNE)
            listen(StationAudio(input_device=device, output_device=None,
                                channels=args.channels or profile.get("audio_channels", 1)),
                   delay_s=args.delay_ms / 1e3, grid=grid, limit_s=args.minutes * 60,
                   clock=SystemClock(args.rtc or (X6100_RTC if onboard else None)), write=args.set)
        finally:
            claim.release(held)
        return 0
    except (ClockError, AudioError) as exc:
        print(exc, file=sys.stderr)
        return 1
