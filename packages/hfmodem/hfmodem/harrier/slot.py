# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The modes behind one face: a message to audio, and audio to who was heard.

Slots are counted from the Unix epoch, and the times come from the caller, so a
recording and a live receiver are read alike. OHFD keeps no slots: a transmission may begin
at any second, and `Heard.slot` is when it did.
"""
from __future__ import annotations

import multiprocessing
import queue
import re
import threading
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from hfmodem.core import childproc
from hfmodem.core.band import AMATEUR_HF_BANDS
from hfmodem.harrier import ft8, message, ohfd, ohfd_message, wspr, wspr_message
from hfmodem.harrier.calls import Calls

#: The bandwidth every signal-to-noise ratio here is against.
SNR_BANDWIDTH_HZ = 2500
#: What a keying is handed over ahead of its first sample.
READY_S = 0.4


@dataclass(frozen=True)
class Mode:
    name: str
    slot_s: float
    #: When a transmission begins and how long it lasts, within its slot.
    start_s: float
    duration_s: float
    bits: int
    #: What the audio frequency of a signal names.
    names_hz: str
    #: The usual dials, USB, in Hz: WSJT-X's for FT8, WSPRnet's for WSPR, and open-hf-2800's for OHFD.
    dials: tuple[int, ...]
    #: Where in the audio its transmissions usually go.
    usual_hz: tuple[float, float]
    #: How far a transmission reaches below and above the frequency that names it.
    spread_hz: tuple[float, float]
    #: Whether both ends must agree on the time.
    clocked: bool = True

    @property
    def period_s(self) -> float:
        """The time one transmission takes up."""
        return self.slot_s if self.clocked else float(np.ceil(self.duration_s))


FT8 = Mode("ft8", ft8.SLOT_S, ft8.START_S, ft8.DURATION_S, message.BITS, "lowest tone",
           (1840000, 3573000, 5357000, 7074000, 10136000, 14074000, 18100000, 21074000,
            24915000, 28074000), (700, 2300), (-6, 50))
WSPR = Mode("wspr", wspr.SLOT_S, wspr.START_S, wspr.DURATION_S, wspr_message.BITS,
            "middle of the four tones",
            (1836600, 3568600, 5287200, 5364700, 7038600, 10138700, 14095600, 18104600, 21094600,
             24924600, 28124600), (1420, 1580), (-4, 4))


def _ohfd(speed: ohfd.Speed) -> Mode:
    wide, df = 8 * speed.spacing_hz, speed.spacing_hz
    return Mode(f"ohfd{speed.seconds}", 1.0, 0.0, speed.duration_s, ohfd_message.BITS, "lowest tone",
                (1850000, 3585000, 5354000, 5346500, 5371500, 7044000, 10145000, 14085000, 18106200,
                 21085000, 24926000, 28105000),
                (ohfd.CENTRE_HZ - 80, ohfd.CENTRE_HZ + 80 - wide), (-df, wide), clocked=False)


#: The speed taken when none is asked for.
OHFD_SPEED = 60
OHFD = tuple(map(_ohfd, ohfd.SPEEDS.values()))
MODES = {m.name: m for m in (FT8, WSPR, *OHFD)}


@dataclass(frozen=True)
class Heard:
    """One message heard. `slot` is the Unix time its slot began."""
    mode: str
    slot: float
    message: str
    #: The packed message as a number, its first bit the most significant.
    bits: int
    call: str
    to: str
    grid: str
    snr_db: float
    offset_hz: float
    #: How late it began in its slot, for the modes that have slots.
    dt_s: float | None
    #: False for a WSPR message that only just fits: it has no check, and wants hearing twice.
    sure: bool = True
    drift_hz: float | None = None
    power_dbm: int | None = None
    dial_hz: float | None = None
    #: False when the clock that timed the slot looks wrong.
    timed: bool = True

    @property
    def frequency_hz(self) -> float | None:
        return None if self.dial_hz is None else self.dial_hz + self.offset_hz

    @property
    def band_m(self) -> int | None:
        return next((m for lo, hi, m in AMATEUR_HF_BANDS
                     if self.dial_hz is not None and lo * 1e6 <= self.frequency_hz <= hi * 1e6), None)

    @property
    def hashed(self) -> list[str | None]:
        """The callsigns that came as a hash: the one it was taken for, or None if unknown."""
        return [None if name == "..." else name for name in re.findall(r"<([^>]*)>", self.message)]


@dataclass(frozen=True)
class Transmission:
    """`audio` is at unit amplitude and begins `mode.start_s` into the slot."""
    mode: Mode
    bits: int
    tones: np.ndarray
    audio: np.ndarray


def pack(mode: Mode, text: str) -> int:
    if mode is WSPR:
        return wspr_message.pack(text)
    if mode in OHFD:
        return ohfd_message.pack(text)
    return int("".join(map(str, message.pack(text))), 2)


def render(mode: Mode, bits: int, hz: float, rate: int) -> Transmission:
    """The audio of a packed message, its frequency named as `mode.names_hz` says."""
    if not 0 <= bits < 1 << mode.bits:
        raise ValueError(f"a {mode.name.upper()} message is {mode.bits} bits")
    if mode is WSPR:
        tones = wspr.symbols(bits)
        return Transmission(mode, bits, tones, wspr.waveform(tones, hz, rate))
    if mode in OHFD:
        ohfd_message.check_send(bits)
        speed = ohfd.SPEEDS[int(mode.name[4:])]
        tones = ohfd.symbols(bits, speed.seconds)
        return Transmission(mode, bits, tones, speed.waveform(tones, hz, rate))
    tones = ft8.symbols(np.array([int(c) for c in f"{bits:0{mode.bits}b}"], dtype=np.uint8))
    return Transmission(mode, bits, tones, ft8.waveform(tones, hz, rate))


def decode(mode: Mode, audio: np.ndarray, rate: int, *, slot: float = 0.0, start: int = 0,
           calls: Calls | None = None, dial_hz: float | None = None,
           focus_hz: float | None = None) -> list[Heard]:
    """Who was heard in the slot that begins at sample `start` of `audio`, at Unix time `slot`.

    Pass the same `calls` from slot to slot: it puts names to hashed callsigns. For OHFD,
    `audio` is a recording of any length, and all three speeds are read.
    """
    if mode in OHFD:
        listener = Anytime(rate, dial_hz=dial_hz)
        heard = listener.push(audio[start:], slot + (len(audio) - start) / rate) + listener.flush()
        return sorted(heard, key=lambda h: h.slot)
    if mode is WSPR:
        return [Heard("wspr", slot, d.message.text, d.bits, d.message.call, "", d.message.grid,
                      d.snr_db, d.hz, d.dt_s, d.sure, d.drift_hz, d.message.power_dbm, dial_hz)
                for d in wspr.decode(audio, rate, start=start, calls=calls)]
    band = {} if focus_hz is None else dict(low_hz=focus_hz - 5, high_hz=focus_hz + 6)
    return [Heard("ft8", slot, d.message.text, int("".join(map(str, d.bits)), 2), d.message.call,
                  d.message.to, d.message.grid, d.snr_db, d.hz, d.dt_s, dial_hz=dial_hz)
            for d in ft8.decode(audio, rate, start=start, calls=calls, **band)]


class Listener:
    """Decodes each slot of a stream as it ends.

    Each block comes with the station clock's time at its last sample, so audio lost on the
    way in moves one slot and not those after it.
    """
    #: Kept from before a slot, for transmissions that begin early.
    _LEAD_S = 4.0
    #: Waited after a slot's last symbol is due, for those that begin late.
    LATE_S = 4.5

    #: Where else to look for the slots when nothing is heard in their places, in seconds
    #: before each, and after how many empty ones.
    _ELSEWHERE_S = {"ft8": (3, 6, 9, 12), "wspr": (8, 16, 104, 112)}
    _EMPTY = 2
    #: This many stations this far off together say the clock is wrong.
    _TOGETHER, _OFF_S = 5, 0.8

    def __init__(self, mode: Mode, rate: int, *, dial_hz: float | None = None, late_s: float = LATE_S):
        self.mode, self.rate, self.dial_hz = mode, rate, dial_hz
        self.calls = Calls()
        self.due_s = min(mode.slot_s, mode.start_s + mode.duration_s + late_s)
        self._keep = round((mode.slot_s + max(self._ELSEWHERE_S[mode.name]) + self._LEAD_S) * rate)
        #: How late signals begin by the clock given, once that looks wrong.
        self.clock_off_s: float | None = None
        self._empty = 0
        self._blocks = deque()
        self._samples = 0
        self._now = 0.0
        self._last: int | None = None

    def push(self, samples: np.ndarray, now: float) -> list[Heard]:
        heard: list[Heard] = []
        for at in range(0, len(samples), self.rate):
            block = samples[at:at + self.rate]
            self._now = now - (len(samples) - at - len(block)) / self.rate
            if self._last is None:
                self._last = self._ended(self._now - len(block) / self.rate)
            self._blocks.append(np.array(block, dtype=np.float32))
            self._samples += len(block)
            while self._samples - len(self._blocks[0]) >= self._keep:
                self._samples -= len(self._blocks.popleft())
            slot = self._ended(self._now)
            if slot < self._last - 1:       # the clock was set back
                self._last = slot
            if slot > self._last:
                heard += self._decode(slot)
        return heard

    def flush(self) -> list[Heard]:
        """What the slot in progress has given so far."""
        return [] if self._last is None else self._decode(self._last + 1)

    def _ended(self, now: float) -> int:
        """The last slot that was over at `now`; a millisecond is not worth a slot's wait."""
        return int(np.floor((now - self.due_s + 1e-3) / self.mode.slot_s))

    def _decode(self, slot: int) -> list[Heard]:
        self._last = slot
        begun = slot * self.mode.slot_s
        size = min(self._samples, self._keep)
        start = size - round((self._now - begun) * self.rate)
        if size - max(start, 0) < 0.6 * self.mode.duration_s * self.rate:
            return []
        lead = min(start, round(self._LEAD_S * self.rate))
        return self._read(begun, start, lead)

    def _read(self, begun, start, lead, *, focus_hz=None, check_clock=True):
        audio = np.concatenate(self._blocks)[-self._keep:]
        heard = decode(self.mode, audio[start - lead:] if lead > 0 else audio, self.rate,
                       slot=begun, start=lead, calls=self.calls, dial_hz=self.dial_hz, focus_hz=focus_hz)
        if not check_clock:
            return heard
        self._empty = 0 if heard else self._empty + 1
        if len(heard) >= self._TOGETHER:
            off = float(np.median([h.dt_s for h in heard]))
            self.clock_off_s = off if abs(off) > self._OFF_S else None
        elif self._empty == self._EMPTY:
            self._empty = 0
            self.clock_off_s = self._elsewhere(audio, start)
        return heard if self.clock_off_s is None else [replace(h, timed=False) for h in heard]

    def _elsewhere(self, audio, start: int) -> float | None:
        """How late the signals begin that lie outside their slots, if there are any."""
        for before in self._ELSEWHERE_S[self.mode.name]:
            at = start - before * self.rate
            if at < 0:
                continue
            until = at + round(self.mode.slot_s * self.rate)
            off = [h.dt_s - before for h in decode(self.mode, audio[at:until], self.rate) if h.sure]
            if off:
                half = self.mode.slot_s / 2
                return (float(np.median(off)) + half) % self.mode.slot_s - half
        return None


class Anytime:
    """The listener for OHFD, whose transmissions begin when they like."""
    clock_off_s = None

    def __init__(self, rate: int, *, dial_hz: float | None = None, centre_hz: float = ohfd.CENTRE_HZ,
                 mode: Mode = OHFD[0]):
        self.rate, self.dial_hz = rate, dial_hz
        self.calls = Calls()
        #: When a transmission in `mode` can have been answered by one as long.
        self.due_s = 2 * mode.duration_s + ohfd.LOOK_S
        self._receiver = ohfd.Receiver(rate, centre_hz=centre_hz)
        self._samples, self._now = 0, 0.0

    def push(self, samples: np.ndarray, now: float) -> list[Heard]:
        self._samples += len(samples)
        self._now = now
        return self._heard(self._receiver.push(samples))

    def flush(self) -> list[Heard]:
        return self._heard(self._receiver.flush())

    def _heard(self, decodes: list[ohfd.Decode]) -> list[Heard]:
        return [Heard(f"ohfd{d.seconds}", self._now - (self._samples - d.begun) / self.rate, d.message.text,
                      d.info, d.message.call, d.message.to, d.message.grid, d.snr_db, d.hz, None, drift_hz=d.drift_hz,
                      power_dbm=d.message.power_dbm, dial_hz=self.dial_hz) for d in decodes]


def clock_remark(off_s: float) -> str:
    return (f"signals begin {abs(off_s):.1f} s {'late' if off_s > 0 else 'early'}: "
            f"the clock that times the slots looks {'fast' if off_s > 0 else 'slow'}")


def _serve(pipe, read):
    try:
        while (job := pipe.recv()) is not None:
            read(*job, pipe.send)
            pipe.send(None)
    except (EOFError, OSError):
        pass
    finally:
        pipe.close()


def _worker(pipes, readers):
    childproc.lower_priority(10)
    childproc.end_with_owner()
    # A late partner can become readable while the band is still being searched.
    threads = [threading.Thread(target=_serve, args=pair, daemon=True) for pair in zip(pipes, readers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


class Decoder:
    """One process per receiver. Each search has its own pipe and bounded input.
    Only the couriers wait for the child, even if it stops mid-transfer.
    Hand-stepped recordings run the same searches on the recording's clock."""

    def __init__(self, say, *readers, depth=512):
        self.depth = depth
        self.say, self.readers = say, readers
        self._jobs = []
        self._results = queue.SimpleQueue()
        self._closing = threading.Event()
        self.process = None
        self.failed = False
        self.pending = 0

    def __enter__(self):
        try:
            self.start()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        ctx = multiprocessing.get_context("spawn")
        parents, children = zip(*(ctx.Pipe() for _ in self.readers))
        self.process = ctx.Process(target=_worker, args=(children, self.readers), daemon=True)
        try:
            childproc.start_single_threaded(self.process)
        finally:
            for child in children:
                child.close()
        for pipe in parents:
            jobs = queue.Queue(maxsize=self.depth)
            thread = threading.Thread(target=self._exchange, args=(jobs, pipe), daemon=True)
            thread.start()
            self._jobs.append((jobs, thread))

    def _exchange(self, jobs, pipe):
        try:
            with pipe:
                while not self._closing.is_set():
                    job = jobs.get()
                    pipe.send(job)
                    if job is None:
                        return
                    while (item := pipe.recv()) is not None:
                        self._results.put(item)
                    self._results.put(None)
        except (EOFError, OSError):
            if not self._closing.is_set():
                self._results.put("decoder stopped")

    def put(self, lane, *job):
        if self.failed:
            return
        if self.process is None:
            self.readers[lane](*job, self._results.put)
            return
        try:
            self._jobs[lane][0].put_nowait(job)
            self.pending += 1
        except queue.Full:
            self._fail("decoder fell behind")

    def _fail(self, why):
        if not self.failed:
            self.failed = True
            self.say(f"{why}, reception stopped")

    def poll(self):
        if self.process is not None and not self.process.is_alive():
            self._fail("decoder stopped")
        while True:
            try:
                item = self._results.get_nowait()
            except queue.Empty:
                return
            if item is None:
                self.pending -= 1
            elif isinstance(item, str):
                self._fail(item)
            else:
                yield item

    def close(self):
        self._closing.set()
        for jobs, _ in self._jobs:
            try:
                jobs.put_nowait(None)
            except queue.Full:
                pass
        if self.process is not None and self.process.pid is not None:
            self.process.join(.1)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(.2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            for _, thread in self._jobs:
                thread.join()
