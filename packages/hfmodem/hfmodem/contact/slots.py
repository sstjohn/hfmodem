# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Receive-only watch over every slot of the channel plan the receiver's passband holds.

Each slot inside the passband is mixed to 1500 Hz once, and that audio is read for
every mode the plan's slots carry. VARA is read here: the CQ and beacon detector, the
connect-request scanner, the BW500 frame reader, and keyed idle replies against known
endpoints; `slot_readers` reads ARDOP and PACTOR-1. An energy check against the gaps
between slots catches what none of them decode. The slot the radio is tuned to is
watched however wide it is. Nothing here keys.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import multiprocessing
import queue
import re
import threading
import time

import numpy as np
from scipy.signal import firwin, hilbert, lfilter, remez

from ..core.childproc import end_with_owner, lower_priority as _lower_priority, start_single_threaded as _start_single_threaded
from ..kestrel.arq import phy
from ..kestrel.monitor import HandshakeScanner
from ..kestrel.rx import beacon as B, broadcast as UI
from ..kestrel.broadcast import Broadcast
from ..kestrel.ui import UIFrame
from ..kestrel.rx.bw500_locator import Receiver
from ..kestrel.rx.cq_stream import CQDetector
from ..kestrel.vara import cipher as CIPHER, compression, vara_frames as VF
from ..monitor.cw import CwReader
from . import games
from .passive import HighSpeed, IdleReplies
from .slot_readers import READERS
from .vchat import BEACON_TEXT, DEFAULT_CODEC, RESUMED, SHED, SLOT_WAIT_S, label

FS = 48000
CENTRE_HZ = 1500
HALF_HZ = 250
BLOCK = FS // 2
#: The passband is measured, as the median noise spectrum of the receive audio: for
#: MEASURE_S once the session starts and after every retune, then every REMEASURE_S.
#: A channel counts when its whole 500 Hz band sits inside the EDGE_DB points.
MEASURE_S = 30
REMEASURE_S = 300
EDGE_DB = 8
LEVELS_DB = (3, 6, EDGE_DB, 10)
#: A strong signal reads as a narrow filter. Past a filter's edge the audio falls away by
#: FILTERED_DB, or to the receiver's own floor, measured FLOOR_HZ up; past a signal's, the
#: band noise lies level and FLOOR_DB or more over that floor. FAR_HZ of it is looked at, the farthest from the signal, CLEAR_HZ short of the
#: old filter's own slope.
LEVEL_DB = 3
FILTERED_DB = 45
FLOOR_DB = 20
FLOOR_HZ = 5000
CLEAR_HZ = 300
FAR_HZ = 200
BIN_HZ = 10
SPAN_HZ = 6000
#: Reported again when an edge moves this far or the channels change.
MOVED_HZ = 50
#: The receive audio falls off a cliff below 100 Hz whatever the filter: -6 dB at
#: 94 Hz and -10 dB at 82 at both IF shifts measured on 10-23.
CUTOFF_HZ = 100
#: Until the session has measured its own: the FTDX10 at WIDTH 4000 and IF SHIFT +500,
#: -6 dB at 94 and 3023 Hz (core.rigs records the measurement).
PASSBAND_HZ = (CUTOFF_HZ, 3023)
#: TX BPF SEL 1, as the arm's menu readout reads it.
TX_BPF_HZ = (100, 2900)
#: How long a VARA link reads busy after the last thing read from it. A
#: station polls an idle link about every 12 s, so a link whose two sides are both
#: heard is never silent for 30 s; but often one side is all the footprint holds. On
#: the 10-24 tape slot 1 carried AI7EQ's side of a chat with KD5LEE, and went 183 s between decoded frames
#: while KD5LEE, unheard, sent.
LINK_HOLD_S = 240
#: ...and once a close is heard (<DISC>, a CW ident), only this.
CLOSED_HOLD_S = 30
#: A link with no frame read for this long is idle, polling, or the side we cannot hear;
#: AI7EQ's chat on the 10-24 tape went up to 80 s between decoded frames.
IDLE_S = 60
#: A CQ naming a slot names the called station of a link that starts there this soon.
CQ_WAIT_S = SLOT_WAIT_S + 30
IDENT_STEP = 8
#: A station's ID frames nearer than this list it once.
ID_REPEAT_S = 60
#: Energy: a 0.5 s block counts when the channel stands this far over its own floor,
#: the floor a low percentile of its last ten minutes against the inter-channel gaps.
SIGNAL_DB = 3.0
FLOOR_BLOCKS = 1200
FLOOR_PERCENTILE = 10
#: ...and the channel shows a signal while a third of its last 20 s counted, once that
#: has held STABLE_S, and for SIGNAL_HOLD_S after that last held. The slot 11 session
#: on the 10-23 tape decoded no frame. Energy never holds a link: the calling
#: frequency's beacons would keep one busy for good.
WINDOW_BLOCKS = 40
#: The decoders sleep while a slot holds band noise alone: its power against the gaps,
#: over the last second and over the last two, stays within WAKE_DB and LEAN_DB of the
#: floor. LEAN_DB is a signal 7 dB under the noise in its own 500 Hz. They start
#: LEAD_BLOCKS back, and read on for AWAKE_S, longer than the longest frame and the
#: ARDOP window that holds it.
WAKE_DB, LEAN_DB, BLIND_DB = 1.8, 1., 3.
LEAD_BLOCKS = 6
AWAKE_S = 10
SIGNAL_SHARE = 1 / 3
STABLE_S = 5
SIGNAL_HOLD_S = 60
CALL = re.compile(r'(?<![A-Z0-9/])(?=[A-Z0-9]{4})(?:[A-Z]{1,2}|[0-9][A-Z]|[A-Z][0-9])[0-9][A-Z]{1,4}'
                  r'(?:-[0-9]{1,2})?(?![A-Z0-9])')
TAG = re.compile(r'<([A-Z]{1,6})(?::[^<>]*)?>')
# Only a standalone opening report identifies its declared sender. A callsign
# mentioned in chat, a directory, quoted text or a message body is not an endpoint.
SIGNED = re.compile(r'(?:[0-9]+ )?de ([A-Z0-9/-]+) <R[+-][0-9]{2}>'
                    r'(?: <S:[A-Z]+>)?')
TEXT_KEEP = 160
#: Data frames kept of a link in case a game turns up in it.
FRAMES_KEEP = 4000
GAP_FILL_S = 1
#: The live watch reads at most this share of real time before it stops reading a
#: channel, rather than fall behind and lose every channel's audio; it reads one again
#: once the load with it would stay under the lower share. The load is averaged over
#: LOAD_S of audio, and changed at most once per BALANCE_S. It starts with the modem's
#: own channel and takes the others GROW_S apart.
SHED_LOAD, RESUME_LOAD = .8, .72
LOAD_S = 30
BALANCE_S = 30
GROW_S = 2


@dataclass(frozen=True)
class Plan:
    """What the watch needs of a channel plan: the slots around `calling`, how wide one
    is, and the modes read in each."""
    calling: int
    slots: tuple = ()
    width_hz: int = 2 * HALF_HZ
    modes: tuple = ('vara', 'ardop')

    @classmethod
    def of(cls, plan):
        """`plan` is a Plan, a `chat_channels.Channel`, or a calling frequency with VARA chat's slots."""
        if isinstance(plan, cls):
            return plan
        if hasattr(plan, 'slot_dials'):
            return cls(plan.calling_hz or plan.dial_hz, plan.slot_dials, plan.slot_width_hz, plan.slot_modes)
        return cls(plan, tuple((slot, plan + DEFAULT_CODEC.offset_hz(slot)) for slot in DEFAULT_CODEC.slots))

    @property
    def dials(self):
        return (None, self.calling), *self.slots


def channels(dial, plan, *, offset=0, passband=PASSBAND_HZ):
    """`[(slot, audio Hz)]` for the calling frequency (slot None) and each slot whose
    whole width the passband holds, heard with the rig `offset` Hz off `dial`."""
    plan = Plan.of(plan)
    grid, half = list(plan.dials), plan.width_hz / 2
    if all(hz != dial for _, hz in grid):
        grid.append((f'hz:{dial}', dial))
    held = [(slot, CENTRE_HZ + hz - dial - offset) for slot, hz in grid]
    return sorted(((slot, audio) for slot, audio in held
                   if passband[0] <= audio - half and audio + half <= passband[1]),
                  key=lambda item: item[1])


def wide_offset(passband=PASSBAND_HZ, tx=TX_BPF_HZ, plan=0):
    """The dial offset, in 50 Hz steps, that holds the most channels inside `passband`
    from the calling frequency while our own, sent and heard at 1500 - offset, stays
    inside the TX bandpass `tx`; of those, the one with the most room at the passband's
    edges, then the nearest the channel."""
    plan = Plan.of(plan)
    half = plan.width_hz / 2

    def held(offset):
        return channels(plan.calling, plan, offset=offset, passband=passband)

    def score(offset):
        audio = [hz for _, hz in held(offset)]
        room = min(min(hz - half - passband[0], passband[1] - hz - half) for hz in audio)
        return len(audio), room, -abs(offset)

    ours = [offset for offset in range(-1500, 1501, 50)
            if tx[0] <= CENTRE_HZ - offset - half and CENTRE_HZ - offset + half <= tx[1]
            and (None, CENTRE_HZ - offset) in held(offset)]
    return max(ours, key=score, default=0)


@dataclass(frozen=True)
class Passband:
    """The receive audio's edges, `{dB down: (low Hz, high Hz)}`."""
    edges: dict

    @property
    def usable(self):
        lo, hi = self.edges[EDGE_DB]
        return max(lo, CUTOFF_HZ), hi

    def moved(self, other):
        return other is None or any(abs(a - b) > MOVED_HZ for level in LEVELS_DB
                                    for a, b in zip(self.edges[level], other.edges[level]))

    def __str__(self):
        return ', '.join(f'-{level} dB {lo:.0f}-{hi:.0f}' for level, (lo, hi) in self.edges.items()
                         if level != EDGE_DB) + ' Hz'


def _levels(spectra):
    """Each BIN_HZ's frequency and its median power over BLOCK-sample spectra, in dB over
    the median of the bins within 10 dB of the top."""
    per = BIN_HZ * BLOCK // FS
    n = SPAN_HZ // BIN_HZ
    binned = np.asarray(spectra)[:, :n * per].reshape(len(spectra), n, per).mean(axis=2)
    curve = np.maximum(np.median(binned, axis=0), 1e-30)
    top = np.percentile(curve, 95)
    f = (np.arange(n) * per + (per - 1) / 2) * FS / BLOCK
    return f, 10 * np.log10(curve / np.median(curve[curve >= top / 10]))


def measure(spectra):
    """The Passband of spectra of receiver noise. The noise is not flat across the
    passband, and its 95th percentile alone put the -3 dB points of 30 s windows of the
    10-23 tape anywhere from 1042 to 1943 Hz."""
    f, db = _levels(spectra)
    return Passband({level: _edges(f, db, -level) for level in LEVELS_DB})


def beside_signal(spectra, passband, before):
    """Whether `passband` is narrower than the one `before` because of a signal, with
    level band noise beside it."""
    f, db = _levels(spectra)
    floor = np.median(db[f >= FLOOR_HZ])
    low, high = before[0] + CLEAR_HZ / 2, before[1] - CLEAR_HZ
    for a, b in ((low, min(passband[0] - MOVED_HZ, low + FAR_HZ)), (max(passband[1] + MOVED_HZ, high - FAR_HZ), high)):
        past = db[(f >= a) & (f <= b)]
        if len(past) >= MOVED_HZ // BIN_HZ:
            middle, least = np.percentile(past, (50, 20))
            if middle > max(floor + FLOOR_DB, -FILTERED_DB) and middle - least < LEVEL_DB:
                return True
    return False


def _edges(f, db, level):
    """Where the longest run at or above `level` crosses it, interpolated between bins."""
    above = np.concatenate(([False], db >= level, [False]))
    starts, ends = np.flatnonzero(above[1:] & ~above[:-1]), np.flatnonzero(above[:-1] & ~above[1:]) - 1
    i, j = max(zip(starts, ends), key=lambda run: run[1] - run[0])

    def cross(a, b):
        return f[a] + (level - db[a]) / (db[b] - db[a]) * (f[b] - f[a])
    return (cross(i - 1, i) if i else f[i]), (cross(j + 1, j) if j + 1 < len(f) else f[j])


@dataclass(frozen=True)
class Measured:
    """What the monitor says when the passband it measures changes: the edges, the
    channels it now watches, and the offset `wide_offset` would pick from them."""
    passband: Passband
    slots: tuple
    offset: int
    wide: int

    def line(self):
        said = f'passband {self.passband}; watching {", ".join(label(slot) for slot in self.slots)}'
        if self.offset and self.wide != self.offset:
            side = 'below' if self.wide < 0 else 'above'
            said += f' (--monitor-wide would sit the dial {abs(self.wide)} Hz {side} the channel)'
        return said


def _named(result):
    """A handshake burst that regenerated a callsign, read on the BW500 lattice, or
    locked its whole preamble. Six of eight preamble tones with no payload came up
    twice on slot 11 over 1540 s of the 10-23 tape and are not taken."""
    pre = re.search(r'(\d+)/(\d+) preamble', result.quality)
    return bool(result.gateway or 'BW500' in result.info or (pre and pre[1] == pre[2]))


@dataclass(frozen=True)
class Activity:
    """One channel as last judged: `busy` is a link in `mode`, held LINK_HOLD_S after the
    last thing read from it; `signal` is energy or a CQ or beacon. `caller` and
    `called` name the link's stations where something said which is which, the caller
    with a `?` while only its frames' trailer names it; `one_side` is whether all that
    was heard keying came from one of them. Times are seconds of monitored audio, `at`
    the judging's."""
    slot: int | str | None
    audio_hz: int
    state: str = 'quiet'
    heard: float | None = None
    calls: tuple = ()
    level: int | None = None
    tags: tuple = ()
    home: bool = False
    caller: str = ''
    called: str = ''
    stage: str = ''
    since: float | None = None
    at: float = 0.
    sn: float | None = None
    one_side: bool = False
    mode: str = ''
    #: The waveform its data came in, for a mode without VARA's levels.
    form: str = ''
    #: Whether it is read, or waits until the computer has room.
    read: bool = True

    @property
    def name(self):
        return label(self.slot)

    def who(self):
        """`KD5LEE? ↔ AI7EQ`, `NC3Z ↔ DL4VCW`, `AI7EQ ↔ ?`."""
        others = [c for c in self.calls if c not in (self.caller.rstrip('?'), self.called)]
        if self.caller or self.called:
            return ', '.join([f'{self.caller or "?"} ↔ {self.called or "?"}', *others])
        if len(others) == 1:
            return f'{others[0]} ↔ ?'
        return ' ↔ '.join(others) if len(others) == 2 else ', '.join(others)


def _station(call):
    """A full callsign, SSID 0 written bare: W9SSJ and W9SSJ-1 are two stations."""
    return re.sub(r'-0+$', '', call.upper())


def payload_text(payload, *, text_encoded=False):
    """Classify already CRC-validated bytes, without assuming Latin-1 is chat."""
    original = payload
    error = None
    if text_encoded:
        decoded = compression.decode_text(payload)
        payload, error = decoded.data, decoded.error
    if error is None:
        try:
            text = payload.decode('utf-8')
        except UnicodeDecodeError:
            pass
        else:
            if text and all(c.isprintable() or c in '\r\n\t' for c in text):
                return text, None
    preview_bytes = original[:32]
    try:
        preview = repr(preview_bytes.decode('utf-8'))
    except UnicodeDecodeError:
        preview = repr(preview_bytes)[1:]  # Byte escapes, without pretending Latin-1 is text.
    detail = (f'{len(original)} bytes, not plain text: ' + preview
              + ('…' if len(original) > 32 else '') + '; hex ' + preview_bytes.hex()
              + ('…' if len(original) > 32 else ''))
    return None, detail


@dataclass(frozen=True)
class Said:
    """One line of a channel's QSO: a `stage` (connect request, link up, idle or
    polling, QSY, closing, CW ident, quiet), a `text` line its frames carried, or a
    new `level`. `station` sent it, where the text is signed."""
    slot: int | str | None
    at: float
    kind: str
    text: str
    station: str = ''
    duration_s: float | None = None
    identity: str = ''
    mode: str = ''


@dataclass
class HeardFrame:
    """One data frame of another stations' link, as it came."""
    at: float
    body: bytes
    level: int | None      # VARA's alone
    sn: float | None
    text: str = ''
    station: str = ''
    repeat: bool = False


@dataclass(frozen=True)
class GameHeard:
    """Frames of a contact in which two stations play a game: with the first game message everything
    kept since the link began, then each frame as it comes."""
    slot: int | str | None
    at: float
    caller: str
    called: str
    frames: tuple
    first: bool


@dataclass
class _Evidence:
    since: float | None = None
    mode: str = ''
    form: str = ''
    active: float = -1e9
    frame: float = -1e9
    closed: bool = False
    signal: float = -1e9
    signal_since: float = -1e9
    heard: float | None = None
    caller: str = ''
    called: str = ''
    keyed: str = ''
    calls: list = field(default_factory=list)
    sent: set = field(default_factory=set)
    level: int | None = None
    sn: float | None = None
    tags: list = field(default_factory=list)
    text: str = ''
    stage: str = ''
    last_chunk: tuple | None = None
    cipher_mode: int = 0
    cipher: object = None
    cipher_for: tuple = (0, '', '', 0)
    cipher_warned: tuple = ()
    #: The called station as a decoded connect-request or CQ named it.
    called_heard: str = ''
    frames: deque = field(default_factory=lambda: deque(maxlen=FRAMES_KEEP))
    #: Whether a game message has been read on this link.
    game: bool = False


class Front:
    """The receive audio's spectrum, taken once per block for every slot: of the block and
    the one before it, a bin to the hertz."""

    def __init__(self):
        self.last = np.zeros(BLOCK)
        self.n = -1

    def __call__(self, x):
        self.n += 1
        spectrum = np.fft.rfft(np.concatenate((self.last, x)))[:SPAN_HZ]
        self.last = x
        return self.n, spectrum

    @staticmethod
    def power(spectrum):
        """Each bin's power through a Hann window over the spectrum's second."""
        hann = spectrum.copy()
        hann[1:-1] -= (spectrum[:-2] + spectrum[2:]) / 2
        return hann.real ** 2 + hann.imag ** 2


class Mixer:
    """One channel, band-limited to +-375 Hz and moved to 1500 Hz real audio, from the
    Front's spectra. Half of each is the block before, so the filter's ends wrap there."""
    TAPS = 801
    REACH_HZ = 600
    RESPONSE = np.roll(np.fft.fft(firwin(TAPS, 375, fs=FS), 2 * BLOCK), REACH_HZ)[:2 * REACH_HZ + 1]

    def __init__(self, audio_hz):
        low = max(audio_hz - self.REACH_HZ, 1)
        self.taken = slice(low, audio_hz + self.REACH_HZ + 1)
        self.response = self.RESPONSE[low - audio_hz + self.REACH_HZ:]
        self.moved = low + CENTRE_HZ - audio_hz

    def __call__(self, n, spectrum):
        moved = np.zeros(BLOCK + 1, complex)
        band = spectrum[self.taken]
        moved[self.moved:self.moved + len(band)] = band * self.response[:len(band)]
        y = np.fft.irfft(moved)[BLOCK:]
        # The carrier that moves the slot goes on from the block before.
        return -y if (self.moved - self.taken.start) * n % 2 else y


class _Channel:
    def __init__(self, slot, audio_hz, calls, home, modes=('vara',)):
        self.slot, self.audio_hz, self.home = slot, audio_hz, home
        #: The next block to read, and when the slot last held more than band noise.
        self.next = 0
        self.awake = -1e9
        self.mixer = Mixer(audio_hz)
        self.vara = 'vara' in modes
        self.readers = [READERS[mode]() for mode in modes if mode in READERS]
        self.ids = {}
        self.cq = CQDetector(FS)
        self.ui_group = None
        self.ui_seen = None
        self.frames = Receiver(observe_pairs=True)
        self.high = HighSpeed()
        # The scanner reads its tones off the spectra the idle reader's front has
        # just taken of the same audio, so `_read` feeds the idle reader first.
        self.idles = IdleReplies()
        self.requests = HandshakeScanner(calls, frontend=self.idles.control)
        # A station keys its closing ident on a mark at the channel's centre;
        # the space, 750 Hz below, is outside the mix and leaves the mark on-off keyed.
        # The mix holds nothing above 1900 Hz, so it is read at an eighth of the rate.
        self.ident = CwReader(FS // IDENT_STEP, CENTRE_HZ)
        self.ratios = deque(maxlen=FLOOR_BLOCKS)
        self.short, self.long = deque(maxlen=FLOOR_BLOCKS), deque(maxlen=FLOOR_BLOCKS)
        self.hot = deque(maxlen=WINDOW_BLOCKS)
        self.excess = deque(maxlen=WINDOW_BLOCKS // 2)


class SlotMonitor:
    """Feed it the receive audio as heard at `dial` (the dial the modem works; the rig
    sits `offset` Hz off it). `feed` returns `('state', slot, Activity)` when a
    channel's state or its named stations change, `('qso', slot, Said)` for each line
    of a channel's QSO, and `('cq' | 'beacon' | 'broadcast', slot, result)` for each VARA
    frame, or `('heard', slot, Found)` for another mode's; the session leaves out what a
    mode's own host reports of the channel it is on.
    `('passband', None, Measured)` says what a measurement of the passband changed;
    `passband` is the one watched until the first."""

    def __init__(self, dial, plan, *, offset=0, mycall='', passband=PASSBAND_HZ):
        self.plan, self.offset, self.passband = Plan.of(plan), offset, passband
        self._initial_passband = passband
        self.mycall = mycall.upper()
        self.calls = [mycall.upper()] if mycall else []
        self.samples = 0
        self._reported = None
        self._evidence: dict = {}
        self._judged: dict = {}
        self._cqs: dict = {}
        self.retune(dial)

    @property
    def now(self):
        return self.samples / FS

    def retune(self, dial, plan=None):
        """Another `plan` is another band: what was read of the last one is dropped, and
        the passband measured there is reported again once it is measured here."""
        if plan is not None and Plan.of(plan) != self.plan:
            self.plan, self._reported = Plan.of(plan), None
            self.passband = self._initial_passband
            self.calls = [self.mycall] if self.mycall else []
            self._evidence, self._judged, self._cqs = {}, {}, {}
        self.dial = dial
        self._high_cursor = 0
        self._high_credit = .2
        self._channels, self._shed, self._held = [], set(), set()
        self._front, self._lead = Front(), deque(maxlen=LEAD_BLOCKS)
        self._gaps, self._gap_levels = [], deque(maxlen=FLOOR_BLOCKS)
        self._powers = deque(maxlen=3)
        self._place()
        self._pending = np.empty(0)
        self._spectra, self._measure_from = [], self.now

    def _place(self):
        """Watch the channels the passband holds, keeping the readers of those it held. Our
        own is watched whether it is held or not."""
        kept = {(ch.slot, ch.audio_hz): ch for ch in self._channels}
        ours = (next((slot for slot, hz in self.plan.dials if hz == self.dial), f'hz:{self.dial}'),
                CENTRE_HZ - self.offset)
        held = channels(self.dial, self.plan, offset=self.offset, passband=self.passband)
        self._channels = [kept.get(at) or _Channel(*at, self.calls, at == ours, self.plan.modes)
                          for at in sorted({*held, ours}, key=lambda at: at[1])]
        before, self._gaps = self._gaps, self._between()
        if self._gaps != before:
            for past in (self._gap_levels, *(past for ch in self._channels for past in (ch.short, ch.long))):
                past.clear()    # measured against other gaps
        return set(kept) != {(ch.slot, ch.audio_hz) for ch in self._channels}

    def _between(self):
        """The audio between the slots, 50 Hz clear of each; where wide slots leave none,
        all the passband holds clear of a narrow signal on our own."""
        lo, hi = self.passband
        clear = self.plan.width_hz / 2 + 50
        centres = sorted(CENTRE_HZ + hz - self.dial - self.offset for _, hz in self.plan.dials)
        if len(centres) > 1:
            step = min(b - a for a, b in zip(centres, centres[1:]))
            spaces = [(a + clear, b - clear) for a, b in zip(
                [centres[0] - step, *centres], [*centres, centres[-1] + step])]
            spaces.append((centres[-1] + step + clear, centres[-1] + 2 * step - clear))
            if gaps := [(a, b) for a, b in spaces if a < b and lo + 50 <= a and b <= hi - 50]:
                return gaps
        ours = CENTRE_HZ - self.offset
        return [(a, b) for a, b in ((lo + 50, ours - HALF_HZ - 50), (ours + HALF_HZ + 50, hi - 50)) if a < b]

    def _measure(self, spectrum):
        # Keyed, the watch is fed silence, which says nothing about the receiver.
        if self.now < self._measure_from or not spectrum.any():
            return []
        self._spectra.append(spectrum[:SPAN_HZ * BLOCK // FS])
        if len(self._spectra) < MEASURE_S * FS // BLOCK:
            return []
        spectra, self._spectra, measured = self._spectra, [], measure(self._spectra)
        if beside_signal(spectra, measured.usable, self.passband):
            return []
        self._measure_from = self.now + REMEASURE_S
        self.passband = measured.usable
        if not (self._place() or measured.moved(self._reported)):
            return []
        self._reported = measured
        return [('passband', None, Measured(measured, tuple(ch.slot for ch in self._channels),
                                            self.offset, wide_offset(measured.usable, plan=self.plan)))]

    def table(self):
        return [self._judge(ch) for ch in self._channels]

    def heard(self, call, slot=None):
        """A station heard anywhere; a CQ's `slot` is where it waits for an answer."""
        call = call.upper()
        if call and call not in self.calls:
            self.calls.append(call)
            for ch in self._channels:
                ch.requests.calls.append(call)
        if call and slot is not None:
            self._cqs[slot] = (call, self.now)

    def feed(self, samples):
        x = np.concatenate((self._pending, np.asarray(samples, float).reshape(-1)))
        out = []
        while len(x) >= BLOCK:
            out += self._block(x[:BLOCK])
            x = x[BLOCK:]
        self._pending = x
        return out

    def gap(self, n, *, rested=False):
        """`n` samples of audio the watch never got, or `rested` through a contact. A dropout up to GAP_FILL_S is read
        as silence, so a frame it falls outside the symbols of still decodes; a longer
        one is passed over, as filling it would only put the watch further behind."""
        for ch in self._channels:
            ch.ui_group = None
            for reader in ch.readers:
                reader.skip(n)
        for ev in self._evidence.values():
            ev.text, ev.last_chunk = '', None
        said = ('watch rested {:.2f} seconds for a contact' if rested
                else 'passive audio gap: {:.2f} seconds skipped').format(n / FS)
        out = [self._said(ch, 'coverage', said, duration_s=n / FS)
               for ch in self._channels]
        if n > GAP_FILL_S * FS:
            self.samples += n
            return out
        return out + self.feed(np.zeros(n))

    def _block(self, x):
        self.samples += len(x)
        spectrum = abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        out = self._measure(spectrum)
        gap = np.mean([spectrum[(f >= a) & (f < b)].mean() for a, b in self._gaps]) if self._gaps else 0
        n, taken = self._front(x)
        self._lead.append((n, taken))
        self._powers.append(self._front.power(taken))
        long = np.mean(self._powers, axis=0)
        # A signal between the slots hides one in them, so everything is read through it.
        self._gap_levels.append(10 * np.log10(max(gap, 1e-30)))
        blind = self._gap_levels[-1] - np.percentile(self._gap_levels, FLOOR_PERCENTILE) > BLIND_DB
        for ch in self._channels:
            if ch.slot in self._shed:
                continue
            ev = self._evidence.setdefault(ch.slot, _Evidence())
            band = spectrum[(f >= ch.audio_hz - HALF_HZ) & (f < ch.audio_hz + HALF_HZ)].mean()
            if gap > 0:
                self._energy(ch, ev, 10 * np.log10(max(band, 1e-30) / gap))
            if self._wakes(ch, ev, long) or blind:
                ch.awake = self.now
            if self.now - ch.awake < AWAKE_S:
                for n, taken in self._lead:
                    if n >= ch.next:
                        out += self._decode(ch, ev, n, taken)
            out += self._idle(ch, ev)
            judged = self._judge(ch)
            before = self._judged.get(ch.slot)
            if before is None and judged.state == 'quiet':
                self._judged[ch.slot] = judged
            elif (before is None or before.state != judged.state
                  or (judged.state != 'quiet' and set(judged.calls) - set(before.calls))):
                self._judged[ch.slot] = judged
                if before is not None and before.state == 'busy' and judged.state != 'busy':
                    out.append(self._said(ch, 'stage', 'quiet; the link is over', mode=before.mode))
                out.append(('state', ch.slot, judged))
        # One bounded emission across the entire watch per half-second block.
        # Rotate priority so simultaneous busy channels do not starve the last.
        # Elapsed-time debt limits high-speed work to 10% of audio time over
        # time, with 0.2s burst credit. One indivisible codec call may overshoot;
        # pending candidates then wait or expire with an explicit gap notice.
        self._high_credit = min(.2, self._high_credit + len(x) / FS * .10)
        for i in range(len(self._channels)):
            if self._high_credit < 0:
                break
            j = (self._high_cursor + i) % len(self._channels)
            ch = self._channels[j]
            ev = self._evidence.get(ch.slot)
            if ev is not None and ev.since is not None and ev.mode not in ('', 'vara'):
                ch.high.pending.clear()    # another mode's link
            if ch.high.ready:
                self._high_cursor = (j + 1) % len(self._channels)
                began = time.monotonic()
                frames = ch.high.read()
                self._high_credit -= time.monotonic() - began
                coverage = self._coverage(ch, ev)
                out += coverage
                for frame in frames:
                    if coverage:
                        ev.text, ev.last_chunk = '', None
                    out += self._frame(ch, ev, frame)
                if coverage:
                    ev.text, ev.last_chunk = '', None
                break
        return out

    def _wakes(self, ch, ev, long):
        """The cheap test before any decoder: a link, or more than the slot's noise floor."""
        if not self._gaps:
            return True
        loud = False
        for power, past, limit in ((self._powers[-1], ch.short, WAKE_DB), (long, ch.long, LEAN_DB)):
            gap = np.concatenate([power[int(a):int(b)] for a, b in self._gaps]).mean()
            band = power[max(ch.audio_hz - HALF_HZ, 0):ch.audio_hz + HALF_HZ].mean()
            past.append(10 * np.log10(max(band, 1e-30) / max(gap, 1e-30)))
            loud |= past[-1] - np.percentile(past, FLOOR_PERCENTILE) > limit
        return loud or ev.since is not None or len(ch.long) < WINDOW_BLOCKS

    def _decode(self, ch, ev, n, taken):
        out = []
        if ch.next and n > ch.next:
            for reader in ch.readers:
                reader.skip((n - ch.next) * BLOCK)
        ch.next = n + 1
        y = ch.mixer(n, taken)
        if ch.vara:
            out += self._read(ch, ev, y)
        for reader in ch.readers:
            for found in reader.feed(y):
                out += self._games(ch, ev, self._found(ch, ev, reader.mode, found))
        return out

    @property
    def reading(self):
        return len(self._channels) - len(self._shed)

    @property
    def held(self):
        return bool(self._held)

    def hold(self):
        """Read the modem's own channel alone, until `resume` takes the others one by one."""
        self._held = {ch.slot for ch in self._channels if not ch.home}
        self._shed |= self._held

    def shed(self):
        """Stop reading one channel other than the modem's own, the quietest, then the
        highest."""
        rank = {'quiet': 0, 'signal': 1, 'busy': 2}
        reading = [ch for ch in self._channels if not ch.home and ch.slot not in self._shed]
        if not reading:
            return []
        ch = min(reversed(reading), key=lambda ch: rank[self._judge(ch).state])
        self._shed.add(ch.slot)
        return [self._said(ch, 'coverage', SHED)]

    def resume(self):
        """Read a shed channel again, its readers started afresh: the audio they
        missed would only be read as a dropout."""
        for i, ch in enumerate(self._channels):
            if ch.slot in self._shed:
                self._shed.discard(ch.slot)
                self._channels[i] = _Channel(ch.slot, ch.audio_hz, self.calls, ch.home, self.plan.modes)
                if ch.slot in self._held:
                    self._held.discard(ch.slot)
                    return []
                return [self._said(ch, 'coverage', RESUMED)]
        return []

    def _coverage(self, ch, ev):
        notices = ch.high.drain_notices()
        if notices:
            ev.text, ev.last_chunk = '', None
        return [self._said(ch, 'coverage', notice) for notice in notices]

    def _said(self, ch, kind, text, station='', duration_s=None, identity='', mode=None):
        if mode is None and kind != 'coverage':
            ev = self._evidence.get(ch.slot)
            mode = ev.mode if ev is not None else ''
        return 'qso', ch.slot, Said(ch.slot, self.now, kind, text, station, duration_s, identity, mode or '')

    def _lit(self, ev, decoded=False):
        if self.now - ev.signal >= SIGNAL_HOLD_S:
            ev.signal_since = self.now - STABLE_S * decoded
        ev.signal = ev.heard = self.now

    def _energy(self, ch, ev, ratio):
        ch.ratios.append(ratio)
        if len(ch.ratios) < WINDOW_BLOCKS:
            return
        # A numpy scalar would reach the chat state's snapshot, which takes only plain values.
        excess = float(ratio - np.percentile(ch.ratios, FLOOR_PERCENTILE))
        ch.excess.append(excess)
        ch.hot.append(excess > SIGNAL_DB)
        if ch.hot[-1] and sum(ch.hot) >= SIGNAL_SHARE * WINDOW_BLOCKS:
            self._lit(ev)

    def _link(self, ch, ev, mode='vara'):
        """Whether this is a new link: one that starts on a slot a CQ named soon before
        is that CQ's answer. One in another mode is another link."""
        if ev.mode != mode:
            if ev.mode:
                ev.__dict__.update(_Evidence(heard=ev.heard, signal=ev.signal,
                                             signal_since=ev.signal_since).__dict__)
            ev.mode = mode
        ev.active = ev.heard = self.now
        if ev.since is not None:
            return False
        ev.since = self.now
        call, at = self._cqs.get(ch.slot, ('', -1e9))
        if self.now - at <= CQ_WAIT_S and not ev.called:
            ev.called = ev.called_heard = call
        return True

    def _read(self, ch, ev, y):
        out = []
        ends = (ev.caller, ev.called, ev.keyed) if ev.mode in ('', 'vara') else ()
        for call in ch.idles.feed(y, (self.mycall, *ends)):
            self._link(ch, ev)
            self._lit(ev, decoded=True)
            ev.stage = 'idle or polling'
            out.append(self._said(ch, 'control', f'idle reply addressed to {call}'))
        ch.high.feed(y)
        out += self._coverage(ch, ev)
        for result in ch.cq.feed(y):
            kind = 'broadcast' if isinstance(result, (Broadcast, UIFrame)) else 'cq' if hasattr(result, 'call') else 'beacon'
            if kind == 'broadcast':
                out += self._broadcast(ch, ev, result)
                continue
            beacon = BEACON_TEXT.fullmatch(result.text) if kind == 'beacon' else None
            name = result.call if kind == 'cq' else beacon[3] if beacon else ''
            # The watch is fed silence while we key, so a frame here is another
            # station's, even one that shares our base call: a CQ or beacon carries
            # only the base.
            self._lit(ev, decoded=True)
            if name:
                slot = None
                if kind == 'cq':
                    try:
                        slot = DEFAULT_CODEC.decode(name)[1]
                    except ValueError:
                        pass
                self.heard(name.split('-')[0], slot)
            out.append((kind, ch.slot, result))
        for _, result in ch.requests.push(y):
            if not _named(result):
                continue
            self._link(ch, ev)
            ev.stage = 'connecting'
            if result.kind == 'CR':
                # A CR names only the station called: the caller and calls left by an
                # earlier link on this channel are not this attempt's.
                ev.caller = ev.keyed = ''
                ev.cipher_mode, ev.cipher, ev.cipher_for, ev.cipher_warned = 0, None, (0, '', '', 0), ()
                ev.calls, ev.sent = [], {'caller'}
                ev.called = result.gateway or ev.called
                ev.called_heard = result.gateway or ev.called_heard
                out.append(self._said(ch, 'stage', f'connect request: {ev.caller or "?"} calling {ev.called or "?"}'))
            else:
                ev.sent.add('called')
                ev.caller = ev.caller or result.gateway
                out.append(self._said(ch, 'stage', f'connect response to {ev.caller or "?"}'))
        for word in ch.ident.push(y[::IDENT_STEP]):
            call = word.get('station', '')
            if call and (word['grade'] == 'confirmed' or call in (ev.caller, ev.called, ev.keyed, *ev.calls)):
                self._link(ch, ev)
                ev.closed, ev.stage = True, 'closing'
                ev.sent.add(call)
                if call not in ev.calls:
                    ev.calls.append(call)
                self.heard(call.split('-')[0])
                out.append(self._said(ch, 'stage', f'CW ident {call}'))
        losses = ch.frames.overflows + ch.frames.expired
        try:
            overs = ch.frames.feed(y)
        except RuntimeError:
            ch.frames, overs = Receiver(observe_pairs=True), []
        gap = ch.frames.overflows + ch.frames.expired > losses
        if gap:
            ch.ui_group = None
            ev.text, ev.last_chunk = '', None
            out.append(self._said(ch, 'coverage',
                'too many weak candidates; some were skipped'))
        for over in overs:
            for frame in over.frames:
                if frame.crc_ok:
                    ch.high.note_base(frame.start, over.end)
                    out += self._frame(ch, ev, frame)
            if gap:
                ev.text, ev.last_chunk = '', None
        return out

    def _broadcast(self, ch, ev, message):
        if _station(message.source) == _station(self.mycall):
            return []
        self._lit(ev, decoded=True)
        key = (message.command, message.encode())
        previous = getattr(ch, 'ui_seen', None)
        if previous is not None and previous[0] == key and self.now - previous[1] < 2:
            return []
        ch.ui_seen = (key, self.now)
        self.heard(message.source.split('-')[0], None)
        return [('broadcast', ch.slot, message)]

    def _frame(self, ch, ev, frame):
        return self._games(ch, ev, self._read_frame(ch, ev, frame))

    def _games(self, ch, ev, out):
        """What was read, with the link's frames once a game shows in its text."""
        if ev.frames and (ev.game or games.read(ev.text)):
            out.append(('game', ch.slot, GameHeard(ch.slot, self.now, ev.caller or ev.keyed, ev.called,
                                                   tuple(ev.frames), not ev.game)))
            ev.game = True
            ev.frames.clear()
        return out

    def _read_frame(self, ch, ev, frame):
        body = frame.frame_bytes
        group = getattr(ch, 'ui_group', None)
        if group is not None:
            consumed, message = group.push(frame)
            if group.finished:
                ch.ui_group = None
            if consumed:
                self._lit(ev, decoded=True)
                if message is not None:
                    return self._broadcast(ch, ev, message)
                return []
        if B.parse_payload(body) is not None:
            self._lit(ev, decoded=True)
            return []
        group = UI.PacketGroup.start(frame)
        if group is not None:
            ch.ui_group = group
            self._lit(ev, decoded=True)
            return []
        if UI.is_broadcast_frame(frame):
            self._lit(ev, decoded=True)
            return []
        new = self._link(ch, ev)
        ev.frame = self.now
        kept = HeardFrame(self.now, bytes(body), frame.level, max(ch.excess, default=None))
        ev.frames.append(kept)
        if VF.is_link_setup(body, passive=True):
            caller = VF.caller_from_link_setup(body)
            if CALL.fullmatch(caller):
                ev.caller = caller
                ev.sent.add('caller')
                self.heard(caller.split('-')[0])
            try:
                level = VF.link_setup_level(body, '500')
            except ValueError:
                level = None
            ev.stage, ev.level = 'link up', frame.level
            mode = (f', {VF.link_setup_compression(body)} mode, '
                    f'requested level {VF.link_setup_marks(body)[1]}' if len(body) >= 12 else '')
            out = [self._said(ch, 'stage', f'link up: {ev.caller or "?"} calling {ev.called or "?"}, '
                                           f'level {level or frame.level}{mode}',
                              caller if CALL.fullmatch(caller) else '', identity='link setup')]
            link = (VF.link_setup_encryption(body), caller, ev.called_heard, level)
            if ev.cipher_for != link:
                out += self._open_cipher(ch, ev, link, len(body))
            return out
        sn = max(ch.excess, default=None)
        out = []
        if new:
            out.append(self._said(ch, 'stage', f'link heard at level {frame.level}'))
        elif frame.level != ev.level:
            out.append(self._said(ch, 'level', f'level {frame.level}' + (f', {sn:+.0f} dB' if sn is not None else '')))
        ev.level, ev.sn = frame.level, sn
        body = body[:-2]
        # A full frame's kind01 has no trailer. Compressed bytes can contain
        # a literal14, so delimiter-only extraction would truncate clean text.
        try:
            payload = (body[:-1] if body[-1] & 3 == 1 else
                       phy.vara_payload(body, caller=ev.caller or ev.keyed or ev.cipher_for[1] or None,
                                        body_len=len(body)))
        except ValueError as error:
            ev.text, ev.last_chunk = '', None
            out.append(self._said(ch, 'warning', f'malformed passive data frame: {error}'))
            return out
        if ev.cipher_mode and ev.cipher is None:
            ev.text = ''
            out.append(self._said(ch, 'payload', f'{CIPHER.kind(ev.cipher_mode)} payload '
                                  f'({len(payload)} bytes), not decrypted'))
            return out
        if ev.cipher is not None:
            try:
                plain = bytes(ev.cipher.decrypt(payload, self._cipher_link(ev, frame.level)))
                if len(plain) != len(payload):
                    raise ValueError(f'decrypt turned a {len(payload)}-byte payload '
                                     f'into {len(plain)} bytes')
            except Exception as exc:
                ev.text, ev.cipher = '', None
                _, calling, called, _ = ev.cipher_for
                out.append(self._said(ch, 'warning', f'{calling} ↔ {called or "?"}: '
                                      f'the payload cipher failed ({exc!r})'))
                out.append(self._said(ch, 'payload', f'{CIPHER.kind(ev.cipher_mode)} payload '
                                      f'({len(payload)} bytes), not decrypted'))
                return out
            payload = plain
        text, detail = payload_text(payload, text_encoded=bool(body[-1] & compression.TEXT_FLAG))
        if text is None:
            kept.text = f'({detail})'
            ev.text = ''  # Never join text across an unresolved binary/compressed gap.
            out.append(self._said(ch, 'payload', detail))
            return out
        kept.text = text
        if ev.last_chunk is not None:
            previous, level, at = ev.last_chunk
            if (self.now - at < 30 and text and previous and
                    (text == previous or frame.level < level and previous.startswith(text))):
                kept.repeat = True
                out.append(self._said(ch, 'coverage',
                    'the next text may be a repeat'))
        ev.last_chunk = (text, frame.level, self.now)
        self._keyed(ev, body[:-2])
        return out + self._text(ch, ev, kept)

    def _text(self, ch, ev, kept):
        """What a link's text says: its lines, who signed it, and its chat tags."""
        text = kept.text
        ev.text = (ev.text + text)[-TEXT_KEEP:]
        signed = SIGNED.fullmatch(text.strip())
        station = signed[1] if signed and CALL.fullmatch(signed[1]) else ''
        if ev.caller and ev.called and station not in (ev.caller, ev.called):
            station = ''  # An embedded declaration cannot add a third endpoint.
        kept.station = station
        if station:
            ev.sent.add(station)
            # Of a link's two stations, one that signs and is not the known one is the other.
            if not ev.caller and ev.called and station != ev.called:
                ev.caller, ev.keyed = station, ''
            elif not ev.called and station != (ev.caller or ev.keyed):
                ev.called = station
            if station not in ev.calls:
                ev.calls.append(station)
                self.heard(station.split('-')[0])
        if ev.stage not in ('closing', 'QSY'):
            ev.stage = 'chatting'
        out = [self._said(ch, 'text', line.strip(), station)
                for line in text.replace('\r', '\n').split('\n') if line.strip()]
        for tag in TAG.findall(ev.text):
            if tag in ev.tags:
                continue
            ev.tags = (ev.tags + [tag])[-6:]
            if tag == 'DISC':
                ev.closed, ev.stage = True, 'closing'
                out.append(self._said(ch, 'stage', 'closing <DISC>'))
            elif tag in ('Q', 'QF'):
                ev.stage = 'QSY'
                out.append(self._said(ch, 'stage', 'QSY ' + re.search(rf'<{tag}[:>][^<>]*>?', ev.text)[0]))
        return out

    def _found(self, ch, ev, mode, found):
        """What a mode's reader read, taken as `_read` takes VARA's."""
        kind = found.kind
        if kind == 'broadcast':
            return [('heard', slot, found) for _, slot, _ in self._broadcast(ch, ev, found.message)]
        if kind == 'heard':
            return self._entry(ch, ev, mode, found)
        if kind == 'ping':
            self._lit(ev, decoded=True)
            return [self._said(ch, 'control', f'ping: {found.caller} to {found.called}', mode=mode)]
        if kind == 'text' and not found.linked:
            self._lit(ev, decoded=True)
            text, detail = payload_text(found.data)
            return ([self._said(ch, 'payload', detail, mode=mode)] if text is None else
                    [self._said(ch, 'text', line.strip(), mode=mode)
                     for line in text.replace('\r', '\n').split('\n') if line.strip()])
        if kind in ('alive', 'close', 'refuse', 'accept') and (ev.since is None or ev.mode != mode):
            return []
        new = self._link(ch, ev, mode)
        ev.frame = self.now
        if found.both:
            ev.sent |= {'caller', 'called'}
        if kind == 'connect':
            ev.caller, ev.keyed, ev.called = found.caller, '', found.called
            ev.calls, ev.sent, ev.text, ev.form = [], {'caller'}, '', ''
            ev.frames.clear()
            ev.game = False
            ev.closed, ev.stage, ev.tags = False, 'connecting', []
            for call in filter(None, (found.caller, found.called)):
                self.heard(call.split('-')[0])
            return [self._said(ch, 'stage', f'connect request: {found.caller or "?"} calling {found.called}')]
        if kind == 'accept':
            ev.stage = 'link up'
            ev.sent.add('called')
            return [self._said(ch, 'stage', f'link up: {ev.caller or "?"} calling {ev.called or "?"}')]
        if kind in ('close', 'refuse'):
            if ev.closed:
                return []
            ev.closed, ev.stage = True, 'closing'
            return [self._said(ch, 'stage', 'closing' if kind == 'close' else f'connect request refused: {found.form}')]
        if found.fresh and not new:
            ev.caller = ev.called = ev.keyed = ''
            ev.calls, ev.sent, ev.text, ev.tags, new = [], set(), '', [], True
            ev.frames.clear()
            ev.game = False
        ev.closed = False
        ev.sent = ev.sent or {'a station'}
        out = []
        if new:
            out.append(self._said(ch, 'stage', 'link heard' + (f' in {found.form}' if found.form else '')))
        if kind != 'text':
            return out
        if not new and found.form != ev.form:
            out.append(self._said(ch, 'level', found.form))
        ev.form, ev.sn = found.form, max(ch.excess, default=None)
        text, detail = payload_text(found.data)
        kept = HeardFrame(self.now, bytes(found.data), None, ev.sn, f'({detail})' if text is None else text)
        ev.frames.append(kept)
        if text is None:
            ev.text = ''
            return [*out, self._said(ch, 'payload', detail)]
        return out + self._text(ch, ev, kept)

    def _entry(self, ch, ev, mode, found):
        """A beacon, CQ or ID. The watch is fed silence while we key, so our own is never one."""
        call = found.entry.call
        self._lit(ev, decoded=True)
        self.heard(call.split('-')[0], found.entry.slot)
        out = []
        if found.frame == 'id':
            linked = ev.since is not None and ev.mode == mode
            if linked:
                self._link(ch, ev, mode)
            out.append(self._said(ch, 'stage', f'ID {call}', mode=mode))
            before, ch.ids[call] = ch.ids.get(call, -1e9), self.now
            if linked and call in (ev.caller, ev.called) or self.now - before < ID_REPEAT_S:
                return out
        return [*out, ('heard', ch.slot, found)]

    @staticmethod
    def _cipher_link(ev, level):
        mode, calling, called, _ = ev.cipher_for
        return CIPHER.LinkContext(mode, calling, called, 500, level, False, True)

    def _open_cipher(self, ch, ev, link, size):
        """The provider's cipher for ``link`` = (mode, calling, called, level of
        the link-setup), opened afresh at each link-setup level, or a warning,
        once per (mode, calling, called), that its payloads will not be read.
        A called station not heard is ""."""
        mode, calling, called, level = link
        ev.cipher_mode, ev.cipher, ev.cipher_for = mode, None, link
        if not mode:
            return []
        who = f'{calling or "?"} ↔ {called or "?"}'

        def warn(text):
            if ev.cipher_warned == link[:3]:
                return []
            ev.cipher_warned = link[:3]
            return [self._said(ch, 'warning', f'{who}: {text}')]
        provider = CIPHER.provider()
        if provider is None:
            return warn(CIPHER.unsupported(mode))
        if level is None:
            return warn(f'{CIPHER.kind(mode)} link-setup of {size} bytes matches no '
                        'link-setup form: not decrypted')
        try:
            ev.cipher = provider.open(self._cipher_link(ev, level))
        except Exception as exc:
            return warn(f'{CIPHER.unsupported(mode)} (the payload cipher failed to open: {exc!r})')
        if ev.cipher is None:
            return warn(CIPHER.unsupported(mode))
        return []

    def _keyed(self, ev, body):
        """The caller, by the trailer a short frame closes with: 0x14 and the high byte
        of the caller's callsign CRC-16/GENIBUS (kestrel.arq.phy.vara_body), whichever
        side sent it. Taken from the link's evidenced endpoints, else those heard
        anywhere, when one alone fits; one in 256 others fits too, hence the `?`."""
        tail = body.rstrip(b'\0')
        if ev.caller or ev.keyed or len(tail) < 2 or tail[-2] != phy._VARA_TRAILER:
            return
        mine = _station(self.mycall)
        for pool in (ev.calls, self.calls):
            fits = [c for c in dict.fromkeys(pool)
                    if c != ev.called and _station(c) != mine and VF.trailer_marker(c) == tail[-1]]
            if fits:
                ev.keyed = fits[0] if len(fits) == 1 else ''
                return

    def _idle(self, ch, ev):
        if (ev.since is None or ev.stage in ('idle or polling', 'closing')
                or self.now - max(ev.frame, ev.since) < IDLE_S):
            return []
        ev.stage = 'idle or polling'
        return [self._said(ch, 'stage', 'idle or polling')]

    def _judge(self, ch):
        ev = self._evidence.setdefault(ch.slot, _Evidence())
        now = self.now
        if ev.since is not None and now - ev.active >= (CLOSED_HOLD_S if ev.closed else LINK_HOLD_S):
            ev = self._evidence[ch.slot] = _Evidence(heard=ev.heard)
        if ev.since is not None:
            state = 'busy'
        elif now - ev.signal < SIGNAL_HOLD_S and ev.signal - ev.signal_since >= STABLE_S:
            state = 'signal'
        else:
            state = 'quiet'
        caller = ev.caller or ev.keyed
        calls = tuple(dict.fromkeys([c for c in (caller, ev.called) if c] + ev.calls))
        sides = {'caller' if s == caller else 'called' if s == ev.called else s for s in ev.sent}
        return Activity(ch.slot, ch.audio_hz, state, ev.heard, calls, ev.level, tuple(ev.tags), ch.home,
                        ev.caller or (f'{ev.keyed}?' if ev.keyed else ''), ev.called, ev.stage, ev.since,
                        now, ev.sn, len(sides) == 1, ev.mode if ev.since is not None else '', ev.form,
                        ch.slot not in self._shed)


# Passive decoder shutdown must leave room inside the launcher's two-second quit contract.
WATCH_CLOSE_GRACE_S = .1
WATCH_CLOSE_REAP_S = .2
#: Below ARDOP's own decoder process, at 10.
WATCH_NICE = 15


class SlotWatch:
    """A SlotMonitor in a child process at nice 15, so its reading never holds the modem's
    interpreter while an answer is due, and gives way to the modems' own decoders. `put`
    takes audio from the capture callback without blocking it, `poll` hands the session
    what changed, `table` the channels as last judged."""

    #: A parked session's watch hears nothing; the next `retune` starts it afresh.
    paused = False
    #: Set through a contact, so the child skips the audio already queued.
    _resting = threading.Event()
    _rested = False

    @staticmethod
    def engaged():
        """Whether the station has a contact, through which the watch reads nothing."""
        return False

    #: The modes that may be read, whatever the plan's slots carry; None for them all.
    _allowed = None

    def __init__(self, dial, plan, *, modes=None, **monitor):
        self._allowed = None if modes is None else frozenset(modes)
        self._offered = Plan.of(plan)
        plan = self._read_of(self._offered)
        self._plan, self._generation, self._dial = plan, 0, dial
        context = multiprocessing.get_context('spawn')
        self._in, self._out = context.Queue(maxsize=64), context.Queue(maxsize=512)
        self._resting = context.Event()
        self._dropped = 0
        self._gap_pending = False
        self._hints_lost = 0
        self._commands = deque()
        self._command_lock = threading.Lock()
        self._table, self._now, self._found = SlotMonitor(dial, plan, **monitor).table(), 0., []
        self._process = context.Process(target=_watch, args=(self._in, self._out, dial, plan, monitor, self._resting),
                                        daemon=True)
        _start_single_threaded(self._process)

    def _flush_controls(self):
        # Called with the parent lock held; every queue operation is nonblocking.
        while self._commands:
            try:
                self._in.put_nowait(self._commands[0])
            except queue.Full:
                return False
            self._commands.popleft()
        if getattr(self, '_hints_lost', 0):
            try:
                self._in.put_nowait(('hint-gap', self._hints_lost))
            except queue.Full:
                return False
            self._hints_lost = 0
        return True

    def _controls(self):
        if not hasattr(self, '_commands'):
            self._commands, self._command_lock = deque(), threading.Lock()
        if not self._command_lock.acquire(blocking=False):
            return False
        try:
            return self._flush_controls()
        finally:
            self._command_lock.release()

    def put(self, frame):
        if self.paused:
            return
        if self.engaged():
            self._resting.set()
            self._rested = True
            self.gap(frame[1] if isinstance(frame, tuple) else len(frame))
            return
        self._resting.clear()
        # Capture never waits. Hold one lock across pending controls, gap and
        # audio so a UI retune cannot slip between them and mislabel old audio.
        if not self._command_lock.acquire(blocking=False):
            self._dropped += len(frame)
            return
        try:
            if not self._flush_controls():
                self._dropped += len(frame)
                return
            try:
                if self._dropped or getattr(self, '_gap_pending', False):
                    self._in.put_nowait(('rest' if self._rested else 'gap', self._dropped))
                    self._dropped, self._rested = 0, False
                    self._gap_pending = False
                self._in.put_nowait(frame)
            except queue.Full:
                self._dropped += len(frame)
        finally:
            self._command_lock.release()

    def gap(self, frames):
        self._dropped += frames
        self._gap_pending = True

    def retune(self, dial, plan=None):
        if not hasattr(self, '_commands'):
            self._commands, self._command_lock = deque(), threading.Lock()
        with self._command_lock:
            self._generation += 1
            self._found, self._table = [], []
            self._dial = dial
            if plan is not None:
                self._offered = Plan.of(plan)
                self._plan = self._read_of(self._offered)
            # The latest tune carries authoritative band state, even when an
            # unsent band change was followed by a slot-only tune.
            self._commands.clear()
            self._commands.append(('tune', dial, self._plan, self._generation))
            self._flush_controls()

    def _read_of(self, plan):
        return plan if self._allowed is None else replace(
            plan, modes=tuple(mode for mode in plan.modes if mode in self._allowed))

    @property
    def modes(self):
        """What is read in each slot."""
        return self._plan.modes

    def read(self, modes):
        """Read the slots for MODES alone, where their plan carries them."""
        self._allowed = frozenset(modes)
        if self._read_of(self._offered) != self._plan:
            self.retune(self._dial, self._offered)

    def heard(self, call, slot=None):
        if not hasattr(self, '_commands'):
            self._commands, self._command_lock = deque(), threading.Lock()
        with self._command_lock:
            command = ('heard', call, slot)
            if command not in self._commands:
                if len(self._commands) < 64:
                    self._commands.append(command)
                else:
                    self._hints_lost = getattr(self, '_hints_lost', 0) + 1
            self._flush_controls()

    def close(self):
        if getattr(self, '_closed', False):
            return
        try:
            try:
                self._in.put_nowait(None)
            except (queue.Full, ValueError):
                pass
            self._process.join(timeout=WATCH_CLOSE_GRACE_S)
            if self._process.is_alive():
                # _watch owns only CPU decoders and these queues: no rig, audio,
                # recording or CAT resource needs a graceful hardware release.
                self._process.terminate()
                self._process.join(timeout=WATCH_CLOSE_REAP_S)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=WATCH_CLOSE_REAP_S)
            if self._process.is_alive():
                raise RuntimeError('Passive slot decoder did not stop after kill')
            self._closed = True
        finally:
            # A stalled reader must not make Queue's feeder flush part of quit.
            for channel in (self._in, self._out):
                channel.cancel_join_thread()
                channel.close()

    def _drain(self):
        self._controls()
        for _ in range(512):
            try:
                generation, record = self._out.get_nowait()
            except queue.Empty:
                return
            if generation != self._generation and record[0] != 'error':
                continue
            if record[0] == 'table':
                self._table, self._now = record[1], record[2]
            else:
                if len(self._found) >= 512:
                    self._found = [('qso', a.slot, Said(a.slot, self._now, 'coverage',
                        'passive transcript gap: output backlog exceeded 512 events'))
                        for a in self._table]
                self._found.append(record)

    def poll(self):
        self._drain()
        found, self._found = self._found, []
        return found

    def table(self):
        self._drain()
        return self._table, self._now


def _watch(inbox, outbox, dial, plan, monitor, resting=None):
    _lower_priority(WATCH_NICE)
    end_with_owner()
    generation, load, measured, balanced, unread = 0, 0., 0., 0., 0
    try:
        watch = SlotMonitor(dial, plan, **monitor)
        watch.hold()
        while (item := inbox.get()) is not None:
            if isinstance(item, tuple):
                if item[0] == 'tune':
                    _, dial, plan, generation = item
                    share = load / max(watch.reading, 1)
                    watch.retune(dial, plan)
                    if not measured or share * watch.reading > RESUME_LOAD:
                        watch.hold()
                        load = share
                    balanced = watch.now
                    outbox.put((generation, ('table', watch.table(), watch.now)))
                elif item[0] == 'hint-gap':
                    for ch in watch._channels:
                        outbox.put((generation, watch._said(ch, 'coverage',
                            f'passive station hints skipped: {item[1]}')))
                elif item[0] in ('gap', 'rest'):
                    for record in watch.gap(item[1] + unread, rested=item[0] == 'rest'):
                        outbox.put((generation, record))
                    unread = 0
                else:
                    watch.heard(*item[1:])
                continue
            if resting is not None and resting.is_set():
                # What was queued as the contact began; the gap that follows counts it.
                unread += len(item)
                continue
            before, began = watch.now, time.monotonic()
            records = watch.feed(item)
            seconds = max(np.size(item), 1) / FS
            measured = min(measured + seconds, LOAD_S)
            load += ((time.monotonic() - began) / seconds - load) * min(1, seconds / measured)
            reading = watch.reading
            grown = load * (reading + 1) / max(reading, 1)
            since = watch.now - balanced
            over = load > SHED_LOAD
            if since >= BALANCE_S and over or grown < RESUME_LOAD and since >= (GROW_S if watch.held else BALANCE_S):
                records += watch.shed() if over else watch.resume()
                if watch.reading != reading:
                    # The average starts from what the change makes of it.
                    load, balanced = load * watch.reading / max(reading, 1), watch.now
            for record in records:
                outbox.put((generation, record))
            if watch.now != before:
                outbox.put((generation, ('table', watch.table(), watch.now)))
    except Exception as error:
        outbox.put((generation, ('error', None, repr(error))))


class AudioShift:
    """Real audio moved by `hz`, streamed: a Hilbert pair, then a complex mix. Group
    delay 127 samples (2.6 ms), the mix's phase kept with it, so the output is the
    moved input delayed; from 300 Hz up the image is 43 dB down and the gain within
    0.12 dB."""
    TAPS = 255

    def __init__(self, hz):
        self.hz = hz
        self.h = -remez(self.TAPS, [200, FS / 2 - 200], [1], type='hilbert', fs=FS)
        self.zi = np.zeros(self.TAPS - 1)
        self.delay = np.zeros(self.TAPS // 2)
        self.n = 0

    def gap(self, frames):
        self.zi.fill(0)
        self.delay.fill(0)
        self.n = (self.n + frames) % FS

    def __call__(self, x):
        x = np.asarray(x, float)
        quad, self.zi = lfilter(self.h, 1, x, zi=self.zi)
        joined = np.concatenate((self.delay, x))
        real, self.delay = joined[:len(x)], joined[len(x):]
        k = self.n + np.arange(len(x)) - self.TAPS // 2
        self.n = (self.n + len(x)) % FS
        return np.real((real + 1j * quad) * np.exp(2j * np.pi * self.hz * k / FS)).astype(np.float32)


def shift_burst(samples, hz):
    """A whole transmit burst moved by `hz`, through its analytic signal."""
    x = np.asarray(samples, float)
    pad = np.zeros(4096)
    analytic = hilbert(np.concatenate((pad, x, pad)))[len(pad):len(pad) + len(x)]
    return np.real(analytic * np.exp(2j * np.pi * hz * np.arange(len(x)) / FS))
