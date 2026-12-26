# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The bounded P2 exchange between a robust answer and P3 entry.

The caller's raster remains the clock. Acquisition measures a P2 reference;
FSK onset is only a search hint, and no prediction is a measured P3 answer.
`hear_caller` is the called side's read of the same exchange.
"""
from dataclasses import dataclass, field
from functools import cached_property
import numpy as np
from . import compress, p1rx, p2rx, p3acquire, pactor2, placement, spec


OBSERVED = {1: 'CS2', 4: 'CS5'}
"""P2 bridge words that advance tracking as silence and never grant."""

P2_ENTRIES = (*p1rx.ROBUST_P2_ENTRIES, *OBSERVED)
"""Heard bridge words, including observation-only P2 CS2 and CS5."""

BRIDGE_ENTRIES = {1: P2_ENTRIES, 2: (0, 6, 7, 4)}
"""A confirmed entry 7 ends a counter-1 call and grants a counter-2 call.
Only counter 1 takes CS2 as an acknowledgement."""


@dataclass(frozen=True)
class Control:
    entry: int
    at: int
    swapped: bool
    errors: int = 0
    bits: int = p2rx.CS_BITS


def _exact(audio, at: int, radius: int, fs: int, preferred_swap: bool,
           lower: int | None, shortest: int = p2rx.CS_BITS,
           sense: int = 1, entries: tuple = P2_ENTRIES) -> list[tuple] | None:
    """Exact unique words over the bracket, each alignment read at the longest
    prefix the audio holds of at least `shortest` bits; None if none holds it."""
    z = p2rx.bin_phasors(audio, fs)
    table = p2rx.cs_table(True)[list(entries)]
    frame = round(at / fs * p2rx.ACQ_RATE) + p2rx.CS_FRAME_LAG
    slack = round(radius / fs * p2rx.ACQ_RATE)
    candidates, held = [], False
    phasors = z if sense > 0 else np.conj(z)
    for d in range(-slack, slack + 1):
        if lower is not None and d < lower:
            continue
        bits = min(p2rx.CS_BITS, (len(z) - 1 - frame - d) // p2rx.FRAMES_PER_SYMBOL)
        if bits < shortest:
            continue
        held = True
        for swap in (preferred_swap, not preferred_swap):
            soft = p2rx.cs_softs(phasors, p2rx.CENTRE_BIN_PAIR, frame+d, swap, bits)
            if soft is None or not np.any(soft):
                continue
            dist = np.count_nonzero(table[:, :bits] != (soft < 0), axis=1)
            found = np.flatnonzero(dist == 0)
            if len(found) == 1:
                candidates.append((abs(d), swap != preferred_swap, d, swap,
                                   entries[int(found[0])],
                                   round((frame+d-p2rx.CS_FRAME_LAG)/p2rx.ACQ_RATE*fs), bits))
    return candidates if held else None


def acquire(audio, at: int, *, radius: int, fs: int = 48000,
            preferred_swap: bool = False, lower: int | None = None,
            bits: int = p2rx.CS_BITS, sense: int = 1,
            entries: tuple = P2_ENTRIES) -> Control | None:
    """Read heard P2 words over one bounded bracket, sharing its transform.

    `at` and the returned instant name the upper virtual lane's reference,
    as in p2rx.control_signal_at. Prefer actionable words, then the exact
    alignment nearest the prediction; its ordinary +/-2.5 ms tolerance is
    included by the caller.
    """
    candidates = _exact(audio, at, radius, fs, preferred_swap, lower, bits, sense, entries)
    if not candidates:
        return None
    *_, swap, entry, found, n = min(candidates, key=lambda c: (c[4] in OBSERVED, c))
    return Control(entry, found, swap, bits=n)


P2_BEFORE_S, P2_AFTER_S = .085, .215
"""The crop around the held FSK answer's instant: Bridge.read's support, ending
where tape F's exact words end (P+201 to P+210 ms) rather than at its +250,
which ran past the window cut in front of a delayed P3 entry key."""

P2_PREFIX_BITS = 17
"""The shortest prefix a P2 word is read at in front of a key. At the flight
endpoint, 55-57 ms ahead of the key, tape F's CS1 holds 19-20 bits; N5TW
(20 m, 12-19 17:17Z), whose robust answer came at d = 125 ms, put its CS1
20 ms later and the read's end at B+1183.6 ms held 17 of them, so 36 openings
went unanswered at 18. Over `P2_BRACKET` the noise false-accept union bound
per acquisition is 20 alignments x 2 arrangements x at most 5 words
(`BRIDGE_ENTRIES`) x 2^-17 = 200 / 2^17. Tracked reads search fewer alignments."""

P2_BRACKET = (-10, 9)
"""Acquisition alignments, 1.25 ms each, around FSK-20 ms: FSK-32.5..-8.75 ms.
Every P2 word the bridges read from 11-26 to 12-19, 246 of them, sat at
FSK-27.5..-15.0 ms."""


def _bracket(fs: int) -> tuple[int, int]:
    """`P2_BRACKET` as the `radius` and `lower` `_exact` takes."""
    lower, upper = P2_BRACKET
    return round(upper / p2rx.ACQ_RATE * fs), lower


def read_p2(audio, at: int, fs: int = 48000, *, offset_hz: float = 0.0,
            bits: int = p2rx.CS_BITS, sense: int = 1,
            entries: tuple = P2_ENTRIES) -> list[Control] | None:
    """Every exact heard P2 word in Bridge.read's acquisition bracket, nearest
    the predicted reference first.

    `at` is the held FSK answer's predicted instant in `audio`. The crop ends at
    `P2_AFTER_S`, where the whole word is there, or where the audio does: each
    alignment reads the longest prefix it holds, up to the whole word, and none
    shorter than `bits`. Never padded; None while no alignment holds `bits`.
    """
    lo, hi = at - round(P2_BEFORE_S * fs), at + round(P2_AFTER_S * fs)
    if not 0 <= lo < len(audio):
        return None
    x = audio[lo:hi]
    if offset_hz:
        x = p3acquire.compensate(x, offset_hz)
    reference = at - lo - round(.020 * fs)
    radius, lower = _bracket(fs)
    found = _exact(x, reference, radius, fs, False, lower, bits, sense, entries)
    if found is None:
        return None
    return [Control(entry, lo + at_, swap, bits=n) for *_, swap, entry, at_, n
            in sorted(found)]


@dataclass(frozen=True)
class P2Invite:
    """A P2 CS1 the gateway sent after its robust answer, offered to the P2 lane.

    `slot` held the CS1 and `offered` is the slot about to be keyed. `phase` is
    the first alias's reference past `slot`'s boundary on the frozen answer
    clock, in seconds; `aliases` is every exact one as (stream sample, swapped,
    swapped ^ slot parity), nearest the predicted reference first. `offset_hz`,
    `sense` and `entry` are the robust answer's, and `bits` the first alias's
    prefix length."""
    slot: int
    offered: int
    phase: float
    offset_hz: float
    sense: int
    entry: int
    aliases: tuple[tuple[int, bool, int], ...]
    bits: int


@dataclass(frozen=True)
class P2Claim:
    invite: P2Invite
    bridge: 'Bridge'
    swapped: bool
    audio: np.ndarray
    what: str


def p2_take(invite: P2Invite, ready: 'Bridge | None' = None):
    """The P2 lane's answer to an invitation. None declines, and the offered
    slot keys what was scheduled. Anything else claims that slot and every one
    after it: no PACTOR-3 entry and no robust-answer upgrade follow.

    It returns within half of `onair.TX_ADMIT_RESERVE_S`: the FT-891
    leaves about 8 ms in front of a key and ordinary work already measures 7-17
    against it, so the lane renders its counter-1 packet per alias when the
    answer is taken, and picks one here."""
    if ready is None or not invite.aliases:
        return None
    swapped = bool(invite.aliases[0][1] ^ ((invite.offered - invite.slot) & 1))
    packet = ready.packets.get(swapped)
    if packet is None:
        return None
    return P2Claim(invite, ready, swapped, *packet)


def read_held_prefix(audio, at: int, fs: int = 48000, *, entry: int,
                    sense: int | None, offset_hz: float = 0.0,
                    checked: dict[int, int] | None = None) -> p1rx.RobustAnswer | None:
    """Read an exact held word, shortening whole-bit prefixes within its bracket."""
    if at < 0:
        return None
    sps = int(p1rx.CS_BIT_S * fs)
    reach = round(p1rx.HELD_ANSWER_SEARCH_S * fs)
    bits = min(p1rx.ROBUST_CS_BITS, (len(audio) - at) // sps)
    for n in range(bits, 15, -1):
        if checked is not None:
            available = min(len(audio) - at, n * sps + reach)
            if checked.get(n, 0) >= available:
                continue
            checked[n] = available
        got = p1rx.read_held_answer(audio, at, fs, sense=sense, offset_hz=offset_hz,
                                  words={entry: p1rx.ROBUST_CS_WORDS[entry]}, bits=n)
        if got is not None and got.errors == 0:
            return got
    return None


def leading_idles(payload: bytes, status: int) -> int:
    """Count up to two IDLEs at the start of a robust callsign field."""
    if not status & spec.STATUS_TYPE:
        return min(2, len(payload) - len(payload.lstrip(bytes([spec.IDLE]))))
    # Each coded IDLE occupies 15 bits, least significant bit first.
    if len(payload) >= 4 and payload[:3] == b'\x0f\x8f\x87' and payload[3] & 0x3f == 0x07:
        return 2
    if len(payload) >= 2 and payload[0] == 0x0f and payload[1] & 0x7f == 0x0f:
        return 1
    return 0


@dataclass
class Bridge:
    mycall: str
    fsk_phase: int
    text: str = 'pmc'
    max_cycles: int = 10
    force_after: int | None = None
    offset_hz: float = 0.0
    marker_flag: str = 'inverted'
    opening: str = 'k9'
    fs: int = 48000
    fsk_entry: int = 0
    fsk_sense: int | None = None
    fsk_slot: int | None = None
    phase: int | None = None
    candidate: tuple[int, int] | None = None
    silent: int = 0
    cycles: int = 0
    heard: list[dict] = field(default_factory=list)
    swap_offset: bool = False
    dropped: bool = False
    packets: dict = field(default_factory=dict, repr=False)
    #: We match our counter to the request prefix at both levels.
    #: One IDLE asks for PACTOR-3, two for PACTOR-4.
    counter: int = 1

    def prepare(self) -> None:
        """Render both arrangements: alignment aliases share their waveform."""
        path = self.path
        data = pactor2.build_field(placement.field_info(self.payload, path.crc_bytes - 3,
                                                     self.status), path)
        note = ' (inverted)' if self.marker_flag == 'inverted' else ''
        for swapped in (False, True):
            audio = pactor2.data_burst(data, path, swapped=swapped, k=self.marker)
            audio.flags.writeable = False
            self.packets[swapped] = (audio, f'P2 ROBUST BRIDGE counter={self.counter}{note}'
                f' field={data.hex()} marker={self.marker} swap={int(swapped)}')

    @property
    def slow(self) -> bool:
        """The callee answered from the CS4 position, where the link starts at
        level 1, or its CS5 took the callsign packet down to level 1."""
        return self.dropped or self.fsk_entry == p1rx.ROBUST_SLOW_ENTRY

    def drop(self) -> bool:
        """Repeat the callsign packet at level 1, as a CS5 commands; False
        when it is there already."""
        if self.slow:
            return False
        self.dropped = True
        self.packets.clear()
        return True

    @property
    def path(self) -> pactor2.Path:
        return pactor2.PATHS[0 if self.slow else 1]

    @property
    def line(self) -> bytes:
        return (self.mycall.lower() + '\r').encode('ascii')

    @property
    def _plain(self) -> bytes:
        return bytes([spec.IDLE]) * self.counter + self.line

    @cached_property
    def _level2(self) -> tuple[bytes, int]:
        if self.text == 'pmc':
            n = pactor2.PATHS[1].crc_bytes - 3
            try:
                coded = compress.pmc(self.line.decode('ascii'), field_bytes=n, leading_idles=self.counter)
            except compress.PmcCapacityError:
                # Two IDLEs and an eight-character call with CR fit in 11 plain bytes.
                pass
            else:
                return coded, spec.status_byte(self.counter, spec.DataType.PMC_ENGLISH)
        return self._plain, self.counter

    @property
    def payload(self) -> bytes:
        return self._plain[:self.path.crc_bytes - 3] if self.slow else self._level2[0]

    @property
    def tail(self) -> bytes:
        """The part of the line the callsign packet leaves to the next counter."""
        return self.line[len(self.payload) - self.counter:] if self.slow else b''

    @property
    def status(self) -> int:
        return self.counter if self.slow else self._level2[1]

    @property
    def marker(self) -> int:
        """K4MCK's SL2 callsign packet at counter 1 and KJ5XF's at counter 2 have
        k=2, and NC3Z's level-1 one k=0: flag 0 on the first packet, whatever
        its counter. The general phase is unresolved."""
        return pactor2.marker_index(self.path.level, False, self.marker_flag != 'inverted')

    def read(self, audio, origin: int, boundary: int, slot: int) -> tuple[bool, str]:
        """Consume this keyed cycle once. Return (confirmed grant, report)."""
        self.cycles += 1
        acquiring = self.phase is None
        # Crop FSK-40..+10 ms; the search is `P2_BRACKET` round FSK-20 ms.
        low = self.fsk_phase - round(.040*self.fs)
        high = self.fsk_phase + round(.010*self.fs)
        phase = self.phase if not acquiring else self.fsk_phase-round(.020*self.fs)
        # Crop once, with the acquisition filter's support; read only the
        # exact prefix delivered before the next key, without extending wait.
        lo = max(0, boundary+low-origin-round(.045*self.fs))
        hi = min(len(audio), boundary+high-origin+round(.240*self.fs))
        x = audio[lo:hi]
        if not len(x):
            self.heard.append(dict(slot=slot, form=None, entry=None, unread=True))
            return False, (f'no audio at the answer instant: read {len(audio)} samples '
                           f'from {origin}, answer due at {boundary+self.fsk_phase}')
        if self.offset_hz:
            x = p3acquire.compensate(x, self.offset_hz)
        at = boundary+phase-origin-lo
        # The asymmetric bracket while acquiring; tracked reads keep +/-2.5 ms.
        radius, lower = _bracket(self.fs) if acquiring else (round(.0025*self.fs), None)
        got = acquire(x, at, radius=radius, fs=self.fs,
                      preferred_swap=bool((self.cycles-1)%2 ^ self.swap_offset),
                      lower=lower, bits=P2_PREFIX_BITS, sense=1,
                      entries=BRIDGE_ENTRIES[self.counter])
        grant = False
        if got is not None and got.entry not in OBSERVED:
            measured = origin+lo+got.at-boundary
            if (self.phase is None and self.candidate is not None
                    and slot == self.candidate[0]+1
                    and abs(measured-self.candidate[1]) <= round(.0025*self.fs)):
                self.phase = measured
            self.candidate = (slot, measured)
            self.silent = 0
            grant = (got.entry == 6 or got.entry == 7 and self.counter == 2) and self.phase is not None
        else:
            # The held answer is read where the first one was measured, in the
            # polarity the slot's parity gives it: a peer still answering in FSK
            # is heard, not silent, so it never starts a re-acquisition.
            sense = (None if self.fsk_sense is None or self.fsk_slot is None
                     else self.fsk_sense ^ ((slot - self.fsk_slot) & 1))
            # Observed words advance tracking exactly as silence,
            # then retain its named observation below.
            fsk = (read_held_prefix(audio, boundary+self.fsk_phase-origin, self.fs,
                                   entry=self.fsk_entry, sense=sense, offset_hz=self.offset_hz)
                   if got is None else None)
            if fsk is not None:
                self.silent = 0
                report = (f'FSK entry {fsk.entry} errors={fsk.errors} bits={fsk.bits} '
                          f'tone={fsk.tone} sense={fsk.sense} onset={origin+round(fsk.at*self.fs)}')
                row = dict(slot=slot, form='FSK', entry=fsk.entry,
                           onset=origin+round(fsk.at*self.fs), offset_hz=fsk.offset_hz,
                           errors=fsk.errors, tone=fsk.tone, bits=fsk.bits, sense=fsk.sense)
            else:
                self.silent += 1
                if self.silent >= 2:
                    self.phase = self.candidate = None
                report = 'silence'
                row = dict(slot=slot, form=None, entry=None)
        if got is not None:
            measured = origin+lo+got.at-boundary
            name = 'CS1' if got.entry == 0 else OBSERVED.get(got.entry, f'entry {got.entry}')
            label = f'{name} (entry {got.entry})' if got.entry == 0 or got.entry in OBSERVED else name
            report = f'P2 {label} phase={measured/self.fs:.6f}s errors=0 confirmed={self.phase is not None}'
            row = dict(slot=slot, form='P2', entry=got.entry, name=name, onset=origin+lo+got.at,
                       phase=measured/self.fs, offset_hz=self.offset_hz, confirmed=self.phase is not None)
        self.heard.append(row)
        return grant, report


K9_RUN = 3
"""Countdown markers, k9 then k8 and k7 a codeword apart in one arrangement,
that make a window the caller's k9 opening. k9 alone is also a long SL1 data
marker; three in order at the opening's spacing is no data frame."""

MARKER_STEP_N = round(pactor2.MARKER_CHIPS / p2rx.SYMBOL_RATE * 48000)


@dataclass(frozen=True)
class Heard:
    """What the robust caller keyed in one slot, as the called side reads it.

    `ref` is the burst's phase reference on the stream, which our P2 answer
    keys `pactor2.cs_slot` behind, and `swapped` its carrier arrangement, which
    our answer shares. A packet is CRC-valid and carries its level and fields."""
    kind: str
    ref: int
    swapped: bool
    sl: int = 0
    status: int = 0
    payload: bytes = b''


def hear_caller(audio, origin: int, due: int, *, reach: int, fs: int = 48000) -> Heard | None:
    """The caller's k9 opening or short-frame packet with its phase reference
    within `reach` of `due`, both stream samples; None if neither reads.

    KJ5XF's and K4MCK's references stood 18.7-21.2 ms past their call's comb,
    `onair.P2_PHASE_DELAY_N`, which is where `due` predicts them."""
    lag = round(p2rx.MARKER_PHASE_LAG_S * fs)
    lo = max(0, due - reach - origin)
    x = audio[lo:]
    marks = [(round(t * fs) - lag, k, swapped) for t, _, k, _, score, swapped
             in p2rx.find_markers(x[:due + reach - origin - lo + K9_RUN * MARKER_STEP_N + lag], fs, 0.90)
             if score >= p2rx.MARKER_ARM]
    near = 2 * fs // 1000
    for ref, k, swapped in marks:
        if k != 9 or abs(origin + lo + ref - due) > reach:
            continue
        if all(any(abs(r - ref - n * MARKER_STEP_N) <= near and kk == 9 - n and s == swapped
                   for r, kk, s in marks) for n in range(1, K9_RUN)):
            return Heard('opening', origin + lo + ref, swapped)
    got = p2rx.decode_expected_burst(
        x, fs, include_arrangement=True,
        phase_reach=(due - reach - origin - lo, due + reach - origin - lo))
    if got is None:
        return None
    t, path, field, _, swapped = got
    if path not in pactor2.PATHS:
        return None
    info = field[:path.crc_bytes - 2]
    return Heard('packet', origin + lo + round(t * fs) - lag, swapped, path.level + 1,
                 info[-1], spec.field_payload(info[:-1], info[-1]))
