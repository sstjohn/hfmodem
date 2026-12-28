# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every ARDOP and ARDOP Burst transmission in a recording, for the monitor's JSON lines."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..besra import crc
from ..besra.burst.monitor import BurstMonitor
from ..besra.burst.monitor import Heard as BurstHeard
from ..besra.phy.demodulator import _LEADER_LEN, SAMPLE_RATE, Demodulator, frame_span
from ..besra.radio import RollingDecoder
from ..core.resample import FirDecimator
from . import FS
from .transmissions import FIRST_SYMBOL, LEADER, rounded, transmission

CARD = FS // SAMPLE_RATE
#: An answer comes sooner than this. A control frame missed between two others, with its own
#: leader and both turnarounds, takes longer.
ANSWER_S = .9
#: Two stations' tuning errors this far apart tell them apart.
APART_HZ = 10.
#: Longer than any Burst receiver waits for what may follow a frame.
_TAIL_S = 12


class _Recording(RollingDecoder):
    """The live receive path in longer steps, as nobody waits for an answer."""
    STEP_S = 6.0


@dataclass
class _Contact:
    calls: tuple[str, str] | None = None
    last_data: tuple | None = None
    #: The tuning errors each of the two was heard with.
    hz: tuple[list, list] = field(default_factory=lambda: ([], []))

    def by_frequency(self, hz: float | None) -> int | None:
        if hz is None or not all(self.hz):
            return None
        off = [abs(hz - float(np.median(side))) for side in self.hz]
        apart = abs(float(np.median(self.hz[0]) - np.median(self.hz[1])))
        return None if apart < APART_HZ or min(off) > apart / 4 else off.index(min(off))


class _Senders:
    """Who sent each frame, where the frames before it leave one answer."""

    def __init__(self) -> None:
        self._contacts: dict[int, _Contact] = {}
        self._last: tuple[int, int | None, float] | None = None     # session, side, end

    def place(self, start: int, f) -> tuple[tuple[str | None, str | None], int | None, str | None]:
        """The caller and the called station of the contact, which of them sent this, and how
        that is known."""
        last, self._last = self._last, None
        if f.name == 'IDFrame':
            return (f.caller, None), 0 if f.ok else None, 'callsign' if f.ok else None
        if not f.ok:
            return (None, None), None, None
        joined = last is not None and start - _LEADER_LEN - last[2] < ANSWER_S * SAMPLE_RATE
        if f.target:
            session = crc.session_id(f.caller, f.target)
            contact = self._contacts[session] = _Contact((f.caller, f.target))
            side, how = 0, 'callsign'
        else:
            session = last[0] if f.name == 'PingAck' and joined else f.session_id
            contact = self._contacts.setdefault(session, _Contact())
            side, how = self._answer(contact, session, f, last if joined else None)
        if side is not None and f.cfo_hz is not None and how != 'frequency':
            contact.hz[side].append(f.cfo_hz)
        if f.payload:
            contact.last_data = f.type, f.payload, side
        self._last = session, side, start + frame_span(f.type)
        calls = contact.calls or (None, None)
        return calls, side if contact.calls else None, how if contact.calls else None

    @staticmethod
    def _answer(contact, session, f, last) -> tuple[int | None, str | None]:
        if f.name.startswith('ConRej') or f.name == 'PingAck':
            return 1, 'frame type'
        said = []
        if (near := contact.by_frequency(f.cfo_hz)) is not None:
            said.append((near, 'frequency'))
        if last is not None and last[0] == session and last[1] is not None:
            said.append((1 - last[1], 'turn'))
        if f.payload and contact.last_data and contact.last_data[:2] == (f.type, f.payload):
            if contact.last_data[2] is not None:
                said.append((contact.last_data[2], 'repeat'))
        return said[0] if len({side for side, _ in said}) == 1 else (None, None)


def _classic(pcm: np.ndarray) -> list[tuple[int, object]]:
    """Each frame once, by its position at 12 kHz. A later reading replaces a failed one."""
    heard: dict[int, object] = {}

    def observed(at, f):
        for before in [n for n in heard if abs(n - at) < guard]:
            del heard[before]
        heard[at] = f

    guard = int(_Recording.DEDUP_S * SAMPLE_RATE)
    decoder = _Recording(Demodulator(), None, on_observed=observed)
    for at in range(0, len(pcm), FS):
        decoder.push(pcm[at:at + FS].astype(np.float32) / 32768)
        decoder.pump()
    decoder.flush()
    return sorted(heard.items())


def _burst(pcm: np.ndarray, frames) -> list[BurstHeard]:
    heard: list[BurstHeard] = []
    monitor = BurstMonitor(on_heard=heard.append)
    for at, f in frames:
        if f.ok and f.caller and f.target:
            monitor.called(f.caller, f.target, at)
        elif f.ok and f.caller:
            monitor.on_dial(f.caller)
    # The filter's own delay comes out as whole samples, so positions are the recording's.
    decimate = FirDecimator(FS, SAMPLE_RATE)
    delay = (decimate.h.size - 1) // 2 // CARD
    audio = np.concatenate([decimate.push(np.pad(pcm, (0, _TAIL_S * FS))[at:at + FS].astype(float))
                            for at in range(0, len(pcm) + _TAIL_S * FS, FS)])[delay:]
    for at in range(0, len(audio), SAMPLE_RATE):
        monitor.feed(audio[at:at + SAMPLE_RATE].astype(np.float32))
    monitor.close()
    return heard


def _classic_line(at: int, f, senders: _Senders) -> dict:
    calls, side, how = senders.place(at, f)
    about = dict(leader_ms=f.conack_timing_ms, reported_snr_db=f.pingack_sn_db,
                 reported_quality=f.pingack_quality, grid=f.grid or None, combined=f.combined or None)
    return transmission(
        'ardop', start_sample=at * CARD, end_sample=(at + frame_span(f.type)) * CARD,
        start_is=FIRST_SYMBOL, kind=f.name, frame_type=f.type,
        check=None if f.ok and f.unverified else bool(f.ok),
        payload_hex=f.payload.hex() if f.ok and f.payload else None,
        caller=calls[0], target=calls[1], sender=None if side is None else calls[side], sender_from=how,
        session=f.session_id, offset_hz=rounded(f.cfo_hz), snr_db=f.sn_db,
        quality=None if f.truncated else f.quality,
        detail={k: v for k, v in about.items() if v is not None} or None)


def _burst_line(b: BurstHeard) -> dict:
    detail = {}
    if b.words:
        detail['blocks'] = [dict(position=w.position, hex=w.payload.hex()) for w in b.words]
    if b.kind == 'data':
        detail['blocks_sent'] = b.count
    if b.encryption:
        detail['encryption'] = b.encryption
    readable = b.whole and b.words and not b.encryption
    return transmission(
        'ardop', start_sample=b.start * CARD, end_sample=None if b.end is None else b.end * CARD,
        start_is=LEADER, kind=f'burst-{b.kind}', frame_type=b.format, check=b.whole,
        payload_hex=b''.join(w.payload for w in b.words).hex() if readable else None,
        caller=b.caller or None, target=b.called or None, sender=b.sender or None,
        sender_from=b.sender_from or None, session=b.session, offset_hz=rounded(b.hz),
        snr_db=rounded(b.snr), detail=detail or None)


def read(pcm: np.ndarray) -> list[dict]:
    """A line for each transmission in 48 kHz audio, in order."""
    frames = _classic(pcm)
    bursts = _burst(pcm, frames)
    sure = [(b.start, b.end) for b in bursts if b.whole]
    sure += [(at, at + frame_span(f.type)) for at, f in frames if f.ok and not f.unverified]
    # One leader and header alone, inside a transmission that passed its check, are a part of it.
    frames = [(at, f) for at, f in frames
              if f.ok and not f.unverified or not any(a < at < b for a, b in sure)]
    senders = _Senders()
    lines = [_classic_line(at, f, senders) for at, f in frames] + [_burst_line(b) for b in bursts]
    for line in lines:
        if line['end_sample'] is not None and line['end_sample'] > len(pcm):
            line['end_sample'] = None
    return sorted(lines, key=lambda line: line['start_sample'])
