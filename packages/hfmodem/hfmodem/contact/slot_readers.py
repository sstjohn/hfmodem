# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""What the slot watch reads of ARDOP and PACTOR-1 in one slot's audio.

Each reader takes the audio `slots.Mixer` made for the VARA readers, half a second
at a time, and says what it `Found`. The decoding is the modems' own: besra's
rolling decoder and shrike's P1 unproto collector. Nothing here keys.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from ..besra import crc
from ..besra.burst.monitor import BurstMonitor
from ..besra.frame import frame as F
from ..besra.phy.demodulator import SAMPLE_RATE, Demodulator
from ..besra.radio import RollingDecoder
from ..kestrel.broadcast import Broadcast
from ..shrike import p1rx, pchat_unproto, rxfront, unproto
from .chat_heard import envelope_heard, fec_heard
from .vchat import Heard

FS = 48000
#: A frame, call or field heard again this soon is the same one repeated.
REPEAT_S = 15
#: The FEC, ID and connect frames' session: no link's.
UNCONNECTED = 0xFF
#: Packet starts of a P1 link sit on its cycle, 1.25 s or 1.4 s for a long path; those of
#: an unproto job come every 0.9886 s.
P1_CYCLES_S = (1.25, 1.4)
CYCLE_SLIP_S = .02
CYCLES = 4
CALLSIGN = re.compile(r'(?=.*\d)(?=.*[A-Z])[A-Z0-9/]{3,10}')
ENVELOPE = re.compile(rb'<\w\|[^<>]*>')
OPENER = re.compile(rb'<(?:\w(?:\|[^<>]*)?)?$')


@dataclass(frozen=True)
class Found:
    """`connect` a call to `called`; `accept`, `refuse` and `close` its answer and end;
    `link` a link's frame, which `alive` is only
    for a link already known; `text` bytes a link carried, or that
    were sent to nobody in particular when `linked` is False; `heard` a station's
    beacon, CQ or ID; `broadcast` its message; `ping`."""
    kind: str
    data: bytes = b''
    caller: str = ''
    called: str = ''
    #: The waveform a link's data came in.
    form: str = ''
    linked: bool = True
    #: Both of the link's stations have been heard keying.
    both: bool = False
    #: The link is not the one last read here.
    fresh: bool = False
    mode: str = ''
    entry: Heard | None = None
    frame: str = ''
    check: str = ''
    evidence: str = ''
    message: Broadcast | None = None


def _heard(mode, found, raw, check):
    """A beacon or CQ entry, or a broadcast, as the monitor passes it on."""
    if isinstance(found, Broadcast):
        return Found('broadcast', mode=mode, message=found)
    return Found('heard', mode=mode, entry=found, frame='beacon' if found.beacon else 'cq',
                 check=check, evidence=raw.hex())


class _Windows(RollingDecoder):
    """The modem decodes every 0.25 s to answer in time; nothing waits on the watch. The
    longest frame a 500 Hz slot holds is 4.17 s."""
    STEP_S = 3.
    OVERLAP_S = 5.


class ArdopReader:
    mode = 'ardop'

    def __init__(self):
        self._frames = []
        self.skipped = 0.
        self.session = None
        self.pair = ()
        self.called_at = self.pair_at = -1e9
        self.answered = self.data = self.acks = False
        self._last = None, -1e9
        # A slot is 750 Hz wide.
        self.burst = BurstMonitor((500,))
        self.burst_ways = set()
        self.decoder = _Windows(Demodulator(expect_session=lambda: self.session), None, resample=False,
                                on_observed=lambda at, frame: self._frames.append((at / SAMPLE_RATE + self.skipped, frame)))

    def feed(self, y):
        # The mix holds nothing above 1900 Hz.
        audio = np.clip(y[::FS // SAMPLE_RATE] * 32767, -32768, 32767)
        self.decoder.push(audio)
        self.decoder.pump()
        frames, self._frames = self._frames, []
        out = [found for at, frame in frames for found in self._frame(at, frame)]
        return out + [found for told in self.burst.feed(audio) for found in self._told(told)]

    def _told(self, told):
        if told.kind == 'offer':
            self.pair_at = told.at / SAMPLE_RATE
            if (told.caller, told.called) == self.pair:
                return [Found('alive')]
            self._join(crc.session_id(told.caller, told.called), (told.caller, told.called))
            return [Found('connect', caller=told.caller, called=told.called, fresh=True)]
        if told.kind in ('link', 'midway'):
            fresh = (told.caller, told.called) != self.pair or not told.caller
            self.burst_ways, self.pair = set(), (told.caller, told.called)
            return [Found('accept' if told.kind == 'link' else 'link', form='Burst', fresh=fresh)]
        if told.kind in ('closed', 'aborted'):
            return [Found('close')]
        if told.kind not in ('data', 'encrypted'):
            return []
        self.burst_ways.add(told.sender)
        both = len(self.burst_ways - {''}) == 2
        if told.kind == 'encrypted':
            return [Found('link', form='Burst', both=both)]
        return [Found('text', told.data, form='Burst', both=both)]

    def skip(self, n):
        """`n` samples were not read."""
        self.skipped += n / FS
        self.burst.skip(n // (FS // SAMPLE_RATE))

    def _join(self, session, pair=()):
        self.session, self.pair = session, pair
        self.answered = self.data = self.acks = False

    def _frame(self, at, frame):
        name = frame.name
        if frame.header_only:
            return []
        ours = frame.session_id == self.session
        if F.FRAMES[frame.type].k >= 16:
            return self._data(at, frame, ours)
        if not frame.ok:
            return []
        if name.startswith('ConReq'):
            pair = frame.caller, frame.target
            repeat = pair == self.pair and at - self.pair_at < REPEAT_S
            self.pair_at = at
            if repeat:
                return [Found('alive')]
            self._join(crc.session_id(*pair), pair)
            return [Found('connect', caller=pair[0], called=pair[1], fresh=True)]
        if name == 'IDFrame':
            entry = Heard(0, frame.caller, None, 500, None, 0., beacon=True, grid=(frame.grid or '').upper())
            return [Found('heard', mode=self.mode, entry=entry, frame='id', check='RS decoded',
                          evidence=frame.caller)]
        if name == 'Ping':
            return [Found('ping', caller=frame.caller, called=frame.target)]
        # Ten tones are all there is of a bare control frame: only the link's own count.
        if not ours:
            return []
        if name.startswith('ConAck'):
            first, self.answered, self.acks = not self.answered, True, True
            return [Found('accept' if first else 'alive', both=self.data)]
        if name.startswith('ConRej'):
            return [Found('refuse', form='busy' if name == 'ConRejBusy' else 'bandwidth')]
        if name in ('DISC', 'END'):
            return [Found('close')]
        self.acks |= name in ('DATAACK', 'DATANAK')
        return [Found('alive', both=self.data and self.acks)]

    def _data(self, at, frame, ours):
        if not frame.ok:
            return [Found('alive')] if ours else []
        key = frame.type, frame.session_id, frame.payload
        (last, before), self._last = self._last, (key, at)
        repeat = key == last and at - before < REPEAT_S
        form = frame.name.rpartition('.')[0]
        if frame.session_id == UNCONNECTED:
            if repeat:
                return []
            found = fec_heard(frame.payload, 0.)
            return [Found('text', frame.payload, form=form, linked=False) if found is None
                    else _heard(self.mode, found, frame.payload, 'FEC decoded')]
        if not ours:
            self._join(frame.session_id)
        self.data = True
        if repeat:
            return [Found('alive', both=self.acks)]
        return [Found('text', frame.payload, form=form, both=self.acks, fresh=not ours)]


class PactorReader:
    """P1 calls, links and unproto. A call names only the station called."""
    mode = 'pactor'

    def __init__(self):
        self.collector = unproto.Collector(fs=FS)
        self.samples = 0
        self.audio = np.empty(0)
        self.calls = {}
        self.field = None
        self.linked = False
        self.held = b''

    def feed(self, y):
        out = self._call(y)
        events = self.collector.push(y, self.samples)
        self.samples += len(y)
        for event in events:
            if event.kind == 'observation':
                out += self._field(event.observation)
            elif event.kind == 'text':
                out += self._text(event.data, f'{event.observation.baud} Bd')
            elif event.kind == 'gap':
                out += self._flush()
        return out

    def skip(self, n):
        self.samples += n

    def _call(self, y):
        self.audio = np.concatenate((self.audio, y))[-2 * FS:]
        if len(self.audio) < 2 * FS or not rxfront.fsk_present(self.audio):
            return []
        call = p1rx.decode_connect(self.audio)
        if call is None or not CALLSIGN.fullmatch(call.callsign):
            return []
        now = self.samples / FS
        before, self.calls[call.callsign] = self.calls.get(call.callsign, -1e9), now
        return [Found('alive' if now - before < REPEAT_S else 'connect', called=call.callsign,
                      fresh=now - before >= REPEAT_S)]

    def _field(self, field):
        before, self.field = self.field, field
        if before is not None:
            apart = (field.first_sample - before.first_sample) / FS
            cycled = any(abs(apart - n * cycle) < CYCLE_SLIP_S for cycle in P1_CYCLES_S
                         for n in range(1, CYCLES + 1))
            self.linked = cycled or self.linked and apart > CYCLES * max(P1_CYCLES_S) and apart < 60
        if not self.linked:
            return []
        return [Found('close' if field.status & 0x80 else 'link')]

    def _text(self, data, form):
        if self.linked:
            return self._flush() + [Found('text', data, form=form)]
        self.held += data
        out, at = [], 0
        for match in ENVELOPE.finditer(self.held):
            message = pchat_unproto.parse(match[0], 0, 0)
            found = envelope_heard(message, 0.) if message is not None else None
            if found is None:
                continue
            out += self._loose(self.held[at:match.start()])
            out.append(_heard(self.mode, found, match[0], 'application check valid'))
            at = match.end()
        self.held = self.held[at:]
        # An envelope still arriving waits for its end; anything else is said as it comes.
        if len(self.held) > 4096 or not OPENER.search(self.held):
            out += self._flush()
        return out

    def _loose(self, data):
        return [Found('text', data, linked=False)] if data.strip() else []

    def _flush(self):
        held, self.held = self.held, b''
        return self._loose(held)


READERS = {reader.mode: reader for reader in (ArdopReader, PactorReader)}
