# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""One end of a contact as a tape: each captured leg is heard once the station has sent its own."""
from __future__ import annotations

import tomllib
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from hfmodem.core import config, wav
from hfmodem.core.audio import ReplayAudio
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.station.process import Station
from hfmodem.tests import evidence

GAP_S = .25


@lru_cache(maxsize=1)
def _recording(path, _written):
    return wav.read(path, CARD_RATE_HZ)


@dataclass(frozen=True)
class Leg:
    """A reply starts ``gap_s`` after the station stops sending. None means silence."""
    audio: np.ndarray | None = None
    gap_s: float = GAP_S


def between(path, keyings) -> list[Leg]:
    """The far end's side of a recording: what was heard after each of our ``(start, stop)`` keyings."""
    ends = [start for start, _ in keyings[1:]]
    return [Leg(cut(path, stop, end), 0.) for (_, stop), end in zip(keyings, ends)]


def cut(path: Path | str, start_s: float, stop_s: float) -> np.ndarray:
    path = evidence.require_input(path)
    # pytest gives a passed test's temporary directory, and so this path, to the next one.
    audio = _recording(path, path.stat().st_mtime_ns)
    leg = audio[round(start_s * CARD_RATE_HZ):round(stop_s * CARD_RATE_HZ)]
    assert len(leg) == round((stop_s - start_s) * CARD_RATE_HZ), f'{path} ends before {stop_s} s'
    return np.asarray(leg, np.float32)


class SplicedReplay(ReplayAudio):
    """``first`` starts at ``lead_s`` with nothing sent, for a station that is called."""

    def __init__(self, legs, *, first=None, lead_s=1., noise=1e-4, **kw):
        super().__init__(np.zeros(0, np.float32), realtime=True, **kw)
        self.legs = deque(legs)
        self.played = 0
        self.ended = False
        self._noise, self._rng = noise, np.random.default_rng(1)
        self._leg, self._leg_at = None, 0
        if first is not None:
            self._start(first, round(lead_s * CARD_RATE_HZ))

    def _start(self, audio, at):
        self._leg, self._leg_at = np.asarray(audio, np.float32), at

    def exhausted(self):
        return self.ended

    def _advance(self, target):
        count = target - self.samples
        block = self._noise * self._rng.standard_normal(count).astype(np.float32)
        if self._leg is not None:
            lo = max(0, self._leg_at - self.samples)
            at = self.samples + lo - self._leg_at
            part = self._leg[at:at + count - lo] if lo < count else self._leg[:0]
            block[lo:lo + len(part)] += part
            if target >= self._leg_at + len(self._leg):
                self._leg = None
                self.played += 1
        self.samples_in, self._i = block, 0
        super()._advance(target)

    def finish_burst(self):
        with self._lock:
            end = super().finish_burst()
            self._leg = None        # what was left of a leg we sent over was never heard
            if self.legs:
                leg = self.legs.popleft()
                if leg.audio is not None:
                    self._start(leg.audio, end + round(leg.gap_s * CARD_RATE_HZ))
        return end


STATION = """schema = 1
[station]
mycall = "{mycall}"
control = "local"
regulatory = "unregulated"
because = "a spliced tape, no radio"
transmit = true
[rig]
model = "ft891"
centre_hz = 7101500
max_key_s = 60
[audio]
input = "tape-in"
output = "tape-out"
"""


class SplicedStation(Station):
    def __init__(self, tape, protocol, *, mycall, **options):
        cfg = config.parse(tomllib.loads(STATION.format(mycall=mycall)), environ={})
        cfg = replace(cfg, protocols={protocol: config.ProtocolConfig(enabled=True, **options)})
        super().__init__(cfg, replay=tape.samples_in)
        self.tape = tape

    def open_audio(self):
        super().open_audio()
        self.audio = self.tape
        return self.audio
