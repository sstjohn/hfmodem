# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Keying by the radio's own VOX: transmit audio is the key, and silence is the unkey.

Once a process keys this way, its transmit audio passes only while the key is down.
The time between key-down and the first sample is filled with a tone, so the radio
has switched before the transmission starts.
"""
from __future__ import annotations

import numpy as np

from . import quiet
from .ptt import VOX_DEVICE as DEVICE, Attempt, Keyer, PttError

RATE = 48000
TONE_HZ = 1500.
ONCE = ("VOX: the radio transmits while it hears audio, so silence is the only unkey; its VOX delay follows. "
        "Send no other sound to this sound card, and turn system sounds off.")

_key = None


class VoxPtt:
    """A `Ptt` whose line is the audio itself. `sense` is what we send, not what the radio does."""
    port = DEVICE
    released_low = None

    def __init__(self, *, level: float = .1, settle_s: float = .1) -> None:
        self.level, self.settle_s = level, settle_s
        self.keyed = self._lead = False
        self._phase = 0
        # From here on, so that no stream opened before `open` gets past it.
        self.open()

    def open(self) -> None:
        global _key
        _key = self

    def assert_(self, on: bool) -> None:
        if on:
            quiet.check(PttError)
        if on and not self.keyed:
            self._phase, self._lead = 0, True
        self.keyed = bool(on)

    def sense(self) -> bool:
        return self.keyed

    def release(self) -> None:
        self.assert_(False)
        self.released_low = True

    def tone(self, frames: int):
        n = np.arange(self._phase, self._phase + frames)
        self._phase += frames
        return (self.level * np.sin(2 * np.pi * TONE_HZ / RATE * n)).astype(np.float32)


def shut() -> None:
    """Pass no transmit audio: a session that may not key, on a radio that keys on sound."""
    VoxPtt()


def silent() -> bool:
    """Whether transmit audio is held back now."""
    return _key is not None and not _key.keyed


def lead(rate: float):
    """The tone that goes before a transmission played whole, or None. Once for each key-down."""
    if _key is None or not _key.keyed or not _key._lead:
        return None
    _key._lead = False
    return _key.tone(round(_key.settle_s * RATE))[::max(1, round(RATE / rate))]


def shape(output) -> None:
    """Pass a running stream's block, hold it back, or fill the time before its first sample."""
    key = _key
    if key is None:
        return
    if not key.keyed:
        output.fill(0)
    elif key._lead:
        sounding = np.flatnonzero(output.any(axis=1))
        start = int(sounding[0]) if sounding.size else len(output)
        output[:start] = key.tone(start)[:, None]
        key._lead = not sounding.size


class VoxTransport:
    place = peer = 'VOX'
    paced = False
    reads_back = True
    device = DEVICE

    def __init__(self, **kwargs) -> None:
        self._ptt = VoxPtt(**kwargs)

    def arm(self) -> None:
        self._ptt.open()

    def sense(self) -> bool:
        return self._ptt.sense()

    def drive(self, on: bool, timeout=None, *, confirm_silence=True) -> Attempt:
        self._ptt.assert_(on)
        return Attempt('confirmed', state=on, state_read=True)

    def release(self) -> bool:
        self._ptt.release()
        return self._ptt.released_low


class VoxKeyer(Keyer):
    device = DEVICE
    settled = True

    def __init__(self, log, alarm=None, *, level=.1, settle_s=.1, **kwargs) -> None:
        super().__init__(VoxTransport(level=level, settle_s=settle_s), log, alarm, **kwargs)
        log(ONCE)

    def set_lead(self, level):
        if self.transport.sense():
            raise PttError('Unkey before setting the VOX lead level.')
        self.transport._ptt.level = level
