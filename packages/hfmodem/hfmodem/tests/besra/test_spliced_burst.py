# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A Burst contact on the station with the far end's side of a rendered recording.

A stream is keyed by the marks its two ends drew, so a recording is only answered by the caller
that draws the recorded one."""
import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.besra.burst import wire
from hfmodem.core import wav
from hfmodem.tests.besra.test_burst import TimedAir, close, exchange, pair, run_until
from hfmodem.tests.besra.test_spliced_contact import on_tape    # noqa: F401
from hfmodem.tests.splice import SplicedReplay, between

pytestmark = [pytest.mark.slow, pytest.mark.realtime]
LINE, GREETING = b'a line for K7ABC', b'welcome to a tape\r' * 40


class Kept(TimedAir):
    def join(self, modem):
        super().join(modem)
        key, modem.kept = modem.audio_out, []

        def keep(samples):
            key(samples)
            _, start, stop, audio = self.keyed[-1]
            modem.kept.append((start, stop, audio))
        modem.audio_out = keep


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """K7ABC as W9SSJ heard it, W9SSJ's own keyings, and the mark W9SSJ drew."""
    drawn, fresh = [], wire.fresh_mark
    monkeypatch.setattr(wire, 'fresh_mark', lambda: drawn.append(fresh()) or drawn[-1])

    def make(bandwidth):
        air, a, b, ao, bo = pair(bandwidth, air=Kept())
        a.connect('K7ABC', 3)
        assert run_until(air, lambda: a.connected and b.connected, 40)
        exchange(air, a, b, ao, bo, LINE, GREETING)
        close(air, a, a, b)
        end = max(stop for _, stop, _ in a.kept + b.kept) + 12000
        heard = np.random.default_rng(2).normal(0, 30, end)
        for start, stop, audio in b.kept:
            heard[start:stop] += audio
        path = tmp_path / 'k7abc.wav'
        wav.write(path, resample_poly(heard / 32768, 4, 1), 48000)
        monkeypatch.setattr(wire, 'fresh_mark', lambda: drawn[0])
        return path, [(start / 12000, stop / 12000) for start, stop, _ in a.kept] + [
            (end / 12000, end / 12000)]
    return make


@pytest.mark.parametrize('bandwidth', [500, 1000, 2000])
def test_a_burst_contact_from_the_call_to_the_goodbye(recording, on_tape, bandwidth):  # noqa: F811
    path, keyings = recording(bandwidth)
    tape = SplicedReplay(between(path, keyings))
    link = on_tape(tape, 'W9SSJ', bandwidth=bandwidth, burst=True)
    link.connect('K7ABC')
    assert link.wait_for('connected', 20).peer == 'K7ABC'
    link.send(LINE)
    assert link.recv(len(GREETING), timeout=40) == GREETING
    link.disconnect()
    assert link.wait_for('disconnected', 30)
    assert not tape.legs
