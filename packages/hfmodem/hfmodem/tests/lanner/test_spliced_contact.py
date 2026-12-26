# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A SITOR-A contact on the station with the far end's side of a rendered recording."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly

from hfmodem.core import wav
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.lanner.arqhost import SitorHost
from hfmodem.lanner.arqmodem import CYCLE
from hfmodem.lanner.identity import Identity
from hfmodem.tests.lanner.test_arqmodem import FS, Path, Station
from hfmodem.tests.splice import SplicedReplay, SplicedStation, between

pytestmark = [pytest.mark.slow, pytest.mark.realtime, pytest.mark.wall_clock]
SHIP = '32610'


def recording(path):
    """32610 as its caller heard it, the caller's own keyings, and what the caller was told."""
    a, b = Station(['12345']), Station([SHIP])
    air = Path(a, b)
    air.run(.5)
    a.modem.call(Identity.parse(SHIP))
    a.link.send('HELLO SHIP\r\n')
    a.link.over()
    assert air.run(30, lambda: b.link.state == b.link.SENDING)
    b.link.send('GOOD EVENING\r\n')
    b.link.close()
    assert air.run(30, lambda: a.ended and b.ended)
    assert (b.text, a.text) == ('HELLO SHIP\n+?', 'GOOD EVENING\n')
    heard = np.random.default_rng(1).normal(0, 1e-3, air.now + FS)
    for at, audio in b.sent:
        at += air.delay
        heard[at:at + len(audio)] += .3 * audio
    wav.write(path, resample_poly(heard, CARD_RATE_HZ, FS), CARD_RATE_HZ)
    sent = [(at, at + len(audio)) for at, audio in a.sent]
    # The simulated caller lets a cycle go by when it first hears the answer; a station does not.
    sent += [(start + CYCLE, stop + CYCLE) for (start, stop), (after, _) in zip(sent, sent[1:])
             if after - start > 1.9 * CYCLE]
    keyings = [(start / FS, stop / FS) for start, stop in sorted(sent)] + 2 * [(len(heard) / FS,) * 2]
    host = SitorHost(SimpleNamespace())
    return keyings, [line for event in a.events for line in host._lines(event)]


def test_a_contact_from_the_call_to_the_end(tmp_path):
    keyings, told = recording(tmp_path / 'ship.wav')
    tape = SplicedReplay(between(tmp_path / 'ship.wav', keyings), noise=.001)
    station = SplicedStation(tape, 'sitor', mycall='W9SSJ', host='sitor', port=0, addresses=['12345'])
    try:
        station.own()
        host = station.hosts['sitor'].server
        for line in ('CALL ' + SHIP, 'LINE HELLO SHIP', 'OVER'):
            assert host.command(line).startswith('OK')
        end = time.monotonic() + 40
        while time.monotonic() < end and 'ENDED' not in ''.join(host.log):
            time.sleep(.05)
    finally:
        station.shutdown()
    assert list(host.log) == told and 'RX GOOD EVENING\\n' in told
