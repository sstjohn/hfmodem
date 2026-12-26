# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A station on a recording answers the call in it."""
import time
import tomllib

import numpy as np
import pytest

from hfmodem.besra.phy.demodulator import Demodulator
from hfmodem.core import config, wav
from hfmodem.core.rates import CARD_RATE_HZ
from hfmodem.core.resample import from_card
from hfmodem.station.process import Station
from hfmodem.tests import evidence
from hfmodem.tests.besra.test_spliced_contact import attach
from hfmodem.tests.splice import STATION, cut

pytestmark = [pytest.mark.slow, pytest.mark.realtime]


def test_an_off_air_call_at_the_start_of_a_recording_is_answered(tmp_path):
    path = tmp_path / 'call.wav'
    call = cut(evidence.TREE / 'site/examples/ardop-receive/audio/witness.flac', 39.6, 41.6)
    quiet = np.random.default_rng(1).normal(0, 1e-4, 4 * CARD_RATE_HZ)
    wav.write(path, np.concatenate((quiet[:CARD_RATE_HZ // 2], call, quiet)), CARD_RATE_HZ)
    text = STATION.format(mycall='W6IDS').replace('tape-in', f'replay:{path}')
    raw = tomllib.loads(text) | {'protocols': {'ardop': {
        'enabled': True, 'host': 'ardop', 'cmd_port': 0, 'data_port': 0}}}
    station = Station(config.parse(raw, environ={}))
    try:
        station.own()
        audio = station.audio
        link = attach(station, 'W6IDS', tmp_path, 500)
        link.set_listen(True)
        end = time.monotonic() + 40
        while not audio.transmitted and time.monotonic() < end:
            time.sleep(.05)
        link.close()
    finally:
        station.shutdown()
    _, burst = audio.transmitted[0]
    frame, = Demodulator().decode(np.pad(from_card(burst, 12000), 2400).astype(float))
    assert frame.name == 'ConAck500'
