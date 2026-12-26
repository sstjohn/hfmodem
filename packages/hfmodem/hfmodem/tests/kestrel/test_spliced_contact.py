# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A VARA contact through the station's host ports with the gateway's side cut from a recording."""
import pytest

from hfhost.config import ModemConfig
from hfhost.link import open_link
from hfhost.transcript import Transcript
from hfmodem.tests import evidence
from hfmodem.tests.splice import SplicedReplay, SplicedStation, between

pytestmark = [pytest.mark.slow, pytest.mark.realtime]
N5TW = evidence.TREE / 'site/examples/vara-receive'
KEYED = [(30.97, 32.815), (34.065, 38.52), (39.365, 40.14), (44.81, 45.595), (50.28, 51.055), (55.75, 56.315),
         (57.19, 61.655)]


def test_n5tw_answers_greets_and_hands_us_the_turn(tmp_path):
    tape = SplicedReplay(between(N5TW / 'audio/receiver.flac', KEYED))
    station = SplicedStation(tape, 'vara', mycall='W9SSJ', host='vara', cmd_port=0, data_port=0)
    try:
        station.own()
        link = open_link(ModemConfig('kestrel', *station.hosts['vara'].ports, bandwidth='2300'), '127.0.0.1',
                         Transcript(str(tmp_path / 'host.log'), 'splice'))
        link.configure('W9SSJ')
        link.attach()
        link.connect('N5TW')
        assert link.wait_for('connected', 25).peer == 'N5TW'
        greeting = b''
        while not greeting.endswith(b'>\r'):
            greeting += link.recv(1, timeout=20)
        link.close()
    finally:
        station.shutdown()
    assert greeting.startswith(b'RMS Trimode 1.4.3.1\r\nW9SSJ has 1440 daily minutes remaining with N5TW')
    assert greeting.endswith(b'CMS via N5TW >\r')
