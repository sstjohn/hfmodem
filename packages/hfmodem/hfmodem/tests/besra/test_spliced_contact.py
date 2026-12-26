# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""ARDOP contacts on the station with every leg of the far end cut from a recording."""

import numpy as np
import pytest

from hfhost.config import ModemConfig
from hfhost.link import open_link
from hfhost.transcript import Transcript
from hfmodem.besra.phy.demodulator import Demodulator
from hfmodem.core.resample import from_card
from hfmodem.tests import evidence
from hfmodem.tests.splice import Leg, SplicedReplay, SplicedStation, cut

pytestmark = [pytest.mark.slow, pytest.mark.realtime]
W6IDS = evidence.TREE / 'site/examples/ardop-receive/audio/witness.flac'
SESSION = 0x0d
GREETING = [(52.85, 57.6), (75.55, 80.3), (92.35, 97.05), (109.25, 114.)]


def leg(start_s, stop_s):
    return Leg(cut(W6IDS, start_s, stop_s))


def attach(station, mycall, tmp_path, bandwidth):
    ports = station.hosts['ardop'].ports
    link = open_link(ModemConfig('besra', *ports, dialect='ardop', bandwidth=str(bandwidth)), '127.0.0.1',
                     Transcript(str(tmp_path / 'host.log'), 'splice'))
    link.configure(mycall)
    link.attach()
    return link


def sent(tape):
    out = []
    for _, burst in tape.transmitted:
        audio = np.pad(from_card(burst, 12000), 2400).astype(float)
        out += [f.name for f in Demodulator(expect_session=lambda: SESSION).decode(audio) if f.ok]
    return out


@pytest.fixture
def on_tape(tmp_path):
    made = []

    def make(tape, mycall, *, bandwidth=500, burst=False):
        station = SplicedStation(tape, 'ardop', mycall=mycall, host='ardop', cmd_port=0,
                                 data_port=0, options={'burst': burst})
        made.append(station)
        station.own()
        link = attach(station, mycall, tmp_path, bandwidth)
        made.append(link)
        return link
    yield make
    for each in reversed(made):
        each.close() if hasattr(each, 'close') else each.shutdown()


def test_a_call_to_w6ids_through_its_greeting_our_turn_and_the_goodbye(on_tape):
    tape = SplicedReplay([Leg(), leg(41.55, 42.4), leg(45.85, 46.55), leg(49.4, 50.1),
                          *(leg(*span) for span in GREETING), leg(116.8, 117.5), leg(120.55, 121.25),
                          leg(133., 133.7), leg(144.8, 145.5), leg(416.05, 416.75)])
    link = on_tape(tape, 'W9SSJ')
    link.connect('W6IDS')
    assert link.wait_for('connected', 20).peer == 'W6IDS'
    greeting = link.recv(193, timeout=60)
    assert greeting.startswith(b'RMS Trimode 1.4.2.2 Welcome to the W6IDS RMS HYBRID')
    assert greeting.endswith(b'CMS via W6IDS >\r')
    link.send(b'a line for W6IDS')
    while link.queue_bytes and link.wait_for('buffer', 30):
        pass
    link.disconnect()
    link.wait_for('disconnected', 30)
    names = sent(tape)
    assert names[:3] == ['ConReq500M', 'ConReq500M', 'ConAck500']
    assert names.count('DATAACK') == 5 and 'BREAK' in names and 'DISC' in names
    assert not tape.legs


def test_w9ssj_calls_and_is_answered_greeted_and_heard(on_tape):
    tape = SplicedReplay([leg(44.9, 45.8), leg(48.75, 49.5), leg(50.15, 50.9), leg(74.9, 75.65),
                          leg(116.4, 117.1), leg(123.85, 126.5), leg(134.8, 137.4), leg(142.3, 144.8),
                          leg(152.1, 154.6)],
                         first=cut(W6IDS, 39.6, 41.6), lead_s=3.)
    link = on_tape(tape, 'W6IDS')
    link.set_listen(True)
    assert link.wait_for('connected', 20).peer == 'W9SSJ'
    link.send(b'welcome to a tape\r')
    proposal = b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;PR: 30723927\r; W6IDS DE W9SSJ\rFF\r'
    assert link.recv(len(proposal), timeout=60) == proposal
    names = sent(tape)
    assert names[0] == 'ConAck500' and names[-5:] == 5 * ['DATAACK']
    assert not tape.legs
