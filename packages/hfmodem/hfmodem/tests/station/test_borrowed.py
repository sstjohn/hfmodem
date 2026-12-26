# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A borrowed radio put back, against a simulated FT-891."""
from types import SimpleNamespace

import pytest

from hfmodem.core.cat import YaesuCat
from hfmodem.core.regulatory import Control, Unregulated
from hfmodem.core.rig import Rig
from hfmodem.station import borrowed
from hfmodem.station.borrowed import Found
from hfmodem.tests.core.fakeyaesu import FakeYaesu, PtySerial

pytestmark = pytest.mark.posix_only("the simulated radio is a pty, and Windows has none")
BENCH = Unregulated(because="a simulated radio")
CFG = SimpleNamespace(rig=SimpleNamespace(cat='yaesu', power_clamp_w=None))
LSB = dict(zip(('FA;', 'MD0;', 'PC;'), ('FA003700000;', 'MD01;', 'PC085;')))


@pytest.fixture
def radio(monkeypatch):
    monkeypatch.setattr(borrowed, 'SETTLE_S', 0)
    fake = FakeYaesu(replies=dict(LSB))
    rig = Rig(model='ft891', cat=YaesuCat(fake.port, 'ft891', serial_factory=PtySerial), ptt=None,
              profile=BENCH, control=Control.LOCAL, transmit=False)
    rig.arm(prove_ptt=False)
    yield rig, fake
    rig.close()
    fake.close()


def sounded(rig):
    rig.tune(14_036_000 + 1500)
    rig.cat.set_mode('PKTUSB')
    rig.cat.set_power(20)


def test_the_dial_mode_and_power_come_back(radio):
    rig, fake = radio
    said, found = [], borrowed.take(rig, CFG)
    assert (found.dial_hz, found.mode, found.power_w) == (3_700_000, 'LSB', 85)
    sounded(rig)
    assert borrowed.put_back(rig, CFG, found, say=said.append)
    assert {query: fake.replies[query] for query in LSB} == LSB
    assert '3700 kHz, LSB, 85 W' in said[0]


def test_a_radio_that_will_not_go_back_is_said(radio):
    rig, fake = radio
    said, found = [], borrowed.take(rig, CFG)
    sounded(rig)
    fake.replies['FA003700000;'] = '?;'
    assert not borrowed.put_back(rig, CFG, found, say=said.append)
    assert 'RADIO NOT RESTORED: it is left on 14036 kHz, PKTUSB, 20 W, not the 3700 kHz, LSB, 85 W' in said[0]


def test_what_does_not_read_is_said_and_left(radio):
    rig, fake = radio
    fake.replies.update({'FA;': '?;', 'MD0;': '?;', 'PC;': '?;'})
    said = []
    found = borrowed.take(rig, CFG, say=said.append)
    assert found == Found() and "dial and mode and power did not read" in said[0]
    sent = len(fake.log)
    assert borrowed.put_back(rig, CFG, found, say=said.append) and len(fake.log) == sent and len(said) == 1


def test_power_lowered_by_the_clamp_is_said(radio):
    rig, fake = radio
    said, found = [], borrowed.take(rig, CFG)
    sounded(rig)
    clamped = SimpleNamespace(rig=SimpleNamespace(cat='yaesu', power_clamp_w=50))
    assert borrowed.put_back(rig, clamped, found, say=said.append) and fake.replies['PC;'] == 'PC050;'
    assert 'LSB, 50 W, not the 85 W it was found on' in said[0] and 'as it was found' not in said[0]


def test_an_interrupt_ends_it_and_goes_no_further(radio, monkeypatch):
    rig, _ = radio
    said, found = [], borrowed.take(rig, CFG)
    sounded(rig)

    def interrupted(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(rig, 'tune', interrupted)
    assert not borrowed.put_back(rig, CFG, found, say=said.append)
    assert 'RADIO NOT RESTORED' in said[0] and 'stopped before it was done' in said[0]
