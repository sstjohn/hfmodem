# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A computer late in reading the sound card, on a stand-in card that runs in real time."""
from types import SimpleNamespace as NS
import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("hfmodem.core._dsp")

from hfmodem.core import audio
from hfmodem.core.regulatory import Control, Unregulated
from hfmodem.core.rig import Rig
from hfmodem.station.arbiter import TxArbiter
from hfmodem.station.link import KestrelLink, OspreyLink, ProtocolLink, Waveform
from hfmodem.tests.core.fakerig import FakePtt
from hfmodem.tests.core.test_audio_io import _native_host
from hfmodem.tests.station.test_reconnect import RadioCat


class Mercury(ProtocolLink):
    waveform = Waveform("mercury", 48000, "500")
    emit = OspreyLink.emit


class Vara(ProtocolLink):
    waveform = Waveform("vara", 48000, "500")
    answer_wait_s = KestrelLink.answer_wait_s


class Reader:
    """A lane that keeps the station's reader for `hold` seconds, once."""

    hold = 0

    def push(self, block):
        hold, self.hold = self.hold, 0
        if hold:
            time.sleep(hold)

    def push_tx(self, n0, pcm):
        pass

    def flush_to(self, index):
        pass


@pytest.fixture
def station(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", _native_host())
    card = audio.StationAudio(input_device="card", output_device="card", blocksize=128)
    reader = card.subscribe(Reader())
    card.open()
    card._stream.active = True
    line = FakePtt()
    rig = Rig(model="ftdx10", cat=RadioCat(NS(here=True, dial=7_100_000, mode="PKTUSB", tx="0")), ptt=line, control=Control.LOCAL, mycall="N0CALL", transmit=True,
              profile=Unregulated(because="unit test, no radio present"))
    rig._armed, rig.line_state = True, "low"
    rig.dial()
    arbiter = TxArbiter(card, rig)
    lags = []
    key = rig.key
    rig.key = lambda *a, **kw: (lags.append(card._reader_lag()), key(*a, **kw))[1]
    yield NS(audio=card, reader=reader, line=line, rig=rig, arbiter=arbiter, reconnect=None, lags=lags,
             cfg=NS(declared_power_w=10, rig=NS(ptt=NS(settle_s=.01))))
    rig._cancel_watchdog()
    card.close()


def late(station, by):
    station.reader.hold = by
    deadline = time.monotonic() + 5
    while station.audio._reader_lag() <= audio.READER_STALL_S:
        assert time.monotonic() < deadline
        time.sleep(.005)


BURST = np.full(4800, .1, np.float32)


def test_a_transmission_waits_for_a_late_reader_and_goes_out(station):
    station.arbiter.claim_contact("mercury")
    late(station, 1.)
    end, reason = Mercury(station).emit(BURST, 500, None, True, None)
    assert reason is None and end <= station.audio.sample_now()
    assert station.lags and station.lags[0] < audio.READER_STALL_S
    assert station.line.calls[-2:] == ["assert up", "assert down"]
    station.audio.alive()


@pytest.mark.wall_clock
def test_a_reader_late_in_the_middle_of_a_burst_does_not_cut_it(station):
    station.arbiter.claim_contact("mercury")
    done = []
    link = Mercury(station)
    sending = threading.Thread(target=lambda: done.append(link.transmit(np.full(48000, .1, np.float32))))
    began = time.monotonic()
    sending.start()
    time.sleep(.3)
    late(station, .5)
    sending.join(10)
    assert isinstance(done[0], int) and time.monotonic() - began >= 1
    assert not station.line.line
    station.audio.alive()
    assert isinstance(link.transmit(BURST), int)


@pytest.mark.parametrize("latest_s, link_type", [(.2, Mercury), (None, Vara)])
def test_an_answer_whose_time_passes_is_left_to_the_repeat(station, latest_s, link_type):
    link = link_type(station)
    station.arbiter.claim_contact(link.waveform.name)
    late(station, 1.5)
    if latest_s is None:
        end = link.transmit(BURST, responding=True)
    else:
        latest = int(station.audio.sample_now() + latest_s * 48000)
        end, _ = link.emit(BURST, 500, latest, True, None)
    assert isinstance(end, int) and "assert up" not in station.line.calls
    time.sleep(1.2)
    assert isinstance(link.transmit(BURST, responding=True), int)
    assert station.line.calls[-2:] == ["assert up", "assert down"]


@pytest.mark.wall_clock
def test_a_scheduled_burst_is_skipped_at_its_own_time(station):
    link = Mercury(station)
    late(station, 1.5)
    began = time.monotonic()
    assert link.transmit(BURST, at=int(station.audio.sample_now()) + 9600) is None
    assert time.monotonic() - began < .5
    assert station.arbiter.dropped_late == 1 and "assert up" not in station.line.calls


def test_a_reader_that_does_not_come_back_ends_it_unkeyed(station, monkeypatch):
    monkeypatch.setattr(audio, "READER_LOST_S", .5)
    station.arbiter.claim_contact("mercury")
    late(station, 2.)
    with pytest.raises(audio.AudioError, match=r"^the computer fell 0\.\d s behind the sound card$"):
        Mercury(station).transmit(BURST)
    assert "assert up" not in station.line.calls
