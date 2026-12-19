# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The real station PTC endpoint stays up past listen: replay audio paced to real time, no devices."""
from dataclasses import replace
import threading
import time

import numpy as np
import pytest

from hfhost.ptc import PtcClient
from hfmodem.bbs.frontends.ptc import PtyStream
from hfmodem.contact.pchat import PtcLink
from hfmodem.core import audio, config
from hfmodem.core.band import DIAL_OFFSET_HZ
from hfmodem.station.process import Station

pytestmark = pytest.mark.posix_only("the PTC serial endpoint is a pty")

HOLD_S = 10
STATION = '''schema = 1
[station]
mycall = "N0CALL"
grid = "EN53BC"
control = "local"
regulatory = "part97"
licence = "general"
transmit = true
[rig]
model = "ftdx10"
centre_hz = 7121500
mode = "PKTUSB"
power_w = 20
[rig.ptt]
backend = "rts"
port = "{ptt}"
[audio]
input = "replay-in"
output = "replay-out"
'''


@pytest.fixture
def paced(monkeypatch):
    """Replay audio delivered at the card's real rate, as live capture is."""
    pump = audio.ReplayAudio.pump

    def at_card_rate(self, blocks=1):
        start = self.__dict__.setdefault('_paced_from', time.monotonic())
        due = int((time.monotonic() - start) * 48000)
        ready = max(0, (due - self.samples) // self.blocksize)
        if not ready:
            time.sleep(.01)
        return pump(self, min(blocks, ready))
    monkeypatch.setattr(audio.ReplayAudio, 'pump', at_card_rate)


def station(tmp_path, monkeypatch):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path / 'data'))
    path = tmp_path / 'station.toml'
    path.write_text(STATION.format(ptt=tmp_path / 'ptt'))
    cfg = config.load(path, environ={})
    protocols = {name: replace(p, enabled=False) for name, p in cfg.protocols.items()}
    protocols['pactor'] = config.ProtocolConfig(enabled=True, host='ptc')
    cfg = replace(cfg, protocols=protocols, rig=replace(cfg.rig, centre_hz=7_120_000 + DIAL_OFFSET_HZ))
    noise = (np.random.default_rng(3).standard_normal(48000 * 60) * .03).astype(np.float32)
    return Station(cfg, replay=noise, station_file=str(path))


def attach(st):
    endpoint, = st.hosts['pactor'].endpoints
    link = PtcLink(PtcClient(PtyStream(endpoint), channel=31), 'N0CALL')
    link.open(idle=True)
    return link


def hold_through_a_capture_fault(st, link):
    """Poll as the chat does for HOLD_S, with one capture fault landing mid-listen."""
    start = time.monotonic()
    faulted = False
    while time.monotonic() - start < HOLD_S:
        if not faulted and time.monotonic() - start > 1:
            st.lanes['pactor'].lane.fault(st.audio.samples + 2400, 'timestamp loss')
            faulted = True
        link.poll()
        time.sleep(.1)
    assert st.lanes['pactor'].runtime.failure is None
    assert link._state().state == 0


def test_the_in_process_ptc_outlives_listen_and_a_capture_fault(tmp_path, monkeypatch, paced, capsys):
    st = station(tmp_path, monkeypatch)
    try:
        st.own()
        link = attach(st)
        hold_through_a_capture_fault(st, link)
        # Class B, NC3Z 12-17 (39ece9ca7): a timestamp-loss resync is missed
        # air journaled on the contact's input, not a retirement of it.
        assert st.lanes['pactor'].runtime._port.xruns >= 1
        link.hang_up()
    finally:
        st.shutdown()
    assert 'PTC idle capture fault' not in capsys.readouterr().out


def test_the_standalone_station_keeps_serving_past_listen_and_a_capture_fault(tmp_path, monkeypatch, paced):
    st = station(tmp_path, monkeypatch)
    outcome = {}

    def client():
        try:
            deadline = time.monotonic() + 30
            while st.state != 'owning' and time.monotonic() < deadline:
                time.sleep(.05)
            link = attach(st)
            hold_through_a_capture_fault(st, link)
            outcome['running'] = not st._stop.is_set()
            link.hang_up()
        except BaseException as error:
            outcome['error'] = error
        finally:
            st._stop.set()
    worker = threading.Thread(target=client, daemon=True)
    worker.start()
    assert st.run() == 0
    worker.join(5)
    assert 'error' not in outcome, outcome.get('error')
    assert outcome['running']


@pytest.fixture
def startup_overflow(monkeypatch):
    """A card that flags an input overflow on its first callback, before any sample, as StationAudio
    reports one: every subscribed lane resyncs at card index 0."""
    pump = audio.ReplayAudio.pump

    def flagged(self, blocks=1):
        if not self.__dict__.get('_flagged') and self.samples == 0:
            self._flagged = True
            for lane in self._lanes:
                lane.resync(0)
        return pump(self, blocks)
    monkeypatch.setattr(audio.ReplayAudio, 'pump', flagged)


def test_a_start_up_overflow_is_no_capture_fault(tmp_path, monkeypatch, paced, startup_overflow, capsys):
    st = station(tmp_path, monkeypatch)
    try:
        st.own()
        link = attach(st)
        start = time.monotonic()
        while time.monotonic() - start < HOLD_S:
            link.poll()
            time.sleep(.1)
        assert st.lanes['pactor'].runtime.failure is None and link._state().state == 0
        assert st.lanes['pactor'].lane.resyncs == 1
        link.hang_up()
    finally:
        st.shutdown()
    assert 'capture fault' not in capsys.readouterr().out


@pytest.fixture
def card_clock(monkeypatch):
    """Our own transmission runs on the card's clock too, as a live card's does, instead of
    advancing the replay as fast as the arbiter waits on it."""
    advance = audio.ReplayAudio._advance

    def at_card_rate(self, target):
        start = self.__dict__.setdefault('_paced_from', time.monotonic())
        wait = start + target / 48000 - time.monotonic()
        if wait > 0:
            self._lock.release()
            try:
                time.sleep(wait)
            finally:
                self._lock.acquire()
        advance(self, target)
    monkeypatch.setattr(audio.ReplayAudio, '_advance', at_card_rate)


def test_our_own_id_keyed_slowly_never_holds_the_lanes_or_the_ptc(tmp_path, monkeypatch, paced, card_clock,
                                                                  capsys):
    from hfmodem.core.virtualrig import VirtualRig
    key = VirtualRig.key

    def slow(self, *args, **kw):
        time.sleep(.8)
        return key(self, *args, **kw)
    monkeypatch.setattr(VirtualRig, 'key', slow)
    st = station(tmp_path, monkeypatch)
    ticks, tick = [], st._tick

    def timed():
        tick()
        errand = st.arbiter._errand
        ticks.append((time.monotonic(), errand is not None and errand.is_alive()))
    monkeypatch.setattr(st, '_tick', timed)
    try:
        st.own()
        link = attach(st)
        start = time.monotonic()
        while time.monotonic() - start < HOLD_S:
            if not st.arbiter.identity.due and not st.audio.transmitted and time.monotonic() - start > 1:
                st.arbiter.identity.note_transmitted()
                st.arbiter.identity._last -= st.arbiter.identity.interval_s
            link.poll()
            time.sleep(.1)
        assert st.lanes['pactor'].runtime.failure is None and link._state().state == 0
        assert [len(burst) / 48000 > 4 for _, burst in st.audio.transmitted] == [True]
        link.hang_up()
    finally:
        st.shutdown()
    out = capsys.readouterr().out
    assert 'capture fault' not in out and 'station lanes held' not in out
    keyed = [at for at, identifying in ticks if identifying]
    assert keyed[-1] - keyed[0] > 4, 'the ID was in flight for its slow key and its whole CW'
    span = [at for at, _ in ticks if keyed[0] - 1 <= at <= keyed[-1] + 1]
    assert max(np.diff(span)) < .5, 'the lanes went on polling through the ID'
