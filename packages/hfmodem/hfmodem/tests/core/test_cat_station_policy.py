# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Station pin holders and indirect teardown use only fake owners."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
import threading

import numpy as np
import pytest

from hfmodem.core.audio import ReplayAudio
from hfmodem.core.regulatory import centred
from hfmodem.core.rig import RigError
from hfmodem.shrike.station_io import StationInput
from hfmodem.station.arbiter import TxArbiter
from hfmodem.station.chat import Attachment
from hfmodem.station.link import ProtocolLink, RprLink, AleLink, Waveform
from hfmodem.station.process import Station
from hfmodem.tests.core.test_cat_keying_policy import Clock, radio, key  # noqa: F401 -- fixtures
from hfmodem.tests.shrike.test_station_io import Capture
from hfmodem.tests.station.test_chat_tune_ident import attachment


class Link(ProtocolLink):
    waveform = Waveform('sabir', 48000)

    def make_lane(self, depth):
        return NS()


def station(rig):
    requests = []
    st = NS(rig=rig, audio=Capture(),
        cfg=NS(declared_power_w=10, rig=NS(ptt=NS(settle_s=.145))))
    st.arbiter = NS(submit=lambda req: requests.append(req) or (req.at or 0) + len(req.audio))
    return st, requests


def test_protocol_exchange_keeps_pin_and_quiet_across_long_exchange_and_gap(radio):  # noqa: F811
    rig, cat, line, clock = radio
    st, requests = station(rig)
    link = Link(st)
    link.active = True
    link.sync_dial_pin()
    baseline = cat.queries, cat.holds
    clock.now += 45
    assert link.transmit(np.zeros(4800), at=12000) == 16800
    clock.now += .29
    assert link.transmit(np.zeros(4800), at=72000) == 76800
    assert (cat.queries, cat.holds) == baseline and rig._dial_pins == 1
    assert [r.emission.dial_hz for r in requests] == [7100000, 7100000]
    with pytest.raises(RigError, match='quiet'):
        cat.freq()
    link.active = False
    link.sync_dial_pin()
    assert not cat._intervals and rig._dial_pins == 0
    cat.frequency = 14285000
    rig.refresh_idle_dial()
    assert rig.dial() == 14285000


def test_packet_pin_unwinds_on_failed_emission(radio):  # noqa: F811
    rig, cat, line, clock = radio
    st, requests = station(rig)
    link = Link(st)
    def packet(request):
        assert rig._dial_pins == 1 and rig.dial() == 7100000
        raise ValueError('bad packet')
    link._serve_packet = packet
    with pytest.raises(ValueError, match='bad packet'):
        RprLink._serve(link, NS())
    assert rig._dial_pins == 0 and not cat._intervals


def test_ale_releases_own_pin_before_dwell_retune(radio):  # noqa: F811
    rig, cat, line, clock = radio
    st, requests = station(rig)
    st.arbiter = NS(try_hold=lambda: nullcontext(True))
    st.lanes = {}
    link = Link(st)
    link.dials = [14285000]
    link._held = lambda: False
    link.active = True
    link.sync_dial_pin()
    assert rig._dial_pins == 1
    AleLink._tune(link, 0)
    assert rig._dial_pins == 0 and rig._dial_hz == 14285000


@pytest.mark.parametrize('end', ['cancel', 'close', 'scan'])
def test_pactor_station_input_pins_contact_until_end_or_scanner_loss(radio, end):  # noqa: F811
    rig, cat, line, clock = radio
    st, requests = station(rig)
    st.arbiter = TxArbiter(st.audio, rig)
    link = NS(station=st, waveform=Waveform('pactor', 48000))
    port = StationInput(link, scannable=lambda: True)
    port.pin_dial()
    baseline = cat.queries, cat.holds
    clock.now += 45
    assert rig.dial() == 7100000 and (cat.queries, cat.holds) == baseline
    if end == 'scan':
        assert port.begin_scan_hold()
        assert port.capture_retired
    else:
        getattr(port, end)()
    assert rig._dial_pins == 0
    port.close()
    st.arbiter.close()


def test_attended_lease_retains_pin_and_cleanup_after_watchdog(radio):  # noqa: F811
    rig, cat, line, clock = radio
    line.on_outcome = line.off_outcome = 'accepted'
    audio = ReplayAudio(np.zeros(48000 * 4, np.int16))
    arb = TxArbiter(audio, rig, attended=lambda session: True)
    lease = arb.lease(protocol='voice', emission=centred(7100000, 500),
                      authority=arb.authority('human'), idle='silence').__enter__()
    try:
        assert rig._dial_pins == 1
        rig._timer.fire()
        assert lease._flight.drained.wait(20)
        assert rig._dial_pins == 0 and not rig.keyed and not rig.retired
        assert line.edges == [(1, True), (1, False)]
    finally:
        lease.__exit__(None, None, None)
        arb.close()


def test_chat_uses_logical_cat_ownership_with_unknown_or_stale_true_sense(radio):  # noqa: F811
    rig, cat, line, clock = radio
    item = Attachment.__new__(Attachment)
    item.station = NS(rig=rig)
    line.state = True
    assert item.line_state() is False
    token = key(rig)
    assert item.line_state() is True
    rig.unkey(token)
    assert item.line_state() is False


def test_chat_qsy_releases_exchange_pin_and_uses_configured_missing_read(radio):  # noqa: F811
    rig, cat, line, clock = radio
    item, events = attachment()
    item.station.rig = rig
    item.station.arbiter = TxArbiter(NS(samples=0), rig)
    st = item.station
    rig._dial_at = None
    lane = Link(st)
    lane.active = True
    lane.sync_dial_pin()
    st.lanes = {'vara': lane}
    item._authority = st.arbiter.authority('chat')
    item.runtime.transport.contact.arbiter = st.arbiter
    cat.no_read = True
    cat.set_mode = lambda *args: True
    cat.receiver_filters = lambda: (_ for _ in ()).throw(RigError('missing mode reply'))
    result = item._tune_boundary(14285000)
    assert result == dict(verified=False, atu_match_known=False)
    assert rig._dial_hz == 14285000 and rig._dial_pins == 1
    assert any('unverified' in event for event in events if isinstance(event, str))
    lane.active = False
    lane.sync_dial_pin()


def test_healthy_station_fatal_drains_generation_once_without_recovery_owner(radio, monkeypatch):  # noqa: F811
    from hfmodem.station import process
    rig, cat, line, clock = radio
    key(rig)
    line.off_outcome = 'accepted'
    rig.panic_unkey = lambda why: type(rig).panic_unkey(rig, why)
    cat.failure = None
    cat.fatal_cleanup = lambda: pytest.fail('opened a recovery owner with healthy helper')
    st = Station.__new__(Station)
    st.rig, st._driver = rig, cat
    st.cfg = NS(rig=NS(ptt=NS(backend='cat')))
    st._stop, st._poll_stop, st._own_cancel = threading.Event(), threading.Event(), threading.Event()
    st.sessions = NS(accepting=True)
    st.audio = NS(cancel_burst=lambda: None)
    st.lanes = {}
    messages = []
    monkeypatch.setattr(process, 'fatal_write', messages.append)
    monkeypatch.setattr(process.os, '_exit', lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit) as exited:
        st._finish_fatal('fatal transport consumer')
    assert exited.value.code == 1
    assert line.edges == [(1, True), (1, False)] and cat.closed
    assert b'RF=unknown' in messages[-1]


def test_station_passes_configured_dial_to_composed_rig(tmp_path, monkeypatch):
    from hfmodem.core import config
    from hfmodem.station import process
    monkeypatch.chdir(tmp_path)
    cfg = config.parse(dict(schema=1,
        station=dict(control='local', regulatory='unregulated', because='offline',
                     transmit=True, mycall='K1ABC'),
        rig=dict(model='x6100', centre_hz=14286500)), environ={})
    captured = []
    line = NS(open=lambda: None, release=lambda: None, asynchronous=True)
    driver = NS(keying_line=lambda: line, open=lambda: None, close=lambda: None)
    monkeypatch.setattr(process, 'cat_driver', lambda cfg: driver)
    def composed(**kwargs):
        captured.append(kwargs)
        return NS(arm=lambda **kwargs: None)
    monkeypatch.setattr(process, 'Rig', composed)
    st = Station(cfg)
    st.receive = False
    st.claim = NS(fd=123)
    st.open_rig()
    assert captured[0]['configured_dial_hz'] == 14285000


def test_ale_assumed_frequency_warns_while_line_mismatch_still_refuses(radio):  # noqa: F811
    from hfmodem.tests.core.fakerig import FakePtt
    rig, cat, line, clock = radio
    st, requests = station(rig)
    class Ale(AleLink):
        def __init__(self):
            ProtocolLink.__init__(self, st)
            self.dials = [14285000]
            self.modem = NS(ctl=NS(channel=0, state='CALLING', AVAILABLE='AVAILABLE'))
        def make_lane(self, depth):
            return NS()
        def transmit(self, audio, **kwargs):
            return 123
    link = Ale()
    assert link._send(np.zeros(10), link.waveform.rate) == 123
    assert any('ALE channel dial differs from assumed' in text for text in rig.advisories)
    link.release_dial_pin()
    rig.ptt = FakePtt()
    try:
        assert link._send(np.zeros(10), link.waveform.rate) == 'rig dial differs from ALE channel'
    finally:
        rig.ptt = line


@pytest.fixture
def line_radio(monkeypatch):
    from hfmodem.core.regulatory import Control, Unregulated
    from hfmodem.core.rig import Cat, Rig
    from hfmodem.tests.core.fakerig import FakePtt
    from hfmodem.tests.core.test_rig import SocketPairRig
    fake = SocketPairRig(ptt_type="None")
    monkeypatch.setattr(Cat, "_connect", lambda self, deadline: fake.connect(deadline))
    clock = Clock()
    rig = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
              profile=Unregulated(because="offline test"), control=Control.LOCAL,
              mycall="N0CALL", transmit=True, clock=clock)
    rig.arm(prove_ptt=False)
    reads = []
    freq = rig.cat.freq
    rig.cat.freq = lambda: reads.append(clock()) or freq()
    yield rig, reads, clock
    rig.close()
    fake.close()


@pytest.mark.parametrize('end', ['cancel', 'close', 'scan'])
def test_pactor_contact_on_a_line_keyed_rig_reads_the_dial_once_and_keys_on_the_pin(line_radio, end):
    # Capture a40d02: a dial read in front of every key made each connect
    # retry miss its index on a rigctld rig. The contact reads once, before
    # it keys, and its keys stand on that reading past the stale-dial age.
    rig, reads, clock = line_radio
    st, _ = station(rig)
    st.arbiter = TxArbiter(st.audio, rig)
    link = NS(station=st, waveform=Waveform('pactor', 48000))
    port = StationInput(link, scannable=lambda: True)
    port.pin_dial()
    assert len(reads) == 1 and rig._dial_pins == 1
    for burst in range(37):
        clock.now += 1.25
        at = st.audio.samples + 2000
        assert port.transmit(np.full(4800, .2, np.float32), at=at) == (at, at + 4800)
    assert rig.dial_age_s > rig.dial_max_age_s and len(reads) == 1
    assert st.arbiter.sent == 37 and not rig.keyed
    with pytest.raises(RigError, match='pinned'):
        rig.tune(14_100_000)
    if end == 'scan':
        assert port.begin_scan_hold()
    else:
        getattr(port, end)()
    assert rig._dial_pins == 0
    port.close()
    st.arbiter.close()
