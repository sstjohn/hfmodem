# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The arbiter's policy, which is five rules and no knobs.

Each one corresponds to something that has gone wrong on this station or to a
mistake a priority scheme makes by default. None of it needs a radio.
"""
from __future__ import annotations

import threading
import time
from contextlib import nullcontext, suppress
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.contact.chat_channels import MODES
from hfmodem.core import config, cwid
from hfmodem.core.identification import identifies
from hfmodem.core.audio import BurstInvalidated, ReplayAudio, TxStream, arm_notice
from hfmodem.core.operations import LeaseTimeout, ResourceClosed
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.core.rig import Cat, Rig
from hfmodem.station.arbiter import LIVE, Identity, MissedIndex, Refused, TxArbiter, TxRequest, longest_burst_s, RequestState
from hfmodem.station.link import LINKS
from hfmodem.station.process import Station
from hfmodem.tests.core.fakerig import FakePtt
from hfmodem.tests.core.test_rig import SocketPairRig
from hfmodem.tests.timing import within
from hfhost.waits import sleep_until

BENCH = Unregulated(because="unit test, no radio")


@pytest.fixture
def rig(monkeypatch):
    fake = SocketPairRig(ptt_type="None")
    monkeypatch.setattr(Cat, "_connect", lambda self, deadline: fake.connect(deadline))
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
            profile=BENCH, control=Control.LOCAL, mycall="N0CALL", transmit=True)
    # Establish the confirmed-low line and timestamped dial used by key().
    r.arm(prove_ptt=False)
    yield r
    r.close()
    fake.close()


@pytest.fixture
def arb(rig):
    audio = ReplayAudio(np.zeros(48000 * 4, np.int16))
    return TxArbiter(audio, rig, identity=Identity("N0CALL", interval_s=600.0))


def req(**kw) -> TxRequest:
    kw.setdefault("priority", LIVE)
    kw.setdefault("seq", 1)
    kw.setdefault("protocol", "vara")
    kw.setdefault("audio", np.zeros(4800, np.float32))
    kw.setdefault("emission", centred(7_100_000, 500.0))
    return TxRequest(**kw)


def test_a_burst_goes_out_and_the_lanes_are_advanced_past_it(arb):
    end = arb.submit(req(at=1000))
    assert end == 1000 + 4800
    assert arb.sent == 1


def test_a_late_burst_is_dropped_rather_than_sent(arb):
    """A cycle that overran is absorbed, instead of displacing every cycle after
    it — shrike's take_until discipline applied to transmit."""
    arb.audio.samples = 50_000
    with pytest.raises(MissedIndex, match="has passed") as missed:
        arb.submit(req(at=1000))
    assert missed.value.shortfall == 49_000
    assert arb.dropped_late == 1 and arb.sent == 0


def test_output_notice_cannot_move_a_scheduled_burst_after_policy_admission(arb, monkeypatch):
    keys, notices, cancels = [], [], []
    arm = arb.audio.arm_burst
    cancel = arb.audio.cancel_burst

    def late_arm(audio, at):
        return arm(audio, at=at + 384)

    def cancelled():
        cancels.append(True)
        cancel()

    monkeypatch.setattr(arb.audio, 'arm_burst', late_arm)
    monkeypatch.setattr(arb.audio, 'cancel_burst', cancelled)
    monkeypatch.setattr(arb.rig, 'key', lambda *a, **kw: keys.append(True))
    with pytest.raises(MissedIndex, match='output cannot meet card index 1000') as missed:
        arb.submit(req(at=1000, on_ptt=notices.append))
    assert missed.value.shortfall == 384
    assert cancels == [True]
    assert not keys and not notices and not arb.audio.transmitted
    assert arb.dropped_late == 1 and arb.sent == 0


def test_ungridded_burst_still_uses_the_outputs_available_index(arb, monkeypatch):
    arm = arb.audio.arm_burst
    monkeypatch.setattr(arb.audio, 'arm_burst',
                        lambda audio, at: arm(audio, at=at + 384))
    assert arb.submit(req()) == 384 + 4800
    assert arb.dropped_late == 0 and arb.sent == 1


@pytest.mark.parametrize('changed_at', ['arm', 'admit', 'reserved-admit'])
def test_another_lane_becoming_active_before_key_cancels_admitted_output(arb, monkeypatch,
                                                                      changed_at):
    owners, keys, notices, cancels = [], [], [], []
    arb.active_protocols = lambda: tuple(owners)
    arm, key, cancel = arb.audio.arm_burst, arb.rig.key, arb.audio.cancel_burst

    def armed(audio, at):
        result = arm(audio, at=at)
        if changed_at == 'arm':
            owners.append('pactor')
        return result

    def admit():
        if changed_at in ('admit', 'reserved-admit'):
            owners.append('pactor')

    def keyed(*args, **options):
        keys.append(True)
        return key(*args, **options)

    def cancelled():
        cancels.append(True)
        cancel()

    monkeypatch.setattr(arb.audio, 'arm_burst', armed)
    monkeypatch.setattr(arb.audio, 'cancel_burst', cancelled)
    monkeypatch.setattr(arb.rig, 'key', keyed)
    before = arb.transmit_history()
    options = (dict(lead_s=.02, state=RequestState()) if changed_at == 'reserved-admit' else {})
    request = req(at=None if changed_at == 'reserved-admit' else 1000,
                  admit=admit, on_ptt=notices.append, **options)
    if changed_at == 'reserved-admit':
        result = arb.submit_result(request)
        assert result.outcome == 'refused', result
        assert 'station link active on pactor' in result.reason
    else:
        with pytest.raises(Refused, match='station link active on pactor'):
            arb.submit(request)
    assert not keys and not notices and not arb.rig.keyed
    assert cancels == [True] and not arb.audio.transmitted
    assert arb.sent == 0 and arb.transmit_history() == before


def test_sample_zero_is_an_explicit_transmission_deadline(arb, monkeypatch):
    # Nonzero settle must not turn at=0 into an ungridded request.
    starts = []
    arm = arb.audio.arm_burst
    monkeypatch.setattr(arb.audio, 'arm_burst',
                        lambda audio, at: starts.append(at) or arm(audio, at=at))
    assert arb.submit(req(at=0, settle_s=.04)) == 4800
    assert starts == [0]


def test_over_long_audio_is_refused_before_keying_not_truncated(arb):
    """A clipped transmission is the worse artefact."""
    long = np.zeros(48000 * 60, np.float32)
    with pytest.raises(Refused, match="Refused rather than truncated"):
        arb.submit(req(audio=long, at=1000))
    assert arb.sent == 0


def test_an_undescribed_emission_is_refused(arb):
    """The rig will not key without a checked emission, so the arbiter will not
    ask it to."""
    with pytest.raises(Refused, match="no emission described"):
        arb.submit(req(emission=None, at=1000))


def test_identification_blocks_traffic_rather_than_queueing_behind_it(arb):
    """A priority scheme starves exactly the station that is busiest, which is the
    one most likely to owe a callsign. So this is an interlock, not a request."""
    arb.identity.note_transmitted()
    arb.identity._last -= 10_000          # overdue
    assert arb.identity.due
    with pytest.raises(Refused, match="identification is due"):
        arb.submit(req(at=1000))
    arb.identify(centred(7_100_000, 500.0))
    assert not arb.identity.due
    arb.submit(req(at=int(arb.audio.samples) + 100))
    assert arb.sent == 2, "traffic did not resume after the callsign went out"


@pytest.mark.parametrize('launcher', [False, True])
def test_due_identification_defers_only_launcher_requests(arb, launcher):
    station = Station(config.StationConfig(station=config.Station(transmit=True, mycall='N0CALL'),
                                           rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}),
                      ownership_preflight=not launcher)
    station.audio, station.rig = arb.audio, arb.rig
    station.build_arbiter()
    arb = station.arbiter
    arb.identity.note_transmitted()
    arb.identity._last -= 10_000
    request = req(protocol='rpr', state=RequestState())
    try:
        result = arb.submit_result(request)
        assert result.outcome == ('deferred' if launcher else 'refused')
        assert result.reason == 'rpr: identification is due'
        assert result.state == 'waiting' and not arb.audio.transmitted
        invalid = arb.submit_result(req(protocol='rpr', emission=None))
        assert invalid.outcome == 'refused' and invalid.reason == 'rpr: no emission described'
        station._identify_if_due()
        station.arbiter._errand.join(30)
        assert not arb.identity.due and arb.sent == 1
        result = arb.submit_result(request)
        assert (result.outcome, result.state) == ('sent', 'committed')
        assert arb.sent == 2
    finally:
        arb.close()


def test_the_arbiter_does_not_judge_channel_occupancy(arb):
    """Listening before transmitting is the operator's duty, served by the tools
    that consult `core.busy`. The arbiter once claimed to gate errands on it, but
    the receive window it judged was a stub returning no samples, so the gate
    read every channel as clear behind comments promising protection — worse
    than no gate, because an operator who read them could rely on it."""
    assert not hasattr(arb, "check_busy")
    assert not hasattr(arb, "_channel_busy")


def test_disabling_one_protocol_leaves_the_others_running(arb):
    """The property four processes gave for free and one has to build."""
    arb.disable("vara", "wedged")
    with pytest.raises(Refused, match="disabled"):
        arb.submit(req(protocol="vara", at=1000))
    arb.submit(req(protocol="pactor", at=1000))
    assert arb.sent == 1


def test_a_rig_refusal_becomes_a_refusal_and_leaves_nothing_armed(rig):
    audio = ReplayAudio(np.zeros(48000, np.int16))
    a = TxArbiter(audio, rig, identity=None)
    rig.transmit = False
    with pytest.raises(Refused, match="transmit is disabled"):
        a.submit(req(at=1000))
    assert a.sent == 0
    assert a.audio.transmitted == [], "a refused burst was still recorded as sent"


# --- the station ------------------------------------------------------------

def test_a_receive_only_station_opens_no_cat_port_and_holds_no_line(tmp_path):
    """transmit = false is a hard interlock, so the radio is never touched — which
    is cheaper than an interlock that has to be right in five places."""
    cfg = config.load(_repo() / "examples" / "replay.toml")
    st = Station(cfg, replay=np.zeros(4800, np.int16))
    st.open_audio()
    from hfmodem.core.virtualrig import VirtualRig
    assert isinstance(st.open_rig(), VirtualRig)
    assert st.rig.cat is st.rig.ptt is None
    assert not st.rig.transmit and st.arbiter is None
    st.shutdown()


def test_the_station_says_when_it_is_automatically_controlled(tmp_path):
    """And says nothing under local control, where the automatic setting is absent — the
    shipped example is local, so asserting the note appears for it was wrong."""
    import tomllib
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["audio"]["capture_dir"] = str(tmp_path)

    st = Station(config.parse(raw), replay=np.zeros(4800, np.int16))
    st.open_audio()
    assert "profile uses automatic control" not in st.describe()
    st.shutdown()

    raw["station"]["control"] = "automatic"
    st = Station(config.parse(raw), replay=np.zeros(4800, np.int16))
    st.open_audio()
    assert "profile uses automatic control" in st.describe()
    st.shutdown()


def test_a_station_with_nothing_enabled_refuses_to_run(tmp_path):
    import tomllib
    raw = tomllib.loads((_repo() / "examples" / "replay.toml").read_text())
    for p in raw["protocols"].values():
        p["enabled"] = False
    st = Station(config.parse(raw), replay=np.zeros(4800, np.int16))
    assert st.run() == 2


def _repo():
    from pathlib import Path
    return Path(__file__).resolve().parents[5]


def test_a_protocol_that_composes_at_its_own_rate_reaches_the_card_at_the_cards(arb):
    """ARDOP works at 12 kHz in int16 and the card plays 48 kHz float.

    Armed as composed, a 1.75 s frame goes out in 0.44 s with every tone two
    octaves high — 1500 Hz landing at 6000, outside the passband the emission gate
    checked a moment earlier. The gate cannot catch it: it is handed the
    waveform's declared band, never the samples. Nothing else caught it because no
    test here had ever transmitted at anything but the card rate.
    """
    from hfmodem.core.rates import CARD_RATE_HZ
    tone = (np.sin(2 * np.pi * 1500 * np.arange(21000) / 12000) * 27000).astype(np.int16)
    arb.submit(req(protocol="ardop", audio=tone, rate=12000))
    _, sent = arb.audio.transmitted[-1]
    assert abs(len(sent) / CARD_RATE_HZ - tone.size / 12000) < 0.01, (
        f"{tone.size / 12000:.2f} s composed, {len(sent) / CARD_RATE_HZ:.2f} s emitted")
    spec = np.abs(np.fft.rfft(np.asarray(sent, float)))
    peak = float(np.fft.rfftfreq(len(sent), 1 / CARD_RATE_HZ)[int(np.argmax(spec))])
    assert abs(peak - 1500) < 20, f"1500 Hz composed, {peak:.0f} Hz emitted"
    assert np.abs(sent).max() <= 1.0, f"card scale is [-1, 1]; peak {np.abs(sent).max()}"


def test_every_burst_leaves_at_the_configured_drive(arb):
    """sabir hands over a peak of 1.415 and the card rails at 1.0, so without
    this every sabir transmission clips — and ALC on a squared-off OFDM peak
    splatters across the band. The four protocols also disagree about level by
    more than a factor of two, so an operator setting the rig's input gain
    against one would be overdriving on the next."""
    arb.drive = 0.6
    for name, audio, rate in (
        ("sabir", np.sin(2 * np.pi * 1000 * np.arange(9600) / 48000) * 1.415, 48000),
        ("ardop", (np.sin(2 * np.pi * 1500 * np.arange(2400) / 12000) * 27000
                   ).astype(np.int16), 12000),
        ("ident", np.sin(2 * np.pi * 800 * np.arange(9600) / 48000) * 0.5, 48000),
    ):
        arb.submit(req(protocol=name, audio=audio, rate=rate))
        _, sent = arb.audio.transmitted[-1]
        peak = float(np.abs(sent).max())
        assert abs(peak - 0.6) < 0.01, f"{name} left at {peak:.3f}, not 0.600"


@pytest.mark.parametrize('gain', [0., .1, .25, 1.])
def test_host_gain_survives_renderer_normalization(arb, gain):
    arb.drive = .6
    # A renderer may already apply its host control, or choose another scale.
    # The station's normalization must preserve the declared relative gain.
    for peak in (.01, .9, 27000):
        arb.submit(req(audio=np.array([-peak, 0, peak]), gain=gain))
        assert np.max(np.abs(arb.audio.transmitted[-1][1])) == pytest.approx(.6*gain)


@pytest.mark.parametrize('gain', [-.01, 1.01, float('nan'), float('inf')])
def test_invalid_gain_is_refused_before_publication_and_keying(arb, gain):
    with pytest.raises(Refused, match='gain'):
        arb.submit(req(audio=np.ones(48), gain=gain))
    assert not arb.audio.transmitted and not arb.rig.keyed


def test_ardop_drivelevel_reaches_the_recorded_station_output(arb, monkeypatch):
    from types import SimpleNamespace
    from hfmodem.besra.host.server import HostServer
    from hfmodem.station.link import BesraLink
    monkeypatch.setattr('hfmodem.besra.arq.modem.modulator.render_frame',
                        lambda *a, **kw: np.array([-10000, 0, 10000], dtype='<i2'))
    station = SimpleNamespace(audio=arb.audio, rig=arb.rig, arbiter=arb,
                              cfg=SimpleNamespace(declared_power_w=1, rig=SimpleNamespace(
                                  power_w=1, max_key_s=30., ptt=SimpleNamespace(settle_s=0))))
    link = BesraLink(station)
    host = HostServer(link.modem, control_port=0, data_port=0, quiet=True)
    events = []
    host._send_cmd = events.append
    host._send_data = lambda *args: None
    link.modem.start(host)
    try:
        host._dispatch('MYCALL W9SSJ')
        for gain in (100, 25, 0):
            host._dispatch(f'DRIVELEVEL {gain}')
            host._dispatch('SENDID')
            assert events[-1] == 'SENDID'
            assert np.max(np.abs(arb.audio.transmitted[-1][1])) == pytest.approx(.6*gain/100)
    finally:
        link.stop()


def test_the_drive_knob_is_the_one_in_the_config(tmp_path):
    """It was declared in `[audio]` and read by nothing, so an operator could set
    it, watch nothing change, and reasonably conclude the level was fine."""
    import tomllib
    from hfmodem.core import config
    from hfmodem.station.process import Station
    raw = tomllib.loads((_repo() / "examples" / "station.toml").read_text())
    raw["audio"]["tx_drive"] = 0.35
    raw["audio"]["capture_dir"] = str(tmp_path)
    st = Station(config.parse(raw), replay=np.zeros(4800, np.int16))
    st.open_audio()
    st.arbiter = TxArbiter(st.audio, None, drive=st.cfg.audio.tx_drive)
    try:
        assert st.arbiter.drive == 0.35
    finally:
        st.shutdown()


class Card:
    def __init__(self, lat=1152, tx=960):
        self.lat, self.tx_latency_n = lat, tx
        self.loop_lat = lat + tx
        self.samples = self.n = 10000
        self.blocksize = 128
        self.edges = []
        self.pending = self.raw = None
        self.reserved = False
        self.finished = self.cancelled = 0
        self.bad = False
        self.wait_entered = threading.Event()
        self.wait_gate = None
        self.cancel_gate = None

    def sample_now(self):
        return self.n

    def alive(self):
        pass

    def check_callbacks(self):
        if self.bad:
            raise BurstInvalidated("callbacks stopped")

    def dac_frame_at(self, timestamp):
        return self.n - self.lat + (timestamp - time.monotonic()) * 48000

    def arm_burst(self, samples, at):
        self.reserved = False
        at = max(at, self.samples + self.lat + 3 * self.blocksize)
        self.pending = samples, at
        return at

    def reserve_burst(self, samples, at, deadline):
        self.reserved = True
        actual = max(at, self.samples + self.loop_lat + 3 * self.blocksize)
        self.pending = samples, actual
        assert actual - self.tx_latency_n + len(samples) + 4800 <= deadline
        return actual

    def wait_until_dac(self, frame, **kw):
        self.edges.append(frame)
        if len(self.edges) == 2 and self.wait_gate is not None:
            self.wait_entered.set()
            while not self.wait_gate.wait(0.002):
                if kw['cancelled']():
                    raise BurstInvalidated("cancelled")
        if kw.get('cancelled', lambda: False)():
            raise BurstInvalidated("cancelled")
        self.n = max(self.n, frame + self.lat)

    def wait_until(self, index, **kw):
        self.n = max(self.n, index)

    def finish_burst(self):
        self.finished += 1
        end = self.pending[1] + len(self.pending[0]) if self.pending else (
            self.raw.end if self.raw else self.n)
        if self.pending and not self.reserved:
            end += self.tx_latency_n
        self.pending = self.raw = None
        return end

    def cancel_burst(self):
        if self.cancel_gate is not None:
            self.cancel_gate.wait(30)
        self.cancelled += 1
        self.pending = self.raw = None

    def arm_stream(self, at, capacity):
        self.raw = TxStream(at, capacity)
        return self.raw

    def emit(self):
        raw = self.raw
        data = raw._read(raw.queued)
        if len(data):
            raw._emitted(len(data), max(self.n, raw.at))
        self.n = max(self.n, raw.end)


def test_a_key_the_rig_refused_and_fenced_does_not_end_the_station(arb, monkeypatch):
    rig = arb.rig
    drive = rig.ptt.assert_
    def overtaken(on):
        if on:
            rig.unkey()
        drive(on)
    monkeypatch.setattr(rig.ptt, 'assert_', overtaken)
    monkeypatch.setattr(rig.ptt, 'sense', lambda: None)
    result = arb.submit_result(req())
    assert result.outcome == 'refused', result
    assert result.unkey_confirmed is False
    assert not rig.retired and not rig.keyed and rig.line_state == 'unconfirmed'
    assert rig.ptt.line is False


def test_a_fence_found_by_containment_after_the_refusal_read_low_is_announced(arb, monkeypatch):
    rig = arb.rig
    drive = rig.ptt.assert_
    def overtaken(on):
        if on:
            rig.unkey()
        drive(on)
    reads = iter([False, False])
    monkeypatch.setattr(rig.ptt, 'assert_', overtaken)
    monkeypatch.setattr(rig.ptt, 'sense', lambda: next(reads, None))
    result = arb.submit_result(req())
    assert result.outcome == 'refused', result
    assert not rig.retired and rig.line_state == 'unconfirmed'
    assert list(rig.advisories)[-2:] == ["PTT OFF -> line (reads low)", WARNING]


WARNING = ("*** PTT OFF NOT CONFIRMED — the keying line was not confirmed low; "
           "transmission refused ***")


@pytest.mark.parametrize('reads', [[], [False], [False, False]])
def test_every_fenced_refusal_is_announced(arb, monkeypatch, reads):
    rig = arb.rig
    drive = rig.ptt.assert_
    def overtaken(on):
        if on:
            rig.unkey()
        drive(on)
    reads = iter(reads)
    monkeypatch.setattr(rig.ptt, 'assert_', overtaken)
    monkeypatch.setattr(rig.ptt, 'sense', lambda: next(reads, None))
    assert arb.submit_result(req()).outcome == 'refused'
    assert not rig.retired and rig.line_state == 'unconfirmed'
    assert WARNING in rig.advisories


def test_a_key_refused_after_containment_found_the_line_unreadable_is_announced(arb, monkeypatch):
    rig = arb.rig
    entered, contained = threading.Event(), threading.Event()
    key, unkey = rig.key, rig.unkey
    def gated_key(*a, **kw):
        entered.set()
        assert contained.wait(10)
        return key(*a, **kw)
    def watched_unkey(*a, **kw):
        unkey(*a, **kw)
        contained.set()
    monkeypatch.setattr(rig, 'key', gated_key)
    monkeypatch.setattr(rig, 'unkey', watched_unkey)
    monkeypatch.setattr(rig.ptt, 'sense', lambda: None)
    thread, result = background(lambda: arb.submit_result(req()))
    assert entered.wait(10)
    arb.stop()
    joined(thread)
    assert not rig.retired and not rig.keyed and rig.line_state == 'unconfirmed'
    assert WARNING in rig.advisories


class LineRig:
    def __init__(self, card):
        self.card = card
        self.max_key_s = 30
        self.retired = self.keyed = False
        self.line_state = "low"
        self.calls = []
        self.key_gate = self.unkey_gate = None
        self.entered = threading.Event()
        self.panicked = threading.Event()
        self.fatal = None
        self.unconfirmed = False

    def hold(self, deadline_index=None):
        return nullcontext(True)

    def key(self, emission, **kw):
        self.calls.append(("key", self.card.n, kw))
        self.entered.set()
        if self.key_gate is not None:
            self.key_gate.wait(30)
        self.keyed = True
        self.line_state = "high"
        return SimpleNamespace(card_index=self.card.n, card_deadline=self.card.n + 30 * 48000)

    def unkey(self, token):
        self.calls.append(("unkey", self.card.n, threading.current_thread().name))
        if self.unkey_gate is not None:
            self.unkey_gate.wait(30)
        self.keyed = False
        self.line_state = "unconfirmed" if self.unconfirmed else "low"

    def panic_unkey(self, why):
        self.calls.append(("panic", why))
        self.retired, self.keyed, self.line_state = True, False, "low"
        self.panicked.set()


@pytest.fixture
def bench():
    card = Card()
    rig = LineRig(card)
    arbiter = TxArbiter(card, rig)
    yield arbiter
    if rig.key_gate:
        rig.key_gate.set()
    if rig.unkey_gate:
        rig.unkey_gate.set()
    if card.cancel_gate:
        card.cancel_gate.set()
    arbiter.close()


def background(fn):
    result = []
    def run():
        try:
            result.append(fn())
        except BaseException as exc:
            result.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    return thread, result


def joined(thread):
    thread.join(40)
    assert not thread.is_alive()


@pytest.mark.parametrize('quiet', ['CODEC FALSE', 'PROTOCOLMODE RXO'])
@pytest.mark.parametrize('start', ['ARQCALL K7ABC 5', 'PING K7ABC 5'])
def test_a_host_silencing_ardop_unkeys_within_the_frame(bench, quiet, start):
    from hfmodem.besra.host.server import HostServer
    from hfmodem.station.link import BesraLink
    bench.rig.dial = lambda: 7_100_000
    station = SimpleNamespace(audio=bench.audio, rig=bench.rig, arbiter=bench,
                              cfg=SimpleNamespace(declared_power_w=1, rig=SimpleNamespace(
                                  power_w=1, max_key_s=30., ptt=SimpleNamespace(settle_s=0))))
    link = BesraLink(station)
    host = HostServer(link.modem, control_port=0, data_port=0, quiet=True)
    events = []
    host._send_cmd = events.append
    link.modem.start(host)
    bench.audio.wait_gate = threading.Event()
    try:
        host._dispatch('MYCALL W9SSJ')
        thread, _ = background(lambda: host._dispatch(start))
        assert bench.audio.wait_entered.wait(20) and bench.rig.keyed
        host._dispatch(quiet)
        joined(thread)
        assert not bench.rig.keyed and not bench.audio.wait_gate.is_set()
        assert quiet.replace(' ', ' now ') in events
        time.sleep(.3)
        assert [call[0] for call in bench.rig.calls].count('key') == 1
        assert not link.modem.active
    finally:
        bench.audio.wait_gate.set()
        link.stop()


def lease_of(arb, **kw):
    return arb.lease(protocol="rtty", emission=centred(7_100_000, 500), **kw)


@pytest.mark.parametrize('lat', [128, 1152, 3000])
@pytest.mark.parametrize('tx', [0, 960])
@pytest.mark.parametrize('reserved', [False, True])
def test_finite_edges_use_dac_frames_and_keep_emission_endpoint(bench, lat, tx, reserved):
    card = bench.audio
    card.tx_latency_n = tx
    card.lat, card.loop_lat = lat, lat + card.tx_latency_n
    request = req(settle_s=0.04, lead_s=0.08 if reserved else None)
    result = bench.submit_result(request)
    assert result.outcome == 'sent'
    end = result.end
    if reserved:
        assert card.edges == [end - card.loop_lat]
    else:
        assert card.edges == [end - 4800 - card.loop_lat - 1920, end - card.loop_lat]
    assert result.emission_start == end - 4800
    assert result.emission_end == end
    record = bench.records.get_nowait()
    assert record['emission_start'] == result.emission_start
    assert record['emission_end'] == end
    assert bench.rig.calls[-1][1] == end - card.tx_latency_n
    assert bench.last_sent['vara'] == end


@pytest.mark.parametrize('tx', [0, 960])
def test_scheduled_finite_at_is_on_air_capture_index(bench, tx):
    card = bench.audio
    card.tx_latency_n = tx
    card.loop_lat = card.lat + tx
    card.wait_gate = threading.Event()
    at = card.n + 10000
    thread, result = background(lambda: bench.submit_result(req(at=at, settle_s=.04)))
    try:
        assert card.wait_entered.wait(10)
        assert card.pending[1] == at - tx
        assert card.edges == [at - card.loop_lat - 1920, at - card.loop_lat + 4800]
    finally:
        card.wait_gate.set()
        joined(thread)
    assert result[0].emission_start == at
    assert result[0].emission_end == at + 4800


def test_settle_and_watchdog_slack_must_fit_before_any_key(bench):
    bench.rig.max_key_s = 2.5
    with pytest.raises(Refused, match='complete keyed interval'):
        bench.submit(req(settle_s=1))
    assert not bench.rig.calls


@pytest.mark.parametrize("max_key_s, budget", [(6.0, 3.957), (10.043, 8.0), (20.0, 15.9656)])
def test_a_burst_sized_by_the_budget_is_admitted_and_one_sample_more_is_refused(bench, max_key_s, budget):
    assert longest_burst_s(max_key_s, 0.043) == pytest.approx(budget)
    bench.rig.max_key_s = max_key_s
    n = int(longest_burst_s(max_key_s, 0.043) * 9600)
    bench.submit(req(audio=np.zeros(n, np.float32), rate=9600, settle_s=0.043))
    with pytest.raises(Refused, match="complete keyed interval"):
        bench.submit(req(audio=np.zeros(n + 1, np.float32), rate=9600, settle_s=0.043, seq=2))
    assert bench.sent == 1


def test_station_requests_are_stamped_at_creation_not_admission(bench):
    old = req()
    bench.stop()
    with pytest.raises(Refused, match='authority'):
        bench.submit(old)
    assert bench.submit(req())


def test_explicit_session_authority_revoked_before_admission(bench):
    old = req(authority=bench.authority('session'))
    bench.stop('session')
    result = bench.submit_result(old)
    assert result.outcome == 'refused'
    assert not bench.rig.calls


@pytest.mark.parametrize('stateful', [False, True])
def test_live_arrival_during_lease_is_refused_immediately(bench, stateful):
    with lease_of(bench) as lease:
        if stateful:
            assert bench.submit_result(req()).outcome == 'refused'
        else:
            with pytest.raises(Refused, match='leased'):
                bench.submit(req())
        assert lease.end() == lease.key_index


@pytest.mark.parametrize('ended', [False, True])
def test_waiter_cannot_cross_an_intervening_lease(bench, monkeypatch, ended):
    flight = bench._acquire(req(protocol='hold'), wait=False)
    sleeping, wake = threading.Event(), threading.Event()
    original = bench._admit.wait
    def delayed_wait(timeout):
        sleeping.set()
        original(timeout)
        bench._admit.release()
        try:
            assert wake.wait(20)
        finally:
            bench._admit.acquire()
    monkeypatch.setattr(bench._admit, 'wait', delayed_wait)
    waiter, result = background(lambda: bench.submit(req()))
    assert sleeping.wait(10)
    bench._release(flight)
    lease = lease_of(bench).__enter__()
    assert 'rtty' in bench.active_protocols()
    if ended:
        lease.end()
    wake.set()
    joined(waiter)
    assert isinstance(result[0], Refused)
    assert 'intervening lease' in str(result[0])
    if not ended:
        lease.end()


@pytest.mark.parametrize('reserved', [False, True])
def test_stop_during_keying_is_contained_by_worker(bench, reserved):
    bench.rig.key_gate = threading.Event()
    request = req(lead_s=0.04 if reserved else None)
    thread, result = background(lambda: bench.submit_result(request))
    assert bench.rig.entered.wait(10)
    bench.stop()
    bench.rig.key_gate.set()
    joined(thread)
    assert result[0].outcome == 'invalidated'
    assert result[0].reason == 'stopped'
    assert bench.sent == 0 and not bench.rig.keyed
    assert all(call[2] == 'tx-unkey' for call in bench.rig.calls if call[0] == 'unkey')


def test_stop_overtaking_a_real_key_up_reports_stopped_with_the_line_down(arb, monkeypatch):
    rig = arb.rig
    entered, contained, resume = threading.Event(), threading.Event(), threading.Event()
    original = rig.ptt.assert_
    def assert_line(on):
        if on:
            entered.set()
            assert resume.wait(20)
        elif threading.current_thread().name == 'tx-unkey':
            contained.set()
        original(on)
    monkeypatch.setattr(rig.ptt, 'assert_', assert_line)
    thread, result = background(lambda: arb.submit_result(req()))
    try:
        assert entered.wait(20)
        arb.stop()
        assert contained.wait(20)
    finally:
        resume.set()
    joined(thread)
    assert (result[0].outcome, result[0].reason) == ('invalidated', 'stopped')
    assert rig.ptt.line is False and not rig.keyed and rig._timer is None
    assert rig.line_state == 'low' and not rig.retired
    assert arb.sent == 0 and arb.refused == 0


def test_a_stopped_key_up_that_fails_otherwise_still_propagates(bench, monkeypatch):
    bench.rig.key_gate = threading.Event()
    key = bench.rig.key
    def closing(emission, **kw):
        key(emission, **kw)
        raise ResourceClosed("resource is closing or closed")
    monkeypatch.setattr(bench.rig, 'key', closing)
    thread, result = background(lambda: bench.submit(req()))
    assert bench.rig.entered.wait(10)
    bench.stop()
    bench.rig.key_gate.set()
    joined(thread)
    assert isinstance(result[0], ResourceClosed)
    assert bench.sent == 0 and not bench.rig.keyed


def test_stop_in_flight_cuts_once_and_never_reports_sent(bench):
    bench.audio.wait_gate = threading.Event()
    thread, result = background(lambda: bench.submit_result(req()))
    assert bench.audio.wait_entered.wait(10)
    bench.stop()
    cut = bench._flight.cut
    bench.audio.n += 100
    bench.stop()
    joined(thread)
    assert result[0].outcome == 'invalidated'
    assert bench.transmit_history().end == cut
    assert bench.audio.cancelled and bench.audio.pending is None


def test_native_contacts_and_scanning_share_admission_with_streaming_leases(bench):
    boundary = bench.receive_boundary
    with lease_of(bench):
        assert bench.claim_contact('vara') is None
        assert bench.acquire_scan_hold('pactor', eligible=lambda: True) is None
        with bench.try_hold() as held:
            assert not held
        assert bench.receive_boundary == boundary
    contact = bench.claim_contact('vara')
    assert contact is not None
    with pytest.raises(Refused, match='station link active on vara'):
        with lease_of(bench):
            pytest.fail('streaming lease crossed the native contact')
    bench.release_contact('vara', contact)
    scan = bench.acquire_scan_hold('pactor', eligible=lambda: True)
    assert scan is not None
    with pytest.raises(Refused, match='scanner lease'):
        with lease_of(bench):
            pytest.fail('streaming lease crossed the scanner hold')
    bench.release_scan_hold(scan)


@pytest.mark.parametrize('blocked', ['unkey', 'cancel'])
@pytest.mark.wall_clock
def test_stop_handler_does_not_wait_for_blocked_containment(bench, blocked):
    bench.audio.wait_gate = threading.Event()
    gate = threading.Event()
    if blocked == 'unkey':
        bench.rig.unkey_gate = gate
    else:
        bench.audio.cancel_gate = gate
    thread, result = background(lambda: bench.submit_result(req()))
    try:
        assert bench.audio.wait_entered.wait(10)
        start = time.monotonic()
        bench.stop()
        stop_elapsed = time.monotonic() - start
        start = time.monotonic()
        assert bench.rig.panicked.wait(15)
        panic_elapsed = time.monotonic() - start
        assert bench._owner is not None
    finally:
        gate.set()
        joined(thread)
    # A bounded caller may return while ownership waits for the old worker.
    deadline = time.monotonic() + 10
    while bench._flight is not None and not bench._flight.drained.is_set() and time.monotonic() < deadline:
        time.sleep(.005)
    if bench._flight is not None:
        bench._release_when_safe(bench._flight)
    assert bench.rig.retired
    within(stop_elapsed, 'stop handler returning', at_most=0.1)
    within(panic_elapsed, 'blocked containment panic', at_most=1.5)


def test_unreadable_unkey_escalates(bench):
    bench.rig.unconfirmed = True
    with pytest.raises(BurstInvalidated, match='retired'):
        bench.submit(req())
    assert bench.rig.panicked.is_set()


@pytest.mark.parametrize('unconfirmed', [False, True])
def test_the_result_carries_whether_the_line_read_low_after_the_burst(bench, unconfirmed):
    bench.rig.unconfirmed = unconfirmed
    result = bench.submit_result(req(state=RequestState()))
    assert result.outcome == ('invalidated' if unconfirmed else 'sent')
    assert result.unkey_confirmed is (not unconfirmed)


def test_a_result_that_never_keyed_says_nothing_about_unkeying(bench):
    result = bench.submit_result(req(state=RequestState(), emission=None))
    assert result.outcome == 'refused' and result.unkey_confirmed is None


def test_complete_marks_do_not_close_or_unkey(bench):
    with lease_of(bench) as lease:
        stream = lease.stream()
        stream.write(np.ones(10))
        bench.audio.emit()
        endpoint = lease.complete(10)
        assert endpoint == lease.key_index + 10
        assert bench.rig.keyed and not stream.closed
        assert bench.audio.finished == 0
        stream.write(np.ones(7))
        bench.audio.emit()
        assert lease.end() == endpoint + 7
    assert bench.audio.finished == 1 and bench._owner is None


def test_empty_over_waits_for_settle(bench):
    with lease_of(bench, settle_s=.04) as lease:
        bench.audio.n += 1920
        assert lease.complete(0) == lease.key_index + 1920
        assert bench.rig.keyed
        assert lease.end() == lease.key_index + 1920


def test_lease_heartbeat_and_automatic_ceiling(bench):
    lease = lease_of(bench).__enter__()
    lease._touched -= 2
    assert lease._flight.done.wait(10)
    assert lease._flight.reason == 'holder heartbeat expired'
    assert bench.rig.keyed is False
    lease = lease_of(bench).__enter__()
    lease._flight.key_started -= 31
    assert lease._flight.done.wait(10)
    assert lease._flight.reason == 'ceiling'


def test_attended_policy_comes_from_registry_callback(bench):
    bench._attended = lambda session: session in (None, 'human')
    bench.identity = Identity('N0CALL', interval_s=0)
    with lease_of(bench, authority=bench.authority('human')) as lease:
        assert lease.ceiling_s == 180.0
        assert bench.rig.calls[0][2]['open'] is True
        lease.end()
    assert bench.identify_if_free(centred(7_100_000, 500)) is False


@pytest.mark.parametrize('owed', ['burst', 'contact'])
def test_an_attended_session_leaves_the_station_its_own_id(bench, owed):
    """The console's chat holds the rig and keys the ID its VARA owes; a PACTOR
    contact the station ran owes the station's ID, which the producer keys."""
    bench._attended = lambda session: session in (None, 'human')
    bench.identity = Identity('N0CALL', interval_s=0)
    with lease_of(bench, authority=bench.authority('human')) as lease:
        lease.end()
    assert not bench.identity.station_owes
    if owed == 'burst':
        bench.submit(req(protocol='pactor'))
    else:
        bench.identity.end(identified=False)
    assert bench.identify_if_free(centred(7_100_000, 500)) is True
    joined(bench._errand)
    assert not bench.identity.due and bench.last_sent['ident']


def test_the_station_id_gives_way_to_an_attended_contact_that_begins_before_it_keys(bench):
    bench._attended = lambda session: session in (None, 'human')
    bench.identity = Identity('N0CALL', interval_s=0)
    bench.submit(req(protocol='pactor'))
    keyed, failures = len(bench.rig.calls), []

    def emission():
        assert bench.claim_contact('vara', authority=bench.authority('human')) is not None
        return centred(7_100_000, 500)
    assert bench.identify_if_free(emission, done=failures.append)
    joined(bench._errand)
    assert isinstance(failures[0], Refused) and len(bench.rig.calls) == keyed
    assert bench.identity.due


@pytest.mark.parametrize('attended', [True, False])
def test_holder_heartbeat_is_one_second_for_every_lease(bench, monkeypatch, attended):
    bench._attended = lambda session: attended
    with lease_of(bench) as lease:
        assert lease.heartbeat_s == 1.0
        touched = lease._touched
        with bench._admit:
            monkeypatch.setattr(time, 'monotonic', lambda: touched + .999)
            assert lease._fault() is None
            monkeypatch.setattr(time, 'monotonic', lambda: touched + 1.0)
            assert lease._fault() == 'holder heartbeat expired'
            monkeypatch.undo()
        lease.end()


def test_attended_silent_holder_stall_unkeys_after_one_second(bench):
    bench._attended = lambda session: True
    authority = bench.authority('human')
    lease = lease_of(bench, idle='silence', authority=authority).__enter__()
    lease.stream()
    bench.audio.raw.starved_at = bench.audio.n
    lease._touched = time.monotonic() - 1.01
    bench._wake.set()
    assert lease._flight.drained.wait(10)
    assert lease._flight.reason == 'holder heartbeat expired'
    assert not bench.rig.keyed
    assert bench.authority('human') != authority


@pytest.mark.parametrize('idle', ['fault', 'silence'])
def test_starvation_policy(bench, idle):
    lease = lease_of(bench, idle=idle).__enter__()
    lease.stream()
    bench.audio.raw.starved_at = bench.audio.n
    lease._starved_since = time.monotonic() - 2
    assert lease._fault() == ('stream starved' if idle == 'fault' else None)
    lease.end()


# Another thread must refresh its real heartbeat within 30ms.
@pytest.mark.wall_clock
def test_completion_wait_touches_but_requires_progress(bench):
    lease = lease_of(bench).__enter__()
    stream = lease.stream()
    stream.write(np.ones(100))
    thread, result = background(lambda: lease.complete(100))
    time.sleep(.06)
    within(time.monotonic() - lease._touched, 'completion wait touches but requires progress',
           at_most=0.03)
    lease._progress_at -= 2
    assert lease._flight.done.wait(10)
    joined(thread)
    assert isinstance(result[0], BurstInvalidated)
    assert lease._flight.reason == 'card progress stalled'


@pytest.mark.parametrize('phase', ['keying', 'filling', 'waiting'])
def test_takeover_drains_only_accepted_stream_data(bench, phase):
    lease = lease_of(bench, authority=bench.authority('human'))
    if phase == 'keying':
        bench.rig.key_gate = threading.Event()
        thread, result = background(lease.__enter__)
        assert bench.rig.entered.wait(10)
        bench.takeover('human')
        bench.rig.key_gate.set()
        joined(thread)
        assert result == [lease]
    else:
        lease.__enter__()
        stream = lease.stream()
        stream.write(np.ones(100))
        if phase == 'waiting':
            thread, result = background(lambda: lease.complete(100))
        bench.takeover('human')
        with pytest.raises((Refused, BurstInvalidated)):
            stream.write(np.ones(1))
        bench.audio.emit()
        if phase == 'waiting':
            joined(thread)
            assert result == [lease.key_index + 100]
    assert lease._flight.done.wait(10)
    assert not lease._flight.stop.is_set()
    assert bench.audio.finished == 1


def test_takeover_allows_committed_finite_to_finish(bench):
    bench.audio.wait_gate = threading.Event()
    thread, result = background(lambda: bench.submit_result(req(authority=bench.authority('human'))))
    assert bench.audio.wait_entered.wait(10)
    bench.takeover('human')
    bench.audio.wait_gate.set()
    joined(thread)
    assert result[0].outcome == 'sent'
    assert bench.sent == 1


def test_release_revokes_unadmitted_session_requests(bench):
    old = req(authority=('not-yet-admitted', 0))
    bench.revoke()
    with pytest.raises(Refused, match='authority'):
        bench.submit(old)
    assert bench.submit(req())


# The blocked writer must refresh its real heartbeat within 30ms.
@pytest.mark.wall_clock
def test_blocking_stream_write_touches_and_preserves_capacity(bench):
    with lease_of(bench, capacity=100) as lease:
        stream = lease.stream()
        stream.write(np.ones(100))
        thread, result = background(lambda: stream.write_blocking(np.ones(40)))
        time.sleep(.05)
        assert time.monotonic() - lease._touched < .03
        assert stream.queued == 100
        bench.audio.emit()
        joined(thread)
        assert result == [None] and stream.queued == 40
        bench.audio.emit()
        lease.end()


def test_callback_failure_halts_a_lease(bench):
    lease = lease_of(bench).__enter__()
    bench.audio.bad = True
    assert lease._flight.done.wait(10)
    assert lease._flight.reason == 'callbacks stopped'
    assert not bench.rig.keyed


def test_supervisor_fault_exception_contains_open_key_and_keeps_running(bench, monkeypatch, caplog):
    authority = bench.authority('failed-session')
    other_authority = bench.authority('other-session')
    lease = lease_of(bench, authority=authority).__enter__()
    supervisor = bench._supervisor
    error = RuntimeError('fault inspection failed')
    def broken_fault():
        raise error
    monkeypatch.setattr(lease, '_fault', broken_fault)
    bench.rig.unkey_gate = threading.Event()
    try:
        bench._wake.set()
        deadline = time.monotonic() + 10
        while lease._flight.worker is None and time.monotonic() < deadline:
            time.sleep(.002)
        assert lease._flight.worker is not None
        assert supervisor.is_alive()
        assert lease._flight.stop.is_set()
        assert lease._flight.error is error
    finally:
        bench.rig.unkey_gate.set()
    assert lease._flight.drained.wait(10)
    assert not bench.rig.keyed
    with pytest.raises(RuntimeError, match='fault inspection failed'):
        lease.end()
    assert 'transmit supervisor failed' in caplog.text
    with pytest.raises(Refused, match='authority revoked'):
        bench.submit(req(authority=authority))
    assert bench.authority('other-session') == other_authority
    with lease_of(bench) as next_lease:
        next_lease.end()


@pytest.mark.parametrize('new_owner', [False, True])
def test_containment_completion_during_worker_exit_check_does_not_escalate(
        bench, monkeypatch, new_owner):
    # Drive the supervisor synchronously so completion happens exactly between
    # its initial done check and the worker's is_alive() result.
    monkeypatch.setattr(bench, '_ensure_supervisor', lambda: None)
    authority = bench.authority('finishing-session')
    other_authority = bench.authority('other-session')
    request = req(authority=authority)
    flight = bench._acquire(request, wait=False)
    bench._key(request, flight)
    flight.finish.set()
    fatal_calls = []
    bench.rig.fatal = fatal_calls.append
    replacement = []
    checks = []

    def complete_at_exit_check():
        assert not flight.done.is_set()
        bench._contain(flight)
        if new_owner:
            bench._release_when_safe(flight)
            replacement.append(lease_of(bench, authority=other_authority).__enter__())
        return False

    def next_pass(timeout):
        if flight.done.is_set():
            checks.append((bench._owner, bench.rig.keyed))
            if replacement:
                bench._contain(replacement[0]._flight)
            else:
                bench._release_when_safe(flight)
        return True

    flight.worker = SimpleNamespace(is_alive=complete_at_exit_check)
    monkeypatch.setattr(bench._wake, 'wait', next_pass)
    try:
        bench._supervise()
        assert checks == [(replacement[0] if new_owner else request, new_owner)]
        assert flight.done.is_set() and flight.drained.is_set()
        assert flight.error is None and not flight.stop.is_set()
        assert not bench._closed and not bench.rig.panicked.is_set()
        assert fatal_calls == []
        assert bench.authority('finishing-session') == authority
        assert bench.authority('other-session') == other_authority
    finally:
        remaining = bench._flight
        if remaining is not None:
            bench._contain(remaining)
            bench._release_when_safe(remaining)


@pytest.mark.parametrize('worker_name', ['tx-containment', 'tx-unkey'])
@pytest.mark.parametrize('panic_raises', [False, True])
@pytest.mark.wall_clock
def test_containment_start_failure_escalation_is_bounded(monkeypatch, worker_name, panic_raises):
    card = Card()
    rig = LineRig(card)
    arb = TxArbiter(card, rig)
    lease = lease_of(arb).__enter__()
    supervisor = arb._supervisor
    authority = lease.authority
    attempts = []
    fatal_calls = []
    start = threading.Thread.start
    def broken_start(thread):
        if thread.name == worker_name:
            attempts.append(time.monotonic())
            raise RuntimeError('cannot start containment worker')
        return start(thread)
    def panic(why):
        rig.calls.append(('panic', why))
        if panic_raises:
            raise RuntimeError('cannot start panic worker')
        rig.retired, rig.keyed, rig.line_state = True, False, 'low'
    monkeypatch.setattr(threading.Thread, 'start', broken_start)
    monkeypatch.setattr(rig, 'panic_unkey', panic)
    rig.fatal = fatal_calls.append
    began = time.monotonic()
    lease.halt('operator stop')
    assert lease._flight.done.wait(10)
    joined(supervisor)
    within(time.monotonic() - began, 'containment start failure escalation is bounded',
           at_most=0.5)
    assert len(attempts) == (2 if worker_name == 'tx-containment' else 1)
    assert [call[0] for call in rig.calls] == ['key', 'panic']
    assert fatal_calls == ['transmit supervisor recovery failed']
    assert isinstance(lease._flight.error, LeaseTimeout)
    assert lease.state == 'halted'
    assert arb.authority(authority[0]) != authority
    assert not lease._flight.drained.is_set()
    arb._release_when_safe(lease._flight)
    assert arb._owner is lease
    with pytest.raises(Refused, match='closed'):
        arb.submit(req())


@pytest.mark.parametrize('inspection_fails', [False, True])
def test_single_containment_start_failure_recovers_and_revokes(bench, monkeypatch, inspection_fails):
    authority = bench.authority('failed-session')
    other_authority = bench.authority('other-session')
    lease = lease_of(bench, authority=authority).__enter__()
    supervisor = bench._supervisor
    attempts = []
    inspections = []
    fatal_calls = []
    bench.rig.fatal = fatal_calls.append
    start = threading.Thread.start
    def fail_once(thread):
        if thread.name == 'tx-containment':
            attempts.append(thread)
            if len(attempts) == 1:
                raise RuntimeError('cannot start containment worker')
        return start(thread)
    monkeypatch.setattr(threading.Thread, 'start', fail_once)
    if inspection_fails:
        def broken_fault():
            inspections.append(lease._flight)
            raise RuntimeError('fault inspection failed')
        monkeypatch.setattr(lease, '_fault', broken_fault)
    else:
        lease._flight.finish.set()
    bench._wake.set()
    assert lease._flight.drained.wait(10)
    joined(supervisor)
    assert inspections == ([lease._flight] if inspection_fails else [])
    assert len(attempts) == 2
    assert not bench.rig.keyed and not bench.rig.panicked.is_set()
    assert not bench._closed and fatal_calls == []
    assert lease.state == 'halted'
    with pytest.raises(Refused, match='authority revoked'):
        bench.submit(req(authority=authority))
    assert bench.authority('other-session') == other_authority
    with lease_of(bench, authority=bench.authority('failed-session')) as next_lease:
        next_lease.end()


@pytest.mark.parametrize('has_fatal', [False, True])
@pytest.mark.wall_clock
def test_supervisor_contains_exception_from_halt_handler(monkeypatch, has_fatal):
    card = Card()
    rig = LineRig(card)
    arb = TxArbiter(card, rig)
    lease = lease_of(arb).__enter__()
    supervisor = arb._supervisor
    authority = lease.authority
    fatal_calls = []
    rig.fatal = fatal_calls.append if has_fatal else None
    def broken_fault():
        raise RuntimeError('fault inspection failed')
    def broken_clock():
        raise RuntimeError('cut clock failed')
    monkeypatch.setattr(card, 'sample_now', broken_clock)
    monkeypatch.setattr(lease, '_fault', broken_fault)
    began = time.monotonic()
    arb._wake.set()
    assert lease._flight.done.wait(10)
    joined(supervisor)
    within(time.monotonic() - began, 'supervisor contains exception from halt handler',
           at_most=0.5)
    assert rig.panicked.is_set() and not rig.keyed
    assert fatal_calls == (['transmit supervisor recovery failed'] if has_fatal else [])
    assert lease._flight.stop.is_set() and lease.state == 'halted'
    assert isinstance(lease._flight.error, LeaseTimeout)
    assert arb.authority(authority[0]) != authority
    assert not lease._flight.drained.is_set()
    arb._release_when_safe(lease._flight)
    assert arb._owner is lease
    with pytest.raises(Refused, match='closed'):
        arb.submit(req())


@pytest.mark.parametrize('blocked', ['unkey', 'cancel'])
def test_containment_without_fatal_completes_with_timeout_but_retains_owner(bench, monkeypatch, blocked):
    lease = lease_of(bench).__enter__()
    gate = threading.Event()
    original = bench.rig.unkey if blocked == 'unkey' else bench.audio.cancel_burst
    def stuck(*args):
        gate.wait()
        return original(*args)
    monkeypatch.setattr(bench.rig if blocked == 'unkey' else bench.audio,
                        'unkey' if blocked == 'unkey' else 'cancel_burst', stuck)
    try:
        lease.halt('operator stop')
        assert lease._flight.done.wait(20)
        assert isinstance(lease._flight.error, LeaseTimeout)
        assert not lease._flight.drained.is_set()
        assert bench.rig.retired and bench.rig.panicked.is_set()
        with pytest.raises(LeaseTimeout, match='did not drain'):
            lease.end()
        bench._release_when_safe(lease._flight)
        assert bench._owner is lease
        with pytest.raises(Refused, match='leased'):
            bench.submit(req())
    finally:
        gate.set()
    assert lease._flight.drained.wait(10)
    deadline = time.monotonic() + 10
    while bench._owner is not None and time.monotonic() < deadline:
        time.sleep(.002)
    assert bench._owner is None


def test_keyup_timeout_keeps_ownership_until_late_key_is_contained(bench):
    bench.rig.key_gate = threading.Event()
    lease = lease_of(bench)
    thread, result = background(lease.__enter__)
    # These waits return on the event; their bounds only stop a hang.
    assert bench.rig.entered.wait(10)
    lease._flight.key_started -= 2
    assert bench.rig.panicked.wait(10)
    assert bench._owner is lease
    bench.rig.key_gate.set()
    joined(thread)
    assert isinstance(result[0], Exception)
    assert lease._flight.drained.wait(10)
    assert not bench.rig.keyed and bench._owner is None


@pytest.mark.parametrize('after', ['low', 'unconfirmed'])
def test_only_the_unkey_after_a_late_key_confirms_it(bench, after):
    """The first unkey reads low while the key is still in flight; that read
    says nothing about what the key does next."""
    bench.rig.key_gate = threading.Event()
    lease = lease_of(bench)
    thread, result = background(lease.__enter__)
    assert bench.rig.entered.wait(10)
    lease._flight.key_started -= 2
    assert bench.rig.panicked.wait(15)
    assert lease._flight.unkey_confirmed is False
    bench.rig.unconfirmed = after == 'unconfirmed'
    bench.rig.key_gate.set()
    joined(thread)
    assert lease._flight.drained.wait(10)
    assert lease._flight.unkey_confirmed is (after == 'low')


def test_stop_while_waiting_for_ownership_revalidates_authority(bench):
    flight = bench._acquire(req(protocol='hold'), wait=False)
    request = req(authority=bench.authority('waiting'))
    thread, result = background(lambda: bench.submit(request))
    time.sleep(.03)
    bench.stop('waiting')
    joined(thread)
    assert isinstance(result[0], Refused)
    assert not bench.rig.calls
    bench._release(flight)


@pytest.mark.wall_clock
def test_identity_errand_keeps_caller_free_and_skips_lease(bench):
    bench.identity = Identity('N0CALL', interval_s=600)
    lease = lease_of(bench).__enter__()
    bench.identity.note_transmitted()
    bench.identity._last -= 1000
    assert not bench.identify_if_free(centred(7_100_000, 500))
    lease.end()
    bench.audio.wait_gate = threading.Event()
    start = time.monotonic()
    assert bench.identify_if_free(centred(7_100_000, 500))
    within(time.monotonic() - start, 'identity errand keeps caller free and skips lease',
           at_most=0.1)
    assert bench.audio.wait_entered.wait(10)
    assert not bench.identify_if_free(centred(7_100_000, 500))
    bench.audio.wait_gate.set()
    joined(bench._errand)
    assert not bench.identity.due


def test_late_halt_of_released_lease_does_not_revoke_next_over(bench):
    lease = lease_of(bench).__enter__()
    lease.end()
    next_request = req(authority=bench.authority())
    lease.halt('late callback')
    assert bench.submit(next_request)


def test_unkey_exception_requires_panic_even_if_cached_state_is_low(bench, monkeypatch):
    def broken_unkey(token):
        bench.rig.line_state = 'low'
        raise OSError('ioctl failed')
    monkeypatch.setattr(bench.rig, 'unkey', broken_unkey)
    with pytest.raises(OSError, match='ioctl failed'):
        bench.submit(req())
    assert bench.rig.panicked.is_set()
    assert bench._owner is None


def test_halt_publishes_cut_before_blocked_worker_returns(bench):
    lease = lease_of(bench).__enter__()
    bench.rig.unkey_gate = threading.Event()
    lease.halt('operator stop')
    record = bench.records.get_nowait()
    assert record['outcome'] == 'operator stop'
    assert record['cut'] == bench.audio.n
    lease.halt('later stop')
    assert bench.records.empty()
    bench.rig.unkey_gate.set()
    assert lease._flight.done.wait(10)


def test_unconfirmed_lease_release_is_not_success(bench):
    lease = lease_of(bench).__enter__()
    bench.rig.unconfirmed = True
    with pytest.raises(BurstInvalidated, match='retired'):
        lease.end()
    assert lease.state == 'halted' and bench.rig.retired
def test_station_identification_declares_the_passband_of_its_actual_cw_audio(
        arb, monkeypatch, tmp_path, capsys):
    from hfmodem.core.rates import CARD_RATE_HZ
    from hfmodem.core.tx_events import read_line
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    station.arbiter, station.rig = arb, arb.rig
    arb.identity.end()
    emissions = []
    submit = arb.submit
    def record(request):
        emissions.append(request.emission)
        return submit(request)
    monkeypatch.setattr(arb, 'submit', record)
    station._identify_if_due()
    station.arbiter._errand.join(30)
    assert len(emissions) == len(arb.audio.transmitted) == 1
    samples = arb.audio.transmitted[0][1]
    peak = np.fft.rfftfreq(len(samples), 1/CARD_RATE_HZ)[np.abs(np.fft.rfft(samples)).argmax()]
    emission = emissions[0]
    assert emission.audio_lo_hz <= peak <= emission.audio_hi_hz
    assert emission.power_w == 10 and not arb.identity.due
    *keying, record = capsys.readouterr().out.splitlines()
    assert keying[-2:] == ['PTT ON -> line (ident transmit)', 'PTT OFF -> line (reads low)']
    event = read_line(record)
    assert event['protocol'] == 'ident' and event['outcome'] == 'sent'
    assert event['call'] == 'N0CALL' and event['unkey_confirmed'] is True


@pytest.mark.parametrize("protocol,cap", [("voice", 180), ("tune", 20)])
def test_attended_non_x6100_ceiling_truncates_once_and_next_key_works(bench, protocol, cap, caplog):
    bench.rig.model = "ft891"
    bench._attended = lambda session: session == "human"
    lease = bench.lease(protocol=protocol, emission=centred(7_100_000, 500),
                        authority=bench.authority("human"), idle="silence").__enter__()
    lease.stream()
    assert lease.ceiling_s == cap
    assert bench.rig.calls[0][2]["key_limit_s"] == cap
    assert bench.rig.calls[0][2]["key_kind"] == protocol
    with bench._admit:
        lease._flight.key_started -= cap + .01
        lease.touch()
    bench._wake.set()
    assert lease._flight.drained.wait(20)
    assert lease._flight.reason == "ceiling" and lease.state == "halted"
    assert bench.audio.cancelled and not bench.rig.keyed and not bench.rig.retired
    assert [call[0] for call in bench.rig.calls] == ["key", "unkey"]
    record = bench.records.get_nowait()
    assert record["outcome"] == "ceiling"
    assert f"attended {protocol} key reached its {cap} s limit" in record["reason"]
    assert "transmission truncated" in record["reason"] and record["reason"] in caplog.text
    lease.halt("late callback")
    with bench.lease(protocol=protocol, emission=centred(7_100_000, 500),
                     authority=bench.authority("human")) as following:
        assert bench.rig.keyed
        following.end()
    assert [call[0] for call in bench.rig.calls] == ["key", "unkey", "key", "unkey"]


@pytest.mark.parametrize("fault", ["ceiling", "heartbeat", "halt", "station"])
def test_a_lease_under_a_shared_authority_ends_alone(bench, fault):
    authority = bench.authority("human")
    lease = bench.lease(protocol="voice", emission=centred(7_100_000, 500), authority=authority)
    lease.shares_authority = True
    with suppress(BurstInvalidated), lease:
        with bench._admit:
            if fault == "ceiling":
                lease._flight.key_started -= 1000
            elif fault == "heartbeat":
                lease._touched -= 1000
        if fault == "halt":
            lease.halt("stopped")
        elif fault == "station":
            bench.audio.bad = True
        bench._wake.set()
        assert lease._flight.drained.wait(20)
        assert [call[0] for call in bench.rig.calls] == ["key", "unkey"] and lease.state == "halted"
    if fault == "station":
        assert bench.authority("human") != authority
        return
    with bench.lease(protocol="vara", emission=centred(7_100_000, 500), authority=authority) as other:
        assert bench.rig.keyed
        other.end()
    # A stop from the operator still ends whatever such a lease was keyed under.
    with suppress(BurstInvalidated):
        with bench.lease(protocol="voice", emission=centred(7_100_000, 500), authority=authority) as lease:
            lease.shares_authority = True
            bench.stop("human")
            assert lease._flight.drained.wait(20) and bench.authority("human") != authority


def test_a_lease_can_lower_the_attended_ceiling_and_never_raise_it(bench):
    bench._attended = lambda session: session == "human"
    for own, cap in (8., 8.), (500., 180):
        lease = bench.lease(protocol="voice", emission=centred(7_100_000, 500), authority=bench.authority("human"))
        lease.longest_s = own
        with lease:
            assert lease.ceiling_s == bench.rig.calls[-1][2]["key_limit_s"] == cap


def test_arbiter_takes_the_rigs_resolved_attended_caps(bench):
    bench.rig.voice_max_key_s, bench.rig.tune_max_key_s = 60.0, 20.0
    arb = TxArbiter(bench.audio, bench.rig)
    assert (arb.voice_max_key_s, arb.tune_max_key_s) == (60.0, 20.0)
    configured = TxArbiter(bench.audio, bench.rig, voice_max_key_s=8, tune_max_key_s=3)
    assert (configured.voice_max_key_s, configured.tune_max_key_s) == (8, 3)


def test_end_publishes_the_id_hold_before_the_id_is_due_and_a_sent_id_clears_it():
    order = []
    class Watched(Identity):
        def __setattr__(self, name, value):
            if name in ('hold', '_last'):
                order.append((name, value is None))
            super().__setattr__(name, value)
    identity, hold = Watched('N0CALL'), object()
    order.clear()
    identity.end(hold=hold)
    assert [name for name, _ in order] == ['hold', '_last']
    assert identity.due and identity.hold is hold
    order.clear()
    identity.note_sent()
    assert order == [('_last', False), ('hold', True)]
    assert not identity.due and identity.hold is None
    identity.end(hold=hold)
    identity.end(identified=True)
    assert not identity.due and identity.hold is None


def test_a_held_id_is_not_submitted_before_its_slot_and_then_keys_on_it(arb, monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    station.arbiter, station.rig, station.audio = arb, arb.rig, arb.audio
    submitted, dials = [], []
    submit = arb.submit
    monkeypatch.setattr(arb, 'submit', lambda request: submitted.append(request) or submit(request))
    monkeypatch.setattr(arb.rig, 'dial', lambda: dials.append(arb.audio.samples) or 7_100_000)
    arb.identity.end(hold=SimpleNamespace(place=lambda: (60000, 72000)))
    arb.audio.samples = 59999
    station._identify_if_due()
    assert not submitted and arb._owner is None and arb.identity.due
    arb.audio.samples = 60000
    station._identify_if_due()
    station.arbiter._errand.join(30)
    assert [request.at for request in submitted] == [72000]
    # The dial is read once, ahead of the submit margin, not inside it.
    assert dials == [59999]
    assert arb.audio.transmitted[0][0] == 72000 and not arb.identity.due


def test_a_placed_id_that_misses_its_index_tells_its_hold_and_then_goes_out(arb, monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    station.arbiter, station.rig, station.audio = arb, arb.rig, arb.audio
    missed = []
    hold = SimpleNamespace(place=lambda: (0, None if missed else 1000), missed=missed.append)
    arb.identity.end(hold=hold)
    arb.audio.samples = 50_000
    station._identify_if_due()
    station.arbiter._errand.join(30)
    assert len(missed) == 1 and isinstance(missed[0], MissedIndex) and arb.identity.due
    station._identify_if_due()
    station.arbiter._errand.join(30)
    assert len(arb.audio.transmitted) == 1 and not arb.identity.due


def test_two_ids_due_back_to_back_submit_once(arb, monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    station.arbiter, station.rig, station.audio = arb, arb.rig, arb.audio
    release, submitted = threading.Event(), []
    submit = arb.submit

    def held(request):
        submitted.append(threading.current_thread().name)
        release.wait(30)
        return submit(request)
    monkeypatch.setattr(arb, 'submit', held)
    arb.identity.end()
    try:
        station._identify_if_due()
        assert sleep_until(lambda: submitted, time.monotonic() + 5)
        station._identify_if_due()
        assert submitted == ['tx-ident'] and arb.identity.due
    finally:
        release.set()
        arb._errand.join(30)
    assert len(arb.audio.transmitted) == 1 and not arb.identity.due


def test_the_id_interval_does_not_interrupt_a_contact(bench):
    now = 0
    identity = bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    identity.begin()
    bench.submit(req(protocol='pactor'))
    for now in (80, 8000):
        assert not identity.due and not identity.station_owes and not bench.id_first
        bench.submit(req(protocol='pactor'))
    identity.end()
    assert identity.due and identity.station_owes and bench.id_first


def test_a_carried_id_waits_for_the_end_of_pactor(bench):
    now = 0
    identity = bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    bench.answer_before_id = True
    identity.end()
    token = bench.claim_contact('pactor')
    assert token is not None and identity.carried
    now = 160
    assert not bench.identify_if_free(centred(7_100_000, 500))
    assert not identity.due
    bench.submit(req(protocol='pactor'))
    identity.end()
    assert identity.due and not identity.carried
    bench.release_contact('pactor', token)


@pytest.mark.parametrize('closing', [False, True])
def test_an_id_already_started_gives_way_to_pactor(bench, closing):
    now = 0
    bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    bench.answer_before_id = True
    bench.identity.note_transmitted()
    now = 80
    proceed, failures = threading.Event(), []

    def emission():
        assert proceed.wait(5)
        return centred(7_100_000, 500)

    assert bench.identify_if_free(emission, done=failures.append)
    token = bench.claim_contact('pactor')
    if closing:
        bench.identity.end(hold=object())
    proceed.set()
    joined(bench._errand)
    assert token is not None and isinstance(failures[0], Refused)
    assert not bench.rig.calls
    bench.release_contact('pactor', token)
    assert bench.identity.due


def test_without_a_contact_the_station_identifies_at_the_interval(bench):
    now = 0
    identity = bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    bench.submit(req(protocol='vara'))
    now = 79
    assert not identity.due
    now = 80
    assert identity.due and bench.identify_if_free(centred(7_100_000, 500))
    joined(bench._errand)
    assert 'ident' in bench.last_sent and not identity.owed


@pytest.mark.parametrize('protocol, followup', [
    ('vara', None), ('sitor', None), ('ardop', None), ('ardop', 'vara')])
def test_the_station_identifies_once_after_a_long_contact(bench, protocol, followup):
    now = 0
    identity = bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    token = bench.claim_contact(protocol)
    bench.submit(req(protocol=protocol))
    now = 81
    assert not identity.due and not bench.id_first
    assert not bench.identify_if_free(centred(7_100_000, 500))
    bench.submit(req(protocol=protocol))
    assert bench.sent == 2
    bench.release_contact(protocol, token)
    if protocol == 'ardop':
        assert identity.owed and not identity.due
        if followup:
            token = bench.claim_contact(followup)
            bench.release_contact(followup, token)
        else:
            now += 49
            assert not identity.due
            now += 1
    assert identity.station_owes and bench.id_first
    assert bench.identify_if_free(centred(7_100_000, 500))
    joined(bench._errand)
    now += 80
    assert not bench.identify_if_free(centred(7_100_000, 500))
    assert bench.sent == 3 and 'ident' in bench.last_sent and not identity.owed


@pytest.mark.parametrize('protocol, peer', [
    ('vara', 'retries'), ('vara', 'quiet'), ('vara', 'continuous'),
    ('ardop', 'retries'), ('ardop', 'quiet')])
@pytest.mark.parametrize('mode', [None, 'cw'])
def test_closing_cw_leaves_the_peer_its_retries(rig, tmp_path, monkeypatch, protocol, peer, mode):
    from hfmodem.besra.arq.session import DISC
    from hfmodem.besra.phy.modulator import render_frame
    from hfmodem.core.resample import to_card
    from hfmodem.kestrel.vara import vara_frames, vara_mfsk

    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    fs = 48000
    grace = 50 if protocol == 'ardop' else 0
    air = np.random.default_rng(7).normal(0, .005, (grace + 14) * fs).astype(np.float32)
    release = 2 * fs
    due = release + grace * fs
    earliest = latest = due
    if peer == 'retries':
        if protocol == 'vara':
            burst = vara_mfsk.synth_tone_pairs(vara_frames.idle_answer('N0CALL', '500')[0])
            gap = 4.5
        else:
            burst = to_card(render_frame(DISC), 12000)
            gap = 2
        for start in (due - fs // 4, due + 2 * fs):
            air[start:start + len(burst)] += burst
        earliest = start + len(burst) + round(gap * fs)
        latest = earliest + fs // 4
    elif peer == 'continuous':
        carrier = air[due - fs // 2:]
        carrier += .3 * np.sin(2 * np.pi * 1500 * np.arange(len(carrier)) / fs)
        earliest = latest = due + 8 * fs

    card = station.audio = ReplayAudio(air, blocksize=fs // 20)
    station.rig = rig
    settings = {} if mode is None else {'mode': mode}
    identity = Identity('N0CALL', clock=lambda: card.samples / fs, **settings)
    arb = station.arbiter = TxArbiter(card, rig, identity=identity)
    try:
        token = arb.claim_contact(protocol)
        assert token is not None
        if protocol == 'vara' and peer == 'quiet':
            close = vara_mfsk.synth_burst('K1ABC', vara_frames.SESSION_DISCONNECT_REQ)
            arb.submit(req(audio=close, at=release - len(close)))
        else:
            arb.submit(req(protocol=protocol))
            card.wait_until(release)
        arb.release_contact(protocol, token)
        while card.samples <= latest:
            station._identify_if_due()
            if card.samples < earliest:
                assert arb._errand is None
            if arb._errand is not None:
                joined(arb._errand)
                break
            card.pump()
        assert len(card.transmitted) == 2
        at, audio = card.transmitted[-1]
        assert earliest <= at <= latest
        assert arb.last_sent['ident'] == at + len(audio) and not identity.owed
        station._identify_if_due()
        assert arb.sent == 2 and rig.ptt.calls.count('assert up') == 2
    finally:
        arb.close()


@pytest.mark.parametrize('peer', ['local', 'silent', 'late', 'carrier'])
def test_vara_closing_id_order(rig, tmp_path, monkeypatch, peer):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    fs = 48000
    release = 2 * fs
    rig.max_key_s = 10.
    air = np.random.default_rng(7).normal(0, .005, 28 * fs).astype(np.float32)
    start = release + round(7.9 * fs)
    earliest = latest = release + 8 * fs
    if peer == 'late':
        morse = cwid.audio('K7ABC')
        air[start:start + len(morse)] += morse
        earliest = start + len(morse)
        latest = earliest + fs
    elif peer == 'carrier':
        carrier = air[start:]
        carrier += .3 * np.sin(2 * np.pi * 1500 * np.arange(len(carrier)) / fs)
        earliest = start + 10 * fs
        latest = earliest + fs // 5
    elif peer == 'local':
        air[fs:release] += .3 * np.sin(2 * np.pi * 1500 * np.arange(fs) / fs)
        earliest = latest = release
    card = station.audio = ReplayAudio(air, blocksize=fs // 20)
    station.rig = rig
    identity = Identity('N0CALL', clock=lambda: card.samples / fs)
    arb = station.arbiter = TxArbiter(card, rig, identity=identity)
    try:
        token = arb.claim_contact('vara')
        arb.submit(req(protocol='vara'))
        while card.samples < release:
            card.pump()
            station._identify_if_due()
        arb.release_contact('vara', token, peer_closed=peer != 'local')
        while card.samples <= latest:
            station._identify_if_due()
            if arb._errand is not None:
                joined(arb._errand)
                break
            assert not arb.id_first
            card.pump()
        assert len(card.transmitted) == 2
        assert earliest <= card.transmitted[-1][0] <= latest
        assert not identity.owed
    finally:
        arb.close()


@pytest.mark.parametrize('closer,sends,wait', [('peer', True, (3., 3.7)), ('peer', False, (8., 8.2)),
                                               ('us', True, (0., .1))])
def test_the_last_id_waits_for_the_station_that_closed(rig, tmp_path, monkeypatch, closer, sends, wait):
    monkeypatch.setenv('HFMODEM_DATA_DIR', str(tmp_path))
    station = Station(config.StationConfig(station=config.Station(), rig=config.Rig(power_w=10),
                                           audio=config.Audio(), protocols={}))
    fs = 48000
    rig.max_key_s = 10.
    air = np.random.default_rng(1).normal(0, .01, 60 * fs).astype(np.float32)
    ends = 5 * fs
    if sends:
        air[ends + fs:ends + 3 * fs] += .3 * np.sin(2 * np.pi * 1500 * np.arange(2 * fs) / fs)
    card = station.audio = ReplayAudio(air, blocksize=fs // 20)
    station.rig, station.closing_cwid = rig, True
    arb = station.arbiter = TxArbiter(card, rig, identity=Identity('N0CALL', clock=lambda: card.samples / fs))
    from hfmodem.station import process
    monkeypatch.setattr(process, 'time', SimpleNamespace(monotonic=lambda: card.samples / fs,
                                                         sleep=lambda seconds: card.pump()))
    try:
        token = arb.claim_contact('data2g')
        arb.submit(req(protocol='data2g', identifies=True))
        while card.samples < ends:
            card.pump()
        arb.release_contact('data2g', token, peer_closed=closer == 'peer')
        station._closing_id()
        assert len(card.transmitted) == 2
        assert wait[0] <= card.transmitted[-1][0] / fs - 5 <= wait[1]
    finally:
        arb.close()


def test_only_a_contact_that_keyed_brings_the_id_forward(bench):
    now = 0
    identity = bench.identity = Identity('N0CALL', interval_s=80, clock=lambda: now)
    bench.submit(req())
    for protocol in ('vara', 'ardop'):
        token = bench.claim_contact(protocol)
        now += 10
        bench.release_contact(protocol, token)
        assert identity.owed and not identity.due
    now = 80
    assert identity.due
    identity.note_sent()
    token = bench.claim_contact('vara')
    bench.submit(req())
    bench.release_contact('vara', token)
    assert identity.station_owes


def test_a_caller_can_interrupt_the_wait_for_a_peer_id(arb):
    identity = arb.identity = Identity('N0CALL')
    token = arb.claim_contact('vara')
    arb.submit(req(protocol='vara'))
    arb.release_contact('vara', token, peer_closed=True)
    assert identity.due and not arb.id_first
    token = arb.claim_contact('vara')
    assert token is not None and not identity.due
    arb.submit(req(protocol='vara'))
    arb.release_contact('vara', token, peer_closed=False)
    assert identity.due and arb.id_first


def test_an_unkeyed_contact_preserves_the_earlier_ids_slot(bench):
    identity = bench.identity = Identity('N0CALL')
    hold = object()
    identity.end(hold=hold)
    bench.answer_before_id = True
    token = bench.claim_contact('vara')
    bench.release_contact('vara', token)
    assert identity.station_owes and identity.hold is hold


def test_an_attended_contact_leaves_its_id_to_the_session(bench):
    bench._attended = lambda session: session in (None, 'human')
    identity = bench.identity = Identity('N0CALL', interval_s=80)
    authority = bench.authority('human')
    token = bench.claim_contact('vara', authority=authority)
    bench.submit(req(authority=authority))
    bench.release_contact('vara', token)
    assert not identity.due
    identity._last -= identity.interval_s
    assert identity.due and not identity.station_owes
    assert not bench.identify_if_free(centred(7_100_000, 500))


@pytest.fixture
def link_station(bench):
    bench.rig.dial = lambda: 7_100_000
    rig = SimpleNamespace(max_key_s=30., ptt=SimpleNamespace(settle_s=0))
    cfg = SimpleNamespace(declared_power_w=1, rig=rig, protocols={})
    return SimpleNamespace(audio=bench.audio, rig=bench.rig, arbiter=bench, cfg=cfg)


def test_an_unkeyed_aether_contact_leaves_the_clock_alone(bench, link_station):
    from hfmodem.station.link import AetherLink

    identity = bench.identity = Identity('N0CALL')
    runtime = AetherLink(link_station).runtime
    assert runtime.contact.admit()
    runtime._release()
    assert bench.contact is None and not identity.owed


@pytest.mark.parametrize('source', ['W9SSJ-1', 'TACTIC'])
def test_robust_packet_identifies_only_by_our_source_address(bench, link_station, monkeypatch, source):
    from hfmodem.ax25.frame import ui_frame
    from hfmodem.station.link import RprLink, RprRequest

    identity = bench.identity = Identity('W9SSJ')
    link_station.cfg.protocols['rpr'] = SimpleNamespace(options={})
    link = RprLink(link_station)
    monkeypatch.setattr(link.access, 'contend', lambda *args: True)
    monkeypatch.setattr(link, '_eligible', lambda: True)
    token = bench.claim_contact('rpr')
    identity.note_transmitted()
    packet = RprRequest(1, ui_frame(source, 'W9SSJ', b'hello'), RequestState(), time.monotonic())
    link._serve(packet)
    assert packet.completion == ('sent', '')
    bench.release_contact('rpr', token)
    assert identity.owed is (source == 'TACTIC')
    assert identity.due is identity.owed


@pytest.fixture
def ardop_link(link_station, monkeypatch):
    from hfmodem.besra import decoder_process
    from hfmodem.station.link import BesraLink

    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: SimpleNamespace(
        poll=lambda: [], failure=None, close=lambda: None))
    link = BesraLink(link_station)
    try:
        yield link.modem
    finally:
        link.stop()


def check_id_requests(bench, authority):
    sent = bench.sent
    emission = centred(7_100_000, 500)
    assert not bench.identify_if_free(emission)
    with pytest.raises(Refused):
        bench.identify(emission)
    with pytest.raises(Refused):
        bench.submit(req(protocol='ident', authority=authority))
    assert bench.submit_result(req(protocol='ident')).outcome == 'refused'
    with pytest.raises(Refused), bench.lease(protocol='ident', emission=emission, authority=authority):
        pytest.fail('identification lease entered during contact')
    assert bench.sent == sent and 'ident' not in bench.last_sent


@pytest.mark.parametrize('protocol', [*LINKS, 'burst'])
@pytest.mark.parametrize('mode', ['mode', 'cw', 'none'])
@pytest.mark.parametrize('attended', [False, True])
def test_identification_through_a_long_contact(bench, link_station, request, monkeypatch, protocol, mode, attended):
    bench._attended = lambda sid: sid == 'keyboard'
    authority = bench.authority('keyboard' if attended else 'host')
    if protocol in ('ardop', 'burst'):
        return ardop_contact(bench, request.getfixturevalue('ardop_link'), protocol == 'burst',
                             monkeypatch, authority, mode, attended)
    station_contact(bench, protocol, authority, mode, attended)


def station_contact(bench, protocol, authority, mode, attended):
    now = 0.
    identity = bench.identity = Identity('W9SSJ', interval_s=25, mode=mode, clock=lambda: now)
    token = bench.claim_contact(protocol, authority=authority)
    assert token is not None and bench.contact_attended == attended
    named = protocol == 'rpr'
    for _ in range(4):
        bench.submit(req(protocol=protocol, authority=authority, identifies=named))
        now += 30
        check_id_requests(bench, authority)
    assert bench.sent == 4 and identity.unnamed != named
    if protocol == 'pactor':
        identity.end()
        if identifies(mode):
            bench.identify(centred(7_100_000, 500))
            assert bench.sent == 5
    bench.release_contact(protocol, token)
    closing = identifies(mode) and not named
    if closing and protocol != 'pactor':
        assert identity.station_owes is not attended
        assert bench.identify_if_free(centred(7_100_000, 500))
        joined(bench._errand)
    now += 90
    assert not identity.owed and not identity.due and not identity.station_owes
    assert not bench.identify_if_free(centred(7_100_000, 500))
    assert identity.unnamed == (mode == 'none' and not named)
    assert bench.sent == (5 if closing else 4)


def test_none_disables_the_station_id_even_at_contact_end(bench):
    now = 0.
    identity = bench.identity = Identity('W9SSJ', interval_s=25, mode='none', clock=lambda: now)
    identity.begin()
    identity.note_transmitted()
    now = 120.
    identity.end()
    assert identity.unnamed and not identity.owed and not identity.due
    assert not bench.identify_if_free(centred(7_100_000, 500))
    assert not bench.sent


def test_sabir_keeps_its_turn_when_the_station_id_is_due(bench):
    now = 0.
    bench.identity = Identity('W9SSJ', interval_s=25, clock=lambda: now)
    bench.active_protocols = lambda: ('sabir',)
    for now in (0., 30., 60., 90.):
        bench.submit(req(protocol='sabir'))
        check_id_requests(bench, bench.authority())
    bench.active_protocols = lambda: ()
    assert bench.identify_if_free(centred(7_100_000, 500))
    joined(bench._errand)
    assert bench.sent == 5 and not bench.identity.owed


@pytest.mark.parametrize('mode', [
    *MODES, 'station', 'burst', 'sabir', 'rtty', 'pactor-1', 'pactor-2', 'pactor-3', 'pactor-4',
    'unattended-data2g', 'unattended-ardop', 'unattended-burst',
    pytest.param('pactor-encrypted', marks=pytest.mark.slow),
])
def test_long_chat_identification(mode, tmp_path, monkeypatch, request):
    from hfmodem.tests.contact.test_peer import long_terminal_chat

    protocol = mode.removeprefix('unattended-')
    unattended = protocol != mode
    if protocol == 'station':
        bench = request.getfixturevalue('bench')
        return station_contact(bench, 'vara', bench.authority(), 'cw', False)
    if protocol in ('ardop', 'burst'):
        bench = request.getfixturevalue('bench')
        bench._attended = lambda sid: sid == 'keyboard'
        authority = bench.authority('host' if unattended else 'keyboard')
        ardop_contact(bench, request.getfixturevalue('ardop_link'), protocol == 'burst',
                      monkeypatch, authority, 'cw', not unattended)
    elif protocol == 'data2g':
        data2g_contact(request.getfixturevalue('link_station'), attended=not unattended)
    elif protocol == 'sabir':
        sabir_contact()
    elif protocol == 'rtty':
        rtty_over(tmp_path)
    elif protocol == 'pactor-encrypted':
        from hfmodem.tests.shrike.test_encrypted_link_id import Provider, check, contact
        sides = contact(tmp_path, monkeypatch, level=1, seconds=1810, sender=0, provider=Provider(), cwid='4 2')
        check(sides, 1, 0, 1810)
    elif protocol.startswith('pactor-'):
        from hfmodem.shrike import arq
        from hfmodem.shrike.spec import Protocol
        from hfmodem.tests.shrike.test_host_cwid import pending_interval
        level = Protocol(protocol.upper())
        tx, host, packets, original = pending_interval(tmp_path, protocol=level, original=b'Hi')
        assert host.protocol == level and packets[0][1] == original
        answers = []
        host.send_cs = lambda *a, **kw: answers.append(a)
        host.arq.role = arq.IRS
        host.tick()
        assert host.arq.role == arq.IRS and len(packets) == len(answers) == 1
        assert not tx.live.sent and not tx.rig.edges
    if not unattended and protocol not in ('sabir', 'rtty'):
        carrier = 'ardop' if protocol == 'burst' else protocol.split('-')[0]
        long_terminal_chat(tmp_path, carrier, True)


def sabir_contact():
    from hfmodem.sabir.arq import wire
    from hfmodem.tests.sabir.test_m4 import _connected_initiator

    now = [0.]
    io, fsm = _connected_initiator(now)
    io.controls.clear()
    for _ in range(4):
        now[0] += 610
        fsm.on_host_data(b'Hello')
        seq, _, _, count = io.datas[-1]
        fsm.on_control(wire.Control(wire.ACK, fsm.session, seq=seq,
                                    mask=wire.cw_mask(range(count)), aux=wire.ack_aux(None)))
        assert not io.controls
    assert len(io.datas) == 4
    fsm.on_host_disconnect()
    assert [(c.type, c.call) for c in io.controls] == [(wire.DISC, 'ALICE')]


def rtty_over(tmp_path):
    from hfmodem.tests.lanner.air import retire
    from hfmodem.tests.lanner.test_answer import Pair

    pair = Pair(tmp_path, id_interval_s=40, timeout_s=25)
    try:
        pair.admitted()
        pair.answer.send('HELLO\n')
        assert pair.run(20, lambda: pair.answer.sent)
        pair.answer.pause()
        pair.heard('HELLO')
        before = list(pair.board.audio.keyed)
        pair.run(130)
        assert pair.board.audio.keyed == before and [row['kind'] for row in pair.answer.ids] == ['greeting']
        pair.answer.end('done')
        pair.heard('K1ABC DE N0BBS SK')
        assert [row['kind'] for row in pair.answer.ids] == ['greeting', 'closing']
    finally:
        retire(pair.board)
        retire(pair.caller)


def data2g_contact(station, *, attended, closer='N0AAA', id_mode='mode', long=True):
    from random import Random

    from hfmodem.goshawk.messages import read_control, unpack
    from hfmodem.goshawk.receive import receive
    from hfmodem.station.link import GoshawkLink
    from hfmodem.tests.goshawk.test_receive import channel

    calls = ('N0AAA', 'K1BBB-7')
    received = [bytearray(), bytearray()]
    ends = [[], []]
    modems = []
    marked = []

    def transmit(audio, *, identifies, **kw):
        marked.append(identifies)
        return round(now*48000) + len(audio)*6

    for i, call in enumerate(calls):
        identity = Identity(call.partition('-')[0], mode=id_mode)
        arbiter = SimpleNamespace(identity=identity, contact_attended=attended, receive_boundary=(0, 0))
        lane = GoshawkLink(SimpleNamespace(cfg=station.cfg, arbiter=arbiter))
        lane.contact.admit = lambda **kw: True
        lane.transmit = transmit
        modem = lane.modem_factory()
        assert not modem.attended
        modem.session.random = Random(i)
        modem.observer = SimpleNamespace(modem_data_received=received[i].extend,
                                         modem_over=lambda *args, log=ends[i]: log.append(args))
        modem.set_mycall([call])
        modem.set_listen(True)
        modems.append(modem)

    a, b = sessions = [m.session for m in modems]
    a.connect(*calls, 1., 0x1234)
    lines = [b'hello\r', b'how are you\r', b'fine here\r', b'goodbye\r'] * 4 if long else []
    writes = iter(enumerate(lines))
    write = next(writes, None)
    close = 1610 if long else 12
    ids = []
    closing = []
    answer_end = None
    now = 0.
    while any(s.active for s in sessions):
        i = int(b.due < a.due)
        sender, peer = sessions[i], sessions[1-i]
        if write and 10+100*write[0] <= sender.due:
            now = max(now, 10+100*write[0])
            assert modems[0].connected and modems[0].attended == attended
            a.write(write[1], now)
            write = next(writes, None)
            continue
        if close <= sender.due:
            now = max(now, close)
            assert a.link and b.link
            sessions[calls.index(closer)].disconnect(now)
            close = float('inf')
            continue
        assert now <= sender.due < (1665 if long else 90)
        if sender.action == 'final':
            assert sender.due == now+.12
        elif sender.action == 'id':
            assert sender.due == answer_end+2.5
        now = sender.due
        bursts = sender.tick(now)
        assert bursts
        modems[i]._send(bursts)
        names = []
        for j, burst in enumerate(bursts):
            wave = burst.render()
            rx = receive(channel(wave, 20, int(now*100)))
            assert rx and rx.header == burst.header
            public = read_control(rx, 0, 0) if not burst.call else None
            if public and 16 in public[0].ext:
                name = unpack(int.from_bytes(public[0].ext[16][:8], 'big'), 64)
                assert name == calls[i]
                names.append(name)
                if sender.link:
                    assert not attended and j == 0 and len(bursts) == 2
                    ids.append(name)
            now += len(wave)/8000
            assert peer.hear(rx, now)
            if not sender.link and calls[i] != closer and j == 0:
                answer_end = now
        assert marked.pop() == bool(names)
        if not sender.link and not sender.call:
            closing.append((calls[i], len(bursts), names))
        for modem in modems:
            modem._release()

    assert ends == [[(True, 0)], [(True, 0)]]
    assert received == [b'', b''.join(lines)]
    if attended or not long or id_mode == 'none':
        assert not ids
    else:
        assert ids.count(calls[0]) >= 3
    other = calls[1-calls.index(closer)]
    if id_mode == 'none':
        assert closing == [(other, 1, [])]
    else:
        assert closing == [(other, 2, [other]), (closer, 1, [closer])]


def ardop_contact(bench, ardop_link, burst, monkeypatch, authority, mode, attended):
    from hfmodem.besra.station_runtime import _Observer
    from hfmodem.besra.arq import modem
    from hfmodem.besra.sim.air import StepAir
    from hfmodem.tests.besra.test_integration import Recorder

    monkeypatch.setattr(modem, 'ID_INTERVAL_S', 30.)
    air = StepAir()
    identity = bench.identity = Identity('W9SSJ', interval_s=25, mode=mode, clock=lambda: air.clock)
    ours, peer = ardop_link.core, modem.BesraModem(burst=burst)
    observer = Recorder('station')
    ardop_link.set_burst(burst)
    ardop_link.set_mycall('W9SSJ')
    ardop_link.authority = authority
    ardop_link._observer = observer
    ours.set_cwid(True)
    ours.start(_Observer(ardop_link))
    peer.set_mycall('K7ABC')
    peer.set_listen(True)
    received = bytearray()
    remote = Recorder('peer')
    remote.modem_data_received = lambda kind, data: received.extend(data) if kind == 'ARQ' else None
    peer.start(remote)
    output = ours.audio_out
    air.join(ours)
    deliver = ours.audio_out

    traffic = []
    def transmit(samples):
        stream = ours._burst.stream if burst else None
        own_data = bool(ours.emitting['payload_bytes']) and not (stream is not None and stream.answering)
        traffic.append((ours.connected, ours.emitting['packet_kind'], ours._clock, ours.emitting_call, own_data))
        output(samples)
        deliver(samples)

    ours.audio_out = transmit
    air.join(peer)
    assert ardop_link.contact.admit(authority=authority)
    (ours.burst_connect if burst else ours.connect)('K7ABC')
    air.run(28, quiet_ticks=1000)
    assert ours.connected and peer.connected and identity.unnamed
    assert identity.owed == identifies(mode)
    assert ours.attended == attended
    assert not identity.due or attended
    with pytest.raises(ValueError, match='idle'):
        ours.send_id()
    lines = [b'Good morning\r', b'Fine here\r', b'Goodbye\r']
    for end, line in zip((48, 85, 120), lines):
        check_id_requests(bench, authority)
        ours.transmit(line)
        air.run(end, quiet_ticks=1000)
        assert ours.connected
        assert observer.rx.count(b'W9SSJ') == (0 if attended else {48: 0, 85: 1, 120: 2}[end])
    assert received == b''.join(lines)
    since, ids = None, 0
    for i, (up, label, at, named, own_data) in enumerate(traffic):
        due = not attended and since is not None and at - since >= modem.ID_INTERVAL_S
        if label.startswith('IDFrame'):
            assert up and due and label == 'IDFrame' and named == 'W9SSJ'
            linked, _, when, _, following = traffic[i+1]
            assert linked and when == at and following
            ids += 1
        elif up and own_data:
            assert not due
        if named:
            since = None
        elif since is None:
            since = at
    assert ids == (0 if attended else 2)
    assert observer.rx.count(b'W9SSJ') == ids
    observer.rx.clear()
    peer.disconnect()
    air.run(170, quiet_ticks=1000)
    ardop_link._refresh()
    assert observer.disconnected and observer.rx.count(b'W9SSJ') == 1
    assert traffic[-1][:2] == (False, 'IDFrame + CWID')
    assert bench.contact is None and not identity.unnamed and not identity.owed
    assert 'ident' not in bench.last_sent and not bench.identify_if_free(centred(7_100_000, 500))


@pytest.mark.parametrize('outcome, release', [
    ('whole', 0), ('cut', 0), ('other call', 0), ('silent', 0), ('whole', 81)])
def test_only_a_complete_ardop_id_for_this_station_settles_the_debt(
        bench, ardop_link, outcome, release):
    from hfmodem.tests.besra.test_integration import Recorder

    now = 0
    identity = bench.identity = Identity('W9SSJ', interval_s=80, clock=lambda: now)
    ardop_link.set_mycall('K7ABC' if outcome == 'other call' else 'W9SSJ')
    if outcome == 'silent':
        ardop_link.set_drivelevel(0)
    ardop_link.core.start(Recorder('station'))
    assert ardop_link.contact.admit()
    bench.submit(req(protocol='ardop'))
    now = release
    ardop_link.contact.close()
    assert identity.owed and not identity.due
    now += 5
    assert identity.owed and not identity.due
    assert ardop_link.contact.admit()
    if outcome == 'cut':
        bench.audio.edges.clear()
        bench.audio.wait_gate = threading.Event()
        thread, results = background(ardop_link.core.send_id)
        assert bench.audio.wait_entered.wait(20) and bench.rig.keyed
        bench.stop()
        joined(thread)
        assert isinstance(results[0], BurstInvalidated)
    else:
        ardop_link.core.send_id()
    ardop_link._refresh()
    assert bench.contact is None and not identity.due
    now = release + 80
    assert identity.owed is (outcome != 'whole')
    assert identity.station_owes is (outcome != 'whole')


def test_ardop_none_leaves_sendid_to_the_host(bench, link_station, request):
    from hfmodem.tests.besra.test_integration import Recorder

    bench.identity = Identity('W9SSJ', mode='none')
    link_station.cfg.station = config.Station(mycall='W9SSJ', id_mode='none')
    modem = request.getfixturevalue('ardop_link')
    modem.set_mycall('W9SSJ')
    core = modem.core
    core.start(Recorder('station'))
    assert modem.contact.admit()
    core._emit_samples(np.ones(1200, dtype='<i2'), label='DISC')
    assert bench.identity.unnamed
    core._identify_on_close('peer_disc')
    core._owe_identification()
    assert not core.owes_identification and bench.sent == 1
    core.send_id()
    assert not bench.identity.unnamed and bench.sent == 2


@pytest.mark.parametrize('closer', ['N0AAA', 'K1BBB-7'])
@pytest.mark.parametrize('id_mode', ['mode', 'none'])
def test_data2g_goodbye_answer_and_closing_ids(link_station, closer, id_mode):
    data2g_contact(link_station, attended=False, closer=closer, id_mode=id_mode, long=False)


def test_data2g_none_suppresses_interval_ids(link_station):
    data2g_contact(link_station, attended=False, id_mode='none')


def test_only_unidentified_output_owes_an_id(arb):
    """An idle station keys no ID, and neither does one whose last emission named
    it; anything else owes one an interval after its first unidentified emission,
    or at once when its communication ends."""
    identity = arb.identity
    identity._last -= 11 * 60
    assert not identity.due
    arb.submit(req(at=int(arb.audio.samples) + 100))
    assert not identity.due, 'a quiet spell before the first burst made its ID due mid-handshake'
    arb.submit(req(at=int(arb.audio.samples) + 100))
    identity._last -= identity.interval_s
    assert identity.due
    identity.end(identified=True)
    identity._last -= 11 * 60
    assert not identity.due
    arb.submit(req(at=int(arb.audio.samples) + 100))
    assert not identity.due
    identity.end()
    assert identity.due


def test_an_id_a_new_contact_went_ahead_of_waits_for_its_end(arb):
    identity = arb.identity
    arb.submit(req(at=int(arb.audio.samples) + 100))
    identity.end()
    assert arb.id_first and arb.claim_contact('vara') is None
    arb.answer_before_id = True
    token = arb.claim_contact('vara')
    assert token is not None and not identity.due
    arb.submit(req(at=int(arb.audio.samples) + 100))
    arb.release_contact('vara', token)
    assert identity.due, 'the new contact ended with the ID still owed'
    token = arb.claim_contact('vara')
    identity._last -= identity.interval_s
    assert identity.carried and not identity.due and not arb.id_first
    identity.note_sent()
    arb.release_contact('vara', token)
    assert not identity.due


def test_a_burst_cut_after_it_keyed_still_owes_an_id(arb, monkeypatch):
    finish = arb._await_finish

    def halted(flight):
        end = finish(flight)
        flight.stop.set()
        return end
    monkeypatch.setattr(arb, '_await_finish', halted)
    with pytest.raises(BurstInvalidated):
        arb.submit(req(at=int(arb.audio.samples) + 100))
    identity = arb.identity
    assert not identity.due
    identity._last -= identity.interval_s
    assert identity.due


class ClockedCard(Card):
    """Capture arrives a whole block at a time; the output keeps continuous time."""

    def __init__(self, blocksize, now):
        super().__init__(tx=0)
        self.blocksize, self.n = blocksize, now
        self.samples = now // blocksize * blocksize

    def arm_burst(self, samples, at):
        at = max(at, self.samples + self.lat + arm_notice(self.blocksize))
        self.pending = samples, at
        return at


@pytest.mark.parametrize('settle_ms', [30, 40])
@pytest.mark.parametrize('blocksize', [128, 512, 1024])
def test_a_burst_queued_in_time_has_its_whole_settle(rig, monkeypatch, blocksize, settle_ms):
    settle, at = settle_ms * 48, 200_000
    first = max(settle, arm_notice(blocksize) + 1152)
    key = rig.key
    for early in range(first, first + blocksize, max(blocksize // 5, 1)):
        card, keyed = ClockedCard(blocksize, at - early), []
        monkeypatch.setattr(rig, 'key', lambda *a, **kw: (keyed.append(card.n), key(*a, **kw))[1])
        TxArbiter(card, rig).submit(req(at=at, settle_s=settle_ms / 1000))
        assert keyed == [at - settle]
