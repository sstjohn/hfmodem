# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Wide rates require a mark and consent on this link, in both directions."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.besra.burst import wire
from hfmodem.besra.burst.formats import format_at
from hfmodem.besra.burst.stream import reads_at
from hfmodem.besra.host.run_server import _burst_settings, parser
from hfmodem.core import config
from .test_burst import Path, TimedAir, on_burst, pair, payload, run_until, stream


def transfer(width, *, wide=(True, True), marked=(True, True), verb='connect',
             noise=1100, fade=0., after_open=None, size=9000):
    air = TimedAir(noise)
    air.fade = fade
    air, a, b, ao, bo = pair(width, air=air)
    sent = []
    for m, enabled, recognize in zip((a, b), wide, marked):
        m.wide, m.marked = enabled, recognize

        def send(audio, modem=m, key=m.audio_out):
            flight = modem._burst.stream
            if flight and flight._flight_fmt and 'x' in modem.emitting['packet_kind']:
                sent.append((flight._flight_fmt.id, modem.emission_bandwidth))
            key(audio)

        m.audio_out = send
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    start = air.clock
    if after_open is not None:
        air.fade = after_open
    a.transmit(payload(size))
    while len(bo.rx) < size and air.clock < start + 180:
        air.step()
    assert bytes(bo.rx) == payload(size)
    return air.clock - start, sent


@pytest.fixture(autouse=True)
def challenges(monkeypatch):
    monkeypatch.setattr(wire.secrets, 'token_bytes', np.random.default_rng(5).bytes)


def test_two_marked_stations_deliver_sooner_only_with_both_opted_in():
    fast, frames = transfer(2000)
    assert any(25 <= fid <= 31 for fid, _ in frames)
    ordinary, frames = transfer(2000, wide=(True, False))
    assert frames and all(not 25 <= fid <= 31 for fid, _ in frames)
    assert fast < ordinary


@pytest.mark.parametrize('marked', [(True, False), (False, True), (True, True)])
def test_direct_burst_call_checks_the_marks(marked, monkeypatch):
    flags = []
    pack = wire.Control.pack

    def record(control):
        raw = pack(control)
        flags.append(raw[2] & 0x20)
        return raw

    monkeypatch.setattr(wire.Control, 'pack', record)
    # At this level a wide form is the fastest by more than one step of a level report.
    _, frames = transfer(2400, marked=marked, verb='burst_connect', noise=900)
    assert flags and any(flags) == all(marked)
    assert any(25 <= fid <= 31 for fid, _ in frames) == all(marked)


@pytest.mark.parametrize('width', [500, 1000, 2000, 2400])
def test_stock_flags_and_narrow_sessions_do_not_enable_wide(width):
    sender = stream(width=width, wide=True)
    control = bytearray(wire.Control(wire.ANSWERING, short=True, encryption=2).pack())
    control[2] |= 8
    sender._take(wire.Control.unpack(control), False)
    assert all(f.id not in range(25, 32) for f in sender._full)
    control[2] |= 32
    answer = wire.Control.unpack(control)
    assert answer.wide and answer.short and answer.encryption == 2 and answer.step == 0
    sender._take(answer, False)
    assert [f.id for f in sender._full if 25 <= f.id <= 31] == (list(range(25, 32)) if width >= 2000 else [])
    assert wire.Control.unpack(sender._control(wire.POLL)[2][0][:18]).wide == (width >= 2000)


def test_measured_rates_compete_on_payload_per_turn():
    for width in (2000, 2400):
        sender = stream(width=width, wide=True)
        sender._take(wire.Control(wire.ANSWERING, wide=True), False)
        for fid in range(25, 32):
            fmt = format_at(fid, width)
            sender.path = reads_at(fmt) + sender.margin
            chosen = sender._choose(9000, 23.)
            assert reads_at(chosen) <= reads_at(fmt)
        sender.path = 35.
        assert sender._choose(9000, 23.).id == 13


def test_standalone_recognition_and_consent_are_separate(monkeypatch):
    monkeypatch.delenv(config.STATION_ENV, raising=False)
    modem = SimpleNamespace()
    for flags, enabled in [([], (False, False)), (['--wide'], (False, True)),
                           (['--recognize', '--wide'], (True, True))]:
        _burst_settings(modem, parser().parse_args(flags))
        assert (modem.marked, modem.wide) == enabled


def test_profile_and_both_transmit_edges_limit_selection_before_keying(monkeypatch):
    from hfmodem.core import occupied
    from hfmodem.core.regulatory import Control, profile
    from hfmodem.station.link import Waveform

    _, modem, *_ = pair(2000)
    dial = 14_100_000
    cfg = SimpleNamespace(profile=profile('part97', licence='extra'), control=Control.LOCAL,
                          declared_power_w=25, resolved_profile={})
    modem.burst_limits(cfg, lambda: dial)

    def choices():
        sender = stream(width=2000, wide=True, permits=modem.permits_burst)
        sender._take(wire.Control(wire.ANSWERING, wide=True), False)
        return [f.id for f in sender._full if 25 <= f.id <= 31]

    wide = list(range(25, 32))
    assert choices() == wide
    for fid in (5, 16, 25, 31, 38, 42):
        hz = format_at(fid, 2000).emission_hz
        emission = Waveform('ardop', 12000, str(hz)).emission(dial, drift_hz=0)
        assert emission.span == (dial + 1500 - hz / 2, dial + 1500 + hz / 2)
    dial = 14_147_100
    assert modem.permits_burst(format_at(16, 2000).emission_hz)
    assert not choices()
    dial = 14_100_000
    monkeypatch.setattr(occupied, 'BURST_WIDE_HZ', 2820)
    assert not choices()
    cfg.profile = profile('unregulated', because='offline')
    modem.burst_limits(cfg, lambda: dial)
    assert choices() == wide
    for band in [(100, 3000), (0, 2900)]:
        modem.tx_passband_hz = band
        assert not choices()


@pytest.mark.parametrize('verb', ['connect', 'burst_connect'])
def test_narrow_transmit_filter_offers_2000_and_skips_spread(verb):
    air, a, b, ao, bo = pair(2400, Path(noise=300))
    a.tx_passband_hz = (250, 2750)
    getattr(a, verb)('K7ABC', 5)
    assert run_until(air, lambda: on_burst(ao) and on_burst(bo), 60)
    assert a._burst.width == b._burst.width == 2000


def test_joined_transmission_declares_the_wider_part():
    _, modem, *_ = pair(2000)
    sender = stream(width=2000, wide=True, snr=21, outbound=payload(9000))
    sender._take(wire.Control(wire.ANSWERING, wide=True), False)
    parts = sender.next(0.)
    frame = parts[-1][0]
    assert 25 <= frame.id <= 31
    seen = []
    modem.audio_out = lambda x: seen.append(modem.emission_bandwidth)
    modem._burst._key(parts, sender.session, 'Burst.data')
    assert seen == [frame.emission_hz]
    assert modem.emission_bandwidth == 2000


def test_station_host_and_modem_share_the_offer_and_transmit_limits(monkeypatch):
    from hfmodem.besra import decoder_process
    from hfmodem.station import hosts
    from hfmodem.station.link import BesraLink
    from ..core.test_config import base
    from .test_station_runtime import station

    raw = base()
    raw['station']['recognize'] = True
    raw['protocols']['ardop'] = dict(bandwidth=2400, wide=True)
    name = config.parse(raw).selected_rig
    profile = raw['rig'].setdefault('profiles', {}).setdefault(name, {})
    profile['tx_passband_hz'] = [120, 2880]
    st, _ = station()
    st.cfg = config.parse(raw)
    monkeypatch.setattr(decoder_process, 'DecoderProcess', lambda: SimpleNamespace(close=lambda: None))
    lane = BesraLink(st)
    try:
        st.lanes = {'ardop': lane}
        server = hosts._build_one('ardop', st.cfg.protocols['ardop'], st).server
        assert server._cfg['ARQBW'] == '2400MAX'
        modem = lane.modem.core
        assert modem.marked and modem.wide and modem._burst_wide
        assert modem.permits_burst(format_at(5, 2400).emission_hz)
        assert not modem.permits_burst(format_at(25, 2400).emission_hz)
    finally:
        lane.stop()
