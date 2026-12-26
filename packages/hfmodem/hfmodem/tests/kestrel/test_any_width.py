# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A station that answers any width: callers at 500, 2300 and 2750 Hz on one dial,
each session at the caller's width, and a caller above the limit reported."""
import numpy as np
import pytest

from hfmodem.kestrel.host.server import HostSession
from hfmodem.kestrel.host.vara_modem import VaraHostModem
from hfmodem.kestrel.vara import vara_arq as VA, vara_frames as VF, vara_mfsk as MK
from hfmodem.tests.kestrel.test_bw2750_answers_2300 import HostIO

WIDTHS = ("500", "2300", "2750")


class WidthIO(HostIO):
    def too_wide(self, called, bw):
        self.host.append(f"UNANSWERED {called} {bw}")


def listening(bw, any_width=True, **kw):
    io = WidthIO()
    hs = VA.VaraStationHandshake(["W9SSJ"], io, bw=bw, any_width=any_width, **kw)
    hs.listen(True)
    return hs, io


def stream(hs, x):
    """Samples streamed when the first answer was keyed, or None."""
    for at in range(0, len(x), 1024):
        keyed = len(hs.io.keyed)
        hs.on_rx_stream(x[at:at + 1024])
        if len(hs.io.keyed) > keyed:
            return at + 1024
    return None


def request(bw, retry=False, shift_hz=0., call="W9SSJ"):
    kind = VF.connect_request_retry(bw) if retry else VF.connect_request(bw)
    x = MK.synth_tones(np.asarray(VF.handshake_tones(call, kind)) + shift_hz * MK.NFFT / MK.FS)
    return np.r_[np.zeros(4800), x, np.zeros(MK.FS // 4)]


@pytest.mark.parametrize("route", ["stream", "bracket"])
@pytest.mark.parametrize("bw", WIDTHS)
def test_each_width_is_answered_at_its_own_and_the_station_listens_on(bw, route):
    hs, io = listening("2750", tx_level=2)
    for retry in (False, True):
        x = request(bw, retry)
        stream(hs, x) if route == "stream" else hs.on_rx_audio(x)
        np.testing.assert_allclose(io.keyed[-1], MK.synth_burst("W9SSJ", VF.connect_response(bw)))
        assert hs.bw == bw and hs.tx_level == (2 if bw == "2750" else None)
        assert hs.over_continue == hs.over_continue_after == VA.over_continue_default(bw)
        assert hs._rec500 == VA._phy.base_level(bw)
        hs.state = VA.VaraState.DISCONNECTED
        hs.listen(True)
        assert (hs.bw, hs.tx_level) == ("2750", 2)
        assert hs.over_continue == VA.over_continue_default("2750")
    assert len(io.keyed) == 2


@pytest.mark.parametrize("route", ["stream", "bracket"])
@pytest.mark.parametrize("limit,asked", [("500", "2300"), ("500", "2750"), ("2300", "2750")])
def test_a_caller_above_the_limit_is_reported_and_not_answered(limit, asked, route):
    hs, io = listening(limit)
    x = request(asked)
    stream(hs, x) if route == "stream" else hs.on_rx_audio(x)
    assert not io.keyed and io.host == [f"UNANSWERED W9SSJ {asked}"]
    assert hs.state is VA.VaraState.LISTENING and hs.bw == limit
    assert stream(hs, request(limit)) is not None and hs.bw == limit
    assert io.host[1:] == ["PENDING"]


@pytest.mark.parametrize("limit", WIDTHS)
def test_a_request_for_another_station_is_neither_answered_nor_reported(limit):
    hs, io = listening(limit)
    for bw in WIDTHS:
        x = request(bw, call="K7ABC")
        assert stream(hs, x) is None
        hs.on_rx_audio(x)
    assert not io.keyed and not io.host


@pytest.mark.parametrize("hz", [-100., -60., 60., 100.])
@pytest.mark.parametrize("bw", WIDTHS)
def test_a_caller_off_frequency_is_answered_at_its_width(bw, hz):
    hs, io = listening("2750")
    x = request(bw, shift_hz=hz) + np.random.default_rng(1223).normal(0, .05, len(request(bw)))
    assert stream(hs, x) is not None, io.lines
    assert hs.bw == bw


@pytest.mark.parametrize("bw", WIDTHS)
def test_a_weak_request_is_found_as_a_station_set_to_its_width_finds_it(bw):
    """At -8 dB in 3 kHz, and the narrower ones too where the band read is the 2750 one."""
    found = {}
    for limit, any_width in ((bw, False), (bw, True), ("2750", True)):
        found[limit, any_width] = []
        for seed in range(8):
            hs, io = listening(limit, any_width)
            x = request(bw)
            # A 0.5 tone is 0.125 of power; white noise puts an eighth of its own in 3 kHz.
            noise = np.sqrt(.125 / 10 ** -.8 * 8)
            x = x + np.random.default_rng(seed).normal(0, noise, len(x))
            at = stream(hs, x)
            assert at is None or hs.bw == bw
            found[limit, any_width].append(at)
    own = found[bw, False]
    assert found[bw, True] == own
    heard = sum(at is not None for at in own)
    assert heard >= 6
    assert sum(at is not None for at in found["2750", True]) >= heard - 1


@pytest.mark.parametrize("bw", WIDTHS)
def test_the_offer_grades_a_request_as_a_station_at_its_width_does(bw):
    x = request(bw) + np.random.default_rng(3).normal(0, 1.2, len(request(bw)))
    offers = []
    for limit in (bw, "2750"):
        hs, io = listening(limit)
        assert stream(hs, x) is not None
        offers.append(hs._offer_level)
    assert offers[0] == offers[1]


class Wire:
    def __init__(self):
        self.out = b''

    def sendall(self, data):
        self.out += data

    def close(self):
        pass


@pytest.mark.parametrize("command,answered", [
    ("BW500", {"500"}), ("BW2300", {"2300"}), ("BW2750", {"2300", "2750"}),
    ("BW500MAX", {"500"}), ("BW2300MAX", {"500", "2300"}), ("BW2750MAX", set(WIDTHS)),
    ("BW500MAX2750", set(WIDTHS)), ("BW2750MAX500", {"500"}), ("BW500MAX2300", {"500", "2300"})])
def test_a_host_chooses_one_width_or_every_width_up_to_it(command, answered):
    modem, wire = VaraHostModem(WidthIO()), Wire()
    host = HostSession(wire, Wire(), modem)
    modem.start(host)
    for line in ("MYCALL W9SSJ", command, "LISTEN ON"):
        host._dispatch(line)
    modem.poll()
    assert wire.out == b"OK\r" * 3
    for bw in WIDTHS:
        wire.out = b''
        keyed = len(modem._transport.keyed)
        x = request(bw)
        for at in range(0, len(x), 1024):
            modem.station.on_rx_stream(x[at:at + 1024])
        if bw in answered:
            assert len(modem._transport.keyed) == keyed + 1 and modem.bandwidth == bw
            assert modem.station.io.busy_width == bw
            assert modem.station._take_link_setup(VF.link_setup_frame(
                "K7ABC", bw=bw, high_speed=False, compression="OFF"))
            assert modem.station.io.busy_width == bw
            assert f"CONNECTED K7ABC W9SSJ {bw}\r".encode() in wire.out
            host._dispatch("ABORT")
            modem.poll()
        else:
            assert len(modem._transport.keyed) == keyed
            assert wire.out == (f"UNANSWERED W9SSJ {bw}\r".encode() if "MAX" in command else b'')
        assert modem.station.state is VA.VaraState.LISTENING
        call, _, limit = command[2:].partition("MAX")
        assert modem.bandwidth == (limit or call) and host.bandwidth == call
        assert modem.station.io.busy_width == call


@pytest.mark.parametrize("call,limit", [("500", "2750"), ("2300", "2750"), ("2750", "500")])
def test_outgoing_request_and_listening_after_a_failed_call(call, limit):
    modem, wire = VaraHostModem(WidthIO()), Wire()
    host = HostSession(wire, Wire(), modem)
    modem.start(host)
    for line in ("MYCALL W9SSJ", f"BW{call}MAX{limit}", "LISTEN ON", "CONNECT W9SSJ K7ABC"):
        host._dispatch(line)
    modem.poll()
    assert modem.bandwidth == call
    np.testing.assert_allclose(modem._transport.keyed[-1], MK.synth_burst("K7ABC", VF.connect_request(call)))
    modem.station._disconnected("call refused")
    modem.poll()
    assert modem.station.state == VA.VaraState.LISTENING
    assert modem.bandwidth == limit and modem.station.any_width
    assert stream(modem.station, request(limit)) is not None


@pytest.mark.parametrize("call,limit", [("500", "2750"), ("2300", "2750"), ("2750", "500")])
def test_cq_and_beacon_declare_the_call_width(call, limit):
    io, sent = WidthIO(), []
    io.tx_metadata = lambda **frame: sent.append((frame["packet_kind"], frame["bandwidth_hz"]))
    modem = VaraHostModem(io)
    host = HostSession(Wire(), Wire(), modem)
    modem.start(host)
    for line in ("MYCALL W9SSJ", f"BW{call}MAX{limit}", "LISTEN ON",
                 f"CQFRAME W9SSJ {call}", "BEACONFORCE 20AEN63BCW9SSJ"):
        host._dispatch(line)
        modem.poll()
    assert sent == [("CQ", int(call)), ("BEACON", int(call))]
    assert modem.bandwidth == limit and modem.station.any_width


def test_retune_sets_only_the_next_answer_limit_during_a_contact():
    modem, wire = VaraHostModem(WidthIO()), Wire()
    host = HostSession(wire, Wire(), modem)
    modem.start(host)
    for line in ("MYCALL W9SSJ", "BW500MAX2750", "LISTEN ON"):
        host._dispatch(line)
    modem.poll()
    active = modem.station
    assert stream(active, request("2300")) is not None
    assert active._take_link_setup(VF.link_setup_frame("K7ABC", bw="2300", high_speed=False, compression="OFF"))
    wire.out = b""
    for line in ("BW500MAX500", "BW2300MAX500", "BW500MAX700", "BW500MAXMAX"):
        host._dispatch(line)
    modem.poll()
    assert wire.out.startswith(b"OK\r" + b"WRONG\r" * 3)
    assert modem.station is active and modem.bandwidth == "2300"
    active._disconnected()
    modem.poll()
    assert modem.station.state == VA.VaraState.LISTENING
    assert modem.bandwidth == "500" and modem.station.any_width
