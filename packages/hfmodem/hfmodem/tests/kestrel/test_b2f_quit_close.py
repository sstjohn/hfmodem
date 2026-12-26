# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""B2F's quit is closed by the station that sent it.

handover2 (2026-08-26, BW2300, W9SSJ calling W1AW): the answering
station keys `FQ\\r` alone as a 3-byte over, 21.82-26.165 s on its side; the
caller answers with its ordinary 11-symbol control burst, and 0.09 s behind
that answer the quitter keys its close at 26.905 s and then its CW ident,
with no turn release and no host DISCONNECT. The caller keys nothing after
its answer.
"""
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.vara import vara_arq as VA, vara_frames as VF, vara_mfsk as MK
from . import corpora
from .test_idle_poll import clock as clock, _Clock, _station

QUIT = b"FQ\r"
HANDOVER2 = corpora._side("20260826-140728-handover2", "b2a")
#: Where the quitter's close starts on its side of the tape.
PEER_CLOSE_AT = 26.905


def _kinds(io) -> list:
    kinds = []
    io.tx_metadata = lambda **metadata: kinds.append(metadata["packet_kind"])
    return kinds


def _quit_keyed(bw: str, role: str):
    hs, io = _station(bw)
    hs.role = role
    hs.turn = VA._TURN_OURS
    if bw == "500":
        hs._rec500 = phy.level_key("500", 3)
    kinds = _kinds(io)
    hs.send(QUIT)
    assert hs._tx_pending is not None and kinds == ["data"], io.msgs
    return hs, io, kinds


@pytest.mark.parametrize("role", ["responder", "initiator"])
@pytest.mark.parametrize("bw", ["2300", "500"])
def test_an_answered_quit_is_followed_by_the_close_and_never_a_release(bw, role):
    hs, io, kinds = _quit_keyed(bw, role)
    hs._took_control_burst()
    close = (VF.SESSION_DISCONNECT_REQ if role == "initiator"
             else VF.SESSION_DISCONNECT_REQ_RESPONDER)
    assert kinds == ["data", close.name], io.msgs
    assert hs.state == VA.VaraState.DISCONNECTED


def test_a_refused_quit_is_keyed_again_before_anything_closes():
    hs, io, kinds = _quit_keyed("2300", "responder")
    over = hs._tx_pending[1]
    hs._retry_data_over(peer_asked=True)
    assert kinds == ["data", "data"] and hs._tx_pending[1] == over, io.msgs
    assert hs.state == VA.VaraState.CONNECTED


def test_a_quit_behind_other_bytes_hands_over_as_before():
    hs, io = _station("2300")
    hs.turn = VA._TURN_OURS
    kinds = _kinds(io)
    hs.send(b"FF\r")
    hs._took_control_burst()
    assert kinds == ["data", VF.SESSION_TURN_RELEASE.name], io.msgs
    assert hs.state == VA.VaraState.CONNECTED


def test_a_chat_line_reading_fq_is_only_text():
    hs, io = _station("2300")
    hs.chat = True
    hs.turn = VA._TURN_OURS
    kinds = _kinds(io)
    hs.send(QUIT)
    hs._took_control_burst()
    assert hs.state == VA.VaraState.CONNECTED and not any(
        k.startswith("session-disconnect") for k in kinds), io.msgs
    hs._deliver_block(QUIT)
    assert hs._peer_quit_at is None


def test_the_host_sees_disconnected_after_an_answered_quit_without_asking():
    from hfmodem.kestrel.host.vara_modem import VaraHostModem
    from .test_compression import IO
    from .test_vara_host_modem import Observer
    modem = VaraHostModem(IO(), bandwidth="2300", clock=_Clock.monotonic)
    observer = Observer()
    modem.start(observer)
    hs = modem.station
    hs.caller, hs.called, hs.role = "W9SSJ", "W1AW", "responder"
    hs.state, hs.turn = VA.VaraState.CONNECTED, VA._TURN_OURS
    hs._start_compression("OFF")
    modem._connected = True
    modem.transmit(QUIT)
    modem.poll()
    assert hs._tx_pending is not None
    hs._took_control_burst()
    modem.poll()
    assert observer.closes == 1 and not modem.connected


def test_a_host_disconnect_behind_the_peers_quit_waits_for_its_close_then_closes():
    hs, io = _station("2300")
    kinds = _kinds(io)
    hs._deliver_block(QUIT)
    hs.disconnect(acquire=True)
    _Clock.t += VA._QUIT_CLOSE_WAIT_S - 0.1
    hs.disconnect(acquire=True)
    assert kinds == [] and hs.state == VA.VaraState.CONNECTED, io.msgs
    _Clock.t += 0.1
    hs.disconnect(acquire=True)
    assert kinds == [VF.SESSION_DISCONNECT_REQ.name]
    assert hs.state == VA.VaraState.DISCONNECTED


def test_a_host_disconnect_behind_ordinary_bytes_asks_for_the_turn_at_once():
    hs, io = _station("2300")
    kinds = _kinds(io)
    hs._deliver_block(b"FQ\rmore")
    hs.disconnect(acquire=True)
    assert kinds == [VF.SESSION_TURN_REQUEST.name]


@corpora._requires(HANDOVER2, what="the 2026-08-26 handover2 session")
def test_the_recorded_quit_is_answered_and_its_close_ends_the_link():
    hs, io = _station("2300")
    hs.called = "W1AW"
    hs._start_compression("OFF")
    kinds = _kinds(io)
    x = corpora.wav_mono(HANDOVER2)
    delivered = closed = None
    n = 960
    for i in range(int(21.0 * MK.FS), len(x), n):
        _Clock.t = 1000.0 + (i + n) / MK.FS
        hs.on_rx_stream(x[i:i + n])
        if io.host and delivered is None:
            delivered = _Clock.t - 1000.0
        if delivered is not None:
            hs.disconnect(acquire=True)    # the host's DISCONNECT, on every poll
        if hs.state != VA.VaraState.CONNECTED:
            closed = _Clock.t - 1000.0
            break
    assert io.host == [QUIT], io.msgs
    assert len(kinds) == 1 and not kinds[0].startswith("session-disconnect"), (kinds, io.msgs)
    assert closed is not None and closed > PEER_CLOSE_AT, (closed, io.msgs)
    assert closed - delivered < VA._QUIT_CLOSE_WAIT_S
    assert any("closed the link" in m for m in io.msgs), io.msgs
