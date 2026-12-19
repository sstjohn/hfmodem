# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hfmodem.kestrel.arq import frames as F
from hfmodem.kestrel.arq.fsm import ArqConfig, ArqFsm, State
from .test_arq_teardown import _Clock, _IO, _receive_control, _Result


class IO(_IO):
    def __init__(self):
        super().__init__('answerer')
        self.pending = []

    def on_pending(self, cancel=False):
        self.pending.append(cancel)


def answerer(timeout=30):
    clock, io = _Clock(), IO()
    h = ArqFsm(io, ArqConfig(incoming_timeout_s=timeout), clock=clock)
    h.on_host_listen(True)
    _receive_control(h, F.CR)
    assert h.state == State.CONNECTING
    return h, io, clock


def test_a_native_responder_ends_unanswered_acquisition_after_30_seconds():
    h, io, clock = answerer()
    start = clock.t
    for elapsed in (8, 16, 24, 29.99):
        clock.t = start + elapsed
        h.on_timer()
        assert h.state == State.CONNECTING
    assert h._connect_retries == 3
    clock.t = start + 30
    h.on_timer()
    assert h.state == State.LISTENING
    assert io.pending == [False, True]
    count = len(io.sent)
    clock.advance(3600)
    h.on_timer()
    assert len(io.sent) == count and h._t_connect is None
    assert 'CONNECTED' not in io.events


def test_a_matching_request_renews_the_native_incoming_deadline():
    h, io, clock = answerer()
    clock.advance(17)
    _receive_control(h, F.CR)
    clock.advance(29.99)
    h.on_timer()
    assert h.state == State.CONNECTING
    clock.advance(.02)
    h.on_timer()
    assert h.state == State.LISTENING
    assert io.pending == [False, False, True]


def test_an_unrelated_request_does_not_renew_incoming_acquisition():
    h, io, clock = answerer()
    clock.advance(17)
    control = F.Control(ctype=F.CR, seq=0, src='N0XYZ', dst='W9SSJ', bw='500')
    payload, marker = F.encode_control(control)
    h.on_rx_frame(F.classify(_Result(payload, marker)))
    clock.advance(13)
    h.on_timer()
    assert h.state == State.LISTENING
    assert io.pending == [False, True]


def test_confirming_the_link_clears_the_incoming_deadline():
    h, io, clock = answerer()
    _receive_control(h, F.CF)
    assert h.state == State.CONNECTED
    clock.advance(31)
    h.on_timer()
    assert h.state == State.CONNECTED
    assert io.pending == [False]


def test_the_incoming_wait_can_be_configured():
    h, io, clock = answerer(timeout=45)
    clock.advance(44.99)
    h.on_timer()
    assert h.state == State.CONNECTING
    clock.advance(.02)
    h.on_timer()
    assert h.state == State.LISTENING
    assert io.pending == [False, True]
