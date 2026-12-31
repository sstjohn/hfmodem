# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Leaving a VARA call: where the close may be keyed, and what is not sent after it is asked."""
import pytest

from hfmodem.core import goodbye
from hfmodem.winlink import B2FSession, MailClient

from . import corpora

kc = corpora.harness("kestrel_connect")


class Clock:
    def __init__(self, monkeypatch):
        self.now = 100.
        monkeypatch.setattr(kc.time, "time", lambda: self.now)
        monkeypatch.setattr(kc.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(kc.time, "sleep", self.pass_)

    def pass_(self, seconds):
        self.now += seconds


class IO(kc._DryIO):
    """`steps` are what each poll finds: (is the gateway keyed, what happens)."""

    receiving = False

    def __init__(self, clock, *steps):
        super().__init__()
        self.clock, self.steps = clock, list(steps)
        self.leaving = goodbye.Goodbye(clock=lambda: clock.now)

    def next_rx_burst(self, timeout, hs=None):
        self.clock.pass_(max(timeout, .1))
        if self.steps:
            self.receiving, act = self.steps.pop(0)
            if act:
                act()


class Link:
    state = kc.VaraState.CONNECTED
    progress = idle_keyed = 0
    data_pending = False
    step = None

    def __init__(self):
        self.calls = []

    def send_no_more(self):
        self.calls.append("send_no_more")

    def idle_keepalive(self):
        self.calls.append("keepalive")


@pytest.fixture
def clock(monkeypatch):
    return Clock(monkeypatch)


def client():
    return MailClient(B2FSession("W9SSJ", target="K7ABC"), lambda data: pytest.fail("sent after leaving"))


def test_the_close_waits_for_the_answer_to_our_over_and_for_the_gateways(clock, capsys):
    hs = Link()
    hs.data_pending = True

    def answered():
        hs.data_pending = False
    io = IO(clock, (False, lambda: io.leaving.request()), (False, None), (True, answered), (True, None),
            (False, None))
    assert not kc.mail_session(hs, io, client(), timeout=600)
    assert hs.calls == ["send_no_more"] and not io.steps
    assert capsys.readouterr().out.count("Closing the link. This can take up to 30 s. Ctrl-C stops at once.") == 1


def test_a_silent_gateway_holds_the_close_only_to_its_time(clock):
    hs = Link()
    hs.data_pending = True
    io = IO(clock)
    io.leaving.request()
    assert not kc.mail_session(hs, io, client(), timeout=600)
    assert io.leaving.overdue and clock.now < 100 + io.leaving.seconds


def test_nothing_the_gateway_says_after_the_request_is_answered():
    leaving = client()
    leaving.leave()
    leaving.on_link_data(b"[RMS-1.4.3.0-B2FHM$]\r;PQ: 12345678\rK7ABC >\r")
    leaving.on_empty_turn()


def test_the_real_station_sends_only_the_over_it_has_keyed():
    from hfmodem.station.mail import VaraLoopback
    transport = VaraLoopback("W9SSJ", "K7ABC")
    transport.peer.hs.listen(True)
    transport.hs.originate("K7ABC", "W9SSJ")
    for _ in range(20):
        if transport.connected:
            break
        transport._pump(rounds=1)
    assert transport.connected
    hs = transport.hs
    hs.send(bytes(range(256)) * 40)
    for _ in range(20):
        if hs._tx_pending is not None:
            break
        transport._pump(rounds=1)
    assert hs._tx_pending is not None
    hs.send_no_more()
    for _ in range(20):
        if not hs.data_pending:
            break
        transport._pump(rounds=1)
    assert not hs.data_pending
    assert 0 < hs.payload_ledger.confirmed < 256 * 40


@pytest.mark.parametrize("step, waits", [(kc._I_CR_SENT, False), (kc._I_LINKSETUP_SENT, True)])
def test_while_calling_it_stops_unless_the_gateway_may_hold_a_link(clock, step, waits):
    class Calling(Link):
        state = kc.VaraState.CONNECTING
        answer_arriving = False
        answer_retry = False
        _linksetup_tx = max_link_setups = 1

        def originate(self, *a, **kw):
            self.calls.append("request")
            return True

        def link_setup_unanswered(self):
            return False

        def resend_link_setup(self):
            self.calls.append("link-setup")

    hs = Calling()
    hs.step = step

    def linked():
        hs.state = kc.VaraState.CONNECTED
    io = IO(clock, (False, lambda: io.leaving.request()), (False, linked))
    assert kc.connect("K7ABC", "W9SSJ", "2300", io, listen_first=0, hs=hs) is waits
    assert hs.calls == ["request"]


def test_asked_while_listening_nothing_is_keyed(clock):
    hs = Link()
    hs.state = kc.VaraState.CONNECTING
    io = IO(clock)

    def busy(seconds, bw=""):
        io.leaving.request()
        return False, -9.
    io.channel_busy = busy
    io.rx_level_range = lambda seconds: (-30., -40., -35.)
    assert not kc.connect("K7ABC", "W9SSJ", "2300", io, listen_first=8, hs=hs)
    assert hs.calls == []


@pytest.mark.parametrize("clear", [True, False])
def test_the_call_begins_once_the_channel_is_clear(clock, monkeypatch, clear):
    hs = Link()
    hs.state = kc.VaraState.CONNECTING
    hs.step = kc._I_CR_SENT
    io = IO(clock)
    io.leaving = goodbye.Goodbye(waiting=True, clock=lambda: clock.now)
    begun = []

    def originate(*a, **kw):
        begun.append(not io.leaving.waiting)
        io.leaving.request()
        return True
    hs.originate = originate
    monkeypatch.setattr(kc, "wait_clear_channel", lambda *a: clear)
    assert not kc.connect("K7ABC", "W9SSJ", "2300", io, hs=hs, pounce_wait=60)
    assert begun == ([True] if clear else []) and io.leaving.waiting is not clear
