# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""The transmitter: the refusals, the kill paths, and what a radio-free bench
can and cannot prove.

Provable here, against a fake rigctld and a recording keying line: every refusal,
the order of key-up and key-down, that no CAT command runs while keyed, that the
watchdog deadline is derived from the burst, that the panic path holds no lock and
never reopens, that an unconfirmed unkey retires the rig, and that the regulatory
gate is consulted on the dial the radio reports.

Not provable here, and marked `hardware` where it is attempted at all: that a pin
moves, that HUPCL drops the line when the process dies, actuation latency, and the
FT-891's response to an RTS edge from a foreign fd.
"""
from __future__ import annotations

import errno
from functools import partial
import os
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import time

import pytest

from hfmodem.core import config, rig as rig_module
from hfmodem.core.cat import RigctldCat
from hfmodem.core.regulatory import Control, Emission, Unregulated, centred
from hfmodem.core.regulatory.part97 import Licence, Part97
from hfmodem.core.rig import Cat, KeyToken, Rig, RigError, StuckTransmitter
from hfmodem.tests.core.fakerig import FakePtt, FakeRigctld
from hfhost.waits import sleep_until
from hfhost.testing.clock_steps import JOIN, step_backward, step_forward

BENCH = Unregulated(because="unit test, no radio present")


def slow_release(rig, monkeypatch, seconds=0.1):
    release = rig.ptt.release
    monkeypatch.setattr(rig.ptt, "release", lambda: (time.sleep(seconds), release())[1])


class SocketPairRig(FakeRigctld):
    def __init__(self, **kwargs):
        listener = Mock()
        listener.getsockname.return_value = ("fake", 0)
        listener.accept.side_effect = OSError("no listener")
        with patch("socket.socket", return_value=listener):
            super().__init__(**kwargs)
        self._sessions = []

    def connect(self, deadline):
        client, server = socket.socketpair()
        worker = threading.Thread(target=self._session, args=(server,), daemon=True)
        self._sessions.append((client, server, worker))
        worker.start()
        return client

    def close(self):
        super().close()
        for client, server, worker in self._sessions:
            for endpoint in (client, server):
                try:
                    endpoint.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            worker.join(6)
            assert not worker.is_alive()
            client.close()
            server.close()


@pytest.fixture
def fake(monkeypatch):
    f = SocketPairRig()
    monkeypatch.setattr(Cat, "_connect", lambda self, deadline: f.connect(deadline))
    yield f
    f.close()


@pytest.fixture(autouse=True)
def _no_leaked_timers():
    """A rig left holding a watchdog leaks a Timer into whatever runs next.

    That is not hypothetical: it killed a whole pytest run, because a stale
    watchdog re-entered the panic path and the re-entry guard called os._exit.
    The guard is now a return, and rigs get closed anyway.
    """
    made: list[Rig] = []
    Rig._made = made
    yield made
    for r in made:
        try:
            r.close()
        except Exception:      # noqa: BLE001 — teardown must not mask a failure
            pass


def make(fake, *, ptt=None, profile=BENCH, transmit=True, armed=True,
         control=Control.LOCAL, mycall="N0CALL", **kw) -> Rig:
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=ptt or FakePtt(),
            profile=profile, control=control, mycall=mycall, transmit=transmit, **kw)
    if armed:
        r.cat.open()
        r._armed = True
        r._cache_dial(fake.freq)
        r.line_state = "low"
    getattr(Rig, "_made", []).append(r)
    return r


def burst(dial=None, bw=500.0, **kw) -> Emission:
    return centred(dial if dial is not None else 7_100_000, bw, **kw)


# --- refusals: nothing keys until everything is true --------------------------

def test_transmit_false_is_a_hard_interlock(fake):
    """Not a preference. The station file's default, and what to set while
    working on the code."""
    r = make(fake, transmit=False)
    with pytest.raises(RigError, match="transmit is disabled"):
        r.key(burst(), why="test", duration_s=1.0)


def test_an_unarmed_rig_refuses(fake):
    r = make(fake, armed=False)
    r.cat.open()
    with pytest.raises(RigError, match="arm"):
        r.key(burst(), why="test", duration_s=1.0)


def test_a_retired_rig_refuses_forever(fake):
    """A transmitter nobody has confirmed is down is not one this program may
    key again."""
    r = make(fake)
    r._retire("an earlier unkey was never confirmed")
    assert r.retired
    with pytest.raises(RigError, match="retired"):
        r.key(burst(), why="test", duration_s=1.0)


def test_keying_twice_is_refused(fake):
    r = make(fake)
    r.key(burst(), why="first", duration_s=0.1)
    with pytest.raises(RigError, match="already keyed"):
        r.key(burst(), why="second", duration_s=0.1)
    r.unkey()


# --- the gate cannot be bypassed ---------------------------------------------

def test_the_regulatory_profile_is_consulted_before_the_line_goes_up(fake):
    """An earlier design had a good gate that nothing called. Making the emission
    an argument to key() means forgetting is a type error."""
    ptt = FakePtt()
    r = make(fake, ptt=ptt, profile=Part97(licence=Licence.GENERAL),
             control=Control.AUTOMATIC)
    fake.freq = 14_078_500          # 14.080 centre: outside the profile's automatic segments
    r.dial()
    with pytest.raises(RigError, match=r"part97 automatic control"):
        r.key(burst(bw=2300.0), why="wide and unattended", duration_s=1.0)
    assert ptt.line is False, "the line went up before the check"


def test_the_check_uses_the_dial_the_radio_reports_not_the_one_we_asked_for(fake):
    """The dial does not stay where you left it."""
    r = make(fake, profile=Part97(licence=Licence.GENERAL), control=Control.AUTOMATIC)
    fake.freq = 13_000_000          # outside the profile's selected segments
    r.dial()
    with pytest.raises(RigError, match=r"part97 placement"):
        r.key(burst(dial=7_100_000), why="stale dial", duration_s=1.0)


def test_a_permitted_emission_keys(fake):
    ptt = FakePtt()
    r = make(fake, ptt=ptt, profile=Part97(licence=Licence.GENERAL))
    fake.freq = 7_100_000
    token = r.key(burst(), why="ok", duration_s=0.1)
    assert isinstance(token, KeyToken) and ptt.line is True
    r.unkey(token)
    assert ptt.line is False


# --- no CAT while keyed ------------------------------------------------------

def test_no_cat_command_runs_while_keyed(fake):
    """The single point every account of a stuck transmitter here agrees on."""
    r = make(fake)
    token = r.key(burst(), why="test", duration_s=0.5)
    with pytest.raises(RigError, match="protected interval|while keyed"):
        r.cat.freq()
    with pytest.raises(RigError, match="protected interval|while keyed"):
        r.tune(7_101_500)
    r.unkey(token)
    r.cat.freq()        # fine again


def test_dial_pin_allows_filter_but_key_blocks_it(fake):
    rig = make(fake)
    with rig.pin_dial():
        assert rig.filter_free and not rig.receiver_free
        rig.key(burst(), why='filter test', duration_s=1)
        assert not rig.filter_free
        rig.unkey()
    assert rig.receiver_free


def test_dial_does_not_query_the_radio_while_keyed(fake):
    r = make(fake)
    token = r.key(burst(), why="test", duration_s=0.5)
    assert r.dial() == r._dial_hz       # the cached value, no CAT traffic
    r.unkey(token)


# --- the watchdog is per burst ----------------------------------------------

@pytest.mark.parametrize("dur,expect", [
    (0.1, 2.1),         # slack floor dominates a short burst
    (1.25, 3.25),       # PACTOR's cycle
    (60.0, 30.0),       # clamped by max_key_s
])
def test_the_deadline_comes_from_the_burst_not_a_flat_ceiling(fake, dur, expect):
    """A flat 30 s cap lets a 1.25 s burst whose audio never arrives hold an
    unmodulated carrier for twenty-nine seconds of someone else's channel."""
    r = make(fake, max_key_s=30.0)
    assert r._deadline(dur, 0.0) == pytest.approx(expect, rel=1e-6)


def test_the_watchdog_brings_the_key_down_and_retires_the_rig(fake):
    ptt = FakePtt()
    r = make(fake, ptt=ptt, max_key_s=0.15)
    r.key(burst(), why="a caller that never returns", duration_s=0.01)
    assert ptt.line is True
    deadline = time.monotonic() + 30
    while ptt.line and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ptt.line is False, "the watchdog never fired"
    assert r.retired and "keyed past" in r.retired_why


def test_a_clean_unkey_cancels_the_watchdog(fake):
    ptt = FakePtt()
    r = make(fake, ptt=ptt, max_key_s=0.2)
    token = r.key(burst(), why="test", duration_s=0.01)
    assert 0 < r.key_left_s <= 0.2
    r.unkey(token)
    assert r.key_left_s is None
    time.sleep(0.4)
    assert not r.retired, "the watchdog fired after a clean unkey"


# --- the panic path ---------------------------------------------------------

def test_panic_releases_the_line_and_never_reopens(fake):
    ptt = FakePtt()
    r = make(fake, ptt=ptt)
    r.key(burst(), why="test", duration_s=1.0)
    r.panic_unkey("bench")
    assert ptt.released and ptt.line is False
    assert "release" in ptt.calls
    assert not any(c.startswith("assert up") for c in ptt.calls[ptt.calls.index("release"):]), (
        "something asserted the line after release — a reopen re-raises RTS")


def test_panic_has_no_keyed_guard(fake):
    """A guard that can suppress the panic is not a safety mechanism."""
    ptt = FakePtt()
    r = make(fake, ptt=ptt)
    assert not r.keyed
    r.panic_unkey("not keyed as far as we know")
    assert ptt.released


@pytest.mark.parametrize("budget,cost,expected", [
    (2.0, 0.0, [0.0, 0.05, 0.15, 0.30]),
    (0.9, 0.35, [0.0, 0.40]),
])
def test_panic_cat_backoff_stays_within_budget(fake, monkeypatch, budget, cost, expected):
    from hfmodem.core import rig as rig_module

    rig = make(fake)
    now, attempts, sleeps = [0.0], [], []

    def sleep(delay):
        sleeps.append(delay)
        now[0] += delay

    def emergency():
        attempts.append(now[0])
        now[0] += cost
        raise RigError("CAT temporarily unavailable")

    monkeypatch.setattr(rig_module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(rig_module, "PANIC_BUDGET_S", budget)
    monkeypatch.setattr(rig.cat, "emergency_unkey", emergency)
    rig.panic_unkey("retry backoff")
    assert attempts == pytest.approx(expected)
    assert sleeps == pytest.approx([0.05 * n for n in range(1, len(expected))])
    assert now[0] <= budget and rig.panic_confirmed is True


def test_panic_confirms_through_an_independent_connection(fake):
    r = make(fake)
    r.key(burst(), why="test", duration_s=1.0)
    r.cat.close()                       # the persistent socket is gone
    r.panic_unkey("bench")              # must still reach rigctld
    assert "+T 0" in fake.log and "+t" in fake.log


def test_an_unconfirmable_unkey_raises_and_retires(fake):
    """Loud on purpose, and `retired` is set before the raise so the program has
    already stopped being able to key even if nobody catches this.

    Both witnesses have to be blind for this to be the right outcome: a driver
    that will not answer TIOCMGET, and a daemon that will not report PTT down.
    With either one talking, the alarm would be a lie.
    """
    r = make(fake, ptt=FakePtt(unreadable=True))
    r.key(burst(), why="test", duration_s=1.0)
    fake.lie_ptt = True                 # rigctld will never report it down
    with pytest.raises(StuckTransmitter, match="remove power"):
        r.panic_unkey("bench")
    assert r.retired


def test_the_keying_line_confirms_what_the_daemon_cannot(fake, capfd):
    """`ptt_type=None` is the only configuration the arm gate accepts, and on it
    both `T 0` and `t` come back ENAVAIL. So the independent CAT path carries no
    evidence on the station as it is actually run.

    That used to mean every panic ended in "CHECK THE RADIO AND REMOVE POWER" —
    on every watchdog and every Ctrl-C — which is exactly how an operator learns
    to stop reading the loudest message in the program.

    The keying line is asked instead, and it is the better witness anyway: it is
    what keys this transmitter, established by asserting each line in turn and
    watching the receiver go deaf on RTS and not on DTR. `release()` reads it back
    between the clear and the close, which is the only moment it can.
    """
    fake.ptt_type = "None"
    r = make(fake)
    assert r.cat.ptt_state() is None, "a daemon with no PTT cannot report one"
    r.key(burst(), why="test", duration_s=1.0)
    r.panic_unkey("bench")               # no alarm: the line answered
    assert r.retired
    assert "keying line reads low" in capfd.readouterr().err


def test_panic_takes_no_lock(fake):
    """The hazard: the arbiter holds its lock, calls key(), blocks in rigctld; the
    watchdog fires and waits behind it. Deadlock, transmitter keyed."""
    r = make(fake)
    r.key(burst(), why="test", duration_s=5.0)
    r._lock.acquire()                   # simulate a caller mid-key
    done = threading.Event()

    def panic():
        try:
            r.panic_unkey("while the lock is held")
        except StuckTransmitter:
            pass
        done.set()

    threading.Thread(target=panic, daemon=True).start()
    assert done.wait(30), "panic_unkey blocked on a lock"
    r._lock.release()


def test_a_keying_line_that_refuses_to_assert_retires_rather_than_pretending(fake):
    r = make(fake, ptt=FakePtt(refuse_assert=True))
    with pytest.raises(RigError, match="cannot key"):
        r.key(burst(), why="test", duration_s=0.1)
    assert r.retired
    assert not r.keyed


def test_a_line_that_reads_high_after_deassert_escalates(fake):
    """It panics and retires, but does not raise — because the radio, asked
    independently, says it is not transmitting.

    That distinction is the point: a stuck line *sensor* is not a stuck
    transmitter, and the radio's own report is better evidence about the air than
    our view of a serial pin. So the rig is retired — something is wrong with the
    keying path and a human should look before it keys again — while the
    unrecoverable case is left to mean what it says.
    """
    r = make(fake, ptt=FakePtt(stick=True))
    token = r.key(burst(), why="test", duration_s=0.1)
    r.unkey(token)
    assert r.retired and "reads high" in r.retired_why
    assert not r.keyed


# --- CAT hygiene ------------------------------------------------------------

def test_an_in_band_negative_rprt_is_an_error_not_a_success(fake):
    """rigctld reports failure by returning `RPRT <negative>` rather than by
    raising. An unchecked reply is an accepted write that did nothing."""
    r = make(fake)
    fake.refuse = True
    with pytest.raises(RigError, match="refused"):
        r.cat.set_freq(7_100_000)


def test_every_command_asks_for_a_framed_reply(fake):
    """`+` is the whole of the framing. A plain get answers with the bare value and
    no terminator, so a reader that waits for `RPRT ` waits for the next command's
    reply — or forever."""
    cat = Cat("127.0.0.1", fake.port)
    cat.open()
    try:
        cat.freq()
        cat.set_freq(7_100_000)
        cat.identify()
        assert fake.log and all(c.startswith("+") for c in fake.log), fake.log
        assert not any("extended_resp" in c for c in fake.log), (
            "hamlib 5 has no such setting: it answers `RPRT -1` and closes the "
            "connection, and the framing was never in it to begin with")
    finally:
        cat.close()


def test_configuration_query_hangup_keeps_control_socket_usable(fake, monkeypatch):
    # The installed Hamlib returns get_conf's complete answer, then drops that
    # connection. A successful ownership check must not poison the next write.
    cat = Cat('127.0.0.1', fake.port)
    cat.open()
    control_socket = cat._sock
    monkeypatch.setattr(fake, '_hangs_up', lambda line: 'get_conf' in line)
    try:
        assert 'ptt_type=RIG' in cat.get_conf('ptt_type')
        assert cat._sock is control_socket
        cat.set_freq(7_208_000)
        assert cat.freq() == 7_208_000
    finally:
        cat.close()


def test_configuration_query_obeys_keyed_guard(fake):
    cat = Cat('127.0.0.1', fake.port)
    cat.open()
    cat.keyed_probe = lambda: True
    try:
        with pytest.raises(RigError, match='protected interval'):
            cat.get_conf('ptt_type')
        assert not any('get_conf' in line for line in fake.log)
    finally:
        cat.close()


def test_a_daemon_that_hangs_up_during_setup_fails_loudly(fake):
    """Refusing a setup command and dropping the connection are one event, and the
    refusal arrives first.

    Swallowing the refusal returned a Cat whose socket was already gone, so every
    later command said "CAT is not open" — from a caller that had done nothing
    wrong, hours of debugging away from the daemon that hung up.
    """
    fake.no_extended = True
    cat = Cat("127.0.0.1", fake.port)
    with pytest.raises(RigError, match=f"no rigctld at 127.0.0.1:{fake.port}:") as exc:
        cat.open()
    assert "Start rigctld first. It owns the CAT port." in str(exc.value)
    # A peer close may surface as EOF, a failed write, a reset on the next read, or
    # on Windows a write the local stack aborted. Check the transport cause rather
    # than the kernel's platform-specific wording.
    cause = exc.value.__cause__
    if isinstance(cause, OSError):
        assert cause.errno in {errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED}
    else:
        assert isinstance(cause, RigError)
        assert str(cause) == "rigctld closed the connection"
    assert cat._sock is None


@pytest.mark.parametrize("failure", [None, errno.EPIPE, errno.ECONNRESET],
                         ids=["eof", "broken-pipe", "reset"])
def test_setup_peer_close_preserves_transport_cause_and_closes_socket(monkeypatch, failure):
    error = OSError(failure, "peer disconnected") if failure is not None else None
    sent = []
    class SetupSocket:
        closed = False
        def settimeout(self, timeout): pass
        def sendall(self, data):
            sent.append(data)
            if len(sent) == 2 and failure == errno.EPIPE:
                raise error
        def recv(self, size):
            if len(sent) == 1:
                return b"set_cache: 0\nRPRT -1\n"
            if failure == errno.ECONNRESET:
                raise error
            return b""
        def close(self): self.closed = True
    sock = SetupSocket()
    monkeypatch.setattr(Cat, "_connect", lambda self, deadline: sock)
    cat = Cat("127.0.0.1", 0)
    with pytest.raises(RigError, match="no rigctld at 127.0.0.1:0:") as exc:
        cat.open()
    assert sent == [b"+\\set_cache 0\n", b"+f\n"]
    if error is None:
        assert isinstance(exc.value.__cause__, RigError)
        assert str(exc.value.__cause__) == "rigctld closed the connection"
    else:
        assert exc.value.__cause__ is error
    assert cat._sock is None and sock.closed


@pytest.mark.realtime
def test_a_reply_with_no_terminator_times_out_rather_than_hanging(fake):
    """The other half of the same discovery: a daemon that ignores the `+` answers
    `f` with `7097500` and nothing else. There is no terminator to read to, so the
    read has to end at its own deadline and say what happened."""
    fake.no_terminator = True
    cat = Cat("127.0.0.1", fake.port)
    try:
        t0 = time.monotonic()
        with pytest.raises(RigError, match="extended-response header|timed out"):
            cat.open()
        assert time.monotonic() - t0 < 2.0
    finally:
        cat.close()


def test_no_rigctld_says_so_plainly():
    # macOS drops a SYN to a bound, non-listening socket; only a released port refuses.
    with socket.socket() as reserved:
        try:
            reserved.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("sandbox denies loopback bind")
        port = reserved.getsockname()[1]
    cat = RigctldCat("127.0.0.1", port)
    with pytest.raises(RigError, match=f"no rigctld at 127.0.0.1:{port}.*It owns the CAT port") as exc:
        cat.open()
    # Windows retries a refused loopback SYN for about two seconds, past the open deadline.
    refused = (ConnectionRefusedError, TimeoutError) if os.name == "nt" else ConnectionRefusedError
    assert isinstance(exc.value.__cause__, refused)
    assert cat._sock is None


def test_missing_cat_field_raises():
    with pytest.raises(RigError, match="missing or ambiguous VFO field"): RigctldCat._field("RPRT 0", "VFO")


def test_tune_believes_the_readback(fake):
    r = make(fake)
    fake.log.clear()
    assert r.tune(7_101_500) == 7_100_000
    assert fake.log == ["+f"]
    fake.freq = 14_105_000
    assert r.tune(7_101_500) == 7_100_000
    assert fake.log[1:] == ["+f", "+F 7100000", "+f", "+f"]
    assert r.dial() == 7_100_000        # centre - 1500


def test_tune_refuses_while_keyed(fake):
    r = make(fake)
    token = r.key(burst(), why="test", duration_s=0.5)
    with pytest.raises(RigError, match="protected interval|while keyed"):
        r.tune(7_101_500)
    r.unkey(token)


# --- the arm gate -----------------------------------------------------------

@pytest.mark.parametrize("name,reported", [("ft891", "FT-891"), ("ftdx10", "FTDX-10")])
def test_default_config_identity_matches_hamlib(fake, monkeypatch, name, reported):
    cfg = config.load(Path(__file__).resolve().parents[5] / "examples" / "station.toml",
                      rig_name=name, environ={})
    fake.model = reported
    cat = RigctldCat(port=fake.port)
    monkeypatch.setattr(cat, "_connect", fake.connect)
    rig = Rig(model=cfg.rig.model, identity=cfg.rig.identity, cat=cat, ptt=None,
              profile=BENCH, control=Control.LOCAL)
    try:
        assert rig.arm(prove_ptt=False).model == reported
    finally:
        rig.close()


def test_arm_refuses_the_wrong_radio(fake):
    fake.model = "Icom IC-7300"
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
            profile=BENCH, control=Control.LOCAL, mycall="N0CALL", transmit=True)
    with pytest.raises(RigError, match="configured for"):
        r.arm(prove_ptt=False)


def test_arm_refuses_an_implausible_dial(fake):
    fake.freq = 42
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
            profile=BENCH, control=Control.LOCAL, mycall="N0CALL", transmit=True)
    with pytest.raises(RigError, match="not an HF dial"):
        r.arm(prove_ptt=False)


def test_arm_refuses_a_radio_that_is_already_transmitting(fake):
    fake.lie_ptt = True
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
            profile=BENCH, control=Control.LOCAL, mycall="N0CALL", transmit=True)
    with pytest.raises(RigError, match="already transmitting"):
        r.arm(prove_ptt=False)


def test_a_dry_arm_reports_ptt_not_keyed(fake):
    fake.ptt_type = "None"
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=FakePtt(),
            profile=BENCH, control=Control.LOCAL, mycall="N0CALL", transmit=True)
    report = r.arm(prove_ptt=False)
    assert report.ptt_proven is False and report.ptt_proof_run is False
    assert "PTT not keyed at arm" in str(report)
    assert report.dial_hz == fake.freq


# --- the arm gate's transmit path -------------------------------------------
#
# These exist because a review traced coverage line by line and found that
# `_prove_ptt` and the ownership check — the two functions in this module that put
# RF on the air — had none at all, because every test set `_armed = True` directly.
# Three of the findings it reported lived exactly there.

def full(fake, **kw):
    """A rig that has not been hand-armed, so arm() really runs.

    `ptt_type = None` is the only daemon configuration the arm gate accepts, and
    it is the one the bench daemon reports. It is also the reason the proof below
    cannot end in PTT PROVEN: a rig with no PTT of its own answers `t` with
    ENAVAIL, so CAT has nothing to say about a line it does not own.
    """
    ptt = kw.pop("ptt", None) or FakePtt()
    fake.ptt_type = kw.pop("ptt_type", "None")
    fake.ptt_line = ptt
    r = Rig(model="ft891", cat=Cat("127.0.0.1", fake.port), ptt=ptt,
            profile=kw.pop("profile", BENCH), control=Control.LOCAL,
            mycall=kw.pop("mycall", "N0CALL"), transmit=kw.pop("transmit", True), **kw)
    getattr(Rig, "_made", []).append(r)
    return r, ptt


def test_proving_the_line_is_a_transmit_path_and_obeys_transmit_false(fake):
    """arm(prove_ptt=True) keys. The module claims nothing keys while transmit is
    false; that was true of key() and false of arm()."""
    r, _ = full(fake, transmit=False)
    with pytest.raises(RigError, match="transmit = false"):
        r.arm(prove_ptt=True)
    r.arm(prove_ptt=False)                  # the non-transmitting path is fine


def test_proving_the_line_refuses_on_a_retired_rig(fake):
    r, _ = full(fake)
    r._retire("an earlier unkey was never confirmed")
    with pytest.raises(RigError, match="retired"):
        r.arm(prove_ptt=True)


def test_the_proof_needs_no_callsign_because_it_identifies_nothing(fake):
    """The proof keys a sideband transmitter with no audio, which emits no RF.
    No callsign is sent, so a callsign setting is not required."""
    r, ptt = full(fake, mycall="")
    r.arm(prove_ptt=True)
    assert ptt.line is False and not r.keyed


def test_the_proof_keys_briefly_and_leaves_the_line_down(fake):
    r, ptt = full(fake)
    report = r.arm(prove_ptt=True)
    assert ptt.line is False
    assert not r.keyed and not r.retired
    assert "assert up" in ptt.calls and ptt.calls[-1] == "assert down"
    assert report.ptt_owner_checked is True


def test_the_proof_cannot_be_proven_by_the_daemon_this_station_requires(fake):
    """PTT PROVEN is unreachable, and the report has to say which kind of silence
    it met.

    The arm gate accepts `ptt_type=None` and nothing else, because two owners of
    one transmitter will key it when nobody asked. A rig with no PTT of its own
    answers `t` with ENAVAIL — measured on the bench daemon — so on the only
    configuration this station will run, CAT can neither confirm the line nor deny
    it. That is a missing measurement, not a failed one, and a report that
    conflated them would fail a correctly wired station.
    """
    r, _ = full(fake)
    report = r.arm(prove_ptt=True)
    assert report.ptt_proven is False
    assert "UNPROVEN" in str(report)
    assert r.cat.reads_ptt is False
    assert any("ENAVAIL" in n for n in report.notes), report.notes
    assert not any("does not report" in n for n in report.notes), report.notes


@pytest.mark.realtime
def test_the_proof_finishes_well_inside_its_own_watchdog(fake):
    """It armed 2.0 s and then sent a callsign taking 4.38 s at 20 WPM, so the
    watchdog fired mid-proof, retired the rig, and left the loop keying a released
    port. The deadline now comes from the proof's own length."""
    r, ptt = full(fake)
    t0 = time.monotonic()
    r.arm(prove_ptt=True)
    assert time.monotonic() - t0 < 1.5
    assert not r.retired, "the watchdog fired during its own proof"


def test_the_proof_never_asks_the_radio_to_key(fake):
    """Finding out who owns the line by sending `T 1` is a CAT write, which this
    module forbids — and on a daemon configured for CAT PTT it genuinely keys an
    unidentified carrier with no watchdog armed."""
    r, _ = full(fake)
    r.arm(prove_ptt=True)
    # The log keeps the `+` a framed command arrives with, so the guard has to
    # look past it or a framed `T 1` would walk straight through.
    assert not any(c.lstrip("+").startswith("T 1") for c in fake.log), fake.log
    assert any("get_conf" in c for c in fake.log)


@pytest.mark.parametrize("prove", [True, False])
def test_a_daemon_that_keys_the_radio_itself_is_refused(fake, prove):
    r, ptt = full(fake, ptt_type="RTS")
    with pytest.raises(RigError, match="key the radio itself"):
        r.arm(prove_ptt=prove)
    assert "assert up" not in ptt.calls


def test_an_unproven_arm_still_names_the_line_it_found_low(fake):
    """A launcher arm skips the keyed proof, not the checks that key nothing.

    It printed "PTT proof skipped" and went on air with neither the daemon's PTT
    owner asked nor the line read, where every other modem's keyer had already
    said which port keys the radio and that it read low."""
    r, ptt = full(fake)
    report = r.arm(prove_ptt=False)
    assert "assert up" not in ptt.calls
    assert any("get_conf" in c for c in fake.log)
    assert report.ptt_owner_checked is True and report.ptt_proven is False
    assert "keying line reads LOW at arm" in report.notes
    assert "PTT is the keying line on /dev/fake-ptt; CAT tunes only" in report.notes
    assert not any("proof skipped" in n for n in report.notes), report.notes


def test_an_arm_without_a_keyed_proof_does_not_print_it_as_failed(fake):
    """rpr-mail arms with no keyed proof; "PTT UNPROVEN" beside "line LOW" read
    as a proof that ran and failed."""
    r, _ = full(fake)
    lines = str(r.arm(prove_ptt=False)).splitlines()
    assert "PTT not keyed at arm (no keyed proof on this arm)" in lines
    assert "PTT UNPROVEN" not in lines


@pytest.mark.parametrize("proven,said", [(True, "PTT PROVEN"), (False, "PTT UNPROVEN")])
def test_a_keyed_proof_prints_its_verdict(proven, said):
    from hfmodem.core.rig import ArmReport
    assert said in str(ArmReport("ft891", 7_100_000, proven, True)).splitlines()


def test_an_unproven_arm_refuses_a_line_that_is_not_low(fake):
    r, ptt = full(fake)
    ptt.line = True
    with pytest.raises(RigError, match="keying line not confirmed low at arm"):
        r.arm(prove_ptt=False)
    assert "assert up" not in ptt.calls
    assert r.line_state == "unconfirmed"
    with pytest.raises(RigError, match="arm"):
        r.key(burst(), why="test", duration_s=1.0)


def test_a_receive_only_arm_still_says_the_proof_was_skipped(fake):
    r, ptt = full(fake, transmit=False)
    report = r.arm(prove_ptt=False)
    assert any("proof skipped" in n for n in report.notes), report.notes
    assert "assert up" not in ptt.calls


def test_key_and_unkey_report_the_line_as_every_keyer_does(fake):
    """The same two lines vara, ardop and sabir print, so one transcript reads
    the same whichever modem keyed. drop() unkeys twice; one key is one line."""
    r = make(fake)
    token = r.key(burst(), why="rpr transmit", duration_s=1.0)
    r.unkey(token)
    r.unkey(token)
    assert list(r.advisories) == ["PTT ON -> line (rpr transmit)", "PTT OFF -> line (reads low)"]


def test_an_overtaken_key_whose_line_cannot_be_read_low_is_fenced(fake, monkeypatch):
    r = make(fake)
    drive = r.ptt.assert_
    def overtaken(on):
        if on:
            r.unkey()
        drive(on)
    monkeypatch.setattr(r.ptt, "assert_", overtaken)
    monkeypatch.setattr(r.ptt, "sense", lambda: None)
    with pytest.raises(RigError, match="overtook"):
        r.key(burst(), why="rpr transmit", duration_s=1.0)
    assert not r.retired and r.line_state == "unconfirmed" and not r.keyed
    assert r.advisories[-1] == "*** PTT OFF NOT CONFIRMED — the keying line was not confirmed low; transmission refused ***"


def test_a_late_assert_an_unkey_overtook_drops_before_any_readback(fake, monkeypatch):
    """A readback can block; the line an unkey already wanted down must not
    wait behind one."""
    r = make(fake)
    drive, read = r.ptt.assert_, r.ptt.sense
    def overtaken(on):
        if on:
            r.unkey()
        drive(on)
    seen = []
    def sense():
        seen.append(r.ptt.line)
        return read()
    monkeypatch.setattr(r.ptt, "assert_", overtaken)
    monkeypatch.setattr(r.ptt, "sense", sense)
    with pytest.raises(RigError, match="overtook"):
        r.key(burst(), why="rpr transmit", duration_s=1.0)
    assert True not in seen
    assert r.ptt.line is False and r.line_state == "low" and not r.keyed


def test_a_card_sample_that_fails_after_the_key_drops_the_line(fake):
    r = make(fake)
    def broken():
        raise RuntimeError("card gone")
    with pytest.raises(RuntimeError, match="card gone"):
        r.key(burst(), why="rpr transmit", duration_s=1.0, sample_now=broken)
    assert r.ptt.line is False and not r.keyed and r._timer is None
    assert list(r.advisories) == ["PTT ON -> line (rpr transmit)", "PTT OFF -> line (reads low)"]


def test_a_panic_between_the_verdict_and_the_token_refuses_the_key(fake, monkeypatch):
    r = make(fake)

    class Racing(type(r.advisories)):
        def append(self, line):
            super().append(line)
            if line.startswith("PTT ON"):
                r.panic_unkey("watchdog")

    r.advisories = Racing(maxlen=32)
    with pytest.raises(RigError, match="retired"):
        r.key(burst(), why="rpr transmit", duration_s=1.0)
    assert r.ptt.released and not r.keyed


def test_a_broken_stderr_does_not_stop_a_panic_releasing_the_line(fake, monkeypatch):
    import hfmodem.core.rig as rigmod
    r = make(fake)
    r.key(burst(), why="rpr transmit", duration_s=1.0)
    def broken(fd, data):
        raise BrokenPipeError("stderr gone")
    monkeypatch.setattr(rigmod.os, "write", broken)
    try:
        r.panic_unkey("test")
    except StuckTransmitter:
        pass
    monkeypatch.undo()
    assert r.ptt.released and r.ptt.line is False


def test_an_unkey_that_overtakes_the_readback_leaves_no_stale_ptt_on(fake):
    r = make(fake)
    real = r._lock

    class Interleaved:
        """Run an unkey in the gap between the readback and the key's verdict."""
        fired = False

        def __enter__(self):
            if not self.fired and r._drive is None and r._keyed.is_set():
                self.fired = True
                r.unkey()
            return real.__enter__()

        def __exit__(self, *exc):
            return real.__exit__(*exc)

    r._lock = Interleaved()
    with pytest.raises(RigError, match="overtook"):
        r.key(burst(), why="rpr transmit", duration_s=1.0)
    assert list(r.advisories) == ["PTT OFF -> line (reads low)"]
    assert r.line_state == "low" and not r.keyed


def test_an_unproven_arm_without_a_named_owner_claims_no_cat_tuning(fake):
    r, _ = full(fake, ptt_type="")
    report = r.arm(prove_ptt=False)
    assert report.ptt_owner_checked is False
    assert not any("CAT tunes only" in n for n in report.notes), report.notes
    assert "PTT is the keying line on /dev/fake-ptt" in report.notes


@pytest.mark.parametrize("read", [None, True])
def test_a_failed_rearm_withdraws_the_earlier_arm(fake, monkeypatch, read):
    r, ptt = full(fake)
    r.arm(prove_ptt=False)
    monkeypatch.setattr(ptt, "sense", lambda: read)
    with pytest.raises(RigError, match="not confirmed low at arm"):
        r.arm(prove_ptt=False)
    assert r.line_state == "unconfirmed"
    with pytest.raises(RigError, match="arm"):
        r.key(burst(), why="test", duration_s=1.0)


def test_a_daemon_that_will_not_disable_its_cache_says_so_in_the_report(fake):
    """`t` then reports hamlib's memory of its own last command rather than the
    radio, and nothing downstream may treat it as evidence."""
    fake.no_cache = True
    r, _ = full(fake)
    report = r.arm(prove_ptt=False)
    assert any("cache" in n for n in report.notes), report.notes


def test_a_rig_that_retires_while_arming_raises_rather_than_reporting_success(fake):
    """The proof's teardown can panic, and an ArmReport that reads like success
    for a rig which will refuse every burst is worse than an exception.

    The line sticks up after deassert; `lie_ptt` is deliberately NOT set, because
    that would make the arm gate refuse at its already-transmitting check and the
    proof would never run.
    """
    r, ptt = full(fake, ptt=FakePtt(stick=True))
    with pytest.raises(RigError):
        r.arm(prove_ptt=True)
    assert r.retired, "arming reported success for a rig that had already retired"


def test_a_radio_that_will_not_name_itself_is_refused(fake):
    fake.model = ""
    r, _ = full(fake)
    with pytest.raises(RigError, match="would not say what radio"):
        r.arm(prove_ptt=False)


def test_a_second_panic_repeats_the_first_ones_verdict(fake):
    """`panic()` starts from `confirmed = True` and only clears it by catching
    this, so a re-entry that merely returned laundered an unconfirmed unkey into
    a clean exit. The operator's Ctrl-C after a stuck watchdog is exactly that
    sequence, and exit 0 is what invites a supervisor to restart into a keyed
    radio."""
    r = make(fake, ptt=FakePtt(unreadable=True))
    r.key(burst(), why="test", duration_s=1.0)
    fake.lie_ptt = True
    with pytest.raises(StuckTransmitter):
        r.panic_unkey("watchdog")
    with pytest.raises(StuckTransmitter, match="an earlier panic"):
        r.panic_unkey("signal")


def test_a_second_panic_after_a_confirmed_one_stays_quiet(fake):
    r = make(fake, ptt=FakePtt())
    r.key(burst(), why="test", duration_s=1.0)
    r.panic_unkey("watchdog")
    r.panic_unkey("signal")             # confirmed down; nothing to re-raise


@pytest.fixture(params=["rigctld", pytest.param("yaesu", marks=pytest.mark.posix_only(
    "the fake Yaesu is a pty, and Windows has none"))])
def driver_rig(request, monkeypatch):
    from hfmodem.core.cat import RigctldCat, YaesuCat
    from hfmodem.tests.core.fakeyaesu import FakeYaesu, PtySerial

    line = FakePtt()
    if request.param == "yaesu":
        fake = FakeYaesu(replies={"TX;": lambda _: "TX1;" if line.line else "TX0;"})
        driver = YaesuCat(fake.port, "ft891", serial_factory=PtySerial)
    else:
        fake = SocketPairRig(ptt_type="None", ptt_line=line)
        driver = RigctldCat(port=fake.port, profile="ft891")
        monkeypatch.setattr(driver, "_connect", fake.connect)
    rig = Rig(model="ft891", cat=driver, ptt=line, profile=BENCH,
              control=Control.LOCAL, transmit=True)
    try:
        rig.arm()
        yield rig, fake
    finally:
        rig.close()
        fake.close()


def test_unconfirmed_unkey_refuses_next_key(driver_rig, monkeypatch):
    rig, _ = driver_rig
    token = rig.key(burst(), why="first", duration_s=1)
    monkeypatch.setattr(rig.ptt, "sense", lambda: None)
    rig.unkey(token)
    assert rig.line_state == "unconfirmed"
    assert not rig.keyed and rig._timer is None
    with pytest.raises(RigError, match="unconfirmed"):
        rig.key(burst(), why="second", duration_s=1)


@pytest.mark.parametrize("readback", ["low", "unconfirmed"])
def test_an_unkey_overtaking_a_pending_key_leaves_the_line_down(driver_rig, monkeypatch,
                                                                 readback):
    rig, _ = driver_rig
    entered, resume = threading.Event(), threading.Event()
    original = rig.ptt.assert_
    def assert_line(on):
        if on:
            entered.set()
            assert resume.wait(20)
        original(on)
    monkeypatch.setattr(rig.ptt, "assert_", assert_line)
    errors = []
    def key():
        try:
            rig.key(burst(), why="overtaken", duration_s=1)
        except RigError as exc:
            errors.append(exc)
    keyer = threading.Thread(target=key)
    keyer.start()
    assert entered.wait(20)
    if readback == "unconfirmed":
        monkeypatch.setattr(rig.ptt, "sense", lambda: None)
    try:
        rig.unkey()
        pending = rig.line_state, rig.keyed, rig._timer is not None
    finally:
        resume.set()
    keyer.join(20)
    assert not keyer.is_alive()
    assert rig.ptt.line is False
    assert not rig.keyed and rig._timer is None
    assert pending == (readback, True, True)
    assert len(errors) == 1 and "overtook" in str(errors[0])
    assert rig.line_state == readback
    if readback == "unconfirmed":
        with pytest.raises(RigError, match="unconfirmed"):
            rig.key(burst(), why="next", duration_s=1)


def test_an_unconfirmed_unkey_after_the_drive_keeps_its_fence(driver_rig, monkeypatch):
    rig, _ = driver_rig
    driven, unkeyed = threading.Event(), threading.Event()
    original = rig.ptt.assert_
    def assert_line(on):
        original(on)
        if on:
            driven.set()
    monkeypatch.setattr(rig.ptt, "assert_", assert_line)
    retired = Rig.retired
    def late_retired(self):
        if driven.is_set() and threading.current_thread() is keyer:
            assert unkeyed.wait(20)
        return retired.fget(self)
    monkeypatch.setattr(Rig, "retired", property(late_retired))
    keyer = threading.Thread(target=lambda: rig.key(burst(), why="late", duration_s=1))
    keyer.start()
    try:
        assert driven.wait(20)
        monkeypatch.setattr(rig.ptt, "sense", lambda: None)
        rig.unkey()
    finally:
        unkeyed.set()
    keyer.join(20)
    assert not keyer.is_alive()
    assert rig.ptt.line is False and not rig.keyed and rig._timer is None
    assert rig.line_state == "unconfirmed"
    with pytest.raises(RigError, match="unconfirmed"):
        rig.key(burst(), why="next", duration_s=1)


def test_key_reads_no_cat_and_releases_only_its_own_protection(driver_rig):
    rig, fake = driver_rig
    lane = rig.cat.protect(int(rig.cat.clock()), None)
    before = list(fake.log)
    with rig.hold() as held:
        assert held
        token = rig.key(burst(), why="nested hold", duration_s=1)
    assert fake.log == before
    rig.unkey(token)
    with pytest.raises(RigError, match="protected interval"):
        rig.cat.freq()
    rig.cat.unprotect(lane)
    assert rig.dial() == 7_100_000


def test_key_deadline_refusal_never_asserts(driver_rig):
    rig, _ = driver_rig
    before = list(rig.ptt.calls)
    with pytest.raises(RigError, match="deadline"):
        rig.key(burst(), why="late", duration_s=1, deadline_index=rig.cat.clock())
    assert rig.ptt.calls == before
    assert not rig.keyed


def test_key_waits_for_executing_cat_before_assertion(driver_rig, monkeypatch):
    rig, _ = driver_rig
    entered, finish, asserted = threading.Event(), threading.Event(), threading.Event()
    errors = []
    original = rig.ptt.assert_
    def assert_line(on):
        if on:
            assert finish.is_set()
            asserted.set()
        original(on)
    monkeypatch.setattr(rig.ptt, "assert_", assert_line)
    def exchange():
        with rig.cat._executing(time.monotonic() + 1):
            entered.set()
            assert finish.wait(10)
    def key():
        try:
            rig.key(burst(), why="contended", duration_s=1)
        except Exception as exc:
            errors.append(exc)
    reader = threading.Thread(target=exchange)
    keyer = threading.Thread(target=key)
    reader.start()
    assert entered.wait(10)
    with rig.hold(rig.cat.clock() + 48) as held:
        assert not held
    keyer.start()
    assert not asserted.wait(0.03)
    finish.set()
    reader.join(20)
    keyer.join(20)
    assert not reader.is_alive() and not keyer.is_alive()
    assert not errors and asserted.is_set()
    rig.unkey()


def test_cached_dial_age_pin_and_attended_policy(driver_rig):
    rig, fake = driver_rig
    rig._dial_at -= 600
    with pytest.raises(RigError, match="stale"):
        rig.key(burst(), why="listening", duration_s=1)
    before = list(fake.log)
    with rig.pin_dial():
        for _ in range(3):
            rig.key(burst(), why="pinned", duration_s=1)
            rig.unkey()
        assert rig.dial() == 7_100_000
        with pytest.raises(RigError, match="pinned"):
            rig.tune(7_200_000)
    rig.key(burst(), why="attended", duration_s=1, attended=True)
    rig.unkey()
    assert fake.log == before
    rig._dial_at = None
    with pytest.raises(RigError, match="no dial"):
        rig.key(burst(), why="never read", duration_s=1, attended=True)


def test_failed_refresh_preserves_last_good_reading(driver_rig, monkeypatch):
    rig, _ = driver_rig
    prior = rig._dial_at
    def failed():
        raise RigError("fake read failure")
    monkeypatch.setattr(rig.cat, "freq", failed)
    with pytest.raises(RigError, match="fake read failure"):
        rig.dial()
    assert rig._dial_at == prior and rig._dial_hz == 7_100_000
    rig.key(burst(), why="attended", duration_s=1, attended=True)
    rig.unkey()


def test_release_reads_line_low_and_reown_uses_fresh_rig(fake):
    from hfmodem.core.operations import ResourceClosed
    first = make(fake)
    first.key(burst(), why="first ownership", duration_s=1)
    assert first.close() is True
    assert first.released_low is True and not first.keyed
    with pytest.raises(ResourceClosed):
        first.key(burst(), why="closed", duration_s=1)
    second = make(fake)
    second.key(burst(), why="fresh ownership", duration_s=1)
    second.unkey()
    assert second.close() is True


@pytest.mark.parametrize("state", [False, None])
def test_close_does_not_invent_line_evidence(fake, monkeypatch, state):
    rig = make(fake)
    def release():
        rig.ptt.released_low = state
    monkeypatch.setattr(rig.ptt, "release", release)
    assert rig.close() is state
    assert rig.released_low is state and rig.retired
    assert rig.line_state == "unconfirmed"


@pytest.mark.parametrize("wedged", [False, True])
def test_failed_release_at_close_retires(fake, monkeypatch, wedged):
    from hfmodem.core.operations import LeaseTimeout

    rig = make(fake)
    resume, finished = threading.Event(), threading.Event()
    original = rig.ptt.release

    def release():
        try:
            if wedged:
                resume.wait()
                original()
            else:
                raise OSError("release failed")
        finally:
            finished.set()

    with monkeypatch.context() as patcher:
        patcher.setattr(rig.ptt, "release", release)
        try:
            with pytest.raises(LeaseTimeout, match="during close"):
                rig.close()
            assert rig.retired and "during close" in rig.retired_why
        finally:
            resume.set()
            assert finished.wait(10)


@pytest.mark.parametrize("with_cat", [False, True])
def test_receive_only_has_no_line_operations(fake, with_cat):
    driver = Cat(port=fake.port) if with_cat else None
    rig = Rig(model="ft891", cat=driver, ptt=None, profile=BENCH, control=Control.LOCAL)
    rig.arm(prove_ptt=False)
    assert not rig._armed
    assert not rig._prove_ptt([])
    rig.unkey()
    rig.panic_unkey("receive only")
    with pytest.raises(RigError, match="transmit is disabled"):
        rig.key(burst(), why="receive only", duration_s=1)
    assert rig.close() is None and rig.released_low is None
    assert not any("T 0" in command for command in fake.log)


def test_failed_own_arm_rolls_back_open_resources(fake):
    fake.model = "wrong rig"
    rig, line = full(fake)
    try:
        with pytest.raises(RigError, match="configured for"):
            rig.arm()
    finally:
        assert rig.close() is True
    assert line.released and rig.cat._sock is None
    assert "assert up" not in line.calls


def test_missing_owner_warns_and_continues_proof(fake, monkeypatch):
    rig, line = full(fake)
    monkeypatch.setattr(rig.cat, "get_conf", lambda *a, **k: "RPRT 0")
    report = rig.arm()
    assert report.ptt_owner_checked is False
    assert "ownership is unverified" in str(report)
    assert "does not report its PTT type" in str(report)
    assert "assert up" in line.calls and line.line is False
    assert rig._armed and not rig.retired


def test_panic_uses_driver_and_preserves_line_verdict(driver_rig, monkeypatch):
    rig, _ = driver_rig
    monkeypatch.setattr(rig.ptt, "release", lambda: None)
    monkeypatch.setattr(rig.cat, "emergency_unkey", lambda: False)
    rig.panic_unkey("CAT confirms")
    assert rig.retired and rig.panic_confirmed is True
    assert rig.released_low is None and rig.line_state == "unconfirmed"



def test_readback_thread_cannot_overlap_key_edges(driver_rig, monkeypatch):
    rig, _ = driver_rig
    started, stop = threading.Event(), threading.Event()
    errors = []
    original = rig.ptt.assert_
    def assert_line(on):
        if on:
            assert rig._lock.acquire(blocking=False), "PTT assertion holds the rig lock"
            rig._lock.release()
            assert rig.cat._active_deadline is None
            assert rig.cat._holder == threading.get_ident()
        original(on)
    monkeypatch.setattr(rig.ptt, "assert_", assert_line)
    def readback():
        started.set()
        while not stop.is_set():
            try:
                rig.cat.freq()
            except RigError as exc:
                if str(exc) not in ("protected interval", "CAT frequency retry backoff"):
                    errors.append(exc)
            stop.wait(0.001)
    worker = threading.Thread(target=readback)
    worker.start()
    try:
        assert started.wait(10)
        for _ in range(20):
            token = rig.key(burst(), why="readback contention", duration_s=1)
            rig.unkey(token)
    finally:
        stop.set()
        worker.join(20)
    assert not worker.is_alive() and not errors
    deadline = time.monotonic() + 20
    while True:
        try:
            assert rig.dial() == 7_100_000
            break
        except RigError as exc:
            assert str(exc) == "CAT frequency retry backoff"
            assert time.monotonic() < deadline
            time.sleep(0.01)


@pytest.mark.parametrize("state", [True, None])
def test_cat_panic_needs_explicit_down_state(driver_rig, monkeypatch, state):
    rig, _ = driver_rig
    rig.ptt.unreadable = True
    monkeypatch.setattr(rig.cat, "emergency_unkey", lambda: state)
    with pytest.raises(StuckTransmitter):
        rig.panic_unkey("neither witness confirms")
    assert rig.panic_confirmed is False and rig.released_low is False


def test_panic_does_not_wait_for_a_wedged_line(driver_rig, monkeypatch):
    rig, _ = driver_rig
    release, reached_cat = threading.Event(), threading.Event()
    def blocked_release():
        release.wait(20)
    def emergency():
        reached_cat.set()
        return False
    monkeypatch.setattr(rig.ptt, "release", blocked_release)
    monkeypatch.setattr(rig.cat, "emergency_unkey", emergency)
    try:
        rig.panic_unkey("wedged line")
        assert reached_cat.is_set() and rig.panic_confirmed is True
        assert not release.is_set() and rig.released_low is None
    finally:
        release.set()



def test_generic_identity_can_be_skipped_or_checked(fake):
    fake.ptt_type = "None"
    for identity in ("", "FT-891"):
        rig = Rig(model="generic", identity=identity, cat=Cat(port=fake.port),
                  ptt=FakePtt(), profile=BENCH, control=Control.LOCAL, transmit=True)
        try:
            report = rig.arm(prove_ptt=False)
            assert any("identity is unchecked" in n for n in report.notes) == (identity == "")
            assert any("power is the operator" in n for n in report.notes)
        finally:
            rig.close()


def test_arm_proof_requires_line_low_before_assertion(fake, monkeypatch):
    rig, line = full(fake)
    monkeypatch.setattr(line, "sense", lambda: None)
    with pytest.raises(RigError, match="not confirmed low"):
        rig.arm()
    assert "assert up" not in line.calls


def test_panic_during_an_admitted_operation_hands_off_to_fatal(driver_rig):
    rig, _ = driver_rig
    reasons = []
    rig.fatal = reasons.append
    with rig.operations.lease():
        rig.panic_unkey("overlapped")
    assert len(reasons) == 1 and "admitted operation" in reasons[0]
    assert rig.retired


def test_stale_token_cannot_remove_the_next_bursts_protection(driver_rig):
    rig, _ = driver_rig
    first = rig.key(burst(), why="first", duration_s=1)
    rig.unkey(first)
    second = rig.key(burst(), why="second", duration_s=1)
    rig.unkey(first)
    assert rig.keyed and rig.ptt.line
    with pytest.raises(RigError, match="protected interval"):
        rig.cat.freq()
    rig.unkey(second)
    assert rig.cat.freq() == 7_100_000



def test_legacy_cat_import_keeps_readback_aliases(fake):
    cat = Cat(port=fake.port)
    try:
        cat.open()
        assert cat.trusted == cat.cache_free
        assert cat.model_name() == cat.identify()
        cat.ptt_state()
        assert cat.ptt_readable == cat.reads_ptt
    finally:
        cat.close()


@pytest.mark.parametrize("cat,line", [(None, FakePtt()), (None, None), (object(), None)])
def test_transmit_cannot_be_built_without_cat_and_line(cat, line):
    with pytest.raises(RigError, match="requires CAT and a keying line"):
        Rig(model="ft891", cat=cat, ptt=line, profile=BENCH, control=Control.LOCAL,
            transmit=True)


def test_open_key_has_no_deadline_or_watchdog_and_protects_cat(fake):
    rig = make(fake)
    with patch.object(rig, '_arm_watchdog') as watchdog:
        token = rig.key(burst(), why='streaming lease', open=True, sample_now=lambda: 1234)
    assert token.deadline is None and token.card_deadline is None
    assert token.card_index == 1234
    watchdog.assert_not_called()
    assert rig._timer is None and rig.keyed
    assert rig.cat._intervals[rig._protection][1] is None
    rig.unkey(token)
    assert not rig.keyed and rig._protection is None
    finite = rig.key(burst(), why='finite again', duration_s=.1)
    assert finite.deadline == pytest.approx(2.1)
    assert rig._timer is not None
    rig.unkey(finite)


def test_open_key_keeps_regulatory_and_transmit_interlocks(fake):
    rig = make(fake, transmit=False)
    with pytest.raises(RigError, match='transmit is disabled'):
        rig.key(burst(), why='streaming lease', open=True)
    assert not rig.keyed


def test_finite_key_still_requires_a_duration(fake):
    rig = make(fake)
    with pytest.raises(TypeError, match='duration_s'):
        rig.key(burst(), why='missing duration')
    assert not rig.keyed


# --- wall-clock steps: every keying bound runs on monotonic time -------------

@pytest.mark.parametrize("step", [partial(step_forward, joins=True), step_backward])
def test_the_watchdog_fires_on_monotonic_time_through_a_wall_clock_step(fake, monkeypatch, step):
    r = make(fake)
    fired = []
    monkeypatch.setattr(r, "_watchdog_fired", lambda why, deadline_s: fired.append(time.monotonic()))
    with monkeypatch.context() as patcher:
        step(patcher)
        start = time.monotonic()
        r._arm_watchdog(0.2, "test")
        try:
            assert sleep_until(lambda: fired, start + 2), "the watchdog never fired"
        finally:
            r._cancel_watchdog()
    assert fired[0] - start >= 0.2, "the watchdog fired early"


@pytest.mark.posix_only('requires the SIGALRM deadman')
@pytest.mark.parametrize('status', [None, 8, lambda: 8])
def test_deadman_exit_status_preserves_settled_default(monkeypatch, status):
    handlers, exits = {}, []
    monkeypatch.setattr(rig_module, '_settled', (0, b'confirmed'))
    monkeypatch.setattr(rig_module.signal, 'signal', lambda sig, handler: handlers.update({sig: handler}))
    monkeypatch.setattr(rig_module.signal, 'setitimer', lambda *args: None)
    monkeypatch.setattr(rig_module.os, '_exit', exits.append)
    monkeypatch.setattr(rig_module, 'fatal_write', lambda message: None)
    rig_module.arm_deadman(.1, status=status)
    handlers[rig_module.signal.SIGALRM]()
    assert exits == [0 if status is None else 8]


@pytest.mark.posix_only('elsewhere the native backstop ends the process that outlives its deadline')
def test_the_off_main_thread_deadman_keeps_its_budget_through_a_forward_step(monkeypatch):
    exits = []
    monkeypatch.setattr(rig_module.os, "_exit", lambda status: exits.append(time.monotonic()))
    with monkeypatch.context() as patcher:
        step_forward(patcher, joins=True)
        start = time.monotonic()
        arming = threading.Thread(target=rig_module.arm_deadman, args=(0.2,))
        arming.start()
        JOIN(arming)
        assert sleep_until(lambda: exits, start + 5), "the deadman never fired"
    assert exits[0] - start >= 0.2, "the deadman fired early"


def test_a_forward_step_does_not_shorten_the_proof_hold(fake, monkeypatch):
    r, ptt = full(fake)
    r.admission_cancel = threading.Event()
    edges = []
    assert_ = ptt.assert_
    monkeypatch.setattr(ptt, "assert_", lambda on: (edges.append(time.monotonic()), assert_(on))[1])
    with monkeypatch.context() as patcher:
        step_forward(patcher, joins=True)
        r.arm(prove_ptt=True)
    assert not r.retired, r.retired_why
    assert edges[-1] - edges[0] >= 0.2, "the proof hold was cut short"


def test_a_forward_step_does_not_leave_the_keying_line_behind_in_a_panic(fake, monkeypatch, capfd):
    fake.ptt_type = "None"
    r = make(fake)
    r.key(burst(), why="test", duration_s=1.0)
    slow_release(r, monkeypatch)
    with monkeypatch.context() as patcher:
        step_forward(patcher, joins=True)
        r.panic_unkey("bench")
    err = capfd.readouterr().err
    assert "has not answered" not in err and "keying line reads low" in err


def test_a_forward_step_does_not_fail_a_close_whose_line_releases(fake, monkeypatch):
    r = make(fake)
    slow_release(r, monkeypatch)
    with monkeypatch.context() as patcher:
        step_forward(patcher, joins=True)
        r.close()
    assert "during close" not in (r.retired_why or "")


@pytest.mark.parametrize("kind,voice,tune,limit,expected", [
    ("voice", 180, 20, None, 182), ("tune", 180, 20, None, 22),
    ("voice", 9, 4, 7, 9), ("tune", 9, 4, 3, 5),
])
def test_attended_open_key_has_watchdog_after_lease_cap(fake, kind, voice, tune, limit, expected):
    rig = make(fake, voice_max_key_s=voice, tune_max_key_s=tune, max_key_s=1)
    with patch.object(rig, '_arm_watchdog') as watchdog:
        token = rig.key(burst(), why='attended', attended=True, open=True,
                        key_kind=kind, key_limit_s=limit, sample_now=lambda: 1234)
    assert token.deadline == expected
    assert token.card_index == 1234 and token.card_deadline <= 1234 + expected * 48000
    assert token.card_deadline >= 1234 + (expected - .1) * 48000
    watchdog.assert_called_once_with(expected, 'attended')
    assert rig.cat._intervals[rig._protection][1] is not None
    rig.unkey(token)
    assert not rig.keyed and not rig.retired
    following = rig.key(burst(), why='next', duration_s=.1)
    rig.unkey(following)


def test_asynchronous_line_arms_with_unknown_attribution_without_proof(fake):
    class AsyncPtt(FakePtt):
        asynchronous = True
        def sense(self):
            return None
    fake.ptt_type = 'None'
    line = AsyncPtt()
    cat = Cat('127.0.0.1', fake.port)
    r = Rig(model='ft891', cat=cat, ptt=line, profile=BENCH,
            control=Control.LOCAL, mycall='N0CALL', transmit=True)
    report = r.arm(prove_ptt=False)
    assert not report.ptt_proven and r.line_state == 'unconfirmed'
    assert any('without a proof key' in note for note in report.notes)
    assert not any('T 1' in entry for entry in fake.log)


def hung_release(rig, monkeypatch, gate, seconds=2.0):
    release = rig.ptt.release
    monkeypatch.setattr(rig.ptt, "release",
                        lambda: (sleep_until(gate.is_set, time.monotonic() + seconds), release())[1])


def test_a_backward_step_does_not_hold_a_panic_on_a_hung_keying_line(fake, monkeypatch, capfd):
    fake.ptt_type = "None"
    r = make(fake)
    r.key(burst(), why="test", duration_s=1.0)
    gate = threading.Event()
    hung_release(r, monkeypatch, gate, seconds=rig_module.PANIC_BUDGET_S + 1)
    try:
        with monkeypatch.context() as patcher:
            step_backward(patcher, joins=True)
            start = time.monotonic()
            with pytest.raises(StuckTransmitter):
                r.panic_unkey("bench")
            assert time.monotonic() - start < rig_module.PANIC_BUDGET_S + 0.3
    finally:
        gate.set()
    assert "the keying line has not answered" in capfd.readouterr().err


def test_a_backward_step_does_not_stretch_a_close_whose_line_hangs(fake, monkeypatch):
    from hfmodem.core.operations import LeaseTimeout

    r = make(fake)
    gate = threading.Event()
    hung_release(r, monkeypatch, gate)
    try:
        with monkeypatch.context() as patcher:
            step_backward(patcher, joins=True)
            start = time.monotonic()
            with pytest.raises(LeaseTimeout, match="during close"):
                r.close()
            assert time.monotonic() - start < rig_module.RELEASE_BUDGET_S + 0.5
    finally:
        gate.set()


@pytest.mark.parametrize("mode,warns", [("CW", True), ("AM", True), ("FM", True),
                                       ("USB", False), ("PKTUSB", False)])
def test_line_ptt_mode_warning_once(fake, mode, warns):
    fake.mode = mode
    fake.ptt_type = "None"
    line = FakePtt()
    line._line = "rts"  # the serial output selector, distinct from its sensed state
    r = Rig(model="ft891", cat=Cat(), ptt=line, profile=BENCH,
            control=Control.LOCAL, transmit=True)
    try:
        first = r.arm(prove_ptt=False)
        second = r.arm(prove_ptt=False)
        assert any("port-open" in note for note in first.notes) == warns
        assert not any("port-open" in note for note in second.notes)
    finally:
        r.close()


def test_line_ptt_mode_is_read_once_and_only_after_the_radio_reads_unkeyed(fake, monkeypatch):
    # Every ordinary flight is USB/PKTUSB: the check must not re-query CAT on each arm,
    # and must never put CAT traffic ahead of the not-transmitting read.
    fake.mode = "USB"
    fake.ptt_type = "None"
    calls = []
    for name in ("mode", "ptt_state"):
        real = getattr(Cat, name)
        monkeypatch.setattr(Cat, name, lambda self, *a, _real=real, _name=name, **k:
                            calls.append(_name) or _real(self, *a, **k))
    line = FakePtt()
    line._line = "dtr"
    r = Rig(model="ft891", cat=Cat(), ptt=line, profile=BENCH,
            control=Control.LOCAL, transmit=True)
    try:
        r.arm(prove_ptt=False)
        r.arm(prove_ptt=False)
    finally:
        r.close()
    assert calls.count("mode") == 1
    assert calls.index("ptt_state") < calls.index("mode")
