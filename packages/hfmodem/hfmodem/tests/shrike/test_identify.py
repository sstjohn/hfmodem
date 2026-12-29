# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Closing identification obeys TX guards and never runs during shutdown unwinding."""
import inspect
import json
import os
import signal
import sys
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.contact.pchat import Transmissions
from hfmodem.core import config, cwid, identification, levels
from hfmodem.shrike import host_cwid, onair, ota, p4probe, pactor1, ptc, unproto
from hfmodem.tests.shrike.test_armdefaults import BASE, _parsed
from hfmodem.tests.shrike.test_beacon import LADDER, every_opcode, ladder_rig
from hfmodem.tests.shrike.test_beacon import stop_handler  # noqa: F401 -- a fixture
from hfmodem.tests.shrike.test_connected_hush import grid
from hfmodem.tests.shrike.test_grid import _Bench, _Rig

SIGNALS = pytest.mark.posix_only(
    "the stop path is POSIX signals delivered mid-teardown, and the SIGALRM deadman")

CALL = "W9SSJ"


class Clock(_Bench):
    def __init__(self, failure=None):
        super().__init__(seconds=30)
        self.failure = failure
        self.sent = []
        self.closed = False

    def transmit(self, audio, **kwargs):
        if self.failure is not None:
            raise self.failure
        self.sent.append(audio)
        return super().transmit(audio, **kwargs)

    def close(self):
        self.closed = True


def transmitter(tmp_path, *, failure=None, max_key=40, live=None):
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path, drive=.3,
                      max_key=max_key)
    tx.live = live or Clock()
    held, skipped = [], []
    tx.sessrx = SimpleNamespace(bridge=lambda a: held.append(len(a)), skip=skipped.append)
    tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P1 data")
    assert tx.keyed and tx.burst_level is not None
    tx.live.sent.clear()
    tx.rig.edges.clear()
    held.clear()
    skipped.clear()
    tx.live.failure = failure
    tx.aim(grid(0), 1)
    return tx, held, skipped


def test_dry_runs_and_radioless_calls_do_not_emit_or_write_an_ident(tmp_path, capsys):
    for transmit, rig in ((False, _Rig()), (True, None)):
        tx = onair.RadioTx(rig, transmit=transmit, outdir=tmp_path)
        tx.identify(CALL)
    assert not list(tmp_path.iterdir())
    assert not capsys.readouterr().out


def test_an_armed_session_without_a_completed_burst_warns_without_keying(tmp_path, capsys):
    tx = onair.RadioTx(_Rig(), transmit=True, outdir=tmp_path)
    tx.identify(CALL)
    assert not tx.rig.edges and tx.burst_level is None
    out = capsys.readouterr().out
    assert "no completed data burst for identification level" in out
    assert out.count(f"send {CALL} by hand") == 1


def test_ident_uses_session_drive_and_records_airtime_and_receiver_clock(tmp_path):
    tx, held, skipped = transmitter(tmp_path)
    tx.identify(CALL)
    assert tx.rig.edges == [True, False]
    assert np.isclose(np.abs(tx.live.sent[0]).max(), .3)
    assert len(tx.keyed) == 2 and tx.slots_used == [1]
    assert tx.keyed[-1][1] == pytest.approx(cwid.duration(CALL), abs=.01)
    assert tx.tx_end == tx.live.pos == tx.live.emissions[-1][1]
    assert tx.keyings[-1] == (tx.tx_key_up, tx.tx_end)
    assert held and skipped


def test_ident_advances_past_the_last_used_slot_before_rendering(tmp_path, monkeypatch):
    tx, _, _ = transmitter(tmp_path)
    tx.slots_used.append(1)
    tx.live.now = tx.boundary + 48000
    aims = []
    emit = tx._tx

    def record_aim(*args, **kwargs):
        aims.append(tx.boundary)
        return emit(*args, **kwargs)

    monkeypatch.setattr(tx, "_tx", record_aim)
    tx.identify(CALL)
    assert aims == [tx.tx_audio_start] and tx.slot > 1


@pytest.mark.parametrize("past_s,slot", [
    (.14, 2),     # the final call listen read through slot 1 (12-07, ~180 ms late)
    (20.0, 18),   # an observation tail after link down (WS8EOC 12-07: 90 cycles)
])
def test_ident_after_a_listen_through_its_slots_reports_no_lost_slot(
        tmp_path, capsys, past_s, slot):
    tx, _, _ = transmitter(tmp_path)
    tx.live.now = tx.boundary + round(past_s * onair.FS)
    tx.identify(CALL)
    assert tx.slots_used == [slot]
    assert onair.SLOT_GONE not in capsys.readouterr().out


def test_ident_waits_out_our_peers_projected_frame_and_then_keys(tmp_path, capsys):
    """A codeword read in the link's last cycle is projected forward on the
    peer's raster; the ID moves past it, aged on the sample clock, and keys
    within `ISS_GUARD_CYCLES` slots rather than refusing for ever."""
    tx, _, _ = transmitter(tmp_path)
    at = tx.boundary + 50000 - tx.raster.cycle_n
    tx.raster.note_peer_codeword(at, 5760, "CS1/ack", "K7ABC")
    tx.identify(CALL)
    assert len(tx.keyed) == 2 and tx.slot > 1
    assert tx.tx_key_up - at > onair.ISS_GUARD_CYCLES * tx.raster.cycle_n + 5760
    out = capsys.readouterr().out
    assert "waits a slot past our peer" in out and "by hand" not in out


def test_a_peer_projection_inside_its_life_still_moves_the_ident(tmp_path):
    tx, _, _ = transmitter(tmp_path)
    tx.raster.note_peer_codeword(tx.boundary + 50000, 5760, "CS1/ack", "K7ABC")
    last = tx.boundary + 50000 + onair.ISS_GUARD_CYCLES * tx.raster.cycle_n + 5760
    tx.raster.forget_stale(last)
    assert tx.raster.peer_cs is not None
    tx.raster.forget_stale(last + 1)
    assert tx.raster.peer_cs is None
    tx.identify(CALL)
    assert len(tx.keyed) == 2


def test_ident_answers_to_none_of_the_links_data_admissions(tmp_path, capsys):
    """After a P4 probe its request stays set, a P1 hold can still hold audio,
    and an observed hold (after-connect listen or chirp, an exhausted P2
    bridge, an unanswered robust entry, --observe-after-link-down) leaves
    `observing` set; all of them refuse link bursts, and none may refuse the ID."""
    tx, _, _ = transmitter(tmp_path)
    tx.p4_probe = SimpleNamespace(requested=True, emitting=False, id=[])
    tx.p4_hold_audio = SimpleNamespace(pending=True)
    tx.host = ptc.PtcHost(peer=tx, mycall=CALL)
    assert tx.host.protocol == onair.Protocol.PACTOR1
    tx.listening = True
    tx.observing = True
    tx._tx(np.ones(4800, np.float32), "P1 pkt#1")
    assert tx.refused and len(tx.keyed) == 1
    tx.identify(CALL)
    assert len(tx.keyed) == 2
    assert "CONFIRMED" not in capsys.readouterr().out


def test_ident_reaims_a_late_slot_through_the_normal_backstop(tmp_path):
    tx, _, _ = transmitter(tmp_path)
    tx.live.now = tx.boundary + 2000
    tx.identify(CALL)
    assert tx.slot > 1
    assert tx.tx_audio_start == tx.boundary


class Stalled(Clock):
    """The bridge sleep comes back late once per queued stall: the drain in
    front of the key loses its DAC notice, as the 2026-11-05 rig arm's did."""

    def __init__(self):
        super().__init__()
        self.stalls = []

    def wait_until(self, index):
        slept = super().wait_until(index)
        if self.stalls:
            self.spend(self.stalls.pop(0))
        return slept


def _tx_events(out):
    return [json.loads(line.split("tx_event ", 1)[1]) for line in out.splitlines()
            if line.startswith("tx_event ")]


def test_a_burst_late_to_its_key_is_on_the_record_as_refused_late(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path, live=Stalled())
    capsys.readouterr()
    tx.live.stalls.append(round(.100 * onair.FS))
    tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P1 data")
    assert tx.refused and tx.refusal_cause == "late" and len(tx.keyed) == 1
    out = capsys.readouterr().out
    assert onair.LATE_KEY in out
    [event] = _tx_events(out)
    assert (event["outcome"], event["reason"], event["label"]) == ("refused", "late", "P1 data")
    assert event["late_ms"] > onair.KEY_CLAMP_TOL_S * 1e3


def test_a_p4_answer_its_admission_finds_late_is_on_the_record_as_refused_late(tmp_path, capsys):
    """Admitted at the top of `_tx`, late by the time the drain has run: the
    re-check raises to the P4 loop, and the burst it never keyed is recorded."""
    tx, _, _ = transmitter(tmp_path)
    capsys.readouterr()
    checks = []

    def admit():
        checks.append(len(checks))
        if len(checks) > 1:
            raise onair._MissedTxSlot("late SF8 answer")

    tx.p4_tx_admit = admit
    with pytest.raises(onair._MissedTxSlot):
        tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P4 LINK answer")
    assert len(checks) == 2 and len(tx.keyed) == 1
    assert tx.refused and tx.refusal_cause == "late"
    [event] = _tx_events(capsys.readouterr().out)
    assert (event["outcome"], event["reason"], event["label"]) == ("refused", "late", "P4 LINK answer")


def test_a_p4_answer_refused_at_its_first_admission_takes_no_burst_number(tmp_path, capsys):
    """Refused before it is numbered, as the P4 loop's own admission refuses one:
    a record here would carry the previous burst's `tx_id`."""
    tx, _, _ = transmitter(tmp_path)
    capsys.readouterr()

    def admit():
        raise onair._MissedTxSlot("late SF8 answer")

    tx.p4_tx_admit = admit
    with pytest.raises(onair._MissedTxSlot):
        tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P4 LINK answer")
    assert _tx_events(capsys.readouterr().out) == []
    tx.p4_tx_admit = None
    tx._tx(pactor1.control_signal(pactor1.CS_SPEED), "P1 data")
    [event] = _tx_events(capsys.readouterr().out)
    assert (event["tx_id"], event["outcome"]) == (2, "sent")


def test_an_ident_late_to_its_key_goes_out_on_the_next_slot(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path, live=Stalled())
    capsys.readouterr()
    tx.live.stalls.append(round(.100 * onair.FS))
    tx.identify(CALL)
    out = capsys.readouterr().out
    assert len(tx.keyed) == 2 and tx.slot > 1
    assert onair.LATE_KEY in out and "by hand" not in out
    assert [e["outcome"] for e in _tx_events(out)] == ["refused", "sent"]


def test_an_ident_late_on_every_slot_says_so_and_leaves_it_to_the_operator(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path, live=Stalled())
    tx.live.stalls.extend([round(.100 * onair.FS)] * 20)
    tx.identify(CALL)
    out = capsys.readouterr().out
    assert len(tx.keyed) == 1
    assert "late to its key" in out and f"send {CALL} by hand" in out


def test_playback_failure_says_identify_by_hand(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path, failure=RuntimeError("device gone"))
    tx.identify(CALL)
    assert f"send {CALL} by hand" in capsys.readouterr().out
    assert len(tx.keyed) == 1


@pytest.mark.parametrize("failure", [SystemExit("SIGTERM"), KeyboardInterrupt()])
def test_an_interrupted_ident_says_identify_by_hand_and_still_ends_the_run(
        tmp_path, capsys, failure):
    tx, _, _ = transmitter(tmp_path, failure=failure)
    with pytest.raises(type(failure)):
        tx.identify(CALL)
    assert f"send {CALL} by hand" in capsys.readouterr().out
    assert len(tx.keyed) == 1


def test_short_max_key_refuses_before_playback(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path, max_key=1)
    tx.identify(CALL)
    assert not tx.live.sent
    assert "exceeds --max-key" in capsys.readouterr().out


@pytest.mark.parametrize("ending", [SystemExit("SIGTERM"), KeyboardInterrupt(), None])
def test_session_shutdown_closes_devices_and_writes_mail_without_keying_id(
        tmp_path, monkeypatch, capsys, ending):
    from hfmodem.winlink import client
    clock = Clock()
    rig = _Rig()
    stopped, mail_written, ids = [], [], []
    monkeypatch.setattr(rig, "stop", lambda: stopped.append(True))
    monkeypatch.setattr(onair.ota, "Rig", lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, "find_rigctl", lambda *_a: "fake-rigctl")
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, "find_device", lambda *a, **kw: 0)
    monkeypatch.setattr(onair, "_LiveInput", lambda *a, **kw: clock)
    monkeypatch.setattr(onair, "_save_capture_async", lambda *a, **kw: None)
    monkeypatch.setattr(client, "write_inbox", lambda *a: mail_written.append(True) or [])
    original = onair.RadioTx.identify

    def identify(tx, call, **order):
        ids.append(call)
        return original(tx, call, **order)

    monkeypatch.setattr(onair.RadioTx, "identify", identify)
    if ending is not None:
        def interrupted(_host):
            raise ending
        monkeypatch.setattr(onair.PtcHost, "tick", interrupted)
    args = _parsed("--transmit", "--serial", os.devnull, "--dial", "7100000",
                   "--outdir", str(tmp_path / 'capture'), "--mail-fetch", "--max-key", "1",
                   "--max-cycles", "1")
    if ending is not None:
        with pytest.raises(type(ending)):
            onair.run(args)
    else:
        onair.run(args)
    assert clock.closed and stopped and mail_written
    assert bool(ids) == (ending is None)
    assert all(len(a) / onair.FS < 1 for a in clock.sent)
    log = capsys.readouterr().out
    assert "PTT off." in log and "transmit cadence:" in log
    if ending is not None:
        assert log.count(f"send {args.mycall} by hand") == 1



def _flown(tmp_path, monkeypatch, *argv, live=None, **overrides):
    """One armed session through `run`, with no device or rig behind it."""
    rig = _Rig()
    monkeypatch.setattr(rig, "stop", lambda: None)
    monkeypatch.setattr(onair.ota, "Rig", lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, "find_rigctl", lambda *_a: "fake-rigctl")
    monkeypatch.setattr(onair.ota, "ptt_device", lambda *a, **kw: None)
    monkeypatch.setattr(onair, "find_device", lambda *a, **kw: 0)
    monkeypatch.setattr(onair, "_LiveInput", lambda *a, **kw: live or Clock())
    monkeypatch.setattr(onair, "_save_capture_async", lambda *a, **kw: None)
    args = _parsed("--transmit", "--serial", os.devnull, "--dial", "7100000",
                   "--outdir", str(tmp_path / "capture"), "--max-key", "1", *argv)
    vars(args).update(overrides)
    onair.run(args)
    return rig


def test_an_answer_nobody_called_keys_nothing_and_owes_no_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onair, "_await_call", lambda *a, **kw: None)
    rig = _flown(tmp_path, monkeypatch, "--answer", "1", dxcall=None)
    out = capsys.readouterr().out
    assert not rig.edges and f"no call to {CALL} was heard" in out
    assert "IDENTIFICATION NOT CONFIRMED" not in out


def test_a_keyed_session_whose_closing_id_is_refused_still_says_so(
        tmp_path, monkeypatch, capsys):
    live = Clock()
    original = onair.RadioTx.identify

    def refused(tx, call, **kw):
        live.failure = RuntimeError("the transmitter refused identification")
        return original(tx, call, **kw)

    monkeypatch.setattr(onair.RadioTx, "identify", refused)
    rig = _flown(tmp_path, monkeypatch, "--max-cycles", "1", live=live)
    out = capsys.readouterr().out
    assert True in rig.edges
    assert out.count(f"send {CALL} by hand") == 1


def test_a_refused_first_slot_then_a_failure_owes_no_id(tmp_path, monkeypatch, capsys):
    """Neither a missed DAC deadline nor the failure after it ever reached the
    key, so the unwinding has no closing ID to ask the operator for."""
    live = Clock()
    failures = iter([onair._MissedTxSlot(480), RuntimeError("the stream died")])

    def refusing(audio, **kwargs):
        raise next(failures)

    live.transmit = refusing
    with pytest.raises(RuntimeError, match="the stream died"):
        _flown(tmp_path, monkeypatch, "--max-cycles", "3", live=live)
    out = capsys.readouterr().out
    assert "missed the DAC enqueue deadline" in out and "SESSION FAILED" in out
    assert "IDENTIFICATION NOT CONFIRMED" not in out


def _ctrl_c(_host):
    raise KeyboardInterrupt


def _interrupted(tmp_path, monkeypatch, *, stop, summary, tick=_ctrl_c):
    """A flown session stopped by Ctrl-C, run through the shipped entry point."""
    rig = _Rig()
    events = []
    monkeypatch.setattr(rig, "stop", lambda: stop(events))
    monkeypatch.setattr(rig, "ptt", lambda on: events.append(on) or True)
    monkeypatch.setattr(onair.ota, "Rig", lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, "find_rigctl", lambda *_a: "fake-rigctl")
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, "find_device", lambda *a, **kw: 0)
    monkeypatch.setattr(onair, "_LiveInput", lambda *a, **kw: Clock())
    monkeypatch.setattr(onair, "_save_capture_async", lambda *a, **kw: None)

    monkeypatch.setattr(onair.PtcHost, "tick", tick)
    monkeypatch.setattr(onair, "_summary", lambda *a, **kw: summary(events))
    monkeypatch.setattr(sys, "argv", BASE + [
        "--transmit", "--serial", os.devnull, "--dial", "7100000",
        "--outdir", str(tmp_path / 'capture'), "--max-key", "1", "--max-cycles", "1"])
    return onair.main_refusing(), events


def test_a_second_ctrl_c_during_the_verdict_leaves_the_rig_down(
        tmp_path, monkeypatch, capsys):
    def again(events):
        events.append("verdict")
        raise KeyboardInterrupt

    code, events = _interrupted(tmp_path, monkeypatch, stop=lambda e: e.append("stop"),
                                summary=again)
    assert code == 130
    assert events[-1] == "verdict" and True in events[:events.index("stop")]
    assert True not in events[events.index("stop"):]
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.usefixtures("stop_handler")
def test_a_second_ctrl_c_inside_the_unkey_waits_for_the_power_restore(
        tmp_path, monkeypatch, capsys):
    ladder = []
    rig, deadmen = ladder_rig(monkeypatch, ladder)
    monkeypatch.setattr(onair, "_phase_power", lambda *_a: SimpleNamespace(
        restore=lambda: ladder.append("restore")))
    code, _ = _interrupted(tmp_path, monkeypatch, stop=lambda _e: rig.stop(),
                           summary=lambda _e: None)
    assert code == 130
    assert ladder == LADDER + ["restore"]
    assert deadmen[0] == ota.DEADMAN_BUDGET_S
    assert ota._depth == 0 and ota._pending is None
    assert "PTT off." in capsys.readouterr().out


def test_the_rest_of_a_stopped_unwind_gets_what_closing_and_draining_wait(
        tmp_path, monkeypatch):
    """What the teardown's hold hands the deadman must cover the waits that
    follow it: the card's close joining the recording thread, and the drain
    waiting on queued WAV writes for as long as `run` lets it."""
    handed = []
    held = onair.signals_held

    def recorded(after_s=None):
        handed.append(after_s)
        return held(after_s)

    monkeypatch.setattr(onair, "signals_held", recorded)
    code, _ = _interrupted(tmp_path, monkeypatch, stop=lambda _e: None,
                           summary=lambda _e: None)
    drain = inspect.signature(onair._drain_captures).parameters["timeout"].default
    assert code == 130 and handed, handed
    assert handed[0] >= onair.REC_JOIN_S + drain, (
        f"{handed[0]} s handed over for a {onair.REC_JOIN_S} s join and a {drain} s drain")


@SIGNALS
@pytest.mark.usefixtures("stop_handler")
def test_a_second_signal_between_finally_and_the_hold_still_stops_the_rig(
        tmp_path, monkeypatch):
    """The first signal starts the unwind; a second one, at any opcode between
    `_drive_session`'s `finally:` and the hold it opens, must not cost `Rig.stop`."""
    run = inspect.unwrap(onair._drive_session)
    source, first = inspect.getsourcelines(run)
    begin = next(i for i, line in enumerate(source)
                 if line.strip() == "unwinding = sys.exc_info()[1]") - 1
    end = next(i for i in range(begin, len(source)) if "with signals_held(" in source[i])
    regions = {run.__code__: set(range(first + begin, first + end + 1))}

    def first_signal(_host):
        signal.raise_signal(signal.SIGINT)

    class Trial:
        trials = 0

        def run(self):
            self.trials += 1
            where = tmp_path / str(self.trials)
            where.mkdir()
            self.code, self.events = _interrupted(
                where, monkeypatch, stop=lambda e: e.append("stop"),
                summary=lambda _e: None, tick=first_signal)

        def check(self, _outcome, n, _real):
            assert "stop" in self.events, f"opcode {n} skipped Rig.stop"
            assert self.code == 130, f"opcode {n}: {self.code}"
            monkeypatch.setattr(ota, "_pending", None)

    assert every_opcode(regions, signal.SIGINT, Trial()) > 5


@SIGNALS
@pytest.mark.parametrize("ending,status", [
    (KeyboardInterrupt, 130),
    (lambda: onair.Signalled(signal.SIGTERM), 143),
    (lambda: onair.Signalled(signal.SIGHUP), 129)])
def test_a_teardown_failure_under_a_stop_signal_is_still_said(
        tmp_path, monkeypatch, capsys, ending, status):
    def stopped(_host):
        raise ending()

    def fails(_events):
        raise RuntimeError("rigctl did not answer the unkey")

    code, _ = _interrupted(tmp_path, monkeypatch, stop=fails, summary=lambda e: None,
                           tick=stopped)
    assert code == status
    assert "RuntimeError: rigctl did not answer the unkey" in capsys.readouterr().err


def test_an_exception_the_session_handled_is_not_printed_as_a_teardown_failure(
        tmp_path, monkeypatch, capsys):
    def ctrl_c_while_handling(_host):
        try:
            raise ValueError("the session handled this")
        except ValueError:
            raise KeyboardInterrupt

    code, _ = _interrupted(tmp_path, monkeypatch, stop=lambda _e: None,
                           summary=lambda _e: None, tick=ctrl_c_while_handling)
    assert code == 130
    assert "the session handled this" not in capsys.readouterr().err


@pytest.mark.parametrize("linked,optional,ids", [
    (False, False, 1), (True, False, 1), (False, True, 1), (True, True, 0)])
def test_a_linked_session_closes_with_cw_unless_cwid_is_optional(linked, optional, ids):
    from unittest.mock import Mock
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx = SimpleNamespace(identify=Mock())
    run_reporting(Mock(), Mock(), tx, linked=linked,
                  args=SimpleNamespace(mycall=CALL, id_mode='cw', p4_link=True, cwid_optional=optional))
    assert tx.identify.call_count == ids


def test_the_modems_closing_id_reaches_chat_once(tmp_path):
    tx, _, _ = transmitter(tmp_path)
    records, calls = deque(), []
    tx.tx_listener = records.append
    chat = Transmissions(records, identified=calls.append)
    tx.identify('n0call', as_unproto=True)
    [record] = records
    assert record['label'] == identification.id_label('N0CALL', unproto_copies=unproto.COPIES)
    assert chat.lines() == ['TX ID N0CALL (P1 unproto): sent']
    assert calls == ['N0CALL']


@pytest.mark.parametrize('mode', ['cw', 'mode'])
@pytest.mark.parametrize('peer', ['silent', 'late', 'carrier'])
def test_peer_close_listens_for_one_bounded_identification(tmp_path, mode, peer):
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx, _, _ = transmitter(tmp_path, max_key=10)
    tx.p4_probe = p4probe.EntryProbe()
    tx.p4_probe.mycall = CALL
    tx.p4_probe.reason = 'peer closed'
    fs = onair.FS
    start = tx.live.pos
    at = start + round(7.9 * fs)
    earliest = start + 8 * fs
    if peer == 'late':
        audio = cwid.audio('K7ABC') if mode == 'cw' else unproto.signal(b'de K7ABC\r')
        tx.live.audio[at:at + len(audio)] = audio
        earliest = at + len(audio)
    elif peer == 'carrier':
        signal = tx.live.audio[at:]
        signal[:] = .3 * np.sin(2 * np.pi * 1500 * np.arange(len(signal)) / fs)
        earliest = at + 10 * fs
    run_reporting(lambda *a, **kw: None, lambda: None, tx, linked=True,
                  args=SimpleNamespace(mycall=CALL, id_mode=mode, p4_link=True, cwid_optional=False))
    assert tx.rig.edges == [True, False]
    assert earliest <= tx.tx_key_up <= earliest + fs // 2 + tx.raster.cycle_n
    assert [e['kind'] for e in tx.p4_probe.id] == ['cw' if mode == 'cw' else 'unproto']
    budget = onair._p4_id_budget(tx)
    assert budget['peer_id_seconds'] == 8 + tx.max_key


def test_peer_listen_budget_survives_a_receive_failure(tmp_path, monkeypatch):
    from hfmodem.shrike.station_runtime import _IdHold

    tx, _, _ = transmitter(tmp_path, max_key=10)
    start = tx.live.pos
    monkeypatch.setattr(tx.live, 'take_until', lambda end: np.empty(0))
    tx.identify(CALL, after_peer=True)
    assert not tx.rig.edges
    fallback = _IdHold(start, tx.peer_id_until)
    assert fallback.place() == (start + 18 * onair.FS, None)
    assert fallback.cap == start + 18 * onair.FS


@pytest.mark.parametrize('ending', ['clean', 'lost', 'still answering', 'unanswered'])
def test_mode_closes_once_in_pactor_after_the_peer(tmp_path, capsys, ending):
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    from hfmodem.tests.shrike.test_ptc_unproto import decoded
    tx, _, _ = transmitter(tmp_path)
    tx.p4_probe = p4probe.EntryProbe()
    tx.set_host_control('FSKAMPL', 750)
    live, cycle = tx.live, tx.raster.cycle_n
    start = live.pos
    clean = ending == 'clean'
    if clean:
        tx.raster.note_peer_codeword(tx.boundary - 4000, 5760, 'CS1/ack', 'K7ABC')
    elif ending == 'still answering':
        at = start + cycle - 8000
        answer = pactor1.control_signal(pactor1.CS_SPEED)
        live.audio[at:at + len(answer)] = answer
    capsys.readouterr()
    run_reporting(lambda *a, **kw: None, lambda: None, tx, linked=ending != 'unanswered',
                  host=SimpleNamespace(arq=SimpleNamespace(goodbye_acked=clean)),
                  args=SimpleNamespace(mycall='TACTIC', idcall='K1ABC', id_mode='mode',
                                       p4_link=True, cwid_optional=True))
    [audio] = live.sent
    assert decoded(audio) == b'de K1ABC\r'
    expected = tx._keyed_audio(unproto.signal(b'de K1ABC\r', 100, unproto.COPIES),
                               tx._fsk_drive, onair.P1_PACKET_TAIL_N)
    np.testing.assert_array_equal(audio, expected)
    if clean:
        assert tx.tx_key_up >= tx.raster.boundary(1) + 1760
    else:
        assert tx.tx_key_up >= start + cycle
        assert any(a == start and b >= start + cycle for a, b in live.taken)
        if ending == 'still answering':
            assert tx.tx_key_up > at + len(answer) + cycle
        else:
            assert tx.slot == 2
    [event] = _tx_events(capsys.readouterr().out)
    assert 'unproto' in event['label'] and 'K1ABC' in event['label']
    assert tx.p4_probe.closing_id_completed and not tx.p4_probe.result()['missing_closing_id']
    assert tx.p4_probe.id == [dict(kind='unproto', call='K1ABC',
                                   start_sample=tx.tx_audio_start, end_sample=tx.tx_end)]


@pytest.mark.parametrize('reason', ['cw', 'none', 'encrypted', 'CWID 4 2', 'id_only',
                                    'refused', 'render failure'])
def test_morse_closing_exceptions(tmp_path, monkeypatch, reason):
    from hfmodem.tests.kestrel.test_station_id import _decode
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx, _, _ = transmitter(tmp_path)
    tx.p4_probe = p4probe.EntryProbe()
    if reason == 'render failure':
        def failed(data):
            raise ValueError('cannot render unproto')
        monkeypatch.setattr(unproto, 'signal', failed)
    tx.encrypted_contact = reason == 'encrypted'
    attempts, emit = [], tx._tx

    def refuse(audio, label, *args, **kw):
        attempts.append(label)
        if 'unproto' in label:
            return onair.REFUSED
        return emit(audio, label, *args, **kw)

    monkeypatch.setattr(tx, '_tx', refuse)
    mode = reason if reason in ('cw', 'none') else 'mode'
    run_reporting(lambda *a, **kw: None, lambda: None, tx, linked=True,
                  scs_closing=reason == 'CWID 4 2',
                  host=SimpleNamespace(arq=SimpleNamespace(goodbye_acked=True)),
                  args=SimpleNamespace(mycall=CALL, id_mode=mode, id_only=reason == 'id_only',
                                       p4_link=True, cwid_optional=False))
    if reason == 'none':
        assert not attempts and not tx.live.sent and not tx.rig.edges and not tx.p4_probe.id
        assert not tx.p4_probe.closing_id_completed and not tx.p4_probe.result()['missing_closing_id']
    else:
        [audio] = tx.live.sent
        assert _decode(audio, cwid.WPM) == CALL
        assert len(attempts) == (2 if reason == 'refused' else 1)
        assert [e['kind'] for e in tx.p4_probe.id] == ['cw']
    if reason == 'CWID 4 2':
        assert tx.p4_probe.closing_id_completed
        expected = tx._keyed_audio(cwid.audio(CALL, tone_hz=host_cwid.CENTER_HZ),
                                   tx._fsk_drive * 10**(-3/20), 0)
        np.testing.assert_array_equal(audio, expected)


@pytest.mark.parametrize('ending', ['lost', 'local', 'unanswered'])
def test_none_sends_no_closing_id(tmp_path, ending):
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx, _, _ = transmitter(tmp_path)
    tx.p4_probe = p4probe.EntryProbe()
    tx._local_stop_requested = ending == 'local'
    result = run_reporting(lambda *a, **kw: None, lambda: None, tx,
                           linked=ending != 'unanswered',
                           host=SimpleNamespace(arq=SimpleNamespace(goodbye_acked=False)),
                           args=SimpleNamespace(mycall=CALL, id_mode='none', p4_link=True,
                                                cwid_optional=False))
    assert not tx.live.sent and not tx.rig.edges and not tx.p4_probe.id
    assert not tx.p4_probe.closing_id_completed and not tx.p4_probe.result()['missing_closing_id']
    assert result['code'] == (3 if ending == 'local' else 0)


@pytest.mark.parametrize('mode', ['mode', 'none'])
@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('profile', ['encrypted', 'CWID 4 2', 'encrypted with CWID 4 2'])
def test_lost_link_and_local_stop_keep_required_morse(tmp_path, profile, local, mode):
    from hfmodem.tests.kestrel.test_station_id import _decode
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx, _, _ = transmitter(tmp_path)
    tx.p4_probe = p4probe.EntryProbe()
    tx.encrypted_contact = profile.startswith('encrypted')
    tx._local_stop_requested = local
    requested = profile.endswith('CWID 4 2')
    run_reporting(lambda *a, **kw: None, lambda: None, tx, linked=True,
                  scs_closing=requested,
                  host=SimpleNamespace(arq=SimpleNamespace(goodbye_acked=False)),
                  args=SimpleNamespace(mycall=CALL, id_mode=mode, p4_link=True,
                                       cwid_optional=True))
    if mode == 'none' and not requested:
        assert not tx.rig.edges and not tx.live.sent and not tx.p4_probe.id
        assert tx.p4_probe.closing_id_disabled and not tx.p4_probe.closing_id_completed
    else:
        [audio] = tx.live.sent
        assert tx.rig.edges == [True, False]
        assert _decode(audio, cwid.WPM) == CALL
        assert tx.p4_probe.closing_id_completed
        assert [e['kind'] for e in tx.p4_probe.id] == ['cw']


def test_cli_station_default_closes_with_unproto(tmp_path, monkeypatch, capsys):
    from hfmodem.tests.shrike.test_ptc_unproto import decoded
    path = tmp_path / 'station.toml'
    path.write_text('schema = 1\n[station]\ncontrol = "local"\nregulatory = "unregulated"\n'
                    'because = "dummy load"\nidcall = "K1ABC"\n')
    monkeypatch.setenv(config.STATION_ENV, str(path))
    monkeypatch.delenv('IDCALL', raising=False)
    monkeypatch.setattr(p4probe, 'code_revision', lambda *a: None)
    monkeypatch.setattr(onair.PtcHost, 'tick', lambda host: host.peer.p4_probe.request(0, b'', 0))
    monkeypatch.setattr(onair, '_run_p4_probe', lambda *a, **kw: 'link lost')
    clock = Clock()
    _flown(tmp_path, monkeypatch, '--after-connect', 'p1-robust', '--p4-link',
           '--max-cycles', '1', max_key=40, live=clock)
    assert decoded(clock.sent[-1]) == b'de K1ABC\r'
    assert 'P4 identification: closing unproto ID present' in capsys.readouterr().out


def test_cwid_optional_is_off_by_default():
    assert not _parsed().cwid_optional
    assert _parsed("--cwid-optional").cwid_optional


@pytest.mark.parametrize('linked', [False, True])
def test_distinct_cw_survives_optional_link_suppression(linked):
    from unittest.mock import Mock
    from hfmodem.tests.shrike.test_p4_rx_exception_0344 import run_reporting
    tx = SimpleNamespace(identify=Mock())
    run_reporting(Mock(), Mock(), tx, linked=linked,
                  args=SimpleNamespace(mycall='TACTIC', idcall='K1ABC', id_mode='cw', p4_link=True,
                                       cwid_optional=True))
    tx.identify.assert_called_once_with('K1ABC', listen=True)


def test_pactor_tactical_digital_call_and_distinct_cw_audio(tmp_path, monkeypatch):
    from hfmodem.tests.kestrel.test_station_id import _decode
    clock, rig, calls = Clock(), _Rig(), []
    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair.ota, 'ptt_device', lambda *a, **kw: None)
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: 0)
    monkeypatch.setattr(onair, '_LiveInput', lambda *a, **kw: clock)
    monkeypatch.setattr(onair, '_save_capture_async', lambda *a, **kw: None)
    original = onair.PtcHost
    def host(*a, **kw):
        instance = original(*a, **kw)
        calls.append((kw['mycall'], instance.p1_setup_payload()))
        return instance
    monkeypatch.setattr(onair, 'PtcHost', host)
    args = _parsed('--mycall=TACTIC', '--idcall=K1ABC', '--cwid-optional',
                   '--transmit', '--serial', os.devnull, '--dial', '7100000',
                   '--outdir', str(tmp_path / 'capture'), '--max-cycles', '1')
    onair.run(args)
    assert calls[0][0] == 'TACTIC' and calls[0][1].upper().endswith(b'TACTIC\r')
    assert _decode(clock.sent[-1], cwid.WPM) == 'K1ABC'


def test_pactor_invalid_cw_identity_stops_before_hardware(tmp_path, monkeypatch):
    monkeypatch.setattr(onair.ota, 'Rig', lambda *a, **kw: pytest.fail('rig opened'))
    monkeypatch.setattr(onair.ota, 'find_rigctl', lambda *_a: 'fake-rigctl')
    monkeypatch.setattr(onair, 'find_device', lambda *a, **kw: pytest.fail('audio opened'))
    args = _parsed('--idcall=ß', '--transmit', '--serial', os.devnull,
                   '--outdir', str(tmp_path))
    with pytest.raises(SystemExit, match='ASCII'):
        onair.run(args)


def test_the_closing_id_sounds_at_the_channel_centre_and_the_data_level(tmp_path):
    from hfmodem.core.occupied import occupied_hz
    tx, _, _ = transmitter(tmp_path)
    t = np.arange(round(.96 * onair.FS)) / onair.FS
    phases = np.random.default_rng(2).uniform(0, 2 * np.pi, 18)
    data = sum(np.sin(2 * np.pi * (500 + 100 * k) * t + p) for k, p in enumerate(phases))
    tx._tx(data.astype(np.float32), "P3 data")
    tx.identify(CALL)
    sent, ident = tx.live.sent
    spectrum = np.abs(np.fft.rfft(ident))
    assert np.fft.rfftfreq(ident.size, 1 / onair.FS)[spectrum.argmax()] == \
        pytest.approx(sum(occupied_hz("pactor")) / 2, abs=2)
    assert levels.sounding_rms(ident) == pytest.approx(levels.sounding_rms(sent), rel=.01)
    assert np.abs(ident).max() < np.abs(sent).max()


def test_a_guard_that_never_lifts_gives_up_after_its_bound_and_says_so(tmp_path, capsys):
    tx, _, _ = transmitter(tmp_path)
    aimed = []
    tx.raster.key_refusal = lambda *a, **k: aimed.append(tx.boundary) or "always busy"
    tx.identify(CALL)
    assert len(aimed) == onair.ISS_GUARD_CYCLES + 2 == len(set(aimed))
    assert len(tx.keyed) == 1 and not tx.live.sent
    assert not tx.rig.edges
    out = capsys.readouterr().out
    assert out.count("waits a slot past our peer") == onair.ISS_GUARD_CYCLES + 2
    assert out.count(f"IDENTIFICATION NOT CONFIRMED (ValueError('transmit guard "
                     f"refused identification: always busy')) -- send {CALL} by hand") == 1


def test_a_p3_packet_and_an_irs_onset_age_out_by_their_one_cycle_life(tmp_path):
    tx, _, _ = transmitter(tmp_path)
    r = tx.raster
    width = 4800
    r._p3_peer = (tx.boundary - width, width, r.cycle_n, r.cycles)
    r.peer_onset = tx.boundary - width
    r.forget_stale(tx.boundary - width + r.cycle_n + width)
    assert r._p3_peer is not None
    r.forget_stale(tx.boundary - width + r.cycle_n + width + 1)
    assert r._p3_peer is None and r.peer_onset is not None
    r.forget_stale(tx.boundary - width + r.cycle_n + r.data_n)
    assert r.peer_onset is not None
    r.forget_stale(tx.boundary - width + r.cycle_n + r.data_n + 1)
    assert r._p3_peer is None and r.peer_onset is None


@pytest.mark.parametrize("long", [False, True])
def test_p3_breakin_projection_keeps_its_packet_width_through_settle(
        tmp_path, monkeypatch, long):
    tx, _, _ = transmitter(tmp_path)
    r = tx.raster
    r.protocol = onair.Protocol.PACTOR3
    r._p3_peer_confirmed = True
    r.cycle_long = long
    # A CS3 head projects the short changeover packet even on a long cycle.
    width = onair.P3_PACKET_N
    at = tx.boundary - onair.ISS_GUARD_CYCLES * r.cycle_n - width
    r.note_peer_codeword(at, onair.P3_CS_N, "BREAK-IN", "K7ABC",
                         protocol=onair.Protocol.PACTOR3)
    assert r._peer_air_evidence()[1] == width
    seen = []
    forget = r.forget_stale

    def age(carrier):
        forget(carrier)
        seen.append((carrier, r.peer_cs))

    monkeypatch.setattr(r, "forget_stale", age)
    tx.identify(CALL)
    assert seen[0][0] == r.boundary(1) - round(tx.settle * onair.FS)
    assert seen[0][1] is not None
    assert seen[-1][1] is None
    assert tx.tx_key_up - at > onair.ISS_GUARD_CYCLES * r.cycle_n + width
    assert len(tx.keyed) == 2


def test_p3_packet_age_uses_the_cadence_that_the_guard_projects(tmp_path):
    tx, _, _ = transmitter(tmp_path)
    r = tx.raster
    r.protocol = onair.Protocol.PACTOR3
    r.sending = False
    at, width, cadence = tx.boundary, 4800, 3 * r.cycle_n
    r._p3_peer = (at, width, cadence, r.cycles)
    r.forget_stale(at + r.cycle_n + width + 1)
    assert r._p3_peer is not None
    r.forget_stale(at + cadence + width)
    assert r._p3_peer is not None
    assert r.key_refusal(at + cadence + width - 1, 1) is not None
    r.forget_stale(at + cadence + width + 1)
    assert r._p3_peer is None


@pytest.mark.parametrize("failure", [SystemExit("SIGTERM"), KeyboardInterrupt(),
                                    RuntimeError("first playback failed")])
@pytest.mark.parametrize("teardown", [None, "report", "close", "stop"])
def test_first_burst_failure_warns_after_unkey_and_preserves_stop_signals(
        tmp_path, monkeypatch, capsys, failure, teardown):
    events = []

    def stage(name):
        events.append(name)
        if name == teardown:
            raise RuntimeError("cleanup failed")
        return name

    class FirstBurst(Clock):
        def transmit(self, audio, **kwargs):
            kwargs["key"](True)
            try:
                raise failure
            finally:
                kwargs["key"](False)

        def close(self):
            stage("close")

    live, rig = FirstBurst(), _Rig()
    monkeypatch.setattr(rig, "stop", lambda: stage("stop"))
    monkeypatch.setattr(onair.ota, "Rig", lambda *a, **kw: rig)
    monkeypatch.setattr(onair.ota, "find_rigctl", lambda *_a: "fake-rigctl")
    monkeypatch.setattr(onair.ota, "ptt_device", lambda *a, **kw: None)
    monkeypatch.setattr(onair, "find_device", lambda *a, **kw: 0)
    monkeypatch.setattr(onair, "_LiveInput", lambda *a, **kw: live)
    monkeypatch.setattr(onair, "_save_capture_async", lambda *a, **kw: None)
    monkeypatch.setattr(onair.rates, "host_report", lambda: stage("report"))
    monkeypatch.setattr(onair.RadioTx, "identify", lambda *a: events.append("id"))
    args = _parsed("--transmit", "--serial", os.devnull, "--dial", "7100000",
                   "--outdir", str(tmp_path / "capture"), "--max-cycles", "1")
    with pytest.raises(type(failure) if not isinstance(failure, Exception) or teardown is None
                       else RuntimeError):
        onair.run(args)
    assert events[0] == "stop" and "close" in events and "id" not in events
    assert rig.edges == [True, False]
    assert capsys.readouterr().out.count(f"send {CALL} by hand") == 1
