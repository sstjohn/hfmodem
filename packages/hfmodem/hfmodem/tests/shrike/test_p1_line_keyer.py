# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import ast
import inspect
import os
import struct
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hfhost import waits
from hfmodem.core import claim, ptt
from hfmodem.core.rigs import RIGS
from hfmodem.shrike import beacon, onair, ota, spec


class FakeLine:
    def __init__(self, device):
        self.device = device
        self.calls = []
        self.opened = False
        self.state = False
        self.readable = True
        self.fail_on = None
        self.open_error = False
        self.open_hook = None
        self.drive_hook = None
        self.released_low = None

    def open(self):
        self.calls.append("open")
        self.opened = True
        self.state = False
        if self.open_hook:
            self.open_hook()
        if self.open_error:
            raise ptt.PttError("partial open")

    def sense(self):
        self.calls.append("sense")
        return self.state if self.readable and self.opened else None

    def assert_(self, on):
        self.calls.append(on)
        if self.drive_hook:
            self.drive_hook(on)
        if not self.opened or self.fail_on is on:
            raise ptt.PttError("refused drive")
        self.state = on

    def release(self):
        self.calls.append("release")
        if self.opened:
            self.released_low = self.fail_on is not False and self.readable
            if self.fail_on is not False:
                self.state = False
            self.opened = False


@pytest.fixture
def line_rig(monkeypatch):
    lines = []

    def make(device, *, line="rts"):
        line = FakeLine(device)
        lines.append(line)
        return line

    def forbidden(*args, **kwargs):
        pytest.fail("PTT must not open CAT, a process, or a real device")

    monkeypatch.setattr(ptt, "RtsPtt", make)
    monkeypatch.setattr(ota, "find_rigctl", lambda directory: "fake-rigctl")
    monkeypatch.setattr(ota.subprocess, "Popen", forbidden)
    monkeypatch.setattr(ota.subprocess, "run", forbidden)
    monkeypatch.setattr(ota, "require_char_device", forbidden)
    rig = ota.Rig(1, "fake-cat", 38400, ptt_port="fake-line")
    monkeypatch.setattr(rig, "_once", lambda *a: SimpleNamespace(
        stdout="PKTUSB\n2400\n", returncode=0, stderr=""))
    yield rig, lines[0]
    rig.stop()


def test_first_and_later_keys_use_one_open_and_line_evidence(line_rig):
    rig, line = line_rig
    assert rig.key_failure() is not None
    rig.arm()
    assert line.calls == ["open", "sense"]
    for _ in range(2):
        assert rig.ptt(True)
        assert rig.key_failure() is None
        assert rig.ptt(False)
        assert rig.key_failure() is None
    assert line.calls == ["open", "sense", True, "sense", False, "sense",
                          True, "sense", False, "sense"]
    rig._sick = True
    rig._errs.append("CAT refused a command")
    rig._proc = SimpleNamespace(poll=lambda: 1)
    assert rig.key_failure() is None
    rig._proc = None
    rig.stop()
    assert not line.opened
    assert line.released_low is True
    assert not rig.ptt(True)
    assert line.calls.count("open") == 1


@pytest.mark.parametrize("readback", [True, None])
def test_arm_requires_positive_low_before_first_assert(line_rig, readback):
    rig, line = line_rig
    line.open_hook = lambda: setattr(line, "state", readback)
    with pytest.raises(ptt.PttError, match="not confirmed low"):
        rig.arm()
    assert True not in line.calls
    assert not line.opened
    assert rig.retired
    assert not rig.ptt(True)


@pytest.mark.parametrize("failure", ["refused", "unreadable", "high"])
def test_failed_unkey_retires_and_refuses_next_key(line_rig, failure):
    rig, line = line_rig
    assert rig.ptt(True)
    if failure == "refused":
        line.fail_on = False
    elif failure == "unreadable":
        line.readable = False
    else:
        line.sense = lambda: True
    assert not rig.ptt(False)
    assert rig.retired and rig._keyer.must_retire
    assert rig.key_failure() is not None
    before = list(line.calls)
    assert not rig.ptt(True)
    assert line.calls == before


@pytest.mark.parametrize("failure", ["refused", "unreadable"])
def test_failed_key_is_not_carrier_and_drops_line(line_rig, failure):
    rig, line = line_rig
    rig.arm()
    if failure == "refused":
        line.fail_on = True
    else:
        line.readable = False
    assert not rig.ptt(True)
    assert rig.key_failure() is not None
    assert False in line.calls
    assert line.state is False


@pytest.mark.parametrize("when", ["before_assert", "after_assert"])
def test_key_overtaken_by_stop(line_rig, when):
    rig, line = line_rig
    rig.arm()
    entered, proceed = threading.Event(), threading.Event()
    result = []
    if when == "before_assert":
        def hook(on):
            if on:
                entered.set()
                assert proceed.wait(20)
        line.drive_hook = hook
    else:
        sense = line.sense
        def delayed_sense():
            state = sense()
            if state:
                entered.set()
                assert proceed.wait(20)
            return state
        line.sense = delayed_sense
    worker = threading.Thread(target=lambda: result.append(rig.ptt(True)))
    worker.start()
    try:
        assert entered.wait(20)
        rig.stop()
    finally:
        proceed.set()
        worker.join(20)
    assert not worker.is_alive()
    assert result == [False]
    assert rig.retired
    assert not line.state and not line.opened
    assert not rig.ptt(True)
    assert rig.key_failure() is not None


def test_stop_overtakes_arm_and_releases_late_open(line_rig):
    rig, line = line_rig
    line.open_hook = rig.stop
    with pytest.raises(ptt.PttError):
        rig.arm()
    assert not line.opened
    assert rig.retired
    assert True not in line.calls


def test_partial_initialization_releases_without_opening_cat(line_rig):
    rig, line = line_rig
    line.open_error = True
    with pytest.raises(ptt.PttError, match="partial open"):
        rig.arm()
    rig.stop()
    assert line.calls.count("open") == 1
    assert not line.opened
    assert rig.retired
    assert True not in line.calls


def test_stop_before_arm_never_opens_line(line_rig):
    rig, line = line_rig
    rig.stop()
    rig.stop()
    assert "open" not in line.calls
    assert not rig.ptt(True)


def test_stop_releases_line_before_cat_close(line_rig, monkeypatch):
    rig, line = line_rig
    assert rig.ptt(True)
    def close():
        assert line.state is False
        assert not line.opened
    monkeypatch.setattr(rig, "_close", close)
    rig.stop()


def test_release_readback_failure_retires(line_rig, capsys):
    rig, line = line_rig
    assert rig.ptt(True)
    line.readable = False
    rig.stop()
    assert rig.retired
    assert "NOT CONFIRMED LOW" in capsys.readouterr().out


def test_line_keyer_honours_abort_and_retirement(line_rig):
    rig, line = line_rig
    rig.arm()
    rig._down.set()
    assert not rig._keyer.key(True)
    rig._down.clear()
    rig._keyer.must_retire = True
    assert not rig._keyer.key(True)
    assert True not in line.calls


def test_all_hamlib_argv_disable_ptt(line_rig, monkeypatch):
    rig, line = line_rig
    monkeypatch.setattr(rig, "_once", ota.Rig._once.__get__(rig))
    calls = []
    def run(argv, timeout, **_kw):
        calls.append(argv)
        if argv[-1] == "m":
            return SimpleNamespace(returncode=0, stdout="PKTUSB\n2400\n", stderr="")
        if "VS;" in argv:
            return SimpleNamespace(returncode=0,
                stdout="VS0; MD0C; MD1C; SH020; RF00;", stderr="")
        return SimpleNamespace(returncode=0, stdout="7100000\n", stderr="")
    monkeypatch.setattr(ota, "cat_once", run)
    calls.append(rig._argv())
    rig.get_freq()
    rig.get_power()
    rig.set_power_once(0.1)
    rig.get_mode()
    rig.get_frequency_readback()
    try:
        rig.get_receiver_filters()
    except ota.ReceiverReadbackError:
        pass
    assert len(calls) == 7
    for argv in calls:
        assert argv[argv.index("-P") + 1] == "NONE"
        assert "-p" not in argv and "T" not in argv
    assert not line.opened


@pytest.mark.parametrize("ptt_type", ["RIG", "RTS", "DTR", "NONE"])
def test_non_line_keying_is_not_selectable(ptt_type):
    with pytest.raises(ValueError, match="LINE"):
        ota.Rig(1, "fake-cat", 38400, ptt_type=ptt_type)


@pytest.mark.parametrize("ptt_type", ["LINE", "RIG", "RTS", "DTR", "NONE"])
def test_ptt_type_option_is_removed(ptt_type):
    with pytest.raises(SystemExit) as exc:
        onair.build_parser().parse_args(["--ptt-type", ptt_type])
    assert exc.value.code == 2


def test_cli_has_no_ptt_type():
    assert not hasattr(onair.build_parser().parse_args([]), "ptt_type")


@pytest.mark.parametrize("profile", ["g90", "x6100"])
def test_line_keyer_has_no_cat_ptt_fallback(line_rig, profile):
    assert ota.ptt_device(profile, "must-not-stat-cat") is None
    rig = ota.Rig(1, "fake-cat", 38400)
    assert rig.ptt(True) is False
    assert rig.ptt(False) is True
    assert rig.key_failure() == ota.NO_KEYING_LINE
    rig.stop()


@pytest.mark.parametrize("listen, seconds", [
    ([], (8 + 2) * spec.CYCLE_SHORT_S),
    (["--max-cycles", "3"], (3 + 2) * spec.CYCLE_SHORT_S),
    (["--listen-only", "0.01"], 0.01),
    (["--answer", "0.02"], 0.02),
])
@pytest.mark.parametrize("profile", ["g90"])
def test_no_line_profile_runs_receive_only(monkeypatch, tmp_path, capsys, profile, listen,
                                           seconds):
    events = []
    if "--answer" in listen:
        # This profile's settle exceeds the answer delay, which refuses
        # --answer before any listening; the budget is pinned on a row that does.
        monkeypatch.setitem(RIGS[profile], "settle", 0.02)

    class Admission:
        held = True

        def opened(self):
            assert self.held
            self.held = False
            events.append("opened")

        def failed(self):
            self.held = False
            events.append("failed")

    admission = Admission()

    def inherited(fd, *, launch):
        assert (fd, launch) == (9, True)
        events.append("inherited")
        return admission

    monkeypatch.setattr(claim, "received", lambda launch=False: inherited(9, launch=launch))
    args = onair.build_parser().parse_args([
        "--rig", profile, "--transmit", "--mycall", "W9SSJ", *listen,
        "--outdir", str(tmp_path / "receive"), "--ptt-port", "must-not-open",
    ])
    recordings = []
    def rec(n, **kwargs):
        assert admission.held
        events.append("capture")
        recordings.append(n)
        return np.zeros((n, 1), dtype=np.float32)
    def forbidden(*args, **kwargs):
        pytest.fail("receive-only profile tried to open a rig or output device")
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(rec=rec, wait=lambda: None))
    monkeypatch.setattr(ota, "Rig", forbidden)
    def device(name, direction, **kwargs):
        assert direction == "in"
        return "fake-input"
    monkeypatch.setattr(onair, "find_device", device)
    monkeypatch.setattr(onair.rxfront, "decode_events", lambda audio: [])
    assert onair.run(args) == 0
    assert recordings == [int(seconds * onair.FS)]
    assert not args.transmit
    assert ota.NO_KEYING_LINE in capsys.readouterr().out
    assert events == ["inherited", "capture", "opened", "failed"]


def test_beacon_without_line_never_opens_devices(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["beacon", "--rig", "g90", "--serial", "fake",
                                      "--mycall", "W9SSJ", "--dxcall", "W9SSJ"])
    monkeypatch.setattr(beacon, "find_device", lambda *a: pytest.fail("audio open"))
    monkeypatch.setattr(beacon, "Rig", lambda *a, **k: pytest.fail("rig open"))
    beacon.main()
    assert ota.NO_KEYING_LINE in capsys.readouterr().out


def test_daemon_ptt_implementations_are_deleted():
    tree = ast.parse(inspect.getsource(ptt))
    names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert "OneShotRigctl" not in names
    assert "_RigctldPtt" not in names
    keyer = inspect.getsource(ptt.Keyer)
    for branch in ("transport.paced", "attempt_timeout", "confirm_silence", "drop_rts",
                   "taken_note", "time.sleep"):
        assert branch not in keyer
    assert "OneShotRigctl" not in inspect.getsource(ota)


@pytest.fixture
def watchdogs(monkeypatch):
    callbacks = []

    class Event:
        def __init__(self):
            self._set = False

        def wait(self, timeout=None):
            return False

        def set(self):
            self._set = True

        def is_set(self):
            return self._set

    class Thread:
        def __init__(self, target, **kwargs):
            callbacks.append(target)

        def start(self):
            pass

    monkeypatch.setattr(threading, "Thread", Thread)
    monkeypatch.setattr(threading, "Event", Event)
    # The bound runs out the moment a watchdog is called, as `Event.wait` does above.
    monkeypatch.setattr(waits, "sleep_until", lambda done, deadline: done())
    monkeypatch.setattr(ota, "sleep_until", waits.sleep_until)
    return callbacks


def test_play_watchdog_stops_the_same_line_keyer(line_rig, watchdogs, monkeypatch):
    rig, line = line_rig
    monkeypatch.setattr(ota, "_warm_output", lambda device: None)
    def play(*args):
        assert line.state
        watchdogs[0]()
        assert not line.state and not line.opened
    monkeypatch.setattr(ota, "play_drained", play)
    ota._play(np.zeros(8), "fake-output", 1, rig, settle=0)
    assert rig._down.is_set()
    assert not rig.ptt(True)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("low_confirmed", [False, True])
def test_duplex_watchdog_unkeys_without_ending_cat(
        line_rig, watchdogs, monkeypatch, guarded, low_confirmed):
    rig, line = line_rig
    cat = object()
    rig._proc = cat
    closes = []
    monkeypatch.setattr(rig, "_close", lambda: closes.append(True))
    live = onair._LiveInput.__new__(onair._LiveInput)
    live._duplex = True
    live.fs = onair.FS
    live.samples = 0
    live._blk = 128
    live.geometry_n = 0
    live._lat = 0
    live.tx_latency_n = 0
    live._dac_time = lambda index: 0
    live._sleep_until = lambda when: None
    live.sample_now = lambda: 0
    def drain(timeout):
        if live._tx is None:
            return False
        assert line.state
        line.readable = low_confirmed
        watchdogs[0]()
        # The keyer polls the stream until its own limit: put the clock past
        # it so the next poll gives up instead of spinning out real seconds.
        monkeypatch.setattr(onair.time, "monotonic", lambda: float("inf"))
        assert line.calls[-2:] == [False, "sense"]
        assert not line.state and line.opened
        assert live._tx is None
        assert not rig._down.is_set()
        assert rig._proc is cat and closes == []
        assert rig.retired is (not low_confirmed)
        return False
    live._tx_done = SimpleNamespace(clear=lambda: None, wait=drain)
    key = rig.ptt
    if guarded:
        tx = onair.RadioTx.__new__(onair.RadioTx)
        tx._p3_tx_admit = lambda: None
        key = tx._p3_key_guard(key)
    with pytest.raises(SystemExit, match="output stream never sent"):
        live.transmit(np.zeros(8), at=1024, key=key)
    assert not rig._down.is_set()
    assert rig._proc is cat and closes == []
    assert rig.ptt(True) is low_confirmed


def test_ota_without_line_records_only(monkeypatch, tmp_path, capsys):
    args = SimpleNamespace(outdir=str(tmp_path), dry_run=False, rig="g90",
                           audio_in="fake-input", listen=0.01)
    recorded = []
    monkeypatch.setattr(ota, "find_device", lambda name, direction: "fake-input")
    monkeypatch.setattr(ota, "_record", lambda *args: recorded.append(args))
    monkeypatch.setattr(ota, "Rig", lambda *a, **k: pytest.fail("rig open"))
    ota.run(args)
    assert recorded == [(0.01, "fake-input", str(tmp_path / "listen.wav"))]
    assert ota.NO_KEYING_LINE in capsys.readouterr().out


def test_failed_arm_closes_cat_after_releasing_line(line_rig, monkeypatch):
    rig, line = line_rig
    line.open_error = True
    closed = []
    def close():
        assert not line.opened
        closed.append(True)
    monkeypatch.setattr(rig, "_close", close)
    with pytest.raises(ptt.PttError):
        rig.arm()
    assert closed == [True]


def test_interrupted_arm_releases_line(line_rig):
    rig, line = line_rig
    def interrupt():
        raise KeyboardInterrupt
    line.open_hook = interrupt
    with pytest.raises(KeyboardInterrupt):
        rig.arm()
    assert not line.opened
    assert rig.retired


def test_removed_daemon_keyers_have_no_remaining_callers(tools):
    from hfmodem.besra import radio
    assert "OneShotRigctl" not in inspect.getsource(radio)
    bridge = (tools / "rig_client.py").read_text()
    assert "_RigctldPtt" not in bridge
    assert "self._daemon" not in bridge


def test_besra_without_a_line_cannot_key(monkeypatch):
    import atexit
    from hfmodem.besra import radio
    monkeypatch.setattr(radio, "find_rigctl", lambda name: "fake-rigctl")
    rig = radio.Rig(1036, "fake-cat", 38400)
    atexit.unregister(rig._atexit_unkey)
    monkeypatch.setattr(rig, "_write", lambda *a: pytest.fail("PTT reached CAT"))
    assert rig.ptt(True) is False
    assert rig.ptt(False) is True
    rig.stop()


def test_bridge_without_a_line_refuses_before_opening(tools, monkeypatch):
    import rig_client
    monkeypatch.setattr(rig_client, "LineKeyer",
                        lambda *a, **kw: pytest.fail("unexpected line open"))
    with pytest.raises(ValueError, match="requires --line-ptt"):
        rig_client.Rig("fake-cat:4532", armed=True, log=lambda m: None)


@pytest.mark.posix_only("fakes the POSIX serial fd and modem-control ioctls")
@pytest.mark.parametrize("line", [None, "dtr"])
@pytest.mark.parametrize("name,entry", [
    ("generic", "flight"), ("ft891", "flight"), ("ftdx10", "flight"),
    ("ft891", "onair"), ("ftdx10", "onair"),
    ("ft891", "ota"), ("ftdx10", "ota"),
])
def test_flight_constructs_station_cat_and_keying_line(tmp_path, monkeypatch, line, name, entry):
    from hfmodem.core import rigs

    station = tmp_path / "station.toml"
    station.write_text(f'''schema = 1
[station]
control = "local"
regulatory = "unregulated"
because = "offline fixture"
[rig]
model = "{name}"
[rig.ptt]
backend = "rts"
port = "fixture-line"
''' + (f'line = "{line}"\n' if line else '') + f'''
[rig.profiles.{name}]
model = 3073
baud = 19200
cat_port = "fixture-cat"
ptt_port = "fixture-line"
settle = 0.035
tr_switch_s = 0.066
[audio]
tx_drive = 0.1
''')
    monkeypatch.setenv("HFMODEM_STATION", str(station))
    for key in ("HFMODEM_RIG", "CAT_PORT", "PTT_PORT"):
        monkeypatch.delenv(key, raising=False)
    args = onair.build_parser().parse_args([
        *(["--rig", name] if entry != "flight" else []),
        "--transmit", "--mycall", "W1TEST", "--dxcall", "W2TEST",
        "--serial", "fixture-cat", "--ptt-port", "fixture-line",
        "--dial", "7102000", "--outdir", str(tmp_path / "capture"),
    ])
    if entry == "flight":
        args = rigs.flight_defaults(args)
    assert hasattr(args, "_rig_profile") == (name == "generic")
    if name != "generic":
        args._rig_profile = {"model": -1, "baud": -1, "settle": 99}
    assert getattr(rigs.launcher_defaults(SimpleNamespace(rig=name)), "_ptt_line", "rts") == (line or "rts")
    monkeypatch.setattr(ota, "find_rigctl", lambda directory=None: "fixture-rigctl")
    monkeypatch.setattr(claim, "received", lambda **kw: SimpleNamespace(
        claim=None, failed=lambda: None))
    # Same fake-fd/ioctl state model as test_keying_coexist_hooks.line_exercise.
    # Replace the module's OS seam, never the process-wide os.open.
    calls = []
    state = 0
    termios = ptt.termios
    both = termios.TIOCM_RTS | termios.TIOCM_DTR
    bit = termios.TIOCM_DTR if line == "dtr" else termios.TIOCM_RTS

    def opened(device, flags):
        assert device == "fixture-line"
        assert flags == os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK | os.O_CLOEXEC
        calls.append(("open", None))
        return 41

    def ioctl(fd, op, data):
        nonlocal state
        assert fd == 41
        bits = struct.unpack("I", data)[0]
        action = {termios.TIOCMBIC: "clear", termios.TIOCMBIS: "set",
                  termios.TIOCMGET: "sense"}[op]
        calls.append((action, bits))
        if action == "clear":
            state &= ~bits
        elif action == "set":
            state |= bits
        return struct.pack("I", state)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected CAT process or device access")

    monkeypatch.setattr(ptt, "os", SimpleNamespace(
        name=os.name, open=opened, close=lambda fd: calls.append(("close", fd)),
        **{key: getattr(os, key) for key in
           ("O_RDWR", "O_NOCTTY", "O_NONBLOCK", "O_CLOEXEC")}))
    monkeypatch.setattr(ptt, "fcntl", SimpleNamespace(ioctl=ioctl))
    monkeypatch.setattr(ptt, "require_char_device",
                        lambda path: calls.append(("check", path)))
    monkeypatch.setattr(ptt.RtsPtt, "_configure",
                        lambda self, fd: calls.append(("configure", fd)))
    monkeypatch.setattr(ota.subprocess, "Popen", forbidden)
    monkeypatch.setattr(ota.subprocess, "run", forbidden)

    class Exercised(Exception):
        pass

    actual_budget = onair._budget
    budgets = []

    def budget(cycle, offset, settle, **kwargs):
        budgets.append((settle, kwargs))
        return actual_budget(cycle, offset, settle, **kwargs)

    monkeypatch.setattr(onair, "_budget", budget)
    actual_rig = ota.Rig
    cat = []

    def rig(model, serial, baud, **kwargs):
        cat.append((model, serial, baud))
        instance = actual_rig(model, serial, baud, **kwargs)
        monkeypatch.setattr(instance, "_once", lambda *a: SimpleNamespace(
            stdout="PKTUSB\n2400\n", returncode=0, stderr=""))
        try:
            instance.arm()
            assert state == 0
            assert instance.ptt(True)
            assert state == bit
            assert instance.key_failure() is None
            assert instance.ptt(False)
            assert state == 0
        finally:
            instance.stop()
        assert instance._keyer.released_low is True
        raise Exercised

    monkeypatch.setattr(ota, "Rig", rig)
    with pytest.raises(Exercised):
        if entry == "ota":
            monkeypatch.setattr(ota, "find_device", lambda *a, **kw: "fixture-audio")
            monkeypatch.setattr(ota.session, "build_session", lambda *a, **kw: np.zeros(8))
            monkeypatch.setattr(ota.session, "write_wav", lambda *a: None)
            args.dry_run, args.data, args.sl = False, False, 2
            monkeypatch.setattr(ota, "ptt_device", lambda *a: "fixture-line")
            ota._run(args, admission=SimpleNamespace(claim=None))
        else:
            onair.run(args)
    # Golden operation sequence from b0e70d966 for RTS; DTR changes only
    # the selected bit. Packed ioctl payloads are compared byte for byte.
    expected_calls = [
        ("check", "fixture-line"), ("open", None),
        ("clear", both), ("configure", 41), ("clear", both), ("sense", 0),
        ("set", bit), ("sense", 0), ("clear", bit), ("sense", 0),
        ("clear", bit), ("sense", 0), ("clear", both), ("sense", 0),
        ("close", 41),
    ]

    def packed(trace):
        return [(action, struct.pack("I", value) if action in
                 ("clear", "set", "sense") else value) for action, value in trace]

    assert packed(calls) == packed(expected_calls)
    assert [value for action, value in calls if action == "set"] == [bit]
    assert state == 0
    expected = (3073, 19200) if name == "generic" else (RIGS[name]["model"], RIGS[name]["baud"])
    assert cat == [(expected[0], "fixture-cat", expected[1])]
    if entry == "ota":
        assert budgets == []
    elif name == "generic":
        assert budgets == [(.035, {"tr_switch_s": .066})]
    else:
        assert budgets == [(RIGS[name]["settle"], {})]


def test_ota_generic_without_flight_defaults_uses_cat_profile(tmp_path, monkeypatch):
    args = SimpleNamespace(
        outdir=str(tmp_path), dry_run=False, rig="generic", max_key=1,
        dxcall="W2TEST", mycall="W1TEST", dial=7102000, band="40m", data=False, sl=2,
        audio_out=None, audio_in=None, serial="fixture-cat", baud=0)
    monkeypatch.setattr(ota, "find_device", lambda *a, **kw: None)
    monkeypatch.setattr(ota.session, "build_session", lambda *a, **kw: np.zeros(8))
    monkeypatch.setattr(ota.session, "write_wav", lambda *a: None)
    monkeypatch.setattr(ota, "ptt_device", lambda *a: "fixture-line")
    seen = []

    class Constructed(Exception):
        pass

    def construct(args, **kwargs):
        seen.append(args._cat_profile)
        raise Constructed

    from hfmodem.shrike import standalone_cat
    monkeypatch.setattr(standalone_cat, "CatRig", construct)
    with pytest.raises(Constructed):
        ota._run(args, admission=SimpleNamespace(claim=None))
    profile = RIGS["generic"]
    assert seen == [profile]


@pytest.mark.parametrize("name", ["ft891", "ftdx10", "generic"])
@pytest.mark.parametrize("line", [None, "rts", "dtr"])
def test_ptt_device_uses_station_port_only_for_generic_or_explicit_line(tmp_path, monkeypatch, name, line):
    path = tmp_path / "station.toml"
    path.write_text('[rig]\nmodel="ft891"\n[rig.ptt]\nport="fixture-ptt"\n' +
                    (f'line="{line}"\n' if line else ""))
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    checked = []
    monkeypatch.setattr(ota, "require_char_device", checked.append)
    monkeypatch.setattr(ota, "derive_ptt_port", lambda port: port + "-derived")
    expected = "fixture-ptt" if name == "generic" or line else "fixture-cat0-derived"
    assert ota.ptt_device(name, "fixture-cat0") == expected
    assert checked == [expected]


def test_ptt_device_without_station_port_keeps_derivation(tmp_path, monkeypatch):
    path = tmp_path / "station.toml"
    path.write_text('[rig.ptt]\nline="dtr"\n')
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    checked = []
    monkeypatch.setattr(ota, "require_char_device", checked.append)
    monkeypatch.setattr(ota, "derive_ptt_port", lambda port: port + "-derived")
    assert ota.ptt_device("ft891", "fixture-cat0") == "fixture-cat0-derived"
    assert checked == ["fixture-cat0-derived"]


@pytest.mark.parametrize("name", ["ft891", "ftdx10"])
def test_ota_measured_rigs_ignore_private_profile(tmp_path, monkeypatch, name):
    args = SimpleNamespace(
        outdir=str(tmp_path), dry_run=False, rig=name, max_key=1,
        dxcall="W2TEST", mycall="W1TEST", dial=7102000, band="40m", data=False, sl=2,
        audio_out=None, audio_in=None, serial="fixture-cat", baud=0,
        ptt_port="explicit-line", _rig_profile={"model": -1, "baud": -1})
    monkeypatch.setattr(ota, "find_device", lambda *a, **kw: None)
    monkeypatch.setattr(ota.session, "build_session", lambda *a, **kw: np.zeros(8))
    monkeypatch.setattr(ota.session, "write_wav", lambda *a: None)
    monkeypatch.setattr(ota, "ptt_device", lambda *a: "derived-line")
    class Constructed(Exception):
        pass
    def construct(model, serial, baud, **kwargs):
        assert (model, baud) == (RIGS[name]["model"], RIGS[name]["baud"])
        assert kwargs["ptt_port"] == "derived-line"
        raise Constructed
    monkeypatch.setattr(ota, "Rig", construct)
    with pytest.raises(Constructed):
        ota._run(args, admission=SimpleNamespace(claim=None))



@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("station_port", [False, True])
@pytest.mark.parametrize("line", [None, "rts", "dtr"])
def test_ota_main_port_precedence_keeps_derivation(tmp_path, monkeypatch, explicit, station_port, line):
    import sys
    path = tmp_path / "station.toml"
    path.write_text('schema=1\n[station]\ncontrol="local"\nregulatory="unregulated"\nbecause="offline fixture"\n[rig]\nmodel="ftdx10"\n[rig.ptt]\n' +
                    ('port="station-line"\n' if station_port else '') +
                    (f'line="{line}"\n' if line else ''))
    monkeypatch.setenv("HFMODEM_STATION", str(path))
    for key in ("HFMODEM_RIG", "CAT_PORT", "PTT_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(ota, "require_char_device", lambda *a: None)
    monkeypatch.setattr(ota, "derive_ptt_port", lambda port: "derived-line")
    seen = []
    monkeypatch.setattr(ota, "run", lambda args: ota._run(args, admission=SimpleNamespace(claim=None)))
    monkeypatch.setattr(ota, "find_device", lambda *a, **kw: None)
    monkeypatch.setattr(ota.session, "build_session", lambda *a, **kw: np.zeros(8))
    monkeypatch.setattr(ota.session, "write_wav", lambda *a: None)
    class Constructed(Exception):
        pass
    def construct(*args, **kwargs):
        seen.append(kwargs["ptt_port"])
        raise Constructed
    monkeypatch.setattr(ota, "Rig", construct)
    argv = ["ota", "--rig", "ftdx10", "--dxcall", "W2TEST", "--serial", "fixture-cat0",
            "--mycall", "W1TEST", "--dial", "7100000", "--outdir", str(tmp_path / "capture")]
    if explicit:
        argv += ["--ptt-port", "explicit-line"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(Constructed):
        ota.main()
    assert seen == ["explicit-line" if explicit and line else "station-line" if station_port and line else "derived-line"]


@pytest.mark.parametrize('mode', ['CW', 'CWR', 'AM', 'FM', 'PKTFM', 'USB', 'PKTUSB'])
@pytest.mark.parametrize('entry', ['read', 'arm'])
def test_line_carrier_pulse_warning_once_before_open(line_rig, monkeypatch, capsys, mode, entry):
    rig, line = line_rig
    reads = []
    def read(*args):
        reads.append(args)
        assert not line.opened
        return SimpleNamespace(stdout=f'{mode}\n2400\n', returncode=0, stderr='')
    monkeypatch.setattr(rig, '_once', read)
    if entry == 'read':
        assert rig.get_mode().mode == mode
        rig.get_mode()
    rig.arm()
    rig.arm()
    warning = f'Line PTT in {mode}: a port-open RTS/DTR pulse can key a carrier.'
    output = capsys.readouterr().out
    assert output.count(warning) == int(mode in ('CW', 'CWR', 'AM', 'FM', 'PKTFM'))
    assert len(reads) == (2 if entry == 'read' else 1)


def test_no_line_has_no_carrier_pulse_warning(monkeypatch, capsys):
    monkeypatch.setattr(ota, 'find_rigctl', lambda *a: 'fake-rigctl')
    rig = ota.Rig(1, 'fake-cat', 38400)
    monkeypatch.setattr(rig, '_once', lambda *a: SimpleNamespace(
        stdout='CW\n500\n', returncode=0, stderr=''))
    assert rig.get_mode().mode == 'CW'
    assert 'port-open' not in capsys.readouterr().out
