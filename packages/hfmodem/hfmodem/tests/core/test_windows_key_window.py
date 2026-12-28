# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every Windows key-up takes effect inside the native deadman's key window.

Emulated endpoints only: the far side of each effect is a recorder, and no
device is opened, enumerated or keyed. Off Windows the native gate is stood in
for by the same predicate run as one untraced step; on Windows the real gate
is also run, with a recorder where the driver call would be.
"""
import ast
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace as NS

import pytest
import serial
from serial.tools import list_ports

from hfmodem.core import cat, posix, ptt, rig, serialline, windeadman, winproc, x6100_pc
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.core.rigs import RIGS
from hfmodem.tests.core.windows_serial_fixture import Owner, armed_watchdog
from hfmodem.tests import evidence, hermetic

_ESCAPE = {3: ('rts', True), 4: ('rts', False), 5: ('dtr', True), 6: ('dtr', False)}
LINES = ['rts', 'dtr']
MARGIN = int(getattr(windeadman, '_KEY_MARGIN', .05) * windeadman._TICKS_PER_SECOND)
REFUSED = getattr(windeadman, '_REFUSED', -1)
CANCELS = {
    'cancel': lambda watchdog: watchdog.cancel(),
    'arm-zero': lambda watchdog: watchdog.arm(0),
    'reschedule-zero': lambda watchdog: watchdog.reschedule(0),
}
FAULTS = {
    **CANCELS,
    'stop': lambda watchdog: watchdog.stop(30),
    'expire': lambda watchdog: setattr(watchdog, '_clock', lambda: watchdog._timer_deadline + 1),
}


class Wire:
    """What each effect commanded, and the native protection in force as it did."""

    def __init__(self, name):
        self.name, self.edges, self.high, self.hook = name, [], set(), None
        self.watchdog, self.native, self.refuse_clear = None, 0, False

    def protect(self, seconds=60, *, native=True):
        watchdog = self.watchdog = posix._windows_deadman = armed_watchdog(seconds, native=native)

        def gate(handle, operation):
            # The native gate's predicate and driver entry, as the one step they are.
            self.native += 1
            try:
                permit = watchdog._permit.value
                if not permit or watchdog._clock() + MARGIN >= permit:
                    return REFUSED
                return self.escape(handle, operation)
            finally:
                self.native -= 1
        if native:
            watchdog._gate = gate
        return watchdog

    def escape(self, handle, operation):
        name, on = _ESCAPE[operation]
        if self.refuse_clear and not on:
            return 0
        self.effect(name, on)
        return 1

    def effect(self, name, on):
        hook = self.hook
        if hook is not None:
            hook('enter' if on else 'lower')
        watchdog = self.watchdog
        word = watchdog._word.value
        self.edges.append(NS(name=name, on=on, word=word,
                             live=word != 0 and word > watchdog._clock(),
                             armed=watchdog.armed, permit=watchdog._permit.value,
                             window=watchdog._key_submission is not None))
        (self.high.add if on else self.high.discard)(name)
        if hook is not None and on:
            hook('return')

    def ons(self):
        return [edge for edge in self.edges if edge.on]


@pytest.fixture
def wire(tmp_path, monkeypatch):
    from hfhost import rig as host
    # Failed emulated OFF owners must not enter the real interpreter's atexit.
    monkeypatch.setattr(host, '_keyed_rigs', set(), raising=False)
    wire = Wire(str(tmp_path / 'emulated-serial'))
    windows = NS(**dict(vars(os), name='nt'))
    for module in (cat, ptt, rig, serialline, x6100_pc):
        monkeypatch.setattr(module, 'os', windows, raising=False)
    monkeypatch.setattr(posix, '_windows_deadman', None)
    wire.protect()
    monkeypatch.setattr(ptt, 'require_char_device', lambda path: None)
    monkeypatch.setattr(winproc, 'record_port', lambda port: None)
    monkeypatch.setattr(windeadman, 'register_handle', lambda handle: object())
    monkeypatch.setattr(windeadman, 'unregister_handle', lambda token: None)
    monkeypatch.setattr(list_ports, 'comports',
                        lambda: [NS(device=wire.name, vid=0x0403, pid=0x6001)])

    class Port:
        _port_handle = 123
        opened = closed = 0
        def __init__(self, **kwargs):
            pass
        def open(self):
            Port.opened += 1
            if wire.hook is not None:
                wire.hook('open')
        def close(self):
            Port.closed += 1
    wire.Port = Port
    monkeypatch.setattr(serial, 'Serial', Port)
    monkeypatch.setattr(serialline, 'read_outputs', lambda *args: (
        (serialline.SERIAL_RTS_STATE if 'rts' in wire.high else 0)
        | (serialline.SERIAL_DTR_STATE if 'dtr' in wire.high else 0)))
    library = getattr(ctypes, 'WinDLL', None)

    class Kernel:
        """The real serialline.drive, with only its clearing ioctl emulated."""
        def __init__(self, name, **kwargs):
            self._library = library(name, **kwargs) if library is not None else None
        def __getattr__(self, name):
            return getattr(self._library, name)
        @staticmethod
        def EscapeCommFunction(handle, operation):
            assert not _ESCAPE[operation][1], 'a line was raised around the native gate'
            return wire.escape(handle.value, operation)
    monkeypatch.setattr(ctypes, 'WinDLL', Kernel, raising=False)
    monkeypatch.setattr(ctypes, 'WinError', lambda code=None: OSError('driver refused'),
                        raising=False)
    monkeypatch.setattr(ctypes, 'get_last_error', lambda: 5, raising=False)
    return wire


class LinePath:
    refusal = ptt.PttError

    def __init__(self, wire, line):
        self.name = line
        self.held = ptt.RtsPtt(wire.name, line=line)
        self.held.open()
        wire.edges.clear()

    def on(self):
        self.held.assert_(True)

    def effect(self, on):
        serialline.drive(self.held._serial, self.name, on)

    def close(self):
        self.held.release()


def key_under_signal(wire, name, fault, at):
    """One key-up with SIGTERM delivered on the keying thread at traced opcode `at`."""
    watchdog = wire.protect()
    keying = LinePath(wire, name)
    seen = NS(opcodes=0, signal=None, raised=None)

    def handler(signum, frame):
        window = watchdog._key_submission
        seen.signal = NS(window=window is not None and 'verdict' not in window,
                         keyed=bool(wire.ons()))
        FAULTS[fault](watchdog)

    def trace(frame, event, arg):
        if wire.native:
            return None      # inside the gate: no Python runs there
        frame.f_trace_opcodes = True
        if event == 'opcode':
            if seen.opcodes == at:
                signal.raise_signal(signal.SIGTERM)
            seen.opcodes += 1
        return trace

    prior_signal, prior_trace = signal.signal(signal.SIGTERM, handler), sys.gettrace()
    try:
        sys.settrace(trace)
        try:
            keying.on()
        except keying.refusal as exc:
            seen.raised = exc
    finally:
        sys.settrace(prior_trace)
        signal.signal(signal.SIGTERM, prior_signal)
    return keying, seen


@pytest.mark.parametrize('fault', FAULTS)
@pytest.mark.parametrize('name', LINES)
def test_signal_at_every_opcode_of_a_key_up(wire, name, fault):
    opcodes = key_under_signal(wire, name, fault, None)[1].opcodes
    assert opcodes
    inside = 0
    for at in range(opcodes):
        keying, seen = key_under_signal(wire, name, fault, at)
        watchdog, ons, where = wire.watchdog, wire.ons(), (name, fault, at)
        assert seen.signal is not None, where
        # No fault, expiry included, lets a line rise without live, unstopped
        # protection and the window's permit.
        assert all(edge.live and edge.armed and edge.permit and edge.window for edge in ons), where
        if seen.signal.keyed and (not seen.signal.window or fault == 'expire'):
            # The window had sealed over a protected key and what follows is the
            # handler's, or the gate admitted the key and its deadline then ran
            # out: that is the deadman's to end, if the window's last check does not.
            assert len(ons) == 1 and (seen.raised is None or name not in wire.high), where
        elif seen.raised is None:
            # The owner's deadline went before the key had joined it: the key armed its own.
            assert fault in CANCELS and not seen.signal.window, where
            assert len(ons) == 1 and watchdog.armed and watchdog.lent, where
        else:
            assert seen.raised is not None and 'deadman' in str(seen.raised), where
            assert len(ons) <= 1 and name not in wire.high, where
            # Whatever lowered a refused key did so with the deadline still published.
            assert all(edge.word != 0 for edge in wire.edges[:2]), where
            if seen.signal.window:
                inside += 1
                if fault in CANCELS:
                    # The deferred cancellation kept its backstop through OFF;
                    # an ordinary one afterwards still clears it.
                    assert watchdog._word.value != 0, where
                    watchdog.cancel()
                    assert watchdog._word.value == 0, where
            else:
                assert not ons, where
        assert watchdog._permit.value == 0 and watchdog._key_submission is None, where
        keying.close()
    assert inside, 'no signal landed inside the key window'


@pytest.mark.parametrize('name', LINES)
def test_effect_refuses_outside_a_key_window(wire, name):
    keying = LinePath(wire, name)
    assert wire.watchdog.armed
    with pytest.raises(OSError, match='key window'):
        keying.effect(True)
    assert wire.edges == []
    posix.submit_native_key(keying.effect, True)
    keying.effect(False)
    assert [(edge.on, edge.window, edge.live) for edge in wire.edges] == [
        (True, True, True), (False, False, True)]


@pytest.mark.parametrize('revoke', [None, 'outside', 'stop', 'cancel', 'rearm', 'margin', 'expired'])
def test_gate_itself_admits_only_a_live_permit(wire, revoke):
    """Straight at the gate, past every Python check a caller could skip."""
    watchdog = wire.watchdog
    results = []

    def held():
        if revoke == 'stop':
            watchdog.stop(30)
        elif revoke == 'cancel':
            watchdog.cancel()
        elif revoke == 'rearm':
            watchdog.arm(30)
        elif revoke == 'margin':
            watchdog._clock = lambda: watchdog._timer_deadline - MARGIN
        elif revoke == 'expired':
            watchdog._clock = lambda: watchdog._timer_deadline
        results.append(watchdog._gate(123, 3))
    if revoke == 'outside':
        held()
    else:
        try:
            watchdog.submit_key(held)
        except OSError:
            assert revoke is not None
    assert results == [1 if revoke is None else REFUSED]
    assert bool(wire.edges) is (revoke is None)
    assert watchdog._permit.value == 0


@pytest.mark.parametrize('name', LINES)
def test_effect_refuses_inside_another_threads_key_window(wire, name):
    keying, refused = LinePath(wire, name), []

    def intrude():
        try:
            keying.effect(True)
        except OSError as exc:
            refused.append(str(exc))

    def held():
        intruder = threading.Thread(target=intrude)
        intruder.start()
        intruder.join(5)
        assert not intruder.is_alive()
    wire.watchdog.submit_key(held)
    assert len(refused) == 1 and 'key window' in refused[0]
    assert wire.edges == []


@pytest.mark.parametrize('change', ['cancel', 'arm', 'stop'])
@pytest.mark.parametrize('name', LINES)
def test_key_up_serializes_deadline_changes(wire, name, change):
    keying = LinePath(wire, name)
    watchdog = wire.watchdog
    entered, finished = threading.Event(), threading.Event()

    def mutate():
        entered.set()
        getattr(watchdog, change)(*(() if change == 'cancel' else (30,)))
        finished.set()
    worker = threading.Thread(target=mutate)

    def hook(stage):
        if stage == 'enter':
            worker.start()
            assert entered.wait(5)
            assert not finished.wait(.05), 'deadline changed inside the key-up'
    wire.hook = hook
    try:
        keying.on()
    finally:
        if worker.ident is not None:
            worker.join(5)
    assert finished.is_set()
    assert [(edge.on, edge.window, edge.live) for edge in wire.edges] == [(True, True, True)]


@pytest.mark.parametrize('inner', LINES)
@pytest.mark.parametrize('outer', LINES)
def test_key_up_from_inside_a_key_window_is_refused(wire, outer, inner):
    first = LinePath(wire, outer)
    second = LinePath(wire, inner) if inner != outer else first

    def hook(stage):
        if stage == 'enter':
            wire.hook = None
            with pytest.raises(ptt.PttError, match='reentered'):
                second.on()
    wire.hook = hook
    first.on()
    assert wire.hook is None
    assert [(edge.name, edge.on) for edge in wire.edges] == [(outer, True)]


@pytest.mark.parametrize('name', LINES)
def test_interrupted_key_up_is_lowered_under_protection(wire, name):
    keying = LinePath(wire, name)

    def hook(stage):
        if stage == 'return':
            raise KeyboardInterrupt
    wire.hook = hook
    with pytest.raises(KeyboardInterrupt):
        keying.on()
    assert [(edge.on, edge.live, edge.window) for edge in wire.edges] == [
        (True, True, True), (False, True, True)]
    assert wire.watchdog.armed


@pytest.mark.parametrize('off', ['accepted', 'refused'])
@pytest.mark.parametrize('cancel', CANCELS)
@pytest.mark.parametrize('name', LINES)
def test_cancellation_while_a_refused_key_is_lowered_keeps_the_deadline(wire, name, cancel, off):
    """A refused key is lowered inside the window, so nothing zeroes protection
    before OFF, and an OFF the driver refuses is still bounded by the deadline."""
    keying, watchdog = LinePath(wire, name), wire.watchdog
    deadline = watchdog._word.value
    lowering = []

    def hook(stage):
        if stage == 'return':
            watchdog.stop(30)                 # the window can no longer seal
            wire.refuse_clear = off == 'refused'
            if wire.refuse_clear:
                CANCELS[cancel](watchdog)     # no OFF edge will come to carry it
                lowering.append(watchdog._word.value)
        elif stage == 'lower':
            CANCELS[cancel](watchdog)
            lowering.append(watchdog._word.value)
    wire.hook = hook
    with pytest.raises(ptt.PttError, match='deadman'):
        keying.on()
    wire.hook, wire.refuse_clear = None, False
    # The stop's earlier deadline is the published one; the unwind deadline survives under it.
    assert lowering == [watchdog._stop_deadline] and 0 < watchdog._stop_deadline < deadline
    assert watchdog._word.value == watchdog._stop_deadline and watchdog._timer_deadline == deadline
    assert (name in wire.high) is (off == 'refused')
    keying.close()
    assert name not in wire.high


@pytest.mark.parametrize('fault', FAULTS)
@pytest.mark.parametrize('line', LINES)
def test_line_keyer_reports_a_refused_window_as_not_keyed(wire, line, fault):
    wire.protect(0)
    alarms = []
    keyer = ptt.LineKeyer(wire.name, lambda text: None, alarms.append, line=line)
    keyer.arm()
    wire.edges.clear()

    def hook(stage):
        if stage == 'return':
            FAULTS[fault](wire.watchdog)
    wire.hook = hook
    try:
        assert keyer.key(True) is False
        assert any('PTT ON NOT CONFIRMED' in alarm for alarm in alarms)
        assert [edge.on for edge in wire.edges][:2] == [True, False] and line not in wire.high
        assert keyer.last_drive.verdict == 'confirmed' and keyer.last_drive.state is False
        assert not keyer.must_retire
    finally:
        keyer.hand_back()
    assert keyer.released_low is True


# -- CAT: the helper keys, and only while this process has a live key window ---

def cat_line(wire):
    posted = []
    driver = NS(endpoint='emulated-cat', failure=None, on_code=1, _state=None, key_limit_s=lambda: 60,
                _post=lambda message: posted.append(message) or True, warning=lambda text: None)
    return x6100_pc.CatKeyingLine(driver), posted


def test_cat_key_up_needs_a_key_window_on_windows(wire):
    line, posted = cat_line(wire)
    with pytest.raises(OSError, match='key window not open'):
        line.submit(True, 1)
    assert posted == [] and line.receipts == {}
    line.assert_(True)
    line.assert_(False)
    assert [(message['op'], message['on']) for message in posted] == [('key', True), ('key', False)]


def test_a_cancelled_deadline_posts_no_cat_key_up(wire):
    line, posted = cat_line(wire)
    wire.watchdog.cancel()
    with pytest.raises(OSError, match='not armed'):
        wire.watchdog.submit_key(line.submit, True, 1)
    with pytest.raises(ptt.PttError, match='not armed'):
        line.assert_(True)
    assert posted == []


def test_rig_keys_cat_inside_a_window_on_windows(wire, monkeypatch):
    wire.protect(0)
    driver = Owner([])
    line = driver._line = x6100_pc.CatKeyingLine(driver)
    line.port = None
    posted = []
    monkeypatch.setattr(driver, '_post', lambda message: posted.append(message) or True)
    owner = rig.Rig(model='generic', cat=driver, ptt=driver.keying_line(),
                    profile=Unregulated(because='emulated key window'),
                    control=Control.LOCAL, transmit=True, configured_dial_hz=7100000)
    owner._armed = True
    monkeypatch.setattr(owner, '_arm_cat_watchdog', lambda token: None)
    try:
        owner.key(centred(7100000, 500), why='fixture', duration_s=.01)
        assert wire.watchdog.lent
    finally:
        owner.unkey()
    assert not owner.keyed
    assert [message['on'] for message in posted] == [True, False]


@pytest.mark.parametrize('lines', [dict(rts=True, dtr=False), dict(rts=False, dtr=True)])
def test_windows_port_never_opens_with_a_line_high(wire, lines):
    with pytest.raises(OSError, match='opens with RTS and DTR low'):
        serialline.open_port(wire.Port, wire.name, baudrate=9600, write_timeout=.25, **lines)
    assert wire.Port.opened == 0


@pytest.mark.parametrize('native', [True, False])
@pytest.mark.parametrize('outcome', ['opens', 'fails'])
def test_windows_port_open_is_bounded_by_a_deadline(wire, outcome, native):
    watchdog = wire.protect(0, native=native)
    during = []

    def hook(stage):
        during.append((watchdog._word.value, watchdog.left()))
        if outcome == 'fails':
            raise OSError('emulated open failure')
    wire.hook = hook
    try:
        port = serialline.open_port(wire.Port, wire.name, baudrate=9600, rts=False, dtr=False,
                                    write_timeout=.25)
    except OSError:
        assert outcome == 'fails'
    else:
        assert (port.rts, port.dtr) == (False, False)
    assert len(during) == 1 and during[0][0] != 0 and 0 < during[0][1] <= serialline.OPEN_GUARD_S
    assert (watchdog._word.value == 0) is (outcome == 'opens')


def test_port_open_guard_leaves_an_owners_deadline_alone(wire):
    watchdog = wire.watchdog
    deadline = watchdog._word.value
    serialline.open_port(wire.Port, wire.name, baudrate=9600, rts=False, dtr=False, write_timeout=.25)
    assert watchdog._word.value == deadline != 0


@pytest.fixture
def cat_port(wire, monkeypatch):
    """A Yaesu CAT transport over scripted bytes: `answer` is what `TX;` reads."""
    script = NS(answer=b'TX0;', writes=[], pending=b'', levels=[])

    def write(ser, raw, deadline):
        script.writes.append(raw)
        script.levels.append(frozenset(wire.high))
        if raw == b'TX;':
            script.pending += script.answer

    def read(ser, wait):
        chunk, script.pending = script.pending, b''
        if not chunk:
            time.sleep(min(wait, .005))
        return chunk
    monkeypatch.setattr(serialline, 'write', write)
    monkeypatch.setattr(serialline, 'read', read)

    def driver(**lines):
        return cat.YaesuCat(wire.name, {**RIGS['ft891'], **lines}, serial_factory=wire.Port)
    made = []
    def make(**lines):
        made.append(driver(**lines))
        return made[-1]
    yield make, script
    for transport in made:
        try:
            transport.close()
        except rig.RigError:
            pass


@pytest.mark.parametrize('armed', [True, False])
@pytest.mark.parametrize('line', LINES)
def test_cat_line_is_held_high_only_after_the_radio_reports_receive(wire, cat_port, line, armed):
    make, script = cat_port
    watchdog = wire.protect(60 if armed else 0)
    held = watchdog._word.value
    transport = make(**{'cat_' + line: True})
    transport.open()
    ons = wire.ons()
    assert [(edge.name, edge.live, edge.armed, edge.window) for edge in ons] == [
        (line, True, True, True)]
    assert all(edge.permit for edge in ons)
    assert wire.high == {line}
    assert script.writes[0] == b'TX;' and script.levels[0] == {line}
    # A deadline borrowed for the proof is returned; an owner's is left alone.
    assert watchdog._word.value == held


@pytest.mark.parametrize('answer', [b'TX1;', b'TX2;', b'?;', b''])
@pytest.mark.parametrize('line', LINES)
@pytest.mark.parametrize('armed', [True, False])
def test_cat_line_that_does_not_prove_receive_is_lowered(wire, cat_port, line, answer, armed):
    make, script = cat_port
    script.answer = answer
    watchdog = wire.protect(60 if armed else 0)
    held = watchdog._word.value
    transport = make(**{'cat_' + line: True})
    with pytest.raises(rig.RigError, match='CAT'):
        transport.open()
    transport._thread.join(5)      # a silent radio: the opener's wait ends with the worker's
    assert [(edge.name, edge.on, edge.live, edge.window) for edge in wire.edges] == [
        (line, True, True, True), (line, False, True, True)]
    assert wire.high == set()
    assert watchdog._word.value == held


@pytest.mark.parametrize('line', LINES)
@pytest.mark.parametrize('backstop_only', [False, True])
def test_cat_line_stays_low_without_native_protection(wire, cat_port, line, backstop_only, monkeypatch):
    make, script = cat_port
    warnings = []
    monkeypatch.setattr(cat.logging.getLogger(cat.__name__), 'warning',
                        lambda message, *args: warnings.append(message % args))
    watchdog = wire.protect(0, native=backstop_only)
    watchdog._gate = None
    transport = make(**{'cat_' + line: True})
    transport.open()
    assert wire.edges == [] and wire.high == set()
    assert script.writes == [b'AI0;']
    assert (transport._serial.rts, transport._serial.dtr) == (False, False)
    script.answer = b'TX0;'
    assert transport.ptt_state() is False
    with pytest.raises(OSError, match='native.*(unavailable|refused)'):
        with posix.open_guard(1):
            posix.submit_native_key(serialline.drive, transport._serial, line, True)
    assert wire.edges == [] and wire.high == set()
    assert len(warnings) == 1
    warning = warnings[0]
    assert 'native' in warning and 'gate' in warning
    assert 'architecture' in warning and 'dynamic-code policy' in warning
    assert line.upper() in warning and 'LOW' in warning
    assert 'receive' in warning and 'CAT queries' in warning and 'keying' in warning


def test_cat_port_with_low_lines_opens_without_a_key_window(wire, cat_port):
    make, script = cat_port
    wire.protect(0, native=False)
    make(cat_rts=False, cat_dtr=False).open()
    assert wire.edges == [] and script.writes[0] == b'AI0;'


# -- the real gate, on Windows: a recorder stands where the driver call would --

NATIVE = pytest.mark.skipif(os.name != 'nt', reason='executes the native key gate')


@contextmanager
def recording_gate():
    calls = []

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    def recorder(handle, operation):
        calls.append((handle, operation, windeadman._clock()))
        return 1
    permit, native = windeadman._key_gate(
        ctypes.WinDLL('kernel32', use_last_error=True),
        target=ctypes.cast(recorder, ctypes.c_void_p).value)
    yield NS(permit=permit, call=native, calls=calls, recorder=recorder)
    permit.value = 0


@NATIVE
def test_native_gate_refuses_a_closed_late_or_expired_permit():
    with recording_gate() as gate:
        second = windeadman._TICKS_PER_SECOND
        for permit in (0, 1, windeadman._clock() - second, windeadman._clock(),
                       windeadman._clock() + MARGIN // 2):
            gate.permit.value = permit
            for _ in range(1000):
                assert gate.call(123, 3) == REFUSED
        assert gate.calls == []
        gate.permit.value = windeadman._clock() + 10 * second
        assert gate.call(123, 5) == 1
        assert [(handle, operation) for handle, operation, at in gate.calls] == [(123, 5)]


@NATIVE
def test_native_gate_stops_admitting_before_its_permit_expires():
    with recording_gate() as gate:
        deadline = gate.permit.value = windeadman._clock() + MARGIN + windeadman._TICKS_PER_SECOND // 5
        while gate.call(123, 3) == 1:
            pass
        refused_at = windeadman._clock()
        assert gate.calls
        # Every admitted call reached the recorder with the permit still unexpired,
        # and refusal began a margin ahead of it (less one stale clock tick).
        assert all(at < deadline for handle, operation, at in gate.calls)
        assert refused_at < deadline
        assert gate.call(123, 3) == REFUSED


@NATIVE
def test_native_window_publishes_and_revokes_the_real_permit():
    with recording_gate() as gate:
        watchdog = armed_watchdog(0)
        watchdog._clock = windeadman._clock
        watchdog._permit, watchdog._gate = gate.permit, gate.call
        watchdog.arm(60)
        assert gate.call(123, 3) == REFUSED      # armed, but no window
        with pytest.raises(OSError, match='key window'):
            watchdog.key_line(123, 3)

        def held():
            assert watchdog.key_line(123, 3) == 1
            watchdog.stop(30)
            assert gate.call(123, 5) == REFUSED
        with pytest.raises(OSError, match='cancelled during key submission'):
            watchdog.submit_key(held)
        assert [(handle, operation) for handle, operation, at in gate.calls] == [(123, 3)]
        assert gate.permit.value == 0


@NATIVE
def test_process_deadman_gates_the_real_line_ioctl():
    watchdog = posix._windows_deadman
    assert watchdog.native and watchdog._gate is not None
    assert watchdog._permit is watchdog._backstop.permit and watchdog._permit.value == 0
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    expected = installed_gate_code(
        watchdog, ctypes.cast(kernel32.EscapeCommFunction, ctypes.c_void_p).value)
    installed = ctypes.cast(watchdog._gate, ctypes.c_void_p).value
    assert ctypes.string_at(installed, len(expected)) == expected
    # No permit: refused in the gate, before the driver call, on no device at all.
    assert watchdog._gate(None, 3) == REFUSED
    with pytest.raises(OSError, match='key window'):
        watchdog.key_line(None, 3)


def installed_gate_code(watchdog, target):
    # Prior-product red replay must reach the effect assertion, rather than
    # fail because the old thunk builder lacks the committed-word argument.
    kwargs = {}
    if 'committed' in windeadman._gate_thunk.__code__.co_varnames:
        kwargs['committed'] = ctypes.addressof(watchdog._backstop.committed)
    if hasattr(watchdog._backstop, 'inflight'):
        kwargs['inflight'] = ctypes.addressof(watchdog._backstop.inflight)
    return windeadman._gate_thunk(ctypes.addressof(watchdog._permit), target, **kwargs)


def test_gate_code_is_the_reviewed_sequence():
    # Calls (not a tail jump), with a locked count spanning admission and undo.
    code = windeadman._gate_thunk(0x1122334455667788, 0x0102030405060708)
    assert bytes.fromhex('f0 ff 06') in code
    assert bytes.fromhex('f0 ff 0e') in code
    assert code.count(bytes.fromhex('ff d7')) == 2
    assert code.index(bytes.fromhex('f0 ff 06')) < code.index(bytes.fromhex('ff d7'))
    assert code.index(bytes.fromhex('f0 ff 0e')) > code.rindex(bytes.fromhex('ff d7'))


# -- the inventory: a new key-up path has to be put here, behind the gate ------

ROOT = Path(__file__).resolve().parents[5]
CORE = 'packages/hfmodem/hfmodem/core/'
SERIALLINE, PTT, POSIX = CORE + 'serialline.py', CORE + 'ptt.py', CORE + 'posix.py'
X6100_PC, CAT, RIG = CORE + 'x6100_pc.py', CORE + 'cat.py', CORE + 'rig.py'
DEADMAN, HOST_RIG = CORE + 'windeadman.py', 'packages/hfhost/hfhost/rig.py'
LAUNCH, BENCH = 'tools/consolelib/launch.py', 'tools/g90_bench.py'


def optional_site(name, scope):
    # Private bench/probe tools are deliberately absent from public exports.
    return {(name, scope)} if evidence.private_source_tree(ROOT) or (ROOT / name).is_file() else set()


def product():
    """Inventory our tracked sources, never installed dependencies or artifacts."""
    if not (ROOT / '.git').exists() and not evidence.private_source_tree(ROOT):
        pytest.skip(f'source inventory requires the git index at {ROOT / ".git"}')
    excluded = {'venv', 'env', 'site-packages', 'build', 'dist', '__pycache__'}
    tracked = inventory_git('ls-files', '-z', '--', 'packages/', 'tools/')
    for name in sorted(os.fsdecode(name) for name in tracked.split(b'\0') if name):
        relative = Path(name)
        if (relative.suffix != '.py' or 'tests' in relative.parts
                or relative.name.startswith('test_')
                or any(part in excluded or part.startswith('.')
                       or part.endswith(('.egg-info', '.dist-info'))
                       for part in relative.parts[:-1])):
            continue
        source = ROOT / relative
        # A tracked symlink must not pull an environment outside the tree in.
        if source.is_symlink() or any(parent.is_symlink() for parent in source.parents
                                      if parent != ROOT and ROOT in parent.parents):
            continue
        yield name, ast.parse(source.read_text(encoding='utf-8'), filename=name)


def inventory_git(*args):
    command = [shutil.which('git'), '-C', str(ROOT), *args]
    if hermetic.guard is not None:
        hermetic.guard.admit(command, os.environ, exact=True)
    return subprocess.check_output(command)


def test_inventory_only_scans_tracked_repository_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    inventory_git('init', '-q')
    for name in ('packages/example/own.py', 'tools/own.py'):
        source = tmp_path / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('value = 1\n', encoding='utf-8')
    # Real pyserial in both the top-level environment and a nested environment
    # catches dependency traversal, including its Windows key-up primitives.
    for top in ('.venv', 'packages/example/.venv'):
        shutil.copytree(Path(serial.__file__).parent,
                        tmp_path / top / 'lib/site-packages/serial')
    for directory in ('venv', 'env', 'site-packages', 'build', 'dist',
                      '__pycache__', '.pytest_cache', '.cache', '.mypy_cache',
                      '.ruff_cache', 'example.egg-info'):
        source = tmp_path / 'tools' / directory / 'dependency.py'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('value = 2\n', encoding='utf-8')
    inventory_git('add', '-f', '--', '.')
    (tmp_path / 'tools/untracked.py').write_text('value = 2\n', encoding='utf-8')
    assert {name for name, tree in product()} == {
        'packages/example/own.py', 'tools/own.py'}


@pytest.mark.parametrize('private', [False, True])
def test_inventory_missing_index_skips_only_public_drops(tmp_path, monkeypatch, private):
    monkeypatch.setattr(sys.modules[__name__], 'ROOT', tmp_path)
    if private:
        (tmp_path / 'publish').mkdir()
        (tmp_path / 'publish/manifest.toml').touch()

    def missing_index(*args):
        raise subprocess.CalledProcessError(128, ['git', *args])

    monkeypatch.setattr(sys.modules[__name__], 'inventory_git', missing_index)
    if private:
        with pytest.raises(subprocess.CalledProcessError):
            list(product())
    else:
        with pytest.raises(pytest.skip.Exception) as caught:
            list(product())
        assert str(tmp_path / '.git') in str(caught.value)


def scoped(tree):
    """Every node with the dotted class/function scope that holds it."""
    def walk(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = f'{scope}.{node.name}' if scope else node.name
        yield node, scope
        for child in ast.iter_child_nodes(node):
            yield from walk(child, scope)
    yield from walk(tree, '')


def sites(match, trees=None):
    return {(name, scope) for name, tree in (trees or product())
            for node, scope in scoped(tree) if match(node)}


def function(name, qualified):
    tree = ast.parse((ROOT / name).read_text(encoding='utf-8'))
    return next(node for node, scope in scoped(tree)
                if isinstance(node, ast.FunctionDef) and scope == qualified)


def attribute(*names):
    return lambda node: isinstance(node, ast.Attribute) and node.attr in names


def test_line_raising_ioctl_is_reached_only_through_the_gate():
    def names_ioctl(node):
        return (isinstance(node, ast.Attribute) and node.attr == 'EscapeCommFunction'
                or isinstance(node, ast.Constant) and node.value == 'EscapeCommFunction')
    assert sites(names_ioctl) == {(SERIALLINE, 'drive'), (DEADMAN, ''), (DEADMAN, '_key_gate'), (DEADMAN, '_native_backstop')}
    # Python's own calls only ever clear: drive's, and the deadman's dying clear.
    direct = [node for node in ast.walk(function(SERIALLINE, 'drive'))
              if isinstance(node, ast.Call) and names_ioctl(node.func)]
    assert [ast.unparse(call.args[1]) for call in direct] == ['_ESCAPE[line, False]']
    uses = sites(lambda node: isinstance(node, ast.Name) and node.id == '_escape'
                 and isinstance(node.ctx, ast.Load))
    assert {scope for name, scope in uses if scope} == {'drop_lines'}
    clears = [node.iter for node in ast.walk(function(DEADMAN, 'drop_lines'))
              if isinstance(node, ast.For) and getattr(node.target, 'id', None) == 'operation']
    assert [[element.value for element in clear.elts] for clear in clears] == [[4, 6]]
    # One way to the gate, and one caller of that.
    assert sites(lambda node: isinstance(node, ast.Name) and node.id == '_key_gate') == {
        (DEADMAN, '_native_backstop'), (DEADMAN, '_RigctldOff.__init__')}
    loads = lambda name: sites(lambda node: attribute(name)(node) and isinstance(node.ctx, ast.Load))
    assert loads('_gate') == {(DEADMAN, 'Watchdog.key_line'), (CAT, 'SerialTransport._run')}
    # CAT only probes availability; it cannot call the gate directly.
    gate_reads = [node for node in ast.walk(function(CAT, 'SerialTransport._run'))
                  if isinstance(node, ast.Compare) and attribute('_gate')(node.left)]
    assert [ast.unparse(node) for node in gate_reads] == ['posix._windows_deadman._gate is None']
    assert loads('key_line') == {(POSIX, 'key_line'), (SERIALLINE, 'drive')}
    assert loads('key_socket') == {(POSIX, 'key_socket'), (HOST_RIG, 'Rig.ptt')}
    assert loads('_send_gate') == set()
    # Only the window publishes a permit; every other store revokes it.
    stores = {}
    for node, scope in scoped(ast.parse((ROOT / DEADMAN).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'self._permit.value':
            stores.setdefault(scope, []).append(ast.unparse(node.value))
    assert stores == {'Watchdog.arm': ['0'], 'Watchdog.stop': ['0'],
                      'Watchdog.submit_key': ['self._timer_deadline', '0', '0']}
    assert sites(attribute('_permit')) == {
        (DEADMAN, 'Watchdog.' + name) for name in ('__init__', 'arm', 'stop', 'submit_key')} | {(DEADMAN, '_RigctldOff.__init__')}


def test_no_other_code_raises_a_serial_line():
    assert sites(lambda node: attribute('rts', 'dtr')(node) and isinstance(node.ctx, ast.Store)
                 or attribute('setRTS', 'setDTR', 'TIOCMBIS')(node)) == {
        (SERIALLINE, '_open_port'), (PTT, 'RtsPtt._set'),
        *optional_site(BENCH, 'Civ.line')}

    def is_drive(node):
        return attribute('drive')(node) and getattr(node.value, 'id', None) == 'serialline'
    assert not sites(lambda node: isinstance(node, ast.ImportFrom)
                     and (node.module or '').endswith('serialline')
                     and any(alias.name in ('drive', 'key_line', '*') for alias in node.names))
    raised = set()
    for name, tree in product():
        calls = {id(node.func): node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and is_drive(node.func)}
        for node, scope in scoped(tree):
            if is_drive(node):
                level = ast.unparse(calls[id(node)].args[2]) if id(node) in calls else 'passed'
                if level != 'False':
                    raised.add((name, scope, level))
    # Each of these runs only as the effect of a key window, with its undo.
    assert raised == {(PTT, 'RtsPtt.assert_', 'passed'),
                      (CAT, 'SerialTransport._raise_lines.raise_and_prove', 'True')}
    assert sites(attribute('submit_native_key')) == {
        (PTT, 'RtsPtt.assert_'), (CAT, 'SerialTransport._raise_lines'), (RIG, 'Rig._key_cat'),
        (X6100_PC, 'CatKeyingLine.assert_'),
        (HOST_RIG, 'Rig.ptt')}
    for name, scope, effect in ((PTT, 'RtsPtt.assert_', 'serialline.drive'),
                                (CAT, 'SerialTransport._raise_lines', 'raise_and_prove')):
        window = [node for node in ast.walk(function(name, scope))
                  if isinstance(node, ast.Call) and attribute('submit_native_key')(node.func)]
        assert len(window) == 1 and ast.unparse(window[0].args[0]) == effect
        assert [keyword.arg for keyword in window[0].keywords] == ['undo']


def test_no_other_code_opens_a_serial_port():
    """pyserial's own constructor opens with RTS and DTR high; only open_port,
    which refuses a high line on Windows, may be handed it."""
    trees = list(product())
    imports = {}
    for name, tree in trees:
        for node, scope in scoped(tree):
            modules = ([alias.name for alias in node.names] if isinstance(node, ast.Import)
                       else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            for module in modules:
                if module.split('.')[0] == 'serial':
                    imported = (tuple(alias.name for alias in node.names)
                                if isinstance(node, ast.ImportFrom) else ())
                    imports.setdefault((name, scope), set()).add((module, imported))
    factories = {(PTT, 'RtsPtt._open_windows'), (CAT, 'SerialTransport._run'),
                 (X6100_PC, 'recover'), (LAUNCH, 'Launcher.cat_free')}
    assert imports == {
        **{site: {('serial', ())} for site in factories | {(PTT, 'RtsPtt.assert_')}},
        (SERIALLINE, 'require_role'): {('serial.tools', ('list_ports',))},
        ('packages/hfmodem/hfmodem/core/usb.py', 'port'): {('serial.tools', ('list_ports',))},
        (SERIALLINE, 'read_outputs'): {('serial.win32', ('OVERLAPPED',))},
        (SERIALLINE, '_set_timeout'): {('serial.win32', ('COMMTIMEOUTS', 'SetCommTimeouts'))},
        ('tools/consolelib/onboarding.py', 'serial_choices'): {('serial.tools', ('list_ports',))},
        ('tools/consolelib/onboarding.py', 'beside'): {('serial.tools', ('list_ports',))},
    }
    assert not sites(lambda node: isinstance(node, ast.Call)
                     and getattr(node.func, 'id', getattr(node.func, 'attr', None))
                     in ('import_module', '__import__') and node.args
                     and str(getattr(node.args[0], 'value', '')).split('.')[0] == 'serial', trees)
    used = {}
    for name, tree in trees:
        if any(site[0] == name for site in imports):
            constructed = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
            for node, scope in scoped(tree):
                if isinstance(node, ast.Attribute) and getattr(node.value, 'id', None) == 'serial':
                    assert id(node) not in constructed, (name, scope, node.attr)
                    used.setdefault(node.attr, set()).add((name, scope))
    assert used == {'Serial': factories,
                    'SerialException': {(PTT, 'RtsPtt._open_windows'), (PTT, 'RtsPtt.assert_')}}
    # Every factory is handed to open_port in that same function, lines low.
    opens = {}
    for name, tree in trees:
        for node, scope in scoped(tree):
            if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'open_port':
                opens[name, scope] = {keyword.arg: ast.unparse(keyword.value)
                                      for keyword in node.keywords if keyword.arg in ('rts', 'dtr')}
    low = dict(rts='False', dtr='False')
    assert opens == {
        **{site: low for site in factories - {(CAT, 'SerialTransport._run')}},
        # Off Windows a CAT port may open with its profile's levels.
        (CAT, 'SerialTransport._run'): dict(rts="'rts' in high and (not windows)",
                                            dtr="'dtr' in high and (not windows)"),
    }
    high = [node.value for node in ast.walk(function(CAT, 'SerialTransport._run'))
            if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'high']
    assert [ast.unparse(value) for value in high] == [
        "[line for line in ('rts', 'dtr') if self.profile['cat_' + line] and (not quiet.on())]"]
    create = [node for node in ast.walk(function(SERIALLINE, '_open_port'))
              if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'factory']
    assert len(create) == 1
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in create[0].keywords}['port'] == 'None'
    assert sites(lambda node: isinstance(node, ast.Name) and node.id == '_open_port', trees) == {
        (SERIALLINE, 'open_port')}
    # Raw device opens: pipes, the console and claim files, none of them given a COM name.
    assert sites(lambda node: isinstance(node, ast.Attribute)
                 and node.attr.startswith('CreateFile'), trees) == {
        (CORE + 'winclaim.py', 'open_handle'), (CORE + 'winconsole.py', 'Console._open'),
        (CORE + 'winproc.py', 'pipe_pair'), *optional_site('tools/consolelib/windows_terminal_probe.py', 'chat')}


def test_cat_key_up_has_one_path_behind_the_window():
    def key_message(node):
        return (isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'dict'
                and any(keyword.arg == 'op' and getattr(keyword.value, 'value', None) == 'key'
                        for keyword in node.keywords))
    posted = {}
    for name, tree in product():
        for node, scope in scoped(tree):
            if key_message(node):
                posted[name, scope] = next(ast.unparse(keyword.value)
                                           for keyword in node.keywords if keyword.arg == 'on')
    assert posted == {(X6100_PC, 'Scheduler._ensure_off'): 'False',
                      (X6100_PC, 'CatKeyingLine.submit'): 'on'}
    # The window is asked for before every lock and state change in submit.
    body = function(X6100_PC, 'CatKeyingLine.submit').body
    refusal = next(i for i, statement in enumerate(body) if any(
        attribute('require_key_window')(node) for node in ast.walk(statement)))
    assert ast.unparse(body[refusal].test) == "on and os.name == 'nt'"
    assert not any(isinstance(node, (ast.With, ast.Assign))
                   for statement in body[:refusal] for node in ast.walk(statement))

    # The wire forms of a key-up: the helper's scheduler, fed only by that
    # message, and the unwired host transport, which refuses ON on Windows.
    def wire_form(node):
        if isinstance(node, ast.JoinedStr):
            node = node.values[0]
        return (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and (node.value in ('T ', 'T 1', 'TX1;', 'TX1', '\\set_ptt 1', 'set_ptt 1')
                     or node.value.startswith(('T 1 ', 'TX1;'))))
    assert sites(wire_form) == {
        (X6100_PC, 'Scheduler.request'), (X6100_PC, 'Scheduler.feed'), (HOST_RIG, 'Rig.ptt'),
        (CAT, 'YaesuCat.ptt_state'),
        *optional_site(BENCH, 'Rigctld.key'), (HOST_RIG, 'Rig._command'), (DEADMAN, '_RigctldOff.command')}
    keys = {key.value for node in ast.walk(function(CAT, 'YaesuCat.ptt_state'))
            if isinstance(node, ast.Dict) for key in node.keys}
    assert 'TX1;' in keys      # read back, never written
    feed = [ast.unparse(node) for node in ast.walk(function(X6100_PC, 'Scheduler.feed'))
            if isinstance(node, ast.JoinedStr)]
    assert not any(text.startswith(("f'T ", 'f"T ')) for text in feed)


def test_every_keying_line_implementation_is_accounted_for():
    lines = sites(lambda node: isinstance(node, ast.FunctionDef) and node.name == 'assert_')
    assert lines == {
        (PTT, 'Ptt.assert_'),                         # the protocol
        (PTT, 'RtsPtt.assert_'),                      # opens its own window
        (X6100_PC, 'CatKeyingLine.assert_'),          # opens its own window
        (CORE + 'x6100_base.py', 'X6100Ptt.assert_'),  # POSIX only
        (CORE + 'vox.py', 'VoxPtt.assert_'),          # no line: the key is audio, which ends with the process
    }
    # The base-board line and the dummy-load bench key by their own means, and
    # neither can be imported on Windows.
    for name in (CORE + 'x6100_base.py', BENCH):
        if not (ROOT / name).exists() and not evidence.private_source_tree(ROOT):
            continue
        module = ast.parse((ROOT / name).read_text(encoding='utf-8'))
        assert any(isinstance(node, ast.Import) and any(alias.name == 'fcntl' for alias in node.names)
                   for node in module.body), name


@pytest.mark.parametrize('line', LINES)
def test_timeout_reconfiguration_never_replays_a_high_line(wire, line):
    """Real pyserial timeout setters call _reconfigure_port/SetCommState.
    Emulate only that OS effect, after a genuinely gated line raise."""
    from serial.serialutil import SerialBase

    class Port(SerialBase):
        _port_handle = 123
        def _reconfigure_port(self):
            states.append((self._rts_state, self._dtr_state, self._rtscts, self._dsrdtr))
        def read(self, count):
            chunk, self.raw = self.raw[:count], self.raw[count:]
            return chunk
        def write(self, raw):
            return len(raw)
        @property
        def in_waiting(self):
            return len(self.raw)
    port, states = Port(port=None, rtscts=False, dsrdtr=False), []
    port.rts = port.dtr = False
    port.is_open, port.raw = True, b'TX0;'
    posix.submit_native_key(serialline.drive, port, line, True)
    assert wire.high == {line}
    port.write_timeout = .5
    port.timeout = .01
    port.timeout = 0
    assert len(states) == 3   # write timeout, read timeout, nonblocking drain
    assert states == [(False, False, False, False)] * 3
    assert (port._rts_state, port._dtr_state) == (False, False)


@pytest.mark.parametrize('line', LINES)
@pytest.mark.parametrize('off', ['refused', 'raises', 'unknown', 'still-high'])
def test_failed_cat_line_off_retains_borrowed_deadline_through_close(wire, cat_port, monkeypatch, line, off):
    make, script = cat_port
    watchdog = wire.protect(0)
    script.answer = b'TX1;'
    closing = []
    def close(port):
        closing.append(watchdog._word.value)
    monkeypatch.setattr(wire.Port, 'close', close)
    if off == 'refused':
        wire.refuse_clear = True
    elif off == 'raises':
        def hook(stage):
            if stage == 'lower':
                raise OSError('emulated OFF failure')
        wire.hook = hook
    else:
        monkeypatch.setattr(serialline, 'read_outputs', lambda *a: None if off == 'unknown' else 3)
    transport = make(**{'cat_' + line: True})
    with pytest.raises(rig.RigError):
        transport.open()
    transport._thread.join(5)
    assert not transport._thread.is_alive()
    assert wire.ons()
    assert closing and all(closing)
    assert watchdog._word.value != 0


def test_failed_borrowed_guard_keeps_protection_until_backstop(wire):
    watchdog = wire.protect(0)
    with pytest.raises(OSError):
        with watchdog.guard(5):
            deadline = watchdog._word.value
            raise OSError('unconfirmed OFF')
    assert watchdog._word.value == deadline != 0


@pytest.mark.parametrize('fault', ['none', 'cancel', 'expired', 'off-failed', 'off-refused', 'owner', 'short', 'unavailable', 'partial-cancel'])
def test_host_ptt_uses_a_live_native_socket_gate(wire, monkeypatch, fault):
    from hfhost import rig as host
    monkeypatch.setattr(host, 'os', NS(**dict(vars(os), name='nt')))
    watchdog = wire.protect(60 if fault == 'owner' else 0, native=fault != 'unavailable')
    original = watchdog._word.value
    sent = []
    def send(handle, data, size, flags):
        permit = watchdog._permit.value
        if not permit or watchdog._clock() + MARGIN >= permit:
            return REFUSED
        assert watchdog._word.value and watchdog._key_submission
        count = min(size, 1) if fault in ('short', 'partial-cancel') else size
        sent.append(ctypes.string_at(data, count))
        if fault == 'partial-cancel':
            watchdog.cancel()
        return count
    class Owner(windeadman._RigctldOff):
        def __init__(self):
            pass
        def key(self, raw):
            while raw:
                count = send(123, raw, len(raw), 0)
                if count <= 0:
                    raise OSError('key refused')
                raw = raw[count:]
        def command(self, text, *, _key_send=None):
            if text == 'T 1':
                _key_send(self, b'T 1\n')
            else:
                if fault == 'off-failed':
                    raise OSError('OFF refused')
                sent.append(b'T 0\n')
            return 'RPRT -1' if fault == 'off-refused' and text == 'T 0' else 'RPRT 0'
        def close(self):
            pass
    monkeypatch.setattr(watchdog, 'protect_rigctld', lambda *args: Owner())
    class Socket:
        def fileno(self):
            return 123
        def sendall(self, data):
            if fault == 'off-failed':
                raise OSError('OFF refused')
            sent.append(data)
        def close(self):
            pass
    held = host.Rig(key_policy=posix)
    held._sock = Socket()
    monkeypatch.setattr(held, '_connect', lambda: setattr(held, '_sock', held._sock or Socket()))
    monkeypatch.setattr(held, '_readline', lambda: 'RPRT -1' if fault == 'off-refused' and sent[-1] == b'T 0\n' else 'RPRT 0')
    if fault == 'unavailable':
        with pytest.raises(host.RigError, match='native deadman'):
            held.ptt(True)
        assert not sent
    elif fault == 'partial-cancel':
        with pytest.raises(host.RigError):
            held.ptt(True)
        assert sent == [b'T', b'T 0\n'] and watchdog._word.value != 0
    elif fault in ('cancel', 'expired'):
        real = posix.submit_native_key
        def interrupt(submit, *args, **kwargs):
            def effect():
                watchdog.cancel() if fault == 'cancel' else setattr(watchdog, '_clock', lambda: watchdog._timer_deadline + 1)
                return submit(*args)
            return real(effect, **kwargs)
        monkeypatch.setattr(posix, 'submit_native_key', interrupt)
        with pytest.raises(host.RigError):
            held.ptt(True)
        assert b'T 1\n' not in sent
    else:
        held.ptt(True)
        assert b''.join(sent) == b'T 1\n' and watchdog._word.value != 0
        if fault in ('off-failed', 'off-refused'):
            with pytest.raises(host.RigError):
                held.ptt(False)
            assert watchdog._word.value != 0
        else:
            held.ptt(False)
            assert b''.join(sent) == b'T 1\nT 0\n' and watchdog._word.value == original


@pytest.mark.parametrize('other', ['host', 'guard', 'rts', 'dtr'])
@pytest.mark.parametrize('first', ['host', 'guard'])
def test_overlapping_borrowers_keep_protection_until_every_off(wire, monkeypatch, first, other):
    from hfhost import rig as host
    monkeypatch.setattr(host, 'os', NS(**dict(vars(os), name='nt')))
    watchdog = wire.protect(0)
    monkeypatch.setattr(watchdog, 'protect_rigctld', lambda *args: NS(close=lambda: None), raising=False)
    def borrower(kind):
        if kind == 'guard':
            return watchdog.guard(60)
        if kind in LINES:
            @contextmanager
            def line_keyed():
                held = LinePath(wire, kind)
                held.on()
                try:
                    yield
                finally:
                    held.close()
            return line_keyed()
        held = host.Rig(key_policy=posix)
        monkeypatch.setattr(held, '_command' if hasattr(held, '_command') else 'command',
                            lambda *args, **kwargs: 'RPRT 0')
        @contextmanager
        def keyed():
            held.ptt(True)
            held.ptt(True)  # repeated ON is still one owner
            try:
                yield
            finally:
                held.ptt(False)
        return keyed()
    a, b = borrower(first), borrower(other)
    a.__enter__()
    deadline = watchdog._word.value
    b.__enter__()
    a.__exit__(None, None, None)
    try:
        assert watchdog._word.value == deadline != 0, 'another key is still dependent on this deadline'
    finally:
        b.__exit__(None, None, None)
    assert watchdog._word.value == 0


def test_failed_overlapping_guard_keeps_shared_protection(wire):
    watchdog = wire.protect(0)
    with watchdog.guard(60):
        deadline = watchdog._word.value
        with pytest.raises(OSError):
            with watchdog.guard(60):
                raise OSError('OFF unconfirmed')
    assert watchdog._word.value == deadline != 0


def test_cancellation_cannot_disarm_an_active_borrower(wire):
    watchdog = wire.protect(0)
    with watchdog.guard(60):
        deadline = watchdog._word.value
        watchdog.cancel()
        assert watchdog._word.value == deadline != 0
        with pytest.raises(OSError, match='not armed'):
            watchdog.submit_key(lambda: pytest.fail('cancelled protection admitted ON'))
    assert watchdog._word.value == 0


def test_committed_native_expiry_cannot_be_rearmed_or_cancelled(wire):
    watchdog = wire.watchdog
    deadline = watchdog._word.value
    watchdog._backstop.committed = ctypes.c_uint64(deadline)
    watchdog.arm(120)
    watchdog.cancel()
    assert watchdog._word.value == deadline != 0
    with pytest.raises(OSError, match='not armed'):
        watchdog.submit_key(lambda: pytest.fail('committed expiry admitted ON'))


def test_serial_reconfiguration_paths_are_inventoried():
    """A timeout setter re-enters SetCommState, outside the key gate.
    All of these paths must carry disabled cached line/flow-control states."""
    writes = sites(lambda node: attribute('write_timeout', 'rtscts', 'dsrdtr', '_rts_state', '_dtr_state')(node)
                   and isinstance(node.ctx, ast.Store))
    assert writes == set()
    timeout_writes = sites(lambda node: attribute('timeout')(node) and isinstance(node.ctx, ast.Store))
    # Other product timeouts are ordinary socket/async protocol settings.
    assert {(name, scope) for name, scope in timeout_writes if name == SERIALLINE} == set()
    assert sites(attribute('SetCommTimeouts')) == set()
    assert sites(lambda node: isinstance(node, ast.Name) and node.id == 'SetCommTimeouts') == {(SERIALLINE, '_set_timeout')}
    assert sites(lambda node: isinstance(node, ast.Name) and node.id == '_set_timeout') == {(SERIALLINE, 'read'), (SERIALLINE, 'write')}
    cache = [node for node in ast.walk(function(SERIALLINE, 'drive'))
             if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'setattr']
    assert len(cache) == 1 and isinstance(cache[0].args[2], ast.Constant) and cache[0].args[2].value is False
    opens = function(SERIALLINE, '_open_port')
    assert any(isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'dict'
               and {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
               == {'rtscts': False, 'dsrdtr': False} for node in ast.walk(opens)
               if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'dict')


@NATIVE
def test_native_socket_gate_preserves_all_four_arguments_and_uses_window_permit():
    calls = []
    permit = None
    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int, ctypes.c_int)
    def send(sock, raw, count, flags):
        calls.append((sock, raw[:count], count, flags))
        permit.value = 0  # suspended after the precheck, now completing a late ON
        return count
    @ctypes.WINFUNCTYPE(ctypes.c_int)
    def off():
        calls.append('OFF')
        return 4
    kwargs = {}
    if 'undo' in windeadman._key_gate.__code__.co_varnames:
        kwargs['undo'] = ctypes.cast(off, ctypes.c_void_p).value
    permit, gate = windeadman._key_gate(ctypes.WinDLL('kernel32', use_last_error=True),
        target=ctypes.cast(send, ctypes.c_void_p).value,
        arguments=(ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int, ctypes.c_int), **kwargs)
    assert gate(123, b'T 1\n', 4, 7) == REFUSED
    assert not calls
    permit.value = windeadman._clock() + 10 * windeadman._TICKS_PER_SECOND
    result = gate(123, b'T 1\n', 4, 7)
    assert calls == [(123, b'T 1\n', 4, 7), 'OFF']
    assert result == REFUSED


@pytest.mark.parametrize('line', LINES)
@pytest.mark.parametrize('accepted', [True, False])
def test_timeout_updates_preserve_a_gated_high_without_setcommstate(wire, monkeypatch, line, accepted):
    from serial.serialutil import SerialBase
    class Timeouts(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint32) for name in (
            'ReadIntervalTimeout', 'ReadTotalTimeoutMultiplier', 'ReadTotalTimeoutConstant',
            'WriteTotalTimeoutMultiplier', 'WriteTotalTimeoutConstant')]
    calls = []
    def configure(handle, pointer):
        assert handle == 123 and wire.high == {line}
        value = ctypes.cast(pointer, ctypes.POINTER(Timeouts)).contents
        calls.append(tuple(getattr(value, name) for name, _ in Timeouts._fields_))
        return accepted
    monkeypatch.setitem(sys.modules, 'serial.win32', NS(COMMTIMEOUTS=Timeouts, SetCommTimeouts=configure))
    monkeypatch.setattr(serialline.time, 'monotonic', lambda: 10)
    class Port(SerialBase):
        _port_handle = 123
        def _reconfigure_port(self):
            pytest.fail('timeout change reached SetCommState over a held CAT line')
        def read(self, count):
            chunk, self.raw = self.raw[:count], self.raw[count:]
            return chunk
        def write(self, raw):
            return len(raw)
        @property
        def in_waiting(self):
            return len(self.raw)
    port = Port(port=None, timeout=0, rtscts=False, dsrdtr=False)
    port.rts = port.dtr = False
    port.is_open, port.raw = True, b'TX0;'
    posix.submit_native_key(serialline.drive, port, line, True)
    if accepted:
        serialline.write(port, b'TX;', 10.5)
        assert serialline.read(port, .01) == b'TX0;'
        assert calls == [(0xffffffff, 0, 0, 0, 500), (0, 0, 10, 0, 500), (0xffffffff, 0, 0, 0, 500)]
        assert port.timeout == 0 and port.write_timeout == .5
    else:
        with pytest.raises(OSError):
            serialline.write(port, b'TX;', 10.5)
        assert port.write_timeout is None
    assert wire.high == {line} and (port._rts_state, port._dtr_state) == (False, False)


@NATIVE
@pytest.mark.parametrize('operation', [3, 5])
def test_native_gate_cleans_a_key_completed_after_its_final_check(operation):
    calls, counts = [], []
    permit = None
    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32)
    def suspended_driver(handle, op):
        calls.append(op)
        if hasattr(gate, 'inflight'):
            counts.append(gate.inflight.value)
        if op == operation:
            # Model preemption after the gate check and before driver completion.
            permit.value = 0
        elif calls.count(operation + 1) == 1:
            return 0  # A refused first clear cannot release the in-flight count.
        return 1
    permit, gate = windeadman._key_gate(ctypes.WinDLL('kernel32', use_last_error=True),
        target=ctypes.cast(suspended_driver, ctypes.c_void_p).value)
    permit.value = windeadman._clock() + 10 * windeadman._TICKS_PER_SECOND
    result = gate(123, operation)
    assert calls == [operation, operation + 1, operation + 1], 'late ON was not followed by accepted native OFF'
    assert counts == [1, 1, 1] and gate.inflight.value == 0
    assert result == REFUSED


@NATIVE
def test_native_socket_partial_sends_retry_and_repeat_after_inflight():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    kernel.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_void_p]
    kernel.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    state = ctypes.create_string_buffer(4096)
    base = ctypes.addressof(state)
    wire, failures, drain_in_send = bytearray(), [20], [False]
    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    def send(sock, buf, size, flags):
        assert sock == 123 and flags == 0
        if failures[0]:
            failures[0] -= 1
            return -1
        if drain_in_send[0]:
            count.value = 0
            drain_in_send[0] = False
        wire.extend(ctypes.string_at(buf, 1))
        return 1
    pages = []
    def executable(code):
        page = kernel.VirtualAlloc(None, 4096, 0x3000, 4)
        assert page
        pages.append(page)
        ctypes.memmove(page, code, len(code))
        assert kernel.VirtualProtect(page, 4096, 0x20, ctypes.byref(ctypes.c_uint32()))
        return ctypes.WINFUNCTYPE(ctypes.c_int)(page)
    try:
        if hasattr(windeadman, '_rig_send_thunk'):
            ctypes.memmove(base + 56, b'T 0\n', 4)
            count = ctypes.c_uint32.from_address(base + 16)
            cursor = ctypes.c_uint32.from_address(base + 4)
            off = executable(windeadman._rig_send_thunk(123, ctypes.cast(send, ctypes.c_void_p).value,
                base, ctypes.cast(kernel.Sleep, ctypes.c_void_p).value))
        else:
            # Prior implementation's actual one-shot callback, same send faults.
            ctypes.memmove(base + 8, b'T 0\n', 4)
            count = ctypes.c_uint32.from_address(base + 16)
            cursor = ctypes.c_uint32.from_address(base)
            committed = ctypes.c_uint64(1)
            off = executable(windeadman._rig_off_thunk(ctypes.addressof(committed), 123,
                ctypes.cast(send, ctypes.c_void_p).value, base))
        count.value = 1
        for _ in range(20):
            off()
        assert not wire and cursor.value == 0
        off()
        assert wire == b'T 0\n'
        count.value = 0  # delayed ON has now completed; expiry owes another OFF
        off()
        assert wire == b'T 0\nT 0\n', 'expiry did not repeat after the last in-flight key'
        assert cursor.value == 4
        # Draining during the write cannot leave a cached success from an OFF
        # that started before the drain. A subsequent full OFF is still owed.
        wire.clear()
        cursor.value = 0
        count.value = 1
        drain_in_send[0] = True
        off()
        assert count.value == 0 and cursor.value == 0
        off()
        assert wire == b'T 0\nT 0\n' and cursor.value == 4
        # A late ON must finish a partial expiry OFF before starting its command.
        # Otherwise a stream containing 'T ' can become 'T T 1\n'.
        wire[:] = b'T '
        cursor.value = 2
        ctypes.memmove(base + 48, b'T 1\n', 4)
        on = executable(windeadman._rig_send_thunk(123, ctypes.cast(send, ctypes.c_void_p).value,
            base, ctypes.cast(kernel.Sleep, ctypes.c_void_p).value, on=True))
        assert on() == 4
        assert wire == b'T 0\nT 1\n'
        # The read-only sentinel must also finish a partial OFF, retry native
        # short sends, and leave the ON cursor/buffer and lock independent.
        wire[:] = b'T '
        cursor.value = 2
        failures[0] = 3
        ctypes.memmove(base + 80, b'+t \n', 4)
        sync = executable(windeadman._rig_send_thunk(123, ctypes.cast(send, ctypes.c_void_p).value,
            base, ctypes.cast(kernel.Sleep, ctypes.c_void_p).value, sync=True))
        assert sync() == 4
        assert wire == b'T 0\n+t \n'
        assert ctypes.c_uint32.from_address(base).value == 0
        assert ctypes.c_uint32.from_address(base + 8).value == 4
        assert ctypes.c_uint32.from_address(base + 72).value == 4
    finally:
        for page in pages:
            kernel.VirtualFree(page, 0, 0x8000)


@pytest.mark.parametrize('action', ['rearm', 'cancel'])
def test_superseded_python_expiry_never_latches(wire, monkeypatch, action):
    watchdog = wire.watchdog
    old = watchdog._word.value
    watchdog._fired = None
    watchdog._rigctld_off = (object(),)
    watchdog._backstop.committed = ctypes.c_uint64()
    entered, resume, polled = threading.Event(), threading.Event(), threading.Event()
    errors = []
    clocks = []
    class Done(BaseException):
        pass
    def clock():
        if threading.current_thread() is worker:
            if clocks:
                polled.set()
                raise Done
            clocks.append(True)
            entered.set()
            assert resume.wait(5)
            return old + 1
        return 100
    def run():
        try:
            watchdog._run()
        except Done:
            pass
        except BaseException as exc:
            errors.append(exc)
    monkeypatch.setattr(watchdog, '_clock', clock)
    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert entered.wait(5)
        watchdog.arm(120) if action == 'rearm' else watchdog.cancel()
    finally:
        resume.set()
        worker.join(5)
    assert not worker.is_alive() and polled.is_set() and not errors
    assert watchdog._fired is None, 'superseded expiry was latched'
    assert not watchdog.expired and watchdog._backstop.committed.value == 0
    if action == 'rearm':
        assert watchdog.armed
    else:
        assert watchdog._word.value == 0


@pytest.mark.parametrize('fault', ['none', 'refused', 'lost'])
@pytest.mark.parametrize('shared', [False, True])
def test_host_close_confirms_off_before_retiring_its_owner(wire, monkeypatch, fault, shared):
    from hfhost import rig as host
    monkeypatch.setattr(host, 'os', NS(**dict(vars(os), name='nt')))
    watchdog = wire.protect(0)
    sent, closed = [], []
    class Owner:
        def command(self, text, **kwargs):
            sent.append(text)
            if text == 'T 0':
                assert watchdog._word.value and held._sock is not None
                if fault == 'lost':
                    raise OSError('reply lost')
                if fault == 'refused':
                    return 'RPRT -1'
            return 'RPRT 0'
        def close(self):
            closed.append('owner')
    monkeypatch.setattr(watchdog, 'protect_rigctld', lambda *args: Owner())
    monkeypatch.setattr(posix, 'submit_native_key', lambda submit, **kwargs: submit())
    held = host.Rig(key_policy=posix)
    held._sock = NS(close=lambda: closed.append('cat'))
    token = watchdog.borrow(60) if shared else None
    held.ptt(True)
    deadline = watchdog._word.value
    try:
        if fault == 'none':
            held.__exit__(None, None, None)
            assert sent == ['T 1', 'T 0']
            assert closed == ['owner', 'cat']
            assert held._ptt_deadline is None and held._ptt_off is None
            assert watchdog._word.value == (deadline if shared else 0)
            held.close()
            assert sent == ['T 1', 'T 0'], 'close must be idempotent'
        else:
            with pytest.raises(host.RigError):
                held.close()
            assert sent == ['T 1', 'T 0'] and not closed
            assert watchdog._word.value == deadline and held._ptt_deadline is not None
    finally:
        # A deliberately failed emulated owner must not survive into atexit.
        getattr(host, '_keyed_rigs', set()).discard(held)
        if token is not None:
            watchdog.release(token)
