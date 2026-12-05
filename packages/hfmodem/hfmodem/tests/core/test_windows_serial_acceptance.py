# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Serial admission with emulated endpoints only; no device opens or enumeration."""
import ctypes
import dis
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import sys
import threading
from types import SimpleNamespace as NS

import pytest
import serial
from serial.tools import list_ports

from hfmodem.core import cat, posix, ptt, rig, serialline, windeadman, winproc
from hfmodem.core.regulatory import Control, Unregulated, centred
from hfmodem.tests.core.windows_serial_fixture import armed_watchdog


def unprotected():
    return armed_watchdog(0, native=False)


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    name = str(tmp_path / 'emulated-serial')
    windows = NS(**dict(vars(os), name='nt'))
    for module in (ptt, rig, serialline):
        monkeypatch.setattr(module, 'os', windows)
    monkeypatch.setattr(posix, '_windows_deadman', armed_watchdog())
    monkeypatch.setattr(ptt, 'require_char_device', lambda path: None)
    monkeypatch.setattr(winproc, 'record_port', lambda port: None)
    monkeypatch.setattr(windeadman, 'register_handle', lambda handle: object())
    monkeypatch.setattr(windeadman, 'unregister_handle', lambda token: None)
    monkeypatch.setattr(list_ports, 'comports', lambda: [NS(device=name, vid=0x0403, pid=0x6001)])
    events = []

    class Port:
        _port_handle = 123
        def __init__(self, **kwargs):
            events.append('factory')
        def open(self):
            events.append('open')
        def close(self):
            events.append('close')
    monkeypatch.setattr(serial, 'Serial', Port)
    monkeypatch.setattr(serialline, 'drive', lambda ser, line, on: events.append((line, on)))
    monkeypatch.setattr(serialline, 'read_outputs', lambda *args: 0)
    return name, events


@pytest.mark.parametrize('missing', [None, 'unprotected'])
def test_missing_native_protection_refuses_line_before_open(endpoint, monkeypatch, missing):
    name, events = endpoint
    monkeypatch.setattr(posix, '_windows_deadman', missing and unprotected())
    with pytest.raises(ptt.PttError, match='native deadman'):
        ptt.RtsPtt(name).open()
    assert events == []


@pytest.mark.parametrize('line', ['rts', 'dtr'])
def test_protection_lost_after_open_refuses_on_but_allows_off(endpoint, monkeypatch, line):
    name, events = endpoint
    held = ptt.RtsPtt(name, line=line)
    held.open()
    events.clear()
    monkeypatch.setattr(posix, '_windows_deadman', unprotected())
    try:
        with pytest.raises(ptt.PttError, match='native deadman'):
            held.assert_(True)
        assert events == []
        held.assert_(False)
        held.release()
        assert held.released_low is True
        assert events == [(line, False), ('rts', False), ('dtr', False), 'close']
    finally:
        held.release()


def test_emergency_unkey_still_clears_without_native_protection(endpoint, monkeypatch):
    name, events = endpoint
    monkeypatch.setattr(posix, '_windows_deadman', unprotected())
    messages = []
    assert ptt.drop_rts(name, messages.append)
    assert events == ['factory', 'open', ('rts', False), ('dtr', False),
                      ('rts', False), ('dtr', False), 'close']


@pytest.mark.parametrize('stage', ['arm', 'key'])
def test_cat_keying_requires_native_protection_before_driver_calls(endpoint, monkeypatch, stage):
    _, events = endpoint
    def reached(*args, **kwargs):
        events.append('cat')
        raise rig.RigError('emulated CAT reached')
    driver = NS(open=reached)
    keyer = NS(asynchronous=True)
    owner = rig.Rig(model='generic', cat=driver, ptt=keyer,
                    profile=Unregulated(because='emulated serial acceptance'),
                    control=Control.LOCAL, transmit=True)
    monkeypatch.setattr(posix, '_windows_deadman', unprotected())
    monkeypatch.setattr(owner, '_key_cat', reached)
    with pytest.raises(rig.RigError, match='native deadman'):
        if stage == 'arm':
            owner.arm(prove_ptt=False)
        else:
            owner.key(centred(7100000, 500), why='fixture', duration_s=.01)
    assert events == []


def identity(name, interface):
    # pyserial's Windows SetupAPI projection retains the USB interface in location.
    return NS(device=name, vid=0x10c4, pid=0xea70, serial_number='fixture-usb-id',
              location='1-2:x.' + str(interface), interface=None)


@pytest.mark.parametrize('interface', [0, None])
def test_ptt_refuses_enhanced_or_unknown_cp2105_interface(endpoint, monkeypatch, interface):
    name, events = endpoint
    port = identity(name, interface)
    monkeypatch.setattr(list_ports, 'comports', lambda: [port])
    with pytest.raises(ptt.PttError, match='role'):
        ptt.RtsPtt(name).open()
    assert events == []


def test_cat_refuses_standard_cp2105_before_factory(endpoint, monkeypatch):
    name, events = endpoint
    monkeypatch.setattr(list_ports, 'comports', lambda: [identity(name, 1)])
    def factory(**kwargs):
        events.append('factory')
        raise OSError('emulated serial factory reached')
    transport = cat.SerialTransport(name, serial_factory=factory)
    try:
        with pytest.raises(rig.RigError, match='role'):
            transport.open()
        assert events == []
    finally:
        transport.close()


def test_ptt_accepts_standard_identity_after_port_renumbering(endpoint, monkeypatch):
    name, events = endpoint
    monkeypatch.setattr(list_ports, 'comports', lambda: [identity(name, 1)])
    held = ptt.RtsPtt(name)
    held.open()
    held.release()
    assert events == ['factory', 'open', ('rts', False), ('dtr', False),
                      ('rts', False), ('dtr', False), 'close']


def test_rig_rejects_cat_ptt_alias_before_either_open(endpoint):
    name, events = endpoint
    def opened():
        events.append('cat-open')
        raise rig.RigError('emulated CAT reached')
    driver = NS(serial_port=name.upper(), port=name.upper(), open=opened)
    owner = rig.Rig(model='generic', cat=driver, ptt=ptt.RtsPtt(name),
                    profile=Unregulated(because='emulated role collision'),
                    control=Control.LOCAL, transmit=True)
    with pytest.raises(rig.RigError, match='CAT.*PTT'):
        owner.arm(prove_ptt=False)
    assert events == []


@pytest.mark.parametrize('inventory', ['missing', 'duplicate', 'denied'])
def test_unresolved_device_identity_refuses_before_open(endpoint, monkeypatch, inventory):
    name, events = endpoint
    def enumerate_ports():
        if inventory == 'denied':
            raise OSError('role enumeration denied')
        return [] if inventory == 'missing' else [identity(name, 1)] * 2
    monkeypatch.setattr(list_ports, 'comports', enumerate_ports)
    with pytest.raises(ptt.PttError, match='role'):
        ptt.RtsPtt(name).open()
    assert events == []


@pytest.mark.parametrize('fault', ['protection', 'swapped', 'different-adapter', 'same-port'])
def test_launcher_role_preflight_precedes_external_helpers(endpoint, monkeypatch, fault):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / 'tools'))
    from consolelib import launch
    name, events = endpoint
    cat_name = name + '-cat'
    cat_device, ptt_device = identity(cat_name, 0), identity(name, 1)
    if fault == 'swapped':
        cat_device.location, ptt_device.location = ptt_device.location, cat_device.location
    if fault == 'different-adapter':
        ptt_device.serial_number = 'different-fixture'
    if fault == 'same-port':
        cat_name = name
    if fault == 'protection':
        monkeypatch.setattr(posix, '_windows_deadman', unprotected())
    monkeypatch.setattr(list_ports, 'comports', lambda: [cat_device, ptt_device])
    monkeypatch.setattr(launch, 'os', NS(**dict(vars(os), name='nt')))
    monkeypatch.setattr(launch, 'refuse_device_in_test', lambda *ports: None)
    owner = NS(name='ft891', cat_keying=False, cat_port=cat_name, ptt_port=name,
               cfg=None, require_cat=lambda **kw: None)
    with pytest.raises(launch.Failure, match='native deadman|role|CAT.*PTT'):
        launch.Launcher.require_hardware(owner, transmit=True)
    assert events == []


@pytest.mark.parametrize('transmit', [False, True])
def test_launcher_accepts_matching_usb_roles_and_receive_without_backstop(endpoint, monkeypatch, transmit):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5] / 'tools'))
    from consolelib import launch
    name, events = endpoint
    cat_name = name + '-cat'
    monkeypatch.setattr(list_ports, 'comports', lambda: [identity(name, 1), identity(cat_name, 0)])
    monkeypatch.setattr(posix, '_windows_deadman', armed_watchdog(0, native=transmit))
    monkeypatch.setattr(launch, 'os', NS(**dict(vars(os), name='nt')))
    monkeypatch.setattr(launch, 'refuse_device_in_test', lambda *ports: None)
    owner = NS(name='ft891', cat_keying=False, cat_port=cat_name, ptt_port=name,
               cfg=None, require_cat=lambda **kw: None)
    launch.Launcher.require_hardware(owner, transmit=transmit)
    assert events == []


@pytest.mark.parametrize('verdict', ['callback', 'integer', 'settled'])
def test_sticky_stop_retains_unkey_verdict_after_timer_cancellation(monkeypatch, verdict):
    exited, codes = threading.Event(), []
    def exit_status(code):
        codes.append(code)
        exited.set()
    monkeypatch.setattr(windeadman, '_native_backstop', lambda: None)
    monkeypatch.setattr(windeadman, 'os', NS(name='posix', _exit=exit_status))
    monkeypatch.setattr(windeadman, '_stop_write', lambda message: None)
    monkeypatch.setattr(windeadman, 'drop_lines', lambda: None)
    monkeypatch.setattr(rig, '_settled', (8, None) if verdict == 'settled' else None)
    watchdog = windeadman.Watchdog()
    try:
        watchdog.stop(.03)
        options = {} if verdict == 'settled' else {'status': 8 if verdict == 'integer' else lambda: 8}
        watchdog.arm(1, **options)
        watchdog.cancel()
        assert watchdog.left() > 0  # cancellation never revokes the sticky stop
        assert exited.wait(5)
        assert codes == [8]
    finally:
        # This test owns this watchdog; stop its poller without leaking into later clocks.
        watchdog._stop_deadline = 0
        watchdog.cancel()
        from hfmodem.tests.core.test_windows_deadman import retire
        retire(watchdog)


@pytest.mark.parametrize('state', ['disarmed', 'cancelled', 'expired', 'stop-only'])
@pytest.mark.parametrize('path', ['line', 'cat'])
def test_key_requires_live_native_deadline(endpoint, monkeypatch, state, path):
    name, events = endpoint
    watchdog = windeadman.Watchdog.__new__(windeadman.Watchdog)
    watchdog._deadline_lock = threading.RLock()
    watchdog._backstop = NS()
    watchdog._clock = lambda: 100
    watchdog._word = ctypes.c_uint64(200 if state == 'stop-only' else 0)
    watchdog._timer_deadline = 0
    watchdog._stop_deadline = 200 if state == 'stop-only' else 0
    if state in ('cancelled', 'expired'):
        watchdog.arm(1)
        if state == 'cancelled':
            watchdog.cancel()
        else:
            watchdog._clock = lambda: watchdog._word.value + 1
    monkeypatch.setattr(posix, '_windows_deadman', watchdog)
    line = ptt.RtsPtt(name)
    line.open()  # Availability suffices to open LOW, never to assert ON.
    events.clear()
    driver = NS()
    owner = rig.Rig(model='generic', cat=driver, ptt=NS(asynchronous=True),
                    profile=Unregulated(because='emulated deadline admission'),
                    control=Control.LOCAL, transmit=True)
    monkeypatch.setattr(owner, '_key_cat', lambda *a, **k: events.append('ON'))
    try:
        with pytest.raises((ptt.PttError, rig.RigError), match='deadman.*armed'):
            if path == 'line':
                line.assert_(True)
            else:
                owner.key(centred(7100000, 500), why='fixture', duration_s=.01)
        assert events == []
        line.assert_(False)
        assert events == [('rts', False)]
    finally:
        line.release()


@pytest.fixture
def protected_cat(endpoint, monkeypatch):
    from hfmodem.tests.core.windows_serial_fixture import Owner
    events = []
    watchdog = windeadman.Watchdog.__new__(windeadman.Watchdog)
    watchdog._deadline_lock = threading.RLock()
    watchdog._backstop = NS()
    watchdog._word = ctypes.c_uint64()
    watchdog._clock = lambda: 100
    watchdog.arm(60)
    monkeypatch.setattr(posix, '_windows_deadman', watchdog)
    driver = Owner(events)
    owner = rig.Rig(model='generic', cat=driver, ptt=driver.keying_line(),
                    profile=Unregulated(because='emulated atomic CAT admission'),
                    control=Control.LOCAL, transmit=True, configured_dial_hz=7100000)
    owner._armed = True
    monkeypatch.setattr(owner, '_arm_cat_watchdog', lambda token: None)
    yield owner, watchdog, events
    owner.unkey()
    driver._line.join()


@pytest.mark.parametrize('fault', ['cancel', 'expire', 'stop'])
@pytest.mark.parametrize('point', ['hold', 'protect-enter', 'protect-return',
                                   'prune', 'limit', 'keyed', 'submit-lock'])
def test_cat_rechecks_deadline_at_submission(protected_cat, monkeypatch, point, fault):
    owner, watchdog, events = protected_cat
    invalidated = False
    def invalidate():
        nonlocal invalidated
        if invalidated:
            return
        invalidated = True
        assert watchdog.armed
        if fault == 'cancel':
            watchdog.cancel()
        elif fault == 'stop':
            watchdog.stop(30)
        else:
            watchdog._clock = lambda: watchdog._timer_deadline + 1
    if point == 'hold':
        hold = owner.cat.try_hold
        @contextmanager
        def delayed(*args):
            with hold(*args) as held:
                invalidate()
                yield held
        monkeypatch.setattr(owner.cat, 'try_hold', delayed)
    elif point == 'submit-lock':
        lock = watchdog._deadline_lock
        class DelayedLock:
            def __enter__(self):
                invalidate()
                return lock.__enter__()
            def __exit__(self, *args):
                return lock.__exit__(*args)
        watchdog._deadline_lock = DelayedLock()
    else:
        target, name = {
            'protect-enter': (owner.cat, 'protect'),
            'protect-return': (owner.cat, 'protect'),
            'prune': (owner, '_prune_cat_attempts'),
            'limit': (owner.cat, 'set_key_limit'),
            'keyed': (owner._keyed, 'set'),
        }[point]
        original = getattr(target, name)
        def delayed(*args):
            if point == 'protect-enter':
                invalidate()
            result = original(*args)
            if point != 'protect-enter':
                invalidate()
            return result
        monkeypatch.setattr(target, name, delayed)
    with pytest.raises(rig.RigError, match='deadman.*armed'):
        owner.key(centred(7100000, 500), why='fixture', duration_s=.01)
    assert not any(event[0] == 'ON' for event in events)
    assert not owner.keyed


@pytest.mark.parametrize('change', ['cancel', 'arm', 'stop'])
def test_cat_submission_serializes_deadline_changes(protected_cat, monkeypatch, change):
    owner, watchdog, events = protected_cat
    entered, finished = threading.Event(), threading.Event()
    def mutate():
        entered.set()
        getattr(watchdog, change)(*(() if change == 'cancel' else (30,)))
        finished.set()
    worker = threading.Thread(target=mutate)
    original = owner.ptt.submit
    def submit(on, generation):
        if on:
            worker.start()
            assert entered.wait(5)
            assert not finished.wait(.05), 'deadline changed inside ON submission'
            assert watchdog.armed and watchdog._word.value != 0
        return original(on, generation)
    monkeypatch.setattr(owner.ptt, 'submit', submit)
    try:
        owner.key(centred(7100000, 500), why='fixture', duration_s=.01)
    finally:
        worker.join(5)
    assert not worker.is_alive() and finished.is_set()
    assert any(event[0] == 'ON' for event in events)


@pytest.mark.parametrize('cancel', ['cancel', 'arm-zero', 'reschedule-zero'])
@pytest.mark.parametrize('point', ['armed-return', 'submit-0', 'submit-1',
                                  'submit-2', 'submit-3', 'submit-entry', 'submit-return'])
def test_cat_signal_cancellation_during_submission(protected_cat, monkeypatch, point, cancel):
    owner, watchdog, events = protected_cat
    interrupted = []
    def handler(signum, frame):
        interrupted.append(threading.get_ident())
        if cancel == 'cancel':
            watchdog.cancel()
        elif cancel == 'arm-zero':
            watchdog.arm(0)
        else:
            watchdog.reschedule(0)
    def interrupt():
        signal.raise_signal(signal.SIGTERM)
        assert interrupted == [threading.get_ident()]
    instructions = list(dis.get_instructions(watchdog.submit_key))
    start = next(i for i, op in enumerate(instructions)
                 if op.opname == 'LOAD_FAST' and op.argval == 'submit')
    if instructions[start - 1].opname == 'PUSH_NULL':
        start -= 1
    end = next(i for i in range(start, len(instructions))
               if instructions[i].opname == 'CALL_FUNCTION_EX')
    # Exercise every opcode in the actual call sequence on both CPython versions.
    offsets = [op.offset for op in instructions[start:end + 1]]
    assert len(offsets) == 4
    offset = offsets[int(point[-1])] if point.startswith('submit-') and point[-1].isdigit() else None
    def trace(frame, event, arg):
        if frame.f_code is windeadman.Watchdog.submit_key.__code__:
            frame.f_trace_opcodes = True
            if event == 'opcode' and frame.f_lasti == offset and not interrupted:
                interrupt()
        elif (frame.f_code is windeadman.Watchdog.armed.fget.__code__
              and frame.f_back.f_code is windeadman.Watchdog.submit_key.__code__
              and event == 'return' and point == 'armed-return' and not interrupted):
            interrupt()
        return trace
    original = owner.ptt.submit
    def submit(on, generation):
        if on and point == 'submit-entry':
            interrupt()
        if on:
            assert watchdog._word.value != 0, 'signal disarmed native protection before ON'
        result = original(on, generation)
        if on and point == 'submit-return':
            interrupt()
        return result
    monkeypatch.setattr(owner.ptt, 'submit', submit)
    prior_signal, prior_trace = signal.signal(signal.SIGTERM, handler), sys.gettrace()
    try:
        sys.settrace(trace)
        with pytest.raises(rig.RigError, match='deadman'):
            owner.key(centred(7100000, 500), why='signal fixture', duration_s=.01)
    finally:
        sys.settrace(prior_trace)
        signal.signal(signal.SIGTERM, prior_signal)
    assert interrupted == [threading.get_ident()]
    assert not owner.keyed
    edges = [event[0] for event in events if event[0] in ('ON', 'OFF')]
    assert edges in (['OFF'], ['ON', 'OFF'])
    # A deferred cancellation retains its backstop through OFF; ordinary
    # cancellation after submission/cleanup must still work.
    assert watchdog._word.value != 0
    watchdog.cancel()
    assert watchdog._word.value == 0


@pytest.mark.parametrize('cancel', ['cancel', 'arm-zero', 'reschedule-zero'])
def test_cat_signal_cancellation_at_every_admission_opcode(protected_cat, monkeypatch, cancel):
    owner, watchdog, events = protected_cat
    offsets, collecting = [], False
    def probe():
        nonlocal collecting
        collecting = False
    def record(frame, event, arg):
        nonlocal collecting
        if frame.f_code is windeadman.Watchdog.submit_key.__code__:
            frame.f_trace_opcodes = True
            if event == 'opcode' and collecting:
                offsets.append(frame.f_lasti)
        elif (frame.f_code is windeadman.Watchdog.armed.fget.__code__
              and frame.f_back.f_code is windeadman.Watchdog.submit_key.__code__
              and event == 'return'):
            # Admission only: the closing check samples armed again after submit.
            collecting = not offsets
        return record
    prior_trace = sys.gettrace()
    try:
        sys.settrace(record)
        watchdog.submit_key(probe)
    finally:
        sys.settrace(prior_trace)
    assert offsets
    for offset in offsets:
        watchdog.arm(60)
        events.clear()
        interrupted = []
        def handler(signum, frame):
            interrupted.append(threading.get_ident())
            if cancel == 'cancel':
                watchdog.cancel()
            elif cancel == 'arm-zero':
                watchdog.arm(0)
            else:
                watchdog.reschedule(0)
        def trace(frame, event, arg):
            if frame.f_code is windeadman.Watchdog.submit_key.__code__:
                frame.f_trace_opcodes = True
                if event == 'opcode' and frame.f_lasti == offset and not interrupted:
                    signal.raise_signal(signal.SIGTERM)
            return trace
        original = owner.ptt.submit
        def submit(on, generation):
            assert watchdog._word.value != 0, ('unprotected submission', offset, on)
            return original(on, generation)
        with monkeypatch.context() as patcher:
            patcher.setattr(owner.ptt, 'submit', submit)
            prior_signal = signal.signal(signal.SIGTERM, handler)
            try:
                sys.settrace(trace)
                with pytest.raises(rig.RigError, match='deadman'):
                    owner.key(centred(7100000, 500), why='opcode fixture', duration_s=.01)
            finally:
                sys.settrace(prior_trace)
                signal.signal(signal.SIGTERM, prior_signal)
                # Restore the submit wrapper before fixture teardown, including
                # a baseline failure where cancellation has already disarmed.
                patcher.undo()
        assert interrupted == [threading.get_ident()], offset
        assert not owner.keyed, offset
        edges = [event[0] for event in events if event[0] in ('ON', 'OFF')]
        assert edges in (['OFF'], ['ON', 'OFF']), (offset, edges)
        assert watchdog._word.value != 0
        watchdog.cancel()
        assert watchdog._word.value == 0


@pytest.mark.parametrize('vid,pid', [(None, None), (None, 0xea70), (0x10c4, None)])
@pytest.mark.parametrize('role', ['cat', 'ptt'])
def test_missing_usb_identity_refuses_role_before_open(endpoint, monkeypatch, vid, pid, role):
    name, events = endpoint
    monkeypatch.setattr(list_ports, 'comports', lambda: [
        NS(device=name, vid=vid, pid=pid, serial_number=None, location=None, interface=None)])
    if role == 'ptt':
        with pytest.raises(ptt.PttError, match='identity'):
            ptt.RtsPtt(name).open()
    else:
        transport = cat.SerialTransport(name, serial_factory=lambda **kw: events.append('factory'))
        try:
            with pytest.raises(rig.RigError, match='identity'):
                transport.open()
        finally:
            transport.close()
    assert events == []


def test_rigctld_tcp_port_is_not_a_serial_role(endpoint, monkeypatch):
    from hfmodem.tests.core.test_ptt_windows import MemoryCat
    name, events = endpoint
    driver = cat.RigctldCat(port=4532)
    for method in ('open', 'identify', 'freq', 'ptt_state', 'sole_ptt_owner'):
        monkeypatch.setattr(driver, method, getattr(MemoryCat(), method))
    driver.cache_free = True
    monkeypatch.setattr(driver, 'mode', lambda: NS(mode='USB'))
    held = ptt.RtsPtt(name)
    owner = rig.Rig(model='generic', cat=driver, ptt=held,
                    profile=Unregulated(because='emulated TCP CAT and serial PTT'),
                    control=Control.LOCAL, transmit=True)
    try:
        held.open()
        report = owner.arm(prove_ptt=False)
        assert report.ptt_owner_checked and not owner.keyed
        assert not any(isinstance(event, tuple) and event[-1] is True for event in events)
    finally:
        held.release()


@pytest.mark.parametrize('stage', ['arm', 'permit', 'key'])
@pytest.mark.parametrize('fault', ['different-parent', 'missing-parent', 'swapped'])
def test_core_checks_usb_pair_on_every_admission(endpoint, monkeypatch, stage, fault):
    name, events = endpoint
    cat_name = name + '-cat'
    cat_device, ptt_device = identity(cat_name, 0), identity(name, 1)
    if fault == 'swapped':
        cat_device.location, ptt_device.location = ptt_device.location, cat_device.location
    else:
        ptt_device.serial_number = None if fault == 'missing-parent' else 'other-parent'
    monkeypatch.setattr(list_ports, 'comports', lambda: [cat_device, ptt_device])
    driver = cat.SerialTransport(cat_name)
    def opened():
        raise rig.RigError('emulated CAT reached')
    monkeypatch.setattr(driver, 'open', opened)
    owner = rig.Rig(model='generic', cat=driver, ptt=ptt.RtsPtt(name),
                    profile=Unregulated(because='emulated core role admission'),
                    control=Control.LOCAL, transmit=True)
    emission = centred(7100000, 500)
    with pytest.raises(rig.RigError, match='role'):
        if stage == 'arm':
            owner.arm(prove_ptt=False)
        elif stage == 'permit':
            owner.permit(emission)
        else:
            owner.key(emission, why='fixture', duration_s=.01)
    assert events == []
