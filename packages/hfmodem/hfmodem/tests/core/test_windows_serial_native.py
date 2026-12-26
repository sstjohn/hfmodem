# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Contained native children; emulated serial calls, no physical endpoints."""
import os
import subprocess
import sys
import time

import pytest

pytestmark = nt_only = pytest.mark.skipif(os.name != 'nt', reason='native Windows serial supervision')

PRELUDE = '''
from tools.windows_contract.probe import install_audio_barrier
install_audio_barrier()
import ctypes, os, signal, sys, threading, time
sys.path.insert(0, 'tools')
from hfmodem.core import posix, rig, windeadman, winproc
assert posix._windows_deadman.native
import serial
def forbidden(*args, **kwargs):
    raise AssertionError('real serial open forbidden')
serial.Serial.open = forbidden
'''


def run_child(source, *, timeout=15, stderr_contains=None, stderr_allowed=()):
    from hfhost.lifecycle import spawn_child
    child = spawn_child([sys.executable, '-c', PRELUDE + source],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        stdin=subprocess.DEVNULL)
    try:
        out, err = child.proc.communicate(timeout=timeout)
        code = child.proc.returncode
        result = child.stop(0, 5)
        assert child.retired
        assert not result.ptt_confirmed  # process death is never physical unkey proof
        if stderr_contains is None:
            assert all(line in stderr_allowed for line in err.decode().splitlines()), err.decode(errors='replace')
        else:
            assert stderr_contains in err.decode(), err
        return code, out.decode()
    finally:
        child.stop(0, 5)


@pytest.mark.parametrize('mode', ['blocked-clear', 'gil', 'finalizing', 'cancel'])
def test_deadman_contains_serial_fault_child(mode):
    source = f'''
mode = {mode!r}
def clear(handle, operation):
    print('CLEAR', operation, flush=True)
    time.sleep(60)
windeadman._escape = clear
# An emulated handle is never passed to a native serial API.
windeadman._handles = ((object(), 123),)
class Finalizer:
    def __del__(self, api=ctypes.PyDLL('kernel32'), write=os.write,
                finalizing=sys.is_finalizing):
        write(1, ('FINALIZING ' + str(finalizing()) + '\\n').encode())
        api.Sleep(60000)
if mode == 'finalizing':
    import gc
    gc.disable()
    finalizer = Finalizer()
    finalizer.cycle = finalizer
    del finalizer
started = time.perf_counter()
rig.arm_deadman(.05)
print('ARMED', started, flush=True)
if mode == 'cancel':
    posix.cancel_itimer()
    time.sleep(.5)
    print('CANCELLED', flush=True)
elif mode == 'gil':
    ctypes.PyDLL('kernel32').Sleep(60000)
elif mode != 'finalizing':
    time.sleep(60)
'''
    code, output = run_child(source)
    start = float(output.splitlines()[0].split()[1])
    elapsed = time.perf_counter() - start
    if mode == 'cancel':
        assert code == 0 and 'CANCELLED' in output and 'CLEAR' not in output
    else:
        assert code == 1
        assert .05 <= elapsed < 1.02
        if mode == 'blocked-clear':
            assert 'CLEAR 4' in output and elapsed >= .1
        else:
            assert elapsed >= .3 - .016
            assert 'CLEAR' not in output
        if mode == 'finalizing':
            assert 'FINALIZING True' in output


@pytest.mark.parametrize('mode', ['gil', 'python', 'late', 'closed', 'off', 'rearm', 'busy', 'stuck', 'stderr-full', 'inflight'])
def test_rigctld_expiry_sends_off_to_independent_ptt_owner(mode):
    import socket
    import socketserver
    import threading
    commands, connections = [], []
    class Endpoint(socketserver.StreamRequestHandler):
        def handle(self):
            connections.append(self.request)
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            try:
                for line in self.rfile:
                    commands.append(line)
                    self.wfile.write(b'RPRT 0\n')
                    self.wfile.flush()
            except ConnectionError:
                return  # expiry may terminate the client after OFF send
    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True
    with Server(('127.0.0.1', 0), Endpoint) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            code, output = run_child(f'''
from hfhost.rig import Rig
if {mode!r} == 'stderr-full':
    # Fill an anonymous synchronous pipe and prove one further byte blocks.
    # Neither its read handle nor the parent's ordinary stderr is drained into
    # this pipe. Bind the new native backstop to this exact stderr handle.
    kernel = ctypes.WinDLL('kernel32')
    kernel.CreatePipe.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint32]
    kernel.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    kernel.SetStdHandle.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    reader, writer = ctypes.c_void_p(), ctypes.c_void_p()
    assert kernel.CreatePipe(ctypes.byref(reader), ctypes.byref(writer), None, 4096)
    written = ctypes.c_uint32()
    assert kernel.WriteFile(writer, b'x' * 4096, 4096, ctypes.byref(written), None)
    assert written.value == 4096
    entered, finished = threading.Event(), threading.Event()
    def blocked_writer():
        entered.set()
        kernel.WriteFile(writer, b'x', 1, ctypes.byref(ctypes.c_uint32()), None)
        finished.set()
    threading.Thread(target=blocked_writer, daemon=True).start()
    assert entered.wait(2)
    time.sleep(.05)
    assert not finished.is_set(), 'stderr pipe was not full'
    assert kernel.SetStdHandle(0xfffffff4, writer)
    posix._windows_deadman = windeadman.Watchdog()
watchdog = posix._windows_deadman
watchdog.arm(.5)
if {mode!r} in ('late', 'rearm') and hasattr(watchdog._backstop, '_page'):
    # Deliberately delay the one native callback past its process grace. OFF
    # must precede TerminateProcess even when no earlier pool tick was serviced.
    kernel = ctypes.WinDLL('kernel32')
    kernel.SetThreadpoolTimer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    kernel.WaitForThreadpoolTimerCallbacks.argtypes = [ctypes.c_void_p, ctypes.c_int]
    kernel.SetThreadpoolTimer(watchdog._backstop._timer, None, 0, 0)
    kernel.WaitForThreadpoolTimerCallbacks(watchdog._backstop._timer, True)
held = Rig(host='127.0.0.1', port={server.server_address[1]}, key_policy=posix)
if {mode!r} in ('busy', 'stuck', 'stderr-full', 'inflight'):
    # A real loopback send accepts ON; its native caller is then suspended
    # before returning to _rig_send_thunk and releasing that stream's lock.
    off = watchdog.protect_rigctld(held.host, held.port, held.timeout_s)
    watchdog.protect_rigctld = lambda *args: off
    kernel = ctypes.WinDLL('kernel32')
    kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    kernel.VirtualAlloc.restype = ctypes.c_void_p
    def executable(code):
        page = kernel.VirtualAlloc(None, 4096, 0x3000, 0x40)
        assert page
        ctypes.memmove(page, code, len(code))
        return page
    imm = lambda n: n.to_bytes(8, 'little')
    send = ctypes.cast(ctypes.WinDLL('ws2_32').send, ctypes.c_void_p).value
    sleep = ctypes.cast(kernel.Sleep, ctypes.c_void_p).value
    delay = 900 if {mode!r} == 'busy' else 60000
    suspended_send = executable(bytes.fromhex('53 48 83 ec 20 48 b8') + imm(send)
        + bytes.fromhex('ff d0 89 c3 b9') + delay.to_bytes(4, 'little')
        + bytes.fromhex('48 b8') + imm(sleep) + bytes.fromhex('ff d0 89 d8 48 83 c4 20 5b c3'))
    sending = executable(windeadman._rig_send_thunk(
        off._socket, suspended_send, off._cursor_page, sleep, on=True))
    undo = off._off_page
    if {mode!r} == 'inflight':
        # Suspend after native admission but before entering the send lock.
        # Expiry can send OFF, then this ON resumes after the deadline.
        # Delay rollback too: an OFF written while the count is nonzero must
        # never authorize process termination at deadline + 250 ms.
        def delayed(target, milliseconds):
            return executable(bytes.fromhex('51 52 41 50 41 51 48 83 ec 28 b9')
                + milliseconds.to_bytes(4, 'little') + bytes.fromhex('48 b8') + imm(sleep)
                + bytes.fromhex('ff d0 48 83 c4 28 41 59 41 58 5a 59 48 b8')
                + imm(target) + bytes.fromhex('ff e0'))
        sending = delayed(off._send_page, 700)
        undo = delayed(off._off_page, 900)
    _, off._key = windeadman._key_gate(kernel, target=sending, permit=watchdog._permit,
        arguments=(ctypes.c_size_t, ctypes.c_char_p, ctypes.c_int, ctypes.c_int),
        committed=ctypes.addressof(watchdog._backstop.committed),
        inflight=ctypes.addressof(off._inflight), undo=undo)
    print('SENDING', time.perf_counter(), flush=True)
try:
    held.ptt(True)
except (OSError, RuntimeError):
    if {mode!r} not in ('busy', 'inflight'):
        raise
    ctypes.PyDLL('kernel32').Sleep(60000)
print('KEYED', flush=True)
if {mode!r} == 'rearm' and getattr(held, '_ptt_off', None) is not None:
    off = held._ptt_off
    fire = off.fire
    def rearm_during_committed_expiry():
        watchdog.arm(60)
        ctypes.WinDLL('kernel32').Sleep(30)  # let the shared tick catch precise time
        ctypes.WINFUNCTYPE(None)(watchdog._backstop._page)()
        fire()
    off.fire = rearm_during_committed_expiry
if {mode!r} == 'closed':
    held.close()  # Client EOF must leave independent native OFF protection.
if {mode!r} == 'off':
    held.ptt(False)
    assert not getattr(watchdog, '_rigctld_off', ())
    assert not any(getattr(watchdog._backstop, 'off_slots', ()))
    watchdog.cancel()
    assert watchdog._word.value == 0
    held.close()
    time.sleep(.7)
    raise SystemExit(0)
if {mode!r} == 'late' and hasattr(watchdog._backstop, '_page'):
    ctypes.PyDLL('kernel32').Sleep(900)
    ctypes.PYFUNCTYPE(None)(watchdog._backstop._page)()
{'time.sleep(60)' if mode in ('python', 'rearm') else 'ctypes.PyDLL("kernel32").Sleep(60000)'}
''', stderr_allowed=('hfmodem: native rigctld OFF dispatch unconfirmed; retrying until termination',)
                    if mode in ('busy', 'stuck', 'stderr-full', 'inflight') else ())
            if mode in ('busy', 'stuck', 'stderr-full', 'inflight'):
                assert code == 1 and output.startswith('SENDING ')
                elapsed = time.perf_counter() - float(output.split()[1])
                assert (.9 if mode == 'busy' else 1.6 if mode == 'inflight' else 2.5 - .016) <= elapsed < 4
            else:
                assert code == (0 if mode == 'off' else 1) and output.strip() == 'KEYED'
            if mode in ('stuck', 'stderr-full'):
                assert commands == [b'T 1\n'], 'hard ceiling cannot invent an OFF receipt'
                assert len(connections) == 1
                return
            limit = time.monotonic() + 1
            while b'T 0\n' not in commands and time.monotonic() < limit:
                time.sleep(.01)
            if mode == 'inflight':
                assert commands[0] == b'T 0\n', 'expiry did not run before resumed ON'
                assert commands.count(b'T 1\n') == 1
                assert commands[-1] == b'T 0\n', 'termination left the independent endpoint keyed'
                assert all(command in (b'T 0\n', b'T 1\n') for command in commands)
            elif mode == 'busy':
                # The expiry tick and late-key rollback can both send OFF.
                # Scheduling determines whether one or both reach the wire
                # before termination. At least one complete OFF is required;
                # every subsequent command must also be OFF.
                assert commands[0] == b'T 1\n' and len(commands) >= 2
                assert all(command == b'T 0\n' for command in commands[1:])
            else:
                assert commands == [b'T 1\n', b'T 0\n'], 'client EOF does not unkey an independent rigctld'
            assert len(connections) == 1, 'ON and OFF must share the native-owned stream'
        finally:
            server.shutdown()
            thread.join(2)


def test_recovery_rearms_original_native_deadman_from_dispatcher():
    code, output = run_child('''
import rig_client
from hfmodem.core.x6100_pc import X6100PcCat
owner = X6100PcCat('emulated-endpoint', voice_max_key_s=60)
client = rig_client.Rig.__new__(rig_client.Rig)
client.cat = owner
client.released_low, client._cat_closed = None, False
watchdog = posix._windows_deadman
word = watchdog._word
client._arm_deadman()
first = word.value
seen = []
def recover(deadline):
    assert posix._windows_deadman is watchdog and watchdog._word is word
    assert word.value > first
    seen.append('OFF')
    return 'emulated recovery OFF; RF unknown'
owner._recover = recover
errors = []
def work():
    try:
        time.sleep(.03)
        assert 'RF unknown' in owner.fatal_cleanup()
    except BaseException as exc:
        errors.append(exc)
thread = threading.Thread(target=work)
thread.start()
thread.join(5)
posix.cancel_itimer()
assert not thread.is_alive() and not errors, errors
assert seen == ['OFF']
print('RECOVERY', flush=True)
''')
    assert code == 0 and output.strip() == 'RECOVERY'


@pytest.mark.parametrize('status,expected', [('default', 8), ('integer', 7), ('callable', 6)])
def test_settled_and_explicit_deadman_status(status, expected):
    code, output = run_child(f'''
rig._settled = (8, None)
status = {status!r}
options = {{}} if status == 'default' else {{'status': 7 if status == 'integer' else lambda: 6}}
rig.arm_deadman(.05, **options)
print('STATUS', flush=True)
time.sleep(60)
''')
    assert code == expected and output.strip() == 'STATUS'


def test_repeated_stop_preserves_line_low_and_failure_status():
    code, output = run_child('''
import rig_client
from types import SimpleNamespace
from hfmodem.core import ptt, serialline
from serial.tools import list_ports
endpoint = 'emulated-line'
class Port:
    _port_handle = 123
    def __init__(self, **kwargs): pass
    def open(self): pass
    def close(self): pass
serial.Serial = Port
list_ports.comports = lambda: [SimpleNamespace(device=endpoint, vid=0x0403, pid=0x6001)]
ptt.require_char_device = lambda port: None
state = {'rts': False, 'dtr': False}
serialline.drive = lambda ser, line, on: state.update({line: on})
serialline.read_outputs = lambda *args: int(state['dtr']) | (int(state['rts']) << 1)
windeadman._escape = lambda handle, op: None
held = ptt.RtsPtt(endpoint)
held.open()
held.assert_(True)  # Emulated memory state only.
client = rig_client.Rig.__new__(rig_client.Rig)
client.cat = None
client._panicked = False
client._no_tx = threading.Event()
def unkey(why):
    held.release()
    assert held.released_low and state == {'rts': False, 'dtr': False}
    print('LOW', flush=True)
    signal.raise_signal(signal.SIGTERM)
client.unkey_hard = unkey
signal.signal(signal.SIGTERM, lambda signum, frame: client.panic('native stop'))
winproc.install_channels()
entry = winproc.open(os.getpid())
try:
    assert winproc.notify('stop', entry)
finally:
    entry.close()
while True:
    time.sleep(.01)
''')
    assert code == 1 and output.strip() == 'LOW'


@pytest.mark.parametrize('exit_path', ['signal', 'second_signal', 'deadman'])
@pytest.mark.parametrize('cleanup,expected', [
    ('pending_off', 8), ('accepted_off', 8), ('closed', 1), ('close_failed', 8),
    ('closed_during_panic', 1), ('disarmed', 1)])
def test_cat_panic_child_status(exit_path, cleanup, expected):
    code, output = run_child(f'''
import rig_client
from hfmodem.tests.core.windows_serial_fixture import Owner
exit_path, cleanup = {exit_path!r}, {cleanup!r}
owner = Owner([])
owner.fatal_cleanup_budget_s = 0
client = rig_client.Rig(None, True, lambda text: None, cat=owner)
rig_client._install_unkey_handlers(client)
assert client.key(True)
assert posix._windows_deadman.armed
assert client.cat_on_submitted
print('EMULATED', flush=True)
if cleanup == 'pending_off':
    owner._line.off_delay = 10
else:
    assert client.key(False)
if cleanup == 'close_failed':
    def close():
        raise OSError('emulated close failed')
    owner.close = close
if cleanup in ('closed', 'close_failed'):
    try:
        client.shutdown()
    except OSError:
        pass
if cleanup == 'disarmed':
    client.armed = False
original = client.unkey_hard
if exit_path in ('second_signal', 'deadman'):
    rig_client._DEADMAN_S = .1
    def unkey(why):
        if cleanup == 'closed_during_panic':
            original(why)
            client.unkey_hard = original
            client.shutdown()
        if exit_path == 'second_signal':
            signal.raise_signal(signal.SIGTERM)
        else:
            time.sleep(60)
    client.unkey_hard = unkey
elif cleanup == 'closed_during_panic':
    def unkey(why):
        original(why)
        client.unkey_hard = original
        client.shutdown()
    client.unkey_hard = unkey
winproc.install_channels()
entry = winproc.open(os.getpid())
try:
    assert winproc.notify('stop', entry)
finally:
    entry.close()
while True:
    time.sleep(.01)
''', stderr_contains=('OSError: emulated close failed'
                       if cleanup == 'close_failed' and exit_path == 'signal' else
                       'hfmodem: stop deadline expired\n'
                       if cleanup == 'pending_off' and exit_path == 'signal' else None))
    assert 'EMULATED' in output
    assert code == expected


@pytest.mark.parametrize('state', ['disarmed', 'cancelled', 'stop-only', 'armed-gil'])
def test_native_key_joins_or_arms_a_deadline_but_never_a_stop(state):
    code, output = run_child(f'''
from types import SimpleNamespace
from hfmodem.core import ptt, serialline
state = {state!r}
watchdog = posix._windows_deadman
assert watchdog._word.value == 0
held = ptt.RtsPtt('emulated-deadline-line')
held._serial = SimpleNamespace()
edges = []
serialline.drive = lambda ser, line, on: edges.append(on)
if state == 'cancelled':
    watchdog.arm(60)
    watchdog.cancel()
elif state == 'stop-only':
    watchdog.stop(60)
elif state == 'armed-gil':
    watchdog.arm(.05)
try:
    held.assert_(True)
except ptt.PttError as exc:
    assert state == 'stop-only' and 'armed' in str(exc), str(exc)
    assert not edges
    held.assert_(False)
    assert edges == [False]
    print('REFUSED', flush=True)
else:
    assert state != 'stop-only', 'unprotected emulated ON accepted'
    assert edges == [True] and watchdog.armed
    if state != 'armed-gil':
        assert 59 < watchdog.left() <= 60
        print('LENT', flush=True)
        raise SystemExit(0)
    print('ARMED', time.perf_counter(), flush=True)
    ctypes.PyDLL('kernel32').Sleep(60000)
''')
    if state == 'armed-gil':
        assert code == 1 and output.startswith('ARMED ')
        assert .3 - .016 <= time.perf_counter() - float(output.split()[1]) < 1.02
    else:
        assert code == 0 and output.strip() == ('REFUSED' if state == 'stop-only' else 'LENT')


@pytest.mark.parametrize('mode', ['close', 'context', 'exit', 'abandoned-exit', 'shared-exit', 'refused-exit', 'lost-exit', 'superseded'])
def test_rigctld_orderly_shutdown_confirms_off(mode):
    import socketserver
    import threading
    streams, acknowledgements = [], []
    class Endpoint(socketserver.StreamRequestHandler):
        def handle(self):
            stream = []
            index = len(streams)
            streams.append(stream)
            try:
                for line in self.rfile:
                    stream.append(line)
                    if mode == 'lost-exit' and line == b'T 0\n':
                        continue
                    if line == b'T 0\n':
                        time.sleep(.08)  # close must wait for acknowledgement
                    refused = mode == 'refused-exit' and index == 0 and line == b'T 0\n'
                    self.wfile.write(b'RPRT -1\n' if refused else b'RPRT 0\n')
                    self.wfile.flush()
                    if line == b'T 0\n' and not refused:
                        acknowledgements.append(stream)
            except ConnectionError:
                pass
    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
    with Server(('127.0.0.1', 0), Endpoint) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            code, output = run_child(f'''
from hfhost.rig import Rig
watchdog = posix._windows_deadman
held = Rig(host='127.0.0.1', port={server.server_address[1]}, key_policy=posix)
held.ptt(True)
if {mode!r} in ('shared-exit', 'refused-exit'):
    other = Rig(host=held.host, port=held.port, key_policy=posix)
    other.ptt(True)
if {mode!r} == 'abandoned-exit':
    import gc
    del held
    gc.collect()
if {mode!r} == 'superseded':
    old = watchdog._word.value
    entered, resume = threading.Event(), threading.Event()
    real_clock = watchdog._clock
    def clock():
        if threading.current_thread() is watchdog.thread and not entered.is_set():
            entered.set()
            assert resume.wait(5)
            return old + 1
        return real_clock()
    watchdog._clock = clock
    assert entered.wait(5)
    watchdog.arm(120)
    resume.set()
    time.sleep(.15)
    print('LATCH', watchdog._fired, watchdog.expired, watchdog._backstop.committed.value, flush=True)
    # Avoid a baseline's false expired latch blocking test retirement.
    watchdog._fired = None
if {mode!r} in ('close', 'context'):
    started = time.perf_counter()
    held.close() if {mode!r} == 'close' else held.__exit__(None, None, None)
    print('CLOSED', time.perf_counter() - started, flush=True)
print('RETURNING', time.perf_counter(), flush=True)
''', stderr_allowed=('hfmodem: stop deadline expired',) if mode in ('refused-exit', 'lost-exit') else ())
            assert code == (1 if mode in ('refused-exit', 'lost-exit') else 0), output
            if mode in ('close', 'context'):
                assert float(output.splitlines()[0].split()[1]) >= .07, 'close returned before OFF reply'
            if mode == 'superseded':
                assert 'LATCH None False 0' in output, output
            if mode in ('refused-exit', 'lost-exit'):
                elapsed = time.perf_counter() - float(output.splitlines()[-1].split()[1])
                assert (.15 if mode == 'refused-exit' else 2) <= elapsed < 3, 'failed orderly OFF escaped the existing native ceiling'
            expected = 2 if mode in ('shared-exit', 'refused-exit') else 1
            assert len(streams) == expected
            assert all(stream[0] == b'T 1\n' and stream[-1] == b'T 0\n' for stream in streams), streams
            assert len(acknowledgements) == (0 if mode == 'lost-exit' else 1 if mode == 'refused-exit' else expected)
        finally:
            server.shutdown()
            worker.join(2)


@pytest.mark.parametrize('error', ['KeyboardInterrupt', 'SystemExit', 'RuntimeError', 'OSError'])
def test_rigctld_interrupted_reply_cannot_retire_keyed_protection(error):
    import socketserver
    import threading
    commands, state = [], dict(on=0, refused=False, keyed=False)
    class Endpoint(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                commands.append(line)
                if line == b'T 1\n':
                    state['on'] += 1
                    state['keyed'] = True
                refused = line == b'T 0\n' and state['on'] == 2 and not state['refused']
                if refused:
                    state['refused'] = True
                elif line == b'T 0\n':
                    state['keyed'] = False
                if line == b'+t \n':
                    answer = b'get_ptt:\nPTT: ' + str(int(state['keyed'])).encode() + b'\nRPRT 0\n'
                else:
                    answer = b'RPRT -1\n' if refused else b'RPRT 0\n'
                self.wfile.write(answer)
                self.wfile.flush()
    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
    with Server(('127.0.0.1', 0), Endpoint) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            code, output = run_child(f'''
import socket
from hfhost.rig import Rig, RigError
held = Rig(host='127.0.0.1', port={server.server_address[1]}, key_policy=posix)
real_socket = socket.socket
interrupted = [False]
class Borrowed:
    def __init__(self, **kwargs):
        self.raw = real_socket(**kwargs)
    def __getattr__(self, name):
        return getattr(self.raw, name)
    def recv(self, size):
        if not interrupted[0]:
            interrupted[0] = True
            raise {error}('emulated interrupted ON reply')
        return self.raw.recv(size)
def socket_factory(*args, **kwargs):
    return Borrowed(**kwargs) if 'fileno' in kwargs else real_socket(*args, **kwargs)
socket.socket = socket_factory
try:
    try:
        held.ptt(True)
    except ({error}, RigError):
        pass
    else:
        raise AssertionError('ON interruption disappeared')
finally:
    socket.socket = real_socket
held.ptt(True)
try:
    held.close()
except RigError:
    pass
else:
    raise AssertionError('stale acknowledgement retired protection while endpoint remained keyed')
assert held._ptt_off is not None and held._ptt_deadline is not None
assert posix._windows_deadman._word.value != 0
held.close()
assert held._ptt_off is None and held._ptt_deadline is None
assert posix._windows_deadman._word.value == 0
print('RETAINED UNTIL FRESH OFF', flush=True)
''')
            assert code == 0 and output.strip() == 'RETAINED UNTIL FRESH OFF', output
            assert state['refused'] and not state['keyed']
            assert b'+t \n' in commands, commands
            assert commands[-1] == b'T 0\n'
        finally:
            server.shutdown()
            worker.join(2)
