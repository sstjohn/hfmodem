# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout, redirect_stderr
import io
import os
import signal
import subprocess
import sys
import threading
import time

from hfhost.lifecycle import on_windows_worker
from hfmodem.core import claim as hardware
from hfmodem.core import coexist, posix
from hfmodem.core.native import NativeChild, REAP_GRACE_S
from hfmodem.core.progress import elapsed
from hfmodem.core.rigs import CAT_BACKENDS
from hfmodem.shrike import p4c2generated
from hfmodem.station import client as station_client, handover

from . import logbook, operator, roster, station

ADMISSION_TIMEOUT_S = 30.0
_local = threading.local()
_descriptor_lock = threading.RLock()
#: The stops a run of several calls has been sent, while `noting_stops` is in force.
_stops = None


def exit_code(error):
    """Keep the station client's public statuses at every console boundary."""
    if isinstance(error, station_client.ClientError):
        return error.exit_code
    if isinstance(error, hardware.ClaimBusy):
        return station_client.wire.EXIT_CLAIMED
    return 2


def attach(station_file=None):
    from . import capability
    client = capability.attached(station_file or operator.station_file())
    if client is not None:
        return client
    p4c2generated.prepare()
    return station_client.attach(station_file or operator.station_file(),
                                 data_root=operator.data_root())


def own(station_file=None, *, receive=False):
    return attach(station_file).own(receive=receive)


@contextmanager
def release_confirmation():
    """An accepted handoff applies to this campaign, including later arms."""
    previous = getattr(_local, 'confirmed_releases', None)
    _local.confirmed_releases = set()
    try:
        yield
    finally:
        _local.confirmed_releases = previous


def release(station_file=None, *, timeout=45.0, confirm=None, resume=True):
    # A session needs no console: this never starts one solely to ask it for the radio.
    station_file = station_file or operator.station_file()
    ask = confirm or handover.ask
    confirmed = getattr(_local, 'confirmed_releases', None)
    key = str(station_file)

    def accepted(snapshot):
        if confirmed is not None and key in confirmed:
            return True
        try:
            yes = ask(snapshot)
        except EOFError:
            raise RuntimeError('station release declined: no input; nothing claimed') from None
        if yes and confirmed is not None:
            confirmed.add(key)
        return yes

    return handover.hand_over(station_file, timeout=timeout, confirm=accepted, resume=resume)


def _stop(signum, frame):
    _stops.append(signum)
    if len(_stops) == 1:
        raise stop_of(signum)


def stop_of(signum):
    """A stop as an exception. It names its signal unless that was Ctrl-C's."""
    return KeyboardInterrupt() if signum == signal.SIGINT else KeyboardInterrupt(signum)


def noting():
    return _stops is not None


def stopped():
    return bool(_stops)


@contextmanager
def noting_stops():
    """Yield the stops sent during a run of several calls, for the run to end on.

    The first one interrupts, or is only noted where a teardown is under way.
    Any later one is only noted, so none can cut a teardown short.
    """
    global _stops
    if threading.current_thread() is not threading.main_thread() or _stops is not None:
        yield [] if _stops is None else _stops
        return
    _stops = noted = []
    previous = {sig: signal.signal(sig, _stop)
                for sig in (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)}
    try:
        yield noted
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _stops = None


def _mask(how):
    """Block or unblock what a terminal sends its whole process group.

    A teardown's own children inherit this thread's mask, so they do not die of it.
    """
    if hasattr(signal, 'pthread_sigmask'):
        signal.pthread_sigmask(how, [signal.SIGINT, posix.SIGHUP])


@contextmanager
def _teardown():
    """`uninterrupted` within `noting_stops`."""
    held = signal.pthread_sigmask(signal.SIG_BLOCK, []) if hasattr(signal, 'pthread_sigmask') else ()
    previous = {sig: signal.signal(sig, lambda signum, frame: _stops.append(signum))
                for sig in (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)}
    _mask(getattr(signal, 'SIG_BLOCK', None))
    try:
        yield
    finally:
        if signal.SIGINT not in held:
            _mask(getattr(signal, 'SIG_UNBLOCK', None))     # delivers what waited, to be noted
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def interruptible():
    """Let an interrupt end one wait inside a teardown."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.signal(signal.SIGINT, signal.default_int_handler if _stops is None else _stop)
    try:
        if _stops is not None:
            _mask(getattr(signal, 'SIG_UNBLOCK', None))
        yield
    finally:
        if _stops is not None:
            _mask(getattr(signal, 'SIG_BLOCK', None))
        signal.signal(signal.SIGINT, previous)


@contextmanager
def uninterrupted():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    if _stops is not None:
        with _teardown():
            yield
        return
    previous = {sig: signal.signal(sig, signal.SIG_IGN)
                for sig in (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def defer_interrupts():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    caught = []
    previous = {sig: signal.signal(sig, lambda signum, frame: caught.append(signum))
                for sig in (signal.SIGINT, signal.SIGTERM, posix.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if caught:
        if _stops is not None:
            _stops.extend(caught)
        raise KeyboardInterrupt


@contextmanager
def stopping():
    if threading.current_thread() is not threading.main_thread() or _stops is not None:
        yield
        return
    def stop(signum, frame):
        raise stop_of(signum)
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, posix.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def lease(mode, *, env=None):
    with _descriptor_lock:
        if getattr(_local, 'held', False):
            hardware.inherited(_local.held)
            yield _local.held
            return
        p4c2generated.prepare()
        environment = dict(os.environ, **(env or {}))
        selection = station.resolve_selection(environ=environment)
        release(environment.get('HFMODEM_STATION'))
        cfg = selection._STATION_CONFIG
        devices = hardware.Devices(cat_port=selection.CAT_PORT or None,
            ptt_port=selection.PTT_PORT or None, capture=selection.AUDIO_IN,
            playback=selection.AUDIO_OUT, cat=CAT_BACKENDS[cfg.rig.cat if cfg else selection.RIG_PROFILE.get('cat', 'yaesu')])
        saved = hardware.vacate()
        _local.after_release = []
        acquired = None
        old = os.environ.get('RIG_CLAIMED')
        try:
            if os.name == 'nt':
                from hfmodem.core import winproc
                winproc.declare_grace(45.0)
            acquired = hardware.acquire('console', getattr(mode, 'name', str(mode)), devices=devices)
            if os.name != 'nt' and acquired.fd != 9:
                os.dup2(acquired.fd, 9, inheritable=False)
                hardware.close(acquired)
                acquired = hardware.ClaimDescriptor(9)
            _local.held = acquired
            _local.children = []
            _local.tree = WindowsTree() if os.name == 'nt' else None
            os.environ['RIG_CLAIMED'] = str(hardware.claim_path())
            with stopping():
                yield acquired
        finally:
            with uninterrupted():
                try:
                    if acquired is not None:
                        try:
                            end_children()
                        except BaseException:
                            # Surviving inheritors must keep their possession evidence.
                            hardware.close(acquired)
                            raise
                        else:
                            hardware.release(acquired)
                finally:
                    if getattr(_local, 'tree', None) is not None:
                        _local.tree.close()
                        _local.tree = None
                    _local.held = None
                    _local.children = []
                    if old is None:
                        os.environ.pop('RIG_CLAIMED', None)
                    else:
                        os.environ['RIG_CLAIMED'] = old
                    hardware.restore(saved)
                    actions, _local.after_release = _local.after_release, []
    for action in actions:
        action()


def after_release(action):
    """Campaigns can hold the outer lease across an individual call."""
    if getattr(_local, 'held', None):
        _local.after_release.append(action)
    else:
        action()


def remember(process, *, entry=None):
    child = _remember_process(process, entry=entry)
    if getattr(_local, 'held', False):
        _local.children.append(child)
    return process


@on_windows_worker
def _remember_process(process, *, entry=None):
    started = entry.started if entry is not None else hardware.process_started(process.pid)
    child = NativeChild(process.pid, started,
                        getattr(process, 'stdin', None), getattr(process, 'stdout', None),
                        getattr(process, 'stderr', None), _process=process, _win_entry=entry)
    process._claim_child = child
    coexist.event('child_spawned', pid=child.pid, started=child.started)
    return child


def spawn(descriptor, argv, *, role, handles=None, **options):
    if os.name != 'nt' and role == 'recorder':
        return remember(subprocess.Popen(argv, **options))
    launched = hardware.spawn(descriptor, argv, role=role, handles=handles, **options)
    try:
        return remember(launched.process, entry=launched.child)
    finally:
        if launched.child is not None:
            launched.child.close()


class WindowsTree:
    def __init__(self):
        from hfmodem.core import winproc
        self.lineage = winproc.Lineage()
        self.entries = {}

    def targets(self, roots, *, own=False):
        from hfmodem.core import winproc
        entries, unverified = winproc.pinned(rights=winproc.END)
        for entry in entries:
            if entry.identity in self.entries:
                entry.close()
            else:
                self.entries[entry.identity] = entry
        self.lineage.update(self.entries.values())
        records, unresolved = winproc.live_launches()
        selected = set(roots)
        if own:
            selected.add((os.getpid(), hardware.process_started(os.getpid())))
        while True:
            previous = selected.copy()
            for record in records:
                child = record['child']
                if any((parent['pid'], parent['started']) in selected
                       for parent in winproc.launch_ancestors(record)):
                    selected.add((child['pid'], child['started']))
            for identity in list(selected):
                if identity != (os.getpid(), hardware.process_started(os.getpid())):
                    selected |= self.lineage.descendants(identity)
            if selected == previous:
                break
        selected.discard((os.getpid(), hardware.process_started(os.getpid())))
        missing = {pid for pid, started in selected if pid in unverified | unresolved}
        recorded = {(record['child']['pid'], record['child']['started']) for record in records}
        for identity in (selected & recorded) - self.entries.keys():
            pid, started = identity
            try:
                entry = winproc.open(pid, rights=winproc.END)
            except hardware.ClaimError:
                missing.add(pid)
                continue
            missing.discard(pid)
            if entry is not None:
                if entry.started == started:
                    self.entries[identity] = entry
                else:
                    entry.close()
        if missing:
            raise hardware.ClaimError(f'cannot identify recorded children: {sorted(missing)}')
        # Oldest first: a rigctld ended ahead of the helper that keys through it takes the radio's OFF with it.
        return sorted((self.entries[identity] for identity in selected if identity in self.entries),
                      key=lambda entry: entry.creation)

    def close(self):
        for entry in self.entries.values():
            entry.close()


def _guard(faults):
    """Protection for one stop, decided over every process that stop would end.

    A lifecycle owner is ended with its whole Job, so the question is asked of
    the Job's members, never only of its root. The survivor state is read here
    because the lifecycle worker evaluates the guard on its own thread. A
    record that cannot be read shields nothing and is reported in ``faults``;
    membership that cannot be read (``scope`` None) spares the Job whenever
    anything protected exists at all.
    """
    uncertain = getattr(_local, 'cat_survivors_uncertain', False)
    survivors = {pid for pid, _ in getattr(_local, 'cat_survivors', ())}

    def check(function, *args):
        try:
            return function(*args)
        except BaseException as exc:
            faults.append(exc)

    def protected(scope):
        if uncertain:
            return True
        if scope is None:
            return bool(survivors) or check(_cleanup_owner) is not None
        scope = set(scope)
        return not survivors.isdisjoint(scope) or any([check(cleanup_tree, pid) for pid in scope])

    return protected


def _stop_alone(entry, protected, *, owner_unreached=False):
    """The conservative stop of one process: guard, request, grace, TerminateProcess.

    ``owner_unreached`` says its lifecycle owner, if it has one, could not be
    consulted: the Job's members are then unknown to the guard, and the owner
    is marked unresolved so its claim admits no launch meanwhile.
    """
    if entry is None or (owner_unreached and protected(None)) or protected({entry.pid}):
        return False
    from hfmodem.core import winownership, winproc
    if owner_unreached:
        winownership.block(entry.pid)
    result = winproc.Stopper(entry, reap_grace=REAP_GRACE_S).wait()
    if not result:
        raise hardware.ClaimError(f'child pid {entry.pid} did not terminate: {result.detail}')
    return True


def _end_entry(entry):
    """Stop one recorded process through the ladder that owns it."""
    for child in getattr(_local, 'children', ()):
        if (child.pid, child.started) == entry.identity:
            return end_child(child)
    from hfmodem.core import winownership
    faults = []
    protected = _guard(faults)
    try:
        outcomes = winownership.stop_scopes(REAP_GRACE_S, protected, only={entry.pid})
    except BaseException:
        # Whether an owner was found, reached or stopped is unknown here. The
        # owner operation may still be queued; this process gets its own stop.
        _stop_alone(entry, protected, owner_unreached=True)
        raise
    ended = outcomes[entry.pid] is not False if entry.pid in outcomes else _stop_alone(entry, protected)
    if faults:
        raise faults[0]
    return ended


def _end_recorded(roots, *, allow_cleanup=False, own=False):
    from hfmodem.core import winownership
    tree = getattr(_local, 'tree', None)
    temporary = tree is None
    tree = tree or WindowsTree()
    deadline = time.monotonic() + 45
    settled = False
    faults = []
    guard = _guard(faults)  # Keep the caller's survivor state on the worker too.

    def step(function, *args):
        # No inventory, protection check or stop failure ends the sweep
        # early; the first is raised once every target has had its ladder.
        try:
            return function(*args)
        except BaseException as exc:
            faults.append(exc)

    def spared(pids, only):
        # Decided over everything this pass would end, before it ends
        # anything: the targets, and the whole Job of each owner among them.
        scope = step(winownership.scope, only)
        return guard(None if scope is None else scope | pids)

    def uninventoried():
        # Without an inventory nothing can be shown to be a descendant, so
        # the sweep falls back to what this process itself holds: every
        # lifecycle owner in scope, as one queued operation, and the
        # console's own children.
        only = None if own else {pid for pid, _ in roots}
        children = [child for child in getattr(_local, 'children', ()) if own or child.pid in only]
        from hfhost._lifecycle_worker import worker

        def end_owners():
            # The decision and *every* fallback stop are one queued operation.
            # An abandoned wait cannot run a listed child's stop ahead of the
            # whole-scope decision, or lose an unprotected child's queued stop.
            if spared({child.pid for child in children}, only):
                return False
            outcomes = step(lambda: winownership._stop_scopes(REAP_GRACE_S, guard, only=only)) or {}
            protected = False in outcomes.values()
            for child in children:
                if child.pid in outcomes:
                    step(record_exit, child)
                elif step(end_child, child) is False:
                    protected = True
            return False if protected and not allow_cleanup else None

        return step(lambda: worker.submit(end_owners).result())

    def sweep():
        nonlocal settled
        while True:
            targets = step(lambda: [entry for entry in tree.targets(roots, own=own) if not entry.wait()])
            if targets is None:
                return uninventoried()
            if not targets:
                if settled:
                    return
                settled = True
                continue
            settled = False
            if time.monotonic() >= deadline:
                raise hardware.ClaimError('recorded child tree did not settle within 45 s')
            pids = {entry.pid for entry in targets}
            if spared(pids, pids):
                return False
            if [entry for entry in targets if step(_end_entry, entry) is False]:
                return
            if faults:
                # A target that could not be ended is not retried blind.
                return

    try:
        result = sweep()
    finally:
        if temporary:
            tree.close()
    if faults:
        raise faults[0]
    # Permitting cleanup to remain changes the report, never the stop scope.
    return None if allow_cleanup and result is False else result


def parents():
    done = subprocess.run(['ps', '-axo', 'pid=,ppid='], text=True,
                          capture_output=True, timeout=5, check=True)
    return {int(pid): int(parent) for pid, parent in
            (line.split() for line in done.stdout.splitlines() if line.strip())}


def _cleanup_owner(pid=None):
    """Pid of the live Windows process holding the published cleanup mutex, if any."""
    from hfmodem.core import winclaim, winproc
    data = winclaim.read_record(hardware.mutex_path())
    if not data:
        return None
    published = hardware._parse_line(data, cleanup=True)
    if published is None or pid not in (None, published.pid):
        return None
    if not any(user == published.pid for user, _ in winproc.using(hardware.mutex_path())):
        return None
    with_entry = winproc.open(published.pid)
    if with_entry is None:
        return None
    with with_entry:
        return published.pid if with_entry.started == published.started and not with_entry.wait() else None


def cleanup_tree(pid, *, group=False):
    if os.name == 'nt':
        return _cleanup_owner(pid) == pid
    path = hardware.mutex_path()
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        try:
            rows = hardware.holders(fd, cleanup=True)
        except hardware.ClaimError:
            if not os.pread(fd, 4096, 0):
                return False
            raise
    finally:
        os.close(fd)
    if not rows:
        return False
    ancestry = parents()
    for row in rows:
        if not hardware.process_matches(row.pid, row.started):
            continue
        if group:
            try:
                if os.getpgid(row.pid) == pid:
                    return True
            except ProcessLookupError:
                continue
        seen, current = set(), row.pid
        while current and current not in seen:
            if current == pid:
                return True
            seen.add(current)
            current = ancestry.get(current)
    return False


def end_group(process):
    """Stop a launcher's private session, including children without fd 9."""
    child = process._claim_child
    if os.name == 'nt':
        return _end_recorded({(child.pid, child.started)})
    # Establish the group's identity while its remembered leader is alive;
    # an old pid alone must never authorize signalling a reused process group.
    if not child._alive(refresh_identity=True):
        return
    if getattr(_local, 'cat_survivors_uncertain', False):
        return False
    for pid, started in getattr(_local, 'cat_survivors', ()):
        if hardware.process_matches(pid, started) and os.getpgid(pid) == child.pid:
            return False
    if os.getpgid(child.pid) != child.pid:
        raise hardware.ClaimError(f'pid {child.pid} is not a private process group')
    with uninterrupted():
        for sig in (signal.SIGTERM, signal.SIGKILL):
            # fd-8 offset matching proves cleanup ownership. Check the group as
            # well as ancestry: a dead launcher can leave reparented cleanup.
            if cleanup_tree(child.pid, group=True):
                return False
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                return
            except PermissionError:
                pass    # macOS, until the last of them is reaped
            deadline = time.monotonic() + REAP_GRACE_S
            while time.monotonic() < deadline:
                process.poll()  # Reap the leader before checking its group.
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    return
                except PermissionError:
                    pass
                time.sleep(.05)
        raise hardware.ClaimError(f'process group {child.pid} did not terminate')


def end_child(process, *, interrupt=False):
    """Return True for a live-to-stopped transition, None if already gone, False if protected."""
    child = process if isinstance(process, NativeChild) else process._claim_child
    if os.name == 'nt':
        faults = []
        protected = _guard(faults)
        owner = getattr(child._process, '_hfhost_child', None)
        if owner is None and protected({child.pid}):
            return False
        try:
            was_alive = child.alive()
        except BaseException as exc:
            # An unobservable child is presumed alive and still gets its ladder.
            faults.append(exc)
            was_alive = True
        if owner is None:
            result = child._stop(REAP_GRACE_S)
            if not result:
                raise hardware.ClaimError(f'child pid {child.pid} did not terminate: {result.detail}')
        else:
            from hfmodem.core import winownership
            try:
                outcomes = winownership.stop_scopes(REAP_GRACE_S, protected, only={child.pid}, interrupt=interrupt)
            except BaseException:
                # The guarded Job stop may be queued, finished or never have
                # reached the worker. The root gets its own stop, guards first.
                _stop_alone(child._win_entry, protected, owner_unreached=True)
                raise
            if outcomes.get(child.pid) is False:
                return False
        record_exit(child)
        if faults:
            raise faults[0]
        return True if was_alive else None
    if not child.alive():
        record_exit(child)
        return
    survivors = getattr(_local, 'cat_survivors', ())
    if (getattr(_local, 'cat_survivors_uncertain', False) or
            survivors and (child.pid, child.started) in survivors):
        return False
    with uninterrupted():
        if interrupt:
            child.interrupt()
            if child.wait_gone(REAP_GRACE_S):
                record_exit(child)
                return True
        child.terminate()
        if child.wait_gone(REAP_GRACE_S):
            record_exit(child)
            return True
        if cleanup_tree(child.pid):
            return False
        child.kill()
        if not child.wait_gone(REAP_GRACE_S):
            raise hardware.ClaimError(f'child pid {child.pid} did not terminate')
        record_exit(child)
        return True


@on_windows_worker
def record_exit(child):
    if os.name == 'nt' and child._process is not None:
        from hfmodem.core import winproc
        if child._process.poll() is not None and child._win_entry is not None:
            with winproc._launch_lock:
                record = winproc.read_launch(child._win_entry)
                if record is not None and (record['launcher']['pid'], record['launcher']['started']) == (
                        os.getpid(), hardware.process_started(os.getpid())):
                    winproc.advance_launch(child._win_entry, 'exited')


def wait_cat_survivors(descriptor, timeout):
    deadline = time.monotonic() + timeout
    _local.cat_survivors_uncertain = True
    ancestry = parents()
    ancestors, current = set(), os.getpid()
    while current and current not in ancestors:
        ancestors.add(current)
        current = ancestry.get(current)
    while True:
        rows = hardware.holders(descriptor, deadline=deadline)
        survivors = {(row.pid, row.started) for row in rows if row.pid not in ancestors}
        # A later outer lease sweep must preserve the same OFF survivors too.
        _local.cat_survivors = getattr(_local, 'cat_survivors', set()) | survivors
        _local.cat_survivors_uncertain = False
        if not survivors:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            _local.cat_survivors_uncertain = True
            return False
        time.sleep(min(.05, remaining))
        _local.cat_survivors_uncertain = True


def end_children(*, allow_cleanup=False):
    if os.name == 'nt':
        roots = {(child.pid, child.started) for child in getattr(_local, 'children', ())}
        if _end_recorded(roots, allow_cleanup=allow_cleanup, own=True) is False:
            raise hardware.ClaimError('cleanup still running; not killed')
        return
    for child in getattr(_local, 'children', ()):
        if end_child(child) is False and not allow_cleanup:
            raise hardware.ClaimError(f'cleanup still running in pid {child.pid}; not killed')
    rows = hardware.holders(9)
    if not rows:
        return
    ancestry = parents()
    ancestors, current = set(), os.getpid()
    while current and current not in ancestors:
        ancestors.add(current)
        current = ancestry.get(current)
    for row in rows:
        if row.pid not in ancestors:
            child = NativeChild(row.pid, row.started, None, None, None)
            if end_child(child) is False and not allow_cleanup:
                raise hardware.ClaimError(f'cleanup still running in pid {row.pid}; not killed')


@contextmanager
def launch(descriptor):
    admission = hardware.inherited(descriptor, launch=True)
    try:
        yield admission
    finally:
        admission.failed()


def on_channel(mode, dial, read, *, env):
    """Tune to a dial under a lease and hand `read` the capture device; its exit code and output."""
    from .launch import Failure, Launcher, environment
    stdout, stderr = io.StringIO(), io.StringIO()
    with lease(mode, env=env) as descriptor, launch(descriptor):
        # Process-wide, like the redirects: sound only because a campaign calls this on
        # its main thread between arms, and no thread alive then reads the environment
        # or spawns. It also scopes the Launcher's own writes (HFMODEM_RIG, AUDIO_*, PATH).
        with redirect_stdout(stdout), redirect_stderr(stderr), environment(env):
            try:
                launcher = Launcher()
                launcher.descriptor = descriptor
                launcher.tune_channel(dial)
                # No child owns this capture; keep our admission through its final read.
                code = read(launcher.audio_in)
            except Failure as exc:
                code = exc.code
                print(f'!! {exc}', file=sys.stderr, flush=True)
    return code, stdout.getvalue(), stderr.getvalue()


def assess(mode, dial, emission, bandwidth='', *, env):
    from . import sense
    code, said, trouble = on_channel(mode, dial, lambda device: sense.sense_channel(
        dial, emission, bandwidth, 0, device=device), env=env)
    return subprocess.CompletedProcess([emission, str(dial), str(bandwidth)], code, said, trouble)


def spacing_note(mode, call, now):
    """How long since the last arm at this gateway, and whether it answered.

    Reported, never refused on. The spacing figure is the operator's to weigh,
    not the console's to enforce.
    """
    rule = roster.spacing(mode)
    skipped = []
    history = logbook.records(mode, call=call, skipped=skipped)
    def counted(note):
        if skipped:
            return (note or '  No readable previous arm at this gateway.') + (
                f' {len(skipped)} historical arm(s) skipped (missing or unreadable capture/metadata).')
        return note
    for record in history:
        ended = logbook.moment(record.get('ended_utc') or record['started_utc'])
        answered = bool((record.get('verdict') or {}).get('reached'))
        since = (now - ended).total_seconds()
        said = (f'  {record["arm"]} ended {elapsed(since)} ago and '
                f'{"answered" if answered else "did not answer"}')
        if rule is None:
            return counted(said + '.')
        wait = rule['after_an_answered_arm_s'] if answered else rule['after_an_unanswered_arm_s']
        return counted(said + '; ' + (
            f'{elapsed(wait - since)} short of the {elapsed(wait)} that has worked at {call}.'
            if since < wait else f'past the {elapsed(wait)} that has worked there.'))
    return counted(None)
