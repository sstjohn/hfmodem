# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime
import errno
import io
import os
import signal
import subprocess
import sys
import threading
import time

from hfmodem.core import claim as hardware
from hfmodem.core import coexist, posix
from hfmodem.core.native import NativeChild, REAP_GRACE_S
from hfmodem.core.rigs import CAT_BACKENDS
from hfmodem.station import client as station_client

from . import logbook, operator, roster, station

ADMISSION_TIMEOUT_S = 30.0
_local = threading.local()
_descriptor_lock = threading.RLock()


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


def release(station_file=None, *, timeout=45.0, confirm=None):
    station_file = station_file or operator.station_file()
    # A legacy session needs no daemon. Probe without attach(), which would
    # start one solely to ask it to give the hardware back.
    client = station_client.Client(station_file)
    deadline = time.monotonic() + timeout
    try:
        snapshot = client.state()
    except OSError as error:
        if error.errno == errno.ECONNREFUSED:
            return None
        raise
    if snapshot['service']['state'] != 'observing' and snapshot.get('owner'):
        confirmed = getattr(_local, 'confirmed_releases', None)
        key = client.station_file
        if confirmed is None or key not in confirmed:
            confirm = confirm or (lambda state: input(
                'The station has an active session. Release it for this legacy session? [y/N] '
            ).strip().lower() == 'y')
            try:
                accepted = confirm(snapshot)
            except EOFError:
                raise RuntimeError('station release declined: no input; nothing claimed') from None
            if not accepted:
                raise RuntimeError('station release declined; nothing claimed')
            if confirmed is not None:
                confirmed.add(key)
    while snapshot['service']['state'] != 'observing':
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('station did not reach observing before the release deadline')
        try:
            client.release(timeout=remaining)
        except station_client.CommandFailed as error:
            if error.result.get('reason') != 'transitioning':
                raise
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('station did not reach observing before the release deadline')
        snapshot = client.state(timeout=min(2, remaining))
        if snapshot['service']['state'] != 'observing':
            time.sleep(min(.1, max(0, deadline - time.monotonic())))
    return client


@contextmanager
def uninterrupted():
    if threading.current_thread() is not threading.main_thread():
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
        raise KeyboardInterrupt


@contextmanager
def stopping():
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    def stop(signum, frame):
        raise KeyboardInterrupt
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
        environment = dict(os.environ, **(env or {}))
        selection = station.resolve_selection(environ=environment)
        release(environment.get('HFMODEM_STATION'))
        cfg = selection._STATION_CONFIG
        devices = hardware.Devices(cat_port=selection.CAT_PORT or None,
            ptt_port=selection.PTT_PORT or None, capture=selection.AUDIO_IN,
            playback=selection.AUDIO_OUT, cat=CAT_BACKENDS[cfg.rig.cat if cfg else selection.RIG_PROFILE.get('cat', 'yaesu')])
        saved = hardware.vacate()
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


def remember(process, *, entry=None):
    child = NativeChild(process.pid, hardware.process_started(process.pid),
                        getattr(process, 'stdin', None), getattr(process, 'stdout', None),
                        getattr(process, 'stderr', None), _process=process, _win_entry=entry)
    process._claim_child = child
    if getattr(_local, 'held', False):
        _local.children.append(child)
    coexist.event('child_spawned', pid=child.pid, started=child.started)
    return process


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
        return [self.entries[identity] for identity in selected if identity in self.entries]

    def close(self):
        for entry in self.entries.values():
            entry.close()


def _end_recorded(roots, *, allow_cleanup=False, own=False):
    tree = getattr(_local, 'tree', None)
    temporary = tree is None
    tree = tree or WindowsTree()
    deadline = time.monotonic() + 45
    settled = False
    try:
        while True:
            targets = [entry for entry in tree.targets(roots, own=own) if not entry.wait()]
            if not targets:
                if settled:
                    return
                settled = True
                continue
            settled = False
            if time.monotonic() >= deadline:
                raise hardware.ClaimError('recorded child tree did not settle within 45 s')
            protected = False
            for entry in targets:
                if cleanup_tree(entry.pid):
                    protected = True
                    if not allow_cleanup:
                        return False
                    continue
                child = NativeChild(entry.pid, entry.started, None, None, None, _win_entry=entry)
                if end_child(child) is False:
                    protected = True
                    if not allow_cleanup:
                        return False
            if protected:
                return
    finally:
        if temporary:
            tree.close()


def parents():
    done = subprocess.run(['ps', '-axo', 'pid=,ppid='], text=True,
                          capture_output=True, timeout=5, check=True)
    return {int(pid): int(parent) for pid, parent in
            (line.split() for line in done.stdout.splitlines() if line.strip())}


def cleanup_tree(pid, *, group=False):
    if os.name == 'nt':
        from hfmodem.core import winclaim, winproc
        data = winclaim.read_record(hardware.mutex_path())
        if not data:
            return False
        published = hardware._parse_line(data, cleanup=True)
        if published is None or published.pid != pid:
            return False
        if not any(user == pid for user, _ in winproc.using(hardware.mutex_path())):
            return False
        with_entry = winproc.open(pid)
        if with_entry is None:
            return False
        with with_entry:
            return with_entry.started == published.started and not with_entry.wait()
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
            deadline = time.monotonic() + REAP_GRACE_S
            while time.monotonic() < deadline:
                process.poll()  # Reap the leader before checking its group.
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    return
                time.sleep(.05)
        raise hardware.ClaimError(f'process group {child.pid} did not terminate')


def end_child(process, *, interrupt=False):
    """Return True for a live-to-stopped transition, None if already gone, False if protected."""
    child = process if isinstance(process, NativeChild) else process._claim_child
    if not child.alive():
        record_exit(child)
        return
    if os.name == 'nt' and cleanup_tree(child.pid):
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


def record_exit(child):
    if os.name == 'nt' and child._process is not None:
        from hfmodem.core import winproc
        if child._process.poll() is not None and child._win_entry is not None:
            with winproc._launch_lock:
                record = winproc.read_launch(child._win_entry)
                if record is not None and (record['launcher']['pid'], record['launcher']['started']) == (
                        os.getpid(), hardware.process_started(os.getpid())):
                    winproc.advance_launch(child._win_entry, 'exited')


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


def assess(mode, dial, emission, bandwidth='', *, env):
    from . import sense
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
                code = sense.sense_channel(dial, emission, bandwidth, 0,
                                           device=launcher.audio_in)
            except Failure as exc:
                code = exc.code
                print(f'!! {exc}', file=sys.stderr, flush=True)
    return subprocess.CompletedProcess([emission, str(dial), str(bandwidth)], code,
                                       stdout.getvalue(), stderr.getvalue())


def spacing_note(mode, call, now):
    """How long since the last arm at this gateway, and whether it answered.

    Reported, never refused on. The spacing figure is the operator's to weigh,
    not the console's to enforce.
    """
    rule = roster.spacing(mode)
    for record in logbook.records(mode):
        if record['call'] != call:
            continue
        ended = datetime.fromisoformat(record.get('ended_utc') or record['started_utc'])
        answered = bool((record.get('verdict') or {}).get('reached'))
        since = (now - ended).total_seconds()
        said = (f'  {record["arm"]} ended {since:.0f}s ago and '
                f'{"answered" if answered else "did not answer"}')
        if rule is None:
            return said + f'; this roster carries no spacing figure for {call}.'
        wait = rule['after_an_answered_arm_s'] if answered else rule['after_an_unanswered_arm_s']
        return said + '; ' + (
            f'{wait - since:.0f}s short of the {wait}s that has worked at {call}.'
            if since < wait else f'past the {wait}s that has worked there.')
    return None
