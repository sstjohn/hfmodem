# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bind radio claim lifetimes to hfhost's single lifecycle executor and Jobs."""
import os

from hfhost._lifecycle_worker import on_worker, worker
from hfhost.lifecycle import LaunchOwnership

# Each pending launch retains the acquired file description, even if signal
# delivery interrupts its caller before the process handle is returned.
_owners = {}
_stopped = set()


def cancelled(descriptor):
    from . import claim
    key, _ = _identity(descriptor)
    if key in _stopped:
        return True
    worker.checkpoint()
    for request in worker.pending:
        if request is None:
            return True
        function = getattr(request.function, '__wrapped__', request.function)
        if function in (release.__wrapped__, claim.release):
            target = request.args[0] if request.args else request.kwargs['descriptor']
            try:
                if _identity(target)[0] == key:
                    return True
            except (claim.ClaimError, OSError):
                continue
    return False


def _identity(descriptor):
    from . import claim
    source = descriptor.claim if isinstance(descriptor, claim.Admission) else descriptor
    source = claim.inherited(source)
    info = source.fstat()
    return (info.st_dev, info.st_ino, source.offset()), source.fd


@on_worker
def spawn(descriptor, argv, **options):
    from hfhost._winlifecycle import spawn as launch
    key, fd = _identity(descriptor) if descriptor is not None else (None, None)
    from . import claim
    if key is not None and key in _stopped:
        raise claim.ClaimError('claim deliberately stopped; acquire a fresh claim before launch')
    if key is not None and any(
            owned_key == key and ownership.child is not None
            and not ownership.child.retired and ownership.child.retirement_started
            for owned_key, _, ownership in _owners.values()):
        raise claim.ClaimError('claim child retirement unresolved; retire retained owners before launch')
    ownership = LaunchOwnership()
    retained = os.dup(fd) if fd is not None else None
    _owners[id(ownership)] = (key, retained, ownership)
    prepare = options.pop('prepare', None)
    def prepared(process):
        from . import winproc
        owner = process._hfhost_child
        # Rollback and interpreter shutdown also enter Child.stop directly.
        # They must honor the same declaration as an explicit launcher stop.
        owner.minimum_grace = lambda: winproc._target_grace(process._hfmodem_launch_entry) + 1
        if prepare is not None:
            prepare(process)
        if descriptor is not None and cancelled(descriptor):
            raise claim.ClaimError('claim release cancelled pending launch')
    try:
        return launch(argv, ownership=ownership, drain_output=False, prepare=prepared, **options)
    except BaseException:
        child = ownership.child
        if child is not None:
            child.retirement_started = True
        if child is not None and child.retired and child.proc is not None:
            for stream in (child.proc.stdin, child.proc.stdout, child.proc.stderr):
                if stream is not None:
                    stream.close()
        raise
    finally:
        _forget_retired()


def _forget_retired():
    for token, (key, fd, ownership) in list(_owners.items()):
        if ownership.child is None or ownership.child.retired:
            if ownership.child is not None:
                entry = getattr(ownership.child.proc, '_hfmodem_launch_entry', None)
                if entry is not None:
                    entry.close()
            if fd is not None:
                os.close(fd)
            del _owners[token]


def _members(process):
    owner = process._hfhost_child
    return owner.members() if owner.job is not None and not owner.retired else [process.pid]


def _in_scope(only):
    # A retained handle keeps an owner's pid from reuse, so a pid names it.
    return [child.proc for child in list(worker.children)
            if child.proc is not None and not child.retired and (only is None or child.proc.pid in only)]


def block(pid):
    """Mark the owner with this pid unresolved so its claim admits no launch.

    For callers that could not reach the worker: a flag write needs no queue.
    """
    for child in tuple(worker.children):
        if child.proc is not None and child.proc.pid == pid:
            child.retirement_started = True


@on_worker
def scope(only=None):
    """Every pid that stopping these owners (all of them when None) would end."""
    return {member for process in _in_scope(only) for member in _members(process)}


@on_worker
def stop_scopes(grace, protected, *, only=None, interrupt=False):
    """Find each owner in scope, decide protection over its whole Job, then stop it.

    This is one queued operation: a caller whose wait fails or is interrupted
    leaves it queued. ``protected`` receives the Job's pids, or None when they
    cannot be read. Returns {pid: False if spared, else the stop result}.
    """
    return _stop_scopes(grace, protected, only=only, interrupt=interrupt)


def _stop_scopes(grace, protected, *, only=None, interrupt=False):
    """Worker-side operation, also used by an already queued console sweep."""
    outcomes, failures = {}, []
    for process in _in_scope(only):
        unread = None
        try:
            try:
                members = _members(process)
            except BaseException as exc:
                members, unread = None, exc
            outcomes[process.pid] = (False if protected(members)
                                     else stop(process, grace, interrupt=interrupt))
            if unread is not None:
                raise unread
        except BaseException as exc:
            failures.append(exc)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup('owner stops unresolved', failures)
    return outcomes


@on_worker
def record_exit(entry):
    from . import winproc
    if winproc.read_launch(entry) is not None:
        winproc.advance_launch(entry, 'exited')


@on_worker
def stop(process, grace, reap_timeout=5.0, *, interrupt=False, force=False):
    owner = getattr(process, '_hfhost_child', None)
    if owner is None:
        return None
    # The ladder reads the declared grace itself, under its own guard, and
    # only while something is alive to use it. Nothing here may fail first.
    entry = getattr(process, '_hfmodem_launch_entry', None)
    request = None
    if interrupt and entry is not None:
        from . import winproc
        request = lambda proc: winproc.notify('int', entry) or winproc.notify('stop', entry)
    try:
        return owner.stop(grace, reap_timeout, request=request, declared=not force)
    finally:
        _forget_retired()


@on_worker
def retire_claim(descriptor):
    from .native import REAP_GRACE_S, KILL_WAIT_S
    failures = []
    try:
        key, _ = _identity(descriptor)
    except BaseException as exc:
        # A claim that cannot be identified cannot select its owners, so every
        # retained owner is retired; the identity failure is raised after.
        key = None
        failures.append(exc)
    else:
        _stopped.add(key)
    for owned_key, fd, ownership in list(_owners.values()):
        if key in (None, owned_key) and ownership.child is not None:
            try:
                stop(ownership.child.proc, REAP_GRACE_S, KILL_WAIT_S)
                for stream in (ownership.child.proc.stdin, ownership.child.proc.stdout,
                               ownership.child.proc.stderr):
                    if stream is not None:
                        stream.close()
            except BaseException as exc:
                failures.append(exc)
    _forget_retired()
    if failures:
        raise BaseExceptionGroup('claim retirement unresolved; ownership retained', failures)


@on_worker
def release(descriptor, *, pid=None):
    from . import claim
    retire_claim(descriptor)
    key, _ = _identity(descriptor)
    result = claim._release(descriptor, pid=pid)
    _stopped.discard(key)
    return result
