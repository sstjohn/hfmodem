# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Shared service lifetime and catalog selection, independent of any modem."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import socket
import sys
import time

from hfhost.waits import join
from .config import load
from .room import Room


def catalog_root(config, legacy_root=None):
    """A generic BBS has exactly one authoritative export root."""
    if legacy_root:
        legacy = Path(legacy_root).expanduser().resolve()
        if config.export_root is None or legacy != config.export_root:
            raise ValueError('legacy BBS directory conflicts with the shared BBS export_root')
    return config.export_root


class Service:
    def __init__(self, config, *, legacy_root=None, games=None, config_path=None):
        from hfmodem.contact.bbs import HostCatalog
        from .core import BBSCore
        from .store import Store

        self.config = config
        self.config_path = Path(config_path).resolve() if config_path is not None else None
        self._reload_pool = None
        self._reload_futures = []
        self._closing = False
        self.callers = set()
        self.room = Room(config.room_to_radio)
        self._leaving = {}
        root = catalog_root(config, legacy_root)
        self.catalog = None
        self.store = None
        self.core = None
        try:
            self.store = Store(config.state_root)
            if games is None:
                from .games import configured_games
                games = configured_games(config)
            if root is not None:
                self.catalog = HostCatalog()
                self.catalog.enable(root)
            self.core = BBSCore(config, self.store, games=games, catalog=self.catalog, entrance=config.entrance)
        except BaseException:
            if self.store is not None:
                self.store.close()
            if self.catalog is not None:
                self.catalog.close()
            raise

    def caller(self, entrance):
        from .core import BBSCore
        core = BBSCore(self.config, self.store, games=self.core.games, catalog=self.catalog,
                       board=self, entrance=entrance)
        self.callers.add(core)
        return core

    def game_busy(self, caller, key):
        for other in self.callers - {caller}:
            s = other.session
            if not s or not (s.run_id or other._cleanup or other._uncertain_cleanup):
                continue
            if s.player.id == caller.session.player.id:
                return 'You already have a game open. Leave it there before playing here.'
            if key == s.view == 'lord':
                return f'{s.callsign} is playing LORD. Try PLAY LORD again later.'
        return None

    def drop(self, core):
        """Allow a disconnected game to reach a save prompt, off the entrance."""
        self._leaving[core] = time.monotonic() + 2
        self.reap()

    def reap(self):
        for core, until in tuple(self._leaving.items()):
            core.tick()
            s = core.session
            if (s and s.adapter and 'checkpoint' in s.adapter.capabilities
                    and time.monotonic() < until):
                if s.state == 'playing' and s.ready:
                    s.outstanding = None
                    core.close(s.id, force=False)
                if s.waiting_save or s.state == 'playing' and not s.ready:
                    continue
            core.shutdown()
            pools = (core._executor, core.mail._executor)
            if core.quiescent and not any(t.is_alive() for pool in pools if pool for t in pool._threads):
                self.callers.remove(core)
                del self._leaving[core]

    def reload(self):
        """Read policy off the polling thread; caller applies future.result() there.

        Live changes are limited to default/per-callsign limits. Identity,
        timezone, runtime and catalog changes require stopping the service.
        """
        if self._closing:
            raise RuntimeError('BBS service is closing')
        if self.config_path is None:
            raise ValueError('no configuration file associated with this service')
        if self._reload_pool is None:
            self._reload_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='bbs-config')
        self._reload_futures = [future for future in self._reload_futures if not future.done()]
        future = self._reload_pool.submit(self._load_policy)
        self._reload_futures.append(future)
        return future

    def _load_policy(self):
        updated = load(self.config_path)
        for field in self.config.__dataclass_fields__:
            if field not in ('limits', 'callsigns') and getattr(updated, field) != getattr(self.config, field):
                raise ValueError(f'{field} cannot change during live policy reload')
        return updated

    def retire_driver(self, *, deadline=None):
        """Finish attachment work; the core and its workers stay for the next driver."""
        end = time.monotonic() + 5 if deadline is None else min(deadline, time.monotonic() + 5)
        if self.core.session is not None:
            self.core.close(self.core.session.id, 'driver retired')
        if not self._settle(end, lambda: all(future.done() for future in self._reload_futures)):
            raise RuntimeError('BBS driver cleanup pending; lease retained')
        self._reload_futures.clear()

    def _settle(self, end, done=lambda: True):
        while not (self.core.quiescent and done()):
            if time.monotonic() >= end:
                return False
            self.core.tick()
            time.sleep(min(.01, max(0, end - time.monotonic())))
        return True

    def close(self, *, timeout=5, deadline=None):
        """Retire workers before releasing resources, within five seconds.

        ``deadline`` is an optional absolute monotonic deadline supplied by an
        enclosing teardown. A failed retirement keeps the Store owner lock;
        callers must retain this service and can retry close after workers exit.
        Like core polling and reload submission, close runs on the owner thread.
        """
        end = time.monotonic() + max(0, min(timeout, 5))
        if deadline is not None:
            end = min(end, deadline)
        self._closing = True
        if self._reload_pool is not None:
            for future in self._reload_futures:
                future.cancel()
            self._reload_pool.shutdown(wait=False, cancel_futures=True)
        if self.store is None:
            return
        for core in self.callers - self._leaving.keys():
            self.drop(core)
        self.core.shutdown()

        def retired():
            self.reap()
            return not self.callers

        if not self._settle(end, retired):
            # Never release the owner lock while a worker can mutate state.
            raise RuntimeError('BBS shutdown still pending; owner lock retained')
        self.core.shutdown()
        # Future completion alone precedes executor worker exit. shutdown(False)
        # queues the exit sentinel; join its tracked threads with the same budget.
        # ThreadPoolExecutor has no public bounded-join API. These are the actual
        # workers of our two private executors, not the process's other threads.
        for pool in (self._reload_pool, self.core._executor, self.core.mail._executor):
            if pool is None:
                continue
            for worker in tuple(pool._threads):
                if not join(worker, end):
                    raise RuntimeError('BBS worker retirement still pending; owner lock retained')
        self._reload_pool = None
        self._reload_futures.clear()
        if self.catalog is not None:
            self.catalog.close()
        self.store.close()
        self.store = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _served(address):
    """A killed board leaves its socket behind. Only a listener counts."""
    if not address.is_socket():
        return False
    with socket.socket(socket.AF_UNIX) as probe:
        try:
            probe.connect(str(address))
        except ConnectionRefusedError:
            return False
    return True


def open_service(path, *, legacy_root=None, local=False):
    config = load(path)
    if config.socket or config.ssh_host or _served(config.address):
        if sys.platform not in ('darwin', 'linux'):
            raise ValueError('BBS sharing requires macOS or Linux')
        from .client import Remote
        if local and config.ssh_host:
            raise ValueError('visit a remote board with a personal SSH key')
        catalog_root(config, legacy_root)
        return Remote(config, dict(role='local' if local else 'radio', name=config.entrance or config.id))
    service = Service(config, legacy_root=legacy_root, config_path=path)
    if local:
        service.core.entrance = 'local'
    return service
