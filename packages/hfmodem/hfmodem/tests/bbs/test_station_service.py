# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading
import time

import pytest

from hfmodem.bbs.model import BusyError
from hfmodem.bbs.store import OwnershipError, Store
from hfmodem.station.bbs import StationBBS


def owner(tmp_path):
    path = tmp_path / 'bbs.toml'
    path.write_text(f'[bbs]\nid = "fixture"\nstate_root = "{(tmp_path / "state").as_posix()}"\n')
    return StationBBS(path)


def test_one_service_exclusive_idle_driver_and_owner_close(tmp_path, monkeypatch):
    station = owner(tmp_path)
    entered, finish = threading.Event(), threading.Event()
    observed = []
    def first():
        service = station.borrow()
        close = service.close
        def closed(**kwargs):
            observed.append(threading.get_ident())
            close(**kwargs)
        monkeypatch.setattr(service, 'close', closed)
        entered.set()
        assert finish.wait(3)
        return service
    try:
        future = station.submit(first, lambda deadline: finish.set())
        assert entered.wait(2)
        with pytest.raises(BusyError):
            station.submit(lambda: None, lambda deadline: None)
        with pytest.raises(RuntimeError, match='outside owner'):
            station.borrow()
        with pytest.raises(OwnershipError):
            Store(tmp_path / 'state')
        finish.set()
        service = future.result(3)
        assert station.submit(station.borrow, lambda deadline: None).result(3) is service
    finally:
        finish.set()
        station.close()
    assert observed == [station._thread.ident]
    with Store(tmp_path / 'state'):
        pass


def test_pending_reload_and_core_cleanup_block_handoff(tmp_path, monkeypatch):
    station = owner(tmp_path)
    entered, finish = threading.Event(), threading.Event()
    def driver():
        service = station.borrow()
        def load():
            entered.set()
            assert finish.wait(3)
            return service.config
        monkeypatch.setattr(service, '_load_policy', load)
        service.reload()
        service.core._job('probe', lambda: finish.wait(3))
    try:
        future = station.submit(driver, lambda deadline: finish.set())
        assert entered.wait(2)
        time.sleep(.02)
        assert not future.done()
        with pytest.raises(BusyError):
            station.submit(lambda: None, lambda deadline: None)
        finish.set()
        future.result(3)
        assert station.submit(lambda: station.borrow().core.quiescent, lambda deadline: None).result(3)
    finally:
        finish.set()
        station.close()


def test_shutdown_signals_driver_before_service_close(tmp_path):
    station = owner(tmp_path)
    entered, stop = threading.Event(), threading.Event()
    def driver():
        station.borrow()
        entered.set()
        assert stop.wait(3)
    future = station.submit(driver, lambda deadline: stop.set())
    assert entered.wait(2)
    station.close()
    assert future.done() and not station._thread.is_alive()
    assert station.service.store is None


def test_relative_config_has_one_station_root(tmp_path):
    station = StationBBS('board.toml', station_file=tmp_path / 'station.toml')
    assert station.path == tmp_path / 'board.toml'
    detached = StationBBS('board.toml')
    with pytest.raises(ValueError, match='must be absolute'):
        detached.config()


def test_owner_thread_never_holds_the_interpreter(tmp_path):
    station = owner(tmp_path)
    station.submit(lambda: None, lambda deadline: None).result(3)
    assert station._thread.daemon
    station.close()
