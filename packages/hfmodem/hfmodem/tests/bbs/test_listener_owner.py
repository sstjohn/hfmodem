# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from concurrent.futures import Future, wait
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest

from hfmodem.bbs.config import BBSConfig
from hfmodem.bbs.service import Service
from hfmodem.station import bbs
from hfmodem.station.bbs import BBSDriver, BusyError, OwnedChat, StationBBS
from hfmodem.tests.bbs.test_vchat_entrance import drive, drive_writer
from hfmodem.tests.contact.test_vchat import Desk


def test_listener_driver_shares_one_board_and_keeps_board_work_on_owner(tmp_path, monkeypatch):
    owner = StationBBS(opener=lambda: Service(BBSConfig(state_root=tmp_path / 'state', title='Shared Board'), games={}))
    observed, desks = [], []

    @contextmanager
    def sessions():
        owner._owner()
        service = owner.borrow()
        service.core.clock = lambda: 100.0
        for name in ('open', 'input', 'poll', 'tick', 'close', 'output_done', 'shutdown'):
            original = getattr(service.core, name)
            def checked(*args, original=original, **kwargs):
                owner._owner()
                observed.append(threading.get_ident())
                return original(*args, **kwargs)
            monkeypatch.setattr(service.core, name, checked)
        for _ in range(3):
            desks.append(Desk(mailbox=tmp_path / f'mail{len(desks)}', session_options=dict(
                bbs_core=service.core, bbs_catalog=service.catalog, bbs_reload=service.reload)))
        try:
            yield desks[0]
        finally:
            for desk in desks:
                desk.session.quit()
                desk.host.client.close()
                desk.session.parking.store.close()

    try:
        with BBSDriver(owner) as driver:
            desk = driver.enter_context(sessions())
            chat = OwnedChat(desk, driver)
            assert all(d.session.bbs.core is owner.service.core for d in desks)
            with pytest.raises(BusyError):
                with BBSDriver(owner):
                    pass
            driver.call(lambda: setattr(desk.flow, 'dial', 14_105_750))
            driver.call(lambda: setattr(desk.host, 'now', 1_800_000_000.0))
            chat.hear('CONNECTED W9SSJ K1ABC 500')
            assert desk.session.bbs.connection.started == 100.0
            chat.receive('BBS')
            driver.call(lambda: drive(desk, owner.service.core))
            assert any('Shared Board' in text for text in desk.texts)
            sid = desk.session.bbs.sid
            other = OwnedChat(desks[1], driver)
            driver.call(lambda: setattr(desks[1].flow, 'dial', 14_105_750))
            other.hear('CONNECTED W9SSJ K2ABC 500')
            other.receive('BBS')
            driver.call(lambda: drive_writer(desks[1]))
            assert any('BBS is busy' in text for text in other.texts)
            other.hear('DISCONNECTED')
            assert owner.service.core.session.id == sid
            chat.hear('DISCONNECTED')
            assert not desk.session.bbs.active
        assert owner.service.core.quiescent
        assert all(d.host.client.data_writer._thread.is_alive() is False for d in desks)
    finally:
        owner.close()
    assert observed and set(observed) == {owner._thread.ident}
    assert owner.service.store is None


def test_driver_propagates_timeout_errors_and_retires_context_on_owner():
    owner, retired = StationBBS(), []

    @contextmanager
    def context():
        try:
            yield
        finally:
            owner._owner()
            retired.append(threading.get_ident())

    def fail():
        raise TimeoutError('operation timed out')

    try:
        with pytest.raises(TimeoutError, match='operation timed out'):
            with BBSDriver(owner) as driver:
                driver.enter_context(context())
                driver.call(fail)
        assert retired == [owner._thread.ident]
        assert owner.submit(lambda: 'available', lambda deadline: None).result(2) == 'available'
    finally:
        owner.close()


def test_station_shutdown_retires_an_active_listener_driver():
    owner, retired = StationBBS(), []

    @contextmanager
    def context():
        try:
            yield
        finally:
            owner._owner()
            retired.append(threading.get_ident())

    with BBSDriver(owner) as driver:
        driver.enter_context(context())
        owner.close()
    assert retired == [owner._thread.ident]
    assert not owner._thread.is_alive()


class LateFuture(Future):
    """Every timed wait expires just as the owner finishes the work."""

    def result(self, timeout=None):
        if timeout is not None:
            wait([self])
            raise TimeoutError()
        return super().result()


def test_work_finishing_as_the_wait_expires_returns_its_result(monkeypatch):
    owner = StationBBS()
    try:
        with BBSDriver(owner) as driver:
            monkeypatch.setattr(bbs, 'Future', LateFuture)
            assert driver.call(lambda: 'ticked') == 'ticked'
            with pytest.raises(TimeoutError, match='its own'):
                driver.call(lambda: (_ for _ in ()).throw(TimeoutError('its own')))
            monkeypatch.undo()
    finally:
        owner.close()


def test_a_slow_owner_at_connect_keeps_the_console_and_the_link(tmp_path, monkeypatch, tools):
    from chat_terminal import terminal
    owner, seen = StationBBS(), []
    try:
        with BBSDriver(owner) as driver:
            desk = driver.call(lambda: Desk(mailbox=tmp_path / 'mail'))
            driver.call(lambda: setattr(desk.flow, 'dial', 14_120_000))
            driver.call(lambda: desk.host.lines('CONNECTED W9SSJ NC3Z 500'))
            monkeypatch.setattr(bbs, 'Future', LateFuture)
            lines = iter([None, None])

            def readline():
                line = next(lines, '')
                if line == '':
                    seen.append(driver.call(lambda: (desk.host.client.connected, desk.session.contact['peer'],
                                                     list(desk.sent))))
                return line
            terminal(OwnedChat(desk.session, driver), SimpleNamespace(readline=readline))
            monkeypatch.undo()
    finally:
        owner.close()
    (connected, peer, sent), = seen
    assert connected and peer == 'NC3Z' and 'DISCONNECT' not in sent
