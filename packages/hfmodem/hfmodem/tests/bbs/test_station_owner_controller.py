# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading

import pytest

from hfmodem.station.bbs import StationBBS
from hfmodem.station.chat import BBSController
from hfmodem.tests.contact.test_chat_controller import Port


def test_controller_factory_poll_and_shutdown_use_station_owner(tmp_path):
    owner = StationBBS(None)
    observed = []
    port = Port()
    original = port.poll
    def poll(timeout):
        observed.append(threading.get_ident())
        return original(timeout)
    port.poll = poll
    def factory():
        observed.append(threading.get_ident())
        return port
    controller = BBSController(factory, owner=owner)
    try:
        controller.ready.result(2)
        controller.shutdown().result(2)
        assert controller.join(2)
    finally:
        owner.close()
    assert observed and set(observed) == {owner._thread.ident}


def test_retirement_failure_is_reported_after_join(monkeypatch):
    owner = StationBBS(None)
    failure = RuntimeError('lease retained')
    def release(**kwargs):
        raise failure
    monkeypatch.setattr(owner, 'release', release)
    controller = BBSController(Port, owner=owner)
    controller.ready.result(2)
    controller.shutdown().result(2)
    assert controller.join(2) and controller.retirement_error is failure
    with pytest.raises(RuntimeError, match='retirement failed'):
        owner.close()
