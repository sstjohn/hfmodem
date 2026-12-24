# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import threading

import numpy as np
import pytest

from hfmodem.besra.arq.modem import BesraModem
from hfmodem.tests.besra.test_station_runtime import Observer, wait_for


@pytest.mark.parametrize('source', ['timer', 'receive'])
def test_host_limit_retires_an_active_submission_without_a_runtime_fault(monkeypatch, source):
    # onair-1207-1757:1110 and onair-1208-0019:1078 quote retirement
    # during submission at the 420-second host limit; no PHY bytes are available.
    modem, observer = BesraModem(), Observer()
    entered, release = threading.Event(), threading.Event()
    ptt, returned = [], []
    observer.modem_ptt = ptt.append

    def submit(samples):
        entered.set()
        assert release.wait(3)

    def send(*args):
        with modem._lock:
            modem._emit_samples(np.ones(120, dtype='<i2'))
            returned.append(True)

    modem.audio_out = submit
    if source == 'timer':
        monkeypatch.setattr(modem, 'tick', send)
    else:
        monkeypatch.setattr(modem, 'receive_audio', send)
    modem.start(observer, threaded=True)
    if source == 'receive':
        modem._rx_q.put(np.ones(120, dtype='<i2'))
    stopper_errors = []

    def stop():
        try:
            modem.stop()
        except BaseException as error:
            stopper_errors.append(error)

    stopper = threading.Thread(target=stop)
    try:
        assert entered.wait(3)
        generation = modem._generation
        stopper.start()
        wait_for(lambda: modem._generation != generation)
    finally:
        release.set()
        if stopper.ident is not None:
            stopper.join(5)
        modem.stop()
    assert not stopper.is_alive() and not stopper_errors
    assert modem._pump is None and modem._session is None
    assert ptt == [True, False] and not returned
    assert not [event for event in observer.events if event[0] == 'modem_fault']


def test_unrelated_submission_abort_still_reports_a_fault(monkeypatch):
    modem, observer = BesraModem(), Observer()
    def fail(*args):
        raise ConnectionAbortedError('submission failed while live')
    monkeypatch.setattr(modem, 'tick', fail)
    modem.start(observer, threaded=True)
    try:
        wait_for(lambda: any(name == 'modem_fault' for name, _, _ in observer.events))
    finally:
        modem.stop()
    assert any('submission failed while live' in args[0]
               for name, args, _ in observer.events if name == 'modem_fault')
