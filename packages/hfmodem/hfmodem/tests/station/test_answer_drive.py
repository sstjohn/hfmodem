# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Incoming calls through the listening transports and the station sample sink."""
import numpy as np
import pytest

from hfmodem.station.arbiter import TxArbiter
from hfmodem.station.link import BesraLink, KestrelLink
from hfmodem.tests.besra import test_station_runtime as ardop
from hfmodem.tests.kestrel import test_station_runtime as vara
from hfmodem.tests.shrike.test_station_io import Capture, Keyer
from hfmodem.tests.shrike.test_station_runtime import (
    eventually, listening_again, repeated_call, running as running,
)


def check_answer(st, protocol, drive, share=1.):
    assert st.arbiter.contact_protocol == protocol
    st.arbiter.set_idle_drive(.45)
    assert st.arbiter.drive == drive
    assert np.max(np.abs(st.audio.sent[0][1])) == pytest.approx(drive * share, abs=1e-6)


@pytest.mark.parametrize('drive', [.3, .9])
@pytest.mark.parametrize('running', ['managed'], indirect=True)
def test_pactor_answer_drive(running, drive):
    from hfmodem.tests.core.test_managed_host import Client
    runtime, st, broker = running
    client = Client(broker)
    try:
        _, lease = client.register()
        stream = client.stream(3, lease)
        assert stream.recv(4096)
        listening_again(runtime)
        share = runtime.tx._fsk_drive / st.arbiter.drive
        st.arbiter.set_idle_drive(drive)
        repeated_call(st)
        eventually(lambda: st.audio.sent or runtime.failure, timeout=10)
        assert runtime.failure is None and runtime.host.arq.answering
        check_answer(st, 'pactor', drive, share)
    finally:
        client.close()


@pytest.mark.parametrize('drive', [.3, .9])
@pytest.mark.parametrize('mode', ['vara', 'ardop'])
def test_answer_drive(mode, drive):
    st, _ = (vara if mode == 'vara' else ardop).station()
    st.audio, st.rig = Capture(), Keyer()
    st.arbiter = TxArbiter(st.audio, st.rig, drive=.6)
    link = (KestrelLink if mode == 'vara' else BesraLink)(st)
    try:
        if mode == 'vara':
            modem, _ = vara.open_modem(link)
            modem.set_listen(True)
            vara.wait_for(lambda: modem.station.state == vara.A.VaraState.LISTENING)
            st.arbiter.set_idle_drive(drive)
            call = vara.M.synth_burst('W9SSJ', vara.F.for_bw(vara.F.CR, '500'))
            link.runtime.transport.feed(0, np.r_[np.zeros(48000), call, np.zeros(48000)])
            vara.wait_for(lambda: st.audio.sent)
        else:
            link.modem.start(ardop.Observer())
            link.modem.set_mycall('W9SSJ')
            link.modem.set_listen(True)
            st.arbiter.set_idle_drive(drive)
            ardop.feed(link, ardop.conreq_audio())
            eventually(lambda: link.poll() or st.audio.sent, timeout=10)
        check_answer(st, mode, drive)
    finally:
        link.stop()
        st.arbiter.close()
