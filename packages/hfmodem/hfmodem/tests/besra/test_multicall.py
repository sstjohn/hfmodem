# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import pytest

from hfmodem.besra.arq import session as S
from hfmodem.besra.arq.modem import BesraModem
from hfmodem.besra.crc import session_id
from hfmodem.besra.frame import callsign
from hfmodem.besra.host.server import HostServer, MAX_AUX_CALLS
from hfmodem.besra.phy.demodulator import DecodedFrame
from hfmodem.besra.station_runtime import StationArdopModem
from hfmodem.tests.besra.test_arq_session import Pair


@pytest.mark.parametrize('target', ['K7ABC', 'K7ABC-10', 'N0MAIL'])
@pytest.mark.parametrize('repeat', [False, True])
def test_each_answer_call_completes_handshake_and_reports_target(target, repeat):
    pair = Pair()
    pair.responder.myaux = ('K7ABC-10', 'N0MAIL')
    pair.caller.connect(target)
    if repeat:
        dest, ft, payload, sid = pair.relay.q.popleft()
        dest.on_receive(ft, payload, sid, True)
        pair.relay.q.clear()
        dest.on_receive(ft, payload, sid, True)
    pair.pump()
    assert pair.caller.connected and pair.responder.connected
    assert pair.caller._session == pair.responder._session == session_id('W9SSJ', target)
    assert pair.obs_b.notices == ['PENDING', f'TARGET {target}', 'CONNECTED W9SSJ 500']


def test_unregistered_call_is_not_answered():
    pair = Pair()
    pair.responder.myaux = ('K7ABC-10', 'N0MAIL')
    pair.caller.connect('K7ABC-11')
    pair.pump()
    assert not pair.responder.connected
    assert pair.responder.state == S.P.ArdopState.DISC
    assert pair.obs_b.notices == ['PENDING', 'CANCELPENDING']
    assert len(pair.relay.log) == 1


@pytest.mark.parametrize('station_owner', [False, True])
@pytest.mark.parametrize('target', ['K7ABC', 'K7ABC-10', 'N0MAIL'])
def test_host_myaux_reaches_session_and_target_reaches_host(station_owner, target):
    modem = StationArdopModem(lambda samples: None) if station_owner else BesraModem()
    core = modem.core if station_owner else modem
    host = HostServer(modem, quiet=True)
    events, sent = [], []
    host._send_cmd = events.append
    core.send = lambda *args: sent.append(args) or 0.0
    modem.start(host)
    try:
        host._dispatch('MYCALL K7ABC')
        host._dispatch('MYAUX k7abc-10, n0mail')
        host._dispatch('LISTEN TRUE')
        assert host._cfg['MYAUX'] == 'K7ABC-10,N0MAIL'
        assert core._session.myaux == ('K7ABC-10', 'N0MAIL')
        sid = session_id('W9SSJ', target)
        payload = callsign.pack_callsign('W9SSJ') + callsign.pack_callsign(target)
        def receive(ft, payload):
            if station_owner:
                modem._call('receive_frames', [DecodedFrame(
                    type=ft, payload=payload, session_id=sid, ok=True, quality=100)])
            else:
                core._session.on_receive(ft, payload, sid, True)
        receive(S.CONREQ_MAX[500], payload)
        receive(S.CONACK[500], bytes([24]) * 3)
        assert core.connected
        assert events.index(f'TARGET {target}') < events.index('CONNECTED W9SSJ 500')
        assert sent
    finally:
        modem.stop()


def test_myaux_replacement_clear_and_restart():
    modem = BesraModem()
    host = HostServer(modem, quiet=True)
    events = []
    host._send_cmd = events.append
    modem.set_myaux(['k7abc-10'])
    modem.start(host)
    try:
        assert modem._session.myaux == ('K7ABC-10',)
        host._dispatch('MYAUX N0MAIL')
        assert modem._session.myaux == ('N0MAIL',)
        modem.stop()
        modem.start(host)
        assert modem._session.myaux == ('N0MAIL',)
        host._dispatch('MYAUX invalid-call')
        assert events[-1].startswith('FAULT Syntax Err: MYAUX')
        assert modem._session.myaux == ()
        assert host._cfg['MYAUX'] == ''
        host._dispatch('MYAUX N0MAIL')
        host._dispatch('MYAUX ,')
        assert modem._session.myaux == ()
    finally:
        modem.stop()


def test_myaux_host_limit_accepts_ten_and_clears_eleven():
    assert MAX_AUX_CALLS == 10
    modem = BesraModem(threaded=False)
    host = HostServer(modem, quiet=True)
    replies = []
    host._send_cmd = replies.append
    calls = tuple(f'K{n}ABC' for n in range(10))
    modem.start(host)
    try:
        host._dispatch('MYAUX ' + ','.join(calls))
        assert modem._session.myaux == calls
        assert host._cfg['MYAUX'] == ','.join(calls)
        host._dispatch('MYAUX ' + ','.join((*calls, 'N0CALL')))
        assert replies[-1].startswith('FAULT Syntax Err: MYAUX')
        assert modem._session.myaux == ()
        assert host._cfg['MYAUX'] == ''
    finally:
        modem.stop()


def test_pending_handshake_keeps_its_called_call_when_aux_list_changes():
    pair = Pair()
    pair.responder.myaux = ('K7ABC-10', 'N0MAIL')
    pair.caller.connect('K7ABC-10')
    dest, ft, payload, sid = pair.relay.q.popleft()
    dest.on_receive(ft, payload, sid, True)
    pair.relay.q.clear()
    other = callsign.pack_callsign('W9SSJ') + callsign.pack_callsign('N0MAIL')
    dest.on_receive(ft, other, sid, True)
    assert not pair.relay.q
    pair.responder.myaux = ()
    dest.on_receive(ft, payload, sid, True)
    pair.pump()
    assert pair.responder.connected
    assert pair.obs_b.notices == ['PENDING', 'TARGET K7ABC-10', 'CONNECTED W9SSJ 500']
