# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from types import SimpleNamespace

import pytest

from hfmodem.shrike.arq import IRS, State
from hfmodem.shrike.operator_qrt import OperatorQrt, QrtStop
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_staged_runtime import Pair


@pytest.mark.parametrize('level', [1, 3])
@pytest.mark.parametrize('closer', [0, 1])
@pytest.mark.parametrize('confirmed', [False, True])
def test_pcm_pair_operator_breakin_and_stock_qrt(level, closer, confirmed, capsys):
    pair = Pair(level=level, delay=0, settle_samples=0)
    a, b = pair.stations
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    payload = bytes(range(32))
    pair.command(0, 'data', payload)
    pair.until(lambda: bytes(pair.received[1]) == payload
               and a.flow().native_pending_original == 0)
    assert all(s.ptc.protocol == (Protocol.PACTOR1 if level == 1 else Protocol.PACTOR3)
               for s in pair.stations)
    station = pair.stations[closer]
    assert (station.ptc.arq.role == IRS) == (closer == 1)
    start = pair.sample
    trace = len(pair.trace)
    live = SimpleNamespace(pos=start, sample_now=lambda: pair.sample)
    qrt = OperatorQrt(SimpleNamespace(live=live, settle=0.), 'W9SSJ', clock=lambda: pair.sample/48000)
    qrt.request(watchdog=False)
    packets = []
    for method, status_index in (('send_packet', 2), ('send_p1_packet', None),
                                  ('send_p1_breakin', None)):
        original = getattr(station.tx, method)
        def sent(*args, _original=original, _index=status_index, **kwargs):
            packets.append(bool(args[_index] & 0x80) if _index is not None else kwargs.get('qrt', False))
            return _original(*args, **kwargs)
        setattr(station.tx, method, sent)
    qrt.service(arq=station.ptc.arq)
    if not confirmed:
        pair.until(lambda: station.ptc.arq.said_goodbye)
        pair.muted.add(1-closer)
    try:
        while pair.sample-start <= 30*48000:
            qrt.check()
            pair.step()
            if station.ptc.arq.state in (State.DISCONNECTED, State.LISTENING):
                break
        else:
            pytest.fail('operator close exceeded 30 s')
    except QrtStop:
        assert not confirmed
        station.ptc.arq.on_host_abort()
    assert station.ptc.arq.state in (State.DISCONNECTED, State.LISTENING)
    assert station.ptc.arq.goodbye_acked == confirmed
    qrt.confirmed = confirmed
    qrt.report()
    keyed = [e[1] for side, _, e in pair.trace[trace:]
             if side == closer and e[0] == 'tx' and e[2] == 'sent']
    assert any(packets) and keyed, (packets, keyed)
    if closer == 1:
        assert any('BREAK-IN' in label or ' BK' in label for label in keyed), keyed
    assert pair.sample-start < 30*48000
    assert capsys.readouterr().out.count(
        'closed cleanly' if confirmed else 'QRT not confirmed in 30 s; stopped locally') == 1
