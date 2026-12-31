# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.goshawk import words
from hfmodem.goshawk.modes import MODES
from hfmodem.goshawk.station_runtime import StationModem
from .test_session import CALLER, PEER, pair, send


@pytest.mark.parametrize('rec, said', [
    (3, '16 tones 1/2'), (48, 'QPSK 1/17'), (22, '16-point 2/3'), (23, '64-point 1/2'), (25, '64-point 7/12'),
    (27, '64-point 2/3'), (39, '256-point 3/4')])
def test_speeds(rec, said):
    assert words.speed(MODES[rec]) == said


def told(log):
    return [(way, text) for name, *rest in log if name == 'told' for way, text in [rest]]


def test_an_unanswered_burst_then_a_poll_then_a_close():
    a, b, (log, _) = pair()
    assert words.sent(send(a, b)) == f'call {PEER}, 1200 Hz QPSK 1/5, 2.0 s'
    send(b, a)
    assert told(log)[-1][1].startswith('accepts the call, 1200 Hz QPSK 1/5, 2.0 s, ')
    a.write(bytes(range(256))*120, a.last_rx)
    a.link.speed, a.link.duration = 23, 3
    assert words.sent(send(a, b, drop=True)) == 'data, 2300 Hz 64-point 1/2, 40 parts, 12.6 s'
    poll = send(a, b)
    assert told(log)[-1] == ('rx', 'no answer to our data')
    assert words.sent(poll).startswith('poll, ') and words.sent(poll).endswith(': asks what arrived')
    b.link.wanted = 25
    send(b, a)
    way, text = told(log)[-1]
    assert way == 'rx' and text.startswith('answer, ') and text.endswith(
        ': none of our 40 parts arrived, asks for 64-point 7/12, we send 16-point 2/3 until data arrives ack=0/0')
    parts = len(send(a, b).blocks)-1
    b.link.wanted = 23
    send(b, a)
    assert told(log)[-1][1].endswith(f': all of our {parts} parts arrived, asks for 64-point 1/2'
                                     + a.link.receipt('rx'))
    assert a.link.accepted_bytes > 0


@pytest.mark.parametrize('closer', [0, 1])
def test_who_closed(closer):
    a, b, events = pair()
    send(a, b)
    send(b, a)
    ends = (a, b) if not closer else (b, a)
    if closer:
        send(a, b)
    ends[0].disconnect(ends[0].last_rx)
    send(*ends)
    send(*ends[::-1])
    links = [[text for way, text in told(log) if way == 'link'] for log in events]
    assert links[closer][-1] == 'closed by us'
    assert links[1-closer][-1] == f'closed by {PEER if closer else CALLER}'


def test_a_reply_at_full_scale_is_said_once():
    heard = []
    modem = StationModem(SimpleNamespace(longest=30, position=0,
                                         contact=SimpleNamespace(receive_boundary=(0, 0), admit=lambda **kw: True)))
    modem.observer = SimpleNamespace(modem_told=lambda *line: heard.append(line))
    at = 0

    def hear(peak):
        nonlocal at
        modem._hear(SimpleNamespace(faults=(), at=at, samples=np.full(960, peak, np.float32)))
        at += 960
    hear(1.)
    assert not heard
    modem.connect('W1AW', PEER)
    hear(1.)
    hear(1.)
    assert heard == [('warn', 'Receive is too loud: turn RF GAIN down')]
