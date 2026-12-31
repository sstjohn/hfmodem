# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The chat's packet host, driven through its runtime as the station drives it."""
import pytest

from hfmodem.ax25.connected import callsign
from hfmodem.ax25.frame import address, parse
from hfmodem.brubru.host.runtime import PacketRuntime
from hfmodem.tests.ax25.test_connected import raw
from hfmodem.tests.brubru.test_connected_hosts import Link, wait


@pytest.fixture
def desk():
    link, events = Link(), []
    runtime = PacketRuntime(link, mycall='W9SSJ')
    runtime.start()
    host = runtime.attach('chat', lambda kind, payload: events.append((kind, payload))).host
    runtime.do = lambda text: runtime._call(lambda: host.command(text))
    runtime.write = lambda data: runtime._call(lambda: host.write(data))
    try:
        yield link, runtime, events
    finally:
        runtime.stop()


def sent(link):
    """The next frame out, reported as keyed."""
    wait(lambda: link.requests and link.requests[-1].completion is None)
    link.complete()
    return parse(link.requests[-1].frame)


def test_a_caller_on_an_ssid_is_reported_and_spoken_to_at_once(desk):
    link, runtime, events = desk
    reports = []
    runtime._attachment.host.told = lambda way, text: reports.append((way, text))
    runtime.do('MYCALL W9SSJ W9SSJ-1')
    runtime.do('LISTEN ON')
    runtime.send_frame(raw('K1ABC-7', 'W9SSJ-1', 0x3F, via=('N0DIG',)))
    answer = sent(link)
    assert [callsign(a) for a in answer.addresses] == ['K1ABC-7', 'W9SSJ-1', 'N0DIG'] and answer.control == 0x73
    assert events == [('contact', 1), ('line', 'CONNECTED K1ABC-7 W9SSJ-1 500'), ('idle', None)]
    runtime.write(b'Hi\r')
    assert sent(link).info == b'Hi\r'
    runtime.send_frame(raw('K1ABC-7', 'W9SSJ-1', 0x20, b'B\r', via=('N0DIG',)))
    wait(lambda: ('data', b'B\r') in events)
    assert events[3:] == [('line', 'BUFFER 3'), ('line', 'BUFFER 0'), ('data', b'B\r')]
    runtime.write(b'back')
    assert sent(link).info == b'back'
    assert [(way, line.split(' ack=')[1].strip()) for way, line in reports if ' ack=' in line] == [
        ('rx', '3'), ('tx', '2')]


def test_a_call_goes_through_digipeaters_and_a_refused_frame_is_tried_again(desk):
    link, runtime, events = desk
    runtime.engine.rtt = .1
    runtime.do('CONNECT W9SSJ K1ABC-1 VIA N0DIG,N1DIG-2')
    wait(lambda: link.requests)
    link.complete(okay=False)
    wait(lambda: len(link.requests) == 2)
    assert ('refused', 'no transmitter') in events and runtime._attachment.alive
    call = sent(link)
    assert call.addresses[2:] == (address('N0DIG'), address('N1DIG-2', last=True))
    runtime.send_frame(raw('K1ABC-1', 'W9SSJ', 0x73, command=False, via=('N1DIG-2', 'N0DIG')))
    wait(lambda: ('line', 'CONNECTED W9SSJ K1ABC-1 500') in events)
    assert ('idle', None) not in events


def test_what_a_command_cannot_do_is_said(desk):
    _, runtime, events = desk
    for text in ('CONNECT W9SSJ TOOLONGCALL', 'CONNECT W9SSJ K1ABC VIA', 'CQFRAME W9SSJ-1 500'):
        with pytest.raises(ValueError):
            runtime.do(text)
    assert not events and runtime._attachment.alive


def test_a_reply_written_as_its_caller_leaves_never_reaches_the_next_one(desk):
    link, runtime, events = desk
    runtime.do('LISTEN ON')
    for caller in ('K1ABC', 'N1ABC'):
        runtime.send_frame(raw(caller, 'W9SSJ', 0x3F))
        assert sent(link).control == 0x73
        if caller == 'K1ABC':
            runtime.send_frame(raw(caller, 'W9SSJ', 0x53))
            assert sent(link).control == 0x73
    first, second = (payload for kind, payload in events if kind == 'contact')
    host = runtime._attachment.host
    runtime._call(lambda: host.write(b'for the first\r', first))
    assert not runtime.engine.pending_bytes
    runtime._call(lambda: host.write(b'for the second\r', second))
    assert sent(link).info == b'for the second\r'
