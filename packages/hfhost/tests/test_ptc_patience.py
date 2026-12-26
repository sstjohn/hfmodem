# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Silence while the modem is busy and negative reactions on the wire."""
from itertools import repeat
from unittest.mock import patch

import pytest

from hfhost import ptc
from hfmodem.core.hostmode import Modem


class Endpoint:
    def __init__(self, delay):
        self.delay = delay
        self.now = 0.
        self.sent = []
        self.reply = b""

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def write(self, data):
        self.sent.append((self.now, data))

    def read(self, size):
        if self.now < self.delay:
            return b""
        out, self.reply = self.reply, b""
        return out


def frame(channel, code, payload=b''):
    body = bytes((channel, code)) + payload
    return ptc.HEADER + ptc.stuff(body + ptc.crc16(body).to_bytes(2, 'little'))


def ok(channel):
    return frame(channel, ptc.OK)


class Scheduled(Endpoint):
    """Each write schedules zero or more reads, with delays relative to the write."""

    def __init__(self, *actions):
        super().__init__(0)
        self.actions = iter(actions)
        self.pending = []

    def write(self, data):
        super().write(data)
        self.pending.extend((self.now + delay, chunk) for delay, chunk in next(self.actions))

    def read(self, size):
        if self.pending and self.pending[0][0] <= self.now:
            return self.pending.pop(0)[1]
        return b''


def test_late_status_copy_cannot_answer_the_general_poll():
    status = frame(31, ptc.MSG, b'0 0 0 0 0 0\0')
    poll = frame(255, ptc.MSG, b'\0')
    wire = Scheduled([(.4, status)], [(.16, status)], [(.12, poll)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.status().state == 0
        assert client.ask('G', 255) == ptc.Response(255, ptc.MSG)
    assert client.repeats == 1


@pytest.mark.parametrize('delay,repeats', [(.2, 0), (.3, 1), (1., 4)])
@pytest.mark.parametrize('text', [b'old', b'new'])
def test_late_copy_cannot_answer_a_slow_poll_on_the_same_channel(delay, repeats, text):
    old = frame(31, ptc.MSG, b'old\0')
    fresh = frame(31, ptc.MSG, text + b'\0')
    replies = [(delay + .01 * i, fresh) for i in range(1, repeats + 2)]
    check = [[(.06, frame(0, ptc.MSG, b'0 0\0'))]] if repeats and old == fresh else []
    wire = Scheduled([(.4, old)], [(.16, old)], replies, *repeat([], repeats),
                     *check, [(.08, ok(31))])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').text == 'old'
        assert client.ask('G') == ptc.Response(31, ptc.MSG, text)
        assert wire.now == pytest.approx(.41 + delay, abs=.002)
        assert client.ask('G').code == ptc.OK
    assert client.repeats == 1 + repeats


def test_one_shot_disconnect_reaches_a_stalled_modem():
    executed = []

    def handle(packet):
        executed.append(packet.data)
        return ok(packet.channel)

    modem = Modem(handle)

    class Stalled(Endpoint):
        consumed = 0

        def read(self, size):
            if self.consumed < len(self.sent):
                sent, data = self.sent[self.consumed]
                if self.now >= sent + self.delay:
                    self.consumed += 1
                    return modem.feed(data)
            return b''

    wire = Stalled(0)
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        client.ask('L')
        wire.delay = .4
        assert client.ask('G').code == client.ask('G').code == ptc.OK
        assert executed == [b'L', b'G', b'G']
        start = wire.now
        wire.delay = 13
        with pytest.raises(ptc.PtcError, match='no reaction'):
            client.ask('G')
        before = len(wire.sent)
        sent = wire.now
        with pytest.raises(ptc.PtcError, match='after 0 repeats'):
            client.ask('DD', retries=0)
        assert wire.sent[before:] == [(sent, ptc.Packet(31, True, b'DD', counter=1).encode())]
        assert wire.now < start + 13
        wire.sleep(start + 13 - wire.now)
        wire.delay = 0
        while wire.read(4096):
            pass
        assert executed == [b'L', b'G', b'G', b'L', b'DD']


@pytest.mark.parametrize('late', [False, True])
def test_poll_after_one_shot_gets_its_own_answer(late):
    answer = ok(31)
    fresh = frame(31, ptc.MSG, b'new\0')
    wire = Scheduled([(.4, answer)], [(.16, answer)], [(.4, answer)], [(.16, answer)],
                     [(.3 if late else .05, frame(31, ptc.MSG, b'call\0'))],
                     *([[(.1, ok(0))]] if late else []), [(.1, fresh)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == client.ask('G').code == ptc.OK
        before = len(wire.sent)
        if late:
            with pytest.raises(ptc.PtcError, match='after 0 repeats'):
                client.ask('I', retries=0)
        else:
            assert client.ask('I', retries=0).text == 'call'
        assert len(wire.sent) == before + 1
        assert client.ask('G').text == 'new'


def test_several_repeats_split_and_share_reads_with_the_next_answer():
    old = ok(31)
    fresh = frame(31, ptc.DATA, b'\x02a\xaab')
    wire = Scheduled([(.8, old + old)], [], [], [(.06, old[:3])],
                     [(.02, old[3:] + old + fresh)], [(0, old)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        assert client.ask('G') == ptc.Response(31, ptc.DATA, b'a\xaab')
        assert client.ask('G').code == ptc.OK
    assert client.repeats == 3


def test_copies_already_read_leave_no_wait_for_an_identical_answer():
    answer = ok(31)
    wire = Scheduled([(.6, answer * 3)], [], [], [(0, answer)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        start = wire.now
        assert client.ask('G').code == ptc.OK
        assert wire.now == start
    assert client.repeats == 2


def test_copies_keep_arriving_until_the_fresh_reply():
    old = ok(31)
    fresh = frame(31, ptc.DATA, b'\x02new')
    copies = [(.014 * i, old) for i in range(1, 7)]
    wire = Scheduled([(1.6, old)], [], [], [], [], [], [], copies + [(.098, fresh)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        assert client.ask('G') == ptc.Response(31, ptc.DATA, b'new')
    assert client.repeats == 6


def test_a_fresh_header_after_a_copy_gets_the_full_frame_window():
    answer = ok(31)
    fresh = frame(31, ptc.DATA, b'\x02new')
    wire = Scheduled([(.4, answer)], [(.16, answer)], [(.03, fresh[:2]), (.24, fresh[2:])])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        assert client.ask('G') == ptc.Response(31, ptc.DATA, b'new')
    assert client.repeats == 1


@pytest.mark.parametrize('lost', [1, 3])
@pytest.mark.parametrize('channel', [31, 0])
def test_missing_copies_cost_one_timeout_each_across_five_equal_polls(lost, channel):
    answer = ok(channel)
    other = 0 if channel else 1
    status = frame(other, ptc.MSG, b'0 0\0')
    wire = Scheduled([(lost * ptc.NACK_TIMEOUT + .05, answer)], *repeat([], lost),
                     *repeat([(0, answer)], lost + 1), [(0, status)],
                     *repeat([(0, answer)], 4), [(0, ok(4))])
    client = ptc.PtcClient(wire, channel=channel)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        start = wire.now
        for _ in range(5):
            assert client.ask('G') == ptc.Response(channel, ptc.OK)
        assert wire.now - start == pytest.approx(lost * ptc.NACK_TIMEOUT, abs=.004)
        start = wire.now
        assert client.ask('G', 4).channel == 4
        assert wire.now == start
    assert client.repeats == 2 * lost
    assert [data for _, data in wire.sent if ptc.unstuff(data[2:])[0] == other] == [
        ptc.Packet(other, True, b'L', counter=1).encode()]


@pytest.mark.parametrize('code,payload', [
    (ptc.OK, b''), (ptc.MSG, b'one\0'), (ptc.FAIL, b'one\0'), (ptc.LINK, b'one\0'),
    (ptc.MON_HEADER, b'one\0'), (ptc.MON_HEADER_INFO, b'one\0'),
    (ptc.MON_INFO, b'\x02one'), (ptc.DATA, b'\x02one'), (ptc.SENT_ECHO, b'\x02one'),
])
def test_late_channel_output_is_delivered_once(code, payload):
    reply = frame(31, code, payload)
    wire = Scheduled([(0, ok(31))], [(.4, reply)], [(.16, reply)],
                     [(.02, frame(31, ptc.DATA, b'\x02two'))], [(0, ok(31))])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        client.ask('I')
        assert [client.ask('G') for _ in range(3)] == [
            ptc.Response(31, code, b'one' if payload else b''), ptc.Response(31, ptc.DATA, b'two'),
            ptc.Response(31, ptc.OK)]
    assert client.repeats == 1


@pytest.mark.parametrize('fault', ['crc', 'request'])
def test_a_nack_between_repeats_accounts_for_one_reaction(fault):
    answer = ok(31)
    bad = answer[:-1] + bytes([answer[-1] ^ 1]) if fault == 'crc' else ptc.REQUEST
    wire = Scheduled([], [(.01, bad)], [(.01, answer), (.02, answer)], [(.05, answer)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        assert client.deframer.nacks == 1
        start = wire.now
        assert client.ask('G').code == ptc.OK
        assert wire.now - start == pytest.approx(.05, abs=.002)
    assert client.repeats == 2


@pytest.mark.parametrize('fault', ['crc', 'request'])
def test_a_damaged_late_repeat_does_not_cancel_the_next_answers_copy(fault):
    old = ok(31)
    bad = old[:-1] + bytes([old[-1] ^ 1]) if fault == 'crc' else ptc.REQUEST
    fresh = frame(31, ptc.MSG, b'new\0')
    delay = .3 if fault == 'crc' else .05
    wire = Scheduled([(.4, old)], [(.16, bad)], [(delay, fresh)], [(.06, fresh)], [(.1, old)])
    client = ptc.PtcClient(wire, channel=31)
    with patch.object(ptc, 'time', wire):
        assert client.ask('G').code == ptc.OK
        assert client.ask('G').text == 'new'
        assert client.ask('G').code == ptc.OK
    assert client.deframer.nacks == 1
    assert client.repeats == 2


@pytest.mark.parametrize('delay', [1.3, 3.0])
def test_one_held_reaction_does_not_end_the_contact(delay):
    wire = Endpoint(0)
    client = ptc.PtcClient(wire)
    with patch.object(ptc, 'time', wire):
        wire.reply = ok(4)
        client.ask('I')
        wire.delay, wire.reply = delay, ok(4)
        assert client.ask('G').code == ptc.OK
        assert delay <= wire.now < delay + .01
        first, *copies = [frame for _, frame in wire.sent]
        assert ptc.unstuff(first[2:])[1] == 0xc1
        assert ptc.unstuff(copies[0][2:])[1] == 0x01
        assert len(set(copies)) == 1
        assert wire.sent[2][0] == pytest.approx(.25, abs=.002)
        wire.reply = ok(31)
        assert client.ask('G', channel=31).channel == 31
        assert ptc.unstuff(wire.sent[-1][1][2:])[1] == 0x81


def test_silent_modem_exhausts_a_bounded_cycle_budget():
    wire = Endpoint(float('inf'))
    with patch.object(ptc, 'time', wire), pytest.raises(ptc.PtcError, match='no reaction'):
        ptc.PtcClient(wire).ask('G')
    assert 10.4 < wire.now < 11
    assert len(wire.sent) == 42
    assert len({frame for _, frame in wire.sent}) == 1


def test_requests_do_not_get_the_silence_budget():
    wire = Endpoint(0)
    wire.read = lambda size: ptc.REQUEST
    with patch.object(ptc, 'time', wire), pytest.raises(ptc.PtcError, match='after 3 repeats'):
        ptc.PtcClient(wire).ask('G')
    assert len(wire.sent) == 4
    assert wire.now == 0


def test_partial_reply_keeps_its_header_watchdog_and_frame_limit():
    wire = Endpoint(.2)
    wire.reply = ptc.HEADER
    with patch.object(ptc, 'time', wire), pytest.raises(ptc.PtcError, match='after 3 repeats'):
        ptc.PtcClient(wire).ask('G')
    assert wire.sent[1][0] == pytest.approx(.45, abs=.002)
    assert len(wire.sent) == 4
    assert wire.now == pytest.approx(1.2, abs=.005)


def test_explicit_probe_still_expires_after_one_window():
    wire = Endpoint(float('inf'))
    with patch.object(ptc, 'time', wire), pytest.raises(ptc.PtcError, match='after 0 repeats'):
        ptc.PtcClient(wire).status(timeout=.1, retries=0)
    assert len(wire.sent) == 1
    assert wire.now == pytest.approx(.1, abs=.002)
