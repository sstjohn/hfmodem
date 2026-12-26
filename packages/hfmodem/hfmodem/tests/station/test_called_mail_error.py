# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A caller's error ends the mail of the station it called: the message leaves
the modem's queue whichever end holds the turn, and the caller is let finish."""
from dataclasses import replace

import numpy as np
import pytest

from hfhost.ptc import PtcClient, PtcError
from hfmodem.besra.arq.session import HOST_BUFFER_LIMIT
from hfmodem.contact.pchat import PtcLink
from hfmodem.shrike import arq
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.shrike.spec import Protocol
from hfmodem.station.listener_mail import MailAnswer
from hfmodem.station.mail import ArdopLoopback, ArdopMail
from hfmodem.tests.bbs.test_ptc_entrance import Memory
from hfmodem.tests.kestrel.test_answerer_greets_first import pair
from hfmodem.tests.station.test_listener import listener as listener
from hfmodem.tests.station.test_listener_dispatch import connect
from hfmodem.winlink import client as mail_client, compose

OPENING = b'[PEER-1-B2FHM$]\rFF\r'
ERROR = b'*** Error check failed on receiving B2 message. [Received data stream not a correct format] -'


@pytest.fixture
def mail(listener, tmp_path):
    text = np.random.default_rng(3).integers(0, 256, 4000, np.uint8).tobytes()
    ended = []
    answer = MailAnswer(listener, client_sid='LOCAL-1', directory=tmp_path, prepare=lambda peer: (
        [compose('W9SSJ', 'K1ABC', 'mail', text, mid='MAIL02290229')], ended.append))
    answer.ended = ended
    yield answer
    answer.close()


def heard(listener, mode, data):
    listener.events[mode].append(('data', data))
    listener.poll()


@pytest.mark.parametrize('bw', ['500', '2300'])
def test_vara_keys_only_its_close_behind_the_callers_error(monkeypatch, listener, mail, bw):
    def answer(host, line):
        if line.startswith('CONNECTED'):
            connect(listener, 'vara', 'W9SSJ-10')

    channel, caller, callee = pair(monkeypatch, bw, answer)
    listener.hosts['vara'] = replace(
        listener.hosts['vara'], command=callee.command, write=callee.write,
        room=lambda: callee.modem.room, clear=callee.modem.withdraw_tx_buffer)

    def on_data(data):
        accepted, end, error = data.partition(b'FS Y\r')
        for part in filter(None, (accepted + end, error)):
            heard(listener, 'vara', part)

    callee.on_data = on_data
    channel.until(lambda: caller.received.endswith(b'>\r'), 'greeting')
    caller.write(OPENING)
    channel.until(lambda: b'F> ' in caller.received and caller.received.endswith(b'\r'), 'proposal')
    offered = len(caller.received)
    caller.write(b'FS Y\r' + ERROR + b'\r')
    channel.until(lambda: caller.closed and callee.closed, 'close')
    session, = mail.ended
    assert session.sent_mids == ['MAIL02290229'] and session.remote_refusal == ERROR.decode()
    assert len(caller.received) == offered
    assert callee.modem.discarded_total > 4000


class Ptc:
    """The station's PTC with a caller on it, its host commands applied by its owner."""

    def __init__(self, listener, protocol):
        self.host = PtcHost(SimPeer(), mycall='W9SSJ')
        self.link = PtcLink(PtcClient(Memory(self.host), channel=31), 'W9SSJ')
        self.link.open(idle=True)
        self.owner = self.host.enable_owner()
        self.host._command('MYLEVEL 4')
        self.arq = self.host.arq
        self.arq.role = arq.IRS
        self.arq._enter_connected()
        self.host.protocol = protocol
        self.link.connected, self.link.peer = True, 'K1ABC'
        listener.hosts['pactor'] = replace(
            listener.hosts['pactor'], write=self.link.write, clear=self.link.clear,
            room=lambda: self.link.room, drained=lambda: self.link.queued == 0)
        connect(listener, 'pactor', 'W9SSJ-10')
        for said in (OPENING, b'FS Y\r'):
            self.link.clear()
            heard(listener, 'pactor', said)
        self.link.poll()
        assert self.arq._outbuf and self.link.outbox


PACTOR = [Protocol.PACTOR1, Protocol.PACTOR2, Protocol.PACTOR3]


@pytest.mark.parametrize('protocol', PACTOR)
def test_pactor_lets_the_caller_finish_its_error(monkeypatch, listener, mail, protocol):
    clock = [1000.]
    monkeypatch.setattr(mail_client, 'time', type('Time', (), dict(monotonic=lambda: clock[0])))
    ptc = Ptc(listener, protocol)
    replies, words = [], []
    send = ptc.host.send_cs

    def answer(cs):
        replies.append(cs)
        return send(cs)

    ptc.host.send_cs = answer
    ptc.host.peer.send_p1_cs = ptc.host.peer.send_p2_cs = words.append
    ptc.host.peer.send_cs = lambda word, **kwargs: words.append(word)
    ptc.arq.on_host_breakin()
    for seq, said in enumerate(ERROR[at:at + 20] for at in range(0, len(ERROR), 20)):
        ptc.arq.on_rx_packet(1, said, seq % 4, True, protocol=protocol)
        if seq == 0:
            assert ptc.arq._breakin_armed and not replies
        heard(listener, 'pactor', said)
        ptc.arq.on_cycle()
        assert ptc.arq.role == arq.IRS, said
        if seq == 0:
            assert replies == [arq.CS_ACK] and words == [0]
            ptc.arq.on_rx_packet(1, said, 0, True, protocol=protocol)
            ptc.arq.on_cycle()
            assert replies == [arq.CS_ACK] * 2 and words == [0, 0]
            assert ptc.arq._repeat_run == 2
        elif seq == 1:
            assert words == [0, 0, 1]
    assert not ptc.arq._outbuf and not ptc.link.outbox and not mail.ended
    clock[0] += mail_client.ERROR_QUIET_S
    listener.poll()
    session, = mail.ended
    assert session.remote_refusal == ERROR.decode()
    assert listener.commands['pactor'][-1] == 'D'


def test_a_clear_from_another_program_leaves_its_break_in(listener, mail):
    ptc = Ptc(listener, Protocol.PACTOR3)
    ptc.arq.on_host_breakin()
    ptc.link._ask('%C')
    assert not ptc.arq._outbuf and ptc.arq._breakin_pending


def test_a_withdrawal_waits_for_the_operation_it_arrives_in(listener, mail):
    ptc = Ptc(listener, Protocol.PACTOR3)
    ptc.arq.on_host_breakin()
    with ptc.owner.operation('packet'):
        ptc.link.clear()
        assert ptc.arq._outbuf
    assert not ptc.arq._outbuf and not ptc.arq._breakin_pending


def test_a_ptc_without_the_command_is_cleared(monkeypatch):
    link = PtcLink(None, 'W9SSJ')
    link.outbox += b'text'
    asked = []

    def ask(text):
        asked.append(text)
        if text.startswith('#'):
            raise PtcError('unsupported command')

    monkeypatch.setattr(link, '_ask', ask)
    link.clear()
    assert asked == ['#WITHDRAW', '%C'] and not link.outbox


def test_ardop_sends_nothing_of_the_message_behind_the_callers_error(listener, mail):
    call = ArdopLoopback('K1ABC', 'W9SSJ-10')
    heard_by_caller = bytearray()

    class Station(ArdopMail):
        def modem_connected(self, remote, bw):
            connect(listener, 'ardop', 'W9SSJ-10')

        def modem_data_received(self, kind, blob):
            if kind == 'ARQ':
                listener.events['ardop'].append(('data', blob))

    class Caller(ArdopMail):
        def modem_connected(self, remote, bw):
            pass

        def modem_data_received(self, kind, blob):
            if kind == 'ARQ':
                heard_by_caller.extend(blob)

    listener.hosts['ardop'] = replace(
        listener.hosts['ardop'], write=call.far.transmit, clear=call.far.purge_buffer,
        command=lambda text: call.far.disconnect() if text == 'DISCONNECT' else None,
        room=lambda: HOST_BUFFER_LIMIT - call.far.queued)
    call.modem.start(Caller(None))
    call.far.start(Station(None))
    call.air.join(call.modem)
    call.air.join(call.far)

    def until(done):
        for _ in range(120):
            if done():
                return
            call.air.run(max_time=call.air.clock + 5, quiet_ticks=400)
            listener.poll()
        pytest.fail(f'{bytes(heard_by_caller)!r}')

    try:
        call.modem.connect('W9SSJ-10')
        until(lambda: heard_by_caller.endswith(b'>\r'))
        call.modem.transmit(OPENING)
        until(lambda: b'F> ' in heard_by_caller and heard_by_caller.endswith(b'\r'))
        offered = len(heard_by_caller)
        call.modem.transmit(b'FS Y\r' + ERROR + b'\r')
        until(lambda: mail.ended and not call.modem.connected and not call.far.connected)
        assert mail.ended[0].remote_refusal == ERROR.decode()
        assert len(heard_by_caller) == offered
    finally:
        call.modem.stop()
        call.far.stop()
