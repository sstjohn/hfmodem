# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The mail client's bytes on a modem that reports from its own threads."""
import threading
from types import SimpleNamespace

import pytest

from hfmodem.core.contact_end import CallAnswer
from hfmodem.station import mail_call
from hfmodem.station.mail_call import MailCall
from hfmodem.winlink import B2FSession, compose


class Modem:
    """Holds its own lock through every report, and reports from inside `transmit`."""
    ROOM = 10

    def __init__(self):
        self.lock, self.sent, self.held = threading.RLock(), bytearray(), 0
        self.call, self.gate = None, None

    @property
    def room(self):
        return self.ROOM - self.held

    def transmit(self, data):
        if self.gate:
            self.gate()
        with self.lock:
            self.sent += data
            self.held += len(data)
            self.call.modem_buffer(self.held)

    def acknowledge(self):
        with self.lock:
            self.held = 0
            self.call.modem_buffer(0)


@pytest.fixture
def modem():
    modem = Modem()
    modem.call = MailCall(modem, B2FSession('N0CALL', target='N1CALL'), 'mercury')
    modem.call.connected = True
    return modem


def test_sabir_station_mail_moves_bytes_both_ways():
    from hfmodem.tests.sabir.test_hostapi import _StubAir

    def endpoint(source, target, role, mid):
        rig = SimpleNamespace(max_key_s=30, ptt=SimpleNamespace(settle_s=0))
        station = SimpleNamespace(cfg=SimpleNamespace(rig=rig))
        lane = SimpleNamespace(waveform=SimpleNamespace(name='sabir'), station=station, air=_StubAir())
        modem = mail_call.attach(lane, lambda: False)
        message = compose(source, target, 'report', 'hello', mid=mid)
        session = B2FSession(source, target=target, role=role, outbox=[message])
        call = MailCall.on_lane(modem, session, lane)
        modem.start(call)
        modem.set_mycall([source])
        modem.set_bandwidth('500')
        return call, modem.modem

    a, caller = endpoint('K1ABC', 'W9SSJ-10', 'calling', 'CALLER000001')
    b, answer = endpoint('W9SSJ-10', 'K1ABC', 'answering', 'ANSWER000001')
    answer.configure_data(bandwidth_hz=500)
    answer.set_calls(['W9SSJ', 'W9SSJ-10'])
    answer.set_listen(True)
    a.modem.connect('K1ABC', 'W9SSJ-10')
    for _ in range(300):
        for end, peer, call in ((caller, answer, a), (answer, caller, b)):
            end.after_step()
            if call.connected:
                call.client.poll()
                call.client.session.wait_saved()
            if not end.link.outbox and end.fsm._kind == 'turnreq' and end.fsm._deadline:
                end.fsm.on_timer(end.fsm._deadline)
            while end.link.outbox:
                peer.link.on_air(end.link.outbox.pop(0))
        if a.client.done and b.client.done and a.confirmed() == a._given and b.confirmed() == b._given:
            break
    assert a.client.done and b.client.done
    assert a.confirmed() == a._given > 0 and b.confirmed() == b._given > 0
    assert a.display_confirmed() == a._given and b.display_confirmed() == b._given
    assert a.client.session.sent_mids == ['CALLER000001']
    assert b.client.session.sent_mids == ['ANSWER000001']
    a.modem.disconnect()
    for _ in range(10):
        for end, peer in ((caller, answer), (answer, caller)):
            if not end.link.outbox and end.fsm._deadline:
                end.fsm.on_timer(end.fsm._deadline)
            while end.link.outbox:
                peer.link.on_air(end.link.outbox.pop(0))
        if a.down and b.down:
            break
    assert a.down and a.orderly and b.down and b.orderly
    a.modem.stop()
    b.modem.stop()


@pytest.mark.parametrize('reply', ['refusal', 'disconnect', 'local'])
def test_only_a_sabir_reply_counts_as_an_answer(reply):
    from hfmodem.sabir.arq import wire
    from hfmodem.tests.sabir.test_hostapi import _StubAir

    rig = SimpleNamespace(max_key_s=30, ptt=SimpleNamespace(settle_s=0))
    lane = SimpleNamespace(waveform=SimpleNamespace(name='sabir'), air=_StubAir(),
                           station=SimpleNamespace(cfg=SimpleNamespace(rig=rig)))
    modem = mail_call.attach(lane, lambda: False)
    call = MailCall.on_lane(modem, B2FSession('K1ABC', target='W9SSJ'), lane)
    modem.start(call)
    modem.set_bandwidth('500')
    modem.connect('K1ABC', 'W9SSJ')
    fsm = modem.modem.fsm
    if reply == 'refusal':
        fsm.on_control(wire.Control.connect(fsm.session, wire.capabilities([4]), 'W9SSJ',
                                            ack=True, xh=wire.CFAIL, destination='K1ABC'))
        assert call.answer == 'W9SSJ answered but our Sabir capabilities do not match'
    elif reply == 'disconnect':
        fsm.on_control(wire.Control.ident(wire.DISC, fsm.session, 'W9SSJ'))
        assert call.answer == 'W9SSJ ended the call before the link came up'
    else:
        modem.modem.transmission('refused', 'station moved')
        assert call.failure == 'station moved' and call.answer is None
    assert call.down and not call.connected
    modem.stop()


def test_accepted_mail_bandwidth(modem):
    seen = []
    width = SimpleNamespace(connected=lambda mode, bw: seen.append((mode, bw)))
    lane = SimpleNamespace(waveform=SimpleNamespace(name='mercury'), station=SimpleNamespace(rx_width=width))
    call = MailCall.on_lane(modem, B2FSession('N0CALL', target='N1CALL'), lane)
    call.modem_connected('N0CALL', 'N1CALL', 500)
    assert seen == [('mercury', 500)]


def test_bytes_go_in_order_as_far_as_there_is_room(modem):
    modem.call.send(b'0123456789abcdefghijklm')
    assert modem.sent == b'0123456789' and modem.call.confirmed() == 0
    for _ in range(3):
        modem.acknowledge()
        modem.call.push()
    assert modem.sent == b'0123456789abcdefghijklm' and modem.call.written
    assert modem.call.confirmed() == 23


def test_a_report_made_while_a_write_waits_for_the_modem_returns(modem):
    modem.ROOM = 4096
    modem.call.send(bytes(101))
    reported = threading.Event()

    def report():
        modem.acknowledge()
        reported.set()

    def gate():
        modem.gate = None
        threading.Thread(target=report, daemon=True).start()
        assert reported.wait(5)
    modem.gate = gate
    modem.call.send(bytes(1749))
    assert modem.sent == bytes(1850)
    assert modem.call.confirmed() == 101
    modem.call.modem_buffer(1749 - 72)
    assert modem.call.confirmed() == 101 + 72
    modem.acknowledge()
    assert modem.call.confirmed() == 1850


def test_bytes_for_a_link_that_has_just_ended_are_no_error(modem):
    def gate():
        raise ValueError('disconnected')
    modem.gate = gate
    modem.call.send(b'abc')
    assert modem.sent == b'' and modem.call.written
    modem.call.modem_over(False, 0)
    assert modem.call.confirmed() == 0


def test_only_bytes_given_before_keying_count_and_the_screen_never_waits(modem):
    call = modem.call
    call.send(b'abc')
    assert call.in_flight() == 0
    call.modem_ptt(True)
    call.send(b'defgh')
    call.modem_ptt(False)
    call.modem_buffer(6)
    seen = []
    with call._lock, modem.lock:
        reader = threading.Thread(target=lambda: seen.append((call.confirmed(), call.in_flight())), daemon=True)
        reader.start()
        reader.join(2)
    assert seen == [(2, 1)]
    call.modem_ptt(True)
    assert call.in_flight() == 6
    modem.acknowledge()
    assert call.confirmed() == 8 and call.in_flight() == 0


def test_clear_prefers_withdrawal(modem):
    actions = []
    modem.clean_tx_buffer = lambda: actions.append('clean')
    modem.withdraw_tx_buffer = lambda: actions.append('withdraw')
    modem.call.send(b'0123456789abc')
    modem.call.clear()
    assert actions == ['withdraw'] and modem.call.written


def test_a_discard_is_not_an_acknowledgement(modem):
    modem.clean_tx_buffer = modem.acknowledge
    call = modem.call
    call.send(b'abc')
    call.modem_ptt(True)
    call.modem_buffer(2)
    call.clear()
    assert modem.held == 0
    assert call.confirmed() == 1


def test_only_the_reported_facts_are_on_each_over(modem, capsys):
    call = modem.call
    call.modem_ptt(True)
    call.modem_ptt(False)
    call.modem_snr(-2)
    call.modem_snr(0)
    call.modem_bitrate(2, 1200, False)
    call.modem_data_received(b'hello')
    call.modem_bitrate(1, 600, True)
    call.modem_ptt(True)
    call.modem_ptt(False)
    assert capsys.readouterr().out.splitlines() == [
        '  mercury tx transmitting', 'PTT ON', 'PTT OFF',
        '  mercury rx heard, -2 dB SNR',
        '  mercury rx 5 bytes delivered, 0 dB SNR, 1200 bit/s',
        '  mercury tx transmitting, 600 bit/s', 'PTT ON', 'PTT OFF']


@pytest.mark.parametrize('when', ['calling', 'connected', 'disconnecting'])
@pytest.mark.parametrize('answers', [True, False])
def test_a_stop_leaves_once_and_an_abort_is_no_confirmation(when, answers, monkeypatch, capsys):
    from hfmodem.core import goodbye

    now, events = [0.], []
    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda seconds: now.__setitem__(0, now[0] + 1)))
    stopped = threading.Event()
    session = B2FSession('N0CALL', target='N1CALL')

    class Peer:
        def start(self, observer):
            self.call = observer
            leave = observer.client.leave
            def leaving():
                events.append('leave')
                leave()
            observer.client.leave = leaving

        def set_mycall(self, calls):
            assert calls == ['N0CALL']

        def set_bandwidth(self, width):
            assert width == '1200'

        def connect(self, source, target):
            if when != 'calling':
                self.call.modem_connected(source, target, '1200')
            if when != 'disconnecting':
                stopped.set()

        def clean_tx_buffer(self):
            events.append('clear')

        def disconnect(self):
            events.append('disconnect')
            stopped.set()
            if answers and when != 'disconnecting':
                self.call.modem_disconnected()

        def abort(self):
            events.append('abort')
            self.call.modem_disconnected()

        def stop(self):
            events.append('stop')

    peer = Peer()
    if answers and when == 'disconnecting':
        def answer(seconds):
            now[0] += 1
            if 'leave' in events:
                peer.call.modem_disconnected()
        monkeypatch.setattr(mail_call.time, 'sleep', answer)
    lane = SimpleNamespace(waveform=SimpleNamespace(name='data2g'), revive=lambda: True, active=False,
                           advice=None, modem_factory=lambda: peer)
    assert mail_call.run_exchange(lane, session, 'N1CALL', 1200, timeout=0, stopped=stopped.is_set) == 1
    assert events.count('leave') == events.count('disconnect') == 1
    assert events[-1] == 'stop'
    if when != 'disconnecting':
        assert events[:3] == ['leave', 'clear', 'disconnect']
    if not answers:
        assert events[-2] == 'abort' and 20 <= now[0] <= 21
    out = capsys.readouterr().out
    expected = (goodbye.NOT_LINKED if when == 'calling' else
                goodbye.CLOSED if answers else goodbye.unconfirmed(20))
    assert out.index('session ended:') < out.index('result: no message went or came') < out.index(expected)
    assert 'mail: exchange complete' not in out


@pytest.mark.parametrize('last_reply, closed, stop, end', [
    (120, 125, None, 125),
    (60, None, None, 150),
    (300, None, None, 300),
    (300, None, 115, 135),
])
def test_close_waits_for_replies_within_the_call_and_stop_limits(last_reply, closed, stop, end, monkeypatch):
    now, events = 0, []
    modem = Modem()
    modem.session = SimpleNamespace(last_rx=0, peer_id_until=0)
    session = SimpleNamespace(done=True, turn_due=False, log_lines=[], stage='finished')
    call = modem.call = MailCall(modem, session, 'data2g')
    call.connected = True
    call.send(b'FQ\r')
    modem.disconnect = lambda: events.append('disconnect')
    modem.clean_tx_buffer = lambda: events.append('clear')
    modem.abort = lambda: events.append('abort')
    modem.stop = lambda: events.append('stop')

    def sleep(_):
        nonlocal now
        now += 5
        assert now <= 305
        if now <= last_reply and now % 30 == 0:
            modem.session.last_rx = now
            call.modem_snr(-2)
        if now == closed:
            modem.acknowledge()
            call.modem_over(True, 0)
            call.modem_disconnected()

    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    mail_call.close(SimpleNamespace(active=False), call, lambda: now == stop, 30)
    assert now == end and events.count('disconnect') == 1 and events[-1] == 'stop'
    assert ('abort' in events) == (closed is None)
    assert call.orderly == (closed is not None)


@pytest.mark.parametrize('post', [False, True])
@pytest.mark.parametrize('refused', [False, True])
def test_an_answer_before_link_up_is_distinct_from_a_local_warning(post, refused, capsys):
    from hfmodem.goshawk.session import refusal

    modem = Modem()
    lane = SimpleNamespace(waveform=SimpleNamespace(name='data2g'), revive=lambda: True, active=False,
                           modem_factory=lambda: modem)
    modem.start = lambda observer: setattr(modem, 'call', observer)
    modem.set_mycall = modem.set_bandwidth = lambda value: None
    modem.stop = lambda: None

    def connect(source, target):
        if refused:
            modem.call.modem_warning(CallAnswer(refusal(target, 2, 0)))
            modem.call.modem_warning(CallAnswer(refusal(target, 2, 0)))
        modem.call.modem_warning('Data2G receive queue overflow')
        modem.call.modem_over(False, 0)
        modem.call.modem_disconnected()

    modem.connect = connect
    if post:
        session = SimpleNamespace(operator='N0CALL', called='KO0OOO', credential=SimpleNamespace(address='a@b.example'),
                                  done=False, failure=None, log_lines=[], stage='calling',
                                  sent=[], received=[], link_lost=lambda: None)
        assert mail_call.run_radiopost(lane, session, 500) == 1
    else:
        session = B2FSession('N0CALL', target='KO0OOO')
        assert mail_call.run_exchange(lane, session, 'KO0OOO', 500) == 1
    out = capsys.readouterr().out
    reason = 'KO0OOO heard us but is not listening for calls'
    assert ('call answered: ' + reason in out) == refused
    assert out.count(reason) == int(refused)
    assert ('session ended: no link\n' in out) == refused
    assert ('nothing answered' in out) != refused


@pytest.fixture(params=['mercury', 'data2g', 'aether', 'ion'])
def exchange(request, monkeypatch):
    modem = Modem()
    mode = request.param
    if mode == 'sabir':
        from hfmodem.sabir.host import modem_core
        monkeypatch.setattr(modem_core, 'MailModem', lambda lane: modem)
        modem.display_confirmed = 0
    lane = SimpleNamespace(waveform=SimpleNamespace(name=mode), revive=lambda: True, active=False,
                           advice=None, modem_factory=lambda: modem)
    modem.start = lambda observer: setattr(modem, 'call', observer)
    modem.set_mycall = modem.set_bandwidth = lambda value: None
    modem.clean_tx_buffer = modem.stop = lambda: None
    modem.disconnect = lambda: modem.call.modem_disconnected()
    modem.now = 0
    if mode == 'data2g':
        modem.session = SimpleNamespace(last_rx=0, peer_id_until=0)
    else:
        modem.state = SimpleNamespace(last=None)

    def run(tick, *, connect_at=0, outbox=(), closes=True, inbox_store=None, **options):
        if not closes:
            modem.disconnect = modem.abort = lambda: None
        session = B2FSession('N0CALL', target='N1CALL', outbox=list(outbox), inbox_store=inbox_store)

        def connect(source, target):
            if modem.now == connect_at:
                modem.call.modem_connected(source, target, '500')
                if mode == 'data2g':
                    modem.call.modem_snr(0)

        def sleep(seconds):
            if modem.call.down:
                return
            modem.now += 30
            assert modem.now <= 3600
            if not modem.call.connected:
                connect('N0CALL', 'N1CALL')
            else:
                tick(modem)

        modem.connect = connect
        monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: modem.now, sleep=sleep))
        code = mail_call.run_exchange(lane, session, 'N1CALL', 500, **options)
        return code, modem.now

    return run


@pytest.mark.parametrize('duplicate', [False, True])
def test_mail_selected_at_the_greeting_counts_in_both_directions(exchange, capsys, duplicate, tmp_path):
    from contextlib import closing
    from hfmodem.mailroom.room import Room
    from hfmodem.winlink import InboxStore

    message = compose('N0CALL', 'N1CALL', 'report', b'text', mid='OWN000000001')
    reply = compose('N1CALL', 'N0CALL', 'reply', b'back', mid='REPLY0000001')
    peer = B2FSession('N1CALL', role='answering', target='N0CALL', outbox=[reply])
    if duplicate:
        peer.inbox.append(message)
    data = peer.start()

    def step(modem):
        nonlocal data
        if data:
            modem.call.modem_data_received(data)
            modem.call.client.session.wait_saved(5)
            data = b''
        else:
            data = peer.feed(bytes(modem.sent))
            modem.sent.clear()
            modem.acknowledge()

    path = tmp_path / 'mailroom' / 'room.db'
    with closing(Room.open(path, mycall='N0CALL', outbox=tmp_path / 'outbox')) as room:
        code, _ = exchange(step, outbox=[message], inbox_store=InboxStore(room=room))
    out = capsys.readouterr().out
    assert code == int(duplicate), out
    assert 'result: received "reply"' in out
    if duplicate:
        assert 'session ended: not sent: OWN000000001' in out
        assert 'the other station already had it' in out
    else:
        assert 'session ended: the exchange finished' in out and 'result: sent "report"' in out


def test_greeting_selects_one_message_and_ff_confirms_it(exchange, capsys, tmp_path):
    from contextlib import closing
    from hfmodem.mailroom.room import Room
    from hfmodem.winlink import InboxStore

    message = compose('N0CALL', 'N1CALL', 'report', b'text', mid='OWN000000001')
    replies = iter([b'[RMS-1.0-B2FHM$]\rN1CALL>\r', b'FS Y\r', b'FF\r'])

    def step(modem):
        call = modem.call
        modem.ROOM = 4096
        reply = next(replies)
        if reply.startswith(b'FS'):
            assert b'FC EM OWN000000001' in modem.sent
            modem.gate = modem.acknowledge
        else:
            modem.acknowledge()
        modem.sent.clear()
        call.modem_data_received(reply)
        modem.gate = None
        if reply.startswith(b'FS'):
            first, last = call.client.session.proposals[0].span
            assert call.confirmed() == first < last
            assert f'0/{last - first} bytes confirmed' in call.client.screen.describe()
        elif reply == b'FF\r':
            assert modem.sent == b'FQ\r'
            assert call.client.session.proposals[0].confirmed

    with closing(Room.open(tmp_path / 'room.db', mycall='N0CALL', outbox=tmp_path / 'outbox')) as room:
        code, _ = exchange(step, outbox=[message], inbox_store=InboxStore(room=room))
    out = capsys.readouterr().out
    assert code == 0 and 'exchange failed' not in out
    assert 'session ended: the exchange finished and the link was closed' in out
    assert 'result: sent "report" (OWN000000001)' in out


def test_slow_mail_can_finish_after_ten_minutes(exchange, capsys):
    message = compose('N0CALL', 'N1CALL', 'slow', bytes(range(256)), mid='OWN000000001')
    peer = B2FSession('N1CALL', role='answering', target='N0CALL')
    reply = peer.start()

    def step(modem):
        nonlocal reply
        if reply:
            modem.call.modem_data_received(reply)
            reply = b''
        else:
            reply = peer.feed(bytes(modem.sent))
            modem.sent.clear()
            modem.acknowledge()

    code, elapsed = exchange(step, outbox=[message])
    assert code == 0 and elapsed > 600, capsys.readouterr().out
    assert [m.mid for m in peer.inbox] == [message.mid]


def test_confirmed_mail_is_sent_though_the_close_is_not_confirmed(exchange, capsys):
    message = compose('N0CALL', 'N1CALL', 'sent', b'text', mid='OWN000000001')
    peer = B2FSession('N1CALL', role='answering', target='N0CALL')
    reply = peer.start()

    def step(modem):
        nonlocal reply

        def disconnect():
            modem.call.modem_told('tx', 'data, 1 part')
            modem.acknowledge()
            modem.call.modem_over(False, 0)
            modem.call.modem_disconnected()
        modem.disconnect = disconnect
        if reply:
            modem.call.modem_data_received(reply)
            reply = b''
        else:
            reply = peer.feed(bytes(modem.sent))
            modem.sent.clear()
            modem.acknowledge()

    code, _ = exchange(step, outbox=[message])
    out = capsys.readouterr().out
    assert code == 0 and 'mail: exchange complete' in out and 'exchange failed' not in out
    assert 'session ended: the message was sent and confirmed; N1CALL did not confirm the close' in out


def test_our_transmissions_and_other_stations_do_not_break_silence(exchange, capsys):
    def step(modem):
        modem.call.modem_bitrate(1, 600, True)
        modem.call.modem_ptt(True)
        modem.call.modem_ptt(False)
        modem.call.modem_cqframe('N2CALL', '500', 3)
        if modem.call.mode == 'data2g':
            modem.call.modem_snr(3)

    assert exchange(step) == (1, 600)
    out = capsys.readouterr().out
    assert 'mail: nothing heard from N1CALL for 600 s — closing the link (waiting for N1CALL, stage ' in out
    assert 'session ended: nothing heard from N1CALL for 600 s and the link was closed' in out


def test_replies_without_mail_end_after_seven_minutes(exchange, capsys):
    def answer(modem):
        if modem.call.mode == 'data2g':
            modem.session.last_rx = modem.session.peer_id_until = modem.now
        modem.call.modem_snr(0)

    assert exchange(answer) == (1, 420)
    assert 'mail: N1CALL answers, but no mail has moved for 7 minutes — closing the link (' in capsys.readouterr().out


def test_pieces_of_an_unconfirmed_block_are_mail_that_moves(exchange, capsys):
    left = [40000]

    def answer(modem):
        if modem.call.mode == 'data2g':
            modem.session.last_rx = modem.session.peer_id_until = modem.now
        modem.call.modem_snr(0)
        if modem.now % 300 == 0 and modem.now <= 1500:
            modem.call._given = 50000
            left[0] -= 1000
            modem.call.modem_arrived(left[0])

    code, ended = exchange(answer)
    assert code == 1 and ended > 1500
    assert 'no mail has moved for 7 minutes' in capsys.readouterr().out


def test_silence_counts_from_link_up(exchange):
    assert exchange(lambda modem: None, connect_at=540) == (1, 1140)


def test_short_mail_timeout_ends_call_before_a_late_answer(exchange):
    assert exchange(lambda modem: None, connect_at=120, timeout=60) == (1, 60)


def test_a_call_nobody_answers_has_no_close_to_confirm(exchange, capsys):
    assert exchange(lambda modem: None, connect_at=9999, timeout=60, closes=False)[0] == 1
    out = capsys.readouterr().out
    assert 'session ended: no link — nothing answered' in out and 'confirm' not in out


def test_mail_progress_cannot_extend_the_hour(exchange, capsys):
    assert exchange(lambda modem: modem.call.modem_data_received(b'x')) == (1, 3600)
    assert 'mail: the 60-minute limit of one mail call was reached' in capsys.readouterr().out


def test_a_short_acknowledgement_or_link_id_breaks_silence(exchange):
    def step(modem):
        if modem.now == 60:
            if modem.call.mode == 'mercury':
                modem.state.last = modem.now
            else:
                if modem.call.mode == 'data2g':
                    modem.session.peer_id_until = modem.now + 3.5
                modem.call.modem_snr(0)

    assert exchange(step, timeout=90) == (1, 150)


def test_a_modem_that_describes_its_bursts_replaces_our_summary(modem, capsys):
    call = modem.call
    call.modem_told('tx', 'poll, 1200 Hz QPSK 1/17, 1.4 s: asks what arrived')
    call.modem_ptt(True)
    call.modem_ptt(False)
    call.modem_told('rx', 'answer, 500 Hz 16 tones 1/2, 5.2 s, 19 dB SNR')
    call.modem_snr(19)
    call.modem_snr(20)
    assert call.frames_heard == 2
    assert capsys.readouterr().out.splitlines() == [
        '  mercury tx poll, 1200 Hz QPSK 1/17, 1.4 s: asks what arrived', 'PTT ON', 'PTT OFF',
        '  mercury rx answer, 500 Hz 16 tones 1/2, 5.2 s, 19 dB SNR']


def test_our_fq_is_shown_when_it_goes_out_and_when_it_is_confirmed(modem, capsys):
    call = modem.call
    call.client.session.our_fq = True
    call.send(b'FQ\r')
    call.modem_told('tx', 'answer, 190 Hz QPSK 1/3, 3.6 s')
    assert 'FQ' not in capsys.readouterr().out
    call.modem_told('tx', 'data, 560 Hz 16-point 1/3, 1 part, 2.4 s')
    call.modem_told('tx', 'data, 560 Hz 16-point 1/3, 1 part, 2.4 s')
    modem.acknowledge()
    modem.acknowledge()
    assert [line for line in capsys.readouterr().out.splitlines() if 'link' in line] == [
        '  mercury link FQ sent: our side of the exchange is finished', '  mercury link FQ confirmed by N1CALL']


@pytest.mark.parametrize(('heard_for', 'ended'), [(0, 600), (3000, 3600), (9000, 3600)])
def test_a_radiopost_call_lasts_while_the_gateway_is_heard(heard_for, ended, monkeypatch, capsys):
    now, call, closed = [0.], [], []

    def sleep(_):
        now[0] += 5
        if now[0] <= heard_for:
            call[0].modem_snr(-9.)
    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(mail_call, 'close', lambda *args: closed.append(now[0]))
    session = SimpleNamespace(operator='N0CALL', called='N1CALL', credential=SimpleNamespace(address='a@b.example'),
                              done=False, failure=None, sent=[], received=[], tick=lambda **_: None, link_lost=lambda: None)
    modem = SimpleNamespace(start=call.append, set_mycall=lambda calls: None, set_bandwidth=lambda width: None,
                            connect=lambda *calls: call[0].modem_connected('N0CALL', 'N1CALL', '500'))
    monkeypatch.setattr(mail_call, 'MailClient', lambda session, *_: SimpleNamespace(
        session=session, poll=lambda: None, link_up=lambda: None))
    lane = SimpleNamespace(waveform=SimpleNamespace(name='aether'), revive=lambda: True, modem_factory=lambda: modem)
    assert mail_call.run_radiopost(lane, session, 500, timeout=600) == 1
    assert closed == [pytest.approx(ended, abs=10)]
    assert 'the time limit was reached' in capsys.readouterr().out


@pytest.mark.parametrize('mode', ['ion', 'aether'])
def test_mail_progress_distinguishes_a_gap_from_an_in_order_ack(modem, mode, capsys):
    call = modem.call
    call.mode = mode
    modem.confirmed = modem.ahead = 0
    call.send(bytes(10))
    modem.confirmed, modem.ahead = 3, 5
    call.modem_buffer(2)
    assert call.confirmed() == 8 and call.display_confirmed() == 3
    assert '8 of 10 bytes confirmed, 80%' in capsys.readouterr().out
    modem.confirmed, modem.ahead = 10, 0
    modem.acknowledge()
    assert call.confirmed() == call.display_confirmed() == 10
    assert '10 of 10 bytes confirmed, 100%' in capsys.readouterr().out


def test_each_answer_counts_only_acknowledged_bytes_even_with_a_full_modem(modem, monkeypatch, capsys):
    now = 0.
    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: now))
    call = modem.call
    call.send(bytes(25))
    call.modem_ptt(True)
    call.modem_ptt(False)
    now = 10.
    modem.acknowledge()
    now = 20.
    call.modem_told('rx', 'answer, 500 Hz, 3.2 s')
    modem.clean_tx_buffer = modem.acknowledge
    call.clear()
    call.modem_over(False, 0)
    lines = [line for line in capsys.readouterr().out.splitlines() if 'transfer:' in line]
    assert lines == ['  transfer: 10 of 25 bytes confirmed, 40%, 8 bit/s, 15 s left',
                     '  transfer: 10 of 25 bytes confirmed, 40%, 4 bit/s, 30 s left']


@pytest.mark.parametrize('stop, done, hung_up_at', [(None, True, 60), (None, False, None), (10, False, 10)])
def test_a_lost_sign_off_does_not_hold_the_link_open(stop, done, hung_up_at, monkeypatch, capsys):
    now, events = 0, []
    modem = Modem()
    modem.session = SimpleNamespace(last_rx=0, peer_id_until=0)
    session = SimpleNamespace(done=done, turn_due=False, log_lines=[], stage='finished')
    call = modem.call = MailCall(modem, session, 'data2g')
    call.connected = True
    call.send(b'FQ\r')
    modem.disconnect = lambda: events.append('disconnect')
    modem.clean_tx_buffer = lambda: None
    modem.abort = lambda: events.append('abort')
    modem.stop = lambda: None

    def hang_up():
        events.append(('hang up', now))
        call.modem_over(True, 3)
        call.modem_disconnected()

    modem.hang_up = hang_up

    def sleep(_):
        nonlocal now
        now += 5

    monkeypatch.setattr(mail_call, 'time', SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    mail_call.close(SimpleNamespace(active=False), call, lambda: stop is not None and now >= stop, 30)
    if hung_up_at is None:
        assert events == ['disconnect', 'abort']
    else:
        assert events[0] == 'disconnect' and events[1][0] == 'hang up'
        assert hung_up_at <= events[1][1] <= hung_up_at + 5 and len(events) == 2
    assert ('did not confirm the sign-off' in capsys.readouterr().out) == (stop is None and done)


@pytest.mark.parametrize('exchange', ['mercury', 'data2g', 'aether', 'ion', 'modem73', 'ohf2800', 'sabir'], indirect=True)
@pytest.mark.parametrize('last,acknowledged', [(b'FF\r', False), (b'FQ\r', True), (b'FQ\r', False)])
@pytest.mark.parametrize('orderly', [True, False])
def test_stop_during_close_reports_confirmed_messages(exchange, capsys, last, acknowledged, orderly):
    message = compose('N0CALL', 'N1CALL', 'report', b'text', mid='OWN000000001')
    replies = iter([b'[RMS-1.0-B2FHM$]\rN1CALL>\r', b'FS Y\r', last])
    stop = threading.Event()

    def step(modem):
        if stop.is_set():
            modem.call.modem_over(orderly, modem.held)
            modem.call.modem_disconnected()
            return
        modem.ROOM = 4096
        reply = next(replies)
        if reply != last or acknowledged:
            modem.acknowledge()
        modem.call.modem_data_received(reply)
        if reply == last:
            modem.disconnect = stop.set

    code, _ = exchange(step, outbox=[message], stopped=stop.is_set)
    out = capsys.readouterr().out
    if last == b'FQ\r' and not acknowledged:
        assert code == 1 and 'mail: exchange failed' in out
        assert 'sent and confirmed' not in out
    else:
        assert code == 0 and 'mail: exchange complete' in out and 'exchange failed' not in out
        how = 'you closed the link' if orderly else 'N1CALL did not confirm the close'
        assert f'session ended: the message was sent and confirmed; {how}' in out
        assert 'result: sent "report" (OWN000000001)' in out
