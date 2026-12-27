# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The mail client's bytes on a modem that reports from its own threads."""
import threading
from types import SimpleNamespace

import pytest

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


def test_bytes_go_in_order_as_far_as_there_is_room(modem):
    modem.call.send(b'0123456789abcdefghijklm')
    assert modem.sent == b'0123456789' and modem.call.confirmed() == 0
    for _ in range(3):
        modem.acknowledge()
        modem.call.push()
    assert modem.sent == b'0123456789abcdefghijklm' and modem.call.written
    assert modem.call.confirmed() == 23


def test_a_report_made_while_a_write_waits_for_the_modem_returns(modem):
    reported = threading.Event()

    def report():
        with modem.lock:
            modem.call.modem_buffer(0)
        reported.set()

    def gate():
        modem.gate = None
        threading.Thread(target=report, daemon=True).start()
        assert reported.wait(5)
    modem.gate = gate
    modem.call.send(b'abc')
    assert modem.sent == b'abc'


def test_bytes_for_a_link_that_has_just_ended_are_no_error(modem):
    def gate():
        raise ValueError('disconnected')
    modem.gate = gate
    modem.call.send(b'abc')
    assert modem.sent == b'' and modem.call.written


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


@pytest.fixture(params=['mercury', 'data2g', 'aether'])
def exchange(request, monkeypatch):
    modem = Modem()
    mode = request.param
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

    def run(tick, *, connect_at=0, outbox=(), **options):
        session = B2FSession('N0CALL', target='N1CALL', outbox=list(outbox))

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
