# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A gateway's error ends the mail: nothing more of the message is keyed.

K4MSU 80 m 2026-12-24 02:29Z refused a message in the middle and said so in
three packets with no line end. The rest of the message stayed queued, asked for
the turn over each piece, and was keyed for as long as the call ran.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, spec
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4turn import State
from hfmodem.shrike.ptc import PtcHost, SimPeer
from hfmodem.tests.shrike.test_p4_downfix_1218 import irs, n
from hfmodem.tests.shrike.test_p4turn import ack_frame, body, word
from hfmodem.winlink import B2FSession, MailClient, MailScreen, client as mail_client, compose

PIECES = [b'*** Error check failed on recei', b'ving B2 message. [Received data',
          b' stream not a correct format] -']
ERROR = b''.join(PIECES).decode()


class Clock:
    def __init__(self, monkeypatch):
        self.now = 1000.
        monkeypatch.setattr(mail_client, 'time', SimpleNamespace(monotonic=lambda: self.now))


def sending(send, clear=lambda: None):
    text = np.random.default_rng(3).integers(0, 256, 4000, np.uint8).tobytes()
    mail = MailClient(B2FSession('W9SSJ', target='K4MSU', comment=False, outbox=[
        compose('W9SSJ', 'K4MSU', 'mail', text, mid='MAIL0229')]), send, clear)
    mail.link_up()
    mail.on_link_data(b'[WL2K-5.0-B2FWIHJM$]\rCMS via K4MSU >\r')
    mail.on_link_data(b'FS Y\r')
    assert mail.session.sent_mids == ['MAIL0229'] and not mail.done
    return mail


def test_the_first_words_clear_the_queue_and_the_quiet_ends_the_line(monkeypatch, caplog):
    clock, cleared = Clock(monkeypatch), []
    mail = sending(lambda data: None, lambda: cleared.append(clock.now))
    with caplog.at_level('INFO'):
        for piece in PIECES:
            clock.now += 3.1
            mail.on_link_data(piece)
            assert not mail.done
        assert cleared == [1003.1]
        clock.now += mail_client.ERROR_QUIET_S - .1
        assert not mail.done
        clock.now += .2
        assert mail.done
    assert mail.session.remote_refusal == ERROR
    said = [r.getMessage() for r in caplog.records]
    assert f'mail: the far end reported an error and ended the exchange: {ERROR}' in said
    assert 'mail: MAIL0229 was not confirmed; it stays in the outbox' in said


def test_an_empty_packet_behind_the_error_ends_the_line(monkeypatch):
    Clock(monkeypatch)
    mail = sending(lambda data: None)
    mail.on_link_data(ERROR.encode())
    mail.on_empty_turn()
    assert mail.done and mail.session.remote_refusal == ERROR


@pytest.mark.parametrize('said', [b'**', b'*** ', b'*** W9SSJ Connec', b'CMS via K4MSU', b';*** Err'])
def test_other_unfinished_lines_wait(monkeypatch, said):
    clock = Clock(monkeypatch)
    mail = sending(lambda data: None, lambda: pytest.fail('cleared'))
    mail.on_link_data(said)
    clock.now += 100.
    assert not mail.done


@pytest.mark.parametrize('protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR2,
                                      spec.Protocol.PACTOR3])
@pytest.mark.parametrize('role', [arq.IRS, arq.ISS])
def test_the_held_link_closes_with_nothing_of_the_message_queued(monkeypatch, protocol, role):
    clock = Clock(monkeypatch)
    host = PtcHost(SimPeer(), mycall='W9SSJ')
    host.arq.role = role
    host.arq._enter_connected()
    host.protocol = protocol
    host.app = mail = sending(host.arq.on_host_data, host.arq.clear_unconfirmed)
    assert host._txbuf > 4000
    budget = onair._HoldBudget(200)
    mail.on_link_data(PIECES[0])
    assert not host.arq._outbuf
    assert role == arq.ISS or not host.arq._breakin_pending
    assert onair._mail_close(host, mail, budget, 4) is None
    clock.now += mail_client.ERROR_QUIET_S
    assert onair._mail_close(host, mail, budget, 12) == (
        f'the mail exchange failed: remote reported: {PIECES[0].decode()}')
    assert budget.closed
    host.arq.on_host_disconnect()
    assert host.arq._qrt_pending


def test_pactor4_lets_the_gateway_finish_and_then_closes(monkeypatch):
    clock = Clock(monkeypatch)
    turn, queue = irs('U27', managed_application=True)
    mail = sending(queue.on_host_data, queue.clear_unconfirmed)
    turn.adapter.host = SimpleNamespace(deliver=mail.on_link_data, supervisor=lambda *args: None)

    offer = n(222.167)
    turn.observe(ack_frame(offer, b'\x1e' * 31, 0x41, Kind.LONG), now=offer+n(3.3))
    turn.decide(offer+n(3.425)-turn.lead)
    asked = turn.keyed()
    assert (asked.kind, asked.status, asked.state) == (Kind.BODY, 0x40, State.IRS_BREAKIN)

    at = asked.stream_sample + n(.925)
    for piece in PIECES:
        turn.observe(body(at, piece), now=at+n(.85))
        assert not onair._p4_mail_progress(mail, turn, at+n(.85), drained=False)
        turn.decide(at+n(.925)-turn.lead)
        answer = turn.keyed()
        assert answer.kind == Kind.WORD and answer.word != 'Y27', answer
        at += n(1.25)
    assert not queue._outbuf and not turn.outbox.inflight

    clock.now += mail_client.ERROR_QUIET_S
    assert onair._p4_mail_progress(mail, turn, at-turn.lead-1, drained=False)
    turn.decide(at-turn.lead)
    close = turn.keyed()
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    reply = close.stream_sample+n(.925)
    turn.observe(word('X27', reply, responds_to=close.stream_sample), now=reply+n(.245))
    turn.silence(close.stream_sample+n(1.25)-turn.lead)
    final = turn.keyed()
    assert (final.kind, final.value) == (Kind.SHORT, 37)


@pytest.mark.parametrize('answered', [True, False])
def test_pactor4_closes_from_the_sending_turn(monkeypatch, answered):
    clock = Clock(monkeypatch)
    turn, queue = irs('U27', managed_application=True)
    mail = sending(queue.on_host_data, queue.clear_unconfirmed)
    turn.adapter.host = SimpleNamespace(deliver=mail.on_link_data, supervisor=lambda *args: None)
    turn._begin_data_turn(n(10))
    turn.decide(n(10)-turn.lead)
    sent = turn.keyed()
    assert sent.payload
    mail.on_link_data(ERROR.encode() + (b'\r' if answered else b''))
    if not answered:
        clock.now += mail_client.ERROR_QUIET_S
    assert onair._p4_mail_progress(mail, turn, sent.stream_sample+n(.9), drained=False)
    assert not queue._outbuf and not turn.outbox.inflight
    due = turn._next.stream_sample
    turn.decide(due-turn.lead)
    close = turn.keyed()
    # Numbered behind the body, which the gateway may have taken.
    assert (close.kind, close.status, close.payload) == (Kind.BODY, 0x21, b'')


@pytest.mark.parametrize('protocol', [spec.Protocol.PACTOR1, spec.Protocol.PACTOR2,
                                      spec.Protocol.PACTOR3])
def test_the_turn_asked_for_to_send_the_message_is_not_taken_without_it(monkeypatch, protocol):
    Clock(monkeypatch)
    host = PtcHost(SimPeer(), mycall='W9SSJ')
    host.arq.role = arq.IRS
    host.arq._enter_connected()
    host.protocol = protocol
    host.app = mail = sending(host.arq.on_host_data, host.arq.clear_unconfirmed)
    host.arq.on_host_breakin()
    for seq, said in enumerate((PIECES[0][:20], PIECES[0][20:])):
        host.arq.on_rx_packet(1, said, seq, True, protocol=protocol)
        assert host.arq.role == arq.IRS and not host.arq._breakin_armed
        host.arq.on_cycle()
        assert host.arq.role == arq.IRS
    assert mail.session.error_tail == PIECES[0].decode()


@pytest.mark.parametrize('said, code', [(ERROR + '\r', 1), ('', 0)])
def test_a_session_whose_mail_was_refused_exits_with_a_failure(tmp_path, said, code):
    mail = sending(lambda data: None)
    MailScreen(mail, None).start()
    mail.on_link_data(said.encode())
    tx = onair.RadioTx(None, transmit=False, outdir=tmp_path)
    host = PtcHost(tx, mycall='W9SSJ')
    args = onair.build_parser().parse_args(['--mycall', 'W9SSJ', '--mail-out', str(tmp_path)])
    assert onair._drive_session(
        args, tx=tx, host=host, sessrx=onair._SessionRx(host), live=None, rig=None, dx='K4MSU',
        reply=None, outdir=tmp_path, mail=mail,
        identity=SimpleNamespace(cw_call='W9SSJ', closing_required=lambda *a, **kw: False)) == code
