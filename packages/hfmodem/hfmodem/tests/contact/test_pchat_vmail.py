# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import ast

import pytest

from hfmodem.mailroom.chat import ChatRows
from hfmodem.contact import vchat as v
from hfmodem.tests.contact.test_mail_collection import notice
from hfmodem.tests.contact.test_pchat_qsy import CF, PROFILE, linked, move, receive

MAIL = '<SM><TME:2026-12-17 14:57:20><FRM:NC3Z><TO:W9SSJ><SBJ:Synthetic><MSG:café\r\n73>'


def arrived(d):
    receive(d, b'8 <QSYD>~#')
    move(d)
    receive(d, b'6 <TL>~#')
    d.drive()
    d.host.data.sent.clear()


@pytest.mark.parametrize('prefix', ['', '<QSYR>\r\n', '<TL>\r\n', '<QSYR>\r\n<TL>\r\n'])
def test_synthetic_counted_vmail_in_p1_sized_chunks_saves_before_smr(tmp_path, prefix):
    d = linked(tmp_path)
    arrived(d)
    frame = PROFILE.frame(prefix + MAIL)
    replies = []
    def reply(data):
        if data == b'7 <SMR>~#':
            replies.append(ChatRows(tmp_path).read(1))
        d.host.lines('BUFFER 0')
    d.host.data.respond = reply
    for start in range(0, len(frame), 8):
        receive(d, frame[start:start + 8])
    assert d.host.data.sent == [b'7 <SMR>~#']
    saved, = replies
    assert (saved['from'], saved['to'], saved['via']) == ('NC3Z', 'W9SSJ', 'NC3Z')
    assert saved['composed_utc'] == '2026-12-17 14:57:20'
    assert saved['body'] == 'café\r\n73'
    assert not PROFILE.verified_services


def test_synthetic_duplicate_is_acknowledged_without_second_inbox_item(tmp_path):
    d = linked(tmp_path)
    arrived(d)
    receive(d, PROFILE.frame(MAIL))
    receive(d, PROFILE.frame(MAIL))
    assert len(d.mailbox.entries()) == 1
    assert d.host.data.sent == [b'7 <SMR>~#', b'7 <SMR>~#']
    restarted = linked(tmp_path)
    arrived(restarted)
    receive(restarted, PROFILE.frame(MAIL))
    assert len(restarted.mailbox.entries()) == 1
    assert restarted.host.data.sent == [b'7 <SMR>~#']


def test_synthetic_truncated_counted_envelope_keeps_raw_bytes_without_smr(tmp_path):
    d = linked(tmp_path)
    arrived(d)
    truncated = PROFILE.frame(MAIL)[:-5]
    receive(d, truncated)
    assert bytes(d.host.client._messages.pending) == truncated
    assert ast.literal_eval(d.kinds('rx_partial')[-1]['data']) == truncated
    d.hear('DISCONNECTED')
    assert not d.mailbox.entries()
    assert b'7 <SMR>~#' not in d.host.data.sent


@pytest.mark.parametrize('mail', [MAIL[:-1], MAIL + '<U>', MAIL + '<EG>',
    MAIL.replace('<TO:W9SSJ>', '<TO:N0OTHER>'), MAIL.replace('<TME:', '<UNKNOWN:')])
def test_synthetic_unsupported_envelope_keeps_raw_bytes_and_sends_no_receipt(tmp_path, mail):
    d = linked(tmp_path)
    arrived(d)
    receive(d, PROFILE.frame(mail))
    assert ast.literal_eval(d.kinds('rx_record')[-1]['data']) == mail.encode()
    assert not d.mailbox.entries() and not d.host.data.sent


def test_synthetic_unsupported_encoding_keeps_raw_bytes_without_receipt(tmp_path):
    d = linked(tmp_path)
    arrived(d)
    body = MAIL.encode().replace(b'caf\xc3\xa9', b'caf\xff') + b'~#'
    receive(d, str(len(body)).encode() + b' ' + body)
    assert ast.literal_eval(d.kinds('rx_record')[-1]['data']) == body[:-2]
    assert not d.host.data.sent and not d.mailbox.entries()


def test_synthetic_storage_failure_sends_no_pactor_refusal_or_success(tmp_path, monkeypatch):
    d = linked(tmp_path)
    arrived(d)
    def fail(*args, **kwargs):
        raise OSError('synthetic store failure')
    monkeypatch.setattr(d.mailbox, 'store', fail)
    receive(d, PROFILE.frame(MAIL))
    assert not d.mailbox.entries() and not d.host.data.sent
    assert any('not acknowledged' in line for line in d.said)


@pytest.mark.parametrize('saved', [False, True])
def test_synthetic_collect_on_waiting_pactor_link_sends_qsyd_first(tmp_path, saved):
    d = linked(tmp_path)
    if saved:
        notice(d, source='NC3Z', dial=CF)
    receive(d, PROFILE.frame('<Q>\r\n<VW>'))
    d.host.data.sent.clear()
    d.session.command('/vmail collect')
    d.tick()
    assert d.host.data.sent == [b'8 <QSYD>~#']
    receive(d, b'8 <QSYR>~#')
    move(d)
    receive(d, b'6 <TL>~#')
    d.drive()
    receive(d, PROFILE.frame(MAIL))
    assert d.host.data.sent == [b'8 <QSYD>~#', b'6 <TL>~#', PROFILE.frame('de W9SSJ'), b'7 <SMR>~#']
    assert len(d.mailbox.entries()) == 1
    assert not d.kinds('error')
    if saved:
        assert len(d.session.mail_collection._load()) == 1


def test_dec19_nc3z_away_takes_our_qsyd_silently_and_we_follow_it_to_slot_1(tmp_path):
    # 20261219T152211090102Z: 15:25:10.47 /vmail collect; 15:25:11.50/12.73 RX the AWQ record
    # in two P1 packets; 15:25:17.70 our QSYD delivered; NC3Z then sent eight idle packets
    # and left 14120 with no <QSYR> on it.
    d = linked(tmp_path, caller=True)
    d.host.data.sent.clear()
    d.session.command('/vmail collect')
    d.tick()
    receive(d, b'19 <VW>\r\n<AWQ>\r\n<V')
    receive(d, b'W>~#')
    d.tick()
    assert d.host.data.sent == [b'8 <QSYD>~#']
    d.tick()
    d.host.now += v.QSY_COUNTDOWN_S - .5
    d.tick()
    assert not d.tunes
    d.host.now += 1
    d.tick()
    d.tick()
    assert d.tunes == [CF - 2500]
    assert d.host.data.sent[-1] == b'6 <TL>~#'
    receive(d, b'8 <QSYR>~#')
    receive(d, PROFILE.frame(MAIL))
    assert d.flow.dial == CF - 2500 and len(d.mailbox.entries()) == 1
    assert d.host.data.sent[-1] == b'7 <SMR>~#'
    assert not d.kinds('error')


def test_dec19_nc3z_resending_vw_after_our_qsyd_is_still_followed(tmp_path):
    # 20261219T163758460274Z: RX the AWQ record 16:42:27-28; /vmail collect; our QSYD
    # delivered 16:42:34.8; NC3Z broke in with "6 <VW>~#" at 16:42:36.9, idled and left.
    d = linked(tmp_path, caller=True)
    receive(d, b'20 <VW>\r\n<VER>\r\n<AWQ')
    receive(d, b'>~#')
    d.host.data.sent.clear()
    d.session.command('/vmail collect')
    d.tick()
    d.tick()
    assert d.host.data.sent == [b'8 <QSYD>~#']
    d.tick()
    d.host.now += 2
    receive(d, b'6 <VW>~#')
    d.host.now += v.QSY_COUNTDOWN_S - 1.5
    d.tick()
    d.tick()
    assert d.tunes == [CF - 2500]
    assert d.host.data.sent[-1] == b'6 <TL>~#'


def test_dec19_nobody_on_slot_1_after_a_silent_peer_returns_to_the_calling_dial(tmp_path):
    d = linked(tmp_path, caller=True)
    d.session.command('/vmail collect')
    d.tick()
    receive(d, PROFILE.frame('<VW>\r\n<AWQ>\r\n<VW>'))
    d.host.now += v.QSY_COUNTDOWN_S + .5
    d.tick()
    d.tick()
    d.host.now += PROFILE.qsy_recovery_s
    d.tick()
    d.drive()
    assert d.tunes == [CF - 2500, CF] and d.flow.dial == CF
    assert any('returned to calling dial' in line for line in d.said)


def test_synthetic_smp_notice_alone_allows_collect_to_propose_after_readiness(tmp_path):
    d = linked(tmp_path)
    notice(d, source='NC3Z', dial=CF)
    receive(d, b'7 <AWQ>~#')
    d.host.data.sent.clear()
    d.session.command('/vmail collect')
    d.tick()
    assert d.host.data.sent == [b'8 <QSYD>~#']


@pytest.mark.parametrize('control', ['<TL>', '<QSYR>'])
def test_synthetic_peer_delivery_with_arrival_control_uses_the_inbox(tmp_path, control):
    d = linked(tmp_path)
    receive(d, b'8 <QSYD>~#')
    move(d)
    receive(d, PROFILE.frame(control + '\r\n' + MAIL))
    d.drive()
    assert len(d.mailbox.entries()) == 1
    assert d.host.data.sent.count(b'7 <SMR>~#') == 1
    assert d.session.steps is None and d.flow.dial == CF - 2500


def test_synthetic_unsolicited_mail_on_calling_dial_is_retained_without_receipt(tmp_path):
    d = linked(tmp_path)
    d.host.data.sent.clear()
    receive(d, PROFILE.frame(MAIL))
    assert not d.mailbox.entries() and not d.host.data.sent
    assert d.kinds('rx_record')


def test_synthetic_qsy_receive_permission_does_not_cross_link_generations(tmp_path):
    d = linked(tmp_path)
    arrived(d)
    d.hear('DISCONNECTED')
    d.drive()
    d.hear('CONNECTED NC3Z W9SSJ 500')
    d.host.data.sent.clear()
    receive(d, PROFILE.frame(MAIL))
    assert not d.mailbox.entries() and not d.host.data.sent


def test_synthetic_saved_notice_collection_connects_and_qsys_without_download_tag(tmp_path):
    d = linked(tmp_path)
    d.hear('DISCONNECTED')
    d.drive()
    notice(d, source='NC3Z', dial=CF)
    def connect():
        d.host.data.incoming.append(PROFILE.frame('<AWQ>\r\n<VW>'))
        return ['OK', 'CONNECTED W9SSJ NC3Z 500']
    d.host.replies['CONNECT W9SSJ NC3Z'] = connect
    def reply(data):
        d.host.lines('BUFFER 0')
        if data == b'8 <QSYD>~#':
            d.host.data.incoming.append(b'8 <QSYR>~#')
        elif data == b'6 <TL>~#':
            d.host.data.incoming.append(PROFILE.frame('<TL>\r\n' + MAIL))
    d.host.data.respond = reply
    d.host.data.sent.clear()
    d.do('/vmail collect')
    assert d.tunes[-1] == CF - 2500
    assert d.host.data.sent == [b'8 <QSYD>~#', b'6 <TL>~#', b'7 <SMR>~#', PROFILE.frame('de W9SSJ')]
    assert len(d.mailbox.entries()) == 1 and not d.kinds('error')


def test_a_vmail_ending_in_a_bare_signal_report_is_saved_and_acknowledged(tmp_path):
    # NC3Z 2026-12-20 14:48Z, after a failed QSY; it was retained but not acknowledged.
    d = linked(tmp_path)
    arrived(d)
    receive(d, PROFILE.frame('<QSYR>\r\n<SM><TME:2026-12-19 14:47:09><SBJ:Connection issues>'
                             '<MSG:Your signal is strong though.>\r\n<R-01>'))
    assert d.host.data.sent == [b'7 <SMR>~#']
    saved = d.mailbox.read(1)
    assert (saved['via'], saved['subject'], saved['body']) == (
        'NC3Z', 'Connection issues', 'Your signal is strong though.')
