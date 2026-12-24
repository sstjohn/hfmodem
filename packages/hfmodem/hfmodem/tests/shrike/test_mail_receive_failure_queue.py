# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""After a mail receive breaks, no byte of ours goes out ahead of the goodbye.

The sender takes the next `F` as proof that its message arrived, and an `FS`
left unconfirmed by the changeover starts with one.
"""
import pytest

from hfmodem.shrike import onair
from hfmodem.tests.shrike.test_p1_mail_turns_1208 import _attached, _packet
from hfmodem.tests.shrike.test_p1_speed_down import irs_at_200
from hfmodem.winlink import B2FSession, MailClient


@pytest.mark.parametrize('queued_after_the_failure', [False, True])
def test_a_leftover_fs_is_not_keyed_with_the_p1_goodbye(queued_after_the_failure):
    host, peer = irs_at_200()
    _attached(host)
    mail = MailClient(B2FSession('W9SSJ', target='N0CMS', comment=False), lambda data: None,
                      host.arq.clear_unconfirmed)
    mail.on_link_data(b'[WL2K-5.0-B2FWIHJM$]\rCMS >\r')
    if not queued_after_the_failure:
        host.arq._queue(b'FS +\r')
    mail.on_link_data(b'FC EM 9O97ZIN2BCAF 12497 4669 0\rF> 01\r1751 ')
    assert mail.session.receive_failed
    if queued_after_the_failure:
        host.arq._queue(b'FS +\r')
    assert onair._mail_close(host, mail, onair._HoldBudget(13), 5)
    assert not host.arq._outbuf and not host.arq._buffer_raw
    keyed = len(peer.frames)
    host.arq.on_host_disconnect()
    for i in range(1, 20):
        _packet(host, i & 3, b'data')
        host.tick()
    assert len(peer.frames) > keyed
    assert not any(b'F' in frame[-1] for frame in peer.frames[keyed:])
