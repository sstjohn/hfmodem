# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""KB2PCN-8 20 m 2026-12-08 15:17Z: the CS6 echo over our last body field.

Our SL2 long seq=3 carried the compressed message's last 40 bytes. The gateway
asked for it once, answered the second copy CS6, and then answered every short
copy of the same counter CS6 (57 read, nothing else) until the link died. The message
reached the CMS: the gateway held the field and was echoing a duplicate. It
breaks in only on a new counter (WS8EOC 12-05 sent FF right after ours), so the
tail is released to an idle after `arq.P3_CS6_TAIL_ECHOES` echoes. The FF
below is synthetic; this gateway never had the turn to send one.
"""
import re
from datetime import datetime, timezone

import pytest

from hfmodem.shrike import arq, compress, rxfront, spec
from hfmodem.shrike.ptc import PtcHost
from hfmodem.winlink.client import MailClient
from hfmodem.winlink.message import compose
from hfmodem.winlink.session import B2FSession
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_p3_cs6_recovery_1203 import Wire
from hfmodem.tests.shrike.test_p3_idle_climb_1121 import cycle

ARM = 'onair-20261208T151426047105Z-54f82358-f884-4799-b462-08745bf6ded5'
CAPTURE = evidence.OPERATOR_DATA / 'captures' / ARM
TRANSCRIPT = evidence.OPERATOR_DATA / 'working' / ARM
TAIL_TX = 'TX P3 SL2 DATA long/3.75s seq=3 type=0 status=0x03 attempt=1'
WORDS = {'ACK': 1, 'REPEAT': 1, 'REQ': 2, 'CYCLE-TOG': 6}


@pytest.fixture(scope='module')
def recorded():
    host = evidence.require_input(CAPTURE / 'p3-transfer-unconfirmed-host.bin').read_bytes()
    log = next(evidence.require_input(TRANSCRIPT).glob('pactor-current-*.log')).read_text()
    after = log[log.index(TAIL_TX):]
    words = [WORDS[w] for w in re.findall(r'\[traffic\] RX P3 CS\d (\S+)', after)]
    return host, words


def test_recorded_words(recorded):
    _, words = recorded
    assert words == [1] + [6] * 58


def scene(host_bytes):
    wire = Wire()
    host = PtcHost(peer=wire, mycall='W9SSJ')
    a = host.arq
    a.role, a.dxcall = arq.ISS, 'KB2PCN-8'
    a._enter_connected()
    host.protocol = spec.Protocol.PACTOR3
    a.cfg.long_cycle = a.cycle_long = True
    a._sl = a._peer_sl = a._established_sl = 2
    a.on_host_data(host_bytes)
    a._next_seq = 3
    a._start_next_packet()
    return host, wire


def test_echoed_tail_moves_on_and_the_gateway_ff_closes_the_mail(recorded):
    host_bytes, words = recorded
    host, wire = scene(host_bytes)
    a = host.arq
    field = compress.transparent(host_bytes)
    assert wire.frames == [(True, 2, 3, field)]
    message = compose('W9SSJ', 'KB2PCN-8', 'tail echo', b'body\r\n',
                      mid='P3ECHO1208', date=datetime(2026, 12, 8, tzinfo=timezone.utc))
    session = B2FSession('W9SSJ', target='KB2PCN-8', outbox=[message])
    session.start()
    session.feed(b'[WL2K-5.0-B2FWIHJM$]\rCMS>\r')
    assert session.feed(b'FS Y\r')
    host.app = MailClient(session, a.on_host_data)
    for cs in words:
        cycle(host, cs)
        assert a.state == arq.State.CONNECTED and not a.terminal_pending
        assert a.tx_acked_bytes == host.sent_total == 0
    # Flown: the long copy, its repeat, then a short copy per CS6. Now two.
    copies = [f for f in wire.frames if f[2] & 3 == 3]
    assert copies[:2] == [(True, 2, 3, field)] * 2
    assert all(not long and field.startswith(data) for long, _, _, data in copies[2:])
    assert len(copies) == 2 + arq.P3_CS6_TAIL_ECHOES
    assert all(data == b'' for _, _, _, data in wire.frames[len(copies):])
    assert a.transfer_unconfirmed['field'] == field
    assert a.payload_ledger.unconfirmed == host_bytes
    # The gateway takes the turn with FF; our FQ follows on its own ledger.
    host.on_rx_event(rxfront.Event(
        0, 'packet', 'synthetic-ff', protocol=spec.Protocol.PACTOR3,
        breakin=True, packet=(1, 0, b'FF\r', True), cycle_long=False))
    assert session.remote_ff and session.our_fq and session.done
    assert a.role == arq.IRS and not a.terminal_pending
    assert bytes(a._outbuf) == b'FQ\r'
    assert a.transfer_unconfirmed is None
    assert a.payload_ledger.unconfirmed == b'FQ\r'
    assert host.sent_total == len(host_bytes)


def test_a_copy_not_answered_by_cs6_breaks_the_run(recorded):
    host_bytes, _ = recorded
    host, wire = scene(host_bytes)
    a = host.arq
    for cs in (1, 6, 6):
        cycle(host, cs)
    # A slot whose answer was lost to fading is no echo: the run starts again.
    host.tick()
    cycle(host, 6)
    assert wire.frames[-1][2] & 3 == 3 and a._inflight.cs6_tail_from is not None
    cycle(host, 6)
    assert wire.frames[-1][2] & 3 == 0 and wire.frames[-1][3] == b''
    assert a.transfer_unconfirmed['field'] == compress.transparent(host_bytes)


def test_stock_idle_cs6s_after_release_keep_the_short_cycle(recorded):
    host_bytes, words = recorded
    host, wire = scene(host_bytes)
    a = host.arq
    a.cfg.p3_speed_policy = 'stock'
    for cs in words[:2 + arq.P3_CS6_TAIL_ECHOES]:
        cycle(host, cs)
    assert a._tail_released
    for _ in range(arq.P3_CS6_HOLD_REPEATS + 2):
        cycle(host, 6)
        assert not a.cycle_long and not wire.frames[-1][0]
        assert wire.frames[-1][3] == b''
    assert a.tx_acked_bytes == host.sent_total == 0
