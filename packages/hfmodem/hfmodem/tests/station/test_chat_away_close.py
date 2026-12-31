# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""An away link that ends under us, wherever it is in the away flow, closes with the station's
identification and goes back to monitoring and beacons (40 m, 2026-12-19 00:57Z)."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.contact import vchat as v
from hfmodem.station.arbiter import TxResult
from hfmodem.tests.contact.test_vchat import BEACON, CQ_DONE, Desk, wait
from hfmodem.tests.station.test_chat_tune_ident import attachment

FAULT = 'VARA link ended by a capture fault (VARA station capture discontinuity/overflow)'


def station_desk():
    """The console's session on the station's own identification adapter, not a test keyer."""
    desk = Desk(session_options=dict(beacon_min=5), **{BEACON: CQ_DONE})
    item, _ = attachment()
    item.client = desk.host.client
    item.station.arbiter.identity = SimpleNamespace(burst=lambda: np.ones(4), hold=None, tone_hz=1500)
    desk.cw = []
    item.station.arbiter.submit_result = lambda req: desk.cw.append(req) or TxResult('sent', 'committed', end=123)
    desk.session.keyer = item.identify
    desk.do('/away https://hfmodem.ssj.lol')
    desk.do('/beacon 8')
    wait(desk, v.BEACON_CLEAR_S + 1)
    assert desk.sent.count(BEACON) == 1
    return desk


def settle(desk):
    for _ in range(20):
        desk.tick()
    desk.drive()


def assert_monitoring_with_beacons(desk, closes=1):
    session = desk.session
    assert len(desk.cw) == closes
    assert session._operator_phase()[0] == 'monitoring'
    assert desk.flow.state is v.State.MONITORING and desk.flow.dial == 14_105_000
    assert not (session._closing or session.owed) and session._closing_dial is None
    assert desk.sent[-1] == 'LISTEN CQ' and 'ABORT' not in desk.sent
    beacons = desk.sent.count(BEACON)
    wait(desk, 8 * 60 + v.BEACON_CLEAR_S)
    assert desk.sent.count(BEACON) == beacons + 1


def test_a_capture_fault_after_awq_closes_names_our_end_and_the_recall_finds_us_monitoring():
    desk = station_desk()
    desk.hear('PENDING', 'PTT ON', 'PTT OFF', 'SN -5.0', 'CONNECTED K9AHO W9SSJ 500')
    assert desk.texts == ['5 <AWQ>']
    desk.hear('PTT ON', 'PTT OFF')
    desk.host.now += 4
    desk.hear(FAULT, 'DISCONNECTED')
    settle(desk)
    assert ('Local link with K9AHO ended on a capture fault: VARA station capture discontinuity/overflow; '
            'keying line reads LOW') in desk.said
    assert desk.kinds('link')[-1] == dict(kind='link', event='disconnected', peer='K9AHO', reason='capture fault',
                                          detail='VARA station capture discontinuity/overflow')
    desk.host.now += 80
    desk.hear('PENDING', 'PTT ON', 'PTT OFF', 'SN -6.0', 'CONNECTED K9AHO W9SSJ 500')
    assert desk.texts[-1] == '5 <AWQ>' and desk.session.contact['n'] == 2
    desk.hear('DISCONNECTED')
    settle(desk)
    assert 'K9AHO disconnected; keying line reads LOW' in desk.said
    assert_monitoring_with_beacons(desk, closes=2)


def linked(desk):
    desk.hear('SN -5.0', 'CONNECTED K9AHO W9SSJ 500')
    assert desk.texts[-1] == '5 <AWQ>'


def qsy(desk):
    linked(desk)
    desk.hear('PTT ON', 'PTT OFF')
    desk.receive('<QSYF>000014107250</QSYF>')
    assert desk.flow.dial == 14_107_250


def greeted(desk):
    qsy(desk)
    desk.receive('<TL>')
    desk.receive('de K9AHO <R-05>')
    assert desk.texts[-1] == v.frame_message('<AWAY>\r\nhttps://hfmodem.ssj.lol').decode()


def leaving(desk):
    greeted(desk)
    desk.host.data.respond = lambda data: None
    desk.host.now = desk.session._linked_at + v.AWAY_LINK_S
    desk.tick()
    assert desk.session._closing and desk.session.steps is not None


@pytest.mark.parametrize('point, closes', [(linked, 0), (qsy, 1), (greeted, 1), (leaving, 1)])
def test_a_peer_disconnect_anywhere_in_the_away_flow_returns_to_monitoring_and_beacons(point, closes):
    desk = station_desk()
    point(desk)
    desk.hear('DISCONNECTED')
    settle(desk)
    assert 'K9AHO disconnected; keying line reads LOW' in desk.said
    assert_monitoring_with_beacons(desk, closes)


def test_stop_retries_an_unconfirmed_closing_identification_at_once():
    desk = Desk()
    receipts = [False, True]
    desk.session.keyer = lambda bw, after_peer: v.Identification(
        True, desk.host.client.transmission_count, succeeded=receipts.pop(0))
    desk.do('/away')
    linked(desk)
    desk.hear('PTT ON', 'PTT OFF', 'DISCONNECTED')
    settle(desk)
    key, phase, action = desk.session._operator_phase()
    assert key == ('closing', 'identification') and action == '/stop tries now'
    desk.session.command('/stop')
    settle(desk)
    assert receipts == [] and desk.flow.state is v.State.MONITORING and not desk.session._closing
