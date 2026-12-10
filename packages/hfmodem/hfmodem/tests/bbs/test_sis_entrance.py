# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The SIS entrance against a scripted node on the real S_primitive wire format."""
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from hfmodem.bateleur.s5066 import primitives as P
from hfmodem.bbs.frontends.sis import CLOSE, LINE, OPEN, PAGE, SAP, SisEntrance, envelope, parse

CALLER, OTHER = 2, 3
NONCE = 0x5066


class Node:
    """One SIS client port whose sublayer the test plays by hand."""

    def __init__(self):
        self.listener = socket.create_server(('127.0.0.1', 0))
        self.port = self.listener.getsockname()[1]
        self.requests = []
        self.conn = None
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        self.conn, _ = self.listener.accept()
        framer = P.Framer()
        while True:
            try:
                data = self.conn.recv(65536)
            except OSError:
                return
            if not data:
                return
            for p in framer.push(data):
                if p.type == P.BIND_REQUEST:
                    assert p['sap'] == SAP and p['service'].mode == P.MODE_ARQ
                    self.send(P.prim(P.BIND_ACCEPTED, sap=p['sap'], mtu=2048))
                elif p.type == P.UNIDATA_REQUEST:
                    self.requests.append(p)

    def send(self, p):
        self.conn.sendall(P.encode(p))

    def indicate(self, u_pdu, *, src=CALLER, src_sap=SAP, dest_sap=SAP, mode=P.MODE_ARQ):
        self.send(P.prim(P.UNIDATA_INDICATION, priority=0, dest_sap=dest_sap, dest=1, mode=mode,
                         src_sap=src_sap, src=src, u_pdu=u_pdu))

    def report(self, request, *, ok=True, reason=P.REJECT_TTL, u_pdu=None):
        u = request['u_pdu'][:64] if u_pdu is None else u_pdu
        if ok:
            self.send(P.prim(P.UNIDATA_REQUEST_CONFIRM, dest=request['dest'], dest_sap=request['dest_sap'], u_pdu=u))
        else:
            self.send(P.prim(P.UNIDATA_REQUEST_REJECTED, reason=reason, dest=request['dest'],
                             dest_sap=request['dest_sap'], u_pdu=u))

    def envelopes(self, kind=None):
        out = [(r, parse(r['u_pdu'])) for r in self.requests]
        return [(r, e) for r, e in out if kind is None or e[0] == kind]

    def text(self):
        return b''.join(e[3] for _, e in self.envelopes(PAGE)).decode('ascii', 'replace')

    def close(self):
        if self.conn is not None:
            self.conn.close()
        self.listener.close()


def until(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    raise AssertionError('condition not reached')


def kinds(events, kind):
    return [event for event in events if event['kind'] == kind]


@pytest.fixture
def board(tmp_path):
    from hfmodem.bbs.config import BBSConfig
    from hfmodem.bbs.service import Service
    from hfmodem.station.bbs import StationBBS

    owner = StationBBS(opener=lambda: Service(BBSConfig(state_root=tmp_path / 'state'), games={}))
    node = Node()
    events = []
    entrance = SisEntrance(owner, '127.0.0.1', node.port, observe=events.append)
    assert entrance.ready.wait(5) and entrance.failure is None
    yield SimpleNamespace(entrance=entrance, events=events, node=node)
    try:
        entrance.close(deadline=time.monotonic() + 5)
    finally:
        node.close()
        owner.close()


def opened(board):
    board.node.indicate(envelope(OPEN, NONCE, 0, b'K1ABC-7'))
    until(lambda: board.node.envelopes(PAGE))
    return board.node.envelopes(PAGE)[0]


def test_open_admits_the_canonical_caller_and_pages_drain_only_on_their_own_confirm(board):
    node = board.node
    request, (kind, nonce, sequence, _) = opened(board)
    assert (request['dest'], request['dest_sap'], nonce, sequence) == (CALLER, SAP, NONCE, 1)
    assert request['mode'].mode == P.MODE_ARQ and request['mode'].confirm == P.CONFIRM_CLIENT
    assert 0 < request['ttl'] <= 600
    assert 'Main: D doors; ? help' in node.text()
    session = board.entrance.pump.core.session
    assert kinds(board.events, 'up')[0]['value'] == 'K1ABC-7' and session.callsign == 'K1ABC'
    node.report(request, u_pdu=envelope(PAGE, NONCE + 1, 1))
    node.report(request, u_pdu=envelope(PAGE, NONCE, 2))
    node.indicate(envelope(LINE, NONCE, 1, b'?\r'))
    # The input arrives behind both foreign reports, so seeing it means they were read.
    until(lambda: kinds(board.events, 'data'))
    assert not kinds(board.events, 'drain') and len(node.envelopes(PAGE)) == 1
    node.report(request)
    until(lambda: len(node.envelopes(PAGE)) == 2)
    assert kinds(board.events, 'drain')[0]['value']['written'] == len(request['u_pdu']) - 9


def test_broadcast_non_arq_and_foreign_traffic_never_open_a_caller(board):
    node = board.node
    node.indicate(envelope(OPEN, NONCE, 0, b'K1ABC'), mode=P.MODE_NON_ARQ)
    node.indicate(envelope(OPEN, NONCE, 0, b'K1ABC'), dest_sap=6)
    node.indicate(b'OPEN K1ABC')
    node.indicate(envelope(LINE, NONCE, 1, b'D\r'))
    node.indicate(envelope(OPEN, NONCE, 0, b'not a call'))
    until(lambda: kinds(board.events, 'refused') and node.requests)
    assert not kinds(board.events, 'up')
    assert len(kinds(board.events, 'ignored')) == 3 and kinds(board.events, 'stale')
    (refusal, (kind, _, _, why)), = node.envelopes()
    assert kind == CLOSE and why == b'callsign required' and refusal['mode'].confirm == P.CONFIRM_NONE


def test_repeats_are_dropped_a_gap_hangs_up_and_a_second_caller_is_busy(board):
    node = board.node
    request, _ = opened(board)
    node.report(request)
    node.indicate(envelope(OPEN, NONCE, 0, b'K1ABC-7'))
    node.indicate(envelope(OPEN, 77, 0, b'K2XYZ'), src=OTHER)
    node.indicate(envelope(LINE, NONCE, 1, b'?'))
    node.indicate(envelope(LINE, NONCE, 1, b'?'))
    until(lambda: len(kinds(board.events, 'repeat')) == 2 and node.envelopes(CLOSE))
    busy, (_, nonce, _, why) = node.envelopes(CLOSE)[0]
    assert (busy['dest'], nonce, why) == (OTHER, 77, b'busy')
    assert len(kinds(board.events, 'up')) == 1 and len(kinds(board.events, 'repeat')) == 2
    assert len(kinds(board.events, 'data')) == 1
    node.indicate(envelope(LINE, NONCE, 3, b'\r'))
    until(lambda: len(node.envelopes(CLOSE)) == 2)
    assert kinds(board.events, 'gap')


def test_expired_page_ends_the_contact(board):
    node = board.node
    request, _ = opened(board)
    node.report(request, ok=False, reason=P.REJECT_TTL)
    until(lambda: node.envelopes(CLOSE))
    assert kinds(board.events, 'settled')[0]['value'] == 'failed'
    close, _ = node.envelopes(CLOSE)[0]
    node.report(close, ok=False)
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'down')[0]['value'] == 'goodbye undelivered (reason 1)'
    assert not kinds(board.events, 'drain') and not kinds(board.events, 'resent')


def test_page_refused_as_not_responding_is_resent_unchanged_a_bounded_number_of_times(board):
    node = board.node
    request, _ = opened(board)
    node.report(request, ok=False, reason=P.REJECT_NOT_RESPONDING)
    until(lambda: len(node.requests) == 2)
    assert node.requests[1]['u_pdu'] == request['u_pdu'] and not kinds(board.events, 'drain')
    node.report(node.requests[1])
    until(lambda: kinds(board.events, 'drain'))
    node.indicate(envelope(LINE, NONCE, 1, b'?\r'))
    until(lambda: len(node.envelopes(PAGE)) == 3)
    second = node.envelopes(PAGE)[2][0]
    for resends in (2, 3):
        node.report(second, ok=False, reason=P.REJECT_NOT_RESPONDING)
        until(lambda: len(kinds(board.events, 'resent')) == resends)
    node.report(second, ok=False, reason=P.REJECT_NOT_RESPONDING)
    until(lambda: node.envelopes(CLOSE))
    assert [e['value'] for e in kinds(board.events, 'resent')] == [1, 2, 2]
    assert kinds(board.events, 'settled')[-1]['value'] == 'failed'


def test_goodbye_drains_then_close_is_confirmed(board):
    node = board.node
    request, _ = opened(board)
    node.report(request)
    node.indicate(envelope(LINE, NONCE, 1, b'G\r'))
    until(lambda: 'goodbye' in node.text().lower())
    page, _ = node.envelopes(PAGE)[-1]
    assert not node.envelopes(CLOSE)
    node.report(page)
    until(lambda: node.envelopes(CLOSE))
    close, (_, nonce, sequence, _) = node.envelopes(CLOSE)[0]
    assert nonce == NONCE and sequence == len(node.requests)
    node.report(close)
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'down')[0]['value'] == 'hung up' and not kinds(board.events, 'abort')


def test_unconfirmed_close_is_abandoned_at_the_deadline(board):
    node = board.node
    board.entrance.disconnect_s = .3
    request, _ = opened(board)
    node.report(request)
    node.indicate(envelope(LINE, NONCE, 1, b'G\r'))
    until(lambda: 'goodbye' in node.text().lower())
    node.report(node.envelopes(PAGE)[-1][0])
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'abort') and node.envelopes(CLOSE)
    assert kinds(board.events, 'down')[0]['value'] == 'disconnect deadline expired'


def test_caller_close_ends_the_contact_and_a_new_open_gets_a_new_epoch(board):
    node = board.node
    request, _ = opened(board)
    node.report(request)
    node.indicate(envelope(CLOSE, NONCE, 1, b'73'))
    until(lambda: kinds(board.events, 'down'))
    assert kinds(board.events, 'down')[0]['value'] == 'caller closed'
    node.indicate(envelope(OPEN, NONCE + 1, 0, b'K1ABC'))
    until(lambda: len(kinds(board.events, 'up')) == 2)
    assert [e['epoch'] for e in kinds(board.events, 'up')] == [1, 2]
