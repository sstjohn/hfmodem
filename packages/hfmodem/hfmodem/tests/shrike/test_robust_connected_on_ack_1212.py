# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A robust answer opens link setup; the link is up once the callee takes our callsign.

KA3ZAI answered our robust call with entry 3 and then repeated P2 CS1 to every
callsign packet we keyed (2026-12-11), while the console reported it connected.
"""
from collections import deque

import pytest

from hfmodem.contact.pchat import Transmissions
from hfmodem.shrike import onair
from hfmodem.shrike.arq import CS_ACK, PactorArq, State
from hfmodem.shrike.ptc import PtcHost
from hfmodem.tests.shrike.p3_arq_support import Keyed, cs_event
from hfmodem.shrike import spec
from hfmodem.shrike.arq import CS_BREAKIN
from hfmodem.tests.shrike.test_robust_answer_0923 import _air, _keyed
from hfmodem.tests.shrike.test_robust_bridge_0927 import _bridge_peer


def _setup():
    host = PtcHost(peer=Keyed(), mycall='W9SSJ')
    host.arq.on_host_connect('W9SSJ', '%KA3ZAI')
    host.arq.on_rx_robust_answer(3)
    assert host.enter_robust_bridge()
    return host


def _link(host):
    return list(host.channel(host.ptchn).link)


def test_an_answer_is_link_setup_not_a_link():
    host = _setup()
    assert host.arq.state == State.CONNECTING and host.arq.robust_setup
    assert 'robust answer entry 3 -> PACTOR-2 bridge at counter 1, level 1' in host.log_lines
    assert not _link(host)
    host.arq.on_rx_cs(CS_ACK)            # a CS1 is no acceptance of our callsign
    host.tick()
    assert host.arq.state == State.CONNECTING and not _link(host)
    host.arq.on_host_abort()
    assert _link(host) == [f'({host.ptchn}) LINK FAILURE with KA3ZAI']


@pytest.mark.parametrize('take', ['cs2', 'entry6'])
def test_a_taken_callsign_brings_the_link_up(take):
    host = _setup()
    assert host.take_bridge_ack(1) if take == 'cs2' else host.take_bridge_grant()
    assert host.arq.state == State.CONNECTED and not host.arq.robust_setup
    if take == 'entry6':
        assert not _link(host) and host.arq.entry_pending
        host.on_rx_event(cs_event(CS_BREAKIN, spec.Protocol.PACTOR3))
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']


def test_typed_text_waits_for_the_link():
    host = _setup()
    host._admit_terminal(b'HELLO')
    host.service_host_output()
    assert host.arq.payload_ledger.accepted == 0 and not host.peer.packets
    assert host.take_bridge_ack(1)
    assert bytes(host.arq._inflight.payload) == b'HELLO'


def test_typed_text_is_not_sent_when_setup_fails():
    host = _setup()
    host._admit_terminal(b'HELLO')
    host.service_host_output()
    host.arq.on_host_abort()
    assert not host.peer.packets and host.arq.payload_ledger.accepted == 0
    assert host.terminal_retired[-1]['original'] == b'HELLO'


def _watch(monkeypatch):
    """Every ARQ state entered, the PTC link lines, and the console's verbose lines."""
    states, links, records = [], [], deque()
    to, established, down = PactorArq._to, PtcHost._link_established, PtcHost.disconnected

    def enter(arq, state):
        states.append(state)
        to(arq, state)

    def up(host, dxcall):
        established(host, dxcall)
        links.append(_link(host)[-1])

    def gone(host):
        down(host)
        links.append(_link(host)[-1])

    monkeypatch.setattr(PactorArq, '_to', enter)
    monkeypatch.setattr(PtcHost, '_link_established', up)
    monkeypatch.setattr(PtcHost, 'disconnected', gone)
    monkeypatch.setattr(onair.RadioTx, 'tx_listener', staticmethod(records.append), raising=False)
    return states, links, records


def test_cs1_repeats_end_the_bridge_as_a_link_failure(tmp_path, monkeypatch):
    _bridge_peer(tmp_path, [0] * 8)
    states, links, records = _watch(monkeypatch)
    keyed = _keyed(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '4',
               '--robust-p2-opening', 'none')
    assert State.CONNECTED not in states, log
    assert '** CONNECTED' not in log and '** LINK FAILURE with K7ABC **' in log, log
    assert links == ['(4) LINK FAILURE with K7ABC'], log
    assert sum('ROBUST BRIDGE' in what for _, what, _ in keyed) == 4
    heard = [r['label'] for r in records if r['outcome'] == 'heard']
    assert heard == ['robust answer entry 0'] + ['robust bridge reply P2 CS1 (entry 0)'] * 4
    console = Transmissions(deque(records)).lines()
    assert 'RX robust answer entry 0' in console
    assert console.count('RX robust bridge reply P2 CS1 (entry 0)') == 4


@pytest.mark.parametrize('entries,word', [([1] + [None] * 8, 'P2 CS2 (entry 1)'),
                                          ([0, 6] + [None] * 8, 'P2 entry 6')],
                         ids=['cs2', 'entry6'])
def test_the_callsign_taken_connects(tmp_path, monkeypatch, entries, word):
    _bridge_peer(tmp_path, entries)
    states, links, records = _watch(monkeypatch)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '4',
               '--robust-p2-opening', 'none')
    assert State.CONNECTED in states, log
    if word == 'P2 entry 6':
        assert not any('CONNECTED to' in line for line in links), log
    else:
        assert links[0] == '(4) CONNECTED to K7ABC', log
    heard = [r['label'] for r in records if r['outcome'] == 'heard']
    assert heard[-1] == f'robust bridge reply {word}', heard
    assert log.index('[robust bridge] slot') < log.index('state CONNECTING -> CONNECTED')


def test_a_refused_bridge_is_a_link_failure(tmp_path, monkeypatch):
    _bridge_peer(tmp_path, [0] * 8)
    states, links, _ = _watch(monkeypatch)
    monkeypatch.setattr(PtcHost, 'enter_robust_bridge', lambda host, **kw: False)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-opening', 'none')
    assert '!! the P2 bridge would not open' in log, log
    assert State.CONNECTED not in states and links == ['(4) LINK FAILURE with K7ABC'], log


@pytest.mark.parametrize('limit,cycles', [(None, 7), (3, 4), (255, 7)])
def test_setup_left_to_the_cycle_is_bounded(limit, cycles):
    host = _setup()
    host.arq.cfg.host_error_limit = limit
    assert host.arq.cfg.max_connect_retries == 6
    for _ in range(cycles - 1):
        host.arq.on_cycle()
    assert host.arq.robust_setup and not _link(host)
    host.arq.on_cycle()
    assert host.arq.state not in (State.CONNECTING, State.CONNECTED)
    assert _link(host) == [f'({host.ptchn}) LINK FAILURE with KA3ZAI']


def test_a_forced_entry_is_reported_once_the_peer_answers_it():
    host = _setup()
    host._admit_terminal(b'HELLO')
    assert host.take_bridge_grant(forced=True)
    host.service_host_output()
    assert not _link(host) and host.arq.payload_ledger.accepted == 0
    host._entry_answered()
    assert _link(host) == [f'({host.ptchn}) CONNECTED to KA3ZAI']
    assert host.arq.payload_ledger.accepted == 5


def test_an_unanswered_forced_entry_is_a_link_failure():
    host = _setup()
    assert host.take_bridge_grant(forced=True)
    host.arq.on_host_abort()
    assert _link(host) == [f'({host.ptchn}) LINK FAILURE with KA3ZAI']


@pytest.mark.parametrize('entries,linked', [([1] + [None] * 8, True), ([0] * 8, False)],
                         ids=['cs2', 'cs1-only'])
def test_closing_id_knows_whether_the_bridge_linked(tmp_path, monkeypatch, entries, linked):
    from hfmodem.core import identification
    _bridge_peer(tmp_path, entries)
    asked, required = [], identification.CallIdentity.closing_required

    def closing(identity, mode, *, optional, linked=False):
        asked.append(linked)
        return required(identity, mode, optional=optional, linked=linked)

    monkeypatch.setattr(identification.CallIdentity, 'closing_required', closing)
    log = _air(tmp_path, '--after-robust', 'p2', '--robust-p2-max', '4',
               '--robust-p2-opening', 'none', '--cwid-optional')
    assert asked and set(asked) == {linked}, log
