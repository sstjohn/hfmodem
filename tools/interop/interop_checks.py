# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Peer-free selftests of the shared air, cases and paths; every kit's selftest runs them."""
from pathlib import Path

import numpy as np
import pytest

import interop_kit as k
import interop_sessions as s


@pytest.mark.parametrize('xdg', ['unset', 'relative', 'absolute'])
def test_peer_free_default_cache_is_external_and_namespaced(monkeypatch, tmp_path, xdg):
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    if xdg != 'unset':
        monkeypatch.setenv('XDG_CACHE_HOME', 'cache' if xdg == 'relative' else str(tmp_path))
    base = tmp_path if xdg == 'absolute' else Path.home() / '.cache'
    one, two = k.default_cache('peer', tmp_path / 'one'), k.default_cache('peer', tmp_path / 'two')
    assert one.parent == two.parent == base / 'hfmodem' / 'peer-interop'
    assert one != two and not one.is_relative_to(k.INTEROP)


def test_peer_free_an_explicit_cache_keeps_kits_apart(monkeypatch, tmp_path):
    monkeypatch.setenv('HFMODEM_INTEROP_CACHE', str(tmp_path))
    assert k.cache('one') == tmp_path.resolve() / 'one' != k.cache('two')


def test_peer_free_cable_delays_every_block_by_fifty_ms():
    cable, sent = s.Cable(), []
    heard = []
    for i in range(12):
        block = np.full(s.BLOCK, float(i + 1))
        sent.append(block)
        heard.append(cable.next_block())
        cable.process(block)
    assert s.CABLE == 2400 and all(not x.any() for x in heard[:5])
    assert all((x == y).all() for x, y in zip(heard[5:], sent))


def test_peer_free_timeline_transmissions_are_serial_and_keep_their_place():
    t = s.Timeline()
    t.n = 100
    t.emit(np.ones(700))
    t.emit(np.full(100, 2.))
    out = np.concatenate([t.output(0, 480), t.output(480, 480)])
    assert (out[:100] == 0).all() and (out[100:800] == 1).all() and (out[800:900] == 2).all()
    assert t.clock() == 1000 + 900 / 48000


def test_peer_free_payloads_and_prefix_checks():
    pa, pb = s.payloads(100, ('Kestrel', 'SPEEDBIRD'))
    assert len(pa) == len(pb) == 100 and pa != pb and pa.startswith(b'Hello SPEEDBIRD from Kestrel')
    s.check_prefix(bytearray(pa[:40]), pa)
    for wrong in (pa[:39] + b'?', pa + b'x'):
        with pytest.raises(s.DeliveryError):
            s.check_prefix(bytearray(wrong), pa)


def test_peer_free_classification():
    assert s.classify(None, 'post-close', True, None) == 'pass'
    assert s.classify(s.DeliveryError('x'), 'connect', False, None) == 'no-connect'
    assert s.classify(s.DeliveryError('x'), 'a-to-b', True, None) == 'transfer-timeout'
    assert s.classify(s.DeliveryError('cleanly disconnected'), 'a-to-b', True, None) == 'early-disconnect'
    assert s.classify(s.DeliveryError('x'), 'disconnect', True, None) == 'missing-orderly-close'
    assert s.classify(TimeoutError(), 'a-to-b', True, None) == 'invalid'
    assert s.classify(s.DeliveryError('x'), 'a-to-b', True, 'b') == 'corruption'


def test_peer_free_host_checks_and_levels():
    lines = ['OK', 'PENDING', 'CONNECTED N0CALL N1CALL 2300', 'BUFFER 89', 'BUFFER 0',
             'BITRATE (4)  175 bps RX', 'BITRATE (6)  363 bps RX', 'BITRATE (5)  270 bps TX', 'DISCONNECTED']
    good = s.host_checks(lines, caller='N0CALL', answerer='N1CALL', bw=2300, answering=True, sent=True)
    assert good['ok'] and all(v is not False for v in good['checks'].values())
    bad = s.host_checks(lines[2:] + ['WRONG', 'DISCONNECTED'], caller='N1CALL', answerer='N0CALL',
                        bw=2300, answering=True, sent=True)['checks']
    assert not any(bad[k] for k in ('connected_line', 'pending_before_connected', 'one_disconnected', 'no_wrong'))
    assert s.levels(lines) == {'tx': dict(highest=5, final=5), 'rx': dict(highest=6, final=6)}


def test_peer_free_an_idle_poll_without_an_answer_is_counted():
    log = '\n'.join(['    10.000   tx c50 f2 Idle', '    11.000   rx c51 f2 hits 9', '    20.000   tx c50 f2 Idle',
                     '    22.000   tx c50 f2 Idle', '    23.000   tx L3x1 Idle'])
    assert s.unanswered_idles(log) == [20.0]


def test_peer_free_callers_name_the_stations_or_their_sides():
    peer = s.Station('Peer', 'peer', None)
    assert s.callers(s.KESTREL, peer) == ('kestrel', 'peer') and s.callers(peer, peer) == ('a', 'b')


@pytest.mark.parametrize('argv', [['control', '--caller', 'kestrel'], ['session', '--caller', 'a'],
                                  ['session', '--idle', '-1'], ['session', '--application-gap', '-1'],
                                  ['session', '--bytes', '0']])
def test_peer_free_parser_rejects_invalid_cases(argv):
    kinds = {'session': ('kestrel', 'peer'), 'control': ('a', 'b'), 'host': ()}
    with pytest.raises(SystemExit):
        s.checked(s.parser('', kinds, ['kestrel', 'peer', 'a', 'b']), kinds, [*argv, '--out', '/nonexistent/x'])
