# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.rx import varahf500 as rx
from hfmodem.kestrel.vara import vara_arq as arq, vara_frames as vf, vara_mfsk as mk
from .test_bw500_pairing import _feed, _receiver, read_bodies
from .test_bw500_recovery import _station
from .test_resend_ladders_1020 import tx_nak


def sender(role, level, data):
    hs, io = _station('W1AW')
    hs.role, hs.turn = role, arq._TURN_OURS
    hs._start_at(level)
    hs.send(data)
    return hs, io


@pytest.mark.parametrize('role', ['initiator', 'responder'])
@pytest.mark.parametrize('level', [1, 2, 3, 4])
def test_seventh_over_pairs_after_six_holds(role, level):
    cap = rx._PAYLOAD[level]
    data = bytes(i % 251 for i in range(7 * cap + 4))
    recover = level == 1 and role == 'initiator'
    tx, out = sender(role, 4 if recover else level, data)
    if recover:
        assert tx_nak(tx, 'M') == 1
    for _ in range(6):
        assert tx._tx_pair is None
        assert phy.host_level('500', tx._tx_pending[2]) == level
        tx._continue_frame = (tx._tx_pending, 0)
        tx._took_over_continue()
    assert tx._tx_pair is not None
    peer = 'initiator' if role == 'responder' else 'responder'
    hs, io = _receiver(peer, level, run=6)
    assert hs._peer_pairs_500(level)
    _feed(hs, io, np.pad(out.sent[-1], (rx.FS // 2, rx.FS)))
    assert b''.join(io.host) == data[6 * cap:], io.msgs
    assert len(io.sent) == 1 and not hs._peer_delivery_open


@pytest.mark.parametrize('level', [1, 2, 3])
def test_two_clean_reads_key_one_climb(level):
    tx, _ = sender('responder', level, bytes(range(251)) * 2)
    hs, io = _station('W1AW')
    hs._next_500 = level
    for index, step in enumerate((0, 6, 0)):
        body, _, key = tx._tx_pending
        current = level + (index == 2)
        assert phy.host_level('500', key) == current
        read_bodies(hs, [body], current)
        assert len(io.sent) == index + 1
        samples = io.sent[-1]
        heard = mk.demod_tone_pairs(samples, 8, mk.band_for('500'))
        want = vf.over_continue_frames(hs.called, '500', (step,))[step][0]
        assert tuple(tuple(sorted(pair)) for pair in heard) == want
        assert tx._peer_over_continue(np.pad(samples, rx.FS // 10))
        assert tx._continue_frame == (tx._tx_pending, step)
        tx._took_over_continue()
    assert phy.host_level('500', tx._tx_pending[2]) == level + 1


def test_recorded_over_shapes_through_sender(monkeypatch):
    from collections import defaultdict
    import json

    from hfmodem.tests.evidence import require_input
    from .test_bw500_pairing import FIXTURES

    groups = defaultdict(list)
    for line in require_input(FIXTURES / 'all-overs.jsonl').read_text().splitlines():
        row = json.loads(line)
        if not row['setup'] and row['level'] in range(1, 5) and not 4.1 < row['dur'] < 4.25:
            groups[row['file'], row['who']].append(row)
    pairs = total = 0
    for rows in groups.values():
        tx, _ = _station('W1AW')
        tx.turn = arq._TURN_OURS
        monkeypatch.setattr(tx, '_render_over', lambda *args: np.zeros(1))
        monkeypatch.setattr(tx, '_took_control_burst', lambda **kw: None)
        for i, row in enumerate(rows):
            level, left = row['level'], row['buffer']
            cap = rx._PAYLOAD[level]
            key = phy.level_key('500', level)
            following = rows[i+1] if i+1 < len(rows) else None
            after = following and following['buffer']
            rekey = (left == 0 and i and phy.over_is_last(tx._tx_pending[0], tx.caller)
                     and row['t0'] - rows[i-1]['t0'] - rows[i-1]['dur'] < 5)
            if rekey:
                tx._retry_data_over(peer_asked=True)
            else:
                # An established pair can carry a padded short remainder and empty close.
                padded = (tx._tx_pair is not None and tx._tx_pending[2] == key
                          and left is not None and 0 < left < rx._PAYLOAD.get(level-1, 0))
                tx._tx_pending = None
                tx._start_at(level)
                size = 3 * cap if left is None else cap if padded else left
                tx._txq = [bytes(cap)] * (size // cap) + [bytes(size % cap)]
                tx._tx_recovery_levels = [key] * len(tx._txq)
                assert tx._tx_data_over()
            paired = tx._tx_pair is not None
            assert 1 + paired == row['frames'], (row, tx._singles)
            total += 1
            pairs += paired
            if left and after == left:
                tx._retry_data_over(peer_asked=True)
            elif following and after != 0:
                tx._txq = [bytes(cap)]
                tx._tx_recovery_levels = [phy.level_key('500', following['level'])]
                tx._continue_frame = tx._tx_pending, 0
                tx._took_over_continue()
    assert (total, pairs) == (1401, 256)


@pytest.mark.parametrize('mode', ['OFF', 'TEXT'])
def test_single_retry_restarts_hold_run(mode):
    tx, _ = _station('W1AW')
    hs, io = _station('W1AW')
    tx.turn = arq._TURN_OURS
    hs.role = 'responder'
    tx._start_at(1)
    hs._next_500 = 1
    for station in (tx, hs):
        station._start_compression(mode)
    cap = rx._PAYLOAD[1]
    data = bytes(range(3*cap)) + b'e'*cap + bytes(range(150, 150+9*cap)) + b'end'
    tx.send(data)
    pairs = []
    for index in range(14):
        body, _, key = tx._tx_pending
        assert phy.host_level('500', key) == 1
        if index == 2:
            hs._rx_read = 1, None
            hs._perform_rx_actions(hs._rx_window.event('X', level=1))
            hs._perform_rx_actions(hs._rx_window.event('E', peer_keying=True))
            if not hs._rx_window.A.sent:
                hs._rx_query(query_start=hs._unkeyed_at + .1)
            assert hs._rx_window.A.kind == 'nak' and hs._rx_window.A.sent
            assert tx_nak(tx, 'M') == 1
            assert tx._tx_pending[0] == body
            assert tx._singles == 0
        if index == 3:
            assert bool(body[-1] & arq.COMP.TEXT_FLAG) == (mode == 'TEXT')
        bodies = tx._over_bodies(body)
        expected = hs._peer_pairs_500(1) and not phy.over_is_last(bodies[0], tx.caller)
        assert (len(bodies) == 2) == expected
        if tx._tx_pair:
            pairs.append(index)
        read_bodies(hs, bodies, 1)
        if phy.over_is_last(body, tx.caller):
            break
        assert hs._rx_window.A.sent and hs._continue_step == 0
        tx._continue_frame = tx._tx_pending, 0
        tx._took_over_continue()
    assert pairs[0] == (10 if mode == 'TEXT' else 8)
    assert b''.join(io.host) == data


def test_one_frame_hint_ends_hold_run():
    tx, _ = sender('responder', 4, bytes(range(83)))
    tx._singles = 5
    tx._took_control_burst = lambda **kw: None
    assert phy.fit_hint(tx._tx_pending[0][-1]) == 2
    tx._continue_frame = tx._tx_pending, 0
    tx._took_over_continue()
    assert tx._singles == 0


def transfer(level, old_tx, old_rx):
    data = bytes(range(251)) * 2
    tx, _ = _station('W1AW')
    tx.role, tx.turn = 'responder', arq._TURN_OURS
    tx._render_over = lambda *args: np.zeros(1)
    tx._start_at(level)
    hs, io = _station('W1AW')
    hs._next_500 = level
    if old_tx:
        pair = tx._pair
        tx._pair = lambda key: pair(key) if not tx._tx_recovery_levels and key == phy.base_level('500') else None
    if old_rx:
        step = hs._answer_step
        hs._answer_step = lambda: 0 if (frame := step()) == 6 else frame
    tx.send(data)
    for count in range(1, 80):
        body, _, key = tx._tx_pending
        current = phy.host_level('500', key)
        read_bodies(hs, tx._over_bodies(body), current)
        if phy.over_is_last(body, tx.caller):
            assert hs._rx_window.A.kind == 'final'
            assert b''.join(io.host) == data
            return count
        assert tx._peer_over_continue(np.pad(io.sent[-1], rx.FS // 10)), io.msgs[-3:]
        tx._took_over_continue()
    pytest.fail('delivery still pending')


@pytest.mark.parametrize('level', [1, 2, 3, 4])
def test_limited_092_peer(level):
    baseline = transfer(level, True, True)
    assert transfer(level, True, False) <= baseline
    assert transfer(level, False, True) <= baseline
