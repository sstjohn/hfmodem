# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import hashlib
import json
from pathlib import Path

import pytest

from hfmodem.shrike import arq, p3acquire, rxfront, spec
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_tx_gear_hold import control, sender

FIXTURE = Path(__file__).with_name('fixtures') / 'ws8eoc-empty-1002'


def acceptance():
    host, seam = sender(enabled=False)
    a = host.arq
    a.dxcall = 'WS8EOC'
    a.cfg.p3_max_try = 2
    a._inflight = arq._Packet(0, b'FS ', 1, breakin=True)
    a._outbuf = bytearray(b'+\r')
    a._buffer_raw = 5
    a._next_seq = 1
    return host, seam


def drained():
    host, seam = acceptance()
    control(host, 4)
    assert host.arq._buffer_raw == 2 and host.arq.acked == 1
    assert seam.frames == [(3, 1, b'+\r')]
    control(host, 2)
    assert host.arq._buffer_raw == 0 and host.arq.acked == 2
    assert host.arq._inflight is None
    return host, seam


def deferred():
    """A trial deferred to the next cut, as flown on 10-02. Nothing queued now
    takes no step, so the scene seeds what that climb left."""
    host, seam = drained()
    a = host.arq
    assert a.speed_level == 3 and a._p3_next_trial_from is None
    a._sl = a._peer_sl = 4
    a._p3_next_trial_from = 3
    return host, seam


def test_recorded_second_cs4_repeats_the_opening_trial():
    """WS8EOC 1002: the second CS4 answered the SL2 trial `+\\r`. Credited, the
    empty seq=2 went out at SL3 twice before MAXTry took it back to SL2. That
    CS4 never showed the gateway held `+\\r`, so the trial goes out again, at
    the SL3 a turn behind the break-in's CS4 now opens on."""
    host, seam = acceptance()
    a = host.arq
    control(host, 4)
    control(host, 4)
    assert seam.frames == [(3, 1, b'+\r')] * 2
    assert a._buffer_raw == 2 and a.acked == 1 and a.speed_level == 3
    assert a._inflight.trial_from == 2 and a._inflight.sent_at_level == 2
    assert not any('advises' in line for line in host.log_lines)


def test_drained_queue_holds_sl3():
    host, seam = drained()
    a = host.arq
    a.on_cycle()
    assert seam.frames == [(3, 1, b'+\r'), (3, 0x1a, b'')]
    assert a._inflight.trial_from is None
    control(host, 4)
    assert '[speed] peer advises SL4; queue 0 B, staying at SL3' in host.log_lines
    assert a.speed_level == 3 and a.acked == 3


def test_seeded_empty_trial_falls_back_without_changing_the_counter():
    host, seam = deferred()
    a = host.arq
    a.on_cycle()
    assert a._inflight.trial_from == 3 and not a._inflight.idle_trial
    a.on_host_over()
    control(host, 2)
    assert a.speed_level == 4 and a._inflight.sent_at_level == 2
    control(host, 2)
    assert seam.frames == [(3, 1, b'+\r')] + [(4, 0x1a, b'')]*2 + [(3, 0x1a, b'')]
    assert a._inflight.seq == 2 and a._inflight.trial_from is None
    assert not a._inflight.payload and not a._outbuf and a._buffer_raw == 0
    assert a.role == arq.ISS and a.state == arq.State.CONNECTED
    control(host, 1)
    assert a.role == arq.ISS and a._inflight.seq == 3
    assert a._inflight.trial_from is None and a.acked == 3
    control(host, 3)
    assert a.role == arq.IRS


def test_refused_deferred_trial_does_not_spend_maxtry():
    host, seam = deferred()
    a = host.arq
    seam.refuse = True
    a.on_cycle()
    assert a._inflight.trial_from == 3 and a._inflight.sent_at_level == 0
    for _ in range(4):
        control(host, 2)
    assert a.speed_level == 4 and a._inflight.sent_at_level == 0
    seam.refuse = False
    for i in range(2):
        control(host, 2)
        assert a.speed_level == 4 and a._inflight.sent_at_level == i + 1
    control(host, 2)
    assert a.speed_level == 3 and a._inflight.seq == 2
    assert [sl for sl, _, _ in seam.frames] == [3, 4, 4, 3]


@pytest.mark.parametrize('bound', [True, False])
def test_onair_1002_2057_controls_end_the_sl3_loop(bound):
    """WS8EOC's second CS4 never showed it held the SL2 trial `+\\r`, so the
    trial repeats and that word credits nothing. The CS2s that run to the end
    of the tape answered the empty seq=2 flown on that credit; replayed, the
    first is the repeated trial's own word and the rest ask for the empty
    seq=2 again, at the SL3 the turn now opens on. Class B P3-DESC-1217:
    the six-repeat walk was local recovery; the recorded words contain no
    CS5 and cannot command an established descent or manufacture QRT."""
    meta = json.loads((FIXTURE / 'controls.json').read_text())
    path = evidence.CAPTURES / meta['recording']
    if not path.is_file():
        path = evidence.CAPTURES / meta['recording']
    if not path.is_file():
        pytest.skip(f'optional recording is not included: {path}')
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == meta['sha256']
    audio = rxfront.load_wav(str(path))
    host, seam = acceptance()
    host.arq.cfg.p3_repeat_bound = bound
    levels = []
    for i, row in enumerate(meta['controls']):
        lo = row['phase_sample'] - meta['before_samples']
        cut = p3acquire.compensate(audio[lo:lo + meta['window_samples']].astype(float),
                                   meta['offset_hz'])
        ev = rxfront.SyncedRx().control_signal_at(cut, meta['before_samples'])
        assert ev is not None and ev.cs + 1 == row['cs']
        assert (lo + ev.start) / meta['sample_rate'] == pytest.approx(row['onset_s'], abs=1/48000)
        ev.start = row['onset_s']
        host.on_rx_event(ev)
        a = host.arq
        if a._qrt_pending or a.state is not arq.State.CONNECTED:
            continue
        if a._inflight is None:
            assert i == 2 and a._p3_next_trial_from is None
            a.on_cycle()
            assert a._inflight.trial_from is None
        if a._buffer_raw == 0:
            a.on_host_over()
        levels.append(a.speed_level)
        assert a.acked == (1 if i < 2 else 2)
        if i == 1:
            assert (a._inflight.seq, a._inflight.payload, a._inflight.trial_from) == (1, b'+\r', 2)
            assert a._buffer_raw == 2
        if i >= 2:
            assert (a._inflight.seq, a._inflight.status, a._inflight.payload) == (2, 0x1a, b'')
            assert not a._outbuf and a._buffer_raw == 0
    held = 70
    assert levels == [3] * (held + 2)
    assert seam.frames == [(3, 1, b'+\r')] * 2 + [(3, 0x1a, b'')] * held
    assert a.role == arq.ISS and a.state == arq.State.CONNECTED
    assert a._inflight.trial_from is None and not a._qrt_pending


@pytest.mark.parametrize('long_cycle', [False, True])
@pytest.mark.parametrize('minimum', [1, 2])
@pytest.mark.parametrize('queued', [b'', b'new host bytes'])
def test_deferred_trial_returns_to_the_level_cs4_acknowledged(long_cycle, minimum, queued):
    host, seam = deferred()
    a = host.arq
    a.cycle_long = long_cycle
    a.cfg.min_sl = minimum
    a.on_host_data(queued)
    for _ in range(3 if long_cycle else 1):
        a.on_cycle()
    seq, status = a._inflight.seq, a._inflight.status
    for _ in range(2):
        control(host, 2)
    assert a.speed_level == 3 and a.cycle_long == long_cycle
    assert (a._inflight.seq, a._inflight.status) == (seq, status)
    assert a._inflight.payload + bytes(a._outbuf) == queued
    assert a._buffer_raw == len(queued) and a._p3_next_trial_from is None


@pytest.mark.parametrize('transition', ['_take_link', '_give_link', '_enter_connected',
                                        '_finish_disconnected', '_reset_upgrade'])
def test_deferred_trial_cannot_leak_across_a_reset(transition):
    host, _ = deferred()
    getattr(host.arq, transition)()
    assert host.arq._p3_next_trial_from is None


def test_protocol_level_reset_clears_the_deferred_trial():
    host, _ = deferred()
    host.arq.speed_level = 1
    assert host.arq._p3_next_trial_from is None


@pytest.mark.parametrize('excluded', ['p1', 'p2', 'entry', 'breakin', 'qrt'])
def test_deferred_trial_tags_only_ordinary_p3_packets(excluded):
    host, _ = deferred()
    a = host.arq
    if excluded in ('p1', 'p2'):
        host.protocol = getattr(spec.Protocol, 'PACTOR' + excluded[-1])
    elif excluded == 'entry':
        a.entry_pending = True
    elif excluded == 'qrt':
        a._qrt_pending = True
    a._start_next_packet(breakin=excluded == 'breakin')
    assert a._inflight.trial_from is None and a._p3_next_trial_from is None


@pytest.mark.parametrize('defer_qrt', [False, True])
def test_speed_up_does_not_tag_the_next_qrt(defer_qrt):
    host, _ = drained()
    host.arq.on_cycle()
    if not defer_qrt:
        host.arq._qrt_pending = True
    control(host, 4)
    if defer_qrt:
        host.arq._qrt_pending = True
        host.arq.on_cycle()
    assert host.arq._inflight.status & spec.STATUS_QRT
    assert host.arq._inflight.trial_from is None


def test_cs5_steps_down_from_the_level_an_empty_trial_returned_to():
    host, _ = deferred()
    a = host.arq
    a.on_cycle()
    control(host, 2)
    control(host, 2)
    assert a.speed_level == 3 and a._peer_sl == 3
    control(host, 5)
    assert a.speed_level == 2 and a._peer_sl == 2
    # P3-DESC-1217: the next four CS5s repeat; the sixth reduces again.
    for _ in range(4):
        control(host, 5)
        assert a.speed_level == 2 and a._peer_sl == 2
    control(host, 5)
    assert a.speed_level == 1 and a._peer_sl == 1
    assert (a._inflight.seq, a._inflight.status, a._inflight.payload) == (2, 0x1a, b'')


@pytest.mark.parametrize('immediate', [False, True])
def test_idle_field_after_plainly_acknowledged_sl3_stays_there(immediate):
    host, _ = acceptance()
    a = host.arq
    a.cfg.p3_cs4_parity = False
    control(host, 4)
    control(host, 2)
    assert a._established_sl == 3 and a._inflight is None
    a.on_cycle()
    if immediate:
        a.on_host_over()
    control(host, 4)
    if not immediate:
        assert a._inflight is None
        a.on_cycle()
    assert a.speed_level == 3 and a._inflight.sl == 3
    assert a._inflight.trial_from is None and a._inflight.payload == b''
    assert a._buffer_raw == 0 and not a._outbuf and a.role == arq.ISS


def test_cs4_over_an_idle_offer_is_a_maxtry_trial():
    host, seam = acceptance()
    a = host.arq
    a.cfg.p3_cs4_parity = False
    control(host, 4)
    control(host, 2)
    a.on_host_over()
    a.on_cycle()
    assert seam.frames[-1] == (3, 0x5a, b'')
    control(host, 4)
    assert a.speed_level == 4 and a._inflight.trial_from == 3 and a._inflight.idle_trial
    seq, status = a._inflight.seq, a._inflight.status
    control(host, 1)
    assert a.speed_level == 4
    control(host, 1)
    assert a.speed_level == 3 and a._inflight.trial_from is None
    assert (a._inflight.seq, a._inflight.status) == (seq, status)
    assert [sl for sl, _, _ in seam.frames[-3:]] == [4, 4, 3]
