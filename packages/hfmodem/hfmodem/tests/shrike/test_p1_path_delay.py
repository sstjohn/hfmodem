# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Propagation consumes the remainder of the 1.25 s cycle, in both directions.

The 170 ms remainder includes BOTH PTT leads and responder processing/recovery.
At 40 ms settle / 55 ms recovery our answer starts at 65 ms, leaving 65 ms
round trip (32.5 ms each way). A device-free zero-switch station has 160 ms
round trip after its 10 ms response allowance. Neither stretches the master.
"""
import numpy as np
import pytest

from hfmodem.shrike import onair, pactor1
from hfmodem.shrike.arq import State
from hfmodem.shrike.staged_runtime import CYCLE, CONTROL, FS
from .test_staged_runtime import Pair

DEFAULT_DELAYS_MS = [step * 2.5 for step in range(14)]


DELAY_CONFIGS = [(1920, 2640, 0, 1560), (960, 960, 0, 2880),
                 (0, 0, 0, 3840), (1920, 2640, 731, 1194)]


@pytest.mark.parametrize('settle,guard,tail,delay', [
    (settle, guard, tail, delay)
    for settle, guard, tail, limit in DELAY_CONFIGS
    for delay in sorted(set(range(0, limit + 1, 60)) | {limit})])
@pytest.mark.parametrize('caller', [0, 1])
def test_staged_connect_and_data_across_propagation_budget(settle, guard, tail, delay, caller):
    pair = Pair(delay=delay, settle_samples=settle, receive_guard_samples=guard,
                ptt_tail_samples=tail)
    answerer = 1 - caller
    a, b = pair.stations[caller], pair.stations[answerer]
    pair.command(caller, 'connect', b.ptc.mycall)
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations), seconds=5)
    payload = bytes(range(80))
    pair.command(caller, 'data', payload)
    pair.until(lambda: a.flow().confirmed_original == len(payload), seconds=20)
    assert bytes(pair.received[answerer]) == payload, delay
    assert b.ptc.arq.dxcall == a.ptc.mycall
    assert len(pair.transmissions[caller]) >= 5
    starts = [tx.start_sample for tx in pair.transmissions[caller]]
    assert all(y - x == CYCLE for x, y in zip(starts, starts[1:])), delay
    # Check the actual emitted envelope at the other end, including PTT
    # deafness. Merely delivering bytes could hide a retry/collision loop.
    for answer in pair.transmissions[answerer]:
        for packet in pair.transmissions[caller]:
            assert (answer.end_sample + delay <= packet.key_sample
                    or packet.unkey_sample <= answer.start_sample + delay), delay
    # Both caller assignments exercise CS3 in both physical directions at
    # every step. Require reverse delivery AND confirmation, without 'over'.
    reverse_payload = bytes(range(80, 160))
    trace_start = len(pair.trace)
    pair.command(answerer, 'data', reverse_payload)
    pair.command(answerer, 'breakin')
    pair.until(lambda: b.flow().confirmed_original == len(reverse_payload), seconds=30)
    assert bytes(pair.received[caller]) == reverse_payload, delay
    assert bytes(pair.received[answerer]) == payload, delay
    assert any(i == answerer and event[0] == 'tx' and 'BREAK-IN' in event[1]
               and event[2] == 'sent' for i, _, event in pair.trace[trace_start:]), delay


@pytest.mark.parametrize('cs', [0, 1, 2, 3])
@pytest.mark.parametrize('anchor_late', [0, 1, 60, 120, 240])
def test_anchored_word_needs_all_bits_but_no_extra_silence(cs, anchor_late):
    word = pactor1.control_signal(cs)
    audio = np.concatenate((np.zeros(4800), word))
    event = onair._SessionRx._p1_cs(audio, 4800 + anchor_late)
    assert event is not None and event.cs == cs
    assert onair._SessionRx._p1_cs(audio[:-480], 4800 + anchor_late) is None


@pytest.mark.parametrize('delay_ms', DEFAULT_DELAYS_MS)
def test_onair_answer_connect_and_data_with_path_delay(monkeypatch, tmp_path, delay_ms):
    from . import test_answer_loopback as loopback
    monkeypatch.setattr(loopback, 'LEAD_N', 1920)
    air, host, log = loopback._fly(monkeypatch, tmp_path, variant='normal', hz=0, noise=0,
                          path_delay=round(delay_ms * FS / 1000), argv=('--pactor1-only',))
    assert air.caller.latched is not None, log[-4000:]
    assert b'GOOD MORNING FROM THE CALLER' in air.delivered(host), log[-4000:]
    assert loopback.SAID.encode() in air.delivered(air.caller.host), log[-4000:]


@pytest.mark.parametrize('delay_ms', DEFAULT_DELAYS_MS)
def test_onair_caller_connect_and_ack_with_path_delay(delay_ms):
    from .test_grid import _session
    got = _session(cycles=5, hold=8, charge=0, peer=True,
                   d=.065 + 2 * delay_ms / 1000, extra_argv=('--pactor1-only',))
    host = got['tx'].host
    assert host.arq.payload_ledger.confirmed >= 40, got['log'][-5000:]


@pytest.mark.parametrize('response_delay', [.065, .090])
def test_called_p1_reads_first_data_before_its_own_reply(monkeypatch, tmp_path,
                                                       response_delay):
    from . import test_answer_loopback as loopback
    from hfmodem.shrike import spec
    monkeypatch.setattr(loopback, 'LEAD_N', 1920)
    monkeypatch.setattr(onair, '_p1_answer_delay', lambda *args: response_delay)
    deliveries = []
    deliver = onair._SessionRx._deliver_frame

    def observed(rx, event):
        if event.protocol == spec.Protocol.PACTOR1 and event.kind == 'packet':
            tx = rx.host.peer
            deliveries.append((tx.boundary, tx.live.sample_now()))
        return deliver(rx, event)

    monkeypatch.setattr(onair._SessionRx, '_deliver_frame', observed)
    air, _, log = loopback._fly(monkeypatch, tmp_path, variant='normal', hz=0,
                              noise=0, argv=('--pactor1-only',))
    first_data = next(end for _, end, label in air.caller.sent
                      if label.startswith('PKT#'))
    assert deliveries, log[-4000:]
    # This must answer the first DATA in its own cycle. Reading that window
    # at the next cycle's top keys synchronously across the next DATA/QRT.
    boundary, read_at = deliveries[0]
    assert abs(boundary - first_data - round(response_delay * FS)) <= 96
    # Leave the measured 20 ms frame-scan budget before the rig's settle.
    # A scan after the final bridge meets the cycle check above on a free
    # bench clock but spends the real rig's settle window.
    assert read_at + round(.020 * FS) <= boundary - loopback.LEAD_N


@pytest.mark.parametrize('delay_ms,connects', [(0, True), (25, False)])
def test_old_onair_response_phase_spends_the_path_budget(monkeypatch, tmp_path, delay_ms, connects):
    from . import test_answer_loopback as loopback
    monkeypatch.setattr(loopback, 'LEAD_N', 1920)
    monkeypatch.setattr(onair, '_p1_answer_delay', lambda *args: .090)
    air, _, log = loopback._fly(monkeypatch, tmp_path, variant='normal', hz=0, noise=0,
        path_delay=round(delay_ms * FS / 1000), argv=('--pactor1-only',))
    assert (air.caller.latched is not None) == connects, log[-4000:]


@pytest.mark.parametrize('cs', [0, 1, 3])
@pytest.mark.parametrize('cut', [0, 1, 480])
def test_connect_terminal_read_requires_full_window_and_connect_alphabet(cs, cut):
    from types import SimpleNamespace
    last = 6240  # 130 ms: 170 ms remainder minus a 40 ms PTT lead.
    audio = np.concatenate((np.zeros(last), pactor1.control_signal(cs)))
    if cut:
        audio = audio[:-cut]
    found, t0, _, _ = onair._connect_search(SimpleNamespace(), audio, 0, (0,),
                                           last, onair._ConnectEvidence())
    if cs in (0, 3) and not cut:
        assert found is not None and found[0] == cs
        assert round((t0 + found[1]) * FS) == last
    else:
        assert found is None


def test_connect_terminal_read_does_not_extend_into_a_hushed_cycle():
    from types import SimpleNamespace
    last = 6240
    # A long receive-only window is not permission to acquire beyond the
    # normal cycle's key deadline, even if the complete word is in memory.
    audio = np.concatenate((np.zeros(last + CONTROL), pactor1.control_signal(0),
                            np.zeros(CONTROL)))
    found, _, _, _ = onair._connect_search(SimpleNamespace(), audio, 0, (0,),
                                          last, onair._ConnectEvidence())
    assert found is None
