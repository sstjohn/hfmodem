# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Public deadline traces and uninterrupted reply grids through P3 turnover."""
import pytest
from hfmodem.shrike.arq import State, IRS
from hfmodem.shrike.spec import Protocol
from hfmodem.shrike.staged_runtime import StagedPactorRuntime, CYCLE
from hfmodem.tests.shrike import test_staged_p3 as sessions


def watch(pair):
    pair.schedules = [[], []]
    pair.grid_emissions = [[], []]
    record = pair.record
    def observed(i, ack):
        record(i, ack)
        station = pair.stations[i]
        schedule = tuple(station.events())
        history = pair.schedules[i]
        if not history or schedule != history[-1][2]:
            history.append((ack.sample, ack.stage, schedule))
        for emission in ack.transmissions:
            pair.grid_emissions[i].append((emission, station.ptc.protocol,
                station.ptc.arq.role, station.tx.slot, station.tx.boundary,
                None if station.tx.raster is None else station.tx.raster.cycle_n))
    pair.record = observed
    return pair


def test_full_session_deadline_traces_and_every_reply_grid(monkeypatch):
    factory = sessions.p3_pair
    monkeypatch.setattr(sessions, 'p3_pair', lambda **kwargs: watch(factory(**kwargs)))
    reference = sessions.p3_session_trace()
    repeated = sessions.p3_session_trace(block=137, reverse=True)
    assert reference.schedules == repeated.schedules
    replies = 0
    labels = {(side, at): event[1] for side, at, event in reference.trace
              if event[0] == 'tx'}
    for side, rows in enumerate(reference.grid_emissions):
        previous = None
        for emission, protocol, role, slot, boundary, cycle in rows:
            if (protocol != Protocol.PACTOR3 or role != IRS
                    or not labels[side, emission.end_sample].startswith('CS')):
                previous = None
                continue
            assert emission.start_sample == boundary
            assert emission.key_sample == boundary - 1920
            if previous is not None:
                last_slot, last_boundary = previous
                assert slot - last_slot == cycle // CYCLE
                assert boundary - last_boundary == cycle
            previous = slot, boundary
            replies += 1
    assert replies >= 10


def test_p3_hold_is_available_while_previous_ptt_tail_drains():
    pair = sessions.p3_pair()
    pair.stations = [StagedPactorRuntime(mycall=call, level=3, ptt_tail_samples=731)
                     for call in ('W9SSJ', 'W1AW')]
    receiver = pair.stations[1]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', bytes(range(32)))
    pair.until(lambda: receiver.ptc.protocol == Protocol.PACTOR3
               and receiver._pending is None and receiver._unkey is not None)
    held = receiver._held
    assert held is not None and held.key_sample > receiver._unkey
    unkey = receiver._unkey
    pair.until(lambda: receiver._unkey is None)
    assert receiver.sample == unkey and receiver._held is held
    with pytest.raises(ValueError):
        held.reply.audio.setflags(write=True)


def test_p3_bidirectional_session_with_ptt_tails(monkeypatch):
    factory = sessions.p3_pair
    def with_tail(**kwargs):
        pair = factory(**kwargs)
        pair.stations = [StagedPactorRuntime(mycall=call, level=3, ptt_tail_samples=731)
                         for call in ('W9SSJ', 'W1AW')]
        return pair
    monkeypatch.setattr(sessions, 'p3_pair', with_tail)
    pair = sessions.p3_session_trace()
    for transmissions in pair.transmissions:
        assert all(b.key_sample >= a.unkey_sample
                   for a, b in zip(transmissions, transmissions[1:]))


def test_tail_release_precedes_a_held_key_at_the_same_sample(monkeypatch):
    from hfmodem.tests.shrike.test_staged_p3_armed import armed_pair
    pair, receiver = armed_pair()
    held = receiver._held
    # Isolate coincident physical edges: the prior PCM is already consumed,
    # but its remaining carrier tail owns exactly up to this held key sample.
    receiver._unkey = held.key_sample
    receiver._rx_due = receiver._tick_due = None
    monkeypatch.setattr(receiver, '_decode', lambda: None)
    monkeypatch.setattr(receiver.ptc, 'tick', lambda **kwargs: None)
    pair.until(lambda: receiver.sample == held.key_sample)
    edges = [event for side, at, event in pair.trace
             if side == 1 and at == held.key_sample and event[0] == 'key']
    assert edges == [('key', False), ('key', True)]
    assert receiver._pending[3] is True
