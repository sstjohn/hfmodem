# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A held P3 answer belongs to a sample slot, never a wall-clock worker."""
import numpy as np
import pytest
from hfmodem.shrike.arq import State
from hfmodem.shrike.spec import Protocol
from hfmodem.tests.shrike.test_staged_p3 import p3_pair


def armed_pair():
    pair = p3_pair()
    receiver = pair.stations[1]
    pair.command(0, 'connect', 'W1AW')
    pair.until(lambda: all(s.ptc.arq.state == State.CONNECTED for s in pair.stations))
    pair.command(0, 'data', bytes(range(32)))
    pair.until(lambda: receiver.ptc.protocol == Protocol.PACTOR3
               and receiver.tx.tx_end is not None and receiver._pending is None)
    assert receiver._held is not None
    return pair, receiver


def test_held_reply_completes_only_at_admitted_samples(monkeypatch):
    pair, receiver = armed_pair()
    held = receiver._held
    assert receiver.sample < held.key_sample
    assert not held.reply.audio.flags.writeable
    assert any(e.event_id == 'p3:held-key' and e.sample == held.key_sample for e in receiver.events())
    previous_end = receiver.tx.tx_end
    # A read and timer that produce no new decision still owe this slot's word.
    monkeypatch.setattr(receiver, '_decode', lambda: None)
    monkeypatch.setattr(receiver.ptc, 'tick', lambda **kwargs: None)
    pair.until(lambda: receiver._pending is not None)
    emission = receiver._pending[0]
    assert receiver.sample == emission.key_sample == held.key_sample
    assert receiver.tx.tx_end == previous_end
    np.testing.assert_array_equal(emission.pcm, held.reply.audio)
    pair.until(lambda: receiver.tx.tx_end == emission.end_sample)
    assert receiver.tx._p3_emitted_cs == held.reply.cs
    receiver.complete(receiver.sample)
    with pytest.raises(ValueError, match='consumed'):
        receiver.complete_tx(emission.token, receiver.sample)


def test_fresh_decision_replaces_held_reply_before_key():
    pair, receiver = armed_pair()
    held = receiver._held
    pair.until(lambda: receiver._pending is not None)
    assert receiver.sample < held.key_sample
    assert receiver._held is None
    assert receiver._pending[0].key_sample == held.key_sample


def test_quiet_cancels_held_reply_without_key():
    pair, receiver = armed_pair()
    held = receiver._held
    receiver.tx.cancel_peer_transmissions()
    assert receiver._held is None
    assert not any(e.event_id == 'p3:held-key' for e in receiver.events())
    assert receiver.tx.tx_end < held.key_sample


def test_held_refusal_does_not_account_for_an_acked_word(monkeypatch):
    pair, receiver = armed_pair()
    held = receiver._held
    previous = receiver.tx.tx_end
    used = tuple(receiver.tx.slots_used)
    monkeypatch.setattr(receiver, '_decode', lambda: None)
    monkeypatch.setattr(receiver.ptc, 'tick', lambda **kwargs: None)
    complete = receiver.complete
    monkeypatch.setattr(receiver, 'complete',
        lambda sample: complete(sample, key_outcome='refused'))
    pair.until(lambda: receiver.sample >= held.key_sample)
    assert receiver.tx.tx_end == previous
    assert tuple(receiver.tx.slots_used) == used
    assert receiver._pending is None
    assert not any(event == ('key', True) for side, at, event in pair.trace
                   if side == 1 and at >= held.key_sample)


def test_realtime_p3_armed_late_decision_never_enters_staged_code(monkeypatch, tmp_path):
    from hfmodem.shrike import staged_runtime, completion
    from hfmodem.tests.shrike.test_p3_cycle_change_1111 import (
        test_crc_replaces_committed_word_after_collection_close)
    def forbidden(*args, **kwargs):
        raise AssertionError('real-time P3 entered the staged runtime')
    for cls in (staged_runtime.StagedPactorRuntime, staged_runtime._Rx,
                staged_runtime._Tx, staged_runtime._Arq, staged_runtime._Host):
        monkeypatch.setattr(cls, '__init__', forbidden)
    monkeypatch.setattr(completion.Completion, '__init__', forbidden)
    monkeypatch.setattr(completion, 'then', forbidden)
    test_crc_replaces_committed_word_after_collection_close(tmp_path, monkeypatch, 1)
