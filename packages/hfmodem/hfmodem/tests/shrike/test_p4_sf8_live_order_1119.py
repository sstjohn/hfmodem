# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4SPB 2026-11-14 05:11Z: a prepared SF8 copy decoded only after its answer.

On air the SF8 preparation at 112.26 s placed at coherence .39, under the .40
knee, so the prepared SF16 finish ran first. Its 16 ms used the slot's SF8
work, and the CRC-valid SF8 frame came out of relaxed work after the answer:
we re-keyed the held counter-0 V27 instead of accepting the next packet.

The replay keeps the declared sample clock and, in one window only, charges
the capture lag and each LONG frontend the cost measured on the Mac that flew
the arm. Earlier slots keep the free frontends, so the chain reaches the
window as it did.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.shrike import p4longdecode, p4oracle, p4receiver
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as arm
from hfmodem.tests.shrike.test_p4_long_dispatch_deadline_1111 import ONSET as AT, prepared_receiver

FS = 48000
ONSET = 5388490
ANSWER = 5551690
# Measured on the flying Mac (p4-probe.json elapsed_ms); long_prefix offline.
COSTS_MS = dict(capture_lag=7.5, sf8_prepare=25, sf8_full=33, sf8_tail=2, long_prepare=20,
                long_prefix=1.5, long_finish=5, long_placed=17, search_sf16=10, search_sf8=3)


def charged_replay(monkeypatch, window=(ONSET, ANSWER)):
    start, end = window
    streams = []

    class Charged(arm.Stream):
        def __init__(self, audio):
            super().__init__(audio)
            streams.append(self)

        def take_until(self, until):
            part = super().take_until(until)
            if start <= self.pos < end:
                self.wall = max(self.wall, self.pos + round(COSTS_MS['capture_lag'] * FS / 1000))
            return part

    def charge(name, function):
        def charged(*args, **kwargs):
            result = function(*args, **kwargs)
            stream = streams[-1]
            if start <= stream.sample_now() < end:
                stream.wall = stream.sample_now() + round(COSTS_MS[name(*args, **kwargs)] * FS / 1000)
            return result
        return charged

    monkeypatch.setattr(arm, '_cache', {})
    monkeypatch.setattr(arm, 'Stream', Charged)
    monkeypatch.setattr(p4oracle, 'prepare_despread_long',
                        charge(lambda *a, **k: 'long_prepare', p4oracle.prepare_despread_long))
    monkeypatch.setattr(p4oracle, 'long_prefix_coherence',
                        charge(lambda *a, **k: 'long_prefix', p4oracle.long_prefix_coherence))
    monkeypatch.setattr(p4oracle, 'finish_despread_long',
                        charge(lambda *a, **k: 'long_finish', p4oracle.finish_despread_long))
    placed = p4oracle.placed_despread

    placed_long = charge(lambda *a, **k: 'long_placed', placed)
    monkeypatch.setattr(p4oracle, 'placed_despread', lambda *a, **k: (
        placed_long if k.get('count') in (369, 373) else placed)(*a, **k))
    recover = p4receiver.P4Receiver._recover_sf8
    monkeypatch.setattr(p4receiver.P4Receiver, '_recover_sf8', charge(
        lambda *a, data_symbols, **k: ('sf8_prepare' if data_symbols == 680 else
                                       'sf8_full' if data_symbols == 696 else 'sf8_tail'),
        recover))
    monkeypatch.setattr(p4longdecode.LongSearch, 'advance', charge(
        lambda search, *a, **k: 'search_sf8' if len(search.members) <= 8 else 'search_sf16',
        p4longdecode.LongSearch.advance))
    return arm.replay('k4spb', fail_at=153.509)


def test_k4spb_prepared_sf8_under_the_knee_is_read_and_accepted_in_its_grant(monkeypatch):
    probe = charged_replay(monkeypatch)
    sf8 = [e for e in probe.link_events if e['event'] == 'long-engine'
           and abs(e['at'] - ONSET) < FS // 10 and e['members'] == 8]
    assert any(e['crc_valid'] and e['timely'] and not e['relaxed'] for e in sf8), sf8
    answer = arm.keyed(probe, (ANSWER - FS // 10) / FS, (ANSWER + FS // 10) / FS)
    assert len(answer) == 1, answer
    keyed = answer[0]
    assert keyed['at'] == keyed['nominal_due'], keyed
    # K4SPB 05:11Z reads this 0x41 long from its 89.764 copy on, so the word
    # that took it stands at 111.914 and here (row 35b).
    assert [e['word'] for e in arm.keyed(probe, 111.8, 112.)] == ['V27']
    assert (keyed['word'], keyed['answers_counter'], keyed['current_slot_accepted']) == ('V27', 1, True), keyed
    assert not any(e['event'] == 'acked-repeat' and abs(e['at'] - ONSET) < FS // 10
                   for e in probe.link_events)



def test_k4spb_weak_sf16_copy_keeps_the_sf16_first_read(monkeypatch):
    # 153.51 s is an SF16 copy whose prefix places at .173 and SF8 at .217;
    # it matches the 149.76 s frame only if read first, as at base.
    onset, start, end = round(153.51 * FS), round(153.3 * FS), round(157.0 * FS)
    probe = charged_replay(monkeypatch, window=(start, end))
    live = [e for e in probe.link_events if e['event'] == 'long-engine'
            and abs(e['at'] - onset) < FS // 10 and not e['relaxed']]
    assert live and live[0]['members'] != 8, live
    assert live[0]['crc_valid'] and live[0]['timely'], live
    keys = [(e['at'], e['word'], e['purpose']) for e in arm.keyed(probe, 153., 161.)
            if e['at'] == e['nominal_due']]
    # K4SPB 05:11Z: the 0x43 at 146.014 is the second clean SF16 long in its
    # run and draws T27 (row 39); the 149.76 frame changes it (row 33).
    assert [e['word'] for e in arm.keyed(probe, 149.3, 149.5)] == ['T27']
    # A failed client is no close while the peer decodes (N5TW 12-16 21:17Z).
    assert keys == [(at, 'X27', None) for at in (7351888, 7531825, 7711898)], keys


@pytest.mark.parametrize('sf8, prefix, order', [
    (.39, .10, ['sf8', 'sf16']),   # K4SPB 112.26 s
    (.35, .34, ['sf16', 'sf8']),   # K4SPB 134.76 s, an SF16 copy
    (.22, .17, ['sf16', 'sf8']),   # K4SPB 153.51 s, a weak SF16 copy
    (.42, .40, ['sf8', 'sf16']),   # at the SF8 knee the order is unchanged
])
def test_sf16_prefix_ranks_a_placed_sf8_under_the_knee(monkeypatch, sf8, prefix, order):
    rx = prepared_receiver(monkeypatch)
    rx._sf8_prepared[(AT, 0.)] = SimpleNamespace(coherence=sf8)
    rx._long_prepared[(AT, 0.)] = dict(coherence=prefix)
    calls = []
    monkeypatch.setattr(rx, '_sf8_long', lambda *a, **kw: calls.append('sf8'))
    monkeypatch.setattr(rx, '_long', lambda *a, **kw: (calls.append('sf16'), (None, 0.))[1])
    monkeypatch.setattr(rx, '_normal_long', lambda *a, **kw: (None, 0.))
    rx._packet(np.zeros(round(4.4*FS)), 0)
    assert calls == order
