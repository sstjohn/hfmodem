# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 16:24Z: the opening slot 21.308 went unkeyed.

X27 to our v7 sat 3.0 Hz off the word's table carrier, so its partial read
took the carrier recovery and cost 34.5 ms against ~12 ms for each W27 before
it. The decision published 4.3 ms past key notice. Most of that read rebuilt
the word templates for measured carrier offsets the cache had not seen."""
from contextlib import ExitStack
import time
from unittest.mock import patch

import pytest

from hfmodem.shrike import onair, p4host, p4words
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_cutcount_1218 import recording
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx

OPENING = '20261218T162406'
WS8EOC = '20261218T164550'
V7, SLOT = 962800, 1022800
# The flight's key notice: every decision's admission_at is due-2916.
KEY_NOTICE = 2916


def replay(prefix, end_s, *, x27_cost=None):
    capture, recorded = recording(prefix)
    audio = arms.tape(capture)[:round(end_s*FS)].copy()
    for e in recorded['emissions']:
        audio[e['audio_start']:e['audio_end'] + FS//10] = 0
    opening = recorded['emissions'][0]
    stream = Stream(audio)
    stream.pos = stream.wall = opening['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = KEY_NOTICE, 128, 144
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [opening.copy()]
    tx.p4_probe.values = (7, 38)
    flown = dict(p4_breakin='stock', p4_answer_offset=.925, p4_long_answer_offset=3.425,
                 p4_train_policy='repeat', p4_data='long', p4_long_level=3)
    for key, value in {**arms.preset(), **flown}.items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    rx = tx.sessrx.p4
    spent = []
    for method, cost in (('read_partial', .003), ('read_window', .004)):
        read = getattr(rx, method)

        def timed(*args, _read=read, _cost=cost, _method=method, **kwargs):
            started, cpu = stream.sample_now(), time.thread_time()
            result = _read(*args, **kwargs)
            if _method == 'read_partial':
                spent.append((started, cpu, time.thread_time()))
            x27 = x27_cost is not None and _method == 'read_partial' and SLOT-FS//4 < started < SLOT
            stream.wall = stream.sample_now() + round((x27_cost if x27 else _cost) * FS)
            return result

        setattr(rx, method, timed)
    key = tx._tx

    def emit(burst, what):
        key(burst, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    tx._tx = emit
    adapter = p4host.P4Host
    with ExitStack() as stack:
        arms.declared(stack, stream)
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(opening['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    return tx.p4_probe, spent


def keyed(probe, lo_s, hi_s):
    return [e for e in probe.link_events if e['event'] == 'Keyed' and lo_s*FS <= e['at'] < hi_s*FS]


def test_record_x27_published_past_key_notice():
    decision = next(e for e in recording(OPENING)[1]['link_events']
                    if e['event'] == 'Decision' and e.get('scheduled_at') == SLOT)
    assert decision['work_ms']['read_partial'] > 34
    assert decision['published_at_sample'] - (SLOT - KEY_NOTICE) == 207
    assert decision['missed_slots'] == 1


def test_opening_x27_keys_v38_on_its_slot_at_the_flight_read_cost():
    # The flight's W27 reads cost 12-15 ms; the X27 read now costs no more.
    probe, _ = replay(OPENING, 23.3, x27_cost=.012)
    keys = keyed(probe, 13, 23.3)
    assert [(e['at'], e['value']) for e in keys] == (
        [(at, 7) for at in range(662800, SLOT, 60000)] + [(SLOT, 38), (SLOT + 60000, 38)])
    x27 = next(h for h in probe.heard if h.get('word') == 'X27' and h['provisional'])
    assert (x27['onset_sample'], x27['responds_to']) == (1008715, V7)
    assert x27['cfo_hz'] == pytest.approx(3.9, abs=.2)
    decision = next(e for e in probe.link_events if e['event'] == 'Decision'
                    and e['scheduled_at'] == SLOT)
    assert decision['missed_slots'] == 0
    assert decision['published_at_sample'] <= 1018990


@pytest.mark.wall_clock
def test_opening_x27_read_spends_little_on_word_templates(monkeypatch):
    # The flight's process was fresh, so its template cache started empty.
    # Before this fix the dev Mac spent 9 ms of a 12 ms X27 read here.
    cached = p4words._placed_templates
    cached.cache_clear()
    builds = []

    def timed(*args):
        cpu = time.thread_time()
        result = cached(*args)
        builds.append((cpu, time.thread_time() - cpu))
        return result

    monkeypatch.setattr(p4words, '_placed_templates', timed)
    _, spent = replay(OPENING, 21.4)
    _, began, ended = next(read for read in spent if SLOT-FS//4 < read[0] < SLOT)
    templates = sum(cost for at, cost in builds if began <= at < ended)
    assert templates <= .4 * (ended - began), (templates, ended - began)


def test_ws8eoc_repeat_run_answers_unchanged():
    # WS8EOC-80 12-18 16:45Z, 28-43 s: the peer repeated c2 and every answer
    # keyed on its nominal slot with ~11 ms of admission margin. Only 28.186
    # followed a late read (35.8 ms, body unread): it keyed the X27 again
    # where the packet read in time answers V27, as the next two slots did.
    probe, _ = replay(WS8EOC, 43.3)
    flown = [e for e in recording(WS8EOC)[1]['link_events']
             if e['event'] == 'Keyed' and 28*FS <= e['at'] < 43*FS]
    keys = keyed(probe, 28, 43)
    assert (flown[0]['word'], flown[0]['purpose']) == ('X27', 'repeat-request')
    assert [e['word'] for e in keys] == ['V27'] + [e['word'] for e in flown[1:]]
    assert all(abs(a['at'] - b['at']) <= FS//1000 for a, b in zip(keys, flown))
