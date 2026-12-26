# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Every slot we own is keyed however late the reads finish.

K4MSU 80 m 12-10 09:19Z: provisional reads of the gateway's T27s ended 1 to
11 ms after the decision for our next v7, and each time the repeat rolled to
the following slot. Seven slots went empty; after the first, the gateway
answered Z27 and the ladder never advanced. The flights replay here with
every read made slower, with seeded per-read jitter, and with one read of 87
ms among ordinary ones. A link's first read has no measured cost to be
admitted against, so its slot alone is exempt; so is the slot a read far
slower than any before it ran into.

WS8EOC 80 m 12-10 22:22Z: in the idle hold an X27 behind a run of V27 could
not be confirmed before the slot, and the slot waited on it empty (51.936,
71.936). The idle packet keys again there and the confirmed word takes it
from the next slot. A hold slot is unkeyed here when the hold's keys either
side of it are more than a cycle apart."""

import json
import random
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike.p4hold import BreakinHold
from hfmodem.shrike import onair, p4breakintx, p4robusttx
from hfmodem.shrike.p4receiver import P4Receiver
from hfmodem.shrike.p4turn import Kind, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, preset, tape
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans

FS = 48000
CYCLE = round(1.25 * FS)
BASE, SLOW = .003, .087
FLIGHTS = {'k4msu-80-1210-0919': 30, 'k4msu-80-1210-0343': 40, 'ws8eoc-80-1210': 24,
           'k4msu-80-1210-0912': 120, 'ws8eoc-80-1210-0917': 66, 'k4msu-40-1210-1728': 84,
           'k4msu-40-1210-2220': 93, 'ws8eoc-80-1210-2222': 98}
DEFAULT = ('k4msu-80-1210-0919', 'ws8eoc-80-1210')


class Jitter:
    """A read cost drawn afresh for every read, from a fixed seed."""

    def __init__(self, seed, top):
        self.seed, self.rng, self.top = seed, random.Random(seed), top

    def fresh(self):
        return Jitter(self.seed, self.top)

    def __mul__(self, fs):
        return self.rng.uniform(BASE, BASE + self.top) * fs

    def __repr__(self):
        return f'Jitter({self.top})'


class Spike:
    """BASE for every partial read but the first once the tape has run `after`
    seconds, which costs SLOW; `at` is the second it ran at."""

    def __init__(self, after):
        self.after, self.at, self.stream = after, None, None

    def __mul__(self, fs):
        if self.at is not None or self.stream.pos < self.after * fs:
            return BASE * fs
        self.at = self.stream.pos / fs
        return SLOW * fs


def replay(name, cost, **options):
    if isinstance(cost, Jitter):
        cost = cost.fresh()
    capture = OPERATOR_DATA / 'captures' / flights.CAPTURES[name]
    gaps = json.loads(require_input(capture / 'recording.json').read_text())['lanes']['rx']['gaps']
    lost, journal = 0, []
    for start, end in gaps:
        journal.append((start - lost, end - start, .0028))
        lost += end - start

    def delivered(capture, lane='stream.json'):
        audio = tape(capture, lane)
        keep = np.ones(len(audio), bool)
        for start, end in gaps:
            keep[start:end] = False
        return audio[keep][:round(FLIGHTS[name] * FS)]

    class Flown(flights.Stream):
        def __init__(self, audio):
            super().__init__(audio)
            self.journal = journal
            if hasattr(cost, 'stream'):
                cost.stream = self

        @property
        def air_at(self):
            return [step[:2] for step in self.journal if step[0] <= self.pos + FS // 4]

        @property
        def air_lost(self):
            return sum(step for _, step in self.air_at)

    budget = BreakinHold.decode_budget.fget
    durations = {}
    register = P4Receiver.register

    def registered(receiver, obs):
        result = register(receiver, obs)
        heard = result.observation
        key = (heard.kind, heard.stream_sample)
        durations[key] = max(durations.get(key, 0), heard.duration_s, heard.extent_s or 0)
        return result

    flying = {n: v for n, v in preset().items() if n in LINK_1125}
    with patch.object(flights, 'tape', delivered), \
            patch.object(flights, 'own_transmissions', keyed_spans), \
            patch.object(flights, 'Stream', Flown), \
            patch.object(P4Receiver, 'register', registered), \
            patch.object(BreakinHold, 'decode_budget',
                         property(lambda hold: max(budget(hold), 1e-4))):
        probe = flights.replay(name, read_partial=cost,
                               read_window=BASE if isinstance(cost, Spike) else cost,
                               **flying, **options)
    probe.peer_intervals = sorted({
        (h['onset_sample'], h['onset_sample'] + round(
            durations[h['kind'], h['onset_sample']] * FS)) for h in probe.heard})
    probe.flight_emissions = json.loads(require_input(capture / 'p4-probe.json').read_text())['emissions']
    return probe


def costs(added):
    return [pytest.param(BASE + ms / 1000, id=f'+{ms}ms') for ms in added] + [
        pytest.param(Jitter(1210, .040), id='jitter')]


def flights_marked():
    return [pytest.param(name, marks=() if name in DEFAULT else pytest.mark.slow, id=name)
            for name in FLIGHTS]


@pytest.mark.parametrize('cost', costs((0, 5, 20, 40, 60, 80)))
@pytest.mark.parametrize('name', flights_marked())
def test_no_owned_slot_is_left_empty(name, cost):
    probe = replay(name, cost)
    assert not unkeyed(probe)
    assert_no_overlap(probe)


def air_key(emission):
    return emission.get('keyed_at', emission['audio_start'])


def divergence(probe):
    if not hasattr(probe, 'flight_emissions'):
        return None
    for index, emission in enumerate(probe.emissions):
        flight = probe.flight_emissions[index] if index < len(probe.flight_emissions) else None
        if flight is None or (any(emission.get(k) != flight.get(k)
                                  for k in ('kind', 'word', 'status'))
                              or abs(air_key(emission) - air_key(flight)) > round(.005 * FS)):
            return index, emission, flight
    return None


def divergence_message(probe):
    point = divergence(probe)
    if point is None:
        return 'no divergence from flight'
    index, emission, flight = point

    def describe(e):
        if e is None:
            return 'no key'
        return f"{air_key(e) / FS:.6f}s {e.get('kind')}/{e.get('word')}/{e.get('status')}"

    return f'first divergence at key {index}: replay {describe(emission)}, flight {describe(flight)}'


def assert_no_overlap(probe):
    assert not overlaps(probe), (overlaps(probe), divergence_message(probe))


def overlaps(probe):
    # K4MSU-80 12-10 09:12Z: row 43 requests the 66.011 offer at
    # 66.936, where the flight held X27. Its taped 67.260 normal answers
    # that X27; our request would draw V27 at +0.925 (row 22). Only the
    # shared key prefix can establish collisions in an open-loop replay.
    point = divergence(probe)
    emissions = probe.emissions if point is None else probe.emissions[:point[0]]
    # K4MSU-80 12-10 09:12Z: dropped capture blocks put the 66.93675
    # air key at stream 66.84633. Peer registrations use the air clock.
    keys = [(air_key(e), e['audio_end'] - e['audio_start']) for e in emissions]
    return [(at, at + length, start, end)
            for at, length in keys for start, end in probe.peer_intervals
            if at < end and start < at + length]


@pytest.mark.parametrize('lost', (0, 4340))
def test_rule1_overlap_reports_the_air_key_across_dropped_capture_blocks(lost):
    probe = SimpleNamespace(
        emissions=[dict(audio_start=3212964-lost, audio_end=3251339-lost,
                        keyed_at=3212964)],
        peer_intervals=[(3228484, 3267124)])
    assert overlaps(probe) == [(3212964, 3251339, 3228484, 3267124)]


def test_overlap_before_the_first_different_key_still_fails():
    first = dict(kind='word', word='X27', status=0, keyed_at=FS,
                 audio_start=FS, audio_end=FS + 12000)
    second = dict(first, keyed_at=2 * FS, audio_start=2 * FS, audio_end=2 * FS + 12000)
    probe = SimpleNamespace(
        emissions=[first, dict(second, word='Y27')],
        flight_emissions=[first.copy(), second],
        peer_intervals=[(FS + 6000, FS + 18000), (2 * FS, 2 * FS + 18000)])
    assert divergence(probe)[0] == 1
    assert overlaps(probe) == [(FS, FS + 12000, FS + 6000, FS + 18000)]
    with pytest.raises(AssertionError, match='first divergence at key 1: replay 2.000000s'):
        assert_no_overlap(probe)


def unkeyed(probe):
    decisions = [e for e in probe.link_events if e['event'] == 'Decision']
    assert decisions
    keyed = {e['at'] for e in probe.link_events if e['event'] == 'Keyed'}
    held = sorted(e['at'] for e in probe.link_events
                  if e['event'] == 'Keyed' and e['state'] == State.ISS_HOLD)
    return sorted(
        [round((a + CYCLE) / FS, 3) for a, b in zip(held, held[1:])
         if b - a > CYCLE * 3 // 2 and not any(a < at < b for at in keyed)] +
        [round(e['scheduled_at'] / FS, 3) for e in decisions[1:] if e['missed_slots']]
        + [round(e['at'] / FS, 3) for e in decisions
           if e['reason'] == 'packet observed; no response selected']
        + [round(e['at'] / FS, 3) for e in probe.link_events
           if e['event'] == 'Refused' and e['kind'] == 'short' and e['at'] not in keyed])


SPAN_S = {Kind.LONG: 3.4, Kind.CHIRP: 3.4, Kind.WORD: .25}


def holes(probe):
    """Slots of ours from the first key to the link's last decision that went
    unkeyed with no peer burst over them and no turn change before the next key.
    A long of ours, or the peer's last packet being a long, puts the slots on
    the 3.75 s raster."""
    keys = sorted((e['at'], e['kind'], e.get('word'))
                  for e in probe.link_events if e['event'] == 'Keyed')
    keys.append((max(e['at'] for e in probe.link_events if e['event'] == 'Decision'), None, None))
    whole = sorted((r for r in probe.heard if not r['provisional']
                    and not r.get('weak') and not r.get('unexpected')
                    and (r.get('crc_ok') or r.get('word')
                         or r['kind'] == Kind.SHORT and r.get('value') is not None)),
                   key=lambda r: r['onset_sample'])
    turns = [e['at'] for e in probe.link_events if e['event'] == 'turn']
    bursts = sorted((r['onset_sample'], r['onset_sample']
                     + round((r.get('extent_s') or SPAN_S.get(r['kind'], .81)) * FS), r['kind'])
                    for r in probe.heard)

    def covered(slot):
        return any(onset - FS // 20 <= slot <= end for onset, end, _ in bursts)

    found = []
    for (a, kind, word), (b, _, _) in zip(keys, keys[1:]):
        if any(a < at < b for at in turns):
            continue
        before = [k for onset, _, k in bursts if onset < a + CYCLE]
        long_raster = kind in (Kind.LONG, Kind.CHIRP) or before and before[-1] in (Kind.LONG, Kind.CHIRP)
        previous = [r for r in whole if r['onset_sample'] < a+CYCLE]
        # Class B, rows 4/35b/36, rule 1: VE3KPG-40 12-12 19:39Z,
        # K4MSU-80 12:52Z and WS8EOC-40 14:23Z key U27 every 3.750 s.
        announcing = (word == 'U27' and previous and previous[-1]['kind'] == Kind.SHORT
                      and previous[-1].get('value', 0) >= 48)
        step = 3 * CYCLE if long_raster or announcing else CYCLE
        found += [round(slot / FS, 3) for slot in range(a + step, b - FS // 10, step)
                  if not covered(slot)]
    return found


@pytest.mark.slow
def test_a_word_confirmed_behind_the_key_takes_the_idle_packet_from_the_next_slot():
    from hfmodem.shrike.p4turn import P4Turn

    decide = P4Turn.decide
    walk = P4Turn._walk_down
    idle = P4Turn._idle

    def recorded_idle(machine, at, **kwargs):
        idle(machine, at, **kwargs)
        # Class B, rows 2/11/23: the old empty-hold
        # copy count has no stock tape. Its conditional prefix isolates
        # the recorded late taking word; FAILDOWN pins the new cap.
        assert not machine._next.payload
        machine._next = replace(machine._next, purpose=None)

    def recorded_ladder(machine, at, heard):
        # WS8EOC 22:22Z keyed eight v13s before idle c0 at 39.435625.
        # Row 3 now walks down earlier; retain that flown prefix for this
        # independent late-word/idle suffix, not a response to the new chirp.
        if machine.last.value == 13 and at < 1892910:
            machine._next = replace(machine.last, stream_sample=at, header='B', repeat=True)
            return True
        if machine.last.value == 13 and at == 1892910:
            machine._handback_exit(at)
            return True
        return walk(machine, at, heard)

    def recorded_hold(machine, now):
        # RB, rows 34/46: the v13 run no longer expires after eight keys.
        # Seed the flight's actual idle c0 at 39.435625 s so the late-word
        # pin still tests the held packet, independently of retry patience.
        if machine.state == State.ISS_LADDER and machine.next_raster(now) == 1892910:
            machine._handback_exit(1892910)
        return decide(machine, now)

    with patch.object(P4Turn, 'decide', recorded_hold), \
            patch.object(P4Turn, '_idle', recorded_idle), \
            patch.object(P4Turn, '_walk_down', recorded_ladder):
        probe = replay('ws8eoc-80-1210-2222', Jitter(1210, .040))
    # Row 46: the V27 run of 26.611 and 27.861 gives us the turn, and row 26
    # keys v13/A in the slot of its second word. The flight keyed one more
    # request there and v13/A a slot later. Row 2 repeats it, header B.
    second = 1337320
    assert [(e['at'], e['word']) for e in probe.link_events
            if e['event'] == 'turn' and e['at'] < 1892910] == [(second, 'V27')]
    prefix = [e for e in probe.link_events if e['event'] == 'Keyed'
              and second <= e['at'] < 1892910]
    assert [(e['at'], e['value'], e['header']) for e in prefix] == [
        (1352910 + i * CYCLE, 13, 'A' if i == 0 else 'B') for i in range(9)]
    assert .317 <= (prefix[0]['at'] - second) / FS <= .331
    held = [(e['at'] / FS, e['status']) for e in probe.link_events
            if e['event'] == 'Keyed' and e['state'] == State.ISS_HOLD]
    counters = [next(status for at, status in held if abs(at - slot) < .003)
                for slot in (50.686, 51.936, 53.186, 70.686, 71.936, 73.186)]
    # Row 23: the empty fill after a taken packet carries the offer bit
    # (K4MSU-80 12-12 12:52Z 67.258 -> 71.008, 0x41).
    assert counters == [0, 0, 0x41, 0x41, 0x41, 0x42]


def course(probe):
    return [e['word'] for e in probe.link_events if e['event'] == 'turn'], probe.reason


def packets_in(probe, slots):
    return {round(h['onset_sample'] / FS, 2) for h in probe.heard
            if h.get('crc_ok') and any(0 < h['onset_sample'] / FS - at < 1.25 for at in slots)}


@pytest.mark.parametrize('through', (.35, .5, .65, .8))
@pytest.mark.parametrize('stretch', ('flight', 'link'))
@pytest.mark.parametrize('name', flights_marked())
def test_one_slow_read_costs_no_slot_but_its_own(name, stretch, through):
    # K4MSU 40 m 12-10 17:28Z with one such read held V27 in every slot after
    # it: the read was never made before a key again, so its cost never left
    # the history, and the V27s read behind the key asked for nothing. In an
    # opening the words read behind each key answered no copy the machine
    # still held, and the repeats ran out.
    # The replay keys what the flight keyed only up to its first different key
    # (K4MSU-80 12-10 09:12Z: 39.435 s of a link that ends at 90.4 s), so the
    # read is slow once in that stretch and once in the whole link.
    base = replay(name, BASE)
    if stretch == 'flight':
        end = air_key(base.emissions[divergence(base)[0]]) / FS
    else:
        end = max(e['at'] for e in base.link_events if e['event'] == 'Decision') / FS
    spike = Spike(through * end)
    probe = replay(name, spike)
    assert spike.at is not None and spike.at < end
    empty = unkeyed(probe)
    assert all(abs(at - spike.at) < .5 for at in empty)
    assert_no_overlap(probe)
    uncovered = packets_in(probe, empty) - packets_in(base, empty)
    if stretch == 'flight' or not uncovered:
        assert course(probe) == course(base)
        return
    # Past the flight, the base's key covers a packet that reads in the slot
    # left empty: 09:12Z's 73.511 behind 73.187. V27 at 74.437 asks again
    # (row 34), chosen before that packet, read behind the key, is known.
    # Reading it restarts the count of silent cycles that ends the base link,
    # so the link lasts to the V27 the tape holds behind that end.
    def keys(link, start, stop):
        return [(round(e['at'] / FS, 2), e['kind'], e.get('word'), e.get('status'))
                for e in link.link_events
                if e['event'] == 'Keyed' and start * FS < e['at'] < stop * FS]

    def turns(link):
        return [(e['at'], e['word']) for e in link.link_events if e['event'] == 'turn']

    def last_decision(link):
        return max(e['at'] for e in link.link_events if e['event'] == 'Decision') / FS

    (onset,), (slot,) = uncovered, empty
    assert keys(probe, 0, slot - .01) == keys(base, 0, slot - .01)
    asked = [slot + 1.25, slot + 2.5]
    answers = keys(probe, onset, asked[-1] + .1)
    assert [(kind, word) for _, kind, word, _ in answers] == [(Kind.WORD, 'V27')] * 2
    assert [at for at, *_ in answers] == pytest.approx(asked, abs=.01)
    # Nothing registers at 76.011, so 76.937 owes no answer; from 78.187 the
    # break-in goes on in the base's own slots, as the base keys it.
    after = keys(probe, asked[-1] + 1.35, end)
    expected = keys(base, asked[-1] + 1.35, end)
    assert [key[1:] for key in after] == [key[1:] for key in expected]
    assert [at for at, *_ in after] == pytest.approx([at for at, *_ in expected], abs=.01)
    assert last_decision(probe) >= end - .01
    before = turns(base)
    later = turns(probe)[len(before):]
    assert turns(probe)[:len(before)] == before
    assert all(at / FS > end and word == 'V27' for at, word in later)
    assert probe.reason == ('session ceiling' if later else base.reason)


def test_rule1_late_reads_before_and_after_short_and_long_keys_leave_no_overlap():
    from hfmodem.tests.shrike.test_p4_flights_1912 import flown

    partial = P4Receiver.read_partial
    reads = set()

    def tracked(receiver, *args, **kwargs):
        if receiver.clock is not None and receiver.clock.expects.value == 'word':
            reads.add((receiver.clock.cycle_s, receiver.behind_key))
        return partial(receiver, *args, **kwargs)

    # VE3KPG-40 12-12 19:08Z left chirp slots empty from 79.442 when words
    # read late; rule 1 / rows 2 and 7 still owe each short or long repeat.
    # RB, rows 34/46: the active U27 peer keeps the chirps going instead
    # of reaching the short close before 100 s. Exercise a late short read
    # in the 54.442 ladder too, retaining all four read states.
    spikes = (Spike(54), Spike(70))
    with patch.object(P4Receiver, 'read_partial', tracked), patch(__name__ + '.SLOW', .140):
        probes = [flown('ve3kpg-40-1212-1908', 100, spike) for spike in spikes]
    assert all(spike.at is not None for spike in spikes)
    assert reads == {(1.25, False), (1.25, True), (3.75, False), (3.75, True)}
    for probe in probes:
        assert not unkeyed(probe)
        assert_no_overlap(probe)


@pytest.mark.parametrize('read_repeat', [False, True])
def test_rule1_row2_a_read_reserve_cannot_truncate_an_unresolved_y27_head(read_repeat):
    # Rule 1 / row 2 repeats only in our slot: a Y27 at +0.935 owns the
    # body through +1.735 (K4MSU-80 12-10 03:43Z, 22.434).
    audio = np.zeros(7 * FS)
    body = p4breakintx.changeover_packet(b'hello', 0)
    for onset, wave in ((.935, p4robusttx.robust_word('X27', word_render='stock')),
                        (3.435, body), (4.685, body)):
        at = round(onset * FS)
        audio[at:at + len(wave)] = wave
    stream = flights.Stream(audio)
    stream.pos = stream.wall = round(.758 * FS)
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit, stream.key_notice = True, round(.045 * FS)
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = flights.Tx(stream)
    for name, value in preset().items():
        setattr(tx.p4_link_options, name, value)
    tx.p4_link_options.p4_link_timeout = 5
    partials = []
    for name, cost in (('read_partial', .240), ('read_window', BASE)):
        read = getattr(tx.sessrx.p4, name)

        def timed(*args, _read=read, _cost=cost, _name=name, **kwargs):
            if _name == 'read_partial':
                partials.append(kwargs['deadline'])
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + round(_cost * FS)
            return result

        setattr(tx.sessrx.p4, name, timed)
    with ExitStack() as stack:
        declared(stack, stream)
        stack.enter_context(patch.object(onair, '_prekey_lead', lambda *args: round(.045 * FS)))
        body_read = P4Receiver._body

        def selected_body(receiver, head, frame, origin, result):
            # Class B / rows 13/34: the old fixture assumed the second
            # c0 was unread. Rule 3 now reads it; explicitly deny that read
            # in the negative arm while retaining the physical Y27/raster.
            # The first c0 is not read in time for its answer slot; without
            # the repeat it is read only as that slot is decided.
            if abs(head.stream_sample-round(3.435*FS)) < 48:
                if read_repeat or stream.pos < round(4.315*FS):
                    return
            elif not read_repeat and abs(head.stream_sample-round(4.685*FS)) < 48:
                return
            return body_read(receiver, head, frame, origin, result)

        stack.enter_context(patch.object(P4Receiver, '_body', selected_body))
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            0, CYCLE, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    probe = tx.p4_probe
    peer = round(4.685 * FS)
    probe.peer_intervals = [(peer, peer + len(body))]
    assert any(h['kind'] == Kind.WORD and abs(h['onset_sample'] - round(3.435 * FS)) < 48
               and h['received_at_sample'] > round(3.750 * FS) for h in probe.heard)
    assert not unkeyed(probe)
    assert not overlaps(probe)
    assert not any(peer < end < peer + round(.180 * FS) for end in partials)
    answer, = [e for e in probe.link_events if e['event'] == 'Keyed' and e['at'] > peer]
    # Rows 13/34 and DEFERFIX: the first, late c0 leaves V27; only
    # a verified current copy can take it in the next slot (k0003 1456.911).
    first, = [e for e in probe.link_events if e['event'] == 'Keyed'
              and abs(e['at'] - round(4.360 * FS)) <= 48]
    assert (first['kind'], first['word']) == (Kind.WORD, 'V27')
    assert (answer['kind'], answer['word']) == (Kind.WORD, 'X27' if read_repeat else 'V27')
    assert abs(answer['at'] - peer - round(.925 * FS)) <= 48
    if read_repeat:
        assert answer['ack_identity'] is not None and answer['current_slot_accepted']
        assert any(h['kind'] == Kind.BODY and h.get('crc_ok')
                   and abs(h['onset_sample']-peer) < 48 for h in probe.heard)
    else:
        assert answer['ack_identity'] is None and not answer['current_slot_accepted']
        assert not any(h['kind'] == Kind.BODY and h.get('crc_ok')
                       and abs(h['onset_sample']-peer) < 48 for h in probe.heard)
        assert any(e['event'] == 'deferred-answer-cancelled' for e in probe.link_events)
