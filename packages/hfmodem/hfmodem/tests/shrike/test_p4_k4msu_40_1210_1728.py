# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""K4MSU 40 m 12-10 17:28Z: the grant to our request was never taken.

The gateway sent its greeting (c0 body, c1, c2 and c3 0x83 normals, all acked)
and then keyed only V27, 35 times to 80.36, each 0.925 s after our key. We
asked for the turn with the empty 0x40 body at 46.935 and its V27 came at
47.860, the grant: on the two-station tapes the requester keys v13 0.325 s
after that V27 (k0003 1461.861 to 1462.187, 1474.634 to 1474.961, 1537.961 to
1538.288; S2 112.733 to 113.060). Live, the capture for that read came late,
the slot at 48.185 was decided without it and a second request was refused
there, V27 held the slot, and the slot at 49.435 went empty.

The replay hands the modem the tape under the flight's own read timing: the
three partial reads that cost 43 to 57 ms, and each capture the flight's
decisions found too late to read before the key.

The V27s at 40.360, 41.610 and 42.860 were read behind our next key and
counted for nothing, so the request waited for 46.935. A V27 read behind the
key now stands in the run it belongs to: the replay asks at 41.935, one slot
after the second copy of the run, and the V27 at 42.860 is its grant."""

import json
from bisect import bisect_right
from contextlib import ExitStack
from functools import cache
from unittest.mock import patch

import pytest

from hfmodem.shrike import p4turn
from hfmodem.shrike.p4receiver import Kind
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_ws8eoc_1209 import keyed_spans

FS = 48000
CYCLE = round(1.25 * FS)
NAME = 'k4msu-40-1210-1728'
CAPTURE = OPERATOR_DATA / 'captures' / flights.CAPTURES[NAME]
# Rule 3 / rows 1–2, KB5LZK 05:33Z: K4MSU's taken body copies keep
# their word, moving the first control answer and standing run two slots
# earlier. Rows 26/46 then use the recorded 40.360 V27 as the grant.
REQUEST, GRANT, LAST_V27 = 39.435, 40.360, 80.36
READ, LAG, SLOW = .009, .020, .087


@cache
def flown_reads():
    """Each word cycle's onset with the flight's partial read cost, None where
    the flight decided before reading."""
    events = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())['link_events']
    rows = [(e['at'], e['work_ms'].get('read_partial')) for e in events
            if e['event'] == 'Decision' and e['at'] > 37 * FS]
    return [at for at, _ in rows], [None if ms is None else ms / 1000 for _, ms in rows]


def flown(at):
    onsets, costs = flown_reads()
    row = bisect_right(onsets, at - round(.15 * FS)) - 1
    return (onsets[row], costs[row]) if row >= 0 else (None, READ)


class Partial:
    """The flight's cost for the partial read of the cycle the stream is in,
    and `SLOW` once for the first read at or after `slow_at` seconds."""

    stream = None

    def __init__(self, slow_at=None):
        self.slow_at, self.slow_read = slow_at, None

    def __mul__(self, fs):
        if self.slow_read is None and self.slow_at is not None and self.stream.pos >= self.slow_at * fs:
            self.slow_read = self.stream.pos / fs
            return SLOW * fs
        cost = flown(self.stream.pos)[1]
        return (max(cost, READ) if cost is not None else READ) * fs


class Flown(flights.Stream):
    """A capture for a cycle's first read arrives late where the flight's did."""

    def __init__(self, audio):
        super().__init__(audio)
        Partial.stream = self

    def take_until(self, end):
        part = super().take_until(end)
        onset, cost = flown(end)
        if onset is not None and (cost is None or cost > .040):
            if end - onset < round((.24 if cost is None else .85) * FS):
                self.wall = max(self.wall, self.pos + round(LAG * FS))
        return part


def replay(partial=None, **patches):
    flying = {name: value for name, value in preset().items() if name in LINK_1125}
    with ExitStack() as stack:
        stack.enter_context(patch.object(flights, 'own_transmissions', keyed_spans))
        stack.enter_context(patch.object(flights, 'Stream', Flown))
        for name, method in patches.items():
            stack.enter_context(patch.object(p4turn.P4Turn, name, method))
        return flights.replay(NAME, read_partial=partial or Partial(), read_window=.011, **flying)


@pytest.fixture(scope='module')
def probe():
    return replay()


def keys(probe, after=0., before=1e9):
    return [e for e in probe.link_events
            if e['event'] == 'Keyed' and after * FS <= e['at'] < before * FS]


def test_the_request_goes_out_a_slot_after_the_second_v27_of_the_run(probe):
    request = next(e for e in keys(probe) if e['kind'] == Kind.BODY)
    assert (request['status'], request['purpose']) == (0x40, 'gateway-irs')
    assert request['at'] / FS == pytest.approx(REQUEST, abs=.002)


def test_the_v27_after_the_request_draws_v13(probe):
    turn = [e for e in probe.link_events if e['event'] == 'turn']
    assert [e['word'] for e in turn] == ['V27']
    first = next(e for e in keys(probe, REQUEST + .1) if e['kind'] == Kind.SHORT)
    assert first['value'] == 13
    slots = (first['at'] / FS - REQUEST) / 1.25
    assert slots == pytest.approx(round(slots), abs=.004) and round(slots) in (1, 2)
    between = keys(probe, REQUEST + .1, first['at'] / FS)
    assert [(e['kind'], e['status']) for e in between] == [(Kind.BODY, 0x40)] * (round(slots) - 1)


def empty_slots(probe):
    sent = keys(probe, 25, LAST_V27 + 3.75)
    # Rows 3/46, mon 4000.717-4008.223: the unchanged V27 walks an
    # empty ladder into chirps; rule 1 then owes keys every 3.750 s.
    def cycle(key):
        return 3 * CYCLE if key['kind'] in (Kind.CHIRP, Kind.LONG) else CYCLE
    assert sent[-1]['at'] + cycle(sent[-1]) > round(LAST_V27 * FS)
    return [(round(a['at'] / FS, 3), round(b['at'] / FS, 3)) for a, b in zip(sent, sent[1:])
            if abs(b['at'] - a['at'] - cycle(a)) > round(.006 * FS)]


def test_every_owned_slot_is_keyed_while_the_gateway_is_on_the_air(probe):
    assert not empty_slots(probe)


def test_v13_drawing_v27_is_keyed_again_on_header_b_and_announces_nothing(probe):
    # Rows 2/3, mon 4000.717-4008.223: unchanged V27 takes no rung;
    # both headers of v13, v49 and v53 precede the empty chirp run.
    after = keys(probe, GRANT)
    shorts = [e for e in after if e['kind'] == Kind.SHORT]
    assert [(e['value'], e['header']) for e in shorts[:2]] == [(13, 'A'), (13, 'B')]
    assert shorts[1]['at'] - shorts[0]['at'] == pytest.approx(CYCLE, abs=.004 * FS)
    assert [(e['value'], e['header']) for e in shorts] == [
        (13, 'A'), (13, 'B'), (49, 'A'), (49, 'B'), (53, 'A'), (53, 'B')]
    chirps = [e for e in after if e['kind'] == Kind.CHIRP]
    assert chirps and all(e['status'] == 0x41 for e in chirps)
    assert all(b['at'] - a['at'] == 3 * CYCLE for a, b in zip(chirps, chirps[1:]))
    # Class B / rows 18/26 (k0003 1488.061), coordinator audit 4:
    # the old no-LONG assertion excluded the required capped empty NORMAL
    # descent. Every cut remains empty, at the same counter and on its raster.
    packets = [e for e in after if e['kind'] != Kind.SHORT]
    forms = [(Kind.NORMAL, None)] * 3 + [
        (Kind.LONG, level) for level in (4, 3, 2) for _ in range(3)] + [(Kind.CHIRP, None)] * 30
    assert [(e['kind'], e.get('level')) for e in packets] == forms[:len(packets)]
    assert len(packets) > 12
    assert all((e['status'], e.get('payload'), e['purpose']) == (0x41, '', 'fill')
               for e in packets)


@pytest.mark.parametrize('slow_at', (37.3, 38.5, 39.8, 41., 43.5, 45.2))
def test_one_slow_read_costs_its_own_slot_and_no_other(slow_at):
    # The read is 87 ms where its history promised 57 at most. Eight reads
    # later it has left the history, and meanwhile each read put off behind
    # the key decides the slot after it. The slot the slow read itself ran
    # into has passed its key notice before the read returns.
    slow = Partial(slow_at)
    probe = replay(slow)
    assert [e['word'] for e in probe.link_events if e['event'] == 'turn'] == ['V27']
    request = next(e for e in keys(probe) if e['kind'] == Kind.BODY)
    asked = request['at'] / FS
    assert request['status'] == 0x40
    if slow_at in (37.3, 38.5):
        # Rows 34/46: missing an initial V27 leaves later consecutive words
        # and requests at 41.935 / 43.185. Their publication cadence has no
        # stock late-decoder tape and does not share the timely run's phase.
        assert request['at'] == (2012898 if slow_at == 37.3 else 2072898)
    else:
        assert REQUEST - .002 < asked < REQUEST + 1.252
    shorts = [e for e in keys(probe, asked) if e['kind'] == Kind.SHORT]
    assert shorts[0]['value'] == 13 and shorts[0]['at'] / FS < asked + 3 * 1.25 + .01
    assert all(0 < before + 1.25 - slow.slow_read < .4 and after - before < 2.51
               for before, after in empty_slots(probe))


can_key = p4turn.P4Turn.can_key


def retired_copy(machine, proposal):
    """Admission as flown: the request's copy is retired at its key."""
    # Row 26 now takes 42.860's grant without the former retry. Inject
    # the flown retirement fault at the replay's 41.935 request, including its purpose.
    if (proposal.kind, proposal.state) == (Kind.BODY, p4turn.State.IRS_BREAKIN):
        machine._recover_peer_turn(machine.breakin_due(proposal.stream_sample - machine.lead))
        return False
    return can_key(machine, proposal)


def standing(machine, proposal):
    machine._slot_hold = proposal


@pytest.mark.parametrize('patches', (dict(can_key=retired_copy),
                                     dict(can_key=retired_copy, slot_held=standing)),
                         ids=('hold-consumes-the-proposal', 'stale-proposal-served'))
def test_a_refused_request_leaves_no_slot_empty(patches):
    # Live, V27 held 48.185 for the refused copy; the word recovery had left
    # for that slot was served again for 49.435 and refused, and nothing keyed.
    probe = replay(**patches)
    assert [e for e in probe.link_events if e['event'] == 'Refused']
    assert not empty_slots(probe)


def test_no_burst_is_refused(probe):
    assert not [(round(e['at'] / FS, 3), e['kind'], e['reason'])
                for e in probe.link_events if e['event'] == 'Refused']


def test_the_link_stays_up_until_the_gateway_falls_silent(probe):
    closing = [e for e in keys(probe) if (e.get('status') or 0) & 0x20
               or e.get('purpose') in ('close-request', 'close-grant')]
    assert not closing
    # Row 3's chirps use the long raster; sixteen silent cycles exceed
    # this 17:28Z capture's suffix, so its bounded replay reaches the ceiling.
    assert probe.reason == 'session ceiling'
