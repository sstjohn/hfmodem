# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-19 15:39Z: every first normal-short copy was answered a cycle late.

Each A copy reached its SL5 decode with 4.7-10.2 ms left before the key, and
the decode declined on the cold 12 ms allowance: no decode had ever run in
time to measure one. The refine behind each key read the same copy, CRC-valid,
in 1.8-2.0 ms.
"""
import subprocess

import numpy as np
import pytest

from hfmodem.shrike import onair
from hfmodem.shrike.p4hold import BreakinHold, Copy
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests import evidence

FS = 48000
CAPTURE = 'onair-20261219T153900311033Z-5401ec18-4267-4657-b44c-fd8c596d54e8'
# Each A copy: onset, measured CFO, counter, the decode allowance the flight
# logged, and the SL5 pass its refine measured behind the key.
A_COPIES = [
    (1368725, .113, 1, -.12, 2.02), (1488718, .113, 2, 8.04, 1.81),
    (1608718, .013, 3, 9.62, 1.92), (1728712, .013, 0, 4.75, 1.86),
    (1848709, .013, 1, 8.70, 1.78), (1968729, .113, 2, 5.86, 1.83),
    (2088759, .113, 3, 10.19, 1.80), (2208719, .213, 0, 7.27, 1.83),
    (2328706, .013, 1, 7.91, 1.87)]


def clip(start, stop, capture=CAPTURE):
    flac = evidence.require_one_input(evidence.OPERATOR_DATA / 'captures' / capture,
                                      'stream-*.flac')
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(start / FS), '-i', str(flac),
         '-t', str((stop - start) / FS), '-f', 'f32le', '-acodec', 'pcm_f32le', '-'],
        capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, dtype='<f4')
    assert audio.size == stop - start
    return audio


def first_copy_read(onset, cfo, counter, allowance_ms, behind_ms, capture=CAPTURE, deadline=None,
                    behind_full_ms=()):
    """The read at the packet's data end, its decode `allowance_ms` from the
    key, after refines that measured the SL5 pass at `behind_ms`."""
    start, end = onset - round(1.25 * FS), onset + round(.81 * FS)
    rx = P4Receiver(FS, admitted=True, breakin=True, cfo_hz=cfo)
    rx.enable_hold()
    rx.chirp = rx.expected = True
    rx._had_irs_emission = True
    rx.clock = Clock(Expect.PACKET, onset, .330, 1.25, cfo)
    rx.peer_onset = onset - round(1.25 * FS)
    rx.acked_counter = (counter - 1) % 4
    rx.hold.now = lambda: 0.
    rx.hold.behind_quick_decode_times = [] if behind_ms is None else [behind_ms / 1000]
    rx.hold.behind_decode_times = [ms / 1000 for ms in behind_full_ms]
    rx.normal_deadline = deadline or (lambda at: allowance_ms / 1000)
    records = rx.read_partial(clip(start, end, capture), start, deadline=end)
    normal, = [r.observation for r in records if r.observation.kind == 'normal']
    return normal, rx


@pytest.mark.parametrize('copy', range(len(A_COPIES)))
def test_a_first_copy_decodes_on_the_pass_its_refines_measured(copy):
    onset, cfo, counter, allowance, _ = A_COPIES[copy]
    behind = A_COPIES[copy - 1][4] if copy else None
    normal, rx = first_copy_read(onset, cfo, counter, allowance, behind)
    events = rx.hold.events
    if copy == 0:
        # No refine before it, and no allowance left: it still waits.
        assert normal.frame is None
        assert [e['reason'] for e in events if e['event'] == 'normal-decode'][:2] == ['budget'] * 2
        return
    assert normal.frame is not None and normal.frame.status.counter == counter
    run, = [e for e in events if e['event'] == 'normal-decode']
    assert run['iterations'] == 1 and run['reason'] == 'accepted'
    assert run['budget_ms'] == pytest.approx(behind)


def test_the_cold_allowance_declined_them():
    onset, cfo, counter, allowance, _ = A_COPIES[1]
    normal, rx = first_copy_read(onset, cfo, counter, allowance, None)
    assert normal.frame is None
    assert {(e['iterations'], e['budget_ms']) for e in rx.hold.events
            if e['event'] == 'normal-decode' and e['stage'] == 'sum'} == {(1, 12.), (8, 55.)}


def held(llr=np.ones(1056)):
    hold = BreakinHold(FS)
    hold._select('normal')
    hold.members = [Copy(0, 0, 0., 1., llr)]
    hold._decode_normal = lambda scores, *, iterations: None
    hold._normal_crc_valid = False
    return hold


def test_a_refine_bounds_the_budget_until_an_in_time_decode_measures_it():
    hold = held()
    ticks = iter(np.arange(0, 10, .004))
    hold.now = lambda: next(ticks)
    hold.refine(deadline=1.)
    assert hold.quick_decode_times == hold.decode_times == []
    assert hold.quick_decode_budget == pytest.approx(.004)
    assert hold.decode_budget == pytest.approx(.004)
    hold._normal_results.clear()
    ticks = iter(np.arange(0, 10, .001))
    hold._normal_decode(1.)
    assert hold.quick_decode_budget == pytest.approx(.001)


# First copies behind a break-in body, so the robust and chirp probes wait
# behind the normal: the flown allowance against the decode's deadline, the
# one- and eight-iteration SL5 passes the link's refines had measured, and the
# passes that copy then takes in its first read. Neither decodes in one pass;
# 190.305 has the eight-pass in hand, 161.467 does not.
AFTER_BODY = {
    'VE3KPG 16:45Z 161.467': ('onair-20261219T164507046991Z-b2855f3e-b792-45f1-8115-911357884684',
                              7750412, 1.863, 1, -5.5, 1.94, (6.48, 5.29), ['CRC', 'budget']),
    'K4MSU 03:51Z 190.305': ('onair-20261220T035150485972Z-7f9ba759-1436-4053-893a-25a24f6312f4',
                             9134635, .141, 1, .1, 1.77, (6.30, 5.75, 6.24), ['CRC', 'accepted'])}
# The Air FTDX10 line: the key's slack past the probes' deadline.
KEY_SLACK = 3792 - 2916 - 480


@pytest.mark.parametrize('flight', AFTER_BODY)
@pytest.mark.parametrize('probes_ms, before_probes', [(None, False), (2., False), (33., True)])
def test_a_first_copy_behind_a_body_takes_the_slack_its_probes_cannot_use(flight, probes_ms,
                                                                          before_probes):
    """On the Air the probes cost 18-36 ms: they could not finish before the
    key, so their reserve kept nothing but the 2 ms pass from its copy.
    Unmeasured, or able to finish, they keep it."""
    capture, onset, cfo, counter, allowance, behind, full, passes = AFTER_BODY[flight]

    def deadline(at):
        rx.probe_costs = [] if probes_ms is None else [probes_ms / 1000]
        now = at
        return (onair._p4_normal_end(rx, at, round(allowance * 48), KEY_SLACK, now) - now) / FS

    rx = None
    real = P4Receiver.__init__

    def keep(self, *a, **kw):
        nonlocal rx
        real(self, *a, **kw)
        rx = self
    with pytest.MonkeyPatch.context() as m:
        m.setattr(P4Receiver, '__init__', keep)
        # The frozen clock lets the read after the probes decode either way;
        # the first decode is the one that answers this copy's own key.
        normal, rx = first_copy_read(onset, cfo, counter, allowance, behind, capture, deadline,
                                     full)
    taken = [e['reason'] for e in rx.hold.events if e['event'] == 'normal-decode'][:2]
    assert taken == (passes if before_probes else ['budget', 'budget'])
    assert normal.frame.status.counter == counter
