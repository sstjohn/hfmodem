# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Normal-long receive on the recorded VE3KPG 3.75 s raster."""
import hashlib
import json
from contextlib import redirect_stdout
from os import devnull

import numpy as np
import pytest

from hfmodem.shrike import (p4frame, p4longdecode as engine,
                            p4longnative, p4rx, p4short, p4turn, session)
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.float_reference import fingerprint, assert_references
from hfmodem.tests import native as native_helpers
from hfmodem.tests.evidence import CAPTURES, require_input
from hfmodem.tests.shrike.p4_chirp_deadline_support import FS, prerender, protocol_heard, replay
from hfmodem.tests.shrike.test_p4_long_decode_1111 import encoded
from pathlib import Path
from hfmodem.tests.shrike.p4_nak_qam_support import (
    neutral_keys, waveform_keys, without_neutral_requests,
)


def unhurried():
    """A refine deadline these decode checks cannot reach on a loaded host.

    They assert what the engine decodes, not that the Python fallback finishes
    inside the live 250 ms slice; the slice itself is pinned with a fake clock below.
    """
    return engine.time.monotonic() + 60


FIRST = 2148660
SECOND = 2328660
PREFIX = b'(FN04VE)\r[WL2K-5.0-'


def recorded(arm, stop, **kwargs):
    with open(devnull, 'w') as sink, redirect_stdout(sink):
        return replay(arm, stop=stop, **kwargs)


def assert_long_exchange(result):
    heard = result['heard']
    c1 = [row for row in heard if row['kind'] == Kind.NORMAL
          and abs(row['onset_sample']-2088660) <= 1680 and not row['provisional']]
    assert c1 and c1[-1].get('status') == 1
    for at in (FIRST, SECOND):
        copies = [row for row in heard if row['kind'] == Kind.LONG
                  and abs(row['onset_sample']-at) <= 1680 and not row['provisional']]
        assert copies, f'no framed long near {at}'
        row = copies[-1]
        assert row.get('status') == 2
        assert bytes.fromhex(row['data']).startswith(PREFIX)
        assert abs(row['cfo_hz']+7.1) <= .5
    keyed = [row['at'] for row in result['events'] if row['event'] == 'Keyed'
             and row.get('kind') == Kind.WORD and row.get('word') == 'X27'
             and row.get('state') == 'IRS_ANSWER'
             and row['at'] >= FIRST]
    assert any(abs(at-expected) <= 1680 for at in keyed
               for expected in (2311860, 2491860)), keyed
    assert not [e for e in result['events'] if e['event'] == 'Refused']
    assert not [e for e in result['events'] if e['event'] == 'Decision'
                and e['at'] >= round(45.5*FS)
                and 'no live packet' in e.get('reason', '')]
    assert all(count <= 1 for at, count in result['cycles'] if at >= round(45.574*FS))
    return keyed[0]


def test_1049_long_replay_acknowledges_the_first_or_next_copy():
    keyed = assert_long_exchange(recorded('onair-1002-1049', 52*FS,
                                          work_costs={
                                              'read_partial': lambda at, _: .015 if at >= FIRST else .003,
                                              'read_window': lambda at, args: (
                                                  .045 if at >= FIRST and args[1]+len(args[0]) >= at+3*FS
                                                  else .008 if at >= FIRST else .004),
                                          }))
    assert abs(keyed-2311860) <= 1680 or abs(keyed-2491860) <= 1680


def test_1049_pin_fails_without_the_lattice_candidate(monkeypatch):
    original = P4Receiver._long

    def despread_only(self, audio, origin, **kwargs):
        if kwargs.get('placed'):
            return None, 0.
        return original(self, audio, origin, **kwargs)

    with monkeypatch.context() as mutation:
        mutation.setattr(P4Receiver, '_long', despread_only)
        result = recorded('onair-1002-1049', 52*FS)
        with pytest.raises(AssertionError, match='no framed long'):
            assert_long_exchange(result)
        assert not [row for row in result['heard'] if row['kind'] == Kind.LONG
                    and row['onset_sample'] >= FIRST]
        assert any(count >= 2 for at, count in result['cycles'] if at >= round(45.574*FS))


def preparation(result, at):
    return [(e['event'], e['result'], e['reason']) for e in result['events']
            if e['event'] in ('normal prepare', 'sf8 prepare') and abs(e['at']-at) <= 1680]


def test_1049_normal_long_prepares_past_our_answer_tail():
    # Our V27 ends 86 ms before FIRST, inside SF8's 100 ms pre-roll: that is
    # our own word, not a capture gap. Unprepared, the finish runs the whole
    # frontend in the 48 ms left after the complete read.
    rows = preparation(recorded('onair-1002-1049', 52*FS), FIRST)
    assert [r for r in rows if r[0] == 'normal prepare'] == [
        ('normal prepare', 'prepared', 'filter-windows'),
        ('normal prepare', 'finished', 'filter-windows')]
    assert ('sf8 prepare', 'retryable', 'capture-gap') not in rows


@pytest.mark.wall_clock  # measured performance runs serially at nice 0
def test_1049_sample_clock_receive_cost():
    native_helpers.p4long()
    result = recorded('onair-1002-1049', 52*FS, measured_work=True)
    decisions = [e for e in result['events'] if e['event'] == 'Decision'
                 and e['at'] >= round(45.5*FS)]
    assert decisions
    for row in decisions:
        work = row['work_ms']
        assert work.get('read_window', 0)+work.get('read_partial', 0) <= 100
        assert (row['decision_at']-row['now_sample'])*1000/FS >= -40
    for at in (FIRST, SECOND):
        # Design 148/150/246: quick success is now a completed common-engine
        # tier (systematic, C1 or turbo-1), rather than an SL5 wrapper call.
        quick = [e for e in result['events'] if e['event'] == 'long-engine'
                 and abs(e['at']-at) <= 1680
                 and not e['relaxed'] and e['crc_valid'] and e['timely']]
        assert quick and quick[0]['elapsed_ms'] <= 40
        expected = ('unique', 1, 0, 1) if at == FIRST else ('repeat', None, None, 0)
        assert (quick[0]['state'], quick[0]['tier'], quick[0]['iteration'],
                quick[0]['members']) == expected
        assert quick[0]['copies'] == 1 and quick[0]['polarity'] == 1
        frames = [row for row in result['heard'] if row['kind'] == Kind.LONG
                  and abs(row['onset_sample']-at) <= 1680 and not row['provisional']]
        assert frames and all(row['status'] == 2 and bytes.fromhex(row['data']).startswith(PREFIX)
                              for row in frames)


def receiver(at=FIRST):
    rx = P4Receiver(FS, admitted=True, cfo_hz=-6.94, breakin=True)
    rx.enable_hold()
    rx.clock = Clock(Expect.PACKET, at, .330, 1.25, -6.94)
    return rx


def audio():
    return session.load_wav(str(require_input(CAPTURES/'onair-1002-1049'/'stream.flac')), FS)


def test_recorded_long_quick_decode_and_held_repeat():
    tape = audio()
    rx = receiver()
    start = FIRST-round(.050*FS)
    partial, _ = rx._long(tape[start:FIRST+round(.810*FS)], start,
                          placed=True, partial=True)
    assert partial is not None and partial.provisional
    assert rx.clock.cycle_s == 3.75 and rx.clock.misses == 0
    full, _ = rx._long(tape[start:FIRST+round(3.355*FS)], start, placed=True)
    assert full is not None and full.frame is not None and full.frame.status.byte == 2
    assert full.frame.data.startswith(PREFIX)
    assert any(e['event'] == 'long-engine' and e['tier'] == 1
               and e['iteration'] == 0 and e['copies'] == 1 and e['polarity'] == 1
               and e['crc_valid'] and e['timely'] for e in rx.live_events)
    assert any(e['event'] == 'long-header' for e in rx.live_events)
    rx.clock.next_due = SECOND
    start = SECOND-round(.050*FS)
    repeat, _ = rx._long(tape[start:SECOND+round(.810*FS)], start,
                         placed=True, partial=True)
    # Design 172: prefix agreement ranks a remembered packet; only its own
    # complete body can authorize the repeated copy's answer.
    assert repeat is not None and repeat.provisional and repeat.frame is None
    repeat, _ = rx._long(tape[start:SECOND+round(3.355*FS)], start, placed=True)
    assert repeat is not None and not repeat.provisional and repeat.frame == full.frame
    assert abs(repeat.stream_sample-SECOND) <= 1680
    assert any(e['event'] == 'long-engine' and e['state'] == 'repeat'
               and e['agreement'] >= .70
               and abs(e['at']-SECOND) <= 1680 and e['timely'] for e in rx.live_events)


def test_pending_long_stops_silence_and_late_frame_reanchors_clock():
    rx = receiver()
    pending = Observation(Kind.LONG, FS, 0, FIRST, FIRST, .810, -7.1, .7,
                          provisional=True, placed=True)
    rx.register(pending)
    rx.silent_cycles = 2
    assert rx.finish_cycle(FIRST) == 3
    frame = p4frame.decode_field(p4frame.encode_field(
        b'x'*203, p4frame.Status.from_byte(2)), data_bytes=203)
    rx.clock.next_due = FIRST+round(2*1.25*FS)
    confirmed = Observation(Kind.LONG, FS, 0, FIRST, FIRST, 3.282, -7.1, .7,
                            frame=frame, placed=True)
    rx._emit(confirmed, [])
    assert rx.clock.cycle_s == 3.75
    assert rx.clock.next_due == FIRST+round(3.75*FS)


def test_expired_crc_miss_retains_placed_long_carrier_liveness():
    rx = receiver()
    rx.peer_onset = FIRST-round(1.25*FS)
    rx.clock.cycle_s = 3.75
    for cycle in range(5):
        at = FIRST+cycle*round(3.75*FS)
        if cycle:
            rx.new_cycle(at)
        pending = Observation(Kind.LONG, FS, 0, at, at, .810, -7.1, .75,
                              provisional=True, placed=True)
        rx.register(pending)
        rx.observations.remove(pending)
        rx._live(RegisteredObservation(pending, Registered.EXPIRED, pending))
        assert rx.finish_cycle(at) == cycle+1
    assert len(rx.live_onsets) == 5


def test_long_crc_misses_keep_carrier_live(monkeypatch):
    tape = audio()
    # As recorded both later longs read. A dropout in the body leaves them placed.
    for at in (SECOND, SECOND+round(3.75*FS)):
        tape[at+round(1.5*FS):at+round(2.5*FS)] = 0
    rx = receiver()
    rx.peer_onset = FIRST-round(1.25*FS)  # last short before the long raster
    first_start = FIRST-round(.050*FS)
    # Complete the real systematic/CRC tier, rather than expire the grant
    # before any decoder work. The recording requires error correction.
    initialize = engine.LongSearch.__init__
    def systematic(self, members, **kwargs):
        initialize(self, members, **dict(kwargs, iterations=0))
    monkeypatch.setattr(engine.LongSearch, '__init__', systematic)
    first, _ = rx._long(tape[first_start:FIRST+round(.810*FS)], first_start,
                        placed=True, partial=True)
    assert first is not None and first.provisional and not first.placed
    first, _ = rx._long(tape[first_start:FIRST+round(3.355*FS)], first_start,
                        placed=True)
    assert first is not None and first.provisional and first.placed and first.frame is None
    rx.register(first)
    assert rx.clock.cycle_s == 3.75
    assert rx.finish_cycle(FIRST) == 1

    for missed_cycles, at in enumerate((SECOND, SECOND+round(3.75*FS)), 2):
        rx.new_cycle(at)
        start = at-round(.050*FS)
        pending, _ = rx._long(tape[start:at+round(.810*FS)], start,
                              placed=True, partial=True)
        assert pending is not None and pending.provisional and not pending.placed
        rx.register(pending)
        missed, _ = rx._long(tape[start:at+round(3.355*FS)], start, placed=True)
        assert missed is not None and missed.frame is None
        job = next(entry for key, entry in rx._long_jobs.items()
                   if key[0] == at and key[2] == 'normal')
        result = job['result']
        assert result.state == 'unread' and result.complete and result.completed_tier == 0
        assert result.component_calls == 0
        assert len(result.provenance) == len(job['search'].members)
        assert all(not row.crc_valid for row in result.provenance)
        assert any(e['event'] == 'long-engine' and abs(e['at']-at) <= 1680
                   and not e['crc_valid'] for e in rx.live_events)
        rx.register(missed)
        assert missed.placed and any(abs(at-s) <= 1680 for s in rx.live_onsets)
        rx.observations.remove(missed)
        rx._live(RegisteredObservation(missed, Registered.EXPIRED, missed))
        assert rx.finish_cycle(at) == missed_cycles
    assert rx.peer_onset == FIRST-round(1.25*FS)


def test_new_long_frame_can_contradict_an_early_repeat():
    rx = receiver()
    first = p4frame.decode_field(p4frame.encode_field(
        b'x'*203, p4frame.Status.from_byte(2)), data_bytes=203)
    changed = p4frame.decode_field(p4frame.encode_field(
        b'y'*203, p4frame.Status.from_byte(2)), data_bytes=203)
    early = Observation(Kind.LONG, FS, 0, FIRST, FIRST, 3.282, -7.1, .7,
                        frame=first, placed=True)
    late = Observation(Kind.LONG, FS, 0, FIRST, FIRST, 3.282, -7.1, .7,
                       frame=changed, placed=True)
    rx.register(early)
    result = rx.register(late)
    assert result.outcome == Registered.CONTRADICTED
    assert rx.observations[-1].frame == changed
    assert any(e['event'] == 'long-repeat-contradicted' for e in rx.live_events)


def test_failed_quick_decode_gets_eight_iteration_refine(monkeypatch):
    native_helpers.p4long()
    tape = audio()
    rx = receiver()
    start = FIRST-round(.050*FS)
    clean = tape[start:FIRST+round(3.355*FS)]
    noisy = clean+np.random.default_rng(14).normal(0, .75, len(clean))
    initialize = engine.LongSearch.__init__

    def quick(self, members, **kwargs):
        initialize(self, members, **dict(kwargs, component_budget=2*len(members)))

    with monkeypatch.context() as urgent:
        urgent.setattr(engine.LongSearch, '__init__', quick)
        rx._long(noisy[:round(.860*FS)], start, placed=True, partial=True)
        pending, _ = rx._long(noisy, start, placed=True)
    assert pending is not None and pending.frame is None
    job = next(entry for key, entry in rx._long_jobs.items() if key[2] == 'normal')
    search = job['trials'][0].search
    assert job['result'].completed_tier == 2
    assert job['result'].component_calls == 2*len(search.members)
    assert not any(p.crc_valid for p in job['result'].provenance)
    assert search.policy == 'live' and search.last_tier == 9 and not search.done
    search.component_budget = None
    history = assert_late_history(rx, rx.refine(deadline=unhurried()))
    assert job['result'].state == 'unique' and job['result'].frame.status.byte == 2
    assert job['result'].completed_tier > 2 and search.done
    assert job['obs'].frame == history.frame == job['result'].frame
    assert job['obs'].late_decode
    assert [reg.observation for reg in rx.registrations] == [history]
    assert any(e['event'] == 'long-engine' and e['relaxed']
               and e['crc_valid'] and not e['timely'] for e in rx.live_events)
    rx.clock.next_due = SECOND
    start = SECOND-round(.050*FS)
    prefix, _ = rx._long(tape[start:SECOND+round(.810*FS)], start,
                         placed=True, partial=True)
    assert prefix.provisional and prefix.frame is None
    repeated, _ = rx._long(tape[start:SECOND+round(3.355*FS)], start, placed=True)
    assert repeated.frame == job['result'].frame
    assert abs(repeated.stream_sample-SECOND) <= 1680


def assert_late_history(rx, records):
    # Rows 7/35, WS8EOC 18:21Z 49.760: a checked late long remains
    # source history; it cannot authorize a key in its expired slot.
    reg, = records
    obs = reg.observation
    assert obs.late_decode and obs.frame is not None and not obs.provisional
    assert obs in rx.observations and rx.registrations == records
    return obs


def test_refine_admits_measured_pass_and_resumes_negative_polarity(monkeypatch):
    from hfmodem.shrike import p4receiver
    rx = receiver()
    g, _, coded, wanted = encoded(5)
    fields = 8*(1-2.0*coded)
    members = [engine.LongMember(g, -fields, polarity=1),
               engine.LongMember(g, fields, polarity=-1)]
    pending = Observation(Kind.LONG, FS, 0, FIRST, FIRST, 3.282, -7.1, .7,
                          provisional=True, placed=True)
    entry = rx._start_long((FIRST, -6.94, 'normal'), members, pending)
    now, calls = [10.], []
    check = engine._check
    def measured(bits, member, member_index, tier, found):
        result = check(bits, member, member_index, tier, found)
        calls.append(member.polarity)
        now[0] += .052
        return result
    # A deterministic reference slice ends after one
    # admitted member and resumes without publishing a partial tier. Native
    # correctness is covered separately; no decoded frame is fabricated here.
    monkeypatch.setattr(p4longnative, 'backend', None)
    monkeypatch.setattr(p4receiver, 'monotonic', lambda: now[0])
    monkeypatch.setattr(engine.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(engine, '_check', measured)
    monkeypatch.setattr(engine, '_python_check_seconds', lambda _: .052)
    assert rx.refine(deadline=now[0]) == [] and calls == []
    assert rx.refine(deadline=now[0]+.040) == []
    assert calls == [] and entry['result'].state == 'incomplete'
    assert entry['search'].member_index == 0 and entry['search'].tier == 0
    assert rx.refine(deadline=now[0]+.060) == []
    assert calls == [1] and entry['result'].state == 'incomplete'
    assert entry['search'].member_index == 1 and entry['result'].completed_tier == -1
    history = assert_late_history(rx, rx.refine(deadline=now[0]+.060))
    assert calls == [1, -1] and entry['result'].frame == wanted
    assert entry['result'].completed_tier == 0 and entry['obs'].frame == history.frame == wanted
    assert entry['obs'].late_decode
    assert next(iter(rx._remembered_longs.values()))[0] == wanted


def test_six_hz_step_uses_crc_to_discard_strong_training_alias():
    tape = audio()
    rx = receiver()
    start = FIRST-round(.050*FS)
    nominal = round((FIRST-start)*28800/FS)+p4short.GEOM
    for end, partial in ((FIRST+round(.810*FS), True),
                         (FIRST+round(3.355*FS), False)):
        z = p4rx.audio_to_baseband(tape[start:end], FS)
        z *= np.exp(-2j*np.pi*6*np.arange(len(z))/28800)
        rx._normal_baseband = z, start, nominal
        obs, _ = rx._long(tape[start:end], start, placed=True, partial=partial, alias=True)
    assert obs is not None and obs.frame is not None
    assert obs.frame.status.byte == 2 and obs.frame.data.startswith(PREFIX)
    assert -13.5 < obs.cfo_hz < -12.5


def test_alias_retry_requires_both_short_and_robust_failure(monkeypatch):
    rx = receiver()
    calls = []

    def placed(z, nominal, cfo, *, offsets, trainings):
        calls.append(cfo)
        return (.61 if cfo > 0 else .30), nominal, cfo

    monkeypatch.setattr(p4short, 'place_long', placed)
    silence = np.zeros(FIRST+round(.810*FS), np.float32)
    obs, _ = rx._long(silence[FIRST-round(.050*FS):], FIRST-round(.050*FS),
                      placed=True, partial=True, alias=False)
    assert obs is None and calls == [-6.94]
    obs, _ = rx._long(silence[FIRST-round(.050*FS):], FIRST-round(.050*FS),
                      placed=True, partial=True, alias=True)
    assert obs is not None and obs.provisional
    assert calls[1:] == pytest.approx([-6.94, -6.94-1800/239, -6.94+1800/239])


NEGATIVE_CONTROLS = [
    ('onair-1002-1013', 60, '59e22aa1f5b5b431872e3494f95436fde6dedff1d575f5ba4efbc60a1c8ffd6d'),
    ('onair-1001-1045', 77, '025ae7b4a3fbc8fcd30df3f8d8bc886bec1c4dfee926663274587f5c52e4eed3'),
]


def trace_reference(value):
    """Separate floating metrics from discrete trace structure and signal pins."""
    floats = []
    def canon(v):
        if isinstance(v, dict):
            if set(v) == {'length', 'projections', 'l2', 'peak'}:
                return v
            return {k: canon(x) for k, x in sorted(v.items())}
        if isinstance(v, (list, tuple)):
            return [canon(x) for x in v]
        if isinstance(v, float):
            floats.append(v)
            return 'float'
        return v
    exact = canon(value)
    return dict(exact=exact, metrics=fingerprint(floats))


def trace_digest(value):
    """Only discrete decision rows may retain exact trace hashes."""
    def discrete(v):
        if isinstance(v, dict):
            return all(discrete(x) for x in v.values())
        if isinstance(v, (tuple, list)):
            return all(discrete(x) for x in v)
        return not isinstance(v, (float, np.floating))
    assert discrete(value), 'floating output needs a numerical reference'
    return hashlib.sha256(json.dumps(value,default=str,separators=(',', ':')).encode()).hexdigest()


@pytest.mark.parametrize('arm,stop,digest', NEGATIVE_CONTROLS)
def test_recorded_negative_controls_keep_their_decisions(arm, stop, digest, monkeypatch):
    if arm == 'onair-1002-1013':
        monkeypatch.setattr(p4turn.P4Turn, '_handback_seed', lambda self, reg, now: False)
    with neutral_keys() as neutral, waveform_keys() as waves:
        result = recorded(arm, stop*FS)
    assert not [row for row in result['heard'] if row['kind'] == Kind.LONG]
    rows = [(e['event'], e['at'], e.get('kind'), e.get('word'), e.get('state'), e.get('reason'))
            for e in result['events'] if e['event'] in ('Keyed', 'Decision')]
    pins=json.loads((Path(__file__).with_name('fixtures')/
                     'nak-stack1003e-controls.json').read_text())[arm]
    # The original no-request trace stays frozen; unread requests carry no stale ACK identity.
    assert pins['without_requests_decision_digest']==digest
    assert trace_digest(rows)==pins['decision_digest']
    # Rows 2/3, onair-1001-1045 Z27 at 3256508: arming the owed rung
    # postpones its whole read past the key, superseding one intermediate record.
    assert_references(trace_reference(protocol_heard(result['heard'])), pins['heard_reference'])
    assert neutral==pins['neutral']
    neutral_at={e['at'] for e in neutral}
    ordinary=[e for e in prerender(result['emissions']) if e['audio_start'] not in neutral_at]
    ordinary_waves=[e for e in waves if e['at'] not in neutral_at]
    assert len(ordinary)==pins['ordinary_emission_count']
    assert_references(trace_reference(ordinary), pins['ordinary_emission_reference'])
    assert len(ordinary_waves)==pins['ordinary_waveform_count']
    assert_references(trace_reference(ordinary_waves), pins['ordinary_waveform_reference'])


@pytest.mark.parametrize('arm,stop,digest', NEGATIVE_CONTROLS)
def test_recorded_negatives_without_neutral_requests_keep_original_digest(arm,stop,digest,monkeypatch):
    if arm=='onair-1002-1013':
        monkeypatch.setattr(p4turn.P4Turn,'_handback_seed',lambda self,reg,now:False)
    without_neutral_requests(monkeypatch)
    # Row 34's driver guarantee also repeats unread answers; this historical
    # no-request control suppresses that fallback as well as neutral proposals.
    monkeypatch.setattr(p4turn.P4Turn,'held_answer',lambda *a:None)
    with neutral_keys() as neutral, waveform_keys() as waves:
        result=recorded(arm,stop*FS)
    assert neutral==[]
    assert not [row for row in result['heard'] if row['kind']==Kind.LONG]
    rows=[(e['event'],e['at'],e.get('kind'),e.get('word'),e.get('state'),e.get('reason'))
          for e in result['events'] if e['event'] in ('Keyed','Decision')]
    assert trace_digest(rows)==digest
    pins=json.loads((Path(__file__).with_name('fixtures')/
                     'nak-stack1003e-controls.json').read_text())[arm]
    assert_references(trace_reference(protocol_heard(result['heard'])), pins['without_requests_heard_reference'])
    assert len(result['emissions'])==pins['ordinary_emission_count']
    assert_references(trace_reference(prerender(result['emissions'])), pins['ordinary_emission_reference'])
    assert len(waves)==pins['ordinary_waveform_count']
    assert_references(trace_reference(waves), pins['ordinary_waveform_reference'])


def test_normal_trace_reference_rejects_changed_block():
    # WHY: shared 1e-9 policy clears libm/SIMD last bits and detects signal changes.
    from hfmodem.shrike import p4robusttx
    wave = p4robusttx.robust_word('X27').copy()
    reference = trace_reference([dict(wave=fingerprint(wave))])
    at = int(np.argmax(np.abs(wave)))
    wave[max(0, at-24):at+24] *= 1.001
    with pytest.raises(AssertionError):
        assert_references(trace_reference([dict(wave=fingerprint(wave))]), reference)
