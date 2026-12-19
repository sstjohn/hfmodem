# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""KSHORT: a complete A/B robust short owns its early read's answer slot."""

from dataclasses import fields, replace
from functools import cache
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair, p4breakintx, p4oracle, p4robusttx
from hfmodem.shrike.p4receiver import (
    Clock, Emission, Expect, Kind, P4Receiver, Registered, Role,
)
from hfmodem.shrike.p4turn import P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4turn import FS, machine


RECORD = 'onair-20261218T055121015086Z-dd4ebef2-c829-41c8-aea7-1cc8969a4185'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
START, END = 113*FS, round(168.4*FS)
GRANT = 5430500
SOURCE = b'queued source still belongs to the host'


@cache
def recording():
    return json.loads(require_input(CAPTURE / 'p4-probe.json').read_text()), arms.tape(CAPTURE)


def short_rows():
    return [h for h in recording()[0]['heard'] if h['kind'] == Kind.SHORT
            and h['provisional'] and h['value'] is not None
            and START < h['onset_sample'] < 168*FS]


def receiver(at, cfo=0.):
    rx = P4Receiver(FS, admitted=True, breakin=True, chirp=True, cfo_hz=cfo)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, at-round(.325*FS), .244, word='V27'))
    rx.clock = Clock(Expect.PACKET, at, .330, 1.25, cfo)
    return rx


@pytest.mark.parametrize('index', range(39))
def test_recorded_early_full_short_is_final_and_whole_read_is_duplicate(index):
    rows = short_rows()
    assert len(rows) == 39
    row = rows[index]
    _, audio = recording()
    at, end = row['onset_sample'], row['capture_end_sample']
    origin = at-FS//2
    rx = receiver(at, row['cfo_hz'])
    early, = [r for r in rx.read_partial(audio[origin:end], origin, deadline=end)
              if r.observation.kind == Kind.SHORT]
    obs = early.observation
    assert (obs.value, obs.header, obs.provisional) == (row['value'], row['header'], False)
    assert abs(obs.stream_sample-at) <= 2  # Different input-window resampler phase.
    assert early.outcome == Registered.NEW
    # Exercise the same successful branch on the complete window, through
    # the registry: no confirmation may create a second control receipt.
    whole = rx._packet(audio[origin:at+round(.875*FS)], origin)
    assert whole is not None
    assert rx.register(whole).outcome == Registered.DUPLICATE
    assert len([o for o in rx.observations if o.kind == Kind.SHORT]) == 1


@pytest.mark.parametrize('expectation', [Expect.PACKET, Expect.WORD])
def test_final_short_duplicate_cannot_reopen_raster_or_discard_later_work(expectation):
    at = FS
    rx = receiver(at)
    wave = p4robusttx.robust_short(4)
    audio = np.r_[np.zeros(at), wave, np.zeros(FS//10)]
    early, = rx.read_partial(audio, 0, deadline=at+round(.810*FS))
    assert (early.observation.value, early.observation.provisional) == (4, False)
    # A later announcement owns the receiver now. Rereading the old complete
    # short must not turn that long raster back into short answer cycles.
    rx.clock = Clock(expectation, at+round(1.25*FS), .330, 3.75, 0.)
    rx._announced_short = (60, at+round(.5*FS))
    prepared = object()
    rx._sf8_prepared[(rx.clock.next_due, 0.)] = prepared
    clock, generation = replace(rx.clock), rx._long_generation
    # Use the original slot's complete-window observation with the new owner
    # in place; _emit must reject it before any receiver side effect.
    whole = replace(early.observation, origin=1,
                    first_chip=early.observation.stream_sample-1)
    result = []
    rx._emit(whole, result)
    assert result == []
    assert rx.clock == clock
    assert rx._announced_short == (60, at+round(.5*FS))
    assert rx._long_generation == generation
    assert rx._sf8_prepared == {(clock.next_due, 0.): prepared}
    assert rx.observations == [early.observation]


def test_whole_read_of_final_early_short_reuses_it_without_a_second_decode():
    # bfdd8f20 39.4 s: the second robust read cost the whole window 9.5 ms;
    # its slowest-of-eight cost then kept the next short's whole read from
    # its key, which answered by fallback and moved the link off course.
    at = FS
    rx = receiver(at)
    audio = np.r_[np.zeros(at), p4robusttx.robust_short(13), np.zeros(FS//10)]
    early, = rx.read_partial(audio, 0, deadline=at+round(.810*FS))
    assert early.observation.provisional is False
    clock = replace(rx.clock)
    with patch.object(p4oracle, 'robust_at', side_effect=AssertionError('decoded again')):
        assert rx._packet(audio, 0) is early.observation
        assert rx.read_window(audio, 0, whole=True) == []
    assert rx.clock == clock
    assert rx.observations == [early.observation]


@pytest.mark.parametrize('header', ['A', 'B', '?', None])
def test_only_named_complete_headers_are_final_from_partial_read(monkeypatch, header):
    rx = receiver(FS//2)
    field = dict(p4_value=4, p4_hdr=header, p4_walsh_peak=64,
                 coherence=.5, first_chip=FS//2)
    monkeypatch.setattr(p4oracle, 'robust_at', lambda *args: field)
    obs = rx._packet(np.zeros(2*FS), 0, partial=True)
    assert (obs.kind, obs.value, obs.provisional) == (Kind.SHORT, 4, header not in ('A', 'B'))


@pytest.mark.parametrize('duration', [.2, .5, .70])
def test_incomplete_short_cannot_become_final(duration):
    at = FS//2
    rx = receiver(at)
    wave = p4robusttx.robust_short(4)
    audio = np.r_[np.zeros(at), wave[:round(duration*FS)]]
    regs = rx.read_partial(audio, 0, deadline=len(audio))
    assert all(r.observation.provisional and r.observation.value is None
               and r.observation.frame is None for r in regs)


@pytest.mark.parametrize('peak,coherence', [(46, .5), (64, .1999), (48, .2499)])
def test_weak_short_cannot_gain_final_value(monkeypatch, peak, coherence):
    rx = receiver(FS//2)
    monkeypatch.setattr(p4oracle, 'robust_at', lambda *args: dict(
        p4_value=4, p4_hdr='A', p4_walsh_peak=peak, coherence=coherence, first_chip=FS//2))
    monkeypatch.setattr(p4oracle, 'placed_despread', lambda *args, **kw: (.5, np.empty(0), None))
    monkeypatch.setattr(rx, '_bursts', lambda *args, **kw: [(.5, .76)])
    obs = rx._packet(np.zeros(2*FS), 0, partial=True)
    assert obs is not None and obs.provisional and obs.value is None


@pytest.mark.parametrize('duration', [.20, .70])
def test_partial_y27_body_keeps_provisional_word_and_no_frame(duration):
    at = FS//2
    rx = receiver(at)
    wave = p4breakintx.changeover_packet(b'body still needs its CRC', 0x40)
    audio = np.r_[np.zeros(at), wave[:round(duration*FS)]]
    regs = rx.read_partial(audio, 0, deadline=len(audio))
    assert regs
    assert all(r.observation.provisional and r.observation.frame is None for r in regs)
    assert not any(r.observation.kind == Kind.SHORT for r in regs)


def test_final_early_v60_still_announces_long_raster():
    at = FS
    rx = receiver(at)
    wave = p4robusttx.robust_short(60)
    audio = np.r_[np.zeros(at), wave, np.zeros(FS//10)]
    reg, = rx.read_partial(audio, 0, deadline=at+round(.810*FS))
    assert (reg.observation.value, reg.observation.provisional) == (60, False)
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925, prekey_lead=.079)
    turn.observe(reg, now=at+round(.84*FS))
    proposal = turn.decide(at+round(.846*FS))
    assert (proposal.word, proposal.stream_sample) == ('U27', at+round(.925*FS))
    sent = turn.keyed()
    rx.note_emission(Emission(Kind.WORD, Role.IRS, sent.stream_sample, .244,
                             word=sent.word, current_slot=sent.current_slot))
    assert turn._announced_phase.cycle == round(3.75*FS)
    assert rx.clock.cycle_s == 3.75
    onset = rx.clock.next_due
    assert onset == at+round(1.25*FS)
    assert turn.decide(onset+round(.925*FS)-turn.lead) is None
    assert turn.decide(onset+round(2.175*FS)-turn.lead) is None
    due = onset+round(3.425*FS)
    turn.silence(due-turn.lead, answer_due=due)
    held = turn.decide(due-turn.lead)
    assert (held.word, held.stream_sample, held.ack_identity,
            held.current_slot_accepted) == ('U27', due, None, False)
    assert queue.tx_acked_bytes == 0


def driver_replay():
    probe, audio = recording()
    entry = next(e for e in probe['emissions'] if e['audio_start'] == GRANT)
    decisions = [e for e in probe['link_events'] if e['event'] == 'Decision'
                 and START < e['at'] < END]
    rows = [h for h in probe['heard'] if START < h['onset_sample'] < END]
    unread_cost = max(h['received_at_sample']-h['capture_end_sample'] for h in short_rows())
    plan = replace(TxTimingPlan(**{f.name: probe['config']['timing_plan'][f.name]
                   for f in fields(TxTimingPlan) if f.name in probe['config']['timing_plan']}),
                   p4_audio_input='', p4_audio_output='')
    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in probe['config'].items() if k.startswith('p4_')}
    options.pop('p4_link_timeout', None)
    run = onair._run_p4_link
    accounting = dict(keys=[], reads=[])

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:END]
        stream.pos = stream.wall = entry['audio_end']
        # Flight's 40 ms settle, 7 ms latency and 30 ms residual: retain
        # the measured 79 ms planning lead and 2916-sample admission notice.
        tx.settle = .040
        stream.key_notice, stream.tx_latency_n = 2916, 336
        tx.p4_link_options.p4_link_timeout = (END-stream.pos)/FS
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = short_rows()[0]['cfo_hz']
        initialize, key = P4Turn.__init__, P4Turn.keyed
        owners = []
        take = stream.take_until
        delivered = set()

        def capture(end):
            # Reproduce measured capture endpoints and pre-read capture lag;
            # decoding below completes at the record's arrival timestamp.
            part = take(end)
            decision = min(decisions, key=lambda e: abs(e['at']-(end-round(.810*FS))))
            if abs(decision['at']+round(.810*FS)-end) <= 128:
                stream.wall = max(stream.wall, end+round(decision['capture_lag_before_read_ms']*FS/1000))
            return part

        stream.take_until = capture
        for name in ('read_partial', 'read_window'):
            read = getattr(rx, name)

            def timed(*args, _read=read, _name=name, **kwargs):
                matches = [h for h in rows if h['provisional'] == (_name == 'read_partial')
                           and (_name, h['onset_sample']) not in delivered
                           and (_name == 'read_window' or abs(h['capture_end_sample']-stream.pos) <= 128)
                           and rx.clock is not None
                           and abs(rx.clock.next_due-h['onset_sample']) < 128]
                row = min(matches, key=lambda h: abs(h['capture_end_sample']-stream.pos)) if matches else None
                if row is not None:
                    origin = args[1]
                    args = (audio[origin:row['capture_end_sample']], origin)
                    if _name == 'read_partial':
                        kwargs['deadline'] = row['capture_end_sample']
                result = _read(*args, **kwargs)
                if matches:
                    delivered.add((_name, row['onset_sample']))
                    stream.wall = max(stream.wall, row['received_at_sample'])
                    accounting['reads'].append((_name, row['onset_sample'], row['capture_end_sample'], stream.sample_now()))
                elif _name == 'read_partial':
                    # Two intervening slots were never read on the flight's
                    # longer hypothesis. Charge the slowest measured short
                    # arrival rather than giving their new reads free work.
                    stream.wall = max(stream.wall, stream.pos+unread_cost)
                return result

            setattr(rx, name, timed)

        def seeded(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'prekey_lead': .079})
            owners.append(turn)
            turn._open_receive_epoch(5385978)
            turn._next = Proposal(Kind.WORD, GRANT, word='V27', state=State.IRS_ANSWER)
            turn.keyed()
            turn.allow_breakin = False
            rx.note_emission(Emission(Kind.WORD, Role.IRS, GRANT, .244, word='V27'))
            rx.clock = Clock(Expect.PACKET, 5445978, .330, 1.25, rx.cfo_hz)

        def keyed(turn, at=None):
            result = key(turn, at)
            if owners and turn is owners[0] and at is not None:
                accounting['keys'].append((turn.outbox.arq.tx_acked_bytes, turn.counter,
                                          turn.outbox.inflight, bytes(turn.outbox.arq._outbuf)))
            return result

        with patch.object(P4Turn, '__init__', seeded), patch.object(P4Turn, 'keyed', keyed):
            result = run(tx, stream, raster)
        accounting.update(acked=tx.p4_link_host.arq.tx_acked_bytes,
                          queued=bytes(tx.p4_link_host.arq._outbuf),
                          inflight=owners[0].outbox.inflight)
        return result

    with (patch.dict(flights.CAPTURES, {'kshort': str(CAPTURE)}),
          patch.dict(flights._cache, clear=True),
          patch.object(flights, 'tape', lambda *args: audio.copy()),
          patch.object(flights, 'own_transmissions', lambda *args:
                       [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]),
          patch.object(onair, '_run_p4_link', suffix)):
        replay = flights.replay('kshort', queue=((113.4, SOURCE),), read_partial=0., read_window=0.,
                                tx_timing_plan=plan, **options)
    return replay, accounting


def test_driver_recorded_113_168_short_answers_in_their_own_slots():
    replay, accounting = driver_replay()
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and START < e['at'] < END]
    assert len(keys) == 44
    assert len({e['at'] for e in keys}) == len(keys)
    assert all(abs(b['at']-a['at']-round(1.25*FS)) <= 96 for a, b in zip(keys, keys[1:]))
    expected = {45: 'X27', 33: 'V27', 5: 'X27', 4: 'T27', 35: 'X27',
                2: 'V27', 12: 'X27', 32: 'T27'}
    decoded = [h for h in replay.heard if h['kind'] == Kind.SHORT
               and h['value'] is not None and not h['provisional']
               and h['outcome'] == Registered.NEW]
    assert len(decoded) == 41
    for heard in decoded:
        at = heard['onset_sample']
        answer, = [e for e in keys if e['at'] == at+round(.925*FS)]
        word = expected[heard['value']]
        if heard['value'] == 33 and at >= 7005890:
            word = 'T27'
        assert (answer['word'], answer['accepted_target'], answer['current_slot'],
                answer['current_slot_accepted'], answer['ack_identity']) == (
                    word, at, at, True, None), (heard, answer)
    for row in short_rows():
        at = row['onset_sample']
        heard, = [h for h in decoded if h['value'] == row['value']
                  and abs(h['onset_sample']-at) <= 2]
        assert heard['header'] == row['header']
    assert (accounting['acked'], accounting['inflight'], accounting['queued']) == (0, b'', SOURCE)
    assert accounting['keys'] == [(0, 0, b'', SOURCE)]*len(keys)
    unread = [e for e in keys if not e['current_slot_accepted']]
    assert len(unread) == 3
    assert all(e['word'] == 'X27' and e['ack_identity'] is None for e in unread)
    assert not [e for e in replay.link_events if e['event'] in ('Refused', 'slot-fault')]
    # The original whole-window confirmation now traverses duplicate handling.
    reads = {(name, at): (end, now) for name, at, end, now in accounting['reads']}
    for row in short_rows():
        end, now = reads['read_partial', row['onset_sample']]
        assert (end, now) == (row['capture_end_sample'], row['received_at_sample'])
        whole, = [h for h in recording()[0]['heard'] if h['kind'] == Kind.SHORT
                  and not h['provisional'] and h['onset_sample'] == row['onset_sample']]
        assert reads['read_window', row['onset_sample']] == (
            whole['capture_end_sample'], whole['received_at_sample'])
    decisions = [e for e in replay.link_events if e['event'] == 'Decision']
    assert all(e['missed_slots'] == 0 and e['published_at_sample'] <= e['admission_at']
               for e in decisions)
    admissions = [e for e in replay.link_events if e['event'] == 'KeyAdmission']
    assert len(admissions) == len(keys)
    assert all(e['now_sample'] <= e['admission_at'] for e in admissions)
