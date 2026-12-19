# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-40 12-18 16:42Z: our counter body c0 at 74.342 drew a T27 at 75.268
that ends 81 ms before our next slot, so it is read after that key. Nothing
was armed for the counter body's slot: 75.592 and 76.842 went unkeyed while
the loop waited on a passive peer watch, and c0 went again two slots late at
78.092. The counter body's own slot is armed before the word read; in long
mode its fallback is the empty request (rows 28/30, K4MSU 78.784 -> 80.034).
Read in time, the T27 gives that slot c1 as an SL6 normal short (BODYUP)."""
from dataclasses import fields, replace
from functools import cache
import json
from unittest.mock import patch

from hfmodem.core.rigs import TxTimingPlan
from hfmodem.shrike import onair
from hfmodem.shrike.p4observation import Kind
from hfmodem.shrike.p4receiver import Emission, Role
from hfmodem.shrike.p4turn import SHORT_BYTES, P4Turn, Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as flights
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261218T164206474257Z-3dab53f2-24c2-441a-86cf-2e7fd7cbb989'
CAPTURE = OPERATOR_DATA / 'captures' / RECORD
REQUEST, BODY, REPEAT = 3479592, 3568402, 3628402  # 72.492, 74.342, 75.592
END = round(80.5*FS)


def n(seconds):
    return round(seconds*FS)


@cache
def recording():
    probe = json.loads(require_input(CAPTURE / 'p4-probe.json').read_text())
    return probe, arms.tape(CAPTURE)


def emission(at):
    found, = [e for e in recording()[0]['emissions'] if abs(e['audio_start']-at) < 96]
    return found


def source():
    c0 = bytes.fromhex(emission(BODY)['payload'])
    c1 = bytes.fromhex(emission(n(79.341708))['payload'])
    return c0 + c1 + b'the rest of the queued message ' * 20


def counter_sender():
    turn, queue = machine(role='irs', data='long', long_level=3, normal_long=True,
                          breakin='stock', answer_offset=.925, long_answer_offset=3.425,
                          prekey_lead=.079)
    queue.on_host_data(source())
    turn._open_receive_epoch(n(69.067))
    turn._heard = 'Y27'
    turn._counter_body(BODY)
    return turn, queue


def test_unread_counter_body_owns_its_next_slot():
    turn, queue = counter_sender()
    sent = turn.keyed()
    assert (sent.kind, sent.state, sent.purpose) == (Kind.BODY, State.IRS_BREAKIN, 'counter-body')
    assert turn.counter_slot() == REPEAT
    fallback = turn.arm(REPEAT)
    assert (fallback.kind, fallback.state, fallback.purpose, fallback.payload,
            fallback.status, fallback.stream_sample) == (
        Kind.BODY, State.IRS_BREAKIN, 'counter-request', b'', 0x40, REPEAT)
    turn.cancel_slot()
    turn._next = fallback
    turn.keyed()
    assert turn.counter_slot() == REPEAT+n(1.25)
    assert queue.tx_acked_bytes == 0


def driver_replay():
    probe, audio = recording()
    entry = emission(REQUEST)
    plan = replace(TxTimingPlan(**{f.name: probe['config']['timing_plan'][f.name]
                   for f in fields(TxTimingPlan) if f.name in probe['config']['timing_plan']}),
                   p4_audio_input='', p4_audio_output='')
    options = {k: tuple(v) if isinstance(v, list) else v
               for k, v in probe['config'].items() if k.startswith('p4_')}
    options.pop('p4_link_timeout', None)
    run, initialize = onair._run_p4_link, P4Turn.__init__

    def suffix(tx, stream, raster):
        stream.audio = stream.audio[:END]
        stream.pos = stream.wall = entry['audio_end']
        tx.settle = .040
        stream.key_notice, stream.tx_latency_n = 2916, 336
        tx.p4_link_options.p4_link_timeout = (END-stream.pos)/FS
        tx.p4_probe.emissions = [entry.copy()]
        tx.p4_probe.received = []
        tx.p4_probe.handoff_audio = None
        tx.p4_probe.peer_breakin = True
        rx = tx.sessrx.p4
        rx.new_call()
        rx.cfo_hz = -3.1
        take = stream.take_until

        def capture(end):
            part = take(end)
            # The flight's word reads saw 37 ms of capture lag (74.342's
            # decision); a key wait's capture about 11 ms (KeyAdmission).
            phase = (end-n(75.267)) % n(1.25)
            stream.wall = max(stream.wall, end + n(.037 if n(.15) <= phase < n(.235) else .011))
            return part

        stream.take_until = capture

        def seeded(turn, *args, **kwargs):
            initialize(turn, *args, **{**kwargs, 'prekey_lead': .079})
            turn.outbox.arq.on_host_data(source())
            turn._open_receive_epoch(n(69.067))
            turn.allow_breakin = True
            turn._next = Proposal(Kind.BODY, REQUEST, status=0x40, state=State.IRS_BREAKIN)
            sent = turn.keyed()
            rx.note_emission(Emission(Kind.BODY, Role.ISS, sent.stream_sample,
                (entry['audio_end']-entry['audio_start'])/FS, packet_reply=True))

        with patch.object(P4Turn, '__init__', seeded):
            return run(tx, stream, raster)

    with (patch.dict(flights.CAPTURES, {'bodystall': RECORD}),
          patch.dict(flights._cache, clear=True),
          patch.object(flights, 'tape', lambda *args: audio.copy()),
          patch.object(flights, 'own_transmissions', lambda *args:
                       [(e['audio_start']-2532, e['audio_end']) for e in probe['emissions']]),
          patch.object(onair, '_run_p4_link', suffix)):
        return flights.replay('bodystall', queue=(), read_partial=.003, read_window=.024,
                              tx_timing_plan=plan, **options)


def test_driver_keys_c1_at_75_592_and_its_copy_at_76_842():
    replay = driver_replay()
    keys = [e for e in replay.link_events if e['event'] == 'Keyed' and e['at'] <= REPEAT+n(1.25)+96]
    c1 = keys[1]['payload']
    assert len(bytes.fromhex(c1)) == SHORT_BYTES[6]
    assert bytes.fromhex(c1).startswith(b'3KPG 2026-12-18 1642z')
    assert [(round(e['at']/FS, 3), e['kind'], e['state'], e['status'], e['level'], e['header'],
             e['repeat_index'], e['payload']) for e in keys] == [
        (74.342, Kind.BODY, State.IRS_BREAKIN, 0, None, 'A', 0, emission(BODY)['payload']),
        (75.592, Kind.NORMAL, State.ISS_DATA, 1, 6, 'A', 0, c1),
        (76.842, Kind.NORMAL, State.ISS_DATA, 1, 6, 'B', 1, c1)]
    for at in (75.267, 76.517):
        decision, = [e for e in replay.link_events
                     if e['event'] == 'Decision' and abs(e['at']-n(at)) < FS//10]
        assert decision['missed_slots'] == 0
        assert decision['published_at_sample'] <= decision['admission_at']
    for at in (REPEAT, REPEAT+n(1.25)):
        admission, = [e for e in replay.link_events
                      if e['event'] == 'KeyAdmission' and abs(e['at']-at) < 96]
        assert admission['now_sample'] <= admission['admission_at']
    assert not [e for e in replay.link_events
                if e['event'] == 'Refused' and e['at'] <= REPEAT+n(1.25)+96]
