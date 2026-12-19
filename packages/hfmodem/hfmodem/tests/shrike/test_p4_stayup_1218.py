# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""VE3KPG-80 12-18 07:11Z: our IRS takes a read up-trial with the plain
word keyed before its T27 (TRIAL27, S2 63-86), so the sender stays up."""
from functools import cache
import json
from types import SimpleNamespace

import pytest

from hfmodem.shrike import compress
from hfmodem.shrike.p4frame import Frame, Status
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import P4Turn, Proposal, State, sender_reaction
from hfmodem.tests.evidence import OPERATOR_DATA, require_one_input
from hfmodem.tests.shrike.test_p4_rx_ladder_1216 import receiver
from hfmodem.tests.shrike.test_p4_trial27_1217 import queue_wire, respond
from hfmodem.tests.shrike.test_p4turn import FS, machine

# The 20 CRC-valid SL4 trials the flight answered with the opposite word.
REJECTED = (93.418, 119.670, 130.919, 142.169, 153.419, 168.419, 179.670, 209.672,
            224.670, 235.921, 250.921, 277.171, 288.421, 299.671, 310.922, 322.172,
            344.672, 355.922, 367.173, 378.423)
PATHS = ('timely', 'guarantee', 'rolled')


def n(seconds):
    return round(seconds*FS)


@cache
def flight():
    path = require_one_input(OPERATOR_DATA/'captures', 'onair-20261218T071156*/p4-probe.json')
    probe = json.loads(path.read_text())
    fields = {}
    for row in probe['heard']:
        if (row['kind'] == Kind.LONG and row.get('crc_ok') and row.get('data')
                and not row['provisional'] and row['receive_epoch'] == 3):
            fields.setdefault(row['onset_sample'], row)
    words = {e['audio_start']: e['word'] for e in probe['emissions'] if e.get('word')}
    return fields, words


def field(seconds):
    fields, _ = flight()
    onset = min(fields, key=lambda at: abs(at-n(seconds)))
    return fields[onset] if abs(onset-n(seconds)) < n(.02) else None


def keyed_at(due):
    _, words = flight()
    at = min(words, key=lambda at: abs(at-due))
    assert abs(at-due) < n(.02)
    return words[at]


def long_obs(row):
    return Observation(Kind.LONG, FS, 0, row['onset_sample'], row['onset_sample'], 3.28,
        row['cfo_hz'], row['coherence'], frame=Frame(bytes.fromhex(row['data']),
        Status.from_byte(row['status']), 0), form=row['form'], speedlevel=row['speedlevel'])


def irs(seed_at):
    turn = receiver(P4Turn)
    turn._open_receive_epoch(seed_at-n(1))
    turn._next = Proposal(Kind.WORD, seed_at, word=keyed_at(seed_at), state=State.IRS_ANSWER)
    turn.keyed()
    return turn


def answer(turn, slot, obs, path):
    """Key our answer for the slot at `slot`, read as `obs` or unread.
    `path` routes a read trial, which arrives with T27 our register;
    every other slot answers on time."""
    due = slot+n(3.425)
    if obs is None or turn._register != 'T27':
        path = 'timely'
    if obs is not None:
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=due-turn.lead-1)
    if path == 'rolled':
        proposal = turn.hold_slot(due)
        turn.slot_held(proposal)
        return proposal
    proposal = turn.decide(due-turn.lead) if path == 'timely' else None
    turn._next = proposal or turn.held_answer(due)
    return turn.keyed()


def replay(start, stop, path, check=None):
    """Our words for each slot from `start` through `stop`, beside the flight's."""
    turn = irs(n(start)-n(.325))
    slot, rows = n(start), []
    while slot <= n(stop)+n(.02):
        row = field(slot/FS)
        if row is not None:
            slot = row['onset_sample']
        if check is not None:
            check(turn, slot, row)
        ours = answer(turn, slot, long_obs(row) if row else None, path)
        # An unread slot keys on our own raster, within a few samples.
        assert abs(ours.stream_sample-slot-n(3.425)) < n(.002)
        rows.append((slot, row, ours.word, keyed_at(slot+n(3.425))))
        slot += n(3.75)
    return turn, rows


def test_flight_rejected_twenty_read_sl4_trials():
    rows = [field(at) for at in REJECTED]
    assert all(row is not None and row['speedlevel'] == 'SL4-long'
               and len(bytes.fromhex(row['data'])) == 141 for row in rows)
    for row in rows:
        assert keyed_at(row['onset_sample']+n(3.425)) == 'X27'
        # The flight's next read packet is the re-cut: the same counter, SL3.
        recut = flight()[0][min(at for at in flight()[0] if at > row['onset_sample'])]
        assert recut['status'] == row['status'] and recut['speedlevel'] == '3'
        assert bytes.fromhex(row['data']).startswith(bytes.fromhex(recut['data']))


@pytest.mark.parametrize('path', PATHS)
@pytest.mark.parametrize('index', range(len(REJECTED)))
def test_flight_trial_after_held_t27_takes_with_the_saved_word(index, path):
    # 217.170 V27 -> T27 (saving V27), 220.920 unread holds T27, 224.670
    # SL4 c0 reads: the saved V27 takes it. Each cycle runs from the
    # first re-cut after the previous trial, a fresh SL3 run.
    trial = REJECTED[index]
    start = (REJECTED[index-1]+3.75) if index else 85.920
    turn, rows = replay(start, trial, path)
    *before, (_, row, ours, flown) = rows
    assert [w for *_, w, _ in before] == [f for *_, f in before]
    asks = [i for i, (*_, w, _) in enumerate(before) if w == 'T27']
    saved = before[asks[0]-1][2] if asks[0] else keyed_at(n(start)-n(.325))
    assert saved in ('X27', 'V27') and all(w == 'T27' for *_, w, _ in before[asks[0]:])
    assert flown == 'X27' and ours == saved == 'V27'
    assert sender_reaction('T27', flown, saved) == 'reform'
    assert sender_reaction('T27', ours, saved) == 'advance'
    assert turn._irs_trial is None and turn._register == 'V27'


@pytest.mark.parametrize('path', PATHS)
def test_flight_saved_x27_escape_after_393_is_taken_by_rule(path):
    # 393.423 V27 -> X27; 397.173 c0 X27 -> T27 saves X27; SL4 c1 takes
    # X27; SL4 c2 T27; SL5 c3 takes X27; SL5 c0 asks SL6; 415.924 unread.
    trials = []

    def check(turn, slot, row):
        if turn._register == 'T27' and row is not None:
            trials.append((slot, turn._irs_trial))

    turn, rows = replay(393.423, 415.924, path, check)
    assert [w for *_, w, _ in rows] == [f for *_, f in rows] == [
        'X27', 'T27', 'X27', 'T27', 'X27', 'T27', 'T27']
    assert [row['speedlevel'] if row else None for _, row, *_ in rows] == [
        '3', '3', 'SL4-long', 'SL4-long', 'SL5-long', 'SL5-long', None]
    assert trials == [(field(400.923)['onset_sample'], (turn._receive_epoch, 1, 'X27')),
                      (field(408.424)['onset_sample'], (turn._receive_epoch, 3, 'X27'))]
    assert turn._irs_trial == (turn._receive_epoch, 1, 'X27')


@pytest.mark.parametrize('path', PATHS)
def test_flight_source_climbs_and_stays_up_against_our_irs(path):
    # The 213.420 c2 cut, then the flight's own contiguous source: our
    # TRIAL27 sender and our IRS, with no re-cut from a trial answer.
    cuts = [bytes.fromhex(field(at)['data']) for at in (213.420, 217.170, 224.670)]
    source = b''.join(cuts)+b''.join(bytes.fromhex(field(at)['data'])[3:] for at in REJECTED[9:])
    sender, queue = machine(data='long', long_level=3, normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425)
    queue_wire(queue, source)
    sender._first_data, sender.counter, sender._heard = False, 2, 'X27'
    sender._data(n(213.420))
    packet = sender.keyed()
    turn = irs(n(213.097))
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    sent, words = [], []
    while len(sent) < 7:
        sent.append(packet)
        obs = Observation(Kind.LONG, FS, 0, packet.stream_sample, packet.stream_sample, 3.28,
            0., .9, frame=Frame(packet.payload, Status.from_byte(packet.status), 0),
            speedlevel=f'SL{packet.level}-long')
        words.append(answer(turn, packet.stream_sample, obs, path).word)
        packet = respond(sender, words[-1], packet.stream_sample/FS+3.425, False)
    assert [p.level for p in sent] == [3, 3, 4, 4, 5, 5, 6]
    assert [p.status & 3 for p in sent] == [(2+i) % 4 for i in range(len(sent))]
    assert not any(p.repeat for p in sent)
    assert b''.join(p.payload for p in sent) == source[:sum(len(p.payload) for p in sent)]
    assert sent[2].payload == cuts[2]
    assert words == ['V27', 'T27']*3+['V27']
    assert queue.tx_acked_bytes == sum(len(p.payload) for p in sent)
    assert b''.join(delivered) == compress.Supervisor().feed(
        source[:sum(len(p.payload) for p in sent)])


def lower(at, counter, data):
    return Observation(Kind.LONG, FS, 0, n(at), n(at), 3.28, 0., .9,
        frame=Frame(data, Status.from_byte(0x60 | counter), 0), speedlevel='3')


@pytest.mark.parametrize('counter', range(4))
@pytest.mark.parametrize('saved', ['X27', 'V27'])
def test_trial_word_survives_holds_and_predecessor_repeats_and_ends_when_keyed(saved, counter):
    turn = receiver(P4Turn)
    turn._open_receive_epoch(n(1))
    turn._next = Proposal(Kind.WORD, n(2.5), word='V27' if saved == 'X27' else 'X27',
                          state=State.IRS_ANSWER)
    turn.keyed()
    first = lower(6.25, (counter-1) & 3, b'P'*69)
    assert answer(turn, first.stream_sample, first, 'timely').word == saved
    ask = lower(10, counter, b'A'*69)
    due = ask.stream_sample+n(3.425)
    turn.observe(RegisteredObservation(ask, Registered.NEW), now=due-turn.lead-1)
    turn._next = turn.decide(due-turn.lead) or turn.held_answer(due)
    # Choosing T27 arms nothing; keying it does.
    assert turn._next.word == 'T27' and turn._irs_trial is None
    turn.keyed()
    assert turn._irs_trial == (turn._receive_epoch, (counter+1) & 3, saved)
    assert answer(turn, n(13.75), None, 'timely').word == 'T27'
    # A sender that missed our T27 repeats the packet it answered.
    again = lower(17.5, counter, b'A'*69)
    assert answer(turn, again.stream_sample, again, 'timely').word == 'T27'
    assert turn._irs_trial == (turn._receive_epoch, (counter+1) & 3, saved)
    trial = Observation(Kind.LONG, FS, 0, n(21.25), n(21.25), 3.28, 0., .9,
        frame=Frame(b'B'*141, Status.from_byte(0x60 | (counter+1) & 3), 0),
        speedlevel='SL4-long')
    assert answer(turn, trial.stream_sample, trial, 'timely').word == saved
    assert turn._irs_trial is None and turn._register == saved
    # A repeated trial keeps the word it drew (REPEATWORD2).
    repeated = Observation(Kind.LONG, FS, 0, n(25), n(25), 3.28, 0., .9,
        frame=trial.frame, speedlevel='SL4-long')
    assert answer(turn, repeated.stream_sample, repeated, 'timely').word == saved


def test_new_receive_epoch_forgets_the_trial_word():
    turn = receiver(P4Turn)
    turn._open_receive_epoch(n(1))
    turn._next = Proposal(Kind.WORD, n(2.5), word='X27', state=State.IRS_ANSWER)
    turn.keyed()
    for at, counter, data in ((6.25, 0, b'P'*69), (10, 1, b'A'*69)):
        answer(turn, n(at), lower(at, counter, data), 'timely')
    assert turn._irs_trial == (turn._receive_epoch, 2, 'V27')
    turn._close_receive_epoch('test')
    assert turn._irs_trial is None
