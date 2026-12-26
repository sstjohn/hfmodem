# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Rules 2/3, rows 47–49/51: an application close waits for the word that
takes our last packet, and v37 waits for the X27 that takes the close body.

VE3KPG-40 12-19 22:46Z: W27 took our FQ, then held W27 to the fill we keyed
behind it, to the 0x20 keyed over that fill and to three v37s ("close
silence"). VE3KPG-80 12-18 05:42Z: Z27 to our last body, then to the 0x20
and both v37s ("close deadline"). VE3KPG-40 12-19 16:45Z: the same FQ and
fill, taken by a Y27 request."""

from dataclasses import replace
from functools import cache
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.core import wav
from hfmodem.shrike import onair, p4oracle
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_qrtfix_1218 import registration
from hfmodem.tests.shrike.test_p4turn import FS, machine

FQ_HELD = 'onair-20261219T224616270224Z-6736f074-510c-40d3-bab5-f15ffe8dd458'
Z27_HELD = 'onair-20261218T054201330640Z-8afc33fd-d029-47a6-b5a1-d8c22afbc399'
FQ_TAKEN = 'onair-20261219T164507046991Z-b2855f3e-b792-45f1-8115-911357884684'


def n(seconds):
    return round(seconds*FS)


@cache
def probe(record):
    return json.loads(require_input(OPERATOR_DATA/'captures'/record/'p4-probe.json').read_text())


@cache
def audio(record):
    source = require_input(next((OPERATOR_DATA/'captures'/record).glob('stream-*.flac')))
    with source.open('rb') as stream, wav.decoded(stream) as decoded:
        rate, pcm = wavfile.read(decoded)
    assert rate == FS and pcm.dtype == np.int16
    return pcm.astype(np.float32)/32768.


def row(record, onset, kind, outcome='confirmed'):
    return next(r for r in probe(record)['heard']
                if (r['onset_sample'], r['kind'], r['outcome']) == (onset, kind, outcome))


def heard(turn, record, onset, kind, outcome='confirmed', replaced=None):
    r = row(record, onset, kind, outcome)
    reg = registration(r)
    if kind == 'word':
        reg = replace(reg, replaced=replaced, observation=replace(
            reg.observation, symbols_read=20 if r['provisional'] else 27, extent_s=r['extent_s']))
    turn.observe(reg, now=r['received_at_sample'])
    return reg


def gateway(turn, record, onset, name, at, responds_to):
    """A word the gateway keyed in this flight, read against the words we
    look for now, as the live receiver reads it."""
    r = next(r for r in probe(record)['heard'] if r['onset_sample'] == onset
             and r['kind'] == 'word' and not r['provisional'])
    assert r['word'] == name
    obs = p4oracle.word_at(audio(record)[onset-n(.1):onset+n(.85)], FS, onset-n(.1), .1,
                           cfo_hz=r['cfo_hz'], whole=True, reacquire=True,
                           expected_words=tuple(turn.expected_words()))
    assert obs.word == name and not obs.weak
    obs = replace(obs, stream_sample=at)
    turn.observe(RegisteredObservation(obs, Registered.NEW, responds_to=responds_to),
                 now=at+n(.30))


def key(turn, due):
    p = turn.decide(due-turn.lead)
    if p is None:
        turn.silence(due-turn.lead)
        p = turn.decide(due-turn.lead)
    assert p is not None and p.stream_sample == due
    turn.keyed()
    return p


def hold(turn, record, words, name, until):
    """Answer each slot's key with the recorded word; keys the descent path
    leaves out of a slot (rows 3/12) are not asked for."""
    keyed = [turn.last]
    due = turn.last.stream_sample+n(1.25)
    while due < until:
        for onset in words:
            if due-n(1.25) < onset <= due-n(.3):
                last = keyed[-1]
                gateway(turn, record, onset, name, onset, last.stream_sample
                        if abs(onset-last.stream_sample-n(.925)) < n(.035) else None)
        p = turn.decide(due-turn.lead)
        if p is None:
            turn.silence(due-turn.lead)
            p = turn.decide(due-turn.lead)
        if p is not None and p.stream_sample == due:
            keyed.append(turn.keyed())
        due += n(1.25)
    return keyed


def mail_done(turn, now):
    client = SimpleNamespace(progress=None, session=SimpleNamespace(failure=None), done=True)
    assert onair._p4_mail_progress(client, turn, now, drained=True)
    assert turn.app_done


# VE3KPG-40 12-19 22:46Z: the 242.166 offer, our request, VE3KPG's Y27 + FF
# counter at 246.516, our FQ counter body, W27 at 248.366, the fill.
OFFER, REQUEST, FF, FQ = 11623967, 11788367, 11832763, 11877163
X27_AT, V27_AT = 2203983, 2263970
W27_FQ, FILL, W27_FILL, COPY = 11921582, 11937163, 11981565, 11997163


def fq_held():
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    turn._next = None
    turn._open_receive_epoch(11503965)
    turn._next = Proposal(Kind.WORD, 11608375, word='U27', state=State.IRS_ANSWER)
    turn.keyed()
    heard(turn, FQ_HELD, OFFER, 'long')
    request = turn.arm(REQUEST, now=REQUEST-turn.lead)
    assert (request.kind, request.status, request.payload) == (Kind.BODY, 0x40, b'')
    turn.keyed()
    heard(turn, FQ_HELD, FF, 'word')
    heard(turn, FQ_HELD, FF, 'body', 'enriched')
    queue.on_host_data(b'FQ\r')
    fq = turn.arm(FQ, now=FQ-turn.lead)
    assert (fq.kind, fq.status, fq.payload, fq.purpose) == (Kind.BODY, 0, b'FQ\r', 'counter-body')
    turn.keyed()
    early = heard(turn, FQ_HELD, W27_FQ+1, 'word', 'new')
    fill = turn.arm(FILL, now=FILL-turn.lead)
    assert (fill.payload, fill.status & 0x40, fill.purpose) == (b'', 0x40, 'fill')
    turn.keyed()
    heard(turn, FQ_HELD, W27_FQ, 'word', replaced=early.observation)
    assert queue.tx_acked_bytes == 3 and queue._buffer_raw == 0
    # Rule 2: W27 again to the fill reads nothing; exchange complete fired
    # on its first 20 symbols.
    early = heard(turn, FQ_HELD, W27_FILL-2, 'word', 'new')
    mail_done(turn, COPY-turn.lead)
    assert turn.close_held and turn.state == State.ISS_HOLD
    copy = key(turn, COPY)
    assert (copy.kind, copy.status, copy.payload, copy.header) == (
        fill.kind, fill.status, b'', 'B')
    heard(turn, FQ_HELD, W27_FILL, 'word', replaced=early.observation)
    return turn, queue, copy


def test_fill_under_held_w27_goes_again_and_no_close_is_keyed_over_it():
    turn, _, copy = fq_held()
    keyed = hold(turn, FQ_HELD, (12041560, 12101562, 12161563, 12221563), 'W27', 12281563)
    assert len(keyed) > 3 and turn.close_held
    assert not [p for p in keyed if p.state == State.ISS_CLOSE]


@pytest.mark.parametrize('taking', ['V27', 'X27'])
def test_changed_word_takes_the_fill_then_the_close_completes(taking):
    turn, queue, copy = fq_held()
    # VE3KPG's own 47.166 V27 / 45.916 X27 of this flight.
    gateway(turn, FQ_HELD, V27_AT if taking == 'V27' else X27_AT, taking,
            copy.stream_sample+n(.925), copy.stream_sample)
    close = key(turn, copy.stream_sample+n(1.25))
    assert (close.kind, close.status, close.state) == (Kind.BODY, 0x22, State.ISS_CLOSE)
    assert not turn.close_held
    # Rows 48/49: the other plain word takes the close body, v37 follows
    # 1.250 s on.
    words = {'V27': V27_AT, 'X27': X27_AT}
    other = 'X27' if taking == 'V27' else 'V27'
    gateway(turn, FQ_HELD, words[other], other, close.stream_sample+n(.925), close.stream_sample)
    final = key(turn, close.stream_sample+n(1.25))
    assert (final.kind, final.value, final.state) == (Kind.SHORT, 37, State.ISS_CLOSE)
    gateway(turn, FQ_HELD, words[taking], taking, final.stream_sample+n(.925), final.stream_sample)
    assert turn.state == State.DOWN and turn.reason == 'close acknowledged'
    assert queue.tx_acked_bytes == 3


def test_w27_held_to_the_close_body_is_refused_not_silence():
    # VE3KPG-40 22:46Z 250.866-254.616: W27 to the 0x20 and each v37. Rows
    # 48/49: no v37 goes before X27, and every held word is a refusal.
    turn, _, copy = fq_held()
    gateway(turn, FQ_HELD, V27_AT, 'V27', copy.stream_sample+n(.925), copy.stream_sample)
    keyed = [key(turn, copy.stream_sample+n(1.25))]
    assert 'W27' in turn.expected_words()
    while turn.state != State.DOWN:
        last = keyed[-1]
        gateway(turn, FQ_HELD, 12041560, 'W27', last.stream_sample+n(.925), last.stream_sample)
        due = last.stream_sample+n(1.25)
        turn.silence(due-turn.lead)
        if turn.state != State.DOWN:
            keyed.append(key(turn, due))
    assert [(p.kind, p.status) for p in keyed] == [(Kind.BODY, 0x22)]*len(keyed)
    assert turn.reason == 'close refused' and len(keyed) == 8


# VE3KPG-80 12-18 05:42Z: our 151.189 request, VE3KPG's Y27 + 0x40 counter,
# our FQ counter body, the 0x40 request keyed behind two missed slots, and
# the X27 to the FQ read after it.
Z_REQUEST, Z_COUNTER, Z_FQ, Z_STALE, Z_X27 = 7257058, 7301465, 7345865, 7525865, 7390247
Z_ASK = 7990218


def test_z27_to_our_last_packet_holds_the_close_until_the_peer_asks():
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    queue.on_host_data(b'FQ\r')
    turn._body(Z_REQUEST, 0x40, State.IRS_BREAKIN)
    turn.keyed()
    heard(turn, Z27_HELD, Z_COUNTER, 'word')
    heard(turn, Z27_HELD, Z_COUNTER, 'body', 'enriched')
    fq = turn.arm(Z_FQ, now=Z_FQ-turn.lead)
    assert (fq.kind, fq.payload) == (Kind.BODY, b'FQ\r')
    turn.keyed()
    turn._next = Proposal(Kind.BODY, Z_STALE, status=0x40, state=State.IRS_BREAKIN,
                          purpose='counter-request')
    turn.keyed()
    heard(turn, Z27_HELD, Z_X27, 'word', 'new')
    assert queue.tx_acked_bytes == 3 and turn.state == State.ISS_HOLD
    mail_done(turn, row(Z27_HELD, Z_X27, 'word', 'new')['received_at_sample'])
    assert turn.close_held
    answers = [r for r in probe(Z27_HELD)['heard']
               if r['kind'] == 'word' and not r['provisional'] and r['outcome'] != 'extended'
               and Z_STALE < r['onset_sample'] < Z_ASK]
    assert {r['word'] for r in answers} == {'Z27'}
    keyed = hold(turn, Z27_HELD, sorted({r['onset_sample'] for r in answers}), 'Z27',
                 Z_ASK-n(.3))
    assert len(keyed) > 3 and turn.close_held
    assert not [p for p in keyed if p.state == State.ISS_CLOSE]
    # VE3KPG's 166.463 Y27 + body takes the turn. Row 47: its answer slot
    # holds the receiver's Y27 + 0x20.
    ask = row(Z27_HELD, Z_ASK, 'body', 'enriched')
    for reg in (registration(row(Z27_HELD, Z_ASK, 'word')), registration(ask)):
        turn.observe(replace(reg, responds_to=None), now=ask['received_at_sample'])
    close = turn.decide(Z_ASK+n(.925)-turn.lead)
    assert (close.kind, close.status, close.state, close.stream_sample) == (
        Kind.BODY, 0x20, State.ISS_CLOSE, Z_ASK+n(.925))
    assert not turn.close_held


# VE3KPG-40 12-19 16:45Z: FF counter at 145.266, our FQ, X27, the fill, and
# VE3KPG's Y27 + body at 148.366.
T_REQUEST, T_FF, T_FQ, T_X27, T_FILL, T_ASK = 6928369, 6972763, 7017163, 7061583, 7077163, 7121580


@pytest.mark.parametrize('finished', [False, True])
def test_y27_request_to_the_fill_keeps_its_answer_or_draws_the_receiver_close(finished):
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425, prekey_lead=.079, managed_application=True)
    turn._opening = False
    turn._body(T_REQUEST, 0x40, State.IRS_BREAKIN)
    turn.keyed()
    heard(turn, FQ_TAKEN, T_FF, 'word')
    heard(turn, FQ_TAKEN, T_FF, 'body', 'enriched')
    queue.on_host_data(b'FQ\r')
    fq = turn.arm(T_FQ, now=T_FQ-turn.lead)
    assert (fq.kind, fq.payload) == (Kind.BODY, b'FQ\r')
    turn.keyed()
    early = heard(turn, FQ_TAKEN, T_X27-21, 'word', 'new')
    fill = turn.arm(T_FILL, now=T_FILL-turn.lead)
    assert (fill.payload, fill.status & 0x40, fill.purpose) == (b'', 0x40, 'fill')
    turn.keyed()
    heard(turn, FQ_TAKEN, T_X27, 'word', replaced=early.observation)
    assert queue.tx_acked_bytes == 3
    if finished:
        mail_done(turn, T_FILL+n(.5))
        assert turn.close_held
    early = heard(turn, FQ_TAKEN, T_ASK, 'word', 'new')
    heard(turn, FQ_TAKEN, T_ASK, 'word', replaced=early.observation)
    heard(turn, FQ_TAKEN, T_ASK, 'body', 'enriched')
    answer = turn.decide(T_ASK+n(.925)-turn.lead)
    assert answer.stream_sample == T_ASK+n(.925) == 7165980
    if finished:
        assert (answer.kind, answer.status, answer.state) == (Kind.BODY, 0x20, State.ISS_CLOSE)
    else:
        # The flight's own key: X27 to VE3KPG's body.
        assert (answer.kind, answer.word) == (Kind.WORD, 'X27')
