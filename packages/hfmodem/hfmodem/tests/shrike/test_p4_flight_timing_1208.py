# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The turn machine at the defaults that fly, in the order a flight reads a
word: a provisional read, the key, then the whole word."""
import pytest

from hfmodem.shrike.arq import PactorArq
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.shrike.p4observation import Kind, Observation, Registered
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.shrike.p4turn import ANSWER_S, LONG_ANSWER_S, P4Turn, State
from hfmodem.tests.shrike.test_p4_client_turn_1125 import STOCK, at, client, hear
from hfmodem.tests.shrike.test_p4_offered_turn_1128 import offered
from hfmodem.tests.shrike.test_p4_part_a_1011 import packet
from hfmodem.tests.shrike.test_p4turn import FS, IO, body, machine, word

FLYING = dict(answer_offset=ANSWER_S, long_answer_offset=LONG_ANSWER_S)
# The driver's word waveform and its 100 ms turnaround search bound.
WORD_N, SEARCH_N = 11709, FS // 10


def test_the_defaults_answer_at_925_and_3425_ms():
    assert (ANSWER_S, LONG_ANSWER_S) == (.925, 3.425)
    turn = P4Turn(P4Outbox(PactorArq(IO())), P4Host())
    assert (turn.t[Kind.SHORT], turn.t[Kind.LONG]) == (ANSWER_S, LONG_ANSWER_S)


@pytest.mark.parametrize('status', [0x01, 0x02])
def test_a_word_to_a_long_passes_the_drivers_span_check_at_the_flying_offset(status):
    """k0003 1464.688, 1468.111, 1468.437: the word starts 3.423 s behind the
    long and ends 82 ms ahead of the next one."""
    m, _, rx = client(**FLYING)
    onset = at(20)
    hear(m, rx, packet(onset, Kind.LONG, status, b'mail'.ljust(40, b'\x1e')).observation)
    p = m.decide(onset + at(LONG_ANSWER_S) - m.lead)
    assert p is not None and (p.kind, p.stream_sample) == (Kind.WORD, onset + at(LONG_ANSWER_S))
    assert m.can_key(p)
    assert m.peer_span_fits(p, WORD_N, SEARCH_N)
    assert not m.peer_span_fits(p, WORD_N + at(.010), SEARCH_N)


def short(onset, value, header='A'):
    return Observation(Kind.SHORT, FS, 0, onset, onset, .76, 0, .9, value=value, header=header,
                       walsh_peak=64)


def answer_short(m, rx, obs):
    hear(m, rx, obs)
    p = m.decide(obs.stream_sample + at(ANSWER_S) - m.lead)
    assert p is not None and p.kind == Kind.WORD and m.can_key(p)
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, p.stream_sample, .244))
    return p.word


def test_an_unread_short_value_draws_the_changed_word_and_is_logged():
    """A short whose value went unread announces nothing we know of: it draws
    the plain word the register is not, its header-B copy too (S1 110.800 V27
    after X27, 112.050 X27 after V27)."""
    m, _, rx = client(**FLYING)
    onset = at(20)
    words = [answer_short(m, rx, short(onset, None)),
             answer_short(m, rx, short(onset + at(1.25), None, 'B')),
             answer_short(m, rx, short(onset + at(2.5), None)),
             answer_short(m, rx, short(onset + at(3.75), 60))]
    assert words == ['X27', 'V27', 'X27', 'U27']
    events = [e for e in m.link_events if e['event'] == 'unmeasured-peer-ack']
    assert [(e['header'], e['word']) for e in events] == [('A', 'X27'), ('B', 'V27'), ('A', 'X27')]


@pytest.mark.parametrize('register', ['V27', 'X27', 'U27'])
def test_an_unread_short_value_draws_the_plain_word_the_register_is_not(register):
    m, _, _ = client(**FLYING)
    m._register = register
    assert m._short_word(short(at(20), None)) == ('V27' if register == 'X27' else 'X27')


def test_the_first_short_after_a_body_we_answered_x27_draws_v27():
    """A new packet never draws the word keyed last; a stock sender takes the
    same word as a request to send again. S2 3.112: v10 after X27 draws V27.
    Nothing waits to go: with bytes queued, v13 draws our request instead
    (WS8EOC-40 12-12 14:33Z)."""
    m, _ = machine(role='irs', data='body', prekey_lead=.025, **{**STOCK, **FLYING})
    m.first_body = False
    rx = P4Receiver(FS, admitted=True, breakin=True)
    onset = at(20)
    hear(m, rx, word('Y27', onset, extent=.8, responds_to=None).observation)
    hear(m, rx, body(onset, b'FS YY\r'.ljust(31, b'\x1e'), 0x00).observation)
    p = m.decide(onset + at(ANSWER_S) - m.lead)
    assert p.word == 'X27'
    m.keyed(p.stream_sample)
    rx.note_emission(Emission(Kind.WORD, Role.IRS, p.stream_sample, .244))
    assert answer_short(m, rx, short(onset + at(1.25), 13)) == 'V27'
    assert answer_short(m, rx, short(onset + at(2.5), 60)) == 'U27'


def test_v53_outside_the_step_down_answer_still_draws_u27():
    m, _, _ = client(**FLYING)
    assert m._short_word(short(at(20), 53)) == 'U27'


def keyed_on_a_provisional_grant():
    m, a, rx, request = offered(Kind.NORMAL, **FLYING)
    onset = request.stream_sample + at(.925)
    heard = word('V27', onset, partial=True, responds_to=request.stream_sample)
    m.observe(heard, now=onset + at(.215))
    v13 = m.decide(request.stream_sample + at(1.25) - m.lead)
    assert (v13.kind, v13.value, v13.stream_sample) == (
        Kind.SHORT, 13, request.stream_sample + at(1.25))
    assert m.can_key(v13)
    m.keyed(v13.stream_sample)
    rx.note_emission(Emission(Kind.SHORT, Role.ISS, v13.stream_sample, .76))
    return m, a, rx, onset, heard, v13


@pytest.mark.parametrize('resolved,outcome', [
    ('X27', Registered.CONTRADICTED), ('V27', Registered.EXPIRED)])
def test_a_grant_withdrawn_after_v13_keyed_keeps_the_turn_and_keys_v13_again(resolved, outcome):
    """A stock sender whose v13 draws no X27 keys it again on header B, on its
    raster (k0003 1526.161-1528.661)."""
    m, a, rx, onset, heard, v13 = keyed_on_a_provisional_grant()
    queued = a._buffer_raw
    m.observe(word(resolved, onset, outcome=outcome, replaced=heard.observation,
                   answered=v13.stream_sample, extent=.245, responds_to=heard.responds_to),
              now=v13.stream_sample + at(.01))
    assert m.state == State.ISS_LADDER and m.index == 0
    # The request was empty, so neither word takes any bytes.
    assert a.tx_acked_bytes == 0 and a._buffer_raw == queued
    due = v13.stream_sample + at(1.25)
    m.silence(due - m.lead, answer_due=due)
    again = m.decide(due - m.lead)
    assert again is not None and (again.kind, again.value, again.header, again.stream_sample) == (
        Kind.SHORT, 13, 'B', due)
    assert m.can_key(again)
    m.keyed(again.stream_sample)
    # The changed word to the repeat moves the ladder on.
    m.observe(word('V27' if resolved == 'X27' else 'X27', again.stream_sample + at(.925), extent=.245,
                   responds_to=again.stream_sample), now=again.stream_sample + at(1.2))
    v60 = m.decide(again.stream_sample + at(1.25) - m.lead)
    assert (v60.kind, v60.value, v60.stream_sample) == (
        Kind.SHORT, 60, again.stream_sample + at(1.25))


def test_a_grant_confirmed_after_v13_keyed_changes_nothing():
    m, a, rx, onset, heard, v13 = keyed_on_a_provisional_grant()
    m.observe(word('V27', onset, outcome=Registered.CONFIRMED, replaced=heard.observation,
                   answered=v13.stream_sample, extent=.245, responds_to=None),
              now=v13.stream_sample + at(.01))
    assert m.state == State.ISS_LADDER and m.index == 0 and m.last == v13
    assert not [e for e in m.link_events if e['event'] == 'turn-withdrawn']
