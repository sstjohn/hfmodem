# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Stock twins: one recorded station is the peer, our turn machine is the other.

Three recordings hold both ends of a stock PACTOR-4 link: k0003 (a caller
working N9VC, 2026-09-25 00:33Z), S2 (two stations on 80 m, 2026-11-28
04:52Z) and S1 (VA3ZTF calling VE3KPG, 2026-10-02 22:17Z). A twin hears one
station's emissions at their recorded onsets, holds the other station's bytes,
and what it keys is compared with what that station keyed.

The machine is built as `--p4-mail` builds it. The settings a test varies are
keyword arguments of `twin`, so a default that changes flips the test without
a rewrite; each strict xfail names the departure its fix removes."""
from dataclasses import dataclass
from functools import cache
from inspect import signature
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hfmodem.shrike import arq, p4frame
from hfmodem.shrike.p4host import P4Host, P4Outbox
from hfmodem.shrike.p4observation import Kind, Observation
from hfmodem.shrike.p4receiver import Emission, P4Receiver, Role
from hfmodem.shrike.p4turn import P4Turn, State
from hfmodem.tests.evidence import require_input
from hfmodem.tests.shrike.test_p4turn import FS, IO, word

FIXTURES = require_input(Path(__file__).parent / 'fixtures' / 'p4-reference-twins' / 'k0003.json',
                         allow_module_level=True).parent
FILL = b'\x1e'
STEP = FS // 200
# The driver's admission allowance: its 100 ms word-turnaround search bound.
SEARCH = FS // 10
# When a packet is in hand: its last symbol, as the receiver registers it.
READ_S = {'word': .245, 'short': .76, 'body': .80, 'normal': .81, 'long': 3.29}
AIR_S = {Kind.WORD: .244, Kind.SHORT: .76, Kind.BODY: .796, Kind.NORMAL: .81, Kind.LONG: 3.28}
# In flight the first 22 symbols name a word. The driver holds the decision
# for the whole word where data rides on it; elsewhere the whole word lands
# after the key 0.325 s behind its onset has been decided, 25 ms ahead of it.
PARTIAL_S, HELD_S, WHOLE_S = .215, .25, .305
LONG_TAGS = {'robust': dict(speedlevel='3'), 'sf8': dict(speedlevel='SL4-long', sf8=True),
             'normal': dict(speedlevel='SL5-long')}


@cache
def tape(name):
    return json.loads((FIXTURES / f'{name}.json').read_text())


@cache
def mail_preset():
    from hfmodem.tests.shrike.test_p4_arm_replay_1112 import preset
    accepted = signature(P4Turn).parameters
    return {name[3:]: value for name, value in preset().items() if name[3:] in accepted}


@dataclass(frozen=True)
class Key:
    t: float
    kind: str
    word: str | None = None
    value: int | None = None
    header: str | None = None
    status: int | None = None
    payload: bytes = b''
    form: int | None = None

    @property
    def text(self):
        return self.payload.rstrip(FILL)

    def __str__(self):
        what = (self.word or 'word' if self.kind == 'word' else f'v{self.value}/{self.header}'
                if self.kind == 'short' else f'{self.kind} unread' if self.status is None
                else f'{self.kind} 0x{self.status:02x} {self.text!r}')
        return f'{self.t:.3f} {what}'


def recorded(name, us, start, end, *, peer=False):
    """What `us` (or its peer) keyed on the tape, as the twin's keys are written."""
    return [Key(r['t'], r['kind'], r.get('word') if r['kind'] == 'word' else None,
                r.get('value'), r.get('header'), r.get('status'),
                bytes.fromhex(r.get('payload_hex', '')))
            for r in tape(name) if (r['side'] == us) != peer and start <= r['t'] <= end]


def field(name, t):
    return bytes.fromhex(next(r for r in tape(name) if r['t'] == t)['payload_hex'])


def packet(kind, at, status, data, **tags):
    frame = p4frame.decode_field(p4frame.encode_field(data, p4frame.Status.from_byte(status)),
                                 data_bytes=len(data))
    assert frame is not None and frame.data == data
    return Observation(kind, FS, 0, at, at, AIR_S[kind], 0, .9, frame=frame, **tags)


class Keys(list):
    """What a twin keyed, and the slots its driver refused."""
    def __init__(self):
        super().__init__()
        self.refused, self.events = [], []
        self.stock, self.choices = [], []


def twin(name, us, start, end, *, holding=b'', role='irs', assume=None, prime=None, host=None,
         flight=False, late=False, stock_counters=(), **knobs):
    """Play `us` over [start, end] of a tape; return what the machine keyed.

    The peer's rows are heard at their recorded onsets, each when its last
    symbol is in. `assume` names what an unread peer row is taken to be;
    `holding` is our bytes, or {tape time: bytes} as the application queues
    them; `prime` puts the machine where the tape finds the station.

    Under `flight` a word is in hand as the station reads it on the air: a
    provisional read while it is still being sent, and the whole word only
    after the next slot's key has been decided, unless the driver holds that
    decision for it. Under `late` it holds none: the key leads the slot by
    more than the 80 ms the word ends ahead of it."""
    link = arq.PactorArq(IO())
    link.state = arq.State.CONNECTED
    queue = sorted(({start: holding} if isinstance(holding, bytes) else holding).items())
    m = P4Turn(P4Outbox(link), P4Host(host), role=role, managed_application=True,
               prekey_lead=.025, **{**mail_preset(), **knobs})
    m.first_body = False
    rx = P4Receiver(FS, admitted=True, breakin=True)
    origin = start - 2.
    at = lambda t: round((t - origin) * FS)
    peer = [{**r, **(assume or {}).get(r['t'], {})} for r in tape(name)
            if r['side'] != us and start <= r['t'] <= end]
    onsets = [at(r['t']) for r in peer]
    heard = []
    for r in peer:
        onset, kind = at(r['t']), r['kind']
        read = onset + round(READ_S.get(kind, 0) * FS)
        payload = bytes.fromhex(r.get('payload_hex', ''))
        if kind == 'word' and r.get('word'):
            whole = word(r['word'], onset, extent=.245, responds_to=None).observation
            if flight:
                heard.append((onset + round(PARTIAL_S * FS),
                              word(r['word'], onset, partial=True, responds_to=None).observation,
                              whole))
            else:
                heard.append((read, whole))
        elif kind == 'short' and r.get('value') is not None:
            heard.append((read, Observation(Kind.SHORT, FS, 0, onset, onset, .76, 0, .9,
                                            value=r['value'], header=r['header'], walsh_peak=64)))
        elif kind == 'body':
            heard.append((onset + FS // 4,
                          word('Y27', onset, extent=.8, responds_to=None).observation))
            if r.get('status') is not None:
                heard.append((read, packet(Kind.BODY, onset, r['status'], payload, after=onset)))
        elif kind == 'normal':
            heard.append((read, packet(Kind.NORMAL, onset, r['status'], payload)
                          if r.get('status') is not None else
                          Observation(Kind.NORMAL, FS, 0, onset, onset, .81, 0, .9, lattice=.8)))
        elif kind == 'long':
            tags = LONG_TAGS[r.get('form', 'robust')]
            heard.append((read, packet(Kind.LONG, onset, r['status'], payload, **tags)
                          if r.get('status') is not None else
                          Observation(Kind.LONG, FS, 0, onset, onset, 3.28, 0, .9, **tags)))
    heard.sort(key=lambda entry: entry[0])
    keys = Keys()
    counters = [k for k in recorded(name, us, start, end) if k.t in stock_counters]
    assert len(counters) == len(stock_counters)
    keys.events = m.link_events
    if prime is not None:
        link.on_host_data(queue.pop(0)[1])
        prime(m, at(start))
    for now in range(at(start), at(end) + STEP, STEP):
        while queue and at(queue[0][0]) <= now:
            link.on_host_data(queue.pop(0)[1])
        while heard and heard[0][0] <= now:
            _, obs, *whole = heard.pop(0)
            if whole:
                # As `_p4_word_confirmation_end` holds the decision.
                held = not late and (m._requesting() or m._data_packet is not None or m.offers_turn()
                                     or m.state == State.ISS_HOLD or m.state == State.ISS_LADDER
                                     and m.index == len(m.ladder) - 1)
                heard.append((obs.stream_sample + round((HELD_S if held else WHOLE_S) * FS),
                              whole[0]))
                heard.sort(key=lambda entry: entry[0])
            m.observe(rx.register(obs), now=now)
        p = m.decide(now)
        last = m.last.stream_sample if m.last is not None else None
        # A slot is silent only when the peer has keyed nothing since our last
        # emission; the tape's carrier is on the air whether or not we read it.
        if p is None and last is not None and not any(last < o <= now + m.lead for o in onsets):
            due = m.next_raster(now - STEP)
            if due - m.lead <= now:
                m.silence(now, answer_due=due)
                p = m.decide(now)
        if p is None or now < p.stream_sample - m.lead:
            continue
        stock = next((k for k in counters if abs(at(k.t) - p.stream_sample) <= FS // 100), None)
        if stock is not None:
            # Row 22: k0003 chose counters at 1472.786/1481.811; our
            # empty-queue choice remains V27 (S2 112.733/119.910,
            # K4MSU 05:28Z). The suffix belongs to the recorded counter.
            assert (p.kind, p.word, p.purpose) == (Kind.WORD, 'V27', 'peer-grant')
            assert not m._bytes_waiting()
            row = next(r for r in tape(name) if r['t'] == stock.t)
            assert stock.kind == 'body' and row['word'] == 'Y27'
            if row['read']:
                assert (stock.status, stock.payload) == (0x40, FILL * 31)
            else:
                # k0003 1472.786 has a Y27 head but no checked field;
                # row 28's counter state uses the same explicit assumption
                # as N9VC's peer replay, not a claim of a CRC on this body.
                assert stock.t == 1472.786 and stock.status is None
            keys.choices.append(Key(round(p.stream_sample / FS + origin, 4), 'word', p.word))
            m._awaiting_peer_turn = False
            m._peer_grant_request = None
            m._body(at(stock.t), 0x40, State.ISS_GRANT)
            p = m._next
            counters.remove(stock)
        if p.stream_sample < now or not m.can_key(p):
            keys.refused.append((round(p.stream_sample / FS + origin, 3), 'deadline'))
            m.refused('deadline', now=now)
            continue
        if not m.peer_span_fits(p, round(AIR_S[p.kind] * FS), SEARCH):
            keys.refused.append((round(p.stream_sample / FS + origin, 3), 'peer protected span'))
            acquisition = m.watch_acquisition(p)
            m.refused('peer protected span', now=now)
            if acquisition:
                m._break_in(m.breakin_due(now))
            continue
        train_root = m.train_root_for(p)
        sent = m.keyed(p.stream_sample)
        answer = sent.kind == Kind.WORD and sent.state != State.IRS_BREAKIN
        rx.note_emission(Emission(
            sent.kind, Role.IRS if answer or sent.purpose in ('close-grant', 'close-request')
            else Role.ISS, sent.stream_sample, AIR_S[sent.kind],
            packet_reply=sent.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG)
            and sent.state != State.ISS_CLOSE,
            train=train_root is not None,
            train_root=train_root if train_root != sent.stream_sample else None,
            train_words=frozenset(('X27', 'T27', 'W27', 'Z27', 'Y27', 'V27'))
            if sent.kind == Kind.BODY and train_root is not None and m._turn_body_v27_open()
            else None,
            accepted_target=sent.accepted_target, current_slot=sent.current_slot,
            current_slot_accepted=sent.current_slot_accepted,
            close_grant=sent.purpose == 'close-grant' and sent.kind == Kind.BODY),
            peer_request=sent.current_slot if sent.purpose == 'peer-grant' else None)
        packet_like = sent.kind in (Kind.BODY, Kind.NORMAL, Kind.LONG)
        if stock is not None:
            keys.stock.append(stock)
            continue
        keys.append(Key(round(sent.stream_sample / FS + origin, 4), sent.kind.value, sent.word,
                        sent.value, sent.header if sent.kind == Kind.SHORT else None,
                        sent.status if packet_like else None, sent.payload,
                        sent.level))
    assert not counters
    return keys


IDLE_BODY = dict(status=0x40, payload_hex='1e' * 31)
IDLE_NORMAL = dict(status=0x40, payload_hex='1e' * 40)
CLOSE_BODY = dict(status=0x20, payload_hex='1e' * 31)
UNREAD = dict(status=None)
# The caller's first long was not read on the tape; its 38 bytes between the
# body's 31 and the c3 long's first are stand-ins, as are the bytes queued
# behind its second turn's first long.
CALLER_FIRST = field('k0003', 1460.937) + b'?' * 38 + field('k0003', 1468.437).rstrip(FILL)
CALLER_SECOND = field('k0003', 1491.487) + b'?' * 200
GREETING = field('s1-1002', 89.5989) + field('s1-1002', 95.849).rstrip(FILL)

# Where data follows the tape's empty request, its bytes are queued just behind it.
SCENARIOS = {
    # k0003 1456.911-1491.6, the caller: N9VC's SID, offer and grant, our SID
    # and proposal, N9VC's FS, its idle turn, then our second turn.
    'caller': dict(name='k0003', us='C', start=1456.911, end=1491.6, aligned=1469.,
                   holding={1459.3: CALLER_FIRST, 1486.: CALLER_SECOND},
                   stock_counters=(1472.786,)),
    # k0003 1468.437-1491.3, N9VC: the caller's last long, our FS turn, our
    # idle turn. The caller's body at 1472.786 has no CRC on the tape; it sits
    # where N9VC's own idle-body grants do (1460.011, 1481.811, 1534.261).
    'n9vc': dict(name='k0003', us='N', start=1468.437, end=1491.3, aligned=1477.6,
                 holding={1472.1: b'FS YY\r'}, assume={1472.786: IDLE_BODY},
                 stock_counters=(1481.811,)),
    'n9vc-idle': dict(name='k0003', us='N', start=1480.887, end=1491.3),
    'n9vc-idle-late-bytes': dict(name='k0003', us='N', start=1480.887, end=1491.3,
                                 holding={1484.5: b'FF\r'}),
    # Rows 18/20 retain the announced idle ending; no stock tape fixes
    # the application enqueue time of these late FF bytes.
    'n9vc-late-bytes': dict(name='k0003', us='N', start=1468.437, end=1491.3,
                            holding={1472.1: b'FS YY\r', 1484.5: b'FF\r'},
                            assume={1472.786: IDLE_BODY}, stock_counters=(1481.811,)),
    'caller-close': dict(name='k0003', us='C', start=1527.411, end=1541.5),
    's2-a': dict(name='s2-1128', us='A', start=108.38, end=122.6, aligned=116.,
                 holding={112.1: b'FQ\r'}),
    # A's word at 108.020 is seen but not named, 30 ms early by envelope; B's
    # long follows it as A's own long follows U27 at 115.233.
    's2-b': dict(name='s2-1128', us='B', start=101.21, end=119.1, aligned=108.6,
                 holding={104.9: b'FF\r'},
                 assume={108.02: dict(word='U27', t=108.053)}),
    # A's normal short at 6.840 has no CRC; it ends A's 12, 11, 10, 9 run as
    # N9VC's 0x40 idle normal ends its own (k0003 1488.061).
    's2-b-open': dict(name='s2-1128', us='B', start=6.84, end=13., holding=b'FS YYYY\r',
                      assume={6.84: IDLE_NORMAL}),
    's2-b-longs': dict(name='s2-1128', us='B', start=82.47, end=93.5),
    # VE3KPG keyed its c1 normal bit-identical after X27, then Z27 came: the
    # caller had read neither copy, and the twin hears both unread.
    'va3ztf': dict(name='s1-1002', us='VA3ZTF', start=89.5989, end=99.55,
                   assume={90.85: UNREAD, 92.1: UNREAD}),
    've3kpg': dict(name='s1-1002', us='VE3KPG', start=89.5989, end=99.75, holding=GREETING,
                   role='iss', prime=lambda m, at: m._begin_data_turn(at)),
    # VA3ZTF's body at 114.230 has no CRC; v37 follows it as it follows
    # N9VC's 0x20 body (k0003 1539.212, 1540.461).
    've3kpg-close': dict(name='s1-1002', us='VE3KPG', start=114.2298, end=116.6,
                         assume={114.2298: CLOSE_BODY}),
}
ARMS = {
    'preset': {},
    'body-data': dict(data='body'),
    'flight': dict(flight=True),
    'late': dict(flight=True, late=True),
}


@cache
def play(scenario, arm='preset'):
    spec = {k: v for k, v in SCENARIOS[scenario].items() if k != 'aligned'}
    return twin(**spec, **ARMS[arm])


def on_tape(scenario, t, *, peer=False):
    spec = SCENARIOS[scenario]
    return next(k for k in recorded(spec['name'], spec['us'], t - .001, t + .001, peer=peer))


def slot(keys, t):
    """Our key in the slot the tape's station keyed at `t`."""
    return next((k for k in keys if abs(k.t - t) <= .1), None)


def reply(keys, t, *, long=False):
    """Our key in the answer slot of the peer's emission at `t`."""
    low, high = (3.3, 3.5) if long else (.85, 1.)
    return next((k for k in keys if low <= k.t - t <= high), None)


def following(keys, key, n=1):
    i = keys.index(key)
    return keys[i + 1:i + 1 + n]


def departs(reason):
    return pytest.mark.xfail(strict=True, reason=reason)


# Where the driver holds no decision, the key stands on the provisional read.
flown = pytest.mark.parametrize('arm', ('preset', 'flight', 'late'))


def cases(*rows):
    return [pytest.param(*values, marks=departs(reason) if reason else (),
                         id='-'.join(str(v) for v in values))
            for *values, reason in rows]


def intervals(scenario, arm):
    """Each key on the stretch where twin and tape share a grid, with our
    previous key and the peer packet it answers, if one came between."""
    spec = SCENARIOS[scenario]
    keys = [k for k in play(scenario, arm) if k.t <= spec['aligned']]
    packets = [p for p in recorded(spec['name'], spec['us'], spec['start'], spec['aligned'],
                                   peer=True) if p.kind != 'word']
    for previous, key in zip([None, *keys], keys):
        since = previous.t if previous else spec['start'] - 1
        answered = [p for p in packets if since < p.t < key.t]
        yield key, previous, answered[-1] if answered else None


SENDERS = ('caller', 'n9vc', 's2-a', 's2-b')


@pytest.mark.parametrize('scenario', SENDERS)
@flown
def test_packets_of_our_turn_follow_our_previous_packet_by_one_cycle(scenario, arm):
    ours = [(key, key.t - previous.t, 3.75 if previous.kind == 'long' else 1.25)
            for key, previous, answered in intervals(scenario, arm)
            if previous and not answered and key.kind != 'word']
    assert ours
    assert not [f'{key} +{gap:.3f}' for key, gap, cycle in ours if abs(gap - cycle) > .005]


@pytest.mark.parametrize('scenario', SENDERS)
@flown
def test_answers_key_925_ms_after_a_short_packet_and_3425_after_a_long(scenario, arm):
    answers = [(key, key.t - answered.t, 3.425 if answered.kind == 'long' else .925)
               for key, _, answered in intervals(scenario, arm) if answered]
    assert answers
    assert not [f'{key} +{gap:.3f}' for key, gap, nominal in answers if abs(gap - nominal) > .010]


@pytest.mark.parametrize('scenario', SENDERS)
@flown
def test_every_slot_the_tapes_station_keyed_is_keyed(scenario, arm):
    """The long behind U27 to v60 keys 1.25 s after the v60 (k0003 1476.211,
    1477.460; S2 107.130, 108.380), whenever the whole word is in hand."""
    spec = SCENARIOS[scenario]
    keys = play(scenario, arm)
    empty = [str(k) for k in recorded(spec['name'], spec['us'], spec['start'], spec['aligned'])
             if slot(keys, k.t) is None]
    assert not empty


@pytest.mark.parametrize('scenario', SCENARIOS)
@flown
def test_no_slot_is_refused_for_the_senders_next_packet(scenario, arm):
    """A word 3.425 s behind a long ends 76-86 ms ahead of the sender's next
    (k0003 1468.111 and 1468.437), inside the driver's 100 ms allowance."""
    assert not [r for r in play(scenario, arm).refused if r[1] == 'peer protected span']


@pytest.mark.parametrize('scenario,offer', [
    ('caller', 1458.161), ('caller', 1477.46), ('caller', 1488.061), ('n9vc', 1468.437),
    ('s2-a', 108.38), ('s2-b', 101.21)])
@flown
def test_an_offer_draws_y27_and_an_idle_body_in_the_answer_slot(scenario, offer, arm):
    # The caller's own body at k0003 1488.986 carries 31 bytes; ours is empty
    # and its bytes wait for the grant.
    long = on_tape(scenario, offer, peer=True).kind == 'long'
    got = reply(play(scenario, arm), offer, long=long)
    assert got is not None and (got.kind, got.status, got.text) == ('body', 0x40, b''), f'keyed {got}'


@pytest.mark.parametrize('scenario,asked', [('n9vc', 1480.887), ('caller', 1471.861)])
def test_a_body_request_is_answered_with_our_own_body(scenario, asked, arm='preset'):
    # Row 22, k0003 1472.786/1481.811: these are the other stock branch;
    # the following keys answer that recorded body, not our V27 choice.
    keys = play(scenario, arm)
    got = reply(keys.stock, asked)
    assert got is not None and got.kind == 'body', f'keyed {got}'
    assert got == reply(recorded('k0003', SCENARIOS[scenario]['us'], asked, asked + 1), asked)
    assert reply(keys.choices, asked).word == 'V27'


@pytest.mark.parametrize('scenario,asked', [('s2-a', 118.9825), ('s2-b', 111.812)])
def test_an_idle_body_after_our_turn_draws_v27_when_we_hold_nothing(scenario, asked):
    got, want = answered(scenario, 'preset', asked)
    assert got is not None and got.word == want.word == 'V27', f'keyed {got}, tape {want}'


# B asked for the turn the long offers with Y27 and a 0x40 body (S2 118.983).
def test_the_long_behind_our_grant_that_offers_the_turn_draws_our_request():
    got, want = answered('s2-b', 'preset', 115.56)
    assert (want.kind, want.status) == ('body', 0x40)
    assert got is not None and (got.kind, got.status, got.text) == ('body', 0x40, b''), f'keyed {got}'


@departs('granted by a 0x40 body with nothing to send we key V27, as the caller did at 1482.737; '
         'at 1535.188 it keyed a Y27 body whose field is unread on the tape, so whether it '
         'held bytes there is not known')
def test_the_body_grant_before_the_close_draws_the_tapes_body():
    got, want = answered('caller-close', 'preset', 1534.261)
    assert want.kind == 'body' and want.status is None
    assert got is not None and got.kind == 'body', f'keyed {got}'


def test_the_callers_second_turn_opens_with_v61_and_a_c1_long():
    keys = play('caller')
    short, long = (slot(keys, t) for t in (1490.237, 1491.487))
    want = on_tape('caller', 1491.487)
    assert want.status & 3 == 1
    assert short is not None and (short.kind, short.value) == ('short', 61), f'keyed {short}'
    assert long is not None and (long.kind, long.status & 3) == ('long', 1), f'keyed {long}'


TURNS = {'caller': (1460.937, 1464.688), 'n9vc': (1473.71, 1477.46), 's2-a': (111.812, 115.56),
         's2-b': (104.635, 108.38), 's2-b-open': (7.788, 12.77)}


def turn_body(scenario, arm):
    keys = play(scenario, arm)
    body = slot(keys, TURNS[scenario][0])
    assert body is not None and body.kind == 'body', f'keyed {body}'
    return keys, body


@flown
@pytest.mark.parametrize('scenario', TURNS)
def test_v27_to_our_body_draws_v13_in_the_next_cycle(scenario, arm):
    keys, body = turn_body(scenario, arm)
    after = following(keys, body)
    assert after and (after[0].kind, after[0].value) == ('short', 13), \
        f'keyed {[str(k) for k in after]}'
    assert abs(after[0].t - body.t - 1.25) <= .05


@flown
@pytest.mark.parametrize('scenario', TURNS)
def test_the_ladder_is_v13_v60_then_a_long_with_the_tapes_counter(scenario, arm):
    """X27 again to v60 keys it again (S2 10.282, 11.532)."""
    keys, body = turn_body(scenario, arm)
    spec = SCENARIOS[scenario]
    ladder = [(k.kind, k.value) for k in recorded(spec['name'], spec['us'], body.t + .5,
                                                  TURNS[scenario][1] + .1)]
    assert ladder[:2] == [('short', 13), ('short', 60)] and ladder[-1] == ('long', None)
    after = following(keys, body, len(ladder))
    assert [(k.kind, k.value) for k in after] == ladder, f'keyed {[str(k) for k in after]}'
    want = on_tape(scenario, TURNS[scenario][1])
    assert want.status is None or after[-1].status & 3 == want.status & 3 == 2
    assert abs(after[-1].t - after[-2].t - 1.25) <= .005


def test_x27_to_the_last_rung_keys_it_again_on_header_b():
    want = on_tape('s2-b-open', 11.532)
    got = slot(play('s2-b-open'), want.t)
    assert got is not None and (got.kind, got.value, got.header) == ('short', 60, 'B'), f'keyed {got}'


@flown
@pytest.mark.parametrize('scenario', ['n9vc', 'caller', 's2-b-open'])
def test_the_first_long_after_the_ladder_starts_at_the_turns_first_byte(scenario, arm):
    holding = SCENARIOS[scenario]['holding']
    turn = holding if isinstance(holding, bytes) else min(holding.items())[1]
    long = next((k for k in play(scenario, arm) if k.kind == 'long'), None)
    assert long is not None and long.payload.startswith(turn[:31]), f'keyed {long}'
    want = on_tape(scenario, TURNS[scenario][1])
    assert want.status is None or long.text == want.text


FINAL_BODY = ("a data body after a body grant is c0 0x00; N9VC's, holding all its bytes, "
              'is c0 0x40 (k0003 1473.710)')


@pytest.mark.parametrize('scenario', cases(
    ('caller', None), ('n9vc', FINAL_BODY)))
def test_the_data_body_after_a_body_grant_matches_the_tape(scenario, arm='preset'):
    want = on_tape(scenario, TURNS[scenario][0])
    got = slot(play(scenario, arm), want.t)
    assert got is not None and (got.kind, got.status, got.text) == ('body', want.status, want.text), \
        f'keyed {got}, tape {want}'


@flown
def test_the_callers_second_long_matches_the_tape(arm):
    want = on_tape('caller', 1468.437)
    got = slot(play('caller', arm), want.t)
    assert got is not None and (got.kind, got.status, got.text) == ('long', want.status, want.text), \
        f'keyed {got}, tape {want}'


@flown
def test_a_body_sent_again_in_the_long_after_the_ladder_is_delivered_once(arm):
    """k0003 1473.710, 1477.460: N9VC's `FS YY` body, v13, v60, then the same
    bytes from the first in its c2 long."""
    delivered = []
    host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    spec = {k: v for k, v in SCENARIOS['caller'].items() if k != 'aligned'}
    twin(**spec, host=host, **ARMS[arm])
    assert b''.join(delivered).count(b'FS YY\r') == 1


def answered(scenario, arm, t):
    """Our answer to the peer's emission at `t`, and the tape station's."""
    spec = SCENARIOS[scenario]
    long = on_tape(scenario, t, peer=True).kind == 'long'
    return (reply(play(scenario, arm), t, long=long),
            reply(recorded(spec['name'], spec['us'], t, t + 4), t, long=long))


AFTER_Z27 = ('the second unread normal short draws X27 again and the short behind it V27; VA3ZTF '
             'keyed Z27, then X27 (S1 93.030, 94.280)')
SHORTS = cases(
    ('caller', 1474.961, 13, 'X27', None), ('caller', 1476.211, 60, 'U27', None),
    ('caller', 1483.06, 13, 'X27', None), ('caller', 1484.31, 12, 'T27', None),
    ('caller', 1485.56, 11, 'X27', None), ('caller', 1486.81, 10, 'T27', None),
    ('n9vc', 1490.237, 61, 'U27', None), ('va3ztf', 93.35, 8, 'X27', AFTER_Z27),
    ('va3ztf', 94.6, 59, 'U27', None), ('caller-close', 1540.461, 37, 'V27', None),
    ('ve3kpg-close', 115.4796, 37, 'V27', None))


@pytest.mark.parametrize('scenario,t,value,word', SHORTS)
def test_a_peer_short_draws_the_tapes_word(scenario, t, value, word, arm='preset'):
    assert on_tape(scenario, t, peer=True).value == value
    got, want = answered(scenario, arm, t)
    assert want.word == word
    assert got is not None and got.word == word, f'keyed {got}, tape {want}'


@pytest.mark.parametrize('t,value,word', [(113.06, 13, 'X27'), (114.31, 60, 'U27')])
@flown
def test_shorts_behind_our_grant_draw_the_tapes_words(t, value, word, arm):
    """S2 113.060-115.233: its request granted, A keys v13 and v60, and B
    answers X27 and U27. The twin's grant is the 0x40 body N9VC keys."""
    assert on_tape('s2-b', t, peer=True).value == value
    got, want = answered('s2-b', arm, t)
    assert got is not None and got.word == want.word == word, f'keyed {got}, tape {want}'


@pytest.mark.parametrize('scenario,close,v37', [('caller-close', 1539.212, 1540.461),
                                                ('ve3kpg-close', 114.2298, 115.4796)])
@flown
def test_a_close_body_draws_x27_and_the_v37_behind_it_v27(scenario, close, v37, arm):
    """k0003 1540.140, 1541.387 and S1 115.150, 116.400."""
    for t, expected in ((close, 'X27'), (v37, 'V27')):
        got, want = answered(scenario, arm, t)
        assert got is not None and got.word == want.word == expected, f'keyed {got}, tape {want}'


def test_the_data_body_after_a_body_grant_draws_v27():
    got, want = answered('caller', 'preset', 1473.71)
    assert got is not None and got.word == want.word == 'V27', f'keyed {got}, tape {want}'


@pytest.mark.parametrize('scenario,packets', [
    ('caller', (1473.71, 1474.961, 1476.211)),
    ('caller', (1483.06, 1484.31, 1485.56, 1486.81)), ('va3ztf', (92.1, 93.35, 94.6)),
    ('s2-b-longs', (82.47, 86.21, 89.9618))])
@flown
def test_a_new_packet_never_draws_the_word_we_keyed_last(scenario, packets, arm):
    """The tape's station and the twin each change word at every new packet,
    whichever word either began on."""
    ours, tapes = zip(*([key.word for key in answered(scenario, arm, t)] for t in packets))
    assert all(a != b for a, b in zip(tapes, tapes[1:])), tapes
    assert all(a != b for a, b in zip(ours, ours[1:])), ours


@pytest.mark.parametrize('t,arm', cases(
    (82.47, 'preset', None),
    (86.21, 'preset', None),
    (89.9618, 'preset', None)))
def test_a_new_long_draws_the_tapes_word(t, arm):
    got, want = answered('s2-b-longs', arm, t)
    assert got is not None and got.word == want.word, f'keyed {got}, tape {want}'


@pytest.mark.parametrize('t,arm', cases(
    (90.85, 'preset', None),
    (92.1, 'preset', 'a second unread normal short draws our last word again; '
                     'VA3ZTF keyed Z27 (S1 93.030)')))
def test_an_unread_normal_short_draws_the_tapes_word(t, arm):
    got, want = answered('va3ztf', arm, t)
    assert got is not None and got.word == want.word, f'keyed {got}, tape {want}'


def sent(arm, t):
    want = on_tape('ve3kpg', t)
    return slot(play('ve3kpg', arm), want.t), want


@pytest.mark.parametrize('arm', ('preset', 'body-data'))
def test_x27_to_the_first_body_draws_a_c1_normal_short(arm):
    got, want = sent(arm, 90.85)
    assert got is not None and (got.kind, got.status, got.text) == ('normal', 1, want.text), \
        f'keyed {got}, tape {want}'


def test_a_second_x27_does_not_ack_the_normal_short():
    got, want = sent('body-data', 92.1)
    assert got is not None and (got.kind, got.status, got.text) == ('normal', 1, want.text), \
        f'keyed {got}, tape {want}'


@pytest.mark.parametrize('t,value', [(93.35, 8), (94.6, 59)])
def test_z27_to_our_normal_short_draws_the_step_down_shorts(t, value):
    got, want = sent('body-data', t)
    assert want.value == value
    assert got is not None and (got.kind, got.value) == ('short', value), f'keyed {got}, tape {want}'


def test_the_step_down_long_is_sf8_with_the_refused_bytes():
    got, want = sent('body-data', 95.849)
    refused = on_tape('ve3kpg', 90.85).payload
    assert got is not None and (got.kind, got.form, got.status & 3) == ('long', 4, want.status & 3), \
        f'keyed {got}, tape {want}'
    assert got.payload.startswith(refused) and got.text == want.text


def test_z27_to_our_normal_short_does_not_close():
    keys = play('ve3kpg', 'body-data')
    assert not [str(k) for k in keys if k.status == 0x20 or k.value == 37]
    # Our long at 95.849 is the last of the queue and offers the turn; its
    # plain answer leaves us the idle rungs after it (k0003 1482.737).
    assert [k for k in keys if k.kind == 'long' and abs(k.t - 95.849) <= .1]


@pytest.mark.parametrize('scenario', ['n9vc', 'n9vc-idle', 'n9vc-idle-late-bytes'])
@flown
def test_an_idle_turn_walks_v13_v12_v11_v10(scenario, arm):
    """V27 to our idle body ends 78 ms before v13 (k0003 1482.737, 1483.060)."""
    keys = play(scenario, arm)
    got = [slot(keys, t) for t in (1483.06, 1484.31, 1485.56, 1486.81)]
    assert [(k.kind, k.value) for k in got if k] == [('short', v) for v in (13, 12, 11, 10)], \
        f'keyed {[str(k) for k in got]}'


@flown
def test_an_idle_turn_ends_with_a_c0_0x40_normal_short(arm):
    """T27 to v10 ends 79 ms before the hand-back (k0003 1487.737, 1488.061)."""
    want = on_tape('n9vc', 1488.061)
    got = slot(play('n9vc', arm), want.t)
    assert got is not None and (got.kind, got.status, got.text) == ('normal', 0x40, b''), \
        f'keyed {got}, tape {want}'
    assert abs(got.t - want.t) <= .005


@pytest.mark.parametrize('scenario', ['n9vc-late-bytes', 'n9vc-idle-late-bytes'])
@flown
def test_bytes_queued_during_the_idle_ladder_wait_behind_the_hand_back(scenario, arm):
    """After v10 comes the 0x40 normal short (k0003 1488.061) and no long the
    ladder never announced; the bytes go when the turn is next ours."""
    keys = play(scenario, arm)
    assert [(k.kind, k.value) for t in (1483.06, 1484.31, 1485.56, 1486.81)
            if (k := slot(keys, t))] == [('short', v) for v in (13, 12, 11, 10)]
    after = [k for k in keys if k.t > 1487.]
    assert after and (after[0].kind, after[0].status, after[0].text) == ('normal', 0x40, b''), \
        f'keyed {[str(k) for k in after]}'
    assert abs(after[0].t - 1488.061) <= .005
    assert not [str(k) for k in after if k.kind == 'long']


@pytest.mark.parametrize('scenario', ['n9vc', 'n9vc-late-bytes'])
@flown
def test_the_request_behind_our_hand_back_draws_v27_then_u27_to_its_v61(scenario, arm):
    """k0003 1488.986-1491.160: the caller's body, unread on the tape, drew
    V27, and its v61 U27. One machine runs from its FS turn through both."""
    keys = play(scenario, arm)
    assert on_tape(scenario, 1488.986, peer=True).status is None
    for t in (1488.986, 1490.237):
        got, want = reply(keys, t), on_tape(scenario, t + .924)
        assert got is not None and (got.kind, got.word) == ('word', want.word), \
            f'keyed {got}, tape {want}'
    assert [k.word for k in keys if k.t > 1488.5] == ['V27', 'U27']
