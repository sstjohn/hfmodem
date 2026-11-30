# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""A gateway that grants our Y27 keys V27 on that request's raster every cycle
until our data comes: K4MSU 11-16 from 129.107 (130.357 0.93, 137.855 0.93,
then every cycle to 171.602), KO4HJO 10-27 after 184.112 (185.362-187.862,
0.97-0.98) and WS8EOC 11-14 after 62.858 (64.108-67.858, 0.99-1.00). Two of
them hand us the turn when no single one shows its span. A word one symbol
rate (112.5 Hz) off its carrier scores as well as on it (K4MSU 137.855: 0.95
at -113 Hz, 0.93 on the gateway's carrier, where it despreads with more
energy), so a word read that far off the peer is read again on it."""
from dataclasses import replace

import pytest

from hfmodem.shrike import p4oracle, p4words
from hfmodem.shrike.p4observation import Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Kind, State
from hfmodem.tests.shrike import test_p4_irs_slot_fixes_1114 as tapes
from hfmodem.tests.shrike.test_p4_chirp_changeover_1010 import chirp
from hfmodem.tests.shrike.test_p4_v27_signal_span_1027 import (  # noqa: F401
    recorded_word, recording, requested, window)
from hfmodem.tests.shrike.test_p4turn import FS

CYCLE = round(1.25 * FS)


@pytest.fixture
def ko4hjo(request):
    return request.getfixturevalue('recording')
WS8EOC = 'onair-20261114T153835177049Z-ee99ee39-efd1-4d7e-9633-5c9ffd298e05'


def turns(m):
    return [e for e in m.link_events if e['event'] == 'turn']


def train(ko4hjo, *, k1_shift=0, k1_cfo=0., packet_at=None, packet_outcome=Registered.NEW,
          standing=True, k0=True):
    """KO4HJO 10-27's second grant with its span proof withheld, and the same
    word one cycle later as the gateway's next train member."""
    _, probe, rows = ko4hjo
    row = rows[1]
    _, _, obs = recorded_word(ko4hjo, 1)
    word = replace(obs, word_span_supported=False, extent_s=None)
    m, a, rx = requested(probe, row)
    if not standing:
        m.state = State.IRS_ANSWER
    if k0:
        m.observe(rx.register(word), now=word.stream_sample + round(.30 * FS))
        assert not turns(m)
    if packet_at is not None:
        last = next(r for r in reversed(probe['heard']) if r['kind'] == 'chirp'
                    and r.get('status') is not None)
        at = word.stream_sample + round(packet_at * FS)
        packet = chirp(at, last['status'], bytes.fromhex(last['data'])).observation
        m.observe(rx.register(packet) if packet_outcome == Registered.NEW
                  else RegisteredObservation(packet, packet_outcome),
                  now=word.stream_sample + round(.60 * FS))
    shift = CYCLE + k1_shift
    member = replace(word, stream_sample=word.stream_sample + shift,
                     first_chip=word.first_chip + shift, cfo_hz=word.cfo_hz + k1_cfo)
    m.observe(rx.register(member), now=member.stream_sample + round(.30 * FS))
    return m, a


def test_two_train_members_take_the_turn(ko4hjo):
    m, a = train(ko4hjo)
    turn, = turns(m)
    assert turn['word'] == 'V27'
    assert m._next.kind == Kind.BODY and m._next.state == State.ISS_DATA
    assert a.tx_acked_bytes == 0


@pytest.mark.parametrize('control', ['lone', 'off_phase', 'off_carrier', 'packet_between',
                                     'no_request'])
def test_train_controls_keep_the_turn_refused(ko4hjo, control):
    m, _ = train(ko4hjo, k0=control != 'lone',
                 k1_shift=round(.040 * FS) if control == 'off_phase' else 0,
                 k1_cfo=-p4words.SYMBOL_RATE if control == 'off_carrier' else 0.,
                 packet_at=.50 if control == 'packet_between' else None,
                 standing=control != 'no_request')
    assert not turns(m) and not m.outbox.inflight


@pytest.mark.parametrize('outcome', [Registered.DUPLICATE, Registered.CONTRADICTED])
def test_late_registration_of_an_earlier_packet_keeps_the_run(ko4hjo, outcome):
    # Scan retention or a late long can re-register a packet the gateway sent
    # before it granted; that packet does not void the train that follows.
    m, _ = train(ko4hjo, packet_at=-1.0, packet_outcome=outcome)
    assert len(turns(m)) == 1


def test_alias_read_is_read_again_on_the_peer_carrier(ko4hjo, monkeypatch):
    """A later read that lands one symbol rate off must not move the stored
    carrier off the peer, or the grant it enriches fails its own carrier gate."""
    audio, probe, rows = ko4hjo
    row = rows[0]
    m, a, rx = requested(probe, row)
    rx._body_carrier_known = True
    rx.cfo_hz = row['cfo_hz'] - p4words.CARRIER_HZ['V27']
    samples, origin = window(audio, row)
    _, _, obs = recorded_word(ko4hjo, 0)
    m.observe(rx.register(replace(obs, word_span_supported=False)), now=row['received_at_sample'])
    assert not turns(m)
    read = rx._word

    def alias(*args, **kwargs):
        found = read(*args, **kwargs)
        return found and replace(found, cfo_hz=found.cfo_hz - p4words.SYMBOL_RATE)

    monkeypatch.setattr(rx, '_word', alias)
    regs = [r for r in rx.read_window(samples, origin, whole=True) if r.observation.word == 'V27']
    assert regs and all(abs(r.observation.cfo_hz - row['cfo_hz']) < 3 for r in regs)
    assert all(r.observation.word_span_supported for r in regs)
    for reg in regs:
        m.observe(reg, now=row['received_at_sample'])
    assert [e['event'] for e in turns(m)] == ['turn']


def test_ws8eoc_train_at_its_own_reply_phase_takes_the_turn(monkeypatch):
    # The gateway granted 61.913 at +0.945 and keyed V27 every cycle after.
    # With every energy edge and span proof withheld, the train alone grants:
    # 70.358 answers our 69.413 Y27 and 71.608 follows it. The members between
    # the requests go unread while the break-in loop waits out its 7.5 s.
    monkeypatch.setitem(tapes.CAPTURES, 'ws8eoc-1538-no-extent', WS8EOC)
    monkeypatch.setattr(p4oracle, '_extent', lambda *args, **kwargs: None)
    monkeypatch.setattr(p4oracle, '_word_span_supported', lambda *args, **kwargs: False)
    probe = tapes.replay('ws8eoc-1538-no-extent',
                         queued=(56., b';FW: W9SSJ\r[Pat-1.0.0-B2FHM$]\r;'))
    turn = next(e for e in probe.link_events if e['event'] == 'turn')
    assert round(turn['at'] / FS, 3) == 71.608
    after = tapes.keyed(probe, turn['at'] / FS)
    assert (after[0]['kind'], after[0]['state']) == ('body', 'ISS_DATA')
