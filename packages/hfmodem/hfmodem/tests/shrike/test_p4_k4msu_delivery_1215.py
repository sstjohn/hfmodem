# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from functools import cache
from types import SimpleNamespace

from hfmodem.shrike import compress, p4oracle
from hfmodem.shrike.p4host import source_payload
from hfmodem.shrike.p4observation import Kind, Observation, Registered, RegisteredObservation
from hfmodem.shrike.p4turn import Proposal, State
from hfmodem.winlink.lzhuf import decompress
from hfmodem.winlink.message import Message
from hfmodem.tests.shrike import test_p4_k4msu_0053_1216 as flight
from hfmodem.tests.shrike.ledger import Packet, Word, check, received
from hfmodem.tests.shrike.test_p4_body_t27_1215 import decode
from hfmodem.tests.shrike.test_p4_late_answer_1215 import n
from hfmodem.tests.shrike.test_p4turn import FS, machine

PM = b';PM: W9SSJ 69NWV6236KKU 1698 saul.stjohn@gmail.com Fwd: lorem!\rFS Y\r'
TAIL = b'FC EM 69NWV6236KKU 3217 1698 0\rF> 3D\r'


@cache
def packets(start, end):
    probe, audio, _ = flight.recording()
    rows = [h for h in probe['heard'] if start <= h['onset_sample'] < end
            and (h.get('crc_ok') or h['kind'] == Kind.SHORT and not h['provisional'])]
    result = []
    for row in rows:
        at, kind = row['onset_sample'], Kind(row['kind'])
        if kind == Kind.SHORT:
            origin = at-n(.1)
            data = p4oracle.robust_at(audio[origin:at+n(.85)], FS, .1, row['cfo_hz'])
            assert (data['p4_value'], data['p4_hdr']) == (row['value'], row['header'])
            obs = Observation(kind, FS, origin, data['first_chip'], at, .76, row['cfo_hz'],
                data['coherence'], value=data['p4_value'], header=data['p4_hdr'],
                walsh_peak=data['p4_walsh_peak'], placed=True)
        else:
            obs = decode(audio, at, kind, row['cfo_hz'], previous=(row['status']-1) & 3)
            assert (obs.frame.status.byte, obs.frame.data) == (row['status'], bytes.fromhex(row['data']))
        result.append((row, replace(obs, stream_sample=at)))
    return result


def replay_source(start, end, *, entry=None):
    probe, _, submitted = flight.recording()
    turn, queue = machine(role='irs', data='long', normal_long=True, breakin='stock',
        answer_offset=.925, long_answer_offset=3.425, prekey_lead=.025)
    turn._opening_source = start == 0
    turn._open_receive_epoch(0)
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *a: None)
    if entry is not None:
        row = next(e for e in probe['emissions'] if e['audio_start'] == entry)
        obs = decode(submitted, row['output_enqueue_sample'], Kind.LONG,
                     previous=(row['status']-1) & 3)
        field = source_payload(obs.frame.status, obs.frame.data)
        assert field == bytes.fromhex(row['payload'])
        queue.on_host_data(compress.Supervisor().feed(field))
        assert turn.outbox.transfer(len(field)) == field
        turn._first_data = False
        turn._next = Proposal(Kind.LONG, entry, payload=field, status=row['status'],
                              level=row['level'], final=True, state=State.ISS_DATA)
        turn.keyed()
    events = [(row['received_at_sample'], 'rx', row, obs) for row, obs in packets(start, end)]
    events += [(row['audio_start'], 'tx', row, None) for row in probe['emissions']
               if start <= row['audio_start'] < end and row['audio_start'] != entry
               and row.get('kind') is not None]
    for at, side, row, obs in sorted(events, key=lambda e: e[0]):
        if side == 'rx':
            turn.observe(RegisteredObservation(obs, Registered.ENRICHED if obs.kind == Kind.BODY
                else Registered.NEW, responds_to=row.get('responds_to')), now=at)
        elif row['kind'] == Kind.WORD:
            chosen = turn.decide(at-turn.lead)
            if chosen is None or chosen.kind != Kind.WORD:
                chosen = turn.held_answer(at)
            turn._next = (replace(chosen, stream_sample=at, word=row['word']) if chosen else
                Proposal(Kind.WORD, at, word=row['word'], state=State.IRS_ANSWER))
            turn.keyed()
        elif row['kind'] == Kind.BODY:
            # Rows 29/43: these are the flown empty requests and their
            # actual capture slots, retaining the late FC/F> read order.
            assert not row['payload'] and row['status'] == 0x40
            turn._body(at, 0x40, State.IRS_BREAKIN)
            turn.keyed()
    return turn, b''.join(delivered)


def test_k0053_full_gateway_source_is_delivered_once_in_the_flown_turns():
    # Rule 7 / K4MSU 00:53Z: the PM long restarts its 31-byte body;
    # FC and F> are distinct same-counter bodies, not copies of each other.
    greeting_turn, greeting = replay_source(0, 2800000)
    pm_turn, pm = replay_source(4100000, 5200000, entry=3990624)
    tail_turn, tail = replay_source(7270000, 7800000)
    assert len(greeting) == 226 and greeting.endswith(b'CMS via K4MSU >\r')
    assert pm == PM and tail == TAIL
    all_packets = [Packet.observation(obs) for left, right in ((0, 2800000),
        (4100000, 5200000), (7270000, 7800000)) for _, obs in packets(left, right)]
    expected, _ = received(all_packets)
    assert expected == greeting+PM+TAIL and len(expected) == 331
    assert greeting+pm+tail == expected
    assert (greeting+pm+tail).count(PM) == 1
    assert pm_turn.adapter.failure is None and tail_turn.adapter.failure is None


def test_k0053_outbound_mid_is_a_complete_checksummed_message_taken_once():
    # Rows 13/14 and rule 7 / K4MSU 00:53Z, MID 3V19AQUPFF1J:
    # the 492-byte wire message is distinct from the peer's 331-byte text.
    turn, queue, keys, wire = flight.replay.__wrapped__()
    assert flight.taken(keys, flight.replies()) == wire
    assert queue.tx_acked_bytes == len(wire) == 492
    words = [Word(row['onset_sample'], obs.word, row['responds_to'])
             for row, obs in flight.replies()]
    check(source=wire, emissions=[Packet.proposal(p) for p in keys.values()],
          words=words, peer_packets=[], delivered=b'', name='k0053-full-message')
    raw = compress.Supervisor().feed(wire)
    assert compress.transparent(raw) == wire
    assert raw[0] == 1
    cursor = 2+raw[1]
    header = raw[2:cursor]
    assert header == b'W9SSJ PACTOR test via K4MSU 2026-12-16 0053z\x000\x00'
    blocks = []
    while raw[cursor] == 2:
        size = raw[cursor+1] or 256
        blocks.append(raw[cursor+2:cursor+2+size])
        cursor += 2+size
    assert raw[cursor] == 4 and cursor+2 == len(raw)
    blob = b''.join(blocks)
    assert list(map(len, blocks)) == [250, 175]
    assert (sum(blob)+raw[-1]) & 255 == 0
    plain = decompress(blob, expected_size=572)
    msg = Message.parse(plain)
    assert msg.mid == '3V19AQUPFF1J'
    assert msg.recipients == ['SMTP:saul.stjohn@gmail.com']
    assert len(plain) == 572 and msg.body
    assert not queue._outbuf and not turn.outbox.inflight
