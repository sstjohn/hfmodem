# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Three 2026-11-14 mail arms replayed under the declared sample clock: K4MSU
05:05Z (skipped data slots, a body over the peer's turn, a close keyed into its
ISS raster), K4SPB 05:11Z (an IRS close that keyed nothing) and WS8EOC 04:48Z
(an uninvited break-in on a repeat we had acked)."""

from contextlib import ExitStack
import json
from unittest.mock import patch

from hfmodem.shrike import onair, p4host, p4turn
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import declared, own_transmissions, preset, tape
from hfmodem.tests.shrike.test_p4_link_0927 import FS, Stream, Tx
from hfmodem.tests.shrike.test_p4turn import LINK_1125

CAPTURES = {
    'k4msu': 'onair-20261114T050519328936Z-d7f28db7-e0ff-47f0-bd94-a4b765a5b009',
    'k4spb': 'onair-20261114T051147493217Z-5e953a6c-b9f9-4a64-b262-a275de796517',
    'ws8eoc': 'onair-20261114T044831098622Z-7dae9d3f-c71b-4bf6-bae9-12d1df929ef6',
    'ws8eoc-1209': 'onair-20261209T174914446412Z-8ea2fcb8-ddb8-4803-8666-3816eb2a7b05',
    'ws8eoc-80-1210': 'onair-20261210T014808611602Z-a904528a-6210-42fe-829a-4c7237a09b04',
    'k4msu-80-1210': 'onair-20261210T015022108730Z-940bf815-4ce9-453f-8502-b94d3bdf007a',
    'k4msu-80-1210-0343': 'onair-20261210T034356517113Z-64da65e7-94d8-4c1a-8134-d89d07616fcb',
    'ws8eoc-80-1210-0917': 'onair-20261210T091702072175Z-774777ee-72a9-4298-af06-f17a7b8faf35',
    'k4msu-80-1210-0912': 'onair-20261210T091218856024Z-5abedb2a-7a22-48b5-95c5-abca4c67dc65',
    'k4msu-80-1210-0919': 'onair-20261210T091931112018Z-f2fe673e-c250-4ce6-be59-811004d3be72',
    'k4msu-40-1210-1728': 'onair-20261210T172815615489Z-c6673735-a484-4f54-a2d3-866f74bd8271',
    'k4msu-40-1210-2220': 'onair-20261210T222031806567Z-3047309f-2d7d-471b-bc1e-0b5bb3a8d466',
    'ws8eoc-80-1210-2222': 'onair-20261210T222246840552Z-70611d31-8b10-4d5a-b3ed-a3180b38d10c',
    'k4msu-80-1211': 'onair-20261211T042608475722Z-e627a8b6-c004-4fe9-83a1-90a5b349cae3',
    'ws8eoc-80-1211': 'onair-20261211T042906156831Z-781fbc52-4632-488d-84d0-eb77461c51c2',
    'k4msu-80-1211-0557': 'onair-20261211T055700802586Z-8ef5deea-08be-4cc8-91e8-48543d708632',
    'ws8eoc-80-1211-0602': 'onair-20261211T060219141518Z-fec57dd3-e47a-47ee-9f9e-19ac6c3195e1',
    'k4msu-80-1211-0637': 'onair-20261211T063753815387Z-e4d15bbe-b449-418d-abdb-27b553de56cd',
    'k4msu-80-1211-2326': 'onair-20261211T232643105850Z-b1602be6-8fc9-4fdf-98d1-2019659fd58d',
    'ws8eoc-80-1211-2328': 'onair-20261211T232844265099Z-5cdbf2ca-ce83-41c7-8ff0-ea416341356b',
    'k4msu-80-1212': 'onair-20261212T023501784994Z-382a9652-b81b-4e0c-911d-e45ebcbec852',
    'ws8eoc-80-1212': 'onair-20261212T023812135117Z-1db361aa-bd14-47ee-8bc8-0104d017002b',
    'k4msu-80-1212-0444': 'onair-20261212T044440596238Z-7bb1ffab-8b4c-4762-b918-a286503f4a18',
    'ws8eoc-80-1212-0448': 'onair-20261212T044819071785Z-21b4cb4b-1754-46d1-bd84-623d8c332b01',
    'k4msu-80-1212-0727': 'onair-20261212T072722426291Z-b084b706-cb3d-4be5-b2c8-df1fa68b8872',
    'k4msu-80-1212-1252': 'onair-20261212T125247009633Z-fd990176-e73f-4199-955d-67bfcfdaf5a8',
    'ws8eoc-80-1212-1259': 'onair-20261212T125930044553Z-fe4e188c-259c-465f-b267-9a6c8fd9ba75',
    'ws8eoc-40-1212-1423': 'onair-20261212T142302811743Z-c18e7f90-91d9-4889-87c5-6dc9440f5b9c',
    'ws8eoc-40-1212-1428': 'onair-20261212T142841688810Z-8fb3633d-e3d7-4398-83da-fcee9ea7c00c',
    'ws8eoc-40-1212-1433': 'onair-20261212T143350491646Z-6bd0d5cc-e348-40cb-b7ae-517fc5cb1237',
    'k4msu-80-1224': 'onair-20261224T011950380591Z-59992386-e010-47a9-a5ed-444df5fdda2a',
    've3kpg-80-1224': 'onair-20261224T010834398628Z-0d80b355-e249-4540-a284-f8905bba7509',
    've3kpg-80-1224-0540': 'onair-20261224T054049215785Z-08fa8146-63f9-4610-b800-1733e856c804',
}
_cache = {}


def replay(name, *, read_window=.004, read_partial=.003, fail_at=None, close_at=None, queued=None,
           opening_rx_offset=0., unread_normal_at=None, queue=None, **options):
    # A test that slices the tape patches tape(); key on it so a full flight
    # cached first is never returned for the slice.
    key = (name, tape, read_window, read_partial, fail_at, close_at, queued, opening_rx_offset,
           unread_normal_at, queue,
           tuple(sorted(options.items())))
    if key in _cache:
        return _cache[key]
    capture = OPERATOR_DATA / 'captures' / CAPTURES[name]
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    audio = tape(capture)
    intervals = own_transmissions(capture, recorded)
    for start, end in intervals:
        audio[start:end] = 0
    opening = recorded['emissions'][0]
    if opening_rx_offset:
        offset = round(opening_rx_offset * FS)
        end = next(e['audio_start'] for e in recorded['emissions'] if e.get('kind') == 'word')
        start = opening['audio_end']
        audio[start:end-offset] = audio[start+offset:end].copy()
        audio[end-offset:end] = 0
    stream = Stream(audio)
    stream.pos = stream.wall = opening['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    tx.settle = .037
    tx.p4_probe.emissions = [opening.copy()]
    tx.p4_probe.values = recorded.get('values') or (7, 38)
    for option, value in {**preset(), **LINK_1125, **options}.items():
        setattr(tx.p4_link_options, option, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    schedule, seen = [], {queued[1].hex()} if queued is not None else set()
    for emission in recorded['emissions']:
        payload = emission.get('payload')
        if payload and payload not in seen:
            seen.add(payload)
            schedule.append([emission['audio_start'] - round(1.3 * FS), bytes.fromhex(payload)])
    if queued is not None:
        schedule.append([round(queued[0] * FS), queued[1]])
    if queue is not None:
        # The host's own stream, where the flight re-sent bytes it had already
        # had acknowledged.
        schedule = [[round(at * FS), data] for at, data in queue]
    take = stream.take_until
    rx = tx.sessrx.p4
    if unread_normal_at is not None:
        normal = rx._normal
        unread_at = unread_normal_at if isinstance(unread_normal_at, tuple) else (unread_normal_at,)
        def unread(audio, origin, *, predicted=None, quick=False):
            target = rx.clock.next_due if predicted is None else predicted
            if any(abs(target - at) < round(.02 * FS) for at in unread_at):
                return None
            return normal(audio, origin, predicted=predicted, quick=quick)
        rx._normal = unread

    def feed(end):
        for row in schedule:
            if row[1] is not None and end >= row[0]:
                tx.p4_link_host.arq.on_host_data(row[1])
                row[1] = None
        start = stream.pos
        part = take(end)
        for left, right in intervals:
            if start < right and stream.pos > left:
                rx.note_gap(max(left, start), min(right, stream.pos))
        return part

    stream.take_until = feed
    for method, cost in (('read_partial', read_partial), ('read_window', read_window)):
        read = getattr(rx, method)

        def timed(*args, _read=read, _cost=cost, **kwargs):
            result = _read(*args, **kwargs)
            stream.wall = stream.sample_now() + round(_cost * FS)
            return result

        setattr(rx, method, timed)
    transmit = tx._tx

    def emit(audio, what):
        transmit(audio, what)
        stream.pos = max(stream.pos, tx.tx_end)
        stream.wall = max(stream.wall, stream.pos)

    tx._tx = emit
    adapter = p4host.P4Host
    with ExitStack() as stack:
        declared(stack, stream)
        if fail_at is not None:
            # The live arm's mail session failed here; the replay has no client.
            decide = p4turn.P4Turn.decide

            def failing(machine, now):
                if now >= fail_at * FS and not machine.app_done:
                    machine.finish_application(now, failure='gateway banner ended without a SID')
                return decide(machine, now)

            stack.enter_context(patch.object(p4turn.P4Turn, 'decide', failing))
        if close_at is not None:
            # A failed client leaves a decoding peer up (N5TW 12-16 21:17Z);
            # the operator's close is what ends the flight here.
            decide = p4turn.P4Turn.decide

            def closing(machine, now):
                if now >= close_at * FS and machine.operator_close_requested is None:
                    machine.finish_application(now, operator=True)
                return decide(machine, now)

            stack.enter_context(patch.object(p4turn.P4Turn, 'decide', closing))
        stack.enter_context(patch.object(p4host, 'P4Host', lambda host, **kw: adapter(host, terminal=True)))
        onair._run_p4_link(tx, stream, onair._MasterGrid(opening['audio_start'] % 60000,
            60000, 0, packet_n=36000, cs_n=12000, d_max_n=4800))
    _cache[key] = tx.p4_probe
    return tx.p4_probe


def keyed(probe, start=0., end=1e9):
    return [e for e in probe.link_events if e['event'] == 'Keyed' and start <= e['at'] / FS < end]


def assert_keyed_prefix(actual, expected, end):
    # Event waveform IDs are hashes, not portable float references.
    def protocol(probe):
        return [{k: v for k, v in e.items() if k != 'waveform_sha256'}
                for e in keyed(probe, end=end)]
    assert protocol(actual) == protocol(expected)



def test_k4msu_peer_turn_in_our_close_is_answered_with_words_and_asks_before_closing():
    # Rows 34/46 replaced the eight-copy retry close. An operator
    # close at the 74.414 recorded slot retains this close-receive contract.
    probe = replay('k4msu', close_at=74.)
    assert_keyed_prefix(probe, replay('k4msu'), 74.)
    close = next(e for e in keyed(probe) if e['state'] == 'ISS_CLOSE')
    # The chirp before it keyed 242 samples past its slot; the raster keeps them.
    assert close['at'] == 3571896 + round(2.5 * FS) + 242
    assert close['at'] == keyed(probe, end=74.)[-1]['at'] + round(3.75 * FS)
    grant = keyed(probe, 82.4, 82.7)
    assert [(e['kind'], e['word'], e['purpose']) for e in grant] == [('word', 'V27', 'close-grant')]
    after = keyed(probe, 83.)
    assert after and all(e['kind'] == 'word' for e in after)
    assert not any(e['state'] == 'ISS_CLOSE' for e in after)
    asks = [e for e in after if e['state'] == 'IRS_BREAKIN']
    assert len(asks) >= 3 and all(e['word'] == 'Y27' for e in asks)
    assert probe.reason != 'close silence'


def test_k4msu_slow_ack_read_keys_the_armed_repeat_in_every_slot():
    probe = replay('k4msu', read_window=.025)
    # V27 to the body grants the turn and v13 follows (k0003 1489.910). The
    # tape's V27s answer another flight's bodies and walk the shorts down to
    # chirps, one of which covers its 81.611 request.
    keys = keyed(probe)
    first = next(i for i, e in enumerate(keys) if e['kind'] == 'body')
    body, shorts, chirps = keys[first], keys[first+1:first+7], keys[first+7:]
    assert (body['state'], body['status']) == ('ISS_DATA', 0)
    assert [(e['kind'], e['value'], e['header']) for e in shorts] == [
        ('short', value, header) for value in (13, 49, 53) for header in 'AB']
    assert all(b['at'] - a['at'] == round(1.25 * FS)
               for a, b in zip(keys[first:first+6], shorts))
    assert chirps[0]['at'] == shorts[-1]['at'] + round(1.25 * FS) + 242
    assert all((e['kind'], e['status']) == ('chirp', 0x61) for e in chirps)
    assert all(b['at'] - a['at'] == round(3.75 * FS) for a, b in zip(chirps, chirps[1:]))
    assert not [e for e in keyed(probe) if e['state'] == 'ISS_CLOSE']
    assert any(e['event'] == 'armed-repeat' for e in probe.link_events)


def test_k4msu_first_body_after_a_bare_y27_turn_carries_c1_only_when_asked():
    for counter, status in (('c0', 0), ('c1', 1)):
        probe = replay('k4msu', p4_y27_first_body=counter)
        first = next(e for e in keyed(probe) if e['kind'] == 'body' and e.get('payload'))
        assert first['status'] == status


def test_k4spb_mail_failure_keeps_answering_in_every_long_slot():
    probe = replay('k4spb', fail_at=153.509)
    answers = keyed(probe, 153.5)
    # A failed client is no close while the peer decodes (N5TW 12-16 21:17Z):
    # its 0x40 long, read from 149.764 on, keeps the word that took it (row 35b).
    assert len(answers) == 9 and all(
        (e['word'], e['ack_identity'][0]) == ('X27', 0x40) for e in answers)
    assert all(abs((b['at'] - a['at']) - round(3.75 * FS)) <= FS // 50
               for a, b in zip(answers, answers[1:]))
    # Never "peer closed" over registering longs.
    assert probe.reason == 'session ceiling'


def test_ws8eoc_repeat_of_an_acked_greeting_is_acked_again_not_broken_into():
    # The mail client queued its answer to the greeting read at 31.013.
    probe = replay('ws8eoc', queued=(31.9, b'[Pat-1.0.0-B2FHM$]\r; WS8EOC DE W9SSJ\rFF\r'))
    after = keyed(probe, 32.5)
    assert after and all(e['kind'] == 'word' for e in after)
    # Row 42: the unread 26.013 A / 27.263 B copies drew Z27, so 31.013 took X27.
    # Row 33 / WS8EOC 04:48Z: the 32.263 SL5 field has different
    # bytes from the 31.013 SL8 field, so its same counter needs a new word.
    assert after[0]['word'] == 'V27' and round(after[0]['at'] / FS, 3) == 33.183
    assert all(abs(b['at'] - a['at'] - round(1.25 * FS)) <= FS // 100 for a, b in zip(after, after[1:]))
    assert probe.reason != 'break-in unanswered'
