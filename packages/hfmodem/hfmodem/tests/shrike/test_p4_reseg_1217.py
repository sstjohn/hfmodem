# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from functools import cache
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from hfmodem.shrike import compress, p4frame, p4long, p4longdecode, p4longrates, p4rx, p4short
from hfmodem.shrike.p4credit import ReceiptContext
from hfmodem.shrike.p4host import P4LateFrame, P4StreamFailure, source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.evidence import OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.ledger import Packet
from hfmodem.tests.shrike.test_p4_longgrid2_1215 import lane
from hfmodem.tests.shrike.test_p4_receive_gap_1215 import (
    SCRATCH, accept, decode_observation, frame, mail_host,
)
from hfmodem.tests.shrike.test_p4turn import FS, machine

RECORD = 'onair-20261217T141447592261Z-6434edbb-acf5-49c9-b250-5155dcb9fda5'
FIRST = 17983462


@cache
def recording():
    capture = OPERATOR_DATA / 'captures' / RECORD
    if not capture.exists():
        capture = Path(os.environ.get('HFMODEM_RESEG_RECORDS', SCRATCH)) / 'flights-1217b' / RECORD
    return capture, json.loads(require_input(capture / 'p4-probe.json').read_text())


@cache
def lanes():
    capture, _ = recording()
    with patch.object(arms, '_lane_tape', lane):
        return arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def packets():
    rows = {}
    for row in recording()[1]['heard']:
        if row.get('crc_ok') and row.get('data') is not None:
            rows.setdefault(row['onset_sample'], row)
    return sorted(rows.values(), key=lambda row: row['onset_sample'])


def packet(seconds):
    row = min(packets(), key=lambda row: abs(row['onset_sample']/FS-seconds))
    assert abs(row['onset_sample']/FS-seconds) < .002
    return row


def source(seconds):
    f = frame(packet(seconds))
    return source_payload(f.status, f.data)


def canonical_source():
    # Rows 6/11, rule 4: the SL4 c1 covers both SL3 cuts; the
    # SL6 c0 covers two SL5 cuts and 108 bytes of the third.
    cuts = (123.409, 130.908, 142.158, 149.657, 194.657, 202.157,
            217.156, 224.656, 232.156)
    wire = b''.join(source(at) for at in cuts)
    assert source(239.656) == source(232.156)[:69]
    assert source(247.156) == source(232.156)[69:138]
    assert source(254.656)[:3] == source(232.156)[138:]
    wire += source(254.656)[3:]
    wire += b''.join(source(at) for at in (
        262.156, 277.156, 284.656, 329.656, 337.156, 344.655,
        363.405, 367.155, 374.655))
    assert source(397.155) == source(374.655)[203:406]
    assert source(430.905)[:108] == source(374.655)[406:]
    wire += source(430.905)[108:]
    wire += b''.join(source(at) for at in (
        434.655, 442.155, 449.655, 468.405, 479.655))
    return wire


def canonical_packets():
    return [Packet(packet(123.409)['onset_sample'], Kind.LONG, 0x61, canonical_source())]


def replay(take_heard=False):
    client, opening, delivered = mail_host('WS8EOC')
    prefix = None
    for row in packets():
        if row['onset_sample'] >= packet(123.409)['onset_sample']:
            break
        if row['kind'] == 'body':
            prefix = source_payload(frame(row).status, frame(row).data)
        accept(opening, row, opening_prefix=prefix if row['kind'] == 'long' else None)
    assert client.session.stage == 'receiving' and not client.session.failure
    turn, queue = machine(role='irs', breakin='stock', answer_offset=.925,
                          long_answer_offset=3.425)
    turn._opening_source = False
    turn.adapter.host = opening.host
    delivered.clear()
    rows = [row for row in packets()
            if packet(123.409)['onset_sample'] <= row['onset_sample'] <= packet(479.655)['onset_sample']]
    if take_heard:
        # Rows 1/6/33: a heard take advances the source, while losing it
        # permits the row-11 recut. Both streams own the same bytes.
        rows = [row for row in rows if row['onset_sample'] <= FIRST]
        wire = canonical_source()
        end = wire.index(source(374.655)) + 514
        rest = wire[end:]
        original = packet(397.155)
        for i, offset in enumerate(range(0, len(rest), 203)):
            row = {**original, 'onset_sample': FIRST+(i+1)*round(3.75*FS),
                   'status': 0x60 | (i+1) % 4,
                   'data': (rest[offset:offset+203]+b'\x1e'*203)[:203].hex()}
            row['received_at_sample'] = row['onset_sample']+round(3.3*FS)
            rows.append(row)
    for row in rows:
        obs = decode_observation(row)
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=row['received_at_sample'])
        due = obs.stream_sample+round(3.425*FS)
        answer = turn.decide(due-turn.lead)
        if answer is not None:
            turn.keyed()
    return turn, client, b''.join(delivered)


@pytest.mark.parametrize('take_heard', [False, True])
def test_gateway_checked_message_source_is_byte_exact_with_or_without_a_heard_take(take_heard):
    # Rows 6/7/11, rules 3/4: source ownership survives a lost taking
    # word and the smaller c1 begins inside the accepted SL6 c0.
    turn, client, delivered = replay(take_heard)
    expected = compress.Supervisor().feed(canonical_source())
    assert delivered == expected
    assert not client.session.failure and turn.application_failure is None
    assert 'expected STX or EOT' not in '\n'.join(client.session.log_lines)
    assert len(client.session._rx_data) == 3750
    assert len(client.session._buf) == 171
    if not take_heard:
        c1 = next(e for e in turn.link_events if e.get('at') == packet(397.155)['onset_sample']
                  and e['event'].startswith('source-'))
        c2 = next(e for e in turn.link_events if e.get('at') == packet(430.905)['onset_sample']
                  and e['event'].startswith('source-'))
        assert (c1['event'], c1['replayed_source_bytes'], c1['new_source_bytes'],
                c1['resegmented']) == ('source-replay', 203, 0, True)
        assert (c2['replayed_source_bytes'], c2['new_source_bytes']) == (108, 95)


@pytest.mark.parametrize('answer', ['keyed', 'refused', 'deferred'])
@pytest.mark.parametrize('first_cut_read', [False, True])
def test_unheard_first_smaller_cut_does_not_make_its_c1_new_source(answer, first_cut_read):
    # Rows 11/33: accepting c0 owns its bytes before an answer is keyed;
    # the SL5 c1 remains covered when the SL5 c0 itself went unread.
    turn, queue = machine(role='irs')
    rows = [(packet(374.655), (0, 514))]
    if first_cut_read:
        row = {**packet(374.655), 'data': source(374.655)[:203].hex(),
               'onset_sample': FIRST+2*round(3.75*FS), 'form': 'normal-long/SL5'}
        rows.append((row, (203, 0)))
    rows += [(packet(397.155), (203, 0)), (packet(430.905), (108, 95))]
    for row, expected in rows:
        obs = decode_observation(row)
        due = obs.stream_sample+round(turn.t[Kind.LONG]*FS)
        turn.observe(RegisteredObservation(obs, Registered.NEW),
                     now=due-turn.lead+(1 if answer == 'deferred' else 0))
        if answer != 'deferred':
            assert turn.decide(due-turn.lead) is not None
            if answer == 'keyed':
                turn.keyed()
            else:
                turn.refused('deadline')
        assert (turn.adapter.result.replayed_source_bytes,
                turn.adapter.result.new_source_bytes) == expected
    assert turn.application_failure is None and queue.tx_acked_bytes == 0


def test_genuinely_new_c1_after_a_heard_take_is_appended():
    # Rows 1/6/33: a new c1 at the smaller form owns its entire field.
    client, host, delivered = mail_host('WS8EOC')
    accept(host, packet(374.655))
    fresh = source(430.905)[108:]+source(434.655)[:108]
    row = {**packet(397.155), 'data': fresh.hex()}
    accept(host, row)
    assert host.result.replayed_source_bytes == 0 and host.result.new_source_bytes == 203
    assert not host.result.resegmented


def test_no_content_anchor_preserves_the_real_counter_gap_failure():
    # Rows 1/6, rule 4: a smaller form cannot supply absent source merely
    # by changing its counter; only matching accepted content is covered.
    client, host, delivered = mail_host('WS8EOC')
    accept(host, packet(374.655))
    before = list(delivered)
    gap = {**packet(434.655), 'status': 0x62}
    with pytest.raises(P4StreamFailure, match='c1 missing between c0 and c2'):
        accept(host, gap)
    assert delivered == before


def test_recut_admission_rollback_retains_the_original_source_anchor():
    # Rows 11/33: a refused source admission cannot spend the accepted
    # c0 anchor before the smaller field can be retried.
    client, host, delivered = mail_host('WS8EOC')
    accept(host, packet(374.655))
    before = list(delivered)
    covered = host._covered
    calls = 0

    def admit():
        nonlocal calls
        calls += 1
        return calls < 3

    f = frame(packet(397.155))
    with pytest.raises(P4LateFrame):
        host.accept(f, counted=True, receipt_context=ReceiptContext(None, Kind.LONG), admit=admit)
    assert (host._source_counter, host._source_width, host._covered) == (0, 514, covered)
    assert delivered == before
    accept(host, packet(397.155))
    assert host.result.replayed_source_bytes == 203 and host.result.new_source_bytes == 0
    assert delivered == before


def test_393405_sl5_c1_matches_c0_bytes_203_through_405_on_tape():
    # Rows 7/11, rule 4: the c1 RQ before the live source acceptance
    # carries the same down-cut, with no newly owned source bytes.
    audio, submitted = lanes()
    at = FIRST+5*round(3.75*FS)
    origin = at-round(.1*FS)
    assert not np.any(submitted[at:at+round(3.3*FS)])
    z = p4rx.audio_to_baseband(audio[origin:at+round(3.4*FS)], FS)
    score, first, cfo = p4short.place_long(z, 2880+2548, -.8, offsets=p4short.NARROW)
    assert score > .7
    decoded = p4long.decode_body(z, first_training_start=int(first), frequency_offset=cfo)
    assert decoded is not None
    assert (decoded.status.byte, decoded.data) == (0x61, source(374.655)[203:406])


@pytest.mark.parametrize('slot,offset,status,band', [
    (2, 0, 0x60, None),
    (3, 0, 0x60, None),
    (4, 203, 0x61, (1800, 2200)),
])
def test_intervening_sl5_cuts_have_the_accepted_source_and_checked_status_crc(
        slot, offset, status, band):
    # Rows 7/11, rule 4: two c0 cuts cover [0,203), followed by
    # c1 at [203,406); none owns new bytes from the accepted SL6 c0.
    audio, submitted = lanes()
    at = FIRST+slot*round(3.75*FS)
    origin = at-round(.1*FS)
    assert not np.any(submitted[at:at+round(3.3*FS)])
    pcm = audio[origin:at+round(3.5*FS)]
    if band is not None:
        pcm = sosfiltfilt(butter(4, band, btype='bandstop', fs=FS, output='sos'), pcm)
    z = p4rx.audio_to_baseband(pcm, FS)
    score, first, cfo = p4short.place_long(z, 2880+2548, -.8, offsets=np.arange(-36, 49))
    assert score > .25
    observed = p4longrates.observe_body(z, first_training_start=int(first), frequency_offset=cfo)
    assert observed is not None
    received = p4longrates.demap(observed.symbols, observed.noise(6), 6)
    geometry = p4longdecode.geometry(5)

    def decode_known(data):
        fields = received.copy()
        known = np.unpackbits(np.frombuffer(p4frame.whiten(data), np.uint8), bitorder='little')
        fields[:len(known)] = 20*(1.-2*known)
        return p4longdecode.LongSearch(
            [p4longdecode.LongMember(geometry, fields)], policy='exhaustive').advance().frame

    expected = source(374.655)[offset:offset+203]
    decoded = decode_known(expected)
    assert decoded is not None
    assert (decoded.status.byte, decoded.data) == (status, expected)
    encoded = p4longdecode.codeword(decoded, geometry)
    for name, lo, hi in geometry.regions:
        support = np.sum(received[lo:hi]*(1.-2*encoded[lo:hi]))/np.sum(abs(received[lo:hi]))
        assert support > .3, name
    other = 203-offset
    assert decode_known(source(374.655)[other:other+203]) is None
