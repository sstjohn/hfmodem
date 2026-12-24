# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import replace
from copy import deepcopy
from functools import cache
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.shrike import onair, p4frame, p4longrates, p4rx, p4short
from hfmodem.shrike.coding import crc16
from hfmodem.shrike.p4credit import ReceiptContext, SourceReceipt
from hfmodem.shrike.p4host import P4Host, P4StreamFailure, source_payload
from hfmodem.shrike.p4observation import Kind, Registered, RegisteredObservation
from hfmodem.tests.evidence import FLIGHT_RECORDS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike import test_p4_arm_replay_1112 as arms
from hfmodem.tests.shrike.test_p4_late_answer_1215 import pending_tape
from hfmodem.tests.shrike.test_p4_qam16_live_1003 import receiver, read_row
from hfmodem.tests.shrike.test_p4turn import FS, machine
from hfmodem.winlink import B2FSession, MailClient

SCRATCH = FLIGHT_RECORDS
RECORDS = {
    'n5trs': ('flights-1216i', 'onair-20261216T220009837934Z-0d29fa44-40a1-4962-9fbb-41bd3bbc13e5'),
    've3kpg': ('flights-1216e', 'onair-20261216T204254111341Z-a8a4d746-5071-40d2-88fb-2f7135c6a05d'),
}
GAP = 'P4 receive gap: c1 missing between c0 and c2; message incomplete'


@cache
def recording(name):
    folder, record = RECORDS[name]
    capture = OPERATOR_DATA / 'captures' / record
    if not capture.exists():
        capture = Path(os.environ.get('HFMODEM_GAPFIX_RECORDS', SCRATCH)) / folder / record
    probe = json.loads(require_input(capture / 'p4-probe.json').read_text())
    return capture, probe


@cache
def lanes(name):
    capture, _ = recording(name)
    with patch.object(arms, '_lane_tape', pending_tape):
        return arms.tape(capture), arms.tape(capture, 'submitted-tx.json')


def packets(name):
    _, probe = recording(name)
    rows = {}
    for row in probe['heard']:
        if row.get('crc_ok') and row.get('data') is not None:
            rows.setdefault(row['onset_sample'], row)
    return sorted(rows.values(), key=lambda row: row['onset_sample'])


def frame(row):
    data, status = bytes.fromhex(row['data']), p4frame.Status.from_byte(row['status'])
    return p4frame.Frame(data, status, crc16(data + bytes((status.byte,))))


def accept(host, row, **kwargs):
    return host.accept(frame(row), counted=row['kind'] in ('normal', 'long'),
                       receipt_context=ReceiptContext(host._active, Kind(row['kind'])), **kwargs)


def mail_host(target):
    client = MailClient(B2FSession('W9SSJ', target=target, comment=False), lambda data: None)
    client.link_up()
    delivered = []

    def deliver(data):
        delivered.append(data)
        client.on_link_data(data)

    return client, P4Host(SimpleNamespace(deliver=deliver, supervisor=lambda *args: None)), delivered


@pytest.mark.parametrize('progress', [False, True])
def test_n5trs_c0_to_c2_stops_before_delivery_and_names_the_missing_packet(progress):
    # Rows 1/6, rule 4 / N5TRS 12-16 22:00Z: 405.871 c0 is
    # followed by 433.371 c2 with 475 novel bytes; c1 never reaches us.
    client, host, delivered = mail_host('N5TRS')
    rows = packets('n5trs')
    gap = next(row for row in rows if row['onset_sample'] == 20801800)
    for row in rows:
        if row is gap:
            break
        accept(host, row)
    assert not client.session.failure and not client.session.inbox
    assert client.session.stage == 'receiving'
    assert host._source_counter == 0
    assert len(source_payload(frame(gap).status, frame(gap).data)) == 475
    before = list(delivered)
    supervisor = deepcopy(host.supervisor.__dict__)
    with pytest.raises(P4StreamFailure, match=GAP):
        accept(host, gap)
    assert delivered == before and host.supervisor.__dict__ == supervisor
    assert host.result.new_source_bytes == 0 and host.failure == GAP
    with pytest.raises(P4StreamFailure, match=GAP):
        accept(host, gap)
    assert delivered == before
    turn, queue = machine(role='irs', managed_application=True)
    turn.adapter = host
    turn.application_failure = host.failure
    if progress:
        from hfmodem.shrike.p3progress import MailProgress
        client.progress = MailProgress(client, queue)
    assert onair._p4_mail_progress(client, turn, gap['received_at_sample'], drained=True)
    assert onair._p4_mail_progress(client, turn, gap['received_at_sample'], drained=True)
    assert client.done and client.session.failure == GAP and not client.session.inbox
    assert client.session.log_lines.count('session failed: ' + GAP) == 1
    # The blocks before the gap are whole, and the link they rode closes.
    assert len(client.session.partial_block) >= 250
    assert turn.close_context is not None and turn.decide(turn._next.stream_sample).status == 0x20
    assert 'expected STX or EOT' not in '\n'.join(client.session.log_lines)


def test_ve3kpg_intact_fetch_delivers_each_counter_once_and_the_complete_message():
    # Rows 6/7, rule 4 / VE3KPG 12-16 20:42:53Z: consecutive
    # counters, same-counter recuts and duplicates preserve all of lorem test.
    client, host, delivered = mail_host('VE3KPG')
    duplicates = 0
    opening_prefix = None
    for row in packets('ve3kpg'):
        before = list(delivered)
        if row['kind'] == 'body':
            opening_prefix = source_payload(frame(row).status, frame(row).data)
        # Rule 7 / 50.865 BODY -> 53.365 c1 long: its first 31
        # source bytes repeat the BODY, just as the opening-prefix caller admits.
        accept(host, row, opening_prefix=opening_prefix if row['kind'] == 'long' else None)
        if row['kind'] == 'body' and opening_prefix and host._active is None:
            f = frame(row)
            host.candidate(SourceReceipt(row['receive_epoch'], (Kind.BODY, row['onset_sample']),
                                         (f.status.byte, f.data)), opening_prefix, 'opening')
        if host.result.duplicate:
            duplicates += 1
            assert delivered == before
    assert duplicates >= 3
    assert host.failure is None and not client.session.failure
    message, = client.session.inbox
    assert (message.mid, message.subject) == ('6PA3SJ2KVYOH', 'lorem test')
    assert len(message.render()) == 11586


@pytest.mark.parametrize('at', [19481803, 20801800])
def test_n5trs_gap_boundary_fields_match_the_recorded_audio(at):
    # Rows 1/6 / N5TRS 22:00Z: both CRC-valid boundary fields are
    # real source; the 0x42 RQ cannot replace the missing c1's source.
    audio, submitted = lanes('n5trs')
    row = next(row for row in packets('n5trs') if row['onset_sample'] == at)
    span = round((3.3 if row['kind'] == 'long' else .805) * FS)
    assert not np.any(submitted[at:at+span])
    if row['kind'] == 'normal':
        rx = receiver(row)
        rx.acked_counter = 3
        obs, = [reg.observation for reg in read_row(audio, row, rx)]
        decoded = obs.frame
    else:
        # Row 7 / 429.621 A -> 433.371 RQ: these two physical
        # copies supply the checked c2 field together, without any c1 source.
        fields = []
        for sample in (at-round(3.75*FS), at):
            origin = sample - round(.1*FS)
            z = p4rx.audio_to_baseband(audio[origin:sample+round(3.4*FS)], FS)
            score, first, cfo = p4short.place_long(z, 2880+2548, row['cfo_hz'],
                                                 offsets=p4short.NARROW)
            assert score > .7
            observed = p4longrates.observe_body(z, first_training_start=int(first),
                                                frequency_offset=cfo)
            assert observed is not None
            fields.append(p4longrates.demap(observed.symbols, observed.noise(8), 8))
        decoded = p4longrates.decode_fields(fields[0]+fields[1], 8).frame
    assert decoded is not None
    assert (decoded.status.byte, decoded.data) == (row['status'], bytes.fromhex(row['data']))


def test_turn_reports_the_recorded_gap_without_a_close_or_a_source_accept():
    # Rows 1/6 / N5TRS 22:00Z: source integrity failure does not
    # authorize a new ARQ word or the row-47 close transaction.
    rows = [row for row in packets('n5trs') if row['onset_sample'] in (19481803, 20801800)]
    turn, queue = machine(role='irs')
    delivered = []
    turn.adapter.host = SimpleNamespace(deliver=delivered.append, supervisor=lambda *args: None)
    for row in rows:
        obs = replace(decode_observation(row), stream_sample=row['onset_sample'])
        turn.observe(RegisteredObservation(obs, Registered.NEW), now=row['received_at_sample'])
    assert turn.application_failure == turn.adapter.failure == GAP
    assert len(delivered) == 1
    assert not turn.app_done and turn.close_context is None
    assert not any(e.get('at') == rows[-1]['onset_sample'] and
                   e['event'].startswith('source-') for e in turn.link_events)


def decode_observation(row):
    from hfmodem.shrike.p4observation import Observation
    return Observation(Kind(row['kind']), FS, 0, row['onset_sample'], row['onset_sample'],
                       3.282 if row['kind'] == 'long' else .805, row['cfo_hz'],
                       row['coherence'], frame=frame(row), form=row['form'])
