# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Our P1 unproto job against SCS jobs recorded on 2026-12-03, and through our own receiver."""
import base64
from pathlib import Path

import numpy as np
import pytest

from hfmodem.shrike import pactor1, unproto
from hfmodem.tests import evidence

FIXTURES = Path(__file__).parent / 'fixtures' / 'unproto-1203'
MANIFEST = evidence.source_fixture_manifest(FIXTURES / 'manifest.json')
SENT = {
    'n1zzz-k9dxi.wav': b'<1|N1ZZZ|0I|FN21BG|l>',
    'wb2yzx-cq-k9dxi.wav': b'<2|WB2YZX-1|||=>',
    'kj5xf-cq-k9dxi.wav': b'<2|KJ5XF-12|||k>',
    'nc3z-suffix-k9dxi.wav': b"<1|NC3Z|1K|FM15QD|'>",
}
BROADCAST = b'<3|KJ5XF|ALL|' + base64.b64encode(b'Not many folks on 20 mtr right now. Back ltr. KJ5XF') + b'|#>'


def recorded(filename):
    if MANIFEST is None:
        evidence.require_input(FIXTURES / 'manifest.json')
    return next(r for r in MANIFEST['fixtures'] if r['file'] == filename)


@pytest.mark.parametrize('filename', SENT)
def test_every_field_of_a_recorded_scs_job_is_ours_byte_for_byte(filename):
    row = recorded(filename)
    wire = [bytes.fromhex(o['wire_hex']) for o in row['wire']]
    ours = [p for p in unproto.packets(SENT[filename]) for _ in range(unproto.COPIES)]
    assert wire[:len(ours)] == ours
    assert [o['inverted'] for o in row['wire'][:len(ours)]] == [k % 2 == 1 for k in range(len(ours))]


def test_the_recorded_broadcast_fields_both_receivers_hold_are_ours_but_one():
    # The one field apart is uIEtKNVh: SCS coded it in Huffman, as if the rest of
    # the envelope had not yet reached its buffer; both codings carry the same text.
    heard = {bytes.fromhex(o['wire_hex']) for f in ('broadcast-k9dxi.wav', 'broadcast-lodi.wav')
             for o in recorded(f)['wire']}
    ours = unproto.packets(BROADCAST)
    assert [p in heard for p in ours] == [True] * 10 + [False, True]


@pytest.mark.parametrize('filename', SENT)
def test_recorded_packets_start_one_period_apart(filename):
    row = recorded(filename)
    starts = [o['sample'] for o in row['wire'][:unproto.COPIES * len(unproto.packets(SENT[filename]))]]
    period = np.diff(starts).mean() / row['source_rate']
    assert period == pytest.approx(unproto.PERIOD_S, abs=2e-3)


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('copies', [1, 2, 5])
def test_our_job_decodes_in_our_receiver_one_period_apart_alternating_shift(baud, copies):
    data = BROADCAST if baud == 200 else SENT['n1zzz-k9dxi.wav']
    audio = unproto.signal(data, baud, copies)
    assert len(audio) == round(unproto.seconds(data, baud, copies) * pactor1.FS)
    collector = unproto.Collector()
    events = collector.push(np.r_[np.zeros(3000), audio, np.zeros(4 * pactor1.FS)], 0) + collector.flush()
    seen = [e.observation for e in events if e.kind == 'observation']
    assert [o.wire for o in seen] == [p for p in unproto.packets(data, baud) for _ in range(copies)]
    assert [o.inverted for o in seen] == [k % 2 == 1 for k in range(len(seen))]
    assert np.diff([o.first_sample for o in seen]) == pytest.approx(
        unproto.PERIOD_S * pactor1.FS, abs=pactor1.FS / baud)
    assert b''.join(e.data for e in events if e.kind == 'text') == data
    assert not [e for e in events if e.kind == 'gap']


def test_a_job_ends_on_fill_and_opens_on_idle_huffman():
    full, short = unproto.packets(b'12345678'), unproto.packets(b'1234567')
    idle = unproto.packets(b'')[0]
    assert len(full) == 3 and full[0] == idle and full[-1][1:-3] == idle[1:-3]
    assert len(short) == 2 and short[0] == idle
    assert [p[0] for p in full] == [0x55, 0xaa, 0x55]
    assert [p[-3] & 3 for p in unproto.packets(bytes(40))] == [1, 2, 3, 0, 1, 2, 3]


def test_transparency_survives_the_job():
    data = bytes(range(256))
    audio = unproto.signal(data, 200, 1)
    collector = unproto.Collector()
    events = collector.push(np.r_[audio, np.zeros(4 * pactor1.FS)], 0) + collector.flush()
    assert b''.join(e.data for e in events if e.kind == 'text') == data


def test_a_job_bound_counts_air_time():
    job = unproto.Job(100, 2, max_seconds=unproto.seconds(b'x' * 15))
    job.admit(b'x' * 15)
    with pytest.raises(ValueError, match='TRANSMIT BUFFER FULL'):
        job.admit(b'y')
    assert job.data == b'x' * 15
