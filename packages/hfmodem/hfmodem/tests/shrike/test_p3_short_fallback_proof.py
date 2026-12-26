# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Short SL3 reads inside the unconfirmed CS6 interval."""
from datetime import datetime
import random

import numpy as np
import pytest

from hfmodem.shrike import arq, compress, p3acquire, p3frame, placement, rxfront
from hfmodem.tests.shrike.onair_support import _Session
from hfmodem.winlink import B2FSession, compose
from hfmodem.winlink.message import Attachment
from hfmodem.winlink.session import _Outbound

LEAD = p3frame.DATA_OFFSET * rxfront.SPS
AT = LEAD + 2400
SHORT = 60000
END = placement.FRAME_SYMBOLS * rxfront.SPS + rxfront.FILTER_REACH_N


def _middle(wave):
    # The second old-cycle opportunity, 38 samples ahead of the filter centre.
    row = SHORT + LEAD + rxfront.MATCHED_DELAY_N - 38
    return p3acquire.compensate(wave[row - AT:row + END], -12.5)


def _receiver():
    sync = rxfront.SyncedRx()
    sync.rotation = .783
    return sync


def test_mail_body_is_not_a_goodbye(monkeypatch):
    message = compose('N0CAL', 'K1ABC', 'Report', 'x', mid='OURMAIL00001',
                      date=datetime.fromisoformat('2026-12-24T12:49+00:00'),
                      attachments=[Attachment('a.bin', random.Random(1).randbytes(700))])
    body = bytearray()
    B2FSession('N0CAL')._send_body(_Outbound(message), 0, body)
    # Break-in, two shorts, two longs (the second drained the host queue),
    # then two more shorts before CS6.
    payload = compress.transparent(body)[3 + 2*59 + 276 + 121 + 2*59:]
    field = placement.field_info(payload, 276, 3)
    assert placement.build_field(field, placement.LONG_PATHS[3])[-2:] == b'\xf2\x8d'
    audio = _middle(placement.link_packet(3, payload, 3, long_cycle=True, request_status=True))
    sync = _receiver()
    assert sync.wideband_header_at(audio, AT) is None
    decode = rxfront.rx.decode_frame_softs
    hits = []

    def record(softs, path):
        decoded, ok = decode(softs, path)
        if ok:
            hits.append(decoded[-3])
        return decoded, ok

    monkeypatch.setattr(rxfront.rx, 'decode_frame_softs', record)
    result = sync.wideband_packet_at(audio, AT, allow_short_fallback=True)
    assert hits == [0xe8]
    assert result == (None, False)
    assert sync.wideband_packet_early(audio[:AT + 34080], AT) is None
    assert sync.tracked == 0 and sync.rotation == .783


@pytest.mark.parametrize('sl', [3, 4, 5, 6])
def test_long_interiors(sl):
    text = random.Random(241224 + sl)
    rng = np.random.default_rng(241224 + sl)
    for i in range(12):
        payload = bytes(text.choices(range(32, 127), k=placement.LONG_PATHS[sl].crc_bytes - 3))
        wave = placement.link_packet(sl, payload, 0x20 + i % 4,
                                     long_cycle=True, swapped=bool(i % 2))
        row = rxfront.MATCHED_DELAY_N + LEAD - 38
        x = np.pad(wave[:row + SHORT + END], (AT - row, 0))
        t = np.arange(x.size) / rxfront.FS
        gain = .65 + .45 * np.cos(2*np.pi*.7*t + rng.uniform(0, 6.28))
        noise = rng.normal(0, np.std(x) * .5, len(x))
        for z in (x, x + noise, gain*x + .55*np.roll(x, 48) + noise):
            sync = _receiver()
            for start in (0, SHORT):
                audio = p3acquire.compensate(z[start:start + AT + END], -12.5)
                ev, _ = sync.wideband_packet_at(audio, AT, allow_short_fallback=True)
                assert ev is None, (sl, i, start, ev.text)


def _weak(status, payload=b'', swapped=False):
    wave = placement.link_packet(3, payload, status, swapped=swapped)
    row = int(np.argmax(placement.protocol_config().pulse())) + LEAD
    audio = np.pad(wave[:row + END], (AT - row, 0))
    audio[:AT - 2*rxfront.SPS] = 0
    return audio


def test_an_unusual_goodbye_is_not_taken_from_one_read():
    sync = rxfront.SyncedRx()
    sync.rotation = 0.
    for status, payload in [(0xe8, b'x'*59), (0x98, b'text'), (0xb8, b''), (0xd8, b'')]:
        audio = _weak(status, payload)
        assert sync.wideband_packet_early(audio, AT) is None
        assert sync.wideband_packet_at(audio, AT, allow_short_fallback=True) == (None, False)
    ev, _ = sync.wideband_packet_at(_weak(0x98), AT, allow_short_fallback=True)
    assert ev.packet == (3, 0x98, b'', True) and 'short fallback' in ev.text


@pytest.mark.parametrize('status,payload', [(0x98, b''), (0x40, b'FQ\r')])
def test_control_counter_and_repeat(status, payload):
    s = _Session(role=arq.IRS)
    a, r = s.host.arq, s.rx
    a._rx_seen = True
    r.sync.packet_level, r.sync.rotation = 3, 0.
    r._p3_read_long = False
    r._tracked_only = True
    r._p3_row0 = SHORT

    def read(row, swapped=False):
        r._scan_origin = row - AT
        r._p3_target_row0 = row
        return r._p3_packet(_weak(status, payload, swapped))

    a._expected_seq = 3
    assert read(SHORT) is None
    assert read(SHORT) is None
    assert r.sync.tracked == 0
    assert read(2 * SHORT, True)[0].packet == (3, status, payload, True)
    a._expected_seq = 0
    assert read(3 * SHORT)[0].packet == (3, status, payload, True)


@pytest.mark.parametrize('status,payload', [(0xb8, b''), (0x80, b'73'), (0xa0, b'73')])
@pytest.mark.parametrize('cycles', [1, 2])
def test_a_repeated_unusual_goodbye_is_taken(status, payload, cycles):
    """The last text can carry QRT, and a long request can stand on it."""
    s = _Session(role=arq.IRS)
    r = s.rx
    s.host.arq._rx_seen, s.host.arq._expected_seq = True, 0
    r.sync.packet_level, r.sync.rotation = 3, 0.
    r._p3_read_long, r._tracked_only, r._p3_row0 = False, True, SHORT
    for row in (SHORT, (1 + cycles) * SHORT):
        r._scan_origin, r._p3_target_row0 = row - AT, row
        read = r._p3_packet(_weak(status, payload))
        assert (read is not None) == (row > SHORT)
    assert read[0].packet == (3, status, payload, True)


@pytest.mark.parametrize('combined', [False, True])
def test_plausible_data_must_match_the_received_codeword(combined, monkeypatch):
    """A CRC collision on the wrong body, even with a matching shifted sum."""
    path = placement.SPEED_PATHS[3]
    field = placement.build_field(placement.field_info(b'RMS', 59, 0x21), path)
    sync = _receiver()
    audio = _middle(placement.link_packet(3, b'long body', 3, long_cycle=True))
    calls = []

    def collision(softs, path):
        calls.append(1)
        return field, not combined or len(calls) > 4

    monkeypatch.setattr(rxfront.rx, 'decode_frame_softs', collision)
    for _ in range(2 if combined else 1):
        assert sync.wideband_packet_at(audio, AT, allow_short_fallback=True) == (None, False)
    assert len(calls) >= (6 if combined else 2)
    assert sync.tracked == 0
