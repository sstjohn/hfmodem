# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hfmodem.contact import slots as S
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.rx.varahf500 import FrameResult

SAMPLES = json.loads((Path(__file__).parent / 'fixtures/watch-reports-1127.json').read_text())['samples']


@pytest.mark.parametrize('sample,report', [(SAMPLES[0], '6 <R-02>'), (SAMPLES[1], '6 <R-03>')])
@pytest.mark.parametrize('marker', [0x0b, 0x4b, 0x8b, 0xcb])
def test_logged_report_terminal_level_is_not_displayed(sample, report, marker):
    body = bytes.fromhex(sample['payload_hex']) + bytes([marker])
    assert S.phy.vara_payload(body, body_len=len(body)) == report.encode()
    monitor = object.__new__(S.SlotMonitor)
    monitor.samples, monitor.mycall, monitor.calls, monitor._cqs = S.FS, 'W9SSJ', [], {}
    monitor._evidence = {}
    monitor.heard = lambda call: None
    ev = S._Evidence()
    frame = FrameResult(0, (), 0, 1., True,
                        body + crc16_genibus(body).to_bytes(2, 'big'), level=1)
    said = [item[2] for item in monitor._frame(SimpleNamespace(slot=1, excess=[]), ev, frame)]
    assert [(s.kind, s.text) for s in said if s.kind in ('text', 'payload')] == [('text', report)]
    assert all(not s.station for s in said) and not ev.caller and not ev.called


@pytest.mark.parametrize('marker', [0x00, 0x01, 0x08, 0x09, 0x81, 0x89])
def test_binary_control_byte_is_preserved_without_explicit_terminal_kind(marker):
    payload = bytes.fromhex(SAMPLES[0]['payload_hex'])
    body = payload + bytes([marker])
    assert S.phy.vara_payload(body, body_len=len(body)) == payload
    assert S.phy.vara_payload(body, length=len(payload), body_len=len(body)) == payload


@pytest.mark.parametrize('marker', [0x02, 0x42, 0x82, 0xc2])
def test_unknown_caller_tight_terminal_delimiter_is_not_payload(marker):
    body = b'binary\x00\x14\x05' + bytes([marker])
    assert S.phy.vara_payload(body, body_len=len(body)) == b'binary\x00'


def test_logged_bytes_alone_remain_unresolved_without_a_frame_marker():
    text, detail = S.payload_text(bytes.fromhex(SAMPLES[0]['payload_hex']))
    assert text is None and 'not plain text' in detail


@pytest.mark.parametrize('value', [0, 18, 255])
def test_terminal_kind_does_not_strip_an_invalid_requested_level(value):
    # 14 to 17 are levels at 2300/2750, and this reader is bandwidth-blind.
    payload = b'binary\x00' + bytes([value])
    body = payload + b'\x0b'
    assert S.phy.vara_payload(body, body_len=len(body)) == payload
