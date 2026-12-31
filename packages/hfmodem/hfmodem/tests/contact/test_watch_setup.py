# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hfmodem.contact import slots as S, vchat as v
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.rx.varahf500 import FrameResult

SAMPLES = json.loads((Path(__file__).parent / 'fixtures/watch-setup-1127.json').read_text())['samples']


@pytest.mark.parametrize('sample,caller,called,ask', [
    (SAMPLES[0], 'W4FH', 'K7NGS', 1),
    (SAMPLES[1], 'K7NGS', 'W4FH', 3),
])
@pytest.mark.parametrize('marker', [0x0b, 0x4b, 0x8b, 0xcb])
def test_logged_setup_displays_identity_text_mode_and_requested_level(sample, caller, called, ask, marker):
    body = bytes.fromhex(sample['payload_hex']) + bytes([marker])
    wire = body + crc16_genibus(body).to_bytes(2, 'big')
    frame = FrameResult(0, (), 0, 1., True, wire, level=1)
    monitor = object.__new__(S.SlotMonitor)
    monitor.samples, monitor.calls, monitor._cqs, monitor._evidence = S.FS, [], {}, {}
    monitor.mycall = 'W9SSJ'
    heard = []
    monitor.heard = heard.append
    ev = S._Evidence(called=called, called_heard=called)
    ch = SimpleNamespace(slot=1, excess=[])
    said = [item[2] for item in monitor._frame(ch, ev, frame)]
    assert len(said) == 1 and said[0].kind == 'stage'
    assert f'{caller} calling {called}' in said[0].text
    assert 'TEXT' in said[0].text and f'requested level {ask}' in said[0].text
    line = v.follow_line(said[0])
    assert '?: ' not in line and '(signed)' not in line
    assert f'{caller} (link setup)' in line
    assert ev.caller == caller and ev.called == called and heard == [caller]
    assert not ev.text and not ev.last_chunk
    assert S.VF.is_link_setup(wire)


@pytest.mark.parametrize('mutation', ['identity', 'mode', 'ask', 'marker', 'crc'])
def test_passive_setup_requires_valid_identity_and_envelope(mutation):
    body = bytearray.fromhex(SAMPLES[0]['payload_hex'] + '4b')
    if mutation == 'identity':
        body[6] = 1
    elif mutation == 'mode':
        body[7] = 0x87
    elif mutation == 'ask':
        body[8] = 0
    elif mutation == 'marker':
        body[9] = 0x49
    wire = bytes(body) + crc16_genibus(body).to_bytes(2, 'big')
    if mutation == 'crc':
        wire = wire[:-1] + bytes([wire[-1] ^ 1])
    assert not S.VF.is_link_setup(wire, passive=True)
    if mutation != 'crc':
        assert not S.VF.is_link_setup(wire)


def test_setup_with_no_called_station_does_not_invent_one():
    body = bytes.fromhex(SAMPLES[0]['payload_hex'] + '4b')
    frame = FrameResult(0, (), 0, 1., True,
                        body + crc16_genibus(body).to_bytes(2, 'big'), level=1)
    monitor = object.__new__(S.SlotMonitor)
    monitor.samples, monitor.calls, monitor._cqs, monitor._evidence = S.FS, [], {}, {}
    monitor.heard = lambda call: None
    ev = S._Evidence()
    said = monitor._frame(SimpleNamespace(slot=1, excess=[]), ev, frame)
    assert 'W4FH calling ?' in said[0][2].text and not ev.called
