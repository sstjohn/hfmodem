# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hfmodem.contact import slots as S
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.rx.varahf500 import FrameResult
from hfmodem.kestrel.rx.observation import FrameOrigin
from hfmodem.tests.contact.test_slots import watched

SAMPLES = json.loads((Path(__file__).parent / 'fixtures/watch-ui-1127.json').read_text())['samples']


def frames():
    result = []
    for index, sample in enumerate(SAMPLES):
        body = bytes.fromhex(sample['payload_hex']) + b'\x09'
        result.append(FrameResult(index * S.UI.PERIOD[1], (), 0, 1., True,
                                  body + crc16_genibus(body).to_bytes(2, 'big'), level=1))
    return result


def monitor():
    m = object.__new__(S.SlotMonitor)
    m.samples, m.mycall, m.calls, m._cqs = S.FS, 'W9SSJ', [], {}
    m.heard, m._evidence = lambda *args: None, {}
    return m, SimpleNamespace(slot=1, home=False, excess=[], readers=[]), S._Evidence()


def test_logged_split_ui_is_one_broadcast_without_a_passive_qso():
    first, last = frames()
    m, ch, ev = monitor()
    assert m._frame(ch, ev, first) == []
    m.samples += S.UI.PERIOD[1]
    found = m._frame(ch, ev, last)
    assert len(found) == 1 and found[0][:2] == ('broadcast', 1)
    message = found[0][2]
    assert (message.command, message.source, message.destination, message.info) == (1, 'KL7QR', 'K9AHO', b'<SMP>')
    assert ev.since is None and not ev.calls and not ev.text and not ev.tags
    desk, watch = watched()
    before = len(desk.sent), len(desk.texts), desk.tunes[:], desk.armed[:], desk.ids[:]
    watch.found = found
    desk.tick()
    assert len(desk.kinds('broadcast_rx')) == 1
    assert any('KL7QR' in line and 'K9AHO' in line and '<SMP>' in line for line in desk.said)
    assert (len(desk.sent), len(desk.texts), desk.tunes, desk.armed, desk.ids) == before


@pytest.mark.parametrize('mutation', ['checksum', 'padding', 'missing', 'swapped', 'crc', 'marker', 'late', 'channel'])
def test_split_ui_never_delivers_an_unvalidated_group(mutation):
    first, last = frames()
    if mutation in ('checksum', 'padding', 'marker'):
        target = first if mutation == 'checksum' else last
        body = bytearray(target.frame_bytes[:-2])
        body[1 if mutation == 'checksum' else -2 if mutation == 'padding' else -1] ^= 0x10 if mutation == 'checksum' else 1
        target.frame_bytes = bytes(body) + crc16_genibus(body).to_bytes(2, 'big')
    elif mutation == 'crc':
        last.frame_bytes = last.frame_bytes[:-1] + bytes([last.frame_bytes[-1] ^ 1])
        last.crc_ok = False
    elif mutation == 'late':
        last.start += 20 * S.FS
    m, ch, ev = monitor()
    sequence = [last, first] if mutation == 'swapped' else [first] if mutation == 'missing' else [first, last]
    found = []
    for index, frame in enumerate(sequence):
        m.samples = S.FS + index * (20 * S.FS if mutation == 'late' else S.UI.PERIOD[1])
        if index and mutation == 'channel':
            ch, ev = SimpleNamespace(slot=11, home=False, excess=[]), S._Evidence()
        found += m._frame(ch, ev, frame)
    assert not any(item[0] == 'broadcast' for item in found)


def test_group_parser_checks_logged_checksum_and_complement_padding():
    group = frames()
    message = S.UI.parse_packets([f.frame_bytes for f in group], level=1)
    assert message.source == 'KL7QR' and message.info == b'<SMP>'


def test_connected_text_with_ui_type_does_not_start_a_group():
    body = bytes.fromhex('c88048656c6c6f212109')
    frame = FrameResult(0, (), 0, 1., True,
                        body + crc16_genibus(body).to_bytes(2, 'big'), level=1)
    m, ch, ev = monitor()
    found = m._frame(ch, ev, frame)
    assert getattr(ch, 'ui_group', None) is None
    assert [(item[2].kind, item[2].text) for item in found if item[0] == 'qso'
            and item[2].kind == 'text'] == [('text', 'ȀHello!!')]


def test_audio_gap_ends_an_unfinished_ui_group():
    first, last = frames()
    m, ch, ev = monitor()
    m._channels, m._evidence = [ch], {ch.slot: ev}
    assert m._frame(ch, ev, first) == []
    m.gap(10 * S.FS)
    found = m._frame(ch, ev, last)
    assert not any(item[0] == 'broadcast' for item in found)
    assert ch.ui_group is None


def test_assembled_ui_on_home_channel_is_left_to_the_modem_that_receives_there():
    first, last = frames()
    m, ch, ev = monitor()
    ch.home = True
    assert m._frame(ch, ev, first) == []
    m.samples += S.UI.PERIOD[1]
    found = [(kind, None, item) for kind, _, item in m._frame(ch, ev, last)]
    assert [kind for kind, _, _ in found] == ['broadcast']
    for receiving, shown in ((('vara',), 0), ((), 1)):
        desk, watch = watched()
        desk.session.receiving = lambda: receiving
        watch.found = list(found)
        desk.tick()
        assert len(desk.kinds('broadcast_rx')) == shown


def test_cq_and_frame_readers_do_not_duplicate_one_ui_message():
    first, last = frames()
    message = S.UI.parse_packets([first.frame_bytes, last.frame_bytes], level=1)
    m, ch, ev = monitor()
    assert m._frame(ch, ev, first) == []
    m.samples += S.UI.PERIOD[1]
    assert len(m._broadcast(ch, ev, message)) == 1
    assert m._frame(ch, ev, last) == []
    m.samples += 6 * S.FS
    assert len(m._broadcast(ch, ev, message)) == 1


def test_repeated_locator_result_does_not_become_a_third_packet():
    first, last = frames()
    m, ch, ev = monitor()
    assert m._frame(ch, ev, first) == []
    assert m._frame(ch, ev, first) == []
    m.samples += S.UI.PERIOD[1]
    assert len(m._frame(ch, ev, last)) == 1


@pytest.mark.parametrize('new_epoch', [False, True])
def test_group_uses_physical_origins_and_stays_in_one_epoch(new_epoch):
    first, last = frames()
    first.origin = FrameOrigin(1, 2, 0, 250000, 1, 500)
    last.origin = FrameOrigin(2 if new_epoch else 1, 2, S.UI.PERIOD[1], 510000, 1, 500)
    first.start += 9000
    last.start -= 9000
    m, ch, ev = monitor()
    assert m._frame(ch, ev, first) == []
    m.samples += S.UI.PERIOD[1]
    found = m._frame(ch, ev, last)
    assert any(item[0] == 'broadcast' for item in found) == (not new_epoch)


def test_unfinished_group_keeps_at_most_eighteen_packets():
    first = frames()[0]
    m, ch, ev = monitor()
    for index in range(18):
        first.start = index * S.UI.PERIOD[1]
        m.samples = S.FS + first.start
        assert m._frame(ch, ev, first) == []
    assert ch.ui_group is None
