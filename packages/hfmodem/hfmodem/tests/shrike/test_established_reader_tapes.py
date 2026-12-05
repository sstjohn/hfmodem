# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Pin delivered frames and bytes with the established-link cut on and off."""
from contextlib import ExitStack
import json
import sys

import numpy as np
import pytest

from hfmodem.shrike import arq, onair, p4turn, spec
from hfmodem.tests.evidence import CORPUS, OPERATOR_DATA, require_input
from hfmodem.tests.shrike.test_established_reader_cut import readers, spy
from hfmodem.tests.shrike.test_p3_long_prekey_1107 import ROWS, receiver, recorded
from hfmodem.tests.shrike.test_entry_answer import _head_at, _Session
from hfmodem.tests.shrike.test_p4_link_0927 import Stream, Tx
from hfmodem.tests.shrike.test_p4turn import LINK_1125
from hfmodem.tests.shrike.test_p4_arm_replay_1112 import (
    CAPTURES, declared, own_transmissions, preset)

FS = onair.FS


def legacy_enabled(monkeypatch, rx):
    # Exercise the removed work too, so a disabled reader cannot make this pin vacuous.
    monkeypatch.setattr(rx, '_legacy_receive_enabled', lambda: True, raising=False)
    monkeypatch.setattr(rx.rx, 'p2_markers', lambda: True, raising=False)


def p3_result(sess):
    return ([ev.packet for ev in sess.packets],
            bytes(sess.host.channel(sess.host.ptchn).rx))


@pytest.mark.parametrize('row', ROWS, ids=lambda row: row['file'])
def test_recorded_established_p3_data_is_identical_with_cut(monkeypatch, row):
    results = []
    for cut in (True, False):
        with monkeypatch.context() as patch:
            sess = receiver(row)
            sess.host.arq.entry_pending = True
            sess.host._entry_answered(keep_speed=True)
            assert not sess.rx._legacy_receive_enabled()
            if not cut:
                legacy_enabled(patch, sess.rx)
            calls = readers(patch, sess.rx)
            audio = recorded(row).astype(np.float32)
            sess.rx.new_cycle()
            sess.rx.bridge(audio)
            sess.rx.flush()
            if cut:
                assert not sess.rx._legacy_receive_enabled()
            onair._scan_frame(sess.rx, audio, row['start'], tracked_only=True)
            onair._scan_frame(sess.rx, audio, row['start'], upgrade=True)
            assert len(sess.packets) == 1 and not sess.packets[0].breakin
            assert sess.packets[0].protocol == spec.Protocol.PACTOR3
            assert sess.packets[0].packet[2].startswith(row['prefix'].encode())
            assert bool(calls['markers_from_phasors'].call_count) == (not cut)
            assert calls['upgrade_scan'].call_count == (not cut)
            results.append(p3_result(sess))
    assert results[0] == results[1] and results[0][1]


def test_optional_p3_corpus_delivers_data_after_entry_with_cut(monkeypatch):
    path = require_input(CORPUS / 'PIII_Complete_1.wav')
    audio = onair.session.load_wav(str(path), FS)
    at, data_at = 5.5637, 6.82
    entry_origin = round((at - .2) * FS)
    entry = audio[entry_origin:round((at + 1.2) * FS)].astype(np.float32)
    _, _, head = _head_at(entry, round(.25 * FS))
    results = []
    for cut in (True, False):
        with monkeypatch.context() as patch:
            sess = _Session(entry_pending=True)
            sess.host.arq.cfg.speed_up = 'hold'
            if not cut:
                legacy_enabled(patch, sess.rx)
            sess.rx.new_cycle()
            assert sess.rx.control_signal(entry, entry_origin,
                                          entry_origin + head) == arq.CS_BREAKIN
            assert not sess.host.arq.entry_pending and sess.host.arq._p3_entry_confirmed
            before = len(sess.packets)
            delivered_before = len(sess.host.channel(sess.host.ptchn).rx)
            origin = round((data_at - .2) * FS)
            segment = audio[origin:round((data_at + 1.05) * FS)].astype(np.float32)
            sess.rx.new_cycle()
            if cut:
                assert not sess.rx._legacy_receive_enabled()
            onair._scan_frame(sess.rx, segment, origin)
            onair._scan_frame(sess.rx, segment, origin, upgrade=True)
            later = sess.packets[before:]
            assert len(later) == 1 and not later[0].breakin
            assert later[0].protocol == spec.Protocol.PACTOR3
            assert len(later[0].packet[2]) > 200
            assert len(sess.host.channel(sess.host.ptchn).rx) > delivered_before
            results.append(p3_result(sess))
    assert results[0] == results[1] and results[0][1]


def test_optional_p4_tape_delivers_post_handover_data(monkeypatch):
    capture = OPERATOR_DATA / 'captures' / CAPTURES['ve3kpg']
    path = require_input(capture / 'stream.flac')
    recorded = json.loads(require_input(capture / 'p4-probe.json').read_text())
    audio = onair.session.load_wav(str(path), FS)[:round(43.5 * FS)].astype(np.float32)
    intervals = own_transmissions(capture, recorded)
    for start, end in intervals:
        audio[start:end] = 0
    opening = recorded['emissions'][0]
    stream = Stream(audio)
    stream.pos = stream.wall = opening['audio_end']
    stream.sample_now = lambda: max(stream.pos, stream.wall)
    stream.transmit = True
    stream.key_notice, stream._blk, stream.tx_latency_n = 1796, 128, 144
    stream._callback_timing = [(0, 128, 0., 0), (128, 128, .0001, 0), (256, 128, .0002, 0)]
    stream.clamp_late = lambda at: max(0, stream.sample_now() + stream.key_notice - at)
    tx = Tx(stream)
    session_rx = tx.sessrx
    tx.settle = .037
    tx.p4_probe.emissions = [opening.copy()]
    tx.p4_probe.values = recorded.get('values') or (7, 38)
    for key, value in {**preset(), **LINK_1125}.items():
        setattr(tx.p4_link_options, key, value)
    tx.p4_link_options.p4_link_timeout = (len(audio) - stream.pos) / FS
    delivered = []
    tx.p4_link_host.deliver = delivered.append
    legacy = spy(monkeypatch, tx.p4_link_host.arq, 'on_rx_packet')
    post = []
    observe = p4turn.P4Turn.observe

    def record(machine, reg, **kwargs):
        frame = reg.observation.frame
        if (not machine._opening and frame is not None
                and reg.observation.kind.value == 'normal'):
            assert tx.sessrx is None
            post.append((frame.status.byte, frame.data))
        return observe(machine, reg, **kwargs)

    monkeypatch.setattr(p4turn.P4Turn, 'observe', record)
    with ExitStack() as stack:
        declared(stack, stream)
        onair._run_p4_link(tx, stream, onair._MasterGrid(
            opening['audio_start'] % 60000, 60000, 0,
            packet_n=36000, cs_n=12000, d_max_n=4800))
    payload = b'120 daily minutes remaining with VE3KPG '
    assert post == [(97, payload)] * 3
    assert b''.join(delivered) == b'RMS Trimode 1.4.4.0\r\nW9SSJ has ' + payload
    assert any(row.get('word') == 'X27' for row in tx.p4_probe.emissions)
    assert tx.p4_probe.left_call_phase and legacy.call_count == 0
    assert tx.sessrx is session_rx


def test_absent_optional_corpora_skip_cleanly(monkeypatch, tmp_path):
    module = sys.modules[__name__]
    monkeypatch.setattr(module, 'CORPUS', tmp_path)
    monkeypatch.setattr(module, 'OPERATOR_DATA', tmp_path)
    with pytest.raises(pytest.skip.Exception, match='unavailable recording input'):
        test_optional_p3_corpus_delivers_data_after_entry_with_cut(monkeypatch)
    with pytest.raises(pytest.skip.Exception, match='unavailable recording input'):
        test_optional_p4_tape_delivers_post_handover_data(monkeypatch)
