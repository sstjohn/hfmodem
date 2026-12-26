# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from hfmodem.tests.evidence import optional_path as evidence_path
import hashlib
import json
import queue
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.contact import passive as P, slots as S
from hfmodem.core.wav import source


# The recording carries a third party's forwarded message, so it stays in the
# development tree; the fixture holds only the CRC-pass frame hashes.
VMAIL = evidence_path('data/evidence/ae1b718a205355d09d80cab02997ea3d7a2be8d0a4780e62a6146567a4020b19/receiver.flac')


@pytest.mark.skipif(not VMAIL.is_file(), reason='passive VARA chat recording is not distributed')
def test_native_missing_vmail_is_recovered_at_levels_5_6_7_without_active_protocol(monkeypatch):
    prov = json.loads((Path(__file__).parent / 'fixtures/varac-passive-highspeed-1024/provenance.json').read_text())
    assert hashlib.sha256(VMAIL.read_bytes()).hexdigest() == prov['flac_sha256']
    frames = []
    seen = S.SlotMonitor._frame
    def frame(self, ch, ev, f):
        if ch.slot == 1 and f.level >= 5:
            frames.append((f.level, f.crc_ok, hashlib.sha256(f.frame_bytes).hexdigest()))
        return seen(self, ch, ev, f)
    monkeypatch.setattr(S.SlotMonitor, '_frame', frame)
    fs, x = wavfile.read(source(VMAIL))
    assert fs == S.FS
    monitor = S.SlotMonitor(14_105_000, 14_105_000, mycall='W9SSJ')
    found = []
    for i in range(0, len(x), 4800):
        found += monitor.feed(x[i:i + 4800] / 32768)
    assert [lv for lv, _, _ in frames] == prov['expected_levels']
    assert frames == [(lv, True, h) for lv, h in zip(prov['expected_levels'], prov['expected_frame_sha256'])]
    said = [r[2] for r in found if r[0] == 'qso' and r[1] == 1]
    assert '<QSYR>' in '\n'.join(s.text for s in said)
    # The forwarded message reaches the application text whole.
    text = '\n'.join(s.text for s in said if s.kind == 'text').encode()
    assert (len(text), hashlib.sha256(text).hexdigest()) == (
        991, '48fdeacc372ffebae96f23ef9a3456c9f21b138e3532d7c56c23c41bc039dee4')
    for level in (5, 6, 7):
        assert any(s.kind == 'level' and s.text.startswith(f'level {level}') for s in said)
    assert any('may be a repeat' in s.text for s in said)
    assert {s.kind for s in said} <= {'stage', 'text', 'level', 'coverage', 'payload'}
    # Only the station that signs on the air is named; a call inside the forwarded
    # message is not the RF sender.
    assert {s.station for s in said if s.station} == {'KF0RKC'}
    ch = next(c for c in monitor._channels if c.slot == 1)
    assert ch.high.attempts <= 12 and ch.high.skipped == 0


def test_families_run_once_per_emission_and_never_use_base_fallback(monkeypatch):
    calls = []
    def decode(x, bw, level):
        calls.append(level)
        return SimpleNamespace(frames=[])
    monkeypatch.setattr(P.phy, '_family', lambda bw, lv: (SimpleNamespace(decode_burst=decode), None))
    r = P.HighSpeed()
    r.raw = np.zeros(6 * P.FS)
    r.samples = len(r.raw)
    r.pending.append((P.FS, 5 * P.FS))
    assert r.read() == [] and r.read() == [] and calls == [6, 7]


def test_valid_base_emission_does_not_trigger_extra_high_speed_search(monkeypatch):
    monkeypatch.setattr(P.phy, '_family', lambda *a: (_ for _ in ()).throw(AssertionError('extra decode')))
    r = P.HighSpeed(); r.raw = np.zeros(6 * P.FS); r.samples = len(r.raw)
    r.pending.append((P.FS, 5 * P.FS)); r.note_base(P.FS + 100, 5 * P.FS)
    assert r.read() == []


def test_no_unbounded_storage_or_decode_on_continuous_busy_channel():
    r = P.HighSpeed()
    r.floor.extend([1e-8] * 3000)
    for _ in range(40):
        r.feed(np.ones(24000))
    assert len(r.raw) <= P.MAX_SPAN + 2 * P.PAD
    assert len(r.pending) <= P.MAX_PENDING
    assert r.attempts == 0 and r.skipped == 1
    assert '12 seconds' in r.drain_notices()[0]


def watch_with_full_queue():
    w = S.SlotWatch.__new__(S.SlotWatch)
    w._in, w._out = queue.Queue(maxsize=1), queue.Queue()
    w._commands, w._command_lock = deque(), threading.Lock()
    w._dropped, w._generation, w._plan = 0, 0, S.Plan.of(14_105_000)
    w._table, w._found, w._now = [], [], 0
    w._in.put(np.zeros(960))
    return w


def test_full_audio_queue_drops_without_blocking_and_precedes_next_audio_with_gap():
    w = watch_with_full_queue(); w.put(np.ones(960)); assert w._dropped == 960
    w._in.get_nowait(); w.put(np.ones(960))
    assert w._in.get_nowait() == ('gap', 960)
    assert w._dropped == 960  # Barrier used the only available slot.


def test_full_queue_cannot_make_retune_or_heard_fail_the_active_contact():
    w = watch_with_full_queue()
    w.retune(14_105_750); w.heard('KF0RKC', 1)
    assert w._generation == 1 and len(w._commands) == 2
    w.put(np.ones(960)); assert w._dropped == 960
    w._in.get_nowait(); w._controls()
    assert w._in.get_nowait() == ('tune', 14_105_750, S.Plan.of(14_105_000), 1)
    w._controls(); assert w._in.get_nowait() == ('heard', 'KF0RKC', 1)


def test_global_elapsed_time_debt_holds_other_channels_until_credit_returns(monkeypatch):
    monitor = S.SlotMonitor(14_105_000, 14_105_000)
    now, reads = [0.], []
    class Reader:
        ready = True
        def read(self):
            reads.append(now[0]); now[0] += .6
            return []
        def drain_notices(self): return []
    monitor._channels = [SimpleNamespace(slot=i, audio_hz=750 + 750 * i,
                                        high=Reader(), awake=-1e9) for i in range(2)]
    monitor._measure = lambda _: []
    monitor._wakes = lambda *a: False
    monitor._idle = lambda *a: []
    monitor._judge = lambda ch: SimpleNamespace(state='quiet', calls=[])
    monkeypatch.setattr(S.time, 'monotonic', lambda: now[0])
    monitor._block(np.zeros(S.BLOCK))
    assert len(reads) == 1 and monitor._high_credit < 0
    for _ in range(7): monitor._block(np.zeros(S.BLOCK))
    assert len(reads) == 1
    for _ in range(3): monitor._block(np.zeros(S.BLOCK))
    assert len(reads) == 2


def test_partial_high_speed_emission_reports_known_gap_and_retains_original_crc(monkeypatch):
    frames = [b'original-frame-and-crc']
    empty = SimpleNamespace(decode_burst=lambda *a: SimpleNamespace(frames=[]))
    ofdm = SimpleNamespace(decode_burst=lambda *a: SimpleNamespace(
        frames=frames, level=7, quality=SimpleNamespace(raw_bits=200)),
        ROWS={(500, 7): SimpleNamespace(coded=100)})
    monkeypatch.setattr(P.phy, '_family', lambda bw, lv: (empty if lv == 6 else ofdm, None))
    r = P.HighSpeed(); r.raw = np.zeros(6 * P.FS); r.samples = len(r.raw)
    r.pending.append((P.FS, 5 * P.FS))
    got = r.read()
    assert [f.frame_bytes for f in got] == frames
    assert '1 of 2 frames validated' in r.drain_notices()[0]


def test_two_separate_identical_frames_are_not_silently_deduplicated(monkeypatch):
    result = SimpleNamespace(frames=[b'wire-plus-crc'], level=6)
    receiver = SimpleNamespace(decode_burst=lambda *a: result)
    monkeypatch.setattr(P.phy, '_family', lambda *a: (receiver, None))
    r = P.HighSpeed(); r.raw = np.zeros(12 * P.FS); r.samples = len(r.raw)
    r.pending.extend([(P.FS, 5 * P.FS), (6 * P.FS, 10 * P.FS)])
    assert len(r.read()) == len(r.read()) == 1
    assert r.attempts == 2


def test_pending_band_then_slot_tune_keeps_authoritative_calling_frequency():
    w = watch_with_full_queue()
    w.retune(7_105_000, 7_105_000); w.retune(7_105_750)
    w._in.get_nowait(); w._controls()
    assert w._in.get_nowait() == ('tune', 7_105_750, S.Plan.of(7_105_000), 2)


def test_capture_drops_instead_of_waiting_for_ui_control_lock():
    w = watch_with_full_queue()
    with w._command_lock:
        w.put(np.ones(960))
    assert w._dropped == 960


def test_retune_cannot_interleave_between_control_flush_and_audio_enqueue():
    w = watch_with_full_queue(); w._in = queue.Queue(maxsize=4)
    entering, release = threading.Event(), threading.Event()
    original = w._in.put_nowait
    def put(item):
        if isinstance(item, np.ndarray):
            entering.set()
            assert release.wait(20)
        original(item)
    w._in.put_nowait = put
    audio = threading.Thread(target=w.put, args=(np.ones(960),))
    audio.start(); assert entering.wait(20)
    tune = threading.Thread(target=w.retune, args=(14_105_750,))
    tune.start(); release.set()
    audio.join(20); tune.join(20)
    assert not audio.is_alive() and not tune.is_alive()
    assert isinstance(w._in.get_nowait(), np.ndarray)
    assert w._in.get_nowait() == ('tune', 14_105_750, S.Plan.of(14_105_000), 1)


@pytest.mark.parametrize('n, said', [(2400, '0.05'), (72000, '1.50')])
def test_capture_gap_keeps_the_readers_and_drops_only_the_text_carry(n, said):
    m = S.SlotMonitor(14_105_000, 14_105_000)
    m.feed(np.zeros(S.BLOCK))
    channels = [(ch, ch.cq, ch.frames, ch.idles, ch.ratios) for ch in m._channels]
    m._evidence[1] = S._Evidence(text='stale<', last_chunk=('old', 6, 0))
    found = m.gap(n)
    assert [(ch, ch.cq, ch.frames, ch.idles, ch.ratios) for ch in m._channels] == channels
    assert m._evidence[1].text == '' and m._evidence[1].last_chunk is None
    assert [r[2].text for r in found if r[0] == 'qso'] == [f'passive audio gap: {said} seconds skipped'] * 3
    assert m.samples + len(m._pending) == S.BLOCK + n


def test_partial_emission_never_joins_retained_fragments_across_unknown_loss(monkeypatch):
    monitor = S.SlotMonitor(14_105_000, 14_105_000)
    class Reader:
        ready = True
        def read(self): return ['first', 'third']
        def drain_notices(self): return ['partial DATA emission: 2 of 3 frames validated']
    ch = SimpleNamespace(slot=1, audio_hz=750, high=Reader(), awake=-1e9)
    monitor._channels = [ch]
    monitor._measure = lambda _: []
    monitor._wakes = lambda *a: False
    monitor._idle = lambda *a: []
    monitor._judge = lambda _: SimpleNamespace(state='quiet', calls=[])
    carried = []
    def frame(ch, ev, data):
        carried.append(ev.text); ev.text = data; return []
    monitor._frame = frame
    monitor._block(np.zeros(S.BLOCK))
    assert carried == ['', ''] and monitor._evidence[1].text == ''
