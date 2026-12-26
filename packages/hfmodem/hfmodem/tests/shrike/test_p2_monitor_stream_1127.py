# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import hashlib
import itertools
import time

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import monitor, p2rx, pactor2, spec
from hfmodem.tests import evidence
from hfmodem.tests.timing import within

FS = 48000
FIXTURES = evidence.CORPUS / 'regress/fixtures'
TAPES = [
    ('pos_p2_sl3_hb9ak', 31, '18cea0eb5c951d6bb0090e8fb3f81bfb9529835a6e2bc64f507f7b751527d96e'),
    ('pos_p2_sl3_hb9ak_055156', 9, 'c476f6aa181aa2f4776a5a65c6552c772011fd59efe8c0f700876db90c0797dc'),
]


@pytest.fixture(autouse=True)
def untimed(request, monkeypatch):
    # Decoding is pinned on its own; real per-slot deadlines belong to the
    # deadline pins and the wall_clock tests, which run on a quiet machine.
    if 'real_deadlines' in request.fixturenames or request.node.get_closest_marker('wall_clock'):
        return
    from contextlib import nullcontext
    from hfmodem.shrike import p2stream
    monkeypatch.setattr(p2stream, 'deadline', lambda seconds: nullcontext())


@pytest.fixture
def real_deadlines():
    pass


def stream(**kw):
    from hfmodem.shrike.p2stream import P2Stream
    return P2Stream(**kw)


def replay(x, sizes=(4800,), **kw):
    rx = stream(**kw)
    events = []
    pos = 0
    for size in itertools.cycle(sizes):
        if pos >= len(x):
            break
        part = x[pos:pos + size]
        events.extend(rx.push(part, pos))
        pos += len(part)
        assert rx.buffered_samples <= 19 * FS
        assert rx.anchor_count <= 8
    events.extend(rx.eof())
    return rx, events


def packets(events):
    return [e for e in events if e.kind == 'packet']


def plant(level=2, long=False, count=5, sense=1, first=.25, markers=None):
    from scipy.signal import hilbert
    path = (pactor2.PATHS_LONG if long else pactor2.PATHS)[level]
    cycle = 3.75 if long else 1.25
    fields = [pactor2.build_field(bytes([17] * (path.crc_bytes - 3) + [i % 4]), path)
              for i in range(count)]
    x = np.zeros(round((first + count * cycle + .1) * FS))
    for i, field in enumerate(fields):
        y = pactor2.data_burst(field, path, fs=FS, swapped=bool(i & 1))
        at = round((first + i * cycle) * FS) - pactor2.pulse_lead(FS)
        x[at:at + len(y)] += y
        if markers is not None and i not in markers:
            x[max(0, at):round((first + i * cycle + .075) * FS)] = 0
    if sense < 0:
        x = (np.conj(hilbert(x)) * np.exp(4j * np.pi * 1500 * np.arange(len(x)) / FS)).real
    return x, fields


@pytest.mark.parametrize('sizes', [(480,), (960,), (2048,), (4800,), (1, 479, 2049, 37, 4801)])
@pytest.mark.parametrize('name,count,digest', TAPES)
def test_tape_order_and_contract(name, count, digest, sizes):
    x = wav.read(evidence.require_input(FIXTURES / (name + '.wav')))
    rx, events = replay(x, sizes)
    got = packets(events)
    fields = [e.monitor.field for e in got]
    assert len(got) == count
    assert hashlib.sha256(b''.join(fields)).hexdigest() == digest
    reference_fields = {bytes.fromhex(s) for s in (FIXTURES / (name + '.fields')).read_text().splitlines() if s and not s.startswith('#')}
    assert set(fields) <= reference_fields
    offline = monitor._p2_data_events(x)
    assert [e.packet for e in got] == [e.packet for e in offline]
    assert [e.text for e in got] == [e.text for e in offline]
    np.testing.assert_allclose([e.t for e in got], [e.t for e in offline], atol=1/800, rtol=0)
    assert [e.t for e in got] == sorted(e.t for e in got)
    a, b = monitor._Text(), monitor._Text()
    assert [a.lines(e) for e in got] == [b.lines(e) for e in offline]
    for e in got:
        assert e.protocol == 'PACTOR-2' and e.sense is None
        assert isinstance(e.packet[2], bytes) and isinstance(e.monitor.field, bytes)
        assert e.monitor.ready >= e.t + .72 + .05 - 1/800
        assert e.monitor.ready - (e.t + .72) <= 15.08
    assert rx.stats.overloads == rx.stats.gaps == 0
    assert rx.stats.trials == (287 if count == 31 else 9)
    if count == 31:
        assert any(abs(e.t - 4.40) <= 1/800 for e in got)
        costs = np.array([s.seconds * 1000 for s in rx.stats.slots])
        print('HB9AK slot ms median/p95/max:', np.percentile(costs, [50, 95, 100]))


def test_offline_remains_exactly_31_events():
    x = wav.read(evidence.require_input(FIXTURES / (TAPES[0][0] + '.wav')))
    got = monitor._p2_data_events(x)
    fields = p2rx.decode_bursts(x, FS)
    assert len(got) == len(fields) == 31
    assert hashlib.sha256(b''.join(f for _, f in fields)).hexdigest() == TAPES[0][2]
    path = pactor2.PATHS[2]
    assert [e.packet for e in got] == [(3, f[-3], spec.field_payload(f[:path.crc_bytes-3], f[-3]), True) for _, f in fields]


@pytest.mark.parametrize('long', [False, True])
@pytest.mark.parametrize('level', range(4))
@pytest.mark.parametrize('sense', [1, -1])
def test_levels_lengths_senses_swaps_and_counter_wrap(level, long, sense):
    x, fields = plant(level, long, sense=sense)
    rx, events = replay(x, (2048, 13, 4800))
    got = packets(events)
    assert [e.monitor.field for e in got] == fields
    assert [e.monitor.swapped for e in got] == [bool(i & 1) ^ (sense < 0) for i in range(5)]
    assert all(e.monitor.sense == sense for e in got)
    assert rx.stats.overloads == 0


def test_frontend_matches_reference_across_seams():
    from hfmodem.shrike.p2stream import Phasors
    x = np.random.default_rng(1127).normal(size=FS * 2 + 17)
    front = Phasors(FS)
    got = np.concatenate([front.push(x[i:i+479]) for i in range(0, len(x), 479)])
    np.testing.assert_allclose(got, p2rx.bin_phasors(x, FS), atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize('long', [False, True])
def test_two_cycle_seed_backfill_and_finite_lease(long):
    x, fields = plant(long=long, count=8, markers={1, 3})
    rx, events = replay(x)
    got = packets(events)
    assert [e.monitor.field for e in got] == fields[:6]
    limit = 20.10 if long else 15.08
    body = 3.20 if long else .72
    assert got[0].monitor.ready - (got[0].t + body) <= limit
    assert rx.stats.predicted >= 3
    assert rx.track is None and not rx.memory._copies


def test_isolated_short_seed_expires_and_releases_watermark():
    x, _ = plant(level=0, count=1, first=.25)
    x = np.pad(x, (0, 12 * FS - len(x)))
    rx = stream()
    rx.push(x[:FS], 0)
    rx.flush()
    assert rx.anchor_count == 1
    rx.push(x[FS:6*FS], FS)
    rx.flush()
    assert rx.anchor_count == 0 and rx.decoded_s > 2.0
    rx.push(x[6*FS:], 6*FS)
    assert rx.anchor_count == 0
    assert rx.decoded_s > 2.0


def test_long_backfill_stays_ahead_of_published_watermark():
    # plant's pulse shaping places the detected marker 66.25 ms after `first`.
    x, fields = plant(level=0, long=True, count=3, first=2.15875, markers={1, 2})
    rx = stream()
    rx.push(x[:6*FS], 0)
    published = rx.decoded_s
    assert published <= 2.225
    events = rx.push(x[6*FS:12*FS], 6*FS)
    backfilled = [e for e in packets(events) if e.monitor.field == fields[0]]
    assert len(backfilled) == 1
    assert abs(backfilled[0].t - 2.225) <= 1/800
    assert published <= backfilled[0].t


def test_long_phase_refit_cannot_backfill_behind_published_watermark(monkeypatch):
    from hfmodem.shrike.p2stream import Anchor

    rx = stream()
    rx.ready = 6.0
    rx._anchor(Anchor(5.0, 12, 8, 1, .99, False))
    published = rx.decoded_s
    assert published == 1.25 - 2 / 800

    rx._anchor(Anchor(8.7475, 12, 8, 1, .99, True))
    assert rx.track is not None
    assert abs(rx.track.phase() - 4.99875) < 1e-9
    rx.ready = 9.0
    rx._z = np.zeros((8000, 32), complex)
    path = rx.track.seed.path
    field = pactor2.build_field(bytes([17] * (path.crc_bytes - 3) + [0]), path)
    monkeypatch.setattr(p2rx, 'burst_window', lambda *args, **kwargs: object())
    monkeypatch.setattr(p2rx, 'decode_burst', lambda *args, **kwargs: field)
    emitted = packets(rx._drain(9.0))
    assert [round(e.t, 5) for e in emitted][:1] == [1.24875]
    assert all(e.t >= published for e in emitted)
    assert rx.decoded_s >= published and rx.stats.gaps == 0


def test_a_new_epochs_first_slot_survives_a_refit_below_its_anchor(monkeypatch):
    from hfmodem.shrike.p2stream import Anchor

    rx = stream()
    rx._anchor(Anchor(.25, 12, 0, 1, .99, False))
    rx._anchor(Anchor(1.5, 12, 0, 1, .99, True))
    rx.ready = 6.0
    rx._anchor(Anchor(5.0, 12, 8, 1, .99, False))
    published = rx.decoded_s
    rx._anchor(Anchor(8.7475, 12, 8, 1, .99, True))
    assert abs(rx.track.phase() - 4.99875) < 1e-9
    rx.ready = 12.0
    rx._z = np.zeros((round(12.0 * 800), 32), complex)
    path = rx.track.seed.path
    field = pactor2.build_field(bytes([17] * (path.crc_bytes - 3) + [0]), path)
    monkeypatch.setattr(p2rx, 'burst_window', lambda *args, **kwargs: object())
    monkeypatch.setattr(p2rx, 'decode_burst', lambda *args, **kwargs: field)
    emitted = packets(rx._drain(12.0))
    assert round(emitted[0].t, 5) == 4.99875 and emitted[0].t >= published
    assert rx.stats.gaps == 0


def test_a_replacement_seed_cannot_backfill_the_closed_epochs_slot(monkeypatch):
    from hfmodem.shrike.p2stream import Anchor

    rx = stream()
    field = pactor2.build_field(bytes([17] * (pactor2.PATHS[0].crc_bytes - 3) + [0]), pactor2.PATHS[0])
    monkeypatch.setattr(p2rx, 'burst_window', lambda *args, **kwargs: object())
    monkeypatch.setattr(p2rx, 'decode_burst', lambda *args, **kwargs: field)
    rx._z = np.zeros((round(9.0 * 800), 32), complex)
    for i, t in enumerate((.25, 1.5, 2.75, 4.0)):
        rx._anchor(Anchor(t, 12, 0, 1, .99, bool(i & 1)))
    rx.ready = 5.3
    events = rx._drain(5.3)
    rx._anchor(Anchor(5.25125, 12, 8, 1, .99, False))
    rx._anchor(Anchor(6.5, 12, 0, 1, .99, True))
    rx._anchor(Anchor(7.75, 12, 0, 1, .99, False))
    rx.ready = 9.0
    events += rx._drain(9.0)
    assert not [e for e in packets(events) if 5.2 < e.t < 5.3]


def test_a_slot_behind_the_published_watermark_is_a_counted_gap(monkeypatch):
    from hfmodem.shrike.p2stream import Anchor

    rx = stream()
    rx.ready = 6.0
    rx._anchor(Anchor(5.0, 12, 8, 1, .99, False))
    rx._published = 1.3
    rx._anchor(Anchor(8.75, 12, 8, 1, .99, True))
    rx.ready = 9.0
    rx._z = np.zeros((8000, 32), complex)
    path = rx.track.seed.path
    field = pactor2.build_field(bytes([17] * (path.crc_bytes - 3) + [0]), path)
    monkeypatch.setattr(p2rx, 'burst_window', lambda *args, **kwargs: object())
    monkeypatch.setattr(p2rx, 'decode_burst', lambda *args, **kwargs: field)
    events = rx._drain(9.0)
    assert not any(e.t < 1.3 for e in packets(events))
    assert [e.monitor.reason for e in events if e.kind == 'gap'] == ['late']
    assert rx.stats.gaps == 1 and rx.stats.lost_samples > 0


@pytest.mark.parametrize('cut,count', [(.33, 0), (.8, 1), (1.049, 1), (1.2, 2)])
def test_eof_never_completes_a_missing_suffix(cut, count):
    x, fields = plant(count=3)
    prefix = x[:round((1.25 + cut) * FS)]
    rx, events = replay(prefix)
    got = packets(events)
    assert len(got) == count
    assert all(e.t + .72 + .05 <= len(prefix)/FS + 1/800 for e in got)
    assert not rx.memory._copies and rx.track is None
    assert not packets(rx.eof())


def test_prefix_only_causality():
    x, _ = plant(count=9)
    prefix = x[:12*FS]
    _, a = replay(prefix)
    _, b = replay(np.r_[prefix, np.random.default_rng(7).normal(size=FS*4)])
    assert [(e.t, e.packet) for e in packets(a)] == [(e.t, e.packet) for e in packets(b) if e.monitor.ready <= 12]


@pytest.mark.parametrize('reason', ['gap', 'retune', 'restart'])
def test_boundary_clears_memory_and_track(reason):
    x, _ = plant(count=3)
    rx = stream()
    rx.push(x, 0)
    rx.flush()
    rx.memory._copies.append([np.ones(72), np.ones(72)])
    events = rx.gap(len(x), FS, reason=reason)
    assert [e.kind for e in events] == ['gap']
    assert rx.track is None and not rx.memory._copies
    assert rx.buffered_samples == 0
    assert rx.stats.lost_samples == FS


def test_deadline_abandons_and_counts_overload(monkeypatch, real_deadlines):
    x, _ = plant(level=3, count=3)
    called = []
    now = [100.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    def stalled(wins, path, **kw):
        called.append(path.level)
        for _ in range(20):
            now[0] += .1
            kw['on_trial']()
        pytest.fail('rotation trials continued past deadline')
    monkeypatch.setattr(p2rx, 'decode_burst', stalled)
    started = time.monotonic()
    rx, events = replay(x)
    assert time.monotonic() - started < 1.5
    assert called == [3]
    assert rx.stats.overloads == rx.stats.gaps == 1
    assert any(e.kind == 'gap' and e.monitor.reason == 'overload' for e in events)
    assert not packets(events)


@pytest.mark.parametrize('long', [False, True])
def test_windows_signal_surface_decodes_p2(monkeypatch, real_deadlines, long):
    import signal

    for name in ('SIGALRM', 'ITIMER_REAL', 'getitimer', 'setitimer', 'alarm'):
        monkeypatch.delattr(signal, name, raising=False)
    x, fields = plant(count=3, long=long)
    # Exercise the real budget without making this a machine-speed assertion.
    monkeypatch.setattr(time, 'monotonic', lambda: 100.0)
    rx, events = replay(x)
    assert [e.monitor.field for e in packets(events)] == fields
    assert rx.stats.overloads == rx.stats.gaps == 0


@pytest.mark.parametrize('stage', ['window', 'trial', 'success', 'combined'])
def test_windows_deadline_covers_the_whole_slot(monkeypatch, real_deadlines, stage):
    import signal
    from hfmodem.shrike.p2stream import Anchor

    for name in ('SIGALRM', 'ITIMER_REAL', 'getitimer', 'setitimer', 'alarm'):
        monkeypatch.delattr(signal, name, raising=False)
    rx = stream()
    rx._anchor(Anchor(.25, 12, 4, 1, .99, False))
    rx._anchor(Anchor(1.5, 12, 4, 1, .99, True))
    rx.ready = 6.0
    rx._z = np.ones((4800, 32), complex)
    path = rx.track.seed.path
    field = pactor2.build_field(bytes([17] * (path.crc_bytes - 3) + [0]), path)
    now = [100.0]
    monkeypatch.setattr(time, 'monotonic', lambda: now[0])
    # Acquisition already consumed .125 s of the .625 s short-slot budget.
    rx._acq_rate, rx._acq_duration = .1, 6.0
    calls = []

    def window(*args, **kwargs):
        now[0] += .125
        if stage == 'window':
            now[0] += .5
        return [np.ones(path.n_symbols, complex)] * 2

    def decode(wins, path, *, on_trial):
        calls.append('decode')
        on_trial()
        if stage == 'combined' and len(calls) == 1:
            now[0] += .25
            return None
        now[0] += .5
        if stage in ('trial', 'combined'):
            on_trial()
            pytest.fail('expired rotation trial was admitted')
        return field

    rx.memory._path = path
    rx.memory._copies.append([np.ones(path.n_symbols, complex)] * 2)
    monkeypatch.setattr(p2rx, 'burst_window', window)
    monkeypatch.setattr(p2rx, 'decode_burst', decode)
    events = rx._drain(6.0)
    assert not packets(events)
    assert [e.monitor.reason for e in events] == ['overload']
    assert rx.stats.overloads == rx.stats.gaps == 1
    assert rx.stats.lost_samples == round((6.0 - .25) * FS)
    assert rx.stats.trials == (0 if stage == 'window' else 2 if stage == 'combined' else 1)
    assert len(calls) == (2 if stage == 'combined' else 1)
    assert rx.track is None and not rx.memory._copies
    assert not rx.stats.slots[-1].accepted


@pytest.mark.parametrize('fixture', ['pos_vara_session', 'oracle_pactor3_dl6maa', 'pos_p1cs_ws8eoc', 'neg_ft8_local', 'neg_noise_chatham'])
def test_negative_replays(fixture):
    x = wav.read(evidence.require_input(FIXTURES / (fixture + '.wav')))
    _, events = replay(x)
    assert not packets(events)


def test_phase_wrap_bin_latch_and_ambiguous_anchors():
    from hfmodem.shrike.p2stream import Anchor
    rx = stream()
    rx._anchor(Anchor(1.249, 12, 4, 1, .99, False))
    rx._anchor(Anchor(2.501, 13, 5, 1, .98, True))
    assert rx.track is not None and rx.track.bin_pair == 12
    assert abs(rx.track.phase() - 1.25) < 1e-9
    rx._anchor(Anchor(3.75, 11, 4, 1, .97, False))
    assert rx.track.bin_pair == 12 and len(rx.track.anchors) == 3
    epoch = rx.epoch
    rx.memory._copies.append([np.ones(72), np.ones(72)])
    rx._anchor(Anchor(3.9, 12, 4, 1, .99, False))
    assert rx.track is None and rx.epoch > epoch and not rx.memory._copies


@pytest.mark.parametrize('change', ['level', 'long', 'sense', 'swap', 'bin'])
def test_conflicting_anchor_ends_epoch(change):
    from dataclasses import replace
    from hfmodem.shrike.p2stream import Anchor
    rx = stream()
    a = Anchor(.4, 12, 4, 1, .99, False)
    rx._anchor(a)
    rx._anchor(replace(a, t=1.65, swapped=True))
    assert rx.track is not None
    b = replace(a, t=2.9)
    b = replace(b, **{'level': {'k': 2}, 'long': {'k': 12}, 'sense': {'sense': -1},
                     'swap': {'swapped': True}, 'bin': {'bin_pair': 16}}[change])
    rx._anchor(b)
    assert rx.track is None and not rx.memory._copies


def test_interleaved_tracks_cannot_seed_each_other():
    from hfmodem.shrike.p2stream import Anchor
    rx = stream()
    for t, swap in [(.4, False), (.8, False), (1.65, True), (2.05, True)]:
        rx._anchor(Anchor(t, 12, 4, 1, .99, swap))
        assert rx.track is None


def test_reacquisition_cannot_reprocess_a_retired_slot():
    from hfmodem.shrike.p2stream import Anchor
    x, _ = plant(count=6)
    rx = stream()
    first = packets(rx.push(x[:6*FS], 0))
    assert first
    rx._anchor(Anchor(6.2, 20, 4, 1, .99, False))
    later = packets(rx.push(x[6*FS:], 6*FS) + rx.eof())
    assert not {e.monitor.slot for e in first} & {e.monitor.slot for e in later}


@pytest.mark.parametrize('sense', [1, -1])
def test_faded_alternating_repeats_combine_once(sense, monkeypatch):
    from hfmodem.tests.shrike.test_p2memory import A, _windows
    from hfmodem.shrike.p2stream import Anchor
    path = pactor2.PATHS[2]
    wins = [_windows(A, 1), _windows(A, 5, render_swapped=True, read_swapped=True)]
    assert all(p2rx.decode_burst(w, path) is None for w in wins)
    rx = stream()
    rx.ready = 3.0
    rx._z = np.ones((2400, 32), complex) * (1 if sense > 0 else -1j)
    rx._anchor(Anchor(.4, 12, 4, sense, .99, sense < 0))
    rx._anchor(Anchor(1.65, 12, 5, sense, .99, sense > 0))
    seen = []
    def window(z, b, t, n, order, *, swapped, slack):
        assert slack == 0 and b == 12
        assert np.all(z == (1 if sense > 0 else 1j))
        seen.append(swapped)
        return wins[len(seen)-1]
    monkeypatch.setattr(p2rx, 'burst_window', window)
    got = packets(rx._drain(2.5))
    assert len(got) == 1 and got[0].monitor.field == A and got[0].monitor.combined
    assert got[0].combined is True
    assert seen == [sense < 0, sense > 0]
    assert rx.stats.combined_accepts == 1 and not rx.memory._copies
    assert rx._drain(2.5) == []


def test_mixed_fields_do_not_deliver(monkeypatch):
    from hfmodem.tests.shrike.test_p2memory import A, B, _windows
    from hfmodem.shrike.p2stream import Anchor
    wins = iter([_windows(A, 1), _windows(B, 3)])
    rx = stream()
    rx.ready = 3.0
    rx._z = np.ones((2400, 32), complex)
    rx._anchor(Anchor(.4, 12, 4, 1, .99, False))
    rx._anchor(Anchor(1.65, 12, 5, 1, .99, True))
    monkeypatch.setattr(p2rx, 'burst_window', lambda *a, **k: next(wins))
    assert not packets(rx._drain(2.5))
    assert rx.stats.trials == 3 * 256


@pytest.mark.wall_clock
@pytest.mark.parametrize('long', [False, True])
@pytest.mark.parametrize('level', range(4))
def test_reference_clean_miss_and_combining_costs(level, long):
    from hfmodem.shrike.p2stream import Anchor
    path = (pactor2.PATHS_LONG if long else pactor2.PATHS)[level]
    cycle = 3.75 if long else 1.25
    rx = stream()
    a = Anchor(.4, 12, (level << 1) | (8 if long else 0), 1, .99, False)
    rx._anchor(a)
    rx._anchor(Anchor(.4 + cycle, 12, a.k, 1, .99, True))
    rx.ready = .4 + 2 * cycle
    rx._z = np.exp(2j * np.pi * np.random.default_rng(1127).random((round(rx.ready*800), 32)))
    start = time.monotonic()
    events = rx._drain(rx.ready)
    elapsed = time.monotonic() - start
    print(f'SL{level+1} {"long" if long else "short"} miss/combine {elapsed*1000:.2f} ms, trials={rx.stats.trials}, overloads={rx.stats.overloads}')
    assert not packets(events)
    assert rx.stats.trials > 0
    if level == 3 and rx.stats.overloads:      # a slower machine runs out of its half cycle
        assert rx.stats.overloads == 1 and any(e.kind == 'gap' for e in events)
        assert elapsed < cycle * .5 + .1
    else:
        if rx.stats.overloads:
            slow = max(rx.stats.slots, key=lambda s: s.seconds)
            within(slow.seconds, f'SL{level+1} {"long" if long else "short"} slot t={slow.t:.4g} cost',
                   at_most=cycle * .5)
        assert rx.stats.overloads == 0
        assert rx.stats.trials == 3 * (2 * (1 << path.bits_per_cell))**2


@pytest.mark.parametrize('sense', [1, -1])
def test_faded_repeat_audio_through_stream(sense):
    from hfmodem.tests.shrike.test_p2_memory_live import _faded
    from scipy.signal import hilbert
    seeds = (1, 3) if sense > 0 else (3, 4)
    first, field = _faded(seeds[0])
    second, _ = _faded(seeds[1])
    clean, _ = plant(count=2, first=.26875)
    if sense < 0:
        clean = (hilbert(clean) * np.exp(2j*np.pi*25*np.arange(len(clean))/FS)).real
    x = np.zeros(round(6.3*FS))
    x[:len(clean)] = clean
    x[round(2.5*FS):round(2.5*FS)+len(first)] += first
    x[5*FS:5*FS+len(second)] += second
    if sense < 0:
        x = (np.conj(hilbert(x)) * np.exp(4j*np.pi*1500*np.arange(len(x))/FS)).real
    rx, events = replay(x, (480, 2048, 7))
    got = [e for e in packets(events) if e.t > 2.5]
    assert [e.monitor.field for e in got] == [field], (p2rx.find_markers(x, FS, .94), list(rx.stats.slots))
    assert got[0].monitor.combined and rx.stats.combined_accepts == 1


@pytest.mark.parametrize('next_level,next_long', [(0, False), (1, True)])
def test_geometry_changes_on_audio(next_level, next_long):
    a, fa = plant(count=3)
    b, fb = plant(level=next_level, long=next_long, count=3)
    _, events = replay(np.r_[a, b])
    got = packets(events)
    assert [e.monitor.field for e in got] == fa + fb
    assert got[2].monitor.epoch < got[3].monitor.epoch


def test_isolated_false_marker_never_opens_a_grid():
    x, _ = plant(count=1)
    _, events = replay(x)
    assert [e.kind for e in events] == ['detect']


@pytest.mark.parametrize('fixture', sorted(p.stem for p in FIXTURES.glob('*.wav')
    if not p.stem.startswith('pos_p2') and p.stem not in {
        'pos_vara_session', 'oracle_pactor3_dl6maa', 'pos_p1cs_ws8eoc',
        'neg_ft8_local', 'neg_noise_chatham'}))
def test_remaining_regress_replays(fixture):
    x = wav.read(evidence.require_input(FIXTURES / (fixture + '.wav')))
    _, events = replay(x)
    assert not packets(events)


def test_overload_retains_marker_veto_without_retaining_audio(monkeypatch):
    from hfmodem.shrike.p2stream import DeadlineExceeded
    x, _ = plant(level=3, count=3)
    def stop(*a, **kw):
        raise DeadlineExceeded
    monkeypatch.setattr(p2rx, 'decode_burst', stop)
    rx = stream()
    rx.push(x, 0)
    events = rx.flush()
    assert rx.stats.overloads == 1 and rx.buffered_samples == 0
    assert len(rx.frames(0, len(x)/FS)) == 3
    assert len([e for e in events if e.kind == 'detect']) == 3


def test_overload_counts_all_abandoned_audio(monkeypatch):
    from hfmodem.shrike.p2stream import Anchor, DeadlineExceeded
    rx = stream()
    rx._anchor(Anchor(.25, 12, 4, 1, .99, False))
    rx._anchor(Anchor(1.5, 12, 4, 1, .99, True))
    rx.ready = 6.0
    rx._z = np.ones((4800, 32), complex)
    monkeypatch.setattr(p2rx, 'burst_window', lambda *a, **k: np.ones((72, 4)))
    monkeypatch.setattr(p2rx, 'decode_burst', lambda *a, **k: (_ for _ in ()).throw(DeadlineExceeded))
    gaps = [e for e in rx._drain(6) if e.kind == 'gap']
    lost = round(6 * FS) - round(.25 * FS)
    assert len(gaps) == 1
    assert gaps[0].t == .25
    assert gaps[0].monitor.lost_samples == rx.stats.lost_samples == lost


def test_repeated_overload_prunes_old_markers(monkeypatch):
    from hfmodem.shrike import p2stream
    from hfmodem.shrike.p2stream import Anchor
    rx = stream()
    monkeypatch.setattr(p2stream.Phasors, 'push', lambda self, x: np.empty((0, 32), complex))
    monkeypatch.setattr(p2rx, 'markers_from_phasors', lambda *a: [])
    for _ in range(12):
        rx._pending = np.zeros(6 * FS)
        rx.markers.append(Anchor(rx.ready + .25, 12, 12, 1, .99, False))
        rx._overloaded = True
        rx.flush()
        assert all(a.t >= rx.ready - rx.RING_S for a in rx.markers)
        assert len(rx.markers) <= 4


def test_short_eof_tail_keeps_complete_slot_budget(monkeypatch):
    from contextlib import contextmanager
    from hfmodem.shrike import p2stream
    from hfmodem.shrike.p2stream import Anchor, Track
    from collections import deque
    rx = stream()
    seed = Anchor(5.23125, 12, 4, 1, .99, False)
    rx.track = Track(seed, 12, deque([seed]), next_slot=0)
    rx.ready = 6.0
    rx._z = np.ones((4800, 32), complex)
    rx._pending = np.zeros(60)
    monkeypatch.setattr(p2stream.Phasors, 'push', lambda self, x: np.empty((0, 32), complex))
    monkeypatch.setattr(p2rx, 'markers_from_phasors', lambda *a: [])
    monkeypatch.setattr(p2rx, 'burst_window', lambda *a, **k: None)
    ticks = iter([0.0, .001])
    monkeypatch.setattr(p2stream.time, 'monotonic', lambda: next(ticks, .001))
    budgets = []
    @contextmanager
    def capture(seconds):
        budgets.append(seconds)
        yield
    monkeypatch.setattr(p2stream, 'deadline', capture)
    rx.flush()
    assert budgets == [pytest.approx(.624, abs=.002)]
    assert rx.stats.overloads == 0
