# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Table-free observation on synthetic recordings: geometry, reference-column
classification, admission and phase-cell accumulation."""
from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.kestrel.banks import observe as air


def references():
    """The built-in tables' reference geometry, which only a test may assume."""
    from hfmodem.kestrel.rx import tablegen
    out = {}
    for record, g in air._BW500.items():
        cols = tablegen.bw500_ref_cols(record)
        stride = 2 if record == 0 else 1
        bins = g.first + (tablegen.bw500_alloc(record)[cols] - g.first
                          + stride * tablegen.bw500_map2(record)) % g.span
        out[record] = air.Reference(tuple(map(int, cols)), tuple(map(int, bins)))
    return out


@pytest.fixture(autouse=True)
def synthetic_receive_only_logs(tmp_path):
    # Synthetic recordings are station sessions whose logs show no transmission.
    (tmp_path / 'provenance.json').write_text('{}')
    (tmp_path / 'host.jsonl').write_text('')
    (tmp_path / 'arm.log').write_text('')


def _tones(bins, fft, rng, offset=.17):
    n = np.arange(fft)
    phases = rng.uniform(-np.pi, np.pi, len(bins))
    return (.24 * np.sin(2 * np.pi * (np.asarray(bins)[:, None] + offset)
                         * n / fft + phases[:, None])).ravel()


def _write(path, x, rate=air.FS):
    wavfile.write(path, rate, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    return path


def _fixture(tmp_path, *, family=None, geometry=None, offset=.17):
    rng = np.random.default_rng(61)
    g = geometry or air._GEOMETRIES[1]
    bins = rng.integers(g.first, g.first + g.span, g.cols + g.lead)
    header = 50 + 2 * rng.integers(0, 12, 32)
    lead = air.FS // 2 + int(rng.integers(0, g.fft))
    pieces = [np.zeros(lead)]
    if family:
        pieces += [_tones(header, 2048, rng, offset=offset * 2048 / g.fft), np.zeros(1536)]
    pieces += [_tones(bins, g.fft, rng, offset=offset), np.zeros(air.FS // 2)]
    x = np.concatenate(pieces)
    x += rng.normal(0, .012, len(x))
    path = _write(tmp_path / 'receive.wav', x)
    return path, bins[g.lead:], header, lead


def _index_burst(record, *, seed=5, extra=0, fade=0, tail_fade=0):
    """A BW500 index burst whose reference columns light the built-in bins.

    ``extra`` appends columns after the frame, ``fade`` silences the frame's
    last columns, ``tail_fade`` weakens them below detection: each moves the
    envelope off the record's length without touching its references.
    """
    rng = np.random.default_rng(seed)
    g = air._BW500[record]
    ref = references()[record]
    body = rng.integers(g.first, g.first + g.span, g.cols)
    body[list(ref.cols)] = ref.bins
    training = rng.integers(g.first, g.first + g.span, g.lead)
    bins = np.r_[training, body, rng.integers(g.first, g.first + g.span, extra)]
    tones = _tones(bins, g.fft, rng)
    end = (g.lead + g.cols) * g.fft
    if fade:
        tones[end - fade * g.fft:end] = 0
    if tail_fade:
        tones[end - tail_fade * g.fft:end] *= .001
    lead = air.FS + 333
    x = np.r_[np.zeros(lead), tones, np.zeros(air.FS)]
    x += rng.normal(0, .012, len(x))
    return x, body, lead + g.lead * g.fft


def _index_rows(frames):
    return [r for _, _, rows in frames for r in rows if r['kind'] == 'index']


def test_index_timing_bins_and_schema(tmp_path):
    path, expected, _, lead = _fixture(tmp_path)
    stream = io.StringIO()
    rows = air.observe([path], stream, bw=500)
    assert len(rows) == 1
    row = rows[0]
    assert row['kind'] == 'index' and row['bw'] == 500
    assert np.mean(np.asarray(row['lit'][:len(expected)]) == expected[:len(row['lit'])]) >= .95
    assert abs(row['source']['start'] - lead) < 128
    assert 4 - row['col0'] in row['offsets']
    assert len(row['conf']) == len(row['lit'])
    assert sum(c >= .9 for c in row['conf']) >= .95 * len(expected)
    assert {'kind', 'bw', 'record', 'first', 'span', 'fft', 'bits', 'lit', 'conf', 'col0',
            'offsets', 'training', 'source', 'frame_id'} <= set(row)
    source = row['source']
    assert source['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert source['origin'] == 'onair-rx' and source['receiver'] == 'station'
    assert source['remote'] is None and source['utc'] is None
    assert json.loads(stream.getvalue()) == row


def test_per_tone_energies_follow_the_lit_bins(tmp_path):
    path, _, _, _ = _fixture(tmp_path)
    row, = air.observe([path], io.StringIO(), bw=500)
    energies = np.asarray(row['energies'])
    assert energies.shape == (len(row['lit']), row['span'] + 2 * air._margin(row['fft']))
    lit = [(j, k) for j, k in enumerate(row['lit']) if k is not None]
    assert all(energies[j].argmax() + row['energy_first'] == k for j, k in lit)
    assert np.median([energies[j].max() for j, _ in lit]) > 100


@pytest.mark.parametrize('family', ['beacon', 'cq'])
def test_header_and_body(tmp_path, family):
    g = air._GEOMETRIES[1] if family == 'beacon' else air._CQ
    path, bins, tones, _ = _fixture(tmp_path, family=family, geometry=g)
    rows = air.observe([path], io.StringIO(), bw=500)
    assert len(rows) == 2
    h, body = rows
    assert h['family'] == body['family'] == family
    assert h['tones'] == tones.tolist()
    assert np.mean(np.asarray(body['lit']) == bins) >= .95
    assert h['source'] == body['source'] and h['frame_id'] == body['frame_id']
    assert h['offset_bins'] == pytest.approx(.17 * 2048 / g.fft, abs=.15)
    assert body['record'] == (1 if family == 'beacon' else None)
    assert len(body['training'] or []) == g.lead


@pytest.mark.parametrize('g', [g for g in air._GEOMETRIES if g != air._GEOMETRIES[1]])
def test_other_index_geometries(tmp_path, g):
    path, bins, _, _ = _fixture(tmp_path, geometry=g)
    rows = air.observe([path], io.StringIO(), bw=g.bw)
    assert len(rows) == 1
    row = rows[0]
    assert (row['bw'], row['fft'], row['span']) == (g.bw, g.fft, g.span)
    assert row['record'] == g.record
    assert row['bits'] == g.bits
    assert np.mean(np.asarray(row['lit']) == bins) >= .95


def test_tx_exclusion(tmp_path):
    path, _, _, lead = _fixture(tmp_path, family='beacon')
    (tmp_path / 'arm.log').write_text('tx_event ' + json.dumps({
        'ptt_start_sample': lead + 30000, 'ptt_end_sample': lead + 40000}) + '\n')
    assert air.observe([path], io.StringIO(), bw=500) == []


def test_host_tx_exclusion_and_log_delay(tmp_path):
    path, _, _, lead = _fixture(tmp_path)
    (tmp_path / 'provenance.json').write_text(json.dumps({'started_utc': '2026-01-01T00:00:00Z'}))
    (tmp_path / 'host.jsonl').write_text('\n'.join(json.dumps(e) for e in [
        {'utc': '2026-01-01T00:00:00.6Z', 'raw': 'PTT ON'},
        {'utc': '2026-01-01T00:00:01Z', 'raw': 'PTT OFF'}]))
    assert air.observe(path, io.StringIO(), bw=500) == []
    (tmp_path / 'arm.log').write_text('tx_event ' + json.dumps({
        'ptt_start_sample': 0, 'ptt_end_sample': 19200}) + '\n')
    session = air.Session(path, air.FS, 300000)
    assert session.log_shift == pytest.approx(.6)
    assert session.sample('2026-01-01T00:00:02Z') == 67200


def test_weak_columns_are_null(tmp_path):
    path, _, _, lead = _fixture(tmp_path)
    rate, x = wavfile.read(path)
    a = lead + (4 + 80) * 1024
    x[a:a + 1024] = 0
    wavfile.write(path, rate, x)
    rows = air.observe(path, io.StringIO(), bw=500)
    assert rows[0]['lit'][80] is None
    assert rows[0]['conf'][80] == 0


@pytest.mark.parametrize('record', [1, 2])
@pytest.mark.parametrize('error', [-2, 2])
def test_reference_columns_classify_records_one_and_two_off_length(record, error):
    """Two columns of envelope error make record 1 look as long as record 2 and
    the reverse; their reference columns still say which record it is."""
    x, body, start = _index_burst(record, extra=max(error, 0), fade=max(-error, 0))
    g = air._BW500[record]
    row, = _index_rows(air._frames(x, 500, 5., references=references()))
    assert row['record'] == record and 'reason' not in row
    assert row['reference']['score'] >= 22
    assert row['family'] == 'session'
    assert row['training'] is not None and row['col0'] == g.lead
    assert len(row['lit']) == g.cols
    lit = np.asarray([-1 if v is None else v for v in row['lit']])
    assert np.mean(lit[:g.cols - 2] == body[:g.cols - 2]) >= .95
    unaided, = _index_rows(air._frames(x, 500, 5.))
    assert unaided['record'] != record
    if unaided['record'] is None:
        assert unaided['reason']


def test_unmatched_references_leave_the_record_open():
    x, _, _ = _index_burst(1)
    wrong = {r: air.Reference(ref.cols, tuple(air._BW500[r].first + (b - air._BW500[r].first + 5)
                                             % air._BW500[r].span for b in ref.bins))
             for r, ref in references().items()}
    row, = _index_rows(air._frames(x, 500, 5., references=wrong))
    assert row['record'] is None
    assert row['reason'].startswith('reference columns unmatched')
    assert set(range(-2, 3)) <= set(row['offsets'])


def test_two_frame_burst_anchors_each_frame_on_its_references():
    rng = np.random.default_rng(13)
    g, ref = air._BW500[1], references()[1]
    frames = [rng.integers(g.first, g.first + g.span, g.cols) for _ in range(2)]
    for body in frames:
        body[list(ref.cols)] = ref.bins
    bins = np.r_[rng.integers(g.first, g.first + g.span, g.lead), *frames]
    x = np.r_[np.zeros(24317), _tones(bins, g.fft, rng), np.zeros(24000)]
    x[24317 + (g.lead + 2 * g.cols - 3) * g.fft:] *= .01
    x += rng.normal(0, .012, len(x))
    first, second = _index_rows(air._frames(x, 500, 5., references=references()))
    assert first['record'] == second['record'] == 1
    assert first['col0'] == g.lead and second['col0'] == 0 and second['training'] is None
    for row, body in zip((first, second), frames):
        assert np.mean(np.asarray(row['lit'][:200]) == body[:200]) >= .95


def test_faded_tail_burst_is_emitted_not_dropped(tmp_path):
    x, body, start = _index_burst(0, tail_fade=30)
    frames = list(air._frames(x, 500, 5., references=references()))
    row, = _index_rows(frames)
    assert row['record'] == 0 and row['reference']['score'] >= 18
    assert abs((frames[0][0] + row['col0'] * row['fft']) - start) < 64
    assert sum(v is None for v in row['lit'][-30:]) >= 25
    assert np.mean(np.asarray(row['lit'][:90]) == body[:90]) >= .95
    unaided = [r for _, _, rows in air._frames(x, 500, 5.) for r in rows]
    assert unaided and all(r['reason'] for r in unaided if r['record'] is None)


def test_every_rejection_carries_a_reason(tmp_path):
    rng = np.random.default_rng(3)
    t = np.arange(air.FS)
    control = .2 * np.sin(2 * np.pi * 1500 * t / air.FS)
    noise_burst = rng.normal(0, .2, 3 * air.FS) * np.sin(2 * np.pi * 1500 * np.arange(3 * air.FS) / air.FS)
    faded, _, _ = _index_burst(0, tail_fade=30)
    record_one, _, _ = _index_burst(1, fade=2, seed=9)
    x = np.r_[np.zeros(air.FS), control, np.zeros(air.FS), noise_burst, np.zeros(air.FS),
              faded, record_one]
    x += rng.normal(0, .012, len(x))
    path = _write(tmp_path / 'receive.wav', x)
    rows = air.observe(path, io.StringIO(), bw=500)
    open_rows = [r for r in rows if r['kind'] in ('index', 'burst') and r['record'] is None]
    assert open_rows and all(r['reason'] for r in open_rows)
    assert any(r['kind'] == 'burst' for r in open_rows)
    summary = air.summarize(rows)
    assert sum(summary['reasons'].values()) == len({r['frame_id'] for r in open_rows})
    classified = air.observe(path, io.StringIO(), bw=500, references=references())
    records = sorted(r['record'] for r in classified if r['kind'] == 'index')
    assert records == [0, 1]
    assert all(r['reason'] for r in classified if r['record'] is None)


def test_no_tables_even_when_receivers_are_poisoned(tmp_path, monkeypatch):
    from hfmodem.kestrel.rx import tablegen, cq, beacon

    def forbidden(*args, **kwargs):
        raise AssertionError('observer touched a recovery table or decoder')

    for module in (tablegen, cq, beacon):
        for name, value in vars(module).copy().items():
            if not name.startswith('_') and (callable(value) or module is not tablegen):
                monkeypatch.setattr(module, name, forbidden)
    tree = ast.parse(Path(air.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(n.name.split('.')[-1] not in {'cq', 'beacon', 'tablegen'}
                       for n in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or '').split('.')[-1] not in {'cq', 'beacon', 'tablegen'}
            assert not set(n.name for n in node.names) & {'cq', 'beacon', 'tablegen'}
    path, _, _, _ = _fixture(tmp_path, family='beacon')
    assert len(air.observe(path, io.StringIO(), bw=500)) == 2


def test_standalone_header(tmp_path):
    rng = np.random.default_rng(20)
    tones = 50 + 2 * rng.integers(0, 12, 32)
    x = np.concatenate([np.zeros(24071), _tones(tones, 2048, rng), np.zeros(24000)])
    x += rng.normal(0, .01, len(x))
    path = _write(tmp_path / 'header.wav', x)
    rows = air.observe(path, io.StringIO(), bw=500, kinds='header')
    assert len(rows) == 1
    assert rows[0]['tones'] == tones.tolist()
    assert rows[0]['family'] is None and rows[0]['offset_bins'] is None


def test_measured_cq_training(tmp_path):
    rng = np.random.default_rng(8)
    header = 50 + 2 * rng.integers(0, 12, 32)
    bins = rng.integers(54, 75, 94)
    x = np.concatenate([np.zeros(24071), _tones(header, 2048, rng), np.zeros(1536),
                        _tones(bins, 2048, rng), np.zeros(24000)])
    x += rng.normal(0, .01, len(x))
    path = _write(tmp_path / 'receive.wav', x)
    h, body = air.observe(path, io.StringIO(), bw=500)
    assert body['training'] == bins[:2].tolist()
    assert body['col0'] == 2
    assert body['lit'] == bins[2:].tolist()


def test_session_metadata_windows_and_limit(tmp_path):
    path, _, _, _ = _fixture(tmp_path, family='beacon')
    (tmp_path / 'provenance.json').write_text(json.dumps({
        'started_utc': '2026-01-01T00:00:00Z', 'dial_hz': 7105000}))
    (tmp_path / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in [
        {'kind': 'state', 'utc': '2026-01-01T00:00:00Z', 'dial_hz': 7108000},
        {'kind': 'heard', 'utc': '2026-01-01T00:00:07Z', 'call': 'KG9B'}]))
    h, body = air.observe(tmp_path, io.StringIO(), bw=500, limit=1)
    assert body['source']['dial_hz'] == 7108000
    assert body['source']['remote'] == 'KG9B'
    assert air._timestamp(body['source']['utc']) == pytest.approx(
        air._timestamp('2026-01-01T00:00:00Z') + body['source']['start'] / air.FS)
    assert h['source'] == body['source']
    with pytest.raises(ValueError, match='limit'):
        air.observe(path, io.StringIO(), limit=0)


def test_connected_partner_is_the_call_that_is_not_ours(tmp_path):
    path, _, _, _ = _fixture(tmp_path)
    (tmp_path / 'provenance.json').write_text(json.dumps({'started_utc': '2026-01-01T00:00:00Z'}))
    (tmp_path / 'host.jsonl').write_text('\n'.join(json.dumps(e) for e in [
        {'t': 1.0, 'raw': 'MYCALL N0CALL'},
        {'utc': '2026-01-01T00:00:00.1Z', 'raw': 'CONNECTED K0SI N0CALL 500'}]))
    row, = air.observe(path, io.StringIO(), bw=500)
    assert row['source']['remote'] == 'K0SI'


def test_station_one_header_bin_high(tmp_path):
    path, bins, tones, _ = _fixture(tmp_path, family='beacon', offset=.5)
    header, body = air.observe(path, io.StringIO(), bw=500)
    assert header['family'] == 'beacon'
    assert header['tones'] == (tones + 1).tolist()
    assert header['offset_bins'] == pytest.approx(1, abs=.2)
    measured = np.asarray([-1000 if k is None else k for k in body['lit']])
    assert np.mean(np.isin(measured - bins, [0, 1])) >= .95


def test_uncalibrated_log_windows_keep_startup_headroom(tmp_path):
    path, _, _, _ = _fixture(tmp_path)
    (tmp_path / 'provenance.json').write_text(json.dumps({
        'started_utc': '2026-01-01T00:00:00Z'}))
    (tmp_path / 'events.jsonl').write_text(json.dumps({
        'kind': 'heard', 'utc': '2026-01-01T00:01:00Z', 'call': 'KG9B'}) + '\n')
    session = air.Session(path, air.FS, 120 * air.FS)
    assert list(session.windows(True)) == [(20 * air.FS, 65 * air.FS)]


@pytest.mark.parametrize('g', [air._GEOMETRIES[1], air._GEOMETRIES[-1]])
def test_multiple_index_frames(tmp_path, g):
    rng = np.random.default_rng(13)
    bins = rng.integers(g.first, g.first + g.span, g.lead + 2 * g.cols)
    x = np.concatenate([np.zeros(24317), _tones(bins, g.fft, rng), np.zeros(24000)])
    x += rng.normal(0, .012, len(x))
    path = _write(tmp_path / 'receive.wav', x)
    rows = air.observe(path, io.StringIO(), bw=g.bw)
    assert len(rows) == 2
    for frame, row in enumerate(rows):
        assert row['record'] == g.record
        expected = bins[g.lead + frame * g.cols:g.lead + (frame + 1) * g.cols]
        assert np.mean(np.asarray(row['lit']) == expected) >= .95
    assert rows[0]['frame_id'] != rows[1]['frame_id']
    assert rows[1]['col0'] == 0 and rows[1]['training'] is None


def _tone_burst(g, seed=41):
    rng = np.random.default_rng(seed)
    count = 8 + g.columns
    row = rng.integers(0, 128, (len(g.stagger), count))
    data = np.cumsum(rng.integers(0, g.order, row.shape), axis=1) * (128 / g.order)
    cells = np.exp(2j * np.pi * (data - row) / 128)
    n0 = 8192 + 137
    pulse = air._PULSES[g.pulse]
    x = np.zeros(n0 + (count + 5) * 512 + 8192)
    for band, centre in enumerate(g.centres):
        for t in range(count):
            mid = n0 + g.stagger[band] + t * 512
            at = mid + np.arange(len(pulse)) - len(pulse) // 2
            x[at] += .15 * pulse * np.real(cells[band, t] * np.exp(2j * np.pi * centre * at / air.FS))
    x += rng.normal(0, .005, len(x))
    return x, row, cells, n0


@pytest.mark.parametrize('g', [air._TONES[0], air._TONES[1], air._TONES[2], air._TONES[3]])
def test_tone_lattice_increments(g):
    x, row, cells, n0 = _tone_burst(g)
    got, measured, conf = air._tone_cells(x, g, n0 - 200, n0 + len(cells[0]) * 512)
    assert abs(measured - n0) < 12
    phase = np.angle(got[:, 8:] * np.conj(got[:, 8:9])) * 128 / (2 * np.pi)
    expected = -np.diff(row[:, 8:], axis=1)
    modulus = 128 / g.order
    error = (np.diff(phase, axis=1) - expected + modulus / 2) % modulus - modulus / 2
    assert np.mean(abs(error) <= 1) >= .95
    assert np.mean(conf[:, 8:] >= .9) >= .95


def _ofdm_burst(bw=500, seed=71):
    rng = np.random.default_rng(seed)
    first, carriers = {500: (27, 11), 2300: (8, 49), 2750: (3, 59)}[bw]
    row = rng.integers(0, 128, (153, carriers))
    data = np.cumsum(rng.integers(0, 4, row.shape), axis=0) * 32
    cells = np.exp(2j * np.pi * (data - row) / 128)
    blocks = []
    for v in cells:
        spec = np.zeros(1024, complex)
        spec[first:first + carriers] = v
        z = np.fft.ifft(spec) * 40
        # 32-sample blend followed by 96 clean prefix samples, matching the
        # CP geometry; no scramble, reference or constellation table is used.
        block = np.r_[z[-128:], z].real
        block[:32] *= np.sin(np.linspace(0, np.pi / 2, 32)) ** 2
        blocks.append(block)
    x = np.r_[np.zeros(7013), np.concatenate(blocks), np.zeros(8192)]
    x += rng.normal(0, .002, len(x))
    return x, row, cells, first, carriers


@pytest.mark.parametrize('bw', [500, 2300, 2750])
def test_ofdm_lattice_increments(bw):
    x, row, expected, first, carriers = _ofdm_burst(bw)
    got, cfo, origin, score = air._cell_grid(x)
    assert score > .9
    energy = np.mean(abs(got[:, first:first + carriers]) ** 2, axis=1)
    start = np.flatnonzero(energy > .5 * energy.max())[0]
    got = got[start:start + len(row), first:first + carriers]
    phase = np.angle(got * np.conj(got[:1])) * 128 / (2 * np.pi)
    error = (np.diff(phase, axis=0) + np.diff(row, axis=0) + 16) % 32 - 16
    assert np.mean(abs(error) <= 1) >= .95
    assert abs(cfo) < .05


def test_tap_tx_mapping_and_attribution(tmp_path):
    # Tap starts before the modem capture; deliberately unrelated provenance
    # UTC ensures only the independently measured envelope can align them.
    rate = air.FS
    shift = 3 * rate
    plays = [(rate, 2 * rate), (8 * rate, rate), (14 * rate, 2 * rate)]
    x = np.zeros(23 * rate)
    t = np.arange(len(x))
    for a, n in plays:
        x[a + shift:a + shift + n] = .2 * np.sin(2 * np.pi * 1500 * t[:n] / rate)
    x[7 * rate:10 * rate] = .08 * np.sin(2 * np.pi * 1300 * t[:3 * rate] / rate)
    path = _write(tmp_path / 'tap.wav', x)
    (tmp_path / 'tap.json').write_text(json.dumps({'started_utc': '2026-01-01T00:00:00Z'}))
    lines = []
    for i, (a, n) in enumerate(plays):
        lines += [f'timing event=play_start capture_samples={a} waveform_samples={n}',
                  f'timing event=play_return capture_samples={a + n}']
        if i == 0:
            lines.append("  rx K0SI's over at level 5")
    (tmp_path / 'arm.log').write_text('\n'.join(lines))
    session = air.TapSession(path, rate, len(x))
    assert session.clock_evidence is not None
    assert session.clock_evidence['shift_samples'] == pytest.approx(shift, abs=rate * .05)
    assert session.attributed(7 * rate, 10 * rate)
    assert not session.attributed(4 * rate, 6 * rate)
    assert any(a < 5 * rate < b for a, b in session.tx)
    source = session.source(7 * rate, 10 * rate, 'digest')
    assert source['remote'] == 'K0SI' and source['clock']['matched_tx'] == 3
    # Missing labels and insufficient clock evidence must fail closed.
    (tmp_path / 'arm.log').write_text('\n'.join(lines[:2]))
    assert list(air.TapSession(path, rate, len(x)).windows(True)) == []


def test_new_paths_never_call_receiver_tables(tmp_path, monkeypatch):
    import builtins
    original_import = builtins.__import__
    forbidden = {'tablegen', 'cq', 'beacon', 'varatone', 'varaofdm',
                 'varahf500', 'varahf2300'}

    def guarded_import(name, *args, **kwargs):
        assert not set(name.split('.')) & forbidden, name
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded_import)
    g = air._TONES[2]
    x, _, _, n0 = _tone_burst(g)
    tone = list(air._tone_observations(x, 500, n0 - 200, n0 + (8 + g.columns) * 512))
    assert tone and len(tone[0][2]) == 3
    x, _, _, _, _ = _ofdm_burst()
    ofdm = list(air._ofdm_observations(x, 500, 7013, 7013 + 153 * 1152))
    assert ofdm and ofdm[0][2][0]['order'] == 8
    assert ofdm[0][2][0]['record'] is None
    assert ofdm[0][2][0]['record_candidates'] == list(range(6, 11))
    for kind, x in [('tone', _tone_burst(g)[0]), ('ofdm', _ofdm_burst()[0])]:
        path = _write(tmp_path / f'{kind}.wav', x)
        rows = air.observe(path, io.StringIO(), bw=500, kinds=kind)
        assert rows and all(r['kind'] == kind for r in rows)
        assert all(r['source']['origin'] == 'onair-rx' for r in rows)


def test_source_calibrated_utc(tmp_path):
    path, _, _, _ = _fixture(tmp_path)
    (tmp_path / 'provenance.json').write_text(json.dumps({'started_utc': '2026-01-01T00:00:00Z'}))
    (tmp_path / 'host.jsonl').write_text(json.dumps({'utc': '2026-01-01T00:00:00.6Z', 'raw': 'PTT ON'}))
    (tmp_path / 'arm.log').write_text('tx_event ' + json.dumps({'ptt_start_sample': 0,
                                                             'ptt_end_sample': 19200}))
    session = air.Session(path, air.FS, 300000)
    assert air._timestamp(session.source(air.FS, 2 * air.FS, 'sha')['utc']) == pytest.approx(
        session.started + 1.6)


def test_cw_repetition_is_not_ofdm():
    # A single CW tone has perfect lag-1024 coherence, but lacks the carrier set.
    n = np.arange(153 * 1152)
    x = np.r_[np.zeros(7013), .2 * np.cos(2 * np.pi * 1500 * n / air.FS), np.zeros(8192)]
    assert air._cell_grid(x)[3] > .9
    assert list(air._ofdm_observations(x, 500, 7013, 7013 + len(n))) == []


@pytest.mark.parametrize('bits', [16, 24, 32])
def test_flac_decoder_reads_only_requested_samples(tmp_path, monkeypatch, bits):
    monkeypatch.setattr(air.executables, 'executable_path', lambda name: '/fixture/flac.exe')
    from types import SimpleNamespace
    rng = np.random.default_rng(28)
    raw = rng.integers(-10000, 10000, (10000, 2)).astype(np.int32)
    flac = tmp_path / 'receive.flac'
    # STREAMINFO plus a stub decoder isolate our seek/count/scaling contract;
    # the hermetic test policy forbids native codec subprocesses.
    header = bytearray(42)
    header[:8] = b'fLaC' + bytes([0, 0, 0, 34])
    packed = (air.FS << 44) | (1 << 41) | ((bits - 1) << 36) | len(raw)
    header[18:26] = packed.to_bytes(8, 'big')
    flac.write_bytes(header)
    selected = raw[101:456]
    if bits == 24:
        values = selected.ravel().astype(np.uint32)
        decoded = np.column_stack([values & 255, (values >> 8) & 255,
                                   (values >> 16) & 255]).astype(np.uint8).tobytes()
    else:
        decoded = selected.astype({16: '<i2', 32: '<i4'}[bits]).tobytes()
    commands = []

    def checked(command, **kwargs):
        assert command[0] == '/fixture/flac.exe'
        assert '--skip=101' in command and '--until=456' in command
        assert '--force-raw-format' in command
        assert command[-1] == str(flac)
        commands.append(command)
        return SimpleNamespace(stdout=decoded)

    def no_whole_restore(*args, **kwargs):
        raise AssertionError('FLAC path restored the whole WAV')

    monkeypatch.setattr(air.subprocess, 'run', checked)
    monkeypatch.setattr(air.wav, 'read', no_whole_restore)
    assert air._recording_info(flac) == (air.FS, len(raw))
    got = air._read_audio(flac, start=101, stop=456)
    expected = raw[101:456, 0].astype(float) / (1 << (bits - 1))
    np.testing.assert_array_equal(got, expected)
    assert len(commands) == 1


def test_native_tx_counter_allows_quick_remote_ofdm_reply(tmp_path):
    x = np.r_[np.zeros(air.FS), _ofdm_burst()[0]]
    path = _write(tmp_path / 'receive.wav', x)
    (tmp_path / 'arm.log').write_text('tx_event ' + json.dumps({
        'ptt_start_sample': 0, 'ptt_end_sample': air.FS}))
    rows = air.observe(path, io.StringIO(), bw=500, kinds='ofdm')
    assert len(rows) == 1
    assert .1 * air.FS < rows[0]['source']['start'] - air.FS < .5 * air.FS


def test_tone_body_isolated_from_adjacent_single_tone_control():
    g = air._TONES[4]  # BW2300, four simultaneous bands
    x, _, _, n0 = _tone_burst(g)
    control = .15 * np.cos(2 * np.pi * 1500 * np.arange(air.FS) / air.FS)
    x = np.r_[np.zeros(10000), control, x[n0 - 1000:]]
    bursts = air._energy_bursts(x)
    assert bursts
    rows = [r for a, b in bursts for _, _, frame in air._tone_observations(x, 2300, a, b)
            for r in frame]
    assert len(rows) == 4 and all(r['record'] == g.record for r in rows)


def test_gateway_index_body_after_adjacent_control(tmp_path):
    g = next(g for g in air._GEOMETRIES if g.bw == 2300 and g.record == 3)
    path, expected, _, lead = _fixture(tmp_path, geometry=g, offset=0)
    _, raw = wavfile.read(path)
    control = .24 * np.cos(2 * np.pi * 1500 * np.arange(22560) / air.FS)
    x = np.r_[np.zeros(24000), control, raw[lead - 1000:].astype(float) / 32767]
    rows = _index_rows(air._frames(x, 2300, 5., compound=True))
    assert len(rows) == 1 and rows[0]['record'] == 3
    assert np.mean(np.asarray(rows[0]['lit']) == expected) >= .95


@pytest.mark.parametrize('record', [1, 2])
def test_compound_index_keeps_training_length_ambiguity(tmp_path, record):
    g = next(g for g in air._GEOMETRIES if g.bw == 2300 and g.record == record)
    path, expected, _, lead = _fixture(tmp_path, geometry=g, offset=0)
    _, raw = wavfile.read(path)
    control = .24 * np.cos(2 * np.pi * 1500 * np.arange(22560) / air.FS)
    x = np.r_[np.zeros(24000), control, raw[lead - 1000:].astype(float) / 32767]
    rows = _index_rows(air._frames(x, 2300, 5., compound=True))
    assert len(rows) == 1 and rows[0]['record'] is None and rows[0]['reason']
    assert np.mean(np.asarray(rows[0]['lit']) == expected) >= .95


def test_lattice_units_exclude_rounded_upper_endpoint():
    phase = air._lattice_units(np.array([1 - 1e-20j, -1 + 0j, 1j]))
    np.testing.assert_array_equal(phase, [0, 64, 32])
    assert np.all((phase >= 0) & (phase < 128))


def test_monotonic_host_rows_keep_native_tx_exclusion(tmp_path):
    path, _, _, lead = _fixture(tmp_path)
    (tmp_path / 'provenance.json').write_text(json.dumps({'started_utc': '2026-01-01T00:00:00Z'}))
    (tmp_path / 'host.jsonl').write_text('\n'.join(json.dumps(e) for e in [
        {'t': 123.0, 'raw': 'PTT ON'}, {'t': 124.0, 'raw': 'PTT OFF'}]))
    (tmp_path / 'arm.log').write_text('tx_event ' + json.dumps({
        'ptt_start_sample': lead, 'ptt_end_sample': lead + 10000}))
    assert air.Session(path, air.FS, 500000).native_tx
    assert air.observe(path, io.StringIO(), bw=500) == []


def test_tx_exclusion_fails_closed(tmp_path):
    path, _, _, _ = _fixture(tmp_path)
    (tmp_path / 'host.jsonl').write_text(json.dumps({'raw': 'PTT ON', 't': 1}))
    with pytest.raises(air.Refused, match='tx exclusion unavailable'):
        air.Session(path, air.FS, 500000)
    with pytest.raises(air.Refused, match='tx exclusion unavailable'):
        air.observe(path, io.StringIO())
    (tmp_path / 'host.jsonl').write_text('{broken')
    with pytest.raises(air.Refused, match='tx exclusion unavailable'):
        air.Session(path, air.FS, 500000)
    (tmp_path / 'host.jsonl').write_text(json.dumps({'raw': 'RX'}))
    assert 'receive-only' in air.Session(path, air.FS, 500000).admission
    (tmp_path / 'host.jsonl').unlink()
    with pytest.raises(air.Refused, match='host.jsonl missing; cannot show the recording is receive-only'):
        air.Session(path, air.FS, 500000)


def test_nonfinite_tx_bounds_are_rejected(tmp_path):
    (tmp_path / 'arm.log').write_text('tx_event {"ptt_start_sample": NaN}')
    with pytest.raises(ValueError, match='native TX sample bounds'):
        air._tx_metadata_check(tmp_path)


@pytest.mark.parametrize('event', [{'raw': 'BITRATE (6) 500 bps TX'}, {'direction': 'tx'}, []])
def test_tx_indications_without_ptt_clock_fail_closed(tmp_path, event):
    (tmp_path / 'host.jsonl').write_text(json.dumps(event))
    with pytest.raises(ValueError, match='tx exclusion unavailable'):
        air._tx_metadata_check(tmp_path)


@pytest.mark.parametrize('name', ['bench.wav', 'loopback.flac', 'link__a2b.wav', 'receive.wav'])
def test_a_recording_without_receive_evidence_is_refused(tmp_path, name):
    bare = tmp_path / 'bare'
    bare.mkdir()
    path = bare / name
    path.write_bytes(b'')
    with pytest.raises(air.Refused, match='no receiver sidecar or station session log'):
        air.admission(path)


def test_a_station_session_is_admitted_whatever_its_name(tmp_path):
    session = tmp_path / 'loopback-bench'
    session.mkdir()
    for name, text in (('provenance.json', '{}'), ('host.jsonl', ''), ('arm.log', '')):
        (session / name).write_text(text)
    assert air.admission(session / 'receive.wav').startswith('receive-only')


def test_receiver_sidecars_admit_and_rebuilt_ones_must_record_muted_transmit(tmp_path):
    kiwi = tmp_path / 'kiwi'
    kiwi.mkdir()
    path = kiwi / 'band.flac'
    side = dict(utc_start='2026-01-01T00:00:00Z', receiver='kiwi.example:8073', dial_khz=7105.0)
    path.with_suffix('.json').write_text(json.dumps(side))
    assert air.admission(path) == 'receiver sidecar: kiwi.example:8073'
    path.with_suffix('.json').write_text(json.dumps(dict(side, receiver='emulated:session')))
    with pytest.raises(air.Refused, match='muted transmit'):
        air.admission(path)
    path.with_suffix('.json').write_text(json.dumps(dict(side, receiver='emulated:session',
                                                         muted_tx_seconds=3.5)))
    assert air.admission(path) == 'receiver sidecar: emulated:session'


@pytest.mark.parametrize('suffix', ['.wav', '.flac'])
def test_twelve_kilohertz_kiwi_recording_is_observed_in_place(tmp_path, suffix):
    kiwi = tmp_path / 'kiwi'
    kiwi.mkdir()
    x, body, start = _index_burst(1)
    native = x[::4]
    path = _write(kiwi / 'band.wav', native, 12000)
    if suffix == '.flac':
        import shutil
        import subprocess
        if not (flac := shutil.which('flac')):
            pytest.skip('flac is not installed')
        subprocess.run([flac, '-s', '-f', '-o', str(path.with_suffix('.flac')), str(path)], check=True)
        path.unlink()
        path = path.with_suffix('.flac')
    path.with_suffix('.json').write_text(json.dumps(dict(
        utc_start='2026-01-01T00:00:00Z', receiver='kiwi.example:8073', dial_khz=7105.0)))
    row, = [r for r in air.observe(path, io.StringIO(), bw=500, references=references())
            if r['kind'] == 'index']
    assert row['record'] == 1
    assert row['source']['rate'] == 12000 and row['source']['dial_hz'] == 7105000
    assert abs(row['source']['start'] + row['col0'] * 256 - start // 4) < 64
    assert row['source']['utc'].startswith('2026-01-01T00:00:0')
    assert np.mean(np.asarray(row['lit'][:200]) == body[:200]) >= .9


def _weak_beacon(*, record=1, noise=.8, seed=9):
    rng = np.random.default_rng(seed)
    g = air._GEOMETRIES[record]
    bins = rng.integers(g.first, g.first + g.span, g.lead + g.cols)
    header = 50 + 2 * rng.integers(0, 12, 32)
    start = 3 * air.FS + 79
    body = start + 32 * 2048 + 2048
    x = np.r_[np.zeros(start), _tones(header, 2048, rng, offset=.34),
              np.zeros(2048), _tones(bins, 1024, rng), np.zeros(3 * air.FS)]
    x += rng.normal(0, noise, len(x))
    return x, bins[4:], header, start, body


def test_integrated_beacon_survives_fragmented_bursts():
    x, expected, tones, start, body = _weak_beacon()
    assert not _index_rows(air._burst_frames(x, 500, 5))
    frames = [f for f in air._frames(x, 500, 5) if f[2][0]['kind'] != 'burst']
    assert len(frames) == 1
    a, b, (header, index) = frames[0]
    assert abs(a - start) < 32
    assert abs(b - (body + 232 * 1024)) < 32
    assert header['family'] == 'beacon'
    assert np.mean(np.asarray(header['tones']) == tones) >= .9
    assert index['record'] == 1
    assert sum(v is not None for v in index['lit']) >= 140
    assert all(v == k for v, k in zip(index['lit'], expected) if v is not None)


@pytest.mark.parametrize('noise', [.4, .8])
def test_integrated_beacon_does_not_promote_record_two(noise):
    x, _, _, _, _ = _weak_beacon(record=2, noise=noise)
    rows = _index_rows(air._frames(x, 500, 5))
    assert rows
    assert all(r['record'] is None and r['reason'] for r in rows)
    assert all(2 in r['offsets'] for r in rows)


def test_integrated_beacon_requires_complete_varying_body():
    x, _, _, _, body = _weak_beacon()
    rng = np.random.default_rng(37)
    assert list(air._beacon_frames(x[:body + 120 * 1024], 5)) == []
    x[body:body + 232 * 1024] = _tones(np.full(232, 32), 1024, rng)
    x[body:body + 232 * 1024] += rng.normal(0, .8, 232 * 1024)
    assert list(air._beacon_frames(x, 5)) == []
    assert list(air._beacon_frames(rng.normal(0, .8, 12 * air.FS), 5)) == []


def test_integrated_beacon_missing_lead_keeps_record_ambiguous():
    x, _, _, _, body = _weak_beacon(noise=.4)
    x[body:body + 2048] = np.random.default_rng(13).normal(0, .4, 2048)
    rows = _index_rows(air._frames(x, 500, 5))
    assert rows
    assert all(r['record'] is None and r['reason'] for r in rows)


def test_integrated_beacon_near_window_boundary():
    x, _, _, start, _ = _weak_beacon()
    frames = list(air._beacon_frames(x[start - 4096:], 5))
    assert len(frames) == 1
    assert frames[0][2][-1]['record'] == 1


def test_integrated_beacon_keeps_one_measurement():
    x, _, _, _, _ = _weak_beacon(noise=.4)
    legacy = list(air._burst_frames(x, 500, 5))
    assert len(legacy) == 1
    assert list(air._frames(x, 500, 5)) == legacy


# --------------------------------------------------------------------------- #
# Phase cells.

def test_absolute_cells_keep_pilots_markers_and_data_distinct():
    truth = np.array([7, 41, 92, 35, 66, 100])
    payload = np.array([0, 32, 32, 64, 96, 96])
    row = dict(kind='tone', band=2, phase=(-truth + payload + .23).tolist(),
               conf=[1] * 6, cols=list(range(6)), order=4, marker_cols=[2, 5], phase_ramp=0)
    measured = air.lattice_rows([row])
    cells = measured['rows'][0]
    assert cells['modulus'] == [32] * 6
    exact = [v for v in cells['increments'] if v['exact']]
    assert [v['col'] for v in exact] == [1, 4]
    assert [v['modulus'] for v in exact] == [128, 128]
    assert exact[0]['value'] == (truth[2] - truth[1]) % 128
    bank = air.materialize(measured)
    np.testing.assert_array_equal(bank['mod2_res'][2, :6], 32)
    np.testing.assert_array_equal(bank['mod2'][2, :6], (truth - truth[0]) % 32)
    assert bank['mod2_res'][2, 6] == 0
    ofdm = dict(row, kind='ofdm', first_bin=27, phase=[row['phase']], conf=[row['conf']],
                pilot_symbols={'0': 0, '5': 96}, qam=True)
    ofdm.pop('band')
    cells = air.lattice_rows([ofdm])['rows'][0]
    assert cells['cols'] == [0, 5] and cells['modulus'] == [128, 128]
    assert cells['residue'] == [0, (truth[5] - truth[0]) % 128]


def test_unregistered_rows_and_conflicting_measurements_are_not_vouched_for():
    row = dict(kind='tone', band=0, phase=[0] * 30, conf=[1] * 30,
               order=4, offsets=[-1, 0, 1])
    measured = air.lattice_rows([row])
    assert measured['rows'] and measured['unresolved']
    assert measured['rows'][0]['origin_offsets'] == [-1, 0, 1]
    assert not air.materialize(measured)['mod2_res'].any()
    row = dict(family='psk', row=0, cols=[0, 1], residue=[0, 7], modulus=[32, 32])
    conflict = dict(row, residue=[0, 8])
    bank = air.materialize(dict(rows=[row, conflict]))
    assert len(bank['conflicts']) == 1
    assert not bank['mod2_res'].any()


@pytest.mark.parametrize('disagree', [False, True])
def test_rows_keep_their_own_resolution_in_either_order(disagree):
    rng = np.random.default_rng(91)
    exact = rng.integers(0, 128, 12)
    fine = dict(family='psk', row=1, cols=list(range(12)), residue=exact.tolist(), modulus=[128] * 12)
    coarse_values = (np.r_[exact[6:], rng.integers(0, 128, 6)] + 21) % 32
    coarse_values[0] = (coarse_values[0] + disagree) % 32
    coarse = dict(family='psk', row=1, cols=list(range(6, 18)), residue=coarse_values.tolist(), modulus=[32] * 12)
    banks = [air.materialize(dict(rows=rows)) for rows in ([fine, coarse], [coarse, fine])]
    for key in ('mod2', 'mod2_res'):
        np.testing.assert_array_equal(banks[0][key], banks[1][key])
    res = banks[0]['mod2_res'][1]
    if disagree:
        assert not res.any() and len(banks[0]['conflicts']) == 1
    else:
        np.testing.assert_array_equal(banks[0]['mod2'][1, :12], (exact - exact[0]) % 128)
        np.testing.assert_array_equal(res[:18], [128] * 12 + [32] * 6)


def test_rows_of_one_resolution_join_in_any_order():
    from itertools import permutations
    truth = np.random.default_rng(92).integers(0, 64, 15)

    def segment(lo, hi, constant):
        return dict(family='psk', row=0, cols=list(range(lo, hi)),
                    residue=((truth[lo:hi] + constant) % 64).tolist(), modulus=[64] * (hi - lo))
    rows = dict(B=segment(0, 5, 7), C=segment(10, 15, 40), D=segment(3, 13, 21))
    results = [air.materialize(dict(rows=[rows[k] for k in order])) for order in permutations('BCD')]
    for bank in results:
        for key in ('mod2', 'mod2_res'):
            np.testing.assert_array_equal(bank[key], results[0][key])
        assert not bank['conflicts']
    np.testing.assert_array_equal(results[0]['mod2_res'][0, :16], [64] * 15 + [0])
    np.testing.assert_array_equal(results[0]['mod2'][0, :15], (truth - truth[0]) % 64)


def test_unknown_integer_drift_stays_fit_evidence_only():
    rng = np.random.default_rng(735)
    truth = rng.integers(128, size=100)
    row = dict(kind='tone', band=0, phase=(-truth + .17 * np.arange(100)).tolist(),
               conf=[1] * 100, cols=list(range(100)), order=4)
    measured = air.lattice_rows([row])
    assert measured['rows'][0]['nuisance'] == 'ramp'
    assert not measured['rows'][0]['gauge_resolved']
    assert not air.materialize(measured)['mod2_res'].any()
    calibrated = air.lattice_rows([dict(row, phase_ramp=-.17)])
    bank = air.materialize(calibrated)
    np.testing.assert_array_equal(bank['mod2'][0, :100], (truth - truth[0]) % 32)


def test_overlapping_windows_keep_one_frame_per_stretch():
    def frame(start, score, fid):
        return dict(kind='index', bw=500, record=1, family='session', frame_id=fid,
                    reference=dict(score=score), source=dict(path='r', start=start, stop=start + 1000))
    burst = dict(kind='burst', bw=500, record=None, reason='x', frame_id='b',
                 source=dict(path='r', start=100, stop=900))
    rows = air._settled([frame(0, 16, 'a'), frame(70, 22, 'b'), burst, frame(5000, 12, 'c')])
    assert [r['frame_id'] for r in rows] == ['b', 'c']
