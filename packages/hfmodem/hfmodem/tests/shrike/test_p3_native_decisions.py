# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Native roundoff cannot select a different receive hypothesis."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq

from hfmodem.shrike import p3_native as api
from hfmodem.shrike import p3acquire, p3frame, p3rx, placement, rx, rxfront
from hfmodem.tests.native import dsp


def _header_grid(at, path):
    starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)
    idx = np.arange(starts.start - p3frame.DATA_OFFSET * rxfront.SPS,
                    starts[-1] + 1, rxfront.SPS // 4) + rxfront.MATCHED_DELAY_N
    return starts, np.unique(np.add.outer(idx, path.clock_offsets(rxfront.SPS)).ravel())


@pytest.mark.parametrize('side', [-1, 1])
def test_dense_sl2_gate_takes_python_receive_branch(side, monkeypatch):
    native = dsp()
    path = placement.SPEED_PATHS[2]
    lead = p3frame.DATA_OFFSET * rxfront.SPS
    at = 1920 + (placement.protocol_config().pulse().size - 1) // 2 + lead - 120
    audio = np.r_[np.zeros(1920), placement.link_packet(2, b'dense gate', 0x21),
                  np.zeros(2000)]
    starts, idx = _header_grid(at, path)
    base = api.sampled(audio, path.tones, idx, backend='python')
    gate = p3rx.anchor_gate(path)

    def scaled_header(scale):
        bank = {c: replace(z, values=z.values * scale) for c, z in base.items()}
        return p3rx._header_of_python(bank, starts, path)

    scale = brentq(lambda s: scaled_header(s).fit - (gate + side * 1e-12),
                   1e-10, 1., xtol=1e-25)
    audio *= scale
    expected_header = scaled_header(scale)
    assert (expected_header.fit >= gate) == (side > 0)
    assert abs(expected_header.fit - gate) < 2e-12
    assert expected_header.at + lead != at

    sample = native.p3_sampled

    def across_gate(*args):
        sample(*args)
        out = args[-1]
        out *= 1 - side * 1e-10

    monkeypatch.setattr(native, 'p3_sampled', across_gate)
    # Linux samples SL2 natively; macOS routes six tones to numpy.
    monkeypatch.setattr(api, '_NATIVE_SAMPLED_TONES', float('inf'))
    bank = rxfront._sampled_baseband(audio, path.tones, idx)
    assert all(isinstance(z, np.ndarray) for z in bank.values())
    native_header = api.header_of(dict(bank), starts, path, backend='native')
    assert (native_header.fit >= gate) != (expected_header.fit >= gate)
    monkeypatch.setattr(p3rx, 'field_rotation', lambda *a, **k: (0., 1.))
    monkeypatch.setattr(p3rx, '_cells', lambda *a, **k: None)

    def branch():
        return rxfront.SyncedRx().sl2_packet_at(
            audio, at, combine=lambda a, row, h, first, failed:
            (None if h is None else (h.at, h.vh, h.swapped), first))

    actual = branch()
    with monkeypatch.context() as pure:
        pure.setenv('HFMODEM_NATIVE', '0')
        expected = branch()
    assert actual == expected


def _prepared_bank(monkeypatch, values, reference, dense):
    indices = np.arange(len(next(iter(values.values()))))

    def compact(data):
        return {c: rxfront._SampledTone(indices, v, len(v)) for c, v in data.items()}

    bank = api._SampledBank(compact(values), lambda: compact(reference))
    if dense:
        monkeypatch.setattr(rxfront, '_compact_baseband', lambda *a: bank)
        bank = rxfront._sampled_baseband(np.empty(0), tuple(values), indices)
    return bank


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
def test_field_weight_tie_keeps_python_arrangement(dense, monkeypatch):
    path = placement.SPEED_PATHS[2]
    at = 6000
    rows = at + (np.arange(path.n_symbols + 1) - 1) * rxfront.SPS + rxfront.MATCHED_DELAY_N
    n = int(rows[-1] + rxfront.SPS)
    reference = {c: np.full(n, 1e-3 + 0j) for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    values[path.tones[0]][rows + path.clock_offsets(rxfront.SPS)[0]] *= 1 - 1e-12
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    header = p3frame.PacketHeader(at, 2, .7, carrier_swapped=False)
    sync = rxfront.SyncedRx()
    expected = sync._field_shape(reference, at, 2, header)
    raw = sync._field_shape(dict(bank), at, 2, header)
    assert raw.swapped != expected.swapped
    actual = sync._field_shape(bank, at, 2, header)
    assert actual.swapped == expected.swapped


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
def test_field_rotation_half_turn_uses_python_samples(dense, monkeypatch):
    path = placement.SPEED_PATHS[2]
    at = 6000
    rows = at + (np.arange(path.n_symbols + 1) - 1) * rxfront.SPS + rxfront.MATCHED_DELAY_N
    n = int(rows[-1] + rxfront.SPS)
    reference = {c: np.full(n, 1e-3 + 0j) for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        values[c][rows + off] *= np.exp(-1e-13j * np.arange(len(rows)))
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    rot, _ = p3rx.field_rotation(reference, at, path, 0.)
    near = rot + np.pi / 2
    expected, _ = p3rx.field_rotation(reference, at, path, near)
    raw, _ = p3rx.field_rotation(dict(bank), at, path, near)
    assert abs(raw - expected) > 3.
    actual, _ = p3rx.field_rotation(bank, at, path, near)
    assert abs(actual - expected) < 1e-10


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('route', ['sl2_packet_at', '_level_at_lock'])
def test_sl2_half_turn_rederives_python_header_rotation(dense, route, monkeypatch):
    path, n, reference, values = _half_turn_samples(2)
    at = 6000
    for c in path.tones:
        np.testing.assert_allclose(values[c], reference[c], atol=2e-12, rtol=2e-11)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)
    expected_header = p3rx._header_of_python(reference, starts, path)
    native_header = p3rx._header_of_python(dict(bank), starts, path)
    assert abs(expected_header.rot - (np.pi / 2 - 1e-13)) < 1e-15
    assert abs(native_header.rot - (np.pi / 2 + 1e-13)) < 1e-15
    expected_rot, _ = p3rx.field_rotation(reference, at, path, expected_header.rot)
    raw_rot, _ = p3rx.field_rotation(dict(bank), at, path, float(native_header.rot))
    assert abs(expected_rot) < 1e-12 and abs(raw_rot - np.pi) < 1e-12
    # Isolate the sampling perturbation from the header kernel's own fallback.
    monkeypatch.setattr(p3rx, 'header_of', p3rx._header_of_python)
    softs = []

    def reject(cells, path):
        softs.append(cells.copy())
        return b'', False

    monkeypatch.setattr(rx, 'decode_frame_softs', reject)

    def read(z):
        with monkeypatch.context() as patch:
            patch.setattr(rxfront, '_sampled_baseband', lambda *a: z)
            sync = rxfront.SyncedRx(track_symbols=0)
            if route == '_level_at_lock':
                assert sync._level_at_lock(np.zeros(n), at, 2) is None
            else:
                assert sync.sl2_packet_at(np.zeros(n), at) is None
        out, softs[:] = softs[:], []
        return out

    expected, actual = read(reference), read(bank)
    assert len(actual) == len(expected) == (1 if route == '_level_at_lock' else 2)
    assert np.all(expected[0] > 0)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, atol=2e-12, rtol=2e-11)


def _half_turn_samples(level, at=6000):
    path = placement.SPEED_PATHS[level]
    lead, delay = p3frame.DATA_OFFSET * rxfront.SPS, rxfront.MATCHED_DELAY_N
    n = at + rxfront._packet_span(rxfront._frame_span(path)) + rxfront.SPS
    reference = {c: np.zeros(n + 2 * delay, complex) for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    steps = p3frame.header_steps({1: 0, 2: 2, 3: 4}[level], path.tones)
    for data, angle in ((reference, np.pi / 2 - 1e-13),
                        (values, np.pi / 2 + 1e-13)):
        for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
            idx = at - lead + off + np.arange(9) * rxfront.SPS + delay
            y = 1e-3 * np.r_[1., np.cumprod(np.exp(1j * (steps[c] + angle)))]
            data[c][idx] = y
            rows = at + off + np.arange(-1, path.n_symbols) * rxfront.SPS + delay
            data[c][rows] = y[-1] * np.exp(-1j * np.pi / 4 * np.arange(len(rows)))
    return path, n, reference, values


# Direct rotation callers from rg '\bfield_rotation\(' hfmodem --glob '*.py':
# sl2_packet_at (CRC and stored axes), wideband_packet_at, _level_at_lock's
# attempt, _field_shape, _combined_at_lock, projected_cells, and onair's
# _p3_decode_header_level. The first two SL2 routes are exercised above.
@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('route,level', [
    ('wideband_packet_at', 3), ('wideband_prepared', 3), ('wideband_below_gate', 3),
    ('_field_shape', 2), ('_combined_at_lock', 2),
    ('projected_cells', 2), ('_p3_decode_header_level', 2), ('sl2_store', 2),
    ('_level_below_gate', 2),
])
def test_half_turn_at_every_field_rotation_caller(dense, route, level, monkeypatch):
    from hfmodem.shrike import onair

    path, n, reference, values = _half_turn_samples(level)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    monkeypatch.setattr(p3rx, 'header_of', p3rx._header_of_python)
    at = 6000
    starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)
    softs = []

    def reject(cells, path):
        softs.append(cells.copy())
        return b'', False

    monkeypatch.setattr(rx, 'decode_frame_softs', reject)

    def read(z):
        sync = rxfront.SyncedRx(track_symbols=0)
        audio = np.zeros(n)
        h = p3rx.header_of(z, starts, path)
        with monkeypatch.context() as patch:
            patch.setattr(rxfront, '_sampled_baseband', lambda *a: z)
            if route == 'wideband_packet_at':
                assert sync.wideband_packet_at(audio, at) == (None, True)
            elif route == 'wideband_prepared':
                prepared = SimpleNamespace(at=at, tones=path.tones, baseband=lambda *a: dict(z))
                assert sync.wideband_packet_at(audio, at, prepared=prepared) == (None, True)
            elif route == 'wideband_below_gate':
                patch.setattr(p3rx, 'header_of', lambda *a, **k: replace(h, fit=.7))
                assert sync.wideband_packet_at(audio, at, allow_short_fallback=True) == (None, False)
            elif route == '_field_shape':
                shaped = sync._field_shape(z, at, level, h)
                softs.append(p3rx._cells(audio, at, path, shaped.rot, Z=z))
            elif route == '_combined_at_lock':
                patch.setattr(sync.memory, 'add', lambda cells, path: softs.append(cells[0]))
                assert sync._combined_at_lock(audio, at, range(at, at + 1), path, h, z) is None
            elif route == 'projected_cells':
                cells, _ = rxfront.projected_cells(audio, at, level, False, h.rot, shifts=(0,))
                softs.extend(cells.values())
            elif route == '_p3_decode_header_level':
                packet, rot = onair._p3_decode_header_level(audio, h, level)
                assert packet is None and abs(rot) < 1e-12
            elif route == 'sl2_store':
                stored = {}
                sync.sl2_packet_at(audio, at, combine=lambda a, row, h, first, failed:
                                   stored.update(failed))
                assert set(stored) == {(0, False), (0, True)}
                softs.extend(stored.values())
            elif route == '_level_below_gate':
                patch.setattr(p3rx, 'header_of', lambda *a, **k: replace(h, fit=.7))
                assert sync._level_at_lock(audio, at, level) is None
        out, softs[:] = softs[:], []
        return out

    expected, actual = read(reference), read(bank)
    assert len(actual) == len(expected) > 0
    assert np.all(expected[0] > 0)
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, atol=2e-12, rtol=2e-11)


# Header/gate callers from rg '\b(header_of|header_anchors|vh_anchors|anchor_gate)\(':
# _narrow_header_at -> narrow_header_at, sl1_packet_at, sl2_packet_at,
# _wideband_header_candidate_at -> wideband_header_at/wideband_packet_at,
# _level_at_lock, p3presence.tracked_structure, and p3rx.decode_headed.
_HEADER_ROUTES = [
    ('_narrow_header_at', 1), ('narrow_header_at', 1), ('sl1_packet_at', 1),
    ('sl2_packet_at', 2), ('_wideband_header_candidate_at', 3),
    ('wideband_header_at', 3), ('wideband_packet_at', 3),
    ('wideband_short_fallback', 3), ('_level_at_lock', 2),
    ('tracked_structure', 2), ('decode_headed', 3),
]


def _read_header_route(route, z, audio, at, level, monkeypatch):
    from hfmodem.shrike import p3presence

    sync = rxfront.SyncedRx(track_symbols=0)
    observed = []
    reader = p3rx.header_of

    def header(*args, **kwargs):
        h = reader(*args, **kwargs)
        if h is not None:
            observed.append(h)
        return h

    def reject(audio, row, sl, **kwargs):
        observed.append(kwargs['header'])

    with monkeypatch.context() as patch:
        patch.setattr(rxfront, '_sampled_baseband', lambda *a: z)
        patch.setattr(rxfront, '_compact_baseband', lambda *a: z)
        patch.setattr(p3rx, 'header_of', header)
        patch.setattr(p3rx, 'decode_at', reject)
        patch.setattr(rx, 'decode_frame_softs', lambda *a: (b'', False))
        if route == 'tracked_structure':
            result = p3presence.tracked_structure(audio, 0, at, [level])
        elif route == 'decode_headed':
            prep = SimpleNamespace(fs=rxfront.FS, baseband=lambda *a: z)
            result, _ = p3rx.decode_headed(audio, 0, len(audio), levels=[level], preparation=prep)
            assert not result.packets
            result = result.trials
        elif route == 'sl2_packet_at':
            result = sync.sl2_packet_at(audio, at, combine=lambda a, row, h, first, failed:
                                       (row, h is not None, first, tuple(failed)))
        elif route in ('wideband_packet_at', 'wideband_short_fallback'):
            result = sync.wideband_packet_at(
                audio, at, allow_short_fallback=route == 'wideband_short_fallback')
        elif route in ('_level_at_lock', 'narrow_header_at'):
            result = getattr(sync, route)(audio, at, level)
        else:
            result = getattr(sync, route)(audio, at)
    return result, observed


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('header_backend', ['native', 'python'])
@pytest.mark.parametrize('route,level', _HEADER_ROUTES)
def test_near_gate_at_every_header_caller(dense, side, header_backend, route, level, monkeypatch):
    dsp()
    path = placement.SPEED_PATHS[level]
    lead, delay = p3frame.DATA_OFFSET * rxfront.SPS, rxfront.MATCHED_DELAY_N
    at = lead + 2400
    row = at + rxfront.SPS // 4
    n = at + rxfront._packet_span(rxfront._frame_span(path)) + 2 * rxfront.SPS
    base = {c: np.zeros(n + 2 * delay, complex) for c in path.tones}
    steps = p3frame.header_steps({1: 0, 2: 2, 3: 4}[level], path.tones)
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        idx = row - lead + off + np.arange(9) * rxfront.SPS + delay
        base[c][idx] = 1e-3 * np.r_[1., np.cumprod(np.exp(1j * steps[c]))]
    starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)
    gate = p3rx.anchor_gate(path)

    def fit(scale):
        return p3rx._header_of_python({c: v * scale for c, v in base.items()}, starts, path).fit

    scale = brentq(lambda s: fit(s) - (gate + side * 1e-12), 1e-5, 1., xtol=1e-18)
    reference = {c: v * scale for c, v in base.items()}
    values = {c: v * (1 - side * 1e-10) for c, v in reference.items()}
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    expected_header = p3rx._header_of_python(reference, starts, path)
    raw_header = api.header_of(dict(bank), starts, path, backend='native')
    assert (expected_header.fit >= gate) == (side > 0)
    assert (raw_header.fit >= gate) != (side > 0)
    if header_backend == 'python':
        available = api.available
        monkeypatch.setattr(api, 'available', lambda kernel, backend='auto':
                            kernel != 'p3_header_scores' and available(kernel, backend))
    audio = np.zeros(n)
    expected, eh = _read_header_route(route, reference, audio, at, level, monkeypatch)
    actual, ah = _read_header_route(route, bank, audio, at, level, monkeypatch)

    def decisions(headers):
        return [None if h is None else (h.at, h.vh, h.swapped, h.fit >= gate)
                for h in headers]

    assert decisions(ah) == decisions(eh)
    if isinstance(expected, p3frame.PacketHeader):
        assert decisions([actual]) == decisions([expected])
    else:
        assert actual == expected
    if route in ('narrow_header_at', 'wideband_header_at', 'tracked_structure'):
        assert (expected is not None) == (side > 0)
    elif route == 'decode_headed':
        assert bool(expected) == (side > 0)


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('side', [-1, 1])
def test_weak_wideband_narrow_veto_gate_uses_python_reference(dense, side, monkeypatch):
    dsp()
    path, narrow = placement.SPEED_PATHS[3], placement.SPEED_PATHS[1]
    at = p3frame.DATA_OFFSET * rxfront.SPS + 2400
    n = at + rxfront._frame_span(path) + rxfront.SPS
    delay, lead = rxfront.MATCHED_DELAY_N, p3frame.DATA_OFFSET * rxfront.SPS
    base = {c: np.zeros(n + 2 * delay, complex) for c in path.tones}
    steps = p3frame.header_steps(0, path.tones)
    for c in path.tones:
        idx = at - lead + np.arange(9) * rxfront.SPS + delay
        amplitude = 1e-3 if c in narrow.tones else np.sqrt(.7 / .3) * 1e-6
        base[c][idx] = amplitude * np.r_[1., np.cumprod(np.exp(1j * steps[c]))]
    for c, off in zip(narrow.tones, narrow.clock_offsets(rxfront.SPS)):
        idx = at - lead + off + np.arange(9) * rxfront.SPS + delay
        base[c][idx] = 1e-3 * np.r_[1., np.cumprod(np.exp(1j * steps[c]))]
    starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)

    def scaled(s):
        return {c: v * (s if c in narrow.tones else 1) for c, v in base.items()}

    scale = brentq(lambda s: p3rx._header_of_python(scaled(s), starts, narrow).fit
                   - (p3rx.VH_FIT + side * 1e-12), 1e-5, 1., xtol=1e-18)
    reference = scaled(scale)
    values = {c: v * (1 - side * 1e-10 if c in narrow.tones else 1)
              for c, v in reference.items()}
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    assert p3rx._header_of_python(reference, starts, path).fit < p3rx.HEADER_FIT
    assert (api.header_of(dict(bank), starts, narrow).fit >= p3rx.VH_FIT) != (side > 0)
    expected, eh = _read_header_route(
        'wideband_short_fallback', reference, np.zeros(n), at, 3, monkeypatch)
    actual, ah = _read_header_route(
        'wideband_short_fallback', bank, np.zeros(n), at, 3, monkeypatch)
    assert actual == expected == (None, False)
    assert len(ah) == len(eh) == (2 if side > 0 else 4)
    assert [h.vh for h in ah] == [h.vh for h in eh]


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('route,level', _HEADER_ROUTES)
def test_half_turn_reference_at_every_header_caller(dense, route, level, monkeypatch):
    dsp()
    at = p3frame.DATA_OFFSET * rxfront.SPS + 2400
    path, n, reference, values = _half_turn_samples(level, at)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    # Retain the Python tracked reader to expose K1's perturbation separately.
    monkeypatch.setattr(p3rx, 'header_of', p3rx._header_of_python)
    result, headers = _read_header_route(route, bank, np.zeros(n), at, level, monkeypatch)
    assert headers
    for h in headers:
        if h is None:
            continue
        row = h.at + p3frame.DATA_OFFSET * rxfront.SPS
        rot, _ = p3rx.field_rotation(bank, row, p3rx.path_for(level, h), h.rot)
        expected, _ = p3rx.field_rotation(reference, row, p3rx.path_for(level, h),
                                         np.pi / 2 - 1e-13)
        assert abs(rot - expected) < 1e-10


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('backend', ['native', 'python'])
@pytest.mark.parametrize('consumer,level', [
    ('header_of', 2), ('header_anchors', 3), ('vh_anchors', 1),
])
def test_header_helpers_own_half_turn_reference(dense, backend, consumer, level, monkeypatch):
    dsp()
    at = p3frame.DATA_OFFSET * rxfront.SPS + 2400
    path, n, reference, values = _half_turn_samples(level, at)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    if consumer == 'header_of':
        starts = range(at - rxfront.SPS, at + rxfront.SPS + 1, rxfront.SPS // 4)
        h = api.header_of(bank, starts, path, backend=backend)
    else:
        heads = getattr(api, consumer)(bank, n, backend=backend)
        h, = [h for h in heads if h.at == at - p3frame.DATA_OFFSET * rxfront.SPS]
    h = replace(h)
    assert type(h.rot) is float
    assert abs(h.rot - (np.pi / 2 - 1e-13)) < 1e-15
    for _ in range(2):
        rot, _ = p3rx.field_rotation(bank, at, path, h.rot)
        assert abs(rot) < 1e-12


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
def test_energy_free_case0_rejects_without_delivery_or_ack(dense, monkeypatch):
    from hfmodem.shrike import arq, onair
    from hfmodem.tests.shrike.onair_support import _Session

    path = placement.SPEED_PATHS[1]
    at = p3frame.DATA_OFFSET * rxfront.SPS + rxfront.SPS
    n = at + rxfront._packet_span(rxfront._frame_span(path)) + rxfront.FILTER_REACH_N
    reference = {c: np.zeros(n + 2 * rxfront.MATCHED_DELAY_N, complex)
                 for c in path.tones}
    values = {c: np.full_like(v, 1e-13) for c, v in reference.items()}
    for c in path.tones:
        np.testing.assert_allclose(values[c], reference[c], atol=2e-12, rtol=2e-11)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    trials, crcs = [], []
    decode_at, decode_softs = p3rx.decode_at, rx.decode_case0_softs

    def counted(audio, row, sl, **kw):
        header = kw['header']
        trials.append((row, sl, False if header is None else header.swapped))
        return decode_at(audio, row, sl, **kw)

    def checked(softs, path):
        field, ok = decode_softs(softs, path)
        crcs.append(ok)
        return field, ok

    monkeypatch.setattr(p3rx, 'decode_at', counted)
    monkeypatch.setattr(rx, 'decode_case0_softs', checked)

    def read(z):
        sess = _Session(role=arq.IRS)
        r = sess.rx
        r._p3_row0, r._p3_cycle_n = at - 60000, 60000
        r._p3_span = rxfront._frame_span(path)
        r.sync.packet_at, r.sync.packet_level = at, 1

        def state():
            sync = r.sync
            return (sync.packet_at, sync.packet_level, sync.cs_at, sync.rotation,
                    sync.misses, sync.tracked, sync.locks, sync.memory._key,
                    list(sync.memory._copies), sess.host.arq.rx_seq,
                    list(sess.host.peer.sent), list(sess.packets), r._p3_delivered_at)

        before = state()
        with monkeypatch.context() as patch:
            patch.setattr(rxfront, '_compact_baseband', lambda *a: z)
            patch.setattr(r, '_read_p3_packet', lambda *a, **k:
                          pytest.fail('bounded CRC miss opened another decoder'))
            onair._scan_frame(r, np.zeros(n), 0, tracked_only=True)
        assert state() == before
        assert not sess.packets and not sess.host.peer.sent
        result = trials[:], crcs[:], state()
        trials.clear()
        crcs.clear()
        return result

    expected, actual = read(reference), read(bank)
    assert actual == expected
    assert actual[0] == [(at, 1, False), (at, 1, True)]
    assert actual[1] == [False, False]


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
def test_cancelled_field_rotation_uses_python_samples(dense, monkeypatch):
    path = placement.SPEED_PATHS[2]
    at = 6000
    n = at + path.n_symbols * rxfront.SPS + rxfront.MATCHED_DELAY_N + rxfront.SPS
    reference = {c: np.full(n, 1e-13 + 0j) for c in path.tones}
    values = {c: np.zeros(n, complex) for c in path.tones}
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    expected, _ = p3rx.field_rotation(reference, at, path, 0.)
    raw, _ = p3rx.field_rotation(dict(bank), at, path, 0.)
    assert abs(raw - expected) > .7
    actual, _ = p3rx.field_rotation(bank, at, path, 0.)
    assert abs(actual - expected) < 1e-10


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('decision', ['frequency_tie', 'confidence_gate'])
def test_packet_offset_choices_use_python_samples(dense, decision, monkeypatch):
    path = placement.SPEED_PATHS[2]
    at = 6000
    idx = at + np.arange(path.n_symbols) * rxfront.SPS + rxfront.MATCHED_DELAY_N
    n = int(idx[-1] + rxfront.SPS)
    clock = np.arange(path.n_symbols) / 100
    if decision == 'frequency_tie':
        expected_y = np.exp(2j * np.pi * (.05 - 1e-12) * clock)
        native_y = np.exp(2j * np.pi * (.05 + 1e-12) * clock)
    else:
        noise = np.exp(2j * np.pi * 25 * clock)
        hz = np.arange(-40., 40.01, .1)
        carrier = np.exp(-2j * np.pi * clock[:, None] * hz)

        def confidence(amplitude):
            y = 1 + amplitude * noise
            return np.max(np.abs(y @ carrier) ** 2) / (len(y) * np.sum(np.abs(y) ** 2))

        amplitude = brentq(lambda a: confidence(a) - (.55 - 1e-13), .5, 1., xtol=1e-15)
        expected_y = 1 + amplitude * noise
        native_y = 1 + amplitude * (1 - 1e-12) * noise
        assert confidence(amplitude) < .55 < confidence(amplitude * (1 - 1e-12))
    reference = {c: np.ones(n, complex) for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        reference[c][idx + off] = expected_y
        values[c][idx + off] = native_y
        np.testing.assert_allclose(values[c], reference[c], atol=2e-12, rtol=2e-11)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    monkeypatch.setattr(placement, 'build_grid', lambda *a, **k: None)
    monkeypatch.setattr(placement, 'grid_steps', lambda *a:
                        {c: np.zeros(path.n_symbols) for c in path.tones})
    event = SimpleNamespace(packet=(2, 0, b'', True), cycle_long=False,
                            information=b'known field', carrier_swapped=False, start=at)

    def measure(z):
        with monkeypatch.context() as patch:
            patch.setattr(rxfront, '_sampled_baseband', lambda *a: z)
            return p3acquire.packet_offset(np.zeros(n), event)

    expected = measure(reference)
    assert measure(dict(bank)) != expected
    assert measure(bank) == expected


def _symbols(steps):
    return 1e-5 * np.c_[np.ones(len(steps)), np.cumprod(steps, axis=1)]


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('decision', ['vh', 'swap', 'constant_word', 'comb'])
def test_header_internal_ties_resample_python(dense, decision, monkeypatch):
    dsp()
    if decision in ('vh', 'swap'):
        units = p3frame.VH_ORDER
        combs, orders = [], [units, units[::-1]]
        mode = 'tracked'
        if decision == 'vh':
            a, b = p3frame.VARIABLE_TEMPLATES[:2].reshape(2, 8, 2).transpose(0, 2, 1)
        else:
            a = p3frame.VARIABLE_TEMPLATES[7].reshape(8, 2).T
            b = a[::-1]
    else:
        units, orders, mode = (0, 17), [], 'constant'
        combs = [units] if decision == 'constant_word' else [(0,), (17,)]
        a, b = p3frame.CONSTANT_TEMPLATES[:2]
        a, b = np.tile(a, (2, 1)), np.tile(b, (2, 1))
    if decision == 'comb':
        steps = np.tile(p3frame.CONSTANT_TEMPLATES[0], (2, 1))
        steps[1] *= np.exp(.4j)
        reference = _symbols(steps)
        values = reference.copy()
        reference[0] *= 1 + 1e-12
        values[1] *= 1 + 1e-12
    else:
        delta = np.angle(b * a.conj())
        middle = np.angle(a) + delta / 2
        reference = _symbols(np.exp(1j * (middle - 1e-13 * delta)))
        values = _symbols(np.exp(1j * (middle + 1e-13 * delta)))
    reference, values = reference[None], values[None]
    np.testing.assert_allclose(values, reference, atol=2e-12, rtol=2e-11)
    expected = api._score_python(reference, units, combs, orders, mode)
    raw = api._score_python(values, units, combs, orders, mode)
    if decision == 'vh':
        assert raw[2][0] != expected[2][0], (raw, expected)
    elif decision == 'swap':
        assert raw[3][0] != expected[3][0], (raw, expected)
    else:
        assert abs(raw[1][0] - expected[1][0]) > .1, (raw, expected)
    bank = _prepared_bank(monkeypatch, dict(zip(units, values[0])),
                          dict(zip(units, reference[0])), dense)
    idx = np.arange(9)[None]
    actual = api.score_samples(api._gather(bank, units, idx), units, combs, orders,
                               mode=mode, backend='native',
                               reference=api._reference_gather(bank, units, idx))
    np.testing.assert_array_equal(actual[2], expected[2])
    np.testing.assert_array_equal(actual[3], expected[3])
    assert abs(actual[1][0] - expected[1][0]) < 1e-10


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('consumer', ['header_of', 'header_anchors', 'vh_anchors'])
def test_header_argmax_and_cluster_winner_use_python_samples(dense, consumer, monkeypatch):
    dsp()
    path = placement.SPEED_PATHS[3 if consumer == 'header_anchors' else 1]
    lead = p3frame.DATA_OFFSET * rxfront.SPS
    extra = rxfront.SPS // 2 if consumer == 'vh_anchors' else 0
    span = lead + rxfront.MATCHED_DELAY_N + extra + 240
    reference = {c: np.zeros(span + rxfront.SPS, complex) for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    steps = p3frame.header_steps(0, path.tones)
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        y = _symbols(np.exp(1j * steps[c])[None])[0]
        for at in (0, 120):
            idx = at + off + np.arange(9) * rxfront.SPS + rxfront.MATCHED_DELAY_N
            reference[c][idx] = y * (1 + (at == 0) * 1e-12)
            values[c][idx] = y * (1 + (at == 120) * 1e-12)
    bank = _prepared_bank(monkeypatch, values, reference, dense)

    def read(z, python=False):
        if consumer == 'header_of':
            f = p3rx._header_of_python if python else api.header_of
            return [f(z, (lead, lead + 120), path)]
        f = getattr(p3rx, '_' + consumer + '_python') if python else getattr(api, consumer)
        return f(z, span)

    expected = read(reference, python=True)
    raw = read(dict(bank))
    assert [h.at for h in expected] == [0]
    assert [h.at for h in raw] == [120]
    actual = read(bank)
    assert [(h.at, h.vh, h.swapped) for h in actual] == [
        (h.at, h.vh, h.swapped) for h in expected]


def test_dense_control_bit_boundary_uses_python_samples(monkeypatch):
    idx = np.arange(21) * rxfront.SPS
    n = int(idx[-1] + 1)
    reference = {c: np.zeros(n, complex) for c in rxfront.HDR_TONES}
    values = {c: v.copy() for c, v in reference.items()}
    for c in rxfront.HDR_TONES:
        reference[c][idx] = values[c][idx] = 1e-3
    c = rxfront.HDR_TONES[-1]
    reference[c][idx] *= (-1.) ** np.arange(21) * (1 - 1e-12)
    values[c][idx] *= (-1.) ** np.arange(21) * (1 + 1e-12)
    bank = _prepared_bank(monkeypatch, values, reference, dense=True)
    expected = rx.cs_bits(reference, 0, 0)
    raw = rx.cs_bits(dict(bank), 0, 0)
    assert np.all(expected == 0) and np.all(raw == 1)
    np.testing.assert_array_equal(rx.cs_bits(bank, 0, 0), expected)


@pytest.mark.parametrize('tracked', [False, True])
def test_dense_control_peak_tie_uses_python_samples(tracked, monkeypatch):
    idx = np.arange(21) * rxfront.SPS
    n = int(idx[-1] + 31)
    reference = {c: np.zeros(n, complex) for c in rxfront.HDR_TONES}
    values = {c: v.copy() for c, v in reference.items()}
    signs = 1. - 2. * rx._CS_TABLE[0]
    for c in rxfront.HDR_TONES:
        for at in (0, 30):
            reference[c][idx + at] = 1e-3 * np.r_[1., np.cumprod(signs * np.exp(.1j))]
            angle = .1 + (1 if at == 0 else -1) * 1e-13
            values[c][idx + at] = 1e-3 * np.r_[1., np.cumprod(signs * np.exp(1j * angle))]
    bank = _prepared_bank(monkeypatch, values, reference, dense=True)
    gates = []

    def envelope(*args):
        gates.append(True)
        return np.ones(n)

    monkeypatch.setattr(rxfront, '_tone_envelope', envelope)
    monkeypatch.setattr(rxfront, '_inside_burst', lambda *a: True)
    span = range(0, 31, 30) if tracked else None
    expected = rxfront._best_cs(reference, 0, 0, span)
    raw = rxfront._best_cs(dict(bank), 0, 0, span)
    assert expected == (0, 0, 0) and raw == (0, 0, 30)
    gates.clear()
    assert rxfront._best_cs(bank, 0, 0, span) == expected
    assert len(gates) == (0 if tracked else 2)


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
def test_sl1_crc_trial_order_follows_reference_header(dense, monkeypatch):
    dsp()
    path = placement.SPEED_PATHS[1]
    lead = p3frame.DATA_OFFSET * rxfront.SPS
    at = lead + rxfront.SPS
    n = at + rxfront._packet_span(rxfront._frame_span(path)) + rxfront.SPS
    reference = {c: np.zeros(n + rxfront._matched_filter().size - 1, complex)
                 for c in path.tones}
    values = {c: v.copy() for c, v in reference.items()}
    steps = p3frame.header_steps(0, path.tones)
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        y = _symbols(np.exp(1j * steps[c])[None])[0]
        for row in (at + 120, at + 240):
            idx = row - lead + off + np.arange(9) * rxfront.SPS + rxfront.MATCHED_DELAY_N
            reference[c][idx] = y * (1 + (row == at + 120) * 1e-12)
            values[c][idx] = y * (1 + (row == at + 240) * 1e-12)
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    monkeypatch.setattr(rxfront, '_compact_baseband', lambda *a: bank)
    trials = []

    def failed(audio, row, sl, **kw):
        h = kw['header']
        trials.append((row, h.vh, h.swapped, h.long_cycle))

    monkeypatch.setattr(p3rx, 'decode_at', failed)
    audio = np.zeros(n)
    sync = rxfront.SyncedRx()
    assert sync.sl1_packet_at(audio, at) is None
    actual = trials[:]
    trials.clear()
    monkeypatch.setattr(rxfront, '_compact_baseband', lambda *a: reference)
    assert rxfront.SyncedRx().sl1_packet_at(audio, at) is None
    assert [row for row, *_ in trials] == [at + 120, at]
    assert actual == trials
    assert sync.packet_at is None and sync.tracked == 0 and sync.rotation is None


@pytest.mark.parametrize('dense', [False, True], ids=['compact', 'dense'])
@pytest.mark.parametrize('consumer,level', [('header_anchors', 3), ('vh_anchors', 1)])
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('backend', ['native', 'python'])
def test_anchor_gates_resample_python(dense, consumer, level, side, backend, monkeypatch):
    dsp()
    path = placement.SPEED_PATHS[level]
    lead = p3frame.DATA_OFFSET * rxfront.SPS
    span = lead + rxfront.MATCHED_DELAY_N + rxfront.SPS // 2 + 120
    steps = p3frame.header_steps(0, path.tones)
    base = {c: np.zeros(span + rxfront.SPS, complex) for c in path.tones}
    for c, off in zip(path.tones, path.clock_offsets(rxfront.SPS)):
        idx = off + np.arange(9) * rxfront.SPS + rxfront.MATCHED_DELAY_N
        base[c][idx] = _symbols(np.exp(1j * steps[c])[None])[0]
    gate = p3rx.anchor_gate(path)

    def fit(scale):
        z = {c: v * scale for c, v in base.items()}
        return p3rx._header_of_python(z, (lead,), path).fit

    scale = brentq(lambda a: fit(a) - (gate + side * 1e-12), .01, 1., xtol=1e-15)
    reference = {c: v * scale for c, v in base.items()}
    values = {c: v * (1 - side * 1e-10) for c, v in reference.items()}
    bank = _prepared_bank(monkeypatch, values, reference, dense)
    expected = getattr(p3rx, '_' + consumer + '_python')(reference, span, step=120)
    raw = getattr(api, consumer)(dict(bank), span, step=120)
    assert bool(expected) == (side > 0)
    assert bool(raw) != bool(expected)
    actual = getattr(api, consumer)(bank, span, step=120, backend=backend)
    assert [(h.at, h.vh, h.swapped) for h in actual] == [
        (h.at, h.vh, h.swapped) for h in expected]
