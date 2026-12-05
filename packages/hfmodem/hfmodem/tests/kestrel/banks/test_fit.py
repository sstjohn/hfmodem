# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Table fit: the native kernel against its NumPy and Python references, the
generator battery and the phase fit on synthetic generator output."""
import ctypes as ct
import math
from pathlib import Path
import random
import runpy
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.kestrel.banks import fit, observe
from hfmodem.tests import native

REPO = Path(fit.__file__).resolve().parents[5]


@pytest.fixture
def backend():
    return native.tablefit()


def test_self_test_passes(backend):
    assert backend.library.tablefit_abi() == 3
    assert backend.library.tablefit_self_test() == 0
    backend.self_test()


def test_missing_build_fails_unless_pure(monkeypatch, tmp_path):
    monkeypatch.setattr(fit, 'backend', None)
    monkeypatch.setattr(fit, '_library_path', lambda: tmp_path / 'absent.dylib')
    monkeypatch.delenv('HFMODEM_NATIVE', raising=False)
    with pytest.raises(pytest.fail.Exception) as failure:
        native.tablefit()
    assert 'hfmodem.kestrel.banks._tablefit_native' in str(failure.value)
    assert 'packages/hfmodem/build-native.sh' in str(failure.value)
    assert 'native/tablefit/Cargo.toml' in str(failure.value)
    monkeypatch.setenv('HFMODEM_NATIVE', '0')
    with pytest.raises(pytest.skip.Exception, match='HFMODEM_NATIVE=0'):
        native.tablefit()


def test_a_library_failing_its_own_self_test_is_refused(backend, monkeypatch):
    class Failing:
        def __init__(self, library):
            self.library = library
            self.tablefit_self_test = lambda: 2

        def __getattr__(self, name):
            return getattr(self.library, name)
    monkeypatch.setattr(fit.ct, 'CDLL', lambda path: Failing(backend.library))
    assert fit._load(fit._library_path()) is None
    with pytest.raises(ValueError, match=r'self-test failed \(2\)'):
        fit.NativeBackend(Failing(backend.library)).self_test()


@pytest.mark.parametrize('pure', [False, True])
def test_broken_build_fails_even_when_pure(monkeypatch, tmp_path, pure):
    path = tmp_path / 'broken.dylib'
    path.touch()
    assert fit._load(path) is None
    monkeypatch.setattr(fit, 'backend', None)
    monkeypatch.setattr(fit, '_library_path', lambda: path)
    monkeypatch.setenv('HFMODEM_NATIVE', '0' if pure else '1')
    with pytest.raises(AssertionError, match='failed ABI validation or self-test'):
        native.tablefit()


def test_native_only_calls_name_the_build_script(monkeypatch):
    monkeypatch.setattr(fit, 'backend', None)
    values, frames = fit._sample_frames(np.random.default_rng(0), 9, 70)
    for call in (lambda: fit.checks(values, frames), lambda: fit.scan(fit.ScanRequest())):
        with pytest.raises(fit.NativeUnavailable, match='packages/hfmodem/build-native.sh'):
            call()


@pytest.mark.parametrize('pure', [False, True])
def test_packaging_builds_tablefit_beside_the_loader(monkeypatch, tmp_path, pure):
    setuptools = pytest.importorskip('setuptools', reason='setup.py needs setuptools in the test interpreter')
    captured = {}
    monkeypatch.setenv('HFMODEM_NATIVE', '1')
    monkeypatch.setattr(setuptools, 'setup', lambda **kwargs: captured.update(kwargs))
    if pure:
        monkeypatch.setenv('HFMODEM_PURE', '1')
    else:
        monkeypatch.delenv('HFMODEM_PURE', raising=False)
    definitions = runpy.run_path(str(REPO / 'packages/hfmodem/setup.py'))
    if pure:
        assert captured['ext_modules'] == []
        return
    [extension] = [e for e in captured['ext_modules'] if e.name.endswith('_tablefit_native')]
    assert extension.name == 'hfmodem.kestrel.banks._tablefit_native' and not extension.optional
    command_type = definitions['NativeBuild']
    monkeypatch.setitem(command_type.build_extension.__globals__, 'HERE', tmp_path)
    command = command_type(setuptools.Distribution({'ext_modules': captured['ext_modules']}))
    command.ensure_finalized()
    command.build_lib = str(tmp_path / 'output')
    command.editable_mode = False
    monkeypatch.delenv('CARGO_BUILD_TARGET', raising=False)
    monkeypatch.setattr(definitions['shutil'], 'which', lambda name: 'cargo')
    suffix = '.dll' if sys.platform == 'win32' else '.dylib' if sys.platform == 'darwin' else '.so'

    def build(args, **kwargs):
        assert {'--release', '--locked'} <= set(args)
        assert str(tmp_path / 'native/tablefit/Cargo.toml') in args
        source = tmp_path / 'native/tablefit/target/release' / (
            ('hfmodem_tablefit' if suffix == '.dll' else 'libhfmodem_tablefit') + suffix)
        source.parent.mkdir(parents=True)
        source.write_bytes(b'table-fit library')
    monkeypatch.setattr(definitions['subprocess'], 'run', build)
    command.build_extension(extension)
    destination = tmp_path / 'output/hfmodem/kestrel/banks' / ('_tablefit_native' + suffix)
    assert Path(command.get_ext_fullpath(extension.name)) == destination
    assert destination.read_bytes() == b'table-fit library'


# --------------------------------------------------------------------------- #
# scan: tier 1 against the NumPy scanner


def _tier1_case(battery, h, seed, rng, cells=40, noise=3):
    cols = np.sort(rng.choice(300, cells, replace=False))
    values = battery.numpy_values(h, seed, cols)
    measured = (values + 7) % 16
    measured[rng.choice(cells, noise, replace=False)] += 1
    return [battery.Constraint((int(cols[i]), int(cols[i + 1])), (-1, 1),
                                      int(measured[i + 1] - measured[i]) % 16, 16)
                   for i in range(0, cells, 2)]


def _native_hits(battery, h, constraints, budget, lo, hi, threads):
    array = (fit.Observation * len(constraints))(*(fit.Observation.from_buffer_copy(c.native())
                                                   for c in constraints))
    hits = (fit.Hit * 4096)()
    request = fit.ScanRequest(fit.Family.of(h.family), fit.Mapping.of(h.mapping),
                              h.stride, h.direction, h.xor, 129, budget, threads, lo, hi,
                              array, len(array), hits, len(hits), None, 0, 2)
    count = fit.scan(request)
    assert count <= len(hits)
    return sorted((int(v.state), int(v.errors), int(v.sign)) for v in hits[:count])


@pytest.mark.parametrize('mapping', range(7))
@pytest.mark.parametrize('direction', [1, -1])
def test_scan_equals_numpy_tier1(backend, mapping, direction):
    battery = fit
    rng = np.random.default_rng(mapping * 2 + (direction > 0))
    h = battery.Hypothesis(mapping=fit.Mapping(mapping).label, stride=(1, 13, 409)[mapping % 3],
                           direction=direction, xor=(0, 5)[mapping % 2])
    seed = int(rng.integers(1 << 15))
    constraints = _tier1_case(battery, h, seed, rng)
    expected = sorted((v['state'], v['errors'], v['sign']) for v in battery.numpy_scan(
        SimpleNamespace(signs=2, draw_n=129), h, constraints, 4, state_range=(0, 1 << 15)))
    assert seed in {s for s, _, _ in expected}
    for threads in (1, 4):
        assert _native_hits(battery, h, constraints, 4, 0, 1 << 15, threads) == expected


@pytest.mark.parametrize('mapping', range(7))
@pytest.mark.parametrize('coarse', [False, True])
def test_one_pass_over_many_xors_equals_numpy_for_each(backend, mapping, coarse):
    rng = np.random.default_rng(40 + mapping)
    planted = (0, 5, 9, 37, 101)[mapping % 5]
    h = fit.Hypothesis(mapping=fit.Mapping(mapping).label, stride=(1, 2, 13)[mapping % 3],
                       direction=(1, -1)[mapping % 2], xor=planted)
    seed = int(rng.integers(1 << 15))
    if coarse:
        constraints = _tier1_case(fit, h, seed, rng)
    else:
        cols = np.sort(rng.choice(300, 40, replace=False))
        values = fit.numpy_values(h, seed, cols)
        constraints = [fit.Constraint((int(cols[i]), int(cols[i + 1])), (-1, 1),
                                      int(values[i + 1] - values[i]) % 128, 128) for i in range(0, 40, 2)]
    xors = sorted({planted, *range(planted % 16, 128, 16), *rng.integers(128, size=6).tolist()})
    segment = SimpleNamespace(signs=2, draw_n=129)
    keyed = fit.native_scan(segment, h, constraints, 4, state_range=(0, 1 << 15), threads=3, xors=xors)
    assert sorted(keyed) == xors
    for x in xors:
        expected = fit.numpy_scan(segment, fit.Hypothesis(mapping=h.mapping, stride=h.stride, direction=h.direction,
                                                          xor=x), constraints, 4, state_range=(0, 1 << 15))
        key = lambda v: (v['state'], v['errors'], v['sign'])
        assert sorted(map(key, keyed[x])) == sorted(map(key, expected)), x
    assert seed in {v['state'] for v in keyed[planted]}


def test_a_battery_tier_matches_with_and_without_one_pass_xors(backend, monkeypatch):
    bits = struct.unpack('<I', struct.pack('<f', -17.0))[0]
    seed = (bits + (bits >> 24)) & ((1 << 24) - 1)
    row = phase(vb_values(seed, 112, xor=37, mapping='int129-b32'), markers=True)
    window = dict(state_range=(seed - 300, seed + 300))
    batched = fit.battery(row, top_tier=1, **window)
    calls = []
    real = fit.native_scan

    def one_xor_at_a_time(segment, h, constraints, budget, *, xors=None, **kw):
        calls.append(xors)
        if xors is None:
            return real(segment, h, constraints, budget, **kw)
        return {x: real(segment, fit.Hypothesis(h.family, h.mapping, h.stride, h.direction, x, h.xor_pass),
                        constraints, budget, **kw) for x in xors}
    monkeypatch.setattr(fit, 'native_scan', one_xor_at_a_time)
    single = fit.battery(row, top_tier=1, **window)
    assert any(c for c in calls) and batched['survivors'] == single['survivors']
    assert any(v['state'] == seed and v['xor'] == 37 for v in batched['survivors'])


@pytest.mark.parametrize('mapping', range(8))
def test_scan_values_equal_numpy_tier1(backend, mapping):
    battery = fit
    for direction in (1, -1):
        h = battery.Hypothesis(mapping=fit.Mapping(mapping).label, stride=62, direction=direction, xor=9)
        values = (ct.c_uint32 * 200)()
        request = fit.ScanRequest(0, mapping, h.stride, direction, h.xor, 129, 0, 1, 12345, 12346,
                                  None, 0, None, 0, values, len(values), 1)
        assert fit.scan(request) == 0
        np.testing.assert_array_equal(np.asarray(values), battery.numpy_values(h, 12345, range(200)))


# --------------------------------------------------------------------------- #
# checks: against the pure-Python reference


def _frames(rng, slots, frames, planted):
    bits = rng.integers(0, 2, (slots, frames), dtype=np.uint8)
    for six in planted:
        bits[six[-1]] = np.bitwise_xor.reduce(bits[list(six[:-1])], axis=0)
    return bits


def test_pack_puts_frame_f_at_bit_f_of_word_f_over_64():
    bits = np.random.default_rng(5).integers(0, 2, (11, 130)).astype(bool)
    packed = fit._pack_rows(bits)
    assert packed.shape == (11, 3) and packed.dtype == np.uint64
    for slot in range(11):
        assert sum(int(b) << f for f, b in enumerate(bits[slot])) == sum(
            int(w) << (64 * i) for i, w in enumerate(packed[slot]))


@pytest.mark.parametrize('frames', [40, 64, 100, 200])
@pytest.mark.parametrize('planted', [(), ((0, 3, 5, 8, 11, 15),),
                                     ((1, 2, 4, 9, 12, 13), (0, 5, 6, 7, 10, 14))])
@pytest.mark.parametrize('excluded', [False, True])
def test_checks_equal_reference(backend, frames, planted, excluded):
    rng = np.random.default_rng(frames + len(planted))
    values = fit._pack_rows(_frames(rng, 16, frames, planted))
    exclude = None
    if excluded:
        exclude = np.zeros((16, 16), bool)
        exclude[3, 5] = exclude[12, 2] = True
    expected = fit._checks_reference(values, frames, exclude)
    assert {tuple(c) for c in expected} == {p for p in planted if not (
        excluded and ({3, 5} <= set(p) or {2, 12} <= set(p)))}
    for threads, memory in ((1, 1 << 24), (3, 40 * fit.CHECK_ENTRY_BYTES)):
        np.testing.assert_array_equal(fit.checks(values, frames, exclude, threads=threads, memory=memory),
                                      expected)


def test_checks_with_many_chance_collisions(backend):
    # Six frames over 24 slots give C(24, 6) / 64, about 2100, chance checks.
    values = fit._pack_rows(_frames(np.random.default_rng(9), 24, 6, ()))
    expected = fit._checks_reference(values, 6)
    assert len(expected) > 1000
    for threads in (1, 4):
        np.testing.assert_array_equal(fit.checks(values, 6, threads=threads, memory=1 << 14), expected)


def test_checks_finds_planted_checks_among_hundreds_of_slots(backend):
    rng = np.random.default_rng(1120)
    planted = [tuple(sorted(six)) for six in rng.permutation(300)[:30].reshape(5, 6).tolist()]
    bits = rng.integers(0, 2, (300, 80), dtype=np.uint8)
    for six in planted:
        bits[six[-1]] = np.bitwise_xor.reduce(bits[list(six[:-1])], axis=0)
    found = fit.checks(fit._pack_rows(bits), 80, threads=4)
    assert {tuple(c) for c in found} == set(planted)


def test_checks_refuses_what_it_cannot_hold(backend):
    rng = np.random.default_rng(2)
    values = fit._pack_rows(_frames(rng, 20, 8, ()))
    with pytest.raises(ValueError, match='more than 10 weight-6 checks'):
        fit.checks(values, 8, capacity=10)
    with pytest.raises(ValueError, match='needs more than 64 bytes'):
        fit.checks(values, 8, memory=64)
    with pytest.raises(ValueError, match='past the last frame'):
        fit.checks(values, 7)
    with pytest.raises(ValueError, match='match 1 packed words'):
        fit.checks(values, 65)
    with pytest.raises(ValueError, match='exceed the check search limit'):
        fit.checks(np.zeros((fit.MAX_SLOTS + 1, 1), np.uint64), 8)
    with pytest.raises(ValueError, match=r'\(slots, slots\) mask'):
        fit.checks(values, 8, np.zeros((3, 3), bool))


# --------------------------------------------------------------------------- #
# battery: generator tiers on synthetic segments


def phase(values, modulus=16, *, markers=False, ramp=False):
    values = np.asarray(values)
    cols = np.arange(len(values))
    mod = np.full(len(values), modulus)
    row = dict(family='psk', row=3, cols=cols.tolist(),
               residue=((values + 43 + (3 * cols if ramp else 0)) % mod).tolist(),
               modulus=mod.tolist(), nuisance='ramp' if ramp else 'offset')
    if markers:
        row['increments'] = [dict(col=j, value=int(values[j + 1] - values[j]) % 128,
                                  modulus=128, exact=True) for j in range(0, len(values) - 1, 8)]
    return row


def other(values, n=129):
    return dict(kind='other', observable='fsk-hops', cols=list(range(len(values))),
                values=list(map(int, values)), draw_n=n)


def vb_values(seed, length=128, *, stride=1, direction=1, mapping='int129-b64', xor=0):
    a, c, m = 0x43FD43FD, 0xC39EC3, 1 << 24
    if direction == -1:
        ia = pow(a, -1, m)
        step_a, step_c = ia, -ia * c % m
    else:
        step_a, step_c = a, c
    s = (a * seed + c) % m
    vals = []
    for _ in range(length):
        u = s / m
        if mapping == 'int129-b32':
            v = int(np.float32(np.float32(u) * np.float32(129)))
        elif mapping == 'int129-b64':
            v = int(u * 129)
        elif mapping == 'int128':
            v = int(u * 128)
        elif mapping == 'int129-half':
            v = math.floor(u * 129 + .5)
        elif mapping == 'cint':
            v = round(u * 129)
        elif mapping == 'int130-mod129':
            v = int(u * 130) % 129
        elif mapping == 'reverse7':
            v = int(f'{int(u * 129) & 127:07b}'[::-1], 2)
        vals.append(v ^ xor)
        for _ in range(stride):
            s = (step_a * s + step_c) % m
    return vals


def splitmix(seed, length):
    mask = (1 << 64) - 1
    out = []
    for _ in range(length):
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        z = seed
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        out.append(z ^ (z >> 31))
    return out


def test_observations_distinguish_markers_from_cells_and_ignore_row_constant():
    row = phase(vb_values(47), markers=True)
    segment = fit.Segment(row)
    assert segment.constraints[0].modulus == 128
    assert segment.constraints[0].weights == (-1, 1)
    assert set(row['modulus']) == {16}
    used = [p for c in segment.constraints for p in c.positions]
    assert len(used) == len(set(used))
    shifted = dict(row, residue=[(v + 7) % m for v, m in zip(row['residue'], row['modulus'])])
    assert fit.Segment(shifted).constraints == segment.constraints


@pytest.mark.parametrize('mapping', fit.VB6_MAPPINGS)
@pytest.mark.parametrize('direction', (1, -1))
def test_numpy_native_mapping_and_inverse_agree_with_independent_generator(backend, mapping, direction):
    h = fit.Hypothesis(mapping=mapping, stride=13, direction=direction)
    expected = vb_values(53, mapping=mapping, stride=13, direction=direction)
    np.testing.assert_array_equal(fit.native_values(h, 53, len(expected)), expected)
    np.testing.assert_array_equal(fit.numpy_values(h, 53, range(len(expected))), expected)
    segment = fit.Segment(phase(expected, markers=True))
    gate = fit.threshold(segment.constraints, fit.tier_trials(1))
    for scan in (fit.numpy_scan, fit.native_scan):
        hits = scan(segment, h, segment.constraints, gate['errors'], state_range=(0, 128))
        assert any(v['state'] == 53 and v['sign'] == 1 and v['errors'] == 0 for v in hits)


@pytest.mark.parametrize('stride', fit.STRIDES)
def test_all_affine_strides(backend, stride):
    h = fit.Hypothesis(stride=stride)
    expected = vb_values(91, stride=stride, mapping=h.mapping)
    np.testing.assert_array_equal(fit.native_values(h, 91, len(expected)), expected)


def test_binary32_boundary_and_bankers_ties(backend):
    # 129*s/2**24 rounds up to 128 in binary32 but is just below it in binary64.
    s = math.ceil(128 * (1 << 24) / 129) - 1
    before = fit.jump(s, -1)
    assert fit.native_values(fit.Hypothesis(), before, 1)[0] == 128
    assert fit.native_values(fit.Hypothesis(mapping='int129-b64'), before, 1)[0] == 127
    before = fit.jump(1 << 23, -1)
    assert fit.native_values(fit.Hypothesis(mapping='cint'), before, 1)[0] == 64
    assert fit.native_values(fit.Hypothesis(mapping='int129-half'), before, 1)[0] == 65


@pytest.mark.parametrize('family', [f.label for f in fit.LCG if f != fit.Family.VB6])
@pytest.mark.parametrize('mapping', ('int129-b32', 'mod'))
def test_lcg_catalogue_against_scalar_reference(backend, family, mapping):
    a, c, m, shift = fit.LCG[fit.Family.of(family)]
    state, expected = 71, []
    for _ in range(80):
        state = (state * a + c) % m
        raw = state >> shift
        expected.append(raw % 129 if mapping == 'mod' else
                        int(np.float32(np.float32(raw) / np.float32(m >> shift)) * np.float32(129)))
    h = fit.Hypothesis(family, mapping)
    np.testing.assert_array_equal(fit.native_values(h, 71, 80), expected)
    segment = fit.Segment(other(expected))
    gate = fit.threshold(segment.constraints, fit.tier_trials(2))
    hits = fit.native_scan(segment, h, segment.constraints, gate['errors'], state_range=(0, 128))
    assert [v['state'] for v in hits] == [71]


def rejection_draw(raw, mapping, n):
    """lib.rs ``rejection_draw`` at n = 129: eight bits, high for randbelow, low for numpy-mask."""
    for _ in range(fit.REJECTION_TRIES):
        x = raw()
        v = x >> 24 if mapping == 'randbelow' else x & 255
        if v < n:
            return v
    return fit.REJECTED


@pytest.mark.parametrize('mapping', ('randbelow', 'numpy-mask'))
def test_a_rejection_draw_that_never_lands_below_n_is_rejected_in_bounded_tries(mapping):
    tries = []
    assert rejection_draw(lambda: tries.append(1) or 0xFFFFFFFF, mapping, 129) == fit.REJECTED
    assert len(tries) == fit.REJECTION_TRIES


def test_a_rejected_draw_fails_validation(monkeypatch):
    h = fit.Hypothesis('mt19937', 'randbelow')
    monkeypatch.setattr(fit, 'generator_values', lambda h, seed, length, draw_n: np.r_[np.zeros(length - 1, int), fit.REJECTED])
    # One cell in eight off is within the budget, so only the rejection itself fails it.
    assert not fit._validate(fit.Segment(phase([0] * 8)), h, dict(state=1, sign=1), .5)


@pytest.mark.parametrize('family', ('mt19937', 'mt19937-array'))
@pytest.mark.parametrize('mapping', ('res53', 'randbelow', 'mod', 'numpy-mask'))
def test_mt_against_python_and_numpy(backend, family, mapping):
    seed, length, n = 123, 80, 129
    rng = random.Random(seed) if family == 'mt19937-array' else np.random.RandomState(seed)
    raw = ((lambda: rng.getrandbits(32)) if family == 'mt19937-array'
           else lambda: int(rng.randint(0, 1 << 32, dtype=np.uint32)))
    expected = []
    for _ in range(length):
        if mapping == 'res53':
            expected.append(int(rng.random() * n))
        elif mapping == 'mod':
            expected.append(raw() % n)
        else:
            expected.append(rejection_draw(raw, mapping, n))
    h = fit.Hypothesis(family, mapping)
    np.testing.assert_array_equal(fit.native_values(h, seed, length), expected)
    segment = fit.Segment(phase(expected))
    gate = fit.threshold(segment.constraints, fit.tier_trials(3))
    assert any(v['state'] == seed for v in fit.native_scan(
        segment, h, segment.constraints, gate['errors'], state_range=(100, 130)))


@pytest.mark.parametrize('mapping', ('next', 'next-double'))
def test_dotnet_reference_vector(backend, mapping):
    expected = [534011718, 237820880, 1002897798, 1657007234, 1412011072]
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('dotnet', mapping), 1, 5, draw_n=65536),
                                  [int(v / 2147483647 * 65536) for v in expected])
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('dotnet', mapping), (1 << 32) - 1, 50),
                                  fit.native_values(fit.Hypothesis('dotnet', mapping), 1, 50))


def test_small_seed_generators_reference_vectors(backend):
    raw = splitmix(42, 80)
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('splitmix64', 'multiply-high'), 42, 80),
                                  [v * 129 >> 64 for v in raw])
    pcg = [0xA15C02B7, 0x7B47F409, 0xBA1D3330, 0x83D2F293, 0xBFA4784B, 0xCBED606E]
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('pcg32', 'mod'), 42, 6),
                                  [v % 129 for v in pcg])
    mask = (1 << 64) - 1
    rot = lambda x, n: ((x << n) | (x >> (64 - n))) & mask
    state, expected = splitmix(42, 4), []
    for _ in range(80):
        expected.append((rot(state[1] * 5 & mask, 7) * 9 & mask) * 129 >> 64)
        t = state[1] << 17 & mask
        state[2] ^= state[0]
        state[3] ^= state[1]
        state[1] ^= state[2]
        state[0] ^= state[3]
        state[2] ^= t
        state[3] = rot(state[3], 45)
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('xoshiro256ss', 'multiply-high'), 42, 80),
                                  expected)


def test_null_threshold_accounts_for_entire_tier_and_independent_evidence():
    constraints = fit.Segment(phase(vb_values(47))).constraints
    for tier in (1, 2, 3):
        gate = fit.threshold(constraints, fit.tier_trials(tier), .99)
        assert gate['expected_false_survivors'] < 1e-3
        next_p = fit.null_probabilities(constraints)[gate['errors'] + 1]
        assert next_p * gate['trials'] >= 1e-3
        n, errors = len(constraints), gate['errors']
        expected = sum(math.comb(n, e) * (15 / 16)**e * (1 / 16)**(n - e) for e in range(errors + 1))
        assert gate['null_probability'] == pytest.approx(expected)
    assert fit.threshold(constraints[:4], fit.tier_trials(1)) is None
    duplicate = phase(vb_values(47), markers=True)
    duplicate['increments'] *= 2
    with pytest.raises(ValueError, match='distinct'):
        fit.Segment(duplicate)


@pytest.mark.parametrize('tier', (1, 2, 3))
def test_positive_controls_real_tier_fallback(backend, tier):
    length = 112
    if tier == 1:
        bits = struct.unpack('<I', struct.pack('<f', -17.0))[0]
        seed = (bits + (bits >> 24)) & ((1 << 24) - 1)
        values = vb_values(seed, length, xor=37, mapping='int129-b32')
        window = (seed - 16, seed + 17)
    elif tier == 2:
        seed, state, values = 47, 47, []
        for _ in range(length):
            state = (214013 * state + 2531011) % (1 << 31)
            values.append((state >> 16) % 129)
        window = (0, 64)
    else:
        seed = 47
        rng = np.random.RandomState(seed)
        values = [int(rng.random() * 129) for _ in range(length)]
        window = (0, 64)
    result = fit.battery(phase(values, markers=True), state_range=window, threads=1)
    assert result['tier'] == tier
    assert len(result['tiers']) == tier
    assert all(not r['survivors'] and r['verdict'] == 'NOT DERIVABLE' for r in result['tiers'][:-1])
    assert any(v.get('state') == seed for v in result['survivors'])
    assert all(v['expected_false_survivors'] < 1e-3 for v in result['survivors'])
    if tier == 1:
        assert any(v['xor'] == 37 for v in result['survivors'])
    # With the kernel built, every tier scans in it: a full tier-1 NumPy pass
    # over 2**24 states per hypothesis and lattice row takes hours.
    assert {scan['backend'] for r in result['tiers'] for scan in r['scans']} == {'native'}


def test_tier_one_runs_without_the_kernel_and_wider_tiers_refuse(monkeypatch):
    bits = struct.unpack('<I', struct.pack('<f', -17.0))[0]
    seed = (bits + (bits >> 24)) & ((1 << 24) - 1)
    row = phase(vb_values(seed, 112, xor=37, mapping='int129-b32'), markers=True)
    monkeypatch.setattr(fit, 'backend', None)
    result = fit.battery(row, state_range=(seed - 16, seed + 17))
    assert result['tier'] == 1 and result['thread_backend'] == 'numpy'
    assert any(v['state'] == seed and v['xor'] == 37 for v in result['survivors'])
    catalogues = {1: [fit.Hypothesis()], 2: [fit.Hypothesis('msvc')], 3: []}
    with pytest.raises(fit.NativeUnavailable, match='build-native.sh'):
        fit.battery(phase(vb_values(seed + 1000, 112)), state_range=(0, 64), catalogues=catalogues)
    capped = fit.battery(phase(vb_values(seed + 1000, 112)), state_range=(0, 64), catalogues=catalogues,
                         top_tier=1)
    assert [t['tier'] for t in capped['tiers']] == [1] and not capped['survivors']


def test_fnv64_splitmix_negative_control_all_tiers(backend):
    seed = 0xCBF29CE484222325
    for char in b'kestrel-battery/negative-control':
        seed = ((seed ^ char) * 0x100000001B3) & ((1 << 64) - 1)
    assert seed == 0x395FEE10F83860D5
    values = [v * 129 >> 64 for v in splitmix(seed, 112)]
    result = fit.battery(phase(values, markers=True), state_range=(0, 64), threads=1)
    assert result['verdict'] == 'NOT DERIVABLE'
    assert result['tier'] is None and not result['survivors']
    assert len(result['tiers']) == 3
    assert all(not r['survivors'] for r in result['tiers'])
    assert result['search_scope'] == 'window'


def test_zero_low_xor_and_high_bits_resolved_by_markers(backend):
    row = phase(vb_values(53, xor=48), markers=True)
    catalogue = [fit.Hypothesis(mapping='int129-b64', xor_pass=True)]
    result = fit.scan_tier(fit.Segment(row), 1, state_range=(0, 64), catalogue=catalogue)
    assert any(v['state'] == 53 and v['xor'] == 48 for v in result['survivors'])
    assert not any(v['state'] == 53 and v['xor'] == 0 for v in result['survivors'])


def test_two_parity_streams_are_fitted_independently():
    values = np.empty(240, dtype=int)
    values[::2], values[1::2] = vb_values(37, 120, stride=2), vb_values(53, 120, stride=2)
    h = fit.Hypothesis(mapping='int129-b64', stride=2)
    result = fit.scan_tier(fit.Segment(phase(values)), 1, state_range=(0, 64), catalogue=[h])
    streams = result['survivors'][0]['streams']
    assert any(v['state'] == 37 for v in streams[0])
    assert any(v['state'] == 53 for v in streams[1])


def test_lattice_rows_reuse_triples_and_increment_validator():
    row = phase(vb_values(53, 150), ramp=True)
    row['increments'] = [dict(col=j, value=(row['residue'][j + 1] - row['residue'][j]) % 16)
                         for j in range(149)]
    row['increments'] = [v for v in row['increments'] if v['col'] != 61]
    segment = fit.Segment(row)
    assert len(segment.constraints) == len(fit.triples(row, np.asarray(row['cols']), limit=150))
    result = fit.scan_tier(segment, 1, state_range=(0, 64),
                           catalogue=[fit.Hypothesis(mapping='int129-b64')], interleaved=False)
    hit = next(v for v in result['survivors'] if v['state'] == 53)
    assert hit['increment_validation']['accuracy'] == 1
    assert hit['increment_validation']['ramp'] % 16 == 3


def test_other_hop_placement_and_non_power_of_two_modulus(backend):
    h = fit.Hypothesis('msvc', 'mod')
    draws = fit.native_values(h, 47, 96, draw_n=21)
    row = other(54 + 2 * draws, 21)
    row.update(offset=54, scale=2)
    segment = fit.Segment(row)
    result = fit.scan_tier(segment, 2, state_range=(0, 64), catalogue=[h])
    assert [v['state'] for v in result['survivors']] == [47]


def test_seed_windows_errors_and_native_abi(backend):
    segment = fit.Segment(phase(vb_values(53)))
    h = fit.Hypothesis(mapping='int129-b64')
    assert fit.native_scan(segment, h, segment.constraints, 0, state_range=(53, 54))[0]['state'] == 53
    assert not fit.native_scan(segment, h, segment.constraints, 0, state_range=(0, 53))
    assert backend.library.tablefit_scan(0, None, 0) == fit.Status.MISMATCH
    for window in ((-1, 1), (1, 1), (1 << 24, (1 << 24) + 1)):
        with pytest.raises(ValueError):
            fit.native_scan(segment, h, segment.constraints, 0, state_range=window)
    with pytest.raises(ValueError):
        fit.native_scan(segment, h, segment.constraints, 0, state_range=(0, 64), threads=0)


@pytest.mark.parametrize('budgeted', (False, True))
def test_benchmark_single_thread(backend, capsys, budgeted):
    h = fit.Hypothesis('msvc', 'mod')
    segment = fit.Segment(other(fit.native_values(h, 47, 96)))
    budget = fit.threshold(segment.constraints, fit.tier_trials(2))['errors'] if budgeted else 0
    start = time.perf_counter()
    hits = fit.native_scan(segment, h, segment.constraints, budget, state_range=(0, 1 << 17), threads=1)
    elapsed = time.perf_counter() - start
    assert any(v['state'] == 47 for v in hits)
    with capsys.disabled():
        print(f'\nnative MSVC scan: {elapsed * 1e9 / (1 << 17):.2f} ns/state; '
              f'{1 << 17} states; one thread; threshold={budget}')


def test_battery_stops_at_the_first_tier_with_a_survivor(monkeypatch):
    calls = []
    original = fit.scan_tier

    def scan(segment, tier, **kwargs):
        calls.append(tier)
        return original(segment, tier, **dict(kwargs, catalogue=[fit.Hypothesis(mapping='int129-b64')]))
    monkeypatch.setattr(fit, 'scan_tier', scan)
    result = fit.battery(phase(vb_values(47)), state_range=(0, 64))
    assert result['tier'] == 1 and calls == [1]
    assert result['search_scope'] == 'window'


def test_one_full_24bit_numpy_scan():
    seed = 12654321
    segment = fit.Segment(phase(vb_values(seed, mapping='int129-b32'), markers=True))
    gate = fit.threshold(segment.constraints, fit.tier_trials(1))
    hits = fit.numpy_scan(segment, fit.Hypothesis(), segment.constraints, gate['errors'])
    assert [(v['state'], v['sign']) for v in hits] == [(seed, 1)]


def test_noisy_sparse_negative_sign_and_missing_initial_cells():
    seed = 47
    row = phase(-np.asarray(vb_values(seed, 150)), markers=True)
    row['residue'][31] = (row['residue'][31] + 3) % 16
    row['residue'][63] = (row['residue'][63] + 7) % 16
    ids = [i for i in range(150) if i not in (*range(7), 35, 36, 112)]
    for key in ('cols', 'residue', 'modulus'):
        row[key] = [row[key][i] for i in ids]
    result = fit.scan_tier(fit.Segment(row), 1, state_range=(0, 64),
                           catalogue=[fit.Hypothesis(mapping='int129-b64')], interleaved=False)
    assert any(v['state'] == seed and v['sign'] == -1 for v in result['survivors'])


def test_markers_without_absolute_cells():
    values = vb_values(47, 100)
    row = dict(cols=[], residue=[], modulus=[], increments=[
        dict(col=j, value=(values[j + 1] - values[j]) % 128, exact=True)
        for j in range(0, 99, 2)])
    result = fit.scan_tier(fit.Segment(row), 1, state_range=(0, 64),
                           catalogue=[fit.Hypothesis(mapping='int129-b64')], interleaved=False)
    assert any(v['state'] == 47 for v in result['survivors'])


def test_xor_on_non_power_of_two_other_uses_full_evidence():
    h = fit.Hypothesis(xor=5, xor_pass=True)
    values = fit.numpy_values(h, 47, np.arange(96), draw_n=129)
    row = dict(kind='other', cols=list(range(96)), values=values.tolist(), draw_n=129)
    result = fit.scan_tier(fit.Segment(row), 1, state_range=(0, 64), catalogue=[h])
    assert any(v['state'] == 47 and v['xor'] == 5 for v in result['survivors'])


def test_native_capacity_overflow_and_inclusive_32bit_last_seed(backend):
    h = fit.Hypothesis('numerical-recipes', 'mod')
    values = fit.native_values(h, (1 << 32) - 1, 96)
    segment = fit.Segment(other(values))
    assert fit.native_scan(segment, h, segment.constraints, 0,
                           state_range=((1 << 32) - 2, 1 << 32))[0]['state'] == (1 << 32) - 1
    weak = fit.Segment(dict(kind='other', cols=[0], values=[0], draw_n=2))
    with pytest.raises(ValueError, match='capacity'):
        fit.native_scan(weak, fit.Hypothesis('msvc', 'mod'), weak.constraints, 0, state_range=(0, 20000))


def test_exact_increment_columns_do_not_enable_lattice_ramp():
    row = phase(vb_values(47, xor=37), markers=True)
    row.pop('nuisance')
    row['exact_increment_cols'] = [v['col'] for v in row['increments']]
    segment = fit.Segment(row)
    assert not segment.ramp
    assert segment.constraints[0].modulus == 128


def test_parity_preserves_lattice_component_boundaries():
    row = phase(vb_values(47, 150), ramp=True)
    row['increments'] = [dict(col=j, value=(row['residue'][j + 1] - row['residue'][j]) % 16)
                         for j in range(149) if j != 61]
    segment = fit.Segment(row).parity(0)
    assert 30 not in {v['col'] for v in segment.row['increments']}
    for c in segment.constraints:
        assert not (min(c.positions) <= 30 < max(c.positions))


def test_other_marker_lattice_with_supplied_draw_indices(backend):
    h = fit.Hypothesis('msvc', 'mod')
    indices = np.arange(0, 192, 2)
    draws = fit.native_values(h, 47, 192, draw_n=37)[indices]
    segment = fit.Segment(dict(kind='other', observable='marker-positions', draw_n=37,
                               cols=indices.tolist(), values=(3 + 4 * draws).tolist(), offset=3, scale=4))
    result = fit.scan_tier(segment, 2, state_range=(0, 64), catalogue=[h])
    assert [v['state'] for v in result['survivors']] == [47]


@pytest.mark.parametrize('seed', (0, 161803399, 1 << 30, (1 << 31) - 1, 1 << 31, (1 << 32) - 1))
def test_dotnet_signed_seed_and_constructor_overflow(backend, seed):
    signed = ct.c_int32(seed).value
    subtract = (1 << 31) - 1 if signed == -(1 << 31) else abs(signed)
    words = [0] * 56
    mj, mk = 161803398 - subtract, 1
    words[55] = mj
    wrap = lambda x: ct.c_int32(x).value
    for i in range(1, 55):
        ii = 21 * i % 55
        words[ii] = mk
        mk = wrap(mj - mk)
        if mk < 0:
            mk += (1 << 31) - 1
        mj = words[ii]
    for _ in range(4):
        for i in range(1, 56):
            words[i] = wrap(words[i] - words[1 + (i + 30) % 55])
            if words[i] < 0:
                words[i] += (1 << 31) - 1
    expected, left, right = [], 0, 21
    for _ in range(100):
        left, right = left % 55 + 1, right % 55 + 1
        value = wrap(words[left] - words[right])
        if value == (1 << 31) - 1:
            value -= 1
        if value < 0:
            value += (1 << 31) - 1
        words[left] = value
        expected.append(int(value * (1 / ((1 << 31) - 1)) * 65536))
    np.testing.assert_array_equal(fit.native_values(fit.Hypothesis('dotnet', 'next'), seed, 100,
                                                    draw_n=65536), expected)


@pytest.mark.parametrize('native_path', (False, True))
def test_other_values_are_exact_integers_not_circular_phases(backend, native_path):
    scan = fit.native_scan if native_path else fit.numpy_scan
    h = fit.Hypothesis(mapping='int129-b64')
    values = vb_values(47)
    values[0] += 129
    segment = fit.Segment(other(values))
    assert not scan(segment, h, segment.constraints, 0, state_range=(47, 48))


# --------------------------------------------------------------------------- #
# phase fit: synthetic phase cells with independent nuisance phases and damaged cells


@pytest.mark.parametrize('tier,family,mapping', [
    (1, 'vb6', 'int129-b32'), (2, 'msvc', 'int129-b32'),
    (3, 'mt19937', 'mod')])
def test_recovery_uses_each_battery_tier(backend, tier, family, mapping):
    hypotheses = {1: [fit.Hypothesis()], 2: [fit.Hypothesis('msvc')],
                  3: [fit.Hypothesis('mt19937', 'mod')]}
    h = fit.Hypothesis(family, mapping)
    vals = fit.generator_values(h, 1701, 150)
    row = dict(family='psk', row=0, cols=list(range(150)),
               residue=(vals % 32).tolist(), modulus=[32] * 150, nuisance='offset')
    result = fit.recover_cells(dict(rows=[row]), state_range=(1600, 1800), catalogues=hypotheses)
    assert result['rows'][0]['tier'] == tier
    assert len(result['rows'][0]['tiers']) == tier
    assert len(result['predictions']) == 1
    predicted = result['predictions'][0]
    assert set(predicted['modulus']) == {128}
    np.testing.assert_array_equal(predicted['residue'][:150], (vals.astype(int) - int(vals[0])) % 128)


def test_recovery_retains_measurements_when_battery_exhausted(backend):
    rng = np.random.default_rng(91)
    row = dict(family='ofdm', row=27, cols=list(range(150)),
               residue=rng.integers(32, size=150).tolist(), modulus=[32] * 150)
    result = fit.recover_cells(dict(rows=[row]), state_range=(0, 128),
                               catalogues={1: [fit.Hypothesis()], 2: [fit.Hypothesis('msvc')],
                                           3: [fit.Hypothesis('mt19937', 'mod')]})
    assert not result['predictions']
    assert len(result['rows'][0]['tiers']) == 3
    assert result['rows'][0]['verdict'] == 'NOT DERIVABLE'


def test_additional_observation_eliminates_contradicted_candidate():
    vals = fit.numpy_values(fit.Hypothesis(), 47, range(128))
    coarse = dict(family='psk', row=0, cols=list(range(128)),
                  residue=(vals % 16).tolist(), modulus=[16] * 128, nuisance='offset')
    exact = dict(coarse, cols=list(range(64)), residue=vals[:64].tolist(), modulus=[128] * 64)
    options = dict(state_range=(47, 48), catalogues={1: [fit.Hypothesis(), fit.Hypothesis(xor=16)]})
    ambiguous = fit.recover_cells(dict(rows=[coarse]), **options)
    assert {hit['xor'] for hit in ambiguous['rows'][0]['survivors']} == {0, 16}
    assert not ambiguous['predictions']
    result = fit.recover_cells(dict(rows=[coarse, exact]), **options)
    assert len(result['predictions']) == 1
    np.testing.assert_array_equal(result['predictions'][0]['residue'][:128],
                                  (vals.astype(int) - int(vals[0])) % 128)


def test_origin_aliases_are_candidates_for_frame_confirmation_never_predictions():
    vals = fit.numpy_values(fit.Hypothesis(), 47, range(128))
    observation = dict(kind='tone', band=0, phase=(-vals.astype(int)).tolist(),
                       conf=[1] * 128, order=2, offsets=[0, 1])
    options = dict(catalogues={1: [fit.Hypothesis()], 2: [], 3: []}, state_range=(40, 60))

    def candidates(observation):
        result = fit.recover_cells(observe.lattice_rows([observation]), **options)
        row, = result['rows']
        assert not result['predictions'] and row['leader']['state'] == 47 and row['leader']['resolved']
        return {p['origin_offset']: p['residue'] for p in row['candidate_predictions']}
    for offset, residue in candidates(observation).items():
        shifted = fit.numpy_values(fit.Hypothesis(), fit.jump(47, -offset), range(411)).astype(int)
        assert residue == ((shifted - shifted[0]) % 128).tolist()
    registered = candidates(dict(observation, cols=list(range(128))))
    assert list(registered) == [0] and registered[0][:128] == ((vals.astype(int) - int(vals[0])) % 128).tolist()


@pytest.mark.parametrize('stride, direction', [(1, 1), (2, -1)])
def test_shifted_registrations_survive_exactly_as_scanned_ones(backend, monkeypatch, stride, direction):
    truth = fit.Hypothesis(stride=stride, direction=direction)
    vals = fit.numpy_values(truth, 4711, range(128))
    observation = dict(kind='tone', band=0, phase=(-vals.astype(int)).tolist(),
                       conf=[1] * 128, order=2, offsets=[-2, -1, 0, 1, 2])
    lattice = observe.lattice_rows([observation])
    options = dict(catalogues={1: [fit.Hypothesis(), truth, fit.Hypothesis(stride=3)], 2: [], 3: []},
                   top_tier=1, threads=2)

    def registrations():
        trials = fit.recover_cells(lattice, **options)['rows'][0]['registrations']
        return {t['origin_offset']: sorted((v['state'], v['sign'], v['stride'], v['direction'])
                                           for v in t['survivors']) for t in trials}, trials
    shortcut, trials = registrations()
    assert any('shift' in t for t in trials) and shortcut[0] and all(shortcut.values())
    monkeypatch.setattr(fit, 'SHIFTED_REGISTRATIONS', False)
    scanned, trials = registrations()
    assert not any('shift' in t for t in trials)
    assert shortcut == scanned
    assert (4711, 1, stride, direction) in scanned[0]


def test_shifted_registrations_of_a_row_nothing_fits_scan_nothing(backend, monkeypatch):
    rng = np.random.default_rng(9)
    observation = dict(kind='tone', band=0, phase=rng.integers(0, 128, 128).tolist(),
                       conf=[1] * 128, order=2, offsets=[-2, -1, 0, 1, 2])
    lattice = observe.lattice_rows([observation])
    options = dict(catalogues={1: [fit.Hypothesis(), fit.Hypothesis(stride=2), fit.Hypothesis(stride=2, xor=3,
                                                                                         xor_pass=True)],
                               2: [], 3: []}, top_tier=1, threads=2)

    def registrations():
        trials = fit.recover_cells(lattice, **options)['rows'][0]['registrations']
        return {t['origin_offset']: t['survivors'] for t in trials}, trials
    shortcut, trials = registrations()
    # Offsets -2 and -1 drop their negative columns, so only +1 and +2 move registration 0.
    assert [t['origin_offset'] for t in trials if 'shift' in t] == [1, 2]
    assert all(not t['scans'] for t in trials if 'shift' in t)
    monkeypatch.setattr(fit, 'SHIFTED_REGISTRATIONS', False)
    scanned, trials = registrations()
    assert all(t['scans'] for t in trials)
    assert shortcut == scanned and not any(scanned.values())


def test_a_psk_row_below_the_floor_stays_open_and_unsearched(caplog):
    vals = fit.numpy_values(fit.Hypothesis(), 47, range(128))
    observation = dict(kind='tone', band=0, phase=(-vals.astype(int)).tolist(),
                       conf=[.6] * 128, order=2, offsets=[0])
    lattice = observe.lattice_rows([observation])
    options = dict(state_range=(40, 60), catalogues={1: [fit.Hypothesis()], 2: [], 3: []}, top_tier=1)
    with caplog.at_level('INFO', logger=fit.log.name):
        held = fit.recover_cells(lattice, **options)
    row, = held['rows']
    assert row['verdict'] == 'OPEN' and row['materialization_reason'] == 'evidence below floor'
    assert row['median_confidence'] == pytest.approx(.6) and row['floor'] == fit.PHASE_FLOOR
    assert not row['survivors'] and not held['predictions'] and 'scans' not in row
    assert any('evidence below floor' in m for m in caplog.messages)
    searched = fit.recover_cells(lattice, floor=0, **options)
    assert {v['state'] for v in searched['rows'][0]['survivors']} == {47}


# --------------------------------------------------------------------------- #
# Generators from exact table entries

def _record_from(draw, bw=500, slot=0):
    """A record drawn as a bank draws one: two rejection permutations, then the
    placement draws."""
    from hfmodem.kestrel.banks.bank import generate_other, layouts
    l = layouts()[bw][slot]

    def permutation(n):
        out = []
        while len(out) < n:
            v = draw(n)
            if v not in out:
                out.append(v)
        return np.array(out)
    chan = permutation(l.n)
    return chan, permutation(l.k), generate_other(bw, slot, draw)


def _tier_record(tier):
    """``(record, seed, window)`` drawn by one generator of ``tier``, each from
    an implementation independent of the battery's."""
    if tier == 1:
        from hfmodem.kestrel.banks import recover
        head = recover.randomize_state(62)
        seed = recover.forward_chain(500, head)['records'][0]['seed']
        return recover._generated_records(500, head)[0], seed, (seed - 16, seed + 17)
    if tier == 2:
        state = 47

        def draw(n):
            nonlocal state
            state = (214013 * state + 2531011) % (1 << 31)
            return (state >> 16) % n
    else:
        rng = random.Random(47)
        draw = lambda n: rng.getrandbits(32) % n
    return _record_from(draw), 47, (0, 64)


def _entries(record, rng, open_fraction=.3):
    from hfmodem.kestrel.banks.bank import other_to_tables
    chan, turbo, other = record
    tables = other_to_tables(500, 0, other)
    refs = set(tables['references'].tolist())
    hide = lambda a: [None if rng.random() < open_fraction else int(v) for v in a]
    return dict(chan=hide(chan), turbo=hide(turbo),
                allocation=[None if c in refs or rng.random() < open_fraction else int(v)
                            for c, v in enumerate(tables['allocation'])],
                reference_bins=tables['reference_bins'].tolist())


@pytest.mark.parametrize('tier', (1, 2, 3))
def test_each_tier_is_recovered_from_exact_entries_alone(backend, tier):
    record, seed, window = _tier_record(tier)
    entries = _entries(record, np.random.default_rng(tier))
    result = fit.fit_record(500, 0, entries, state_range=window)
    assert (result['verdict'], result['battery']['tier'], result['origin']) == ('DERIVABLE', tier, 'chan')
    assert {s['state'] for s in result['survivors']} == {seed}
    assert result['surface']['rejected_draws_before'] == [0] * len(result['surface']['rejected_draws_before'])
    for predicted, truth in zip(result['predicted'], record):
        np.testing.assert_array_equal(predicted, truth)
    assert result['generated']['chan'] == entries['chan'].count(None) > 0
    assert result['generated']['allocation'] == entries['allocation'].count(None) > 24


def test_a_bank_drawn_by_no_generator_is_not_derivable(backend):
    from . import synthetic
    result = fit.fit_record(500, 0, _entries(synthetic.bank().record(500, 0), np.random.default_rng(5), 0),
                            state_range=(0, 64))
    assert result['verdict'] == 'NOT DERIVABLE' and result['battery']['tier'] is None
    assert result['survivors'] == [] and result['predicted'] is None


def test_hop_draws_alone_find_the_generator_but_predict_nothing_before_them():
    from hfmodem.kestrel.banks import recover
    record, _, _ = _tier_record(1)
    entries = dict(_entries(record, np.random.default_rng(9), 0), chan=None, turbo=None)
    gap = recover.forward_chain(500, recover.randomize_state(62))['records'][0]['gap_state']
    result = fit.fit_record(500, 0, entries, state_range=(gap - 8, gap + 9),
                            catalogues={1: [fit.Hypothesis()], 2: [], 3: []})
    assert (result['verdict'], result['origin'], result['predicted']) == ('DERIVABLE', 'allocation', None)
    assert 'before allocation' in result['reason']


def test_entry_rows_state_their_rejected_draws():
    row = fit.entry_row([5, None, 7, 2], 9, gaps=[0, 0, 2, 1])
    assert (row['cols'], row['values'], row['draw_n']) == ([0, 4, 6], [5, 7, 2], 9)
    with pytest.raises(ValueError, match='gap'):
        fit.entry_row([1, 2], 9, gaps=[0])
