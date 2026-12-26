# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from hashlib import sha256
import os
import re

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import Bank, BUILTIN
from hfmodem.kestrel.banks.bank import (BANDWIDTHS, CQ_SLOT, _crc, _perm_bytes, layouts,
                                        other_to_tables, phase_array, phase_bytes, read_records,
                                        records_bytes, tables_to_other)
from hfmodem.kestrel.rx import cq, tablegen as tg
from . import synthetic
from .helpers import copy


def manifest(path, transform):
    (path / 'bank.toml').write_text(transform((path / 'bank.toml').read_text()))


def mutate(path, name, transform, *, crc=False, digest=True):
    old = (path / name).read_bytes()
    new = bytes(transform(bytearray(old)))
    if crc:
        new = new[:-2] + _crc(new[:-2])
    (path / name).write_bytes(new)
    if digest:
        manifest(path, lambda s: s.replace(sha256(old).hexdigest(), sha256(new).hexdigest()))


def assert_same_tables(a, b):
    for bw in BANDWIDTHS:
        for x, y in zip(a.records[bw], b.records[bw]):
            assert (x is None) == (y is None)
            if x is not None:
                for u, v in zip(x, y):
                    np.testing.assert_array_equal(u, v)
    assert len(a.cq_readings) == len(b.cq_readings)
    for x, y in zip(a.cq_readings, b.cq_readings):
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)
    for name in ('ofdm_phase', 'psk_phase', 'ofdm_res', 'psk_res'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_builtin_tables_are_kestrels_own():
    for bw in BANDWIDTHS:
        for r, (seed, n, k) in enumerate(tg._SPECS[f'bw{bw}']):
            chan, turbo, _ = BUILTIN.record(bw, r)
            np.testing.assert_array_equal(chan, tg.interleaver(f'bw{bw}', 1, r))
            np.testing.assert_array_equal(turbo, tg.interleaver(f'bw{bw}', 2, r))
    place, perm, _ = cq.tables()
    np.testing.assert_array_equal(BUILTIN.cq[0], place)
    np.testing.assert_array_equal(BUILTIN.cq[1], perm)
    t = BUILTIN.cq_tables
    np.testing.assert_array_equal(t['allocation'], cq.ALLOCATION)
    np.testing.assert_array_equal(t['reference_classes'], cq.REFERENCE_CLASSES)
    np.testing.assert_array_equal(t['references'], cq.REFERENCES)
    np.testing.assert_array_equal(BUILTIN.ofdm_phase[:62, :409], tg.scramble())
    for r in range(3):
        np.testing.assert_array_equal(BUILTIN.tables(500, r)['allocation'], tg.bw500_alloc(r))
        np.testing.assert_array_equal(BUILTIN.tables(500, r)['reference_classes'], tg.bw500_map2(r))
        np.testing.assert_array_equal(BUILTIN.tables(2300, r)['base_bins'],
                                      (tg.base_bins_col0, tg.base_bins_col1, tg.base_bins_col2)[r]())
    np.testing.assert_array_equal(BUILTIN.tables(2300, 3)['allocation'], tg.alloc_col3())
    np.testing.assert_array_equal(BUILTIN.tables(2750, 3)['allocation'], tg.alloc_col3(20, 6))
    np.testing.assert_array_equal(BUILTIN.tables(2300, 3)['map2'], tg.map2_col3())
    for bw, r in [(b, r) for b, (recs, *_) in tg._OFDM.items() for r in recs]:
        np.testing.assert_array_equal(BUILTIN.tables(int(bw[2:]), r)['gap_cells'], tg.gap_cells(bw, r))
    for bw, r in tg._TONE:
        np.testing.assert_array_equal(BUILTIN.tables(int(bw[2:]), r)['tone_pilots'], tg.tone_pilots(bw, r))
    # The built-in content is the measured rows it keys from.
    for b in range(13):
        row = tg.grid_row(b)
        np.testing.assert_array_equal(BUILTIN.psk_phase[b, :len(row)], row)
        assert BUILTIN.psk_known[b].sum() == len(row)


def test_builtin_is_lazy_and_full():
    assert BUILTIN.ceiling(500) == 13 and BUILTIN.ceiling('2300') == 16 and BUILTIN.ceiling(2750) == 17
    assert BUILTIN.covers(2750, 17) and not BUILTIN.covers(500, 14)
    assert BUILTIN == BUILTIN and BUILTIN != copy()
    assert {BUILTIN: 1}[BUILTIN] == 1


def test_round_trip_and_digest(tmp_path):
    path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)
    assert sorted(p.name for p in path.iterdir()) == [
        'bank.toml', 'ofdm-phase.bin', 'psk-phase.bin', 'psk-phase.res', 'records-2300.bin',
        'records-2750.bin', 'records-500.bin']
    loaded = banks.load(path)
    assert_same_tables(loaded, BUILTIN)
    assert loaded == banks.load(path) and {loaded: 1}[banks.load(path)] == 1
    builtin = dict(headers=BUILTIN.headers, control_carry='fixed-50')
    assert loaded.digest == BUILTIN.digest == copy(**builtin).digest == copy(
        'other label', provenance={'cq': 'measured'}, **builtin).digest != copy().digest
    assert loaded.revision == 'built-in' and loaded.flavor == 'tables' and loaded.generator is None
    assert copy(whitener=1) != loaded and copy(control_offset=1) != loaded
    with pytest.raises(ValueError, match='must be empty'):
        banks.write(BUILTIN, path)


def test_write_builds_beside_the_target_and_load_ignores_dotfiles(tmp_path, monkeypatch):
    (tmp_path / 'empty').mkdir()
    path = banks.write(BUILTIN, tmp_path / 'empty', tables=True)
    (path / '.DS_Store').write_bytes(b'\0')
    assert_same_tables(banks.load(path), BUILTIN)

    def full(fd):
        raise OSError('disk full')
    monkeypatch.setattr(os, 'fsync', full)
    with pytest.raises(OSError, match='disk full'):
        banks.write(BUILTIN, tmp_path / 'other', tables=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['empty']


def test_write_syncs_everything_before_the_rename_and_keeps_the_umask(tmp_path, monkeypatch):
    synced, real = [], os.fsync

    def fsync(fd):
        synced.append(fd)
        real(fd)
    monkeypatch.setattr(os, 'fsync', fsync)
    previous = os.umask(0o022)
    try:
        path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)
    finally:
        os.umask(previous)
    files = len(list(path.iterdir()))
    if os.name == 'nt':  # neither a directory to sync nor a umask
        assert len(synced) == files
        return
    # Each file, the directory before the rename, and its parent after it.
    assert len(synced) == files + 2
    assert (path.stat().st_mode & 0o777) == 0o755
    assert all((p.stat().st_mode & 0o777) == 0o644 for p in path.iterdir())


def test_write_through_a_symlink_to_an_empty_directory_fills_its_target(tmp_path):
    (tmp_path / 'target').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'target')
    assert banks.write(BUILTIN, tmp_path / 'link', tables=True) == tmp_path / 'link'
    assert (tmp_path / 'link').is_symlink()
    assert_same_tables(banks.load(tmp_path / 'target'), BUILTIN)


def test_a_generator_draws_one_cq_reading():
    with pytest.raises(ValueError, match=r'coverage cq = 2: the generator draws 1 reading'):
        Bank.from_generator('two', 'vb6-rnd', BUILTIN.generator, coverage={'500': '', '2300': '', '2750': '', 'cq': 2})
    copy(generator=BUILTIN.generator)
    with pytest.raises(ValueError, match=r'cq reading 2: the generator draws 1 reading'):
        copy(cq=(BUILTIN.cq, BUILTIN.cq), generator=BUILTIN.generator)
    other = Bank.from_generator('other', 'vb6-rnd', dict(BUILTIN.generator, segments=[dict(part='cq', state=1)])).cq
    with pytest.raises(ValueError, match='cq reading 1 chan: generator mismatch'):
        copy(cq=(other,), generator=BUILTIN.generator)


def test_immutable(tmp_path):
    bank = banks.load(banks.write(synthetic.bank(), tmp_path / 'bank'))
    for a in (*bank.record(500, 0), bank.ofdm_phase, bank.psk_phase, bank.ofdm_res, *bank.cq):
        with pytest.raises(ValueError):
            a.flags.writeable = True
    with pytest.raises(TypeError):
        bank.records[500] = ()
    with pytest.raises(AttributeError):
        bank.control_offset = 1


def test_cq_is_named_not_slot_14(tmp_path):
    with pytest.raises(ValueError, match='cq record'):
        BUILTIN.record(500, CQ_SLOT)
    assert BUILTIN.records[500][CQ_SLOT] is None
    records = {bw: list(rows) for bw, rows in BUILTIN.records.items()}
    records[500][CQ_SLOT] = BUILTIN.cq
    with pytest.raises(ValueError, match='pass it as cq'):
        copy(records=records)
    path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)
    manifest(path, lambda s: s.replace('"500" = "0-13,15-16"', '"500" = "0-16"'))
    with pytest.raises(ValueError, match='slot 14 is the cq record'):
        banks.load(path)


def test_two_unsettled_cq_readings_round_trip(tmp_path):
    second = synthetic.bank().cq
    bank = copy(cq=[BUILTIN.cq, second])
    assert len(bank.cq_readings) == 2
    with pytest.raises(ValueError, match='two readings are unsettled'):
        bank.cq
    path = banks.write(bank, tmp_path / 'bank')
    assert (path / 'cq-second.bin').is_file() and '"cq" = 2' in (path / 'bank.toml').read_text()
    loaded = banks.load(path)
    assert loaded == bank
    assert_same_tables(loaded, bank)
    manifest(path, lambda s: s.replace('"cq" = 2', '"cq" = 1'))
    with pytest.raises(ValueError, match='cq-second.bin'):
        banks.load(path)
    with pytest.raises(ValueError, match='at most two'):
        copy(cq=[BUILTIN.cq] * 3)


def test_cq_absent(tmp_path):
    bank = copy(cq=[])
    with pytest.raises(ValueError, match='cq: record is absent'):
        bank.cq_tables
    with pytest.raises(ValueError, match='cq.*absent'):
        banks.write(bank, tmp_path / 'refused')
    loaded = banks.load(banks.write(bank, tmp_path / 'partial', partial=True))
    assert loaded.cq_readings == () and loaded.coverage['cq'] == 0


def test_partial_bank(tmp_path):
    records = {bw: [row if bw == 500 and r < 3 else None for r, row in enumerate(rows)]
               for bw, rows in BUILTIN.records.items()}
    unknown = np.zeros_like(BUILTIN.psk_res)
    bank = copy(records=records, cq=[], ofdm_phase=np.full_like(BUILTIN.ofdm_phase, 255),
                psk_phase=np.full_like(BUILTIN.psk_phase, 255),
                ofdm_res=np.zeros_like(BUILTIN.ofdm_res), psk_res=unknown)
    assert bank.ceiling(500) == 3 and bank.ceiling(2300) == 0
    assert bank.coverage['500'] == '0-2' and bank.coverage['psk-phase'] == '0/6123'
    with pytest.raises(ValueError, match='500/r03: record is absent'):
        bank.record(500, 3)
    with pytest.raises(ValueError, match='absent'):
        banks.write(bank, tmp_path / 'refused')
    path = banks.write(bank, tmp_path / 'partial', partial=True)
    assert banks.load(path) == bank
    manifest(path, lambda s: s.replace('"500" = "0-2"', '"500" = "0-3"'))
    with pytest.raises(ValueError, match='500/r03'):
        banks.load(path)


def test_partial_phase_coverage():
    res = BUILTIN.ofdm_res.copy()
    res[0, 0] = 0
    phase = BUILTIN.ofdm_phase.copy()
    phase[0, 0] = 255
    assert copy(ofdm_phase=phase, ofdm_res=res).ofdm_known.sum() == res.size - 1
    res[27, 0] = 64
    with pytest.raises(ValueError, match='500/r06: ofdm-phase cell \\(27, 0\\) not known exactly'):
        copy(ofdm_res=res)
    res[27, 0] = 17
    with pytest.raises(ValueError, match='invalid resolution'):
        copy(ofdm_res=res)
    with pytest.raises(ValueError, match='invalid phase byte'):
        copy(ofdm_phase=phase)


@pytest.mark.parametrize('name,kind,match', [
    ('records-500.bin', 'short', 'expected'), ('records-500.bin', 'long', 'expected'),
    ('records-500.bin', 'crc', 'CRC'), ('records-500.bin', 'perm', 'r00 turbo'),
    ('records-500.bin', 'digest', 'SHA-256'), ('ofdm-phase.bin', 'short', 'ofdm-phase.bin'),
    ('psk-phase.bin', 'phase', 'psk-phase cell'),
    ('records-500.bin', 'hop', '500/r00.*hop base'),
    ('records-500.bin', 'mask', '500/r00.*'),
])
def test_file_refusals(tmp_path, name, kind, match):
    path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)

    def corrupt(raw):
        if kind == 'short':
            return raw[:-1]
        if kind == 'long':
            return raw + b'\0'
        if kind == 'perm':
            raw[0:2] = raw[2:4]
        elif kind in ('hop', 'mask'):
            off = 2 * (96 + 300 + (124 + 24 if kind == 'mask' else 0))
            raw[off:off + 2] = b'\xff\xff'
        else:
            raw[0] = 254
        return raw
    mutate(path, name, corrupt, crc=kind in ('perm', 'hop', 'mask'), digest=kind != 'digest')
    with pytest.raises(ValueError, match=match):
        banks.load(path)


@pytest.mark.parametrize('change,match', [
    (lambda s: s.replace('format = 2', 'format = 1'), 'format must be 2'),
    (lambda s: s.replace('format = 2', 'format = 2\nkeying = 1'), 'unknown fields'),
    (lambda s: s.replace('"seed_offset" = 0', '"seed_offset" = -1'), 'control.seed_offset'),
    (lambda s: s.replace('"seed_offset" = 0', '"seed_offset" = 2147483648'), 'control.seed_offset'),
    (lambda s: s.replace('"500" = "0-13,15-16"', '"500" = "0-17"'), 'coverage 500'),
    (lambda s: s.replace('[digest]', '[provenance]\n"cq" = "cited"\n\n[digest]'), 'provenance'),
    (lambda s: s.replace('flavor = "tables"', 'flavor = "mt19937"'), 'unknown flavor'),
])
def test_manifest_refusals(tmp_path, change, match):
    path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)
    manifest(path, change)
    with pytest.raises(ValueError, match=match):
        banks.load(path)


def test_stray_and_missing_files(tmp_path):
    path = banks.write(BUILTIN, tmp_path / 'bank', tables=True)
    (path / 'stray.bin').write_bytes(b'')
    with pytest.raises(ValueError, match='unexpected files'):
        banks.load(path)
    (path / 'stray.bin').unlink()
    manifest(path, lambda s: '\n'.join(l for l in s.splitlines() if not l.startswith('"psk-phase.bin"')))
    with pytest.raises(ValueError, match='digest: files differ'):
        banks.load(path)
    (path / 'psk-phase.bin').unlink()
    with pytest.raises(ValueError, match='missing table files'):
        banks.load(path)


def test_generator_only_and_cross_check(tmp_path):
    path = banks.write(BUILTIN, tmp_path / 'bank')
    assert sorted(p.name for p in path.iterdir()) == ['bank.toml']
    assert_same_tables(banks.load(path), BUILTIN)
    path = banks.write(copy(generator=BUILTIN.generator), tmp_path / 'checked')
    assert '[generator]' in (path / 'bank.toml').read_text()

    def swap(raw):
        raw[:4] = raw[2:4] + raw[:2]
        return raw
    mutate(path, 'records-500.bin', swap, crc=True)
    with pytest.raises(ValueError, match='500/r00 turbo: generator mismatch'):
        banks.load(path)


def test_generator_partial_and_post():
    bank = Bank.from_generator('partial', 'vb6-rnd', BUILTIN.generator,
                               coverage={'500': '0-2', '2300': '', '2750': '', 'cq': 0})
    assert bank.ceiling(500) == 3 and bank.cq_readings == ()
    moved = Bank.from_generator('post', 'vb6-rnd', dict(BUILTIN.generator, post=['xor:5', 'reverse']))
    np.testing.assert_array_equal(moved.ofdm_phase, ((BUILTIN.ofdm_phase % 128) ^ 5)[:, ::-1])


def test_generator_residue_rows():
    a, res = BUILTIN.ofdm_phase.copy(), BUILTIN.ofdm_res.copy()
    res[0, :4] = (0, 16, 32, 64)
    a[0] = (a[0].astype(int) + 13) % 128
    a[0, 0] = 255
    for i, m in ((1, 16), (2, 32), (3, 64)):
        a[0, i] %= m
    copy(ofdm_phase=a, ofdm_res=res, generator=BUILTIN.generator)
    a[0, 1] = (a[0, 1] + 1) % 16
    with pytest.raises(ValueError, match='ofdm-phase cell.*generator mismatch'):
        copy(ofdm_phase=a, ofdm_res=res, generator=BUILTIN.generator)


def test_other_round_trip_and_marker_refusal():
    for bw in BANDWIDTHS:
        for r, row in enumerate(BUILTIN.records[bw]):
            if row is not None:
                np.testing.assert_array_equal(tables_to_other(bw, r, other_to_tables(bw, r, row[2])), row[2])
    records = {bw: list(rows) for bw, rows in BUILTIN.records.items()}
    chan, turbo, other = records[500][3]
    other = other.copy()
    other[1] = other[0]
    records[500][3] = chan, turbo, other
    with pytest.raises(ValueError, match='500/r03.*marker row'):
        copy(records=records)


def test_wide_permutations_and_phase_blocks():
    p = np.arange(65537)
    assert len(_perm_bytes(p)) == 3 * len(p) and _perm_bytes(p)[-3:] == b'\x01\0\0'
    assert _perm_bytes(p[:-1])[-2:] == b'\xff\xff'
    l = layouts()[500][0]
    wide = type(l)(len(p), 1, l.kind, l.symbols, first=l.first, span=l.span, step=l.step, bps=l.bps)
    record = (p, np.array([0]), BUILTIN.record(500, 0)[2])
    (restored,) = read_records(records_bytes([record], [wide]), [wide], 'wide')
    for a, b in zip(restored, record):
        np.testing.assert_array_equal(a, b)
    for name, a, split in (('ofdm', BUILTIN.ofdm_phase, 409), ('psk', BUILTIN.psk_phase, 411)):
        np.testing.assert_array_equal(phase_array(phase_bytes(a, split), name, name), a)


def two_readings():
    """Two cq readings that differ only in where two coded bits are keyed: a
    frame whose bits there are equal keys alike under both."""
    place, perm, other = synthetic.bank().cq
    swapped = place.copy()
    swapped[[0, 100]] = swapped[[100, 0]]
    return (place, perm, other), (swapped, perm, other)


def heard(frame, reading, noise=0.0, seed=0):
    from hfmodem.kestrel.tx import cq as txcq
    with banks.using(copy(cq=[reading])):
        bins = txcq.column_bins(frame)
    power = np.random.default_rng(seed).uniform(0, noise, (cq.CQ.columns, 21))
    power[np.arange(cq.CQ.columns), bins - 54] += 1
    return power


def discriminates(frame, a, b):
    from hfmodem.kestrel.tx import cq as txcq
    keyed = []
    for reading in (a, b):
        with banks.using(copy(cq=[reading])):
            keyed.append(txcq.column_bins(frame))
    return not np.array_equal(*keyed)


def frames(count, seed):
    rng = np.random.default_rng(seed)
    calls = [''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 2)) + str(rng.integers(10))
             + ''.join(rng.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 3)) for _ in range(count)]
    return [cq.build_frame(call, 500) for call in calls]


def test_unsettled_cq_reading_decodes_each_frame_by_crc():
    a, b = two_readings()
    bank = copy(cq=[a, b])
    sent = frames(12, 1)
    assert {discriminates(f, a, b) for f in sent} == {True, False}
    with banks.using(bank):
        for f in sent:
            assert cq.decode_power(heard(f, a)) == f
            assert cq.decode_power(heard(f, b)) == f
            # A wrong reading's two moved bits sit inside what the decoder corrects.
            assert cq.decode_readings(heard(f, a))[0] == f


def test_a_discriminating_frame_settles_the_reading():
    a, b = two_readings()
    bank = copy(cq=[a, b])
    sent = frames(12, 2)
    alike = [f for f in sent if not discriminates(f, a, b)]
    differ = [f for f in sent if discriminates(f, a, b)]
    assert alike and differ
    assert cq.settle(bank, [heard(f, b) for f in alike]) is bank
    with banks.using(bank):
        assert [cq.settling_reading(heard(f, b)) for f in differ] == [1] * len(differ)
    settled = cq.settle(bank, [heard(f, b, noise=.3, seed=i) for i, f in enumerate(sent)])
    assert len(settled.cq_readings) == 1
    for x, y in zip(settled.cq, b):
        np.testing.assert_array_equal(x, y)
    # Frames that settle both readings leave the tie for more traffic.
    assert cq.settle(bank, [heard(differ[0], a), heard(differ[0], b)]) is bank
    with pytest.raises(ValueError, match='no reading 3'):
        bank.settle_cq(2)


def test_cq_is_refused_while_the_reading_is_unsettled():
    from hfmodem.kestrel.tx import cq as txcq
    a, b = two_readings()
    frame = cq.build_frame('W9SSJ', 500)
    with banks.using(copy(cq=[a, b])):
        with pytest.raises(ValueError, match='two readings are unsettled'):
            txcq.column_bins(frame)
    with banks.using(copy(cq=[a, b]).settle_cq(0)):
        txcq.column_bins(frame)


# --------------------------------------------------------------------------- #
# Reference columns for observe.

def test_builtin_references_are_the_observed_geometry():
    from hfmodem.kestrel.banks import observe
    from .test_observe import references

    assert observe.references_from(BUILTIN) == references()
    with pytest.raises(ValueError, match='not an index record'):
        BUILTIN.references(500, 3)


@pytest.mark.parametrize('level', [1, 2, 3])
def test_synthetic_references_classify_its_bursts(level):
    from hfmodem.kestrel.banks import observe
    from .bank_link import render

    bank = synthetic.bank()
    cols, bins = bank.references(500, level - 1)
    l = layouts()[500][level - 1]
    _, _, other = bank.record(500, level - 1)
    classes = other[l.symbols - 1 + 24:].reshape(-1, 2)[l.references, 1]
    np.testing.assert_array_equal(cols, l.references)
    np.testing.assert_array_equal(bins, l.first + (other[l.references] - l.first + l.step * classes) % l.span)
    references = observe.references_from(bank)
    assert sorted(references) == [0, 1, 2] and references != observe.references_from(BUILTIN)
    with banks.using(bank):
        _, audio = render(500, level)
    rows = [row for _, _, items in observe._frames(np.r_[audio, np.zeros(12000)], 500, 5., references=references)
            for row in items if row['kind'] == 'index']
    assert [row['record'] for row in rows] == [level - 1]


# --------------------------------------------------------------------------- #
# Constants descriptions: refusals at load, and what the digest covers.
NET = dict(name='NET-7', parts=['tables-500', 'psk', 'ofdm', 'seed-offset'])
NET_COVERAGE = {'500': '0-3', '2300': '', '2750': '', 'cq': 1}


@pytest.fixture
def keygen_dir(tmp_path):
    bank = Bank.from_generator('net-7', 'xara-keygen-v1', NET, coverage=NET_COVERAGE)
    return banks.write(bank, tmp_path / 'keygen'), bank


def test_a_keygen_description_is_its_name_and_parts(keygen_dir):
    path, bank = keygen_dir
    assert sorted(p.name for p in path.iterdir()) == ['bank.toml']
    text = (path / 'bank.toml').read_text()
    assert 'seed_offset' not in text and '[whitener]' not in text
    loaded = banks.load(path)
    assert loaded == bank and loaded.flavor == 'xara-keygen-v1' and loaded.control_offset >= 1024
    assert loaded.ceiling(500) == 4 and loaded.ceiling(2300) == 0 and len(loaded.cq_readings) == 1


@pytest.mark.parametrize('change,match', [
    (lambda s: s.replace('flavor = "xara-keygen-v1"', 'flavor = "xara-keygen-v2"'), 'unknown flavor'),
    (lambda s: s.replace('flavor = "xara-keygen-v1"', 'flavor = "xara-keygen"'), 'unknown flavor'),
    (lambda s: s.replace('[control]', '[whitener]\n"state" = 29318\n\n[control]'), 'whitener: xara-keygen-v1'),
    (lambda s: s.replace('[control]', '[control]\n"seed_offset" = 5'), 'control.seed_offset: xara-keygen-v1 draws it'),
    (lambda s: s.replace('"carry" = "whole-seed"', '"carry" = "fixed-50"'), 'control.carry'),
    (lambda s: s.replace('"seed-offset"]', '"seed-offset", "whitener"]'), r"unknown parts \['whitener'\]"),
    (lambda s: s.replace(', "ofdm"', ''), r"missing required parts \['ofdm'\]"),
    (lambda s: s.replace('"2300" = ""', '"2300" = "0"'), 'coverage 2300: generator part tables-2300 is not drawn'),
    (lambda s: s.replace('"tables-500", ', '').replace('"500" = "0-3"', '"500" = ""'),
     'coverage cq: generator part tables-500 is not drawn'),
    (lambda s: s.replace('"NET-7"', '"NET 7"'), 'name: expected 1 to 64'),
    (lambda s: s.replace('"NET-7"', '"' + 'N' * 65 + '"'), 'name: expected 1 to 64'),
    (lambda s: s.replace('"crc16-genibus+g"', '"crc32"'), "call_key 'crc32': no such rule"),
    (lambda s: s.replace('[control]', '[control]\n"lead" = 1'), r"control: unknown fields \['lead'\]"),
    (lambda s: s.replace('[generator]', '[generator]\n"version" = 2'), r"generator: unknown fields \['version'\]"),
    (lambda s: s.replace('[coverage]', '[coverage]\n"5000" = ""'), 'coverage: expected'),
    (lambda s: s.replace('format = 2', 'format = 2\nkeygen = 1'), r"unknown fields \['keygen'\]"),
    (lambda s: re.sub(r'"constants" = "[0-9a-f]+"', '"constants" = "' + '0' * 64 + '"', s),
     'digest.constants: 0+ given, the constants expand to'),
])
def test_keygen_refusals(keygen_dir, change, match):
    path, _ = keygen_dir
    manifest(path, change)
    with pytest.raises(ValueError, match=match):
        banks.load(path)


@pytest.mark.parametrize('change,match', [
    (lambda s: s.replace('flavor = "vb6-rnd"', 'flavor = "tables"'), 'missing table files'),
    (lambda s: s.replace('"seed_offset" = 0', '"seed_offset" = 3'), 'fixed-50" is defined at seed_offset 0 only'),
    (lambda s: s.replace('"carry" = "fixed-50"', '"carry" = "half"'), 'control.carry'),
    (lambda s: s.replace('[whitener]\n"state" = 29318', '[whitener]\n"file" = "whitener.bin"'), 'whitener.file'),
    (lambda s: s.replace('"record_order" = "chan,turbo,other"', '"record_order" = "other,chan,turbo"'), 'record_order'),
    (lambda s: s.replace('"construction" = "reject"', '"construction" = "shuffle"'), 'construction'),
    (lambda s: re.sub(r'"500" = (\d+)', r'"500" = { "randomize" = \1 }', s, count=1), 'randomize'),
])
def test_vb6_rnd_refusals(tmp_path, change, match):
    path = banks.write(BUILTIN, tmp_path / 'rnd')
    manifest(path, change)
    with pytest.raises(ValueError, match=match):
        banks.load(path)


def test_a_covered_record_needs_a_source(tmp_path):
    records = {bw: [None if (bw, r) == (2300, 5) else row for r, row in enumerate(rows)]
               for bw, rows in BUILTIN.records.items()}
    path = banks.write(copy(records=records), tmp_path / 'bank', partial=True)
    manifest(path, lambda s: s.replace('"2300" = "0-4,6-16"', '"2300" = "0-16"'))
    with pytest.raises(ValueError, match='2300/r05'):
        banks.load(path)


def test_notes_load_and_change_no_digest(keygen_dir):
    path, bank = keygen_dir
    manifest(path, lambda s: s.replace('flavor =', 'notes = "club net keying, from the net manager; 7 = \\"seven\\""\nflavor ='))
    assert banks.load(path).digest == bank.digest


def test_phase_0_and_128_are_one_rotation():
    psk = BUILTIN.psk_phase.copy()
    cell = tuple(np.argwhere(BUILTIN.psk_known & (psk == 0))[0])
    psk[cell] = 128
    assert copy(psk_phase=psk).digest == copy().digest
    psk[cell] = 1
    assert copy(psk_phase=psk).digest != copy().digest


def test_the_digest_follows_the_constants_not_the_description(tmp_path):
    rnd = banks.load(banks.write(BUILTIN, tmp_path / 'rnd'))
    tables = banks.load(banks.write(rnd, tmp_path / 'tables', tables=True))
    assert rnd.digest == tables.digest == BUILTIN.digest
    assert copy(revision='x', provenance={'cq': 'measured'}).digest == copy().digest
    assert copy(control_carry='fixed-50').digest != copy().digest


def test_the_reference_grid_is_described_in_every_flavor(tmp_path, keygen_dir):
    assert copy().grid480_keyed.sum() == 786 and synthetic.bank().grid480_keyed.all()
    assert copy(grid480=None).digest != copy().digest
    rnd = banks.write(BUILTIN, tmp_path / 'rnd')
    assert '[grid480]\n"keyed" = ["0-392", "0-392"]' in (rnd / 'bank.toml').read_text()
    assert banks.load(rnd).grid480_keyed.sum() == 786
    path, bank = keygen_dir
    assert bank.grid480_keyed.all() and '[grid480]' not in (path / 'bank.toml').read_text()
    manifest(path, lambda s: re.sub(r'"constants" = "[0-9a-f]+"\n', '', s).replace(
        '[control]', '[grid480]\n"keyed" = ["0-99", ""]\n\n[control]'))
    narrowed = banks.load(path)
    assert narrowed.grid480_keyed.sum() == 100 and narrowed.digest != bank.digest
    manifest(path, lambda s: s.replace('"keyed" = ["0-99", ""]', '"keyed" = ["0-471", ""]'))
    with pytest.raises(ValueError, match=r'grid480.keyed\[0\]'):
        banks.load(path)


def test_a_row_known_exactly_is_the_generators_row():
    psk = BUILTIN.psk_phase.astype(int)
    psk[2] = np.where(BUILTIN.psk_known[2], (psk[2] + 7) % 128, psk[2])
    with pytest.raises(ValueError, match=r'psk-phase cell \(2, 0\): generator mismatch'):
        copy(psk_phase=psk, generator=BUILTIN.generator)


@pytest.mark.parametrize('change,match', [
    (dict(control_offset=1), 'control.seed_offset: xara-keygen-v1 draws'),
    (dict(whitener=4242), 'whitener: xara-keygen-v1'),
    (dict(control_carry='fixed-50'), 'control'),
])
def test_what_keygen_fixes_cannot_be_replaced(keygen_dir, change, match):
    _, bank = keygen_dir
    with pytest.raises(ValueError, match=match):
        bank.replace(**change)


@pytest.mark.parametrize('change,match', [
    (lambda s: s.replace('"segments" = [', '"segments" = [7, '), 'segments'),
    (lambda s: s.replace('"heads" = {', '"heads" = { "x" = 1,'), 'heads'),
])
def test_malformed_generator_tables_are_value_errors(tmp_path, change, match):
    path = banks.write(BUILTIN, tmp_path / 'rnd')
    manifest(path, change)
    with pytest.raises(ValueError, match=match):
        banks.load(path)
