# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Differencing and plaintext-free recovery from weight-6 parity checks, on
records keyed with a synthetic bank."""

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import checks as kc, fit, plaintext as kp
from hfmodem.kestrel.banks.bank import other_to_tables
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.coding.turbo import encode_r13
from hfmodem.kestrel.rx import tablegen

from . import synthetic

pytestmark = pytest.mark.skipif(fit.backend is None, reason='table-fit native kernel not built')

BANK = synthetic.bank()
R1 = kp.GEOMETRIES[(500, 1)]


def frame_bits(rng, geom):
    body = bytes(rng.integers(0, 256, geom.n // 8 - 2).tolist())
    return np.unpackbits(np.frombuffer(body + crc16_genibus(body).to_bytes(2, 'big'), np.uint8)).astype(bool)


def true_checks(chan, turbo, n):
    """Every weight-6 dual word of the code, by emitted slot: the checks the
    code's own generator rows hold, n of them spanning every codeword."""
    G = kc._generator(turbo, n)[:, chan]
    return {tuple(h) for h in fit.checks(fit._pack_rows(G.T), n).tolist()}


def psk_record(count, rng):
    """Random frames keyed with the bank's record-1 tables and whitener onto
    two-bit cells, a fixed half of the cells turned half a turn: both their
    bits flipped in every frame."""
    with banks.using(BANK):
        pn = np.asarray(tablegen.whitener(512))[:R1.n].astype(bool)
        chan, turbo, _ = BANK.record(500, 1)
    frames = np.array([frame_bits(rng, R1) for _ in range(count)])
    turned = rng.random(R1.coded // 2) < 0.5
    flip = np.repeat(turned, 2)
    bits = np.array([encode_r13((f ^ pn).astype(int), np.asarray(turbo))[np.asarray(chan)] for f in frames],
                    bool) ^ flip
    return kc.bit_slots(bits, 2), frames, dict(chan=np.asarray(chan), turbo=np.asarray(turbo), pn=pn,
                                                turned=turned, flip=flip)


def test_differencing_cancels_cell_flips():
    slots, _, truth = psk_record(100, np.random.default_rng(9))
    with banks.using(banks.BUILTIN):
        assert (truth['pn'] != np.asarray(tablegen.whitener(512))[:R1.n]).any()
    true = true_checks(truth['chan'], truth['turbo'], R1.n)
    d = kc.differenced(slots, 0)
    assert d.frames == 99
    assert {tuple(h) for h in fit.checks(d.values, d.frames).tolist()} == true
    # Frames as read keep only the checks the flips meet an even number of
    # times: the whitener, a codeword itself, cancels in every check.
    raw = {tuple(h) for h in fit.checks(slots.values, slots.frames).tolist()}
    assert raw == {h for h in true if not truth['flip'][list(h)].sum() % 2} and len(raw) < len(true)


def test_placed_frames_give_the_flips_and_the_whitener():
    slots, frames, truth = psk_record(100, np.random.default_rng(9))
    placed = dict(chan=truth['chan'].tolist(), turbo=truth['turbo'].tolist())
    read = kc.read_frames(slots, placed)
    assert read['frames'] == list(range(100))
    assert read['flips'] == truth['turned'].astype(int).tolist()
    assert (read['info'] == (frames ^ truth['pn'])).all()
    known = np.zeros_like(frames)
    known[:3] = True
    assert kc.whitener_from_decoded(read['info'], frames, known) == truth['pn'].astype(int).tolist()
    header = np.zeros_like(frames)
    header[:, :8] = True
    partial = kc.whitener_from_decoded(read['info'], frames, header)
    assert partial[:8] == truth['pn'][:8].astype(int).tolist() and set(partial[8:]) == {None}


def test_a_misread_frame_is_left_out():
    slots, frames, truth = psk_record(20, np.random.default_rng(11))
    bits = kc._unpack(slots.values, slots.frames)
    bits[5, 3] ^= True
    misread = kc.bit_slots(bits.T, 2)
    read = kc.read_frames(misread, dict(chan=truth['chan'].tolist(), turbo=truth['turbo'].tolist()))
    assert 3 not in read['frames'] and len(read['frames']) == 19
    assert (read['info'] == (np.delete(frames, 3, axis=0) ^ truth['pn'])).all()


def test_the_whitener_ties_the_crc_to_known_payload():
    rng = np.random.default_rng(10)
    pn = rng.integers(0, 2, R1.n).astype(bool)
    frames = np.array([frame_bits(rng, R1) for _ in range(5)])
    payload = np.zeros_like(frames)
    payload[0, :R1.n - 16] = True
    assert kc.whitener_from_decoded(frames ^ pn, frames, payload) == pn.astype(int).tolist()
    assert kc.whitener_from_decoded(frames ^ pn, frames, payload, crc=False)[R1.n - 16:] == [None] * 16


def test_frames_that_disagree_at_a_known_bit_leave_it_open():
    rng = np.random.default_rng(12)
    pn = rng.integers(0, 2, R1.n).astype(bool)
    frames = np.array([frame_bits(rng, R1) for _ in range(2)])
    info = frames ^ pn
    info[1, 4] ^= True
    known = np.zeros_like(frames)
    known[:, :8] = True
    w = kc.whitener_from_decoded(info, frames, known, crc=False)
    assert w[4] is None and w[:4] + w[5:8] == pn[[0, 1, 2, 3, 5, 6, 7]].astype(int).tolist()


def keyed(geom, count, *, error=0.0, seed=1):
    """Observer rows of random frames keyed with the synthetic bank's record,
    each data column misread (another offset in its window) with probability
    `error`; and the bank's tables."""
    rng = np.random.default_rng(seed)
    with banks.using(BANK):
        pn = np.asarray(tablegen.whitener(512))[:geom.n]
        chan, turbo, other = BANK.record(geom.bw, geom.record)
        placement = other_to_tables(geom.bw, geom.record, other)
    alloc = placement['allocation']
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)
    rows = []
    for _ in range(count):
        emitted = encode_r13(frame_bits(rng, geom) ^ pn, np.asarray(turbo))[np.asarray(chan)]
        lit = [0] * geom.ncols
        for c, b in zip(geom.references, placement['reference_bins']):
            lit[c] = int(b)
        for k, c in enumerate(data):
            q = int(kp.GRAY[emitted[3 * k] * 4 + emitted[3 * k + 1] * 2 + emitted[3 * k + 2]])
            if rng.random() < error:
                q = int(rng.choice([x for x in range(8) if x != q]))
            lit[c] = geom.first + (int(alloc[c]) - geom.first + geom.stride * q) % geom.span
        rows.append(dict(kind='index', lit=lit, conf=[1.0] * geom.ncols, training=[]))
    return rows, dict(chan=np.asarray(chan), turbo=np.asarray(turbo), alloc=alloc, pn=pn)


def wrong(result, truth):
    same = {e: set(c['coded']) for c in result['chan_equivalent'] for e in c['emitted']}
    bad = sum(c is not None and c != truth['chan'][e] and truth['chan'][e] not in same.get(e, ())
              for e, c in enumerate(result['chan']))
    return bad + sum(t is not None and t != truth['turbo'][i] for i, t in enumerate(result['turbo']))


def test_both_check_shapes_hold_on_kestrels_encoder():
    rng = np.random.default_rng(3)
    n, perm = 40, rng.permutation(40)
    words = np.array([encode_r13(rng.integers(0, 2, n), perm) for _ in range(16)], bool)
    for order, position in ((0, lambda k, t: kc._coded(0, k, t, n)),
                            (1, lambda k, t: kc._coded(1, k, t, n) if k == 'p' or t >= n else 3 * perm[t])):
        for shape, (u, p) in kc.SHAPES.items():
            for tau in range(max(u + p), n + 3):
                cols = [position(k, t) for k, t in kc._roles((shape, tau))]
                assert not np.bitwise_xor.reduce(words[:, cols], axis=1).any(), (order, shape, tau)
        # Keys past either end hold over the roles they keep.
        for roles in kc._end_keys(n):
            cols = [position(k, t) for k, t in roles]
            assert not np.bitwise_xor.reduce(words[:, cols], axis=1).any(), (order, roles)


def test_kernel_equals_the_python_reference_on_small_records():
    rng = np.random.default_rng(4)
    n = 6
    perm, chan = rng.permutation(n), rng.permutation(3 * n + 12)
    words = np.array([encode_r13(rng.integers(0, 2, n), perm)[chan] for _ in range(40)], bool)
    exclude = np.zeros((len(chan), len(chan)), bool)
    exclude[1, 7] = exclude[3, 4] = True
    for frames in (words, words ^ words[:1]):
        values = fit._pack_rows(frames.T)
        for mask in (None, exclude):
            native = fit.checks(values, len(frames), mask)
            assert len(native) and np.array_equal(native, fit._checks_reference(values, len(frames), mask))


def test_the_search_refuses_without_the_native_kernel(monkeypatch):
    rows, _ = keyed(R1, 4)
    monkeypatch.setattr(fit, 'backend', None)
    with pytest.raises(fit.NativeUnavailable, match='build-native.sh'):
        kc.find_checks(kp.index_slots(rows, R1))


@pytest.mark.parametrize('count', [40, 56])
def test_too_few_frames_give_no_checks(count):
    rows, _ = keyed(R1, count)
    found = kc.find_checks(kp.index_slots(rows, R1))
    assert found['status'] == kc.INSUFFICIENT and not len(found['checks'])
    result = kc.recover_record(rows, R1)
    assert result['status'] == 'UNRESOLVED' and 'chan' not in result


def test_repeated_frames_count_once():
    rows, _ = keyed(R1, 20)
    found = kc.find_checks(kp.index_slots(rows * 5, R1))
    assert found['status'] == kc.INSUFFICIENT and found['frames'] == 20


def test_the_tolerance_keeps_false_checks_below_the_bound():
    assert kc.tolerance(612, 56) is None
    assert kc.tolerance(612, 57) == 0
    for frames in (57, 100, 200, 300):
        tol = kc.tolerance(612, frames)
        assert 2 ** kc._log2_false(612, frames, tol) < kc.FALSE_CHECKS
        assert 2 ** kc._log2_false(612, frames, tol + 1) >= kc.FALSE_CHECKS


@pytest.mark.parametrize('count,error', [(100, 0.0), (200, 0.01), (300, 0.03)])
def test_record_checks_are_found_and_assembled_exactly(count, error):
    rows, truth = keyed(R1, count, error=error, seed=int(1000 * error) + 7)
    slots = kp.index_slots(rows, R1)
    assert slots.frames == count and len(slots.values) == R1.coded
    found = kc.find_checks(slots)
    assert found['status'] == 'FOUND'
    assert {tuple(h) for h in found['checks'].tolist()} == true_checks(truth['chan'], truth['turbo'], R1.n)
    result = kc.assemble(slots, found, R1.n)
    assert wrong(result, truth) == 0
    assert None not in result['chan'] and None not in result['turbo'], result.get('reason')
    # bit 0 and its first parity, the first second parity and its systematic
    # bit, the last termination pair of each constituent: alike in every codeword
    assert len(result['chan_equivalent']) == 4


def test_recovered_record_exports_the_banks_tables():
    rows, truth = keyed(R1, 100, seed=21)
    result = kc.recover_record(rows, R1)
    assert result['status'] == 'COMPLETE', (result.get('reason'), result.get('open'))
    chan, turbo, other = kp.record_tables(result)
    same = {e: set(c['coded']) for c in result['chan_equivalent'] for e in c['emitted']}
    assert all(chan[e] == truth['chan'][e] or truth['chan'][e] in same[e] for e in range(R1.coded))
    assert (turbo == truth['turbo']).all()
    decoded = other_to_tables(500, 1, other)
    data = np.setdiff1d(np.arange(R1.ncols), R1.references)
    assert (decoded['allocation'][data] == truth['alloc'][data]).all()


def test_the_test_rows_are_kestrels_own():
    from hfmodem.kestrel.tx import varahf500_tx as tx
    rng = np.random.default_rng(1)
    rows, _ = keyed(R1, 1)
    with banks.using(BANK):
        sent = tx.l3_column_bins(np.packbits(frame_bits(rng, R1)).tobytes(), 2)
    data = np.setdiff1d(np.arange(R1.ncols), R1.references)
    assert (np.asarray(rows[0]['lit'])[data] == sent[data]).all()


@pytest.mark.parametrize('bw,record', [(500, 0), (2300, 1)])
def test_index_records_at_other_bandwidths(bw, record):
    geom = kc.index_geometry(bw, record)
    rows, truth = keyed(geom, 100, seed=bw + record)
    result = kc.recover_record(rows, geom)
    assert wrong(result, truth) == 0
    assert result['status'] == 'COMPLETE', (result.get('reason'), result.get('open'))


def test_index_geometry_is_the_plaintext_geometry():
    rate13 = {key: geom for key, geom in kp.GEOMETRIES.items() if geom.coded == 3 * geom.n + 12}
    assert {(500, 0), (500, 1), (500, 14)} <= set(rate13)
    for key, geom in rate13.items():
        assert kc.index_geometry(*key) == geom
    with pytest.raises(ValueError, match='rate-1/3'):
        kc.index_geometry(500, 2)


def test_a_differenced_search_places_a_record_on_turned_cells():
    slots, frames, truth = psk_record(100, np.random.default_rng(9))
    result = kc.assemble(slots, kc.find_checks(slots), R1.n)
    assert wrong(result, truth) == 0 and None not in result['chan'] and None not in result['turbo']
    read = kc.read_frames(slots, result)
    assert read['flips'] == truth['turned'].astype(int).tolist()
    known = np.zeros_like(frames)
    known[:3] = True
    assert kc.whitener_from_decoded(read['info'], frames, known) == truth['pn'].astype(int).tolist()


def test_check_solver_is_blind(monkeypatch):
    from .test_recover import refuse_builtin_tables
    rows, truth = keyed(R1, 100, seed=31)
    refuse_builtin_tables(monkeypatch)
    result = kc.recover_record(rows, R1)
    assert result['status'] == 'COMPLETE'
    assert wrong(result, truth) == 0
