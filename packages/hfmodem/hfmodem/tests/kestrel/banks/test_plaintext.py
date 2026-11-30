# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Frame-fit recovery on frames keyed with arbitrary tables."""

import json

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import plaintext as kp
from hfmodem.kestrel.banks.bank import other_to_tables
from hfmodem.kestrel.coding import turbo
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.rx import tablegen

from . import synthetic

CQ = kp.GEOMETRIES[(500, 14)]
BEACON = kp.GEOMETRIES[(500, 1)]


def arbitrary_tables(geom, rng):
    """Uniform random tables: no generator any battery tier could name."""
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)

    def base(column):    # the placement rule, which a bank keeps
        m = geom.span // geom.stride + 1 if geom.stride > 1 else geom.span
        return (column + 1) % 2 * (geom.stride > 1) + geom.stride * int(rng.integers(m))

    return dict(chan=rng.permutation(geom.coded), turbo=rng.permutation(geom.n),
                alloc={int(c): base(c) % geom.span for c in data},
                ref_bins={int(c): geom.first + int(rng.integers(geom.span)) for c in geom.references})


def frame(payload):
    body = bytes(payload)
    return body + crc16_genibus(body).to_bytes(2, 'big')


def key(geom, tables, frame_bytes, pn, *, flip=()):
    """One observer row for a frame keyed with the given tables."""
    u = np.zeros(geom.n, int)
    u[:8 * len(frame_bytes)] = np.unpackbits(np.frombuffer(frame_bytes, np.uint8))
    u ^= pn[:geom.n]
    coded = turbo.encode_r13(u, tables['turbo']) if geom.rate == 3 else \
        turbo.encode_punctured(u, tables['turbo'], geom.coded)
    emitted = coded[tables['chan']]
    for e in flip:
        emitted[e] ^= 1
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)
    lit = [0] * geom.ncols
    for c, b in tables['ref_bins'].items():
        lit[c] = b
    for k, c in enumerate(data):
        val = emitted[3 * k] * 4 + emitted[3 * k + 1] * 2 + emitted[3 * k + 2]
        lit[c] = geom.first + (tables['alloc'][int(c)] + geom.stride * int(kp.GRAY[val])) % geom.span
    return dict(kind='index', lit=lit, conf=[1.0] * geom.ncols, training=[1, 2])


@pytest.fixture(scope='module')
def pn():
    return np.random.default_rng(5).integers(0, 2, 512)


def cq_frames(rng, count, fixed=None):
    """CQ-sized frames: random content, or a fixed last byte as a protocol field."""
    return [frame(rng.integers(0, 256, 6 if fixed is None else 5).tolist() + ([] if fixed is None else [fixed]))
            for _ in range(count)]


def score(result, tables, geom):
    chan_true = np.asarray(tables['chan'])
    same = {e: set(cls['coded']) for cls in result.get('chan_equivalent', []) for e in cls['emitted']}
    wrong = sum(c is not None and c != chan_true[e] and chan_true[e] not in same.get(e, ())
                for e, c in enumerate(result['chan']))
    wrong += sum(t is not None and t != tables['turbo'][i] for i, t in enumerate(result['turbo']))
    data = result['other']['data_columns']
    wrong += sum(a is not None and a != geom.first + tables['alloc'][c]
                 for c, a in zip(data, result['other']['allocation']))
    wrong += sum(b != tables['ref_bins'][c]
                 for c, b in zip(result['other']['references'], result['other']['reference_bins']))
    return wrong


def test_cq_record_with_arbitrary_tables_is_recovered_exactly(pn):
    rng = np.random.default_rng(11)
    tables = arbitrary_tables(CQ, rng)
    rows = [key(CQ, tables, f, pn) for f in cq_frames(rng, 100)]
    result = kp.recover_record(rows, CQ, pn)
    assert score(result, tables, CQ) == 0
    assert result['status'] == 'COMPLETE', result.get('open')
    assert result['crc_clean'] == 100
    # bit 0 and its first parity, the first second parity and its twin, the
    # last termination pairs: identical in every codeword, filled as such
    assert len(result['chan_equivalent']) == 4


def test_noisy_frames_drop_out_and_nothing_is_wrong(pn):
    rng = np.random.default_rng(12)
    tables = arbitrary_tables(CQ, rng)
    rows = [key(CQ, tables, f, pn, flip=rng.choice(CQ.coded, 2, replace=False) if i % 10 == 0 else ())
            for i, f in enumerate(cq_frames(rng, 110))]
    result = kp.recover_record(rows, CQ, pn)
    assert score(result, tables, CQ) == 0
    assert result['status'] == 'COMPLETE', result.get('open')
    assert result['crc_clean'] < 110


def test_shared_fields_leave_the_record_open_and_never_wrong(pn):
    """A byte every frame shares makes stretches of slots that read alike;
    the walk cannot settle them from these frames alone."""
    rng = np.random.default_rng(13)
    tables = arbitrary_tables(CQ, rng)
    result = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 100, fixed=0x10)], CQ, pn)
    assert result['status'] != 'COMPLETE'
    assert 'chan' not in result or score(result, tables, CQ) == 0


def test_too_little_variety_leaves_the_record_unresolved(pn):
    rng = np.random.default_rng(14)
    tables = arbitrary_tables(CQ, rng)
    result = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 3) * 10], CQ, pn)
    assert result['status'] != 'COMPLETE'
    assert 'chan' not in result or score(result, tables, CQ) == 0


def test_measured_other_is_right_when_the_walk_fails(pn):
    rng = np.random.default_rng(15)
    tables = arbitrary_tables(CQ, rng)
    result = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 3) * 10], CQ, pn)
    other = result['other']
    assert other['reference_bins'] == [tables['ref_bins'][c] for c in CQ.references]
    measured = [(c, a) for c, a in zip(other['data_columns'], other['allocation']) if a is not None]
    assert measured and all(a == CQ.first + tables['alloc'][c] for c, a in measured)


@pytest.fixture
def blind(monkeypatch):
    from hfmodem.kestrel.rx import tablegen, cq, varahf500

    def refuse(*args, **kwargs):
        raise AssertionError('built-in table read')

    for name in ('interleaver', 'bw500_alloc', 'bw500_ref_cols', 'bw500_map2', 'whitener',
                 'permutation', 'scramble'):
        monkeypatch.setattr(tablegen, name, refuse)
    monkeypatch.setattr(cq, 'tables', refuse)
    monkeypatch.setattr(varahf500, '_l3_tables', refuse)


def test_solver_reads_no_builtin_table(pn, blind):
    rng = np.random.default_rng(16)
    tables = arbitrary_tables(CQ, rng)
    result = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 100)], CQ, pn)
    assert result['status'] == 'COMPLETE'


def test_complete_record_exports_valid_bank_tables(pn):
    rng = np.random.default_rng(17)
    tables = arbitrary_tables(CQ, rng)
    result = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 100)], CQ, pn)
    chan, perm, other = kp.record_tables(result)
    same = {e: set(cls['coded']) for cls in result['chan_equivalent'] for e in cls['emitted']}
    assert all(chan[e] == tables['chan'][e] or tables['chan'][e] in same.get(e, ()) for e in range(CQ.coded))
    assert (perm == tables['turbo']).all()
    decoded = other_to_tables(500, 14, other)
    assert all(decoded['allocation'][c] == CQ.first + a for c, a in tables['alloc'].items())
    assert list(decoded['reference_bins']) == [tables['ref_bins'][c] for c in CQ.references]


def test_heard_content_keeps_only_what_came_before(tmp_path):
    log = tmp_path / 'host.jsonl'
    log.write_text('\n'.join([
        '{"utc": "2026-10-01T00:00:00Z", "kind": "kiss", "raw": "20KFM05PKKQ4QWH     "}',
        '{"utc": "2026-10-01T00:01:00Z", "kind": "host", "raw": "CQFRAME N7FUL-9 500"}',
        '{"utc": "2026-11-02T00:00:00Z", "kind": "kiss", "raw": "21AEM13PBK5CG       "}',
        '{"utc": "2026-10-01T00:02:00Z", "kind": "kiss", "raw": "not a beacon text   "}']))
    texts, calls = kp.heard_content([log], before='2026-11-01')
    assert texts == ['20KFM05PKKQ4QWH'] and calls == [('N7FUL-9', 500)]
    bits = kp.beacon_content(texts)
    assert bits['bits'].shape == (1, 200) and not bits['known'][0, 160:168].any()


def test_beacon_template_matches_the_receivers_beacon():
    from hfmodem.kestrel.rx import beacon
    frame_bits = np.unpackbits(np.frombuffer(beacon.build_payload('21CEN25OVKC0TAF', 77), np.uint8))
    assert all(frame_bits[t] == v for t, v in kp.TEMPLATES[(500, 1)].items() if t < 176)


def beacon_frames(rng, texts, per, extra=()):
    """Beacons as stations send them: `per` frames of each text with a random caller byte
    and marker, then frames of texts the dictionary never heard."""
    from hfmodem.kestrel.rx import beacon
    out = []
    for text in list(texts) + list(extra):
        for _ in range(per):
            payload = beacon.build_payload(text, int(rng.integers(256)))
            out.append(frame(payload + bytes([int(rng.choice([0, 0x40, 0x80]))])))
    return out


HEARD = ['20KFM05PKKQ4QWH', '20KEM73BRWJ4K', '20OEN60VLN9XG', '20CEM90FNN4SDN', '21GEM95JRAF1E',
         '20KDM33UQKL7QR', '21OEM78EGN9PMI', '20OEM12TQK9AHO', '21CEN25OVKC0TAF', '20KFM08TEK4DND',
         '20AEM13PBK5CG', '20CEN34JQN9MEC', '21KEM79VAKE8PLM', '20OEN54FLKG9B', '20IEN63BCW9SSJ',
         '20GFN31RXW1HPC', '20OCM87SOK6HN', '21ADN51LLKG7SDB', '20CDM04LFNO6GN', '20OEM85SKK7DPD']


def test_beacon_texts_assigned_blind_then_record_recovered(pn):
    """Frames are matched to heard texts by slot patterns alone; the walk then
    reads only the caller byte, the marker and the CRC."""
    rng = np.random.default_rng(41)
    tables = arbitrary_tables(BEACON, rng)
    frames = beacon_frames(rng, HEARD[:14], 5, extra=['20OFN35GLVE2FDA', '20CEN51WNN9MUF'])
    rows = [key(BEACON, tables, f, pn) for f in frames]
    content = kp.beacon_content(HEARD)
    result = kp.recover_record(rows, BEACON, pn, template=kp.TEMPLATES[(500, 1)], content=content,
                               min_frames=6)
    assignment = result['assignment']
    assert set(assignment['texts']) <= set(HEARD[:14])            # never a text not sent
    assert assignment['frames'] >= 50
    assert score(result, tables, BEACON) == 0
    assert result['crc_clean'] >= 50


def test_an_assignment_that_is_not_unique_is_left_out():
    """Two clusters that the slots cannot tell apart from each other's texts
    get no text."""
    rng = np.random.default_rng(42)
    X = rng.integers(0, 2, (16, 320)).astype(bool)
    X[1] = X[0]                                   # two heard texts read identically
    sent = [0] + list(range(2, 14))
    labels = np.repeat(np.arange(len(sent)), 3)
    positions = rng.choice(320, 150, replace=False)
    Yk = X[sent][:, positions]
    sigma = kp.assign_texts(Yk, labels, X, core=8, width=400)
    assert sigma[0] is None
    assert [s for s in sigma[1:] if s is not None] == [a for a, s in zip(sent[1:], sigma[1:]) if s is not None]
    assert sum(s is not None for s in sigma[1:]) >= 10


def test_second_parity_is_predicted_only_where_the_order_is_settled():
    """Where surviving walks disagree on the turbo order, the best walk's
    second-parity pattern is a guess, and once placed one slot wrongly."""
    rng = np.random.default_rng(43)
    good = np.ones(30, bool)
    U = rng.integers(0, 2, (30, 8)).astype(bool)
    par2 = [kp._pack(rng.integers(0, 2, 30).astype(bool)) for _ in range(8)]
    T = [0, 1, None, 3, 4, None, 6, 7]
    C, K = kp.predicted_patterns(U, good, None, dict(par2=par2, T=T, s2=np.zeros(30, int)), 8, 36)
    assert [bool(K[3 * t + 2].any()) for t in range(8)] == [x is not None for x in T]
    assert not K[3 * 8 + 2].any() and not K[3 * 8 + 3].any()     # no second tail without the order


def test_reference_geometry_matches_the_receivers():
    from hfmodem.kestrel.rx import tablegen, cq
    assert (kp.GEOMETRIES[(500, 1)].references == tablegen.bw500_ref_cols(1)).all()
    assert (kp.GEOMETRIES[(500, 0)].references == tablegen.bw500_ref_cols(0)).all()
    assert (CQ.references == cq.REFERENCES).all()


@pytest.mark.parametrize('before', [None, ''])
def test_host_logs_without_a_cutoff_are_refused(tmp_path, before):
    log = tmp_path / 'host.jsonl'
    log.write_text('{"utc": "2026-10-01T00:00:00Z", "kind": "kiss", "raw": "20KFM05PKKQ4QWH     "}')
    with pytest.raises(ValueError, match='heard-before'):
        kp.heard_content([log], before=before)
    assert kp.heard_content([], before=None) == ([], [])


def test_recover_reads_each_record_with_the_whitener_in_effect(tmp_path):
    rng = np.random.default_rng(18)
    tables = arbitrary_tables(CQ, rng)
    bank = synthetic.bank()
    with banks.using(bank):
        pn = tablegen.whitener(512)
        rows = [dict(key(CQ, tables, f, pn), bw='cq') for f in cq_frames(rng, 100)]
        rows += [dict(kind='tone', bw=500, record=3), dict(kind='index', bw=500, record=1, lit=[])]
        path = tmp_path / 'obs.jsonl'
        path.write_text('\n'.join(json.dumps(r, default=int) for r in rows) + '\n')
        results = kp.recover([path], records=[(500, 14), (500, 0)])
    assert set(results) == {'500/r14', '500/r00'}
    assert results['500/r00'] == dict(bw=500, record=0, frames=0, status='UNRESOLVED', reason='too few frames')
    assert results['500/r14']['status'] == 'COMPLETE'
    assert score(results['500/r14'], tables, CQ) == 0


def test_cq_separation_names_the_bits_and_characters_that_tell_readings_apart():
    chan, order, other = synthetic.bank().cq
    pn = np.random.default_rng(6).integers(0, 2, 64)
    swapped = order.copy()
    swapped[[5, 40]] = swapped[[40, 5]]
    i, j = sorted(order[[5, 40]])
    report = kp.cq_separation((chan, order, other), (chan, swapped, other), pn)
    fields = sorted({kp._cq_field(i), kp._cq_field(j)})
    assert report == dict(forms=[dict(bits=[i, j], xor=int(1 ^ pn[i] ^ pn[j]), fields=fields)],
                          columns=[], characters=[f for f in fields if f.startswith('call')])
    # Swapping the slots of two systematic bits ties the same way.
    moved = chan.copy()
    a, b = np.flatnonzero(chan == 3 * 7)[0], np.flatnonzero(chan == 3 * 20)[0]
    moved[[a, b]] = moved[[b, a]]
    report = kp.cq_separation((chan, order, other), (moved, order, other), pn)
    assert [f['bits'] for f in report['forms']] == [[7, 20]]
    assert report['characters'] == ['call character 2', 'call character 4']
    # Exact: a frame keys differently under the two readings just when a form says so.
    rng = np.random.default_rng(7)
    for _ in range(64):
        u = rng.integers(0, 2, 64)
        keyed = [turbo.encode_r13(u ^ pn, order)[c] for c in (chan, moved)]
        says = any(np.bitwise_xor.reduce(u[f['bits']]) == f['xor'] for f in report['forms'])
        assert (not np.array_equal(*keyed)) == says
    assert kp.cq_separation((chan, order, other), (chan, order, other), pn)['forms'] == []


RECORD0 = kp.GEOMETRIES[(500, 0)]


def bank_tables(geom):
    """One record of the synthetic bank, in the form `key` keys with."""
    chan, order, other = synthetic.bank().record(geom.bw, geom.record)
    t = other_to_tables(geom.bw, geom.record, other)
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)
    return dict(chan=chan, turbo=order, alloc={int(c): int(t['allocation'][c]) - geom.first for c in data},
                ref_bins={int(c): int(b) for c, b in zip(geom.references, t['reference_bins'])})


def partial(tables, geom, rng, share, *, chan_open=(), turbo_open=()):
    """A prior result holding a random `share` of the true entries exact."""
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)
    chan = [int(c) if rng.random() < share and c not in chan_open else None for c in tables['chan']]
    order = [int(j) if rng.random() < share and j not in turbo_open else None for j in tables['turbo']]
    alloc = [geom.first + tables['alloc'][int(c)] if rng.random() < 0.8 else None for c in data]
    return dict(chan=chan, turbo=order, other=dict(allocation=alloc))


def session_rows(geom, tables, pn, rng, count, *, held=None, corrupt=False):
    """Level-n session frames: random content, every bit in `held` (frame bit
    -> value) the same in all of them."""
    rows = []
    for _ in range(count):
        bits = rng.integers(0, 2, geom.n // 8 * 8 - 16)
        for t, v in (held or {}).items():
            bits[t] = v
        body = frame(np.packbits(bits).tolist())
        if corrupt:
            body = body[:-1] + bytes([body[-1] ^ 1])
        rows.append(dict(key(geom, tables, body, pn), family='session'))
    return rows


def exact(result, table):
    return {i: v for i, v in enumerate(result.get(table) or []) if v is not None}


def test_session_frames_close_a_partial_prior(pn):
    rng = np.random.default_rng(51)
    tables = bank_tables(BEACON)
    prior = partial(tables, BEACON, rng, 0.5)
    rows = session_rows(BEACON, tables, pn, rng, 30)
    rows += [dict(key(BEACON, tables, f, pn), family='beacon') for f in beacon_frames(rng, HEARD[:4], 3)]
    result = kp.recover_record(rows, BEACON, pn, template=kp.TEMPLATES[(500, 1)], prior=prior)
    assert score(result, tables, BEACON) == 0 and result['conflicts'] == 0
    assert result['status'] == 'COMPLETE', result.get('open')
    assert result['families'] == dict(session=30, protocol=12, relabelled=0, beacon_content=0)
    assert result['session_clean'] == 30


def test_session_frames_alone_from_a_prior_never_go_wrong(pn):
    """Frame counts below what closes the record leave entries open; none is wrong."""
    tables = bank_tables(RECORD0)
    for count in (8, 12, 25):
        rng = np.random.default_rng(count)
        prior = partial(tables, RECORD0, rng, 0.5)
        result = kp.recover_record(session_rows(RECORD0, tables, pn, rng, count), RECORD0, pn, prior=prior)
        assert 'chan' not in result or score(result, tables, RECORD0) == 0
    assert result['status'] == 'COMPLETE'


def test_bits_held_constant_stay_open_as_one_class(pn):
    rng = np.random.default_rng(52)
    tables = bank_tables(RECORD0)
    # Frame bits 10 and 11 whitened alike, in every frame.
    held = {10: 1, 11: int(1 ^ pn[10] ^ pn[11])}
    at = [t for t, j in enumerate(tables['turbo']) if j in held]
    prior = partial(tables, RECORD0, rng, 0.7, chan_open={30, 31, 33, 34} | {3 * t + 2 for t in at},
                    turbo_open=set(held))
    result = kp.recover_record(session_rows(RECORD0, tables, pn, rng, 40, held=held), RECORD0, pn,
                               prior=prior)
    assert score(result, tables, RECORD0) == 0
    assert result['status'] == 'PARTIAL'
    # The rest are pairs no frame could ever tell apart, left open while the
    # turbo order is: twins of the true order.
    twins = kp.structural_twins(tables['turbo'], RECORD0.n)
    classes = {tuple(c['coded']) for c in result['chan_classes']} - {(30, 33)}
    assert (30, 33) in {tuple(c['coded']) for c in result['chan_classes']}
    assert all(any(set(c) <= g for g in twins) for c in classes)
    assert sorted((c['position'], c['info']) for c in result['turbo_classes']) == [(t, [10, 11]) for t in at]


def test_a_frame_failing_its_crc_never_fixes_an_entry(pn):
    rng = np.random.default_rng(53)
    tables = bank_tables(RECORD0)
    prior = partial(tables, RECORD0, rng, 0.5)
    bad = session_rows(RECORD0, tables, pn, rng, 40, corrupt=True)
    result = kp.recover_record(bad, RECORD0, pn, prior=prior)
    assert result['status'] == 'UNRESOLVED' and 'chan' not in result
    good = session_rows(RECORD0, tables, pn, rng, 30)
    result = kp.recover_record(good + bad[:3], RECORD0, pn, prior=prior)
    assert score(result, tables, RECORD0) == 0
    assert result['crc_clean'] == 30 and result['status'] == 'COMPLETE'


def test_a_session_label_on_beacon_content_is_not_trusted(pn):
    """A beacon whose header was missed is labelled session; its bits through
    the prior's exact slots show the beacon's fixed fields, and it is read as
    a beacon."""
    rng = np.random.default_rng(54)
    tables = bank_tables(BEACON)
    prior = partial(tables, BEACON, rng, 0.8)
    missed = [dict(key(BEACON, tables, f, pn), family='session') for f in beacon_frames(rng, HEARD[:5], 4)]
    rows = missed + session_rows(BEACON, tables, pn, rng, 30)
    result = kp.recover_record(rows, BEACON, pn, template=kp.TEMPLATES[(500, 1)], prior=prior)
    assert result['families'] == dict(session=30, protocol=20, relabelled=20, beacon_content=0)
    assert score(result, tables, BEACON) == 0
    # Without a prior nothing is relabelled up front; the read content counts them.
    result = kp.recover_record(rows, BEACON, pn, template=kp.TEMPLATES[(500, 1)])
    assert result['families']['relabelled'] == 0
    assert 'chan' not in result or result['families']['beacon_content'] == 20


def test_session_path_reads_no_builtin_table(pn, blind):
    rng = np.random.default_rng(55)
    tables = arbitrary_tables(RECORD0, rng)
    data = np.setdiff1d(np.arange(RECORD0.ncols), RECORD0.references)
    prior = dict(chan=[int(c) if rng.random() < .5 else None for c in tables['chan']],
                 turbo=[None] * RECORD0.n,
                 other=dict(allocation=[RECORD0.first + tables['alloc'][int(c)] for c in data]))
    result = kp.recover_record(session_rows(RECORD0, tables, pn, rng, 30), RECORD0, pn, prior=prior)
    assert result['status'] == 'COMPLETE' and score(result, tables, RECORD0) == 0


RECORD2 = kp.GEOMETRIES[(500, 2)]


def test_punctured_layout_is_the_turbo_codes():
    lay = RECORD2.layout
    assert (RECORD2.rate, lay.stride) == (2, 2)
    rng = np.random.default_rng(61)
    u, order = rng.integers(0, 2, RECORD2.n), rng.permutation(RECORD2.n)
    coded = turbo.encode_punctured(u, order, RECORD2.coded)
    assert (coded[lay.sys] == u).all()
    C, K = kp.predicted_patterns(u[None].astype(bool), np.ones(1, bool), None, dict(par2=[], T=[]),
                                 RECORD2.n, RECORD2.coded)
    sent = np.flatnonzero(K[:, 0])
    assert len(sent) == RECORD2.n + (lay.p1 >= 0).sum() + 6
    assert (kp._unpack(C[sent], 1)[:, 0] == coded[sent]).all()
    from hfmodem.kestrel.rx import tablegen
    assert (RECORD2.references == tablegen.bw500_ref_cols(2)).all()


def closed_but_the_pad(result, tables):
    """Every entry exact but those the frame's pad bit (the same in every
    frame) leaves open: the last bit's first parity and the first tail input,
    equal in every frame when the pad whitens to 0, and the bits keyed in the
    pad's own column, whose allocation a constant bit leaves ambiguous."""
    lay = RECORD2.layout
    chan = np.asarray(tables['chan'])
    pad = np.flatnonzero(chan == lay.sys[-1])[0] // 3
    allowed = {int(lay.p1[-1]), lay.tail} | {int(c) for c in chan[3 * pad:3 * pad + 3]}
    opened = {int(chan[e]) for e, c in enumerate(result['chan']) if c is None}
    return (result['open']['turbo'] == result['open']['allocation'] == 0 and opened <= allowed
            and len(opened) <= 2)


def test_punctured_record_closes_with_random_frames(pn):
    tables = bank_tables(RECORD2)
    rng = np.random.default_rng(62)
    result = kp.recover_record(session_rows(RECORD2, tables, pn, rng, 40), RECORD2, pn)
    assert score(result, tables, RECORD2) == 0
    assert closed_but_the_pad(result, tables), result.get('open')
    flipped = pn.copy()
    flipped[RECORD2.n - 1] ^= 1
    result = kp.recover_record(session_rows(RECORD2, tables, flipped, rng, 40), RECORD2, flipped)
    assert score(result, tables, RECORD2) == 0
    assert closed_but_the_pad(result, tables), result.get('open')


def test_punctured_record_with_too_few_frames_stays_open(pn):
    tables = bank_tables(RECORD2)
    rng = np.random.default_rng(63)
    result = kp.recover_record(session_rows(RECORD2, tables, pn, rng, 12), RECORD2, pn)
    assert result['status'] != 'COMPLETE'
    assert 'chan' not in result or score(result, tables, RECORD2) == 0


def test_punctured_path_reads_no_builtin_table(pn, blind):
    rng = np.random.default_rng(64)
    tables = arbitrary_tables(RECORD2, rng)
    result = kp.recover_record(session_rows(RECORD2, tables, pn, rng, 40), RECORD2, pn)
    assert closed_but_the_pad(result, tables) and score(result, tables, RECORD2) == 0


def heard_rows(geom, tables, frames, pn, snr_db, rng):
    """Observer rows as a receiver measures them at `snr_db` per symbol: tone
    energies over the record's span with complex Gaussian noise, the lit bin
    the strongest."""
    rows = []
    sigma = np.sqrt(0.5 * 10 ** (-snr_db / 10))
    for body in frames:
        row = key(geom, tables, body, pn)
        tone = np.zeros((geom.ncols, geom.span), complex)
        tone[np.arange(geom.ncols), np.asarray(row['lit']) - geom.first] = 1
        noise = sigma * (rng.standard_normal(tone.shape) + 1j * rng.standard_normal(tone.shape))
        energies = np.abs(tone + noise) ** 2
        rows.append(dict(row, family='session', lit=(geom.first + energies.argmax(1)).tolist(),
                         energies=energies.tolist(), energy_first=geom.first))
    return rows


def random_frames(geom, rng, count):
    return [frame(rng.integers(0, 256, geom.n // 8 - 2).tolist()) for _ in range(count)]


def soft_excess(geom, tables, frames, rows, pn):
    """Walking the true path, the most bits by which any other reading of a
    step ever scored above the true one (0 when the truth always led)."""
    slots = kp.index_slots(rows, geom, soft=True)
    data = np.setdiff1d(np.arange(geom.ncols), geom.references)
    where = {(int(k), int(a), int(b)): e for e, (k, a, b) in
             enumerate(zip(slots.column, slots.candidate, slots.bit))}

    def slot(coded):
        e = int(np.flatnonzero(np.asarray(tables['chan']) == coded)[0])
        return where[(e // 3, tables['alloc'][int(data[e // 3])], e % 3)]
    U = np.array([np.unpackbits(np.frombuffer(f, np.uint8))[:geom.n] for f in frames]) ^ pn[:geom.n]
    walk = kp._Walk(slots, geom.n, template=None, pn=pn, min_frames=6)
    states = np.zeros(len(frames), np.int8)
    live = np.ones(len(frames), bool)
    spent = np.zeros(len(slots.values), bool)
    worst = 0.0
    for t in range(geom.n):
        k = kp._pack(walk._kappa(states))
        cand = np.flatnonzero(~spent)
        V = slots.values
        mism = kp._pc((V[cand][:, None] ^ V[cand][None, :] ^ k) & kp._pack(live))
        i, j = np.nonzero((mism <= 0.3 * len(frames)) & ~walk.exclude[np.ix_(cand, cand)])
        i, j = cand[i], cand[j]
        score, lu, _ = walk.soft_scores(states, live, i, j)
        true_s, true_p = slot(3 * t), slot(3 * t + 1)
        truth = (i == true_s) & (j == true_p)
        reading = lu[truth][0] < 0
        other = [s for s, l in zip(score, lu) if ((l < 0) != reading).sum() >= kp.SOFT_APART]
        if other:
            worst = max(worst, max(other) - score[truth][0])
        for e in (true_s, true_p):
            spent[walk.emitted == walk.emitted[e]] = True
        states = kp.NS[states, U[:, t]].astype(np.int8)
    return worst


def test_soft_steps_read_at_least_the_frames_the_exact_walk_does(pn):
    """At 11 dB a stray symbol keeps most frames from the exact walk; read
    through their tone energies, they contribute."""
    rng = np.random.default_rng(71)
    tables = bank_tables(RECORD0)
    rows = heard_rows(RECORD0, tables, random_frames(RECORD0, rng, 60), pn, 11, rng)
    exact = kp.recover_record(rows, RECORD0, pn)
    soft = kp.recover_record(rows, RECORD0, pn, soft=True)
    assert score(exact, tables, RECORD0) == 0 and score(soft, tables, RECORD0) == 0
    assert soft['crc_clean'] >= exact['crc_clean'] + 20
    assert soft['status'] == 'COMPLETE'


def test_soft_steps_leave_exact_ties_open(pn):
    rng = np.random.default_rng(72)
    tables = bank_tables(RECORD0)
    held = {10: 1, 11: int(1 ^ pn[10] ^ pn[11])}
    at = [t for t, j in enumerate(tables['turbo']) if j in held]
    prior = partial(tables, RECORD0, rng, 0.7, chan_open={30, 31, 33, 34} | {3 * t + 2 for t in at},
                    turbo_open=set(held))
    frames = []
    for _ in range(40):
        bits = rng.integers(0, 2, RECORD0.n - 16)
        bits[10], bits[11] = held[10], held[11]
        frames.append(frame(np.packbits(bits).tolist()))
    rows = heard_rows(RECORD0, tables, frames, pn, 12, rng)
    result = kp.recover_record(rows, RECORD0, pn, prior=prior, soft=True)
    assert score(result, tables, RECORD0) == 0
    assert (30, 33) in {tuple(c['coded']) for c in result['chan_classes']}
    assert sorted((c['position'], c['info']) for c in result['turbo_classes']) == [(t, [10, 11]) for t in at]


def test_soft_margin_is_pinned_above_what_a_wrong_reading_ever_gains(pn):
    """Walking the true path on synthetic frames at 10-12 dB, no other reading
    ever led the true one by more than 22 bits (the calibration sweep:
    records 0 and 1, 40 and 60 frames, five seeds each; the readings that
    come close are the CRC's and the tail's, sums of bits already read). The
    margin keeps half as much again in hand; these sets re-derive the bound."""
    assert kp.SOFT_MARGIN == 32.0 and kp.SOFT_APART == 3
    worst = 0.0
    for seed, snr in ((1, 10), (3, 11)):
        rng = np.random.default_rng(10000 * seed + 4000 + snr)
        tables = bank_tables(RECORD0)
        frames = random_frames(RECORD0, rng, 40)
        worst = max(worst, soft_excess(RECORD0, tables, frames, heard_rows(RECORD0, tables, frames, pn, snr, rng), pn))
    assert 0 < worst < kp.SOFT_MARGIN


def test_soft_path_reads_no_builtin_table(pn, blind):
    rng = np.random.default_rng(73)
    tables = arbitrary_tables(RECORD0, rng)
    rows = heard_rows(RECORD0, tables, random_frames(RECORD0, rng, 50), pn, 12, rng)
    result = kp.recover_record(rows, RECORD0, pn, soft=True)
    assert result['status'] == 'COMPLETE' and score(result, tables, RECORD0) == 0


def test_soft_steps_never_do_worse_with_more_frames(pn):
    """Record 0 at 11 dB: the frames of each count include the last count's."""
    rng = np.random.default_rng(74)
    tables = bank_tables(RECORD0)
    frames = random_frames(RECORD0, rng, 100)
    rows = heard_rows(RECORD0, tables, frames, pn, 11, rng)
    opened = []
    for count in (40, 60, 80, 100):
        result = kp.recover_record(rows[:count], RECORD0, pn, soft=True)
        assert score(result, tables, RECORD0) == 0
        opened.append(sum(result['open'].values()) if 'open' in result else RECORD0.coded + RECORD0.n)
    assert opened == sorted(opened, reverse=True) and opened[-1] == 0, opened
