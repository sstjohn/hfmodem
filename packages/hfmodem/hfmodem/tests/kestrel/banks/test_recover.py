# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bank recovery on synthetic evidence: generator primitives, the control
offset, whitener syndromes, chain heads confirmed under candidate banks, phase
registration and written banks. Built-in tables are read here only as truth."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import fit, observe, plaintext as kp, recover as r
from hfmodem.kestrel.coding.crc import crc16_genibus
from hfmodem.kestrel.rx import tablegen
from hfmodem.kestrel.vara import vara_frames as vf

from .helpers import PHASE_ROWS, copy, index_tables, phase_values
from .strict import DATA, GENERATORS


#: Truth for tests only: the built-in BW500 chain head and cq record state.
BUILTIN_HEAD = tablegen.BW500[0][0]


def candidates(seed, count=160):
    rng = np.random.default_rng(881)
    return np.unique(np.append(rng.integers(0, r.SIZE, count, dtype=np.uint64), seed))


def test_kb_vectors_and_rounding():
    state = 0x50000
    values = []
    for _ in range(2):
        state = r.step(state)
        values.append(state / r.SIZE)
    assert values == pytest.approx([0.7055475, 0.533424], abs=5e-7)
    bits = 0xBF800000
    assert r.step((bits + (bits >> 24)) & r.MASK) / r.SIZE == pytest.approx(
        0.2240070, abs=5e-7
    )
    for n, want in {
        1: [0.3335753, 0.06816387, 0.5938293, 0.7660395, 0.1892894],
        32: [0.5799132, 0.5791502, 0.3108703, 0.8649164, 0.1426585],
        327680: [0.8827086, 0.733264, 0.661029, 0.3769404, 0.9190868],
    }.items():
        state = r.randomize_state(n)
        got = []
        for _ in want:
            state = r.step(state)
            got.append(state / r.SIZE)
        assert got == pytest.approx(want, abs=5e-7)
    assert tablegen.draw(5613669, 2104) == tablegen.draws(5613669, 2104) == 704
    assert tablegen.draw(np.uint32(5613669), 2104) == tablegen.draw(np.int64(5613669), 2104) == 704
    rng = np.random.default_rng(844)
    states = rng.integers(0, r.SIZE, 3000)
    for n in (1, 8, 129, 2104, 39235, r.SIZE - 1):
        assert np.array_equal(tablegen.draws(states, n), [tablegen.draw(int(s), n) for s in states])


def test_jump_randomize():
    rng = np.random.default_rng(932)
    for state in rng.integers(0, r.SIZE, 20):
        for k in (0, 1, 17, 98765, -321):
            assert r.jump(r.jump(int(state), k), -k) == state
        assert r.jump(int(state), r.SIZE) == state
    assert r.randomize_mask().sum() == 65536
    for n in (292, -300, 43, -42, 0, 100000, -100000):
        state = r.randomize_state(n)
        assert r.randomize_mask()[state]
        assert n in r.randomize_preimages(state)
        assert all(r.randomize_state(v) == state for v in r.randomize_preimages(state))


def test_full_scan_noisy():
    seed = int(np.random.default_rng(728).integers(r.SIZE))
    values = r.stream(seed, 30, 129)
    values[[0, 9]] = (values[[0, 9]] + 11) % 129
    result = r.scan(
        [(i + 1, 129, {int(v)}) for i, v in enumerate(values)], max_errors=2
    )
    assert [(v["state"], v["errors"]) for v in result] == [(seed, 2)]


def test_permutation_reverse():
    seed = int(np.random.default_rng(137).integers(r.SIZE))
    p1, mid = r.permutation(9, seed)
    p2, end = r.permutation(6, mid)
    assert sorted(p1) == list(range(9)) and sorted(p2) == list(range(6))
    solutions = r.seed_from_gap(end, 9, 6)
    assert seed in {s for s, _ in solutions}
    for candidate, draws in solutions:
        _, m = r.permutation(9, candidate)
        assert r.permutation(6, m)[1] == end == r.jump(candidate, draws)


def test_index_noisy_offset():
    rng = np.random.default_rng(32)
    seed = int(rng.integers(r.SIZE))
    refs = [(91 * k + 48) // 24 for k in range(24)]
    arrays = index_tables(seed, 54, 21, 92, law="paired", stride=2, references=refs)
    lit = arrays["base_bins"].copy()
    data = np.setdiff1d(np.arange(92), refs)
    symbols = rng.integers(0, 8, len(data))
    gray = symbols ^ (symbols >> 1)
    lit[data] = 54 + (lit[data] - 54 + 2 * gray) % 21
    for col in rng.choice(92, 9, replace=False):
        lit[col] = 54 + (lit[col] - 54 + 1) % 21
    frame = dict(
        bw="cq",
        record=None,
        first=54,
        span=21,
        bits=3,
        lit=[None, None] + lit.tolist(),
        col0=None,
        offsets=list(range(-2, 3)),
    )
    result = r.solve_index(
        frame, references=refs, start_mask=candidates(seed), max_errors=9
    )
    assert any(
        v["state"] == seed
        and v["law"] == "paired"
        and v["stride"] == 2
        and v["offset"] == -2
        for v in result
    )
    assert all(v["state"] == seed for v in result)


def test_forward_chain_and_gaps():
    seed = int(np.random.default_rng(888).integers(r.SIZE))
    chain = r.forward_chain(500, seed, 4)
    assert chain['head'] == seed and [row['record'] for row in chain['records']] == [0, 1, 2, 3]
    state = seed
    for row, (n1, n2) in zip(chain['records'], r.LENGTHS[500]):
        assert row['seed'] == state
        assert r.permutation(n2, r.permutation(n1, state)[1])[1] == row['gap_state']
        state = row['end_state']
        assert r.gap(500, row['record'], row['gap_state'])[1] == state
    for bw, rec in ((500, 3), (500, 6), (500, 11), (2300, 4), (2750, 9)):
        arrays, end, draws = r.gap(bw, rec, seed)
        assert r.jump(seed, draws) == end
        if "tone_pilots" in arrays:
            assert np.all(np.diff(arrays["tone_pilots"], axis=1) > 0)
    assert r.gap(500, 6, seed)[0]["gap_cells"].shape == (11, 4)


def test_seed_reverse_widens():
    seed = int(np.random.default_rng(444).integers(r.SIZE))
    _, mid = r.permutation(7, seed)
    _, end = r.permutation(5, mid)
    assert seed in {s for s, _ in r.seed_from_gap(end, 7, 5)}
    assert r.seed_from_gap(end, 7, 5, window=1) == []


def test_relative_reference_columns_unknown_offset():
    rng = np.random.default_rng(944)
    seed = int(rng.integers(r.SIZE))
    refs = [(91 * k + 48) // 24 for k in range(24)]
    tables = index_tables(seed, 54, 21, 92, law="paired", stride=2, references=refs)
    lit = tables["base_bins"].copy()
    data = np.setdiff1d(np.arange(92), refs)
    lit[data] = 54 + (lit[data] - 54 + 2 * rng.integers(0, 8, len(data))) % 21
    frame = dict(
        bw="cq",
        record=None,
        first=54,
        span=21,
        bits=3,
        lit=[None, None] + lit.tolist(),
        col0=None,
        offsets=list(range(-2, 3)),
    )
    results = r.solve_index(
        frame,
        references=[c + 2 for c in refs],
        references_relative=True,
        max_errors=0,
        start_mask=candidates(seed),
    )
    assert len(results) == 1
    assert results[0]["state"] == seed and results[0]["offset"] == -2
    assert results[0]["references"] == refs


def test_randomize_fractional_preimages_cover_reachable_states():
    rng = np.random.default_rng(937)
    for folded in rng.integers(0, 65536, 60):
        state = (int(folded) << 8) | (r.randomize_state(0) & 255)
        preimages = r.randomize_preimages(state)
        assert any(0 < n <= 100000 for n in preimages)
        assert any(-100000 <= n < 0 for n in preimages)
        assert all(
            abs(n) <= 100000 and r.randomize_state(n) == state for n in preimages
        )
    assert r.randomize_preimages((r.randomize_state(0) + 1) & r.MASK) == []


def test_scan_compact_survivors_and_empty():
    result = r.scan([(1, 8, set(range(8)))], start_mask=np.arange(100000))
    assert isinstance(result, r.ScanResults)
    assert len(result) == 100000
    assert result[-1]["state"] == 99999
    assert result[:2] == [
        dict(state=i, errors=0, offset=0, constants={}) for i in range(2)
    ]
    assert sum(chunk[0].nbytes + chunk[1].nbytes for chunk in result.chunks) < 1000000
    assert not r.scan([(1, 8, set())], start_mask=np.arange(20))


def test_plain_reference_stride_uses_geometry():
    seed = r.randomize_state(193)
    refs = [(227 * k + 100) // 24 for k in range(24)]
    arrays = index_tables(seed, 27, 11, 228, law="plain", stride=1, references=refs)
    lit = arrays["base_bins"].copy()
    data = np.setdiff1d(np.arange(228), refs)
    lit[data] = (
        27 + (lit[data] - 27 + np.random.default_rng(65).integers(0, 8, len(data))) % 11
    )
    frame = dict(bw=500, record=1, first=27, span=11, col0=0, lit=lit.tolist())
    found = r.solve_index(frame, references=refs, start_mask=candidates(seed))
    assert len(found) == 1 and found[0]["stride"] == 1 and found[0]["state"] == seed


def test_decode_selection_requires_two_witnesses_and_no_other_consistent_candidate():
    def trial(seed, clean, remotes):
        return dict(seed=seed, evidence=dict(crc_clean=clean, distinct_remotes=remotes))
    winner = trial(1, 2, 2)
    assert r._unique_decode_winner([winner, trial(2, 0, 0)]) is winner
    assert r._unique_decode_winner([trial(1, 9, 1), trial(2, 0, 0)]) is None
    # One chance CRC pass from one witness is not a consistent competitor.
    assert r._unique_decode_winner([winner, trial(2, 1, 1)]) is winner
    assert r._unique_decode_winner([winner, trial(2, 2, 2)]) is None


@pytest.mark.parametrize('differ, misheard, chosen', [(20, 0, True), (20, 2, True), (20, 3, False), (12, 0, False)])
def test_heard_symbols_choose_between_heads_that_both_decode(differ, misheard, chosen):
    """Two heads decode both frames; the one whose re-encoded on-air words the
    heard hard decisions match is chosen only with enough differing positions."""
    rng = np.random.default_rng(differ + misheard)
    def trial(seed, words, heard):
        rows = []
        for i, (word, h) in enumerate(zip(words, heard)):
            row = dict(source=dict(remote='AB'[i]), crc_clean=1)
            r._onair_evidence(row, word, h)
            rows.append(row)
        return dict(seed=seed, evidence=r._trial_summary(rows))
    true = [rng.integers(0, 2, 300) for _ in range(2)]
    other = [w.copy() for w in true]
    other[0][:differ // 2] ^= 1
    other[1][:differ - differ // 2] ^= 1
    heard = [w.copy() for w in true]
    heard[0][:misheard] ^= 1
    a, b = trial(1, true, heard), trial(2, other, heard)
    assert r._unique_decode_winner([b, a]) is (a if chosen else None)


def test_confirmation_blocks_a_record_the_candidate_lacks(monkeypatch):
    def decode(frame, modules):
        assert banks.current() is bank
        return [b'clean'], None
    monkeypatch.setattr(r, '_decode_observation', decode)
    bank = r.candidate_bank(r._index_records(500, r.randomize_state(62)))
    frames = [dict(kind='index', bw=bw, record=rec, source=dict(remote='A'))
              for bw, rec in ((500, 1), (500, 3), (2300, 0), ('cq', None))]
    result = r.confirmation_trial(bank, frames, modules={})
    assert result['frames_tried'] == 1 and result['frames_blocked'] == 3 and result['crc_clean'] == 1
    assert result['missing_tables'] == ['2300/r00', '500/r03', 'cq']
    assert [row['blocked'] for row in result['rows']] == [False, True, True, True]


@pytest.mark.parametrize('bw,rec,law', [(500, 1, 'plain'), ('cq', 0, 'paired'), (2300, 3, 'plain')])
def test_vectorized_index_verification_matches_chunked_scan(monkeypatch, bw, rec, law):
    seed = r.randomize_state(37)
    first, span, ncols, stride, bits = r.INDEX[bw][rec]
    refs = [(ncols * k + ncols // 2) // 24 for k in range(24)]
    rng = np.random.default_rng(533)
    arrays = index_tables(seed, first, span, ncols, law=law, stride=stride, references=refs)
    lit = arrays['base_bins'].copy()
    data = np.setdiff1d(np.arange(ncols), refs)
    lit[data] = first + (lit[data] - first + stride * rng.integers(0, 1 << bits, len(data))) % span
    frame = dict(bw=bw, record=rec, first=first, span=span, bits=bits, col0=2, offsets=[-1, 0, 1], lit=[None, None] + lit.tolist())
    seeds = candidates(seed, 20)
    fast = r.solve_index(frame, references=refs, start_mask=seeds, max_errors=1)
    original = r.scan
    def restricted(*args, **kwargs):
        kwargs['start_mask'] = seeds
        return original(*args, **kwargs)
    monkeypatch.setattr(r, 'scan', restricted)
    slow = r.solve_index(frame, references=refs, max_errors=1)
    import json
    assert sorted(map(json.dumps, fast)) == sorted(map(json.dumps, slow))


def test_whitener_crc_syndromes_recover_state_across_frame_lengths():
    seed = r.randomize_state(62)
    rng = np.random.default_rng(541)
    constraints = []
    for nbytes in (12, 25, 37):
        payload = rng.bytes(nbytes - 2)
        frame = payload + crc16_genibus(payload).to_bytes(2, 'big')
        pn = np.packbits(tablegen.whitener(nbytes * 8, seed))
        word = bytes(a ^ int(b) for a, b in zip(frame, pn))
        syndrome = crc16_genibus(word[:-2]) ^ int.from_bytes(word[-2:], 'big')
        assert r._whitener_syndrome([seed], nbytes)[0] == syndrome
        constraints.append((nbytes, syndrome))
    assert r.scan_whitener_syndromes(constraints, start_mask=candidates(seed, 500)) == [seed]


def test_wideband_index_without_a_record_is_an_error_row_not_a_crash(monkeypatch):
    frame = dict(kind='index', bw=2300, record=None, source=dict(start=0, stop=48000, rate=48000))
    monkeypatch.setattr(r, '_audio_window', lambda f: (np.zeros(96000), 0))
    with pytest.raises(ValueError, match='no determined record'):
        r._decode_observation(frame, {})


def test_beacon_index_anchor_uses_body_end_not_header_start(monkeypatch):
    observed = {}
    def decode(audio, start, stop, level):
        observed.update(start=start, stop=stop, level=level)
        return []
    stop = 32 * 2048 + (228 + 4) * 1024
    frame = dict(kind='index', bw=500, record=1, fft=1024, col0=4,
                 source=dict(start=0, stop=stop, rate=48000))
    monkeypatch.setattr(r, '_audio_window', lambda f: (np.zeros(stop + 48000), 24000))
    assert r._decode_observation(frame, {'varahf500': SimpleNamespace(decode_burst_frames=decode)}) == ([], None)
    assert observed == dict(start=24000 + 32 * 2048 - 1024, stop=24000 + stop, level=2)


def test_index_unknown_record_is_classified_by_clean_decoder(monkeypatch):
    frame = dict(kind='index', bw=500, record=None, fft=1024, col0=0, lit=[0] * 226,
                 source=dict(start=0, stop=226 * 1024, rate=48000))
    monkeypatch.setattr(r, '_audio_window', lambda f: (np.zeros(226 * 1024), 0))
    rx = SimpleNamespace(decode_burst_frames=lambda *a, **k: [SimpleNamespace(level=3, crc_ok=True, frame_bytes=b'example')])
    assert r._decode_observation(frame, {'varahf500': rx}) == ([b'example'], None)
    assert frame['decoded_record'] == 2


@pytest.mark.parametrize('seed', [r.randomize_state(62), 12345])
def test_fast_stream_whitener_searches_the_whole_range(seed, monkeypatch):
    assert seed != banks.BUILTIN.whitener_state
    nbytes = {0: 12, 1: 25, 2: 37}
    monkeypatch.setattr(r, 'frame_syndrome', lambda frame, modules: (
        frame['record'], int(r._whitener_syndrome([seed], nbytes[frame['record']])[0]), nbytes[frame['record']]))
    frames = [dict(kind='index', bw=500, record=rec, source=dict(path='over', start=i + 2 * rec, stop=i + 2 * rec + 1))
              for rec in (1, 2) for i in range(2)]
    result = r.fast_stream(frames, modules={})
    assert (result['status'], result['seed'], result['candidates']) == ('pinned', seed, [seed])
    assert result['randomize_reachable'] == bool(r.R[seed])
    assert result['records']['1'] == dict(frames=2, agreeing=2, syndrome=int(r._whitener_syndrome([seed], 25)[0]),
                                          accepted=True, nbytes=25)
    # One record's 16-bit syndrome leaves about 256 states of 2**24: all of
    # them stay candidates, in ascending order, and none is chosen.
    single = r.fast_stream(frames[:2], modules={})
    assert (single['status'], single['seed']) == ('ambiguous', None)
    assert seed in single['candidates'] and single['candidates'] == sorted(single['candidates'])
    assert len(single['candidates']) > 100 and 'randomize_reachable' not in single
    assert r.fast_stream([frames[0], frames[0]], modules={})['status'] == 'unresolved'


def test_fast_handshake_tones(monkeypatch):
    kind = vf.connect_response('2300')
    n = len(kind.preamble) + kind.n_payload
    def demod(clip, count, *, band):
        assert count == n and band == ('2300', 2)
        np.testing.assert_array_equal(clip, np.arange(100, 100 + len(clip)))
        return [50] * len(kind.preamble) + [62, -1] + [72] * (kind.n_payload - 2)
    monkeypatch.setattr(r, 'scanner', SimpleNamespace(FS=48000, read=lambda path: (np.arange(10000), 24000),
                                                      to48k=lambda audio, rate: audio))
    monkeypatch.setattr(r, 'mk', SimpleNamespace(NFFT=960, HOP=10, STRIDE=5,
                                                 band_for=lambda bw, shift: (bw, shift), demod_tones=demod))
    tones = r.handshake_tones(dict(recording='over', t=100 / 48000, bw=2300, kind='connect-response', offset_hz=100))
    assert tones == [60, -1] + [70] * (kind.n_payload - 2)


ACCEPTED = dict(status='ACCEPTED', D=1901, witnesses=dict(calls=['N0DX', 'W1AW'], stations=['K0SI', 'W1AW'],
                                                          identity='observed'))


def _fast_inputs(monkeypatch, observations, stream, chain, control=ACCEPTED):
    calls = []
    monkeypatch.setattr(r, 'scanner', SimpleNamespace(call_variants=lambda calls: sorted(set(filter(None, calls)))))
    monkeypatch.setattr(r, 'observation_frames', lambda paths, **kwargs: observations)
    monkeypatch.setattr(r, 'recover_control', lambda *args: calls.append(args) or control)
    monkeypatch.setattr(r, 'fast_chain', lambda frames, unresolved, full_scan: (chain, stream))
    return calls


@pytest.mark.parametrize('pinned', [True, False])
@pytest.mark.parametrize('bw', [500, ''])
def test_fast_bank_output(tmp_path, monkeypatch, pinned, bw):
    scan = tmp_path / 'scan.jsonl'
    scan.write_text(json.dumps(dict(family='handshake', kind='connect-response', call='W9SSJ',
                                   recording='over', t=1, bw=bw)))
    stream = dict(status='pinned' if pinned else 'unresolved', seed=123456,
                  records={'1': dict(agreeing=2, accepted=True)})
    head = r.randomize_state(62)
    chain = dict(status='pinned', bandwidths={'500': dict(status='assumed', head=head),
                                              '2300': dict(status='assumed', head=None)},
                 cq=dict(status='unresolved'))
    calls = _fast_inputs(monkeypatch, [dict(kind='index', bw=500, record=1)], stream, chain)
    monkeypatch.setattr(r, 'confirmation_trial', lambda *args, **kwargs: dict(crc_clean=1))
    monkeypatch.setattr(r, 'handshake_tones', lambda row: [20] * 15)
    out = tmp_path / 'bank'
    result = r.fast(['obs.jsonl'], [scan], out=out)
    assert result['written'] == pinned
    (observations, frames, names), = calls
    assert names == ['W9SSJ']
    assert frames[0]['family'] == 'CONNECT_RESPONSE'
    assert [f['bw'] for f in frames] == ([500] if bw else ['500', '2300', '2750'])
    assert len(r._source_frames([f['source'] for f in frames])) == 1
    evidence = json.loads(Path(str(out) + '.evidence.json').read_text())
    assert evidence['stream'] == stream and evidence['chain'] == chain
    if pinned:
        bank = banks.load(out)
        assert (bank.revision, bank.whitener_state, bank.control_offset) == ('recovered', 123456, 1901)
        assert bank.generator is None
        assert bank.coverage['500'] == '1' and bank.coverage['cq'] == 0
        r1 = r._generated_records(500, head)[1]
        assert all(np.array_equal(a, b) for a, b in zip(bank.record(500, 1), r1))
        assert bank.records[500][0] is None and bank.records[2300][0] is None
        assert not bank.ofdm_res.any() and not bank.psk_res.any()
        assert bank.provenance['500/r01'] == 'measured' and bank.provenance['whitener'] == 'measured'
        assert bank.provenance['control'] == dict(source='measured', witnesses=('N0DX', 'W1AW'),
                                                              identity='observed')
    else:
        assert not out.exists()


def _walked(monkeypatch, results):
    """The frame-fit walk's results as they would come back, through JSON."""
    known = json.loads(json.dumps(results, default=r.json_value))
    monkeypatch.setattr(r.plaintext, 'recover', lambda paths, pn, contents: known)


def test_fast_refuses_an_unusable_output_before_any_work(tmp_path, monkeypatch):
    out = tmp_path / 'bank'
    out.mkdir()
    (out / 'old').write_text('')
    monkeypatch.setattr(r, 'observation_frames', lambda *args, **kwargs: pytest.fail('observations read'))
    with pytest.raises(ValueError, match='must be empty'):
        r.fast(['obs.jsonl'], [], out=out)


def test_fast_keeps_its_evidence_when_the_bank_write_fails(tmp_path, monkeypatch):
    stream = dict(status='pinned', seed=123456, records={})
    chain = dict(status='pinned', bandwidths={'500': dict(status='assumed', head=r.randomize_state(62))},
                 cq=dict(status='unresolved'))
    _fast_inputs(monkeypatch, [dict(kind='index', bw=500, record=1)], stream, chain)
    monkeypatch.setattr(r, 'confirmation_trial', lambda *args, **kwargs: dict(crc_clean=1))

    def full(*args, **kwargs):
        raise OSError('disk full')
    monkeypatch.setattr(banks, 'write', full)
    out = tmp_path / 'bank'
    stale = Path(str(out) + '.candidates.json')
    stale.write_text('[]')
    with pytest.raises(ValueError, match='bank write failed: disk full'):
        r.fast(['obs.jsonl'], [], out=out)
    evidence = json.loads(Path(str(out) + '.evidence.json').read_text())
    assert not evidence['written'] and evidence['reason'] == 'bank write failed: disk full'
    assert evidence['coverage']['500'] == '1'
    assert not stale.exists() and not out.exists()


def test_fast_frame_fit_record_enters_the_bank(tmp_path, monkeypatch):
    """A record the frame-fit walk completed goes into the bank; one it left open does not."""
    from .test_plaintext import CQ, arbitrary_tables, cq_frames, key

    rng = np.random.default_rng(31)
    pn = rng.integers(0, 2, 256)
    tables = arbitrary_tables(CQ, rng)
    cq = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 60)], CQ, pn)
    assert cq['status'] == 'COMPLETE'
    _walked(monkeypatch, {'500/r14': cq, '500/r00': dict(status='PARTIAL')})
    chain = dict(status='unresolved', bandwidths={}, cq=dict(status='unresolved'))
    _fast_inputs(monkeypatch, [dict(kind='index', bw=500, record=1)],
                 dict(status='pinned', seed=4242, records={}), chain)
    out = tmp_path / 'bank'
    assert r.fast(['obs.jsonl'], [], out=out, heard=([], []), record_fit=dict(state_range=(0, 64)))['written']
    bank = banks.load(out)
    for a, b in zip(bank.cq, kp.record_tables(cq)):
        np.testing.assert_array_equal(a, b)
    assert bank.provenance['cq'] == 'measured' and bank.coverage['cq'] == 1
    assert bank.records[500][0] is None and '500/r00' not in bank.provenance
    result = json.loads(Path(str(out) + '.evidence.json').read_text())
    assert result['confirmation']['500/r14'] == dict(method='frame-fit', crc_clean=cq['crc_clean'])
    # Tables drawn by no generator: the battery reports none, with no survivor.
    assert result['generators']['500/r14']['verdict'] == 'NOT DERIVABLE'
    assert result['generators']['500/r14']['survivors'] == [] and '500/r00' not in result['generators']


def test_fast_writes_a_partial_record_its_generator_draws(tmp_path, monkeypatch):
    """Exact entries of a partial record fit a generator that regenerates every
    one of them, so the record enters the bank, marked generated."""
    from .test_plaintext import CQ, arbitrary_tables, cq_frames, key

    rng = np.random.default_rng(31)
    pn = rng.integers(0, 2, 256)
    tables = arbitrary_tables(CQ, rng)
    cq = kp.recover_record([key(CQ, tables, f, pn) for f in cq_frames(rng, 60)], CQ, pn)
    assert cq['status'] == 'COMPLETE'
    head = r.randomize_state(62)
    record = r._generated_records(500, head)[1]
    seed = r.forward_chain(500, head)['records'][1]['seed']
    tables = banks.bank.other_to_tables(500, 1, record[2])
    data = [c for c in range(len(tables['allocation'])) if c not in set(tables['references'].tolist())]
    hide = lambda a: [None if i % 3 == 0 else int(v) for i, v in enumerate(a)]
    partial = dict(status='PARTIAL', chan=hide(record[0]), turbo=hide(record[1]),
                   other=dict(data_columns=data, allocation=hide(tables['allocation'][data]),
                              reference_bins=tables['reference_bins'].tolist()))
    _walked(monkeypatch, {'500/r14': cq, '500/r01': partial})
    _fast_inputs(monkeypatch, [dict(kind='index', bw=500, record=1)], dict(status='pinned', seed=4242, records={}),
                 dict(status='unresolved', bandwidths={}, cq=dict(status='unresolved')))
    out = tmp_path / 'bank'
    options = dict(state_range=(seed - 16, seed + 17), catalogues={1: [fit.Hypothesis()], 2: [], 3: []})
    assert r.fast(['obs.jsonl'], [], out=out, heard=([], []), record_fit=options)['written']
    bank = banks.load(out)
    for a, b in zip(bank.record(500, 1), record):
        np.testing.assert_array_equal(a, b)
    assert bank.provenance['500/r01'] == 'generated'
    result = json.loads(Path(str(out) + '.evidence.json').read_text())
    found = result['generators']['500/r01']
    assert found['verdict'] == 'DERIVABLE' and found['predicted'] and found['survivors'][0]['state'] == seed
    assert result['confirmation']['500/r01'] == dict(method='generator', generated=found['generated'])


def test_index_crc_needs_only_the_whitener():
    from hfmodem.kestrel.rx import varahf500 as rx

    payload = bytes(range(10))
    word = payload + crc16_genibus(payload).to_bytes(2, 'big')
    seed = r.randomize_state(71)
    bits = np.unpackbits(np.frombuffer(word, dtype=np.uint8)) ^ tablegen.whitener(96, seed)
    with banks.using(r.candidate_bank(whitener=seed)):
        assert rx._dewhiten(bits) == word
        assert rx._l3_crc_ok(bits, 1)
        bits[0] ^= 1
        assert not rx._l3_crc_ok(bits, 1)
        with pytest.raises(ValueError, match='absent'):
            tablegen.interleaver('bw500', 1, 0)


@pytest.mark.parametrize('level', (1, 2, 3))
def test_index_only_bank_renders_and_crc_checks_bw500(level):
    from .bank_link import receive, render
    from .synthetic import bank as synthetic_bank

    source = synthetic_bank()
    bank = r.candidate_bank({(500, level - 1): source.record(500, level - 1)},
                            whitener=source.whitener_state)
    with banks.using(bank):
        frame, audio = render(500, level)
        assert receive(audio, 500, level) == (frame,)
        with pytest.raises(ValueError, match='absent'):
            tablegen.interleaver('bw500', 1, 3)


def test_candidate_bank_isolates_warm_bit_labels():
    from hfmodem.kestrel.rx import varahf2300 as rx

    labels, lit = rx._bit_labels(0)
    with banks.using(r.candidate_bank(r._index_records(2300, r.randomize_state(81)))):
        moved_labels, moved_lit = rx._bit_labels(0)
    assert not np.array_equal(labels, moved_labels)
    assert not np.array_equal(lit, moved_lit)
    np.testing.assert_array_equal(rx._bit_labels(0)[0], labels)
    np.testing.assert_array_equal(rx._bit_labels(0)[1], lit)


def _fast_index_observations(bw, head, remotes=('A', 'B')):
    chain = r.forward_chain(bw, head, len(r.INDEX[bw]))
    rng = np.random.default_rng(1111)
    frames = []
    for row in chain['records'][:3]:
        rec = row['record']
        first, span, ncols, stride, bits = r.INDEX[bw][rec]
        a, b, d = ((41, 33, 8) if rec == 0 else (75, 67, 8) if bw == 500 and rec == 2 else (104, 93, 11))
        refs = (a * np.arange(24) + b) // d
        ref_stride = stride if bw == 500 else (4 if rec == 2 else 2)
        arrays = index_tables(row['gap_state'], first, span, ncols,
                                law='plain' if bw == 500 and rec > 0 else 'paired', stride=ref_stride, references=refs)
        for i, remote in enumerate(remotes):
            lit = first + (arrays['allocation'] - first + stride * rng.integers(0, 1 << bits, ncols)) % span
            lit[refs] = arrays['base_bins'][refs]
            frames.append(dict(kind='index', bw=bw, record=rec, first=first, span=span,
                               references=refs.tolist(), lit=lit.tolist(), conf=[1] * ncols,
                               source=dict(path=f'{bw}-{remote}', start=rec * 10 + i, stop=rec * 10 + i + 1, remote=remote)))
    return frames


def _fast_known_decode(monkeypatch, heads, seed):
    """Stand-ins for the audio decodes: a syndrome and head trials that pass
    only under the candidate bank drawn from ``heads``."""
    expected = {bw: r._index_records(bw, head) for bw, head in heads.items()}
    def syndrome(frame, modules):
        rec = frame['record']
        if not np.array_equal(tablegen.interleaver('bw500', 1, rec), expected[500][500, rec][0]):
            return None
        np.testing.assert_array_equal(banks.current().records[500][rec][2], expected[500][500, rec][2])
        nbytes = (12, 25, 37)[rec]
        return rec, int(r._whitener_syndrome([seed], nbytes)[0]), nbytes
    def trials(bank, candidates, frames, modules):
        np.testing.assert_array_equal(bank.records[500][0][2], expected[500][500, 0][2])
        assert bank.whitener_state == seed
        return [dict(seed=head, evidence=r._trial_summary([
            dict(source=f['source'], crc_clean=int(head == heads[500])) for f in frames])) for head in candidates]
    monkeypatch.setattr(r, 'frame_syndrome', syndrome)
    monkeypatch.setattr(r, '_bw500_head_trials', trials)
    return r._receiver_modules()


def _fast_rendered_observations(monkeypatch, bw, head, seed, records=(0,), remotes=('A', 'B')):
    """Index overs rendered under the candidate bank ``head`` and ``seed`` draw,
    with the observer's lit bins and an audio window per frame."""
    from hfmodem.kestrel.rx import varahf500
    from hfmodem.kestrel.tx import varahf2300_tx, varahf500_tx

    bank = r.candidate_bank(r._index_records(bw, head), whitener=seed)
    frames, audio = [], {}
    rng = np.random.default_rng(1111)
    with banks.using(bank):
        for frame in _fast_index_observations(bw, head, remotes):
            rec = frame['record']
            if rec not in records:
                continue
            if bw == 500:
                level = rec + 1
                payload = rng.bytes(varahf500.INDEX_RECORDS[level].payload)
                word = varahf500_tx.build_l3_frame(payload, 0x82, level)
                over = varahf500_tx.synth_l3_burst(word, level=level)
                dw = varahf500.INDEX_RECORDS[level].dw
            else:
                level = rec + (100 if bw == 2750 else 0)
                word = varahf2300_tx.build_frame(rng.bytes(varahf2300_tx.payload_bytes(level)), level)
                over = varahf2300_tx.synth_frame(word, level, over=None)
                dw = varahf2300_tx.RECORDS[level].dw50
            ncols = r.INDEX[bw][rec][2]
            frame['lit'] = np.abs(np.fft.rfft(over[-ncols * dw:].reshape(ncols, dw))).argmax(axis=1).tolist()
            path = f'{bw}-{head}-{rec}-{len(frames)}'
            frame['source'].update(path=path, start=4096, stop=4096 + len(over), rate=48000)
            audio[path] = (np.r_[np.zeros(4096), over, np.zeros(4096)], 4096)
            frames.append(frame)
    previous = r._audio_window
    monkeypatch.setattr(r, '_audio_window', lambda f: audio[f['source']['path']] if f['source']['path'] in audio else previous(f))
    return frames


def _pinned_500(monkeypatch, head):
    """BW500's head as if pinned, so a wide test exercises only its own bandwidth."""
    original = r._fast_recover_head
    def recover_head(bw, frames, stream, modules, full_scan=False):
        if bw == 500:
            return dict(status='pinned', head=head, scan=None, class_margin=None, trials=[]), stream
        return original(bw, frames, stream, modules, full_scan)
    monkeypatch.setattr(r, '_fast_recover_head', recover_head)


def test_fast_2750_head_trials_real_decoder(monkeypatch):
    head, seed = r.randomize_state(81), r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 2750, head, seed)
    gap = r.forward_chain(2750, head, len(r.INDEX[2750]))['records'][0]['gap_state']
    heads = [s for s, _ in r.seed_from_gap(gap, *r.LENGTHS[2750][0]) if r.R[s]]
    assert len(heads) > 1
    trials = r._fast_head_trials(2750, heads, frames, seed, r._receiver_modules())
    assert all(t['evidence']['frames_blocked'] == 0 for t in trials)
    assert r._unique_decode_winner(trials)['seed'] == head


@pytest.mark.slow
@pytest.mark.parametrize('remotes', [('A', 'B'), ('A', 'A'), ()])
def test_fast_class_needs_record_zero(tmp_path, monkeypatch, remotes):
    head, seed = 2557062, r.randomize_state(62)
    frames = _fast_rendered_observations(monkeypatch, 500, head, seed, records=(1, 2))
    frames += _fast_rendered_observations(monkeypatch, 500, head, seed, remotes=remotes)
    chain, recovered = r.fast_chain(frames, dict(status='unresolved', seed=None, records={}))
    entry = chain['bandwidths']['500']
    if len(set(remotes)) == 2:
        assert (entry['status'], entry['head'], entry['assumes']) == ('assumed', head, 'randomize-class')
        assert recovered['status'] == 'pinned' and recovered['seed'] == seed
        assert len(entry['trials']) > 1
    else:
        assert entry['head'] is None and chain['status'] == 'unresolved'
    monkeypatch.setattr(r, 'observation_frames', lambda paths, **kwargs: frames)
    monkeypatch.setattr(r, 'recover_control', lambda *args: ACCEPTED)
    out = tmp_path / 'bank'
    assert r.fast([], [], out=out)['written'] == (chain['status'] != 'unresolved')
    if chain['status'] != 'unresolved':
        bank = banks.load(out)
        assert bank.whitener_state == seed
        np.testing.assert_array_equal(bank.records[500][0][0], r.permutation(r.LENGTHS[500][0][0], head)[0])
    else:
        assert not out.exists()


@pytest.mark.parametrize('outcome', ['outside', 'none', 'competitor', 'single', 'chance'])
def test_fast_class_trials_all_origins(monkeypatch, outcome):
    gap = r.forward_chain(500, BUILTIN_HEAD, len(r.INDEX[500]))['records'][0]['gap_state']
    origins = [s for s, _ in r.seed_from_gap(gap, *r.LENGTHS[500][0])]
    reachable = [s for s in origins if r.R[s]]
    outside = next(s for s in origins if not r.R[s])
    frames = [dict(kind='index', bw=500, record=0, lit=[], source=dict(remote=remote)) for remote in ('A', 'B')]
    # Heads decoding both frames, and a head passing CRC on the first alone.
    both, first = dict(outside=({outside}, set()), none=(set(), set()), competitor=(set(reachable[:2]), set()),
                       single=(set(), {reachable[0]}), chance=({outside}, {reachable[0]}))[outcome]
    calls = []
    def trials(bw, heads, evidence, seed, modules):
        assert bw == 500 and evidence == frames and seed == 4242
        calls.append(heads)
        return [dict(seed=h, evidence=r._trial_summary([
            dict(source=f['source'], crc_clean=int(h in both or (h in first and i == 0)))
            for i, f in enumerate(evidence)])) for h in heads]
    monkeypatch.setattr(r, '_fast_head_trials', trials)
    result = r._fast_confirm_class(500, BUILTIN_HEAD, frames, dict(status='pinned', seed=4242), {})
    assert result['class_heads'] == len(origins)
    assert calls == [origins]
    pinned = outcome in ('outside', 'chance')
    assert result['head'] == (outside if pinned else None)
    assert result['status'] == ('pinned' if pinned else 'unresolved')
    if pinned:
        assert result['randomize_reachable'] is False


def test_fast_wide_low_fit_error_needs_crc(monkeypatch):
    seed = r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 2300, 4214662, seed, records=(2,))
    _pinned_500(monkeypatch, BUILTIN_HEAD)
    chain, _ = r.fast_chain(frames, dict(status='pinned', seed=seed, records={}))
    entry = chain['bandwidths']['2300']
    assert entry['predicted_error'] < .1
    assert entry['status'] == 'unresolved' and entry['head'] is None


@pytest.mark.parametrize('head, records, remotes, status', [
    (BUILTIN_HEAD, (2,), ('A', 'B'), 'shared'),
    (BUILTIN_HEAD, (2,), ('A', 'A'), 'unresolved'),
    pytest.param(2557062, (0, 2), ('A', 'B'), 'assumed', marks=pytest.mark.slow),
])
def test_fast_wide_shared_decode_confirmation(monkeypatch, head, records, remotes, status):
    seed = r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 2300, head, seed, records=records, remotes=remotes)
    _pinned_500(monkeypatch, BUILTIN_HEAD)
    chain, _ = r.fast_chain(frames, dict(status='pinned', seed=seed, records={}))
    entry = chain['bandwidths']['2300']
    assert entry['confirmation']['clean_frames'] >= 2
    assert entry['status'] == status
    assert entry['head'] == (None if status == 'unresolved' else head)
    if 0 in records:
        assert entry['origin']['head'] == head


def test_fast_index_errors_match_individual_fits():
    frame = _fast_index_observations(500, r.randomize_state(62))[0]
    frame['col0'] = 1
    frame['lit'][15] = None
    frame['lit'][26] = frame['first']
    states = candidates(11256393, count=31)
    errors, count = r._index_errors(frame, states)
    assert count == len(frame['lit']) - 1
    for state, error in zip(states, errors):
        fits = r.solve_index(r.verification_frame(frame), start_mask=[state], max_errors=count)
        assert error == min(f['errors'] for f in fits)


def test_index_states_cover_the_whole_range_with_their_errors():
    head = 12345
    frame = _fast_index_observations(2300, head)[0]
    gap = r.forward_chain(2300, head, len(r.INDEX[2300]))['records'][0]['gap_state']
    refs = set(frame['references'])
    for j in [j for j in range(len(frame['lit'])) if j not in refs][:3]:
        frame['lit'][j] = frame['first'] + (frame['lit'][j] - frame['first'] + 1) % frame['span']
    found = r.index_states(frame)
    assert [s for s, _ in found] == sorted(s for s, _ in found)
    assert dict(found)[gap] == 3
    errors, _ = r._index_errors(frame, np.array([s for s, _ in found], dtype=np.uint64))
    assert errors.tolist() == [e for _, e in found]


def _shared_frame(bw, heads):
    """A record-0 frame lit only where every head's allocation agrees."""
    frame = _fast_index_observations(bw, heads[0])[0]
    first, span, ncols, stride, bits = r.INDEX[bw][0]
    refs = frame['references']
    fits = []
    for head in heads:
        gap = r.forward_chain(bw, head, len(r.INDEX[bw]))['records'][0]['gap_state']
        t = index_tables(gap, first, span, ncols, law='paired', stride=2, references=refs)
        fits.append([{int(t['base_bins'][j])} if j in refs else
                     {first + (int(t['allocation'][j]) - first + stride * d) % span for d in range(1 << bits)}
                     for j in range(ncols)])
    lit = [min(set.intersection(*cells), default=None) for cells in zip(*fits)]
    return [dict(frame, lit=lit, source=dict(frame['source'], remote=remote, start=i))
            for i, remote in enumerate('AB')]


def test_two_consistent_heads_leave_the_head_open(monkeypatch):
    heads = (r.randomize_state(62), 12345)
    frames = _shared_frame(2300, heads)
    assert sum(v is not None for v in frames[0]['lit']) > 40
    def trials(*args):
        pytest.fail('an ambiguous class is never trialled')
    monkeypatch.setattr(r, '_fast_head_trials', trials)
    stream = dict(status='pinned', seed=4242, records={})
    result, returned = r._fast_recover_head(2300, frames, stream, {})
    gaps = {r.forward_chain(2300, h, len(r.INDEX[2300]))['records'][0]['gap_state'] for h in heads}
    assert (result['status'], result['head'], returned) == ('ambiguous', None, stream)
    assert gaps <= set(result['candidates']) and result['candidates'] == sorted(result['candidates'])


def _head_trials_decoding(head):
    def trials(bw, heads, frames, seed, modules):
        return [dict(seed=h, evidence=r._trial_summary([
            dict(source=f['source'], crc_clean=int(h == head)) for f in frames])) for h in heads]
    return trials


def test_randomize_gaps_hold_every_reachable_heads_gap():
    gaps = r.randomize_gaps(*r.LENGTHS[2300][0])
    assert np.all(np.diff(gaps.astype(np.int64)) > 0)
    for n in (0, 62, -86027, 100000):
        head = r.randomize_state(n)
        assert r.forward_chain(2300, head, 1)['records'][0]['gap_state'] in gaps
    # No head of 997's gap class is a Randomize image.
    assert r.forward_chain(2300, 997, 1)['records'][0]['gap_state'] not in gaps


def test_a_class_only_the_prepass_saw_is_an_assumption_not_a_head(monkeypatch):
    # No head of 997's class is a Randomize image, so the prepass sees one class of two.
    heads = (r.randomize_state(62), 997)
    frames = _shared_frame(2300, heads)
    monkeypatch.setattr(r, '_fast_head_trials', _head_trials_decoding(heads[0]))
    stream = dict(status='pinned', seed=4242, records={})
    result, _ = r._fast_recover_head(2300, frames, stream, {})
    assert (result['status'], result['search'], result['assumes']) == ('assumed', 'randomize', 'randomize-class')
    assert result['head'] == heads[0] and r.settled(result) and not r.settled(dict(status='assumed'))
    result, _ = r._fast_recover_head(2300, frames, stream, {}, full_scan=True)
    assert (result['status'], result['head']) == ('ambiguous', None)


@pytest.mark.parametrize('bw', [2300, 2750])
def test_the_built_in_head_is_found_among_randomize_images(monkeypatch, bw):
    scanned = []
    original = r.index_states
    def index_states(frame, candidates=None):
        scanned.append(candidates is None)
        return original(frame, candidates)
    monkeypatch.setattr(r, 'index_states', index_states)
    monkeypatch.setattr(r, '_fast_head_trials', _head_trials_decoding(BUILTIN_HEAD))
    frames = _fast_index_observations(bw, BUILTIN_HEAD)
    stream = dict(status='pinned', seed=4242, records={})
    result, _ = r._fast_recover_head(bw, frames, stream, {})
    assert (result['status'], result['head'], result['search']) == ('assumed', BUILTIN_HEAD, 'randomize')
    assert scanned == [False]
    result, _ = r._fast_recover_head(bw, frames, stream, {}, full_scan=True)
    assert (result['status'], result['head'], result['search']) == ('pinned', BUILTIN_HEAD, 'full')
    assert scanned == [False, True] and 'assumes' not in result


def test_a_head_randomize_cannot_reach_falls_back_to_the_whole_range(monkeypatch):
    monkeypatch.setattr(r, '_fast_head_trials', _head_trials_decoding(997))
    frames = _fast_index_observations(2300, 997)
    result, _ = r._fast_recover_head(2300, frames, dict(status='pinned', seed=4242, records={}), {})
    assert (result['status'], result['head'], result['search']) == ('pinned', 997, 'full')


def test_fast_head_needs_repeated_stream_record(monkeypatch):
    frames = _fast_index_observations(500, r.randomize_state(62), remotes=('A',))
    def forbidden(*a, **k):
        pytest.fail('a head scan cannot establish a syndrome from one frame per record')
    monkeypatch.setattr(r, 'index_states', forbidden)
    original = dict(status='unresolved', seed=None, records={})
    result, stream = r._fast_recover_head(500, frames, original, {})
    assert result['status'] == 'unresolved' and stream is original
    assert 'repeated' in result['reason']


@pytest.mark.parametrize('bw', [500, 2300, 2750])
def test_index_records_from_the_built_in_heads_are_the_built_in_tables(bw):
    head = getattr(tablegen, f'BW{bw}')[0][0]
    for (_, rec), record in r._index_records(bw, head).items():
        for a, b in zip(record, banks.BUILTIN.records[bw][rec]):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(tablegen.whitener(512, banks.BUILTIN.whitener_state), tablegen.whitener(512))


@pytest.mark.slow
@pytest.mark.parametrize('remotes', [('A', 'B'), ('A', 'A')])
def test_fast_moved_head(monkeypatch, remotes):
    head, seed = r.randomize_state(62), r.randomize_state(71)
    frames = _fast_index_observations(500, head, remotes)
    modules = _fast_known_decode(monkeypatch, {500: head}, seed)
    original = dict(status='unresolved', seed=None, records={})
    result, stream = r._fast_recover_head(500, frames, original, modules)
    gap = r.forward_chain(500, head, len(r.INDEX[500]))['records'][0]['gap_state']
    assert [c['gap_state'] for c in result['classes']] == [gap]
    assert len(result['trials']) > 1
    if len(set(remotes)) == 2:
        assert (result['status'], result['head'], stream['seed']) == ('assumed', head, seed)
        assert result['randomize_reachable'] and result['assumes'] == 'randomize-class'
        result, _ = r._fast_recover_head(500, frames, original, modules, full_scan=True)
        assert (result['status'], result['head']) == ('pinned', head)
    else:
        assert result['status'] == 'unresolved' and result['head'] is None


@pytest.mark.parametrize('shared_gap', [False, True])
def test_fast_head_outside_randomize(monkeypatch, shared_gap):
    head, seed = 12345, r.randomize_state(71)
    monkeypatch.setitem(r.LENGTHS, 500, [(7, 5), (9, 6), (11, 7)])
    if shared_gap:
        gap = r.forward_chain(500, r.randomize_state(62), len(r.INDEX[500]))['records'][0]['gap_state']
        head = next(s for s, _ in r.seed_from_gap(gap, *r.LENGTHS[500][0]) if not r.R[s])
    assert not r.R[head]
    frames = _fast_index_observations(500, head)
    for frame in frames:
        if frame['record'] == 0:
            frame['lit'] = [v if i in frame['references'] else None for i, v in enumerate(frame['lit'])]
    modules = _fast_known_decode(monkeypatch, {500: head}, seed)
    original = dict(status='unresolved', seed=None, records={})
    result, stream = r._fast_recover_head(500, frames, original, modules)
    # A class a Randomize head also reaches is found by the prepass, so its head is assumed.
    status = 'assumed' if shared_gap else 'pinned'
    assert (result['status'], result['head'], stream['seed']) == (status, head, seed)
    assert result['randomize_reachable'] is False
    if shared_gap:
        assert any(r.R[t['seed']] and t['evidence']['crc_clean'] == 0 for t in result['trials'])
    origins = r.seed_from_gap(r.forward_chain(500, head, len(r.INDEX[500]))['records'][0]['gap_state'], *r.LENGTHS[500][0])
    assert {t['seed'] for t in result['trials']} == {s for s, _ in origins}


@pytest.mark.slow
def test_fast_moved_wide_head(monkeypatch):
    head, wide, seed = BUILTIN_HEAD, r.randomize_state(62), r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 2300, wide, seed, records=(0, 1, 2))
    frames += _fast_rendered_observations(monkeypatch, 2750, head, seed)
    _pinned_500(monkeypatch, head)
    stream = dict(status='pinned', seed=seed, records={})
    chain, recovered = r.fast_chain(frames, stream)
    assert recovered is stream
    assert chain['status'] == 'pinned'
    assert chain['bandwidths']['2300']['head'] == wide
    assert chain['bandwidths']['2300']['randomize_reachable']
    assert chain['bandwidths']['2300']['predicted_error'] > .1
    assert chain['bandwidths']['2750']['head'] == head
    assert chain['bandwidths']['2750']['status'] == 'shared'


@pytest.mark.parametrize('remotes', [(), ('A',), ('A', 'A'), ('A', 'B')])
def test_fast_cq_prediction(monkeypatch, remotes):
    from hfmodem.kestrel.rx import cq as rxcq

    seed = 4242
    def decode(frame, receivers):
        bank = banks.current()
        assert bank.whitener_state == seed and bank.records[500][0] is None
        # The structural gap from the built-in chain reaches the built-in cq record.
        for a, b in zip(bank.cq, banks.BUILTIN.cq):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(bank.cq_tables['allocation'][rxcq.DATA], rxcq.ALLOCATION[rxcq.DATA])
        frame['decoded_remote'] = frame['remote']
        return [b'clean'], None
    monkeypatch.setattr(r, '_decode_observation', decode)
    frames = [dict(kind='index', bw='cq', remote=remote, source=dict(path='cq', start=i, stop=i + 1)) for i, remote in enumerate(remotes)]
    cq = r._fast_cq(BUILTIN_HEAD, seed, frames, r._receiver_modules())
    assert cq['seed'] == rxcq.CQ.seed
    assert cq['status'] == ('confirmed' if len(set(remotes)) >= 2 else 'unconfirmed')
    _pinned_500(monkeypatch, BUILTIN_HEAD)
    chain, _ = r.fast_chain(frames, dict(status='pinned', seed=seed, records={}))
    assert chain['cq']['status'] == cq['status']
    unresolved, _ = r.fast_chain(frames, dict(status='unresolved', seed=None, records={}))
    assert unresolved['cq']['status'] == 'unresolved'


@pytest.mark.slow
@pytest.mark.parametrize('wide', [None, 2300, 2750])
def test_fast_moved_bank_output(tmp_path, monkeypatch, wide):
    head, seed = r.randomize_state(62), r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 500, head, seed, records=(0, 1, 2))
    heads = {500: head}
    if wide is not None:
        heads[wide] = r.randomize_state(81)
        frames += _fast_rendered_observations(monkeypatch, wide, heads[wide], seed, records=(0, 1, 2))
    monkeypatch.setattr(r, 'observation_frames', lambda paths, **kwargs: frames)
    monkeypatch.setattr(r, 'recover_control', lambda *args: ACCEPTED)
    out = tmp_path / 'moved'
    assert r.fast([], [], out=out)['written']
    evidence = json.loads(Path(str(out) + '.evidence.json').read_text())
    assert evidence['chain']['cq']['status'] == 'unconfirmed'
    bank = banks.load(out)
    assert not bank.cq_readings
    for bw in (500, 2300, 2750):
        if bw in heads:
            np.testing.assert_array_equal(bank.records[bw][0][0], r.permutation(r.LENGTHS[bw][0][0], heads[bw])[0])
        else:
            assert all(record is None for record in bank.records[bw])
    assert bank.whitener_state == seed and not bank.ofdm_res.any()
    monkeypatch.setattr(r, 'recover_control', lambda *args: dict(status='UNRESOLVED', D=None))
    assert not r.fast([], [], out=tmp_path / 'unresolved')['written']
    assert not (tmp_path / 'unresolved').exists()


def _rendered_ofdm_phases(qam=False):

    rng = np.random.default_rng(241)
    count, first, carriers = 154, 27, 11
    truth = np.stack([fit.numpy_values(fit.Hypothesis(), 1801 + b, range(count))
                      for b in range(carriers)])
    if qam:
        truth = rng.integers(0, 128, truth.shape)
    data = rng.integers(0, 4, truth.shape) * 32
    if qam:
        for b in range(carriers):
            data[b, (first + b) % 2::8] = 0
    blocks = []
    for values in np.exp(2j * np.pi * (data - truth) / 128).T:
        spectrum = np.zeros(1024, complex)
        spectrum[first:first + carriers] = values
        wave = np.fft.ifft(spectrum) * 40
        block = np.r_[wave[-128:], wave].real
        block[:32] *= np.sin(np.linspace(0, np.pi / 2, 32)) ** 2
        blocks.append(block)
    audio = np.r_[np.zeros(7013), np.concatenate(blocks), np.zeros(8192)]
    cells, cfo, _, score = observe._cell_grid(audio)
    assert score > .9
    energy = np.mean(abs(cells[:, first:first + carriers]) ** 2, axis=1)
    start = np.flatnonzero(energy > .5 * energy.max())[0]
    cells = cells[start:start + count, first:first + carriers].T
    phases = np.angle(cells * np.conj(cells[:, :1])) * 128 / (2 * np.pi)
    return dict(kind='ofdm', bw=500, record=None, first_bin=first,
                phase=phases.tolist(), conf=np.ones(phases.shape).tolist(),
                order=4 if qam else 8, qam=qam,
                phase_ramp=cfo * 128 * 1152 / observe.FS), truth


def _rendered_tone_phases(derive=True, *, observer_format=False):

    geometry = observe._TONES[2]
    rng = np.random.default_rng(342)
    count, origin = 8 + geometry.columns, 8192 + 137
    truth = np.stack([fit.numpy_values(fit.Hypothesis(), 1801 + b, range(geometry.columns))
                      for b in range(3)])
    if not derive:
        truth = rng.integers(0, 128, truth.shape)
    phases = np.c_[rng.integers(0, 128, (3, 8)), truth]
    increments = rng.integers(0, 4, phases.shape)
    increments[:, 9::7] = 0
    data = np.cumsum(increments, axis=1) * 32
    wave = np.exp(2j * np.pi * (data - phases) / 128)
    pulse = observe._PULSES[geometry.pulse]
    audio = np.zeros(origin + (count + 5) * 512 + 8192)
    for b, centre in enumerate(geometry.centres):
        for col in range(count):
            at = origin + geometry.stagger[b] + col * 512 + np.arange(len(pulse)) - len(pulse) // 2
            audio[at] += .15 * pulse * np.real(wave[b, col] * np.exp(2j * np.pi * centre * at / observe.FS))
    if observer_format:
        observations = [row for _, _, rows in observe._tone_observations(
            audio, 500, origin - 200, origin + count * 512) for row in rows]
        return observations, truth
    cells, measured, confidence = observe._tone_cells(audio, geometry, origin - 200, origin + count * 512)
    assert abs(measured - origin) < 12
    phase = np.angle(cells[:, 8:] * np.conj(cells[:, 8:9])) * 128 / (2 * np.pi)
    observations = [dict(kind='tone', bw=500, record=5, band=b, phase=phase[b].tolist(),
                         conf=confidence[b, 8:].tolist(), order=4, cols=list(range(phase.shape[1])),
                         marker_cols=list(range(1, phase.shape[1], 7)), phase_ramp=0,
                         source=dict(path='tone-audio', start=0, stop=1, rate=48000, remote='W1AW'))
                    for b in range(3)]
    return observations, truth


def test_recover_phases_registers_observer_offsets():

    observations, truth = _rendered_tone_phases(observer_format=True)
    assert all('cols' not in row and row['offsets'] == [-2, -1, 0, 1, 2] for row in observations)
    phases, evidence = r.recover_phases(observations, state_range=(1700, 1900),
                                       catalogues={1: [fit.Hypothesis()], 2: [], 3: []})
    assert len(evidence['measured']['rows']) == 3
    assert not evidence['fit']['predictions'] and not (phases['mod2_res'][:3] == 128).any()
    rows = {row['row']: row for row in evidence['fit']['rows']}
    for b in range(3):
        assert rows[b]['leader']['resolved'] and rows[b]['leader']['state'] in {
            fit.jump(1801 + b, o) for o in range(-2, 3)}, rows[b]['materialization_reason']
    for b in range(2):
        tables = [np.asarray(p['residue'][:375]) for p in rows[b]['candidate_predictions']]
        assert len(tables) == 10 and sum(len(set((t - truth[b]) % 128)) == 1 for t in tables) == 1
    assert not rows[2]['candidate_predictions']


@pytest.mark.slow
def test_fast_registers_bw500_phase_origins_by_passive_crc(tmp_path, monkeypatch):
    from hfmodem.kestrel.tx import varahf500_tx as tx
    from hfmodem.kestrel.tx.varahf2300_tx import VB6Rnd

    head, seed = r.randomize_state(81), r.randomize_state(71)
    record = {(500, 3): r._generated_records(500, head)[3]}
    truth = np.stack([fit.numpy_values(fit.Hypothesis(), s, range(411)) for s in (47, 53)])
    bank = r.candidate_bank(record, whitener=seed,
                            psk={b: (np.arange(411), truth[b]) for b in range(2)})
    observations, audio = [], {}
    with monkeypatch.context() as patch, banks.using(bank):
        # Synthetic pilot positions must not enter the process-wide TX cache.
        patch.setattr(tx, '_cell_index', tx._cell_index.__wrapped__)
        for i, remote in enumerate(('W1AW', 'W9SSJ')):
            frame = tx.build_frame(np.random.default_rng(i).bytes(43), 0x82)
            wave = np.r_[tx.synth_burst(frame, onset=12000, ncol=tx.C0 + tx.NSYM,
                                       lead=VB6Rnd(100 + i)), np.zeros(8192)]
            bursts = list(observe._tone_observations(wave, 500, 12000, len(wave) - 8192))
            assert len(bursts) == 1
            start, stop, rows = bursts[0]
            assert len(rows) == 2
            source = dict(path=f'tone-{i}', start=start, stop=stop, rate=48000, remote=remote)
            observations.extend(dict(row, source=source) for row in rows)
            audio[source['path']] = (wave, source['start'])
    monkeypatch.setattr(r, '_audio_window', lambda frame: audio[frame['source']['path']])
    baseline = r.confirmation_trial(bank, [dict(row, record=3) for row in observations if row['band'] == 0])
    assert baseline['crc_clean'] == 2, baseline
    monkeypatch.setattr(r, 'recover_control', lambda *args: ACCEPTED)
    monkeypatch.setattr(r, 'fast_chain', lambda frames, stream, full_scan: (
        dict(bandwidths={'500': dict(status='pinned', head=head)}, cq={}), dict(status='pinned', seed=seed)))
    path = tmp_path / 'tones.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in observations))
    out = tmp_path / 'bank'
    assert r.fast([path], [], out=out, phase_fit_options=dict(
        catalogues={1: [fit.Hypothesis()], 2: [], 3: []}))['written']
    recovered = banks.load(out)
    assert recovered.records[500][3] is not None
    for b in range(2):
        assert np.all(recovered.psk_res[b, :393] == 128)
        assert len(set((recovered.psk_phase[b, :393].astype(int) - truth[b, :393]) % 128)) == 1
    evidence = json.loads(Path(str(out) + '.evidence.json').read_text())['phases']
    registration = evidence.pop('bw500_registration')
    assert len(registration['trials']) == 100
    assert registration['confirmation']['crc_clean'] == 2
    assert all(row['body_origins'] == [9] for row in registration['confirmation']['rows'])
    evidence['fit']['predictions'] = []
    phases = observe.materialize(evidence['measured'])
    same_station = [dict(row, source=dict(row['source'], remote='W1AW')) for row in observations]
    unconfirmed = r.register_bw500_phases(phases, evidence, same_station,
        dict(bandwidths={'500': dict(status='pinned', head=head)}), dict(status='pinned', seed=seed))
    assert not unconfirmed['mod2_res'].any()
    assert evidence['bw500_registration']['chosen'] is None


def _keyed_control(kind, call, remote, d, path):
    """A keyed burst rendered under control seed offset ``d`` and heard back."""
    from hfmodem.kestrel.vara import vara_mfsk as mk

    tones = r.control_tones(kind, d, call)
    heard = mk.demod_tones(mk.synth_tones(tones, amplitude=.5), len(tones), band=mk.band_for('500', 0))
    return dict(kind='control', code_kind=kind, callsign=call, tones=list(map(int, heard)),
                source=dict(path=path, start=0, stop=1, remote=remote))


@pytest.mark.slow
@pytest.mark.parametrize('derive', [True, False])
def test_fast_bank_from_rendered_audio(tmp_path, monkeypatch, derive):
    d, head, seed = 1901, r.randomize_state(62), r.randomize_state(71)
    frames = _fast_rendered_observations(monkeypatch, 500, head, seed, records=(0, 1, 2))
    # The third code is held out: the first two must predict it.
    controls = [_keyed_control('CR500', 'N0DX', 'K0SI', d, 'keyed-0'),
                _keyed_control('CONNECT_RESPONSE_500', 'N0DX', 'W1AW', d, 'keyed-1'),
                _keyed_control('CR500', 'W1AW', 'K0SI', d, 'keyed-2')]
    phases, truth = _rendered_ofdm_phases(qam=not derive)
    phases['source'] = dict(path='phase-audio', start=0, stop=1, rate=48000, remote='W1AW')
    tones, tone_truth = _rendered_tone_phases(derive)
    observations = frames + controls + [phases] + tones
    path = tmp_path / 'observations.jsonl'
    path.write_text(''.join(json.dumps(f) + '\n' for f in observations))
    out = tmp_path / 'bank'
    options = dict(state_range=(1700, 1900), catalogues={
        1: [fit.Hypothesis()], 2: [fit.Hypothesis('msvc')],
        3: [fit.Hypothesis('mt19937', 'mod')]})
    assert r.fast([path], [], out=out, phase_fit_options=options)['written']
    bank = banks.load(out)
    assert bank.control_offset == d and bank.whitener_state == seed
    assert bank.generator is None and bank.records[2300][0] is None
    np.testing.assert_array_equal(bank.records[500][0][0], r.permutation(r.LENGTHS[500][0][0], head)[0])
    evidence = json.loads(Path(str(out) + '.evidence.json').read_text())
    assert evidence['control']['prediction']['frame'] == 2
    assert evidence['chain']['bandwidths']['500']['status'] == 'assumed'
    assert evidence['chain']['assumes'] == dict(heads=['500'], what='randomize-class')
    assert evidence['confirmation']['500/r01']['crc_clean'] == 2
    for b in range(3):
        width, modulus = (411, 128) if derive else (375, 32)
        assert np.all(bank.psk_res[b, :width] == modulus)
        assert not bank.psk_res[b, width:].any()
        delta = (bank.psk_phase[b, :375].astype(int) - tone_truth[b]) % modulus
        assert len(set(delta)) == 1
    ofdm_predicted = {p['row'] for p in evidence['phases']['fit']['predictions'] if p['family'] == 'ofdm'}
    for b in range(11):
        row = 27 + b
        if derive:
            assert np.all(bank.ofdm_res[row, :409] == 128)
            assert not bank.ofdm_res[row, 409:].any()
            delta = (bank.ofdm_phase[row, :154].astype(int) - truth[b]) % 128
            assert len(set(delta)) == 1
            assert row in ofdm_predicted
        else:
            pilots = np.arange(row % 2, 154, 8)
            assert np.all(bank.ofdm_res[row, pilots] == 128)
            assert np.count_nonzero(bank.ofdm_res[row]) == len(pilots)
            delta = (bank.ofdm_phase[row, pilots].astype(int) - truth[b, pilots]) % 128
            assert len(set(delta)) == 1
    assert not ofdm_predicted or derive
    assert (bank.records[500][3] is not None) == derive
    assert bank.provenance['psk-phase'] == bank.provenance['ofdm-phase'] == 'measured'
    if not derive:
        for row in evidence['phases']['measured']['rows']:
            if row['family'] == 'psk':
                assert any(i['modulus'] == 128 and i['exact'] for i in row['increments'])


def test_receive_only_transmissions_are_independent_witnesses():
    def source(utc, remote=None, exclusion="receive-only: no PTT/tx lines"):
        return dict(path="kiwi", start=0, stop=1, utc=utc, remote=remote, tx_exclusion=exclusion)
    a, b = source("2026-11-11T19:00:00Z"), source("2026-11-11T19:05:00Z")
    echo = dict(source("2026-11-11T19:00:00.4Z"), path="other-kiwi")
    assert r._identity(a) != r._identity(b)
    assert r._identity(a) == r._identity(echo)
    assert r._identity(source("2026-11-11T19:00:00Z", exclusion="tx metadata unreadable")) is None
    assert r._identity(a, "K1ABC") == "K1ABC"
    summary = r._trial_summary([dict(source=s, crc_clean=1) for s in (a, echo, b)])
    assert summary["distinct_remotes"] == 0 and summary["independent_witnesses"] == 2
    trial = dict(seed=1, evidence=summary)
    assert r._unique_decode_winner([trial, dict(seed=2, evidence=dict(crc_clean=0, distinct_remotes=0))]) is trial


def test_bw500_head_trials_align_once_and_try_every_head(monkeypatch):
    record = SimpleNamespace(ncols=4, dw=1, coded=2, n_src=1, rate13=True, frame=1)
    aligned = []
    def align(*args):
        aligned.append(args)
        return 0, 0, 18, np.zeros((4, 2))
    rx = SimpleNamespace(INDEX_RECORDS=[None, record], _l3_tables=lambda rec: [[0, 1], None],
                         _l3_align=align, _l3_llr=lambda band, c0, rec, pooled: np.zeros(2),
                         _l3_crc_ok=lambda decoded, rec: banks.current().whitener_state == 7,
                         _dewhiten=lambda bits: b'x')
    decoder = SimpleNamespace(decode_r13=lambda llr, n, perm, iters, check: np.zeros(n))
    monkeypatch.setattr(r, "_audio_window", lambda frame: (np.zeros(8), 0))
    monkeypatch.setitem(r.LENGTHS, 500, [(2, 1)])
    frames = [dict(kind="index", source=dict(start=i, stop=i + 4, rate=48000, remote=n)) for i, n in enumerate('AB')]
    for seed, clean in ((7, 2), (8, 0)):
        aligned.clear()
        trials = r._bw500_head_trials(r.candidate_bank(whitener=seed), [1, 2, 3], frames,
                                      dict(varahf500=rx, turbo=decoder))
        assert len(aligned) == 2
        assert [t["seed"] for t in trials] == [1, 2, 3]
        assert all(t["evidence"]["crc_clean"] == clean for t in trials)


# --------------------------------------------------------------------------- #
# Control seed offset.
@pytest.mark.parametrize('d', [0, 1901, 32767, 65535])
def test_control_tones_are_the_keyed_tones_under_that_offset(d):
    with banks.using(copy(control_offset=d)):
        for name, burst in r.KEYED.items():
            for call in ('W1AW', 'K0SI', 'N0DX-7'):
                assert r.control_tones(name, d, call).tolist() == vf.handshake_tones(call, burst), (name, call)


def test_control_tones_vectorize_across_the_carry_boundary():
    burst = r.KEYED['CONNECT_RESPONSE_500']
    d = (-crc16_genibus(b'W1AW') - burst.seed_off) % 32768 + 32768
    ds = np.array([d - 1, d, d + 1, d + 32768, 1000000])
    rows = r.control_tones('CONNECT_RESPONSE_500', ds, 'W1AW')
    for row, offset in zip(rows, ds):
        with banks.using(copy(control_offset=int(offset))):
            assert row.tolist() == vf.handshake_tones('W1AW', burst)


def offset_frames(d=1901):
    return [dict(kind=kind, callsign=call, station=station, event_id=str(i),
                 tones=r.control_tones(kind, d, call).tolist())
            for i, (kind, call, station) in enumerate([
                ('CR500', 'W1AW', 'K0SI'), ('CONNECT_RESPONSE_500', 'W1AW', 'W1AW'),
                ('CR500', 'N0DX', 'K0SI'), ('CONNECT_RESPONSE_500', 'N0DX', 'W1AW')])]


def test_acceptance_requires_families_stations_and_later_prediction():
    frames = offset_frames()
    result = r.accept_offset(frames)
    assert result['status'] == 'ACCEPTED' and result['D'] == 1901
    assert result['low'] == 0 and result['high'] == r.OFFSETS == 65536
    first = result['prediction']['frame']
    assert first >= 2
    pending = r.accept_offset(frames[:first])
    assert pending['status'] == 'UNRESOLVED' and pending['surviving_class'] == [1901]
    assert r.accept_offset([dict(f, station='W1AW') for f in frames])['status'] == 'UNRESOLVED'
    assert r.accept_offset(frames[:first] + [frames[0]])['status'] == 'UNRESOLVED'
    assert r.accept_offset([f for f in frames if f['kind'] == 'CR500'])['status'] == 'UNRESOLVED'


def test_addressees_stand_in_for_unnamed_stations():
    """A receive-only corpus names no station: four addressees at D=0, each
    by its own exchange, stand in for four stations and accept."""
    calls = ['W1AW', 'N0DX', 'K0SI', 'KD2JO']
    frames = [dict(kind=kind, callsign=call, event_id=f'{call}/{kind}', source=dict(utc=f'2026-11-20T0{i}:00:00Z'),
                   tones=r.control_tones(kind, 0, call).tolist())
              for i, call in enumerate(calls) for kind in ('CR500', 'CONNECT_RESPONSE_500')]
    result = r.accept_offset(frames)
    assert result['status'] == 'ACCEPTED' and result['D'] == 0 and not result['stations']
    assert result['witnesses'] == dict(calls=sorted(calls), stations=sorted(calls), identity='inferred from addressees')
    named = r.accept_offset([dict(f, station='K9XX' if f['kind'] == 'CR500' else f['callsign']) for f in frames])
    assert named['witnesses']['identity'] == 'observed'


def test_one_addressee_with_retries_is_one_station():
    frames = [dict(kind=kind, callsign='W1AW', event_id=f'{i}/{kind}', source=dict(utc=f'2026-11-20T0{i}:00:00Z'),
                   tones=r.control_tones(kind, 0, 'W1AW').tolist())
              for i in range(4) for kind in ('CR500', 'CONNECT_RESPONSE_500')]
    result = r.accept_offset(frames)
    assert result['status'] == 'UNRESOLVED' and result['inferred'] == ['W1AW'] and 'witnesses' not in result


def test_candidate_addressees_stand_in_for_unnamed_stations():
    calls = ['W1AW', 'K0SI', 'N0DX']
    frames = [dict(candidate_frame(i, kind, call, None), source=dict(utc=f'2026-11-20T0{i}:00:00Z'))
              for i, (kind, call) in enumerate([('CR500', 'W1AW'), ('CONNECT_RESPONSE_500', 'K0SI'),
                                                ('CR500', 'N0DX'), ('CONNECT_RESPONSE_500', 'N0DX')])]
    result = r.accept_offset(frames)
    assert result['status'] == 'ACCEPTED' and result['D'] == 0
    assert result['witnesses'] == dict(calls=sorted(calls), stations=sorted(calls), identity='inferred from addressees')
    retries = [dict(candidate_frame(i, kind, 'W1AW', None), source=dict(utc=f'2026-11-20T0{i}:00:00Z'))
               for i in range(3) for kind in ('CR500', 'CONNECT_RESPONSE_500')]
    assert r.accept_offset(retries)['status'] == 'UNRESOLVED'


def _keying_twins():
    """Two calls keyed identically at every offset: one CRC, one g_hash (it
    reads only the last three characters)."""
    from itertools import product
    first = {}
    for a, n, b in product('ABCDEFGHIJKLMNOPQRSTUVWXYZ', '0123456789', 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
        call = f'{a}{n}{b}XYZ'
        twin = first.setdefault(crc16_genibus(call.encode()), call)
        if twin != call:
            return twin, call


@pytest.mark.parametrize('apart, status', [(False, 'UNRESOLVED'), (True, 'ACCEPTED')])
def test_one_exchange_read_as_two_addressees_stands_in_one_station(apart, status):
    """The same tones at one time, read by a second receiver as another call
    that keys identically, are one exchange and one stand-in; apart in time
    they are two exchanges."""
    first, twin = _keying_twins()
    frames = [dict(kind=kind, callsign=call, event_id=f'{call}/{kind}', tones=r.control_tones(kind, 0, first).tolist(),
                   source=dict(utc=f'2026-11-20T0{1 + (apart and call == twin)}:00:00Z'))
              for call in (first, twin) for kind in ('CR500', 'CONNECT_RESPONSE_500')]
    assert r.accept_offset(frames)['status'] == status


def test_unnamed_stations_without_a_stand_in_stay_unresolved():
    """No station named and no one call explaining a frame: no stand-in, so
    no station, whether no call explains the frames or two calls each do."""
    unexplained = [dict(f, station=None, callsign='KD2JO') for f in offset_frames(0)]
    assert r.accept_offset(unexplained)['status'] == 'UNRESOLVED'
    first, twin = _keying_twins()
    ambiguous = [dict(kind=kind, callsigns=[first, twin], event_id=f'{i}/{kind}',
                      source=dict(utc=f'2026-11-20T0{i}:00:00Z'), tones=r.control_tones(kind, 0, first).tolist())
                 for i in range(4) for kind in ('CR500', 'CONNECT_RESPONSE_500')]
    result = r.accept_offset(ambiguous)
    assert result['status'] == 'UNRESOLVED' and not result['inferred'] and not result['stations']


def test_a_frame_keyed_to_a_call_outside_the_candidates_is_set_aside():
    frames = offset_frames(0)
    stray = dict(kind='CR500', callsigns=['W1AW', 'N0DX'], station='K9XX', event_id='stray',
                 tones=r.control_tones('CR500', 0, 'KD2JO').tolist())
    result = r.accept_offset([stray, *frames])
    assert result['status'] == 'ACCEPTED' and result['D'] == 0
    assert result['prefixes'][0] == dict(frame=0, unattributed=True, survivors=r.OFFSETS)
    assert 'K9XX' not in result['stations']
    assert r.accept_offset([*frames[:2], stray, *frames[2:]])['D'] == 0


def test_repeated_frame_preserves_the_full_equivalence_class():
    codes = r.control_tones('CONNECT_RESPONSE_500', np.arange(r.OFFSETS), 'W1AW')
    _, first, count = np.unique(codes, axis=0, return_index=True, return_counts=True)
    d = int(first[np.flatnonzero(count > 1)[0]])
    frame = offset_frames(d)[1]
    result = r.accept_offset([dict(frame, event_id=str(i), station=f'W{i}AW') for i in range(4)])
    assert result['status'] == 'UNRESOLVED'
    expected = np.flatnonzero(np.all(codes == frame['tones'], axis=1))
    assert result['surviving_class'] == expected.tolist()
    assert d in result['surviving_class'] and len(expected) > 1


def test_failed_prediction_does_not_accept_offset():
    frames = offset_frames()
    frames[-1]['tones'] = r.control_tones(frames[-1]['kind'], 3197, 'N0DX').tolist()
    result = r.accept_offset(frames)
    assert result['status'] == 'UNRESOLVED' and not result['surviving_class']


def test_a_frame_explained_only_off_the_survivors_still_refutes_them():
    frames = offset_frames(1901)
    late = dict(frames[2], event_id='late', tones=r.control_tones('CR500', 3197, 'N0DX').tolist())
    result = r.accept_offset([*frames[:2], late])
    assert not result['surviving_class'] and not any(p.get('unattributed') for p in result['prefixes'])


@pytest.mark.parametrize('d', [0, 65535])
def test_acceptance_search_includes_both_endpoints(d):
    result = r.accept_offset(offset_frames(d))
    assert result['D'] == d and result['status'] == 'ACCEPTED'


def test_headers_are_not_offset_evidence():
    from hfmodem.kestrel.rx import beacon, cq

    observations = [dict(kind='header', family=name, tones=list(header), source=dict(path=name, start=0, stop=1))
                    for name, header in (('cq', cq.HEADER), ('beacon', beacon.HEADER))]
    result = r.recover_control(observations)
    assert result['status'] == 'UNRESOLVED' and len(result['surviving_class']) == r.OFFSETS


# --------------------------------------------------------------------------- #
# The solver is blind: with every built-in table source made to raise, it
# still recovers what the evidence determines.
class Refused:
    def _refuse(self, *args, **kwargs):
        raise AssertionError('built-in table read by the solver')

    __getattr__ = __getitem__ = __iter__ = __len__ = __array__ = __call__ = _refuse


KEPT = ('gray_map', 'constellation', 'step', 'draw', 'draws', 'affine', 'jump', '_permutation_jumps')


def refuse_builtin_tables(patch):
    """Make every kestrel table accessor, generator and table literal raise.
    Shape-only maps (Gray labels, constellations), the bare Rnd stream, which
    draws from whatever state it is given, and the turbo code itself, which
    takes its interleaver as an argument, stay."""
    from hfmodem.kestrel.coding import turbo
    from hfmodem.kestrel.rx import cq, varahf500, varahf2300, varaofdm, varatone

    for name in ('_il', 'interleaver'):
        patch.setattr(turbo, name, Refused())
    for module in (tablegen, cq, varahf500, varahf2300, varaofdm, varatone):
        for name, value in list(vars(module).items()):
            if (callable(value) and getattr(value, '__module__', None) == module.__name__
                    and not isinstance(value, type) and name not in KEPT):
                patch.setattr(module, name, Refused())
    for fn in GENERATORS:
        patch.setattr(__import__(fn.__module__, fromlist=['_']), fn.__name__, Refused())
    for module, names in DATA.items():
        for name in names:
            patch.setattr(module, name, Refused(), raising=False)


def test_plaintext_solver_is_blind(monkeypatch):
    from .test_plaintext import CQ, arbitrary_tables, cq_frames, key, score

    rng = np.random.default_rng(16)
    pn = rng.integers(0, 2, 256)
    tables = arbitrary_tables(CQ, rng)
    frames = [key(CQ, tables, f, pn) for f in cq_frames(rng, 100)]
    refuse_builtin_tables(monkeypatch)
    result = kp.recover_record(frames, CQ, pn)
    assert result['status'] == 'COMPLETE'
    assert score(result, tables, CQ) == 0


@pytest.mark.slow
def test_offset_and_head_searches_are_blind(monkeypatch):
    head, seed = r.randomize_state(62), r.randomize_state(71)
    frames = _fast_index_observations(500, head)
    controls = offset_frames()
    modules = _fast_known_decode(monkeypatch, {500: head}, seed)
    monkeypatch.setattr(r, '_receiver_modules', lambda: modules)
    with monkeypatch.context() as patch:
        refuse_builtin_tables(patch)
        # The stand-in decodes compare against the candidate bank, which the
        # bank, not a built-in generator, supplies.
        patch.setattr(tablegen, 'interleaver', lambda bw, stage, rec: banks.current().record(int(bw[2:]), rec)[stage - 1])
        assert r.accept_offset(controls)['D'] == 1901
        result, stream = r._fast_recover_head(500, frames, dict(status='unresolved', seed=None, records={}), modules)
    assert (result['status'], result['head'], stream['seed']) == ('assumed', head, seed)


@pytest.mark.parametrize('pinned', [True, False])
def test_fast_walks_heard_content_under_the_recovered_whitener(tmp_path, monkeypatch, pinned):
    stream = dict(status='pinned' if pinned else 'unresolved', seed=123456, records={})
    chain = dict(status='unresolved', bandwidths={}, cq=dict(status='unresolved'))
    _fast_inputs(monkeypatch, [], stream, chain)
    walked = []
    monkeypatch.setattr(r.plaintext, 'recover', lambda paths, pn, contents: walked.append((paths, pn, contents))
                        or {'500/r01': dict(status='UNRESOLVED')})
    texts, calls = ['21AEN35bb W9SSJ'], [('K0SI', 500)]
    r.fast(['obs.jsonl'], [], out=tmp_path / 'bank', heard=(texts, calls))
    evidence = json.loads((tmp_path / 'bank.evidence.json').read_text())
    if not pinned:
        assert not walked and evidence['frame_fit'] == {}
        return
    (paths, pn, contents), = walked
    assert paths == ['obs.jsonl']
    np.testing.assert_array_equal(pn, tablegen.whitener(512, 123456))
    assert contents[500, 1]['texts'] == texts and contents[500, 14]['bits'].shape == (1, 64)
    assert evidence['frame_fit'] == {'500/r01': 'UNRESOLVED'}


def test_a_recovered_bank_with_two_cq_readings_is_settled_by_heard_frames(monkeypatch):
    from . import synthetic
    from .test_bank import discriminates, frames, heard, two_readings
    a, b = two_readings()
    bank = copy(cq=[a, b])
    sent = frames(12, 2)
    alike = [f for f in sent if not discriminates(f, a, b)]
    differ = [f for f in sent if discriminates(f, a, b)]
    heard_cq = lambda fs: [dict(kind='index', bw='cq', frame=f.hex()) for f in fs]
    monkeypatch.setattr(r, '_cq_powers', lambda frame: [heard(bytes.fromhex(frame['frame']), b)])
    assert r.settle_cq(bank, heard_cq(alike)) is bank
    settled = r.settle_cq(bank, heard_cq(differ) + [dict(kind='index', bw=500, record=0)])
    assert len(settled.cq_readings) == 1
    for x, y in zip(settled.cq, b):
        np.testing.assert_array_equal(x, y)
    one = synthetic.bank()
    assert r.settle_cq(one, heard_cq(differ)) is one
    assert r.settle_cq(banks.BUILTIN, heard_cq(differ)) is banks.BUILTIN


def test_fast_logs_each_phase_as_it_starts(tmp_path, monkeypatch, caplog):
    scan = tmp_path / 'scan.jsonl'
    scan.write_text('')
    monkeypatch.setattr(r, 'observation_frames', lambda paths, **_: [dict(kind='index')])
    monkeypatch.setattr(r, 'recover_control', lambda *a: dict(status='UNRESOLVED'))
    monkeypatch.setattr(r, 'fast_chain', lambda frames, stream, full_scan: ({}, dict(stream, status='unresolved')))
    monkeypatch.setattr(r, 'recover_phases', lambda *a, **k: (dict(conflicts=[]), {}))
    monkeypatch.setattr(r, 'register_bw500_phases', lambda phases, *a: phases)
    monkeypatch.setattr(r, 'write_recovered_bank', lambda *a, **k: dict(written=False, reason='control offset unresolved'))
    with caplog.at_level('INFO', logger=r.log.name):
        r.fast([], [scan], out=tmp_path / 'bank')
    assert [m.split(';')[-1].strip() for m in caplog.messages] == [
        'control offset', 'whitener and chain heads', 'phase cells', 'BW500 registration',
        'recover: confirming records, header literals and writing the bank',
        'recover: no bank: control offset unresolved']
    assert caplog.messages[0] == 'recover: 1 observed frames, 0 handshakes; control offset'


@pytest.mark.parametrize('band', [0, 1, 2])
def test_a_built_in_psk_row_survives_the_phase_fit_under_its_true_registration(band, monkeypatch):
    if fit.backend is None:
        pytest.skip('the full-range phase fit needs the table-fit kernel (packages/hfmodem/build-native.sh)')
    n = PHASE_ROWS['psk', band]
    truth = fit.Hypothesis(mapping='int129-b64')
    state = fit.jump(banks.bank.WHITENER_SEED, 411 * band)
    grid = phase_values(state, np.arange(n)) % 128
    data = 32 * np.random.default_rng(band).integers(0, 4, n)
    observation = dict(kind='tone', bw=500, record=None, band=band, j0=0, offsets=[-2, -1, 0, 1, 2],
                       phase=((data - grid) % 128).tolist(), conf=[1.0] * n, order=4,
                       source=dict(path='synthetic', start=0, stop=1))
    options = dict(catalogues={1: [truth, fit.Hypothesis(stride=2), fit.Hypothesis(direction=-1)]},
                   top_tier=1, threads=2)
    _, evidence = r.recover_phases([observation], **options)
    row, = [v for v in evidence['fit']['rows'] if (v['family'], v['row']) == ('psk', band)]
    registered = {t['origin_offset']: {(v['state'], v['sign'], v['stride'], v['direction']) for v in t['survivors']}
                  for t in row['registrations']}
    for offset, survivors in registered.items():
        assert (fit.jump(state, -offset), 1, 1, 1) in survivors
    assert (row['leader']['state'], row['leader']['mapping'], row['leader']['resolved']) == (state, truth.mapping, True)
    monkeypatch.setattr(fit, 'SHIFTED_REGISTRATIONS', False)
    _, scanned = r.recover_phases([observation], **options)
    row, = [v for v in scanned['fit']['rows'] if (v['family'], v['row']) == ('psk', band)]
    assert registered == {t['origin_offset']: {(v['state'], v['sign'], v['stride'], v['direction'])
                                               for v in t['survivors']} for t in row['registrations']}


def test_fast_tries_every_call_the_scanned_recordings_named(tmp_path, monkeypatch):
    scan_rows = tmp_path / 'scan.jsonl'
    scan_rows.write_text(json.dumps(dict(family='bw500', kind='link-setup', call='KD2JO')) + '\n'
                         + json.dumps(dict(family='other', kind='unknown', call='', heard=['K0SI', 'W1AW-7'])) + '\n')
    seen = []
    monkeypatch.setattr(r, 'observation_frames', lambda paths, **_: [])
    monkeypatch.setattr(r, 'recover_control', lambda obs, frames, calls: seen.append(calls) or dict(status='UNRESOLVED'))
    monkeypatch.setattr(r, 'fast_chain', lambda frames, stream, full_scan: ({}, dict(stream, status='unresolved')))
    monkeypatch.setattr(r, 'recover_phases', lambda *a, **k: (dict(conflicts=[]), {}))
    monkeypatch.setattr(r, 'register_bw500_phases', lambda phases, *a: phases)
    monkeypatch.setattr(r, 'write_recovered_bank', lambda *a, **k: dict(written=False, reason='x'))
    r.fast([], [scan_rows], out=tmp_path / 'bank')
    assert seen == [['KD2JO', 'K0SI', 'W1AW-7', 'W1AW']]


def _g_hash_pair():
    """An unheard callsign and a heard twin with the same g_hash and a smaller
    CRC: frames to the first are the twin's at offset crc(first) - crc(twin)."""
    from itertools import product
    calls = sorted((f'W{a}{b}{c}' for a, b, c in product('ABCDEFGHIJKLMNOPQRSTUVWXYZ', repeat=3)),
                   key=lambda c: crc16_genibus(c.encode()))
    first = {}
    for c in calls:
        twin = first.setdefault(vf._g_hash(c), c)
        if twin != c and crc16_genibus(twin.encode()) < crc16_genibus(c.encode()):
            return c, twin


HEARD = ['W1AW', 'K0SI', 'N0DX']


def candidate_frame(i, kind, call, station, d=0):
    return dict(kind=kind, candidate=True, callsigns=HEARD + [_g_hash_pair()[1]], station=station,
                event_id=f'c{i}', tones=r.control_tones(kind, d, call).tolist())


def test_candidate_addressees_vote_for_the_offset_and_a_g_hash_twin_never_refutes():
    unheard, twin = _g_hash_pair()
    stray = candidate_frame(0, 'CR500', unheard, 'K9XX')
    frames = [stray,
              candidate_frame(1, 'CR500', 'W1AW', 'K0SI'),
              candidate_frame(2, 'CONNECT_RESPONSE_500', 'K0SI', 'W1AW'),
              candidate_frame(3, 'CR500', 'N0DX', 'W1AW'),
              candidate_frame(4, 'CONNECT_RESPONSE_500', 'N0DX', 'K0SI')]
    result = r.accept_offset(frames)
    assert result['status'] == 'ACCEPTED' and result['D'] == 0
    artifacts = [d for d, v in result['votes'].items() if twin in v['calls'] and d != '0']
    assert not artifacts and r.accept_offset([stray])['status'] == 'UNRESOLVED'
    assert r.accept_offset([stray])['prefixes'][0].get('candidate')
    assert len(result['surviving_class']) == r.OFFSETS


def test_retries_to_an_unheard_g_hash_twin_cast_one_vote():
    unheard, twin = _g_hash_pair()
    retries = [dict(candidate_frame(i, 'CR500', unheard, station), event_id=f'r{i}')
               for i, station in enumerate(['K9XX', 'K8YY', 'K7ZZ'])]
    result = r.accept_offset(retries)
    assert result['status'] == 'UNRESOLVED'
    assert [p.get('repeated') for p in result['prefixes']] == [None, True, True]
    assert not result['votes']
    model = r.control_tones('CR500', np.arange(r.OFFSETS), twin)
    assert np.any((model == np.asarray(retries[0]['tones'])).all(axis=1))


def test_recover_control_marks_handshakes_without_an_addressee_as_candidates(monkeypatch):
    seen = []
    monkeypatch.setattr(r, 'accept_offset', lambda frames: seen.extend(frames) or {})
    rows = [dict(tones=[50] * 15, bw='500', callsign='W1AW', family='CONNECT_RESPONSE', source={}),
            dict(tones=[50] * 31, bw='500', callsign=None, family='CR', source={})]
    r.recover_control([], rows, ['K0SI'])
    assert [f['candidate'] for f in seen] == [False, True]
    assert seen[1]['callsigns'] == ['K0SI']


@pytest.mark.corpus
@pytest.mark.parametrize('stem, bw, callee, start', [
    ('20261010T052524Z-W9SSJ-K5DAT-13', '500', 'K5DAT-13', 410784),
    ('20261010T060302Z-W9SSJ-N3MEL-11', '500', 'N3MEL-11', 410784),
    ('20261011T015826Z-W9SSJ-NS0A', '2750', 'NS0A', 419328),
    ('20261023T022155Z-W9SSJ-KC9GHZ', '2750', 'KC9GHZ', 420864)])
def test_our_own_keyed_connect_requests_read_back_at_offset_zero(stem, bw, callee, start):
    """Our gateway arm taps hold the connect requests we keyed, at the sample
    the arm log gives, to a logged callee: read back from the air, each is the
    built-in keying at offset 0, so the reader and the model agree."""
    from hfmodem.tests.evidence import LOGS, require_input
    recording = require_input(LOGS / 'onair' / f'{stem}.wav')
    kind = f'CR{bw}'
    model = r.control_tones(kind, np.arange(r.OFFSETS), callee)[:, len(r.KEYED[kind].preamble):]
    reads = []
    for dt in np.arange(-.3, .31, .02):
        heard = np.array(r.handshake_tones(dict(kind='CR', bw=bw, recording=str(recording), t=start / 48000 + dt)))
        good = heard >= 0
        reads.append((good.sum(), np.sum(model[:, good] == heard[good], axis=1)))
    read, matches = max(reads, key=lambda v: v[1].max())
    assert read == 31 and matches[0] >= 28 and int(matches.argmax()) == 0


def test_parity_agreement_singles_out_the_true_head_among_its_class():
    from hfmodem.kestrel.coding import turbo as tb
    rng = np.random.default_rng(23)
    n = 120
    heads = [int(h) for h in rng.integers(0, 1 << 24, 40)]
    truth = heads[17]
    p1, middle = r.permutation(3 * n + 12, truth)
    p2, _ = r.permutation(n, middle)
    rows = []
    for _ in range(3):
        coded = tb.encode_r13(rng.integers(0, 2, n), np.asarray(p2[:n]))
        onair = coded[np.asarray(p1[:3 * n + 12])]
        flips = rng.random(len(onair)) < .03
        rows.append(np.where(onair ^ flips, -4., 4.) + rng.normal(0, .5, len(onair)))
    raw = np.array(rows)
    scores = {}
    for head in heads:
        q1, mid = r.permutation(3 * n + 12, head)
        q2, _ = r.permutation(n, mid)
        scores[head] = r.parity_agreement(raw, q1, q2, n)
    assert scores[truth] > .7 and max(v for h, v in scores.items() if h != truth) < .6
    assert sorted(scores, key=scores.get, reverse=True)[0] == truth


@pytest.mark.parametrize('admission', ['receive-only: no PTT/tx lines in host.jsonl or arm.log',
                                       'receiver sidecar: emulated:20261028T051045679088Z'])
def test_receive_only_admissions_are_independent_witnesses(admission):
    rows = [dict(crc_clean=1, source=dict(tx_exclusion=admission, utc=f'2026-10-28T05:1{i}:00+00:00'))
            for i in range(2)]
    assert r._trial_summary(rows)['independent_witnesses'] == 2
    tapped = [dict(row, source=dict(row['source'], tx_exclusion='native TX sample bounds')) for row in rows]
    assert r._trial_summary(tapped)['independent_witnesses'] == 0
