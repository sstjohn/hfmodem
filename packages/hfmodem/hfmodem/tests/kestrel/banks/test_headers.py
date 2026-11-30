# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import recover as r
from hfmodem.kestrel.rx import cq_stream
from hfmodem.kestrel.tx import beacon as txbeacon, cq as txcq
from hfmodem.kestrel.vara import vara_frames as vf
from hfmodem.kestrel.vara.vara_mfsk import synth_tones
from .helpers import copy
from .test_control_seeds import HEADER_SEEDS

NAMES = dict(zip(r.HEADER_KINDS, HEADER_SEEDS))


def builtin_state(kind):
    return r.header_state(banks.BUILTIN.header(kind).tolist(), errors=0)


def heard_state(kind, offset):
    """The state a bank shifting every header seed by ``offset`` keys ``kind`` from."""
    return vf.seed_state(int(r._builtin_seeds(kind)[0]) + offset)


def frames(kind, state, count, rng, wrong=4):
    out = []
    for _ in range(count):
        tones = np.array(r.header_literal(state))
        at = rng.choice(np.arange(1, 32), wrong, replace=False)
        tones[at] = 50 + 2 * ((tones[at] - 50) // 2 + rng.integers(1, 14, wrong)) % 28
        out.append(dict(kind='header', family=kind, tones=[None if i == at[0] else int(t) for i, t in enumerate(tones)]))
    return out


@pytest.mark.parametrize('kind', r.HEADER_KINDS)
def test_header_seeds_are_the_exhaustive_search(kind):
    state = builtin_state(kind)
    assert r.header_literal(state) == tuple(banks.BUILTIN.header(kind).tolist())
    assert tuple(r.header_seeds(state, 2**26)) == HEADER_SEEDS[NAMES[kind]]
    seeds = r._builtin_seeds(kind)
    assert np.all(np.diff(seeds) > 0) and seeds[-1] < r.HEADER_SEEDS
    assert {vf.seed_state(int(x)) for x in seeds} == {state}


def test_a_header_decodes_within_its_error_bound():
    rng = np.random.default_rng(7)
    state = builtin_state('cq')
    tones = np.array(r.header_literal(state))
    at = rng.choice(np.arange(1, 32), 11, replace=False)
    tones[at] = np.where(tones[at] == 76, 50, tones[at] + 2)
    near = tones.tolist()
    near[at[0]] = near[at[1]] = None
    assert r.header_state([*near[:at[2]], r.header_literal(state)[at[2]], *near[at[2] + 1:]]) == state
    assert r.header_state(near) is None
    assert r.header_state([74, *rng.choice(sorted(banks.bank.HEADER_TONES - {74}), 31).tolist()]) is None
    with pytest.raises(ValueError):
        r.header_state(near[:31])


def test_a_kind_takes_its_one_heard_state_and_two_leave_it_open():
    rng = np.random.default_rng(11)
    cq_state, beacon_state = builtin_state('cq'), builtin_state('beacon')
    observations = [*frames('cq', cq_state, 3, rng), *frames('cq', beacon_state, 1, rng),
                    *frames('beacon', beacon_state, 4, rng), *frames('ui4', builtin_state('ui4'), 1, rng),
                    dict(kind='header', family=None, tones=list(r.header_literal(cq_state))),
                    dict(kind='header', family='beacon', tones=[74] + [None] * 31)]
    states, evidence = r.heard_headers(observations)
    assert states == {'beacon': beacon_state}
    assert evidence['cq'] == dict(frames=4, undecoded=0, states=2,
                                  conflict={str(s): n for s, n in sorted({cq_state: 3, beacon_state: 1}.items())})
    assert evidence['beacon'] == dict(frames=5, undecoded=1, states=1, support=4)
    assert evidence['ui4'] == dict(frames=1, undecoded=0, states=1)


def test_a_conflicted_kind_is_neither_measured_nor_predicted():
    rng = np.random.default_rng(13)
    observations = [*frames('cq', heard_state('cq', 0), 2, rng), *frames('beacon', heard_state('beacon', 0), 2, rng)]
    literals, _ = r.recover_headers(observations)
    assert set(literals) == set(r.HEADER_KINDS)
    observations += frames('ui1', heard_state('ui1', 0), 2, rng) + frames('ui1', heard_state('ui1', 777), 2, rng)
    literals, evidence = r.recover_headers(observations)
    assert set(literals) == {'cq', 'beacon', 'ui4'} and len(evidence['frames']['ui1']['conflict']) == 2


def test_a_state_split_evenly_between_kinds_belongs_to_neither():
    rng = np.random.default_rng(3)
    state = builtin_state('cq')
    states, _ = r.heard_headers([*frames('cq', state, 2, rng), *frames('beacon', state, 2, rng)])
    assert states == {}


@pytest.mark.parametrize('offset', (0, 32768))
def test_an_offset_of_whole_seed_blocks_predicts_every_unheard_kind(offset):
    literals, offsets = r.predict_headers({k: heard_state(k, offset) for k in ('cq', 'beacon')})
    assert offsets == [offset]
    assert {k: v[1] for k, v in literals.items()} == dict(cq='measured', beacon='measured',
                                                         ui1='generated', ui4='generated')
    for kind in r.HEADER_KINDS:
        expected = {r.header_literal(vf.seed_state(int(x) + offset)) for x in r._builtin_seeds(kind)}
        assert expected == {literals[kind][0]}
        if offset == 0:
            assert literals[kind][0] == tuple(banks.BUILTIN.header(kind).tolist())


@pytest.mark.parametrize('offset', (777, 41327, 65535))
def test_any_other_offset_is_found_and_unheard_kinds_are_refused(offset):
    literals, offsets = r.predict_headers({k: heard_state(k, offset) for k in ('cq', 'beacon')})
    assert offsets == [offset]
    assert {k: v[1] for k, v in literals.items()} == dict(cq='measured', beacon='measured')
    assert literals['cq'][0] == r.header_literal(heard_state('cq', offset))


@pytest.mark.parametrize('offset', (0, 41327))
def test_one_heard_kind_leaves_the_offset_open(offset):
    literals, offsets = r.predict_headers({'cq': heard_state('cq', offset)})
    assert offset in offsets and len(offsets) > 1
    assert set(literals) == {'cq'}


def test_nothing_heard_carries_nothing():
    assert r.predict_headers({}) == ({}, None)
    literals, evidence = r.recover_headers([])
    assert literals == {} and evidence['kinds'] == {} and evidence['offset_count'] is None


def test_recovered_headers_carry_provenance_and_evidence():
    rng = np.random.default_rng(5)
    observations = [*frames('cq', heard_state('cq', 41327), 2, rng),
                    *frames('ui1', heard_state('ui1', 41327), 3, rng)]
    literals, evidence = r.recover_headers(observations)
    assert evidence['kinds'] == dict(cq='measured', ui1='measured')
    assert evidence['offsets'] == [41327] and evidence['offset_count'] == 1
    assert literals['ui1'][0] == r.header_literal(heard_state('ui1', 41327))


def shifted():
    return {kind: r.header_literal(vf._lcg(builtin_state(kind))) for kind in ('cq', 'beacon')}


def test_a_bank_keys_and_hears_only_the_headers_it_carries(tmp_path):
    headers = shifted()
    bank = copy(headers=headers, provenance={'cq-header': 'measured', 'beacon-header': 'generated'})
    assert bank.digest != copy().digest
    loaded = banks.load(banks.write(bank, tmp_path / 'bank', partial=True))
    assert loaded == bank and loaded.provenance == bank.provenance
    assert {k: tuple(v.tolist()) for k, v in loaded.headers.items()} == headers
    with banks.using(loaded):
        assert tuple(vf.broadcast_header('cq').tolist()) == headers['cq']
        with pytest.raises(ValueError, match='header ui1: not known under this bank'):
            vf.broadcast_header('ui1')
        audio = txcq.synth_cq('W9SSJ', 500)
        header = synth_tones(np.array(headers['cq']), amplitude=.5)
        assert np.array_equal(audio[:len(header)], header)
        beacon = txbeacon.synth_beacon('W9SSJ HEARD')
        detector = cq_stream.CQDetector()
    assert set(detector._headers) == {'cq', 'beacon'}
    audio = np.r_[np.zeros(4000), beacon, np.zeros(240000)]
    assert [m.text for m in detector.feed(audio)] == ['W9SSJ HEARD']
    assert not cq_stream.CQDetector().feed(audio)


def test_the_builtin_bank_keeps_its_measured_literals():
    for kind, literal in cq_stream.HEADERS.items():
        assert vf.broadcast_header(kind) is literal is banks.BUILTIN.header(kind)


@pytest.mark.parametrize('headers', ({'cq': [74] * 31}, {'cq': [50] * 32}, {'cq': [74] + [51] * 31},
                                     {'ui2': [74] * 32}))
def test_a_malformed_header_is_refused(headers):
    with pytest.raises(ValueError, match='header'):
        copy(headers=headers)


# --------------------------------------------------------------------------- #
# A header from a literal or from a base seed and the control offset.

def test_a_base_seed_draws_from_the_offset():
    base = int(r._builtin_seeds('cq')[0])
    bank = copy(control_offset=1000, header_seeds={'cq': base - 1000})
    assert bank.header('cq').tolist() == banks.BUILTIN.header('cq').tolist()
    moved = copy(control_offset=1001, header_seeds={'cq': base - 1000})
    assert moved.header('cq').tolist() == list(r.header_literal(vf.seed_state(base + 1)))
    assert moved.digest != bank.digest
    assert copy(control_offset=1000, headers={'cq': bank.header('cq')}).digest == bank.digest


def test_a_literal_and_a_base_seed_must_agree():
    base = int(r._builtin_seeds('cq')[0])
    literal = banks.BUILTIN.header('cq')
    assert copy(headers={'cq': literal}, header_seeds={'cq': base}).header('cq').tolist() == literal.tolist()
    with pytest.raises(ValueError, match='header cq: the literal and the base seed .* disagree'):
        copy(headers={'cq': literal}, header_seeds={'cq': base + 1})
    with pytest.raises(ValueError, match='header_seeds'):
        copy(header_seeds={'qso': base})


def test_a_kind_with_neither_is_absent():
    bank = copy(headers={'beacon': banks.BUILTIN.header('beacon')})
    assert set(bank.headers) == {'beacon'}
    with banks.using(bank), pytest.raises(banks.Undecodable, match='header cq: not known'):
        vf.broadcast_header('cq')


def test_header_seeds_round_trip(tmp_path):
    base = int(r._builtin_seeds('ui1')[0])
    bank = copy(control_offset=7, header_seeds={'ui1': base})
    path = banks.write(bank, tmp_path / 'bank')
    text = (path / 'bank.toml').read_text()
    assert '[control.header_seeds]' in text and '[headers]' not in text
    loaded = banks.load(path)
    assert loaded == bank and dict(loaded.header_seeds) == {'ui1': base}


def test_a_keygen_bank_without_headers_links_and_refuses_cq():
    from .helpers import loopback
    bank = banks.Bank.from_generator('net', 'xara-keygen-v1', dict(name='NET-7', parts=['tables-2300', 'psk', 'ofdm', 'seed-offset']),
                                     coverage={'500': '', '2300': '0-3', '2750': '', 'cq': 0})
    assert not bank.headers
    caller, responder = loopback(bank, bank)
    assert caller.state == responder.state == 'CONNECTED'
    with banks.using(bank):
        for synth in (lambda: txcq.synth_cq('W9SSJ', 2300), lambda: txbeacon.synth_beacon('W9SSJ')):
            with pytest.raises(ValueError, match='not known under this bank'):
                synth()


@pytest.mark.parametrize('kind', ('cq', 'beacon', 'ui1', 'ui4'))
def test_stream_skips_header_without_body(kind):
    records = {bw: [None] * len(rows) for bw, rows in banks.BUILTIN.records.items()}
    bank = copy(records=records, cq=[], headers={kind: cq_stream.HEADERS[kind]})
    with banks.using(bank):
        detector = cq_stream.CQDetector()
    assert kind not in detector._headers
    audio = np.r_[np.zeros(4800), synth_tones(cq_stream.HEADERS[kind]), np.zeros(400000)]
    assert detector.feed(audio) == []
    assert detector.turbo_attempts == 0


@pytest.mark.parametrize('reading', (0, 1))
@pytest.mark.parametrize('different_references', (False, True))
def test_stream_decodes_unsettled_cq_readings(reading, different_references):
    from .test_bank import two_readings

    readings = two_readings()
    if different_references:
        from hfmodem.kestrel.banks.bank import tables_to_other
        place, perm, _ = readings[1]
        tables = dict(copy(cq=[readings[1]]).cq_tables)
        tables['reference_classes'] = (tables['reference_classes'] + 1) % 8
        readings = readings[0], (place, perm, tables_to_other(500, 14, tables))
    headers = {'cq': cq_stream.HEADERS['cq']}
    with banks.using(copy(cq=[readings[reading]], headers=headers)):
        audio = txcq.synth_cq('W9SSJ', 500)
    with banks.using(copy(cq=readings, headers=headers)):
        detector = cq_stream.CQDetector()
    results = detector.feed(np.r_[np.zeros(4800), audio, np.zeros(240000)])
    assert [result.call for result in results] == ['W9SSJ']
