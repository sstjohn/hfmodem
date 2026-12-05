# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A named keying is found among a declared space of names from rendered
audio, and only where heard frames decode CRC-clean under it."""
from fractions import Fraction
from math import comb
import sys

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import flavors, named, observe, recover
from .bank_link import render

HEX = '0123456789abcdef'
NAME = 'net-5c3'


def test_a_space_lists_its_names_and_their_seeds_in_order():
    space = named.NameSpace('rt-', HEX, 5)
    assert (space.size, space.name(0), space.name(0xa07f1)) == (16 ** 5, 'rt-00000', 'rt-a07f1')
    seeds = np.concatenate([s for _, s in space.seeds('psk')])
    assert [first for first, _ in space.seeds('psk')] == list(range(0, space.size, 1 << 16))
    for index in (0, 1, 0xffff, 0x10000, 0xa07f1, space.size - 1):
        assert int(seeds[index]) == flavors.part_seed('psk', space.name(index))


@pytest.mark.parametrize('prefix, alphabet, length', (('rt-', HEX, 0), ('rt-', 'aa', 2), ('rt/', HEX, 2),
                                                       ('rt-', 'a b', 2), ('x' * 60, HEX, 5)))
def test_a_space_holds_only_keying_names(prefix, alphabet, length):
    with pytest.raises(ValueError):
        named.NameSpace(prefix, alphabet, length)


@pytest.fixture(scope='module')
def heard():
    tx = banks.Bank.from_generator(NAME, 'xara-keygen-v1', dict(name=NAME, parts=list(flavors.KEYGEN_PARTS)))
    rows = []
    with banks.using(tx):
        for ordinal, (bw, level, kind) in enumerate(
                ((2300, 6, 'tone'), (2300, 4, 'index'), (500, 3, 'index'))):
            _, audio = render(bw, level)
            audio = np.r_[np.zeros(24000), audio, np.zeros(48000)]
            frames = (observe._phase_frames(audio, bw, {'tone'}) if kind == 'tone' else
                      observe._frames(audio, bw, observe.THRESHOLD))
            for start, stop, items in frames:
                for item in items:
                    item.pop('_analysis_window', None)
                    item['source'] = dict(path=f'{bw}-{level}', start=int(start), stop=int(stop), rate=48000,
                                          audio=audio, utc=f'2026-12-01T00:{ordinal:02d}:00+00:00')
                    rows.append(item)
    return tx, rows


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(recover, '_audio_window',
                        lambda frame, margin=.5: (frame['source']['audio'], frame['source']['start']))


def test_the_name_is_recovered_with_every_table(heard, windows):
    tx, rows = heard
    bank, evidence = named.recover(named.NameSpace('net-', HEX, 3), rows)
    assert (evidence['status'], evidence['name']) == ('pinned', NAME)
    assert 'net-' in evidence['assumes'] and '4096 names' in evidence['assumes']
    assert len(evidence['confirmation'][NAME]) >= named.CLEAN_FRAMES
    assert bank == tx


def test_a_space_without_the_name_recovers_nothing(heard, windows):
    _, rows = heard
    bank, evidence = named.recover(named.NameSpace('nets-', HEX, 3), rows)
    assert bank is None and evidence['status'] == 'unresolved' and 'no name' in evidence['reason']


def test_a_row_alone_accepts_no_name(heard, windows):
    _, rows = heard
    bank, evidence = named.recover(named.NameSpace('net-', HEX, 3), [r for r in rows if r['kind'] == 'tone'][:1])
    assert bank is None and evidence['sweeps'][0]['names'] == [NAME] and 'CRC-clean' in evidence['reason']


def clean_row(path='a', start=0, stop=10, word='01', utc=None):
    return dict(source=dict(path=path, start=start, stop=stop, rate=10, utc=utc),
                crc_clean=1, kind='index', bw=500, payload_hex=[word])


def test_duplicate_recordings_and_replayed_crc_words_count_once():
    rows = [clean_row(path=p, start=i * 20, stop=i * 20 + 10)
            for i, p in enumerate(('a', 'b', 'c'))]
    assert len(named._transmissions(rows)) == 1


def test_nested_and_bridging_intervals_merge_the_complete_union():
    rows = [clean_row(start=0, stop=100), clean_row(start=10, stop=20, word='02'),
            clean_row(start=90, stop=110, word='03'), clean_row(start=105, stop=120, word='04'),
            clean_row(start=120, stop=130, word='05')]
    result = named._transmissions(rows)
    assert [(r['start'], r['stop']) for r in result] == [(0, 120), (120, 130)]
    assert len(result[0]['sources']) == 4


def test_same_utc_transmission_across_receivers_counts_once_even_with_different_reads():
    rows = [clean_row(path='a', start=100, stop=130, utc='2026-12-01T00:00:00Z'),
            clean_row(path='b', start=0, stop=20, word='02', utc='2026-12-01T00:00:02Z'),
            clean_row(path='c', word='03', utc='2026-12-01T00:00:10Z')]
    result = named._transmissions(rows)
    assert len(result) == 2 and len(result[0]['sources']) == 2


def test_unaligned_recordings_cannot_supply_additional_independent_transmissions():
    rows = [clean_row(path='a'), clean_row(path='b', word='02'),
            clean_row(path='b', start=10, stop=20, word='03')]
    assert len(named._transmissions(rows)) == 2
    assert named._transmissions([dict(clean_row(), payload_hex=[])]) == []


@pytest.fixture
def candidate_search(monkeypatch):
    readings = [dict(row=r, modulus=32, cells=[(c, 0) for c in range(28)], offsets=[0], source={})
                for r in range(2)]
    monkeypatch.setattr(named, 'tone_rows', lambda _: readings)
    monkeypatch.setattr(named, 'matching', lambda space, row, cells, modulus: [row])
    monkeypatch.setattr(named, '_reproduces', lambda *args: True)
    return named.NameSpace('test-', 'ab', 1)


def test_a_failed_first_candidate_does_not_hide_a_later_confirmed_name(candidate_search, monkeypatch):
    calls = []

    def trial(bank, frames):
        calls.append(bank.revision)
        return dict(rows=[] if bank.revision == 'test-a' else
                    [clean_row(), clean_row(start=10, stop=20, word='02')])

    monkeypatch.setattr(recover, 'confirmation_trial', trial)
    bank, evidence = named.recover(candidate_search, [])
    assert bank.revision == 'test-b' and evidence['confirmed_names'] == ['test-b']
    assert calls == ['test-a', 'test-b'] and len(evidence['sweeps']) == 2


def test_competing_confirmed_names_are_all_reported_as_ambiguous(candidate_search, monkeypatch):
    monkeypatch.setattr(recover, 'confirmation_trial', lambda *args:
                        dict(rows=[clean_row(), clean_row(start=10, stop=20, word='02')]))
    bank, evidence = named.recover(candidate_search, [])
    assert bank is None and evidence['status'] == 'ambiguous' and evidence['name'] is None
    assert evidence['confirmed_names'] == ['test-a', 'test-b']
    assert set(evidence['confirmation']) == {'test-a', 'test-b'}


def test_a_duplicate_confirmation_cannot_pin_a_candidate(candidate_search, monkeypatch):
    monkeypatch.setattr(recover, 'confirmation_trial', lambda *args:
                        dict(rows=[clean_row(path='a'), clean_row(path='b')]))
    bank, evidence = named.recover(candidate_search, [])
    assert bank is None and not evidence['confirmed_names']
    assert all(len(rows) == 1 for rows in evidence['confirmation'].values())


def test_each_candidate_is_decoded_only_once_across_readings(candidate_search, monkeypatch):
    monkeypatch.setattr(named, 'matching', lambda *args: [0])
    calls = []
    monkeypatch.setattr(recover, 'confirmation_trial', lambda *args: calls.append(args) or dict(rows=[]))
    named.recover(candidate_search, [])
    assert len(calls) == 1


def test_crc_budget_counts_decoder_iterations_and_restores_bank_and_profiler(monkeypatch):
    from hfmodem.kestrel.coding.crc import crc16_genibus

    def trial(bank, frames):
        with banks.using(bank):
            for _ in range(4):
                crc16_genibus(b'trial')
        pytest.fail('the fourth CRC call must exhaust the budget')

    monkeypatch.setattr(recover, 'confirmation_trial', trial)
    previous = sys.getprofile()
    bank = banks.Bank.from_generator(NAME, 'xara-keygen-v1', dict(name=NAME, parts=list(flavors.KEYGEN_PARTS)))
    result = named._confirmation_trial(bank, [], 3)
    assert result == dict(rows=[], crc_trials=3, budget_exceeded=True)
    assert sys.getprofile() is previous and banks.current() is banks.BUILTIN


def test_trial_bound_accounts_for_modulo_bias_all_searches_and_crc_choices():
    space = named.NameSpace('net-', HEX, 8)
    readings = [(dict(modulus=32), 0)] * 6
    result = named._false_match(space, readings, named.CRC_TRIALS)
    q = 5 * Fraction(((1 << 64) + 128) // 129, 1 << 64)
    k = result['required_transmissions']
    bound = space.size * 6 * q ** 13 * Fraction(comb(named.CRC_TRIALS, k), 1 << (16 * k))
    weaker = space.size * 6 * q ** 13 * Fraction(comb(named.CRC_TRIALS, k - 1), 1 << (16 * (k - 1)))
    assert q > Fraction(1, 32) and bound <= named.FALSE_MATCH < weaker
    assert result['bound'] == float(bound) and result['search_trials'] == 6 * 2 ** 32
    assert k > named.CLEAN_FRAMES
    assert named._false_match(space, readings * 2, named.CRC_TRIALS)['bound'] <= float(named.FALSE_MATCH)


def test_large_search_requires_the_calculated_number_of_transmissions(candidate_search, monkeypatch):
    monkeypatch.setattr(recover, 'confirmation_trial', lambda *args:
                        dict(rows=[clean_row(), clean_row(start=10, stop=20, word='02')]))
    bank, evidence = named.recover(named.NameSpace('net-', HEX, 8), [])
    assert evidence['false_match']['required_transmissions'] > 2
    assert bank is None and evidence['confirmed_names'] == []


def test_offsets_with_too_few_cells_are_not_used_in_the_probability_bound(candidate_search, monkeypatch):
    readings = [dict(row=0, modulus=32, cells=[(c, 0) for c in range(28)], offsets=[470], source={})]
    monkeypatch.setattr(named, 'tone_rows', lambda _: readings)
    bank, evidence = named.recover(candidate_search, [])
    assert bank is None and not evidence['sweeps']
    assert evidence['false_match']['search_trials'] == 0


def test_naive_timestamps_cannot_establish_independence_across_paths():
    rows = [clean_row(path='a', utc='2026-12-01T00:00:00'),
            clean_row(path='b', word='02', utc='2026-12-01T00:01:00')]
    assert len(named._transmissions(rows)) == 1
