# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""``xara-keygen-v1`` expands to what an independent scalar reference, written
from the flavor's description alone, draws. This is the proof of a keygen
bank's expansion."""
import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import flavors
from hfmodem.kestrel.banks.bank import CQ_SLOT, layouts, tables_to_other
from . import keygen_reference as scalar

NAMES = ('NET-7', 'net-7', 'a', 'club.net_2', 'Z' * 64)
REQUIRED = ['psk', 'ofdm', 'seed-offset']


def expansion(name, *tables):
    return flavors.expand('xara-keygen-v1', dict(name=name, parts=[*tables, *REQUIRED]),
                          draw=frozenset(int(t.split('-')[1]) for t in tables))


def test_the_hashes_hold_their_published_check_values():
    for h in (scalar.fnv1a64, flavors.fnv1a64):
        assert (h(b''), h(b'a'), h(b'foobar')) == (0xCBF29CE484222325, 0xAF63DC4C8601EC8C, 0x85944171F73967E8)
    stream = scalar.SplitMix64(1234567)
    assert [stream.next() for _ in range(5)] == [6457827717110365317, 3203168211198807973, 9817491932198370423,
                                                 4593380528125082431, 16408922859458223821]
    assert scalar.SplitMix64(0).next() == 0xE220A8397B1DCDAF


@pytest.mark.parametrize('name', NAMES)
def test_part_seeds_and_first_draws(name):
    for part in flavors.KEYGEN_PARTS:
        seed = flavors.part_seed(part, name)
        assert seed == scalar.part_seed(part, name)
        reference = scalar.SplitMix64(seed)
        assert flavors.SplitMixStream(seed).take(32, 129).tolist() == [reference.draw(129) for _ in range(32)]


def test_the_name_is_hashed_byte_exact():
    assert flavors.part_seed('psk', 'NET-7') != flavors.part_seed('psk', 'net-7')


@pytest.mark.parametrize('name', NAMES)
def test_phase_grids_and_offset(name):
    drawn = expansion(name)
    for part in ('psk', 'ofdm'):
        np.testing.assert_array_equal(getattr(drawn, part), scalar.phase(name, part))
        assert np.all(getattr(drawn, f'{part}_res') == 128)
    assert drawn.derived['seed_offset'] == scalar.seed_offset(name)
    bank = banks.Bank.from_generator(name, 'xara-keygen-v1', dict(name=name, parts=REQUIRED))
    assert bank.control_offset == scalar.seed_offset(name) and bank.control_carry == 'whole-seed'
    assert not any(bank.records[bw][r] for bw in bank.records for r in range(17)) and not bank.cq_readings


def compare_tables(name, bw):
    drawn = expansion(name, f'tables-{bw}')
    for r, (chan, turbo, placement) in enumerate(scalar.tables(name, bw, layouts()[bw])):
        record = drawn.cq[0] if (bw, r) == (500, CQ_SLOT) else drawn.records[bw][r]
        np.testing.assert_array_equal(record[0], chan)
        np.testing.assert_array_equal(record[1], turbo)
        np.testing.assert_array_equal(record[2], tables_to_other(bw, r, placement))


@pytest.mark.parametrize('name', NAMES[:3])
def test_tables_500(name):
    compare_tables(name, 500)


@pytest.mark.slow
@pytest.mark.parametrize('bw', (2300, 2750))
def test_wide_tables(bw):
    compare_tables('NET-7', bw)
