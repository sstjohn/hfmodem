# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

import logging

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.arq import phy
from hfmodem.kestrel.rx import varahf500
from hfmodem.kestrel.tx import varahf500_tx as tx500
from hfmodem.kestrel.vara import vara_arq as arq
from .bank_link import LEVELS, render
from .helpers import IO, copy


def partial(top=4, *, paired=True):
    """The built-in tables up to host level ``top`` at every bandwidth, with
    the PSK grid known only where the BW500 base level reads it (optionally only its first frame)."""
    records = {bw: [row if r < top else None for r, row in enumerate(rows)]
               for bw, rows in banks.BUILTIN.records.items()}
    res = np.zeros_like(banks.BUILTIN.psk_res)
    res[:2, :394 if paired else 393] = 128
    phase = np.where(res == 128, banks.BUILTIN.psk_phase, 255)
    return copy('partial', records=records, cq=[], psk_phase=phase, psk_res=res, grid480=None)


@pytest.mark.parametrize('bw,level', [(bw, lv) for bw, lv in LEVELS if lv > 4])
def test_uncovered_level_refused_both_ways(bw, level, caplog):
    bank = partial()
    with banks.using(bank):
        assert not bank.covers(bw, level)
        assert phy.tx_ceiling(bw) == phy.rx_ceiling(bw) == 4
        with pytest.raises(ValueError, match='absent'):
            render(bw, level)
        with pytest.raises(ValueError, match=f'TX BW{bw} level={level}: table bank partial covers up to level 4 at BW{bw};'):
            phy.render_level([], str(bw), level, None)
        with caplog.at_level(logging.WARNING):
            assert phy.decode_level(np.empty(0), str(bw), level) is None
            assert phy.decode_level(np.empty(0), str(bw), level) is None
    assert caplog.text.count(f'RX BW{bw} level={level}: table bank partial covers up to level 4 at BW{bw}; '
                             'name a description that covers it or run without one') == 1
    assert phy.tx_ceiling(bw) == phy.TX_CEILING[str(bw)]


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_station_refuses_before_key_up(bw):
    with banks.using(partial(3)):
        io = IO()
        station = arq.VaraStationHandshake(['W9SSJ'], io, bw=bw, high_speed=True)
        assert not station.originate('W1AW')
        assert not io.sent and not io.keys
        assert any(f'TX setup BW{bw} level=4: table bank partial covers up to level 3' in line for line in io.logs)
        with pytest.raises(ValueError, match='covers up to level 3'):
            station._key(True)
        assert not io.keys
        with pytest.raises(ValueError, match='TABLE_COVERAGE TX'):
            phy.render(b'', 0x82, bw)


@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_station_does_not_advertise_or_enter_an_uncovered_level(bw):
    with banks.using(partial()):
        station = arq.VaraStationHandshake(['W9SSJ'], IO(), bw=bw, high_speed=True)
        station._link_high_speed = True
        assert station._level_space() == (4, 4)
        assert station._level_keys() == (phy.level_key(bw, 4),)
        station._expect_level = 5
        assert station._read_levels() == ()
        before = station._rec500
        station._relevel(phy.level_key(bw, 5), 'peer request')
        assert station._rec500 == before
        assert any('level=5: table bank partial covers up to level 4' in line for line in station.io.logs)
        assert not station.io.keys
    station = arq.VaraStationHandshake(['W9SSJ'], IO(), bw=bw, high_speed=True)
    station._link_high_speed = True
    assert station._level_space()[1] == phy.TOP[bw]


def test_bw500_frame_advance_needs_its_phase_cells():
    with banks.using(partial(paired=False)):
        tx500.symbols(np.zeros(748, int), advance=0)
        assert varahf500._frame_gh({0: np.ones(500), 1: np.ones(500)}, 1) is None
        with pytest.raises(ValueError, match='frame advance 1.*not covered'):
            tx500.symbols(np.zeros(748, int), advance=1)


@pytest.mark.parametrize('advance', (1, 5))
def test_bw500_advanced_data_cell_reads_the_psk_grid(advance):
    symbols = []
    for value in (109, 126):
        psk = np.where(banks.BUILTIN.psk_known, banks.BUILTIN.psk_phase, 0)
        psk[0, 392 + advance] = value
        with banks.using(copy(psk_phase=psk, psk_res=np.full_like(psk, 128), grid480=None)):
            assert (0, 392) in varahf500.frame_cells(advance)
            symbols.append(tx500.symbols(np.zeros(748, int), advance=advance)[0])
    column = tx500.C0 + 392
    assert abs(symbols[0][column]) == pytest.approx(tx500.OUT_SCALE)
    assert symbols[1][column] / symbols[0][column] == pytest.approx(np.exp(-2j * np.pi * 17 / 128))


def test_a_keygen_bank_of_one_bandwidth_refuses_the_others_before_key_up():
    bank = banks.Bank.from_generator('net', 'xara-keygen-v1', dict(name='NET-7', parts=['tables-500', 'psk', 'ofdm', 'seed-offset']))
    assert bank.ceiling(500) == 13 and bank.ceiling(2300) == bank.ceiling(2750) == 0
    with banks.using(bank):
        io = IO()
        station = arq.VaraStationHandshake(['W9SSJ'], io, bw='2300', high_speed=True)
        assert not station.originate('W1AW') and not io.keys
        assert any('TABLE_COVERAGE TX' in line and 'covers up to level 0 at BW2300' in line for line in io.logs)


def test_a_narrowed_vb6_rnd_description_holds_the_ceiling():
    bank = banks.Bank.from_generator('narrow', 'vb6-rnd', banks.BUILTIN.generator, coverage={'500': '0-2', '2300': '', '2750': '', 'cq': 0})
    with banks.using(bank):
        assert phy.tx_ceiling('500') == phy.rx_ceiling('500') == 3
        with pytest.raises(ValueError, match='covers up to level 3 at BW500'):
            phy.render_level([], '500', 4, None)


def test_a_builtin_description_covers_every_level_the_builtin_bank_keys():
    bank = banks.Bank.from_generator('builtin', 'vb6-rnd', banks.BUILTIN.generator, control_carry='fixed-50')
    for bw, level in LEVELS:
        assert bank.covers(bw, level) == banks.BUILTIN.covers(bw, level)
    assert all(bank.ceiling(bw) == banks.BUILTIN.ceiling(bw) for bw in (500, 2300, 2750))


def test_bw500_base_only_bank_refuses_session_before_key_up():
    bank = partial(paired=False)
    assert bank.record(500, 3) is not None  # Still usable for offline recovery.
    assert not bank.covers(500, 4)
    assert bank.ceiling(500) == 3
    with banks.using(bank):
        io = IO()
        station = arq.VaraStationHandshake(['W9SSJ'], io, bw='500', high_speed=False)
        assert not station.originate('W1AW')
        assert not io.keys and not io.sent


def test_bw500_paired_coverage_accepts_explicit_zero_cells():
    bank = partial(paired=False)
    keyed = bank.grid480_keyed.copy()
    keyed[:, 393] = False
    bank = bank.replace(grid480=keyed)
    assert bank.covers(500, 4) and bank.ceiling(500) == 4
    with banks.using(bank):
        tx500.symbols(np.zeros(748, int), advance=1)
