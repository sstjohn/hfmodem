# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Built-in bank descriptions preserve keyed content, round-trip in both
supported flavors, and render the built-in reference audio."""
import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import flavors
from hfmodem.kestrel.banks.bank import BANDWIDTHS, layouts
from hfmodem.kestrel.coding import turbo
from hfmodem.kestrel.rx import cq, tablegen as tg, varahf500, varahf2300, varaofdm, varatone
from hfmodem.kestrel.vara import vara_frames as vf
from .helpers import equal
from .test_builtin_identity import GOLDEN, RENDERS, audio_digest, control_tones, digest

BUILTIN = banks.BUILTIN
IMPLEMENTED = [(bw, r) for bw in BANDWIDTHS for r in range(len(tg._SPECS[f'bw{bw}']))]


def plain():
    """A described bank holding the built-in bank's content."""
    return banks.Bank('plain', BUILTIN.records, BUILTIN.cq_readings, BUILTIN.ofdm_phase, BUILTIN.psk_phase,
                      ofdm_res=BUILTIN.ofdm_res, psk_res=BUILTIN.psk_res, whitener=BUILTIN.whitener,
                      control_offset=BUILTIN.control_offset, control_carry=BUILTIN.control_carry,
                      call_key=BUILTIN.call_key, headers=BUILTIN.headers, grid480=BUILTIN.grid480_keyed)


@pytest.fixture(scope='module')
def described(tmp_path_factory):
    root = tmp_path_factory.mktemp('described')
    banks.write(BUILTIN, root / 'vb6-rnd')
    rnd = banks.load(root / 'vb6-rnd')
    banks.write(rnd, root / 'tables', tables=True)
    return {'plain': plain(), 'vb6-rnd': rnd, 'tables': banks.load(root / 'tables'), 'root': root}


def accessors():
    calls = ('W9SSJ', 'N5YYF', 'VK3XYZ')
    out = dict(whitener=tg.whitener(), scramble=tg.scramble(), grid480=tg.grid480(),
               grid480_k=tg._grid480_k(), grid=varatone.grid(13),
               rows=[tg.grid_row(b) for b in range(13)], cq=cq.tables(), il=turbo.interleaver(368),
               headers={kind: vf.broadcast_header(kind) for kind in banks.bank.HEADER_KINDS},
               control={bw: [vf.handshake_tones(call, vf.connect_request(bw)) for call in calls]
                        for bw in map(str, BANDWIDTHS)})
    for bw, r in IMPLEMENTED:
        out[f'il-{bw}-{r}'] = [tg.interleaver(f'bw{bw}', stage, r) for stage in (1, 2)]
        kind = layouts()[bw][r].kind
        if kind == 'psk':
            out[f'pilots-{bw}-{r}'] = tg.tone_pilots(f'bw{bw}', r)
        elif kind != 'fsk':
            out[f'gaps-{bw}-{r}'] = tg.gap_cells(f'bw{bw}', r)
        elif bw == 500:
            out[f'alloc-{bw}-{r}'] = (tg.bw500_alloc(r), tg.bw500_map2(r), tg.bw500_ref_cols(r))
    for rec in varatone.ROWS.values():
        out[f'tone-{rec.bw}-{rec.level}'] = (varatone._perms(rec), varatone.data_symbols(rec))
    for rec in varaofdm.ROWS.values():
        out[f'ofdm-{rec.bw}-{rec.level}'] = (rec.perms, rec.scramble, rec.gap_cells)
    out['bw500'] = varahf500._load()[1:3]
    out['bw2300'] = [(varahf2300.chan_perm(lv), varahf2300.turbo_perm(lv)) for lv in varahf2300.RECORDS]
    return out


def test_content_is_what_is_keyed():
    expected = accessors()
    with banks.using(plain()):
        equal(accessors(), expected)


def test_psk_content_is_the_measured_rows():
    for b in range(13):
        row = np.asarray(tg.grid_row(b))
        known = np.flatnonzero(BUILTIN.psk_known[b])
        assert known.tolist() == list(range(len(row)))
        equal(BUILTIN.psk_phase[b, :len(row)], row)
        assert np.all(BUILTIN.psk_res[b, len(row):] == 0)


def test_the_reference_and_the_tone_rows_are_two_keyed_grids():
    # The BW500 base level's reference keys the 786 measured cells and zero
    # elsewhere; the tone family reads rows 0 and 1 whole, one column further.
    tone = {471 * b + c for b in (0, 1) for c in range(len(tg.grid_row(b)))}
    reference = set(np.flatnonzero(tg.grid480()).tolist())
    assert tone - reference == {393, 864} and not reference - tone
    with banks.using(plain()):
        assert set(np.flatnonzero(tg.grid480()).tolist()) == reference
    assert BUILTIN.grid480_keyed.sum() == 786


@pytest.mark.parametrize('flavor', ('vb6-rnd', 'tables'))
def test_a_description_round_trips_to_the_builtin_digest(described, flavor):
    assert described[flavor].digest == BUILTIN.digest == described['plain'].digest
    assert described[flavor] != BUILTIN


def test_expansion_is_byte_identical_on_a_second_run(described, tmp_path):
    banks.write(described['vb6-rnd'], tmp_path / 'again', tables=True)
    first, second = described['root'] / 'tables', tmp_path / 'again'
    names = sorted(p.name for p in first.iterdir())
    assert names == sorted(p.name for p in second.iterdir())
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_row_constants_reproduce_the_measured_rows():
    generator = flavors.builtin_generator()
    assert set(generator['row_add']) == {'psk'} and set(generator['known']) == {'psk'}
    drawn = flavors.expand('vb6-rnd', generator)
    equal(drawn.psk, BUILTIN.psk_phase)
    equal(drawn.psk_res, BUILTIN.psk_res)


# The renders where the drawn PSK rows, the measured rows and the reference grid part.
DIVERGENT = ('bw500-L4', 'ui4', 'bw2300-L5', 'bw2300-L6', 'bw2300-L9')


@pytest.mark.parametrize('flavor', ('plain', 'vb6-rnd', 'tables'))
@pytest.mark.parametrize('name', RENDERS)
def test_rendered_audio(described, flavor, name):
    with banks.using(described[flavor]):
        assert audio_digest(RENDERS[name]()) == GOLDEN[name]


@pytest.mark.parametrize('flavor', ('vb6-rnd', 'tables'))
@pytest.mark.parametrize('name', DIVERGENT)
def test_the_divergent_levels_key_the_goldens(described, flavor, name):
    with banks.using(described[flavor]):
        assert audio_digest(RENDERS[name]()) == GOLDEN[name]


@pytest.mark.parametrize('flavor', ('plain', 'vb6-rnd', 'tables'))
@pytest.mark.parametrize('bw', ('500', '2300', '2750'))
def test_control_tones(described, flavor, bw):
    with banks.using(described[flavor]):
        assert digest(control_tones(bw)) == GOLDEN[f'tones-bw{bw}']


def test_keygen_cannot_describe_the_builtin_bank():
    with pytest.raises(ValueError, match='control.carry'):
        banks.Bank.from_generator('builtin', 'xara-keygen-v1', dict(name='X', parts=['psk', 'ofdm', 'seed-offset']),
                                  coverage={'500': '', '2300': '', '2750': '', 'cq': 0}, control_carry='fixed-50')


@pytest.mark.parametrize('flavor', ('plain', 'vb6-rnd', 'tables'))
def test_description_reference_rejects_changed_block(described, flavor):
    # WHY: shared 1e-9 policy clears libm/SIMD last bits, not signal changes.
    with banks.using(described[flavor]):
        audio = np.asarray(RENDERS['bw500-L1']()).copy()
    at = int(np.argmax(np.abs(audio)))
    audio[max(0, at - 24):at + 24] *= 1.001
    with pytest.raises(AssertionError):
        assert audio_digest(audio) == GOLDEN['bw500-L1']
