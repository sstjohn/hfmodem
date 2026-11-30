# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""A description proves itself: every vector kind passes under the bank it
was taken from and refuses the load once one constant moves."""
from hashlib import sha256

import numpy as np
import pytest
from scipy.io import wavfile

from hfhost.config import ConfigError
from hfmodem.kestrel import banks
from hfmodem.kestrel.banks import vectors
from hfmodem.kestrel.banks.bank import _toml
from hfmodem.kestrel.host import table_bank
from hfmodem.kestrel.rx import varahf500, varahf2300
from hfmodem.kestrel.tx import varahf500_tx, varahf2300_tx
from . import synthetic
from .bank_link import render
from .test_bank import manifest

def frame_vector(bank, bw, level):
    rng = np.random.default_rng(bw + level)
    with banks.using(bank):
        if bw == 500:
            frame = varahf500_tx.build_l3_frame(rng.bytes(varahf500.INDEX_RECORDS[level].payload), 0x82, level)
        else:
            rec = level - 1 + (100 if bw == 2750 else 0)
            frame = varahf2300_tx.build_frame(rng.bytes(varahf2300.payload_bytes(rec)), rec)
        bins = vectors.column_bins(frame, bw, level).tolist()
    return dict(kind='frame', bw=bw, level=level, payload=frame.hex(), bins=bins)


@pytest.fixture(scope='module')
def proven():
    """A synthetic bank with one vector of every kind, taken under itself."""
    bank = synthetic.bank(header_seeds={'cq': 4321})
    found = [synthetic.connect_vector(bank),
             dict(kind='header', header='cq', tones=bank.header('cq').tolist()),
             frame_vector(bank, 500, 1), frame_vector(bank, 2300, 1)]
    return bank.replace(vectors=found)


def test_every_kind_passes_under_its_bank(proven, tmp_path):
    loaded = banks.load(banks.write(proven, tmp_path / 'bank'))
    assert loaded == proven and [v['kind'] for v in loaded.vectors] == ['connect', 'header', 'frame', 'frame']
    assert loaded.unproven == ('500/psk', '500/ofdm', '2300/psk', '2300/ofdm', '2750/index', '2750/psk', '2750/ofdm')


def swapped(bank, bw, slot):
    records = {b: list(rows) for b, rows in bank.records.items()}
    chan, turbo, other = records[bw][slot]
    chan = chan[::-1]
    records[bw][slot] = chan, turbo, other
    return records


def flipped(bank):
    bits = bank.whitener.copy()
    bits[5] ^= 1
    return bits


@pytest.mark.parametrize('change,kind', [
    (lambda b: dict(control_offset=b.control_offset + 1), 'connect'),
    (lambda b: dict(records=swapped(b, 2300, 0)), 'frame'),
    (lambda b: dict(records=swapped(b, 500, 0)), 'frame'),
    (lambda b: dict(whitener=flipped(b)), 'frame'),
])
def test_one_constant_changed_fails_its_vector(proven, tmp_path, change, kind):
    moved = proven.replace(**change(proven))
    with pytest.raises(ValueError, match=rf'vector \d \({kind}\)'):
        vectors.check(moved, tmp_path)


def test_the_carry_moves_the_connect_vector(tmp_path):
    from itertools import product
    from hfmodem.kestrel.coding.crc import crc16_genibus
    from hfmodem.kestrel.vara import vara_frames as vf
    bank = synthetic.bank(control_offset=0)
    # The carries part where the request's seed crosses 2**15 and its crc plus 50 does not.
    off = vf.connect_request('500').seed_off
    calls = map(''.join, product('KW', '0123456789', *['ABCDEFGHIJKLMNOPQRSTUVWXYZ'] * 3))
    call = next(c for c in calls if (crc16_genibus(c.encode()) + off) >> 15 != (crc16_genibus(c.encode()) + 50) >> 15)
    moved = bank.replace(control_carry='fixed-50', vectors=[synthetic.connect_vector(bank, call)])
    with pytest.raises(ValueError, match=r'vector 1 \(connect\)'):
        vectors.check(moved, tmp_path)


def test_a_phase_row_moves_an_audio_vector(tmp_path):
    bank = synthetic.bank()
    with banks.using(bank):
        frame, audio = render(500, 5)
    (tmp_path / 'vectors').mkdir()
    wavfile.write(tmp_path / 'vectors' / 'l5.wav', 48000, np.round(audio * 30000 / np.abs(audio).max()).astype(np.int16))
    raw = (tmp_path / 'vectors' / 'l5.wav').read_bytes()
    vector = dict(kind='frame', bw=500, level=5, payload=frame.hex(), audio='vectors/l5.wav')
    heard = bank.replace(vectors=[vector], vector_files={'vectors/l5.wav': raw})
    loaded = banks.load(banks.write(heard, tmp_path / 'bank'))
    assert loaded.vector_files == {'vectors/l5.wav': raw}
    psk = bank.psk_phase.copy()
    psk[0] = (psk[0].astype(int) + np.arange(psk.shape[1]) * 37) % 128
    with pytest.raises(ValueError, match=r'vector 1 \(frame\): audio'):
        vectors.check(heard.replace(psk_phase=psk), tmp_path)


def written(tmp_path, bank, vector, name='bank'):
    path = banks.write(bank.replace(vectors=[]), tmp_path / name, partial=True)
    manifest(path, lambda s: s + '\n[[vector]]\n' + ''.join(f'{k} = {_toml(v)}\n' for k, v in vector.items()))
    return path


@pytest.mark.parametrize('vector,match', [
    (dict(kind='connect', bw=500, call='N0CALL', form='response', tones=[1]), 'names its setup level'),
    (dict(kind='connect', bw=500, call='N0CALL', form='request', level=2, tones=[1]), 'only a response'),
    (dict(kind='connect', bw=500, call='N0CALL', form='hello', tones=[1]), 'form'),
    (dict(kind='connect', bw=600, call='N0CALL', form='request', tones=[1]), 'bw'),
    (dict(kind='connect', bw=500, call='no call', form='request', tones=[1]), 'not a callsign'),
    (dict(kind='frame', bw=2300, level=2, payload='00', bins=[1]), 'outside the coverage'),
    (dict(kind='frame', bw=500, level=5, payload='00', bins=[1]), 'index levels only'),
    (dict(kind='frame', bw=500, level=1, payload='zz', bins=[1]), 'hex'),
    (dict(kind='frame', bw=500, level=1, payload='00'), 'bins or audio'),
    (dict(kind='header', header='cq', tones=[74], extra=1), 'unknown or misplaced'),
    (dict(kind='beacon'), 'kind must be'),
    (dict(kind=['connect']), 'kind must be'),
    (dict(kind='connect', bw=500.0, call='N0CALL', form='request', tones=[1]), 'bw'),
    (dict(kind='connect', bw=500, call='N0CALL', form='response', level=True, tones=[1]), 'setup level must be 1 to 4'),
    (dict(kind='connect', bw=500, call='N0CALL', form='request', tones=[1], audio=['vectors/a.wav']), 'audio'),
    (dict(kind='header', header=['cq'], tones=[74]), 'header must be'),
    (dict(kind='connect', bw=500, call='N0CALL', form='request', tones=[1], audio='vectors/a.wav'), 'audio'),
])
def test_malformed_vectors_are_refused(tmp_path, vector, match):
    bank = synthetic.bank()
    narrow = bank.replace(records={bw: [row if bw != 2300 or r == 0 else None for r, row in enumerate(rows)]
                                   for bw, rows in bank.records.items()})
    with pytest.raises(ValueError, match=match):
        banks.load(written(tmp_path, narrow, vector))


def test_a_failing_vector_names_its_first_disagreement(tmp_path):
    bank = synthetic.bank()
    vector = synthetic.connect_vector(bank)
    vector['tones'][3] += 2
    with pytest.raises(ValueError, match=r'vector 1 \(connect\): value 3 is'):
        banks.load(written(tmp_path, bank, vector))


def keygen(**header):
    return banks.Bank.from_generator('net', 'xara-keygen-v1', dict(name='NET-7', parts=['tables-500', 'psk', 'ofdm', 'seed-offset']),
                                     coverage={'500': '0-3', '2300': '', '2750': '', 'cq': 0}, **header)


def test_flying_needs_a_connect_vector_except_under_keygen(tmp_path):
    for flavor, bank in (('tables', synthetic.bank(vectors=())), ('vb6-rnd', banks.BUILTIN)):
        path = banks.write(bank, tmp_path / flavor)
        assert banks.load(path).vectors == ()
        with pytest.raises(ConfigError, match='flies only with a connect vector'):
            table_bank.start(str(path), log=lambda line: None)
    lines = []
    assert table_bank.start(str(banks.write(keygen(), tmp_path / 'keygen')), log=lines.append) == keygen()
    assert 'flavor=xara-keygen-v1' in lines[0] and 'vectors=0' in lines[0] and 'unproven=500/index' in lines[0]


def test_a_failing_keygen_vector_still_refuses(tmp_path):
    bank = keygen()
    vector = synthetic.connect_vector(bank)
    good = bank.replace(vectors=[vector])
    assert banks.load(banks.write(good, tmp_path / 'good')) == bank
    vector = dict(vector, tones=synthetic.connect_vector(banks.BUILTIN)['tones'])
    with pytest.raises(ValueError, match=r'vector 1 \(connect\)'):
        banks.load(written(tmp_path, bank, vector, 'bad'))


def test_vector_files_are_listed_and_alone(tmp_path):
    path = banks.write(synthetic.bank(), tmp_path / 'bank')
    (path / 'vectors').mkdir()
    (path / 'vectors' / 'stray.wav').write_bytes(b'RIFF')
    with pytest.raises(ValueError, match=r"digest: files differ \['vectors/stray.wav'\]"):
        banks.load(path)
    manifest(path, lambda s: s.replace('[digest]\n', f'[digest]\n"vectors/stray.wav" = "{sha256(b"RIFF").hexdigest()}"\n'))
    banks.load(path)
    (path / 'other').mkdir()
    with pytest.raises(ValueError, match='unexpected subdirectory other'):
        banks.load(path)
    (path / 'other').rmdir()
    (path / 'vectors' / 'deeper').mkdir()
    with pytest.raises(ValueError, match='not a plain file'):
        banks.load(path)
