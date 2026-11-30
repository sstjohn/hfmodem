# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict
import json

import numpy as np
import pytest

from hfmodem.core import crc, rx_native
from hfmodem.shrike import p1rx, pactor1, spec
from hfmodem.tests.native import receive_dsp


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


# Frozen before validation: seeds 16001..16003, 1200 uniformly spaced starts
# per baud/read, packet amplitude .11 and AWGN sigma .012; 2*max error + 1e-12.
BOUNDS = dict(hard=0.00046617338816714584, onset=1.1329358604950018e-05,
              prefix=1.0825562759020274e-05, floor=1.384748861266078e-06,
              eye=2.3698503306404714e-07)
FIELDS = ('payload', 'status', 'header', 'baud', 'inverted', 'breakin', 'start')
NATIVE = dict(backend=rx_native.NATIVE_P1, allow_unadmitted=True)


def fixtures():
    result = {}
    for baud in (100, 200):
        for invert in (False, True):
            for breakin in (False, True):
                render = pactor1.breakin_signal if breakin else pactor1.packet_signal
                result[f'{baud}-{invert}-{breakin}'] = render(b'A\x1eB\x1cD', baud, invert=invert)
        for mode in (spec.DataType.HUFFMAN, spec.DataType.HUFFMAN_SWAPPED, spec.DataType.RESERVED):
            result[f'mode-{baud}-{mode}'] = pactor1.packet_signal(b'A\x1eB', baud, data_type=mode)
    result['multiple'] = np.concatenate([
        pactor1.breakin_signal(b'BREAK', 200, invert=True),
        pactor1.packet_signal(b'FAST', 200, invert=True),
        pactor1.packet_signal(b'SLOW', 100),
        pactor1.packet_signal(b'FAST', 200)])
    result['duplicates'] = np.concatenate([
        pactor1.packet_signal(b'REPEAT', 100),
        pactor1.packet_signal(b'REPEAT', 100, invert=True),
        pactor1.packet_signal(b'REPEAT', 100)])
    result['raw-field-dedup'] = np.concatenate([
        pactor1.packet_signal(b'A\x1eB', 100), pactor1.packet_signal(b'AB\x1e', 100)])
    result['truncated'] = pactor1.packet_signal(b'TRUNCATE', 200)[:-12000]
    result['leading-truncated'] = pactor1.packet_signal(b'RISE', 200)[3000:]
    result['leading-silenced'] = pactor1.packet_signal(b'RISE', 200)
    result['leading-silenced'][2400:2400+2*240] = 0
    result['mid-head-hole'] = pactor1.packet_signal(b'RISE', 200)
    result['mid-head-hole'][2400+3*240:2400+4*240] = 0
    result['wrong-head'] = pactor1.packet_signal(b'RISE', 200)
    result['wrong-head'][2400:2400+8*240] = np.tile(result['wrong-head'][2400:2640], 8)
    for i, name in enumerate(result):
        rng = np.random.default_rng(16100 + i)
        result[name] = (result[name] + rng.normal(0, .004, len(result[name]))).astype(np.float32)
    result['silence'] = np.zeros(96000, np.float32)
    result['noise'] = np.random.default_rng(16200).normal(0, .05, 96000).astype(np.float32)
    result['short'] = np.zeros(239, np.float32)
    result['empty'] = np.zeros(0, np.float32)
    return result


def _minimum(stats, key, values):
    values = np.asarray(values)
    if values.size:
        stats['margins'][key] = min(stats['margins'].get(key, float('inf')),
                                    float(np.min(np.abs(values))))


def _decisions(stats, name, actual, expected, margins, ancestor):
    actual, expected = np.asarray(actual), np.asarray(expected)
    wrong = np.flatnonzero(actual.ravel() != expected.ravel())
    if wrong.size:
        margin = np.asarray(margins).ravel()[wrong]
        for index, value in zip(wrong, margin):
            report = dict(first_differing_ancestor=ancestor, boundary=name,
                          index=int(index), reference_margin=float(value), bound=BOUNDS[name])
            stats['flips'].append(report)
            print(json.dumps(report))
        assert np.all(np.abs(margin) <= BOUNDS[name]), stats['flips']
    _minimum(stats, name, margins)


def _native_tones(audio, sps):
    bank = rx_native.tone_bank(len(audio), **NATIVE)
    bank.push(audio)
    return bank.series(sps)


def audit(audio, arithmetic_id=rx_native.DEFAULT_ARITHMETIC_ID):
    record = rx_native.packet_read(audio, arithmetic_id=arithmetic_id, **NATIVE)
    reference = list(p1rx._packet_reads(audio, None, (False, True)))
    stats = dict(candidates=[0, 0], crc=[0, 0], packets=[0, 0], flips=[], margins={},
                 prefix_branches=dict(leading=0, fade=0, mismatch=0))
    assert len(record['prepared']) == len(reference)
    assert record['native_ns'] > 0
    for read_id, (native, ref) in enumerate(zip(record['prepared'], reference)):
        baud, nbytes, tones, starts, edge, frames, masks = ref
        sps = 48000 // baud
        stats['candidates'][baud // 100 - 1] += len(starts)
        nt = _native_tones(audio, sps)
        nhard = nt.powers[0].astype(float) - nt.powers[1]
        rhard = tones.mark**2 - tones.space**2
        nonset = nt.env - .3 * np.max(nt.env)
        ronset = tones.env - .3 * np.max(tones.env)
        for boundary, delta in [('hard', nhard-rhard), ('onset', nonset-ronset)]:
            assert np.max(np.abs(delta)) <= BOUNDS[boundary], (boundary, np.max(np.abs(delta)))
        _decisions(stats, 'onset', nonset > 0, ronset > 0, ronset,
                   f'sync_timing/baud={baud}/envelope')
        assert native['stage'] == 'RX_STAGE:p1.sync_timing:v1'
        assert native['onsets'] == p1rx._burst_onsets(tones)
        assert native['starts'] == starts.tolist()
        assert native['edge'] == edge.tolist()
        assert native['candidate_count'] == len(starts)
        idx = starts[:, None] + np.arange(nbytes * 8) * sps
        _decisions(stats, 'hard', nhard[idx] > 0, rhard[idx] > 0, rhard[idx],
                   f'demod_softs/baud={baud}/hard-bit')
        native_frames = np.frombuffer(native['demod']['frames'], np.uint8).reshape(-1, nbytes)
        np.testing.assert_array_equal(native_frames, frames)
        assert native['demod']['stage'] == 'RX_STAGE:p1.demod_softs:v1'
        assert native['crc']['stage'] == 'RX_STAGE:p1.fec_crc:v1'
        for breakin in (False, True):
            wants = (p1rx._prefix_words(pactor1.breakin_head(baud)) if breakin else
                     p1rx._prefix_words(*(bytes([h]) for h in p1rx.P1_DATA_HEADERS)))
            survivor_count = 0
            for invert in (False, True):
                cmask = np.frombuffer(native['crc']['masks'][2*int(breakin)+int(invert)], np.uint8)
                np.testing.assert_array_equal(cmask, masks[breakin][int(invert)])
                count = int(cmask.sum())
                assert native['crc']['survivor_counts'][2*int(breakin)+int(invert)] == count
                survivor_count += count
                stats['crc'][int(breakin)] += count
                entries = [e for e in record['passes'][int(breakin)]['evidence'][read_id]
                           if e['invert'] == invert]
                assert [e['index'] for e in entries] == np.flatnonzero(cmask).tolist()
                final = cmask.copy().astype(bool)
                for e in entries:
                    i = e['index']
                    where = starts[i] + np.arange(nbytes * 8) * sps
                    eye = p1rx._eye(tones, starts[i:i+1], sps, nbytes * 8)[0]
                    floor = .25*np.median(tones.env[where])
                    width = wants[0].size
                    pm = tones.env[where[:width]]-floor
                    up = pm > 0
                    eaten = np.cumprod(~up, dtype=bool)
                    prefix = p1rx._prefix_ok(tones, starts[i:i+1], sps, nbytes * 8, wants, invert)[0]
                    bits = (tones.mark[where[:width]] > tones.space[where[:width]]) ^ invert
                    matches = any((bits == w).all() for w in wants)
                    if baud == 200 and not breakin and not invert and eye > .5:
                        branches = stats['prefix_branches']
                        branches['leading'] += int(prefix and eaten.any() and not matches)
                        branches['fade'] += int(not prefix and matches and (~(up | eaten)).any()
                                                and up.sum() >= p1rx.PREFIX_MIN_SYMBOLS)
                        branches['mismatch'] += int(not prefix and up.all() and not matches)
                    assert abs(e['eye'] - eye) <= BOUNDS['eye']
                    assert abs(e['floor'] - floor) <= BOUNDS['floor']
                    assert np.max(abs(np.asarray(e['prefix_margins'])-pm)) <= BOUNDS['prefix']
                    _decisions(stats, 'prefix', e['up'], up, pm,
                               f'demod_softs/baud={baud}/candidate={i}/prefix-floor')
                    _decisions(stats, 'eye', [e['eye'] > .5], [eye > .5], [eye-.5],
                               f'demod_softs/baud={baud}/candidate={i}/eye')
                    assert e['eaten'] == eaten.tolist()
                    assert e['prefix_ok'] == prefix
                    assert e['bits'] == (((tones.mark[where[:width]] > tones.space[where[:width]]) ^ invert).tolist())
                    row = (~frames[i] if invert else frames[i]).tobytes()
                    skip = width // 8
                    assert e['frame'] == row
                    assert e['crc_input'] == row[skip:-2]
                    assert e['computed_crc'] == e['expected_crc'] == crc.crc16(row[skip:-2])
                    assert e['dedup_key'] == (baud, row[-3], row[skip:-3])
                    final[i] = prefix and eye > .5
                np.testing.assert_array_equal(
                    np.frombuffer(record['passes'][int(breakin)]['masks'][read_id][int(invert)], np.uint8), final)
            assert len(record['passes'][int(breakin)]['evidence'][read_id]) == survivor_count
    expected_passes = list(p1rx._packet_passes(audio))
    for pass_id, expected in enumerate(expected_passes):
        native_pass = record['passes'][pass_id]
        assert native_pass['stage'] == 'RX_STAGE:p1.decision:v1'
        packets = [{k: packet[k] for k in FIELDS} for packet in native_pass['packets']]
        assert packets == [asdict(p) for p in expected]
        assert packets == [asdict(p) for p in p1rx.decode_p1_packets(audio, breakin=bool(pass_id))]
        stats['packets'][pass_id] = len(packets)
        assert len({p['dedup_key'] for p in native_pass['packets']}) == len(packets)
        for p in native_pass['packets']:
            e = native_pass['evidence'][p['read_index']][p['evidence_index']]
            assert p['dedup_key'] == e['dedup_key']
    assert stats['flips'] == [], stats
    return record, stats


CASES = fixtures()


@pytest.mark.parametrize('name,audio', list(CASES.items()), ids=list(CASES))
def test_packets(name, audio):
    record, stats = audit(audio)
    if name in {f'{baud}-{invert}-{breakin}' for baud in (100, 200)
                for invert in (False, True) for breakin in (False, True)}:
        baud, invert, breakin = name.split('-')
        packets = record['passes'][int(breakin == 'True')]['packets']
        assert any(p['baud'] == int(baud) and p['inverted'] == (invert == 'True')
                   for p in packets)
    branch = {'leading-silenced': 'leading', 'mid-head-hole': 'fade',
              'wrong-head': 'mismatch'}.get(name)
    if branch:
        assert stats['prefix_branches'][branch] > 0, stats
    if name == 'duplicates':
        assert stats['packets'] == [1, 0]
    if name == 'raw-field-dedup':
        assert stats['packets'] == [2, 0]
        assert [p['payload'] for p in record['passes'][0]['packets']] == [b'AB', b'AB']
    if name == 'multiple':
        assert [p['baud'] for p in record['passes'][0]['packets']] == [100, 200]
        assert stats['packets'] == [2, 1]
    if name.startswith('mode-'):
        mode = int(name.rsplit('-', 1)[1])
        payload = record['passes'][0]['packets'][0]['payload']
        if mode in (1, 2):
            assert payload.count(b'\x1e') == (6 if '-100-' in name else 18)
        else:
            assert payload == b'AB'
    print(name, json.dumps(stats))


@pytest.mark.parametrize('variant', ['x25', 'kermit', 'ccitt-false'])
@pytest.mark.parametrize('width', [0, 1, 9, 10, 21, 22, 127])
def test_crc_rows(variant, width):
    from hfmodem.core import _dsp
    rows = np.random.default_rng(16300+width).integers(0, 256, (73, width), np.uint8)
    actual = _dsp.rx_p1_crc_rows(rows.tobytes(), *rows.shape, variant)
    np.testing.assert_array_equal(actual, crc.crc16_rows(rows, variant))
    assert actual == [crc.crc16(row.tobytes(), variant) for row in rows]
    assert _dsp.rx_p1_crc_rows(b'', 0, width, variant) == []


def test_validation_and_explicit_selection():
    from hfmodem.core import _dsp
    audio = pactor1.packet_signal(b'LIMIT')
    before = audio.copy()
    with pytest.raises(RuntimeError, match='experimental'):
        rx_native.packet_read(audio, backend=rx_native.PYTHON_REFERENCE)
    with pytest.raises(ValueError, match='observation limit'):
        rx_native.packet_read(audio, observation_limit=0, **NATIVE)
    np.testing.assert_array_equal(audio, before)
    for invalid in [audio.astype('>f4'), audio.astype(np.float64), audio[::2], audio.reshape(2, -1)]:
        with pytest.raises(ValueError):
            rx_native.packet_read(invalid, **NATIVE)
    for value in (np.nan, np.inf, 1e11):
        invalid = audio.copy()
        invalid[0] = value
        with pytest.raises(ValueError):
            rx_native.packet_read(invalid, **NATIVE)
    with pytest.raises(ValueError, match='CRC shape'):
        _dsp.rx_p1_crc_rows(b'x', 1, 2, 'x25')
    with pytest.raises(ValueError, match='variant'):
        _dsp.rx_p1_crc_rows(b'', 0, 0, 'other')
    with pytest.raises(ValueError, match='64 MiB'):
        _dsp.rx_p1_crc_rows(b'', 2**32, 0, 'x25')


def test_neon_selection_matches_scalar():
    from hfmodem.core import _dsp
    try:
        _dsp.rx_arithmetic_identity('p1-f32-neon-h64-v1')
    except ValueError:
        pytest.skip('NEON unavailable')
    audio = CASES['200-True-True']
    record, _ = audit(audio, arithmetic_id='p1-f32-neon-h64-v1')
    scalar = rx_native.packet_read(audio, **NATIVE)
    assert record['prepared'] == scalar['prepared']
    assert record['passes'] == scalar['passes']


def test_frozen_calibration():
    maxima = dict.fromkeys(BOUNDS, 0.)
    for seed in (16001, 16002, 16003):
        rng = np.random.default_rng(seed)
        for baud in (100, 200):
            audio = pactor1.packet_signal(rng.integers(0, 256, 20, dtype=np.uint8).tobytes(), baud)
            audio = np.pad(audio, (0, 96000-len(audio)))
            audio += rng.normal(0, .012, len(audio)).astype(np.float32)
            sps = 48000 // baud
            native = _native_tones(audio, sps)
            reference = p1rx._Tones(audio, sps)
            starts = np.linspace(0, len(audio)-46080, 1200, dtype=int)
            idx = starts[:, None] + np.arange(baud*96//100)*sps
            floor = .25*np.median(native.env[idx], axis=1)
            reffloor = .25*np.median(reference.env[idx], axis=1)
            eye = np.median(abs(native.mark[idx].astype(float)-native.space[idx])
                            / np.maximum(native.env[idx], 1e-12), axis=1)
            deltas = dict(
                hard=(native.powers[0].astype(float)-native.powers[1])
                     - (reference.mark**2-reference.space**2),
                onset=(native.env-.3*max(native.env))
                      - (reference.env-.3*max(reference.env)),
                floor=floor-reffloor,
                prefix=(native.env[idx[:, :24]]-floor[:, None])
                       - (reference.env[idx[:, :24]]-reffloor[:, None]),
                eye=eye-p1rx._eye(reference, starts, sps, baud*96//100))
            for key, delta in deltas.items():
                maxima[key] = max(maxima[key], float(np.max(abs(delta))))
    for key in BOUNDS:
        assert maxima[key] <= BOUNDS[key]
    print('frozen calibration maxima', json.dumps(maxima))


def test_native_path_is_independent(monkeypatch):
    from hfmodem.core import _dsp, p1_native
    audio = CASES['100-False-False']
    expected = rx_native.packet_read(audio, **NATIVE)['passes']

    def unexpected(*args, **kwargs):
        pytest.fail('packet path invoked a reference kernel')

    for name in ('gather_frames', 'sliding_magnitudes'):
        monkeypatch.setattr(_dsp, name, unexpected)
    monkeypatch.setattr(p1_native, 'gather_frames', unexpected)
    monkeypatch.setattr(p1rx, '_Tones', unexpected)
    assert rx_native.packet_read(audio, **NATIVE)['passes'] == expected
