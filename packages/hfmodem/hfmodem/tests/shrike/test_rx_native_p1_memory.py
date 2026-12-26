# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict
import json
from unittest.mock import patch

import numpy as np
import pytest

from hfmodem.core import p1_native, rx_native
from hfmodem.shrike import p1rx, pactor1, rxfront
from hfmodem.tests.native import receive_dsp


@pytest.fixture(autouse=True)
def receive_build():
    receive_dsp()


NATIVE = dict(backend=rx_native.NATIVE_P1, allow_unadmitted=True)
# Frozen on seeds 17001..17003, six .55-sigma copies per baud, before validation.
# Each bound is twice the calibration maximum plus 1e-12.
BOUNDS = dict(soft=8.548021725117988e-7, score=.0001349047043727402,
              correlation=4.5921421401384694e-5, sum=1.5549180253592592e-6,
              onset=2.185513844734635e-5)
STATS = dict(transaction_order_differences=0, duplicate_commits=0,
             cross_baud_combines=0, outcome_differences=0, flips=[], deviations={}, margins={})


def exact(key, actual, expected):
    STATS[key] += int(actual != expected)
    assert actual == expected


def deviation(key, actual, expected):
    delta = float(np.max(abs(np.asarray(actual) - expected), initial=0))
    STATS['deviations'][key] = max(STATS['deviations'].get(key, 0.), delta)
    assert delta <= BOUNDS[key], (key, delta, BOUNDS[key])


def margin(key, values):
    value = float(np.min(abs(np.asarray(values)), initial=float('inf')))
    STATS['margins'][key] = min(STATS['margins'].get(key, float('inf')), value)


def flip(ancestor, value, bound):
    report = dict(first_differing_ancestor=ancestor, reference_margin=float(value), bound=bound)
    STATS['flips'].append(report)
    print(json.dumps(report))
    assert abs(value) <= bound


def reference_softs(audio, baud):
    trace = dict(onsets=[], starts=[], scores=[], best=None)
    onset, eye = p1rx._burst_onsets, p1_native.eye_argmax

    def onsets(tones):
        got = onset(tones)
        trace.update(onsets=got, onset_margin=tones.env - .3 * max(tones.env, default=0))
        return got

    def argmax(m, s, e, starts, sps, bits, tail):
        idx = starts[:, None] + np.arange(bits) * sps
        scores = abs(m[idx] - s[idx]).sum(axis=1) - e[
            starts[:, None] + (bits + np.arange(tail)) * sps].sum(axis=1)
        winner = eye(m, s, e, starts, sps, bits, tail)
        trace.update(starts=starts.tolist(), scores=scores, best=int(starts[winner]))
        return winner

    with patch.object(p1rx, '_burst_onsets', onsets), patch.object(p1_native, 'eye_argmax', argmax):
        trace['softs'] = p1rx.packet_softs(audio, baud=baud)
    return trace


class ReferenceMemory(p1rx.PacketMemory):
    def __init__(self):
        super().__init__()
        self.next_id = 0
        self.ids = {}
        self.operations = []
        self.additions = []

    def clear(self):
        self.operations.append(('clear', None, None))
        self.ids.clear()
        super().clear()

    def add(self, softs, baud=100):
        lane = self._lanes.get(baud)
        correlations = []
        shift, sign = 0, 1
        if lane and lane.copies:
            ref = np.sum(lane.copies, axis=0)
            correlations = [float(ref @ p1rx._slid(softs, s)) for s in range(-8, 9)]
            shift = int(np.argmax(abs(np.asarray(correlations)))) - 8
            sign = -1 if correlations[shift + 8] < 0 else 1
        values = sign * p1rx._slid(softs, shift)
        copies = ([] if lane is None else list(lane.copies)) + [values]
        meta = self.ids.setdefault(baud, [])
        meta.append(dict(id=self.next_id, alignment=shift, sign=sign))
        self.operations.append(('append', baud, self.next_id))
        self.next_id += 1
        if len(meta) > 4:
            self.operations.append(('eviction', baud, meta.pop(0)['id']))
        entry = dict(baud=baud, correlations=correlations, meta=list(meta), copies=copies[-4:], trials=[])
        self.additions.append(entry)
        return super().add(softs, baud)

    def _decode(self, d, baud, flipped):
        result = super()._decode(d, baud, flipped)
        entry = self.additions[-1]
        entry['sum'] = d.copy()
        nbytes = {100: 12, 200: 24}[baud]
        for origin in range(17):
            for invert in (False, True):
                row = np.packbits(((d[origin:origin+nbytes*8] > 0) ^ invert).reshape(nbytes, 8),
                                  axis=1, bitorder='little')[:, 0]
                crc = None
                if int(row[0]) in p1rx.P1_DATA_HEADERS:
                    from hfmodem.core import crc as coding
                    crc = (coding.crc16(row[1:-2].tobytes()), int(row[-2]) | int(row[-1]) << 8)
                entry['trials'].append((origin, invert, row.tobytes(), crc))
                if crc and crc[0] == crc[1]:
                    entry['origin'] = origin
                    return result
        return result


def compare_softs(n, r, audio):
    assert n['stage'] == 'RX_STAGE:p1.demod_softs:v1'
    ancestor = None
    if n['onsets'] != r['onsets']:
        sps = 48000 // n['baud']
        padded = np.pad(audio, (8*sps, 10*sps))
        bank = rx_native.tone_bank(len(padded), **NATIVE)
        bank.push(padded)
        env = bank.series(sps).env
        signed = env - .3*max(env)
        deviation('onset', signed, r['onset_margin'])
        hot = signed > 0
        assert n['onsets'] == np.flatnonzero(hot & ~np.r_[False, hot[:-1]]).tolist()
        wrong = np.flatnonzero(hot != (r['onset_margin'] > 0))
        assert wrong.size, 'onsets differ without an envelope-threshold margin'
        index = int(wrong[0])
        ancestor = f"sync_timing/baud={n['baud']}/envelope-threshold/{index}"
        flip(ancestor, r['onset_margin'][index], BOUNDS['onset'])
    if n['starts'] != r['starts']:
        assert ancestor is not None, 'starts differ without an onset ancestor'
    scores = dict(zip(r['starts'], r['scores']))
    common = [i for i, start in enumerate(n['starts']) if start in scores]
    deviation('score', np.asarray(n['scores'])[common], [scores[n['starts'][i]] for i in common])
    if n['best'] != r['best']:
        if ancestor is None:
            assert n['best'] in scores and r['best'] in scores, 'best differs without a reference score'
            gap = scores[r['best']] - scores[n['best']]
            flip(f"demod_softs/baud={n['baud']}/eye-argmax", gap, 2 * BOUNDS['score'])
    else:
        deviation('soft', n['softs'], [] if r['softs'] is None else r['softs'])
    if len(r['scores']) > 1:
        ordered = sorted(r['scores'])
        margin('eye_argmax', [ordered[-1] - ordered[-2]])


@pytest.mark.parametrize('difference', ['best', 'missing-best', 'starts'])
def test_compare_softs_score_ancestor(difference):
    gap = BOUNDS['score'] / 2
    r = dict(onsets=[1], starts=[10, 20], scores=[1., 1.-gap], best=10, softs=[1.])
    n = dict(r, stage='RX_STAGE:p1.demod_softs:v1', baud=200, best=20)
    if difference == 'missing-best':
        n['best'] = 30
    if difference == 'starts':
        n.update(starts=[10], scores=[1.])
    with patch.dict(STATS, flips=[]):
        if difference == 'best':
            compare_softs(n, r, np.zeros(1))
            assert STATS['flips'] == [dict(
                first_differing_ancestor='demod_softs/baud=200/eye-argmax',
                reference_margin=1.-(1.-gap), bound=2*BOUNDS['score'])]
        else:
            message = ('best differs without a reference score' if difference == 'missing-best'
                       else 'starts differ without an onset ancestor')
            with pytest.raises(AssertionError, match=message):
                compare_softs(n, r, np.zeros(1))


def test_compare_softs_onset_ancestor():
    r = dict(onsets=[1], starts=[10], scores=[1.], best=10, softs=[1.],
             onset_margin=np.array([-.3, .7, -.3, -1e-6]))
    n = dict(stage='RX_STAGE:p1.demod_softs:v1', baud=200, onsets=[1, 3],
             starts=[20], scores=[1.], best=20, softs=[-1.])
    with patch.object(rx_native, 'tone_bank') as bank, patch.dict(STATS, flips=[]):
        bank.return_value.series.return_value.env = np.array([0., 1., 0., .3+1e-6])
        compare_softs(n, r, np.zeros(1))
        assert STATS['flips'] == [dict(
            first_differing_ancestor='sync_timing/baud=200/envelope-threshold/3',
            reference_margin=-1e-6, bound=BOUNDS['onset'])]


def compare_additions(native, reference):
    assert len(native) == len(reference)
    for n, r in zip(native, reference):
        assert n['stage'] == 'RX_STAGE:p1.combine:v1'
        exact('cross_baud_combines', n['baud'], r['baud'])
        copies = n['lane']['copies']
        assert [{k: c[k] for k in ('id', 'alignment', 'sign')} for c in copies] == r['meta']
        for c, values in zip(copies, r['copies']):
            deviation('sum', c['softs'], values)
        deviation('correlation', n['correlations'], r['correlations'])
        if r['correlations']:
            ordered = sorted(abs(np.asarray(r['correlations'])))
            margin('alignment_argmax', [ordered[-1] - ordered[-2]])
            margin('correlation_sign', [r['correlations'][n['alignment']+8]])
        assert len(n['trials']) == len(r['trials'])
        for nt, (origin, invert, frame, crc) in zip(n['trials'], r['trials']):
            assert nt['stage'] == 'RX_STAGE:p1.fec_crc:v1'
            assert (nt['origin'], nt['invert'], nt['frame'], nt['crc']) == (origin, invert, frame, crc)
        if 'sum' in r:
            deviation('sum', n['lane']['sum'], r['sum'])
            margin('combined_bit', r['sum'])


def compare_state(native, reference):
    assert set(native) - {'generation'} == set(reference._lanes)
    for baud, lane in reference._lanes.items():
        n = native[baud]
        assert n['flipped'] == lane.flipped
        assert [{k: c[k] for k in ('id', 'alignment', 'sign')} for c in n['copies']] == reference.ids[baud]
        for c, values in zip(n['copies'], lane.copies):
            deviation('sum', c['softs'], values)
        deviation('sum', n['sum'], np.sum(lane.copies, axis=0))


def window(baud, seed, k, payload=b'MEMARQ12', sigma=.55):
    x = pactor1.packet_signal(payload, baud, packet_count=1, invert=bool(k & 1),
                              lead_s=.1, tail_s=.19)
    return (x + np.random.default_rng(seed*1000+k).normal(0, sigma, len(x))).astype(np.float32)


def paired_sequence(windows):
    ref, native = ReferenceMemory(), rx_native.packet_memory(**NATIVE)
    tags = []
    for audio in windows:
        ref.operations.clear()
        ref.additions.clear()
        softs, packets = [], []
        old_event = rxfront._p1_packet_event

        def soft(x, fs=48000, baud=100):
            trace = reference_softs(x, baud)
            softs.append(trace)
            return trace['softs']

        def event(p, *args, **kwargs):
            packets.append(asdict(p))
            return old_event(p, *args, **kwargs)

        # reference_softs calls the unwrapped production function.
        original = p1rx.packet_softs
        def wrapped(x, fs=48000, baud=100):
            with patch.object(p1rx, 'packet_softs', original):
                return soft(x, fs, baud)
        with patch.object(p1rx, 'packet_softs', wrapped), patch.object(rxfront, '_p1_packet_event', event):
            ev = rxfront.decode_expected_p1_packet(audio, memory=ref)
        before = native.snapshot()
        tx = rx_native.expected_p1_packet(audio, native, **NATIVE)
        record = tx.record()
        assert native.snapshot() == before
        exact('transaction_order_differences', record['operations'], ref.operations)
        assert len(record['demod']) == len(softs)
        for n, r in zip(record['demod'], softs):
            compare_softs(n, r, audio)
        compare_additions(record['combine'], ref.additions)
        selected = record['selected']
        exact('outcome_differences', bool(selected), bool(ev))
        if selected:
            exact('outcome_differences', {k: v for k, v in selected.items() if k != 'origin'}, packets[0])
            tag = 'combined' if ', combined' in ev.text else 'ordinary'
            assert record['tag'] == tag
            if tag == 'combined':
                assert selected['origin'] == ref.additions[-1]['origin']
        native.commit(tx)
        assert tx.committed
        compare_state(native.snapshot(), ref)
        assert native.snapshot() == record['state']
        tags.append(record['tag'])
    return tags


@pytest.mark.parametrize('baud', [100, 200])
def test_expected_repeat_sequences(baud):
    copies = [window(baud, 5, k, sigma=.55 if baud == 100 else .45) for k in range(6)]
    assert not any(p1rx.decode_p1_packets(x) for x in copies)
    tags = paired_sequence(copies)
    assert 'combined' in tags
    assert tags[0] is None


def test_speed_changes_eviction_and_ordinary_precedence():
    noise = [np.random.default_rng(17100+k).normal(0, .05, 60000).astype(np.float32) for k in range(6)]
    mixed = [window(b, 52+k, k, payload=b'OTHERFLD') for k, b in enumerate([100, 200]*3)]
    ordinary = window(200, 17200, 0, sigma=.004)
    breakin = pactor1.breakin_signal(b'BREAK', 100, invert=True, lead_s=.1, tail_s=.19)
    breakin += np.random.default_rng(17201).normal(0, .004, len(breakin)).astype(np.float32)
    tags = paired_sequence(noise + mixed + [ordinary, breakin, np.zeros(60000, np.float32),
                                          np.zeros(239, np.float32)])
    assert tags[-4:-2] == ['ordinary', 'ordinary']
    both = np.concatenate([breakin, ordinary])
    assert paired_sequence([noise[0], both])[-1] == 'ordinary'


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('origin', range(17))
@pytest.mark.parametrize('inverted', [False, True])
def test_all_origins_and_last_copy_sense(baud, origin, inverted):
    row = pactor1.data_packet(b'A\x1eB', baud, 1)
    d = np.zeros(baud*96//100+16)
    d[origin:origin+len(row)*8] = (np.unpackbits(np.frombuffer(row, np.uint8), bitorder='little').astype(float)*2-1)
    if inverted:
        d *= -1
    a, b = d.copy(), -d.copy()
    a[origin+15] *= -.2
    b[origin+23] *= -.2
    ref, native = ReferenceMemory(), rx_native.packet_memory(**NATIVE)
    for softs in (a, b):
        ref.operations.clear()
        ref.additions.clear()
        packet = ref.add(softs, baud)
        tx = native.propose_add(softs.tolist(), baud)
        rec = tx.record()
        exact('transaction_order_differences', rec['operations'], ref.operations)
        compare_additions(rec['combine'], ref.additions)
        assert bool(rec['selected']) == bool(packet)
        if packet:
            exact('outcome_differences', {k: v for k, v in rec['selected'].items() if k != 'origin'}, asdict(packet))
            assert rec['selected']['origin'] == origin
            assert packet.inverted != inverted
        native.commit(tx)
        compare_state(native.snapshot(), ref)
    assert packet is not None


@pytest.mark.parametrize('baud', [100, 200])
def test_a_combined_goodbye_keeps_its_fill(baud):
    row = pactor1.data_packet(b'W9SSJ', baud, 1, qrt=True)
    d = np.zeros(baud*96//100+16)
    d[:len(row)*8] = np.unpackbits(np.frombuffer(row, np.uint8), bitorder='little').astype(float)*2-1
    a, b = d.copy(), d.copy()
    a[15] *= -.2
    b[23] *= -.2
    ref, native = ReferenceMemory(), rx_native.packet_memory(**NATIVE)
    for softs in (a, b):
        packet = ref.add(softs, baud)
        tx = native.propose_add(softs.tolist(), baud)
        selected = tx.record()['selected']
        native.commit(tx)
    assert selected['payload'] == selected['field'] == packet.payload == packet.field == row[1:-3]
    assert b'\x1e' in packet.payload


@pytest.mark.parametrize('shift', [-8, -5, -1, 0, 1, 5, 8])
@pytest.mark.parametrize('baud', [100, 200])
def test_slipped_copies_and_lane_isolation(shift, baud):
    rng = np.random.default_rng(17300+baud)
    softs = rng.normal(size=baud*96//100+16)
    ref, native = ReferenceMemory(), rx_native.packet_memory(**NATIVE)
    for b, d in [(baud, softs), (300-baud, rng.normal(size=(300-baud)*96//100+16)),
                 (baud, -p1rx._slid(softs, shift))] + [(baud, rng.normal(size=len(softs))) for _ in range(5)]:
        ref.operations.clear()
        ref.additions.clear()
        assert ref.add(d, b) is None
        tx = native.propose_add(d.tolist(), b)
        record = tx.record()
        exact('transaction_order_differences', record['operations'], ref.operations)
        compare_additions(record['combine'], ref.additions)
        native.commit(tx)
        compare_state(native.snapshot(), ref)
    assert len(native.snapshot()[baud]['copies']) == 4


def test_atomic_commit_validation_and_ownership():
    a, b = rx_native.packet_memory(**NATIVE), rx_native.packet_memory(**NATIVE)
    x = window(100, 5, 0)
    first = rx_native.expected_p1_packet(x, a, **NATIVE)
    competing = rx_native.expected_p1_packet(x, a, **NATIVE)
    before = a.snapshot()
    with pytest.raises(ValueError, match='another memory'):
        b.commit(first)
    assert a.snapshot() == before
    a.commit(first)
    after = a.snapshot()
    for _ in range(2):
        with pytest.raises(ValueError, match='already committed'):
            a.commit(first)
        exact('duplicate_commits', a.snapshot(), after)
    with pytest.raises(ValueError, match='stale'):
        a.commit(competing)
    pending = rx_native.expected_p1_packet(x, a, **NATIVE)
    a.clear()
    with pytest.raises(ValueError, match='stale'):
        a.commit(pending)
    assert a.snapshot() == {'generation': 2}
    for softs, baud in [([0.]*111, 100), ([float('nan')]*112, 100), ([0.]*112, 300)]:
        with pytest.raises(ValueError):
            a.propose_add(softs, baud)
        assert a.snapshot() == {'generation': 2}
    with pytest.raises(RuntimeError, match='experimental'):
        rx_native.packet_memory(backend=rx_native.PYTHON_REFERENCE)


def test_native_independence(monkeypatch):
    native = rx_native.packet_memory(**NATIVE)
    def unexpected(*args, **kwargs):
        pytest.fail('native memory called Python reference')
    for name in ('packet_softs', '_packet_passes', '_Tones'):
        monkeypatch.setattr(p1rx, name, unexpected)
    for k in range(2):
        tx = rx_native.expected_p1_packet(window(100, 5, k), native, **NATIVE)
        native.commit(tx)
    assert tx.record()['tag'] == 'combined'


def test_frozen_calibration():
    for seed in (17001, 17002, 17003):
        for baud in (100, 200):
            ref, native = ReferenceMemory(), rx_native.packet_memory(**NATIVE)
            for k in range(6):
                x = pactor1.packet_signal(b'CALIBRATE', baud, invert=bool(k % 2),
                                          lead_s=.1, tail_s=.19)
                x = (x + np.random.default_rng(seed*10+k).normal(0, .55, len(x))).astype(np.float32)
                r = reference_softs(x, baud)
                n = rx_native.packet_softs(x, baud, **NATIVE)
                compare_softs(n, r, x)
                sps = 48000 // baud
                padded = np.pad(x, (8*sps, 10*sps))
                bank = rx_native.tone_bank(len(padded), **NATIVE)
                bank.push(padded)
                env = bank.series(sps).env
                deviation('onset', env-.3*max(env), r['onset_margin'])
                ref.additions.clear()
                ref.add(r['softs'], baud)
                tx = native.propose_add(n['softs'], baud)
                compare_additions(tx.record()['combine'], ref.additions)
                native.commit(tx)
                compare_state(native.snapshot(), ref)


def test_offair_repeat():
    from hfmodem.tests.shrike.test_p1memory import JN36LF
    if not JN36LF.exists():
        pytest.skip(f'off-air capture absent: {JN36LF}')
    audio = p1rx.load_wav(str(JN36LF))
    a, b = audio[720000:780000], audio[768000:828000]
    a = a + np.random.default_rng(3).normal(0, 2.6*float(np.sqrt(np.mean(a*a))), len(a))
    copies = [a.astype(np.float32), b.astype(np.float32)]
    assert not any(p1rx.decode_p1_packets(x) for x in copies)
    assert paired_sequence(copies) == [None, 'combined']


def test_report():
    print('memory parity', json.dumps(STATS, sort_keys=True))
