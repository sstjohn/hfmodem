# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline bank triage against recorded and deliberately incompatible frames."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hfmodem.kestrel.banks import scan
from hfmodem.kestrel.tx import varahf2300_tx as TX
from hfmodem.kestrel.vara import vara_frames as VF
from hfmodem.kestrel.vara import vara_mfsk as MK
from hfmodem.tests.evidence import require_input

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


@pytest.mark.parametrize('fixture,call,bw', [
    ('link-frequency-0918/k0si-connect-response.wav', 'K0SI', '2300'),
    ('bw500-peer-caller-1018/chat-s2k-request.wav', 'W9SSJ', '500'),
])
def test_recorded_connect(fixture, call, bw):
    rows = scan.scan([require_input(FIXTURES / fixture)], [call])
    assert len(rows) == 1
    assert rows[0]['family'] == 'handshake'
    assert rows[0]['bw'] == bw
    assert rows[0]['call'] == call
    assert rows[0]['decode'] is True
    assert rows[0]['verdict'] == 'decoded'
    assert not any(r['verdict'] == 'candidate' for r in rows)


@pytest.mark.parametrize('kind,bw', [(VF.CR, '2300'), (VF.CONNECT_RESPONSE_500, '500'),
                                  (VF.connect_response('500', 1), '500'),
                                  (VF.CONNECT_RESPONSE_2750, '2750')])
@pytest.mark.parametrize('new_bank', [False, True])
def test_changed_handshake_seed(kind, bw, new_bank):
    generated = replace(kind, seed_off=kind.seed_off + 173) if new_bank else kind
    tones = VF.handshake_tones('W1AW', generated)
    audio = np.concatenate([np.zeros(48000), MK.synth_tones(tones)])
    rows = scan.scan_audio(audio, ['W1AW'], recording='synthetic', bws=(bw,))
    assert len(rows) == 1
    frame = rows[0]
    assert frame['family'] == 'handshake'
    assert frame['demod'] is True
    assert frame['decode'] is (not new_bank)
    assert frame['verdict'] == ('candidate' if new_bank else 'decoded')
    assert frame['call'] == ('' if new_bank else 'W1AW')
    assert frame['t'] == pytest.approx(1, abs=.04)
    assert f'candidates={int(new_bank)}' in scan.summary(rows)


@pytest.mark.parametrize('level,bw', [(3, '2300'), (scan.RX.BASE_LEVELS['2750'], '2750')])
@pytest.mark.parametrize('bad_crc', [False, True])
def test_index_reference_lock_survives_bad_crc(level, bw, bad_crc):
    frame = TX.build_frame(b'bank scan'.ljust(TX.payload_bytes(level), b'\0'), level)
    if bad_crc:
        frame = frame[:-1] + bytes([frame[-1] ^ 0x80])
    audio = np.concatenate([np.zeros(48000), TX.synth_frame(frame, level), np.zeros(24000)])
    rows = scan.scan_audio(audio, [], bws=(bw,))
    assert len(rows) == 1
    r = rows[0]
    assert r['family'] == 'index'
    assert r['bw'] == bw
    assert r['demod'] is True
    assert r['metric'].startswith('24/24 refs')
    assert r['decode'] is (not bad_crc)
    assert r['verdict'] == ('candidate' if bad_crc else 'decoded')
    assert r['t'] == pytest.approx(1, abs=.05)


def test_metadata_sidecar_precedes_stamp_and_carries_fields(tmp_path):
    recording = tmp_path / 'k0si-20260918T000839Z-whole-e.flac'
    recording.with_suffix('.json').write_text(json.dumps({
        'utc_start': '2026-12-01T02:00:00+02:00', 'dial_khz': 7103.5,
        'receiver': 'rx1', 'target': 'K0SI', 'bw': '2750',
    }))
    facts = scan.metadata(recording)
    r = scan.row(recording, 72000, '', 'other', 'test', False, '', None, facts=facts)
    assert r['utc'] == '2026-12-01T00:00:01.500000Z'
    assert (r['dial_khz'], r['receiver'], r['target']) == (7103.5, 'rx1', 'K0SI')
    assert facts['bw'] == '2750'
    assert json.loads(json.dumps(r)) == r


def test_metadata_filename_stamp(tmp_path):
    recording = tmp_path / 'k0si-20260918T000839Z-whole-e.flac'
    facts = scan.metadata(recording)
    assert facts['start'] == datetime(2026, 9, 18, 0, 8, 39, tzinfo=timezone.utc)
    r = scan.row(recording, 48000, '', 'ack', 'connected-ack', True, '', None, facts=facts)
    assert r['utc'] == '2026-09-18T00:08:40Z'
    assert r['verdict'] == 'fixed'
    assert 'decode ratio=n/a' in scan.summary([r])
    assert scan.metadata(tmp_path / 'unstamped.wav')['start'] is None


def test_marginal_preamble_is_weak_and_shape_never_candidate():
    result = scan.M.Result('CR', 'calling a station not on the candidate list',
                           '0/31 payload, 8/10 preamble')
    r = scan.handshake_row('test', 0, result, {})
    assert r['demod'] is True and r['decode'] is False
    assert r['verdict'] == 'weak'
    result.quality = '0/31 payload, 9/10 preamble'
    assert scan.handshake_row('test', 0, result, {})['verdict'] == 'candidate'
    shape = scan.row('test', 0, '', 'other', 'one-hot burst', False, '', None, structure=True)
    assert shape['verdict'] == 'structure'


@pytest.mark.parametrize('bw,level', [(500, 7), (2300, 15)])
def test_ofdm_reports_each_crc_verdict(bw, level):
    from hfmodem.kestrel.tx import varaofdm_tx as otx
    frame = otx.build_frame(b'bank', 0x82, bw, level, caller='W1AW')
    damaged = frame[:-1] + bytes([frame[-1] ^ 1])
    frames = [frame, damaged] if scan.OFDM.ROWS[bw, level].qam else [damaged]
    audio = np.concatenate([np.zeros(48000), otx.render(frames, bw, level, TX.VB6Rnd()),
                            np.zeros(24000)])
    rows = scan.scan_audio(audio, [], bws=(str(bw),))
    assert len(rows) == len(frames)
    assert all(r['family'] == 'ofdm' and r['demod'] for r in rows)
    assert [r['decode'] for r in rows] == ([True, False] if len(frames) == 2 else [False])
    assert rows[-1]['verdict'] == 'candidate'
    assert rows == sorted(rows, key=lambda r: r['t'])


def test_bw500_two_frames_retain_separate_crc_verdicts():
    from hfmodem.kestrel.tx import varahf500_tx as tx500
    frame = tx500.build_frame(b'bank'.ljust(scan.V500.FRAME_PAYLOAD, b'\0'), 0x82)
    damaged = frame[:-1] + bytes([frame[-1] ^ 1])
    audio = np.concatenate([np.zeros(48000), tx500.synth_burst([frame, damaged]),
                            np.zeros(24000)])
    rows = scan.scan_audio(audio, [], bws=('500',))
    assert len(rows) == 2
    assert all(r['family'] == 'bw500' for r in rows)
    assert [r['demod'] for r in rows] == [True, False]
    assert [r['verdict'] for r in rows] == ['decoded', 'weak']
    assert rows[1]['t'] - rows[0]['t'] == pytest.approx(scan.V500.NSYM * scan.V500.H / scan.FS)


def test_scan_with_gateways_and_summary():
    rows = scan.scan([require_input(FIXTURES / 'link-frequency-0918/k0si-connect-response.wav')],
                     bws=('2300',), gateways=['K0SI'])
    assert len(rows) == 1 and rows[0]['call'] == 'K0SI'
    assert rows[0]['verdict'] == 'decoded'
    assert rows[0]['endpoint'] == 'gateway'
    assert json.loads(json.dumps(rows)) == rows
    assert 'decode ratio=1/1 (100.0%)' in scan.summary(rows)
    with pytest.raises(ValueError, match='bandwidths'):
        scan.scan([], bws=('1000',))


def test_index_search_keeps_frame_before_stronger_lock():
    level = 3
    frame = TX.build_frame(bytes(TX.payload_bytes(level)), level)
    first, second = TX.synth_frame(frame, level), TX.synth_frame(frame, level, over=None)
    record = scan.RX.RECORDS[level]
    refs = scan.RX._roles()[level][0]
    for col in refs[:4]:
        start = (record.lead + int(col)) * record.dw50
        first[start:start + record.dw50] = 0
    audio = np.concatenate([np.zeros(48000), first, second, np.zeros(24000)])
    rows = scan.scan_audio(audio, [], bws=('2300',))
    assert len(rows) == 2
    assert all(r['family'] == 'index' and r['decode'] for r in rows)
    assert rows[0]['t'] == pytest.approx(1, abs=.05)
    assert rows[1]['t'] - rows[0]['t'] == pytest.approx(record.ncols * record.dw50 / scan.FS, abs=.03)


def fake_ofdm(monkeypatch):
    monkeypatch.setattr(scan.OFDM, '_cell_grid', lambda seg: (seg, 0, 0))
    monkeypatch.setattr(scan.OFDM, 'locate', lambda cells, bw:
                        NS(score=1, start=0, frames=1, qam=True)
                        if len(cells) >= 20000 else None)
    def decode(seg, bw, *, on_symbols=None):
        if on_symbols:
            on_symbols(NS(frame_index=0, snr_db=10))
        return NS(quality=NS(snr_db=10), observations=(
            NS(ordinal=0, origin=NS(training_origin=0, end_sample=20000), body=None),))
    monkeypatch.setattr(scan.OFDM, 'decode_burst', decode)


def test_index_absolute_floor_before_fraction(monkeypatch):
    monkeypatch.setattr(scan.RX, 'index_guard', lambda seg, levels:
                        [(0, 15, 16, 0), (3, 20, 24, 0)])
    monkeypatch.setattr(scan.RX, 'decode_over', lambda *a, **k:
                        NS(frame_bytes=b'', quality=None, crc_ok=False))
    rows = scan.wide_rows('', np.zeros(20000), 0, 20000, ('2300',), {}, allow_ofdm=False)
    assert len(rows) == 1 and rows[0]['metric'].startswith('20/24 refs')


def test_ofdm_repeats_on_remaining_intervals(monkeypatch):
    fake_ofdm(monkeypatch)
    rows = scan.wide_rows('', np.zeros(40000), 0, 40000, ('500',), {})
    assert [r['t'] for r in rows] == [0, 20000 / scan.FS]


def test_index_leaves_unrelated_ofdm(monkeypatch):
    fake_ofdm(monkeypatch)
    monkeypatch.setattr(scan.RX, 'index_guard', lambda seg, levels:
                        [(3, 24, 24, 0)] if len(seg) == 500000 else [(3, 0, 24, 0)])
    monkeypatch.setattr(scan.RX, 'decode_over', lambda *a, **k:
                        NS(frame_bytes=b'', quality=None, crc_ok=False))
    rows = scan.wide_rows('', np.zeros(500000), 0, 500000, ('2300',), {})
    assert rows[0]['family'] == 'index'
    assert any(r['family'] == 'ofdm' for r in rows)


def test_ofdm_uses_each_frames_snr(monkeypatch):
    fake_ofdm(monkeypatch)
    def decode(seg, bw, *, on_symbols=None):
        if on_symbols:
            for i, snr in enumerate((12, -2)):
                on_symbols(NS(frame_index=i, snr_db=snr))
        return NS(quality=NS(snr_db=5), observations=tuple(
            NS(ordinal=i, origin=NS(training_origin=i * 20000, end_sample=(i+1)*20000),
               body=None) for i in range(2)))
    monkeypatch.setattr(scan.OFDM, 'decode_burst', decode)
    rows = scan.wide_rows('', np.zeros(40000), 0, 40000, ('500',), {})
    assert [r['verdict'] for r in rows] == ['candidate', 'weak']
    assert '12.0 dB' in rows[0]['metric'] and '-2.0 dB' in rows[1]['metric']


@pytest.mark.parametrize('handshake_bw', ['2300', '2750', None])
def test_bracket_subtracts_only_detected_frame_intervals(monkeypatch, handshake_bw):
    audio = np.zeros(1000000)
    result = scan.M.Result('CR', f'BW{handshake_bw}', '31/31 payload, 10/10 preamble')
    class Scanner:
        _span = 0
        def __init__(self, calls):
            self.done = False
        def push(self, chunk):
            if self.done:
                return []
            self.done = True
            return [(0, result)] if handshake_bw else []
    class Gate:
        def push(self, chunk):
            return []
        def flush(self):
            return [(0, audio)]
        def level_db(self, burst):
            return 0
        def reference(self):
            return 0
    monkeypatch.setattr(scan.M, 'HandshakeScanner', Scanner)
    monkeypatch.setattr(scan.M, 'MonitorGate', Gate)
    monkeypatch.setattr(scan.RX, 'detect_overs', lambda audio: [])
    narrow = scan.row('', 700000, '500', 'bw500', 'data', True, '', True)
    narrow['_end'] = 800000
    monkeypatch.setattr(scan, 'bw500_rows', lambda *a: [narrow])
    visited = []
    def wide(recording, audio, start, stop, *args, **kwargs):
        visited.append((start, stop))
        if start <= 400000 < stop:
            item = scan.row('', 400000, '2300', 'index', 'data', True, '', True)
            item['_end'] = 600000
            return [item]
        return []
    monkeypatch.setattr(scan, 'wide_rows', wide)
    monkeypatch.setattr(scan.M, 'classify', lambda *a, **k: NS(kind='CR'))
    rows = scan.scan_audio(audio, [], bws=('2300', '500'))
    assert any(r['family'] == 'index' for r in rows)
    assert any(r['family'] == 'bw500' for r in rows)
    assert sum(r['family'] == 'handshake' for r in rows) == int(handshake_bw == '2300')
    assert visited
    if handshake_bw:
        assert all(start > 0 for start, stop in visited)
    else:
        assert visited[0][0] == 0
    assert all('_end' not in r for r in rows)


def test_ofdm_separate_bursts_in_one_bracket():
    from hfmodem.kestrel.tx import varaofdm_tx as otx
    frame = otx.build_frame(b'bank', 0x82, 500, 7, caller='W1AW')
    burst = otx.render([frame], 500, 7, TX.VB6Rnd())
    gap = np.zeros(24000)
    audio = np.concatenate([gap, burst, gap, burst, gap, burst, gap])
    rows = scan.wide_rows('', audio, 0, len(audio), ('500',), {})
    assert len(rows) == 3
    assert all(r['family'] == 'ofdm' and r['decode'] for r in rows)
    assert sorted(r['t'] for r in rows) == pytest.approx(
        [(len(gap) + i * (len(burst) + len(gap))) / scan.FS for i in range(3)], abs=.03)


@pytest.mark.parametrize('rate', [11999, 12000, 48000])
def test_to48k_keeps_the_header_rate(rate):
    audio = np.sin(2 * np.pi * 1000 * np.arange(rate) / rate)
    result = scan.to48k(audio, rate)
    assert len(result) == scan.FS
    spectrum = abs(np.fft.rfft(result))
    assert np.fft.rfftfreq(len(result), 1 / scan.FS)[spectrum.argmax()] == pytest.approx(1000, abs=1)


@pytest.mark.parametrize('flac', [False, True])
def test_read_native_rate(tmp_path, flac):
    path = tmp_path / 'native.wav'
    audio = np.sin(2 * np.pi * 1000 * np.arange(12000) / 11999)
    scan.wav.write(path, audio, 11999)
    if flac:
        scan.wav.store(path)
        assert path.with_suffix('.flac').exists()
    result, rate = scan.read(path)
    assert rate == 11999
    assert len(result) == len(audio)
    assert result == pytest.approx(audio, abs=1 / 32768)


def test_harvest_cq_and_beacon():
    from hfmodem.kestrel.tx.cq import synth_cq
    from hfmodem.kestrel.tx.beacon import synth_beacon
    gap = np.zeros(scan.FS)
    audio = np.concatenate([gap, synth_cq('K4RKP-1', 500), gap,
                            synth_beacon('20CEN51WNN9MUF'), gap])
    audio = scan.resample_poly(audio, 1, 4)
    assert scan.harvest(audio, 12000) >= {'K4RKP-1', 'K4RKP', 'N9MUF'}


def test_connect_retry(tmp_path):
    audio = np.concatenate([np.zeros(scan.FS),
                            MK.synth_tones(VF.handshake_tones('W1AW', VF.connect_request('500')))])
    path = tmp_path / 'connect.wav'
    rows = scan.scan_audio(audio, ['K1ABC'], recording=path, bws=('500',))
    assert len(rows) == 1 and rows[0]['verdict'] == 'candidate'
    assert json.loads(json.dumps(rows)) == rows
    reads = []
    def read(path):
        reads.append(path)
        return audio, 48000.0
    assert scan.retry(rows, ['W1AW'], ('500',), read=read) == 1
    assert reads == [str(path)]
    assert rows[0]['call'] == 'W1AW' and rows[0]['verdict'] == 'decoded'


def test_harvest_reaches_handshake(tmp_path):
    from hfmodem.kestrel.tx.cq import synth_cq
    audio = np.concatenate([np.zeros(scan.FS), synth_cq('W1AW', 500),
                            np.zeros(3 * scan.FS),
                            MK.synth_tones(VF.handshake_tones('W1AW', VF.connect_request('500'))),
                            np.zeros(scan.FS)])
    path = tmp_path / 'cq-connect.wav'
    scan.wav.write(path, scan.resample_poly(audio, 1, 4), 12000)
    rows = scan.scan([tmp_path], bws=('500',))
    handshakes = [r for r in rows if r['family'] == 'handshake']
    assert handshakes
    assert all(r['call'] == 'W1AW' and r['verdict'] == 'decoded' for r in handshakes)


@pytest.mark.parametrize('bw,level', [(500, 7), (500, 12), (2300, 11), (2300, 15), (2750, 16)])
def test_ofdm_bandwidth_label(bw, level):
    from hfmodem.kestrel.tx import varaofdm_tx as otx
    frame = otx.build_frame(b'bank', 0x82, bw, level, caller='W1AW')
    audio = np.concatenate([np.zeros(scan.FS), otx.render([frame], bw, level, TX.VB6Rnd()),
                            np.zeros(24000)])
    rows = [r for r in scan.scan_audio(audio, []) if r['family'] == 'ofdm']
    assert rows
    assert all(r['bw'] == str(bw) for r in rows)


def test_ofdm_noise_is_not_labelled_narrow():
    cells = np.random.default_rng(1).normal(size=(400, 64)) + 0j
    locks = [(bw, NS(qam=True, start=0, frames=1, score=1)) for bw in scan.BANDWIDTHS]
    assert scan.ofdm_bandwidth(cells, locks)[0] == '2750'


def test_harvest_broadcast_source_and_flush(monkeypatch):
    chunks = []
    class Detector:
        def __init__(self, rate):
            assert rate == 12000
        def feed(self, audio):
            chunks.append(len(audio))
            if len(chunks) == 21:
                return [NS(source='k4rkp-1'), NS(text='unrelated text')]
            return []
    monkeypatch.setattr(scan, 'CQDetector', Detector)
    assert scan.harvest(np.zeros(12000), 12000) == {'K4RKP-1', 'K4RKP'}
    assert chunks == [12000] * 21


def test_retry_groups_recordings(tmp_path, monkeypatch):
    result = scan.M.Result('CR', '', '0/31 payload, 10/10 preamble', offset_hz=23.4)
    path = tmp_path / 'retry.wav'
    scan.wav.write(path, np.zeros(100), scan.FS, utc_start='2026-11-11T00:00:00Z')
    rows = [scan.handshake_row(path, sample, result, {}) for sample in (48000, 96000)]
    rows.append(scan.row('ignored.wav', 0, '', 'other', 'data', False, '', False))
    reads = []
    def read(path):
        reads.append(path)
        return np.zeros(100), 48000
    def confirm(audio, sample, rebuilt, calls, bws):
        assert sample in (48000, 96000)
        assert rebuilt.kind == 'CR' and rebuilt.offset_hz == 23.4
        return replace(rebuilt, info='BW500', gateway='W1AW')
    monkeypatch.setattr(scan, 'current_handshake', confirm)
    assert scan.retry(rows, ['W1AW'], ('500',), read=read) == 2
    assert reads == [str(path)]
    assert rows[0]['utc'] == '2026-11-11T00:00:01Z'
    assert rows[1]['utc'] == '2026-11-11T00:00:02Z'
    assert all(r['call'] == 'W1AW' for r in rows[:2])


@pytest.mark.parametrize('bw,level', sorted(scan.TONE.ROWS))
@pytest.mark.parametrize('new_bank', [False, True])
def test_tone_geometry_and_current_tables(bw, level, new_bank, monkeypatch):
    from hfmodem.kestrel.tx import varatone_tx as tx
    rec = scan.TONE.ROWS[bw, level]
    frame = tx.build_frame(b'bank', 0x82, rec, caller='W1AW')
    if new_bank:
        perms = scan.TONE._perms
        with monkeypatch.context() as patch:
            patch.setattr(scan.TONE, '_perms', lambda r: tuple(np.roll(p, 17) for p in perms(r)))
            cells = tx.cells([frame], rec, TX.VB6Rnd())
        burst = tx.render(cells, rec)
    else:
        burst = tx.synth_frames([frame], bw, level, TX.VB6Rnd())
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(4096)])
    rows = scan.tone_rows('synthetic', audio, scan.FS, scan.FS + len(burst),
                          scan.BANDWIDTHS, {})
    assert len(rows) == 1
    r = rows[0]
    assert (r['family'], r['bw']) == ('tone', str(bw))
    if bw == 500 and level == 5 and new_bank:
        assert r['level'] is None and r['levels'] == [4, 5]
    else:
        assert r['level'] == level
    assert r['verdict'] == ('candidate' if new_bank else 'decoded')
    assert r['decode'] is (not new_bank)
    assert r['t'] == pytest.approx(1, abs=.05)
    label = '/'.join(map(str, r['levels']))
    assert f'L{label} unknown: decoded={int(not new_bank)} candidates={int(new_bank)}' in scan.summary(rows)


def test_tone_in_scan_audio():
    from hfmodem.kestrel.tx import varatone_tx as tx
    burst = tx.synth_burst(b'bank', 2750, 8, 0x82, TX.VB6Rnd(), caller='W1AW')
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(scan.FS)])
    rows = scan.scan_audio(audio, [])
    assert len(rows) == 1
    assert (rows[0]['family'], rows[0]['bw'], rows[0]['level']) == ('tone', '2750', 8)
    assert rows[0]['decode'] is True


@pytest.mark.parametrize('clean', [True, False])
def test_tone_overrides_weak_ofdm_lock(monkeypatch, clean):
    from hfmodem.kestrel.tx import varatone_tx as tx
    rec = scan.TONE.ROWS[2750, 5]
    frame = tx.build_frame(b'bank', 0x82, rec, caller='W1AW')
    if not clean:
        frame = frame[:-1] + bytes([frame[-1] ^ 1])
    burst = tx.synth_frames([frame], 2750, 5, TX.VB6Rnd())
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(scan.FS)])
    monkeypatch.setattr(scan.OFDM, 'locate', lambda cells, bw:
                        NS(score=.55, start=0, frames=1, qam=True))
    def decode(seg, bw, *, on_symbols):
        on_symbols(NS(frame_index=0, snr_db=-5))
        return NS(observations=(NS(ordinal=0, body=None,
                  origin=NS(training_origin=0, end_sample=len(seg))),))
    monkeypatch.setattr(scan.OFDM, 'decode_burst', decode)
    rows = scan.scan_audio(audio, [], bws=('2750',))
    assert len(rows) == 1
    assert (rows[0]['family'], rows[0]['level']) == ('tone', 5)
    assert rows[0]['decode'] is clean
    assert rows[0]['verdict'] == ('decoded' if clean else 'candidate')


@pytest.mark.parametrize('decoded,snr', [(True, -5), (False, 10)])
def test_tone_does_not_preempt_protected_ofdm(monkeypatch, decoded, snr):
    from hfmodem.kestrel.tx import varaofdm_tx as tx
    frame = tx.build_frame(b'bank', 0x82, 2300, 10, caller='W1AW')
    burst = tx.render([frame], 2300, 10, TX.VB6Rnd())
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(scan.FS)])
    def decode(seg, bw, *, on_symbols):
        on_symbols(NS(frame_index=0, snr_db=snr))
        return NS(observations=(NS(ordinal=0, body=b'clean' if decoded else None,
                  origin=NS(training_origin=0, end_sample=len(seg))),))
    monkeypatch.setattr(scan.OFDM, 'decode_burst', decode)
    monkeypatch.setattr(scan, 'tone_rows', lambda *a: pytest.fail('protected OFDM reached tone fit'))
    rows = scan.scan_audio(audio, [], bws=('2300',))
    assert rows and all(r['family'] == 'ofdm' for r in rows)


def test_tone_rejects_noise_and_continuous_carriers():
    rec = scan.TONE.ROWS[2300, 5]
    n = rec.nsym * 512 + len(rec.taps)
    t = np.arange(n) / scan.FS
    for burst in (np.random.default_rng(6).normal(size=n),
                  sum(np.sin(2 * np.pi * f * t) for f in rec.centres)):
        audio = np.pad(burst, (4096, 4096))
        assert not scan.tone_rows('', audio, 4096, 4096 + n, scan.BANDWIDTHS, {})


def timeline():
    frames = []
    for t, kind, family, call in [(0, 'CR', 'handshake', 'K0SI'),
                                   (3, 'connect-response', 'handshake', 'K0SI'),
                                   (5, 'link-setup', 'index', 'W1AW'),
                                   (9, 'data', 'tone', ''),
                                   (14, 'data-ack', 'token', ''),
                                   (16, 'data', 'tone', ''),
                                   (40, 'data', 'tone', '')]:
        r = scan.row('test', t * scan.FS, '2300', family, kind, True, '', True, call)
        r['end_t'] = t + 1
        if family == 'tone':
            r.update(level=5, levels=[5])
        frames.append(r)
    return frames


def test_role_timeline_and_gateway_summary():
    rows = scan.attribute_roles(timeline(), ['K0SI'])
    assert [r['role'] for r in rows] == ['caller', 'called', 'caller', 'called',
                                       'caller', 'called', 'unknown']
    assert [r['station'] for r in rows] == ['W1AW', 'K0SI', 'W1AW', 'K0SI',
                                          'W1AW', 'K0SI', '']
    assert [r['endpoint'] for r in rows[3:]] == ['gateway', 'client', 'gateway', 'unknown']
    assert 'L5 gateway: decoded=2 candidates=0' in scan.summary(rows)


def test_role_frames_share_one_over():
    rows = timeline()[:4]
    companion = dict(rows[-1], t=10, end_t=11)
    rows.append(companion)
    scan.attribute_roles(rows)
    assert companion['role'] == 'called'
    assert companion['station'] == 'K0SI'


def test_role_session_survives_unclassified_bursts_and_retries():
    rows = timeline()[:4]
    rows[1].update(t=15, end_t=16)
    rows[2].update(t=18, end_t=22)
    rows[3].update(t=25, end_t=29)
    retry = dict(rows[0], t=8, end_t=9)
    noise = [scan.row('test', t * scan.FS, '', 'other', 'unknown', False, '', None)
             for t in (3, 12, 17, 23)]
    for r in noise:
        r['end_t'] = r['t'] + .5
    rows += [retry] + noise
    scan.attribute_roles(rows, ['K0SI'])
    assert rows[0]['station'] == retry['station'] == 'W1AW'
    assert rows[1]['role'] == 'called' and rows[1]['station'] == 'K0SI'
    assert rows[3]['role'] == 'called' and rows[3]['endpoint'] == 'gateway'
    assert all(r['role'] == 'unknown' and r['called'] == 'K0SI' for r in noise)


@pytest.mark.parametrize('bw', ['2300', '2750'])
@pytest.mark.parametrize('is_request', [True, False])
def test_recover_short_handshake_from_unclassified_bracket(bw, is_request):
    kind = VF.connect_request_retry(bw) if is_request else VF.chat_setup_response(bw)
    burst = MK.synth_tones(VF.handshake_tones('K0SI', kind))
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(scan.FS)])
    item = scan.row('test', scan.FS, '', 'other', 'one-hot burst', False, '', None)
    item['end_t'] = 1 + len(burst) / scan.FS
    scan.recover_handshakes([item], audio, ['K0SI'], (bw,), {})
    assert (item['family'], item['kind'], item['call'], item['bw']) == (
        'handshake', 'CR' if is_request else 'connect-response', 'K0SI', bw)
    assert item['decode'] is True
    assert item['t'] == pytest.approx(1, abs=.03)


@pytest.mark.parametrize('sender,kind,next_role', [
    ('caller', VF.SESSION_CONFIRM, 'called'),
    ('called', VF.SESSION_DRAINED_RESPONDER, 'caller'),
    ('called', VF.SESSION_RESPONDER_IDLE, 'called'),
])
def test_current_control_anchors_roles_through_unclassified_bursts(sender, kind, next_role):
    kind = replace(kind, tones=VF.ALPHABETS['2750'])
    call = 'W1AW' if kind.keyed_by == 'caller' else 'K0SI'
    burst = MK.synth_tones(VF.handshake_tones(call, kind))
    audio = np.concatenate([np.zeros(7 * scan.FS), burst, np.zeros(scan.FS)])
    rows = timeline()[:3]
    item = scan.row('test', 7 * scan.FS, '', 'other', 'one-hot burst', False, '', None)
    item['end_t'] = 7 + len(burst) / scan.FS
    rows.append(item)
    rows.append(dict(timeline()[3], t=item['end_t'] + .2, end_t=item['end_t'] + 4.3))
    scan.attribute_roles(rows)
    scan.control_roles(rows, audio, ('2750',))
    scan.attribute_roles(rows, ['K0SI'])
    assert item['sender_role'] == item['role'] == sender
    assert rows[-1]['role'] == next_role


def test_current_tone_decode_rescues_incomplete_envelope_fit(monkeypatch):
    from hfmodem.kestrel.tx import varatone_tx as tx
    burst = tx.synth_burst(b'bank', 2750, 5, 0x82, TX.VB6Rnd(), caller='W1AW')
    audio = np.concatenate([np.zeros(scan.FS), burst, np.zeros(scan.FS)])
    monkeypatch.setattr(scan, '_tone_choices', lambda *a, **k: [])
    rows = scan.tone_rows('test', audio, 2 * scan.FS, 4 * scan.FS, ('2750',), {})
    assert len(rows) == 1 and rows[0]['decode'] is True
    assert rows[0]['level'] == 5 and rows[0]['t'] == pytest.approx(1, abs=.05)


def test_role_missing_ack_keeps_identity_but_stops_turn_inference():
    rows = timeline()[:4]
    rows.append(dict(rows[-1], t=14, end_t=18))
    scan.attribute_roles(rows, ['K0SI'])
    assert rows[-1]['role'] == 'unknown'
    assert (rows[-1]['caller'], rows[-1]['called']) == ('W1AW', 'K0SI')
    rows.insert(-1, dict(rows[0], t=12, end_t=13, family='ack', kind='connected-ack',
                         sender_unresolved=True, call=''))
    scan.attribute_roles(rows, ['K0SI'])
    assert rows[-2]['role'] == rows[-1]['role'] == 'unknown'
    assert rows[-1]['called'] == 'K0SI'


@pytest.mark.parametrize('kind', ['data-ack', 'nak'])
def test_role_control_answers_even_without_an_idle_gap(kind):
    rows = timeline()[:4]
    answer = scan.row('test', 10 * scan.FS, '2300', 'token', kind, True, '', None)
    answer['end_t'] = 10.5
    rows.append(answer)
    scan.attribute_roles(rows)
    assert answer['role'] == 'caller' and answer['station'] == 'W1AW'


def test_role_explicit_evidence_overrides_turn_continuity():
    rows = timeline()[:3]
    response = scan.row('test', 6 * scan.FS, '2300', 'handshake', 'connect-response',
                        True, '', True, 'K0SI')
    rows.append(response)
    scan.attribute_roles(rows)
    assert response['role'] == 'called' and response['station'] == 'K0SI'


def test_role_conflict_and_overlap_break_inference():
    rows = timeline()[:4]
    rows.append(dict(rows[-1], t=9.5, end_t=12))
    rows.append(dict(rows[-1], t=13, end_t=14))
    scan.attribute_roles(rows)
    assert [r['role'] for r in rows[-2:]] == ['unknown', 'unknown']
    rows = timeline()[:3]
    rows.append(scan.row('test', 7 * scan.FS, '2300', 'handshake', 'connect-response',
                         True, '', True, 'N0AAA'))
    rows.append(dict(timeline()[3], t=10))
    scan.attribute_roles(rows)
    assert rows[-2]['role'] == 'called' and rows[-2]['station'] == 'N0AAA'
    assert rows[-1]['station'] == ''


@pytest.mark.parametrize('family,kind', [('bw500', 'link-setup'), ('index', 'link-setup'),
                                        ('handshake', 'CR')])
def test_scan_retries_only_outdated_calls(tmp_path, monkeypatch, family, kind):
    paths = [tmp_path / f'{i}.wav' for i in range(3)]
    reads, candidates, retried = [], [], []
    def read(path):
        reads.append(path)
        return np.zeros(1), 48000
    def harvest(audio, rate):
        return {'N0AAA'}
    def scan_audio(audio, calls, *, recording, **kwargs):
        candidates.append(set(calls))
        index = paths.index(recording)
        return [scan.row(recording, 0, '500', family, kind, True, '', True,
                         'W1AW-1' if index == 1 else '')]
    def retry(rows, calls, bws, *, read):
        retried.extend(rows)
        assert set(calls) == {'N0AAA', 'W1AW', 'W1AW-1'}
        return 0
    monkeypatch.setattr(scan, 'read', read)
    monkeypatch.setattr(scan, 'harvest', harvest)
    monkeypatch.setattr(scan, 'scan_audio', scan_audio)
    monkeypatch.setattr(scan, 'retry', retry)
    scan.scan(paths)
    assert reads == paths
    assert candidates == [{'N0AAA'}, {'N0AAA'}, {'N0AAA', 'W1AW', 'W1AW-1'}]
    assert [r['recording'] for r in retried] == [str(p) for p in paths[:2]]


def test_harvest_takes_the_sender_from_an_advanced_beacon_text(monkeypatch):
    texts = ['21AEN63bcW9SSJ  ', '20BFN20xxK0SI', 'not a beacon']
    detector = NS(feed=lambda samples: [NS(text=texts.pop(0))] if texts else [])
    monkeypatch.setattr(scan, 'CQDetector', lambda rate: detector)
    assert scan.harvest(np.zeros(48000), 48000) == {'W9SSJ', 'K0SI'}


def test_an_undecoded_handshake_keeps_the_calls_the_recordings_named(tmp_path, monkeypatch):
    paths = [tmp_path / f'{i}.wav' for i in range(2)]
    monkeypatch.setattr(scan, 'read', lambda path: (np.zeros(1), 48000))
    monkeypatch.setattr(scan, 'harvest', lambda audio, rate: {'N0AAA'} if rate else set())
    monkeypatch.setattr(scan, 'retry', lambda rows, calls, bws, *, read: 0)
    monkeypatch.setattr(scan, 'scan_audio', lambda audio, calls, *, recording, **kw: [
        scan.row(recording, 0, '500', 'handshake', 'CR', True, '', False, ''),
        scan.row(recording, 1, '500', 'bw500', 'link-setup', True, '', True, 'W1AW-1')])
    rows = scan.scan(paths)
    handshakes = [r for r in rows if r['family'] == 'handshake']
    assert handshakes and all(r['heard'] == ['N0AAA', 'W1AW', 'W1AW-1'] for r in handshakes)
    assert all('heard' not in r for r in rows if r['family'] != 'handshake')
