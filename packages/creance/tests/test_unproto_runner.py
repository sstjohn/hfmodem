# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
import io
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import resample_poly

from creance.monitor.activity import Detection
from creance.monitor.runners import shrike_runner as runner
from creance.monitor.transport import Record
from hfmodem.shrike import pactor1, ptc, onair, rxfront, session
from hfmodem.tests import evidence
from hfmodem.tests.shrike.test_unproto_rx import FIXTURES


def replay(monkeypatch, records, options=(), *, only=True):
    rows, calls = [], []
    def forbidden(*a, **kw):
        calls.append((a, kw))
        pytest.fail('passive delivery reached a host/session/TX path')
    monkeypatch.setattr(runner.sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(
        b''.join(r.encode() for r in records))))
    monkeypatch.setattr(runner, '_emit', rows.append)
    monkeypatch.setattr(onair, '_SessionRx', forbidden)
    monkeypatch.setattr(ptc, 'PtcHost', forbidden)
    monkeypatch.setattr(pactor1, 'packet_signal', forbidden)
    monkeypatch.setattr(pactor1, 'data_signal', forbidden)
    for name in ('key', 'ptt', 'cat', 'transmit'):
        monkeypatch.setattr(session, name, forbidden, raising=False)
    monkeypatch.setattr(rxfront, 'decode_events', forbidden if only else lambda *a, **kw: iter(()))
    assert runner.main(['--indexed-v1', '--unproto-only' if only else '--unproto', *options]) == 0
    assert calls == []
    return rows


@pytest.mark.parametrize('options', [(), ('--centre', '1500', '--shape', 'pair')])
def test_owned_chunks_deliver_messages_without_session_or_tx(monkeypatch, options):
    if not evidence.private_source_tree(evidence.TREE, evidence.RECORD):
        evidence.require_input(FIXTURES / 'n1zzz-k9dxi.wav')
    fs, pcm = wavfile.read(FIXTURES/'n1zzz-k9dxi.wav')
    assert fs == 12000
    pcm = np.rint(resample_poly(pcm.astype(float), 4, 1)).clip(-32768, 32767).astype('<i2')
    base, epoch = 480000, 7
    records = [Record('pcm', epoch, base+i, len(pcm[i:i+7919]), pcm[i:i+7919].tobytes())
               for i in range(0, len(pcm), 7919)]
    records.append(Record('eof', epoch, base+len(pcm), 0))
    rows = replay(monkeypatch, records, options)
    envelope, = [r for r in rows if r.get('kind') == 'SAFECOMLINK']
    assert bytes.fromhex(envelope['monitor']['raw']) == b'<1|N1ZZZ|0I|FN21BG|l>'
    assert envelope['monitor']['check_status'] == 'unverified'
    assert envelope['grade'] == 'tentative'
    assert envelope['monitor']['epoch'] == epoch
    obs = [r for r in rows if r.get('kind') == 'UNPROTO-OBSERVATION']
    assert len(obs) == 8
    assert all(r['monitor']['first_sample'] >= base and r['monitor']['epoch'] == epoch for r in obs)
    assert all(Detection.from_json(r).monitor == r['monitor'] for r in obs + [envelope])
    assert next(r['unproto_stats'] for r in rows if 'unproto_stats' in r)['repeats'] == 4


@pytest.mark.parametrize('boundary', ['transport', 'range', 'restart', 'overlap', 'lag'])
def test_all_runner_boundaries_reach_passive_collector(monkeypatch, boundary):
    records = [Record('pcm', 1, 0, 4800, bytes(9600))]
    if boundary == 'transport':
        records += [Record('gap', 1, 4800, 4800), Record('pcm', 1, 9600, 4800, bytes(9600))]
    elif boundary == 'range':
        records += [Record('pcm', 1, 9600, 4800, bytes(9600))]
    elif boundary == 'overlap':
        records += [Record('pcm', 1, 2400, 4800, bytes(9600))]
    elif boundary == 'restart':
        records += [Record('pcm', 2, 0, 4800, bytes(9600))]
    else:
        records += [Record('pcm', 1, 4800, 31*48000, bytes(62*48000))]
    end = records[-1]
    records += [Record('eof', end.epoch, end.t0+end.count, 0)]
    rows = replay(monkeypatch, records)
    gaps = [r['monitor'] for r in rows if r.get('kind') == 'UNPROTO-GAP']
    assert [g['reason'] for g in gaps] == ['range' if boundary == 'overlap' else boundary]
    assert gaps[0]['epoch'] == (2 if boundary == 'restart' else 1)
    assert gaps[0]['lost_samples'] == (0 if boundary == 'restart' else
                                     (25*48000 + 4800) if boundary == 'lag' else
                                     2400 if boundary == 'overlap' else 4800)


def test_final_short_window_flushes_and_retains_fragment(monkeypatch):
    x = pactor1.packet_signal(b'<1|N1ZZZ')
    pcm = np.rint(x*32768).astype('<i2')
    rows = replay(monkeypatch, [Record('pcm', 3, 0, len(pcm), pcm.tobytes()),
                               Record('eof', 3, len(pcm), 0)])
    fragment, = [r for r in rows if r.get('kind') == 'FRAGMENT']
    assert fragment['monitor']['reason'] == 'eof'
    assert bytes.fromhex(fragment['monitor']['raw']) == b'<1|N1ZZZ'
    assert not [r for r in rows if r.get('kind') == 'SAFECOMLINK']


def test_opt_in_tee_uses_the_existing_runner_chunks(monkeypatch):
    x = pactor1.packet_signal(b'1kj5xf\r')
    pcm = np.rint(x*32768).astype('<i2')
    rows = replay(monkeypatch, [Record('pcm', 4, 0, len(pcm), pcm.tobytes()),
                               Record('eof', 4, len(pcm), 0)],
                  ('--centre', '1500', '--shape', 'pair'), only=False)
    assert len([r for r in rows if r.get('kind') == 'UNPROTO-OBSERVATION']) == 1
    assert not [r for r in rows if r.get('kind') == 'SAFECOMLINK']


def test_application_expiry_advances_under_only_rf_repeats(monkeypatch):
    from hfmodem.tests.shrike.test_unproto_stream import observation
    rows = []
    monkeypatch.setattr(runner, '_emit', rows.append)
    delivery = runner.UnprotoDelivery('test')
    for i in range(32):
        delivery.deliver(delivery.collector.accept_observation(observation(b'<1|X', second=i)))
    fragments = [r for r in rows if r.get('kind') == 'FRAGMENT']
    assert len(fragments) == 1 and fragments[0]['monitor']['reason'] == 'expiry'
    assert not [r for r in rows if r.get('kind') == 'SAFECOMLINK']


@pytest.mark.parametrize('options,only', [((), True), (('--centre', '1500', '--shape', 'pair'), True),
                                        (('--centre', '1500', '--shape', 'pair'), False)])
def test_rup_and_p1_share_owned_path_with_zero_tx(monkeypatch, options, only):
    from hfmodem.tests.shrike.test_rup import FIXTURES as RUP_FIXTURES
    if not evidence.private_source_tree(evidence.TREE, evidence.RECORD):
        evidence.require_input(RUP_FIXTURES / 'n1zzz-k9dxi.wav')
        evidence.require_input(FIXTURES / 'n1zzz-k9dxi.wav')
    _, rup_pcm = wavfile.read(RUP_FIXTURES / 'n1zzz-k9dxi.wav')
    _, p1_pcm = wavfile.read(FIXTURES / 'n1zzz-k9dxi.wav')
    pcm = np.rint(resample_poly(np.r_[rup_pcm, p1_pcm].astype(float), 4, 1)).clip(-32768, 32767).astype('<i2')
    base, epoch = 960000, 5
    records = [Record('pcm', epoch, base+i, len(pcm[i:i+7919]), pcm[i:i+7919].tobytes())
               for i in range(0, len(pcm), 7919)]
    records.append(Record('eof', epoch, base+len(pcm), 0))
    rows = replay(monkeypatch, records, options, only=only)
    beacon, = [r for r in rows if r.get('kind') == 'RUP-BEACON']
    assert beacon['protocol'] == 'RUP' and beacon['grade'] == 'confirmed'
    assert beacon['monitor']['raw'] == '8ae7fbf20d7920a303095fe8'
    assert beacon['monitor']['epoch'] == epoch
    assert beacon['monitor']['end_sample'] - beacon['monitor']['first_sample'] == 657920
    assert beacon['monitor']['first_sample'] >= base
    assert any(r.get('kind') == 'SAFECOMLINK' for r in rows)
    assert next(r['rup_stats'] for r in rows if 'rup_stats' in r)['observations'] == 1


@pytest.mark.parametrize('boundary', ['transport', 'range', 'restart', 'overlap'])
def test_runner_gap_retires_partial_rup(monkeypatch, boundary):
    from hfmodem.tests.shrike.rup_support import waveform
    x = waveform() * .2
    pcm = np.rint(resample_poly(x, 4, 1)*32768).clip(-32768, 32767).astype('<i2')
    split = 8*48000
    records = [Record('pcm', 1, 0, split, pcm[:split].tobytes())]
    epoch, start = (2, 0) if boundary == 'restart' else (1, split + (-1 if boundary == 'overlap' else 1))
    if boundary == 'transport':
        records.append(Record('gap', 1, split, 1))
    records += [Record('pcm', epoch, start, len(pcm)-split, pcm[split:].tobytes()),
                Record('eof', epoch, start+len(pcm)-split, 0)]
    rows = replay(monkeypatch, records)
    assert not any(r.get('kind') == 'RUP-BEACON' for r in rows)



def test_rup_offset_uses_channel_translation(monkeypatch):
    from hfmodem.shrike import rup
    from hfmodem.tests.shrike.rup_support import frame
    raw = frame()
    rows = []
    monkeypatch.setattr(runner, '_emit', rows.append)
    delivery = runner.UnprotoDelivery('1700', lambda hz: hz + 200)
    delivery.rup_observations([rup.Observation(raw, rup.decode_fields(raw), 0, 657920,
                                              35., -4., '1700', 1)])
    assert rows[0]['offset_hz'] == 235
