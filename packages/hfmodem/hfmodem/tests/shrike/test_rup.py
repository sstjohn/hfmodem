# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import rup
from hfmodem.tests import evidence
from hfmodem.tests.shrike.rup_support import frame, waveform

FIXTURES = Path(__file__).parent / 'fixtures' / 'rup-1203'
MANIFEST = evidence.source_fixture_manifest(FIXTURES / 'manifest.json')
ROWS = MANIFEST['fixtures'] if MANIFEST is not None else [None]


@pytest.mark.parametrize('row', ROWS, ids=lambda r: r['expected']['call'] if r else 'missing-recordings')
def test_closed_recording(row):
    if MANIFEST is None:
        evidence.require_input(FIXTURES / 'manifest.json')
    fs, pcm = wavfile.read(FIXTURES / row['file'])
    assert fs == row['output_rate'] and len(pcm) == row['output_samples']
    obs, = rup.observe(pcm.astype(float) / 32768, source='fixture', epoch=4, first_sample=123)
    expected = row['expected']
    assert obs.raw.hex() == expected['raw']
    assert (obs.call, obs.tag.raw, obs.locator, obs.x) == tuple(expected[k] for k in ('call', 'tag', 'locator', 'x'))
    assert frame(obs.call, obs.tag.raw, obs.locator, obs.x) == obs.raw
    assert abs(obs.first_sample - 123 - row['first_sample']) <= 24
    assert obs.end_sample - obs.first_sample == 164480
    assert obs.frequency_offset == pytest.approx(row['frequency_offset'], abs=2)
    assert obs.snr_db == pytest.approx(row['snr_db'], abs=.25)
    assert (obs.source, obs.epoch) == ('fixture', 4)
    with pytest.raises(FrozenInstanceError):
        obs.raw = b''


@pytest.mark.parametrize('offset,timing,noise,fading', [
    (0, 0, 0, False), (1000, 713, .2, False), (-1000, 11317, .2, False),
    (1000, 0, .2, False), (-1000, 0, .2, False),
    (617.3, 279, .4, True), (-438.7, 6503, .6, True), (2.7, 19007, .8, True),
])
def test_synthetic_offsets_noise_fading(offset, timing, noise, fading):
    x = waveform(offset=offset, timing=timing, noise=noise, fading=fading)
    collector = rup.Collector(source='synthetic')
    observations = []
    for i in range(0, len(x), 1379):
        observations.extend(collector.push(x[i:i+1379], 70000+i, epoch=3))
    observations.extend(collector.flush())
    obs, = observations
    assert obs.raw == frame()
    assert obs.end_sample - obs.first_sample == 164480
    assert abs(obs.first_sample - 70000 - timing) < 120
    assert abs(obs.frequency_offset - offset) < 60
    assert np.isfinite(obs.snr_db)


@pytest.mark.parametrize('raw,reason', [(frame(layout=8), 'unknown layout'),
                                      (frame(locator='FN21YA'), 'field range'),
                                      (frame(call=''), 'field range')])
def test_unknown_crc_valid_layout_is_reported_raw(raw, reason):
    obs, = rup.observe(waveform(raw))
    assert obs.raw == raw and obs.call is None
    assert obs.fields.reason == reason
    assert raw.hex() in obs.render()


def test_crc_failure_noise_and_p4_are_not_rup():
    corrupt = bytearray(frame())
    corrupt[-1] ^= 1
    assert rup.observe(waveform(bytes(corrupt))) == []
    assert rup.observe(np.random.default_rng(39).normal(size=16*12000)) == []
    # P4's repeated SF16 spreading has neither the chirp nor the RUP prefix.
    from hfmodem.shrike.p4sig import SPREAD16
    from hfmodem.shrike.p4rx import RRC_TAPS
    from scipy import signal
    rng = np.random.default_rng(8)
    chips = (rng.choice([1, -1, 1j, -1j], 1800)[:, None] * SPREAD16).ravel()
    z = signal.resample_poly(signal.upfirdn(RRC_TAPS, chips, up=16), 5, 12)[:16*12000]
    x = (z * np.exp(2j*np.pi*1500*np.arange(len(z))/12000)).real
    assert rup.observe(x) == []


def test_recorded_p1_is_not_rup():
    path = FIXTURES.parent / 'unproto-1203' / 'n1zzz-k9dxi.wav'
    if not evidence.private_source_tree(evidence.TREE, evidence.RECORD):
        evidence.require_input(path)
    fs, pcm = wavfile.read(path)
    assert rup.observe(np.pad(pcm.astype(float)/32768, (0, 4*fs))) == []


@pytest.mark.parametrize('boundary', ['gap', 'range', 'epoch'])
def test_partial_frame_never_crosses_boundary(boundary):
    x = waveform()
    c = rup.Collector()
    assert c.push(x[:90000], 0) == []
    if boundary == 'gap':
        assert c.gap() == []
    assert c.push(x[90000:], 90001 if boundary == 'range' else 90000,
                  epoch=int(boundary == 'epoch')) + c.flush() == []
    assert c.push(x, 500000, epoch=2) + c.flush()


def test_tailbiting_wrap_and_soft_errors():
    from hfmodem.shrike.coding import CODE_K9
    rng = np.random.default_rng(19)
    for _ in range(12):
        data = rng.bytes(10)
        raw = data + rup.crc16(data, 'ccitt-false').to_bytes(2, 'big')
        bits = np.unpackbits(np.frombuffer(raw, np.uint8))
        code = CODE_K9.encode(np.r_[bits[-8:], bits], terminate=False)[16:]
        soft = 1. - 2 * code.reshape(12, 16).T.ravel()
        soft[[0, 17, 190]] *= -.2
        assert rup._body(np.r_[rup.SIGNS, soft]) == raw


@pytest.mark.parametrize('seconds', [1.99, 2.01, 7.53, 15.99, 16.01, 29.9])
def test_arbitrary_stream_window_position_emits_once(seconds):
    x = waveform(timing=round(seconds * 12000), offset=323.4, noise=.2)
    c = rup.Collector()
    out = c.push(x, 1000) + c.flush() + c.flush()
    obs, = out
    assert obs.raw == frame()
    assert abs(obs.first_sample - 1000 - round(seconds * 12000)) < 120
    assert len(c._buf) == 0


def test_candidate_limit_and_input_contract(monkeypatch):
    original = rup._fit
    calls = []
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(rup, '_fit', counted)
    assert rup.observe(waveform(), max_candidates=1)[0].raw == frame()
    assert len(calls) == 1
    for x, fs in [(np.zeros((2, 2)), 12000), (np.zeros(16*12000+1), 12000),
                  (np.zeros(1), 8000)]:
        with pytest.raises(ValueError):
            rup.observe(x, fs)
    assert rup.observe(np.full(16*12000, np.nan)) == []
    assert rup.observe(np.zeros(16*12000)) == []
    for budget in (0, 9, 1.5):
        with pytest.raises(ValueError):
            rup.observe(np.zeros(1), max_candidates=budget)


def test_snr_estimate_tracks_added_noise():
    clear, = rup.observe(waveform(noise=.15))
    noisy, = rup.observe(waveform(noise=.6))
    assert clear.snr_db > noisy.snr_db + 6


def test_known_answer_blank_locator():
    raw = bytes.fromhex('0b6399d18c786d1c8209d502')
    assert rup.crc16(raw[:10], 'ccitt-false') == int.from_bytes(raw[10:], 'big')
    fields = rup.decode_fields(raw)
    assert (fields.call, fields.tag.raw, fields.locator, fields.x, fields.reason) == (
        '0Z0ZZ', '0A', None, 2, '')
    obs, = rup.observe(waveform(raw))
    assert obs.raw == raw and obs.fields == fields
    assert obs.render() == (f'RUP Beacon 0Z0ZZ 0A  rank 0 services VMail X=2 '
                            f'CRC valid {raw.hex()}')


@pytest.mark.parametrize('blank_locator', [False, True])
@pytest.mark.parametrize('change', ['call-overflow', 'rank-reserved'])
def test_reserved_field_ranges_are_not_assigned(change, blank_locator):
    value, x = divmod(int.from_bytes(frame()[:9], 'big'), 8)
    value, loc = divmod(value, 20250001)
    call, tag = divmod(value, 256)
    loc = 20250000 if blank_locator else loc
    call = 37**7 if change == 'call-overflow' else call
    tag = (tag & 240) + 15 if change == 'rank-reserved' else tag
    value = ((call*256 + tag)*20250001 + loc)*8 + x
    body = value.to_bytes(9, 'big') + b'\x09'
    raw = body + rup.crc16(body, 'ccitt-false').to_bytes(2, 'big')
    fields = rup.decode_fields(raw)
    assert fields.call is fields.tag is fields.locator is None
    assert fields.reason == 'field range'


@pytest.mark.parametrize('fields, on_air', [(('KJ5XF', '0A', 'EM00WA', 1), '7c47e6f7cbfc62f7b1095618'),
                                            (('NC3Z', '1K', 'FM15QD', 3), '8c7c7376bec407addb099620')])
def test_our_frames_are_the_frames_heard_on_the_air(fields, on_air):
    assert rup.frame(*fields).hex() == on_air


@pytest.mark.parametrize('offered,tag', [('V', 0x00), ('VEB', 0xA0), ('B', 0x70)])
def test_our_beacon_rup_tag_carries_the_services_offered(offered, tag):
    from hfmodem.core.beacon_services import status_letter
    from hfmodem.shrike import pchat_unproto as sc
    aux = '0' + status_letter(offered)
    raw = rup.beacon_frame(sc.envelope(1, 'W9SSJ', aux, 'EN63BC'))
    assert (int.from_bytes(raw[:9], 'big') >> 3) // 20250001 % 256 == tag
    assert rup.decode_fields(raw).tag == sc.beacon_tag(aux)


def test_a_vmail_email_bbs_beacon_has_the_tag_kh7jf_keys():
    heard = rup.decode_fields(bytes.fromhex('7bf9d4bc136f6d535909609b'))
    assert (heard.call, heard.tag.raw, heard.tag.services) == ('KH7JF', '0K', 'VMail email BBS')


@pytest.mark.parametrize('grid', ['EN52WX', ''])
def test_our_beacon_decodes_to_our_call_tag_grid_and_x(grid):
    from hfmodem.shrike import pchat_unproto as sc
    raw = rup.beacon_frame(sc.envelope(1, 'W9SSJ', '1K', grid))
    audio = rup.waveform(raw)
    assert len(audio) == round(rup.SECONDS * 48000)
    obs, = rup.observe(np.r_[np.zeros(4800), audio, np.zeros(9600)], 48000)
    assert (obs.call, obs.tag.raw, obs.locator, obs.x) == ('W9SSJ', '1K', grid or None, rup.X)
    assert obs.raw == raw
    if grid:
        assert raw == frame('W9SSJ', '1K', grid, rup.X)
    assert obs.first_sample == pytest.approx(4800, abs=24) and abs(obs.frequency_offset) < 1


@pytest.mark.parametrize('data', [b'<2|W9SSJ|||)>', b'<1|W9SSJ|0A|EN52WX|N>', b'<1|W9SSJ|0A|EN52|M>',
                                  b'<1|W9SSJ|0A|EN52WX|Z> ', b'QST de W9SSJ'])
def test_only_a_checked_beacon_envelope_carries_a_rup_beacon(data):
    assert rup.beacon_frame(data) is None
