# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile

from hfmodem.shrike import compress, p1rx, pactor1, spec, unproto
from hfmodem.tests import evidence

FIXTURES = Path(__file__).parent / 'fixtures' / 'unproto-1203'
MANIFEST = evidence.source_fixture_manifest(FIXTURES / 'manifest.json')


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('invert', [False, True])
@pytest.mark.parametrize('header', [0x55, 0xaa])
def test_arbitrary_position_complete_wire(baud, invert, header):
    payload = b'A\x1eB'
    audio = np.r_[np.zeros(137), pactor1.packet_signal(
        payload, baud, packet_count=2, invert=invert, header=header, bits45=3)]
    obs, = p1rx.observe_p1(audio, source='fixture', epoch=3, first_sample=900)
    assert obs.wire == pactor1.data_packet(payload, baud, 2, header=header, bits45=3)
    assert obs.field == payload + b'\x1e' * (pactor1.DATA_FIELD[baud] - len(payload))
    assert obs.payload == b'AB'
    assert (obs.source, obs.epoch, obs.baud, obs.status, obs.header, obs.inverted) == (
        'fixture', 3, baud, 0x32, header, invert)
    assert obs.validation == 'header-eye-crc'
    assert obs.end_sample - obs.first_sample == 46080
    assert abs(obs.first_sample - (900 + 137 + 2400)) < p1rx.FS / baud
    with pytest.raises(AttributeError):
        obs.status = 0


@pytest.mark.parametrize('baud', [100, 200])
@pytest.mark.parametrize('invert', [False, True])
def test_back_to_back_and_entry_without_rise_or_session(baud, invert, monkeypatch):
    monkeypatch.setattr(p1rx, '_burst_onsets', lambda _: [])
    audio = np.concatenate([pactor1.packet_signal(b'same', baud, invert=invert,
                            lead_s=0, tail_s=0) for _ in range(4)])
    obs = p1rx.observe_p1(audio[1000:])
    assert len(obs) == 3
    assert [o.payload for o in obs] == [b'same'] * 3
    assert all(o.inverted == invert for o in obs)


def test_legacy_content_deduplication_stays_opt_in():
    audio = np.concatenate([pactor1.packet_signal(b'same') for _ in range(3)])
    assert len(p1rx.decode_p1_packets(audio)) == 1
    assert len(p1rx.observe_p1(audio)) == 3


@pytest.mark.parametrize('filename', [r['file'] for r in MANIFEST['fixtures']]
                         if MANIFEST is not None else [None])
def test_closed_cut_wire_and_continuity(filename, monkeypatch):
    if MANIFEST is None:
        evidence.require_input(FIXTURES / 'manifest.json')
    row = next(r for r in MANIFEST['fixtures'] if r['file'] == filename)
    fs, pcm = wavfile.read(FIXTURES / filename)
    assert (fs, len(pcm)) == (row['output_rate'], row['output_samples'])
    def forbidden(*a, **kw):
        pytest.fail('passive receive called a transmit renderer')
    monkeypatch.setattr(pactor1, 'packet_signal', forbidden)
    monkeypatch.setattr(pactor1, 'data_signal', forbidden)
    collector = unproto.Collector(source=filename.split('-')[-1][:-4], fs=fs)
    events = []
    # Seams differ from fixture generation; observations must be invariant.
    for start in range(0, len(pcm), 7919):
        events.extend(collector.push(pcm[start:start+7919].astype(float)/32768, start, 7))
    events.extend(collector.flush())
    got = [e.observation for e in events if e.kind == 'observation']
    assert [(o.wire.hex(), o.payload.hex(), o.status, o.baud, o.inverted) for o in got] == [
        (o['wire_hex'], o['payload_hex'], o['status'], o['baud'], o['inverted']) for o in row['wire']]
    assert all(abs(o.first_sample - r['sample']) <= fs / o.baud for o, r in zip(got, row['wire']))
    assert b''.join(e.data for e in events if e.kind == 'text').hex() == row['text_hex']
    assert [e.reason for e in events if e.kind == 'gap'] == [g['reason'] for g in row['boundaries']]
    assert collector.stats.observations == len(got)
    assert len(collector._buf) == 0


def test_seeded_noise_and_corrupt_packet_are_negative():
    assert not p1rx.observe_p1(np.random.default_rng(1204).normal(0, .1, 4*p1rx.FS))
    wire = bytearray(pactor1.data_packet(b'<1|fake'))
    wire[4] ^= 1
    assert not p1rx.observe_p1(pactor1._fsk_burst(bytes(wire), 100, 1.22, .1, False))


def test_bounded_scan_reports_dropped_input():
    c = unproto.Collector(max_candidates=1)
    events = c.push(np.zeros(5*p1rx.FS), 0) + c.flush()
    assert [e.reason for e in events] == ['scan overload', 'scan overload']
    assert c.stats.overloads == 2
    assert c.stats.lost_samples == 5*p1rx.FS
    with pytest.raises(p1rx.ScanOverload):
        p1rx.observe_p1(np.zeros(4*p1rx.FS+1))


def test_huffman_swapped_is_p1_text():
    encoded = compress._encode_candidate(b'abcde', 8, spec.DataType.HUFFMAN_SWAPPED,
                                          False, spec.Protocol.PACTOR1)
    audio = pactor1.packet_signal(encoded.data, data_type=2)
    c = unproto.Collector()
    events = c.push(audio, 0) + c.flush()
    assert b''.join(e.data for e in events) == b'abcde'


def test_legacy_packet_serialization_does_not_gain_observation_fields():
    from dataclasses import asdict
    packet, = p1rx.decode_p1_packets(pactor1.packet_signal(b'legacy'))
    assert set(asdict(packet)) == {'payload', 'field', 'status', 'header', 'baud', 'inverted', 'breakin', 'start'}


@pytest.mark.parametrize('baud', [100, 200])
def test_rise_damaged_header_hypotheses_are_one_physical_packet(baud):
    for seed in range(3):
        x = pactor1.packet_signal(b'rise', baud)
        x[2400:2400+5*(p1rx.FS//baud)] = 0
        x += np.random.default_rng(12040+seed).normal(0, .0001, len(x))
        obs, = p1rx.observe_p1(x)
        assert obs.payload == b'rise'
