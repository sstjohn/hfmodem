# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Recorded normal-short packets; no synthetic transmitter as the sole judge."""
import hashlib

import numpy as np
import pytest

from hfmodem.shrike import p4frame, p4short
from hfmodem.tests.shrike import corpora


@pytest.fixture(scope='module')
def recordings():
    return corpora.normal_shorts()


def test_permutation_matches_independently_archived_constant():
    q = p4short.component_permutation()
    assert np.array_equal(np.sort(q), np.arange(352))
    assert hashlib.sha256(q.astype('<u2').tobytes()).hexdigest() == (
        'a96675e46a0e83610c759bf188b1a1829f5ad1bea64c58b79eb7e599624ed0cb')


@pytest.mark.parametrize('index,crc,digest', [
    (0, 0xca1a, '3c9c6295e801fcce991f7270b7fcc96faeb79103d031543cf5f06a9a334641e4'),
    (1, 0xa6c2, '2cffc6d8f65ca7e6af8f2f1468a1e1f45389416200918c210bb4d99d66004a25'),
])
def test_recorded_packets(recordings, index, crc, digest):
    frame = p4short.decode_body(recordings[index], first_training_start=2880)
    assert frame is not None
    assert frame.crc == crc
    assert frame.status == p4frame.Status(1 - index, protocol=p4frame.ProtocolStatus.CHANGEOVER)
    packet = frame.data + bytes([frame.status.byte]) + frame.crc.to_bytes(2, 'little')
    assert hashlib.sha256(packet).hexdigest() == digest


@pytest.mark.parametrize('offset', [-13.25, 17.5])
def test_frequency_and_gain(recordings, offset):
    original = recordings[0]
    shifted = original * (0.003 - 0.008j) * np.exp(2j * np.pi * offset * np.arange(len(original)) / 28800)
    got = p4short.decode_body(shifted, first_training_start=2880, frequency_offset=offset)
    assert got is not None and got.crc == 0xca1a


def test_rejects_wrong_geometry_and_missing_data(recordings):
    z = recordings[0]
    assert p4short.decode_body(z[:10000], first_training_start=2880) is None
    assert p4short.decode_body(z, first_training_start=2880 + 208 * 16) is None
    assert p4short.decode_body(z.conjugate(), first_training_start=2880) is None
    assert p4short.decode_body(z, first_training_start=2880, frequency_offset=100) is None


def test_noise_is_not_a_packet():
    random = np.random.default_rng(92)
    for z in (np.zeros(25000), random.normal(size=25000) + 1j * random.normal(size=25000)):
        assert p4short.decode_body(z, first_training_start=2880) is None


@pytest.mark.parametrize('data,start,offset', [
    ([float('nan')], 0, 0), ([[0]], 0, 0), ([0], -1, 0),
    ([0], True, 0), ([0], 0, float('inf')), ([0], 0, 1j),
])
def test_bad_arguments(data, start, offset):
    with pytest.raises(ValueError):
        p4short.decode_body(data, first_training_start=start, frequency_offset=offset)
