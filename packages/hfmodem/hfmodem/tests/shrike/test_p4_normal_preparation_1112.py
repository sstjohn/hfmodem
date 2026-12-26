# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Causal normal filter preparation retains the final global pilot fit."""
import numpy as np
import pytest

from hfmodem.shrike import p4longrates, p4oracle, p4robustlongtx, p4rx, p4short
from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
from hfmodem.tests.shrike.test_p4_long_audio_1111 import FS, render_long_audio


def test_normal_long_nominal_uses_packet_geometry(monkeypatch):
    rx = P4Receiver(FS, admitted=True)
    rx.clock = Clock(Expect.PACKET, FS, .33, 3.75, 0.)
    nominals = []
    monkeypatch.setattr(p4rx, 'audio_to_baseband', lambda *args: np.ones(1000, complex))
    def place(z, nominal, cfo, **kwargs):
        nominals.append(nominal)
        return 0., nominal, cfo
    monkeypatch.setattr(p4short, 'place_long', place)
    rx._normal_long(np.zeros(FS), FS - 2400, partial=True)
    assert nominals == [1440 + p4short.GEOM]


early = pytest.mark.parametrize('early', [False, True], ids=['one-stage', 'head-first'])


def prepare(rx, audio, onset, early):
    """The driver's preparations: while the long arrives, then before its key."""
    if early:
        rx.prepare_long_head(audio[:onset+round(p4oracle.LONG_HEAD_S*FS)], 0)
        head = rx._long_head()
        assert head is not None and (head.get('rows') or 'spread' in head)
    rx.prepare_sf8(audio[:onset+round(3.230*FS)], 0)


@early
def test_retained_matched_fit_is_the_same_all_training_fit(monkeypatch, long_encoder, early):
    # An unclear header keeps the two carriers a training spacing off.
    monkeypatch.setattr(P4Receiver, '_settled', lambda *a: False)
    audio, onset = render_long_audio(long_encoder, 5, bytes(range(203)), 0x41,
                                    cfo=.12, seed=111213)
    assert onset == 12137
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
    rx._normal_long(audio[:onset+round(.845*FS)], 0, partial=True, alias=True)
    prepare(rx, audio, onset, early)
    entry = next(row for row in rx._long_cache.values() if row.get('kind') == 'normal')
    finished = rx._finish_normal_long(entry['prepared'], audio[:onset+round(3.300*FS)], 0)
    assert finished is not None
    z, base, placements, matched_rows = finished
    assert base == entry['prepared']['base_origin'] and len(placements) == 3
    assert all(row is not None for row in matched_rows)
    for (_, start, cfo), matched in zip(placements, matched_rows):
        expected = p4longrates.observe_body(z, first_training_start=int(start),
                                          frequency_offset=cfo)
        actual = p4longrates.observe_matched_body(matched/np.max(abs(z)),
            first_training_start=int(start), frequency_offset=cfo, input_samples=len(z))
        assert expected is not None and actual is not None
        # Different FFT lengths and normalization order allow only roundoff.
        rotated = z*np.exp(-2j*np.pi*cfo*np.arange(len(z))/28800)
        np.testing.assert_allclose(matched, p4rx.matched_filter(rotated), rtol=0, atol=1e-13)
        np.testing.assert_allclose(actual.symbols, expected.symbols, rtol=0, atol=1e-13)
        for name in ('gain', 'fitted_noise', 'inverse_energy', 'residual_energy'):
            assert getattr(actual, name) == pytest.approx(getattr(expected, name), rel=1e-12, abs=1e-13)
        assert actual.coordinates == expected.coordinates


@early
def test_causal_normal_preparation_recovers_current_complete_body(long_encoder, early):
    payload = bytes(range(203))
    audio, onset = render_long_audio(long_encoder, 5, payload, 0x41,
                                    cfo=.12, seed=111213)
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
    prefix, _ = rx._normal_long(audio[:onset+round(.845*FS)], 0,
                                partial=True, alias=True)
    assert prefix is not None and prefix.provisional and not prefix.placed
    assert prefix.frame is None and not rx._long_jobs
    # Use the public common preparation opportunity; no fields/decoder results
    # are inserted into the receiver.
    prepare(rx, audio, onset, early)
    entry = next(row for row in rx._long_cache.values() if row.get('kind') == 'normal')
    assert 'prepared' in entry and not entry['complete']
    assert len(entry['prepared']['rows']) == 1
    assert not rx._long_jobs
    full, _ = rx._normal_long(audio[:onset+round(3.300*FS)], 0, alias=True)
    assert full is not None and full.placed and not full.provisional
    assert full.frame.data == payload and full.frame.status.byte == 0x41
    assert full.speedlevel == 'SL5-long'
    job = next(row for key, row in rx._long_jobs.items() if key[2] == 'normal')
    assert job['search'] is None and len(job['trials']) == 1
    assert job['result'].state == 'unique'


def test_changed_overlap_refuses_cached_normal_filter_splice(long_encoder):
    audio, onset = render_long_audio(long_encoder, 5, b'a'*203, 0x41,
                                    cfo=.12, seed=111214)
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
    rx._normal_long(audio[:onset+round(.845*FS)], 0, partial=True, alias=True)
    rx.prepare_sf8(audio[:onset+round(3.230*FS)], 0)
    entry = next(row for row in rx._long_cache.values() if row.get('kind') == 'normal')
    changed = audio[:onset+round(3.300*FS)].copy()
    changed[onset+3*FS:] = np.random.default_rng(111214).normal(0, .1, len(changed)-onset-3*FS)
    assert rx._finish_normal_long(entry['prepared'], changed, 0) is None
    assert not rx._long_jobs


@pytest.mark.parametrize('fs', [11025, 22050, 47996])
def test_inexact_splice_phase_converts_nothing(monkeypatch, fs):
    # The finish refuses a fractional 28.8 kHz splice, so preparing from that
    # base would spend the 3.28 s conversion every cycle for nothing.
    rx = P4Receiver(fs, admitted=True)
    rx.clock = Clock(Expect.PACKET, fs, .33, 3.75, 0.)
    entry = dict(kind='normal', start=0, base_origin=0, cfo=0., complete=False)
    rx._long_cache[(fs, 0.)] = entry
    monkeypatch.setattr(p4rx, 'audio_to_baseband', lambda *args: pytest.fail('converted'))
    rx._prepare_normal_long_window(np.zeros(5*fs), 0)
    assert 'prepared' not in entry
    # SF8's 100 ms base is exact at 22050 and keeps its splice.
    assert (rx._unprepared_normal_long(fs-round(.100*fs)) is entry) == (fs == 22050)


def test_a_robust_long_prepared_in_two_parts_is_the_whole_preparation():
    audio = np.concatenate((np.zeros(FS), p4robustlongtx.robust_long(bytes(range(69)), 0x41, 3),
                            np.zeros(FS)))
    audio += np.random.default_rng(1223).normal(0, .01, len(audio))
    whole = p4oracle.prepare_despread_long(audio, FS, 1., .4)
    head = p4oracle.begin_despread_long(audio[:round((1+p4oracle.LONG_HEAD_S)*FS)], FS, 1., .4)
    parts = p4oracle.prepare_despread_long(audio, FS, 1., .4, head=head)
    np.testing.assert_array_equal(parts['starts'], whole['starts'])
    # The two transforms end the resampler's and the Hilbert filter's edges differently.
    used = p4oracle._prefix_rows(whole['starts'])
    np.testing.assert_allclose(parts['spread'][used], whole['spread'][used], rtol=0,
                               atol=1e-3*np.max(abs(whole['spread'])))
    np.testing.assert_allclose(parts['sums'], whole['sums'], rtol=1e-3)


@pytest.mark.parametrize('spoil', ['gap', 'phase'])
def test_a_head_the_recording_no_longer_supports_is_not_used(long_encoder, spoil):
    audio, onset = render_long_audio(long_encoder, 5, b'a'*203, 0x41, cfo=.12, seed=111214)
    rx = P4Receiver(FS, admitted=True, cfo_hz=0.)
    rx.clock = Clock(Expect.PACKET, onset, .33, 3.75, 0.)
    rx.prepare_long_head(audio[:onset+round(p4oracle.LONG_HEAD_S*FS)], 0)
    assert rx._long_head() is not None
    if spoil == 'gap':
        rx.note_gap(onset+FS, onset+FS+480)
    else:
        rx.invalidate_long_phase()
    assert rx._long_head() is None
