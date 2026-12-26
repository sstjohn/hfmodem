# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Independently derived higher LONG codecs: seeds, bits, symbols, audio and H03."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hfmodem.core import wav
from hfmodem.shrike import p4c2, p4c2generated, p4coding, p4frame, p4half
from hfmodem.shrike import p4longdecode, p4longrates, p4longtx, p4normal, p4rx, p4short
from hfmodem.tests.evidence import OPERATOR_DATA, require_input

PROFILES = (6, 7, 8, 9, 10, 'half')
LOW_ESN0 = {6: 5., 7: 8., 8: 12., 9: 15., 10: 18., 'half': 3.}


def source(profile):
    size = 307 if profile == 'half' else p4longrates.geometry(profile).data_bytes
    return np.random.default_rng(121500 + size).bytes(size), 0x63


def encode(profile, data, status):
    wire = p4frame.encode_field(data, p4frame.Status.from_byte(status))
    return p4half.coded_bits(wire) if profile == 'half' else p4longtx.coded_bits(wire, profile)


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('noisy', [False, True], ids=['high-snr', 'low-snr'])
def test_all_profiles_roundtrip_noisy_symbols_bit_exact(profile, noisy):
    data, status = source(profile)
    coded = encode(profile, data, status)
    symbols = p4half.modulate(coded) if profile == 'half' else p4longtx.modulate(coded, profile)
    assert symbols.shape == (4968,)
    snr = LOW_ESN0[profile] if noisy else 35.
    noise = np.mean(abs(symbols)**2) * 10**(-snr/10)
    rng = np.random.default_rng(151215)
    received = symbols + np.sqrt(noise/2)*(rng.normal(size=4968)+1j*rng.normal(size=4968))
    if profile == 'half':
        fields = p4half.demap(received, noise)
        decoded = p4half.decode_fields(fields)
    else:
        fields = p4longrates.demap(received, noise, profile)
        result = p4longrates.decode_fields(fields, profile)
        assert result.complete and result.identity_count == 1
        decoded = result.frame
    assert decoded is not None
    assert (decoded.data, decoded.status.byte) == (data, status)
    np.testing.assert_array_equal(encode(profile, decoded.data, decoded.status.byte), coded)
    if noisy:
        # Ensure the low-SNR case actually exercises correction, with margin
        # rather than a platform-sensitive exact count of float decisions.
        assert 0 < np.count_nonzero((fields < 0) != coded) < coded.size // 8


@pytest.mark.parametrize('profile', PROFILES)
@pytest.mark.parametrize('override', [False, True])
def test_profile_audio_roundtrip_with_160_chip_header(profile, override):
    data, status = source(profile)
    audio = (p4half.long_packet(data, status, override=override) if profile == 'half' else
             p4longtx.long_packet(data, status, speedlevel=profile, repeat=override))
    # 5928 chips, 129-tap pulse, 12 leading baseband samples trimmed, 5:3 resampling.
    assert audio.shape == (158249,)
    rng = np.random.default_rng(1215)
    audio = np.r_[np.zeros(4800), audio, np.zeros(4800)]
    audio += rng.normal(0., .0002, audio.size)
    z = p4rx.audio_to_baseband(audio, 48000)
    if profile == 'half':
        frame = p4half.decode_body(z, first_training_start=2880+2548)
    else:
        frame = p4longrates.decode_body(z, first_training_start=2880+2548,
                                        speedlevels=(profile,)).frame
    assert frame is not None and (frame.data, frame.status.byte) == (data, status)


@pytest.mark.parametrize('profile,root', [(6,14),(7,15),(8,16),(9,11),(10,7),('half',13)])
@pytest.mark.parametrize('override', [False, True])
def test_profile_header_transition_root_and_training_layout(profile, root, override):
    actual = p4half.header(override) if profile == 'half' else p4longtx.header(override, profile)
    phase = [1+0j]
    for k in range(19):
        phase.append(phase[-1] * np.exp(1j*np.pi*(10 if override else root)*k*(k+1)/19))
    spread = np.array([1, -1, 1, 1j, -1, -1, -1, 1j])
    np.testing.assert_allclose(actual, (np.array(phase)[:,None]*spread).ravel(), atol=2e-12, rtol=0)
    assert actual.shape == (160,)
    data, status = source(profile)
    coded = encode(profile, data, status)
    body = (p4longtx.trained_body(p4half.modulate(coded)) if profile == 'half' else
            p4longtx.body_symbols(coded, profile))
    assert len(body) == 5768
    for index, offset in enumerate(p4longtx.LAYOUT.training_offsets):
        np.testing.assert_array_equal(body[offset:offset+32], p4normal.training_sequence(index+1))


@pytest.mark.parametrize('size', p4c2generated.PROPOSALS)
def test_regenerated_recipe_bijection_and_exact_session_counts(size, monkeypatch):
    # Prewarm with the documented offline command before pytest: its hermetic
    # guard prohibits compiler/native subprocesses. Read the complete output
    # plus constructor-source identity and exact stage records, never tables
    # embedded in a test. Focused validation uses a fresh HFMODEM_C2_CACHE.
    directory = Path(os.environ.get('HFMODEM_C2_CACHE', str(Path.home()/'.cache/hfmodem/c2')))
    identity = p4c2generated._identity(size)
    from hashlib import sha256
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = directory / f'{size}-{key}.json'
    assert path.is_file(), 'prewarm with python -m hfmodem.shrike.p4c2generated'
    monkeypatch.setenv('CC', 'missing-compiler-must-not-run')
    order = p4c2generated.generate(size)
    np.testing.assert_array_equal(np.sort(order), np.arange(size))
    assert order.shape == (size,) and not order.flags.writeable
    record = json.loads(path.read_text())
    assert record['identity'] == identity
    assert tuple(r['pairs'] for r in record['stages']) == p4c2generated.PROPOSALS[size]
    assert [r['swaps'] for r in record['stages']] == [c[2] for c in p4c2generated.RECIPES[size][1]]
    if size != 2484:
        p4c2.validate(order, size)
    # A cache hit needs no compiler.
    np.testing.assert_array_equal(p4c2generated.generate(size), order)


def test_h03_recorded_sl6_body_and_exact_crc_valid_field():
    path = require_input(OPERATOR_DATA / 'captures' /
        'onair-20261128T155715670855Z-df472eb5-b6f7-4b7b-9afe-0c143123df12' /
        'stream-l7278-20261128T1557Z-s00000000000000000000.flac')
    onset = 2_028_703
    samples = wav.read(path, 48000, start=onset-4800, stop=onset+170000)
    z = p4rx.audio_to_baseband(samples, 48000)
    score, first, cfo = p4short.place_long(z, 2880+2548, 0., offsets=p4short.NARROW)
    assert score > .80 and abs(first-(2880+2548)) <= 2 and abs(cfo) < .2
    result = p4longrates.decode_body(z, first_training_start=int(first),
                                    frequency_offset=cfo, speedlevels=(6,))
    assert result.complete and result.identity_count == 1
    frame = result.frame
    assert frame is not None
    # Recovered independently from the specified H03 recording: idle fill,
    # changeover status, little-endian CRC. These are byte/bit references.
    assert (frame.data, frame.status.byte, frame.crc) == (b'\x1e'*514, 0x40, 0xef36)
    assert len(p4frame.encode_field(frame.data, frame.status)) == 517
    diagnostics = next(o.reencoding for o in result.outcomes if o.reencoding is not None)
    errors = {r.region: r.hard_disagreements for r in diagnostics.regions}
    assert errors['systematic'] < 120
    assert errors['retained-c1'] < 25 and errors['retained-c2'] < 30
    coded = encode(6, frame.data, frame.status.byte)
    observed = result.observation
    hard = p4longrates.demap(observed.symbols, observed.noise(6), 6) < 0
    systematic = coded[:4140]
    c1 = p4coding.rsc_encode(systematic, initial_state=(0,0,0)).parity
    c2 = p4coding.rsc_encode(systematic[p4longrates.component_permutation(6)],
                              initial_state=(0,0,0)).parity
    # The independent recording strongly rejects the adjacent puncture phases.
    assert np.count_nonzero(hard[4140:4554] != c1[1::10]) > 150
    assert np.count_nonzero(hard[4554:] != c2[5::10]) > 150


def test_half_profile_is_not_a_speed_level_or_receiver_member():
    from hfmodem.shrike import p4turn
    assert p4longrates.LEVELS == (6, 7, 8, 9, 10)
    assert 307 not in p4turn.LONG_BYTES.values()
    for level in (0, 11, 308):
        with pytest.raises(ValueError):
            p4longdecode.geometry(level)
    assert all(g.systematic != 2484 for g in p4longdecode._GEOMETRIES)


@pytest.mark.parametrize('profile', PROFILES)
def test_codeword_puncture_padding_and_direct_gather(profile):
    data, status = source(profile)
    coded = encode(profile, data, status)
    n = 2484 if profile == 'half' else p4longrates.geometry(profile).systematic
    period, phase = (2, 1) if profile == 'half' else (10, 4)
    order = p4half.component_permutation() if profile == 'half' else p4longrates.component_permutation(profile)
    sys = coded[:n]
    net = 8*(len(data)+3)
    assert not np.any(sys[net:-3])
    first = p4coding.rsc_encode(sys, initial_state=(0,0,0))
    assert first.final_state == (0,0,0)
    second = p4coding.rsc_encode(sys[order], initial_state=(0,0,0))
    np.testing.assert_array_equal(coded[n:n+n//period], first.parity[::period])
    np.testing.assert_array_equal(coded[n+n//period:], second.parity[phase::period])
    wrong = p4coding.rsc_encode(sys[np.argsort(order)], initial_state=(0,0,0)).parity
    assert np.count_nonzero(np.asarray(wrong)[phase::period] != coded[n+n//period:]) > n//period//3


@pytest.mark.parametrize('profile', range(6, 11))
@pytest.mark.parametrize('override', [False, True])
def test_live_receiver_reads_new_profile_headers_and_override(profile, override):
    from hfmodem.shrike.p4receiver import Clock, Expect, P4Receiver
    data, status = source(profile)
    audio = np.r_[np.zeros(2400), p4longtx.long_packet(data, status,
                   speedlevel=profile, repeat=override), np.zeros(4800)]
    rx = P4Receiver(48000, admitted=True)
    rx.clock = Clock(Expect.PACKET, 48000, .33, 3.75, 0.)
    observation, _ = rx._normal_long(audio, 48000-2400)
    assert observation is not None and observation.frame is not None
    assert observation.frame.data == data and observation.frame.status.byte == status
    assert observation.speedlevel == f'SL{profile}-long'
    event = next(e for e in rx.live_events if e['event'] == 'long-header')
    assert event['header'] == ('rq' if override else 'new')
    assert event['speedlevel_hint'] == (None if override else profile)
    assert event['rq' if override else 'a'] > .98


@pytest.mark.parametrize('margin_db', [2, 20])
@pytest.mark.parametrize('profile', range(6, 11))
def test_driver_answers_a_higher_long_in_its_slot(monkeypatch, profile, margin_db):
    from hfmodem.tests.shrike import test_p4_long_replay_1111 as replay
    fs = 48000
    data, status = source(profile)
    status &= ~3
    onsets = fs, fs+round(3.75*fs)
    audio = np.zeros(round(9.5*fs))
    for at, repeat in zip(onsets, (False, True)):
        packet = p4longtx.long_packet(data, status, speedlevel=profile, repeat=repeat)
        audio[at:at+len(packet)] += packet
    # Es/N0 over an 1800 baud symbol of noise that is white to 24 kHz.
    power = np.mean(packet**2)*10**(-(LOW_ESN0[profile]+margin_db)/10)*24000/1800
    audio += np.random.default_rng(100+profile).normal(0, np.sqrt(power), len(audio))
    monkeypatch.setattr(replay, '_capture_audio', lambda tape: .3*audio)
    rows = [dict(id=at, onset_sample=at, tape='rendered', cfo_hz=.4) for at in onsets]
    tx, _, received = replay.run_driver(rows[0], following=rows[1:], monkeypatch=monkeypatch)
    heard = [r for r in tx.p4_probe.heard if r.get('data') == data.hex()]
    assert heard and received
    assert [e['word'] for e in tx.p4_probe.emissions] == ['X27', 'X27']


def test_generated_runtime_does_not_read_legacy_swap_resources(monkeypatch):
    def forbidden(*args):
        raise AssertionError('higher profile read a stored swap table')
    monkeypatch.setattr(p4c2, '_swap_bytes', forbidden)
    p4c2._permutation.cache_clear()
    for sl in range(6, 11):
        n = p4longrates.geometry(sl).systematic
        p4c2.validate(p4c2.permutation(n), n)


def test_generated_cache_rejects_corruption_and_only_overwrites_explicitly(tmp_path, monkeypatch):
    identity = p4c2generated._identity(4140)
    # Use the completed runtime entry so this corruption test costs no generation.
    raw = p4c2.permutation(4140).astype('<u2').tobytes()
    from hashlib import sha256
    record = dict(identity=identity, u16le=raw.hex(), sha256=sha256(raw).hexdigest(),
                  stages=[dict(status='complete', n=4140, s=40, swaps=82800, pairs=76502223)])
    key = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = tmp_path / f'4140-{key}.json'
    target.write_text(json.dumps({**record, 'sha256': 'bad'}))
    monkeypatch.setenv('HFMODEM_C2_CACHE', str(tmp_path))
    monkeypatch.setattr(p4c2generated, 'compile_c', lambda *args: pytest.fail('implicit regeneration'))
    with pytest.raises(ValueError, match='digest mismatch'):
        p4c2generated.generate(4140)
    assert json.loads(target.read_text())['sha256'] == 'bad'
