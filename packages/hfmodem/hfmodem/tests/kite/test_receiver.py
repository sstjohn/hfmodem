# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The Aether HF receiver against frames built from the draft."""
import json
from pathlib import Path

import numpy as np
import pytest

from hfmodem.kite import draft, fec, link, transmit
from hfmodem.kite.receiver import Receiver
from hfmodem.kite.transmit import tones

from .modulator import KINDS, audio, ofdm_frames, ofdm_wave, through, tone_frames, tone_wave

PUBLISHED = json.loads((Path(__file__).parent / 'fixtures/frames.json').read_text())
#: The draft's own 10 % frame-error SNR for each tone kind.
FLOOR_DB = dict(zip(KINDS, (-19.5, -19., -17.3, -16., -14.2, -13.1, -11.2, -14.3, -13., -11.1)))


@pytest.mark.parametrize('frame', PUBLISHED['tones'], ids=lambda frame: f"{frame['kind']}-{frame['rv']}")
def test_the_published_tones(frame):
    sent = tones(KINDS[frame['kind']], bytes.fromhex(frame['payload']), frame['rv'])
    assert [int(tone) for tone, *_ in sent] == frame['frame_tones']


def test_the_published_containers():
    for sent in PUBLISHED['callsigns']:
        assert link.callsign(bytes.fromhex(sent['packed'])) == sent['call']
        assert link.packed(sent['call']).hex() == sent['packed']
    for sent in PUBLISHED['connect']:
        said = link._connect(bytes.fromhex(sent['encoded']))
        assert (said['caller'], said['called'], said['version']) == (sent['src'], sent['dst'], sent['version'])
    for sent in PUBLISHED['control']:
        said = link.control(bytes.fromhex(sent['encoded']))
        assert (said.kind, said.session) == (sent['kind'], sent['session'])
        assert [said.fields[name] for name in ('flag', 'snr_db', 'base')] == [
            sent['flag'], sent['snr_db'], sent['base']]
        # One published frame sets a bit that ordinary sessions leave clear.
        if not bytes.fromhex(sent['encoded'])[6] & 8:
            assert link.control_frame(said.kind, said.session, **said.fields).hex() == sent['encoded']
    for sent in PUBLISHED['data']:
        if sent['kind'] in ('DATA', 'MEASURE'):
            said = link.data(bytes.fromhex(sent['encoded']))
            assert (said.kind, said.body.hex()) == (sent['kind'], sent['body'])
        # The body as the draft's own frames carry it, partial or full.
        encoded = bytes.fromhex(sent['encoded'])
        assert link.data_frame(sent['kind'], len(encoded), bytes.fromhex(sent['body']), seq=encoded[1],
                               session=encoded[2]) == encoded


@pytest.mark.parametrize('size, stride', [(224, 137), (420, 257), (1176, 727), (2352, 1453), (3528, 2179),
                                          (4704, 2909), (7056, 4363)])
def test_interleaver_strides(size, stride):
    positions = fec.interleaver(size)
    assert positions[1] == stride and sorted(positions) == list(range(size))


@pytest.mark.parametrize('graph, lift', [(2, 14), (2, 28), (1, 30), (1, 36), (2, 240), (1, 288)])
def test_every_check_holds_on_an_encoded_word(graph, lift):
    code = fec.code(graph, lift)
    word = code.encode(np.random.default_rng(lift).integers(0, 2, code.information * lift))
    assert not any(np.bitwise_xor.reduce(word[check], 0).any() for check in code.checks)


@pytest.mark.parametrize('name', KINDS)
def test_tone_frames_at_the_drafts_threshold(name):
    kind, rng = KINDS[name], np.random.default_rng(7)
    read = 0
    for trial in range(6):
        payload = rng.bytes(kind.payload)
        # The other versions are mostly parity; not every kind can be read from one alone.
        version, follows = 0, trial % 4
        offset = rng.uniform(-120, 120)
        heard = tone_frames(through(tone_wave(kind, payload, version, follows), FLOOR_DB[name] + 1.5, rng,
                                    offset_hz=offset))
        for frame in heard:
            assert (frame.kind, frame.payload, frame.version) == (name, payload, version)
            assert abs(frame.start - 1500) <= 40 and abs(frame.offset_hz - offset) < 2
            assert abs(frame.snr_db - FLOOR_DB[name] - 1.5) < 3
            assert frame.follows in (None, follows)
        read += len(heard)
    assert read >= 5


def test_versions_of_one_codeword_add_up():
    kind, rng = KINDS['tone-36'], np.random.default_rng(3)
    payload = rng.bytes(kind.payload)
    soft = fec.Soft(kind)
    for version in (0, 1):
        assert soft.payload_bytes() is None
        sent = 1 - 2. * fec.encode(kind, payload, version)
        soft.add(2 * (sent + rng.normal(size=len(sent))), version)
    assert soft.payload_bytes() == payload


@pytest.mark.parametrize('mode', range(14))
def test_wide_modes(mode):
    rng = np.random.default_rng(mode)
    payload = rng.bytes(draft.WIDE.modes[mode].payload)
    heard = ofdm_frames(through(ofdm_wave(draft.WIDE, mode, payload, follows=mode % 4), 22, rng, offset_hz=-47.3),
                        2300)
    frame, = heard
    assert (frame.payload, frame.version, frame.follows) == (payload, 0, mode % 4)
    assert abs(frame.offset_hz + 47.3) < .5 and not frame.control
    # What the transmitter clips off a phase-keyed frame reads as noise some 20 dB down.
    assert (-5 if mode < 8 else -2) < frame.snr_db - 22 < 2


@pytest.mark.parametrize('air, mode, version', [
    (draft.WIDE, None, 0), (draft.NARROW, None, 0), (draft.NARROW, 3, 0), (draft.NARROW, 7, 0),
    (draft.NARROW, 3, 3)])
def test_control_and_narrow_frames(air, mode, version):
    rng = np.random.default_rng(1)
    payload = rng.bytes(7 if mode is None else air.modes[mode].payload)
    frame, = ofdm_frames(through(ofdm_wave(air, mode, payload, version), 8, rng, offset_hz=33), air.width)
    assert frame.payload == payload and frame.control == (mode is None) and frame.air == air.width


def test_an_echo_of_two_milliseconds():
    rng = np.random.default_rng(2)
    payload = rng.bytes(144)
    frame, = ofdm_frames(through(ofdm_wave(draft.WIDE, 4, payload), 14, rng, rays=((1., 0), (.5j, 16))), 2300)
    assert frame.payload == payload


def test_noise_and_a_carrier_give_nothing():
    rng = np.random.default_rng(4)
    noise = rng.normal(size=64000) + 1j * rng.normal(size=64000)
    steady = noise + 20 * np.exp(2j * np.pi * 312.5 * np.arange(64000) / 8000)
    for samples in (noise, steady, np.zeros(64000, complex)):
        assert not tone_frames(samples) and not ofdm_frames(samples, 2300) and not ofdm_frames(samples, 500)


def test_a_stream_gives_each_frame_once():
    rng = np.random.default_rng(6)
    first, second = b'\x01' + rng.bytes(23), rng.bytes(7)
    air = np.concatenate([
        through(tone_wave(KINDS['tone-24'], first), 0, rng, lead=9000, tail=4000),
        through(ofdm_wave(draft.WIDE, None, second), 12, rng, tail=70000)])
    receiver, heard = Receiver(48000), []
    sound = audio(air, 48000)
    for at in range(0, len(sound), 30011):
        heard += receiver.feed(sound[at:at]) + receiver.feed(sound[at:at + 30011])
    heard += receiver.flush()
    assert [frame.payload for frame in heard] == [first, second]
    assert abs(heard[0].start - 9000) <= 40
    assert len(receiver._heard.samples) <= receiver.KEEP + 30011 // 6 + 1


@pytest.mark.parametrize('payload, control, said', [
    ('82005cb693e241', True, 'IDENT call=KK4ODA'),
    ('4000200d000100', True, 'ACCEPT session 1 level=0 bandwidth=2300 version=13 caller_code=0'),
    ('00542000000000', True, 'HEADER session 42 count=0'),
    ('2100010013' + '35b0420c00000058b74414699000020d000001', False,
     'CONNECT_REQ session 1 caller=M0ABC called=VK2DEF/P bandwidth=500')])
def test_what_frames_say(payload, control, said):
    assert str((link.control if control else link.data)(bytes.fromhex(payload))).startswith(said)


def test_beacon_positions():
    call = bytes.fromhex('5df3c404000000')
    for tail, where in ((b'\x01\x2f\x7b', ('grid', 'EM73')),
                        (b'\x02' + (1154 << 13 | 2987).to_bytes(4, 'big'), ('grid', 'EM84cl'))):
        said = link._beacon(call + b'\x80' + tail)
        assert said['call'] == 'W4ODA' and said['chat'] and said[where[0]] == where[1]


def test_damaged_containers_are_refused_not_raised_through():
    rng = np.random.default_rng(8)
    for _ in range(3000):
        for reader, size in ((link.data, 24), (link.control, 7)):
            try:
                str(reader(rng.bytes(size)))
            except ValueError:
                pass


@pytest.mark.parametrize('rate', [44100, 11025])
def test_a_recording_at_another_rate(tmp_path, capsys, rate):
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from hfmodem.kite.__main__ import main
    wave = ofdm_wave(draft.WIDE, None, bytes.fromhex('00542000000000'))
    sound = resample_poly(audio(through(wave, 15, np.random.default_rng(9)), 48000), rate, 48000)
    wavfile.write(tmp_path / 'a.wav', rate, (sound * 8000).astype(np.int16))
    main([str(tmp_path / 'a.wav')])
    assert 'HEADER session 42' in capsys.readouterr().out


@pytest.mark.parametrize('width, limit', [(2300, .2), (500, .25)])
def test_the_markings_are_those_the_seed_gives(width, limit):
    chips = draft.AIRS[width].chips
    size, modes = len(chips[3, 0]), 14 if width == 2300 else 13
    drawn, bits, at = [], np.random.default_rng(20260913).integers(0, 2, 400_000), 0
    while len(drawn) < 4 * modes:
        row, at = 1 - 2 * bits[at:at + size], at + size
        if all(abs(row @ other) <= limit * size + 1e-9 for other in drawn):
            drawn.append(row)
    for (mode, version), row in chips.items():
        assert (row == drawn[version * modes + mode]).all(), (mode, version)


@pytest.mark.parametrize('width', [2300, 500])
def test_every_mode_is_read_from_its_later_versions_too(width):
    air = draft.AIRS[width]
    for mode in sorted({mode for mode, _ in air.chips}):
        kind, body = air.modes[mode], np.random.default_rng(mode).bytes(air.modes[mode].payload)
        copies = [transmit.Frame(kind, body, version, air) for version in (2, 3)]
        wave = np.concatenate([np.zeros(800, complex), transmit.wave(copies), np.zeros(1200, complex)])
        noise = np.random.default_rng(9).normal(0, .01, (2, len(wave)))
        frames = Receiver(draft.RATE, airs=(width,)).take(wave + noise[0] + 1j * noise[1])
        assert frames and all(one.payload == body and one.kind == kind.name for one in frames), kind.name


@pytest.mark.parametrize('air', draft.AIRS.values(), ids=lambda air: str(air.width))
@pytest.mark.parametrize('lead', range(1500, 3600, 411))
def test_the_shortest_frame_is_read_as_it_ends(air, lead):
    """Preambles are searched for by the block, which must not hold a frame back."""
    rng = np.random.default_rng(lead)
    wave = ofdm_wave(air, None, rng.bytes(7))
    samples = through(wave, 15, rng, lead=lead, tail=4000)
    receiver, step = Receiver(draft.RATE, airs=(air.width,)), 400
    read = next(at + step for at in range(0, len(samples), step) if receiver.take(samples[at:at + step]))
    assert read <= lead + len(wave) + 2 * step


@pytest.mark.parametrize('step', [400, 9000])
def test_tone_frames_of_every_kind_in_a_stream(step):
    rng = np.random.default_rng(9)
    sent = [(name, rng.bytes(kind.payload)) for name, kind in KINDS.items()]
    samples = np.concatenate([through(tone_wave(KINDS[name], payload), 3, rng) for name, payload in sent])
    receiver = Receiver(draft.RATE)
    heard = [frame for at in range(0, len(samples), step) for frame in receiver.take(samples[at:at + step])]
    assert [(frame.kind, frame.payload) for frame in heard] == sent
