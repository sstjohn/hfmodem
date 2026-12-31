# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Synthetic Mondrian transmissions and small networks."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from hfcaracara.train import nora_check as check, nora_data as data, recordings
from hfcaracara.train.__main__ import main
from hfmodem.caracara import ofdm, speech, weights
from hfmodem.caracara.mondrian import waveform
from hfmodem.caracara.mondrian.receiver import Receiver
from hfmodem.caracara.mondrian.sender import Sender
from hfmodem.caracara.nora import nets


@pytest.fixture
def training(monkeypatch):
    torch = pytest.importorskip('torch')
    from hfcaracara.train import nora_train
    monkeypatch.setattr(nora_train, '_WIDTH', 12)
    monkeypatch.setattr(nora_train, '_MONDRIAN_RX', 16)
    torch.manual_seed(9)
    return nora_train


def symbols(count):
    values = np.random.default_rng(33).normal(size=(count, 44, 2)) @ [1, 1j]
    return values / np.sqrt((abs(values) ** 2).mean(1, keepdims=True))


def reduced(values):
    cells = waveform.cells(values, *data.CALL)[:-3].reshape(-1, 5, 47)[:, 1:]
    limited = ofdm.reduce_peaks(cells.reshape(-1, 47), waveform.USEFUL, waveform.CARRIERS)
    return limited.reshape(-1, 4, 47)[:, waveform.ROWS, waveform.VOICE].reshape(-1, 44)


def test_alignment_after_peak_reduction(monkeypatch):
    sound = np.random.default_rng(8).normal(0, .05, recordings.SAMPLES)
    values = symbols(404)

    def transmit(self, direction, padded, rate, *args):
        assert direction == 'tx' and rate == 16000 and args == data.CALL
        assert not padded[:1440].any() and not padded[-480:].any()
        np.testing.assert_allclose(padded[1440:-480], sound)
        return .5 * waveform.modulate(waveform.cells(values, *args))

    monkeypatch.setattr(data.Mondrian, '_run', transmit)
    peer = object.__new__(data.Mondrian)
    [over] = data.made(sound[None], None, peer, np.random.default_rng(42))
    assert over['voice'].all()
    clean = over['clean'].astype('f4').view('c8')
    assert clean.shape == (400, 44)
    assert np.mean(abs(clean - reduced(values)[4:]) ** 2) < .005
    assert np.mean(abs(clean - values[4:]) ** 2) > .02
    np.testing.assert_allclose(over['said'].reshape(-1, 80), speech.frames(sound), atol=.01)
    np.testing.assert_allclose(over['spectrum'].reshape(-1, 128), speech.spectrum(sound), atol=.005)
    assert np.isfinite(over['came']).all() and np.std(over['snr']) > .01


def test_projection_includes_slow_bits_and_resets_each_batch(training):
    torch = training.torch
    values = symbols(484)
    pairs = torch.tensor(values[84:].view(float)[None], dtype=torch.float32, requires_grad=True)
    projected = training.MondrianPeaks('cpu')(pairs, torch.tensor([21]))
    got = projected.detach().numpy()[0].view('c8')
    assert np.mean(abs(got - reduced(values)[84:]) ** 2) < .002
    projected[..., 0].sum().backward()
    assert torch.isfinite(pairs.grad).all() and pairs.grad.abs().sum() > 0
    rows = np.zeros(27, data.MONDRIAN)
    overs = training.Overs([rows, rows])
    dice = SimpleNamespace(integers=lambda *a, **k: np.array([0, 1, 24, 25, 26, 27]))
    batch = overs.draw(dice, 6, 'cpu')
    assert (batch['phase'] % 40).tolist() == [1, 21, 1, 1, 21, 1]


def test_measured_channel_preserves_the_clock(training):
    torch = training.torch
    rows = dict(clean=torch.randn(16, 400, 88), came=torch.randn(16, 400, 88),
                snr=torch.ones(16, 400, 44), voice=torch.ones(16, 400))
    rows['snr'][:, 92:96] = -2
    got, snr = training.channel(rows['clean'], rows, np.random.default_rng(5))
    missing = (snr == -2).all(2)
    assert missing[:, 0].any() and missing[:, 92:96].all() and not got[missing].any()
    assert missing.reshape(16, 100, 4).all(2).sum() == missing.sum() // 4
    torch.testing.assert_close(got[:4][~missing[:4]], rows['came'][:4][~missing[:4]])


def test_numpy_matches_export_and_live_window(training, tmp_path, monkeypatch):
    from hfmodem.contact.digital_voice import Speech
    torch = training.torch
    rx, tx = training.Receiver(44).half().float(), training.Sender(44).half().float()
    path = tmp_path / 'mondrian.npz'
    monkeypatch.setattr(weights, '_installed', lambda: tmp_path / 'caracara.npz')
    with pytest.raises(FileNotFoundError, match='Mondrian'):
        weights.mondrian_path()
    training.write(path, rx, tx)
    assert weights.mondrian_path() == path
    with pytest.raises(ValueError, match='NORA'):
        nets.Encoder(path)
    samples = np.random.default_rng(7).normal(0, .06, 480 * 63 + 21)
    said, spectrum = nets.analysis(samples)
    with torch.no_grad():
        values = tx(*(torch.from_numpy(x.reshape(1, 64, -1)) for x in (said, spectrum)))
        snr = torch.randn(1, 64, 44)
        wanted, picture = rx(values, snr)
    sender, receiver = Sender(path), Receiver(weights.load(path))
    assert sender.encoder([]).shape == (0, 44)
    sent = sender.encoder(samples)
    np.testing.assert_allclose(sent.view('f4'), values[0].numpy(), atol=2e-5)
    got, seen = receiver.decoder(sent, snr[0].numpy())
    np.testing.assert_allclose(got, wanted.numpy().reshape(-1, 20), atol=2e-5)
    np.testing.assert_allclose(seen, picture.numpy().reshape(-1, 128), atol=2e-5)
    signal = sender.send(samples)
    [heard] = receiver.hear(signal)
    assert heard.ended and heard.features.shape == (192, 20) and heard.spectrum.shape == (192, 128)
    window = Speech(speech.RATE).window(receiver, signal)
    assert window.shape == (62, 128) and np.isfinite(window).all() and window.max() > -10


def test_make_resume_and_check(training, tmp_path, monkeypatch):
    for name in ('af_sky', 'af_alloy'):
        np.arange(recordings.SAMPLES, dtype='<i2').tofile(tmp_path / (name + '.pcm'))
    for name in ('c/mondrian', 'weights/mondrian.bin'):
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    wave = waveform.modulate(waveform.cells(symbols(404), *data.CALL))
    monkeypatch.setattr(data.Mondrian, 'send', lambda self, samples: wave)
    monkeypatch.setattr(training.Listening, 'batch', 2)
    monkeypatch.setattr(training.Speaking, 'batch', 2)
    calls = []
    monkeypatch.setattr(check, 'run', lambda path, *args: calls.append(path))
    path = tmp_path / 'mine.npz'
    common = ['--speech', str(tmp_path), '--mondrian', str(tmp_path)]
    args = ['make', *common, '--device', 'cpu', '--work', str(tmp_path / 'work'),
            '--out', str(path), '--length', '.0001']
    step = training.learn._step
    seen = []

    def track(stage, at, steps, seed):
        if stage.name == 'sending':
            assert all(not p.requires_grad for p in stage.receiver.parameters())
            if at == 0:
                stage.receiver.register_forward_hook(lambda *args: seen.append(True))
        result = step(stage, at, steps, seed)
        assert np.isfinite(result)
        if stage.name == 'sending':
            assert len(seen) == at
        return result

    monkeypatch.setattr(training.learn, '_step', track)
    assert main(args) == 0
    before = weights.load(path)
    assert seen == [True] and main(args) == 0
    for key, value in weights.load(path).items():
        np.testing.assert_allclose(value, before[key], atol=1e-5)
    assert main(['check', str(path), *common]) == 0
    assert calls == [path] * 3
    assert main([*args, '--seed', '1']) == 2
    assert main([*args, '--tables', 'anything']) == 2


def test_check_scores_four_routes_and_counts_missing_words(tmp_path, monkeypatch):
    path = tmp_path / 'nets.npz'
    np.savez(path)
    sound = np.full(recordings.SAMPLES, .1)
    peer = SimpleNamespace(work=tmp_path, transmit=lambda x: 1, receive=lambda x: np.empty(0))
    monkeypatch.setattr(check, 'pieces', lambda *args: [sound])
    monkeypatch.setattr(check, 'MondrianSender', lambda nets: SimpleNamespace(send=lambda *args: 2))
    monkeypatch.setattr(check, 'MondrianReceiver', lambda nets: SimpleNamespace(hear=lambda x: []))
    monkeypatch.setattr(check, 'recognizer', lambda *args: nullcontext())
    monkeypatch.setattr(check, 'words', lambda host, samples: ['hello'] if len(samples) else [])
    signals = []
    monkeypatch.setattr(check, 'carried', lambda x, db, fading, draw: signals.append((x, fading, db)))
    lines = []
    check.run(path, None, peer, [], [], 0, 1, lines.append)
    conditions = [(False, db) for db in (6, 0, -4, -6)] + [(True, db) for db in (6, 3, 0)]
    assert signals == [(x, fading, db) for x in (1, 2, 2, 1) for fading, db in conditions]
    assert sum('100.0%' in line for line in lines) == 28
    assert float(check.level([(1., 100), (2., 200)])) == -20.


def test_file_receiver_can_start_late_and_keep_part_of_the_noise_tail(monkeypatch):
    wanted = np.zeros((1200, 20))
    wanted[:, 0] = np.random.default_rng(4).normal(size=1200)
    # Four frames missed, less 120 ms of combined sender and receiver delay.
    observed = np.pad(wanted[36:], ((0, 120), (0, 0)))
    peer = SimpleNamespace(receive=lambda samples: np.zeros(len(observed) * speech.HOP))
    monkeypatch.setattr(speech, 'frames', lambda sound: observed)
    at, _, _ = check.decoded(peer, None, wanted, delay=12, tail=200)
    assert at[0] == 36
