# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Training and file interchange with synthetic PACE overs."""
from types import SimpleNamespace

import numpy as np
import pytest

from hfcaracara.train import nora_data as data, recordings
from hfmodem.caracara import speech, weights
from hfmodem.caracara.nora import nets
from hfmodem.caracara.pace import waveform as w
from hfmodem.caracara.pace.receiver import Receiver
from hfmodem.caracara.pace.sender import Sender


def transmission(count=1):
    values = np.exp(2j * np.pi * np.random.default_rng(14).random((56 + count * 400, 14)))
    wave = w.modulate(w.cells(values))
    return np.pad(wave, (w.FRAME, 2 * w.FRAME)), values[56:]


def test_aligned_clock_and_shortening(monkeypatch):
    wave, target = transmission(2)
    draw = np.random.default_rng(0)
    samples = draw.normal(0, .05, (2, recordings.SAMPLES))
    peer = object.__new__(data.Pace)

    def transmit(direction, padded, rate, *args):
        assert direction == 'tx' and rate == 16000 and not args
        assert padded[:3 * 1920].any() and not padded[3 * 1920:15 * 1920 + 1280].any()
        np.testing.assert_allclose(padded[15 * 1920 + 1280:-640], samples.ravel())
        return wave

    monkeypatch.setattr(peer, '_run', transmit)
    monkeypatch.setattr(data, 'carried', lambda x, *args: np.pad(x, (data.LEAD, 16000)))
    rows = data.made(samples, None, peer, draw)
    assert rows['voice'].all() and not rows['miss'].any()
    for field in ('clean', 'came'):
        got = rows[field].astype('f4').view('c8').reshape(-1, 14)
        assert np.mean(abs(np.angle(got * target.conj()))) < .25
    np.testing.assert_allclose(rows[1]['said'].reshape(-1, 80), speech.frames(samples[1]), atol=.01)
    np.testing.assert_allclose(rows[1]['spectrum'].reshape(-1, 128), speech.spectrum(samples[1]), atol=.005)
    wave = wave[:-w.FRAME]
    short = data.made(samples, None, peer, draw)
    assert not short['voice'].any() and (short['miss'] == data._TIMING).all()


def test_missed_frames_and_ids_never_move_later_lessons(tmp_path, monkeypatch):
    path = tmp_path / 'speech.pcm'
    np.zeros(recordings.SAMPLES, '<i2').tofile(path)
    recording = recordings.Recording(path, path.name)
    peer = object.__new__(data.Pace)
    monkeypatch.setattr(peer, 'send', lambda x: np.zeros(121 * w.FRAME))

    def row(i, kind):
        return SimpleNamespace(sample=(17 + i) * w.FRAME, values=np.full((4, 14), i + 1j),
                               log_snr=np.ones((4, 14)), kind=kind, present=kind != 'missing')

    frames = [row(1, 'voice'), row(2, 'id'), row(3, 'missing'), row(4, 'voice')]
    listener = SimpleNamespace(feed=lambda wave: [SimpleNamespace(frames=frames)], finish=lambda: [])
    monkeypatch.setattr(data, 'PaceListener', lambda: listener)
    for _ in range(2):
        log = []
        [file] = data.prepare([recording], tmp_path, None, peer, 1, log.append)
        assert '2 used, 98 skipped (96 outside lock, 1 missing, 1 marked as ID' in log[-1]
        assert np.flatnonzero(file[0]['voice']).tolist() == [4, 5, 6, 7, 16, 17, 18, 19]
        np.testing.assert_allclose(file[0]['clean'][16:20, ::2], 4)
        assert not file[0]['clean'][8:16].any()


def test_file_modem_options_and_padding(tmp_path, monkeypatch):
    for name in ('c/pace', 'weights/pace.bin'):
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    peer = data.Pace(tmp_path, tmp_path)

    def run(command, **kwargs):
        program, direction, option, weights_file, *args, source, out = command
        assert (program, option, weights_file) == (peer.program, '-w', peer.weights)
        rate, sound = data.wavfile.read(source)
        assert sound.ndim == 1 and sound.dtype == np.int16
        if direction == 'tx':
            assert args == ['-c', 'W9SSJ'] and rate == 16000
        else:
            assert direction == 'rx' and not args and rate == 8000
        data.wavfile.write(out, 24000 - rate, np.ones(10 * w.FRAME, np.int16))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(data.subprocess, 'run', run)
    signal = peer.transmit(np.ones(1920))
    assert len(signal) == 7 * w.FRAME
    assert len(peer.receive(signal)) == 10 * w.FRAME


@pytest.fixture
def training(monkeypatch):
    torch = pytest.importorskip('torch')
    from hfcaracara.train import nora_train
    monkeypatch.setattr(nora_train, '_WIDTH', 12)
    monkeypatch.setattr(nora_train, '_MONDRIAN_RX', 16)
    torch.manual_seed(4)
    return nora_train


def test_phase_loss_ignores_strength_and_wraps(training):
    torch = training.torch
    raw = torch.randn(2, 16, 28, requires_grad=True)
    scale = torch.rand(2, 16, 14).repeat_interleave(2, -1) + .01
    sent = training.phases(raw)
    torch.testing.assert_close(sent, training.phases(raw * scale))
    torch.testing.assert_close(training.phases(torch.zeros(1, 2)), torch.tensor([[1., 0.]]))
    target = training.phases(torch.randn_like(raw))
    loss = (sent - target).square().mean()
    loss.backward()
    radial = (raw.grad * raw).reshape(-1, 2).sum(1)
    assert radial.abs().max() < 1e-7 and raw.grad.abs().sum() > 0
    z = torch.tensor([[-1., .01], [-1., -.01]])
    a, b = training.phases(z)
    assert (a - b).square().mean() < .00021


def test_clean_misses_cost_no_speech_loss_and_noisy_gaps_still_count(training):
    torch = training.torch
    pairs = torch.randn(2, 400, 28)
    batch = dict(clean=pairs, came=pairs.clone(), snr=torch.ones(2, 400, 14), voice=torch.ones(2, 400),
                 heard=torch.zeros(2, 400, 60), spectrum=torch.zeros(2, 400, 384))
    batch['voice'][:, 12:16] = 0
    batch['snr'][:, 20:24] = -2
    rx = training.Receiver(14)

    def loss():
        return training.voice(rx, pairs, batch, np.random.default_rng(3))

    before = loss()
    for field in ('heard', 'spectrum'):
        batch[field][:, 12:16] = 20
    torch.testing.assert_close(before, loss())
    batch['heard'][:, 20:24] = 5
    assert loss() > before
    values, snr = training.channel(pairs, batch, np.random.default_rng(3))
    for gap in (slice(12, 16), slice(20, 24)):
        assert not values[:, gap].any() and (snr[:, gap] == -2).all()


def test_numpy_matches_export_and_live_window(training, tmp_path, monkeypatch):
    from hfmodem.contact.digital_voice import Speech
    torch = training.torch
    rx, tx = training.Receiver(14).half().float(), training.Sender(14).half().float()
    path = tmp_path / 'pace.npz'
    monkeypatch.setattr(weights, '_installed', lambda: tmp_path / 'caracara.npz')
    with pytest.raises(FileNotFoundError, match='PACE'):
        weights.pace_path()
    training.write(path, rx, tx)
    assert weights.pace_path() == path
    with pytest.raises(ValueError, match='NORA'):
        nets.Encoder(path)
    sound = np.random.default_rng(42).normal(0, .06, 480 * 63 + 23)
    said, spectrum = nets.analysis(sound)
    with torch.no_grad():
        values = tx(*(torch.from_numpy(x.reshape(1, 64, -1)) for x in (said, spectrum)))
        snr = torch.randn(1, 64, 14)
        features, picture = rx(values, snr)
    sender, receiver = Sender(path), Receiver(weights.load(path))
    assert sender.encoder([]).shape == (0, 14)
    sent = sender.encoder(sound)
    np.testing.assert_allclose(abs(sent), 1., atol=2e-7)
    np.testing.assert_allclose(sent.view('f4'), values[0].numpy(), atol=2e-5)
    got, seen = receiver.decoder(sent, snr[0].numpy())
    np.testing.assert_allclose(got, features.numpy().reshape(-1, 20), atol=2e-5)
    np.testing.assert_allclose(seen, picture.numpy().reshape(-1, 128), atol=2e-5)
    signal = sender.send(sound, 'W9SSJ')
    [heard] = receiver.hear(signal)
    assert heard.ended and heard.text == 'W9SSJ'
    assert heard.features.shape == (240, 20) and heard.spectrum.shape == (240, 128)
    window = Speech(speech.RATE).window(receiver, signal)
    assert window.shape == (62, 128) and np.isfinite(window).all() and window.max() > -10


def test_make_resume_and_practise_with_frozen_receiver(training, tmp_path, monkeypatch):
    from hfcaracara.train import nora_check
    from hfcaracara.train.__main__ import main
    for name in ('af_sky', 'af_alloy'):
        np.arange(recordings.SAMPLES, dtype='<i2').tofile(tmp_path / (name + '.pcm'))
    for name in ('c/pace', 'weights/pace.bin'):
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    wave, _ = transmission()
    monkeypatch.setattr(data.Pace, 'send', lambda self, samples: wave)
    monkeypatch.setattr(training.Listening, 'batch', 2)
    monkeypatch.setattr(training.Speaking, 'batch', 2)
    checks, frozen = [], []
    monkeypatch.setattr(nora_check, 'run', lambda path, *args: checks.append(path))
    path = tmp_path / 'mine.npz'
    common = ['--speech', str(tmp_path), '--pace', str(tmp_path)]
    args = ['make', *common, '--device', 'cpu', '--work', str(tmp_path / 'work'),
            '--out', str(path), '--length', '.0001']
    step = training.learn._step

    def track(stage, at, steps, seed):
        if stage.name == 'sending':
            assert all(not p.requires_grad for p in stage.receiver.parameters())
            stage.receiver.register_forward_hook(lambda *args: frozen.append(at))
        loss = step(stage, at, steps, seed)
        assert np.isfinite(loss)
        if stage.name == 'sending' and at == 0:
            training.learn.signal.raise_signal(training.learn.signal.SIGINT)
        return loss

    monkeypatch.setattr(training.learn, '_step', track)
    assert main(args) == 130 and not path.exists() and not frozen
    assert main(args) == 0 and frozen == [1]
    resumed = weights.load(path)
    monkeypatch.setattr(training.learn, '_step', step)
    assert main([*args, '--work', str(tmp_path / 'whole')]) == 0
    for key, value in weights.load(path).items():
        np.testing.assert_allclose(value, resumed[key], atol=1e-5)
    assert main(['check', str(path), *common]) == 0
    assert checks == [path] * 3
    assert main([*args, '--seed', '1']) == 2
    for incompatible in ('--tables', '--nora', '--mondrian', '--freedv'):
        assert main([*args, incompatible, 'anything']) == 2


def test_check_compares_all_four_routes_and_reports_missing_words(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from hfcaracara.train import nora_check as check
    path = tmp_path / 'nets.npz'
    np.savez(path)
    sound = np.full(recordings.SAMPLES, .1)
    peer = object.__new__(data.Pace)
    peer.work, peer.transmit, peer.receive = tmp_path, lambda x: 1, lambda x: np.empty(0)
    monkeypatch.setattr(check, 'pieces', lambda *args: [sound])
    monkeypatch.setattr(check, 'PaceSender', lambda nets: SimpleNamespace(send=lambda *args: 2))
    monkeypatch.setattr(check, 'PaceReceiver', lambda nets: SimpleNamespace(hear=lambda x: []))
    monkeypatch.setattr(check, 'recognizer', lambda *args: nullcontext())
    monkeypatch.setattr(check, 'words', lambda host, samples: ['one'] if len(samples) else [])
    signals, lines = [], []
    monkeypatch.setattr(check, 'carried', lambda x, db, fading, draw: signals.append((x, fading, db)))
    check.run(path, None, peer, [], [], 0, 1, lines.append)
    conditions = [(False, db) for db in (6, 0, -5, -8, -10)]
    conditions += [(path, db) for path in ((.5, 1), (1., 2)) for db in (0, -3, -5)]
    assert signals == [(x, fading, db) for x in (1, 2, 2, 1) for fading, db in conditions]
    assert sum('100.0%' in line for line in lines) == 44
    assert 'Clean speech -20.0 dBFS' in lines


def test_fading_and_average_signal_power():
    x = np.sin(2 * np.pi * 1500 * np.arange(96000) / w.RATE)
    rng = lambda: np.random.default_rng(9)
    steady = data.carried(x, -8, False, rng())[data.LEAD:][:len(x)]
    measured = 10 * np.log10(x.var() / (steady - x).var() * w.RATE / 6000)
    assert measured == pytest.approx(-8, abs=.08)
    fast = data.carried(x, -5, (1., 2), rng())
    np.testing.assert_allclose(fast, data.carried(x, -5, True, rng()), atol=1e-8)
    slow = data.carried(x, -5, (.5, 1), rng())
    assert np.std(fast - slow) > .3
