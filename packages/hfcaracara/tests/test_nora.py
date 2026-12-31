# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""NORA V2 training with synthetic signals and tables."""
from dataclasses import asdict

import numpy as np
import pytest

from hfcaracara.train import nora_check, nora_data, recordings
from hfcaracara.train.__main__ import main
from hfmodem.caracara import speech
from hfmodem.caracara.nora import nets, waveform
from hfmodem.caracara.nora.receiver import Receiver
from hfmodem.caracara.nora.sender import Sender
from hfmodem.caracara.nora.tables import VOICE
from hfmodem.tests.caracara.test_nora_waveform import tables


@pytest.fixture
def training(monkeypatch):
    torch = pytest.importorskip('torch')
    from hfcaracara.train import nora_train
    monkeypatch.setattr(nora_train, '_WIDTH', 12)
    torch.manual_seed(7)
    return nora_train


def test_original_recording_split_and_distinct_check(tmp_path):
    data = np.arange(recordings.SAMPLES, dtype='<i2')
    for name in ('af_sky', 'gap_af_sky', 'am_adam', 'gap_am_adam', 'being_earnest_librivox', 'af_alloy'):
        data.tofile(tmp_path / (name + '.pcm'))
    lessons, held = nora_data.split(tmp_path)
    assert [item.path.stem for item in lessons] == ['af_alloy', 'gap_am_adam']
    samples = nora_check.pieces(lessons, held, 0, 8)
    assert len(samples) == 2
    assert all(len(x) == 192000 and abs(x).max() <= 1 for x in samples)
    assert nora_check.edits('a b c d'.split(), 'b c e f'.split()) == 3
    assert nora_check.edits(['lost'], []) == 1


def test_teacher_timing_and_call_mask(monkeypatch):
    t = tables()
    draw = np.random.default_rng(1)
    sound = draw.normal(0, .01, recordings.SAMPLES)
    values = draw.normal(size=(400, 19, 2)) @ [1, 1j]
    pauses = np.arange(100) < 3
    wave = waveform.modulate(waveform.cells(t, values, 'W9SSJ', pauses=pauses))

    def transmit(self, direction, padded, rate, *args):
        assert direction == 'tx' and rate == 16000
        assert not padded[:1440].any() and not padded[-480:].any()
        np.testing.assert_allclose(padded[1440:-480], sound)
        return wave

    monkeypatch.setattr(nora_data.Peer, '_run', transmit)
    peer = object.__new__(nora_data.Peer)
    [data] = nora_data.made(sound[None], t, peer, draw)
    assert np.flatnonzero(~data['voice']).tolist() == [8, 9, 10, 11]
    assert not data['clean'][8:12].any()
    np.testing.assert_allclose(data['said'].reshape(-1, 80), speech.frames(sound), atol=.01)
    np.testing.assert_allclose(data['spectrum'].reshape(-1, 128), speech.spectrum(sound), atol=.005)
    assert np.isfinite(data['came']).all() and np.std(data['snr']) > .01


def test_four_projections_follow_transmitted_values(training):
    torch = training.torch
    t = tables()
    values = np.random.default_rng(3).normal(size=(400, 19, 2)) @ [1, 1j]
    values /= np.sqrt((abs(values) ** 2).mean(1, keepdims=True))
    pairs = torch.tensor(values.view(float)[None], dtype=torch.float32, requires_grad=True)
    got = training.Peaks(t, 'cpu')(pairs)
    wanted = waveform.reduce_peaks(waveform.cells(t, values, 'K1A'))[1:-4, VOICE].reshape(400, 19)
    assert np.mean(abs(got.detach().numpy()[0].view(np.complex64) - wanted) ** 2) < .01
    got[..., 0].sum().backward()
    assert torch.isfinite(pairs.grad).all() and pairs.grad.abs().sum() > 0


def test_numpy_runs_both_exported_nets_and_live_window(training, tmp_path):
    torch = training.torch
    rx, tx = training.Receiver().half().float(), training.Sender().half().float()
    path = tmp_path / 'nets.npz'
    training.write(path, rx, tx)
    sound = np.random.default_rng(42).normal(0, .06, 480 * 63 + 23)
    said, spectrum = nets.analysis(sound)
    rows = lambda x: torch.from_numpy(x.reshape(1, 64, -1))
    with torch.no_grad():
        values = tx(rows(said), rows(spectrum))
        snr = torch.randn(1, 64, 19)
        features, picture = rx(values, snr)
    t = tables()
    sender = Sender(t, path)
    receiver = Receiver(t, path)
    sent = sender.encoder(sound)
    assert sent.shape == (64, 19)
    np.testing.assert_allclose(sent.view(np.float32), values[0].numpy(), atol=2e-5)
    got, seen = receiver.decoder(sent, snr[0].numpy())
    np.testing.assert_allclose(got, features.numpy().reshape(-1, 20), atol=2e-5)
    np.testing.assert_allclose(seen, picture.numpy().reshape(-1, 128), atol=2e-5)
    wave = sender.send(sound, 'K1A')
    [over] = receiver.hear(wave)
    assert over.text == 'K1A' and over.ended and over.features.shape == (192, 20)
    assert over.spectrum.shape == (192, 128)
    from hfmodem.contact.digital_voice import Speech
    window = Speech(speech.RATE).window(receiver, wave)
    assert window.shape == (62, 128) and np.isfinite(window).all()


def test_channel_keeps_measured_errors_and_masks_ids(training):
    torch = training.torch
    shape = 4, 400, 38
    data = dict(clean=torch.randn(shape), came=torch.randn(shape), snr=torch.ones(4, 400, 19),
                voice=torch.ones(4, 400))
    data['voice'][:, 8:12] = 0
    data['snr'][:, 16:20] = -2
    got, snr = training.channel(data['clean'], data, np.random.default_rng(0))
    keep = snr[0, :, 0] > -2
    assert keep.sum() > 300
    torch.testing.assert_close(got[0, keep], data['came'][0, keep])
    for gap in (slice(8, 12), slice(16, 20)):
        assert not got[:, gap].any() and (snr[:, gap] == -2).all()


def test_make_resume_and_check(training, tmp_path, monkeypatch):
    t = tables()
    np.savez(tmp_path / 'tables.npz', **asdict(t))
    for name in ('af_sky', 'af_alloy'):
        np.arange(192000, dtype='<i2').tofile(tmp_path / (name + '.pcm'))
    for name in ('c/nora2', 'weights/nora2.bin'):
        path = tmp_path / name
        path.parent.mkdir()
        path.touch()
    draw = np.random.default_rng(3)
    symbols = draw.normal(size=(400, 19, 2)) @ [1, 1j]
    wave = waveform.modulate(waveform.cells(t, symbols, 'K1A'))
    monkeypatch.setattr(nora_data.Peer, 'send', lambda self, samples: wave)
    monkeypatch.setattr(training.Listening, 'batch', 2)
    monkeypatch.setattr(training.Speaking, 'batch', 2)
    seen = []
    monkeypatch.setattr(nora_check, 'run', lambda path, *args: seen.append(path))
    path = tmp_path / 'mine.npz'
    common = ['--speech', str(tmp_path), '--nora', str(tmp_path), '--tables', str(tmp_path / 'tables.npz')]
    args = ['make', *common, '--device', 'cpu', '--work', str(tmp_path / 'work'),
            '--out', str(path), '--length', '.0001']
    learn = training.learn
    whole = learn._step

    def interrupt(stage, at, steps, seed):
        error = whole(stage, at, steps, seed)
        if stage.name == 'sending' and at == 0:
            learn.signal.raise_signal(learn.signal.SIGINT)
        return error

    with monkeypatch.context() as patch:
        patch.setattr(learn, '_step', interrupt)
        assert main(args) == 130
    assert not path.exists()
    assert main(args) == 0
    with np.load(path) as saved:
        before = dict(saved)
    assert main([*args, '--work', str(tmp_path / 'unbroken')]) == 0
    with np.load(path) as saved:
        for key, value in before.items():
            assert np.isfinite(value).all()
            np.testing.assert_allclose(value, saved[key], atol=1e-5)
    assert main(['check', str(path), *common]) == 0
    assert seen == [path] * 3
    assert main([*args, '--seed', '2']) == 2


def test_sender_practises_through_a_frozen_receiver(training):
    torch = training.torch
    rows = np.empty(2, nora_data.OVER)
    draw = np.random.default_rng(5)
    for field in rows.dtype.names:
        rows[field] = draw.normal(size=rows[field].shape)
    rows['voice'] = True
    rx = training.Receiver()
    stage = training.Speaking(training.Overs([rows]), 'cpu', rx, tables())
    stage.batch = 2
    calls = []
    rx.register_forward_hook(lambda *args: calls.append(1))
    first = stage.loss(.1, np.random.default_rng(8))
    assert not calls
    first.backward()
    gradient = stage.nets['tx'].out.weight.grad.clone()
    stage.optimizer.zero_grad()
    second = stage.loss(.8, np.random.default_rng(8))
    second.backward()
    assert len(calls) == 1 and second.item() > first.item()
    assert not torch.allclose(gradient, stage.nets['tx'].out.weight.grad)
    assert all(not value.requires_grad and value.grad is None for value in rx.parameters())


def test_received_rows_use_the_transmitted_clock():
    from types import SimpleNamespace
    start = (nora_data.LEAD + waveform.FRAME + len(waveform.BAND) // 2) / waveform.RATE

    def over(skip):
        return SimpleNamespace(start=start + skip * .12, features=np.zeros((12, 20)), spectrum=np.zeros((12, 128)))

    rx = SimpleNamespace(hear=lambda samples: [over(0), over(2)])
    at, features, spectrum = nora_check.received(rx, None)
    assert at.tolist() == [*range(12), *range(24, 36)]
    assert len(features) == len(spectrum) == 24


class Generated:
    def send(self, samples):
        draw = np.random.default_rng(17)
        values = draw.normal(size=(400, 19, 2)) @ [1, 1j]
        return waveform.modulate(waveform.cells(tables(), values, 'K1A'))


def test_parallel_preparation_keeps_the_serial_rows_in_order(tmp_path):
    lessons = []
    for name in ('b.pcm', 'a.pcm'):
        path = tmp_path / name
        np.arange(recordings.SAMPLES, dtype='<i2').tofile(path)
        lessons.append(recordings.Recording(path, name))
    generated = Generated()
    prepared = nora_data.prepare(lessons, tmp_path / 'overs', tables(), generated, 7, print)
    assert len(prepared) == len(lessons)
    for recording, rows in zip(lessons, prepared):
        draw = np.random.default_rng([7, recording.key])
        serial = nora_data.made(recordings.overs(recording, 7), tables(), generated, draw)
        np.testing.assert_array_equal(rows['voice'], serial['voice'])
        for field in ('said', 'heard', 'spectrum', 'clean', 'came', 'snr'):
            np.testing.assert_allclose(rows[field], serial[field], atol=1e-4)
