# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Making the nets, without FreeDV's files; what needs PyTorch is skipped where there is none."""
from hashlib import sha256
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest

from hfcaracara.train import check, freedv, recordings
from hfcaracara.train.__main__ import main
from hfmodem.caracara import speech
from hfmodem.caracara.receiver import Receiver
from hfmodem.caracara.sender import Sender
from hfmodem.caracara.waveform import RATE, modulate


@pytest.fixture
def authors(tmp_path, monkeypatch):
    """A stand-in for the authors' repository, and this computer's data folder."""
    monkeypatch.setattr(freedv, 'home', lambda: tmp_path / 'data')
    source = tmp_path / 'source'
    for name in freedv.FILES:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_text(name)
        monkeypatch.setitem(freedv.FILES, name, sha256(name.encode()).hexdigest())
    return source


def test_fetched_files_are_kept_with_their_licence(authors):
    folder = freedv.fetch(origin=authors.as_uri())
    assert freedv.found() == folder
    assert (folder / freedv.TERMS).read_text() == freedv.TERMS
    (authors / freedv.VOICE).unlink()
    assert freedv.fetch(origin=authors.as_uri()) == folder


def test_a_file_that_is_not_the_pinned_one_is_not_kept(authors):
    (authors / freedv.VOICE).write_text('another version')
    with pytest.raises(ValueError, match='not the file expected'):
        freedv.fetch(origin=authors.as_uri())
    assert not [path for path in freedv.home().rglob('*') if path.is_file()]


def test_fetching_waits_for_a_yes(authors, monkeypatch, capsys):
    monkeypatch.setattr('builtins.input', lambda prompt: '')
    monkeypatch.setattr(freedv, 'fetch', lambda: pytest.fail('fetched'))
    assert main(['fetch']) == 0
    shown = capsys.readouterr().out
    assert freedv.SOURCE in shown and 'BSD 2-Clause' in shown


@pytest.mark.parametrize('copy, said', [(None, 'hfcaracara.train fetch'), ('empty', 'not a copy'),
                                        ('other', 'is not the RADE V2')])
def test_one_sentence_when_freedv_is_missing_or_another_version(authors, tmp_path, capsys, copy, said):
    (tmp_path / 'empty').mkdir()
    (authors / freedv.ALIGN).write_text('another version')
    named = {'empty': tmp_path / 'empty', 'other': authors}
    assert main(['make', '--speech', str(tmp_path), *(['--freedv', str(named[copy])] if copy else [])]) == 2
    error = capsys.readouterr().err
    assert said in error and error.count('\n') == 1


def test_the_list_of_recordings():
    listed = files('hfcaracara.train').joinpath('librivox.tsv').read_text('utf-8')
    rows = [line.split('\t') for line in listed.splitlines()]
    assert len({url for url, _, _ in rows}) == len(rows) == 544
    assert all(url.startswith('https://archive.org/download/') and 'publicdomain' in terms for url, _, terms in rows)


def test_the_same_recordings_are_always_held_out(tmp_path):
    for i in range(90):
        (tmp_path / f'{i}').mkdir()
        (tmp_path / f'{i}' / 'speech.mp3').touch()
    (tmp_path / 'notes.txt').touch()
    lessons, held = recordings.recordings(tmp_path)
    assert (len(lessons), len(held)) == (88, 2)
    assert recordings.recordings(tmp_path)[1] == held
    assert len({recording.label for recording in lessons + held}) == 90
    with pytest.raises(ValueError, match='at least two'):
        recordings.recordings(tmp_path / '0')


def test_a_long_recording_gives_five_minutes_from_past_its_announcement(tmp_path):
    soundfile = pytest.importorskip('soundfile')
    seconds = np.repeat(np.arange(500) / 1000, 8000)
    soundfile.write(tmp_path / 'long.wav', seconds, 8000, subtype='FLOAT')
    sound = recordings.read(tmp_path / 'long.wav')
    assert len(sound) == 300 * speech.RATE
    assert sound[[8000, -8000]] == pytest.approx([.075, .374], abs=1e-3)
    soundfile.write(tmp_path / 'short.wav', seconds[:800000], 8000, subtype='FLOAT')
    assert len(recordings.read(tmp_path / 'short.wav')) == 100 * speech.RATE


def test_overs_are_repeatable_and_pauses_are_silent(monkeypatch, tmp_path):
    noise = np.random.default_rng(0).normal(0, .1, 2 * recordings.SAMPLES + 100)
    monkeypatch.setattr(recordings, 'read', lambda path: noise)
    recording = recordings.Recording(tmp_path / 'a.wav', 'a.wav')
    sound = recordings.overs(recording, 3)
    assert sound.shape == (2, recordings.SAMPLES)
    assert np.array_equal(sound, recordings.overs(recording, 3))
    quiet = recordings.paused(sound, np.random.default_rng(1))
    assert np.abs(quiet[:, :1600]).max() <= 1 / 32768
    assert np.abs(sound[:, :1600]).max() > .01


def test_pitch_glides_between_voiced_moments():
    said = np.zeros((1, speech.ROW), np.float32).reshape(4, -1)
    said[:, -2] = 1, 2.5, 0, .4
    said[:, -1] = .6, 0, 0, .6
    rows = recordings.heard(said.reshape(1, -1)).reshape(4, -1)
    assert rows[:, -2] == pytest.approx([.5, .7, .9, 1.1])
    assert (rows[:, -1] > 0).tolist() == [True, False, False, True]


def test_scores_follow_an_over_wherever_it_was_found():
    draw = np.random.default_rng(0)
    features = draw.normal(size=(recordings.FRAMES, speech.ROW)).astype(np.float32)
    bits = draw.choice([-1., 1.], recordings.FRAMES)
    signal = modulate(np.zeros((2 * recordings.FRAMES, 14)) + .1)
    got = features[10:200].copy()
    got.reshape(-1, 20)[:, 0] += .2
    over = SimpleNamespace(start=.5 + 11 * .04, features=got.reshape(-1, 20))
    receiver = SimpleNamespace(hear=lambda samples: [over], text_bits=lambda samples: [bits[10:200]])
    score = check.receiving(receiver, [(signal, features, bits)], 13, 'awgn')
    assert score.share == pytest.approx(190 / 300)
    assert score.sound == pytest.approx(10 * .2 / np.sqrt(18), rel=1e-3)
    assert score.pitch == score.text == 0
    receiver = SimpleNamespace(hear=lambda samples: [], text_bits=lambda samples: [])
    assert 'nothing received' in str(check.receiving(receiver, [(signal, features, bits)], 13, 'awgn'))


@pytest.fixture
def made(tmp_path):
    """Overs of noise, prepared for a sender that is no more than a fixed projection."""
    torch = pytest.importorskip('torch')
    from hfcaracara.train import learn
    draw = np.random.default_rng(0)
    project = torch.from_numpy(draw.normal(0, .05, (speech.ROW, 56)).astype(np.float32))

    class Peer:
        def send(self, features, bits):
            return torch.view_as_complex((features @ project).unflatten(2, (28, 2)).contiguous())

        def receive(self, symbols):
            values = torch.view_as_real(symbols).flatten(2)
            return values @ project.T, values[..., :4]

        def aligned(self, symbols):
            return symbols.abs()

    sound = draw.normal(0, .05, (3, recordings.SAMPLES))
    np.save(tmp_path / 'overs.npy', learn._made(sound, Peer(), draw, 'cpu'))
    every = learn.Overs([tmp_path / 'overs.npy'])
    return SimpleNamespace(torch=torch, learn=learn, overs=every, peer=Peer(), folder=tmp_path)


def _stages(made, monkeypatch):
    monkeypatch.setattr(made.learn.Listening, 'batch', 4)
    monkeypatch.setattr(made.learn.Listening, 'frames', 20)
    monkeypatch.setattr(made.learn.Speaking, 'batch', 2)
    return (lambda: made.learn.Listening(made.overs, made.overs, 'cpu'),
            lambda: made.learn.Speaking(made.overs, made.peer, made.overs.scale(), 'cpu'))


@pytest.mark.parametrize('which', [0, 1])
def test_a_stopped_run_ends_as_an_unbroken_one(made, monkeypatch, which):
    make = _stages(made, monkeypatch)[which]
    learn, torch = made.learn, made.torch

    def run(saved, stop_after=None):
        torch.manual_seed(1)
        stage, whole, taken = make(), learn._step, []
        if stop_after:
            def step(*args):
                taken.append(whole(*args))
                if len(taken) == stop_after:
                    learn.signal.raise_signal(learn.signal.SIGINT)
                return taken[-1]
            with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
                patch.setattr(learn, '_step', step)
                learn.teach(stage, saved, 4, 5, lambda text: None)
            stage = make()
        return learn.teach(stage, saved, 4, 5, lambda text: None).state_dict()

    whole, broken = run(made.folder / 'a.pt'), run(made.folder / 'b.pt', stop_after=2)
    for name, value in whole.items():
        assert torch.allclose(value, broken[name], rtol=1e-4, atol=1e-6), name


def test_the_modem_runs_the_nets_as_they_were_trained(made, monkeypatch):
    from hfcaracara.train import nets
    torch = made.torch
    torch.manual_seed(0)
    rx, al, tx = nets.Receiver().half().float(), nets.Aligner(), nets.Sender().half().float()
    nets.write(made.folder / 'nets.npz', rx, al, tx, .125)
    stored = np.load(made.folder / 'nets.npz')
    assert {value.dtype for value in stored.values()} == {np.dtype(np.float16)}

    draw = np.random.default_rng(2)
    symbols = (draw.normal(size=(30, 28, 2)) @ [1, 1j]).astype(np.complex64)
    receiver = Receiver(made.folder / 'nets.npz')
    monkeypatch.setattr(receiver, '_align', lambda over: (symbols, 0))
    features, bit, spectrum = (part[0].detach().numpy() for part in rx(torch.from_numpy(symbols)[None]))
    got = receiver._outputs(None)[0]
    assert np.allclose(got, np.c_[features, bit, spectrum], atol=2e-3)

    monkeypatch.setattr('hfmodem.caracara.sender.confine', lambda signal: signal)
    sound = draw.normal(0, .05, 8 * 640)
    said = torch.from_numpy(speech.frames(sound))[None]
    values = tx(said, -torch.ones(1, 8)) * .125
    signal = Sender(made.folder / 'nets.npz').send(sound)
    wanted = modulate(torch.view_as_complex(values.unflatten(2, (28, 2)).contiguous())[0].detach().numpy())
    assert len(signal) == (16 + 6) * RATE // 50
    assert np.allclose(signal, wanted, atol=2e-3)
