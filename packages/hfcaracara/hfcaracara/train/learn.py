# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Prepare the overs, then teach the receiving nets and the sending net."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import math
from pathlib import Path
import signal
from threading import Event
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from hfmodem.caracara import speech
from hfmodem.caracara.sync import SPARE
from hfmodem.caracara.waveform import CARRIERS, END, FRAME_VALUES, PREFIX, SYMBOL, USEFUL

from . import channel, nets
from .peer import FreeDV, shifted, turn
from .recordings import FRAMES, Recording, heard, overs, paused

OVER = np.dtype([('said', 'f2', (FRAMES, speech.ROW)), ('heard', 'f2', (FRAMES, speech.ROW)), ('bits', 'f4', FRAMES),
                 ('symbols', 'c8', (FRAMES, FRAME_VALUES)), ('spectrum', 'f2', (FRAMES, 4 * speech.MELS))])
FIELDS = {'said': 'f4', 'heard': 'f4', 'bits': 'f4', 'symbols': 'c8', 'spectrum': 'f4'}
_SAVED_EVERY, _SHOWN_EVERY = 300, 30    # seconds
_PEAK = 1.4                             # over the average, where the sender limits
_TOP = 8.                               # a recognizer's spectrogram ends 80 dB below its loudest place


def device(named: str = '') -> str:
    if named:
        return named
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'


def _made(sound: np.ndarray, peer: FreeDV, draw: np.random.Generator, on: str) -> np.ndarray:
    made = np.empty(len(sound), OVER)
    for over, samples in zip(made, sound):
        over['said'] = speech.frames(samples)
        over['heard'] = heard(over['said'])
        over['spectrum'] = speech.spectrum(samples).reshape(FRAMES, -1)
    made['bits'] = draw.choice([-1., 1.], (len(sound), FRAMES))
    features = torch.from_numpy(made['heard'].astype(np.float32)).to(on)
    with torch.no_grad():
        made['symbols'] = peer.send(features, torch.from_numpy(made['bits']).to(on)).cpu().numpy()
    return made


def prepare(recordings: list[Recording], peer: FreeDV, folder: Path, seed: int, on: str,
            say: Callable[[str], None]) -> list[list[Path]]:
    """What FreeDV's sender makes of the speech: plain overs, radio talk, and overs with pauses, which are
    made of all the radio talk and an eighth of the rest."""
    folder.mkdir(parents=True, exist_ok=True)
    kinds, began, shown = [[], [], []], time.monotonic(), time.monotonic()
    for i, recording in enumerate(recordings):
        kinds[recording.radio].append(folder / f'{recording.label}.npy')
        wanted = [(kinds[recording.radio][-1], False)]
        if recording.radio or i % 8 == 0:
            kinds[2].append(folder / f'{recording.label}-paused.npy')
            wanted.append((kinds[2][-1], True))
        if any(not path.exists() for path, _ in wanted):
            sound = overs(recording, seed)
            for path, pauses in wanted:
                draw = np.random.default_rng([seed, recording.key, pauses])
                part = path.with_suffix('.part')
                with open(part, 'wb') as file:
                    np.save(file, _made(paused(sound, draw) if pauses else sound, peer, draw, on))
                part.replace(path)
        if time.monotonic() - shown > _SHOWN_EVERY:
            shown = time.monotonic()
            say(f'  {i + 1} of {len(recordings)} recordings, '
                f'{span((shown - began) / (i + 1) * (len(recordings) - i - 1))} to go')
    return kinds


def span(seconds: float) -> str:
    if seconds < 90:
        return f'{seconds:.0f} seconds'
    return f'{seconds / 60:.0f} minutes' if seconds < 5400 else f'{seconds / 3600:.1f} hours'


class Overs:
    """The prepared overs, left on the disk until they are drawn."""

    def __init__(self, paths: list[Path]) -> None:
        files = [np.load(path, mmap_mode='r') for path in paths]
        self._files = [file for file in files if len(file)]
        self._ends = np.cumsum([len(file) for file in self._files])

    def __len__(self) -> int:
        return int(self._ends[-1]) if len(self._ends) else 0

    def draw(self, dice: np.random.Generator, count: int, frames: int, fields: tuple[str, ...]) -> list[np.ndarray]:
        """`count` pieces of `frames`, a good few of them from the first frame of an over or to its last."""
        picks = dice.integers(len(self), size=count)
        starts = dice.integers(-50, FRAMES - frames + 51, size=count).clip(0, FRAMES - frames)
        files = np.searchsorted(self._ends, picks, 'right')
        rows = [(self._files[f][int(p - self._ends[f])], s) for f, p, s in zip(files, picks, starts)]
        return [np.stack([row[field][s:s + frames] for row, s in rows]).astype(FIELDS[field]) for field in fields]

    def scale(self) -> float:
        """How strong either half of a symbol's value is."""
        power = [np.mean(np.abs(file['symbols'][:20]) ** 2) for file in self._files]
        return float(np.sqrt(np.mean(power) / 2))


def distance(got, wanted, hops=4):
    """How far apart two rows of speech features sound: pitch counts where there is a voice."""
    got, wanted = got.unflatten(-1, (hops, -1)), wanted.unflatten(-1, (hops, -1))
    shape, pitch, voicing = (got - wanted).split([speech.SHAPE, 1, 1], -1)
    voiced = torch.relu(wanted[..., -1] + .5) ** 2
    return ((shape.square().sum(-1) + 60 * pitch[..., 0].abs() * voiced
             + voicing[..., 0].square()) / speech.SHAPE).mean(-1)


class Listening:
    """The receiver and its aligner, taught on what FreeDV's sender sends."""

    name, steps, warm, floor, rate = 'receiving', 20000, 500, .01, 1.5e-3
    batch, frames, watched = 128, 150, 12

    def __init__(self, plain: Overs, radio: Overs, on: str) -> None:
        self.plain, self.radio, self.on = plain, radio, on
        self.nets = nn.ModuleDict({'rx': nets.Receiver(), 'al': nets.Aligner()}).to(on)
        self.optimizer = torch.optim.AdamW(self.nets.parameters(), betas=(.9, .98), weight_decay=1e-3)

    def loss(self, at: float, dice: np.random.Generator):
        radio = self.batch // 4 if len(self.radio) else 0
        fields = 'heard', 'bits', 'symbols', 'spectrum'
        drawn = self.plain.draw(dice, self.batch - radio, self.frames, fields)
        if radio:
            drawn = [np.concatenate(pair) for pair in zip(self.radio.draw(dice, radio, self.frames, fields), drawn)]
        wanted, bits, symbols, spectrum = (torch.from_numpy(part).to(self.on) for part in drawn)
        spectrum = spectrum.maximum(spectrum.amax((1, 2), keepdim=True) - _TOP)

        frame = torch.arange(self.frames, device=self.on)
        lost = lambda: torch.where(torch.rand(self.batch, 1, device=self.on) < .3,
                                   torch.randint(5, (self.batch, 1), device=self.on), 0)
        kept = ((frame >= lost()) & (frame < self.frames - lost())).float()
        power = symbols.abs().square().mean() * len(CARRIERS)
        came = channel.path((symbols * kept[..., None]).unflatten(2, (2, -1)).flatten(1, 2), power, rough=True)

        read = came[..., SPARE:-SPARE].unflatten(1, (self.frames, 2)).flatten(2)
        features, bit, seen = self.nets['rx'](read)
        voice = distance(features, wanted) + (seen - spectrum).square().mean(2)
        text = functional.softplus(-bit[..., 0] * bits)
        views = self._views(came)
        start = int(dice.integers(views.shape[1] - self.watched))
        first = torch.zeros(self.batch, dtype=torch.long, device=self.on)
        placed = functional.cross_entropy(views[:, start:start + self.watched].sum(1), first)
        return ((voice + .1 * text) * kept).mean() + .1 * placed

    def _views(self, came):
        """The aligner's score of the signal taken rightly, then a symbol late, then the same up to two
        carriers off."""
        count = torch.arange(came.shape[1], device=self.on)[:, None]
        scores = []
        for off in (0, -1, 1, -2, 2):
            back = turn(-2 * math.pi * off * SYMBOL / USEFUL * count)
            score = self.nets['al'](came[..., SPARE + off:SPARE + off + len(CARRIERS)] * back)
            scores += [score[:, 0::2], score[:, 1::2]]
        fewest = min(score.shape[1] for score in scores)
        return torch.stack([score[:, :fewest] for score in scores], 2)


class Speaking:
    """The sender, taught by FreeDV's sender first and then by how FreeDV's receiver hears it."""

    name, steps, warm, floor, rate = 'sending', 20000, 300, .02, 1e-3
    batch, alone, settled = 48, .1, slice(25, 290)

    def __init__(self, every: Overs, peer: FreeDV, scale: float, on: str) -> None:
        self.every, self.peer, self.scale, self.on = every, peer, scale, on
        self.nets = nn.ModuleDict({'tx': nets.Sender()}).to(on)
        self.optimizer = torch.optim.AdamW(self.nets.parameters(), betas=(.9, .98))
        cycles = lambda samples: turn(2 * math.pi * torch.outer(torch.as_tensor(CARRIERS), samples) / USEFUL)
        self._up = cycles(torch.arange(-PREFIX, USEFUL)).to(on)
        self._down = cycles(torch.arange(USEFUL) - PREFIX // 2).conj().T.to(on) / USEFUL
        self._echo = cycles(torch.arange(USEFUL)).to(on)
        self._end = torch.as_tensor(np.sign(END), dtype=torch.float32, device=on)

    def loss(self, at: float, dice: np.random.Generator):
        drawn = self.every.draw(dice, self.batch, FRAMES, ('said', 'heard', 'bits', 'symbols'))
        said, wanted, bits, symbols = (torch.from_numpy(part).to(self.on) for part in drawn)
        out = self.nets['tx'](said, bits) * self.scale
        alike = (out - torch.view_as_real(symbols).flatten(2)).square().mean() / self.scale ** 2
        if at < self.alone:
            return 4 * alike
        sent = torch.view_as_complex(out.unflatten(2, (FRAME_VALUES, 2)).contiguous())
        wave, sent, power, peaks = self._on_air(sent.unflatten(2, (2, -1)).flatten(1, 2))
        faults = peaks + .5 * torch.relu(self._astray(wave) - .55).square().mean()
        faults = faults + .3 * torch.relu(self._endlike(sent).unfold(1, 4, 1).mean(2) - .5).square().mean()

        came = channel.path(sent, power)[..., SPARE:-SPARE]
        came = shifted(came, 12 * torch.rand(self.batch, 1, 1, device=self.on) - 6)
        came = came.unflatten(1, (FRAMES, 2)).flatten(2)
        features, bit = self.peer.receive(came)
        settled = self.settled
        voice = distance(features[:, settled], wanted[:, settled]).mean()
        text = functional.softplus(-2 * bit * bits[..., None])[:, settled].mean()
        return alike + 2 * faults + voice + .1 * text - .05 * self.peer.aligned(came).mean()

    def _on_air(self, symbols):
        """The signal with its peaks held down, the symbols then read from it, its peak power, and how far
        the peaks went over."""
        wave = symbols @ self._up
        size = wave.abs() + 1e-9
        average = size.square().mean((1, 2), keepdim=True).sqrt()
        wave = wave * torch.clamp(_PEAK * average / size, max=1)
        read = wave[..., PREFIX // 2:PREFIX // 2 + USEFUL] @ self._down
        return wave, read, (_PEAK * average) ** 2, torch.relu(size / average - _PEAK).square().mean()

    def _astray(self, wave):
        """A receiver finds the symbols by the repeat in each prefix: how high the best wrong place stands
        beside the right one, over half a second."""
        wave = wave.flatten(1)
        match = wave[:, :-USEFUL] * wave[:, USEFUL:].conj()
        match = functional.avg_pool1d(torch.stack([match.real, match.imag], 1), PREFIX, 1)
        match = match[..., :match.shape[2] // SYMBOL // 24 * 24 * SYMBOL].unflatten(2, (-1, 24, SYMBOL))
        strength = (match.mean(3).square().sum(1) + 1e-9).sqrt()
        return strength[..., PREFIX // 2:SYMBOL - PREFIX // 2 + 1].amax(2) / (strength[..., 0] + 1e-6)

    def _endlike(self, symbols):
        """How much each symbol resembles the one that ends an over."""
        echo = ((symbols * self._end) @ self._echo).abs().square()
        return (echo[..., :PREFIX].sum(2) + echo[..., -PREFIX:].sum(2)) / (echo.sum(2) + 1e-9)


def _step(stage, at: int, steps: int, seed: int) -> float:
    """Everything random in a step comes from its number, so a run that was stopped goes on as if it had not been."""
    torch.manual_seed(seed * 1_000_003 + at)
    share = at / steps
    warm = min(stage.warm, steps // 10)
    rate = stage.rate * min(1, (at + 1) / (warm + 1)) * (.5 * (1 + math.cos(math.pi * share)) + stage.floor)
    for group in stage.optimizer.param_groups:
        group['lr'] = rate
    loss = stage.loss(share, np.random.default_rng([seed, at]))
    stage.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(stage.nets.parameters(), 1.)
    stage.optimizer.step()
    return loss.item()


def pace(stage, steps: int) -> float:
    """Seconds that one of the slower steps takes. The stage is spent by it."""
    taken = []
    for i in range(15):
        began = time.monotonic()
        _step(stage, steps - 1, steps, i)
        taken.append(time.monotonic() - began)
    return float(np.median(taken))


@contextmanager
def _between_steps() -> Iterator[Event]:
    """Ctrl-C waits for the step to end, so that what is saved is whole."""
    asked = Event()
    before = signal.signal(signal.SIGINT, lambda *_: asked.set())
    try:
        yield asked
    finally:
        signal.signal(signal.SIGINT, before)


def teach(stage, saved: Path, steps: int, seed: int, say: Callable[[str], None]) -> nn.ModuleDict:
    at = 0
    if saved.exists():
        kept = torch.load(saved, map_location=stage.on, weights_only=True)
        stage.nets.load_state_dict(kept['nets'])
        stage.optimizer.load_state_dict(kept['optimizer'])
        at = kept['at']

    def save():
        part = saved.with_suffix('.part')
        torch.save({'nets': stage.nets.state_dict(), 'optimizer': stage.optimizer.state_dict(), 'at': at}, part)
        part.replace(saved)

    first, began = at, time.monotonic()
    stored = shown = began
    losses = []
    with _between_steps() as asked:
        while at < steps and not asked.is_set():
            losses.append(_step(stage, at, steps, seed))
            at += 1
            now = time.monotonic()
            if now - shown > _SHOWN_EVERY or at == steps:
                left = span((now - began) / (at - first) * (steps - at))
                say(f'  step {at} of {steps}, error {np.mean(losses):.3f}, {left} to go')
                shown, losses = now, []
            if now - stored > _SAVED_EVERY:
                save()
                stored = now
        save()
    if at < steps:
        raise KeyboardInterrupt
    return stage.nets.eval()
