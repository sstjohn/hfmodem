# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Train on recovered NORA V2, Mondrian or PACE values and replay measured channel errors."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from hfmodem.caracara import speech
from hfmodem.caracara.mondrian import text, waveform
from hfmodem.caracara.nora.nets import FEATURES, HOPS, VALUES
from hfmodem.caracara.nora.tables import PILOTS, VOICE
from hfmodem.caracara.pace import waveform as pace

from . import learn
from .nora_data import BATCH, CALL, FRAMES, ROWS

_WIDTH = 192
_MONDRIAN_RX = 256


class Network(nn.Module):
    def __init__(self, inputs, outputs, width):
        super().__init__()
        self.inp = nn.Linear(inputs, width)
        self.rnn = nn.ModuleList(nn.GRU(width if i == 0 else 2 * width, width,
                                        batch_first=True, bidirectional=True) for i in range(3))
        self.mix = nn.Linear(7 * width, 2 * width)
        self.out = nn.Linear(2 * width, outputs)

    def forward(self, rows):
        layers = [torch.tanh(self.inp(rows))]
        for rnn in self.rnn:
            layers.append(rnn(layers[-1])[0])
        return self.out(torch.relu(self.mix(torch.cat(layers, 2))))


class Receiver(Network):
    def __init__(self, values=VALUES):
        super().__init__(3 * values, HOPS * (FEATURES + speech.MELS),
                         _WIDTH if values == VALUES else _MONDRIAN_RX)

    def forward(self, pairs, snr):
        out = super().forward(torch.cat([pairs, snr / 2], 2))
        return out.split([HOPS * FEATURES, HOPS * speech.MELS], 2)


class Sender(Network):
    def __init__(self, values=VALUES):
        super().__init__(HOPS * (FEATURES + speech.MELS), 2 * values, _WIDTH)

    def forward(self, said, spectrum):
        rows = torch.cat([said.unflatten(2, (HOPS, FEATURES)) / 3,
                          (spectrum.unflatten(2, (HOPS, speech.MELS)) + 4) / 4], 3)
        out = super().forward(rows.flatten(2))
        if out.shape[-1] == 2 * pace.VALUES:
            return phases(out)
        return unit(out)


def phases(pairs):
    z = pairs.unflatten(-1, (-1, 2))
    power = z.square().sum(-1, keepdim=True)
    unit = z / power.clamp_min(1e-30).sqrt()
    return torch.where(power > 0, unit, z.new_tensor([1., 0.])).flatten(-2)


class Peaks:
    """The waveform's four projections on a shorter grid, with real pairs for MPS."""

    def __init__(self, tables, on):
        cells = np.zeros((FRAMES, 87), np.complex64)
        cells[:, PILOTS] = tables.PILOT[(1 + np.arange(FRAMES)) % 2]
        self.fixed = torch.from_numpy(cells.view(np.float32)).to(on)
        self.free = (self.fixed.unflatten(1, (87, 2)).abs().sum(2) == 0).float().repeat_interleave(2, 1)
        self.index = torch.as_tensor((2 * VOICE.ravel()[:, None] + np.arange(2)).ravel(), device=on)
        self.up = projection(29, 96, on)

    def __call__(self, pairs, phase=None):
        def scale(x):
            x = unit(x)
            return (x.reshape(batch, FRAMES, -1) * self.free + self.fixed).reshape(-1, 58)

        batch = len(pairs)
        cells = self.fixed.expand(batch, -1, -1).index_copy(2, self.index, pairs.reshape(batch, FRAMES, -1))
        x = reduce_peaks(cells.reshape(-1, 58), self.up, scale)
        return x.reshape(batch, FRAMES, -1).index_select(2, self.index).reshape_as(pairs)


def projection(carriers, size, on):
    # Quadrature pairs, in carrier order on the left, sample order on the right.
    bins = np.arange(carriers) - carriers // 2
    phase = 2 * np.pi * np.outer(bins, np.arange(size)) / size
    c, s = np.cos(phase), np.sin(phase)
    matrix = np.stack([c, s, -s, c], 2).reshape(carriers, size, 2, 2).transpose(0, 2, 1, 3)
    return torch.tensor(matrix.reshape(2 * carriers, -1), dtype=torch.float32, device=on)


def unit(x):
    return x / (2 * x.square().mean(-1, keepdim=True)).clamp_min(1e-8).sqrt()


def reduce_peaks(cells, up, scale):
    down = up.T / (up.shape[1] // 2)
    x = scale(cells)
    for _ in range(4):
        wave = (x @ up).unflatten(1, (-1, 2))
        power = wave.square().sum(2, keepdim=True)
        limit = 10 ** .1 * power.mean(1, keepdim=True)
        wave = wave * (limit / power.clamp_min(1e-8)).clamp_max(1).sqrt()
        x = scale(wave.flatten(1) @ down)
    return x


class MondrianPeaks:
    def __init__(self, on):
        # The slow bits change the peaks, but unlike NORA pilots they aren't restored after clipping.
        cells = np.zeros((text.FRAMES, 4, 47), np.complex64)
        signs = 1. - 2 * text.encode(*CALL)
        cells[:, waveform.ROWS, waveform.SLOW] = signs[:, waveform.BITS]
        self.slow = torch.from_numpy(cells.view(np.float32).reshape(text.FRAMES, -1)).to(on)
        self.frame = torch.arange(FRAMES, device=on)
        carriers = waveform.VOICE + 47 * waveform.ROWS
        self.index = torch.as_tensor((2 * carriers.ravel()[:, None] + np.arange(2)).ravel(), device=on)
        self.up = projection(47, 160, on)

    def __call__(self, pairs, phase):
        frames = (phase[:, None] + self.frame) % text.FRAMES
        fixed = self.slow.index_select(0, frames.flatten())
        cells = fixed.index_copy(1, self.index, pairs.reshape(len(fixed), -1))
        x = reduce_peaks(cells.reshape(-1, 94), self.up, unit)
        return x.reshape_as(fixed).index_select(1, self.index).reshape_as(pairs)


class Overs:
    def __init__(self, files):
        self.files = files
        self.values = files[0]['snr'].shape[-1]
        self.ends = np.cumsum([len(f) for f in files])

    def draw(self, dice, batch, on):
        picks = dice.integers(self.ends[-1], size=batch)
        files = np.searchsorted(self.ends, picks, 'right')
        rows = [self.files[f][p - self.ends[f]] for p, f in zip(picks, files)]
        data = {name: torch.from_numpy(np.stack([row[name] for row in rows]).astype(np.float32)).to(on)
                for name in rows[0].dtype.names}
        if self.values == waveform.VALUES:
            # One leading frame per teacher invocation, then groups of 100.
            starts = np.r_[0, self.ends[:-1]]
            phase = 1 + (picks - starts[files]) % BATCH * FRAMES
            data['phase'] = torch.as_tensor(phase, device=on)
        return data


def channel(pairs, data, dice):
    """Keep some measured paths intact. Reuse the others on fresh speech.

    Subtract the MMSE-shrunk clean signal, keeping the tracker's errors and noise
    together with the SNR it reported for each cell.
    """
    snr = data['snr']
    gain = torch.sigmoid(snr * np.log(10.)).repeat_interleave(2, 2)
    error = data['came'] - gain * data['clean']
    order = np.arange(len(pairs))
    keep = len(order) // 4
    dice.shuffle(order[keep:])
    pick = torch.as_tensor(order, device=pairs.device)
    snr, gain, error = (x.index_select(0, pick) for x in (snr, gain, error))
    lost = dice.random((len(pairs), FRAMES)) < .01
    if pairs.shape[-1] != 2 * VALUES:
        late = dice.integers(1, 9, len(pairs)) * (dice.random(len(pairs)) < .2)
        lost |= np.arange(FRAMES) < late[:, None]
    lost = torch.as_tensor(lost, device=pairs.device).repeat_interleave(4, 1)
    missing = lost | (data['voice'] == 0) | (data['voice'].index_select(0, pick) == 0) | (snr == -2).all(2)
    return ((gain * pairs + error).masked_fill(missing[..., None], 0.),
            snr.masked_fill(missing[..., None], -2.))


def voice(receiver, pairs, data, dice):
    features, seen = receiver(*channel(pairs, data, dice))
    spectrum = data['spectrum']
    mask = data['voice'] if pairs.shape[-1] == 2 * pace.VALUES else None
    if mask is not None:
        spectrum = spectrum.masked_fill(mask[..., None] == 0, -10.)
    spectrum = spectrum.maximum(spectrum.amax((1, 2), keepdim=True) - 8)
    distance = learn.distance(features, data['heard'], HOPS)
    if mask is not None:
        distance = distance * mask
        seen = torch.where(mask[..., None].bool(), seen, spectrum)
    loss = distance.mean() + (seen - spectrum).square().mean()
    if pairs.shape[-1] != 2 * VALUES:
        # Preserve changes within a syllable and the energy of narrow peaks.
        def picture(x):
            rows = x.reshape(len(x), ROWS * HOPS, speech.MELS)
            energy = torch.logsumexp(rows * np.log(10.), 2) / np.log(10.)
            return rows[:, 1:] - rows[:, :-1], energy

        delta, level = picture(seen)
        change, target = picture(spectrum)
        difference = (delta - change).square()
        if mask is not None:
            keep = mask.repeat_interleave(HOPS, 1)
            difference = difference * (keep[:, 1:] * keep[:, :-1])[..., None]
        loss = loss + .25 * difference.mean() + .5 * (level - target).square().mean()
    return loss


class Listening:
    name, steps, warm, floor, rate = 'receiving', 20000, 500, .01, 1.5e-3
    batch = 48

    def __init__(self, overs, on):
        self.overs, self.on = overs, on
        self.nets = nn.ModuleDict({'rx': Receiver(overs.values)}).to(on)
        self.optimizer = torch.optim.AdamW(self.nets.parameters(), betas=(.9, .98), weight_decay=1e-3)

    def loss(self, at, dice):
        data = self.overs.draw(dice, self.batch, self.on)
        return voice(self.nets['rx'], data['clean'], data, dice)


class Speaking:
    name, steps, warm, floor, rate = 'sending', 20000, 300, .02, 1e-3
    batch = 32

    def __init__(self, overs, on, receiver, tables):
        self.overs, self.on = overs, on
        self.receiver = receiver.train(torch.device(on).type == 'cuda').requires_grad_(False)
        self.peaks = None
        if overs.values != pace.VALUES:
            self.peaks = MondrianPeaks(on) if tables is None else Peaks(tables, on)
        self.nets = nn.ModuleDict({'tx': Sender(overs.values)}).to(on)
        self.optimizer = torch.optim.AdamW(self.nets.parameters(), betas=(.9, .98), weight_decay=1e-3)

    def loss(self, at, dice):
        data = self.overs.draw(dice, self.batch, self.on)
        sent = self.nets['tx'](data['said'], data['spectrum'])
        if self.peaks is None:
            # Half the squared chord is 1 - cos(phase error). Clean amplitudes
            # include the limiter and equalizer and carry no training target.
            received, target = sent, phases(data['clean'])
        else:
            received, target = self.peaks(sent, data.get('phase')), data['clean']
        alike = ((received - target).square().mean(2) * data['voice']).mean()
        if at < .4:
            return 4 * alike
        # Keep matching the other sender even when our own receiver would accept a different signal.
        return 4 * alike + voice(self.receiver, received, data, dice)


def train(files, tables, args, steps, say):
    on = learn.device(args.device)
    overs = Overs(files)
    say(f'{overs.ends[-1] / 300:.2f} hours of speech, training on {on}')

    def teach(stage):
        name = stage.name
        began = time.monotonic()
        say(f'Training for {name}')
        nets = learn.teach(stage, args.work / f'{name}.pt', steps[name], args.seed, say)
        say(f'  {name} took {time.monotonic() - began:.1f} s')
        return nets

    torch.manual_seed(args.seed)
    rx = teach(Listening(overs, on))['rx']
    torch.manual_seed(args.seed)
    tx = teach(Speaking(overs, on, rx, tables))['tx']
    write(args.out, rx, tx)


def write(path, rx, tx):
    arrays = {f'{part}.{name}': value.cpu().numpy().astype(np.float16)
              for part, net in (('rx', rx), ('tx', tx)) for name, value in net.state_dict().items()}
    with path.open('wb') as file:
        np.savez(file, **arrays)
