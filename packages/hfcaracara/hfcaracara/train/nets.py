# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""The nets that are trained: hfmodem.caracara runs them from the same names."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from hfmodem.caracara import speech

LAYERS, WIDTH = 3, 256
VALUES = 28                             # complex, to a frame


def level(symbols: torch.Tensor, across) -> torch.Tensor:
    return symbols.abs().square().mean(across, keepdim=True).sqrt() + 1e-9


class Receiver(nn.Module):
    """Frames of symbols to speech features, the text channel's bit and a recognizer's spectrogram."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(2 * VALUES + 1, WIDTH)
        self.rnn = nn.ModuleList(nn.GRU(WIDTH if i == 0 else 2 * WIDTH, WIDTH, batch_first=True, bidirectional=True)
                                 for i in range(LAYERS))
        self.mix = nn.Linear(WIDTH + 2 * WIDTH * LAYERS, 2 * WIDTH)
        self.out = nn.Linear(2 * WIDTH, speech.ROW + 1 + 4 * speech.MELS)

    def forward(self, symbols):
        symbols = symbols / level(symbols, (1, 2))
        layers = [torch.tanh(self.inp(torch.cat([torch.view_as_real(symbols).flatten(2), level(symbols, 2)], 2)))]
        for rnn in self.rnn:
            layers.append(rnn(layers[-1])[0])
        return self.out(torch.relu(self.mix(torch.cat(layers, 2)))).split([speech.ROW, 1, 4 * speech.MELS], 2)


class Aligner(nn.Module):
    """How likely each run of four symbols is two frames, taken on the right carriers and from an even symbol."""

    def __init__(self, width: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4 * VALUES, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 1))

    def forward(self, symbols):
        values = torch.view_as_real(symbols / level(symbols, (1, 2))).flatten(2)
        return self.net(values.unfold(1, 4, 1).transpose(2, 3).flatten(2))[..., 0]


class Sender(nn.Module):
    """Rows of `speech.frames` and the text channel's bits to frames of symbols, as real pairs."""

    def __init__(self) -> None:
        super().__init__()
        self.inp = nn.Linear(speech.ROW + 1, WIDTH)
        self.rnn = nn.ModuleList(nn.GRU(WIDTH, WIDTH, batch_first=True) for _ in range(LAYERS))
        self.out = nn.Linear(WIDTH * (LAYERS + 1), 2 * VALUES)

    def forward(self, said, bits):
        layers = [torch.tanh(self.inp(torch.cat([said / 3, bits[..., None]], 2)))]
        for rnn in self.rnn:
            layers.append(rnn(layers[-1])[0])
        return self.out(torch.cat(layers, 2))


def write(path, receiver: Receiver, aligner: Aligner, sender: Sender, scale: float) -> None:
    arrays = {f'{part}.{name}': value.cpu().numpy() for part, net in (('rx', receiver), ('al', aligner), ('tx', sender))
              for name, value in net.state_dict().items()}
    arrays['tx.scale'] = np.array(scale)
    with open(path, 'wb') as file:
        np.savez(file, **{name: value.astype(np.float16) for name, value in arrays.items()})
