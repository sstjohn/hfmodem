# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""FreeDV's RADE V2 nets as published, run in torch and never changed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from hfmodem.caracara.waveform import CARRIERS, FRAME_VALUES, USEFUL

from .freedv import ALIGN, VOICE

_LAYERS = 5
_ON_AIR = np.exp(.75j * np.pi) / USEFUL        # from the sender net's values to symbols


def _arrays(path: Path) -> dict[str, torch.Tensor]:
    stored = torch.load(path, map_location='cpu', weights_only=True)
    return stored.get('state_dict', stored)


def _linear(arrays, name: str) -> nn.Linear:
    weight, bias = arrays[f'{name}.weight'], arrays[f'{name}.bias']
    layer = nn.Linear(weight.shape[1], weight.shape[0])
    layer.load_state_dict({'weight': weight, 'bias': bias})
    return layer


class _Stack(nn.Module):
    """Recurrent and convolving layers in turn, each fed all that came before it."""

    def __init__(self, arrays, prefix: str, last: str) -> None:
        super().__init__()
        arrays = {name.removeprefix(prefix): value for name, value in arrays.items() if name.startswith(prefix)}
        self.first, self.last = _linear(arrays, 'dense_1'), _linear(arrays, last)
        self.recur, self.convolve, self.gates = nn.ModuleList(), nn.ModuleList(), nn.ParameterList()
        for i in range(1, _LAYERS + 1):
            parts = {kind: arrays[f'gru{i}.{kind}_l0'] for kind in ('weight_ih', 'weight_hh', 'bias_ih', 'bias_hh')}
            hidden = parts['weight_hh'].shape[1]
            recur = nn.GRU(parts['weight_ih'].shape[1], hidden, batch_first=True)
            recur.load_state_dict({f'{kind}_l0': value for kind, value in parts.items()})
            self.recur.append(recur)
            weight = arrays[f'conv{i}.conv.weight']
            convolve = nn.Conv1d(weight.shape[1], weight.shape[0], 2)
            convolve.load_state_dict({'weight': weight, 'bias': arrays[f'conv{i}.conv.bias']})
            self.convolve.append(convolve)
            gate = f'glu{i}.gate.parametrizations.weight.original'
            if gate + '0' in arrays:            # stored as lengths and directions
                self.gates.append(arrays[gate + '0'] * functional.normalize(arrays[gate + '1'], dim=1))
        self.requires_grad_(False)

    def forward(self, x):
        x = torch.tanh(self.first(x))
        for i, (recur, convolve) in enumerate(zip(self.recur, self.convolve)):
            state = recur(x)[0]
            if self.gates:
                state = state * torch.sigmoid(state @ self.gates[i].T)
            x = torch.cat([x, state], 2)
            x = torch.cat([x, torch.tanh(convolve(functional.pad(x.transpose(1, 2), (1, 0)))).transpose(1, 2)], 2)
        return self.last(x)


class FreeDV(nn.Module):
    def __init__(self, folder: Path) -> None:
        super().__init__()
        voice, align = _arrays(folder / VOICE), _arrays(folder / ALIGN)
        self._encode = _Stack(voice, 'core_encoder.module.', 'z_dense')
        self._decode = _Stack(voice, 'core_decoder.module.', 'output')
        self._align = nn.Sequential(_linear(align, 'linear_stack.0'), nn.ReLU(), _linear(align, 'linear_stack.2'),
                                    nn.ReLU(), _linear(align, 'linear_stack.4')).requires_grad_(False)

    def send(self, features, bits):
        """Rows of four times 20 features, and a bit for each, to frames of 28 symbols."""
        rows = features.unflatten(2, (4, -1))
        rows = torch.cat([rows, bits[..., None, None].expand(-1, -1, 4, 1)], 3).flatten(2)
        return torch.view_as_complex(self._encode(rows).unflatten(2, (FRAME_VALUES, 2)).contiguous()) * _ON_AIR

    def receive(self, symbols):
        """Features, and the text channel's bit four times over."""
        out = self._decode(self._values(symbols)).unflatten(2, (4, -1))
        return out[..., :-1].flatten(2), out[..., -1]

    def aligned(self, symbols):
        """How sure its frame alignment is of each frame."""
        return functional.logsigmoid(self._align(self._values(symbols)))

    @staticmethod
    def _values(symbols):
        return torch.view_as_real(symbols * USEFUL).flatten(2)


def turn(angle: torch.Tensor) -> torch.Tensor:
    return torch.complex(angle.cos(), angle.sin())


def shifted(symbols: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
    """Symbols of 14 carriers read a few samples off their time."""
    carriers = torch.as_tensor(CARRIERS, device=symbols.device, dtype=torch.float32)
    return symbols * turn(-2 * torch.pi * carriers * samples / USEFUL)
