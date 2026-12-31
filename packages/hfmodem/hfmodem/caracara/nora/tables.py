# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Cell numbers are absolute, in symbol order, starting at zero."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

PILOTS = np.array([0, 10, 19, 35, 45, 55, 61, 71, 81])
OTHER = np.delete(np.arange(87), PILOTS)
VOICE = OTHER[:76].reshape(19, 4).T
_PHASES = (1, 1j, -1, -1j)


def _phases(*rows):
    return np.array([[_PHASES[int(c)] for c in row] for row in rows])


_PILOT = _phases('311010002', '321313121')
_START = _phases('32312201001230203031130301313', '20212201211212301120002013032', '02103211300120333013332211113').ravel()
_MARK = np.array([8, 9, 11, 12, 24, 28, 37, 39, 41, 42, 47, 49, 50, 56, 57, 58, 59, 62, 64, 67, 69, 74, 82, 83])
_MARKS = _phases('200112130313222132110222', '312102210311310113022211') * ((1 + 1j) / np.sqrt(2))
_PERM = np.array([
    [78, 2, 1, 5, 107, 53, 106, 15, 4, 99, 101, 93, 68, 97, 9, 84, 16, 6,
     63, 32, 52, 61, 69, 102, 34, 38, 54, 39, 56, 22, 37, 77, 72, 89, 95, 20,
     90, 46, 29, 80, 0, 64, 31, 28, 44, 40, 81, 8, 43, 3, 55, 41, 30, 27,
     85, 60, 75, 49, 13, 24, 83, 87, 18, 73, 59, 50, 104, 79, 45, 91, 105, 25,
     33, 7, 67, 48, 103, 12, 47, 96, 82, 51, 11, 76, 21, 57, 98, 66, 42, 74,
     36, 23, 65, 92, 100, 17, 26, 88, 71, 86, 70, 19, 10, 35, 62, 14, 58, 94],
    [55, 48, 80, 29, 42, 86, 44, 54, 0, 46, 36, 53, 19, 32, 18, 37, 47, 59,
     12, 28, 13, 90, 101, 97, 52, 85, 30, 92, 88, 91, 67, 102, 68, 64, 38, 74,
     5, 78, 1, 9, 73, 95, 4, 7, 66, 94, 2, 89, 60, 51, 15, 98, 63, 103,
     61, 100, 23, 57, 43, 10, 49, 14, 82, 3, 27, 104, 93, 45, 96, 33, 40, 31,
     26, 35, 22, 70, 21, 105, 20, 71, 24, 83, 16, 79, 50, 69, 75, 106, 41, 39,
     107, 65, 84, 11, 34, 56, 17, 58, 99, 72, 81, 25, 62, 77, 8, 87, 76, 6],
])


@dataclass(frozen=True)
class Tables:
    PILOT: np.ndarray = field(default_factory=lambda: _PILOT)
    START: np.ndarray = field(default_factory=lambda: _START)
    ID_MARK: np.ndarray = field(default_factory=lambda: _MARK)
    ID_MARKS: np.ndarray = field(default_factory=lambda: _MARKS)
    ID_DATA: np.ndarray = field(default_factory=lambda: np.setdiff1d(OTHER, _MARK))
    ID_PERM: np.ndarray = field(default_factory=lambda: _PERM)

    @classmethod
    def load(cls, path=None) -> Tables:
        if not path or not Path(path).is_file():
            raise FileNotFoundError('NORA V2 is unavailable without its waveform tables')
        with np.load(path, allow_pickle=False) as data:
            return cls(**dict(data))

    def __post_init__(self):
        shapes = ((2, 9), (87,), (24,), (2, 24), (54,), (2, 108))
        for column, shape in zip(fields(self), shapes, strict=True):
            name = column.name
            a = np.asarray(getattr(self, name))
            if a.shape != shape:
                raise ValueError(f'{name} needs shape {shape}')
            if name in ('PILOT', 'START', 'ID_MARKS'):
                a = a.astype(complex)
                legal = np.isin(a, _PHASES)
                if name == 'ID_MARKS':
                    legal |= np.isclose(abs(a.real), 2 ** -.5) & np.isclose(abs(a.imag), 2 ** -.5)
                if not legal.all():
                    raise ValueError(f'invalid phase in {name}')
            else:
                if a.dtype.kind not in 'iu' or np.any(a < 0) or np.any(a >= 108):
                    raise ValueError(f'invalid index in {name}')
                a = a.astype(int)
            a.flags.writeable = False
            object.__setattr__(self, name, a)
        if not np.array_equal(self.START[PILOTS], self.PILOT[0]):
            raise ValueError('START must include the even pilots')
        if not np.array_equal(np.sort(np.r_[self.ID_MARK, self.ID_DATA]), OTHER):
            raise ValueError('ID_MARK and ID_DATA must partition the 78 non-pilot cells')
        if not np.all(np.sort(self.ID_PERM) == np.arange(108)):
            raise ValueError('each ID_PERM must permute the 108 bits')
