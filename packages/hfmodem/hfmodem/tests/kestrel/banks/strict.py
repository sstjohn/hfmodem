# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Poison every built-in table source while a bank other than the built-in one
is in effect, so a link that passes under it read nothing but the bank."""
from contextlib import contextmanager
import inspect
import sys

import numpy as np
import pytest

from hfmodem.kestrel import banks
from hfmodem.kestrel.coding import turbo
from hfmodem.kestrel.rx import cq, tablegen as tg, varahf2300, varaofdm, varatone


class LegacyRead(AssertionError):
    pass


class Sentinel:
    def __init__(self, name, value):
        self.name, self.value = name, value

    def read(self):
        if banks.current() is not banks.BUILTIN:
            raise LegacyRead(f'built-in table read under a bank: {self.name}')
        return self.value

    def __getitem__(self, key):
        return self.read()[key]

    def __getattr__(self, name):
        return getattr(self.read(), name)

    def __iter__(self):
        return iter(self.read())

    def __len__(self):
        return len(self.read())

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.read(), dtype=dtype)


GENERATORS = (tg.permutation, tg._scramble, tg._generated_columns, tg._gap_state, tg._base_gap_state,
              tg._gap_cells, tg._tone_pilots, tg._measured_grid480_k, turbo._generated_il,
              turbo._generated_interleaver, varatone._generated_perms, varaofdm._generated_perms,
              cq._generated_tables)
DATA = {tg: ('_GRID_ROWS', '_GRID480_CELLS', '_GRID480_TAIL', '_CHAIN_END', '_REC0_BINS',
             '_REC1_BINS', '_REC2_BINS', '_BW500_REC0_BINS'),
        varahf2300: ('ALLOC_REC0', 'ALLOC_REC1', 'ALLOC_REC2'),
        cq: ('ALLOCATION', 'REFERENCE_BINS', 'DATA_BINS', 'REFERENCE_CLASSES')}


@contextmanager
def strict_sources():
    forbidden = {inspect.unwrap(fn).__code__: fn.__qualname__ for fn in GENERATORS}
    previous = sys.getprofile()

    def guard(frame, event, arg):
        if event == 'call' and frame.f_code in forbidden and banks.current() is not banks.BUILTIN:
            raise LegacyRead(f'built-in generator called under a bank: {forbidden[frame.f_code]}')
        if previous is not None:
            previous(frame, event, arg)

    with pytest.MonkeyPatch.context() as patch:
        for module, names in DATA.items():
            for name in names:
                patch.setitem(vars(module), name, Sentinel(f'{module.__name__}.{name}', vars(module)[name]))
        sys.setprofile(guard)
        try:
            yield
        finally:
            sys.setprofile(previous)
