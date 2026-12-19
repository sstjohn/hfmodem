# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Bounded, receiver-owned reuse of immutable signal preparation."""
from collections import OrderedDict
from contextvars import ContextVar
from functools import wraps

import numpy as np

_current = ContextVar('p4_preparation', default=None)
_LIMIT = 32 * 1024 * 1024


def _key(value):
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, (tuple, list, range)):
        return tuple(_key(item) for item in value)
    return value


def _size(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, tuple):
        return sum(map(_size, value))
    return 64


class Preparation:
    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def run(self, function, args, kwargs):
        # Full sample bytes distinguish mutations and every extent. Prefixes
        # cannot share Hilbert results: their edge conditions are different.
        key = function, _key(args), tuple((k, _key(v)) for k, v in kwargs.items())
        if key in self.entries:
            value, size = self.entries.pop(key)
            self.entries[key] = value, size
            return value
        value = function(*args, **kwargs)
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
        size = _size(key) + _size(value)
        if size <= _LIMIT:
            while self.entries and (self.size + size > _LIMIT or len(self.entries) >= 128):
                _, (_, old_size) = self.entries.popitem(last=False)
                self.size -= old_size
            self.entries[key] = value, size
            self.size += size
        return value


def memoize(function):
    @wraps(function)
    def prepared(*args, **kwargs):
        work = _current.get()
        return (function(*args, **kwargs) if work is None
                else work.run(function, args, kwargs))
    return prepared


def reader(function):
    @wraps(function)
    def prepared(self, *args, **kwargs):
        token = _current.set(self._signal_preparation)
        try:
            return function(self, *args, **kwargs)
        finally:
            _current.reset(token)
    return prepared
