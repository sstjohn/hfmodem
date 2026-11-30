# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

"""Table banks: the one set of VARA tables a process keys and reads with.

Every kestrel table accessor asks :func:`current` which bank is in effect. With
none installed that is :data:`BUILTIN`, and kestrel generates its own tables
exactly as it always has.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import weakref

from .bank import BUILTIN, Bank, Undecodable, load, write

__all__ = ('BUILTIN', 'Bank', 'Undecodable', 'bound', 'cached', 'current', 'install', 'load', 'using', 'write')

_process = BUILTIN
_bound = ContextVar('hfmodem.kestrel.banks.bound', default=None)


def current() -> Bank:
    """The bank in effect: the one :func:`using` binds, else the process bank."""
    bank = _bound.get()
    return _process if bank is None else bank


def install(bank: Bank) -> None:
    """Set the process bank. The modem calls this once, at start-up."""
    global _process
    if not isinstance(bank, Bank):
        raise TypeError('install expects a Bank')
    _process = bank


@contextmanager
def using(bank: Bank):
    """Bind ``bank`` in this context only: two ends of an in-process test, or
    offline decoding under a candidate bank."""
    token = _bound.set(bank)
    try:
        yield bank
    finally:
        _bound.reset(token)


def bound(method):
    """Run ``method`` under the bank its instance was built under, ``self.bank``."""
    @wraps(method)
    def call(self, *args, **kwargs):
        with using(self.bank):
            return method(self, *args, **kwargs)
    return call


def cached(function=None, *, maxsize=None):
    """``functools.lru_cache`` with one cache per bank in effect: the built-in
    bank's is an ordinary cache, and every other bank's lives as long as it does."""
    def decorate(function):
        builtin = lru_cache(maxsize)(function)
        others = weakref.WeakKeyDictionary()

        @wraps(function)
        def call(*args, **kwargs):
            bank = current()
            if bank is BUILTIN:
                return builtin(*args, **kwargs)
            memo = others.get(bank)
            if memo is None:
                memo = others.setdefault(bank, lru_cache(maxsize)(function))
            return memo(*args, **kwargs)

        def cache_clear():
            builtin.cache_clear()
            others.clear()
        call.cache_clear = cache_clear
        return call
    return decorate if function is None else decorate(function)
