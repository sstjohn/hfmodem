# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit completion values shared by synchronous and sample-driven owners.

There is no executor, suspended frame or scheduler here. A synchronous operation
returns its ordinary value. Only an explicitly pending I/O operation retains
callbacks, which its owner invokes on completion.
"""
from contextvars import copy_context


class Completion:
    def __init__(self):
        self.done = False
        self.value = None
        self.error = None
        self._callbacks = []
        self._children = []

    def __bool__(self):
        raise TypeError('an I/O completion must be explicitly continued')

    def check(self, _seen=None):
        """Surface failures even when a native void method discards its return."""
        if _seen is None:
            _seen = set()
        if id(self) in _seen:
            return
        _seen.add(id(self))
        if self.error is not None:
            raise self.error
        for child in self._children:
            child.check(_seen)

    def result(self):
        if not self.done:
            raise RuntimeError('I/O is still pending')
        if self.error is not None:
            raise self.error
        return self.value

    def resolve(self, value=None, *, error=None):
        if self.done:
            raise ValueError('completion already consumed')
        self.done, self.value, self.error = True, value, error
        callbacks, self._callbacks = self._callbacks, []
        for callback in callbacks:
            callback()


def then(value, callback, failed=None):
    if not isinstance(value, Completion):
        return callback(value)
    if value.done:
        if value.error is not None:
            if failed is None:
                raise value.error
            return failed(value.error)
        return callback(value.value)
    result = Completion()
    value._children.append(result)

    def resume():
        try:
            answer = then(value, callback, failed)
            if isinstance(answer, Completion):
                # The new I/O owner must also see failures in callbacks on the
                # original chain after this bridge resolves it.
                answer._children.append(result)
                then(answer, result.resolve, lambda error: result.resolve(error=error))
            else:
                result.resolve(answer)
        except BaseException as error:
            result.resolve(error=error)

    # Retain operation-local context when a different owner completes the I/O.
    context = copy_context()
    value._callbacks.append(lambda: context.run(resume))
    return result
