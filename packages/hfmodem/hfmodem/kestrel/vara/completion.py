# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Explicit completion values shared by synchronous and sample-driven owners.

There is no executor, suspended frame or scheduler here. A synchronous operation
returns its ordinary value. Only an explicitly pending I/O operation retains
callbacks, which its owner invokes on completion.
"""
from contextvars import copy_context
from dataclasses import dataclass


class Completion:
    def __init__(self):
        self.done = False
        self.value = None
        self.error = None
        self._callbacks = []

    def __bool__(self):
        raise TypeError('an I/O completion must be explicitly continued')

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

    def resume():
        try:
            answer = then(value, callback, failed)
            if isinstance(answer, Completion):
                then(answer, result.resolve, lambda error: result.resolve(error=error))
            else:
                result.resolve(answer)
        except BaseException as error:
            result.resolve(error=error)

    # Station entry points bind their bank only for the initiating call.
    # Resume under that context even when another station completes the I/O.
    context = copy_context()
    value._callbacks.append(lambda: context.run(resume))
    return result


@dataclass(frozen=True)
class Flow:
    kind: str
    value: object = None


NEXT = Flow('next')
BREAK = Flow('break')
CONTINUE = Flow('continue')


def returned(value=None):
    return then(value, lambda value: Flow('return', value))


def for_loop(items, body, otherwise):
    iterator = iter(items)

    def advance():
        for item in iterator:
            answer = body(item)
            if isinstance(answer, Completion):
                return then(answer, resume)
            if answer.kind == 'break':
                return NEXT
            if answer.kind == 'return':
                return answer
        return otherwise()

    def resume(flow):
        if flow.kind == 'break':
            return NEXT
        if flow.kind == 'return':
            return flow
        return advance()

    return advance()


def while_loop(test, body, otherwise):
    def advance():
        while True:
            condition = test()
            if isinstance(condition, Completion):
                return then(condition, tested)
            if not condition:
                return otherwise()
            answer = body()
            if isinstance(answer, Completion):
                return then(answer, resume)
            if answer.kind == 'break':
                return NEXT
            if answer.kind == 'return':
                return answer

    def tested(condition):
        return then(body(), resume) if condition else otherwise()

    def resume(flow):
        if flow.kind == 'break':
            return NEXT
        if flow.kind == 'return':
            return flow
        return advance()

    return advance()


def protected(body, handlers, otherwise, finalizer):
    def handle(error):
        for predicate, callback in handlers:
            if predicate(error):
                return callback(error)
        raise error

    def cleanup(value):
        return then(finalizer(), lambda flow: value if flow.kind == 'next' else flow)

    def cleanup_error(error):
        def done(flow):
            if flow.kind != 'next':
                return flow
            raise error
        return then(finalizer(), done)

    try:
        try:
            value = body()
        except BaseException as error:
            value = handle(error)
        else:
            value = then(value, lambda flow: otherwise() if flow.kind == 'next' else flow,
                         handle)
    except BaseException as error:
        return cleanup_error(error)
    return then(value, cleanup, cleanup_error)


def with_context(context, body):
    context.__enter__()

    def finish(value):
        context.__exit__(None, None, None)
        return value

    def failed(error):
        if context.__exit__(type(error), error, error.__traceback__):
            return NEXT
        raise error

    try:
        value = body()
    except BaseException as error:
        return failed(error)
    return then(value, finish, failed)


def any_value(items, predicate):
    iterator = iter(items)

    def advance():
        for item in iterator:
            value = predicate(item)
            if isinstance(value, Completion):
                return then(value, lambda answer: True if answer else advance())
            if value:
                return True
        return False

    return advance()
