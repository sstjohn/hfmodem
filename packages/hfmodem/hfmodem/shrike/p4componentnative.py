# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Optional exact log-MAP component in the existing P4 native library."""
import ctypes as ct
import logging
from pathlib import Path

import numpy as np

_LOG = logging.getLogger(__name__)
_ITERATION = ct.CFUNCTYPE(ct.c_int, ct.c_uint32, ct.c_void_p, ct.c_void_p)


_SCOPE = ct.CFUNCTYPE(ct.c_int, ct.c_void_p)
_ALLOW = ct.CFUNCTYPE(ct.c_int, ct.c_size_t)


class _TurboRequest(ct.Structure):
    _fields_ = [('n', ct.c_size_t)]
    _fields_ += [(name, ct.c_void_p) for name in ('systematic', 'c1', 'c2', 'order', 'prior')]
    _fields_ += [('iterations', ct.c_size_t)]


class _ScopedStreams:
    def __init__(self, backend, pointer, streams, admit):
        self.backend, self.pointer, self.streams = backend, pointer, streams
        self.active = set(range(len(streams)))
        self.error = []
        self.in_next = False

        def allow(index):
            if self.error:
                return False
            try:
                return index in self.active and admit(index)
            except BaseException as error:
                self.error.append(error)
                return False

        self.allow = _ALLOW(allow)
        self.outputs = [np.empty((6, len(stream.prior))) for stream in streams]

    def turbo(self, index, iterations, callback, trace):
        if self.in_next:
            raise ValueError('recursive P4 scoped iteration')
        stream = self.streams[index]
        output = self.outputs[index]
        for _ in range(iterations):
            if not callback(None, None):
                break
            seconds = ct.c_double()
            self.in_next = True
            try:
                code = self.backend.next_entry(self.pointer, index, output.ctypes.data,
                                               output.size, ct.byref(seconds), self.allow)
            finally:
                self.in_next = False
            if self.error:
                raise self.error[0]
            if code:
                raise TurboFailure(f'P4 scoped stream request failed ({code})')
            stream.last_seconds = seconds.value
            if trace is not None:
                if not trace(2, output[2], output[3]) or not trace(3, output[4], output[5]):
                    break
            if not callback(output[0], output[1]):
                break
        self.active.discard(index)
        return True


class TurboFailure(RuntimeError):
    pass


class NativeBackend:
    def __init__(self, library):
        self.library = library
        self.entry = library.p4component_metrics_v1
        self.entry.argtypes = [ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                               ct.c_void_p, ct.c_size_t, ct.c_size_t]
        self.entry.restype = ct.c_int
        if self.entry(0, 0, None, 0, None, 0, 0) != 1:
            raise ValueError('P4 component ABI mismatch')
        self.decode_entry = getattr(library, 'p4component_decode_v1', None)
        if self.decode_entry is not None:
            self.decode_entry.argtypes = [ct.c_uint32, ct.c_size_t,
                ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int32, ct.c_int32,
                ct.c_uint32, ct.c_void_p, ct.c_size_t]
            self.decode_entry.restype = ct.c_int
            if self.decode_entry(0, 0, None, None, None, -1, -1, 0, None, 0) != 1:
                raise ValueError('P4 component decode ABI mismatch')
        self.turbo_entry = getattr(library, 'p4turbo_decode_v1', None)
        if self.turbo_entry is not None:
            self.turbo_entry.argtypes = [ct.c_uint32, ct.c_size_t,
                ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                ct.c_size_t, ct.c_uint32, _ITERATION]
            self.turbo_entry.restype = ct.c_int
            if self.turbo_entry(0, 0, None, None, None, None, None, 0, 0, _ITERATION()) != 1:
                raise ValueError('P4 turbo ABI mismatch')

        self.scope_entry = getattr(library, 'p4turbo_scope_v1', None)
        self.next_entry = getattr(library, 'p4turbo_next_v1', None)
        if self.scope_entry is not None and self.next_entry is not None and self.turbo_entry is not None:
            self.scope_entry.argtypes = [ct.c_uint32, ct.POINTER(_TurboRequest),
                                        ct.c_size_t, ct.c_size_t, _SCOPE]
            self.scope_entry.restype = ct.c_int
            self.next_entry.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p,
                                       ct.c_size_t, ct.POINTER(ct.c_double), _ALLOW]
            self.next_entry.restype = ct.c_int
            if self.scope_entry(0, None, 0, 0, _SCOPE()) != 1:
                raise ValueError('P4 scoped turbo ABI mismatch')
        else:
            self.scope_entry = None

    def __call__(self, edges, metrics, interval):
        n = len(edges)
        if (edges.shape != (n, 2, 8, 2) or metrics.shape != (n + 1, 2, 8)
                or interval not in (1, 32)
                or any(a.dtype != np.float64 or not a.flags.c_contiguous
                       or not a.flags.aligned for a in (edges, metrics))
                or not metrics.flags.writeable or np.shares_memory(edges, metrics)):
            raise ValueError('invalid P4 component buffers')
        code = self.entry(1, n, edges.ctypes.data, edges.size,
                           metrics.ctypes.data, metrics.size, interval)
        if code:
            raise RuntimeError(f'P4 component native request failed ({code})')

    def decode(self, systematic, parity, prior, parity_output, initial_state, end_state):
        if self.decode_entry is None:
            return None
        inputs = tuple(np.ascontiguousarray(a, dtype=np.float64) for a in (systematic, parity, prior))
        n = len(inputs[0])
        if n == 0 or any(a.shape != (n,) for a in inputs):
            raise ValueError('invalid P4 component inputs')
        output = np.empty((3 if parity_output else 2, n))
        code = self.decode_entry(1, n, *(a.ctypes.data for a in inputs),
            -1 if initial_state is None else initial_state,
            -1 if end_state is None else end_state, bool(parity_output),
            output.ctypes.data, output.size)
        if code == -4:
            return None
        if code:
            raise RuntimeError(f'P4 component decode request failed ({code})')
        return output[0], output[1], output[2] if parity_output else None

    def self_test(self):
        from .p4decode import _python_metrics
        edges = np.random.default_rng(1216).normal(size=(37, 2, 8, 2))
        expected = np.empty((38, 2, 8))
        expected[0] = -np.log(8.)
        actual = expected.copy()
        _python_metrics(edges, expected, 32)
        self(edges, actual, 32)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        if self.decode_entry is not None:
            from .p4decode import _component_decode
            fields = np.random.default_rng(1217).normal(size=(3, 37))
            for parity_output in (False, True):
                for initial, end in ((None, None), (0, 0), (3, 6)):
                    expected = _component_decode(*fields, parity_output=parity_output,
                        initial_state=initial, end_state=end, native_metrics=False)
                    actual = self.decode(*fields, parity_output, initial, end)
                    if actual is None:
                        raise ValueError('P4 component decode self-test failed')
                    for result, reference in zip(actual, (expected.posterior, expected.extrinsic,
                                                         expected.parity_extrinsic)):
                        if reference is not None:
                            np.testing.assert_allclose(result, reference, atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(actual[0] < 0, expected.posterior < 0)
        if self.turbo_entry is not None:
            from .p4decode import TurboStream, _component_decode
            fields = np.random.default_rng(1217).normal(size=(3, 37))
            order = np.random.default_rng(1218).permutation(37)
            expected = []
            prior = np.zeros(37)
            for _ in range(3):
                first = _component_decode(fields[0], fields[1], prior, native_metrics=False)
                second = _component_decode(fields[0][order], fields[2], first.extrinsic[order],
                                           native_metrics=False)
                prior[order] = second.extrinsic
                posterior = np.empty(37)
                posterior[order] = second.posterior
                expected.append(posterior)
            actual = []
            stream = TurboStream(*fields, order, iterations=3)
            stream._run(self, lambda: True, lambda result: actual.append(result) is None)
            if len(actual) != len(expected):
                raise ValueError('P4 turbo self-test iteration count')
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a.posterior, b, atol=1e-12, rtol=1e-12)
                np.testing.assert_array_equal(a.bits, b < 0)

        if self.scope_entry is not None:
            from .p4decode import TurboStream
            streams = [TurboStream(*fields, order, iterations=2) for _ in range(2)]
            outputs = [[], []]

            def run():
                for stream, output in zip(streams, outputs):
                    stream._run(self, lambda: True, lambda result: output.append(result) is None)

            executed, _ = self.scoped(streams, run, threads=2)
            if not executed or any(len(output) != 2 for output in outputs):
                raise ValueError('P4 scoped turbo self-test iteration count')
            for output in outputs:
                for result, expected in zip(output, actual):
                    np.testing.assert_allclose(result.posterior, expected.posterior, rtol=1e-12, atol=1e-12)
                    np.testing.assert_array_equal(result.bits, expected.bits)

    def scoped(self, streams, function, *, threads=None, admit=lambda index: True):
        entry = self.scope_entry
        if entry is None:
            return False, None
        threads = min(len(streams), 4) if threads is None else threads
        if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= 16:
            raise ValueError('P4 stream threads must be an integer in 1..16')
        requests = []
        for stream in streams:
            stream._prepare()
            stream.fields = tuple(np.require(a, dtype=np.float64, requirements=['C', 'A'])
                                  for a in stream.fields)
            stream.order = np.require(stream.order, dtype=np.uintp, requirements=['C', 'A'])
            requests.append(_TurboRequest(len(stream.prior),
                *(a.ctypes.data for a in stream.fields), stream.order.ctypes.data,
                stream.prior.ctypes.data, int(stream.args[-1]) - stream.completed))
        result, error = [], []

        def run(pointer):
            session = _ScopedStreams(self, pointer, streams, admit)
            try:
                for index, stream in enumerate(streams):
                    stream._batch = session, index
                result.append(function())
            except BaseException as caught:
                error.append(caught)
            finally:
                session.pointer = None
                for stream in streams:
                    del stream._batch
            return 0

        code = entry(1, (_TurboRequest * len(requests))(*requests),
                                len(requests), threads, _SCOPE(run))
        if error:
            raise error[0]
        if code:
            _LOG.warning('P4 scoped turbo request failed (%s); using individual streams', code)
            self.scope_entry = None
        return bool(result), result[0] if result else None

    def turbo(self, fields, order, prior, iterations, callback, *, trace=None):
        entry = self.turbo_entry
        if entry is None:
            return False
        inputs = tuple(np.require(a, dtype=np.float64, requirements=['C', 'A']) for a in fields)
        raw_order = np.asarray(order)
        if (raw_order.ndim != 1 or raw_order.dtype.kind not in 'iu'
                or not raw_order.size or len(inputs) != 3
                or any(a.shape != raw_order.shape for a in inputs)
                or np.shape(prior) != raw_order.shape):
            raise ValueError('invalid P4 turbo buffers')
        order = np.require(order, dtype=np.uintp, requirements=['C', 'A'])
        exchanged = np.require(prior, dtype=np.float64, requirements=['C', 'A']).copy()
        error = []

        def boundary(phase, posterior, prior):
            try:
                if not phase:
                    return callback(None, None)
                arrays = [np.ctypeslib.as_array(ct.cast(p, ct.POINTER(ct.c_double)),
                                               shape=(len(order),)) for p in (posterior, prior)]
                return trace(phase, *arrays) if phase > 1 else callback(*arrays)
            except BaseException as caught:
                error.append(caught)
                return False

        code = entry(1, len(order), *(a.ctypes.data for a in inputs),
            order.ctypes.data, exchanged.ctypes.data, iterations, trace is not None,
            _ITERATION(boundary))
        if error:
            raise error[0]
        if code:
            raise TurboFailure(f'P4 turbo request failed ({code})')
        return True


def _load(path=None):
    from .p4longnative import _library_path
    path = _library_path() if path is None else Path(path)
    if not path.is_file():
        _LOG.info('P4 component native library absent; using Python')
        return None
    try:
        candidate = NativeBackend(ct.CDLL(str(path)))
        candidate.self_test()
        return candidate
    except (OSError, AttributeError, ValueError, RuntimeError, AssertionError) as error:
        _LOG.warning('P4 component backend unavailable: %s; using Python', error)
        return None


def advance(edges, metrics, interval):
    global backend
    if backend is None:
        return False
    try:
        backend(edges, metrics, interval)
        return True
    except (ValueError, RuntimeError) as error:
        _LOG.warning('P4 component backend failed: %s; using Python', error)
        backend = None
        return False


def decode(systematic, parity, prior, parity_output, initial_state, end_state):
    global backend
    entry = getattr(backend, 'decode', None)
    if entry is None:
        return None
    try:
        return entry(systematic, parity, prior, parity_output, initial_state, end_state)
    except (ValueError, RuntimeError) as error:
        _LOG.warning('P4 component decode failed: %s; using Python', error)
        backend = None
        return None


backend = _load()
