# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Offline P4 component/turbo observations with explicit input permutation.

LLRs are log P(bit0)/P(bit1). The figure-derived K4 component uses a uniform
initial state and unconstrained final state; neither packet tail packing nor
termination is inferred. This module has no RF or packet-acceptance integration.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

_STATE = np.arange(8)[:, None]
_INPUT = np.arange(2)[None, :]
_S1, _S2, _S3 = (_STATE >> 2) & 1, (_STATE >> 1) & 1, _STATE & 1
_U = _INPUT ^ _S2 ^ _S3
_NEXT = (_U << 2) | (_S1 << 1) | _S2
_PARITY = _U ^ _S1 ^ _S3
# Each destination has two incoming branches, indexed by its predecessor s3.
_DEST = np.arange(8)[:, None]
_OLD_S3 = np.arange(2)[None, :]
_PREV = (((_DEST >> 1) & 1) << 2) | ((_DEST & 1) << 1) | _OLD_S3
_INCOMING_INPUT = ((_DEST >> 2) & 1) ^ (_DEST & 1) ^ _OLD_S3
_DIRECTIONS = np.arange(2)[:, None, None]
_NEIGHBORS = np.stack((_PREV, _NEXT))
_FLAT_NEIGHBORS = _NEIGHBORS + 8 * _DIRECTIONS


def _llrs(values, name):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real LLRs")
    try:
        result = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite real LLRs") from error
    if result.ndim != 1 or not result.size or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional vector")
    return result


@dataclass(frozen=True)
class ComponentDecode:
    posterior: np.ndarray
    extrinsic: np.ndarray
    parity_extrinsic: np.ndarray | None = None


def component_decode(systematic, parity, apriori=None, *, parity_output=False, end_state=None, initial_state=None) -> ComponentDecode:
    'Exact log-MAP BCJR; zero parity LLR means an erased observation.\n\n    Extrinsic excludes the local systematic observation and local a-priori LLR.\n    All eight start states have equal weight; all end states are allowed.\n    Inputs are not modified. Extremely large finite inputs that overflow the\n    log-domain arithmetic raise ValueError instead of returning invalid results.\n     Explicit initial_state/end_state pins select one of the eight trellis states; None preserves the historical uniform-start/free-end behavior.'
    from . import p4componentnative
    inputs = systematic, parity, apriori
    if (initial_state is None and end_state is None
            and getattr(p4componentnative.backend, 'decode_entry', None) is not None
            and all(isinstance(a, np.ndarray) and a.dtype == np.float64 and a.ndim == 1
                    for a in inputs)
            and systematic.size and systematic.shape == parity.shape == apriori.shape):
        # Native gamma validation rejects nonfinite inputs and overflow; failures
        # still take the Python path for its established validation errors.
        result = p4componentnative.decode(*inputs, parity_output, None, None)
        if result is not None:
            return ComponentDecode(*result)
    sys = _llrs(systematic, "systematic")
    par = _llrs(parity, "parity")
    prior = np.zeros_like(sys) if apriori is None else _llrs(apriori, "apriori")
    if sys.shape != par.shape or sys.shape != prior.shape:
        raise ValueError("systematic, parity and apriori must have equal lengths")
    for name, state in (('initial_state', initial_state), ('end_state', end_state)):
        if state is not None and (isinstance(state, (bool, np.bool_))
                or not isinstance(state, Integral) or not 0 <= state < 8):
            raise ValueError(f"{name} must be None or a state from 0 through 7")
    result = p4componentnative.decode(sys, par, prior, parity_output, initial_state, end_state)
    if result is not None:
        return ComponentDecode(*result)
    return _component_decode(sys, par, prior, parity_output=parity_output,
                             initial_state=initial_state, end_state=end_state)


def _component_decode(sys, par, prior, *, parity_output=False, end_state=None,
                      initial_state=None, native_metrics=True):
    with np.errstate(over="ignore", invalid="ignore"):
        local = sys + prior
        input_log = -np.logaddexp(0., -(1 - 2 * _INPUT) * local[:, None])
        parity_bits = -np.logaddexp(0., -(1 - 2 * _INPUT) * par[:, None])
        parity_log = np.take(parity_bits, _PARITY, axis=1)
        gamma = input_log[:, None, :] + parity_log
    if not np.all(np.isfinite(gamma)):
        raise ValueError("LLR magnitudes overflow component arithmetic")
    n = len(sys)
    # Both recurrences have two branches per state and independent boundaries.
    metrics = np.empty((n + 1, 2, 8))
    metrics[0, 0] = -np.log(8.)
    if initial_state is not None:
        metrics[0, 0] = -np.inf
        metrics[0, 0, int(initial_state)] = 0.0
    metrics[0, 1] = 0.
    # Optional terminal constraint; None retains the historical free endpoint.
    if end_state is not None:
        metrics[0, 1] = -np.inf
        metrics[0, 1, int(end_state)] = 0.0
    edges = np.stack((gamma[:, _PREV, _INCOMING_INPUT], gamma[::-1]), axis=1)
    # Log-domain recursion needs only a common offset, not a probability
    # normalization at every symbol. Amortize it across short blocks;
    # retain per-symbol normalization at extreme LLRs to bound arithmetic.
    interval = 32 if np.max(abs(gamma)) < 1e6 else 1
    from . import p4componentnative
    if not native_metrics or not p4componentnative.advance(edges, metrics, interval):
        _python_metrics(edges, metrics, interval)
    alpha, beta = metrics[:, 0], metrics[::-1, 1]
    # Certainty is valid; an empty fixed-boundary path set is not.
    if not np.isfinite(np.logaddexp.reduce(alpha[-1] + beta[-1])):
        raise ValueError("component boundaries admit no trellis path")
    # Omitting local input evidence here avoids posterior-minus-large-prior
    # cancellation and explicitly defines what may be exchanged by turbo passes.
    branch = alpha[:-1, :, None] + parity_log + beta[1:, _NEXT]
    marginal = np.logaddexp.reduce(branch, axis=1)
    extrinsic = marginal[:, 0] - marginal[:, 1]
    posterior = extrinsic + local
    if np.any(np.isnan(posterior)) or np.any(np.isnan(extrinsic)):
        raise ValueError("LLR magnitudes overflow component arithmetic")
    parity_extrinsic = None
    if parity_output:
        edges = alpha[:-1, :, None] + input_log[:, None, :] + beta[1:, _NEXT]
        parity_extrinsic = (
            np.logaddexp.reduce(edges[:, _PARITY == 0], axis=1)
            - np.logaddexp.reduce(edges[:, _PARITY == 1], axis=1))
    return ComponentDecode(posterior, extrinsic, parity_extrinsic)


def _python_metrics(edges, metrics, interval):
    flat_metrics = metrics.reshape(len(metrics), 16)
    workspace = np.empty((2, 8, 2), dtype=np.float64)
    branch0, branch1 = workspace[:, :, 0], workspace[:, :, 1]
    for t in range(len(edges)):
        flat_metrics[t].take(_FLAT_NEIGHBORS, out=workspace, mode='clip')
        np.add(workspace, edges[t], out=workspace)
        row = metrics[t + 1]
        np.logaddexp(branch0, branch1, out=row)
        if (t + 1) % interval == 0:
            row -= np.logaddexp.reduce(row, axis=1)[:, None]


@dataclass(frozen=True)
class IterationDiagnostic:
    iteration: int
    hard_changes: int
    mean_abs_posterior: float
    max_abs_extrinsic: float


@dataclass(frozen=True)
class TurboDecode:
    posterior: np.ndarray
    bits: np.ndarray
    diagnostics: tuple[IterationDiagnostic, ...]


def turbo_decode(systematic, c1, c2, permutation, iterations=8) -> TurboDecode:
    """Iterative rate1/3 decode under a caller-supplied C2 input ordering.

    C2 input[j] = systematic[permutation[j]]. C2 parity stays in its own time
    order. Exchange only constituent extrinsic information; never feed a full
    posterior back as a prior. No clipping, tail removal, early stopping or
    automatic packet acceptance. Posterior0 is a tie, represented as hard bit0.
    Convergence and confidence diagnostics do not establish a valid packet.
    """
    result = None

    def consume(value):
        nonlocal result
        result = value
        return True

    drive(turbo_iterations(systematic, c1, c2, permutation, iterations),
          lambda: True, consume)
    return result


def turbo_iterations(systematic, c1, c2, permutation, iterations=8):
    """Yield complete iterations, retaining extrinsic state between calls.

    Packet readers can pause before the next iteration at an answer deadline.
    The arithmetic and boundary conditions are identical to ``turbo_decode``.
    """
    return TurboStream(systematic, c1, c2, permutation, iterations)


def _turbo_inputs(systematic, c1, c2, permutation, iterations):
    sys = _llrs(systematic, "systematic")
    p1, p2 = _llrs(c1, "c1"), _llrs(c2, "c2")
    if sys.shape != p1.shape or sys.shape != p2.shape:
        raise ValueError("systematic and both parity fields must have equal lengths")
    raw_order = np.asarray(permutation)
    if (raw_order.ndim != 1 or raw_order.shape != sys.shape
            or raw_order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(raw_order), np.arange(len(sys)))):
        raise ValueError("permutation must contain each input index exactly once")
    order = raw_order.astype(np.intp)
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    return sys, p1, p2, order


def _turbo_iterations(systematic, c1, c2, permutation, iterations=8, *,
                      prior=None, diagnostics=(), previous_bits=None):
    sys, p1, p2, order = _turbo_inputs(systematic, c1, c2, permutation, iterations)
    prior = np.zeros_like(sys) if prior is None else prior.copy()
    posterior = sys.copy()
    previous_bits = sys < 0 if previous_bits is None else previous_bits
    diagnostics = list(diagnostics)
    for iteration in range(len(diagnostics) + 1, int(iterations) + 1):
        first = component_decode(sys, p1, prior)
        second = component_decode(sys[order], p2, first.extrinsic[order])
        prior[order] = second.extrinsic
        posterior[order] = second.posterior
        bits = posterior < 0
        diagnostics.append(IterationDiagnostic(
            iteration, int(np.count_nonzero(bits != previous_bits)),
            float(np.mean(np.abs(posterior))), float(np.max(np.abs(prior))),
        ))
        previous_bits = bits
        yield TurboDecode(posterior.copy(), previous_bits.astype(np.uint8), tuple(diagnostics))


class TurboStream:
    def __init__(self, systematic, c1, c2, permutation, iterations=8):
        self.args = systematic, c1, c2, permutation, iterations
        self.reference = None
        self.completed = 0
        self.diagnostics = []
        self.fields = None
        self.prior = None

    def __iter__(self):
        return self

    def __next__(self):
        if self.reference is None:
            self.reference = _turbo_iterations(*self.args, prior=self.prior,
                diagnostics=self.diagnostics, previous_bits=getattr(self, 'previous', None))
        return next(self.reference)

    def _prepare(self):
        if self.fields is None:
            sys, p1, p2, self.order = _turbo_inputs(*self.args)
            self.fields = sys, p1, p2
            self.prior = np.zeros_like(sys)
            self.previous = sys < 0

    def _run(self, backend, admit, consume, *, trace=None):
        self._prepare()
        first = True

        def boundary(posterior, prior):
            nonlocal first
            if posterior is None:
                if first:
                    first = False
                    return True
                return admit()
            bits = posterior < 0
            self.completed += 1
            self.diagnostics.append(IterationDiagnostic(
                self.completed, int(np.count_nonzero(bits != self.previous)),
                float(np.mean(np.abs(posterior))), float(np.max(np.abs(prior)))))
            self.previous = bits
            self.prior[:] = prior
            return consume(TurboDecode(posterior.copy(), bits.astype(np.uint8),
                                       tuple(self.diagnostics)))

        if hasattr(self, '_batch'):
            session, index = self._batch
            return session.turbo(index, int(self.args[-1])-self.completed, boundary, trace)
        return backend.turbo(self.fields, self.order, self.prior,
                             int(self.args[-1])-self.completed, boundary, trace=trace)


def drive(decoder, admit, consume):
    """Run a stream with caller admission and acceptance at every iteration."""
    from . import p4componentnative
    backend = p4componentnative.backend
    if (isinstance(decoder, TurboStream) and decoder.reference is None
            and getattr(backend, 'turbo_entry', None) is not None):
        if (decoder.fields is not None and decoder.completed >= decoder.args[-1]) or not admit():
            return
        try:
            if decoder._run(backend, admit, consume):
                return
        except p4componentnative.TurboFailure as error:
            p4componentnative._LOG.warning('%s; using Python turbo loop', error)
            backend.turbo_entry = None
        result = next(decoder, None)
        if result is None or not consume(result):
            return
    while admit():
        result = next(decoder, None)
        if result is None or not consume(result):
            break


_STREAM_THREADS = 4


def scoped_streams(streams, function, *, threads=None, admit=lambda index: True):
    """Consume independent native streams in caller order within one scope."""
    from . import p4componentnative
    backend = p4componentnative.backend
    threads = _STREAM_THREADS if threads is None else threads
    if (threads != 1 and len(streams) > 1 and getattr(backend, 'scope_entry', None) is not None
            and all(isinstance(stream, TurboStream) and stream.reference is None
                    and stream.completed < stream.args[-1] for stream in streams)):
        executed, result = backend.scoped(streams, function, threads=threads, admit=admit)
        if executed:
            return result
    return function()
