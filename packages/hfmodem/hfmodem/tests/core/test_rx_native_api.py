# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)

from dataclasses import asdict, FrozenInstanceError
import gc
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from hfmodem.core import rx_native as rx
from hfmodem.tests.native import receive_dsp


@pytest.fixture
def native():
    return receive_dsp()


@pytest.mark.parametrize('value', [None, 'auto', 'python-reference'])
@pytest.mark.parametrize('allow', [False, True])
def test_reference_selection(monkeypatch, value, allow):
    monkeypatch.delenv('HFMODEM_RX_BACKEND', raising=False)
    monkeypatch.setenv('HFMODEM_NATIVE', '1')
    assert rx.resolve_backend(value, allow_unadmitted=allow) == 'python-reference'


def test_native_selection(monkeypatch):
    monkeypatch.setenv('HFMODEM_RX_BACKEND', 'native-p1-v1')
    with pytest.warns(RuntimeWarning, match='not admitted for live reception'):
        assert rx.resolve_backend() == 'python-reference'
    assert rx.resolve_backend(allow_unadmitted=True) == 'native-p1-v1'
    assert rx.resolve_backend('python-reference', allow_unadmitted=True) == 'python-reference'


@pytest.mark.parametrize('value', ['', 'native', 'AUTO', ' native-p1-v1', 'p1-f32-scalar-h64-v1'])
def test_unknown_selection(monkeypatch, value):
    monkeypatch.setenv('HFMODEM_RX_BACKEND', value)
    for allow in (False, True):
        with pytest.raises(ValueError, match='unknown receive backend'):
            rx.resolve_backend(allow_unadmitted=allow)


@pytest.mark.parametrize('value', ['auto', 'python-reference', 'native-p1-v1'])
def test_reference_makes_zero_new_kernel_calls(monkeypatch, native, value):
    calls = Mock(side_effect=AssertionError('new native entry called'))
    monkeypatch.setattr(native, 'RxOwnedBuffer', calls)
    monkeypatch.setattr(native, 'rx_arithmetic_identity', calls)
    monkeypatch.setenv('HFMODEM_RX_BACKEND', value)
    if value == 'native-p1-v1':
        with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match='experimental'):
            rx.owned_buffer(np.zeros(3, np.float32), 3)
    else:
        with pytest.raises(RuntimeError, match='experimental'):
            rx.owned_buffer(np.zeros(3, np.float32), 3)
    assert calls.call_count == 0


def test_reference_does_not_load_extension(monkeypatch):
    load = Mock(side_effect=AssertionError('extension imported'))
    monkeypatch.setattr(rx, 'import_module', load)
    with pytest.raises(RuntimeError):
        rx.owned_buffer(None, 0, backend='python-reference')
    load.assert_not_called()


def test_reference_receive_uses_zero_new_kernels(monkeypatch, native):
    from hfmodem.core import p1_native

    calls = Mock(side_effect=AssertionError('new native entry called'))
    monkeypatch.setattr(native, 'RxOwnedBuffer', calls)
    monkeypatch.setattr(native, 'rx_arithmetic_identity', calls)
    monkeypatch.setenv('HFMODEM_RX_BACKEND', 'python-reference')
    assert rx.resolve_backend() == 'python-reference'
    x = np.arange(32, dtype=np.float64) / 32
    tables = [np.ones(8, np.complex128), np.full(8, 1j, np.complex128)]
    expected = p1_native.magnitudes_numpy(x, 8, tables)
    assert p1_native.magnitudes(x, 8, tables).tobytes() == expected.tobytes()
    assert calls.call_count == 0


@pytest.mark.parametrize('arithmetic_id', tuple(rx.ARITHMETIC_IDENTITIES))
def test_identity(native, arithmetic_id):
    record = rx.ARITHMETIC_IDENTITIES[arithmetic_id]
    assert native.rx_arithmetic_identity(arithmetic_id) == asdict(record)
    assert record.sample_type == 'f32'
    assert record.hann_type == 'f64'
    assert record.statistics_type == 'f64'
    assert record.fma_policy == 'separate multiply/add; no contraction'
    assert 'sequential' in record.reduction_order
    assert 'rational absolute phase' in record.oscillator
    assert '4096' in record.rebase
    assert record.sqrt == 'Rust f32::sqrt / f64::sqrt; no reciprocal estimate'
    assert 'FTZ/DAZ disabled' in record.denormal_mode
    assert record.admitted is False
    assert 'not implemented' in record.implementation
    with pytest.raises(FrozenInstanceError):
        record.admitted = True
    with pytest.raises(TypeError):
        rx.ARITHMETIC_IDENTITIES[arithmetic_id] = record


@pytest.mark.parametrize('arithmetic_id', (*rx.RESERVED_ARITHMETIC_IDS, 'unknown'))
def test_reserved_identity(native, arithmetic_id):
    x = np.arange(4, dtype=np.float32)
    before = x.tobytes()
    with pytest.raises(ValueError, match='reserved'):
        native.rx_arithmetic_identity(arithmetic_id)
    with pytest.raises(ValueError, match='reserved'):
        native.RxOwnedBuffer(x, 4, 0, arithmetic_id)
    with pytest.raises(ValueError, match='reserved'):
        experimental(x, arithmetic_id=arithmetic_id)
    assert x.tobytes() == before


def experimental(x, length=None, **kwargs):
    return rx.owned_buffer(x, x.size if length is None else length,
                           backend='native-p1-v1', allow_unadmitted=True, **kwargs)


@pytest.mark.parametrize('readonly', [False, True])
@pytest.mark.parametrize('arithmetic_id', tuple(rx.ARITHMETIC_IDENTITIES))
def test_owned_round_trip(native, readonly, arithmetic_id):
    x = np.array([0, -0., 1, -2, np.nextafter(np.float32(0), np.float32(1))], np.float32)
    expected = x.tobytes()
    x.flags.writeable = not readonly
    owned = experimental(x, start=-100, arithmetic_id=arithmetic_id)
    assert len(owned) == x.size
    assert owned.start == -100
    assert owned.arithmetic_id == arithmetic_id
    assert owned.identity() == asdict(rx.ARITHMETIC_IDENTITIES[arithmetic_id])
    assert owned.read(0, len(owned)) == expected
    assert owned.read(1, 2) == expected[4:12]
    assert owned.read(len(owned), 0) == b''
    x.flags.writeable = True
    x[:] = 99
    x.resize(100, refcheck=True)
    del x
    gc.collect()
    assert owned.read(0, len(owned)) == expected
    with pytest.raises(AttributeError):
        owned.start = 1


def test_empty_and_buffer_protocol(native):
    assert experimental(np.empty(0, np.float32)).read(0, 0) == b''
    x = np.arange(4, dtype=np.float32)
    owned = rx.owned_buffer(memoryview(x), 4, backend='native-p1-v1', allow_unadmitted=True)
    assert owned.read(0, 4) == x.tobytes()


def rejected_case(kind):
    x = np.arange(8, dtype=np.float32)
    length, start = 8, 0
    if kind == 'dtype':
        x = x.astype(np.float64)
    elif kind == 'format':
        x = x.view(np.int32)
    elif kind == 'endianness':
        x = x.astype('>f4' if sys.byteorder == 'little' else '<f4')
    elif kind == 'alignment':
        x = np.ndarray((8,), np.float32, buffer=bytearray(33), offset=1)
    elif kind == 'rank':
        x = x.reshape(2, 4)
    elif kind == 'scalar':
        x, length = np.array(1, np.float32), 1
    elif kind == 'stride':
        x, length = x[::2], 4
    elif kind == 'negative_stride':
        x = x[::-1]
    elif kind == 'length':
        length = 7
    elif kind == 'negative_length':
        length = -1
    elif kind == 'byte_overflow':
        length = 2**(8 * np.dtype(np.uintp).itemsize) - 1
    elif kind == 'integer_overflow':
        length = 2**100
    elif kind == 'limit':
        length = 64 * 1024 * 1024 // 4 + 1
    elif kind == 'support_overflow':
        start = 2**63 - 1
    elif kind == 'start_overflow':
        start = -(2**63) - 1
    elif kind in ('nan', 'inf'):
        x[3] = float(kind)
    return x, length, start


@pytest.mark.parametrize('kind', [
    'dtype', 'format', 'endianness', 'alignment', 'rank', 'scalar', 'stride',
    'negative_stride', 'length', 'negative_length', 'byte_overflow', 'integer_overflow',
    'limit', 'support_overflow', 'start_overflow', 'nan', 'inf',
])
def test_rejected_input_is_not_mutated(native, kind):
    x, length, start = rejected_case(kind)
    before = x.tobytes()
    for construct in (lambda: native.RxOwnedBuffer(x, length, start, rx.DEFAULT_ARITHMETIC_ID),
                      lambda: experimental(x, length, start=start)):
        with pytest.raises((ValueError, OverflowError)):
            construct()
        assert x.tobytes() == before


def test_nonbuffer_rejected(native):
    x = [1., 2.]
    with pytest.raises(ValueError):
        native.RxOwnedBuffer(x, 2, 0, rx.DEFAULT_ARITHMETIC_ID)
    assert x == [1., 2.]


@pytest.mark.parametrize('offset,length', [
    (0, 5), (4, 1), (5, 0), (-1, 1), (0, -1), (2**100, 0),
    (2**(8 * np.dtype(np.uintp).itemsize) - 1, 1),
])
def test_invalid_reads_raise(native, offset, length):
    owned = experimental(np.arange(4, dtype=np.float32))
    before = owned.read(0, 4)
    with pytest.raises((ValueError, OverflowError)):
        owned.read(offset, length)
    assert owned.read(0, 4) == before


def test_native_faults_are_not_replayed(monkeypatch, native):
    construct = Mock(side_effect=ValueError('invalid native read'))
    monkeypatch.setattr(native, 'RxOwnedBuffer', construct)
    with pytest.raises(ValueError, match='invalid native read'):
        experimental(np.zeros(4, np.float32))
    assert construct.call_count == 1


def test_missing_extension_faults(monkeypatch):
    load = Mock(side_effect=ImportError('extension unavailable'))
    monkeypatch.setattr(rx, 'import_module', load)
    with pytest.raises(ImportError, match='extension unavailable'):
        experimental(np.zeros(4, np.float32))
    assert load.call_count == 1


def test_identity_mismatch_faults_before_copy(monkeypatch, native):
    monkeypatch.setattr(native, 'rx_arithmetic_identity', lambda _: {})
    construct = Mock()
    monkeypatch.setattr(native, 'RxOwnedBuffer', construct)
    with pytest.raises(RuntimeError, match='identity mismatch'):
        experimental(np.zeros(4, np.float32))
    construct.assert_not_called()
