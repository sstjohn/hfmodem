# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Scripted native boundary; never loads a DLL or opens a device."""
from types import SimpleNamespace
import ctypes

import pytest


def api():
    from hfmodem.core import wasapi
    return wasapi


class Function:
    def __init__(self, body):
        self.body = body
    def __call__(self, *args):
        return self.body(*args)


def test_bridge_uses_loaded_function_address_not_a_library_filename():
    calls = []
    def mapped(index, out):
        calls.append(('map', index))
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 123
        return 0
    lib = SimpleNamespace(PaWasapi_GetIMMDevice=Function(mapped))
    sd = SimpleNamespace(_lib=object(), _libname='must-not-be-loaded.dll')
    sd._ffi = SimpleNamespace(addressof=lambda obj, name: calls.append((obj, name)) or 456,
                             cast=lambda kind, address: address)
    native = SimpleNamespace(module_from_address=lambda addr: calls.append(('module', addr)) or lib,
        initialize=lambda: calls.append('init'), close=lambda: calls.append('close'),
        properties=lambda ptr: calls.append(('properties', ptr.value)) or {'endpoint_id': 'fixture'})
    with api().Bridge(sd, native=native) as bridge:
        assert bridge.properties(17) == {'endpoint_id': 'fixture'}
    assert calls == [(sd._lib, 'Pa_GetDeviceInfo'), ('module', 456), 'init',
                     ('map', 17), ('properties', 123), 'close']
    assert lib.PaWasapi_GetIMMDevice.restype is ctypes.c_int


@pytest.mark.parametrize('status,pointer', [(-9996, 123), (0, None)])
def test_bad_or_null_mapping_fails_and_balances_com(status, pointer):
    closed = []
    def mapped(index, out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = pointer
        return status
    lib = SimpleNamespace(PaWasapi_GetIMMDevice=Function(mapped))
    sd = SimpleNamespace(_lib=object(), _ffi=SimpleNamespace(addressof=lambda *a: 456, cast=lambda *a: 456))
    native = SimpleNamespace(module_from_address=lambda addr: lib, initialize=lambda: None,
        close=lambda: closed.append(True), properties=lambda p: pytest.fail('read invalid device'))
    with pytest.raises(OSError, match='IMMDevice.*17'):
        with api().Bridge(sd, native=native) as bridge:
            bridge.properties(17)
    assert closed == [True]


def test_absent_extension_never_initializes_com():
    sd = SimpleNamespace(_lib=object(), _ffi=SimpleNamespace(addressof=lambda *a: 456, cast=lambda *a: 456))
    native = SimpleNamespace(module_from_address=lambda addr: object(),
                             initialize=lambda: pytest.fail('COM after missing extension'))
    with pytest.raises(AttributeError, match='PaWasapi_GetIMMDevice'):
        api().Bridge(sd, native=native)


@pytest.mark.parametrize('property_status,variant_type', [(0, 31), (0, 0), (-2147467259, 0)])
def test_property_reads_preserve_opaque_strings_and_clear_variants(property_status, variant_type, monkeypatch):
    w = api()
    cleared = []
    text = ctypes.create_unicode_buffer('Opaque/Case Sensitive')
    native = object.__new__(w.Native)
    native.ole = SimpleNamespace(PropVariantClear=lambda p: cleared.append(True))
    def get_value(store, key, out):
        key = ctypes.cast(key, ctypes.POINTER(w.PropertyKey)).contents
        assert key.pid == 12
        value = ctypes.cast(out, ctypes.POINTER(w.PropVariant)).contents
        value.vt = variant_type
        value.value.pointer = ctypes.addressof(text)
        return property_status
    monkeypatch.setattr(w, '_method', lambda *a: get_value)
    assert native._property(123, '1da5d803-d492-4edd-8c23-e0c0ffee7f0e', 12) == (
        'Opaque/Case Sensitive' if property_status == 0 and variant_type == 31 else '')
    assert cleared == [True]


@pytest.mark.parametrize('store_status,flow', [(0, 1), (-2147467259, 0)])
def test_mmdevice_properties_cleanup_owned_interfaces_but_not_borrowed_device(store_status, flow, monkeypatch):
    w = api()
    calls = []
    text = ctypes.create_unicode_buffer('Opaque/GetId')
    native = object.__new__(w.Native)
    native.ole = SimpleNamespace(CoTaskMemFree=lambda p: calls.append('free-id'))
    native._property = lambda store, guid, pid: 'Stable/Aa' if pid == 12 else 'Fixture metadata'
    def method(ptr, slot, *args):
        def call(this, *values):
            address = this.value if isinstance(this, ctypes.c_void_p) else this
            calls.append((address, slot))
            if slot == 2:
                return 0
            if address == 100:
                if slot == 6:
                    ctypes.cast(values[0], ctypes.POINTER(w.DWORD))[0] = 1
                elif slot == 5:
                    ctypes.cast(values[0], ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.addressof(text)
                elif slot == 0:
                    ctypes.cast(values[1], ctypes.POINTER(ctypes.c_void_p))[0] = 200
                elif slot == 4:
                    if store_status < 0:
                        return store_status
                    ctypes.cast(values[1], ctypes.POINTER(ctypes.c_void_p))[0] = 300
            elif address == 200 and slot == 3:
                ctypes.cast(values[0], ctypes.POINTER(ctypes.c_int))[0] = flow
            return 0
        return call
    monkeypatch.setattr(w, '_method', method)
    props = native.properties(ctypes.c_void_p(100))
    assert props['endpoint_id'] == 'Opaque/GetId'
    assert props['direction'] == ('in' if flow == 1 else 'out')
    assert props['stable_id'] == ('Stable/Aa' if store_status == 0 else '')
    assert ('free-id' in calls) and (200, 2) in calls and (100, 2) not in calls
    assert ((300, 2) in calls) == (store_status == 0)


def test_native_keeps_hresult_failures_as_values_for_optional_property_fallback(monkeypatch):
    w = api()
    loaded = []
    def dll(name, **kwargs):
        loaded.append(name)
        return SimpleNamespace(**{n: Function(lambda *args: 0) for n in (
            'CoInitializeEx', 'CoUninitialize', 'CoTaskMemFree', 'PropVariantClear')})
    monkeypatch.setattr(w.sys, 'platform', 'win32')
    monkeypatch.setattr(w.C, 'WinDLL', dll, raising=False)
    monkeypatch.setattr(w.C, 'OleDLL', lambda *a: pytest.fail('OleDLL auto-raises HRESULT'), raising=False)
    w.Native()
    assert loaded == ['kernel32', 'ole32']


def test_loaded_module_wrapper_uses_non_null_name_on_windows_python(monkeypatch):
    w = api()
    native = object.__new__(w.Native)
    def get_module(flags, address, out):
        assert flags == 6 and address.value == 456
        ctypes.cast(out, ctypes.POINTER(ctypes.c_void_p))[0] = 789
        return 1
    native.kernel = SimpleNamespace(GetModuleHandleExW=Function(get_module))
    def wrap(name, *, handle):
        assert name == '', 'Windows ctypes rejects None even with an existing handle'
        assert handle == 789
        return 'existing-dll'
    monkeypatch.setattr(w.C, 'CDLL', wrap)
    assert native.module_from_address(456) == 'existing-dll'
