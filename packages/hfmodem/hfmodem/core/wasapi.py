# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read MMDevice identity through sounddevice's already loaded PortAudio.

No IMMDevice::Activate, IAudioClient, format support query or stream API is used.
"""
from __future__ import annotations

import ctypes as C
import sys
import uuid

HRESULT = C.c_int32
DWORD = C.c_uint32
CALL = getattr(C, 'WINFUNCTYPE', C.CFUNCTYPE)


class GUID(C.Structure):
    _fields_ = [('bytes', C.c_ubyte * 16)]

    @classmethod
    def parse(cls, value):
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class PropertyKey(C.Structure):
    _fields_ = [('fmtid', GUID), ('pid', DWORD)]


class VariantValue(C.Union):
    # PROPVARIANT's largest member is a count plus a pointer, padded on x64.
    _fields_ = [('pointer', C.c_void_p), ('storage', C.c_uint64 * 2)]


class PropVariant(C.Structure):
    _fields_ = [('vt', C.c_ushort), ('reserved', C.c_ushort * 3), ('value', VariantValue)]


def _method(pointer, slot, restype, *args):
    vtable = C.cast(pointer, C.POINTER(C.POINTER(C.c_void_p))).contents
    return CALL(restype, C.c_void_p, *args)(vtable[slot])


def _check(status, operation):
    if status < 0:
        raise OSError(f'{operation} failed (HRESULT 0x{status & 0xffffffff:08x})')


def _release(pointer):
    if pointer:
        _method(pointer, 2, DWORD)(pointer)


class Native:
    def __init__(self):
        if sys.platform != 'win32' or C.sizeof(C.c_void_p) != 8:
            raise OSError('WASAPI identity requires native Windows x64 Python')
        self.kernel = C.WinDLL('kernel32', use_last_error=True)
        self.ole = C.WinDLL('ole32')
        self.ole.CoInitializeEx.argtypes = [C.c_void_p, DWORD]
        self.ole.CoInitializeEx.restype = HRESULT
        self.ole.CoUninitialize.argtypes = []
        self.ole.CoUninitialize.restype = None
        self.ole.CoTaskMemFree.argtypes = [C.c_void_p]
        self.ole.CoTaskMemFree.restype = None
        self.ole.PropVariantClear.argtypes = [C.POINTER(PropVariant)]
        self.ole.PropVariantClear.restype = HRESULT
        self.uninitialize = False

    def module_from_address(self, address):
        get = self.kernel.GetModuleHandleExW
        get.argtypes = [DWORD, C.c_void_p, C.POINTER(C.c_void_p)]
        get.restype = C.c_int
        module = C.c_void_p()
        # FROM_ADDRESS | UNCHANGED_REFCOUNT: a path lookup could load a second DLL
        # with a different device list, making a correct ID map the wrong index.
        if not get(6, C.c_void_p(address), C.byref(module)):
            raise C.WinError(C.get_last_error())
        return C.CDLL('', handle=module.value)

    def initialize(self):
        status = self.ole.CoInitializeEx(None, 0)
        if status == -2147417850:  # RPC_E_CHANGED_MODE: caller owns an STA.
            return
        _check(status, 'CoInitializeEx')
        self.uninitialize = True

    def close(self):
        if self.uninitialize:
            self.ole.CoUninitialize()
            self.uninitialize = False

    def _property(self, store, fmtid, pid):
        key = PropertyKey(GUID.parse(fmtid), pid)
        value = PropVariant()
        try:
            status = _method(store, 5, HRESULT, C.POINTER(PropertyKey),
                             C.POINTER(PropVariant))(store, C.byref(key), C.byref(value))
            if status < 0:
                return ''
            if value.vt == 31 and value.value.pointer:  # VT_LPWSTR
                return C.wstring_at(value.value.pointer)
            if value.vt == 72 and value.value.pointer:  # VT_CLSID
                return str(uuid.UUID(bytes_le=C.string_at(value.value.pointer, 16)))
            return ''
        finally:
            self.ole.PropVariantClear(C.byref(value))

    def properties(self, device):
        state = DWORD()
        _check(_method(device, 6, HRESULT, C.POINTER(DWORD))(device, C.byref(state)), 'IMMDevice::GetState')
        if state.value != 1:
            raise OSError('MMDevice is no longer active; restart and enumerate again')
        identifier = C.c_void_p()
        try:
            _check(_method(device, 5, HRESULT, C.POINTER(C.c_void_p))(
                device, C.byref(identifier)), 'IMMDevice::GetId')
            endpoint_id = C.wstring_at(identifier) if identifier.value else ''
            if not endpoint_id:
                raise OSError('IMMDevice::GetId returned an empty ID')
        finally:
            if identifier:
                self.ole.CoTaskMemFree(identifier)
        endpoint = C.c_void_p()
        iid = GUID.parse('1be09788-6894-4089-8586-9a2a6c265ac5')
        try:
            _check(_method(device, 0, HRESULT, C.POINTER(GUID), C.POINTER(C.c_void_p))(
                device, C.byref(iid), C.byref(endpoint)), 'QueryInterface(IMMEndpoint)')
            flow = C.c_int()
            _check(_method(endpoint, 3, HRESULT, C.POINTER(C.c_int))(
                endpoint, C.byref(flow)), 'IMMEndpoint::GetDataFlow')
            if flow.value not in (0, 1):
                raise OSError(f'Unknown endpoint direction {flow.value}')
        finally:
            _release(endpoint)
        store = C.c_void_p()
        stable_id, metadata = '', {}
        try:
            status = _method(device, 4, HRESULT, DWORD, C.POINTER(C.c_void_p))(
                device, 0, C.byref(store))
            if status >= 0 and store:
                stable_id = self._property(store, '1da5d803-d492-4edd-8c23-e0c0ffee7f0e', 12)
                for name, guid, pid in (
                    ('interface', '026e516e-b814-414b-83cd-856d6fef4822', 2),
                    ('description', 'a45c254e-df1c-4efd-8020-67d146a850e0', 2),
                    ('device_instance', '78c34fc8-104a-4aca-9ea4-524d52996e57', 256),
                    ('container_id', '8c7ed206-3f8a-4827-b3ab-ae9e1faefc6c', 2),
                ):
                    value = self._property(store, guid, pid)
                    if value:
                        metadata[name] = value
        finally:
            _release(store)
        return dict(endpoint_id=endpoint_id, stable_id=stable_id,
                    direction='out' if flow.value == 0 else 'in', metadata=metadata)


class Bridge:
    def __init__(self, sd, *, native=None):
        self.native = Native() if native is None else native
        address = int(sd._ffi.cast('uintptr_t', sd._ffi.addressof(sd._lib, 'Pa_GetDeviceInfo')))
        self.library = self.native.module_from_address(address)
        self.get_device = self.library.PaWasapi_GetIMMDevice
        self.get_device.argtypes = [C.c_int, C.POINTER(C.c_void_p)]
        self.get_device.restype = C.c_int

    def __enter__(self):
        self.native.initialize()
        return self

    def __exit__(self, *exc):
        self.native.close()

    def properties(self, index):
        device = C.c_void_p()
        status = self.get_device(index, C.byref(device))
        if status < 0 or not device:
            raise OSError(f'PaWasapi_GetIMMDevice failed for index {index} ({status})')
        # PortAudio owns this borrowed IMMDevice until termination; only queried
        # interfaces and the property store are ours to release.
        return self.native.properties(device)
