# SPDX-License-Identifier: AGPL-3.0-only
# SPDX-FileCopyrightText: 2026 Saul St John (W9SSJ)
"""Read opened-stream descriptors using fake PortAudio entry points only."""
import ctypes as C
import struct
from types import SimpleNamespace

import pytest


def library(*, rate=48000, error=0, truncated=False, output_channels=2,
            host_frames=(480, 960)):
    calls = []
    class Function:
        def __init__(self, fn):
            self.fn = fn
        def __call__(self, *args):
            return self.fn(*args)
    def fmt(pointer, buffer, size, output):
        assert pointer == 123 and size == 40
        calls.append(output)
        if error:
            return error
        channels = output_channels if output else 1
        raw = struct.pack('<HHIIHHH', 1, channels, rate,
                          rate * channels * 2, channels * 2, 16, 0)
        C.memmove(buffer, raw, len(raw))
        return 4 if truncated else len(raw)
    def buffers(pointer, inp, out):
        assert pointer == 123
        C.cast(inp, C.POINTER(C.c_uint))[0] = host_frames[0]
        C.cast(out, C.POINTER(C.c_uint))[0] = host_frames[1]
        return error
    return SimpleNamespace(PaWasapi_GetDeviceCurrentFormat=Function(fmt),
        PaWasapi_GetFramesPerHostBuffer=Function(buffers)), calls


def test_native_negotiated_formats_and_host_buffers():
    from hfmodem.core.wasapi_stream import describe_stream
    lib, calls = library()
    report = describe_stream(123, duplex=True, library=lib)
    assert calls == [0, 1]
    assert report['input']['rate'] == report['output']['rate'] == 48000
    assert report['input']['channels'] == 1 and report['output']['channels'] == 2
    assert report['input']['bits_per_sample'] == 16
    assert report['input']['format_tag'] == 1
    assert report['host_buffer_frames'] == [480, 960]


def test_capture_descriptor_never_reads_output():
    from hfmodem.core.wasapi_stream import describe_stream
    lib, calls = library()
    report = describe_stream(123, duplex=False, library=lib)
    assert calls == [0] and report['output'] is None
    assert report['host_buffer_frames'] == [480, None]


@pytest.mark.parametrize('kw', [dict(error=-9999), dict(truncated=True)])
def test_format_read_failure_cannot_become_negotiated_proof(kw):
    from hfmodem.core.wasapi_stream import describe_stream
    lib, _ = library(**kw)
    with pytest.raises(ValueError, match='format'):
        describe_stream(123, duplex=True, library=lib)


def test_missing_extensions_fail_explicitly():
    from hfmodem.core.wasapi_stream import describe_stream
    with pytest.raises(ValueError, match='PortAudio.*PaWasapi'):
        describe_stream(123, duplex=True, library=SimpleNamespace())


def test_live_descriptor_reads_use_the_already_loaded_library(monkeypatch):
    from hfmodem.core import wasapi, wasapi_stream
    lib, calls = library()
    mapped = []
    loaded = object()
    class Ffi:
        def addressof(self, dll, symbol):
            assert dll is loaded and symbol == 'Pa_GetDeviceInfo'
            return 999
        def cast(self, typename, address):
            assert typename == 'uintptr_t'
            return address
    class Native:
        def module_from_address(self, address):
            mapped.append(address)
            return lib
    monkeypatch.setattr(wasapi, 'Native', Native)
    result = wasapi_stream.native_stream_format(
        SimpleNamespace(_ffi=Ffi(), _lib=loaded), SimpleNamespace(_ptr=123), duplex=True)
    assert mapped == [999] and calls == [0, 1]
    assert result['host_buffer_frames'] == [480, 960]


def test_extensible_format_retains_channel_mask_and_subformat():
    import uuid
    from hfmodem.core.wasapi_stream import describe_stream
    lib, _ = library()
    guid = uuid.UUID('00000001-0000-0010-8000-00aa00389b71')
    def fmt(pointer, buffer, size, output):
        raw = struct.pack('<HHIIHHHHI', 65534, 2, 48000, 288000, 6, 24, 22, 20, 3) + guid.bytes_le
        assert len(raw) == 40
        C.memmove(buffer, raw, len(raw))
        return len(raw)
    lib.PaWasapi_GetDeviceCurrentFormat.fn = fmt
    report = describe_stream(123, duplex=True, library=lib)
    assert report['input']['valid_bits_per_sample'] == 20
    assert report['input']['channel_mask'] == 3
    assert report['input']['subformat'] == str(guid)
